// Sources/VibeCam/Shaders/SceneStatsPrep.metal
// (Common.metal prepended automatically by MetalRenderer)

/// Dispatched ONCE per frame as 1 threadgroup of 16x16 = 256 threads (~0.02 ms GPU).
/// Computes temporally smoothed photometric & semantic priors without any CPU readback.
kernel void scene_photometry_reduce(
    texture2d<float, access::sample> camTex    [[texture(0)]],
    texture2d<float, access::sample> parseA    [[texture(1)]],
    constant ShaderParams&           p         [[buffer(0)]],
    constant FaceGeomUniforms&       fg        [[buffer(1)]],
    device ScenePhotometry*          statsOut  [[buffer(2)]],
    uint2                            tid       [[thread_position_in_threadgroup]]
) {
    threadgroup float4 tgWB[256];      // rgb = c^4 sum (Shades-of-Gray p=4), w = scene okL sum
    threadgroup float4 tgSkin[256];    // xyz = weighted skin OKLab, w = skin weight sum
    threadgroup float4 tgHair[256];    // xyz = dark-weighted hair OKLab, w = hair weight sum
    threadgroup float4 tgNoise[256];   // x = smooth patch jitter sum, y = valid smooth count, z = bright-count, w = wWB

    uint idx = tid.y * 16u + tid.x;
    float2 gridUV = (float2(tid) + 0.5f) / 16.0f;
    float2 camUV = zoomedCamUV(gridUV, p);
    float2 camStep = camStepPerOutPixel(p);

    // 1. Whole-frame 16x16 sample for Shades-of-Gray illuminant + exposure + high-ISO noise floor
    float3 c0 = clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f);
    float3 c1 = clamp(camTex.sample(linearClamp, clamp(camUV + float2(camStep.x * 1.5f, 0.0f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);
    float3 c2 = clamp(camTex.sample(linearClamp, clamp(camUV + float2(0.0f, camStep.y * 1.5f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);

    float3 cLin = srgbToLinear(c0);
    float3 c2Pow = cLin * cLin;
    float3 c4Pow = c2Pow * c2Pow; // p = 4 Minkowski norm (Finlayson & Trezzi Shades-of-Gray)
    float3 okLab0 = linearToOklab(cLin);
    float  okL0   = okLab0.x;
    float  okC0   = length(okLab0.yz);
    // Exclude highly chromatic room props (red curtains, RGB LEDs) from the illuminant estimate
    float  wWB    = (1.0f - smoothstep(0.055f, 0.140f, okC0)) * smoothstep(0.08f, 0.18f, okL0);

    tgWB[idx] = float4(c4Pow * wWB, okL0);

    // Measure high-frequency sensor noise strictly inside flat (non-edge) patches
    float dL1 = abs(luma(c1) - luma(c0));
    float dL2 = abs(luma(c2) - luma(c0));
    float isFlat = (dL1 < 0.075f && dL2 < 0.075f && okL0 > 0.10f && okL0 < 0.92f) ? 1.0f : 0.0f;
    float jitter = 0.5f * (length(c1 - c0) + length(c2 - c0));
    float isBright = (okL0 > 0.65f) ? 1.0f : 0.0f;
    tgNoise[idx] = float4(jitter * isFlat, isFlat, isBright, wWB);

    // 2. Portrait ROI 16x16 sample for true skin chromaticity & dark-weighted hair diffuse albedo
    float4 skinAcc = float4(0.0f);
    float4 hairAcc = float4(0.0f);
    if (p.hasFaceParse != 0u && p.faceParseFade > 0.1f && fg.cropRect.z > 0.01f && fg.cropRect.w > 0.01f) {
        float2 pUV = mix(float2(0.06f), float2(0.94f), gridUV);
        float2 roiCamUV = clamp(fg.cropRect.xy + pUV * fg.cropRect.zw, 0.001f, 0.999f);
        float4 pa = parseA.sample(linearClamp, pUV);
        float3 fc = clamp(camTex.sample(linearClamp, roiCamUV).rgb, 0.0f, 1.0f);
        float3 flab = linearToOklab(srgbToLinear(fc));

        // Skin prior: inclusive down to deep Fitzpatrick VI shadows (0.08..0.20) while excluding clipped highlights (>0.92)
        // and suppressing extreme red-LED/curtain bounce outliers without biasing rosy fair skin.
        float bounceOutlierW = 1.0f - smoothstep(0.040f, 0.080f, flab.y - flab.z);
        float wSkin = clamp(pa.r + pa.g, 0.0f, 1.0f)
                    * smoothstep(0.08f, 0.20f, flab.x)
                    * (1.0f - smoothstep(0.78f, 0.92f, flab.x))
                    * bounceOutlierW;
        skinAcc = float4(flab * wSkin, wSkin);

        // Mild dark-weighted hair albedo: exp(-2.8 * okL) suppresses bright temple glare on dark hair (~4x vs glare)
        // while keeping sparse blonde/silver/platinum hair safely above confidence threshold.
        float wHair = pa.a * exp(-2.8f * flab.x);
        hairAcc = float4(flab * wHair, wHair);
    }
    tgSkin[idx] = skinAcc;
    tgHair[idx] = hairAcc;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel tree reduction across all 256 threads
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (idx < s) {
            tgWB[idx]    += tgWB[idx + s];
            tgSkin[idx]  += tgSkin[idx + s];
            tgHair[idx]  += tgHair[idx + s];
            tgNoise[idx] += tgNoise[idx + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (idx != 0u) return;

    // Finalize current-frame photometry (guard fallback if scene is almost entirely saturated props)
    float wbWSum = tgNoise[0].w;
    float3 wbGain = float3(1.0f);
    if (wbWSum > 12.0f) {
        float3 meanC4 = max(tgWB[0].rgb / wbWSum, float3(1e-5f));
        float3 illum  = pow(meanC4, float3(0.25f));
        float  illumAvg = (illum.r + illum.g + illum.b) * (1.0f / 3.0f);
        // Gentle low-chroma Shades-of-Gray (rawGain clamped 0.91..1.09, mixed 25% -> effective 0.9775..1.0225):
        // respects macOS ISP WB and prevents colored curtains/LEDs/wood walls from cooling or desaturating skin.
        float3 rawGain = clamp(illumAvg / max(illum, float3(0.06f)), 0.91f, 1.09f);
        wbGain = mix(float3(1.0f), rawGain, 0.25f);
    }
    float sceneL = clamp(tgWB[0].w / 256.0f, 0.05f, 0.95f);

    float noiseCount = max(tgNoise[0].y, 1.0f);
    float noiseFloor = clamp(tgNoise[0].x / noiseCount, 0.005f, 0.065f);
    float brightFrac = tgNoise[0].z / 256.0f;

    ScenePhotometry prev = statsOut[0];
    bool initNow = (p.resetStats != 0u) || !(prev.lightingMeta.z >= 0.5f);
    float alpha = initNow ? 1.0f : 0.12f;

    // Skin mean OKLab
    float skinW = tgSkin[0].w;
    float skinConf = clamp(skinW / 6.0f, 0.0f, 1.0f);
    float3 skinLab = (skinW > 0.5f)
        ? (tgSkin[0].xyz / skinW)
        : (initNow ? float3(0.55f, 0.055f, 0.065f) : prev.skinStats.xyz);

    // Hair diffuse base OKLab (mildly dark-weighted; low divisor keeps silver/platinum confident)
    float hairW = tgHair[0].w;
    float hairConf = clamp(hairW / 0.50f, 0.0f, 1.0f);
    float3 hairLab = (hairW > 0.08f)
        ? (tgHair[0].xyz / hairW)
        : (initNow ? float3(0.22f, 0.005f, 0.005f) : prev.hairStats.xyz);

    // Backlight & Dim-Room Aware LIME Gamma:
    //  - Good lighting (sceneL >= 0.47 and face not severely backlit) -> limeGamma == 1.00
    //  - Only trigger backlight lift on genuinely underexposed faces (skin < 0.28 OR >0.28 below scene),
    //    rescuing bright-ceiling/window silhouettes while leaving well-lit Fitzpatrick VI unbleached!
    float dimDeficit = max(0.0f, 0.47f - sceneL);
    float backlightDeficit = (skinConf > 0.25f && (skinLab.x < 0.28f || (sceneL - skinLab.x) > 0.28f))
        ? max(0.0f, (sceneL + brightFrac * 0.22f) - skinLab.x - 0.22f)
        : 0.0f;
    float totalDeficit = clamp(max(dimDeficit * 1.15f, backlightDeficit * 1.05f), 0.0f, 0.34f);
    float limeGamma = clamp(1.0f - totalDeficit * 1.05f, 0.64f, 1.0f);

    float4 nextWB   = float4(wbGain, sceneL);
    float4 nextSkin = float4(skinLab, skinConf);
    float4 nextHair = float4(hairLab, hairConf);
    float4 nextMeta = float4(limeGamma, noiseFloor, 1.0f, clamp(sceneL + brightFrac * 0.25f, 0.25f, 0.95f));

    if (initNow) {
        statsOut[0].wbGainAndSceneL = nextWB;
        statsOut[0].skinStats       = nextSkin;
        statsOut[0].hairStats       = nextHair;
        statsOut[0].lightingMeta    = nextMeta;
    } else {
        statsOut[0].wbGainAndSceneL = mix(prev.wbGainAndSceneL, nextWB, alpha);
        statsOut[0].skinStats       = mix(prev.skinStats, nextSkin, (skinW > 0.5f) ? alpha : 0.02f);
        statsOut[0].hairStats       = mix(prev.hairStats, nextHair, (hairW > 0.08f) ? alpha : 0.02f);
        statsOut[0].lightingMeta    = float4(
            mix(prev.lightingMeta.x, nextMeta.x, alpha),
            mix(prev.lightingMeta.y, nextMeta.y, alpha),
            1.0f,
            mix(prev.lightingMeta.w, nextMeta.w, alpha)
        );
    }
}
