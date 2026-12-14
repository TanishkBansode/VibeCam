// Sources/VibeCam/Shaders/PortraitPrep.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float BILAT_SPATIAL[5] = { 1.000f, 0.882f, 0.606f, 0.324f, 0.135f };

/// Pass 0C-1: Horizontal 9-tap edge-preserving bilateral pass in zoomed/mirrored output space (~0.18 ms).
kernel void portrait_bilateral_h(
    texture2d<float, access::sample> camTex    [[texture(0)]],
    texture2d<float, access::write>  horizTex  [[texture(1)]],
    constant ShaderParams&           p         [[buffer(0)]],
    uint2                            gid       [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float2 camStep = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 center = clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f);
    float3 sum = center;
    float wSum = 1.0f;

    // Sigma_r = 0.145 -> smooths ISO blotches & skin pores while preserving jaw/eyelid/nose edges!
    const float inv2SigR2 = 1.0f / (2.0f * 0.145f * 0.145f);
    const float stepPx = 1.85f;

    #pragma unroll
    for (int k = 1; k <= 4; ++k) {
        float du = float(k) * stepPx * camStep.x * dxSign;
        float ws = BILAT_SPATIAL[k];

        float3 sP = clamp(camTex.sample(linearClamp, clamp(camUV + float2( du, 0.0f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);
        float3 dP = sP - center;
        float wP = ws * exp(-dot(dP, dP) * inv2SigR2);
        sum += sP * wP; wSum += wP;

        float3 sN = clamp(camTex.sample(linearClamp, clamp(camUV - float2( du, 0.0f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);
        float3 dN = sN - center;
        float wN = ws * exp(-dot(dN, dN) * inv2SigR2);
        sum += sN * wN; wSum += wN;
    }

    horizTex.write(float4(sum / max(wSum, 1e-5f), 1.0f), gid);
}

inline float evalEyeCatchlight(
    float2 camUV,
    float4 eyePupil,
    float  dxSign,
    float  camAspect
) {
    if (eyePupil.w <= 0.05f || eyePupil.z <= 1e-4f) return 0.0f;
    // Offset slightly upper-left on screen (consistent studio key-light glint)
    float rU = eyePupil.z;
    float rV = rU * max(camAspect, 0.5f);
    float2 glintPos = eyePupil.xy + float2(-0.24f * rU * dxSign, -0.26f * rV);
    float2 delta = float2((camUV.x - glintPos.x) / max(rU, 1e-4f),
                          (camUV.y - glintPos.y) / max(rV, 1e-4f));
    float d = length(delta);
    // Crisp gem-like primary catchlight
    float primary = 1.0f - smoothstep(0.11f, 0.23f, d);
    return primary * eyePupil.w;
}

/// Pass 0C-2: Vertical bilateral completion + Studio Protagonist Portrait Grade (~0.26 ms).
kernel void portrait_protagonist_prep(
    texture2d<float, access::sample> camTex       [[texture(0)]],
    texture2d<float, access::sample> horizTex     [[texture(1)]],
    texture2d<float, access::sample> parseA       [[texture(2)]],
    texture2d<float, access::sample> parseB       [[texture(3)]],
    texture2d<float, access::write>  prepCamTex   [[texture(4)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant FaceGeomUniforms&       fg           [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 raw = clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f);
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    // Complete 2D separable edge-preserving bilateral base (18 taps total = clean 9x9 surface!)
    float3 hCenter = clamp(horizTex.sample(linearClamp, uv).rgb, 0.0f, 1.0f);
    float3 bSum = hCenter;
    float  bW   = 1.0f;
    const float inv2SigR2 = 1.0f / (2.0f * 0.145f * 0.145f);
    const float stepPx = 1.85f;

    #pragma unroll
    for (int k = 1; k <= 4; ++k) {
        float dv = float(k) * stepPx * invRes.y;
        float ws = BILAT_SPATIAL[k];

        float3 sP = clamp(horizTex.sample(linearClamp, clamp(uv + float2(0.0f,  dv), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);
        float3 dP = sP - hCenter;
        float wP = ws * exp(-dot(dP, dP) * inv2SigR2);
        bSum += sP * wP; bW += wP;

        float3 sN = clamp(horizTex.sample(linearClamp, clamp(uv - float2(0.0f,  dv), 0.001f, 0.999f)).rgb, 0.0f, 1.0f);
        float3 dN = sN - hCenter;
        float wN = ws * exp(-dot(dN, dN) * inv2SigR2);
        bSum += sN * wN; bW += wN;
    }
    float3 base = bSum / max(bW, 1e-5f);
    float3 highDetail = raw - base;

    float3 col = raw;
    float beauty = clamp(p.portraitBeauty, 0.0f, 1.2f);
    float skinMask = clamp(fm.skin + fm.nose * 0.92f + fm.neck * 0.65f, 0.0f, 1.0f);

    if (beauty > 0.01f && skinMask > 0.01f) {
        // Frequency separation: clean velvety base + 34% natural micro-texture (zero waxy plastic!)
        float3 smoothSkin = clamp(base + highDetail * mix(1.0f, 0.34f, beauty), 0.0f, 1.0f);

        // Inclusive OKLab skin harmonization:
        // 1. Neutralizes ugly green/cyan laptop screen casts (a < 0.025) without shifting natural melanin lightness!
        // 2. Softly tames harsh oily forehead/nose specular clips (> 0.78 L) so cel/pixel planes stay smooth!
        float3 lab = linearToOklab(srgbToLinear(smoothSkin));

        // Gentle warm-healthy chromatic alignment ONLY where webcam LED cast turns skin greenish/gray
        float greenCast = smoothstep(0.045f, -0.020f, lab.y);
        lab.y += greenCast * 0.028f * beauty;
        // Subtle chroma cohesion (reduces blotchy red/purple under-eye patches while keeping healthy warmth)
        lab.y = mix(lab.y, clamp(lab.y, 0.022f, 0.105f), 0.32f * beauty);
        lab.z = mix(lab.z, clamp(lab.z, 0.028f, 0.125f), 0.28f * beauty);

        // Localized oily specular highlight shoulder compression (preserves 3D shadows, tames shiny hotspots!)
        if (lab.x > 0.78f) {
            float excess = lab.x - 0.78f;
            lab.x = 0.78f + excess / (1.0f + excess * 2.2f * beauty);
        }
        // Gentle mid-shadow lift for dim rooms (never flattens cheekbones!)
        float shadowLift = smoothstep(0.55f, 0.16f, lab.x) * 0.055f * beauty;
        lab.x = clamp(lab.x + shadowLift, 0.0f, 0.96f);

        float3 gradedSkin = linearToSrgb(oklabToLinear(lab));

        // Subtle neck under-chin separation so jawline reads sculpturally
        float chinAO = 1.0f - fm.neck * 0.14f * beauty;
        gradedSkin *= chinAO;

        col = mix(col, gradedSkin, skinMask);
    }

    // 2. Protagonist Eyes: crisp sclera whitening + iris/lash contrast + blink-gated optical catchlight
    if (fm.eyes > 0.02f) {
        float3 eyeCol = clamp(raw + highDetail * 0.48f, 0.0f, 1.0f);
        float eL = luma(eyeCol);
        // Clean red/yellow cast out of white sclera while deepening iris/lash rings
        float scleraMask = smoothstep(0.36f, 0.62f, eL);
        float3 cleanSclera = mix(eyeCol, float3(min(1.0f, eL * 1.12f)), 0.42f * scleraMask);
        float irisDarken = smoothstep(0.34f, 0.12f, eL);
        eyeCol = mix(cleanSclera, eyeCol * 0.78f, irisDarken * 0.55f);

        // Blink-gated specular catchlight locked to Vision pupil coordinates
        float cL = evalEyeCatchlight(camUV, fg.leftEyePupil, dxSign, p.camAspect);
        float cR = evalEyeCatchlight(camUV, fg.rightEyePupil, dxSign, p.camAspect);
        float glint = clamp(max(cL, cR), 0.0f, 1.0f) * fg.headPose.z;
        eyeCol = mix(eyeCol, float3(1.0f, 0.99f, 0.96f), glint * 0.88f);

        col = mix(col, eyeCol, clamp(fm.eyes * 0.92f, 0.0f, 1.0f));
    }

    // 3. Eyebrows: crisp micro-contrast & gentle deepening so facial expressions pop
    if (fm.brows > 0.02f) {
        float3 browCol = clamp((raw + highDetail * 0.35f) * 0.88f, 0.0f, 1.0f);
        col = mix(col, browCol, fm.brows * 0.68f);
    }

    // 4. Lips ONLY (teeth excluded!): healthy warm natural tint + subtle contrast
    if (fm.lips > 0.02f) {
        float3 lipLab = linearToOklab(srgbToLinear(clamp(raw + highDetail * 0.15f, 0.0f, 1.0f)));
        lipLab.y = clamp(lipLab.y * 1.14f + 0.014f, 0.0f, 0.22f);
        lipLab.x = clamp(lipLab.x * 0.96f, 0.08f, 0.85f);
        float3 lipCol = linearToSrgb(oklabToLinear(lipLab));
        col = mix(col, lipCol, fm.lips * 0.72f * beauty);
    }

    // 5. Hair: subtle micro-contrast so strands separate cleanly for Spider-Print & InkManga
    if (fm.hair > 0.05f) {
        float3 hairCol = clamp(raw + highDetail * 0.25f, 0.0f, 1.0f);
        col = mix(col, hairCol, fm.hair * 0.55f);
    }

    // Exposure / room light-lift gamma
    float gamma = clamp(0.89f - p.lightLift * 0.50f, 0.52f, 1.35f);
    col = pow(max(col, float3(1e-5f)), float3(gamma));

    prepCamTex.write(float4(col, 1.0f), gid);
}
