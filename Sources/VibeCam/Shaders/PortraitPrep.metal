// Sources/VibeCam/Shaders/PortraitPrep.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float BILAT_SPATIAL[5] = { 1.000f, 0.882f, 0.606f, 0.324f, 0.135f };

inline float3 applySoftAWB(float3 srgb, float3 wbGain) {
    float3 lin = srgbToLinear(srgb) * wbGain;
    // Soft highlight roll-off prevents channel clipping on bright lamps
    lin = lin / (1.0f + max(float3(0.0f), lin - 0.92f) * 0.65f);
    return linearToSrgb(clamp(lin, 0.0f, 1.0f));
}

/// Pass 0C-1: Shades-of-Gray AWB + Horizontal 9-tap noise-adaptive bilateral base (~0.19 ms).
kernel void portrait_bilateral_h(
    texture2d<float, access::sample> camTex   [[texture(0)]],
    texture2d<float, access::write>  horizTex [[texture(1)]],
    constant ShaderParams&           p        [[buffer(0)]],
    constant ScenePhotometry&        stats    [[buffer(1)]],
    uint2                            gid      [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float2 camStep = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 wbGain = (stats.lightingMeta.z > 0.5f) ? stats.wbGainAndSceneL.xyz : float3(1.0f);
    float noiseN = smoothstep(0.010f, 0.042f, stats.lightingMeta.y);

    float3 center = applySoftAWB(clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f), wbGain);
    float3 sum = center;
    float wSum = 1.0f;

    // Noise-adaptive range sigma: 0.145 in clean light -> 0.215 in grainy low light
    float sigR = mix(0.145f, 0.215f, noiseN);
    float inv2SigR2 = 1.0f / (2.0f * sigR * sigR);
    float stepPx = mix(1.85f, 2.25f, noiseN);

    #pragma unroll
    for (int k = 1; k <= 4; ++k) {
        float du = float(k) * stepPx * camStep.x * dxSign;
        float ws = BILAT_SPATIAL[k];

        float3 sP = applySoftAWB(clamp(camTex.sample(linearClamp, clamp(camUV + float2( du, 0.0f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f), wbGain);
        float3 dP = sP - center;
        float wP = ws * exp(-dot(dP, dP) * inv2SigR2);
        sum += sP * wP; wSum += wP;

        float3 sN = applySoftAWB(clamp(camTex.sample(linearClamp, clamp(camUV - float2( du, 0.0f), 0.001f, 0.999f)).rgb, 0.0f, 1.0f), wbGain);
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
    float rU = eyePupil.z;
    float rV = rU * max(camAspect, 0.5f);
    float2 glintPos = eyePupil.xy + float2(-0.24f * rU * dxSign, -0.26f * rV);
    float2 delta = float2((camUV.x - glintPos.x) / max(rU, 1e-4f),
                          (camUV.y - glintPos.y) / max(rV, 1e-4f));
    float d = length(delta);
    return (1.0f - smoothstep(0.11f, 0.23f, d)) * eyePupil.w;
}

/// Pass 0C-2: Vertical bilateral + Split Chroma Denoising + LIME Recovery + Adaptive Hair/Skin Glare Control (~0.28 ms).
kernel void portrait_protagonist_prep(
    texture2d<float, access::sample> camTex     [[texture(0)]],
    texture2d<float, access::sample> horizTex   [[texture(1)]],
    texture2d<float, access::sample> parseA     [[texture(2)]],
    texture2d<float, access::sample> parseB     [[texture(3)]],
    texture2d<float, access::write>  prepCamTex [[texture(4)]],
    constant ShaderParams&           p          [[buffer(0)]],
    constant FaceGeomUniforms&       fg         [[buffer(1)]],
    constant ScenePhotometry&        stats      [[buffer(2)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 wbGain = (stats.lightingMeta.z > 0.5f) ? stats.wbGainAndSceneL.xyz : float3(1.0f);
    float limeGamma = (stats.lightingMeta.z > 0.5f) ? clamp(stats.lightingMeta.x, 0.64f, 1.0f) : 1.0f;
    float noiseN = smoothstep(0.010f, 0.042f, stats.lightingMeta.y);

    float3 raw = applySoftAWB(clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f), wbGain);
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    // Complete 2D separable edge-preserving bilateral base
    float3 hCenter = clamp(horizTex.sample(linearClamp, uv).rgb, 0.0f, 1.0f);
    float3 bSum = hCenter;
    float  bW   = 1.0f;
    float sigR = mix(0.145f, 0.215f, noiseN);
    float inv2SigR2 = 1.0f / (2.0f * sigR * sigR);
    float stepPx = mix(1.85f, 2.25f, noiseN);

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

    // 1. Real Hardware-ISP Split Chroma-Luma Denoising (OKLab):
    //    Uses bilateral chroma (a, b) globally scaled by measured CMOS noiseFloor, while keeping raw luma sharp!
    float3 rawLab  = linearToOklab(srgbToLinear(raw));
    float3 baseLab = linearToOklab(srgbToLinear(base));
    float chromaSmooth = mix(0.32f, 0.78f, noiseN) * (1.0f - fm.eyes * 0.85f);
    float3 denoisedLab = float3(
        mix(rawLab.x, baseLab.x, noiseN * 0.28f * (1.0f - clamp(fm.feat + fm.glasses, 0.0f, 1.0f))),
        mix(rawLab.y, baseLab.y, chromaSmooth),
        mix(rawLab.z, baseLab.z, chromaSmooth)
    );
    float3 cleanRaw = linearToSrgb(oklabToLinear(denoisedLab));

    // 2. Backlight & Low-Light LIME Local Shadow Recovery (Guo et al., IEEE TIP 2017):
    //    In good lighting limeGamma == 1.0 -> gain == 1.0 (0% alteration!).
    if (limeGamma < 0.995f) {
        float illum = max(max(base.r, base.g), base.b);
        float tSafe = max(illum, 0.16f);
        float limeGain = clamp(pow(tSafe, limeGamma - 1.0f), 1.0f, 1.95f);
        // Protect dark hair from LIME over-lifting into washed-out gray!
        float hairKeepDark = 1.0f - fm.hair * 0.78f;
        float gain = mix(1.0f, limeGain, hairKeepDark);
        cleanRaw = clamp(cleanRaw * gain, 0.0f, 1.0f);
        base     = clamp(base * gain, 0.0f, 1.0f);
    }

    float3 highDetail = cleanRaw - base;
    float3 col = cleanRaw;
    float beauty = clamp(p.portraitBeauty, 0.0f, 1.2f);
    float skinMask = clamp(fm.skin + fm.nose * 0.92f + fm.neck * 0.65f, 0.0f, 1.0f);

    // 3. Inclusive OKLab Skin Grade + Cool Monitor-Glare Chromaticity Recovery
    if (beauty > 0.01f && skinMask > 0.01f) {
        float3 smoothSkin = clamp(base + highDetail * mix(1.0f, 0.32f, beauty), 0.0f, 1.0f);
        float3 lab = linearToOklab(srgbToLinear(smoothSkin));

        // Neutralize greenish laptop-screen casts without shifting natural melanin lightness
        float greenCast = smoothstep(0.042f, -0.020f, lab.y);
        lab.y += greenCast * 0.032f * beauty;

        // Detect cool/desaturated monitor glare on cheeks relative to user's OWN measured skinStats.yz!
        if (stats.skinStats.w > 0.25f) {
            float2 userSkinAB = stats.skinStats.yz;
            float userChroma = length(userSkinAB);
            if (userChroma > 0.025f) {
                float coolGlare = smoothstep(0.015f, -0.025f, lab.z - userSkinAB.y * 0.45f)
                                + smoothstep(0.010f, -0.025f, lab.y - userSkinAB.x * 0.45f);
                float glarePull = clamp(coolGlare * 0.65f, 0.0f, 0.82f) * (fm.skin + fm.nose * 0.7f);
                lab.y = mix(lab.y, userSkinAB.x, glarePull);
                lab.z = mix(lab.z, userSkinAB.y, glarePull);
            }
        }

        lab.y = mix(lab.y, clamp(lab.y, 0.024f, 0.108f), 0.34f * beauty);
        lab.z = mix(lab.z, clamp(lab.z, 0.030f, 0.128f), 0.30f * beauty);

        // Oily forehead/cheek specular shoulder compression
        if (lab.x > 0.78f) {
            float excess = lab.x - 0.78f;
            lab.x = 0.78f + excess / (1.0f + excess * 2.4f * beauty);
        }
        float shadowLift = smoothstep(0.55f, 0.16f, lab.x) * 0.050f * beauty;
        lab.x = clamp(lab.x + shadowLift, 0.0f, 0.96f);

        float3 gradedSkin = linearToSrgb(oklabToLinear(lab));
        // Subtle chin AO only when neck isn't already crushed dark
        float neckLight = luma(gradedSkin);
        float chinAO = 1.0f - fm.neck * 0.12f * beauty * smoothstep(0.18f, 0.45f, neckLight);
        gradedSkin *= chinAO;

        col = mix(col, gradedSkin, skinMask);
    }

    // 4. Adaptive Specular Glare Knee Compression on Hair (Anchored to User's Hair Albedo!)
    if (fm.hair > 0.05f) {
        float3 hairCol = clamp(cleanRaw + highDetail * 0.22f, 0.0f, 1.0f);
        float3 hLab = linearToOklab(srgbToLinear(hairCol));

        float hairBaseOkL = (stats.hairStats.w > 0.20f) ? clamp(stats.hairStats.x, 0.12f, 0.85f) : 0.22f;
        float glareKnee = min(0.84f, hairBaseOkL + 0.11f);
        if (hLab.x > glareKnee) {
            float excess = hLab.x - glareKnee;
            hLab.x = glareKnee + excess / (1.0f + excess * 6.5f);
            float glareFactor = clamp(excess * 3.0f, 0.0f, 0.85f);
            float2 baseHairAB = (stats.hairStats.w > 0.20f) ? stats.hairStats.yz : float2(0.0f);
            hLab.y = mix(hLab.y, baseHairAB.x, glareFactor);
            hLab.z = mix(hLab.z, baseHairAB.y, glareFactor);
        }
        hairCol = linearToSrgb(oklabToLinear(hLab));
        col = mix(col, hairCol, clamp(fm.hair * 0.90f, 0.0f, 1.0f));
    }

    // 5. Protagonist Eyes: crisp sclera whitening + iris/lash contrast + blink-gated optical catchlight
    if (fm.eyes > 0.02f) {
        float3 eyeCol = clamp(cleanRaw + highDetail * 0.48f, 0.0f, 1.0f);
        float eL = luma(eyeCol);
        float scleraMask = smoothstep(0.36f, 0.62f, eL);
        float3 cleanSclera = mix(eyeCol, float3(min(1.0f, eL * 1.12f)), 0.42f * scleraMask);
        float irisDarken = smoothstep(0.34f, 0.12f, eL);
        eyeCol = mix(cleanSclera, eyeCol * 0.78f, irisDarken * 0.55f);

        float cL = evalEyeCatchlight(camUV, fg.leftEyePupil, dxSign, p.camAspect);
        float cR = evalEyeCatchlight(camUV, fg.rightEyePupil, dxSign, p.camAspect);
        float glint = clamp(max(cL, cR), 0.0f, 1.0f) * fg.headPose.z;
        eyeCol = mix(eyeCol, float3(1.0f, 0.99f, 0.96f), glint * 0.88f);

        col = mix(col, eyeCol, clamp(fm.eyes * 0.92f, 0.0f, 1.0f));
    }

    // 6. Eyebrows
    if (fm.brows > 0.02f) {
        float3 browCol = clamp((cleanRaw + highDetail * 0.32f) * 0.88f, 0.0f, 1.0f);
        col = mix(col, browCol, fm.brows * 0.68f);
    }

    // 7. Lips ONLY (teeth excluded!)
    if (fm.lips > 0.02f) {
        float3 lipLab = linearToOklab(srgbToLinear(clamp(cleanRaw + highDetail * 0.14f, 0.0f, 1.0f)));
        lipLab.y = clamp(lipLab.y * 1.14f + 0.014f, 0.0f, 0.22f);
        lipLab.x = clamp(lipLab.x * 0.96f, 0.08f, 0.85f);
        float3 lipCol = linearToSrgb(oklabToLinear(lipLab));
        col = mix(col, lipCol, fm.lips * 0.72f * beauty);
    }

    // Exposure / user lightLift gamma
    float gamma = clamp(0.89f - p.lightLift * 0.50f, 0.52f, 1.35f);
    col = pow(max(col, float3(1e-5f)), float3(gamma));

    prepCamTex.write(float4(col, 1.0f), gid);
}
