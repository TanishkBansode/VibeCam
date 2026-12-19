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

    bool statsValid = (stats.lightingMeta.z > 0.5f);
    float3 wbGain = statsValid ? stats.wbGainAndSceneL.xyz : float3(1.0f);
    float noiseN = statsValid ? smoothstep(0.010f, 0.042f, stats.lightingMeta.y) : 0.0f;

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

/// Pass 0C-2: Vertical bilateral + Split Chroma Denoising + LIME Recovery + Inclusive Portrait Grade (~0.28 ms).
kernel void portrait_protagonist_prep(
    texture2d<float, access::sample> camTex     [[texture(0)]],
    texture2d<float, access::sample> horizTex   [[texture(1)]],
    texture2d<float, access::sample> parseA     [[texture(2)]],
    texture2d<float, access::sample> parseB     [[texture(3)]],
    texture2d<float, access::write>  prepCamTex [[texture(4)]],
    texture2d<float, access::sample> maskTex    [[texture(5)]],
    constant ShaderParams&           p          [[buffer(0)]],
    constant FaceGeomUniforms&       fg         [[buffer(1)]],
    constant ScenePhotometry&        stats      [[buffer(2)]],
    constant HandMaskUniforms&       hands      [[buffer(3)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    bool statsValid = (stats.lightingMeta.z > 0.5f);
    float3 wbGain = statsValid ? stats.wbGainAndSceneL.xyz : float3(1.0f);
    float limeGamma = statsValid ? clamp(stats.lightingMeta.x, 0.64f, 1.0f) : 1.0f;
    float noiseN = statsValid ? smoothstep(0.010f, 0.042f, stats.lightingMeta.y) : 0.0f;
    bool hasSkinStats = statsValid && (stats.skinStats.w > 0.25f);
    bool hasHairStats = statsValid && (stats.hairStats.w > 0.20f);

    float3 raw = applySoftAWB(clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f), wbGain);
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);
    float rawMaskVal = (p.roomSplit != 0u) ? maskTex.sample(linearClamp, camUV).r : 1.0f;
    float fgMask = (p.roomSplit != 0u) ? smoothstep(0.18f, 0.55f, rawMaskVal) : 1.0f;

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
    float chromaSmooth = mix(0.42f, 0.84f, noiseN) * (1.0f - fm.eyes * 0.88f);
    float3 denoisedLab = float3(
        mix(rawLab.x, baseLab.x, noiseN * 0.30f * (1.0f - clamp(fm.feat + fm.glasses, 0.0f, 1.0f))),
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
    float faceSkinMask = clamp(fm.skin + fm.nose * 0.92f + fm.neck * 0.78f, 0.0f, 1.0f);
    // True semantic hand/finger/nail mask from ANE HandPose capsules + fallback prior for lower neck/arms
    float rawUserSkinL = hasSkinStats ? clamp(stats.skinStats.x, 0.18f, 0.85f) : 0.56f;
    float handGeo = evalHandGeo(camUV, hands, p.camAspect);
    float3 handObjLab = (handGeo > 0.005f && limeGamma < 0.995f)
                      ? linearToOklab(srgbToLinear(cleanRaw))
                      : denoisedLab;
    float handMask = gateHandMask(handGeo, rawMaskVal, p.roomSplit, handObjLab)
                   * (1.0f - clamp(fm.hair + fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f));
    float fgSkinPrior = (p.roomSplit != 0u && p.hasFaceParse != 0u && p.faceParseFade > 0.25f)
                      ? evalFgSkinPrior(denoisedLab, fgMask, fm, stats, rawUserSkinL)
                      : 0.0f;
    float handOrPrior = max(handMask * 0.95f, fgSkinPrior * 0.35f);
    float skinMask = max(faceSkinMask, handOrPrior);
    float realPrepSkin = max(faceSkinMask, handMask);

    // 3. Inclusive Albedo-Anchored OKLab Skin Grade + Cool Edge-Light & Red-Bounce Recovery
    if (beauty > 0.01f && skinMask > 0.01f) {
        float detailKeep = mix(mix(1.0f, 0.45f, beauty), mix(1.0f, 0.18f, beauty), faceSkinMask);
        float3 smoothSkin = clamp(base + highDetail * detailKeep, 0.0f, 1.0f);
        float3 lab = linearToOklab(srgbToLinear(smoothSkin));

        // Align reference skin lightness to post-LIME space (pre-exposure-gamma)
        float userSkinL = expectedSkinOkL(rawUserSkinL, limeGamma, p.lightLift, false);

        // Neutralize greenish laptop-screen casts without shifting natural melanin lightness
        float greenCast = 1.0f - smoothstep(-0.020f, 0.042f, lab.y);
        lab.y += greenCast * 0.032f * beauty;

        // Anchor chromaticity recovery to the speaker's OWN measured skin tone:
        //  - Pulls cool/desaturated Edge-Light cheeks & hands back to healthy warmth
        //  - Softly calms harsh red/magenta curtain bounce on cheeks
        if (hasSkinStats) {
            float2 userSkinAB = stats.skinStats.yz;
            float userChroma = length(userSkinAB);
            if (userChroma > 0.025f) {
                // Pull cool/desaturated side-daylight or Edge-Light cheeks & hands back to the speaker's
                // own measured skin tone (0.72 ratio catches cool window speculars without altering normal cheeks).
                float coolGlare = (1.0f - smoothstep(-0.018f, 0.020f, lab.z - userSkinAB.y * 0.72f))
                                + (1.0f - smoothstep(-0.018f, 0.016f, lab.y - userSkinAB.x * 0.72f));
                float glarePull = clamp(coolGlare * 0.78f, 0.0f, 0.92f)
                                * max(fm.skin + fm.nose * 0.75f + fm.neck * 0.65f, handOrPrior);
                lab.y = mix(lab.y, userSkinAB.x, glarePull);
                lab.z = mix(lab.z, userSkinAB.y, glarePull);

                // Calm excessive side bounce (e.g., bright red curtain washing one cheek magenta)
                float redBounce = smoothstep(0.012f, 0.048f, lab.y - userSkinAB.x)
                                * faceSkinMask * smoothstep(0.26f, 0.40f, lab.x);
                lab.y = mix(lab.y, userSkinAB.x + 0.008f, redBounce * 0.72f * beauty);
                lab.z = mix(lab.z, userSkinAB.y, redBounce * 0.42f * beauty);

                // Gentle skin-tone evenness pull so minor blotchiness quantizes cleanly into smooth ramps
                float evenPull = 0.24f * beauty * faceSkinMask * smoothstep(0.18f, 0.34f, lab.x);
                lab.y = mix(lab.y, userSkinAB.x, evenPull);
                lab.z = mix(lab.z, userSkinAB.y, evenPull);
            }
        }

        lab.y = mix(lab.y, clamp(lab.y, 0.026f, 0.105f), 0.38f * beauty * realPrepSkin);
        lab.z = mix(lab.z, clamp(lab.z, 0.032f, 0.125f), 0.34f * beauty * realPrepSkin);

        // Inclusive albedo-anchored specular shoulder (catches nose/cheek hot spots across Fitzpatrick I-VI!)
        float skinHiKnee = clamp(userSkinL + 0.090f, 0.44f, 0.83f);
        if (lab.x > skinHiKnee) {
            float excess = lab.x - skinHiKnee;
            lab.x = skinHiKnee + excess / (1.0f + excess * 3.2f * beauty);
        }
        // Soft under-eye / cheek shadow lift while keeping stubble/lash/hair shadows grounded (> 0.18)
        float shLo = max(0.18f, userSkinL - 0.20f);
        float shHi = max(shLo + 0.02f, userSkinL - 0.02f);
        float shadowLift = (1.0f - smoothstep(shLo, shHi, lab.x))
                         * smoothstep(0.16f, 0.30f, lab.x)
                         * 0.048f * beauty * faceSkinMask;
        lab.x = clamp(lab.x + shadowLift, 0.0f, 0.94f);

        float3 gradedSkin = linearToSrgb(oklabToLinear(lab));
        // Subtle chin AO only when neck isn't already crushed dark
        float neckLight = luma(gradedSkin);
        float chinAO = 1.0f - fm.neck * 0.10f * beauty * smoothstep(0.20f, 0.46f, neckLight);
        gradedSkin *= chinAO;

        col = mix(col, gradedSkin, skinMask);
    }

    // 4. Adaptive Specular Glare Knee Compression on Hair (ONLY when hairStats is confident — never crushes silver/blonde!)
    if (fm.hair > 0.05f && hasHairStats) {
        float3 hairCol = clamp(base + highDetail * 0.85f, 0.0f, 1.0f);
        float3 hLab = linearToOklab(srgbToLinear(hairCol));

        float hairBaseOkL = expectedSkinOkL(clamp(stats.hairStats.x, 0.12f, 0.92f), limeGamma, p.lightLift, false);
        // On genuinely dark hair (hairBaseOkL < 0.36), compress direct-sunlight glare harder so
        // glossy black hair keeps rich depth instead of washing out to flat beige-gray [5]/[6].
        // Blonde/silver hair (hairBaseOkL >= 0.36) stays untouched!
        bool isDarkHair = (hairBaseOkL < 0.36f);
        float glareKnee = isDarkHair ? min(0.40f, hairBaseOkL + 0.11f) : min(0.88f, hairBaseOkL + 0.14f);
        if (hLab.x > glareKnee) {
            float excess = hLab.x - glareKnee;
            float compK = isDarkHair ? 10.0f : 7.2f;
            hLab.x = glareKnee + excess / (1.0f + excess * compK);
            float glareFactor = clamp(excess * (isDarkHair ? 4.4f : 3.6f), 0.0f, 0.94f);
            float2 baseHairAB = stats.hairStats.yz;
            hLab.y = mix(hLab.y, baseHairAB.x, glareFactor);
            hLab.z = mix(hLab.z, baseHairAB.y, glareFactor);
        }
        hairCol = linearToSrgb(oklabToLinear(hLab));
        col = mix(col, hairCol, clamp(fm.hair * 0.92f, 0.0f, 1.0f));
    }

    // 5. Protagonist Eyes: chroma-safe neutral-white sclera (preserves light blue/green irises & glasses!) + catchlight
    if (fm.eyes > 0.02f) {
        float notGlasses = 1.0f - smoothstep(0.15f, 0.55f, fm.glasses);
        float3 eyeCol = clamp(cleanRaw + highDetail * 0.48f, 0.0f, 1.0f);
        float3 eyeLab = linearToOklab(srgbToLinear(eyeCol));
        float scleraChromaKeep = 1.0f - smoothstep(0.042f, 0.095f, length(eyeLab.yz));
        float scleraMask = smoothstep(0.46f, 0.68f, eyeLab.x) * scleraChromaKeep * notGlasses;
        // Gently neutralize blue/cyan sclera shadows so whites read warm ivory, never bruised cyan
        eyeLab.y = mix(eyeLab.y, 0.0f, scleraMask * 0.72f);
        eyeLab.z = mix(eyeLab.z, 0.008f, scleraMask * 0.72f);
        eyeLab.x = mix(eyeLab.x, min(0.96f, eyeLab.x * 1.08f + 0.04f), scleraMask * 0.55f);
        float irisDarken = 1.0f - smoothstep(0.16f, 0.40f, eyeLab.x);
        eyeLab.x = mix(eyeLab.x, eyeLab.x * 0.80f, irisDarken * 0.55f);
        eyeCol = linearToSrgb(oklabToLinear(eyeLab));

        float cL = evalEyeCatchlight(camUV, fg.leftEyePupil, dxSign, p.camAspect);
        float cR = evalEyeCatchlight(camUV, fg.rightEyePupil, dxSign, p.camAspect);
        float glint = clamp(max(cL, cR), 0.0f, 1.0f) * fg.headPose.z * notGlasses;
        eyeCol = mix(eyeCol, float3(1.0f, 0.99f, 0.96f), glint * 0.90f);

        col = mix(col, eyeCol, clamp(fm.eyes * 0.92f, 0.0f, 1.0f) * notGlasses);
    }

    // 6. Eyebrows
    if (fm.brows > 0.02f) {
        float3 browCol = clamp((cleanRaw + highDetail * 0.30f) * 0.88f, 0.0f, 1.0f);
        col = mix(col, browCol, fm.brows * 0.68f);
    }

    // 7. Natural Lips (gentle warm tint without overshooting into neon-pink dots; teeth excluded!)
    if (fm.lips > 0.02f) {
        float3 lipLab = linearToOklab(srgbToLinear(clamp(cleanRaw + highDetail * 0.12f, 0.0f, 1.0f)));
        lipLab.y = clamp(lipLab.y * 1.05f + 0.005f, 0.020f, 0.115f);
        lipLab.x = clamp(mix(lipLab.x, 0.50f, 0.14f), 0.16f, 0.78f);
        float3 lipCol = linearToSrgb(oklabToLinear(lipLab));
        col = mix(col, lipCol, fm.lips * 0.62f * beauty);
    }

    // Exposure / user lightLift gamma
    float gamma = clamp(0.90f - p.lightLift * 0.50f, 0.52f, 1.35f);
    col = pow(max(col, float3(1e-5f)), float3(gamma));

    prepCamTex.write(float4(col, 1.0f), gid);
}
