// Sources/VibeCam/Shaders/InkManga.metal
// (Common.metal prepended automatically by MetalRenderer)

kernel void ink_manga_composite(
    texture2d<float, access::sample> lumaPaintTex   [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> parseA         [[texture(2)]],
    texture2d<float, access::sample> parseB         [[texture(3)]],
    texture2d<float, access::sample> depthNormalTex [[texture(4)]],
    texture2d<float, access::sample> hybridInkTex   [[texture(5)]],
    texture2d<float, access::sample> tensorTex      [[texture(6)]],
    texture2d<float, access::write>  outTex         [[texture(7)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant FaceGeomUniforms&       fg             [[buffer(1)]],
    constant ScenePhotometry&        stats          [[buffer(2)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 px = float2(gid) + 0.5f;
    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = px * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float2 stepMask = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 paperCol, toneInkCol, inkCol;
    switch (p.paletteIndex % 4u) {
        case 0: // Shonen Midnight
            paperCol   = float3(0.94f, 0.95f, 0.98f);
            toneInkCol = float3(0.32f, 0.36f, 0.48f);
            inkCol     = float3(0.045f, 0.050f, 0.095f);
            break;
        case 1: // Seinen Crimson (Warm Ivory Paper + Deep Sumi Ink)
            paperCol   = float3(0.98f, 0.95f, 0.89f);
            toneInkCol = float3(0.42f, 0.36f, 0.32f);
            inkCol     = float3(0.060f, 0.045f, 0.055f);
            break;
        case 2: // Cyber Emerald
            paperCol   = float3(0.93f, 0.97f, 0.90f);
            toneInkCol = float3(0.26f, 0.40f, 0.32f);
            inkCol     = float3(0.040f, 0.085f, 0.065f);
            break;
        default: // Vintage Tankobon
            paperCol   = float3(0.97f, 0.93f, 0.84f);
            toneInkCol = float3(0.46f, 0.37f, 0.29f);
            inkCol     = float3(0.095f, 0.065f, 0.055f);
            break;
    }

    float L = lumaPaintTex.sample(linearClamp, uv).r;
    float4 t = tensorTex.sample(linearClamp, uv);
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    float mask = maskTex.sample(linearClamp, camUV).r;
    float mL = maskTex.sample(linearClamp, camUV + float2(-2.2f * stepMask.x * dxSign, 0.0f)).r;
    float mR = maskTex.sample(linearClamp, camUV + float2( 2.2f * stepMask.x * dxSign, 0.0f)).r;
    float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -2.2f * stepMask.y)).r;
    float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  2.2f * stepMask.y)).r;
    float smoothMask = (mask * 2.0f + mL + mR + mU + mD) / 6.0f;
    float fgMask = (p.roomSplit != 0u) ? smoothstep(0.28f, 0.70f, smoothMask) : 1.0f;
    float silEdge = (p.roomSplit != 0u) ? smoothstep(0.36f, 0.72f, length(float2(mR - mL, mD - mU)) * 1.90f) : 0.0f;

    // Screen-space 3D Normal (analytic head normal + optional DA3 depth)
    float3 N = computeAnalyticFaceNormal(camUV, fg, p);
    float prox = 0.5f;
    float tone = L;
    float3 keyDir = normalize(float3(-0.52f, -0.48f, 0.70f));
    float ndotl = dot(N, keyDir);

    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = normalize(mix(dn.xyz, N, fm.allSkin * 0.40f));
        prox = dn.w;
        ndotl = dot(N, keyDir);
        if (p.depthStrength > 0.01f) {
            tone = clamp(tone + (ndotl - 0.56f) * 0.20f * p.depthStrength * fgMask * (1.0f - fm.skin * 0.65f), 0.0f, 1.0f);
        }
    }

    // Pure Luminous Manga Face Paper + Clean Neck (never crushed into dark cross-hatch mesh!)
    tone = mix(tone, clamp(tone * 0.68f + 0.32f, 0.0f, 1.0f), fm.skin * 0.85f);
    tone = mix(tone, clamp(tone * 0.74f + 0.24f, 0.0f, 1.0f), fm.nose * 0.70f);
    tone = mix(tone, clamp(tone * 0.76f + 0.20f, 0.0f, 1.0f), fm.lips * 0.65f);
    // Gentle manga neck screentone ONLY — keep above deep cross-hatch band!
    float neckTone = clamp(tone * 0.72f + 0.22f, 0.28f, 0.78f);
    tone = mix(tone, neckTone, fm.neck * 0.75f);

    // Adaptive Room White-Point: prevents dim walls from turning solid murky gray while keeping protagonist pop
    float dimRoomLift = (stats.lightingMeta.z > 0.5f) ? clamp((0.52f - stats.wbGainAndSceneL.w) * 0.22f, 0.0f, 0.12f) : 0.0f;
    float bgToneScale = (p.roomSplit != 0u) ? mix(0.84f, 1.0f, fgMask) : 1.0f;
    if (p.hasDepth != 0u && p.roomSplit != 0u) {
        bgToneScale *= mix(0.90f, 1.04f, prox);
    }
    tone = clamp((tone + dimRoomLift * (1.0f - fgMask) - 0.5f) * 1.20f + 0.5f, 0.0f, 1.0f) * bgToneScale;

    float3 col = paperCol;

    // 1. 45° Rotated Cell-Centered Deleter Screentones
    float screenPitch = 4.6f;
    float2 cellUV = halftoneCellCenterUV(px, screenPitch, 0.7071068f, 0.7071068f, invRes);
    float cellL = lumaPaintTex.sample(linearClamp, cellUV).r;
    float cellTone = clamp((cellL + dimRoomLift * (1.0f - fgMask) - 0.5f) * 1.20f + 0.5f, 0.0f, 1.0f) * bgToneScale;
    float toneGuard = clamp(1.0f - fm.skin * 0.86f - fm.eyes * 0.98f - fm.lips * 0.82f - fm.hair * 0.85f, 0.0f, 1.0f);
    // Allow subtle single screentone on neck (clean manga shadow), capped cleanly
    float screenCov = smoothstep(0.68f, 0.22f, cellTone) * toneGuard;
    if (fm.neck > 0.25f) {
        screenCov = max(screenCov, smoothstep(0.62f, 0.26f, neckTone) * fm.neck * 0.55f);
    }
    float screenDot = halftoneCircle(px, screenPitch, 0.7071068f, 0.7071068f, screenCov, 0.45f);
    col = mix(col, toneInkCol, screenDot * 0.80f);

    // 2. Fine Pen Cross-Hatching strictly on Clothes & Deep Room Shadows (NEVER on skin or neck!)
    float hatchFreq = 4.8f;
    float h1 = abs(fract((px.x + px.y) / hatchFreq) - 0.5f);
    float h2 = abs(fract((px.x - px.y) / hatchFreq) - 0.5f);
    float hatchA = 1.0f - smoothstep(0.08f, 0.16f, h1);
    float hatchB = 1.0f - smoothstep(0.08f, 0.16f, h2);

    float hatchGuard = clamp(1.0f - fm.skin * 0.95f - fm.neck * 0.86f - fm.feat * 0.96f - fm.hair * 0.90f, 0.0f, 1.0f);
    float shadowHatch = smoothstep(0.35f, 0.14f, tone) * hatchGuard;
    float deepHatch   = smoothstep(0.20f, 0.07f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchA * shadowHatch * 0.84f);
    col = mix(col, inkCol, hatchB * deepHatch * 0.88f);

    // 3. ALBEDO-ANCHORED MANGA HAIR (Fixes temple white/bald glare completely!)
    //    Dark hair (hairBaseSrgb < 0.30) ALWAYS stays solid rich Sumi black even under harsh lamp glare,
    //    with ONLY crisp thin white flow-aligned gloss needles at the specular ridge!
    //    Light/blonde hair stays bright paper/screentone with fine drawn ink strands!
    if (fm.hair > 0.08f) {
        float hairBaseOkL  = (stats.hairStats.w > 0.20f) ? clamp(stats.hairStats.x, 0.12f, 0.85f) : 0.22f;
        float hairBaseSrgb = pow(hairBaseOkL, 1.364f);
        float isDarkHair   = smoothstep(0.46f, 0.24f, hairBaseSrgb);

        float2 strandNormal = float2(-t.y, t.x);
        float strandCoord = dot(px, strandNormal) * 0.52f;
        float strandWave  = 0.5f + 0.5f * sin(strandCoord + sin(dot(px, t.xy) * 0.07f) * 1.3f);

        // Dark-hair Sumi model: solid black base + narrow crisp angel-ring gloss needles ONLY along upper sheen ridge
        float glossRidge = smoothstep(hairBaseSrgb + 0.08f, hairBaseSrgb + 0.26f, L);
        float thinNeedles = smoothstep(0.76f, 0.94f, strandWave) * glossRidge * 0.78f;
        float sumiInkAmt = clamp(1.0f - thinNeedles, 0.22f, 1.0f);
        float3 darkMangaHair = mix(paperCol, inkCol, sumiInkAmt);

        // Light/blonde-hair model: clean paper + delicate halftone + crisp drawn ink strands
        float lightInk = smoothstep(0.42f, 0.16f, L) * 0.72f
                       + (1.0f - smoothstep(0.14f, 0.28f, abs(fract(strandCoord * 0.18f) - 0.5f))) * smoothstep(0.25f, 0.65f, t.z) * 0.45f;
        float3 lightMangaHair = mix(paperCol, inkCol, clamp(lightInk, 0.0f, 1.0f));

        float3 mangaHair = mix(lightMangaHair, darkMangaHair, isDarkHair);
        col = mix(col, mangaHair, smoothstep(0.15f, 0.58f, fm.hair));
    }

    // 4. Solid Sumi Black Pools in deepest non-skin shadows + crisp manga eyes & brows
    float solidBlack = smoothstep(0.12f, 0.045f, tone) * (1.0f - fm.allSkin * 0.95f) * (1.0f - fm.hair);
    col = mix(col, inkCol, solidBlack);

    if (fm.eyes > 0.15f) {
        float eyeInk = smoothstep(0.36f, 0.16f, L);
        float eyeSparkle = smoothstep(0.76f, 0.90f, L);
        float3 mangaEye = mix(paperCol, inkCol, eyeInk * (1.0f - eyeSparkle));
        col = mix(col, mangaEye, fm.eyes * 0.92f);
    }
    if (fm.brows > 0.20f) {
        float browInk = smoothstep(0.46f, 0.22f, L);
        col = mix(col, inkCol, browInk * fm.brows * 0.85f);
    }

    // 5. Native 720p G-Pen Hybrid Ink (clean silhouette + crisp neural/XDoG contours, ZERO salmon fringe!)
    float gPenInk = hybridInkTex.sample(linearClamp, uv).r;
    float fgInkBoost = (p.roomSplit != 0u) ? mix(0.68f, 1.0f, fgMask) : 1.0f;
    float featInkBoost = mix(1.0f, 1.20f, clamp(fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f));
    float silWeight = (p.hasLineArt != 0u) ? 0.42f : 0.78f;
    float totalInk = clamp(max(gPenInk * fgInkBoost * featInkBoost, silEdge * silWeight) * p.outlineStrength, 0.0f, 1.0f);
    col = mix(col, inkCol, totalInk);

    // Subtle matte manga manuscript paper grain
    float fiber = (hash21(floor(px * 0.5f)) - 0.5f) * (0.018f * (1.0f - fm.skin * 0.72f));
    col = clamp(col + fiber, 0.0f, 1.0f);

    outTex.write(float4(col, 1.0f), gid);
}
