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
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 px = float2(gid) + 0.5f;
    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = px * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float2 stepMask = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 paperCol, toneInkCol, inkCol, accentCol;
    switch (p.paletteIndex % 4u) {
        case 0: // Shonen Midnight (Crisp Cool Jump Print + Electric Blue Rim)
            paperCol   = float3(0.94f, 0.95f, 0.98f);
            toneInkCol = float3(0.32f, 0.36f, 0.48f);
            inkCol     = float3(0.045f, 0.050f, 0.095f);
            accentCol  = float3(0.28f, 0.68f, 1.00f);
            break;
        case 1: // Seinen Crimson (Warm Ivory Paper + Sumi Black + Blood Red Accent)
            paperCol   = float3(0.98f, 0.95f, 0.89f);
            toneInkCol = float3(0.42f, 0.36f, 0.32f);
            inkCol     = float3(0.060f, 0.045f, 0.055f);
            accentCol  = float3(0.92f, 0.20f, 0.22f);
            break;
        case 2: // Cyber Emerald (Mint Manga Stock + Deep Pine Ink + Neon Jade Accent)
            paperCol   = float3(0.93f, 0.97f, 0.90f);
            toneInkCol = float3(0.26f, 0.40f, 0.32f);
            inkCol     = float3(0.040f, 0.085f, 0.065f);
            accentCol  = float3(0.20f, 0.88f, 0.56f);
            break;
        default: // Vintage Tankobon (Aged Warm Cream Paper + Sepia Sumi Ink + Amber Accent)
            paperCol   = float3(0.97f, 0.93f, 0.84f);
            toneInkCol = float3(0.46f, 0.37f, 0.29f);
            inkCol     = float3(0.095f, 0.065f, 0.055f);
            accentCol  = float3(0.92f, 0.50f, 0.18f);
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

    // Hybrid 3D Normal (screen space): Analytic Head Normal + Optional DA3 Depth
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
            tone = clamp(tone + (ndotl - 0.56f) * 0.22f * p.depthStrength * fgMask * (1.0f - fm.skin * 0.60f), 0.0f, 1.0f);
        }
    }

    // Pure Luminous Manga Face Paper: keeps cheeks bright & pristine while allowing crisp nose/chin shadows
    tone = mix(tone, clamp(tone * 0.68f + 0.32f, 0.0f, 1.0f), fm.skin * 0.85f);
    tone = mix(tone, clamp(tone * 0.74f + 0.24f, 0.0f, 1.0f), fm.nose * 0.70f);
    tone = mix(tone, clamp(tone * 0.76f + 0.20f, 0.0f, 1.0f), fm.lips * 0.65f);
    // Subtle anime/manga under-chin neck shadow tone
    tone = mix(tone, tone * 0.76f, fm.neck * 0.55f);

    // Room background gets crisp screentone hierarchy so protagonist jumps off the page
    float bgToneScale = (p.roomSplit != 0u) ? mix(0.80f, 1.0f, fgMask) : 1.0f;
    if (p.hasDepth != 0u && p.roomSplit != 0u) {
        bgToneScale *= mix(0.88f, 1.04f, prox);
    }
    tone = clamp((tone - 0.5f) * 1.24f + 0.5f, 0.0f, 1.0f) * bgToneScale;

    float3 col = paperCol;

    // 1. AUTHENTIC 45° ROTATED CELL-CENTERED DELETER SCREENTONES (replaces blocky Bayer grid!)
    float screenPitch = 4.6f;
    float2 cellUV = halftoneCellCenterUV(px, screenPitch, 0.7071068f, 0.7071068f, invRes);
    float cellL = lumaPaintTex.sample(linearClamp, cellUV).r;
    float cellTone = clamp((cellL - 0.5f) * 1.24f + 0.5f, 0.0f, 1.0f) * bgToneScale;
    // Keep face paper pristine white; allow ultra-delicate screentone ONLY on shadow side of cheeks/neck
    float toneGuard = clamp(1.0f - fm.skin * 0.86f - fm.eyes * 0.98f - fm.lips * 0.82f - fm.hair * 0.75f, 0.0f, 1.0f);
    float screenCov = smoothstep(0.68f, 0.22f, cellTone) * toneGuard;
    float screenDot = halftoneCircle(px, screenPitch, 0.7071068f, 0.7071068f, screenCov, 0.46f);
    col = mix(col, toneInkCol, screenDot * 0.82f);

    // 2. FINE PEN CROSS-HATCHING IN DEEP SHADOWS (Clothes, Room Shadows, Under-Chin Neck)
    float hatchFreq = 4.8f;
    float h1 = abs(fract((px.x + px.y) / hatchFreq) - 0.5f);
    float h2 = abs(fract((px.x - px.y) / hatchFreq) - 0.5f);
    float hatchA = 1.0f - smoothstep(0.08f, 0.16f, h1);
    float hatchB = 1.0f - smoothstep(0.08f, 0.16f, h2);

    float hatchGuard = clamp(1.0f - fm.skin * 0.94f - fm.feat * 0.96f - fm.hair * 0.70f, 0.0f, 1.0f);
    float shadowHatch = smoothstep(0.36f, 0.14f, tone) * hatchGuard;
    float deepHatch   = smoothstep(0.20f, 0.07f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchA * shadowHatch * 0.86f);
    col = mix(col, inkCol, hatchB * deepHatch * 0.90f);

    // 3. ICONIC MANGA HAIR: Sumi Black + Flow-Aligned White "Angel-Ring" Gloss Sheen!
    //    Instead of a muddy gray blob, renders bold glossy black ink with razor-sharp white strand streaks!
    if (fm.hair > 0.08f) {
        float hairDark = smoothstep(0.44f, 0.18f, L);
        // Project pixel along perpendicular of hair strand tangent to carve thin crisp ink strands!
        float2 strandNormal = float2(-t.y, t.x);
        float strandCoord = dot(px, strandNormal) * 0.42f;
        float strandFiber = 0.5f + 0.5f * sin(strandCoord + sin(dot(px, t.xy) * 0.06f) * 1.4f);
        // Gloss sheen band appears in mid-bright highlights of hair!
        float sheenBand = smoothstep(0.24f, 0.42f, L) * smoothstep(0.76f, 0.46f, L);
        float whiteSheen = smoothstep(0.38f, 0.62f, sheenBand * (0.65f + 0.70f * strandFiber));
        float hairInkAmt = clamp(hairDark * (1.0f - whiteSheen * 0.92f), 0.0f, 1.0f);
        float3 mangaHair = mix(paperCol, inkCol, hairInkAmt);
        // Add crisp ink strand lines even inside bright hair highlights
        float brightStrands = (1.0f - smoothstep(0.18f, 0.34f, abs(fract(strandCoord * 0.16f) - 0.5f))) * smoothstep(0.30f, 0.70f, t.z) * (1.0f - whiteSheen);
        mangaHair = mix(mangaHair, inkCol, brightStrands * 0.55f);
        col = mix(col, mangaHair, fm.hair * 0.94f);
    }

    // 4. Solid Sumi Black Pools in deepest non-skin shadows + crisp dark manga eyes & eyebrows!
    float solidBlack = smoothstep(0.12f, 0.045f, tone) * (1.0f - fm.skin * 0.95f) * (1.0f - fm.hair);
    col = mix(col, inkCol, solidBlack);

    // Crisp Manga Eyes: pure white sclera + ink-dark pupil/iris + sparkling catchlight preserved from PortraitPrep!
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

    // 5. NATIVE 720p G-PEN HYBRID INK (Flow-XDoG + Ridge-Thinned Informative Drawings!)
    float4 inkSample = hybridInkTex.sample(linearClamp, uv);
    float gPenInk = inkSample.r;
    float fgInkBoost = (p.roomSplit != 0u) ? mix(0.68f, 1.0f, fgMask) : 1.0f;
    float featInkBoost = mix(1.0f, 1.22f, clamp(fm.eyes + fm.brows + fm.lips + fm.glasses, 0.0f, 1.0f));
    float silWeight = (p.hasLineArt != 0u) ? 0.35f : 0.78f;
    float totalInk = clamp(max(gPenInk * fgInkBoost * featInkBoost, silEdge * silWeight) * p.outlineStrength, 0.0f, 1.0f);
    col = mix(col, inkCol, totalInk);

    // 6. Optional Graphic Color Accent Rim
    if (p.hasDepth != 0u && p.depthStrength > 0.05f && p.rimStrength > 0.05f) {
        float grazing = pow(clamp(1.0f - N.z, 0.0f, 1.0f), 1.8f) * clamp(-N.x, 0.0f, 1.0f);
        float accentMask = smoothstep(0.20f, 0.52f, grazing) * fgMask * (1.0f - totalInk * 0.75f) * (1.0f - fm.skin * 0.72f);
        col = mix(col, accentCol, accentMask * p.rimStrength * 0.72f);
    }

    // Subtle matte manga manuscript paper grain
    float fiber = (hash21(floor(px * 0.5f)) - 0.5f) * (0.018f * (1.0f - fm.skin * 0.72f));
    col = clamp(col + fiber, 0.0f, 1.0f);

    outTex.write(float4(col, 1.0f), gid);
}
