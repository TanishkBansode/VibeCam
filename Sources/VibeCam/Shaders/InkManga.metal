// Sources/VibeCam/Shaders/InkManga.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float BAYER8[64] = {
     0.0f/64.0f, 32.0f/64.0f,  8.0f/64.0f, 40.0f/64.0f,  2.0f/64.0f, 34.0f/64.0f, 10.0f/64.0f, 42.0f/64.0f,
    48.0f/64.0f, 16.0f/64.0f, 56.0f/64.0f, 24.0f/64.0f, 50.0f/64.0f, 18.0f/64.0f, 58.0f/64.0f, 26.0f/64.0f,
    12.0f/64.0f, 44.0f/64.0f,  4.0f/64.0f, 36.0f/64.0f, 14.0f/64.0f, 46.0f/64.0f,  6.0f/64.0f, 38.0f/64.0f,
    60.0f/64.0f, 28.0f/64.0f, 52.0f/64.0f, 20.0f/64.0f, 62.0f/64.0f, 30.0f/64.0f, 54.0f/64.0f, 22.0f/64.0f,
     3.0f/64.0f, 35.0f/64.0f, 11.0f/64.0f, 43.0f/64.0f,  1.0f/64.0f, 33.0f/64.0f,  9.0f/64.0f, 41.0f/64.0f,
    51.0f/64.0f, 19.0f/64.0f, 59.0f/64.0f, 27.0f/64.0f, 49.0f/64.0f, 17.0f/64.0f, 57.0f/64.0f, 25.0f/64.0f,
    15.0f/64.0f, 47.0f/64.0f,  7.0f/64.0f, 39.0f/64.0f, 13.0f/64.0f, 45.0f/64.0f,  5.0f/64.0f, 37.0f/64.0f,
    63.0f/64.0f, 31.0f/64.0f, 55.0f/64.0f, 23.0f/64.0f, 61.0f/64.0f, 29.0f/64.0f, 53.0f/64.0f, 21.0f/64.0f
};

kernel void ink_manga_composite(
    texture2d<float, access::sample> lumaPaintTex   [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> faceParseTex   [[texture(2)]],
    texture2d<float, access::sample> depthNormalTex [[texture(3)]],
    texture2d<float, access::sample> lineArtTex     [[texture(4)]],
    texture2d<float, access::write>  outTex         [[texture(5)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant float4&                 cropRect       [[buffer(1)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float2 stepMask = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 paperCol, midToneCol, inkCol, accentCol;
    switch (p.paletteIndex % 4u) {
        case 0:
            paperCol   = float3(0.90f, 0.92f, 0.97f);
            midToneCol = float3(0.52f, 0.58f, 0.72f);
            inkCol     = float3(0.06f, 0.07f, 0.13f);
            accentCol  = float3(0.38f, 0.72f, 1.00f);
            break;
        case 1:
            paperCol   = float3(0.97f, 0.94f, 0.87f);
            midToneCol = float3(0.76f, 0.69f, 0.61f);
            inkCol     = float3(0.09f, 0.07f, 0.08f);
            accentCol  = float3(0.92f, 0.28f, 0.26f);
            break;
        case 2:
            paperCol   = float3(0.92f, 0.96f, 0.86f);
            midToneCol = float3(0.56f, 0.66f, 0.50f);
            inkCol     = float3(0.05f, 0.10f, 0.08f);
            accentCol  = float3(0.32f, 0.86f, 0.58f);
            break;
        default:
            paperCol   = float3(0.98f, 0.95f, 0.89f);
            midToneCol = float3(0.74f, 0.65f, 0.55f);
            inkCol     = float3(0.12f, 0.09f, 0.08f);
            accentCol  = float3(0.90f, 0.54f, 0.28f);
            break;
    }

    float L = lumaPaintTex.sample(linearClamp, uv).r;

    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;
    float eyeP  = fp.g;
    float lipP  = fp.b;
    float hairP = fp.a;
    float featP = clamp(eyeP + lipP, 0.0f, 1.0f);

    float mask = maskTex.sample(linearClamp, camUV).r;
    float mL = maskTex.sample(linearClamp, camUV + float2(-2.4f * stepMask.x * dxSign, 0.0f)).r;
    float mR = maskTex.sample(linearClamp, camUV + float2( 2.4f * stepMask.x * dxSign, 0.0f)).r;
    float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -2.4f * stepMask.y)).r;
    float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  2.4f * stepMask.y)).r;
    float smoothMask = (mask * 2.0f + mL + mR + mU + mD) / 6.0f;
    float fgMask = (p.roomSplit != 0u) ? smoothstep(0.28f, 0.72f, smoothMask) : 1.0f;
    float silEdge = (p.roomSplit != 0u) ? smoothstep(0.35f, 0.72f, length(float2(mR - mL, mD - mU)) * 1.85f) : 0.0f;

    float3 N = float3(0.0f, 0.0f, 1.0f);
    float prox = 0.5f;
    float tone = L;
    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = dn.xyz;
        prox = dn.w;
        if (p.depthStrength > 0.01f) {
            float3 keyDir = normalize(float3(-0.52f, -0.48f, 0.70f));
            float ndotl = dot(N, keyDir);
            tone = clamp(tone + (ndotl - 0.56f) * 0.20f * p.depthStrength * fgMask * (1.0f - skinP * 0.65f), 0.0f, 1.0f);
        }
    }

    tone = mix(tone, clamp(tone * 0.72f + 0.25f, 0.0f, 1.0f), skinP * 0.80f);
    tone = mix(tone, clamp(tone * 0.78f + 0.20f, 0.0f, 1.0f), lipP * 0.70f);

    float bgToneScale = (p.roomSplit != 0u) ? mix(0.84f, 1.0f, fgMask) : 1.0f;
    if (p.hasDepth != 0u && p.roomSplit != 0u) {
        bgToneScale *= mix(0.90f, 1.04f, prox);
    }
    tone = clamp((tone - 0.5f) * 1.18f + 0.5f, 0.0f, 1.0f) * bgToneScale;

    uint2 dCoord = uint2(gid.x / 2u, gid.y / 2u);
    float bayer = BAYER8[(dCoord.y & 7u) * 8u + (dCoord.x & 7u)];

    float hatchFreq = 5.5f;
    float h1 = abs(fract((float(gid.x) + float(gid.y)) / hatchFreq) - 0.5f);
    float h2 = abs(fract((float(gid.x) - float(gid.y)) / hatchFreq) - 0.5f);
    float hatchA = 1.0f - smoothstep(0.10f, 0.19f, h1);
    float hatchB = 1.0f - smoothstep(0.10f, 0.19f, h2);

    float3 col = paperCol;

    float stippleGuard = clamp(1.0f - skinP * 0.74f - eyeP * 0.88f - lipP * 0.78f, 0.0f, 1.0f);
    float midWeight = smoothstep(0.66f, 0.24f, tone) * stippleGuard;
    float stippleOn = step(bayer, midWeight * 0.80f);
    col = mix(col, midToneCol, stippleOn * 0.54f);

    float hatchGuard = clamp(1.0f - skinP * 0.94f - featP * 0.96f, 0.0f, 1.0f);
    float shadowHatch = smoothstep(0.36f, 0.14f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchA * shadowHatch * 0.82f);

    float deepHatch = smoothstep(0.20f, 0.07f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchB * deepHatch * 0.88f);

    float blackThresh = mix(0.13f, 0.24f, hairP);
    float solidBlack = smoothstep(blackThresh, 0.045f, tone) * (1.0f - skinP * 0.92f);
    col = mix(col, inkCol, solidBlack);

    float artistInk = 0.0f;
    if (p.hasLineArt != 0u) {
        float rawLine = lineArtTex.sample(linearClamp, camUV).r;
        float contrastNorm = clamp((p.inkContrast - 0.3f) / 1.1f, 0.0f, 1.0f);
        float lo = mix(0.24f, 0.08f, contrastNorm);
        float hi = lo + 0.32f;
        float lineStrength = smoothstep(lo, hi, rawLine);

        float featureBoost = mix(1.0f, 1.25f, featP);
        float fgBoost = (p.roomSplit != 0u) ? mix(0.70f, 1.0f, fgMask) : 1.0f;
        artistInk = clamp(lineStrength * featureBoost * fgBoost, 0.0f, 1.0f);
    } else {
        float lBlur = (
            lumaPaintTex.sample(linearClamp, uv + float2(-1.5f,  0.0f) * invRes).r +
            lumaPaintTex.sample(linearClamp, uv + float2( 1.5f,  0.0f) * invRes).r +
            lumaPaintTex.sample(linearClamp, uv + float2( 0.0f, -1.5f) * invRes).r +
            lumaPaintTex.sample(linearClamp, uv + float2( 0.0f,  1.5f) * invRes).r
        ) * 0.25f;
        artistInk = (1.0f - smoothstep(-0.040f, -0.008f, L - 0.984f * lBlur)) * max(1.0f - skinP * 0.65f, featP * 0.95f);
    }

    float silWeight = (p.hasLineArt != 0u) ? 0.0f : 0.72f;
    float totalInk = clamp(max(artistInk, silEdge * silWeight) * p.outlineStrength, 0.0f, 1.0f);
    col = mix(col, inkCol, totalInk);

    if (p.hasDepth != 0u && p.depthStrength > 0.05f && p.rimStrength > 0.05f) {
        float grazing = pow(clamp(1.0f - N.z, 0.0f, 1.0f), 1.9f) * clamp(-N.x, 0.0f, 1.0f);
        float accentMask = smoothstep(0.18f, 0.55f, grazing) * fgMask * (1.0f - totalInk * 0.7f) * (1.0f - skinP * 0.65f);
        col = mix(col, accentCol, accentMask * p.rimStrength * 0.65f);
    }

    float fiber = (hash21(floor(float2(gid) * 0.5f)) - 0.5f) * (0.022f * (1.0f - skinP * 0.65f));
    col = clamp(col + fiber, 0.0f, 1.0f);

    outTex.write(float4(col, 1.0f), gid);
}
