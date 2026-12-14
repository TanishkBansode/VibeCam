#include <metal_stdlib>
using namespace metal;

struct ShaderParams {
    uint  mode;
    uint  paletteIndex;
    uint  mirror;
    uint  roomSplit;
    float pixelSize;
    float ditherStrength;
    float bgDim;
    float outlineStrength;
    float rimStrength;
    float halftoneScale;
    float kuwaharaRadius;
    float time;
    uint  srcWidth;
    uint  srcHeight;
    uint  hasDepth;
    uint  hasFaceParse;
    float zoom;
    float lightLift;
    float depthStrength;
    float dispMin;
    float dispMax;
    float inkContrast;
    float portraitBeauty;
    uint  hasLineArt;
};

constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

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

inline float2 zoomedCamUV(float2 uv, float zoom, uint mirror) {
    float z = max(1.0f, zoom);
    float2 zuv = (uv - 0.5f) / z + 0.5f;
    if (mirror != 0u) zuv.x = 1.0f - zuv.x;
    return clamp(zuv, 0.001f, 0.999f);
}

inline float4 sampleFaceParseSmooth(texture2d<float, access::sample> parseTex, float2 camUV, float4 cropRect, uint hasFaceParse) {
    if (hasFaceParse == 0u || cropRect.z <= 1e-4f || cropRect.w <= 1e-4f) return float4(0.0f);
    float2 pUV = (camUV - cropRect.xy) / cropRect.zw;
    if (pUV.x <= 0.005f || pUV.x >= 0.995f || pUV.y <= 0.005f || pUV.y >= 0.995f) return float4(0.0f);
    float fadeX = smoothstep(0.005f, 0.05f, pUV.x) * smoothstep(0.995f, 0.95f, pUV.x);
    float fadeY = smoothstep(0.005f, 0.05f, pUV.y) * smoothstep(0.995f, 0.95f, pUV.y);
    float2 e = float2(4.5f / 512.0f);
    float4 c = parseTex.sample(linearClamp, pUV) * 2.0f;
    c += parseTex.sample(linearClamp, pUV + float2(-e.x,  0.0f));
    c += parseTex.sample(linearClamp, pUV + float2( e.x,  0.0f));
    c += parseTex.sample(linearClamp, pUV + float2( 0.0f, -e.y));
    c += parseTex.sample(linearClamp, pUV + float2( 0.0f,  e.y));
    return (c / 6.0f) * (fadeX * fadeY);
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

/// Phase B Neural InkManga:
/// Real Informative Drawings artist pen lines (eyes, brows, nose, lips, hair, clothes & room)
/// layered cleanly over Japanese manga paper, glossy sumi-black hair, 8x8 Obra Dinn screentone & 45-deg hatching!
kernel void ink_manga_composite(
    texture2d<float, access::sample> paintTex       [[texture(0)]],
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
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float z = max(1.0f, p.zoom);
    float2 stepMask = invRes / z;
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float3 paperCol, midToneCol, inkCol, accentCol;
    switch (p.paletteIndex % 4u) {
        case 0: // Obra Dinn Midnight / Cyber-Manga
            paperCol   = float3(0.90f, 0.92f, 0.97f);
            midToneCol = float3(0.52f, 0.58f, 0.72f);
            inkCol     = float3(0.06f, 0.07f, 0.13f);
            accentCol  = float3(0.38f, 0.72f, 1.00f);
            break;
        case 1: // Vintage Shonen Jump Print (Warm Cream + Sumi Ink + Red Accent)
            paperCol   = float3(0.97f, 0.94f, 0.87f);
            midToneCol = float3(0.76f, 0.69f, 0.61f);
            inkCol     = float3(0.09f, 0.07f, 0.08f);
            accentCol  = float3(0.92f, 0.28f, 0.26f);
            break;
        case 2: // Classic 1-Bit Sage Print
            paperCol   = float3(0.92f, 0.96f, 0.86f);
            midToneCol = float3(0.56f, 0.66f, 0.50f);
            inkCol     = float3(0.05f, 0.10f, 0.08f);
            accentCol  = float3(0.32f, 0.86f, 0.58f);
            break;
        default: // Studio G-Pen Espresso Sketchbook
            paperCol   = float3(0.98f, 0.95f, 0.89f);
            midToneCol = float3(0.74f, 0.65f, 0.55f);
            inkCol     = float3(0.12f, 0.09f, 0.08f);
            accentCol  = float3(0.90f, 0.54f, 0.28f);
            break;
    }

    float3 painted = paintTex.sample(linearClamp, uv).rgb;
    float L = luma(painted);

    float4 fp = sampleFaceParseSmooth(faceParseTex, camUV, cropRect, p.hasFaceParse);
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

    float4 dn = depthNormalTex.sample(linearClamp, uv);
    float3 N = dn.xyz;
    float prox = dn.w;

    float tone = L;
    if (p.hasDepth != 0u && p.depthStrength > 0.01f) {
        float3 keyDir = normalize(float3(-0.52f, -0.48f, 0.70f));
        float ndotl = dot(N, keyDir);
        tone = clamp(tone + (ndotl - 0.56f) * 0.20f * p.depthStrength * fgMask * (1.0f - skinP * 0.65f), 0.0f, 1.0f);
    }

    // Luminous clean manga paper on face skin; let neural line art draw the anatomy!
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

    // Gentle screentone shading: very light on face skin so neural pen lines shine; rich on clothes & room!
    float stippleGuard = clamp(1.0f - skinP * 0.74f - eyeP * 0.88f - lipP * 0.78f, 0.0f, 1.0f);
    float midWeight = smoothstep(0.66f, 0.24f, tone) * stippleGuard;
    float stippleOn = step(bayer, midWeight * 0.80f);
    col = mix(col, midToneCol, stippleOn * 0.54f);

    // 45-degree pen cross-hatching on shirt shadows, neck & room (clean off cheeks!)
    float hatchGuard = clamp(1.0f - skinP * 0.94f - featP * 0.96f, 0.0f, 1.0f);
    float shadowHatch = smoothstep(0.36f, 0.14f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchA * shadowHatch * 0.82f);

    float deepHatch = smoothstep(0.20f, 0.07f, tone) * hatchGuard;
    col = mix(col, inkCol, hatchB * deepHatch * 0.88f);

    // Glossy sumi-black ink strictly on dark hair, pupils & deep crevices
    float blackThresh = mix(0.13f, 0.24f, hairP);
    float solidBlack = smoothstep(blackThresh, 0.045f, tone) * (1.0f - skinP * 0.92f);
    col = mix(col, inkCol, solidBlack);

    // === PHASE B: REAL NEURAL MANGA LINE ART (Informative Drawings CVPR 2022) ===
    float artistInk = 0.0f;
    if (p.hasLineArt != 0u) {
        float rawLine = lineArtTex.sample(linearClamp, camUV).r;
        // Ink slider (0.3..1.4) cleanly tunes pen weight from delicate sketch -> bold Shonen ink!
        float contrastNorm = clamp((p.inkContrast - 0.3f) / 1.1f, 0.0f, 1.0f);
        float lo = mix(0.24f, 0.08f, contrastNorm);
        float hi = lo + 0.32f;
        float lineStrength = smoothstep(lo, hi, rawLine);

        // Crisp expressive pen weight on eyes, eyebrows, nose & mouth; bold clean contours on clothes/room!
        float featureBoost = mix(1.0f, 1.25f, featP);
        // Slightly lighten background room ink (0.72) so you pop forward like the manga protagonist!
        float fgBoost = (p.roomSplit != 0u) ? mix(0.70f, 1.0f, fgMask) : 1.0f;
        artistInk = clamp(lineStrength * featureBoost * fgBoost, 0.0f, 1.0f);
    } else {
        // Fallback DoG only during first 2 seconds while LineArt_512x288 compiles
        float lC = luma(paintTex.sample(linearClamp, uv).rgb);
        float lBlur = (
            luma(paintTex.sample(linearClamp, uv + float2(-1.5f,  0.0f) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2( 1.5f,  0.0f) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2( 0.0f, -1.5f) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2( 0.0f,  1.5f) * invRes).rgb)
        ) * 0.25f;
        artistInk = (1.0f - smoothstep(-0.040f, -0.008f, lC - 0.984f * lBlur)) * max(1.0f - skinP * 0.65f, featP * 0.95f);
    }

    // When neural LineArt is active, trust its hand-inked contours (drop redundant thick cutout border)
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
