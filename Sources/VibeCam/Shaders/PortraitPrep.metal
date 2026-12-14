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

constant float2 DISK8[8] = {
    float2( 1.000f,  0.000f),
    float2( 0.707f,  0.707f),
    float2( 0.000f,  1.000f),
    float2(-0.707f,  0.707f),
    float2(-1.000f,  0.000f),
    float2(-0.707f, -0.707f),
    float2( 0.000f, -1.000f),
    float2( 0.707f, -0.707f)
};

inline float2 zoomedCamUV(float2 uv, float zoom, uint mirror) {
    float z = max(1.0f, zoom);
    float2 zuv = (uv - 0.5f) / z + 0.5f;
    if (mirror != 0u) zuv.x = 1.0f - zuv.x;
    return clamp(zuv, 0.001f, 0.999f);
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

/// Feathered 5-tap BiSeNet mask lookup: eliminates hard 1px argmax_out seams completely!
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

kernel void portrait_frequency_prep(
    texture2d<float, access::sample> camTex       [[texture(0)]],
    texture2d<float, access::sample> faceParseTex [[texture(1)]],
    texture2d<float, access::write>  prepCamTex   [[texture(2)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant float4&                 cropRect     [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float3 raw = clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f);
    float4 fp = sampleFaceParseSmooth(faceParseTex, camUV, cropRect, p.hasFaceParse);
    float skinP = fp.r;
    float eyeP  = fp.g;

    float3 col = raw;
    float beauty = clamp(p.portraitBeauty, 0.0f, 1.2f);

    if (beauty > 0.01f && (skinP + eyeP) > 0.02f) {
        float z = max(1.0f, p.zoom);
        float2 stepRes = invRes / z;

        float3 lowSum = raw * 1.5f;
        float  lowW   = 1.5f;
        float3 midSum = raw * 2.0f;
        float  midW   = 2.0f;

        float rMid = 3.2f;
        float rLow = 9.0f;

        for (int i = 0; i < 8; ++i) {
            float2 d = DISK8[i];

            float3 sMid = camTex.sample(linearClamp, camUV + d * rMid * stepRes).rgb;
            float3 dm = sMid - raw;
            float wm = exp(-dot(dm, dm) / (2.0f * 0.12f * 0.12f));
            midSum += sMid * wm;
            midW   += wm;

            float2 dRot = float2(d.x * 0.9239f - d.y * 0.3827f, d.x * 0.3827f + d.y * 0.9239f);
            float3 sLow = camTex.sample(linearClamp, camUV + dRot * rLow * stepRes).rgb;
            float3 dl = sLow - raw;
            float wl = exp(-dot(dl, dl) / (2.0f * 0.20f * 0.20f));
            lowSum += sLow * wl;
            lowW   += wl;
        }

        float3 midFreq = midSum / max(midW, 1e-5f);
        float3 lowFreq = lowSum / max(lowW, 1e-5f);

        // Subtle natural Frequency Separation on skin only (keeps real 3D nose bridge & cheek form!)
        if (skinP > 0.02f) {
            float3 blemishBand = midFreq - lowFreq;
            float3 fineBand    = raw - midFreq;

            float lowL = luma(lowFreq);
            // Gentle lighting balance (0.38x) — tames extreme hotspots/shadows without flattening the face
            float targetL = clamp(0.56f + (lowL - 0.50f) * 0.62f, 0.28f, 0.82f);
            float3 equalizedLow = clamp(lowFreq * (targetL / max(lowL, 0.08f)), 0.0f, 1.0f);

            float3 retouched = clamp(
                mix(lowFreq, equalizedLow, 0.42f * beauty) +
                blemishBand * mix(1.0f, 0.62f, beauty) +
                fineBand    * mix(1.0f, 0.48f, beauty),
                0.0f, 1.0f
            );
            col = mix(col, retouched, clamp(skinP, 0.0f, 1.0f));
        }

        // Subtle eye/brow crispness (no hard sticker cutout)
        if (eyeP > 0.02f) {
            float3 eyeSharp = clamp(raw + (raw - midFreq) * 0.28f, 0.0f, 1.0f);
            col = mix(col, eyeSharp, clamp(eyeP * 0.75f, 0.0f, 1.0f));
        }
        // NOTE: Lips intentionally stay 100% natural color (no fake lipstick recolor seam!)
    }

    float gamma = clamp(0.87f - p.lightLift * 0.50f, 0.52f, 1.35f);
    col = pow(max(col, float3(1e-5f)), float3(gamma));

    prepCamTex.write(float4(col, 1.0f), gid);
}
