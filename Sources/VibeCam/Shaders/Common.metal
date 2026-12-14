// Sources/VibeCam/Shaders/Common.metal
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
    float camAspect;
    float faceParseFade;
    uint  hasTemporalPrev;
    uint  pad0;
};

constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

inline float2 aspectCoverScale(uint srcWidth, uint srcHeight, float camAspect) {
    float outAspect = float(srcWidth) / max(float(srcHeight), 1.0f);
    float ca = max(camAspect, 0.1f);
    return (ca < outAspect)
        ? float2(1.0f, ca / outAspect)
        : float2(outAspect / ca, 1.0f);
}

inline float2 zoomedCamUV(float2 uv, constant ShaderParams& p) {
    float z = max(1.0f, p.zoom);
    float2 aScale = aspectCoverScale(p.srcWidth, p.srcHeight, p.camAspect);
    float2 zuv = (uv - 0.5f) * (aScale / z) + 0.5f;
    if (p.mirror != 0u) zuv.x = 1.0f - zuv.x;
    return clamp(zuv, 0.001f, 0.999f);
}

inline float2 camStepPerOutPixel(constant ShaderParams& p) {
    float z = max(1.0f, p.zoom);
    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    return (invRes * aspectCoverScale(p.srcWidth, p.srcHeight, p.camAspect)) / z;
}

/// Single hardware-bilinear lookup on the already-feathered 512x512 faceParseSmoothTex.
inline float4 sampleFaceParse(
    texture2d<float, access::sample> parseSmoothTex,
    float2                           camUV,
    float4                           cropRect,
    constant ShaderParams&           p
) {
    if (p.hasFaceParse == 0u || p.faceParseFade <= 1e-3f || cropRect.z <= 1e-4f || cropRect.w <= 1e-4f) {
        return float4(0.0f);
    }
    float2 pUV = (camUV - cropRect.xy) / cropRect.zw;
    if (pUV.x <= 0.002f || pUV.x >= 0.998f || pUV.y <= 0.002f || pUV.y >= 0.998f) {
        return float4(0.0f);
    }
    return parseSmoothTex.sample(linearClamp, pUV) * p.faceParseFade;
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float2 safeNormalize(float2 v) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : float2(1.0f, 0.0f);
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

inline float3 srgbToLinear(float3 c) {
    return pow(clamp(c, 1e-6f, 1.0f), float3(2.2f));
}

inline float3 linearToOklab(float3 c) {
    float l = 0.4122214708f * c.r + 0.5363325363f * c.g + 0.0514459929f * c.b;
    float m = 0.2119034982f * c.r + 0.6806995451f * c.g + 0.1073969566f * c.b;
    float s = 0.0883024619f * c.r + 0.2817188376f * c.g + 0.6299787005f * c.b;

    float l_ = pow(max(l, 1e-6f), 1.0f / 3.0f);
    float m_ = pow(max(m, 1e-6f), 1.0f / 3.0f);
    float s_ = pow(max(s, 1e-6f), 1.0f / 3.0f);

    return float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}
