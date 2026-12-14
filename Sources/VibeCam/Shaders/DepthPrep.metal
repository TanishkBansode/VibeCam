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

inline float2 zoomedCamUV(float2 uv, float zoom, uint mirror) {
    float z = max(1.0f, zoom);
    float2 zuv = (uv - 0.5f) / z + 0.5f;
    if (mirror != 0u) zuv.x = 1.0f - zuv.x;
    return clamp(zuv, 0.001f, 0.999f);
}

inline float sampleProximity(texture2d<float, access::sample> rawDepthTex, float2 uv, float dispMin, float dispMax) {
    // DA3-Small outputs positive linear depth (larger = farther) -> invert to disparity (larger = closer)
    float linDepth = max(rawDepthTex.sample(linearClamp, uv).r, 1e-4f);
    float disp = 1.0f / linDepth;
    return clamp((disp - dispMin) / max(dispMax - dispMin, 1e-4f), 0.0f, 1.0f);
}

/// Outputs 1280x720 rgba16Float in zoomed+mirrored output space:
///   .xyz = smooth 3D surface normal (+x right, +y down, +z toward camera)
///   .w   = normalized 3D proximity (1.0 = closest face/hand, 0.0 = back wall)
kernel void depth_to_normals(
    texture2d<float, access::sample> rawDepthTex    [[texture(0)]],
    texture2d<float, access::write>  depthNormalTex [[texture(1)]],
    constant ShaderParams&           p              [[buffer(0)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    if (p.hasDepth == 0u) {
        depthNormalTex.write(float4(0.0f, 0.0f, 1.0f, 0.5f), gid);
        return;
    }

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float z = max(1.0f, p.zoom);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;
    // Wide 5px gradient window produces silky smooth 3D facial & cloth normals (zero facet jitter)
    float2 stepUV = (invRes / z) * 5.0f;

    float dTL = sampleProximity(rawDepthTex, camUV + float2(-stepUV.x * dxSign, -stepUV.y), p.dispMin, p.dispMax);
    float dTC = sampleProximity(rawDepthTex, camUV + float2(              0.0f, -stepUV.y), p.dispMin, p.dispMax);
    float dTR = sampleProximity(rawDepthTex, camUV + float2( stepUV.x * dxSign, -stepUV.y), p.dispMin, p.dispMax);
    float dML = sampleProximity(rawDepthTex, camUV + float2(-stepUV.x * dxSign,      0.0f), p.dispMin, p.dispMax);
    float dMC = sampleProximity(rawDepthTex, camUV,                                         p.dispMin, p.dispMax);
    float dMR = sampleProximity(rawDepthTex, camUV + float2( stepUV.x * dxSign,      0.0f), p.dispMin, p.dispMax);
    float dBL = sampleProximity(rawDepthTex, camUV + float2(-stepUV.x * dxSign,  stepUV.y), p.dispMin, p.dispMax);
    float dBC = sampleProximity(rawDepthTex, camUV + float2(              0.0f,  stepUV.y), p.dispMin, p.dispMax);
    float dBR = sampleProximity(rawDepthTex, camUV + float2( stepUV.x * dxSign,  stepUV.y), p.dispMin, p.dispMax);

    float ddx = (-dTL - 2.0f * dML - dBL + dTR + 2.0f * dMR + dBR) * 0.125f;
    float ddy = (-dTL - 2.0f * dTC - dTR + dBL + 2.0f * dBC + dBR) * 0.125f;

    // Smooth proximity center
    float prox = (dMC * 4.0f + dML + dMR + dTC + dBC) * 0.125f;

    // 3D normal in screen space (+x right, +y down, +z facing camera)
    float normalGain = 7.5f;
    float3 N = normalize(float3(-ddx * normalGain, -ddy * normalGain, 1.0f));

    depthNormalTex.write(float4(N, prox), gid);
}
