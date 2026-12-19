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
    uint  resetStats;
};

struct FaceGeomUniforms {
    float4 cropRect;      // (u0, v0, uSize, vSize) in raw camera UV space
    float4 leftEyePupil;  // (camU, camV, eyeRadiusU, openness 0..1)
    float4 rightEyePupil; // (camU, camV, eyeRadiusU, openness 0..1)
    float4 faceAnchor;    // (noseU, noseV, faceHalfW, faceHalfH)
    float4 headPose;      // (yawRad, rollRad, landmarkWeight 0..1, reserved)
};

/// Strictly 64 bytes (4 x float4). Computed on GPU once/frame by SceneStatsPrep.metal (0.02 ms),
/// temporally EMA-smoothed in-place (zero CPU readback, zero exposure flicker).
struct ScenePhotometry {
    float4 wbGainAndSceneL; // xyz = Shades-of-Gray AWB RGB gain, w = sceneMeanOkL
    float4 skinStats;       // x = skinMeanOkL, y = skinMeanA, z = skinMeanB, w = skinConfidence (0..1)
    float4 hairStats;       // x = hairBaseOkL (dark-weighted diffuse albedo), y = hairA, z = hairB, w = hairConfidence (0..1)
    float4 lightingMeta;    // x = limeGamma (0.64..1.00; 1.0 in good light), y = noiseFloor (0.005..0.06), z = initialized, w = sceneP85OkL
};

struct FaceMasks {
    float skin;     // Cheeks, forehead, chin, ears (classes 1, 7, 8)
    float nose;     // Nose bridge & tip (class 10)
    float neck;     // Neck (class 14)
    float hair;     // Hair + hat (classes 17, 18)
    float eyes;     // Left & right eyes ONLY (classes 4, 5)
    float brows;    // Eyebrows ONLY (classes 2, 3)
    float lips;     // Upper & lower lips ONLY, excludes teeth/mouth (classes 12, 13)
    float glasses;  // Eyeglasses (class 6)
    float allSkin;  // skin + nose + neck
    float feat;     // eyes + brows + lips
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

inline FaceMasks sampleFaceParseDual(
    texture2d<float, access::sample> parseA,
    texture2d<float, access::sample> parseB,
    float2                           camUV,
    constant FaceGeomUniforms&       fg,
    constant ShaderParams&           p
) {
    FaceMasks m = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    if (p.hasFaceParse == 0u || p.faceParseFade <= 1e-3f || fg.cropRect.z <= 1e-4f || fg.cropRect.w <= 1e-4f) {
        return m;
    }
    float2 pUV = (camUV - fg.cropRect.xy) / fg.cropRect.zw;
    if (pUV.x <= 0.002f || pUV.x >= 0.998f || pUV.y <= 0.002f || pUV.y >= 0.998f) {
        return m;
    }
    float4 a = parseA.sample(linearClamp, pUV) * p.faceParseFade;
    float4 b = parseB.sample(linearClamp, pUV) * p.faceParseFade;
    m.skin    = a.r;
    m.nose    = a.g;
    m.neck    = a.b;
    m.hair    = a.a;
    m.eyes    = b.r;
    m.brows   = b.g;
    m.lips    = b.b;
    m.glasses = b.a;
    m.allSkin = clamp(m.skin + m.nose + m.neck, 0.0f, 1.0f);
    m.feat    = clamp(m.eyes + m.brows + m.lips, 0.0f, 1.0f);
    return m;
}

/// Analytical 3D ellipsoid head normal in screen space (+x right, +y down, +z toward camera).
inline float3 computeAnalyticFaceNormal(
    float2                     camUV,
    constant FaceGeomUniforms& fg,
    constant ShaderParams&     p
) {
    if (fg.headPose.z <= 0.01f || fg.faceAnchor.z <= 1e-3f || fg.faceAnchor.w <= 1e-3f) {
        return float3(0.0f, 0.0f, 1.0f);
    }
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;
    float2 local = float2(
        (camUV.x - fg.faceAnchor.x) * dxSign / max(fg.faceAnchor.z, 0.03f),
        (camUV.y - fg.faceAnchor.y) / max(fg.faceAnchor.w, 0.03f)
    );
    float2 xy = clamp(local * float2(0.86f, 0.72f), -0.92f, 0.92f);
    float nz = sqrt(max(0.08f, 1.0f - dot(xy, xy)));
    return normalize(float3(xy.x, xy.y, nz));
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

inline float3 linearToSrgb(float3 c) {
    return pow(clamp(c, 0.0f, 1.0f), float3(1.0f / 2.2f));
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

inline float3 oklabToLinear(float3 lab) {
    float l_ = lab.x + 0.3963377774f * lab.y + 0.2158037573f * lab.z;
    float m_ = lab.x - 0.1055613458f * lab.y - 0.0638541728f * lab.z;
    float s_ = lab.x - 0.0894841775f * lab.y - 1.2914855480f * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    return float3(
        +4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s
    );
}

inline float3 acesFilm(float3 x) {
    float a = 2.51f;
    float b = 0.03f;
    float c = 2.43f;
    float d = 0.59f;
    float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float2 halftoneCellCenterUV(float2 px, float dotFreq, float ca, float sa, float2 invRes) {
    float2 rotP = float2(ca * px.x - sa * px.y, sa * px.x + ca * px.y);
    float2 cellCenter = floor(rotP / dotFreq) + 0.5f;
    float2 centerPx = float2(ca * cellCenter.x + sa * cellCenter.y,
                            -sa * cellCenter.x + ca * cellCenter.y) * dotFreq;
    return clamp(centerPx * invRes, 0.001f, 0.999f);
}

inline float halftoneCircle(float2 px, float dotFreq, float ca, float sa, float coverage, float maxR) {
    float2 rotP = float2(ca * px.x - sa * px.y, sa * px.x + ca * px.y);
    float2 local = fract(rotP / dotFreq) - 0.5f;
    float r = maxR * sqrt(clamp(coverage, 0.0f, 1.0f));
    float aa = 1.15f / max(dotFreq, 2.0f);
    return 1.0f - smoothstep(r - aa, r + aa, length(local));
}

inline float4 rgbToCmyk(float3 rgb) {
    float k = min(1.0f - rgb.r, min(1.0f - rgb.g, 1.0f - rgb.b));
    float invK = max(1.0f - k, 1e-4f);
    float c = (1.0f - rgb.r - k) / invK;
    float m = (1.0f - rgb.g - k) / invK;
    float y = (1.0f - rgb.b - k) / invK;
    return clamp(float4(c, m, y, k), 0.0f, 1.0f);
}
