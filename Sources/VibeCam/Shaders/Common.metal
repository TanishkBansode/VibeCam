// Sources/VibeCam/Shaders/Common.metal
#include <metal_stdlib>
using namespace metal;

struct ShaderParams {
    uint  paletteIndex;
    uint  mirror;
    uint  roomSplit;
    float pixelSize;
    float ditherStrength;
    float bgDim;
    float outlineStrength;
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
    float portraitBeauty;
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
    float4 lightingMeta;    // x = limeGamma (0.64..1.00; 1.0 in good light), y = noiseFloor (0.005..0.06), z = initialized, w = sceneBrightProxy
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

/// Exact branchless IEC 61966-2-1 sRGB -> linear transform (eliminates -0.059 OKLab crush in dark hair/shadows).
inline float3 srgbToLinear(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * (1.0f / 12.92f);
    float3 hi = pow((c + 0.055f) * (1.0f / 1.055f), float3(2.4f));
    return select(hi, lo, c <= 0.04045f);
}

/// Exact branchless linear -> IEC 61966-2-1 sRGB transform.
inline float3 linearToSrgb(float3 c) {
    c = clamp(c, 0.0f, 1.0f);
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(max(c, float3(1e-8f)), float3(1.0f / 2.4f)) - 0.055f;
    return clamp(select(hi, lo, c <= 0.0031308f), 0.0f, 1.0f);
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

/// Maps a raw pre-LIME OKLab lightness into approximate post-LIME (and optionally post-gamma) lightness
/// so `skinHiKnee`, `shadowLift`, and `evalFgSkinPrior` stay aligned across low-light LIME & `lightLift`.
inline float expectedSkinOkL(float rawOkL, float limeGamma, float lightLift, bool includeExposureGamma) {
    float approxLin = max(rawOkL * rawOkL * rawOkL, 1e-5f);
    float srgb = linearToSrgb(float3(approxLin)).x;
    if (limeGamma < 0.995f) {
        float gain = clamp(pow(max(srgb, 0.16f), limeGamma - 1.0f), 1.0f, 1.95f);
        srgb = clamp(srgb * gain, 0.0f, 1.0f);
    }
    if (includeExposureGamma) {
        float gamma = clamp(0.90f - lightLift * 0.50f, 0.52f, 1.35f);
        srgb = pow(max(srgb, 1e-5f), gamma);
    }
    return linearToOklab(srgbToLinear(float3(srgb))).x;
}

/// Estimates foreground skin likelihood for regions BiSeNet does not label (hands, wrists, lower neck/chest),
/// anchored to the speaker's own measured OKLab skin statistics (`stats.skinStats`) to remain inclusive
/// across Fitzpatrick I-VI while rejecting pale/rose/khaki shirts, neutral walls, and blonde/dark hair.
inline float evalFgSkinPrior(
    float3                    lab,
    float                     fgFactor,
    FaceMasks                 fm,
    constant ScenePhotometry& stats,
    float                     refLOverride
) {
    float nonSkinFeat = clamp(fm.hair + fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f);
    if (fgFactor <= 0.15f || nonSkinFeat > 0.55f) return 0.0f;

    float pixC = length(lab.yz);
    if (pixC < 0.015f) return 0.0f;

    bool statsValid = (stats.lightingMeta.z > 0.5f) && (stats.skinStats.w > 0.25f);
    float refL = clamp(refLOverride, 0.18f, 0.88f);
    float2 refAB = statsValid ? stats.skinStats.yz : float2(0.048f, 0.056f);

    // Standard skin lightness gate (rejects pale shirts > refL + 0.16 and crushed shadows < refL - 0.28).
    // Palms held close to a screen/Edge Light match the speaker's skin hue while sitting +0.22..+0.32 okL
    // brighter (and slightly lower chroma due to highlight roll-off), so gate the extended palm range by
    // BOTH tight chroma distance AND OKLab hue alignment (~16 deg) to reject shirts/walls/phones!
    float lGateBase = smoothstep(refL - 0.28f, refL - 0.16f, lab.x)
                    * (1.0f - smoothstep(refL + 0.06f, refL + 0.16f, lab.x));
    float lGatePalm = smoothstep(refL - 0.28f, refL - 0.16f, lab.x)
                    * (1.0f - smoothstep(min(0.82f, refL + 0.28f), min(0.90f, refL + 0.38f), lab.x));

    // Tighter OKLab chromaticity match rejects khaki/peach/rose cloth while still catching cool-lit hands
    float2 diffAB = lab.yz - refAB;
    float chromaDist = length(diffAB);
    float chromaGate = 1.0f - smoothstep(0.028f, 0.056f, chromaDist);
    float refC = length(refAB);
    float hueDot = (statsValid && refC > 0.015f) ? dot(lab.yz / pixC, refAB / refC) : 0.0f;
    float palmHueGate = smoothstep(0.92f, 0.985f, hueDot);
    float palmChromaTight = statsValid ? (1.0f - smoothstep(0.022f, 0.036f, chromaDist)) * palmHueGate : 0.0f;

    // Block pink/rose cloth across all lightnesses (high a relative to b), not only bright shoulders
    float pinkClothReject = 1.0f - smoothstep(0.010f, 0.026f, lab.y - lab.z * 1.28f);

    // Bounded warm-skin fallback for slightly shaded hands/fingers
    float warmPolarity = smoothstep(0.002f, 0.020f, lab.y)
                       * smoothstep(0.010f, 0.028f, lab.z)
                       * step(lab.y * 0.52f, lab.z)
                       * (1.0f - smoothstep(0.030f, 0.052f, chromaDist));

    float baseMatch = lGateBase * max(chromaGate * smoothstep(0.004f, 0.020f, lab.z), warmPolarity * 0.72f);
    float palmMatch = lGatePalm * palmChromaTight * smoothstep(0.008f, 0.022f, lab.z);
    return fgFactor * (1.0f - nonSkinFeat) * pinkClothReject * max(baseMatch, palmMatch);
}
