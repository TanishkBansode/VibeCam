// Sources/VibeCam/Shaders/FaceParsePrep.metal
#include <metal_stdlib>
using namespace metal;

struct ParseUniforms {
    uint width;
    uint height;
    uint channels;
    uint channelStride;
    uint rowStride;
    uint dataType;     // 0 = Float16, 1 = Float32, 2 = Int32
    uint isArgmaxed;   // 0 = 19-ch logits (softmax), 1 = class index
    uint maxElements;  // Bounds guard against logitsBuffer size
};

constexpr sampler parseLinear(coord::normalized, address::clamp_to_edge, filter::linear);

inline float readElementSafe(const device uchar* raw, uint idx, uint dataType, uint maxElements) {
    if (idx >= maxElements) return 0.0f;
    if (dataType == 0u) {
        return float(((const device half*)raw)[idx]);
    } else if (dataType == 1u) {
        return ((const device float*)raw)[idx];
    } else {
        return float(((const device int*)raw)[idx]);
    }
}

/// Pass 0A-1: Decode BiSeNet 19-class logits/argmax into DUAL 512x512 rgba8Unorm semantic maps:
///   TexA: R = Face Skin + Ears (1,7,8), G = Nose (10), B = Neck (14), A = Hair + Hat (17,18)
///   TexB: R = Eyes ONLY (4,5), G = Eyebrows (2,3), B = Lips ONLY (12,13), A = Glasses (6)
///   Note: Class 11 (inner mouth / teeth) is intentionally excluded from Lips so teeth stay pure!
kernel void face_parse_logits(
    const device uchar*             rawBuf        [[buffer(0)]],
    constant ParseUniforms&         u             [[buffer(1)]],
    texture2d<float, access::write> faceParseTexA [[texture(0)]],
    texture2d<float, access::write> faceParseTexB [[texture(1)]],
    uint2                           gid           [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint pixelOffset = gid.y * u.rowStride + gid.x;

    if (u.isArgmaxed != 0u) {
        int cls = int(round(readElementSafe(rawBuf, pixelOffset, u.dataType, u.maxElements)));
        float skin    = (cls == 1 || cls == 7 || cls == 8) ? 1.0f : 0.0f;
        float nose    = (cls == 10) ? 1.0f : 0.0f;
        float neck    = (cls == 14) ? 1.0f : 0.0f;
        float hair    = (cls == 17 || cls == 18) ? 1.0f : 0.0f;
        float eyes    = (cls == 4 || cls == 5) ? 1.0f : 0.0f;
        float brows   = (cls == 2 || cls == 3) ? 1.0f : 0.0f;
        float lips    = (cls == 12 || cls == 13) ? 1.0f : 0.0f;
        float glasses = (cls == 6) ? 1.0f : 0.0f;
        faceParseTexA.write(float4(skin, nose, neck, hair), gid);
        faceParseTexB.write(float4(eyes, brows, lips, glasses), gid);
        return;
    }

    uint C = min(u.channels, 19u);
    float maxLogit = -1e9f;
    for (uint c = 0u; c < C; ++c) {
        float v = readElementSafe(rawBuf, c * u.channelStride + pixelOffset, u.dataType, u.maxElements);
        maxLogit = max(maxLogit, v);
    }

    float sumExp = 0.0f;
    float skinS = 0.0f, noseS = 0.0f, neckS = 0.0f, hairS = 0.0f;
    float eyesS = 0.0f, browS = 0.0f, lipsS = 0.0f, glasS = 0.0f;

    for (uint c = 0u; c < C; ++c) {
        float v = readElementSafe(rawBuf, c * u.channelStride + pixelOffset, u.dataType, u.maxElements);
        float e = exp(clamp(v - maxLogit, -30.0f, 0.0f));
        sumExp += e;

        if (c == 1u || c == 7u || c == 8u) {
            skinS += e;
        } else if (c == 10u) {
            noseS += e;
        } else if (c == 14u) {
            neckS += e;
        } else if (c == 17u || c == 18u) {
            hairS += e;
        } else if (c == 4u || c == 5u) {
            eyesS += e;
        } else if (c == 2u || c == 3u) {
            browS += e;
        } else if (c == 12u || c == 13u) {
            lipsS += e;
        } else if (c == 6u) {
            glasS += e;
        }
    }

    float invSum = 1.0f / max(sumExp, 1e-6f);
    faceParseTexA.write(float4(skinS, noseS, neckS, hairS) * invSum, gid);
    faceParseTexB.write(float4(eyesS, browS, lipsS, glasS) * invSum, gid);
}

/// Pass 0A-2: Differential Feathering baked ONCE at 512x512 (~0.08 ms).
/// TexA (skin/nose/neck/hair) gets smooth 3.8px feathering;
/// TexB (eyes/brows/lips/glasses) gets razor-tight 1.3px feathering so eye/lip masks never bleed!
kernel void face_parse_feather_dual(
    texture2d<float, access::sample> rawA    [[texture(0)]],
    texture2d<float, access::sample> rawB    [[texture(1)]],
    texture2d<float, access::write>  smoothA [[texture(2)]],
    texture2d<float, access::write>  smoothB [[texture(3)]],
    uint2                            gid     [[thread_position_in_grid]]
) {
    uint w = smoothA.get_width();
    uint h = smoothA.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 invRes = 1.0f / float2(w, h);
    float2 uv = (float2(gid) + 0.5f) * invRes;

    float fadeX = smoothstep(0.005f, 0.055f, uv.x) * smoothstep(0.995f, 0.945f, uv.x);
    float fadeY = smoothstep(0.005f, 0.055f, uv.y) * smoothstep(0.995f, 0.945f, uv.y);
    float borderFade = fadeX * fadeY;

    // Soft 9-tap circular feather for TexA (r = 2.6 / 4.2 px)
    float2 rA1 = invRes * 2.6f;
    float2 rA2 = invRes * 4.2f;
    float4 sumA = rawA.sample(parseLinear, uv) * 4.0f;
    sumA += rawA.sample(parseLinear, uv + float2( rA1.x,  0.0f)) * 2.0f;
    sumA += rawA.sample(parseLinear, uv + float2(-rA1.x,  0.0f)) * 2.0f;
    sumA += rawA.sample(parseLinear, uv + float2( 0.0f,  rA1.y)) * 2.0f;
    sumA += rawA.sample(parseLinear, uv + float2( 0.0f, -rA1.y)) * 2.0f;
    sumA += rawA.sample(parseLinear, uv + float2( rA2.x,  rA2.y));
    sumA += rawA.sample(parseLinear, uv + float2(-rA2.x,  rA2.y));
    sumA += rawA.sample(parseLinear, uv + float2( rA2.x, -rA2.y));
    sumA += rawA.sample(parseLinear, uv + float2(-rA2.x, -rA2.y));
    smoothA.write((sumA * (1.0f / 16.0f)) * borderFade, gid);

    // Razor-tight 5-tap feather for TexB (r = 1.3 px)
    float2 rB = invRes * 1.3f;
    float4 sumB = rawB.sample(parseLinear, uv) * 4.0f;
    sumB += rawB.sample(parseLinear, uv + float2( rB.x,  0.0f));
    sumB += rawB.sample(parseLinear, uv + float2(-rB.x,  0.0f));
    sumB += rawB.sample(parseLinear, uv + float2( 0.0f,  rB.y));
    sumB += rawB.sample(parseLinear, uv + float2( 0.0f, -rB.y));
    smoothB.write((sumB * (1.0f / 8.0f)) * borderFade, gid);
}
