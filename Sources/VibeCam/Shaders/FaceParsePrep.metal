// Sources/VibeCam/Shaders/FaceParsePrep.metal
#include <metal_stdlib>
using namespace metal;

struct ParseUniforms {
    uint width;
    uint height;
    uint channels;
    uint channelStride;
    uint rowStride;
    uint dataType;
    uint isArgmaxed;
    uint maxElements;
};

constexpr sampler parseLinear(coord::normalized, address::clamp_to_edge, filter::linear);

inline float readElementSafe(const device uchar* raw, uint idx, uint dataType, uint maxElements) {
    if (idx >= maxElements) return 0.0f;
    float v;
    if (dataType == 0u) {
        v = float(((const device half*)raw)[idx]);
    } else if (dataType == 1u) {
        v = ((const device float*)raw)[idx];
    } else {
        v = float(((const device int*)raw)[idx]);
    }
    // Guard against silent ANE FP16 NaN/Inf poisoning bilinear weights (0.0 * NaN == NaN) or softmax (+Inf - +Inf == NaN)
    return isfinite(v) ? clamp(v, -30.0f, 30.0f) : 0.0f;
}

kernel void face_parse_logits(
    const device uchar*             rawBuf        [[buffer(0)]],
    constant ParseUniforms&         u             [[buffer(1)]],
    texture2d<float, access::write> faceParseTexA [[texture(0)]],
    texture2d<float, access::write> faceParseTexB [[texture(1)]],
    uint2                           gid           [[thread_position_in_grid]]
) {
    uint outW = faceParseTexA.get_width();
    uint outH = faceParseTexA.get_height();
    if (gid.x >= outW || gid.y >= outH) return;

    bool needScale = (u.width != outW) || (u.height != outH);

    // Nearest-neighbor lookup when argmaxed or exact resolution match
    if (u.isArgmaxed != 0u) {
        uint sx = needScale ? min(uint(float(gid.x) * float(u.width) / float(outW)), u.width - 1u) : gid.x;
        uint sy = needScale ? min(uint(float(gid.y) * float(u.height) / float(outH)), u.height - 1u) : gid.y;
        uint pixelOffset = sy * u.rowStride + sx;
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
    float logits[19];
    float maxLogit = -1e9f;

    if (needScale) {
        // Exact PyTorch align_corners=True bilinear upsample (e.g. 64x64 -> 512x512) BEFORE softmax
        float fx = (outW > 1u && u.width > 1u) ? (float(gid.x) * float(u.width - 1u) / float(outW - 1u)) : 0.0f;
        float fy = (outH > 1u && u.height > 1u) ? (float(gid.y) * float(u.height - 1u) / float(outH - 1u)) : 0.0f;
        uint x0 = min(uint(floor(fx)), u.width - 1u);
        uint y0 = min(uint(floor(fy)), u.height - 1u);
        uint x1 = min(x0 + 1u, u.width - 1u);
        uint y1 = min(y0 + 1u, u.height - 1u);
        float tx = fx - float(x0);
        float ty = fy - float(y0);
        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;

        uint o00 = y0 * u.rowStride + x0;
        uint o10 = y0 * u.rowStride + x1;
        uint o01 = y1 * u.rowStride + x0;
        uint o11 = y1 * u.rowStride + x1;

        for (uint c = 0u; c < C; ++c) {
            uint base = c * u.channelStride;
            float v = w00 * readElementSafe(rawBuf, base + o00, u.dataType, u.maxElements)
                    + w10 * readElementSafe(rawBuf, base + o10, u.dataType, u.maxElements)
                    + w01 * readElementSafe(rawBuf, base + o01, u.dataType, u.maxElements)
                    + w11 * readElementSafe(rawBuf, base + o11, u.dataType, u.maxElements);
            logits[c] = v;
            maxLogit = max(maxLogit, v);
        }
    } else {
        uint pixelOffset = gid.y * u.rowStride + gid.x;
        for (uint c = 0u; c < C; ++c) {
            float v = readElementSafe(rawBuf, c * u.channelStride + pixelOffset, u.dataType, u.maxElements);
            logits[c] = v;
            maxLogit = max(maxLogit, v);
        }
    }

    float sumExp = 0.0f;
    float skinS = 0.0f, noseS = 0.0f, neckS = 0.0f, hairS = 0.0f;
    float eyesS = 0.0f, browS = 0.0f, lipsS = 0.0f, glasS = 0.0f;

    for (uint c = 0u; c < C; ++c) {
        float e = exp(clamp(logits[c] - maxLogit, -30.0f, 0.0f));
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

    float invSum = (isfinite(sumExp) && sumExp > 1e-6f) ? (1.0f / sumExp) : 0.0f;
    faceParseTexA.write(float4(skinS, noseS, neckS, hairS) * invSum, gid);
    faceParseTexB.write(float4(eyesS, browS, lipsS, glasS) * invSum, gid);
}

/// Differential Feathering:
///  - Skin/Nose/Neck (TexA.rgb): smooth 3.8px circular feather (seamless beauty/tone blending)
///  - Hair (TexA.a) & Eyes/Brows/Lips/Glasses (TexB): razor-tight 1.4px feather (blocks bright wall bleed!)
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

    float fadeX = smoothstep(0.005f, 0.055f, uv.x) * (1.0f - smoothstep(0.945f, 0.995f, uv.x));
    float fadeY = smoothstep(0.005f, 0.055f, uv.y) * (1.0f - smoothstep(0.945f, 0.995f, uv.y));
    float borderFade = fadeX * fadeY;

    float2 rA1 = invRes * 2.6f;
    float2 rA2 = invRes * 4.0f;
    float4 cA = rawA.sample(parseLinear, uv);
    float3 sumSkin = cA.rgb * 4.0f;
    sumSkin += rawA.sample(parseLinear, uv + float2( rA1.x,  0.0f)).rgb * 2.0f;
    sumSkin += rawA.sample(parseLinear, uv + float2(-rA1.x,  0.0f)).rgb * 2.0f;
    sumSkin += rawA.sample(parseLinear, uv + float2( 0.0f,  rA1.y)).rgb * 2.0f;
    sumSkin += rawA.sample(parseLinear, uv + float2( 0.0f, -rA1.y)).rgb * 2.0f;
    sumSkin += rawA.sample(parseLinear, uv + float2( rA2.x,  rA2.y)).rgb;
    sumSkin += rawA.sample(parseLinear, uv + float2(-rA2.x,  rA2.y)).rgb;
    sumSkin += rawA.sample(parseLinear, uv + float2( rA2.x, -rA2.y)).rgb;
    sumSkin += rawA.sample(parseLinear, uv + float2(-rA2.x, -rA2.y)).rgb;

    // Tight 1.4px feather for Hair + TexB so bright walls never bleed into dark hair edges!
    float2 rB = invRes * 1.4f;
    float hairTight = cA.a * 4.0f;
    hairTight += rawA.sample(parseLinear, uv + float2( rB.x,  0.0f)).a;
    hairTight += rawA.sample(parseLinear, uv + float2(-rB.x,  0.0f)).a;
    hairTight += rawA.sample(parseLinear, uv + float2( 0.0f,  rB.y)).a;
    hairTight += rawA.sample(parseLinear, uv + float2( 0.0f, -rB.y)).a;

    float4 sumB = rawB.sample(parseLinear, uv) * 4.0f;
    sumB += rawB.sample(parseLinear, uv + float2( rB.x,  0.0f));
    sumB += rawB.sample(parseLinear, uv + float2(-rB.x,  0.0f));
    sumB += rawB.sample(parseLinear, uv + float2( 0.0f,  rB.y));
    sumB += rawB.sample(parseLinear, uv + float2( 0.0f, -rB.y));

    smoothA.write(float4(sumSkin * (1.0f / 16.0f), hairTight * (1.0f / 8.0f)) * borderFade, gid);
    smoothB.write((sumB * (1.0f / 8.0f)) * borderFade, gid);
}
