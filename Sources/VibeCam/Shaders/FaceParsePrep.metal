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

/// Pass 0A-1: Decode BiSeNet 19-class logits or argmax into 512x512 rgba8Unorm probabilities.
kernel void face_parse_logits(
    const device uchar*             rawBuf       [[buffer(0)]],
    constant ParseUniforms&         u            [[buffer(1)]],
    texture2d<float, access::write> faceParseTex [[texture(0)]],
    uint2                           gid          [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint pixelOffset = gid.y * u.rowStride + gid.x;

    if (u.isArgmaxed != 0u) {
        int cls = int(round(readElementSafe(rawBuf, pixelOffset, u.dataType, u.maxElements)));
        float skin = (cls == 1 || cls == 7 || cls == 8 || cls == 10 || cls == 14) ? 1.0f : 0.0f;
        float eyes = (cls == 2 || cls == 3 || cls == 4 || cls == 5 || cls == 6) ? 1.0f : 0.0f;
        float lips = (cls == 11 || cls == 12 || cls == 13) ? 1.0f : 0.0f;
        float hair = (cls == 17) ? 1.0f : 0.0f;
        faceParseTex.write(float4(skin, eyes, lips, hair), gid);
        return;
    }

    uint C = min(u.channels, 19u);
    float maxLogit = -1e9f;
    for (uint c = 0u; c < C; ++c) {
        float v = readElementSafe(rawBuf, c * u.channelStride + pixelOffset, u.dataType, u.maxElements);
        maxLogit = max(maxLogit, v);
    }

    float sumExp  = 0.0f;
    float skinSum = 0.0f;
    float eyeSum  = 0.0f;
    float lipSum  = 0.0f;
    float hairSum = 0.0f;

    for (uint c = 0u; c < C; ++c) {
        float v = readElementSafe(rawBuf, c * u.channelStride + pixelOffset, u.dataType, u.maxElements);
        float e = exp(clamp(v - maxLogit, -30.0f, 0.0f));
        sumExp += e;

        if (c == 1u || c == 7u || c == 8u || c == 10u || c == 14u) {
            skinSum += e;
        } else if (c == 2u || c == 3u || c == 4u || c == 5u || c == 6u) {
            eyeSum += e;
        } else if (c == 11u || c == 12u || c == 13u) {
            lipSum += e;
        } else if (c == 17u) {
            hairSum += e;
        }
    }

    float invSum = 1.0f / max(sumExp, 1e-6f);
    faceParseTex.write(float4(skinSum * invSum, eyeSum * invSum, lipSum * invSum, hairSum * invSum), gid);
}

/// Pass 0A-2: 9-tap circular feather + smooth crop-border fade baked ONCE at 512x512 (~0.07 ms).
/// Downstream 720p shaders need only ONE hardware-bilinear sample instead of 5!
kernel void face_parse_feather(
    texture2d<float, access::sample> rawParseTex    [[texture(0)]],
    texture2d<float, access::write>  smoothParseTex [[texture(1)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    uint w = smoothParseTex.get_width();
    uint h = smoothParseTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 invRes = 1.0f / float2(w, h);
    float2 uv = (float2(gid) + 0.5f) * invRes;

    float fadeX = smoothstep(0.005f, 0.055f, uv.x) * smoothstep(0.995f, 0.945f, uv.x);
    float fadeY = smoothstep(0.005f, 0.055f, uv.y) * smoothstep(0.995f, 0.945f, uv.y);

    float2 r1 = invRes * 3.0f;
    float2 r2 = invRes * 5.2f;

    float4 sum = rawParseTex.sample(parseLinear, uv) * 4.0f;
    sum += rawParseTex.sample(parseLinear, uv + float2( r1.x,  0.0f)) * 2.0f;
    sum += rawParseTex.sample(parseLinear, uv + float2(-r1.x,  0.0f)) * 2.0f;
    sum += rawParseTex.sample(parseLinear, uv + float2( 0.0f,  r1.y)) * 2.0f;
    sum += rawParseTex.sample(parseLinear, uv + float2( 0.0f, -r1.y)) * 2.0f;
    sum += rawParseTex.sample(parseLinear, uv + float2( r2.x,  r2.y));
    sum += rawParseTex.sample(parseLinear, uv + float2(-r2.x,  r2.y));
    sum += rawParseTex.sample(parseLinear, uv + float2( r2.x, -r2.y));
    sum += rawParseTex.sample(parseLinear, uv + float2(-r2.x, -r2.y));

    smoothParseTex.write((sum * (1.0f / 16.0f)) * (fadeX * fadeY), gid);
}
