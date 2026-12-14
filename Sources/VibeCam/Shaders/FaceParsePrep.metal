#include <metal_stdlib>
using namespace metal;

struct ParseUniforms {
    uint width;
    uint height;
    uint channels;
    uint channelStride;
    uint rowStride;
    uint dataType;   // 0 = Float16, 1 = Float32, 2 = Int32
    uint isArgmaxed; // 0 = 19-ch logits (softmax), 1 = class index
    uint pad0;
};

inline float readElement(const device uchar* raw, uint idx, uint dataType) {
    if (dataType == 0u) {
        return float(((const device half*)raw)[idx]);
    } else if (dataType == 1u) {
        return ((const device float*)raw)[idx];
    } else {
        return float(((const device int*)raw)[idx]);
    }
}

/// Decodes BiSeNet 19-class logits into smooth anti-aliased semantic probabilities (512x512 rgba16Float):
///   .r = skin(1) + l_ear(7) + r_ear(8) + nose(10) + neck(14)
///   .g = l_brow(2) + r_brow(3) + l_eye(4) + r_eye(5) + eye_g(6)
///   .b = mouth(11) + u_lip(12) + l_lip(13)
///   .a = hair(17)
kernel void face_parse_logits(
    const device uchar*             rawBuf       [[buffer(0)]],
    constant ParseUniforms&         u            [[buffer(1)]],
    texture2d<float, access::write> faceParseTex [[texture(0)]],
    uint2                           gid          [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    uint pixelOffset = gid.y * u.rowStride + gid.x;

    if (u.isArgmaxed != 0u) {
        int cls = int(round(readElement(rawBuf, pixelOffset, u.dataType)));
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
        float v = readElement(rawBuf, c * u.channelStride + pixelOffset, u.dataType);
        maxLogit = max(maxLogit, v);
    }

    float sumExp = 0.0f;
    float skinSum = 0.0f;
    float eyeSum  = 0.0f;
    float lipSum  = 0.0f;
    float hairSum = 0.0f;

    for (uint c = 0u; c < C; ++c) {
        float v = readElement(rawBuf, c * u.channelStride + pixelOffset, u.dataType);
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
