// Sources/VibeCam/Shaders/TemporalSmooth.metal
#include <metal_stdlib>
using namespace metal;

struct TemporalUniforms {
    uint  width;
    uint  height;
    uint  resetHistory;
    float stillAlpha;
};

constexpr sampler tempLinear(coord::normalized, address::clamp_to_edge, filter::linear);

/// Motion-adaptive single-channel temporal EMA:
/// - Small frame-to-frame delta (sensor/CNN jitter) -> heavy smoothing (`stillAlpha`)
/// - Large delta (real head/hand movement)          -> fast lock (`0.90`) -> zero ghosting!
kernel void temporal_smooth_r(
    texture2d<float, access::sample> currTex [[texture(0)]],
    texture2d<float, access::sample> prevTex [[texture(1)]],
    texture2d<float, access::write>  outTex  [[texture(2)]],
    constant TemporalUniforms&       u       [[buffer(0)]],
    uint2                            gid     [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;

    float2 uv = (float2(gid) + 0.5f) / float2(u.width, u.height);
    float curr = currTex.sample(tempLinear, uv).r;

    if (u.resetHistory != 0u) {
        outTex.write(float4(curr, 0.0f, 0.0f, 1.0f), gid);
        return;
    }

    float prev = prevTex.sample(tempLinear, uv).r;
    float diff = abs(curr - prev);
    float alpha = mix(u.stillAlpha, 0.92f, smoothstep(0.03f, 0.16f, diff));
    float smoothed = mix(prev, curr, alpha);
    outTex.write(float4(smoothed, 0.0f, 0.0f, 1.0f), gid);
}
