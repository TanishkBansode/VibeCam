#include <metal_stdlib>
using namespace metal;

struct BlitOut {
    float4 position [[position]];
    float2 uv;
};

struct AspectUniform {
    float2 scale;
};

// Fullscreen triangle (3 vertices, zero vertex buffers needed)
vertex BlitOut display_vertex(
    uint                    vid    [[vertex_id]],
    constant AspectUniform& aspect [[buffer(0)]]
) {
    float2 pos[3] = {
        float2(-1.0f, -1.0f),
        float2( 3.0f, -1.0f),
        float2(-1.0f,  3.0f)
    };
    float2 uv[3] = {
        float2(0.0f, 1.0f),
        float2(2.0f, 1.0f),
        float2(0.0f, -1.0f)
    };

    BlitOut out;
    out.position = float4(pos[vid], 0.0f, 1.0f);
    // Aspect-fill centering so resizing the VibeCam window never stretches your face
    out.uv = (uv[vid] - 0.5f) * aspect.scale + 0.5f;
    return out;
}

fragment float4 display_fragment(
    BlitOut                          in  [[stage_in]],
    texture2d<float, access::sample> tex [[texture(0)]]
) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    if (in.uv.x < 0.0f || in.uv.x > 1.0f || in.uv.y < 0.0f || in.uv.y > 1.0f) {
        return float4(0.05f, 0.05f, 0.07f, 1.0f);
    }
    return tex.sample(s, in.uv);
}
