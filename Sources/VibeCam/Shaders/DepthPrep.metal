// Sources/VibeCam/Shaders/DepthPrep.metal
// (Common.metal prepended automatically by MetalRenderer)

inline float sampleProximitySafe(texture2d<float, access::sample> rawDepthTex, float2 uv, float dispMin, float dispMax) {
    float linDepth = rawDepthTex.sample(linearClamp, uv).r;
    if (!isfinite(linDepth) || linDepth <= 1e-3f) return 0.5f;
    float disp = 1.0f / linDepth;
    return clamp((disp - dispMin) / max(dispMax - dispMin, 1e-4f), 0.0f, 1.0f);
}

/// Dispatched ONLY when depthResult.valid == true, at 640x360 (4x less VRAM & compute than 720p).
kernel void depth_to_normals(
    texture2d<float, access::sample> rawDepthTex    [[texture(0)]],
    texture2d<float, access::write>  depthNormalTex [[texture(1)]],
    constant ShaderParams&           p              [[buffer(0)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    uint outW = depthNormalTex.get_width();
    uint outH = depthNormalTex.get_height();
    if (gid.x >= outW || gid.y >= outH) return;

    float2 uv = (float2(gid) + 0.5f) / float2(outW, outH);
    float2 camUV = zoomedCamUV(uv, p);

    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;
    float2 stepUV = camStepPerOutPixel(p) * 5.0f;

    float dTL = sampleProximitySafe(rawDepthTex, camUV + float2(-stepUV.x * dxSign, -stepUV.y), p.dispMin, p.dispMax);
    float dTC = sampleProximitySafe(rawDepthTex, camUV + float2(              0.0f, -stepUV.y), p.dispMin, p.dispMax);
    float dTR = sampleProximitySafe(rawDepthTex, camUV + float2( stepUV.x * dxSign, -stepUV.y), p.dispMin, p.dispMax);
    float dML = sampleProximitySafe(rawDepthTex, camUV + float2(-stepUV.x * dxSign,      0.0f), p.dispMin, p.dispMax);
    float dMC = sampleProximitySafe(rawDepthTex, camUV,                                         p.dispMin, p.dispMax);
    float dMR = sampleProximitySafe(rawDepthTex, camUV + float2( stepUV.x * dxSign,      0.0f), p.dispMin, p.dispMax);
    float dBL = sampleProximitySafe(rawDepthTex, camUV + float2(-stepUV.x * dxSign,  stepUV.y), p.dispMin, p.dispMax);
    float dBC = sampleProximitySafe(rawDepthTex, camUV + float2(              0.0f,  stepUV.y), p.dispMin, p.dispMax);
    float dBR = sampleProximitySafe(rawDepthTex, camUV + float2( stepUV.x * dxSign,  stepUV.y), p.dispMin, p.dispMax);

    float ddx = (-dTL - 2.0f * dML - dBL + dTR + 2.0f * dMR + dBR) * 0.125f;
    float ddy = (-dTL - 2.0f * dTC - dTR + dBL + 2.0f * dBC + dBR) * 0.125f;

    float prox = (dMC * 4.0f + dML + dMR + dTC + dBC) * 0.125f;

    // Compensate gradient scale for zoom so 3D facial relief doesn't flatten at 1.8x zoom!
    float normalGain = 7.5f * max(1.0f, p.zoom);
    float3 N = normalize(float3(-ddx * normalGain, -ddy * normalGain, 1.0f));

    depthNormalTex.write(float4(N, prox), gid);
}
