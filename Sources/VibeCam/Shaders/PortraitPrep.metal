// Sources/VibeCam/Shaders/PortraitPrep.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float2 DISK8[8] = {
    float2( 1.000f,  0.000f),
    float2( 0.707f,  0.707f),
    float2( 0.000f,  1.000f),
    float2(-0.707f,  0.707f),
    float2(-1.000f,  0.000f),
    float2(-0.707f, -0.707f),
    float2( 0.000f, -1.000f),
    float2( 0.707f, -0.707f)
};

kernel void portrait_frequency_prep(
    texture2d<float, access::sample> camTex         [[texture(0)]],
    texture2d<float, access::sample> faceParseTex   [[texture(1)]],
    texture2d<float, access::write>  prepCamTex     [[texture(2)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant float4&                 cropRect       [[buffer(1)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float3 raw = clamp(camTex.sample(linearClamp, camUV).rgb, 0.0f, 1.0f);
    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;
    float eyeP  = fp.g;

    float3 col = raw;
    float beauty = clamp(p.portraitBeauty, 0.0f, 1.2f);

    if (beauty > 0.01f && (skinP + eyeP) > 0.02f) {
        float2 stepRes = camStepPerOutPixel(p);

        float3 lowSum = raw * 1.5f;
        float  lowW   = 1.5f;
        float3 midSum = raw * 2.0f;
        float  midW   = 2.0f;

        float rMid = 3.2f;
        float rLow = 9.0f;

        for (int i = 0; i < 8; ++i) {
            float2 d = DISK8[i];

            float3 sMid = camTex.sample(linearClamp, camUV + d * rMid * stepRes).rgb;
            float3 dm = sMid - raw;
            float wm = exp(-dot(dm, dm) / (2.0f * 0.12f * 0.12f));
            midSum += sMid * wm;
            midW   += wm;

            float2 dRot = float2(d.x * 0.9239f - d.y * 0.3827f, d.x * 0.3827f + d.y * 0.9239f);
            float3 sLow = camTex.sample(linearClamp, camUV + dRot * rLow * stepRes).rgb;
            float3 dl = sLow - raw;
            float wl = exp(-dot(dl, dl) / (2.0f * 0.20f * 0.20f));
            lowSum += sLow * wl;
            lowW   += wl;
        }

        float3 midFreq = midSum / max(midW, 1e-5f);
        float3 lowFreq = lowSum / max(lowW, 1e-5f);

        if (skinP > 0.02f) {
            float3 blemishBand = midFreq - lowFreq;
            float3 fineBand    = raw - midFreq;

            float lowL = luma(lowFreq);
            float targetL = clamp(0.56f + (lowL - 0.50f) * 0.62f, 0.28f, 0.82f);
            // Clamp gain <= 1.42x so dark warm nose shadows never clip R channel to yellow!
            float gain = clamp(targetL / max(lowL, 0.08f), 0.72f, 1.42f);
            float3 equalizedLow = clamp(lowFreq * gain, 0.0f, 1.0f);

            float3 retouched = clamp(
                mix(lowFreq, equalizedLow, 0.42f * beauty) +
                blemishBand * mix(1.0f, 0.62f, beauty) +
                fineBand    * mix(1.0f, 0.48f, beauty),
                0.0f, 1.0f
            );
            col = mix(col, retouched, clamp(skinP, 0.0f, 1.0f));
        }

        if (eyeP > 0.02f) {
            float3 eyeSharp = clamp(raw + (raw - midFreq) * 0.28f, 0.0f, 1.0f);
            col = mix(col, eyeSharp, clamp(eyeP * 0.75f, 0.0f, 1.0f));
        }
    }

    float gamma = clamp(0.87f - p.lightLift * 0.50f, 0.52f, 1.35f);
    col = pow(max(col, float3(1e-5f)), float3(gamma));

    prepCamTex.write(float4(col, 1.0f), gid);
}
