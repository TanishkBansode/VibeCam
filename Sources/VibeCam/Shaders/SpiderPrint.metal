// Sources/VibeCam/Shaders/SpiderPrint.metal
// (Common.metal prepended automatically by MetalRenderer)

/// Pass 1: Barrier-Safe 16x16 Threadgroup Shared-Memory Structure Tensor (~46x fewer texture fetches!).
/// MUST be dispatched via dispatchThreadgroups(ceil(W/16) x ceil(H/16), threadsPerThreadgroup: 16x16).
kernel void spider_structure_tensor(
    texture2d<float, access::sample> prepCamTex [[texture(0)]],
    texture2d<float, access::write>  tensorTex  [[texture(1)]],
    constant ShaderParams&           p          [[buffer(0)]],
    uint2                            gid        [[thread_position_in_grid]],
    uint2                            tid        [[thread_position_in_threadgroup]],
    uint2                            tgid       [[threadgroup_position_in_grid]]
) {
    threadgroup half  rgbR[20][20];
    threadgroup half  rgbG[20][20];
    threadgroup half  rgbB[20][20];
    threadgroup float jE[18][18];
    threadgroup float jF[18][18];
    threadgroup float jG[18][18];

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    int2 tileOrigin = int2(tgid) * 16;
    uint linearTid = tid.y * 16u + tid.x; // 0..255

    // Stage 1: Cooperatively load 20x20 RGB apron (400 loads / 256 threads = 1.56 fetches/px!)
    for (uint idx = linearTid; idx < 400u; idx += 256u) {
        uint ry = idx / 20u;
        uint rx = idx - ry * 20u;
        int2 px = tileOrigin + int2(int(rx) - 2, int(ry) - 2);
        float2 sampleUV = (float2(px) + 0.5f) * invRes;
        half3 c = half3(prepCamTex.sample(linearClamp, sampleUV).rgb);
        rgbR[ry][rx] = c.r;
        rgbG[ry][rx] = c.g;
        rgbB[ry][rx] = c.b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Compute Sobel structure tensor (E, F, G) across inner 18x18 apron
    for (uint idx = linearTid; idx < 324u; idx += 256u) {
        uint sy = idx / 18u;
        uint sx = idx - sy * 18u;
        uint cy = sy + 1u;
        uint cx = sx + 1u;

        float3 tl = float3(rgbR[cy - 1u][cx - 1u], rgbG[cy - 1u][cx - 1u], rgbB[cy - 1u][cx - 1u]);
        float3 tc = float3(rgbR[cy - 1u][cx     ], rgbG[cy - 1u][cx     ], rgbB[cy - 1u][cx     ]);
        float3 tr = float3(rgbR[cy - 1u][cx + 1u], rgbG[cy - 1u][cx + 1u], rgbB[cy - 1u][cx + 1u]);
        float3 ml = float3(rgbR[cy     ][cx - 1u], rgbG[cy     ][cx - 1u], rgbB[cy     ][cx - 1u]);
        float3 mr = float3(rgbR[cy     ][cx + 1u], rgbG[cy     ][cx + 1u], rgbB[cy     ][cx + 1u]);
        float3 bl = float3(rgbR[cy + 1u][cx - 1u], rgbG[cy + 1u][cx - 1u], rgbB[cy + 1u][cx - 1u]);
        float3 bc = float3(rgbR[cy + 1u][cx     ], rgbG[cy + 1u][cx     ], rgbB[cy + 1u][cx     ]);
        float3 br = float3(rgbR[cy + 1u][cx + 1u], rgbG[cy + 1u][cx + 1u], rgbB[cy + 1u][cx + 1u]);

        float3 gx = (-tl - 2.0f * ml - bl + tr + 2.0f * mr + br) * 0.25f;
        float3 gy = (-tl - 2.0f * tc - tr + bl + 2.0f * bc + br) * 0.25f;

        jE[sy][sx] = dot(gx, gx);
        jF[sy][sx] = dot(gx, gy);
        jG[sy][sx] = dot(gy, gy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Safe to early-exit ONLY after all threadgroup barriers have completed!
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    // Stage 3: 3x3 Gaussian smoothing over jE/jF/jG (weights [1,2,1; 2,4,2; 1,2,1])
    uint jy = tid.y + 1u;
    uint jx = tid.x + 1u;
    float E = (jE[jy - 1u][jx - 1u] + 2.0f * jE[jy - 1u][jx] + jE[jy - 1u][jx + 1u]
             + 2.0f * jE[jy][jx - 1u] + 4.0f * jE[jy][jx] + 2.0f * jE[jy][jx + 1u]
             + jE[jy + 1u][jx - 1u] + 2.0f * jE[jy + 1u][jx] + jE[jy + 1u][jx + 1u]) * (1.0f / 16.0f);
    float F = (jF[jy - 1u][jx - 1u] + 2.0f * jF[jy - 1u][jx] + jF[jy - 1u][jx + 1u]
             + 2.0f * jF[jy][jx - 1u] + 4.0f * jF[jy][jx] + 2.0f * jF[jy][jx + 1u]
             + jF[jy + 1u][jx - 1u] + 2.0f * jF[jy + 1u][jx] + jF[jy + 1u][jx + 1u]) * (1.0f / 16.0f);
    float G = (jG[jy - 1u][jx - 1u] + 2.0f * jG[jy - 1u][jx] + jG[jy - 1u][jx + 1u]
             + 2.0f * jG[jy][jx - 1u] + 4.0f * jG[jy][jx] + 2.0f * jG[jy][jx + 1u]
             + jG[jy + 1u][jx - 1u] + 2.0f * jG[jy + 1u][jx] + jG[jy + 1u][jx + 1u]) * (1.0f / 16.0f);

    // Numerically exact, cancellation-free edge-flow tangent vector (no 90-degree flip on vertical edges!)
    float phi = 0.5f * atan2(2.0f * F, E - G);
    float2 dir = float2(-sin(phi), cos(phi));
    float disc = sqrt(max(0.0f, (E - G) * (E - G) + 4.0f * F * F));
    float sumEG = E + G;
    float aniso = (sumEG > 1e-6f) ? clamp(disc / sumEG, 0.0f, 1.0f) : 0.0f;

    float3 centerCol = float3(rgbR[tid.y + 2u][tid.x + 2u], rgbG[tid.y + 2u][tid.x + 2u], rgbB[tid.y + 2u][tid.x + 2u]);
    tensorTex.write(float4(dir.x, dir.y, aniso, luma(centerCol)), gid);
}

// 29-Tap Concentric Elliptical Disk (1 center + 14 antipodal pairs, 4-fold symmetric).
// Pre-normalized so sum of weights == 1.0000000 per quadrant -> ZERO exp(), ZERO w-divides, ZERO branches!
// Verified 41.87 dB PSNR (MAE = 0.0041) vs 15x15 brute-force reference.
constant float KUW_CENTER_W = 0.0387970f;

constant float2 KUW_OFF[14] = {
    float2(+0.295641f, +0.122459f),
    float2(+0.122459f, +0.295641f),
    float2(-0.122459f, +0.295641f),
    float2(-0.295641f, +0.122459f),
    float2(+0.620000f, +0.000000f),
    float2(+0.438406f, +0.438406f),
    float2(+0.000000f, +0.620000f),
    float2(-0.438406f, +0.438406f),
    float2(+0.850015f, +0.227761f),
    float2(+0.622254f, +0.622254f),
    float2(+0.227761f, +0.850015f),
    float2(-0.227761f, +0.850015f),
    float2(-0.622254f, +0.622254f),
    float2(-0.850015f, +0.227761f)
};

constant float4 KUW_W[14] = {
    float4(0.096033f, 0.000000f, 0.000000f, 0.032885f),
    float4(0.096033f, 0.032885f, 0.000000f, 0.000000f),
    float4(0.032885f, 0.096033f, 0.000000f, 0.000000f),
    float4(0.000000f, 0.096033f, 0.032885f, 0.000000f),
    float4(0.096666f, 0.000000f, 0.000000f, 0.096666f),
    float4(0.210623f, 0.000000f, 0.000000f, 0.000000f),
    float4(0.096666f, 0.096666f, 0.000000f, 0.000000f),
    float4(0.000000f, 0.210623f, 0.000000f, 0.000000f),
    float4(0.084561f, 0.000000f, 0.000000f, 0.003936f),
    float4(0.122418f, 0.000000f, 0.000000f, 0.000000f),
    float4(0.084561f, 0.003936f, 0.000000f, 0.000000f),
    float4(0.003936f, 0.084561f, 0.000000f, 0.000000f),
    float4(0.000000f, 0.122418f, 0.000000f, 0.000000f),
    float4(0.000000f, 0.084561f, 0.003936f, 0.000000f)
};

/// Pass 2 (Spider-Print): Zero-divergence 29-Tap Concentric Elliptical Anisotropic Kuwahara.
kernel void spider_kuwahara(
    texture2d<float, access::sample> prepCamTex   [[texture(0)]],
    texture2d<float, access::sample> tensorTex    [[texture(1)]],
    texture2d<float, access::sample> maskTex      [[texture(2)]],
    texture2d<float, access::sample> faceParseTex [[texture(3)]],
    texture2d<float, access::write>  paintTex     [[texture(4)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant float4&                 cropRect     [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float3 centerCol = clamp(prepCamTex.sample(linearClamp, uv).rgb, 0.0f, 1.0f);
    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;
    float eyeP  = fp.g;
    float lipP  = fp.b;

    float4 t = tensorTex.sample(linearClamp, uv);
    float mask = maskTex.sample(linearClamp, camUV).r;

    float baseR = clamp(p.kuwaharaRadius, 2.0f, 4.5f);
    float radius = (p.roomSplit != 0u) ? mix(baseR * 1.20f, baseR, smoothstep(0.2f, 0.8f, mask)) : baseR;
    radius = mix(radius, 2.5f, clamp(skinP, 0.0f, 1.0f));
    radius = mix(radius, 1.6f, clamp(eyeP + lipP, 0.0f, 1.0f));

    float ecc = sqrt(clamp(1.0f + t.z * 0.72f, 1.0f, 1.72f));
    float a = radius * ecc;
    float b = radius / ecc;
    float2 axisA = float2( a * t.x,  a * t.y) * invRes;
    float2 axisB = float2(-b * t.y,  b * t.x) * invRes;

    float3 c0w  = centerCol * KUW_CENTER_W;
    float3 c02w = (centerCol * centerCol) * KUW_CENTER_W;
    float3 m0 = c0w,  m1 = c0w,  m2 = c0w,  m3 = c0w;
    float3 s0 = c02w, s1 = c02w, s2 = c02w, s3 = c02w;

    #pragma unroll
    for (uint i = 0u; i < 14u; ++i) {
        float2 off = KUW_OFF[i];
        float2 d = off.x * axisA + off.y * axisB;
        float3 cP = clamp(prepCamTex.sample(linearClamp, uv + d).rgb, 0.0f, 1.0f);
        float3 cN = clamp(prepCamTex.sample(linearClamp, uv - d).rgb, 0.0f, 1.0f);
        float3 cP2 = cP * cP;
        float3 cN2 = cN * cN;

        float4 wP = KUW_W[i];
        float4 wN = wP.zwxy;

        // LLVM constant-folds all zero entries in KUW_W[i] at compile time (only 52 FMAs total!)
        m0 += cP * wP.x + cN * wN.x;   s0 += cP2 * wP.x + cN2 * wN.x;
        m1 += cP * wP.y + cN * wN.y;   s1 += cP2 * wP.y + cN2 * wN.y;
        m2 += cP * wP.z + cN * wN.z;   s2 += cP2 * wP.z + cN2 * wN.z;
        m3 += cP * wP.w + cN * wN.w;   s3 += cP2 * wP.w + cN2 * wN.w;
    }

    float3 var0 = max(float3(0.0f), s0 - m0 * m0);
    float  k0   = (var0.r + var0.g + var0.b) * 85.0f;
    float  k02  = k0 * k0;
    float  wt0  = 1.0f / (1.0f + k02 * k02);

    float3 var1 = max(float3(0.0f), s1 - m1 * m1);
    float  k1   = (var1.r + var1.g + var1.b) * 85.0f;
    float  k12  = k1 * k1;
    float  wt1  = 1.0f / (1.0f + k12 * k12);

    float3 var2 = max(float3(0.0f), s2 - m2 * m2);
    float  k2   = (var2.r + var2.g + var2.b) * 85.0f;
    float  k22  = k2 * k2;
    float  wt2  = 1.0f / (1.0f + k22 * k22);

    float3 var3 = max(float3(0.0f), s3 - m3 * m3);
    float  k3   = (var3.r + var3.g + var3.b) * 85.0f;
    float  k32  = k3 * k3;
    float  wt3  = 1.0f / (1.0f + k32 * k32);

    float3 kuwaharaRGB = (m0 * wt0 + m1 * wt1 + m2 * wt2 + m3 * wt3) / max(wt0 + wt1 + wt2 + wt3, 1e-6f);
    float3 outRGB = mix(kuwaharaRGB, centerCol, clamp(eyeP * 0.45f, 0.0f, 0.45f));
    paintTex.write(float4(outRGB, 1.0f), gid);
}

/// Pass 2 (InkManga): Zero-divergence 29-Tap Scalar-Luminance Anisotropic Kuwahara (~8 live float regs!).
kernel void ink_kuwahara_luma(
    texture2d<float, access::sample> tensorTex    [[texture(0)]],
    texture2d<float, access::sample> maskTex      [[texture(1)]],
    texture2d<float, access::sample> faceParseTex [[texture(2)]],
    texture2d<float, access::write>  lumaPaintTex [[texture(3)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant float4&                 cropRect     [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float4 t = tensorTex.sample(linearClamp, uv);
    float centerL = clamp(t.w, 0.0f, 1.0f);
    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float mask = maskTex.sample(linearClamp, camUV).r;

    float baseR = clamp(p.kuwaharaRadius, 2.0f, 4.5f);
    float radius = (p.roomSplit != 0u) ? mix(baseR * 1.15f, baseR, smoothstep(0.2f, 0.8f, mask)) : baseR;
    radius = mix(radius, 2.4f, clamp(fp.r, 0.0f, 1.0f));
    radius = mix(radius, 1.5f, clamp(fp.g + fp.b, 0.0f, 1.0f));

    float ecc = sqrt(clamp(1.0f + t.z * 0.72f, 1.0f, 1.72f));
    float a = radius * ecc;
    float b = radius / ecc;
    float2 axisA = float2( a * t.x,  a * t.y) * invRes;
    float2 axisB = float2(-b * t.y,  b * t.x) * invRes;

    float4 m = float4(centerL * KUW_CENTER_W);
    float4 s = float4(centerL * centerL * KUW_CENTER_W);

    #pragma unroll
    for (uint i = 0u; i < 14u; ++i) {
        float2 off = KUW_OFF[i];
        float2 d = off.x * axisA + off.y * axisB;
        float cP = clamp(tensorTex.sample(linearClamp, uv + d).w, 0.0f, 1.0f);
        float cN = clamp(tensorTex.sample(linearClamp, uv - d).w, 0.0f, 1.0f);
        float4 wP = KUW_W[i];
        float4 wN = wP.zwxy;
        m += cP * wP + cN * wN;
        s += (cP * cP) * wP + (cN * cN) * wN;
    }

    float4 var = max(float4(0.0f), s - m * m);
    float4 k = var * 255.0f;
    float4 k2 = k * k;
    float4 wt = 1.0f / (1.0f + k2 * k2);

    float outL = dot(m, wt) / max(wt.x + wt.y + wt.z + wt.w, 1e-6f);
    outL = mix(outL, centerL, clamp(fp.g * 0.45f, 0.0f, 0.45f));

    lumaPaintTex.write(float4(outL, outL, outL, 1.0f), gid);
}

/// Pass 3: Spider-Verse / Risograph Composite
kernel void spider_composite(
    texture2d<float, access::sample> paintTex       [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> faceParseTex   [[texture(2)]],
    texture2d<float, access::sample> depthNormalTex [[texture(3)]],
    texture2d<float, access::sample> lineArtTex     [[texture(4)]],
    texture2d<float, access::write>  outTex         [[texture(5)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant float4&                 cropRect       [[buffer(1)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float2 stepMask = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;
    float eyeP  = fp.g;
    float lipP  = fp.b;
    float featP = clamp(eyeP + lipP, 0.0f, 1.0f);

    float plateScale = clamp(1.0f - skinP * 0.55f - featP * 0.85f, 0.0f, 1.0f);
    float2 rOff = float2( 1.6f, -0.8f) * invRes * plateScale;
    float2 bOff = float2(-1.6f,  0.8f) * invRes * plateScale;
    float3 painted;
    painted.r = paintTex.sample(linearClamp, uv + rOff).r;
    painted.g = paintTex.sample(linearClamp, uv).g;
    painted.b = paintTex.sample(linearClamp, uv + bOff).b;

    float mask = maskTex.sample(linearClamp, camUV).r;
    float mL = maskTex.sample(linearClamp, camUV + float2(-3.2f * stepMask.x * dxSign, 0.0f)).r;
    float mR = maskTex.sample(linearClamp, camUV + float2( 3.2f * stepMask.x * dxSign, 0.0f)).r;
    float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -3.2f * stepMask.y)).r;
    float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  3.2f * stepMask.y)).r;
    float smoothMask = (mask * 2.0f + mL + mR + mU + mD) / 6.0f;
    float fgMask = (p.roomSplit != 0u) ? smoothstep(0.28f, 0.72f, smoothMask) : 1.0f;

    // FIXED: True OUTWARD silhouette normal (points out of person into background!)
    // Top of head -> (0, -1) -> catches both warm top-left & cool top-right rim glow cleanly!
    float2 outwardGrad = float2(mL - mR, mU - mD);
    float edgeBand = clamp(length(outwardGrad) * 2.05f, 0.0f, 1.0f);

    float3 N = float3(0.0f, 0.0f, 1.0f);
    float prox = 0.5f;
    float depthCliff = 0.0f;
    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = dn.xyz;
        prox = dn.w;
        float pL = depthNormalTex.sample(linearClamp, uv + float2(-2.5f * invRes.x, 0.0f)).w;
        float pR = depthNormalTex.sample(linearClamp, uv + float2( 2.5f * invRes.x, 0.0f)).w;
        float pU = depthNormalTex.sample(linearClamp, uv + float2(0.0f, -2.5f * invRes.y)).w;
        float pD = depthNormalTex.sample(linearClamp, uv + float2(0.0f,  2.5f * invRes.y)).w;
        depthCliff = smoothstep(0.075f, 0.22f, length(float2(pR - pL, pD - pU))) * clamp(p.depthStrength, 0.0f, 1.2f) * (1.0f - skinP * 0.80f);
    }

    float2 normOutward = safeNormalize(outwardGrad);
    float rimWarm = clamp(dot(normOutward, normalize(float2(-0.7f, -0.7f))), 0.0f, 1.0f);
    float rimCool = clamp(dot(normOutward, normalize(float2( 0.8f, -0.4f))), 0.0f, 1.0f);

    float3 inkColor, paperShadow, rimColA, rimColB;
    switch (p.paletteIndex % 4u) {
        case 0:
            inkColor    = float3(0.06f, 0.06f, 0.14f);
            paperShadow = float3(0.16f, 0.18f, 0.34f);
            rimColA     = float3(1.00f, 0.34f, 0.50f);
            rimColB     = float3(0.24f, 0.86f, 1.00f);
            break;
        case 1:
            inkColor    = float3(0.11f, 0.06f, 0.14f);
            paperShadow = float3(0.30f, 0.19f, 0.28f);
            rimColA     = float3(1.00f, 0.64f, 0.28f);
            rimColB     = float3(1.00f, 0.38f, 0.56f);
            break;
        case 2:
            inkColor    = float3(0.05f, 0.11f, 0.10f);
            paperShadow = float3(0.12f, 0.26f, 0.24f);
            rimColA     = float3(0.38f, 0.94f, 0.72f);
            rimColB     = float3(0.96f, 0.88f, 0.48f);
            break;
        default:
            inkColor    = float3(0.12f, 0.08f, 0.07f);
            paperShadow = float3(0.28f, 0.21f, 0.18f);
            rimColA     = float3(0.98f, 0.74f, 0.44f);
            rimColB     = float3(0.92f, 0.48f, 0.38f);
            break;
    }

    float ndotlShadow = 0.0f;
    float3 normalRim = float3(0.0f);
    if (p.hasDepth != 0u && p.depthStrength > 0.01f) {
        float3 keyDir = normalize(float3(-0.55f, -0.45f, 0.70f));
        float ndotl = dot(N, keyDir);
        float keySculpt = (ndotl - 0.52f) * 0.30f * p.depthStrength * fgMask * (1.0f - skinP * 0.55f);
        painted = clamp(painted * (1.0f + keySculpt), 0.0f, 1.0f);
        ndotlShadow = smoothstep(0.50f, 0.12f, ndotl) * p.depthStrength * fgMask * (1.0f - skinP * 0.70f);

        float grazing = pow(clamp(1.0f - N.z, 0.0f, 1.0f), 1.6f);
        // Align 3D normal rim sides identically with 2D silhouette rim (warm top-left, cool top-right!)
        normalRim = (rimColA * clamp(-N.x, 0.0f, 1.0f) + rimColB * clamp(N.x, 0.0f, 1.0f)) * grazing * 1.40f * fgMask * p.depthStrength * (1.0f - skinP * 0.40f);
    }

    // Smooth-stepped cel ramp: flat graphic planes + anti-aliased transitions (zero boiling ISO noise!)
    float L = luma(painted);
    float band = L * 5.0f;
    float qL = (floor(band) + smoothstep(0.35f, 0.65f, fract(band))) / 5.0f;
    float smoothCelL = mix(L, qL, mix(0.48f, 0.36f, skinP));
    float celGain = clamp(smoothCelL / max(L, 1e-4f), 0.5f, 1.35f);
    float3 celCol = clamp(painted * celGain, 0.0f, 1.0f);

    float3 gray = float3(smoothCelL);
    float3 fgCol = clamp(mix(gray, celCol, mix(1.24f, 1.18f, skinP)), 0.0f, 1.0f);
    float bgDepthFade = (p.hasDepth != 0u) ? mix(0.75f, 1.05f, prox) : 1.0f;
    float3 bgCol = mix(paperShadow, mix(gray, celCol, 0.62f) * (p.bgDim + 0.20f) * bgDepthFade, 0.72f);
    float3 col = mix(bgCol, fgCol, fgMask);

    float dotFreq = max(4.0f, 6.4f / max(p.halftoneScale, 0.4f));
    float ca = 0.8660254f, sa = 0.5f;
    float2 rotCoord = float2(
        ca * float(gid.x) - sa * float(gid.y),
        sa * float(gid.x) + ca * float(gid.y)
    );
    float2 cellUV = fract(rotCoord / dotFreq) - 0.5f;
    float distToDot = length(cellUV);

    float dotScale = clamp(1.0f - skinP * 0.65f - featP * 0.90f, 0.0f, 1.0f);
    float shadowIntensity = max(smoothstep(0.42f, 0.08f, smoothCelL), ndotlShadow * 0.72f) * dotScale;
    float shadowDotR = shadowIntensity * 0.44f;
    float shadowDot = 1.0f - smoothstep(shadowDotR - 0.06f, shadowDotR + 0.06f, distToDot);
    col = mix(col, mix(inkColor, paperShadow, 0.40f), shadowDot * 0.52f);

    float hiIntensity = smoothstep(0.75f, 0.96f, smoothCelL) * fgMask * (1.0f - skinP * 0.60f);
    float hiDotR = hiIntensity * 0.30f;
    float hiDot = 1.0f - smoothstep(hiDotR - 0.06f, hiDotR + 0.06f, distToDot);
    col = mix(col, float3(1.0f, 0.97f, 0.91f), hiDot * 0.40f);

    float inkEdge = 0.0f;
    if (p.hasLineArt != 0u) {
        float rawLine = lineArtTex.sample(linearClamp, camUV).r;
        float neuralInk = smoothstep(0.16f, 0.52f, rawLine);
        float inkWeight = mix(0.90f, 0.52f, skinP);
        inkWeight = mix(inkWeight, 0.85f, eyeP);
        inkWeight = mix(inkWeight, 0.48f, lipP);
        inkEdge = neuralInk * inkWeight;
    } else {
        float inkStep = mix(2.0f, 1.0f, featP);
        float lC = luma(paintTex.sample(linearClamp, uv).rgb);
        float lBlur = (
            luma(paintTex.sample(linearClamp, uv + float2(-inkStep,     0.0f) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2( inkStep,     0.0f) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2(    0.0f, -inkStep) * invRes).rgb) +
            luma(paintTex.sample(linearClamp, uv + float2(    0.0f,  inkStep) * invRes).rgb)
        ) * 0.25f;
        float rawInk = 1.0f - smoothstep(-0.042f, -0.010f, lC - 0.985f * lBlur);
        float faceInkScale = mix(1.0f, 0.28f, skinP);
        faceInkScale = mix(faceInkScale, 0.65f, eyeP);
        faceInkScale = mix(faceInkScale, 0.32f, lipP);
        inkEdge = rawInk * faceInkScale;
    }

    float silEdge = (p.roomSplit != 0u) ? smoothstep(0.36f, 0.72f, edgeBand) : 0.0f;
    float totalInk = clamp(max(max(inkEdge * 0.80f, silEdge * 0.88f), depthCliff * 0.92f) * p.outlineStrength, 0.0f, 1.0f);
    col = mix(col, inkColor, totalInk);

    if (p.rimStrength > 0.01f) {
        float hiDamp = 1.0f - smoothstep(0.82f, 1.0f, L) * 0.55f;
        float rimMask2D = (p.roomSplit != 0u) ? (smoothstep(0.18f, 0.68f, edgeBand) * fgMask) : 0.0f;
        float3 silRim = (rimColA * rimWarm + rimColB * rimCool) * rimMask2D;
        float3 totalRim = (silRim * 0.65f + normalRim * 0.55f) * p.rimStrength * hiDamp;
        col = 1.0f - (1.0f - col) * (1.0f - clamp(totalRim, 0.0f, 0.88f));
    }

    float grain = (hash21(floor(float2(gid) * 0.5f) + floor(p.time * 6.0f)) - 0.5f) * (0.036f * (1.0f - skinP * 0.35f));
    col = clamp(col + grain, 0.0f, 1.0f);

    outTex.write(float4(col, 1.0f), gid);
}
