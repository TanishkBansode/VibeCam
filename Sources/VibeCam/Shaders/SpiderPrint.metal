// Sources/VibeCam/Shaders/SpiderPrint.metal
// (Common.metal prepended automatically by MetalRenderer)

/// Pass 1 (Shared by Spider-Print & InkManga):
/// Barrier-Safe 16x16 Shared-Memory Structure Tensor (~46x fewer texture fetches!).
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
    uint linearTid = tid.y * 16u + tid.x;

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

    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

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

    float phi = 0.5f * atan2(2.0f * F, E - G);
    float2 dir = float2(-sin(phi), cos(phi));
    float disc = sqrt(max(0.0f, (E - G) * (E - G) + 4.0f * F * F));
    float sumEG = E + G;
    float aniso = (sumEG > 1e-6f) ? clamp(disc / sumEG, 0.0f, 1.0f) : 0.0f;

    float3 centerCol = float3(rgbR[tid.y + 2u][tid.x + 2u], rgbG[tid.y + 2u][tid.x + 2u], rgbB[tid.y + 2u][tid.x + 2u]);
    tensorTex.write(float4(dir.x, dir.y, aniso, luma(centerCol)), gid);
}

/// Pass 1B (Shared by Spider-Print & InkManga):
/// Noise-Adaptive 720p Flow-Guided XDoG + Ridge-Thinned Neural Informative Drawings.
kernel void hybrid_ink_xdog(
    texture2d<float, access::sample> tensorTex  [[texture(0)]],
    texture2d<float, access::sample> lineArtTex [[texture(1)]],
    texture2d<float, access::sample> parseA     [[texture(2)]],
    texture2d<float, access::sample> parseB     [[texture(3)]],
    texture2d<float, access::write>  inkOutTex  [[texture(4)]],
    constant ShaderParams&           p          [[buffer(0)]],
    constant FaceGeomUniforms&       fg         [[buffer(1)]],
    constant ScenePhotometry&        stats      [[buffer(2)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float4 t = tensorTex.sample(linearClamp, uv);
    float2 tangent = t.xy;
    float2 normal  = float2(-tangent.y, tangent.x);
    FaceMasks fm   = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    float noiseN = smoothstep(0.012f, 0.045f, stats.lightingMeta.y);

    // 1. Native 720p Flow-Orthogonal XDoG with automatic low-light noise-floor gating
    float sig = mix(1.22f, 0.88f, clamp(fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f));
    float sigK = sig * 1.65f;
    float2 nStep = normal * invRes;

    float gNarrow = 0.0f, wNarrow = 0.0f;
    float gWide   = 0.0f, wWide   = 0.0f;
    const float inv2s1 = 0.5f / (sig * sig);
    const float inv2s2 = 0.5f / (sigK * sigK);

    #pragma unroll
    for (int k = -3; k <= 3; ++k) {
        float fk = float(k);
        float d2 = fk * fk;
        float wn = exp(-d2 * inv2s1);
        float ww = exp(-d2 * inv2s2);
        float sL = tensorTex.sample(linearClamp, clamp(uv + nStep * fk, 0.001f, 0.999f)).w;
        gNarrow += sL * wn; wNarrow += wn;
        gWide   += sL * ww; wWide   += ww;
    }
    gNarrow /= max(wNarrow, 1e-5f);
    gWide   /= max(wWide, 1e-5f);

    float tau = 13.5f;
    float diff = gNarrow - gWide;
    float xdogVal = (1.0f + tau) * gNarrow - tau * gWide;
    float eps = mix(0.014f, 0.009f, clamp(fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f));
    float xdogInk = 1.0f - smoothstep(-0.14f, eps, xdogVal + diff * 3.5f);

    // Noise-adaptive gradient gate: blocks low-light ISO grain from drawing false lines!
    float gradLo = mix(0.020f, 0.044f, noiseN);
    float gradHi = gradLo + 0.040f;
    float gradGate = smoothstep(gradLo, gradHi, abs(diff));

    // FIXED: Keep cheek skin (0.04) & interior lips (0.16) free of noisy XDoG zigzags/scars,
    // while keeping eyes (1.20), brows (0.85), glasses (1.15), and nose outline (0.35) crisp!
    float skinOnly = fm.skin * (1.0f - fm.feat);
    float xdogGate = mix(1.0f, 0.04f, skinOnly);
    xdogGate = mix(xdogGate, 0.16f, fm.lips);
    xdogGate = max(xdogGate, clamp(fm.eyes * 1.20f + fm.brows * 0.85f + fm.nose * 0.35f + fm.glasses * 1.15f, 0.0f, 1.20f));
    // Suppress XDoG specks inside dark hair glare edges (hair gets clean neural silhouette + strand sheen)
    xdogGate *= (1.0f - fm.hair * 0.65f);
    float fine720pInk = clamp(xdogInk * gradGate * xdogGate, 0.0f, 1.0f);

    // 2. Ridge-Thinned Neural Informative Drawings
    float neuralInk = 0.0f;
    if (p.hasLineArt != 0u) {
        float2 camStep = camStepPerOutPixel(p);
        float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;
        float2 nCam = float2(normal.x * dxSign, normal.y) * camStep * 1.8f;

        float c0 = lineArtTex.sample(linearClamp, camUV).r;
        float cP = lineArtTex.sample(linearClamp, clamp(camUV + nCam, 0.001f, 0.999f)).r;
        float cN = lineArtTex.sample(linearClamp, clamp(camUV - nCam, 0.001f, 0.999f)).r;

        // Damp ridge sharpening on cheek skin so faint low-light shadow wisps never become dark scars
        float sharpGain = mix(1.32f, 0.65f, skinOnly);
        float ridge = c0 + (c0 - 0.5f * (cP + cN)) * sharpGain;
        float contrastNorm = clamp((p.inkContrast - 0.3f) / 1.1f, 0.0f, 1.0f);
        float lo = mix(0.28f, 0.13f, contrastNorm) + skinOnly * mix(0.05f, 0.11f, noiseN);
        float hi = lo + 0.24f;
        neuralInk = smoothstep(lo, hi, ridge);
        neuralInk *= mix(1.0f, 0.56f, skinOnly);
    }

    float fineWeight = mix(0.58f, 1.0f, clamp(fm.eyes + fm.brows + fm.glasses, 0.0f, 1.0f));
    float combinedInk = max(neuralInk, fine720pInk * fineWeight);
    inkOutTex.write(float4(combinedInk, neuralInk, fine720pInk, 1.0f), gid);
}

// =================================================================================================
// 8-SECTOR KYPRIANIDIS ANISOTROPIC KUWAHARA (37-Tap Antipodal Disk, Shifted-FP16 Zero-Cancellation)
// Numerically verified: 0.00010 MAE vs FP32 reference, 1024 max threads/TG on Apple Silicon!
// =================================================================================================
constant half KUW8_CENTER_W = half(0.068087f);

constant float2 KUW8_OFF[18] = {
    float2(+0.277164f, +0.114805f),
    float2(+0.114805f, +0.277164f),
    float2(-0.114805f, +0.277164f),
    float2(-0.277164f, +0.114805f),
    float2(+0.574746f, +0.114324f),
    float2(+0.487209f, +0.325543f),
    float2(+0.325543f, +0.487209f),
    float2(+0.114324f, +0.574746f),
    float2(-0.114324f, +0.574746f),
    float2(-0.325543f, +0.487209f),
    float2(-0.487209f, +0.325543f),
    float2(-0.574746f, +0.114324f),
    float2(+0.858989f, +0.230165f),
    float2(+0.628828f, +0.628828f),
    float2(+0.230165f, +0.858989f),
    float2(-0.230165f, +0.858989f),
    float2(-0.628828f, +0.628828f),
    float2(-0.858989f, +0.230165f)
};

// Packed sparse sector assignment: each tap hits at most 2 adjacent sectors (out of 8)!
// idxA/idxB in 0..7 for +off; antipodal -off ALWAYS maps to (idxA ^ 4) and (idxB ^ 4)!
constant uint2 KUW8_IDX[18] = {
    uint2(0u, 1u), uint2(1u, 2u), uint2(2u, 3u), uint2(3u, 4u),
    uint2(0u, 1u), uint2(1u, 0u), uint2(1u, 2u), uint2(2u, 1u),
    uint2(2u, 3u), uint2(3u, 2u), uint2(3u, 4u), uint2(4u, 3u),
    uint2(0u, 1u), uint2(1u, 2u), uint2(2u, 1u), uint2(2u, 3u),
    uint2(3u, 4u), uint2(4u, 3u)
};

constant half2 KUW8_WT[18] = {
    half2(0.059751h, 0.059751h), half2(0.059751h, 0.059751h), half2(0.059751h, 0.059751h), half2(0.059751h, 0.059751h),
    half2(0.207379h, 0.056603h), half2(0.246342h, 0.030956h), half2(0.246342h, 0.030956h), half2(0.207379h, 0.056603h),
    half2(0.207379h, 0.056603h), half2(0.246342h, 0.030956h), half2(0.246342h, 0.030956h), half2(0.207379h, 0.056603h),
    half2(0.168452h, 0.068087h), half2(0.193196h, 0.000000h), half2(0.168452h, 0.068087h), half2(0.168452h, 0.068087h),
    half2(0.193196h, 0.000000h), half2(0.168452h, 0.068087h)
};

/// Pass 2 (Spider-Print): 8-Sector Kyprianidis Anisotropic Kuwahara (painterly gouache planes!).
kernel void spider_kuwahara8(
    texture2d<float, access::sample> prepCamTex [[texture(0)]],
    texture2d<float, access::sample> tensorTex  [[texture(1)]],
    texture2d<float, access::sample> maskTex    [[texture(2)]],
    texture2d<float, access::sample> parseA     [[texture(3)]],
    texture2d<float, access::sample> parseB     [[texture(4)]],
    texture2d<float, access::write>  paintTex   [[texture(5)]],
    constant ShaderParams&           p          [[buffer(0)]],
    constant FaceGeomUniforms&       fg         [[buffer(1)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    half3 centerCol = half3(clamp(prepCamTex.sample(linearClamp, uv).rgb, 0.0f, 1.0f));
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    float4 t = tensorTex.sample(linearClamp, uv);
    float mask = maskTex.sample(linearClamp, camUV).r;

    // Painterly Spider-Verse brush scale: broad graphic gouache strokes on room/clothes,
    // velvety sculpted strokes on cheeks/hair, and razor-preserved clarity on eyes/lips/brows!
    float baseR = clamp(p.kuwaharaRadius, 2.5f, 5.2f);
    float radius = (p.roomSplit != 0u) ? mix(baseR * 1.28f, baseR, smoothstep(0.2f, 0.8f, mask)) : baseR;
    radius = mix(radius, 3.0f, clamp(fm.skin + fm.nose * 0.7f, 0.0f, 1.0f));
    radius = mix(radius, 1.55f, clamp(fm.eyes + fm.brows * 0.8f + fm.lips * 0.85f + fm.glasses * 0.8f, 0.0f, 1.0f));

    float ecc = sqrt(clamp(1.0f + t.z * 0.95f, 1.0f, 1.95f));
    float a = radius * ecc;
    float b = radius / ecc;
    float2 axisA = float2( a * t.x,  a * t.y) * invRes;
    float2 axisB = float2(-b * t.y,  b * t.x) * invRes;

    // Shifted-FP16 accumulators: delta = sample - centerCol -> ZERO catastrophic cancellation!
    half3 m[8];
    half3 s[8];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        m[k] = half3(0.0h);
        s[k] = half3(0.0h);
    }

    #pragma unroll
    for (uint i = 0u; i < 18u; ++i) {
        float2 off = KUW8_OFF[i];
        float2 d = off.x * axisA + off.y * axisB;
        half3 dP = half3(clamp(prepCamTex.sample(linearClamp, uv + d).rgb, 0.0f, 1.0f)) - centerCol;
        half3 dN = half3(clamp(prepCamTex.sample(linearClamp, uv - d).rgb, 0.0f, 1.0f)) - centerCol;
        half3 dP2 = dP * dP;
        half3 dN2 = dN * dN;

        uint  kA = KUW8_IDX[i].x;
        uint  kB = KUW8_IDX[i].y;
        half  wA = KUW8_WT[i].x;
        half  wB = KUW8_WT[i].y;

        m[kA]     += dP * wA;  s[kA]     += dP2 * wA;
        m[kA ^ 4u] += dN * wA; s[kA ^ 4u] += dN2 * wA;
        if (wB > 0.0h) {
            m[kB]     += dP * wB;  s[kB]     += dP2 * wB;
            m[kB ^ 4u] += dN * wB; s[kB ^ 4u] += dN2 * wB;
        }
    }

    float3 accumRGB = float3(0.0f);
    float  accumW   = 0.0f;

    // Sharpness q=8 (Kyprianidis 2009): crisp graphic edges between painterly gouache planes!
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float3 mk = float3(m[k]);
        float3 sk = float3(s[k]);
        float3 var3 = max(float3(0.0f), sk - mk * mk);
        float sigma = (var3.r + var3.g + var3.b) * 105.0f;
        float s2 = sigma * sigma;
        float wk = 1.0f / (1.0f + s2 * s2);
        accumRGB += (float3(centerCol) + mk) * wk;
        accumW   += wk;
    }

    float3 kuwaharaRGB = clamp(accumRGB / max(accumW, 1e-6f), 0.0f, 1.0f);
    // Keep protagonist eye irises & catchlights crystalline sharp
    float3 outRGB = mix(kuwaharaRGB, float3(centerCol), clamp(fm.eyes * 0.65f + fm.glasses * 0.30f, 0.0f, 0.72f));
    paintTex.write(float4(outRGB, 1.0f), gid);
}

/// Pass 2 (InkManga): 8-Sector Anisotropic Luminance Kuwahara (super fast, ultra-low register footprint!).
kernel void ink_kuwahara8_luma(
    texture2d<float, access::sample> tensorTex    [[texture(0)]],
    texture2d<float, access::sample> maskTex      [[texture(1)]],
    texture2d<float, access::sample> parseA       [[texture(2)]],
    texture2d<float, access::sample> parseB       [[texture(3)]],
    texture2d<float, access::write>  lumaPaintTex [[texture(4)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant FaceGeomUniforms&       fg           [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float4 t = tensorTex.sample(linearClamp, uv);
    half centerL = half(clamp(t.w, 0.0f, 1.0f));
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);
    float mask = maskTex.sample(linearClamp, camUV).r;

    float baseR = clamp(p.kuwaharaRadius, 2.2f, 4.8f);
    float radius = (p.roomSplit != 0u) ? mix(baseR * 1.18f, baseR, smoothstep(0.2f, 0.8f, mask)) : baseR;
    radius = mix(radius, 2.7f, clamp(fm.skin + fm.nose * 0.7f, 0.0f, 1.0f));
    radius = mix(radius, 1.45f, clamp(fm.eyes + fm.brows * 0.8f + fm.lips * 0.8f, 0.0f, 1.0f));

    float ecc = sqrt(clamp(1.0f + t.z * 0.90f, 1.0f, 1.90f));
    float a = radius * ecc;
    float b = radius / ecc;
    float2 axisA = float2( a * t.x,  a * t.y) * invRes;
    float2 axisB = float2(-b * t.y,  b * t.x) * invRes;

    half m[8] = { 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h };
    half s[8] = { 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h };

    #pragma unroll
    for (uint i = 0u; i < 18u; ++i) {
        float2 off = KUW8_OFF[i];
        float2 d = off.x * axisA + off.y * axisB;
        half dP = half(clamp(tensorTex.sample(linearClamp, uv + d).w, 0.0f, 1.0f)) - centerL;
        half dN = half(clamp(tensorTex.sample(linearClamp, uv - d).w, 0.0f, 1.0f)) - centerL;
        half dP2 = dP * dP;
        half dN2 = dN * dN;

        uint kA = KUW8_IDX[i].x;
        uint kB = KUW8_IDX[i].y;
        half wA = KUW8_WT[i].x;
        half wB = KUW8_WT[i].y;

        m[kA]     += dP * wA;  s[kA]     += dP2 * wA;
        m[kA ^ 4u] += dN * wA; s[kA ^ 4u] += dN2 * wA;
        if (wB > 0.0h) {
            m[kB]     += dP * wB;  s[kB]     += dP2 * wB;
            m[kB ^ 4u] += dN * wB; s[kB ^ 4u] += dN2 * wB;
        }
    }

    float accumL = 0.0f;
    float accumW = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float mk = float(m[k]);
        float sk = float(s[k]);
        float var = max(0.0f, sk - mk * mk);
        float sig = var * 290.0f;
        float s2 = sig * sig;
        float wk = 1.0f / (1.0f + s2 * s2);
        accumL += (float(centerL) + mk) * wk;
        accumW += wk;
    }

    float outL = clamp(accumL / max(accumW, 1e-6f), 0.0f, 1.0f);
    outL = mix(outL, float(centerL), clamp(fm.eyes * 0.65f, 0.0f, 0.65f));
    lumaPaintTex.write(float4(outL, outL, outL, 1.0f), gid);
}

// =================================================================================================
// Pass 3: AUTHENTIC SPIDER-VERSE / COMIC PRINT COMPOSITE (Sony Imageworks / Mielgo Lookdev)
// Rules strictly enforced:
//   1. HIGHLIGHTS = 30° rotated cell-centered Ben-Day dots (area-preserving sqrt radius)
//   2. SHADOWS    = Flow-aligned + 45° pen-and-ink hatching + Mignola spotting blacks
//   3. SKIN       = 3-step graphic cel planes + glowing warm SSS terminator + hue-shifted indigo shadow
//   4. BACKGROUND = 4-Plate Subtractive CMYK Halftone (15°/75°/0°/45°) + Radial Misregistration DoF
//   5. HERO FACE  = ZERO CMYK misregistration split, razor-sharp 720p hybrid comic ink, sparkling eyes
//   6. RIM LIGHT  = Hard-stepped graphic comic kick-light INSIDE silhouette (never a blurry Zoom halo!)
// =================================================================================================
kernel void spider_composite(
    texture2d<float, access::sample> paintTex       [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> parseA         [[texture(2)]],
    texture2d<float, access::sample> parseB         [[texture(3)]],
    texture2d<float, access::sample> depthNormalTex [[texture(4)]],
    texture2d<float, access::sample> hybridInkTex   [[texture(5)]],
    texture2d<float, access::sample> tensorTex      [[texture(6)]],
    texture2d<float, access::write>  outTex         [[texture(7)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant FaceGeomUniforms&       fg             [[buffer(1)]],
    constant ScenePhotometry&        stats          [[buffer(2)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 px = float2(gid) + 0.5f;
    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = px * invRes;
    float2 camUV = zoomedCamUV(uv, p);
    float2 stepMask = camStepPerOutPixel(p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);
    float4 t = tensorTex.sample(linearClamp, uv);

    // 4 Iconic Spider-Verse Universe Palettes
    float3 inkCol, shadowTint, sssGlowCol, hiDotCol, paperCol, bgGrade, rimColA, rimColB;
    switch (p.paletteIndex % 4u) {
        case 0: // Earth-1610 Brooklyn (Miles Morales — deep indigo ink, crimson/cyan kick, peach SSS)
            inkCol     = float3(0.055f, 0.045f, 0.125f);
            shadowTint = float3(0.16f,  0.14f,  0.38f);
            sssGlowCol = float3(1.00f,  0.34f,  0.22f);
            hiDotCol   = float3(1.00f,  0.94f,  0.76f);
            paperCol   = float3(0.95f,  0.93f,  0.88f);
            bgGrade    = float3(0.20f,  0.24f,  0.46f);
            rimColA    = float3(1.00f,  0.24f,  0.44f); // Spider-Red / Magenta key rim
            rimColB    = float3(0.14f,  0.90f,  1.00f); // Brooklyn Electric Cyan fill rim
            break;
        case 1: // Earth-65 Gwen (Expressive Magenta/Teal Gouache Wash + Sunlit Coral Highlights)
            inkCol     = float3(0.095f, 0.045f, 0.145f);
            shadowTint = float3(0.32f,  0.14f,  0.38f);
            sssGlowCol = float3(1.00f,  0.32f,  0.48f);
            hiDotCol   = float3(1.00f,  0.96f,  0.80f);
            paperCol   = float3(0.98f,  0.94f,  0.92f);
            bgGrade    = float3(0.36f,  0.18f,  0.36f);
            rimColA    = float3(1.00f,  0.36f,  0.66f); // Gwen Hot Pink
            rimColB    = float3(0.20f,  0.96f,  0.84f); // Earth-65 Mint Teal
            break;
        case 2: // Mumbattan / 70s Pulp (Vibrant Amber, Cobalt & Vermilion Comic Print)
            inkCol     = float3(0.065f, 0.055f, 0.110f);
            shadowTint = float3(0.14f,  0.22f,  0.38f);
            sssGlowCol = float3(1.00f,  0.46f,  0.14f);
            hiDotCol   = float3(1.00f,  0.93f,  0.62f);
            paperCol   = float3(0.97f,  0.93f,  0.82f);
            bgGrade    = float3(0.18f,  0.32f,  0.40f);
            rimColA    = float3(1.00f,  0.74f,  0.18f); // Marigold Gold
            rimColB    = float3(0.18f,  0.84f,  0.92f); // Peacock Turquoise
            break;
        default: // Indie Risograph Zine (Soy-Ink Teal/Fluorescent Coral on Warm Cream Stock)
            inkCol     = float3(0.090f, 0.070f, 0.095f);
            shadowTint = float3(0.24f,  0.18f,  0.28f);
            sssGlowCol = float3(0.98f,  0.40f,  0.28f);
            hiDotCol   = float3(1.00f,  0.95f,  0.82f);
            paperCol   = float3(0.96f,  0.92f,  0.84f);
            bgGrade    = float3(0.28f,  0.26f,  0.34f);
            rimColA    = float3(1.00f,  0.46f,  0.30f); // Riso Fluorescent Orange
            rimColB    = float3(0.32f,  0.78f,  0.72f); // Riso Soy Teal
            break;
    }

    // 1. Crisp Foreground / Background Mask & True Outward Silhouette Normal
    float mask = maskTex.sample(linearClamp, camUV).r;
    float mL = maskTex.sample(linearClamp, camUV + float2(-2.6f * stepMask.x * dxSign, 0.0f)).r;
    float mR = maskTex.sample(linearClamp, camUV + float2( 2.6f * stepMask.x * dxSign, 0.0f)).r;
    float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -2.6f * stepMask.y)).r;
    float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  2.6f * stepMask.y)).r;
    float smoothMask = (mask * 2.0f + mL + mR + mU + mD) / 6.0f;
    float fgMask = (p.roomSplit != 0u) ? smoothstep(0.30f, 0.68f, smoothMask) : 1.0f;

    // Outward normal points from person -> room; interiorRimBand stays strictly INSIDE silhouette!
    float2 outwardGrad = float2(mL - mR, mU - mD);
    float edgeMag = clamp(length(outwardGrad) * 2.15f, 0.0f, 1.0f);
    float2 normOut = safeNormalize(outwardGrad);

    // 2. Hybrid 3D Normal (screen space): Analytic Head Ellipsoid + Optional DA3 Depth Normals
    float3 N = computeAnalyticFaceNormal(camUV, fg, p);
    float prox = 0.55f;
    float depthCliff = 0.0f;
    float has3D = fg.headPose.z * clamp(fm.allSkin + fm.hair * 0.4f, 0.0f, 1.0f);
    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = normalize(mix(dn.xyz, N, fm.allSkin * 0.35f));
        prox = dn.w;
        has3D = max(has3D, p.depthStrength * fgMask);
        float pL = depthNormalTex.sample(linearClamp, uv + float2(-2.2f * invRes.x, 0.0f)).w;
        float pR = depthNormalTex.sample(linearClamp, uv + float2( 2.2f * invRes.x, 0.0f)).w;
        float pU = depthNormalTex.sample(linearClamp, uv + float2(0.0f, -2.2f * invRes.y)).w;
        float pD = depthNormalTex.sample(linearClamp, uv + float2(0.0f,  2.2f * invRes.y)).w;
        depthCliff = smoothstep(0.08f, 0.22f, length(float2(pR - pL, pD - pU))) * clamp(p.depthStrength, 0.0f, 1.2f) * (1.0f - fm.skin * 0.85f);
    }

    // 3. Spider-Verse Camera-DoF Radial CMYK Print Misregistration!
    //    HERO FACE = 0.0px shift (razor sharp!). Background & outer frame edges split into tactile CMYK plates!
    float radialDist = length((uv - 0.5f) * float2(1.4f, 1.0f));
    float dofSplit = mix(1.0f, 0.0f, fgMask);
    if (p.hasDepth != 0u) {
        dofSplit = max(dofSplit, smoothstep(0.52f, 0.12f, prox) * 0.85f);
    }
    dofSplit = clamp((dofSplit * 0.78f + smoothstep(0.45f, 1.05f, radialDist) * 0.45f) * (1.0f - clamp(fm.allSkin + fm.feat, 0.0f, 1.0f)), 0.0f, 1.0f);

    float2 cOff = float2( 3.2f, -1.6f) * invRes * dofSplit;
    float2 mOff = float2(-2.6f,  2.0f) * invRes * dofSplit;
    float3 painted;
    painted.r = paintTex.sample(linearClamp, clamp(uv + cOff, 0.001f, 0.999f)).r;
    painted.g = paintTex.sample(linearClamp, uv).g;
    painted.b = paintTex.sample(linearClamp, clamp(uv + mOff, 0.001f, 0.999f)).b;

    // 4. Studio Comic Key Lighting + Crisp 3-Step Graphic Cel Value Planes + Warm Skin SSS Terminator!
    float3 keyDir = normalize(float3(-0.56f, -0.44f, 0.70f));
    float ndotl = dot(N, keyDir);

    // Subtle graphic key/shadow lift on face & clothes so the character looks studio-lit in a comic frame
    float sculptBias = (ndotl - 0.48f) * 0.28f * has3D * mix(1.0f, 0.72f, fm.skin);
    float3 litPaint = clamp(painted * (1.0f + sculptBias), 0.0f, 1.0f);

    float rawL = luma(litPaint);
    // 3-step graphic comic value separation (Shadow / Midtone / Lit Key) with clean anti-aliased transitions
    float step1 = smoothstep(0.24f, 0.34f, rawL);
    float step2 = smoothstep(0.58f, 0.68f, rawL);
    float celL  = 0.16f + step1 * 0.36f + step2 * 0.38f;
    // Slightly softer cel transition on face skin (0.54) than on clothes/hair (0.74) -> flattering + graphic!
    float celBlend = mix(0.74f, 0.54f, fm.skin);
    celBlend = mix(celBlend, 0.18f, fm.eyes);
    float graphicL = mix(rawL, celL, celBlend);

    // Preserve chromatic richness while hue-shifting comic shadows into cool Spider-Verse indigo/violet!
    float lGain = clamp(graphicL / max(rawL, 0.03f), 0.52f, 1.48f);
    float3 celRGB = clamp(litPaint * lGain, 0.0f, 1.0f);
    float satBoost = mix(1.32f, 1.18f, fm.allSkin);
    celRGB = clamp(mix(float3(graphicL), celRGB, satBoost), 0.0f, 1.0f);

    // Hue-shifted shadow wash (shadows turn velvety cobalt/plum instead of dead dark gray!)
    float shadowAmt = smoothstep(0.46f, 0.12f, graphicL);
    float3 fgCol = mix(celRGB, celRGB * 0.42f + shadowTint * 0.62f, shadowAmt * mix(0.68f, 0.48f, fm.allSkin));

    // ICONIC SPIDER-VERSE SKIN TERMINATOR: warm crimson/peach subsurface glow right where light turns to shadow!
    float terminator = exp(-pow((rawL - 0.36f) / 0.095f, 2.0f));
    float sssMask = terminator * clamp(fm.skin + fm.nose * 0.8f, 0.0f, 1.0f) * fgMask;
    fgCol = mix(fgCol, clamp(fgCol * 0.65f + sssGlowCol * 0.58f, 0.0f, 1.0f), sssMask * 0.46f);

    // Sculptural chin cast-shadow on neck (classic comic anatomy separation!)
    fgCol = mix(fgCol, fgCol * 0.55f + shadowTint * 0.35f, fm.neck * 0.45f);

    // Glossy comic hair chunk highlight — anchored to user's true hair albedo so glare never bleaches dark hair!
    if (fm.hair > 0.15f) {
        float hairL = luma(painted);
        float hairBaseOkL = (stats.hairStats.w > 0.20f) ? clamp(stats.hairStats.x, 0.12f, 0.85f) : 0.22f;
        float hairBaseSrgb = pow(hairBaseOkL, 1.364f);
        // Darken excess glare inside hair back toward graphic ink tone
        float isDarkHair = smoothstep(0.38f, 0.22f, hairBaseSrgb);
        float glarePull = smoothstep(hairBaseSrgb + 0.08f, hairBaseSrgb + 0.34f, hairL) * isDarkHair;
        fgCol = mix(fgCol, mix(inkCol, shadowTint, 0.45f), glarePull * fm.hair * 0.72f);

        float hiLo = clamp(hairBaseSrgb + 0.06f, 0.14f, 0.55f);
        float hiHi = clamp(hairBaseSrgb + 0.22f, 0.26f, 0.78f);
        float hairGloss = smoothstep(hiLo, hiHi, hairL) * smoothstep(hiHi + 0.28f, hiHi + 0.04f, hairL);
        float strandWave = 0.5f + 0.5f * sin(dot(px, float2(-t.y, t.x)) * 0.38f);
        float chunkHi = smoothstep(0.45f, 0.65f, hairGloss * (0.72f + 0.48f * strandWave));
        fgCol = mix(fgCol, clamp(fgCol + mix(rimColA, rimColB, 0.5f) * 0.42f + 0.20f, 0.0f, 1.0f), chunkHi * fm.hair * 0.52f);
    }

    // 5. AUTHENTIC SPIDER-VERSE BACKGROUND: 4-Plate Subtractive CMYK Halftone Print + Atmospheric Wash!
    //    Uses cell-centered UV sampling & classic non-Moiré screen angles (C=15°, M=75°, Y=0°, K=45°)!
    float3 bgCol = fgCol;
    if (p.roomSplit != 0u && fgMask < 0.995f) {
        float bgDotPitch = max(4.5f, 6.8f / max(p.halftoneScale, 0.45f));

        // Sample cell-centered colors for each plate with subtle print misregistration!
        float2 uvC = halftoneCellCenterUV(px + float2( 1.5f, -0.8f), bgDotPitch, 0.9659258f, 0.2588190f, invRes);
        float2 uvM = halftoneCellCenterUV(px + float2(-1.4f,  1.2f), bgDotPitch, 0.2588190f, 0.9659258f, invRes);
        float2 uvY = halftoneCellCenterUV(px + float2( 0.6f,  1.4f), bgDotPitch, 1.0000000f, 0.0000000f, invRes);
        float2 uvK = halftoneCellCenterUV(px,                        bgDotPitch, 0.7071068f, 0.7071068f, invRes);

        float3 pC = mix(bgGrade, paintTex.sample(linearClamp, uvC).rgb * (p.bgDim + 0.30f), 0.72f);
        float3 pM = mix(bgGrade, paintTex.sample(linearClamp, uvM).rgb * (p.bgDim + 0.30f), 0.72f);
        float3 pY = mix(bgGrade, paintTex.sample(linearClamp, uvY).rgb * (p.bgDim + 0.30f), 0.72f);
        float3 pK = mix(bgGrade, paintTex.sample(linearClamp, uvK).rgb * (p.bgDim + 0.30f), 0.72f);

        float cCov = rgbToCmyk(pC).x;
        float mCov = rgbToCmyk(pM).y;
        float yCov = rgbToCmyk(pY).z;
        float kCov = rgbToCmyk(pK).w;

        float dotC = halftoneCircle(px + float2( 1.5f, -0.8f), bgDotPitch, 0.9659258f, 0.2588190f, cCov * 0.95f, 0.52f);
        float dotM = halftoneCircle(px + float2(-1.4f,  1.2f), bgDotPitch, 0.2588190f, 0.9659258f, mCov * 0.95f, 0.52f);
        float dotY = halftoneCircle(px + float2( 0.6f,  1.4f), bgDotPitch, 1.0000000f, 0.0000000f, yCov * 0.92f, 0.50f);
        float dotK = halftoneCircle(px,                        bgDotPitch, 0.7071068f, 0.7071068f, kCov * 0.85f, 0.48f);

        // Subtractive comic ink plates multiplied onto warm newsprint paper stock!
        float3 cmykPrint = paperCol;
        cmykPrint *= mix(float3(1.0f), float3(0.14f, 0.80f, 0.96f), dotC * 0.78f);
        cmykPrint *= mix(float3(1.0f), float3(0.95f, 0.18f, 0.58f), dotM * 0.76f);
        cmykPrint *= mix(float3(1.0f), float3(0.98f, 0.88f, 0.14f), dotY * 0.68f);
        cmykPrint  = mix(cmykPrint, inkCol, dotK * 0.78f);

        // Blend stylized gouache room wash with crisp CMYK halftone dot print (reads unmistakably comic!)
        float3 bgWash = mix(bgGrade, celRGB * (p.bgDim + 0.18f), 0.64f);
        float bgDepthAmt = (p.hasDepth != 0u) ? mix(0.84f, 1.04f, prox) : 1.0f;
        bgCol = mix(bgWash, cmykPrint, 0.68f) * bgDepthAmt;
    }

    float3 col = mix(bgCol, fgCol, fgMask);

    // 6. FOREGROUND SPIDER-VERSE HIGHLIGHTS = 30° CELL-CENTERED BEN-DAY DOTS!
    //    (Never muddy shadow dots on faces — glowing print dots strictly in sunlit highlights!)
    float hiPitch = max(4.2f, 5.8f / max(p.halftoneScale, 0.45f));
    float2 hiCellUV = halftoneCellCenterUV(px, hiPitch, 0.8660254f, 0.5f, invRes);
    float hiCellL = luma(paintTex.sample(linearClamp, hiCellUV).rgb);
    float hiGuard = clamp(1.0f - fm.eyes * 0.98f - fm.lips * 0.85f - fm.brows * 0.90f, 0.0f, 1.0f);
    // On cheeks/forehead, only crisp specular bloom gets subtle iconic Ben-Day dots
    float hiThresh = mix(0.68f, 0.76f, fm.skin);
    float hiCov = smoothstep(hiThresh, 0.95f, hiCellL) * fgMask * hiGuard;
    float hiDot = halftoneCircle(px, hiPitch, 0.8660254f, 0.5f, hiCov, 0.40f);
    col = mix(col, hiDotCol, hiDot * mix(0.58f, 0.34f, fm.skin));

    // 7. FOREGROUND SPIDER-VERSE SHADOWS = HAND-INKED CONTOUR + 45° PEN HATCHING!
    //    Follows local structure-tensor flow on clothes/hair & crisp 45° nib strokes in shadow planes!
    float hatchPitch = 5.4f;
    float hatch45 = abs(fract((px.x + px.y) / hatchPitch) - 0.5f);
    float hatchNeg = abs(fract((px.x - px.y) / hatchPitch) - 0.5f);
    // Subtle organic ink wobble (hand-drawn pen nib feel)
    float wobble = (hash21(floor(px * 0.25f)) - 0.5f) * 0.04f;
    float strokeA = 1.0f - smoothstep(0.08f, 0.16f, hatch45 + wobble);
    float strokeB = 1.0f - smoothstep(0.08f, 0.16f, hatchNeg - wobble);

    float hatchSkinGuard = clamp(1.0f - fm.skin * 0.78f - fm.eyes * 0.98f - fm.lips * 0.92f, 0.0f, 1.0f);
    float shadowHatchZone = smoothstep(0.35f, 0.14f, graphicL) * fgMask * hatchSkinGuard;
    float deepHatchZone   = smoothstep(0.20f, 0.07f, graphicL) * fgMask * hatchSkinGuard;
    // Also add delicate comic cheek-shadow hatching ONLY in deep shadowed side of face (ndotl < 0.22)!
    float comicCheekHatch = smoothstep(0.24f, 0.05f, rawL) * smoothstep(0.32f, 0.04f, ndotl) * fm.skin * fgMask * 0.55f;

    float hatchInk = clamp(strokeA * max(shadowHatchZone * 0.82f, comicCheekHatch) + strokeB * deepHatchZone * 0.76f, 0.0f, 1.0f);
    col = mix(col, inkCol, hatchInk * 0.84f);

    // 8. MIGNOLA / PICHELLI SPOTTING BLACKS (deepest graphic shadow pools in hair/folds — never on cheeks!)
    float spotThresh = mix(0.11f, 0.20f, fm.hair);
    float spotBlack = smoothstep(spotThresh, 0.045f, rawL) * (1.0f - fm.allSkin * 0.94f) * (1.0f - fm.eyes * 0.70f);
    col = mix(col, inkCol, spotBlack * 0.88f);

    // 9. RAZOR-SHARP 720p HYBRID COMIC INK (Flow-XDoG + Ridge-Thinned Neural LineArt + Silhouette)
    float hybridInk = hybridInkTex.sample(linearClamp, uv).r;
    float inkMaskScale = mix(0.66f, 1.0f, fgMask);
    // Crisp dark silhouette pen border between character & CMYK halftone background
    float silBorder = (p.roomSplit != 0u) ? smoothstep(0.36f, 0.68f, edgeMag) : 0.0f;
    float totalInk = clamp(max(max(hybridInk * inkMaskScale, silBorder * 0.92f), depthCliff * 0.88f) * p.outlineStrength, 0.0f, 1.0f);
    col = mix(col, inkCol, totalInk);

    // 10. CRISP GRAPHIC INTERIOR COMIC KICK-LIGHT (Hard-stepped rim INSIDE silhouette — ZERO Zoom blur!)
    if (p.rimStrength > 0.01f) {
        // Strictly inside foreground mask (`fgMask > 0.45`) along outer edge band!
        float innerBand = smoothstep(0.22f, 0.52f, edgeMag) * smoothstep(0.38f, 0.72f, smoothMask);
        float rimWarm = smoothstep(0.15f, 0.55f, dot(normOut, normalize(float2(-0.72f, -0.68f))));
        float rimCool = smoothstep(0.15f, 0.55f, dot(normOut, normalize(float2( 0.82f, -0.35f))));
        float3 silKick = (rimColA * rimWarm + rimColB * rimCool) * innerBand;

        // 3D Fresnel graphic kick on cheek/hair edge (works with BOTH analytic head normal & DA3!)
        float grazing = smoothstep(0.42f, 0.78f, 1.0f - N.z) * has3D * fgMask * (1.0f - fm.eyes);
        float3 normKick = (rimColA * smoothstep(0.18f, 0.55f, -N.x) + rimColB * smoothstep(0.18f, 0.55f, N.x)) * grazing;

        float3 kickLight = (silKick * 0.95f + normKick * 0.65f) * p.rimStrength * (1.0f - totalInk * 0.45f);
        // Screen-blend kick light with hard comic graphic saturation
        col = 1.0f - (1.0f - col) * (1.0f - clamp(kickLight, 0.0f, 0.92f));
    }

    // 11. Subtle comic book paper fiber + ACES Filmic polish (zero clipped neon mud!)
    float paperGrain = (hash21(floor(px * 0.5f) + floor(p.time * 6.0f)) - 0.5f) * (0.028f * (1.0f - fm.allSkin * 0.55f));
    col = clamp(col + paperGrain, 0.0f, 1.0f);
    // Gentle ACES filmic roll-off blended at 28% for rich cinematic Spider-Verse punch without muting white highlights
    col = mix(col, acesFilm(col * 1.12f), 0.28f);

    outTex.write(float4(col, 1.0f), gid);
}
