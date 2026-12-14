// Sources/VibeCam/Shaders/CozyPixel.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float3 PALETTES16[4][16] = {
    // 0: Tokyo Night 16
    {
        float3(0.075f, 0.078f, 0.122f),
        float3(0.122f, 0.137f, 0.208f),
        float3(0.204f, 0.231f, 0.345f),
        float3(0.337f, 0.373f, 0.537f),
        float3(0.231f, 0.431f, 0.647f),
        float3(0.478f, 0.635f, 0.969f),
        float3(0.733f, 0.604f, 0.969f),
        float3(0.278f, 0.180f, 0.204f),
        float3(0.451f, 0.286f, 0.275f),
        float3(0.651f, 0.431f, 0.345f),
        float3(0.851f, 0.624f, 0.486f),
        float3(0.949f, 0.800f, 0.690f),
        float3(0.620f, 0.310f, 0.361f),
        float3(0.831f, 0.455f, 0.494f),
        float3(0.910f, 0.875f, 0.835f),
        float3(0.980f, 0.965f, 0.941f)
    },
    // 1: Warm Sunset 16
    {
        float3(0.055f, 0.098f, 0.157f),
        float3(0.114f, 0.180f, 0.263f),
        float3(0.212f, 0.255f, 0.353f),
        float3(0.353f, 0.322f, 0.424f),
        float3(0.267f, 0.165f, 0.212f),
        float3(0.467f, 0.267f, 0.306f),
        float3(0.635f, 0.349f, 0.361f),
        float3(0.796f, 0.447f, 0.388f),
        float3(0.882f, 0.561f, 0.408f),
        float3(0.965f, 0.694f, 0.490f),
        float3(1.000f, 0.824f, 0.643f),
        float3(1.000f, 0.914f, 0.816f),
        float3(0.545f, 0.388f, 0.490f),
        float3(0.765f, 0.549f, 0.596f),
        float3(0.918f, 0.855f, 0.788f),
        float3(1.000f, 0.973f, 0.929f)
    },
    // 2: Game Boy Lush 16
    {
        float3(0.047f, 0.094f, 0.071f),
        float3(0.090f, 0.165f, 0.122f),
        float3(0.141f, 0.239f, 0.173f),
        float3(0.200f, 0.314f, 0.220f),
        float3(0.263f, 0.392f, 0.271f),
        float3(0.333f, 0.467f, 0.318f),
        float3(0.408f, 0.537f, 0.365f),
        float3(0.486f, 0.608f, 0.412f),
        float3(0.565f, 0.675f, 0.463f),
        float3(0.643f, 0.737f, 0.514f),
        float3(0.718f, 0.796f, 0.569f),
        float3(0.784f, 0.847f, 0.627f),
        float3(0.843f, 0.894f, 0.694f),
        float3(0.894f, 0.929f, 0.761f),
        float3(0.937f, 0.961f, 0.835f),
        float3(0.973f, 0.984f, 0.914f)
    },
    // 3: Lo-Fi Espresso 16
    {
        float3(0.094f, 0.075f, 0.078f),
        float3(0.165f, 0.129f, 0.133f),
        float3(0.255f, 0.196f, 0.196f),
        float3(0.357f, 0.275f, 0.267f),
        float3(0.463f, 0.353f, 0.329f),
        float3(0.576f, 0.439f, 0.392f),
        float3(0.690f, 0.533f, 0.455f),
        float3(0.796f, 0.635f, 0.529f),
        float3(0.882f, 0.741f, 0.620f),
        float3(0.941f, 0.835f, 0.725f),
        float3(0.976f, 0.918f, 0.843f),
        float3(0.996f, 0.973f, 0.933f),
        float3(0.592f, 0.325f, 0.345f),
        float3(0.784f, 0.478f, 0.471f),
        float3(0.322f, 0.357f, 0.427f),
        float3(0.502f, 0.545f, 0.620f)
    }
};

constant float BAYER4[16] = {
     0.0f/16.0f,  8.0f/16.0f,  2.0f/16.0f, 10.0f/16.0f,
    12.0f/16.0f,  4.0f/16.0f, 14.0f/16.0f,  6.0f/16.0f,
     3.0f/16.0f, 11.0f/16.0f,  1.0f/16.0f,  9.0f/16.0f,
    15.0f/16.0f,  7.0f/16.0f, 13.0f/16.0f,  5.0f/16.0f
};

/// One-shot 64-thread precomputation run ONCE inside MetalRenderer.reloadShaders()!
/// Eliminates 96 pow() calls per pixel (88.5M pow()/frame) while preserving live [R] hot-reload!
kernel void cozy_precompute_palettes(
    device float4* paletteLabOut [[buffer(0)]],
    uint2          gid           [[thread_position_in_grid]]
) {
    if (gid.x >= 16u || gid.y >= 4u) return;
    float3 srgb = PALETTES16[gid.y][gid.x];
    float3 lab = linearToOklab(srgbToLinear(srgb));
    paletteLabOut[gid.y * 16u + gid.x] = float4(lab, 0.0f);
}

/// Pass 1: Contrast-Aware PixelOE Outline Expansion on `prepCamTex`
kernel void pixeloe_preprocess(
    texture2d<float, access::sample> prepCamTex   [[texture(0)]],
    texture2d<float, access::sample> faceParseTex [[texture(1)]],
    texture2d<float, access::write>  outTex       [[texture(2)]],
    constant ShaderParams&           p            [[buffer(0)]],
    constant float4&                 cropRect     [[buffer(1)]],
    uint2                            gid          [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;

    float2 stride = invRes * max(1.0f, p.pixelSize * 0.42f);
    float3 center = prepCamTex.sample(linearClamp, uv).rgb;
    float centerL = luma(center);

    float3 minCol = center;
    float3 maxCol = center;
    float minL = centerL;
    float maxL = centerL;
    float sumL = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 s = prepCamTex.sample(linearClamp, uv + float2(float(dx), float(dy)) * stride).rgb;
            float l = luma(s);
            sumL += l;
            if (l < minL) { minL = l; minCol = s; }
            if (l > maxL) { maxL = l; maxCol = s; }
        }
    }

    float meanL = sumL / 9.0f;
    float contrast = maxL - minL;
    float darkSkew = clamp((meanL - minL) / (contrast + 1e-4f), 0.0f, 1.0f);
    float brightSkew = clamp((maxL - meanL) / (contrast + 1e-4f), 0.0f, 1.0f);

    float skinGuard = 1.0f - skinP * 0.82f;
    float weight = smoothstep(0.12f, 0.42f, contrast) * p.outlineStrength * skinGuard;
    float3 expanded = center;
    if (darkSkew > 0.56f) {
        expanded = mix(center, minCol, weight * 0.78f);
    } else if (brightSkew > 0.62f) {
        expanded = mix(center, maxCol, weight * 0.45f);
    }

    outTex.write(float4(expanded, 1.0f), gid);
}

/// Pass 2A: Coarse-Grid Cell Quantization — dispatched ONLY at ceil(W/cell) x ceil(H/cell)!
/// At pixelSize=5: 256x144 = 36,864 threads instead of 921,600 (25x fewer threads!).
kernel void cozy_pixel_cells(
    texture2d<float, access::sample> prepTex        [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> faceParseTex   [[texture(2)]],
    texture2d<float, access::sample> depthNormalTex [[texture(3)]],
    texture2d<float, access::write>  cellOutTex     [[texture(4)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant float4&                 cropRect       [[buffer(1)]],
    constant float4*                 paletteLab     [[buffer(2)]],
    uint2                            cellGid        [[thread_position_in_grid]]
) {
    float cell = max(2.0f, round(p.pixelSize));
    uint gridW = uint(ceil(float(p.srcWidth) / cell));
    uint gridH = uint(ceil(float(p.srcHeight) / cell));
    if (cellGid.x >= gridW || cellGid.y >= gridH) return;
    if (cellGid.x >= cellOutTex.get_width() || cellGid.y >= cellOutTex.get_height()) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 cellCenter = (float2(cellGid) + 0.5f) * cell;
    float2 uv = clamp(cellCenter * invRes, 0.001f, 0.999f);

    float2 qOff = invRes * (cell * 0.25f);
    float3 c00 = prepTex.sample(linearClamp, uv + float2(-qOff.x, -qOff.y)).rgb;
    float3 c10 = prepTex.sample(linearClamp, uv + float2( qOff.x, -qOff.y)).rgb;
    float3 c01 = prepTex.sample(linearClamp, uv + float2(-qOff.x,  qOff.y)).rgb;
    float3 c11 = prepTex.sample(linearClamp, uv + float2( qOff.x,  qOff.y)).rgb;
    float3 col = (c00 + c10 + c01 + c11) * 0.25f;

    float2 camUV = zoomedCamUV(uv, p);
    float mask = maskTex.sample(linearClamp, camUV).r;
    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p);
    float skinP = fp.r;
    float eyeP  = fp.g;

    // Contrast-gated eye darkening: keeps pupils/frames crisp while leaving skin behind clear glasses lenses clean!
    if (eyeP > 0.30f) {
        float l00 = luma(c00), l10 = luma(c10), l01 = luma(c01), l11 = luma(c11);
        float minL = min(min(l00, l10), min(l01, l11));
        float maxL = max(max(l00, l10), max(l01, l11));
        float3 darkest = c00;
        if (l10 <= minL) darkest = c10;
        if (l01 <= minL) darkest = c01;
        if (l11 <= minL) darkest = c11;
        float eyeContrast = smoothstep(0.06f, 0.24f, maxL - minL);
        col = mix(col, darkest, eyeP * eyeContrast * 0.50f);
    }

    float3 N = float3(0.0f, 0.0f, 1.0f);
    float prox = 0.5f;
    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = dn.xyz;
        prox = dn.w;
    }

    float isOutline = 0.0f;
    if (p.roomSplit != 0u) {
        float bgFactor = smoothstep(0.25f, 0.75f, mask);
        float3 roomCool = (p.paletteIndex == 0u) ? float3(0.68f, 0.78f, 1.28f)
                        : (p.paletteIndex == 1u) ? float3(0.76f, 0.86f, 1.18f)
                        : float3(0.90f, 0.94f, 1.05f);
        if (p.hasDepth != 0u) {
            float depthLayer = smoothstep(0.18f, 0.80f, prox);
            float layerDim = mix(p.bgDim * 0.88f, 1.0f, mix(bgFactor, depthLayer, 0.45f * clamp(p.depthStrength, 0.0f, 1.0f)));
            col = mix(col * layerDim * roomCool, col, bgFactor);
        } else {
            float3 dimBg = col * mix(p.bgDim, 1.0f, bgFactor);
            col = mix(dimBg * roomCool, col, bgFactor);
        }

        float2 stepMask = camStepPerOutPixel(p) * cell;
        float mL = maskTex.sample(linearClamp, camUV + float2(-stepMask.x, 0.0f)).r;
        float mR = maskTex.sample(linearClamp, camUV + float2( stepMask.x, 0.0f)).r;
        float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -stepMask.y)).r;
        float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  stepMask.y)).r;
        if (mask < 0.45f && max(max(mL, mR), max(mU, mD)) > 0.65f) {
            isOutline = 1.0f;
        }
    }

    if (p.hasDepth != 0u && p.depthStrength > 0.01f) {
        float3 keyDir = normalize(float3(-0.55f, -0.50f, 0.68f));
        float ndotl = dot(N, keyDir);
        float sculpt = (ndotl - 0.52f) * 0.25f * p.depthStrength * smoothstep(0.20f, 0.75f, mask) * (1.0f - skinP * 0.65f);
        col = clamp(col * (1.0f + sculpt), 0.0f, 1.0f);
    }

    float bayer = BAYER4[(cellGid.y & 3u) * 4u + (cellGid.x & 3u)] - 0.5f;
    float localDither = p.ditherStrength * (1.0f - skinP * 0.75f);

    float3 lab = linearToOklab(srgbToLinear(col));
    lab.x = clamp(lab.x + bayer * 0.10f * localDither, 0.0f, 1.0f);

    uint palIdx = min(p.paletteIndex, 3u);
    uint palBase = palIdx * 16u;
    float bestDist = 1e9f;
    uint bestIdx = 0u;

    // ZERO pow() calls in loop — reads precomputed OKLab directly from constant cache!
    for (uint i = 0u; i < 16u; ++i) {
        float3 diff = lab - paletteLab[palBase + i].xyz;
        float d = diff.x * diff.x * 1.15f + (diff.y * diff.y + diff.z * diff.z) * 1.65f;
        if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
        }
    }

    float3 bestColor = (isOutline > 0.5f && p.outlineStrength > 0.1f)
        ? PALETTES16[palIdx][0]
        : PALETTES16[palIdx][bestIdx];

    cellOutTex.write(float4(bestColor, 1.0f), cellGid);
}

/// Pass 2B: Ultra-lightweight 1-read nearest upsample + subtle CRT scanline to 1280x720 (~0.07 ms).
kernel void cozy_pixel_present(
    texture2d<float, access::read>  cellTex [[texture(0)]],
    texture2d<float, access::write> outTex  [[texture(1)]],
    constant ShaderParams&          p       [[buffer(0)]],
    uint2                           gid     [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float cell = max(2.0f, round(p.pixelSize));
    uint2 cellIdx = min(
        uint2(floor(float2(gid) / cell)),
        uint2(cellTex.get_width() - 1u, cellTex.get_height() - 1u)
    );

    float3 col = cellTex.read(cellIdx).rgb;
    float localY = fract(float(gid.y) / cell);
    float scanline = 1.0f - 0.045f * smoothstep(0.78f, 1.0f, localY);

    outTex.write(float4(col * scanline, 1.0f), gid);
}
