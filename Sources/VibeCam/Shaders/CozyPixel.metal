// Sources/VibeCam/Shaders/CozyPixel.metal
// (Common.metal prepended automatically by MetalRenderer)

constant float3 PALETTES32[4][32] = {
    // 0: Tokyo Lo-Fi 32
    {
        float3(0.055f, 0.059f, 0.110f), float3(0.094f, 0.106f, 0.180f), float3(0.145f, 0.165f, 0.271f), float3(0.220f, 0.255f, 0.400f),
        float3(0.302f, 0.361f, 0.541f), float3(0.424f, 0.510f, 0.710f), float3(0.580f, 0.690f, 0.878f), float3(0.800f, 0.878f, 1.000f),
        float3(0.169f, 0.094f, 0.129f), float3(0.290f, 0.153f, 0.161f), float3(0.431f, 0.239f, 0.200f), float3(0.580f, 0.353f, 0.259f),
        float3(0.722f, 0.471f, 0.329f), float3(0.839f, 0.604f, 0.455f), float3(0.937f, 0.753f, 0.604f), float3(0.984f, 0.886f, 0.784f),
        float3(0.490f, 0.243f, 0.169f), float3(0.749f, 0.412f, 0.212f), float3(0.922f, 0.620f, 0.286f), float3(1.000f, 0.859f, 0.490f),
        float3(0.361f, 0.133f, 0.220f), float3(0.588f, 0.212f, 0.302f), float3(0.812f, 0.357f, 0.408f), float3(0.961f, 0.596f, 0.616f),
        float3(0.082f, 0.180f, 0.220f), float3(0.137f, 0.322f, 0.361f), float3(0.231f, 0.510f, 0.502f), float3(0.447f, 0.749f, 0.659f),
        float3(0.267f, 0.263f, 0.329f), float3(0.471f, 0.459f, 0.529f), float3(0.729f, 0.710f, 0.769f), float3(1.000f, 0.976f, 0.941f)
    },
    // 1: Golden Hour 32 (Endesga-inspired + true neutral grays #474654, #706e7a, #9e9ca6 for clean clothes/walls)
    {
        float3(0.094f, 0.078f, 0.145f), float3(0.149f, 0.169f, 0.267f), float3(0.227f, 0.267f, 0.400f), float3(0.353f, 0.412f, 0.533f),
        float3(0.545f, 0.608f, 0.706f), float3(0.753f, 0.796f, 0.863f), float3(1.000f, 0.980f, 0.941f), float3(0.231f, 0.137f, 0.176f),
        float3(0.329f, 0.176f, 0.176f), float3(0.471f, 0.267f, 0.204f), float3(0.612f, 0.369f, 0.247f), float3(0.745f, 0.486f, 0.325f),
        float3(0.851f, 0.620f, 0.439f), float3(0.925f, 0.757f, 0.588f), float3(0.969f, 0.875f, 0.753f), float3(0.745f, 0.290f, 0.184f),
        float3(0.843f, 0.463f, 0.263f), float3(0.969f, 0.463f, 0.133f), float3(0.996f, 0.682f, 0.204f), float3(0.996f, 0.906f, 0.380f),
        float3(0.635f, 0.149f, 0.200f), float3(0.894f, 0.231f, 0.267f), float3(0.408f, 0.220f, 0.424f), float3(0.710f, 0.314f, 0.533f),
        float3(0.965f, 0.459f, 0.478f), float3(0.278f, 0.275f, 0.329f), float3(0.439f, 0.431f, 0.478f), float3(0.620f, 0.612f, 0.651f),
        float3(0.098f, 0.235f, 0.243f), float3(0.176f, 0.416f, 0.310f), float3(0.071f, 0.306f, 0.537f), float3(0.157f, 0.663f, 0.839f)
    },
    // 2: Stardew Oasis 32
    {
        float3(0.047f, 0.090f, 0.078f), float3(0.082f, 0.161f, 0.133f), float3(0.133f, 0.251f, 0.204f), float3(0.204f, 0.369f, 0.294f),
        float3(0.298f, 0.502f, 0.392f), float3(0.431f, 0.639f, 0.490f), float3(0.596f, 0.769f, 0.600f), float3(0.804f, 0.890f, 0.741f),
        float3(0.161f, 0.102f, 0.090f), float3(0.282f, 0.173f, 0.133f), float3(0.420f, 0.263f, 0.180f), float3(0.569f, 0.365f, 0.243f),
        float3(0.710f, 0.486f, 0.337f), float3(0.831f, 0.624f, 0.463f), float3(0.925f, 0.769f, 0.612f), float3(0.976f, 0.890f, 0.776f),
        float3(0.431f, 0.290f, 0.133f), float3(0.651f, 0.459f, 0.196f), float3(0.851f, 0.663f, 0.306f), float3(0.961f, 0.855f, 0.510f),
        float3(0.302f, 0.133f, 0.161f), float3(0.510f, 0.220f, 0.239f), float3(0.722f, 0.361f, 0.345f), float3(0.878f, 0.573f, 0.518f),
        float3(0.086f, 0.149f, 0.188f), float3(0.149f, 0.267f, 0.322f), float3(0.259f, 0.427f, 0.478f), float3(0.471f, 0.651f, 0.678f),
        float3(0.220f, 0.251f, 0.231f), float3(0.392f, 0.439f, 0.400f), float3(0.639f, 0.678f, 0.620f), float3(0.969f, 0.973f, 0.922f)
    },
    // 3: Espresso Cafe 32
    {
        float3(0.090f, 0.063f, 0.071f), float3(0.149f, 0.102f, 0.114f), float3(0.231f, 0.157f, 0.169f), float3(0.329f, 0.227f, 0.235f),
        float3(0.451f, 0.322f, 0.314f), float3(0.588f, 0.447f, 0.420f), float3(0.741f, 0.627f, 0.584f), float3(0.890f, 0.824f, 0.773f),
        float3(0.173f, 0.094f, 0.086f), float3(0.294f, 0.161f, 0.125f), float3(0.431f, 0.251f, 0.180f), float3(0.580f, 0.353f, 0.243f),
        float3(0.722f, 0.475f, 0.329f), float3(0.839f, 0.612f, 0.455f), float3(0.933f, 0.757f, 0.608f), float3(0.984f, 0.890f, 0.792f),
        float3(0.420f, 0.169f, 0.153f), float3(0.651f, 0.271f, 0.220f), float3(0.851f, 0.424f, 0.298f), float3(0.961f, 0.651f, 0.431f),
        float3(0.259f, 0.129f, 0.188f), float3(0.451f, 0.220f, 0.302f), float3(0.671f, 0.349f, 0.424f), float3(0.871f, 0.565f, 0.608f),
        float3(0.094f, 0.122f, 0.180f), float3(0.169f, 0.220f, 0.310f), float3(0.286f, 0.361f, 0.471f), float3(0.486f, 0.576f, 0.678f),
        float3(0.149f, 0.200f, 0.149f), float3(0.286f, 0.380f, 0.267f), float3(0.486f, 0.580f, 0.420f), float3(1.000f, 0.969f, 0.922f)
    }
};

constant float BAYER4[16] = {
     0.0f/16.0f,  8.0f/16.0f,  2.0f/16.0f, 10.0f/16.0f,
    12.0f/16.0f,  4.0f/16.0f, 14.0f/16.0f,  6.0f/16.0f,
     3.0f/16.0f, 11.0f/16.0f,  1.0f/16.0f,  9.0f/16.0f,
    15.0f/16.0f,  7.0f/16.0f, 13.0f/16.0f,  5.0f/16.0f
};

kernel void cozy_precompute_palettes(
    device float4* paletteLabOut [[buffer(0)]],
    uint2          tid           [[thread_position_in_threadgroup]]
) {
    threadgroup float3 palLab[4][32];
    if (tid.x < 32u && tid.y < 4u) {
        float3 srgb = PALETTES32[tid.y][tid.x];
        palLab[tid.y][tid.x] = linearToOklab(srgbToLinear(srgb));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid.x >= 32u || tid.y >= 4u) return;

    float3 myLab = palLab[tid.y][tid.x];
    float3 target = float3(max(0.10f, myLab.x - 0.25f), myLab.y * 0.82f, myLab.z * 0.78f - 0.025f);
    float bestD = 1e9f;
    uint bestDark = 0u;
    for (uint j = 0u; j < 32u; ++j) {
        float3 cand = palLab[tid.y][j];
        if (cand.x > myLab.x - 0.06f && j != 0u) continue;
        float3 diff = cand - target;
        float d = diff.x * diff.x * 1.6f + (diff.y * diff.y + diff.z * diff.z) * 1.2f;
        if (d < bestD) {
            bestD = d;
            bestDark = j;
        }
    }
    paletteLabOut[tid.y * 32u + tid.x] = float4(myLab, float(bestDark));
}

inline float median9(thread float v[9]) {
    for (int i = 1; i < 9; ++i) {
        float key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            j--;
        }
        v[j + 1] = key;
    }
    return v[4];
}

/// Pass 1: True PixelOE Outline Expansion — FIXED: blocks bright wall bleed from dilating into dark hair!
kernel void pixeloe_preprocess(
    texture2d<float, access::sample> prepCamTex [[texture(0)]],
    texture2d<float, access::sample> parseA     [[texture(1)]],
    texture2d<float, access::sample> parseB     [[texture(2)]],
    texture2d<float, access::write>  outTex     [[texture(3)]],
    constant ShaderParams&           p          [[buffer(0)]],
    constant FaceGeomUniforms&       fg         [[buffer(1)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;
    float2 camUV = zoomedCamUV(uv, p);

    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    float2 stride = invRes * max(1.0f, p.pixelSize * 0.44f);
    float3 center = prepCamTex.sample(linearClamp, uv).rgb;
    float centerL = luma(center);

    float lumas[9];
    float3 minCol = center, maxCol = center;
    float minL = 2.0f, maxL = -1.0f;
    int idx = 0;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 s = prepCamTex.sample(linearClamp, clamp(uv + float2(float(dx), float(dy)) * stride, 0.001f, 0.999f)).rgb;
            float l = luma(s);
            lumas[idx++] = l;
            if (l < minL) { minL = l; minCol = s; }
            if (l > maxL) { maxL = l; maxCol = s; }
        }
    }

    float medL = median9(lumas);
    float darkDist   = max(0.0f, medL - minL);
    float brightDist = max(0.0f, maxL - medL);
    float contrast   = maxL - minL;

    float wDark   = smoothstep(0.07f, 0.28f, darkDist) * clamp((darkDist - brightDist * 0.65f) / (contrast + 1e-4f) + 0.5f, 0.0f, 1.0f);
    float wBright = smoothstep(0.11f, 0.34f, brightDist) * smoothstep(0.50f, 0.24f, medL);

    // Protect cheek skin; strengthen dark silhouette erosion on hair/eyes/brows/glasses!
    float skinCalm = 1.0f - fm.skin * 0.80f - fm.nose * 0.45f;
    float featBoost = 1.0f + clamp(fm.eyes + fm.brows + fm.glasses + fm.hair * 0.40f, 0.0f, 1.2f) * 0.50f;
    float oeGain = clamp(skinCalm * featBoost * p.outlineStrength, 0.0f, 1.35f);

    float3 eroded = mix(center, minCol, clamp(wDark * 0.82f * oeGain, 0.0f, 0.90f));
    // CRITICAL FIX: NEVER dilate bright wall glare into hair (`1.0 - fm.hair * 0.96`)!
    float brightGuard = (1.0f - fm.hair * 0.96f) * (1.0f - fm.skin * 0.65f);
    float3 dilated = mix(eroded, maxCol, clamp(wBright * 0.45f * brightGuard, 0.0f, 0.55f));

    // Preserve crisp eye specular catchlight glints
    if (fm.eyes > 0.25f && maxL > 0.86f && centerL > 0.65f) {
        dilated = mix(dilated, maxCol, 0.85f);
    }

    outTex.write(float4(dilated, 1.0f), gid);
}

/// Pass 2A: Coarse-Grid Skew-Aware Downsample + Chroma-Safe 32-Color OKLab Quantization.
kernel void cozy_pixel_cells(
    texture2d<float, access::sample> prepTex        [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> parseA         [[texture(2)]],
    texture2d<float, access::sample> parseB         [[texture(3)]],
    texture2d<float, access::sample> depthNormalTex [[texture(4)]],
    texture2d<float, access::write>  cellRawOut     [[texture(5)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant FaceGeomUniforms&       fg             [[buffer(1)]],
    constant float4*                 paletteLab     [[buffer(2)]],
    constant ScenePhotometry&        stats          [[buffer(3)]],
    uint2                            cellGid        [[thread_position_in_grid]]
) {
    float cell = max(2.0f, round(p.pixelSize));
    uint gridW = uint(ceil(float(p.srcWidth) / cell));
    uint gridH = uint(ceil(float(p.srcHeight) / cell));
    if (cellGid.x >= gridW || cellGid.y >= gridH) return;
    if (cellGid.x >= cellRawOut.get_width() || cellGid.y >= cellRawOut.get_height()) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 cellCenter = (float2(cellGid) + 0.5f) * cell;
    float2 uv = clamp(cellCenter * invRes, 0.001f, 0.999f);
    float2 camUV = zoomedCamUV(uv, p);

    float2 qOff = invRes * (cell * 0.28f);
    float3 cC  = prepTex.sample(linearClamp, uv).rgb;
    float3 c00 = prepTex.sample(linearClamp, uv + float2(-qOff.x, -qOff.y)).rgb;
    float3 c10 = prepTex.sample(linearClamp, uv + float2( qOff.x, -qOff.y)).rgb;
    float3 c01 = prepTex.sample(linearClamp, uv + float2(-qOff.x,  qOff.y)).rgb;
    float3 c11 = prepTex.sample(linearClamp, uv + float2( qOff.x,  qOff.y)).rgb;

    float lC = luma(cC), l00 = luma(c00), l10 = luma(c10), l01 = luma(c01), l11 = luma(c11);
    float lMean = (lC + l00 + l10 + l01 + l11) * 0.2f;
    float lMin = min(lC, min(min(l00, l10), min(l01, l11)));
    float lMax = max(lC, max(max(l00, l10), max(l01, l11)));
    float3 cMin = cC, cMax = cC;
    if (l00 <= lMin) cMin = c00; if (l10 <= lMin) cMin = c10; if (l01 <= lMin) cMin = c01; if (l11 <= lMin) cMin = c11;
    if (l00 >= lMax) cMax = c00; if (l10 >= lMax) cMax = c10; if (l01 >= lMax) cMax = c01; if (l11 >= lMax) cMax = c11;

    float3 col = (cC * 2.0f + c00 + c10 + c01 + c11) / 6.0f;
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    // Skew-aware PixelOE representative (NEVER pulls bright wall glare into hair!)
    float spread = lMax - lMin;
    if (spread > 0.14f) {
        float lowSkew = (lMean - lMin) / (spread + 1e-4f);
        float hiSkew  = (lMax - lMean) / (spread + 1e-4f);
        float skewGuard = 1.0f - fm.skin * 0.78f;
        if (lowSkew > 0.56f || (fm.hair > 0.35f && spread > 0.20f)) {
            col = mix(col, cMin, smoothstep(0.14f, 0.34f, spread) * 0.65f * skewGuard);
        } else if (hiSkew > 0.64f && fm.hair < 0.25f) {
            col = mix(col, cMax, smoothstep(0.18f, 0.40f, spread) * 0.46f * skewGuard);
        }
    }

    // Crisp 1px pixel-art protagonist eyes + catchlight
    if (fm.eyes > 0.25f) {
        if (lMax > 0.85f && spread > 0.25f) {
            col = float3(1.0f, 0.98f, 0.94f);
        } else if (spread > 0.08f) {
            col = mix(col, cMin, fm.eyes * 0.68f);
        }
    }
    if (fm.brows > 0.35f) {
        col = mix(col, cMin * 0.86f, fm.brows * 0.55f);
    }

    float mask = maskTex.sample(linearClamp, camUV).r;
    float fgFactor = (p.roomSplit != 0u) ? smoothstep(0.24f, 0.74f, mask) : 1.0f;

    // Screen-space 3D normal (both analytic head normal and depth_to_normals are in screen space!)
    float3 N = computeAnalyticFaceNormal(camUV, fg, p);
    float prox = 0.5f;
    if (p.hasDepth != 0u) {
        float4 dn = depthNormalTex.sample(linearClamp, uv);
        N = normalize(mix(dn.xyz, N, fm.allSkin * 0.40f));
        prox = dn.w;
    }

    float3 keyDir = normalize(float3(-0.55f, -0.45f, 0.70f));
    float ndotl = dot(N, keyDir);

    float faceSculpt = (ndotl - 0.54f) * 0.16f * (fm.skin + fm.nose * 0.8f) * fg.headPose.z;
    if (p.hasDepth != 0u && p.depthStrength > 0.01f) {
        faceSculpt += (ndotl - 0.52f) * 0.20f * p.depthStrength * fgFactor * (1.0f - fm.skin * 0.6f);
    }
    col = clamp(col * (1.0f + faceSculpt), 0.0f, 1.0f);

    uint palIdx = min(p.paletteIndex, 3u);
    if (p.roomSplit != 0u) {
        float3 roomTint = (palIdx == 0u) ? float3(0.62f, 0.74f, 1.32f)
                        : (palIdx == 1u) ? float3(0.76f, 0.74f, 1.18f)
                        : (palIdx == 2u) ? float3(0.74f, 1.08f, 0.88f)
                        :                  float3(0.84f, 0.78f, 0.96f);
        float layerDim = p.bgDim;
        if (p.hasDepth != 0u) {
            float depthLayer = smoothstep(0.16f, 0.82f, prox);
            layerDim = mix(p.bgDim * 0.82f, 1.0f, mix(fgFactor, depthLayer, 0.45f * clamp(p.depthStrength, 0.0f, 1.0f)));
        }
        col = mix(col * layerDim * roomTint, col, fgFactor);
    }

    float3 lab = linearToOklab(srgbToLinear(col));
    // Gentle warm/cool hue shift ONLY outside smooth face skin (stops shadows from pushing cheeks into blue!)
    float shadowAmt = smoothstep(0.56f, 0.18f, lab.x);
    float hiAmt     = smoothstep(0.62f, 0.92f, lab.x);
    lab.z += (hiAmt * 0.014f - shadowAmt * 0.014f * (1.0f - fm.allSkin * 0.85f)) * (1.0f - fm.eyes);
    lab.y += (hiAmt * 0.008f) * fm.allSkin;

    float bayer = BAYER4[(cellGid.y & 3u) * 4u + (cellGid.x & 3u)] - 0.5f;
    float localDither = p.ditherStrength * clamp(1.0f - fm.allSkin * 0.86f - fm.feat * 0.95f - fm.hair * 0.75f, 0.0f, 1.0f);
    lab.x = clamp(lab.x + bayer * 0.085f * localDither, 0.0f, 1.0f);

    // Chroma-Preservation + Semantic-Safe 32-Color OKLab Matching:
    //  1. Prevents low-chroma neutral shirts/walls from snapping to neon green/orange!
    //  2. Prevents monitor-glared cheeks from snapping to steel blue!
    //  3. Keeps real colorful shirts and all Fitzpatrick I-VI skin tones 100% vibrant!
    uint palBase = palIdx * 32u;
    float pixC = length(lab.yz);
    float neutralGuard = clamp((0.068f - pixC) / 0.048f, 0.0f, 1.0f);
    float skinHueGuard = clamp(fm.skin + fm.nose * 0.85f, 0.0f, 1.0f);
    float wL = mix(1.65f, 1.85f, fm.allSkin);
    float wC = 1.25f;

    float bestDist = 1e9f;
    uint bestIdx = 0u;

    for (uint i = 0u; i < 32u; ++i) {
        float3 cand = paletteLab[palBase + i].xyz;
        float3 diff = lab - cand;
        float candC = length(cand.yz);

        // Penalize hallucinating extra saturation onto neutral/low-chroma pixels
        float overChroma = max(0.0f, candC - pixC - 0.015f);
        float chromaPen = overChroma * overChroma * (1.5f + 6.0f * neutralGuard);

        // Soft semantic guard on face skin: cool blue/green swatches get penalized so monitor glare never turns cheeks blue
        float coolSwatch = clamp(-cand.y * 12.0f, 0.0f, 1.0f) + clamp(-cand.z * 10.0f, 0.0f, 1.0f);
        float skinPen = skinHueGuard * coolSwatch * 0.055f;

        float d = diff.x * diff.x * wL + (diff.y * diff.y + diff.z * diff.z) * wC + chromaPen + skinPen;
        if (d < bestDist) {
            bestDist = d;
            bestIdx = i;
        }
    }

    float3 bestColor = PALETTES32[palIdx][bestIdx];
    cellRawOut.write(float4(bestColor, float(bestIdx) / 31.0f), cellGid);
}

kernel void cozy_pixel_stabilize(
    texture2d<float, access::read>   cellRawTex  [[texture(0)]],
    texture2d<float, access::read>   cellPrevTex [[texture(1)]],
    texture2d<float, access::sample> maskTex     [[texture(2)]],
    texture2d<float, access::sample> parseA      [[texture(3)]],
    texture2d<float, access::sample> parseB      [[texture(4)]],
    texture2d<float, access::write>  cellNextOut [[texture(5)]],
    constant ShaderParams&           p           [[buffer(0)]],
    constant FaceGeomUniforms&       fg          [[buffer(1)]],
    constant float4*                 paletteLab  [[buffer(2)]],
    uint2                            cellGid     [[thread_position_in_grid]]
) {
    float cell = max(2.0f, round(p.pixelSize));
    uint gridW = min(cellNextOut.get_width(),  uint(ceil(float(p.srcWidth) / cell)));
    uint gridH = min(cellNextOut.get_height(), uint(ceil(float(p.srcHeight) / cell)));
    if (cellGid.x >= gridW || cellGid.y >= gridH) return;

    uint palIdx = min(p.paletteIndex, 3u);
    uint palBase = palIdx * 32u;

    float4 curSample = cellRawTex.read(cellGid);
    uint curIdx = uint(clamp(round(curSample.a * 31.0f), 0.0f, 31.0f));

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = clamp((float2(cellGid) + 0.5f) * cell * invRes, 0.001f, 0.999f);
    float2 camUV = zoomedCamUV(uv, p);
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;
    FaceMasks fm = sampleFaceParseDual(parseA, parseB, camUV, fg, p);

    // 1. Orphan-pixel cluster cleanup on smooth skin & hair
    if ((fm.skin > 0.45f || fm.hair > 0.50f) && fm.feat < 0.15f && fm.glasses < 0.20f) {
        uint2 cL = uint2(max(int(cellGid.x) - 1, 0), cellGid.y);
        uint2 cR = uint2(min(cellGid.x + 1u, gridW - 1u), cellGid.y);
        uint2 cU = uint2(cellGid.x, max(int(cellGid.y) - 1, 0));
        uint2 cD = uint2(cellGid.x, min(cellGid.y + 1u, gridH - 1u));

        uint iL = uint(clamp(round(cellRawTex.read(cL).a * 31.0f), 0.0f, 31.0f));
        uint iR = uint(clamp(round(cellRawTex.read(cR).a * 31.0f), 0.0f, 31.0f));
        uint iU = uint(clamp(round(cellRawTex.read(cU).a * 31.0f), 0.0f, 31.0f));
        uint iD = uint(clamp(round(cellRawTex.read(cD).a * 31.0f), 0.0f, 31.0f));

        if (curIdx != iL && curIdx != iR && curIdx != iU && curIdx != iD) {
            if (iL == iR && (iL == iU || iL == iD)) curIdx = iL;
            else if (iU == iD && (iU == iL || iU == iR)) curIdx = iU;
        }
    }

    // 2. Temporal palette hysteresis
    if (p.hasTemporalPrev != 0u) {
        float4 prevSample = cellPrevTex.read(cellGid);
        uint prevIdx = uint(clamp(round(prevSample.a * 31.0f), 0.0f, 31.0f));
        if (prevIdx != curIdx) {
            float3 curLab  = paletteLab[palBase + curIdx].xyz;
            float3 prevLab = paletteLab[palBase + prevIdx].xyz;
            float delta = length(curLab - prevLab);
            float deadband = mix(0.055f, 0.088f, max(fm.allSkin, fm.hair)) * (1.0f - fm.feat * 0.70f);
            if (delta < deadband) {
                curIdx = prevIdx;
            }
        }
    }

    // 3. Selective Outlining ("Sel-Out") with mirror-aligned dxSign neighbor lookup
    uint finalIdx = curIdx;
    if (p.roomSplit != 0u && p.outlineStrength > 0.1f) {
        float mask = maskTex.sample(linearClamp, camUV).r;
        float2 stepMask = camStepPerOutPixel(p) * cell;
        float mL = maskTex.sample(linearClamp, camUV + float2(-stepMask.x * dxSign, 0.0f)).r;
        float mR = maskTex.sample(linearClamp, camUV + float2( stepMask.x * dxSign, 0.0f)).r;
        float mU = maskTex.sample(linearClamp, camUV + float2(0.0f, -stepMask.y)).r;
        float mD = maskTex.sample(linearClamp, camUV + float2(0.0f,  stepMask.y)).r;
        float maxN = max(max(mL, mR), max(mU, mD));
        if (mask < 0.46f && maxN > 0.64f) {
            uint2 interiorGid = cellGid;
            if (mL >= maxN)      interiorGid = uint2(max(int(cellGid.x) - 1, 0), cellGid.y);
            else if (mR >= maxN) interiorGid = uint2(min(cellGid.x + 1u, gridW - 1u), cellGid.y);
            else if (mU >= maxN) interiorGid = uint2(cellGid.x, max(int(cellGid.y) - 1, 0));
            else                 interiorGid = uint2(cellGid.x, min(cellGid.y + 1u, gridH - 1u));
            uint innerIdx = uint(clamp(round(cellRawTex.read(interiorGid).a * 31.0f), 0.0f, 31.0f));
            finalIdx = uint(clamp(round(paletteLab[palBase + innerIdx].w), 0.0f, 31.0f));
        }
    }

    float3 outRGB = PALETTES32[palIdx][finalIdx];
    cellNextOut.write(float4(outRGB, float(finalIdx) / 31.0f), cellGid);
}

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
    float2 local = fract(float2(gid) / cell);
    float scanline = 1.0f - 0.032f * smoothstep(0.80f, 1.0f, local.y);
    float2 vigUV = (float2(gid) / float2(p.srcWidth, p.srcHeight)) * 2.0f - 1.0f;
    float vig = 1.0f - dot(vigUV * float2(0.75f, 0.90f), vigUV * float2(0.75f, 0.90f)) * 0.14f;

    outTex.write(float4(clamp(col * scanline * vig, 0.0f, 1.0f), 1.0f), gid);
}
