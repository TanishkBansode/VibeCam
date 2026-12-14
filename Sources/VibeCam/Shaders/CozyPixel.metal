#include <metal_stdlib>
using namespace metal;

struct ShaderParams {
    uint  mode;
    uint  paletteIndex;
    uint  mirror;
    uint  roomSplit;
    float pixelSize;
    float ditherStrength;
    float bgDim;
    float outlineStrength;
    float rimStrength;
    float halftoneScale;
    float kuwaharaRadius;
    float time;
    uint  srcWidth;
    uint  srcHeight;
    uint  hasDepth;
    uint  hasFaceParse;
    float zoom;
    float lightLift;
    float depthStrength;
    float dispMin;
    float dispMax;
    float inkContrast;
    float portraitBeauty;
    uint  hasLineArt;
};

constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

inline float2 zoomedCamUV(float2 uv, float zoom, uint mirror) {
    float z = max(1.0f, zoom);
    float2 zuv = (uv - 0.5f) / z + 0.5f;
    if (mirror != 0u) zuv.x = 1.0f - zuv.x;
    return clamp(zuv, 0.001f, 0.999f);
}

inline float4 sampleFaceParse(texture2d<float, access::sample> parseTex, float2 camUV, float4 cropRect, uint hasFaceParse) {
    if (hasFaceParse == 0u || cropRect.z <= 1e-4f || cropRect.w <= 1e-4f) return float4(0.0f);
    float2 pUV = (camUV - cropRect.xy) / cropRect.zw;
    if (pUV.x <= 0.005f || pUV.x >= 0.995f || pUV.y <= 0.005f || pUV.y >= 0.995f) return float4(0.0f);
    float fadeX = smoothstep(0.005f, 0.045f, pUV.x) * smoothstep(0.995f, 0.955f, pUV.x);
    float fadeY = smoothstep(0.005f, 0.045f, pUV.y) * smoothstep(0.995f, 0.955f, pUV.y);
    return parseTex.sample(linearClamp, pUV) * (fadeX * fadeY);
}

inline float luminance(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float3 srgbToLinear(float3 c) {
    return pow(clamp(c, 1e-6f, 1.0f), float3(2.2f));
}

inline float3 linearToOklab(float3 c) {
    float l = 0.4122214708f * c.r + 0.5363325363f * c.g + 0.0514459929f * c.b;
    float m = 0.2119034982f * c.r + 0.6806995451f * c.g + 0.1073969566f * c.b;
    float s = 0.0883024619f * c.r + 0.2817188376f * c.g + 0.6299787005f * c.b;

    float l_ = pow(max(l, 1e-6f), 1.0f / 3.0f);
    float m_ = pow(max(m, 1e-6f), 1.0f / 3.0f);
    float s_ = pow(max(s, 1e-6f), 1.0f / 3.0f);

    return float3(
        0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
        1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
        0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_
    );
}

// Unified 16-Color Lospec-Grade Artist Palettes:
// Cool room tones + 5-step warm portrait skin ramp + natural rose lips + dark ink live cleanly together!
constant float3 PALETTES16[4][16] = {
    // 0: Tokyo Night 16 (Indigo IDE Room + Warm Skin + Rose Lips + Neon Accents)
    {
        float3(0.075f, 0.078f, 0.122f), // #13141f Deep Ink
        float3(0.122f, 0.137f, 0.208f), // #1f2335 Night Shadow
        float3(0.204f, 0.231f, 0.345f), // #343b58 Storm Indigo
        float3(0.337f, 0.373f, 0.537f), // #565f89 Cool Slate
        float3(0.231f, 0.431f, 0.647f), // #3b6ea5 Deep Cyan-Blue
        float3(0.478f, 0.635f, 0.969f), // #7aa2f7 Tokyo Blue
        float3(0.733f, 0.604f, 0.969f), // #bb9af7 Lavender Accent
        float3(0.278f, 0.180f, 0.204f), // #472e34 Deep Warm Umber Shadow
        float3(0.451f, 0.286f, 0.275f), // #734946 Warm Terracotta Shadow
        float3(0.651f, 0.431f, 0.345f), // #a66e58 Warm Tan Skin
        float3(0.851f, 0.624f, 0.486f), // #d99f7c Golden Peach Skin
        float3(0.949f, 0.800f, 0.690f), // #f2ccb0 Luminous Skin Light
        float3(0.620f, 0.310f, 0.361f), // #9e4f5c Muted Rose Lip Shadow
        float3(0.831f, 0.455f, 0.494f), // #d4747e Natural Warm Rose Lip
        float3(0.910f, 0.875f, 0.835f), // #e8dfd5 Warm Cream
        float3(0.980f, 0.965f, 0.941f)  // #faf6f0 Crisp Highlight
    },
    // 1: Warm Sunset 16 (Golden Hour Portrait + Deep Teal Room)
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
    // 2: Game Boy Lush 16 (Smooth Retro Olive-Sage-Ivory Handheld)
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
    // 3: Lo-Fi Espresso 16 (Cozy Cafe Studio)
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

/// Pass 1: Contrast-Aware PixelOE Outline Expansion on already-prepped studio `prepCamTex`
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
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p.hasFaceParse);
    float skinP = fp.r;

    float2 stride = invRes * max(1.0f, p.pixelSize * 0.42f);
    float3 center = prepCamTex.sample(linearClamp, uv).rgb;
    float centerL = luminance(center);

    float3 minCol = center;
    float3 maxCol = center;
    float minL = centerL;
    float maxL = centerL;
    float sumL = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float3 s = prepCamTex.sample(linearClamp, uv + float2(float(dx), float(dy)) * stride).rgb;
            float l = luminance(s);
            sumL += l;
            if (l < minL) { minL = l; minCol = s; }
            if (l > maxL) { maxL = l; maxCol = s; }
        }
    }

    float meanL = sumL / 9.0f;
    float contrast = maxL - minL;
    float darkSkew = clamp((meanL - minL) / (contrast + 1e-4f), 0.0f, 1.0f);
    float brightSkew = clamp((maxL - meanL) / (contrast + 1e-4f), 0.0f, 1.0f);

    // Keep PixelOE outline expansion crisp on eyes, brows, hair & clothes; gentle on pixel-exact skin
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

/// Pass 2: True 2x2 Sub-Cell Block Downsampling + Unified 16-Color OKLab Matching + Zero Dual-Palette Seams!
kernel void cozy_pixel_render(
    texture2d<float, access::sample> prepTex        [[texture(0)]],
    texture2d<float, access::sample> maskTex        [[texture(1)]],
    texture2d<float, access::sample> faceParseTex   [[texture(2)]],
    texture2d<float, access::sample> depthNormalTex [[texture(3)]],
    texture2d<float, access::write>  outTex         [[texture(4)]],
    constant ShaderParams&           p              [[buffer(0)]],
    constant float4&                 cropRect       [[buffer(1)]],
    uint2                            gid            [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float cell = max(2.0f, round(p.pixelSize));
    float2 cellIdx = floor(float2(gid) / cell);
    float2 cellCenter = (cellIdx + 0.5f) * cell;
    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = cellCenter * invRes;

    // 2x2 sub-cell block sampling eliminates pixel aliasing and keeps eyes/lips clean!
    float2 qOff = invRes * (cell * 0.25f);
    float3 c00 = prepTex.sample(linearClamp, uv + float2(-qOff.x, -qOff.y)).rgb;
    float3 c10 = prepTex.sample(linearClamp, uv + float2( qOff.x, -qOff.y)).rgb;
    float3 c01 = prepTex.sample(linearClamp, uv + float2(-qOff.x,  qOff.y)).rgb;
    float3 c11 = prepTex.sample(linearClamp, uv + float2( qOff.x,  qOff.y)).rgb;
    float3 col = (c00 + c10 + c01 + c11) * 0.25f;

    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);
    float mask = maskTex.sample(linearClamp, camUV).r;
    float4 fp = sampleFaceParse(faceParseTex, camUV, cropRect, p.hasFaceParse);
    float skinP = fp.r;
    float eyeP  = fp.g;

    // On eyes/brows, bias toward sharpest dark sub-pixel so pupils & lashes stay defined at 5px scale!
    if (eyeP > 0.35f) {
        float3 darkest = c00;
        if (luminance(c10) < luminance(darkest)) darkest = c10;
        if (luminance(c01) < luminance(darkest)) darkest = c01;
        if (luminance(c11) < luminance(darkest)) darkest = c11;
        col = mix(col, darkest, eyeP * 0.45f);
    }

    float4 dn = depthNormalTex.sample(linearClamp, uv);
    float3 N = dn.xyz;
    float prox = dn.w;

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

        float z = max(1.0f, p.zoom);
        float2 stepMask = float2(cell * invRes.x, cell * invRes.y) / z;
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

    // Rock-steady 4x4 Bayer dithering (gentle on pixel-exact face skin, crisp on room & clothes)
    uint bx = uint(cellIdx.x) & 3u;
    uint by = uint(cellIdx.y) & 3u;
    float bayer = BAYER4[by * 4u + bx] - 0.5f;
    float localDither = p.ditherStrength * (1.0f - skinP * 0.75f);

    float3 lab = linearToOklab(srgbToLinear(col));
    lab.x = clamp(lab.x + bayer * 0.10f * localDither, 0.0f, 1.0f);

    // ONE UNIFIED 16-COLOR PALETTE MATCH — zero dual-palette seams, zero blue lips, zero wall halos!
    uint palIdx = min(p.paletteIndex, 3u);
    float bestDist = 1e9f;
    float3 bestColor = PALETTES16[palIdx][0];

    for (uint i = 0; i < 16; ++i) {
        float3 cand = PALETTES16[palIdx][i];
        float3 candLab = linearToOklab(srgbToLinear(cand));
        float3 diff = lab - candLab;
        // Balanced OKLab metric preserves hue fidelity so warm skin/rose lips never snap to slate blue!
        float d = diff.x * diff.x * 1.15f + (diff.y * diff.y + diff.z * diff.z) * 1.65f;
        if (d < bestDist) {
            bestDist = d;
            bestColor = cand;
        }
    }

    if (isOutline > 0.5f && p.outlineStrength > 0.1f) {
        bestColor = PALETTES16[palIdx][0];
    }

    float localY = fract(float(gid.y) / cell);
    float scanline = 1.0f - 0.045f * smoothstep(0.78f, 1.0f, localY);
    bestColor *= scanline;

    outTex.write(float4(bestColor, 1.0f), gid);
}
