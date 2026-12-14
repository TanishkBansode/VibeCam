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

inline float4 sampleFaceParseSmooth(texture2d<float, access::sample> parseTex, float2 camUV, float4 cropRect, uint hasFaceParse) {
    if (hasFaceParse == 0u || cropRect.z <= 1e-4f || cropRect.w <= 1e-4f) return float4(0.0f);
    float2 pUV = (camUV - cropRect.xy) / cropRect.zw;
    if (pUV.x <= 0.005f || pUV.x >= 0.995f || pUV.y <= 0.005f || pUV.y >= 0.995f) return float4(0.0f);
    float fadeX = smoothstep(0.005f, 0.05f, pUV.x) * smoothstep(0.995f, 0.95f, pUV.x);
    float fadeY = smoothstep(0.005f, 0.05f, pUV.y) * smoothstep(0.995f, 0.95f, pUV.y);
    float2 e = float2(4.5f / 512.0f);
    float4 c = parseTex.sample(linearClamp, pUV) * 2.0f;
    c += parseTex.sample(linearClamp, pUV + float2(-e.x,  0.0f));
    c += parseTex.sample(linearClamp, pUV + float2( e.x,  0.0f));
    c += parseTex.sample(linearClamp, pUV + float2( 0.0f, -e.y));
    c += parseTex.sample(linearClamp, pUV + float2( 0.0f,  e.y));
    return (c / 6.0f) * (fadeX * fadeY);
}

inline float luma(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

inline float2 safeNormalize(float2 v) {
    float len = length(v);
    return (len > 1e-5f) ? (v / len) : float2(1.0f, 0.0f);
}

inline float hash21(float2 p) {
    p = fract(p * float2(123.34f, 456.21f));
    p += dot(p, p + 45.32f);
    return fract(p.x * p.y);
}

kernel void spider_structure_tensor(
    texture2d<float, access::sample> prepCamTex [[texture(0)]],
    texture2d<float, access::write>  tensorTex  [[texture(1)]],
    constant ShaderParams&           p          [[buffer(0)]],
    uint2                            gid        [[thread_position_in_grid]]
) {
    if (gid.x >= p.srcWidth || gid.y >= p.srcHeight) return;

    float2 invRes = 1.0f / float2(p.srcWidth, p.srcHeight);
    float2 uv = (float2(gid) + 0.5f) * invRes;

    float E = 0.0f, F = 0.0f, G = 0.0f;
    float centerL = luma(prepCamTex.sample(linearClamp, uv).rgb);

    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            float2 c = uv + float2(float(ox), float(oy)) * invRes * 1.5f;
            float3 tl = prepCamTex.sample(linearClamp, c + float2(-invRes.x, -invRes.y)).rgb;
            float3 tc = prepCamTex.sample(linearClamp, c + float2(     0.0f, -invRes.y)).rgb;
            float3 tr = prepCamTex.sample(linearClamp, c + float2( invRes.x, -invRes.y)).rgb;
            float3 ml = prepCamTex.sample(linearClamp, c + float2(-invRes.x,      0.0f)).rgb;
            float3 mr = prepCamTex.sample(linearClamp, c + float2( invRes.x,      0.0f)).rgb;
            float3 bl = prepCamTex.sample(linearClamp, c + float2(-invRes.x,  invRes.y)).rgb;
            float3 bc = prepCamTex.sample(linearClamp, c + float2(     0.0f,  invRes.y)).rgb;
            float3 br = prepCamTex.sample(linearClamp, c + float2( invRes.x,  invRes.y)).rgb;

            float3 gx = (-tl - 2.0f * ml - bl + tr + 2.0f * mr + br) * 0.25f;
            float3 gy = (-tl - 2.0f * tc - tr + bl + 2.0f * bc + br) * 0.25f;

            float w = (ox == 0 && oy == 0) ? 2.0f : 1.0f;
            E += w * dot(gx, gx);
            F += w * dot(gx, gy);
            G += w * dot(gy, gy);
        }
    }

    float disc = sqrt(max(0.0f, (E - G) * (E - G) + 4.0f * F * F));
    float l1 = 0.5f * (E + G + disc);
    float l2 = 0.5f * (E + G - disc);

    float2 dir = safeNormalize(float2(l1 - E, -F));
    float aniso = (l1 + l2 > 1e-5f) ? clamp((l1 - l2) / (l1 + l2), 0.0f, 1.0f) : 0.0f;

    tensorTex.write(float4(dir.x, dir.y, aniso, centerL), gid);
}

/// Cohesive 4-Quadrant Anisotropic Kuwahara:
/// Smoothly tightens brush radius on face (2.4px) & eyes (1.6px) instead of pasting raw selfie!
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
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float3 centerCol = clamp(prepCamTex.sample(linearClamp, uv).rgb, 0.0f, 1.0f);
    float4 fp = sampleFaceParseSmooth(faceParseTex, camUV, cropRect, p.hasFaceParse);
    float skinP = fp.r;
    float eyeP  = fp.g;
    float lipP  = fp.b;

    float4 t = tensorTex.sample(linearClamp, uv);
    float mask = maskTex.sample(linearClamp, camUV).r;

    // Smoothly taper brush radius from room (5px) -> body (4px) -> face skin (2.6px) -> eyes/lips (1.6px)
    // Keeps your face genuinely hand-painted in the EXACT same art language (zero raw-selfie seam!)
    float baseR = clamp(p.kuwaharaRadius, 2.0f, 5.0f);
    float radius = (p.roomSplit != 0u) ? mix(baseR * 1.25f, baseR, smoothstep(0.2f, 0.8f, mask)) : baseR;
    radius = mix(radius, 2.5f, clamp(skinP, 0.0f, 1.0f));
    radius = mix(radius, 1.6f, clamp(eyeP + lipP, 0.0f, 1.0f));

    float a = radius * clamp(1.0f + t.z * 0.75f, 0.6f, 1.75f);
    float b = radius * clamp(1.0f / (1.0f + t.z * 0.75f), 0.55f, 1.3f);
    float invA = 1.0f / max(a, 1.0f);
    float invB = 1.0f / max(b, 1.0f);
    float cosT = t.x;
    float sinT = t.y;

    float3 m0 = float3(0.0f), m1 = float3(0.0f), m2 = float3(0.0f), m3 = float3(0.0f);
    float3 s0 = float3(0.0f), s1 = float3(0.0f), s2 = float3(0.0f), s3 = float3(0.0f);
    float  w0 = 0.0f, w1 = 0.0f, w2 = 0.0f, w3 = 0.0f;

    int maxR = int(ceil(radius));

    for (int y = -maxR; y <= maxR; ++y) {
        for (int x = -maxR; x <= maxR; ++x) {
            float2 offset = float2(float(x), float(y));
            float2 rot = float2(
                 cosT * offset.x + sinT * offset.y,
                -sinT * offset.x + cosT * offset.y
            );
            float2 ell = float2(rot.x * invA, rot.y * invB);
            float r2 = dot(ell, ell);
            if (r2 > 1.0f) continue;

            float3 c = clamp(prepCamTex.sample(linearClamp, uv + offset * invRes).rgb, 0.0f, 1.0f);
            float3 c2 = c * c;
            float rw = exp(-2.2f * r2);

            float px = max(0.0f,  ell.x + 0.25f);
            float nx = max(0.0f, -ell.x + 0.25f);
            float py = max(0.0f,  ell.y + 0.25f);
            float ny = max(0.0f, -ell.y + 0.25f);

            float q0 = rw * px * py;
            float q1 = rw * nx * py;
            float q2 = rw * nx * ny;
            float q3 = rw * px * ny;

            m0 += c * q0; s0 += c2 * q0; w0 += q0;
            m1 += c * q1; s1 += c2 * q1; w1 += q1;
            m2 += c * q2; s2 += c2 * q2; w2 += q2;
            m3 += c * q3; s3 += c2 * q3; w3 += q3;
        }
    }

    float3 mean0 = m0 / max(w0, 1e-5f);
    float3 var0  = max(float3(0.0f), (s0 / max(w0, 1e-5f)) - mean0 * mean0);
    float  k0    = (var0.r + var0.g + var0.b) * 85.0f;
    float  k02   = k0 * k0;
    float  wt0   = (w0 > 1e-5f) ? (1.0f / (1.0f + k02 * k02)) : 0.0f;

    float3 mean1 = m1 / max(w1, 1e-5f);
    float3 var1  = max(float3(0.0f), (s1 / max(w1, 1e-5f)) - mean1 * mean1);
    float  k1    = (var1.r + var1.g + var1.b) * 85.0f;
    float  k12   = k1 * k1;
    float  wt1   = (w1 > 1e-5f) ? (1.0f / (1.0f + k12 * k12)) : 0.0f;

    float3 mean2 = m2 / max(w2, 1e-5f);
    float3 var2  = max(float3(0.0f), (s2 / max(w2, 1e-5f)) - mean2 * mean2);
    float  k2    = (var2.r + var2.g + var2.b) * 85.0f;
    float  k22   = k2 * k2;
    float  wt2   = (w2 > 1e-5f) ? (1.0f / (1.0f + k22 * k22)) : 0.0f;

    float3 mean3 = m3 / max(w3, 1e-5f);
    float3 var3  = max(float3(0.0f), (s3 / max(w3, 1e-5f)) - mean3 * mean3);
    float  k3    = (var3.r + var3.g + var3.b) * 85.0f;
    float  k32   = k3 * k3;
    float  wt3   = (w3 > 1e-5f) ? (1.0f / (1.0f + k32 * k32)) : 0.0f;

    float totalW = wt0 + wt1 + wt2 + wt3;
    float3 kuwaharaRGB = (totalW > 1e-6f)
        ? ((mean0 * wt0 + mean1 * wt1 + mean2 * wt2 + mean3 * wt3) / totalW)
        : centerCol;

    // Gentle clarity blend ONLY on eyes so gaze stays bright while face stays 100% painted cel art!
    float3 outRGB = mix(kuwaharaRGB, centerCol, clamp(eyeP * 0.45f, 0.0f, 0.45f));
    paintTex.write(float4(outRGB, 1.0f), gid);
}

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
    float2 camUV = zoomedCamUV(uv, p.zoom, p.mirror);

    float z = max(1.0f, p.zoom);
    float2 stepMask = invRes / z;
    float dxSign = (p.mirror != 0u) ? -1.0f : 1.0f;

    float4 fp = sampleFaceParseSmooth(faceParseTex, camUV, cropRect, p.hasFaceParse);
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
    float2 maskGrad = float2(mR - mL, mD - mU);
    float edgeBand = clamp(length(maskGrad) * 2.05f, 0.0f, 1.0f);

    float4 dn = depthNormalTex.sample(linearClamp, uv);
    float3 N = dn.xyz;
    float prox = dn.w;

    float depthCliff = 0.0f;
    if (p.hasDepth != 0u) {
        float pL = depthNormalTex.sample(linearClamp, uv + float2(-2.5f * invRes.x, 0.0f)).w;
        float pR = depthNormalTex.sample(linearClamp, uv + float2( 2.5f * invRes.x, 0.0f)).w;
        float pU = depthNormalTex.sample(linearClamp, uv + float2(0.0f, -2.5f * invRes.y)).w;
        float pD = depthNormalTex.sample(linearClamp, uv + float2(0.0f,  2.5f * invRes.y)).w;
        depthCliff = smoothstep(0.075f, 0.22f, length(float2(pR - pL, pD - pU))) * clamp(p.depthStrength, 0.0f, 1.2f) * (1.0f - skinP * 0.80f);
    }

    float2 normGrad = safeNormalize(maskGrad);
    float rimWarm = clamp(dot(normGrad, normalize(float2(-0.7f, -0.7f))), 0.0f, 1.0f);
    float rimCool = clamp(dot(normGrad, normalize(float2( 0.8f, -0.4f))), 0.0f, 1.0f);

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
        normalRim = (rimColB * clamp(-N.x, 0.0f, 1.0f) + rimColA * clamp(N.x, 0.0f, 1.0f)) * grazing * 1.40f * fgMask * p.depthStrength * (1.0f - skinP * 0.40f);
    }

    // Cohesive Spider-Verse cel planes on BOTH face (0.36) and body (0.48) — zero raw-selfie mismatch!
    float L = luma(painted);
    float qL = floor(L * 5.0f + 0.5f) / 5.0f;
    float smoothCelL = mix(L, qL, mix(0.48f, 0.36f, skinP));
    float3 celCol = painted * (smoothCelL / max(L, 1e-4f));

    float3 gray = float3(smoothCelL);
    float3 fgCol = mix(gray, celCol, mix(1.24f, 1.18f, skinP));
    float bgDepthFade = (p.hasDepth != 0u) ? mix(0.75f, 1.05f, prox) : 1.0f;
    float3 bgCol = mix(paperShadow, mix(gray, celCol, 0.62f) * (p.bgDim + 0.20f) * bgDepthFade, 0.72f);
    float3 col = mix(bgCol, fgCol, fgMask);

    // Subtle soft Ben-Day shadow dots on deep jaw/cheek shadows (0.30x) so face integrates into the print!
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

    // Real Neural Comic Inking (Informative Drawings) when ready, with clean DoG fallback
    float inkEdge = 0.0f;
    if (p.hasLineArt != 0u) {
        float rawLine = lineArtTex.sample(linearClamp, camUV).r;
        float neuralInk = smoothstep(0.16f, 0.52f, rawLine);
        // Delicate illustrated ink on face skin (0.52), crisp on eyes/brows (0.85), bold on clothes/hands/room (0.90)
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
