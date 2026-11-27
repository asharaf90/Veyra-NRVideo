// SPDX-License-Identifier: GPL-3.0-only
// Camera-aligned DLSS frame generation for 30 fps video.
//
// DLSS FG on video trusts only the two pictures (it ignores vectors, depth and camera; J0 2026-10-12
// and the 2026-11-27 camera experiments). Its own motion estimation holds up to ~80 px per frame
// and breaks past ~120 px, which is exactly a fast 30 fps camera pan (~150-180 px at 4K). So the
// pan is taken out of what it has to estimate:
//   mode 0  fit an affine current->previous camera transform to the FG motion field (one group,
//           robust: Cauchy re-weighting with the previous iteration's fit; run three times)
//   mode 1  warp the previous frame into the current frame's view ("aligned previous"); the graph
//           gives it to DLSS FG with reset, then the real current frame, so DLSS FG interpolates a
//           pair whose background is still
//           (two layers: the world camera-aligned, on-screen-still pixels such as the character
//           left in place, so neither makes the full pan in the pair DLSS FG sees)
//   mode 2  per generated frame at time t: move the world layer back by the fraction of the camera
//           motion that time t has (exact for the affine); the screen layer stays where it is
// In game 27 Nov the one-layer version cleaned the world but made the character travel the full pan.
// Harness (FgMotionBoundaryTests aligned-still, 150 px pan): background error 10.9 -> 0.57,
// silhouette band 7.18 -> 5.99, character interior exact.
Texture2D<float2> motion : register(t0);        // work extent, current->previous pixels
Texture2D<float4> previousFrame : register(t1);
Texture2D<float4> currentFrame : register(t2);
Texture2D<float4> generated : register(t3);     // mode 2: copy of DLSS FG's output
RWTexture2D<uint> fit : register(u0);           // 16 x 1: asuint(a0..a5) normalised affine, 6 valid,
                                                // 7 asuint(samples), 8 asuint(mean camera px)
RWTexture2D<float4> output : register(u1);      // mode 1: aligned previous; mode 2: the generated frame
SamplerState pointClamp : register(s0);
SamplerState linearClamp : register(s1);

cbuffer FgAlignConstants : register(b0)
{
    uint workW;
    uint workH;
    uint mode;
    uint iteration;   // mode 0: 0 = unweighted start
    float sigma;      // mode 0: Cauchy scale in pixels
    float t;          // mode 2: generated frame time (0 previous, 1 current)
    uint flags;       // unused
    uint unused;
};

static const uint GW = 128, GH = 72;

bool usable(float2 v) { return all(abs(v) < 4096.0) && all(v == v); }
float2 centre() { return float2(workW, workH) * 0.5; }
float halfW() { return float(workW) * 0.5; }

// Affine in normalised coordinates (both axes scaled by half the width): P' = A * (X, Y, 1).
void loadFit(out float a[6], out bool valid)
{
    [unroll] for (uint i = 0; i < 6; ++i) a[i] = asfloat(fit[uint2(i, 0)]);
    valid = fit[uint2(6, 0)] != 0;
}
// Current pixel -> previous pixel.
float2 toPrevious(float2 x, float a[6])
{
    const float2 n = (x - centre()) / halfW();
    const float2 p = float2(a[0] * n.x + a[1] * n.y + a[2], a[3] * n.x + a[4] * n.y + a[5]);
    return p * halfW() + centre();
}

bool inside(float2 p) { return all(p >= 0) && all(p <= float2(workW, workH)); }

// Screen layer weight: 1 where the motion is nearer zero than the camera motion (on screen in the
// same place in both frames: the tracked character, the HUD), 0 where it follows the camera.
// Only meaningful while the camera moves; slow pans leave everything to DLSS FG.
float screenLayer(float2 x, float a[6])
{
    const int2 xi = clamp(int2(x), int2(0, 0), int2(workW - 1, workH - 1));
    const float2 v = motion.Load(int3(xi, 0));
    const float2 cam = toPrevious(x, a) - x;
    const float c = length(cam);
    if (!usable(v) || c < 24.0) return 0.0;
    return smoothstep(-0.15, 0.15, (length(v - cam) - length(v)) / c) * smoothstep(24.0, 48.0, c);
}
// Dilated a few pixels so the character's edge never falls into the camera layer.
float stillAround(float2 x, float a[6])
{
    float m = 0.0;
    [unroll] for (int j = -1; j <= 1; ++j) [unroll] for (int i = -1; i <= 1; ++i)
        m = max(m, screenLayer(x + float2(i, j) * 6.0, a));
    return m;
}

groupshared float waveSums[32][12];

[numthreads(32, 32, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (mode == 0) {
        float a[6]; bool valid; loadFit(a, valid);
        const bool weighted = iteration > 0 && valid;
        float s[12];
        [unroll] for (uint k = 0; k < 12; ++k) s[k] = 0;
        for (uint i = gi; i < GW * GH; i += 1024) {
            const float2 x = (float2(i % GW, i / GW) + 0.5) * float2(workW, workH) / float2(GW, GH);
            const float2 v = motion.Load(int3(int2(x), 0));
            if (!usable(v)) continue;
            const float2 n = (x - centre()) / halfW();
            const float2 u = (x + v - centre()) / halfW();
            float w = 1.0;
            if (weighted) {
                const float2 pred = float2(a[0] * n.x + a[1] * n.y + a[2], a[3] * n.x + a[4] * n.y + a[5]);
                const float r = length(pred - u) * halfW() / sigma;
                w = 1.0 / (1.0 + r * r);
            }
            s[0] += w * n.x * n.x; s[1] += w * n.x * n.y; s[2] += w * n.x;
            s[3] += w * n.y * n.y; s[4] += w * n.y;       s[5] += w;
            s[6] += w * n.x * u.x; s[7] += w * n.y * u.x; s[8] += w * u.x;
            s[9] += w * n.x * u.y; s[10] += w * n.y * u.y; s[11] += w * u.y;
        }
        [unroll] for (uint k2 = 0; k2 < 12; ++k2) s[k2] = WaveActiveSum(s[k2]);
        const uint wave = gi / WaveGetLaneCount();
        if (WaveIsFirstLane()) { [unroll] for (uint k3 = 0; k3 < 12; ++k3) waveSums[wave][k3] = s[k3]; }
        GroupMemoryBarrierWithGroupSync();
        if (gi != 0) return;
        const uint waves = (1024 + WaveGetLaneCount() - 1) / WaveGetLaneCount();
        float S[12];
        [unroll] for (uint k4 = 0; k4 < 12; ++k4) S[k4] = 0;
        for (uint wv = 0; wv < waves; ++wv) { [unroll] for (uint k5 = 0; k5 < 12; ++k5) S[k5] += waveSums[wv][k5]; }
        // Normal equations M * p = r with M = [[xx, xy, x], [xy, yy, y], [x, y, 1]].
        const float3x3 M = float3x3(S[0], S[1], S[2], S[1], S[3], S[4], S[2], S[4], S[5]);
        const float det = determinant(M);
        const bool ok = S[5] > 64.0 && abs(det) > 1e-9 * max(S[5] * S[5] * S[5], 1.0);
        float r[6] = {1, 0, 0, 0, 1, 0};
        if (ok) {
            // Cramer's rule for both rows (U and V share M).
            [unroll] for (uint row = 0; row < 2; ++row) {
                const float3 b = row == 0 ? float3(S[6], S[7], S[8]) : float3(S[9], S[10], S[11]);
                const float3x3 m0 = float3x3(b.x, S[1], S[2], b.y, S[3], S[4], b.z, S[4], S[5]);
                const float3x3 m1 = float3x3(S[0], b.x, S[2], S[1], b.y, S[4], S[2], b.z, S[5]);
                const float3x3 m2 = float3x3(S[0], S[1], b.x, S[1], S[3], b.y, S[2], S[4], b.z);
                r[row * 3 + 0] = determinant(m0) / det;
                r[row * 3 + 1] = determinant(m1) / det;
                r[row * 3 + 2] = determinant(m2) / det;
            }
        }
        [unroll] for (uint k6 = 0; k6 < 6; ++k6) fit[uint2(k6, 0)] = asuint(r[k6]);
        fit[uint2(6, 0)] = ok ? 1u : 0u;
        fit[uint2(7, 0)] = asuint(S[5]);
        // Mean camera displacement over the frame (the affine at the centre and the corners).
        const float2 c = centre();
        float a2[6] = {r[0], r[1], r[2], r[3], r[4], r[5]};
        const float mean = 0.2 * (length(toPrevious(c, a2) - c) + length(toPrevious(float2(0, 0), a2)) +
            length(toPrevious(float2(workW, 0), a2) - float2(workW, 0)) + length(toPrevious(float2(0, workH), a2) - float2(0, workH)) +
            length(toPrevious(float2(workW, workH), a2) - float2(workW, workH)));
        fit[uint2(8, 0)] = asuint(ok ? mean : 0.0);
        return;
    }
    if (id.x >= workW || id.y >= workH) return;
    const float2 x = float2(id.xy) + 0.5;
    const float2 size = float2(workW, workH);
    float a[6]; bool valid; loadFit(a, valid);
    if (mode == 1) {
        // Aligned previous frame, two layers. Camera layer (the world): previous content seen from
        // the current view. Screen layer (the tracked character, on screen in the same place in both
        // frames): previous content in place. DLSS FG then sees a pair in which nothing makes the
        // full pan; a background point hidden by the character in the previous frame takes the
        // current frame (zero motion).
        if (!valid) { output[id.xy] = previousFrame[id.xy]; return; }
        const float sx = stillAround(x, a);
        const float2 p = toPrevious(x, a);
        const bool bgOk = inside(p) && screenLayer(p, a) < 0.5;
        const float4 bg = bgOk ? previousFrame.SampleLevel(linearClamp, p / size, 0) : currentFrame[id.xy];
        output[id.xy] = lerp(bg, previousFrame[id.xy], sx);
        return;
    }
    // mode 2: DLSS FG interpolated the two-layer pair. The screen layer is already where it belongs
    // at time t. The camera layer is in the current view: a static point sits at
    // q = p + (1 - t) (A(p) - p) at time t; find p for this pixel q = x (2x2 solve, exact for affine).
    const float4 g = generated[id.xy];
    if (!valid) { output[id.xy] = g; return; }
    const float s = 1.0 - t;
    const float2x2 J = float2x2(a[0], a[1], a[3], a[4]);
    const float2 c0 = centre();
    const float2 cPix = float2(a[2], a[5]) * halfW() + c0 - mul(J, c0);
    const float2x2 Mq = float2x2(1 + s * (J[0][0] - 1), s * J[0][1], s * J[1][0], 1 + s * (J[1][1] - 1));
    const float detq = Mq[0][0] * Mq[1][1] - Mq[0][1] * Mq[1][0];
    float2 p = x;
    if (abs(detq) > 1e-6) {
        const float2 rhs = x - s * cPix;
        p = float2(Mq[1][1] * rhs.x - Mq[0][1] * rhs.y, -Mq[1][0] * rhs.x + Mq[0][0] * rhs.y) / detq;
    }
    float4 bg;
    if (inside(p) && screenLayer(p, a) < 0.5) {
        bg = generated.SampleLevel(linearClamp, p / size, 0);
    } else {
        // Not in the current frame at p (off screen, or behind the character): the previous frame
        // still shows it, at the camera-moved position.
        const float2 pp = toPrevious(p, a);
        bg = inside(pp) ? previousFrame.SampleLevel(linearClamp, pp / size, 0) : g;
    }
    output[id.xy] = float4(lerp(bg, g, stillAround(x, a)).rgb, g.a);
}
