// SPDX-License-Identifier: GPL-3.0-only
// Motion-layer depth for frame generation (DLSS FG), replacing the constant far depth.
//
// Video has no depth, so every pixel used to sit at one depth (0.9). Where a character and the
// background move differently (a camera orbiting the player, a walker crossing the street) the
// interpolator then cannot tell which surface is in front: at the outline it blends both
// motions and the character turns see-through over the background behind it. DLSS FG is told
// the vectors are not dilated (motionVectorsDilated = 0), so it dilates them towards the
// nearest depth itself; that only works when the front surface is actually nearer.
//
// The dominant motion of the frame is the camera's (background) motion. Pixels whose motion
// differs clearly from it are put in front. The tracked character in an orbit pan (~zero
// motion over a moving background), people and cars crossing a static or panning background,
// and the near ground when the camera translates all move differently from the dominant
// motion and are nearer in practice. Pixels that agree with it stay at the old far depth.
//
// Four modes on the same bindings (dispatched in order, UAV barriers between them):
//   0 clear the histogram            (DIM x 3*DIM threads)
//   1 accumulate filled FG vectors   (one thread per STRIDE x STRIDE flow pixels)
//   2 find the dominant vector       (one 32x32 group)
//   3 write depth at work extent     (one thread per work pixel)
// The histogram has DIM x DIM bins of binSize flow pixels; columns [0, DIM) hold counts,
// [DIM, 2 DIM) and [2 DIM, 3 DIM) the summed x / y vectors (x4, two's complement) so the
// peak resolves finer than one bin.
Texture2D<float2> filled : register(t0);       // flow extent, current->previous flow pixels (FlowFill)
RWTexture2D<uint> histogram : register(u0);    // 3*DIM x DIM
RWTexture2D<uint> peak : register(u1);         // 16 x 1: asuint(x), asuint(y), peak samples, all samples,
                                               // front pixels (mode 3), last frame's front pixels, 0, 0,
                                               // 8 sum |v| x4, 9 samples, 10 asuint(smoothed mean speed),
                                               // 11 asuint(pan guard 0..1) (mode 4, read by FgRepair)
RWTexture2D<float> depth : register(u2);       // work extent

cbuffer FgDepthConstants : register(b0)
{
    uint flowW;
    uint flowH;
    uint workW;
    uint workH;
    uint mode;
    float binSize;     // flow pixels per histogram bin
    float nearDepth;   // depth given to pixels that clearly leave the dominant motion
    float farDepth;    // the previous constant (0.9)
};

static const int DIM = 64;
static const uint STRIDE = 4;
static const float SUM_SCALE = 4.0;   // quarter-pixel sums; a full bin of edge vectors stays inside int32

bool usable(float2 v) { return all(abs(v) < 4096.0) && all(v == v); }

int2 binOf(float2 v) { return clamp(int2(floor(v / binSize + DIM * 0.5)), 0, DIM - 1); }

groupshared uint sharedCount[1024];
groupshared uint sharedIndex[1024];

[numthreads(32, 32, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    if (mode == 0) {
        if (id.x < 3u * DIM && id.y < uint(DIM)) histogram[id.xy] = 0;
        // Keep last frame's front count (5) for the sanity guard, then clear this frame's (4).
        if (id.x == 0 && id.y == 0) {
            peak[uint2(5, 0)] = peak[uint2(4, 0)]; peak[uint2(4, 0)] = 0;
            peak[uint2(8, 0)] = 0; peak[uint2(9, 0)] = 0;
        }
        return;
    }
    if (mode == 1) {
        const uint2 q = id.xy * STRIDE + STRIDE / 2;
        if (q.x >= flowW || q.y >= flowH) return;
        const float2 v = filled[q];
        if (!usable(v)) return;
        // Mean motion magnitude for the pan guard: one atomic pair per wave.
        const uint speedSum = WaveActiveSum(uint(round(min(length(v), 1024.0) * 4.0)));
        const uint speedCount = WaveActiveCountBits(true);
        if (WaveIsFirstLane()) {
            InterlockedAdd(peak[uint2(8, 0)], speedSum);
            InterlockedAdd(peak[uint2(9, 0)], speedCount);
        }
        const int2 b = binOf(v);
        InterlockedAdd(histogram[uint2(b.x, b.y)], 1u);
        InterlockedAdd(histogram[uint2(b.x + DIM, b.y)], uint(int(round(v.x * SUM_SCALE))));
        InterlockedAdd(histogram[uint2(b.x + 2 * DIM, b.y)], uint(int(round(v.y * SUM_SCALE))));
        return;
    }
    if (mode == 2) {
        // One group: each thread takes four bins, then a shared-memory argmax.
        uint best = 0, bestIndex = 0, total = 0;
        for (uint k = 0; k < 4; ++k) {
            const uint i = gi * 4 + k;
            const uint c = histogram[uint2(i % DIM, i / DIM)];
            total += c;
            if (c > best) { best = c; bestIndex = i; }
        }
        sharedCount[gi] = best;
        sharedIndex[gi] = bestIndex;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 512; s > 0; s >>= 1) {
            if (gi < s && sharedCount[gi + s] > sharedCount[gi]) {
                sharedCount[gi] = sharedCount[gi + s];
                sharedIndex[gi] = sharedIndex[gi + s];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        // Total sample count: reuse sharedCount after the argmax has been read.
        const uint peakIndex = sharedIndex[0];
        GroupMemoryBarrierWithGroupSync();
        sharedCount[gi] = total;
        GroupMemoryBarrierWithGroupSync();
        for (uint t = 512; t > 0; t >>= 1) {
            if (gi < t) sharedCount[gi] += sharedCount[gi + t];
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi != 0) return;
        // Mean vector over the 3x3 bins around the peak.
        const int2 pb = int2(peakIndex % DIM, peakIndex / DIM);
        float n = 0; float2 sum = 0;
        for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
            const int2 b = pb + int2(x, y);
            if (any(b < 0) || any(b >= DIM)) continue;
            const float c = float(histogram[uint2(b.x, b.y)]);
            n += c;
            sum += float2(float(int(histogram[uint2(b.x + DIM, b.y)])), float(int(histogram[uint2(b.x + 2 * DIM, b.y)]))) / SUM_SCALE;
        }
        const float2 dominant = n > 0 ? sum / n : 0;
        peak[uint2(0, 0)] = asuint(dominant.x);
        peak[uint2(1, 0)] = asuint(dominant.y);
        peak[uint2(2, 0)] = uint(n);
        peak[uint2(3, 0)] = sharedCount[0];
        return;
    }
    if (mode == 4) {
        // Pan guard: mean flow speed, smoothed over real frames, mapped to 0..1 between
        // nearDepth (start) and farDepth (full) flow pixels per frame. Reuses those two constants.
        if (id.x == 0 && id.y == 0) {
            const float n = float(peak[uint2(9, 0)]);
            const float speed = n > 0 ? float(peak[uint2(8, 0)]) * 0.25 / n : 0.0;
            const float previous = asfloat(peak[uint2(10, 0)]);
            const float smoothed = (previous == previous && previous >= 0.0) ? lerp(previous, speed, 0.5) : speed;
            peak[uint2(10, 0)] = asuint(smoothed);
            peak[uint2(11, 0)] = asuint(smoothstep(nearDepth, farDepth, smoothed));
        }
        return;
    }
    // mode 3: depth per work pixel.
    if (id.x >= workW || id.y >= workH) return;
    if (binSize < 0) {
        // Diagnostic oracle (VEYRA_FG_DEPTH=2): a fixed upright ellipse where a third-person game
        // keeps its character is near, everything else far. Answers one question only: does the
        // interpolator use depth at all for this content?
        const float2 uv = (float2(id.xy) + 0.5) / float2(workW, workH);
        const float2 d = (uv - float2(0.40, 0.63)) / float2(0.085, 0.34);
        depth[id.xy] = dot(d, d) <= 1.0 ? nearDepth : farDepth;
        return;
    }
    const float2 dominant = float2(asfloat(peak[uint2(0, 0)]), asfloat(peak[uint2(1, 0)]));
    const float peakSamples = float(peak[uint2(2, 0)]);
    const float allSamples = max(float(peak[uint2(3, 0)]), 1.0);
    // Without a clear dominant motion (busy scene, scene cut) keep the old flat depth.
    float reliable = saturate((peakSamples / allSamples - 0.12) / 0.13);
    // A front layer is a minority by nature (a character, passers-by). When last frame put more
    // than ~45% of the picture in front the dominant motion was not the background's: fade to flat.
    const float lastFront = float(peak[uint2(5, 0)]) / max(float(workW) * float(workH), 1.0);
    reliable *= saturate((0.60 - lastFront) / 0.15);
    // Tolerance grows with the camera's speed: during a pan the background itself varies by tens
    // of flow pixels across the screen (perspective, parallax); a tracked character does not move
    // with it at all. At rest, only clear movers (more than a few pixels) count.
    const float speed = length(dominant);
    const float lo = 3.0 + 0.25 * speed, hi = 2.0 * lo;
    const float2 scale = float2(flowW, flowH) / float2(workW, workH);
    const int2 c = int2((float2(id.xy) + 0.5) * scale);
    // Soft layer edge: the average over the 3x3 flow pixels around this work pixel.
    float front = 0, n = 0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x) {
        const int2 q = clamp(c + int2(x, y), int2(0, 0), int2(flowW, flowH) - 1);
        const float2 v = filled[q];
        if (!usable(v)) continue;
        front += smoothstep(lo, hi, length(v - dominant));
        n += 1;
    }
    front = n > 0 ? front / n : 0;
    depth[id.xy] = lerp(farDepth, nearDepth, front * reliable);
    // Diagnostics: count front pixels, one atomic per wave.
    const uint frontLanes = WaveActiveCountBits(front * reliable > 0.5);
    if (WaveIsFirstLane() && frontLanes > 0) InterlockedAdd(peak[uint2(4, 0)], frontLanes);
}
