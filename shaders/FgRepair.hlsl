// SPDX-License-Identifier: GPL-3.0-only
// Ghost repair after DLSS frame generation (video input).
//
// On 30 fps video with large camera pans DLSS FG blends two layers where a character and the
// background move differently: the character turns see-through and the background shows through
// (the depth it is given cannot fix it; tested 2026-11-27). This pass checks each generated pixel
// against the two real frames warped to the generated frame's time with the same refined
// current->previous vectors DLSS FG received:
//   candidate from the current frame:  C(x - (1 - t) v)
//   candidate from the previous frame: P(x + t v)
// Where the two candidates AGREE (the same surface is seen in both real frames, e.g. a character's
// head that barely moves on screen during an orbit pan, or background away from any edge) but the
// generated pixel differs from both, the interpolator mixed in something that is not there: the
// pixel is replaced by the agreed candidate. Where the candidates disagree (uncovered background,
// lighting changes, fine detail the vectors miss) the generated pixel is left alone.
// Colours are compared in the output encoding (PQ for HDR10, sRGB for SDR, scRGB clamped).
Texture2D<float4> generated : register(t0);  // copy of the DLSS FG output
Texture2D<float4> previousFrame : register(t1);
Texture2D<float4> currentFrame : register(t2);
Texture2D<float2> motion : register(t3);     // work extent, current->previous pixels
Texture2D<uint> panRecord : register(t4);    // FgDepth's 16-value record; (11,0) = asuint(pan guard 0..1)
RWTexture2D<float4> output : register(u0);   // the generated frame (written in place)
SamplerState pointClamp : register(s0);
SamplerState linearClamp : register(s1);

cbuffer FgRepairConstants : register(b0)
{
    uint workW;
    uint workH;
    float t;          // generated frame time: 0 previous, 1 current
    float devLo;      // generated pixel this far from both candidates starts to count as a ghost
    float devHi;      // ... and fully at this distance
    float agreeLo;    // candidates closer than this agree fully
    float agreeHi;    // ... and not at all from this distance
    uint flags;       // 1: show the repair mask in magenta, 2: repair on, 4: pan guard on,
                      // 8: vectors come from learned flow (repair moving areas too)
};

float3 clampedColour(float4 c) { return saturate(c.rgb); }

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= workW || id.y >= workH) return;
    const float2 size = float2(workW, workH);
    const float2 x = float2(id.xy) + 0.5;
    const float2 v = motion[id.xy];
    const float4 g = generated[id.xy];
    if (!all(abs(v) < 4096.0)) { output[id.xy] = g; return; }

    const float4 rawCurrent = currentFrame.SampleLevel(linearClamp, (x - (1.0 - t) * v) / size, 0);
    const float4 rawPrevious = previousFrame.SampleLevel(linearClamp, (x + t * v) / size, 0);
    const float3 fromCurrent = clampedColour(rawCurrent);
    const float3 fromPrevious = clampedColour(rawPrevious);
    const float3 gen = clampedColour(g);

    const float agreement = 1.0 - smoothstep(agreeLo, agreeHi, distance(fromCurrent, fromPrevious));
    const float deviation = smoothstep(devLo, devHi, min(distance(gen, fromCurrent), distance(gen, fromPrevious)));
    // Only near-still pixels (a tracked character during an orbit pan): there both candidates are
    // the same unwarped pixel, so their agreement cannot come from two equally wrong warps. Moving
    // areas keep the interpolator's output (tested 2026-11-27: repairing them with the warped
    // candidates smeared low-texture background such as building fronts).
    // With learned flow (flags & 8: NeuFlow vectors) the warped candidates are trustworthy in
    // moving areas too, so the repair covers the whole picture (DLSS FG follows the vectors only
    // loosely and bends panning background on its own; 2026-11-27).
    const float still = (flags & 8u) != 0 ? 1.0 : 1.0 - smoothstep(2.0, 6.0, length(v));
    const float w = (flags & 3u) != 0 ? agreement * deviation * still : 0.0;

    // Pan guard: during fast camera pans the interpolated frame is replaced by the nearest real
    // frame (unwarped), i.e. the pan plays at the source rate without bending or ghosting.
    // t < 0.5 repeats the previous frame, t >= 0.5 shows the current one early: an even cadence.
    const float guard = (flags & 4u) != 0 ? saturate(asfloat(panRecord[uint2(11, 0)])) : 0.0;
    const float4 nearest = t < 0.5 ? previousFrame[id.xy] : currentFrame[id.xy];

    if ((flags & 1u) != 0) {
        const float3 tinted = lerp(g.rgb, float3(1, 0, 1) * max(max(g.r, g.g), max(g.b, 0.25)), w);
        output[id.xy] = float4(lerp(tinted, float3(0, 1, 1) * max(max(g.r, g.g), max(g.b, 0.25)), guard * 0.5), g.a);
        return;
    }
    const float3 agreed = lerp(rawPrevious.rgb, rawCurrent.rgb, t);
    const float3 repaired = lerp(g.rgb, agreed, w);
    output[id.xy] = float4(lerp(repaired, nearest.rgb, guard), g.a);
}
