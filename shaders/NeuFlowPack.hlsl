// SPDX-License-Identifier: GPL-3.0-only
// Colour frame -> NeuFlow v2 input: planar BGR in 0..1 at the model's fixed size (box filter
// over each output pixel's footprint, so fine detail does not alias). HDR10 frames are used in
// their PQ encoding, which is perceptual like the sRGB the model was trained on.
Texture2D<float4> colour : register(t0);
RWByteAddressBuffer planes : register(u0);   // 3 x modelH x modelW float32, B then G then R

cbuffer NeuFlowPackConstants : register(b0)
{
    uint srcW;
    uint srcH;
    uint modelW;
    uint modelH;
    uint pad0, pad1, pad2, pad3;
};

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= modelW || id.y >= modelH) return;
    const float2 scale = float2(srcW, srcH) / float2(modelW, modelH);
    const int2 lo = int2(floor(float2(id.xy) * scale));
    const int2 hi = min(int2(ceil(float2(id.xy + 1) * scale)), int2(srcW, srcH));
    float3 sum = 0; float n = 0;
    for (int y = lo.y; y < hi.y; ++y)
        for (int x = lo.x; x < hi.x; ++x) { sum += saturate(colour.Load(int3(x, y, 0)).rgb); n += 1; }
    const float3 rgb = n > 0 ? sum / n : 0;
    const uint plane = modelW * modelH, at = id.y * modelW + id.x;
    planes.Store((0 * plane + at) * 4, asuint(rgb.b));
    planes.Store((1 * plane + at) * 4, asuint(rgb.g));
    planes.Store((2 * plane + at) * 4, asuint(rgb.r));
}
