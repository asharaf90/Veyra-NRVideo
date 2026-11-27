// SPDX-License-Identifier: GPL-3.0-only
// NeuFlow v2 output -> frame-generation motion: the 2-plane flow (current->previous, in model
// pixels) is sampled bilinearly at each work pixel and scaled to work pixels.
Texture2D<float4> unused : register(t0);
RWByteAddressBuffer flow : register(u0);          // 2 x modelH x modelW float32 (x then y)
RWTexture2D<float2> motion : register(u1);        // work extent, current->previous pixels

cbuffer NeuFlowUnpackConstants : register(b0)
{
    uint workW;
    uint workH;
    uint modelW;
    uint modelH;
    uint pad0, pad1, pad2, pad3;
};

float2 tap(int2 m)
{
    m = clamp(m, int2(0, 0), int2(modelW, modelH) - 1);
    const uint plane = modelW * modelH, at = uint(m.y) * modelW + uint(m.x);
    return float2(asfloat(flow.Load(at * 4)), asfloat(flow.Load((plane + at) * 4)));
}

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= workW || id.y >= workH) return;
    const float2 toModel = float2(modelW, modelH) / float2(workW, workH);
    const float2 m = (float2(id.xy) + 0.5) * toModel - 0.5;
    const int2 b = int2(floor(m));
    const float2 f = m - float2(b);
    const float2 v = lerp(lerp(tap(b), tap(b + int2(1, 0)), f.x), lerp(tap(b + int2(0, 1)), tap(b + int2(1, 1)), f.x), f.y);
    const float2 scaled = v / toModel;
    motion[id.xy] = all(abs(scaled) < 8192.0) ? scaled : float2(0, 0);
}
