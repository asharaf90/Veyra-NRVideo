// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <d3d12.h>
#include <cstdint>
#include <memory>
#include <string>

namespace veyra::gfx {
// Learned optical flow (NeuFlow v2, Apache-2.0 weights; ONNX export MIT) for frame-generation
// motion. Hardware optical flow loses track of 30 fps camera pans (~150-180 px per frame at
// 4K): DLSS FG then bends the background and turns the tracked character see-through. NeuFlow
// separates the layers cleanly at those displacements (tested 2026-11-27 on GTA VI capture).
//
// Runs like RifeDmlBackend: ONNX Runtime with the DirectML provider on the graph's own queue,
// runtime DLLs from runtime\rife, the model from runtime\neuflow (fixed 768x432 input, fp16
// compute with fp32 IO; DirectML graph fusion disabled, which this model needs).
//
// Per real frame: capture() records a copy of the colour frame and its conversion into the
// model's planar BGR 0..1 input, the owner submits that list, run() queues the network
// (current -> previous), and unpack() records the conversion of the flow into the owner's
// R16G16_FLOAT motion texture in current->previous work pixels. Queue order orders the steps.
class NeuFlowDmlBackend {
public:
    NeuFlowDmlBackend();
    ~NeuFlowDmlBackend();
    NeuFlowDmlBackend(const NeuFlowDmlBackend&) = delete;
    NeuFlowDmlBackend& operator=(const NeuFlowDmlBackend&) = delete;
    static bool runtimeInstalled();
    // `width`/`height`/`format`: the colour frames given to capture().
    bool initialize(ID3D12Device*, ID3D12CommandQueue*, uint32_t width, uint32_t height, DXGI_FORMAT format);
    // `color` is in COPY_SOURCE.
    bool capture(ID3D12GraphicsCommandList*, ID3D12Resource* color);
    // After the list holding capture() was submitted; false without a previous frame.
    bool run();
    // `motion` (R16G16_FLOAT, width x height) is in UNORDERED_ACCESS.
    bool unpack(ID3D12GraphicsCommandList*, ID3D12Resource* motion);
    void reset();
    bool hasPair() const;
    bool ready() const;
    void shutdown();
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}
