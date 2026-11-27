// SPDX-License-Identifier: GPL-3.0-only
#include "veyra/gfx/NeuFlowDmlBackend.h"

#include "veyra/Log.h"
#include "veyra/RuntimePaths.h"
#include "veyra/pipeline/GpuPassUtils.h"

#include <windows.h>
#include <wrl/client.h>
#include <array>
#include <chrono>
#include <filesystem>
#include <format>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef VEYRA_HAS_RIFE_DML
#include <DirectML.h>
#include <onnxruntime_c_api.h>
#include <dml_provider_factory.h>
#endif

namespace veyra::gfx {
using Microsoft::WRL::ComPtr;

namespace {
std::filesystem::path dllDirectory() { return runtime::applicationRoot() / "runtime" / "rife"; }
std::filesystem::path modelPath() {
    wchar_t value[260]{};
    if (GetEnvironmentVariableW(L"VEYRA_FG_NEUFLOW_MODEL", value, 260)) return std::filesystem::path(value);
    return runtime::applicationRoot() / "runtime" / "neuflow" / "neuflow_mixed_fp16io32.onnx";
}
constexpr uint32_t kModelW = 768, kModelH = 432;   // the export's fixed input
}

#ifdef VEYRA_HAS_RIFE_DML
namespace {
struct Runtime {
    const OrtApi* api = nullptr;
    const OrtDmlApi* dml = nullptr;
    OrtEnv* env = nullptr;
    decltype(&DMLCreateDevice) createDevice = nullptr;
    std::string error;
};
const Runtime& runtime() {
    static Runtime r;
    static std::once_flag once;
    std::call_once(once, [] {
        const auto dir = dllDirectory();
        // Same rule as RIFE: runtime\rife's DirectML.dll first, never System32's older copy.
        HMODULE directMl = LoadLibraryExW((dir / L"DirectML.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        HMODULE ort = directMl ? LoadLibraryExW((dir / L"onnxruntime.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) : nullptr;
        if (!directMl || !ort) { r.error = std::format("runtime\\rife DLLs not loaded err={}", GetLastError()); return; }
        r.createDevice = reinterpret_cast<decltype(&DMLCreateDevice)>(GetProcAddress(directMl, "DMLCreateDevice"));
        auto base = reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(GetProcAddress(ort, "OrtGetApiBase"));
        r.api = base ? base()->GetApi(ORT_API_VERSION) : nullptr;
        if (!r.createDevice || !r.api) { r.error = "DMLCreateDevice / OrtGetApiBase missing or ONNX Runtime too old"; r.api = nullptr; return; }
        if (auto* s = r.api->GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&r.dml))) {
            r.error = r.api->GetErrorMessage(s); r.api->ReleaseStatus(s); r.api = nullptr; return;
        }
        // ONNX Runtime keeps one environment per process; a second CreateEnv returns it.
        if (auto* s = r.api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "veyra-neuflow", &r.env)) {
            r.error = r.api->GetErrorMessage(s); r.api->ReleaseStatus(s); r.api = nullptr; return;
        }
        log::info("neuflow", std::format("runtime loaded dir={} ort={}", dir.string(), base()->GetVersionString()));
    });
    return r;
}
}

struct NeuFlowDmlBackend::Impl {
    const Runtime* rt = nullptr;
    ID3D12Device* device = nullptr;
    ComPtr<IDMLDevice> dmlDevice;
    OrtSessionOptions* options = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memory = nullptr;
    uint32_t width = 0, height = 0;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    struct Tensor { ComPtr<ID3D12Resource> buffer; void* allocation = nullptr; OrtValue* value = nullptr; };
    std::array<Tensor, 2> planes;   // BGR 0..1 planar input of the two most recent frames
    Tensor flow;                    // 2 x 432 x 768 current->previous model pixels
    std::array<OrtIoBinding*, 2> bindings{};   // [current]: input1 = planes[current], input2 = the other
    ComPtr<ID3D12Resource> input;   // copy of the colour frame (pack SRV)
    D3D12_RESOURCE_STATES inputState = D3D12_RESOURCE_STATE_COMMON;
    pipeline::ComputePass pack, unpack;
    std::unordered_map<ID3D12Resource*, UINT> targets;   // unpack UAV slot per motion texture
    unsigned current = 1;
    bool haveFrame = false, havePrevious = false, ok = false;

    bool check(OrtStatus* s, const char* what) {
        if (!s) return true;
        log::error("neuflow", std::format("{} failed: {}", what, rt->api->GetErrorMessage(s)));
        rt->api->ReleaseStatus(s);
        return false;
    }
    bool makeTensor(Tensor& t, int64_t channels) {
        const uint64_t bytes = uint64_t(channels) * kModelW * kModelH * 4;
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd{D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0},
                               D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
        if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&t.buffer)))) {
            log::error("neuflow", std::format("tensor buffer {} bytes failed", bytes));
            return false;
        }
        if (!check(rt->dml->CreateGPUAllocationFromD3DResource(t.buffer.Get(), &t.allocation), "CreateGPUAllocationFromD3DResource")) return false;
        const int64_t shape[4] = {1, channels, int64_t(kModelH), int64_t(kModelW)};
        return check(rt->api->CreateTensorWithDataAsOrtValue(memory, t.allocation, size_t(bytes), shape, 4,
                                                             ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &t.value), "CreateTensor");
    }
    void release(Tensor& t) {
        if (t.value) rt->api->ReleaseValue(t.value);
        if (t.allocation) rt->dml->FreeGPUAllocation(t.allocation);
        t = {};
    }
    D3D12_GPU_DESCRIPTOR_HANDLE gpu(const pipeline::ComputePass& pass, UINT slot) const {
        return {pass.heap->GetGPUDescriptorHandleForHeapStart().ptr + uint64_t(slot) * pass.increment};
    }
    D3D12_CPU_DESCRIPTOR_HANDLE cpu(const pipeline::ComputePass& pass, UINT slot) const {
        return {pass.heap->GetCPUDescriptorHandleForHeapStart().ptr + uint64_t(slot) * pass.increment};
    }
    void rawUav(ID3D12Resource* buffer, uint64_t channels, D3D12_CPU_DESCRIPTOR_HANDLE handle) const {
        D3D12_UNORDERED_ACCESS_VIEW_DESC u{};
        u.Format = DXGI_FORMAT_R32_TYPELESS;
        u.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        u.Buffer.NumElements = UINT(channels * kModelW * kModelH);
        u.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        device->CreateUnorderedAccessView(buffer, nullptr, &u, handle);
    }
    void inputBarrier(ID3D12GraphicsCommandList* list, D3D12_RESOURCE_STATES to) {
        if (inputState == to) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = input.Get(); b.Transition.StateBefore = inputState; b.Transition.StateAfter = to;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        list->ResourceBarrier(1, &b);
        inputState = to;
    }
};

// Pack heap: [0] colour copy SRV, [1..2] planes UAV.
// Unpack heap: [0] null SRV, then per motion texture: flow UAV, texture UAV.
NeuFlowDmlBackend::NeuFlowDmlBackend() : p_(std::make_unique<Impl>()) {}
NeuFlowDmlBackend::~NeuFlowDmlBackend() { shutdown(); }

bool NeuFlowDmlBackend::runtimeInstalled() {
    std::error_code ec;
    const auto dir = dllDirectory();
    return std::filesystem::exists(dir / L"onnxruntime.dll", ec) && std::filesystem::exists(dir / L"DirectML.dll", ec) &&
           std::filesystem::exists(modelPath(), ec);
}

bool NeuFlowDmlBackend::initialize(ID3D12Device* device, ID3D12CommandQueue* queue, uint32_t width, uint32_t height, DXGI_FORMAT format) {
    shutdown();
    auto& p = *p_;
    p.rt = &runtime();
    if (!p.rt->api) { log::error("neuflow", "runtime unavailable: " + p.rt->error); return false; }
    p.device = device; p.width = width; p.height = height; p.format = format;
    const auto model = modelPath();
    if (FAILED(p.rt->createDevice(device, DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&p.dmlDevice)))) { log::error("neuflow", "DMLCreateDevice failed"); return false; }
    const auto* api = p.rt->api;
    if (!p.check(api->CreateSessionOptions(&p.options), "CreateSessionOptions") ||
        !p.check(api->DisableMemPattern(p.options), "DisableMemPattern") ||
        !p.check(api->SetSessionExecutionMode(p.options, ORT_SEQUENTIAL), "SetSessionExecutionMode") ||
        !p.check(api->SetSessionGraphOptimizationLevel(p.options, ORT_ENABLE_ALL), "SetSessionGraphOptimizationLevel") ||
        // DirectML's graph fusion rejects this model (E_INVALIDARG at session creation).
        !p.check(api->AddSessionConfigEntry(p.options, "ep.dml.disable_graph_fusion", "1"), "disable_graph_fusion") ||
        !p.check(p.rt->dml->SessionOptionsAppendExecutionProvider_DML1(p.options, p.dmlDevice.Get(), queue), "AppendExecutionProvider_DML1"))
        return false;
    const auto started = std::chrono::steady_clock::now();
    if (!p.check(api->CreateSession(p.rt->env, model.c_str(), p.options, &p.session), "CreateSession")) return false;
    const double sessionMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    if (!p.check(api->CreateMemoryInfo("DML", OrtDeviceAllocator, 0, OrtMemTypeDefault, &p.memory), "CreateMemoryInfo")) return false;
    for (auto& t : p.planes) if (!p.makeTensor(t, 3)) return false;
    if (!p.makeTensor(p.flow, 2)) return false;
    for (unsigned cur = 0; cur < 2; ++cur) {
        if (!p.check(api->CreateIoBinding(p.session, &p.bindings[cur]), "CreateIoBinding")) return false;
        // input1 = the newer frame, input2 = the older one: the flow maps current pixels to
        // their previous positions (Veyra's current->previous convention).
        if (!p.check(api->BindInput(p.bindings[cur], "input1", p.planes[cur].value), "BindInput input1") ||
            !p.check(api->BindInput(p.bindings[cur], "input2", p.planes[1 - cur].value), "BindInput input2") ||
            !p.check(api->BindOutput(p.bindings[cur], "output", p.flow.value), "BindOutput"))
            return false;
    }
    p.input = pipeline::makeTexture(device, width, height, format, false);
    if (!p.input) return false;
    p.inputState = D3D12_RESOURCE_STATE_COMMON;
    std::vector<uint8_t> cs;
    if (!p.pack.loadShader("NeuFlowPack.dxil", cs) || !p.pack.create(device, cs, 3, 1, 1) ||
        !p.unpack.loadShader("NeuFlowUnpack.dxil", cs) || !p.unpack.create(device, cs, 1 + 2 * 4, 1, 2))
        return false;
    pipeline::makeSrv(device, p.input.Get(), format, p.cpu(p.pack, 0));
    p.rawUav(p.planes[0].buffer.Get(), 3, p.cpu(p.pack, 1));
    p.rawUav(p.planes[1].buffer.Get(), 3, p.cpu(p.pack, 2));
    D3D12_SHADER_RESOURCE_VIEW_DESC nullSrv{};
    nullSrv.Format = format; nullSrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    nullSrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; nullSrv.Texture2D.MipLevels = 1;
    device->CreateShaderResourceView(nullptr, &nullSrv, p.cpu(p.unpack, 0));
    p.ok = true;
    log::info("neuflow", std::format("ready model={} frames {}x{} tensor {}x{} session={:.0f} ms", model.filename().string(), width, height, kModelW, kModelH, sessionMs));
    return true;
}

bool NeuFlowDmlBackend::capture(ID3D12GraphicsCommandList* list, ID3D12Resource* color) {
    auto& p = *p_;
    if (!p.ok) return false;
    p.inputBarrier(list, D3D12_RESOURCE_STATE_COPY_DEST);
    list->CopyResource(p.input.Get(), color);
    p.inputBarrier(list, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    const unsigned next = 1 - p.current;
    const uint32_t c[8] = {p.width, p.height, kModelW, kModelH, 0, 0, 0, 0};
    p.pack.bind(list, reinterpret_cast<const float*>(c), p.gpu(p.pack, 0).ptr, p.gpu(p.pack, 1 + next).ptr);
    list->Dispatch((kModelW + 15) / 16, (kModelH + 15) / 16, 1);
    D3D12_RESOURCE_BARRIER written{};
    written.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; written.UAV.pResource = p.planes[next].buffer.Get();
    list->ResourceBarrier(1, &written);
    p.current = next;
    p.havePrevious = p.haveFrame;
    p.haveFrame = true;
    return true;
}

bool NeuFlowDmlBackend::run() {
    auto& p = *p_;
    if (!p.ok || !p.havePrevious) return false;
    return p.check(p.rt->api->RunWithBinding(p.session, nullptr, p.bindings[p.current]), "RunWithBinding");
}

bool NeuFlowDmlBackend::unpack(ID3D12GraphicsCommandList* list, ID3D12Resource* motion) {
    auto& p = *p_;
    if (!p.ok) return false;
    auto it = p.targets.find(motion);
    UINT slot = 0;
    if (it == p.targets.end()) {
        // Motion textures are fixed for the graph's life; descriptors are written once.
        slot = UINT(p.targets.size());
        if (slot >= 4) { log::error("neuflow", "too many motion textures"); return false; }
        p.targets.emplace(motion, slot);
        p.rawUav(p.flow.buffer.Get(), 2, p.cpu(p.unpack, 1 + slot * 2));
        pipeline::makeUav(p.device, motion, DXGI_FORMAT_R16G16_FLOAT, p.cpu(p.unpack, 2 + slot * 2));
    } else slot = it->second;
    D3D12_RESOURCE_BARRIER flowDone{};
    flowDone.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; flowDone.UAV.pResource = p.flow.buffer.Get();
    list->ResourceBarrier(1, &flowDone);
    const uint32_t c[8] = {p.width, p.height, kModelW, kModelH, 0, 0, 0, 0};
    p.unpack.bind(list, reinterpret_cast<const float*>(c), p.gpu(p.unpack, 0).ptr, p.gpu(p.unpack, 1 + slot * 2).ptr);
    list->Dispatch((p.width + 15) / 16, (p.height + 15) / 16, 1);
    return true;
}

void NeuFlowDmlBackend::reset() { p_->haveFrame = p_->havePrevious = false; }
bool NeuFlowDmlBackend::hasPair() const { return p_->havePrevious; }
bool NeuFlowDmlBackend::ready() const { return p_->ok; }

void NeuFlowDmlBackend::shutdown() {
    auto& p = *p_;
    if (!p.rt || !p.rt->api) { p = Impl{}; return; }
    const auto* api = p.rt->api;
    for (auto*& b : p.bindings) if (b) { api->ReleaseIoBinding(b); b = nullptr; }
    for (auto& t : p.planes) p.release(t);
    p.release(p.flow);
    if (p.session) api->ReleaseSession(p.session);
    if (p.options) api->ReleaseSessionOptions(p.options);
    if (p.memory) api->ReleaseMemoryInfo(p.memory);
    const Runtime* rt = p.rt;
    p = Impl{};
    p.rt = rt;
}
#else
struct NeuFlowDmlBackend::Impl {};
NeuFlowDmlBackend::NeuFlowDmlBackend() : p_(std::make_unique<Impl>()) {}
NeuFlowDmlBackend::~NeuFlowDmlBackend() = default;
bool NeuFlowDmlBackend::runtimeInstalled() { return false; }
bool NeuFlowDmlBackend::initialize(ID3D12Device*, ID3D12CommandQueue*, uint32_t, uint32_t, DXGI_FORMAT) {
    log::error("neuflow", "this build has no ONNX Runtime DirectML headers");
    return false;
}
bool NeuFlowDmlBackend::capture(ID3D12GraphicsCommandList*, ID3D12Resource*) { return false; }
bool NeuFlowDmlBackend::run() { return false; }
bool NeuFlowDmlBackend::unpack(ID3D12GraphicsCommandList*, ID3D12Resource*) { return false; }
void NeuFlowDmlBackend::reset() {}
bool NeuFlowDmlBackend::hasPair() const { return false; }
bool NeuFlowDmlBackend::ready() const { return false; }
void NeuFlowDmlBackend::shutdown() {}
#endif
}
