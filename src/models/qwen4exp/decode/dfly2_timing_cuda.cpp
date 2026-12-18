// src/models/qwen4exp/decode/dfly2_timing_cuda.cpp - CUDA event/stream ops for default-off DFly2-QSA timing.
#include "basalt/models/qwen4exp/decode/dfly2_timing.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

namespace basalt::models::qwen4exp {

DflyTimingOps make_cuda_dfly_timing_ops(int device) {
    DflyTimingOps ops{};
    ops.create_event = [device](void** ev_out) -> int {
        const basalt::core::OnDevice on(device);
        cudaEvent_t ev = nullptr;
        const cudaError_t rc = cudaEventCreate(&ev);
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            *ev_out = nullptr;
            return static_cast<int>(rc);
        }
        *ev_out = static_cast<void*>(ev);
        return 0;
    };
    ops.destroy_event = [device](void* ev) {
        if (ev == nullptr) return;
        const basalt::core::OnDevice on(device);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
        (void) cudaGetLastError();
    };
    ops.is_capturing = [](void* stream) -> bool {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t rc = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            return true;   // fail safe: never record if stream capture query fails
        }
        return st != cudaStreamCaptureStatusNone;
    };
    ops.record_event = [](void* ev, void* stream) -> int {
        const cudaError_t rc = cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream));
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            return static_cast<int>(rc);
        }
        return 0;
    };
    ops.sync_stream = [device](void* stream) -> int {
        const basalt::core::OnDevice on(device);
        const cudaError_t rc = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            return static_cast<int>(rc);
        }
        return 0;
    };
    ops.elapsed_ms = [](float* ms_out, void* start_ev, void* end_ev) -> int {
        float ms = 0.0f;
        const cudaError_t rc = cudaEventElapsedTime(&ms, static_cast<cudaEvent_t>(start_ev),
                                                    static_cast<cudaEvent_t>(end_ev));
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            *ms_out = 0.0f;
            return static_cast<int>(rc);
        }
        *ms_out = ms;
        return 0;
    };
    ops.mono_ns = &dfly_monotonic_ns;
    ops.log_line = [](const std::string& line) {
        basalt::log::info("basalt dfly2-timing", "%s", line.c_str());
    };
    return ops;
}

}  // namespace basalt::models::qwen4exp
