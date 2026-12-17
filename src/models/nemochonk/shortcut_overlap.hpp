// src/models/nemochonk/shortcut_overlap.hpp - Async CPU-offload overlap handle for `shortcut_moe_pos1`.
//
// Because NemoChonk's routed experts read the pre-mixer 3-stream residual state (`shortcut_moe_pos1 = true`),
// CPU-missed MXFP4 experts can be dispatched asynchronously at block start and run concurrently on CPU threads
// while the GPU executes the block's mixer (GDP rank-3 or DSA sparse MQA) and shared expert.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <future>
#include <vector>

namespace basalt::models::nemochonk {

struct CpuExpertTask {
    const uint8_t* blob = nullptr;
    int token_idx = 0;
    float weight = 0.0f;
};

/// Runs a batch of CPU-offloaded non-gated MXFP4 + Clamped-ReLU^2 routed experts asynchronously (or synchronously
/// when `async_overlap == false`) and accumulates weighted outputs into `y_lat_accum` (`[num_tokens * n_lat]`).
class ShortcutMoeOverlap {
public:
    void launch(const kernels::cpu::NativeFmt& fmt,
                const float* h_lat,
                int num_tokens,
                std::vector<CpuExpertTask> tasks,
                bool async_overlap) {
        fmt_ = fmt;
        num_tokens_ = num_tokens;
        n_lat_ = static_cast<int>(fmt.n_embd);
        n_ff_ = static_cast<int>(fmt.n_ff);
        out_.assign(static_cast<size_t>(num_tokens) * static_cast<size_t>(n_lat_), 0.0f);
        h_lat_.assign(h_lat, h_lat + static_cast<size_t>(num_tokens) * static_cast<size_t>(n_lat_));
        tasks_ = std::move(tasks);
        pending_ = true;

        auto work = [this]() { execute(); };
        if (async_overlap && !tasks_.empty()) {
            fut_ = std::async(std::launch::async, work);
            is_async_ = true;
        } else {
            work();
            is_async_ = false;
        }
    }

    const std::vector<float>& join() {
        if (pending_ && is_async_) {
            fut_.get();
            is_async_ = false;
        }
        pending_ = false;
        return out_;
    }

private:
    void execute() {
        if (tasks_.empty() || num_tokens_ <= 0) return;

        // Quantize each token's latent input ONCE to Q8_0 (for MXFP4 vec_dot)
        std::vector<uint8_t> act_buf(static_cast<size_t>(num_tokens_) * fmt_.act_bytes);
        std::vector<const void*> act_ptrs(static_cast<size_t>(num_tokens_));
        for (int t = 0; t < num_tokens_; ++t) {
            uint8_t* dst = act_buf.data() + static_cast<size_t>(t) * fmt_.act_bytes;
            kernels::cpu::native_quant_act(fmt_, h_lat_.data() + static_cast<size_t>(t) * n_lat_, dst);
            act_ptrs[static_cast<size_t>(t)] = dst;
        }

        std::vector<float> ff(static_cast<size_t>(n_ff_));
        std::vector<uint8_t> hq(fmt_.h_bytes);
        std::vector<float> expert_out(static_cast<size_t>(n_lat_));

        for (const CpuExpertTask& task : tasks_) {
            const void* a_ptr[1] = {act_ptrs[static_cast<size_t>(task.token_idx)]};
            float* ff_ptr[1] = {ff.data()};
            kernels::cpu::native_gu_rows(fmt_, task.blob, a_ptr, 1, ff_ptr, 0, n_ff_);

            kernels::cpu::native_quant_h(fmt_, ff.data(), hq.data());
            const void* hq_ptr[1] = {hq.data()};
            float* out_ptr[1] = {expert_out.data()};
            kernels::cpu::native_down_rows(fmt_, task.blob, hq_ptr, 1, out_ptr, 0, n_lat_);

            float* dst = out_.data() + static_cast<size_t>(task.token_idx) * n_lat_;
            for (int d = 0; d < n_lat_; ++d) {
                dst[d] += task.weight * expert_out[static_cast<size_t>(d)];
            }
        }
    }

    kernels::cpu::NativeFmt fmt_;
    int num_tokens_ = 0;
    int n_lat_ = 0;
    int n_ff_ = 0;
    std::vector<float> h_lat_;
    std::vector<CpuExpertTask> tasks_;
    std::vector<float> out_;
    std::future<void> fut_;
    bool pending_ = false;
    bool is_async_ = false;
};

}  // namespace basalt::models::nemochonk
