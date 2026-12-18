// src/models/nemochonk/forward.cpp - End-to-end 40-block NemoChonk trunk + sequential MoE MTP depth-3 GPU forward pass.
#include "models/nemochonk/forward.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"
#include "models/nemochonk/kernels/gdp_rank3.hpp"
#include "models/nemochonk/kernels/latent_moe.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/kernels/wide_residual.hpp"
#include "models/nemochonk/meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace basalt::models::nemochonk {
namespace {

constexpr int kTypeBf16 = 30;
constexpr int kTypeMxfp8 = 46;
constexpr size_t kIdxKBytesPerTok = 132;
constexpr size_t kDsaKvBytesPerTok = 528;
constexpr size_t kMtpKvElemsPerTok = 512;  // 256 K + 256 V BF16
constexpr float kDsaAmaxFloor = 1e-4f;

template <typename T>
bool alloc_dev(T*& ptr, size_t count) {
    if (count == 0) {
        ptr = nullptr;
        return true;
    }
    return cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess;
}

template <typename T>
void free_dev(T*& ptr) {
    if (ptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

model::Result cuda_err(const char* what) {
    return {model::Status::Error, std::string("nemochonk: ") + what + ": " + cudaGetErrorString(cudaGetLastError())};
}

}  // namespace

NemoChonkForward::NemoChonkForward(const NemoChonkModel& model) : model_(model) {}

NemoChonkForward::~NemoChonkForward() {
    if (stream_) cudaStreamSynchronize(stream_);

    for (float* p : ssm_state_) if (p) cudaFree(p);
    for (__nv_bfloat16* p : conv_state_) if (p) cudaFree(p);
    for (float* p : ssm_snap_) if (p) cudaFree(p);
    for (__nv_bfloat16* p : conv_snap_) if (p) cudaFree(p);
    for (__nv_bfloat16* p : gdp_conv_w_) if (p) cudaFree(p);
    for (uint8_t* p : dsa_idx_k_cache_) if (p) cudaFree(p);
    for (uint8_t* p : dsa_kv_cache_) if (p) cudaFree(p);

    free_dev(mtp_idx_k_cache_);
    free_dev(mtp_kv_cache_bf16_);

    free_dev(d_tokens_);
    free_dev(d_slots_);
    free_dev(d_seq_lens_);
    free_dev(wide_streams_);
    free_dev(h_mixer_);
    free_dev(h_sc_);
    free_dev(h_ffn_);
    free_dev(u_mixer_);
    free_dev(u_routed_);
    free_dev(u_shared_);
    free_dev(h_final_);
    free_dev(window_final_h_);
    free_dev(last_trunk_h_);

    free_dev(gdp_q_);
    free_dev(gdp_k_);
    free_dev(gdp_v_);
    free_dev(gdp_qkv_);
    free_dev(gdp_qkv_silu_);
    free_dev(gdp_z_);
    free_dev(gdp_decay_);
    free_dev(gdp_beta_);
    free_dev(gdp_out_);

    free_dev(dsa_q_);
    free_dev(dsa_k_);
    free_dev(dsa_v_);
    free_dev(dsa_attn_out_);
    free_dev(idx_q_normed_);
    free_dev(idx_q_);
    free_dev(idx_k_);
    free_dev(idx_w_);
    free_dev(idx_q_fp8_);
    free_dev(idx_w_eff_);
    free_dev(idx_scores_);
    free_dev(idx_topk_);

    free_dev(dense_mid_);
    free_dev(sh_mid_);
    free_dev(router_logits_);
    free_dev(d_topk_ids_);
    free_dev(d_topk_w_);
    free_dev(h_lat_);
    free_dev(h_lat_f32_);
    free_dev(y_lat_accum_);
    free_dev(y_lat_normed_);
    free_dev(moe_mid_);
    free_dev(d_gpu_blobs_);
    free_dev(d_gpu_tok_);
    free_dev(d_gpu_w_);
    free_dev(d_cpu_tok_);
    free_dev(d_cpu_row_);
    free_dev(d_cpu_w_);

    free_dev(act_fp8_);
    free_dev(act_scale_);
    free_dev(mx8_w_bf16_tmp_);

    free_dev(d_logits_);
    free_dev(d_picks_);
    free_dev(d_history_);
    free_dev(mtp_eh_);
    free_dev(mtp_x0_);
    free_dev(mtp_res_);
    free_dev(mtp_h_cur_);
    free_dev(mtp_h_norm_);
    free_dev(mtp_h_f32_);
    free_dev(mtp_act_q8_1_);
    if (screen_scratch_) cudaFree(screen_scratch_);
    free_dev(d_draft_logit_);

    if (h_topk_ids_) cudaFreeHost(h_topk_ids_);
    if (h_topk_w_) cudaFreeHost(h_topk_w_);
    if (h_picks_) cudaFreeHost(h_picks_);

    if (cublas_) cublasDestroy(cublas_);
    if (stream_) cudaStreamDestroy(stream_);
}

model::Result NemoChonkForward::init(int64_t max_context) {
    if (initialized_) return {};
    const Geometry& g = model_.geo();
    max_context_ = max_context > 0 ? max_context : g.context_length;

    if (cudaSetDevice(model_.device()) != cudaSuccess) return cuda_err("cudaSetDevice");
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) return cuda_err("cudaStreamCreate");
    if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS || cublasSetStream(cublas_, stream_) != CUBLAS_STATUS_SUCCESS) {
        return {model::Status::Error, "nemochonk: failed creating cuBLAS handle"};
    }

    n_gdp_ = 0;
    n_dsa_ = 0;
    for (const BlockSpec& b : g.blocks) {
        if (b.mixer == MixerKind::Gdp) ++n_gdp_;
        else ++n_dsa_;
    }

    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int n_ff_exp = g.n_ff_exp;
    const int top_k = g.n_expert_used;
    const int gdp_q_dim = g.gdp_heads * g.gdp_k_dim;
    const int gdp_k_dim = g.gdp_heads * g.gdp_householder * g.gdp_k_dim;
    const int gdp_v_dim = g.gdp_heads * g.gdp_householder * g.gdp_v_dim;
    gdp_d_conv_ = gdp_q_dim + gdp_k_dim + gdp_v_dim;
    gdp_ssm_elems_ = static_cast<size_t>(g.gdp_heads) * static_cast<size_t>(g.gdp_v_dim) * static_cast<size_t>(g.gdp_k_dim);
    gdp_conv_elems_ = static_cast<size_t>(gdp_d_conv_) * static_cast<size_t>(g.gdp_conv_k - 1);
    gdp_state_bytes_ = static_cast<size_t>(n_gdp_) *
                       (gdp_ssm_elems_ * sizeof(float) + gdp_conv_elems_ * sizeof(__nv_bfloat16));

    // Allocate 32 GDP recurrent states, 4-slot rollback snapshots, and concatenated [16896, 4] conv weights
    ssm_state_.assign(static_cast<size_t>(n_gdp_), nullptr);
    conv_state_.assign(static_cast<size_t>(n_gdp_), nullptr);
    ssm_snap_.assign(static_cast<size_t>(n_gdp_), nullptr);
    conv_snap_.assign(static_cast<size_t>(n_gdp_), nullptr);
    gdp_conv_w_.assign(static_cast<size_t>(n_gdp_), nullptr);

    int gi = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Gdp) continue;
        if (!alloc_dev(ssm_state_[static_cast<size_t>(gi)], gdp_ssm_elems_) ||
            !alloc_dev(conv_state_[static_cast<size_t>(gi)], gdp_conv_elems_) ||
            !alloc_dev(ssm_snap_[static_cast<size_t>(gi)], gdp_ssm_elems_ * kGdpRollbackSlots) ||
            !alloc_dev(conv_snap_[static_cast<size_t>(gi)], gdp_conv_elems_ * kGdpRollbackSlots) ||
            !alloc_dev(gdp_conv_w_[static_cast<size_t>(gi)], static_cast<size_t>(gdp_d_conv_) * g.gdp_conv_k)) {
            return cuda_err("allocate GDP state/weights");
        }
        // Concatenate q/k/v conv1d weights [3072, 4] + [9216, 4] + [4608, 4] -> [16896, 4] once
        const DevTensor* qw = model_.tensor(b, "gdp_q_conv1d.weight");
        const DevTensor* kw = model_.tensor(b, "gdp_k_conv1d.weight");
        const DevTensor* vw = model_.tensor(b, "gdp_v_conv1d.weight");
        if (!qw || !kw || !vw) {
            return {model::Status::Error, "nemochonk: missing GDP conv1d weights in block " + std::to_string(b)};
        }
        const size_t qb = static_cast<size_t>(gdp_q_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        const size_t kb = static_cast<size_t>(gdp_k_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        const size_t vb = static_cast<size_t>(gdp_v_dim) * g.gdp_conv_k * sizeof(__nv_bfloat16);
        uint8_t* dst = reinterpret_cast<uint8_t*>(gdp_conv_w_[static_cast<size_t>(gi)]);
        cudaMemcpyAsync(dst, qw->ptr, qb, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(dst + qb, kw->ptr, kb, cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(dst + qb + kb, vw->ptr, vb, cudaMemcpyDeviceToDevice, stream_);
        ++gi;
    }

    // Allocate 8 trunk DSA paged caches (132B/tok indexer K + 528B/tok FP8 KV)
    dsa_idx_k_cache_.assign(static_cast<size_t>(n_dsa_), nullptr);
    dsa_kv_cache_.assign(static_cast<size_t>(n_dsa_), nullptr);
    kv_bytes_ = 0;
    for (int d = 0; d < n_dsa_; ++d) {
        const size_t idx_b = static_cast<size_t>(max_context_) * kIdxKBytesPerTok;
        const size_t kv_b = static_cast<size_t>(max_context_) * kDsaKvBytesPerTok;
        if (!alloc_dev(dsa_idx_k_cache_[static_cast<size_t>(d)], idx_b) ||
            !alloc_dev(dsa_kv_cache_[static_cast<size_t>(d)], kv_b)) {
            return cuda_err("allocate DSA KV cache");
        }
        kv_bytes_ += idx_b + kv_b;
    }

    // Optional MTP DSA cache (132B/tok FP8 indexer K + 1024B/tok BF16 KV)
    if (g.has_mtp && model_.config().mtp_depth > 0) {
        const size_t mtp_idx_b = static_cast<size_t>(max_context_) * kIdxKBytesPerTok;
        const size_t mtp_kv_elems = static_cast<size_t>(max_context_) * kMtpKvElemsPerTok;
        if (!alloc_dev(mtp_idx_k_cache_, mtp_idx_b) || !alloc_dev(mtp_kv_cache_bf16_, mtp_kv_elems)) {
            return cuda_err("allocate MTP KV cache");
        }
        kv_bytes_ += mtp_idx_b + mtp_kv_elems * sizeof(__nv_bfloat16);
    }

    // Per-window and prefill scratch allocations
    const int C = kPrefillChunk;
    const int W = kMaxWindowTokens;
    const int max_act_k = std::max({g.n_ff_dense, g.n_ff_exp, 2 * D, g.n_heads * g.head_dim});
    const size_t max_mx8_elems = static_cast<size_t>(g.n_ff_dense) * static_cast<size_t>(D);

    bool ok = true;
    ok &= alloc_dev(d_tokens_, C);
    ok &= alloc_dev(d_slots_, C);
    ok &= alloc_dev(d_seq_lens_, C);
    ok &= alloc_dev(wide_streams_, static_cast<size_t>(C) * g.wide_streams * D);
    ok &= alloc_dev(h_mixer_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(h_sc_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(h_ffn_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_mixer_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_routed_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(u_shared_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(h_final_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(window_final_h_, static_cast<size_t>(W) * D);
    ok &= alloc_dev(last_trunk_h_, D);

    ok &= alloc_dev(gdp_q_, static_cast<size_t>(C) * gdp_q_dim);
    ok &= alloc_dev(gdp_k_, static_cast<size_t>(C) * gdp_k_dim);
    ok &= alloc_dev(gdp_v_, static_cast<size_t>(C) * gdp_v_dim);
    ok &= alloc_dev(gdp_qkv_, static_cast<size_t>(C) * gdp_d_conv_);
    ok &= alloc_dev(gdp_qkv_silu_, static_cast<size_t>(C) * gdp_d_conv_);
    ok &= alloc_dev(gdp_z_, static_cast<size_t>(C) * g.gdp_heads * g.gdp_v_dim);
    ok &= alloc_dev(gdp_decay_, static_cast<size_t>(C) * g.gdp_heads);
    ok &= alloc_dev(gdp_beta_, static_cast<size_t>(C) * g.gdp_heads * g.gdp_householder);
    ok &= alloc_dev(gdp_out_, static_cast<size_t>(C) * g.gdp_heads * g.gdp_v_dim);

    ok &= alloc_dev(dsa_q_, static_cast<size_t>(C) * g.n_heads * g.head_dim);
    ok &= alloc_dev(dsa_k_, static_cast<size_t>(C) * g.head_dim);
    ok &= alloc_dev(dsa_v_, static_cast<size_t>(C) * g.head_dim);
    ok &= alloc_dev(dsa_attn_out_, static_cast<size_t>(C) * g.n_heads * g.head_dim);
    ok &= alloc_dev(idx_q_normed_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(idx_q_, static_cast<size_t>(C) * g.dsa_heads * g.dsa_dim);
    ok &= alloc_dev(idx_k_, static_cast<size_t>(C) * g.dsa_dim);
    ok &= alloc_dev(idx_w_, static_cast<size_t>(C) * g.dsa_heads);
    ok &= alloc_dev(idx_q_fp8_, static_cast<size_t>(C) * g.dsa_heads * g.dsa_dim);
    ok &= alloc_dev(idx_w_eff_, static_cast<size_t>(C) * g.dsa_heads);
    ok &= alloc_dev(idx_scores_, static_cast<size_t>(C) * static_cast<size_t>(max_context_));
    ok &= alloc_dev(idx_topk_, static_cast<size_t>(C) * static_cast<size_t>(g.dsa_topk));

    ok &= alloc_dev(dense_mid_, static_cast<size_t>(C) * g.n_ff_dense);
    ok &= alloc_dev(sh_mid_, static_cast<size_t>(C) * n_ff_exp);
    ok &= alloc_dev(router_logits_, static_cast<size_t>(W) * g.n_expert);
    ok &= alloc_dev(d_topk_ids_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_topk_w_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(h_lat_, static_cast<size_t>(W) * n_lat);
    ok &= alloc_dev(h_lat_f32_, static_cast<size_t>(W) * n_lat);
    ok &= alloc_dev(y_lat_accum_, static_cast<size_t>(W) * n_lat);
    ok &= alloc_dev(y_lat_normed_, static_cast<size_t>(W) * n_lat);
    ok &= alloc_dev(moe_mid_, static_cast<size_t>(W) * top_k * n_ff_exp);
    ok &= alloc_dev(d_gpu_blobs_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_gpu_tok_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_gpu_w_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_tok_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_row_, static_cast<size_t>(W) * top_k);
    ok &= alloc_dev(d_cpu_w_, static_cast<size_t>(W) * top_k);

    ok &= alloc_dev(act_fp8_, static_cast<size_t>(W) * max_act_k);
    ok &= alloc_dev(act_scale_, static_cast<size_t>(W) * (max_act_k / 32));
    ok &= alloc_dev(mx8_w_bf16_tmp_, max_mx8_elems);

    ok &= alloc_dev(d_logits_, static_cast<size_t>(W) * static_cast<size_t>(g.n_vocab));
    ok &= alloc_dev(d_picks_, W);
    ok &= alloc_dev(mtp_eh_, static_cast<size_t>(C) * 2 * D);
    ok &= alloc_dev(mtp_x0_, static_cast<size_t>(C) * D);
    ok &= alloc_dev(mtp_res_, static_cast<size_t>(W) * D);
    ok &= alloc_dev(mtp_h_cur_, D);
    ok &= alloc_dev(mtp_h_norm_, D);
    ok &= alloc_dev(mtp_h_f32_, D);
    ok &= alloc_dev(mtp_act_q8_1_, static_cast<size_t>(D / 32) * 36u);
    ok &= alloc_dev(d_draft_logit_, 1);
    if (model_.draft_head_screen() != nullptr) {
        const size_t sb = kernels::q80_screen_scratch_bytes(g.n_vocab);
        ok &= (cudaMalloc(&screen_scratch_, sb) == cudaSuccess);
    }

    ok &= (cudaHostAlloc(&h_topk_ids_, static_cast<size_t>(W) * top_k * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_topk_w_, static_cast<size_t>(W) * top_k * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    ok &= (cudaHostAlloc(&h_picks_, static_cast<size_t>(W) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    if (!ok) return cuda_err("allocate NemoChonkForward scratch buffers");

    reset();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("init sync");
    initialized_ = true;
    return {};
}

void NemoChonkForward::reset() {
    for (int gi = 0; gi < n_gdp_; ++gi) {
        cudaMemsetAsync(ssm_state_[static_cast<size_t>(gi)], 0, gdp_ssm_elems_ * sizeof(float), stream_);
        cudaMemsetAsync(conv_state_[static_cast<size_t>(gi)], 0, gdp_conv_elems_ * sizeof(__nv_bfloat16), stream_);
    }
    committed_pos_ = 0;
    mtp_kv_pos_ = 0;
    has_prev_h_ = false;
    last_window_n_ = 0;
    last_window_pos_ = 0;
    last_window_has_snaps_ = false;
    last_window_tokens_.clear();
}

model::Result NemoChonkForward::linear_bf16_or_mxfp8(const DevTensor* w, const __nv_bfloat16* x, __nv_bfloat16* y,
                                                     int T, int N, int K) {
    if (!w || !w->ptr) return {model::Status::Error, "nemochonk: missing linear weight tensor"};
    if (w->type == kTypeMxfp8) {
        if (T <= kMaxWindowTokens) {
            launch_quant_act_mxfp8_1x32(x, act_fp8_, act_scale_, T, K, stream_);
            launch_mxfp8_linear_gemv(act_fp8_, act_scale_, static_cast<const uint8_t*>(w->ptr), y, T, N, K, stream_);
            return {};
        }
        launch_mxfp8_dequant_to_bf16(static_cast<const uint8_t*>(w->ptr), mx8_w_bf16_tmp_, N, K, stream_);
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            mx8_w_bf16_tmp_, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta, y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return {model::Status::Error, "nemochonk: cuBLAS GEMM failed on MXFP8 weight " + w->name};
        return {};
    }
    if (w->type == kTypeBf16) {
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t st = cublasGemmEx(
            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
            w->ptr, CUDA_R_16BF, K,
            x, CUDA_R_16BF, K,
            &beta, y, CUDA_R_16BF, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return {model::Status::Error, "nemochonk: cuBLAS GEMM failed on BF16 weight " + w->name};
        return {};
    }
    return {model::Status::Error, "nemochonk: unsupported weight type " + std::to_string(w->type) + " for " + w->name};
}

model::Result NemoChonkForward::linear_bf16_to_f32(const DevTensor* w, const __nv_bfloat16* x, float* y_f32,
                                                   int T, int N, int K) {
    if (!w || !w->ptr) return {model::Status::Error, "nemochonk: missing BF16->FP32 linear weight"};
    const float alpha = 1.0f, beta = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, &alpha,
        w->ptr, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta, y_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return {model::Status::Error, "nemochonk: cuBLAS FP32 GEMM failed on " + w->name};
    return {};
}

model::Result NemoChonkForward::run_dsa_layer(const std::string& prefix, int dsa_idx, bool is_mtp,
                                              const __nv_bfloat16* h_in, __nv_bfloat16* u_out,
                                              int T, int64_t pos) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    if (auto r = linear_bf16_or_mxfp8(Tget("attn_q.weight"), h_in, dsa_q_, T, g.n_heads * g.head_dim, D); !r.ok()) return r;
    if (auto r = linear_bf16_or_mxfp8(Tget("attn_k.weight"), h_in, dsa_k_, T, g.head_dim, D); !r.ok()) return r;
    if (auto r = linear_bf16_or_mxfp8(Tget("attn_v.weight"), h_in, dsa_v_, T, g.head_dim, D); !r.ok()) return r;

    // Upload slot_mapping & seq_lens for [pos .. pos + T)
    std::vector<int32_t> h_slots(static_cast<size_t>(T));
    std::vector<int32_t> h_lens(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        h_slots[static_cast<size_t>(t)] = static_cast<int32_t>(pos + t);
        h_lens[static_cast<size_t>(t)] = static_cast<int32_t>(pos + t + 1);
    }
    cudaMemcpyAsync(d_slots_, h_slots.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_seq_lens_, h_lens.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

    if (is_mtp) {
        launch_dsa_kv_write_bf16(dsa_k_, dsa_v_, d_slots_, mtp_kv_cache_bf16_, T, stream_);
    } else {
        launch_dsa_kv_write_528(dsa_k_, dsa_v_, d_slots_, dsa_kv_cache_[static_cast<size_t>(dsa_idx)], T, stream_);
    }

    const DevTensor* iq_w = Tget("idx_q_norm.weight");
    const DevTensor* iq_b = Tget("idx_q_norm.bias");
    const DevTensor* ik_w = Tget("idx_k_norm.weight");
    const DevTensor* ik_b = Tget("idx_k_norm.bias");
    if (!iq_w || !iq_b || !ik_w || !ik_b) return {model::Status::Error, "nemochonk: missing DSA indexer norms in " + prefix};

    launch_layernorm_bf16(h_in, static_cast<const float*>(iq_w->ptr), static_cast<const float*>(iq_b->ptr),
                          idx_q_normed_, T, D, g.dsa_norm_eps, stream_);
    if (auto r = linear_bf16_or_mxfp8(Tget("idx_wq_b.weight"), idx_q_normed_, idx_q_, T, g.dsa_heads * g.dsa_dim, D); !r.ok()) return r;
    if (auto r = linear_bf16_or_mxfp8(Tget("idx_wk.weight"), h_in, idx_k_, T, g.dsa_dim, D); !r.ok()) return r;
    if (auto r = linear_bf16_or_mxfp8(Tget("idx_weights_proj.weight"), h_in, idx_w_, T, g.dsa_heads, D); !r.ok()) return r;

    uint8_t* idx_k_cache = is_mtp ? mtp_idx_k_cache_ : dsa_idx_k_cache_[static_cast<size_t>(dsa_idx)];
    launch_dsa_indexer_prep_cache(
        idx_q_, idx_k_, idx_w_,
        static_cast<const float*>(ik_w->ptr), static_cast<const float*>(ik_b->ptr),
        d_slots_, idx_q_fp8_, idx_w_eff_, idx_k_cache,
        T, g.dsa_norm_eps, kDsaAmaxFloor, stream_);

    if (u_out == nullptr) return {};  // KV-only prefill update for MTP

    const int max_seq = static_cast<int>(pos + T);
    launch_dsa_indexer_score(idx_q_fp8_, idx_w_eff_, idx_k_cache, d_seq_lens_, idx_scores_, T, max_seq, stream_);
    launch_dsa_indexer_topk(idx_scores_, d_seq_lens_, idx_topk_, T, max_seq, g.dsa_topk, stream_);

    if (is_mtp) {
        launch_dsa_sparse_mqa_attn_bf16(dsa_q_, mtp_kv_cache_bf16_, idx_topk_, dsa_attn_out_, T, g.dsa_topk, stream_);
    } else {
        launch_dsa_sparse_mqa_attn(dsa_q_, dsa_kv_cache_[static_cast<size_t>(dsa_idx)], idx_topk_, dsa_attn_out_, T, g.dsa_topk, stream_);
    }
    return linear_bf16_or_mxfp8(Tget("attn_output.weight"), dsa_attn_out_, u_out, T, D, g.n_heads * g.head_dim);
}

model::Result NemoChonkForward::start_moe_routed(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                                 const __nv_bfloat16* h_sc, int T, MoeDispatch& d) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int top_k = g.n_expert_used;
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    d = MoeDispatch{};
    d.launched = true;
    d.moe_idx = moe_idx;
    d.tier = tier;

    // 1. Score-space NORMALIZED_SIGMOID + router_biases routing
    if (auto r = linear_bf16_to_f32(Tget("ffn_gate_inp.weight"), h_sc, router_logits_, T, g.n_expert, D); !r.ok()) return r;
    const DevTensor* bias_t = Tget("exp_probs_b.bias");
    if (!bias_t || !bias_t->ptr) return {model::Status::Error, "nemochonk: missing router_biases in " + prefix};
    launch_latent_moe_router_topk(
        router_logits_, static_cast<const float*>(bias_t->ptr),
        d_topk_ids_, d_topk_w_, T, g.n_expert, top_k, g.routed_scale, stream_);

    // 2. Latent down-projection [T, 3072] -> [T, 768] BF16 + FP32 staging for CPU expert pool
    if (auto r = linear_bf16_or_mxfp8(Tget("ffn_routed_down.weight"), h_sc, h_lat_, T, n_lat, D); !r.ok()) return r;
    launch_bf16_to_f32(h_lat_, h_lat_f32_, static_cast<int64_t>(T) * n_lat, stream_);

    const size_t tk_n = static_cast<size_t>(T) * static_cast<size_t>(top_k);
    cudaMemcpyAsync(h_topk_ids_, d_topk_ids_, tk_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h_topk_w_, d_topk_w_, tk_n * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(model_.host_act(), h_lat_f32_, static_cast<size_t>(T) * n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("sync router/latent D2H");

    // 3. Deduplicate unique expert IDs and build CSR row mapping
    std::vector<int32_t> uniq_ids;
    std::unordered_map<int32_t, int> id_to_u;
    std::vector<std::vector<int>> u_entries;
    for (int e = 0; e < static_cast<int>(tk_n); ++e) {
        const int32_t eid = h_topk_ids_[e];
        auto it = id_to_u.find(eid);
        if (it == id_to_u.end()) {
            const int u = static_cast<int>(uniq_ids.size());
            id_to_u.emplace(eid, u);
            uniq_ids.push_back(eid);
            u_entries.emplace_back(1, e);
        } else {
            u_entries[static_cast<size_t>(it->second)].push_back(e);
        }
    }

    std::vector<int> row_starts(uniq_ids.size() + 1, 0);
    std::vector<int> row_tok;
    std::vector<int> row_out;
    row_tok.reserve(tk_n);
    row_out.reserve(tk_n);
    for (size_t u = 0; u < uniq_ids.size(); ++u) {
        row_starts[u] = static_cast<int>(row_tok.size());
        for (int entry : u_entries[u]) {
            row_tok.push_back(entry / top_k);
            row_out.push_back(entry);
        }
    }
    row_starts[uniq_ids.size()] = static_cast<int>(row_tok.size());

    // 4. Lookup in 4-tier ExpertTier (VRAM LRU + PCIe bus fetch + pinned RAM + file reads)
    std::string err;
    if (!tier->lookup(moe_idx, uniq_ids.data(), static_cast<int>(uniq_ids.size()), d.lk, err)) {
        return {model::Status::Error, "nemochonk: ExpertTier lookup: " + err};
    }
    tier->fetch_rows(moe_idx, d.lk, row_starts.data());

    // Partition entries into GPU (VRAM resident or bus-fetched) vs CPU (RAM / file-backed)
    d.h_gpu_blobs.clear();
    d.h_gpu_tok.clear();
    d.h_gpu_w.clear();
    d.h_cpu_tok.clear();
    d.h_cpu_row.clear();
    d.h_cpu_w.clear();
    bool has_reading = false;
    for (int u = 0; u < d.lk.k; ++u) {
        if (d.lk.dropped[u]) continue;
        if (d.lk.reading[u]) has_reading = true;
        for (int j = row_starts[static_cast<size_t>(u)]; j < row_starts[static_cast<size_t>(u) + 1]; ++j) {
            const int entry = row_out[static_cast<size_t>(j)];
            const int tok = row_tok[static_cast<size_t>(j)];
            const float w = h_topk_w_[entry];
            if (d.lk.dev[u] != nullptr) {
                d.h_gpu_blobs.push_back(d.lk.dev[u]);
                d.h_gpu_tok.push_back(tok);
                d.h_gpu_w.push_back(w);
            } else {
                d.h_cpu_tok.push_back(tok);
                d.h_cpu_row.push_back(entry);
                d.h_cpu_w.push_back(w);
            }
        }
    }
    d.n_gpu = static_cast<int>(d.h_gpu_blobs.size());
    d.n_cpu = static_cast<int>(d.h_cpu_tok.size());

    // 5. Launch non-reading CPU experts asynchronously NOW (overlaps behind GPU mixer when shortcut_moe_overlap=true!)
    tier->start_cpu_rows(moe_idx, model_.host_act(), d.lk, row_starts.data(), row_tok.data(), row_out.data(),
                         model_.host_rows(), /*reading=*/false);
    if (has_reading) {
        tier->finish_cpu();
        if (!tier->await_reads(err)) return {model::Status::Error, "nemochonk: ExpertTier await_reads: " + err};
        tier->start_cpu_rows(moe_idx, model_.host_act(), d.lk, row_starts.data(), row_tok.data(), row_out.data(),
                             model_.host_rows(), /*reading=*/true);
    }
    return {};
}

model::Result NemoChonkForward::finish_moe_routed(const std::string& prefix, const __nv_bfloat16* h_ffn,
                                                  __nv_bfloat16* u_routed, __nv_bfloat16* u_shared,
                                                  int T, MoeDispatch& d) {
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int n_lat = g.n_latent;
    const int n_ff_exp = g.n_ff_exp;
    auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(prefix + suf); };

    // 1. Shared expert (reads post-mixer `h_ffn`) runs on GPU while CPU experts continue in parallel!
    if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w1_shexp.weight"), h_ffn, sh_mid_, T, n_ff_exp, D); !r.ok()) return r;
    launch_clamped_relu2(sh_mid_, sh_mid_, static_cast<int64_t>(T) * n_ff_exp, g.clamped_relu2_limit,
                         /*round_before_sq=*/false, stream_);
    if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w2_shexp.weight"), sh_mid_, u_shared, T, D, n_ff_exp); !r.ok()) return r;

    // 2. Zero latent accumulator [T, 768]
    cudaMemsetAsync(y_lat_accum_, 0, static_cast<size_t>(T) * n_lat * sizeof(float), stream_);

    // 3. GPU-resident & bus-fetched non-gated MXFP4 experts (w1 + Clamped-ReLU^2 -> w2 weighted accum)
    if (d.n_gpu > 0) {
        d.tier->await_fetch(stream_);
        cudaMemcpyAsync(d_gpu_blobs_, d.h_gpu_blobs.data(), static_cast<size_t>(d.n_gpu) * sizeof(const uint8_t*),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_gpu_tok_, d.h_gpu_tok.data(), static_cast<size_t>(d.n_gpu) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_gpu_w_, d.h_gpu_w.data(), static_cast<size_t>(d.n_gpu) * sizeof(float),
                        cudaMemcpyHostToDevice, stream_);

        const size_t w2_offset = static_cast<size_t>(n_ff_exp) * static_cast<size_t>(n_lat / 32) * 17u;
        launch_mxfp4_nongated_w1_clamped_relu2(
            d_gpu_blobs_, d_gpu_tok_, h_lat_, moe_mid_, d.n_gpu, n_lat, n_ff_exp, g.clamped_relu2_limit, stream_);
        launch_mxfp4_nongated_w2_accum(
            d_gpu_blobs_, w2_offset, d_gpu_tok_, d_gpu_w_, moe_mid_, y_lat_accum_, d.n_gpu, n_lat, n_ff_exp, stream_);
        d.tier->release_fetch(stream_);
    }

    // 4. Join CPU pool (often already finished behind mixer + shared expert!) and accumulate mapped rows
    d.tier->finish_cpu();
    if (d.n_cpu > 0) {
        cudaMemcpyAsync(d_cpu_tok_, d.h_cpu_tok.data(), static_cast<size_t>(d.n_cpu) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_cpu_row_, d.h_cpu_row.data(), static_cast<size_t>(d.n_cpu) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_cpu_w_, d.h_cpu_w.data(), static_cast<size_t>(d.n_cpu) * sizeof(float),
                        cudaMemcpyHostToDevice, stream_);
        launch_cpu_rows_weighted_accum(
            model_.host_rows_dev(), d_cpu_tok_, d_cpu_row_, d_cpu_w_, y_lat_accum_, d.n_cpu, n_lat, stream_);
    }

    // 5. Promote hot misses & pump background copies
    d.tier->promote(d.moe_idx, d.lk);
    d.tier->mark_gap(stream_);
    d.tier->pump(-1, 2);

    // 6. Latent RMSNorm -> up-projection [T, 768] -> [T, 3072]
    const DevTensor* lnorm = Tget("ffn_latent_norm.weight");
    if (!lnorm || !lnorm->ptr) return {model::Status::Error, "nemochonk: missing ffn_latent_norm in " + prefix};
    launch_latent_rmsnorm(y_lat_accum_, static_cast<const float*>(lnorm->ptr), y_lat_normed_, T, n_lat, g.norm_eps, stream_);
    return linear_bf16_or_mxfp8(Tget("ffn_routed_up.weight"), y_lat_normed_, u_routed, T, D, n_lat);
}

model::Result NemoChonkForward::run_moe_chunked(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                                const __nv_bfloat16* h_sc, const __nv_bfloat16* h_ffn,
                                                __nv_bfloat16* u_routed, __nv_bfloat16* u_shared, int T) {
    const int D = model_.geo().n_embd;
    for (int off = 0; off < T; off += kMaxWindowTokens) {
        const int cur = std::min(kMaxWindowTokens, T - off);
        MoeDispatch d;
        if (auto r = start_moe_routed(prefix, moe_idx, tier, h_sc + static_cast<size_t>(off) * D, cur, d); !r.ok()) return r;
        if (auto r = finish_moe_routed(prefix, h_ffn + static_cast<size_t>(off) * D,
                                       u_routed + static_cast<size_t>(off) * D,
                                       u_shared + static_cast<size_t>(off) * D, cur, d); !r.ok()) return r;
    }
    return {};
}

model::Result NemoChonkForward::advance_mtp_kv(const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                               int count, int64_t start_mtp_pos) {
    if (count <= 0 || !model_.geo().has_mtp || model_.config().mtp_depth <= 0) return {};
    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const DevTensor* emb = model_.tensor("token_embd.weight");
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    if (!emb || !ne || !nh || !lin || !an) return {};

    for (int off = 0; off < count; off += kPrefillChunk) {
        const int cur = std::min(kPrefillChunk, count - off);
        cudaMemcpyAsync(d_tokens_, next_tokens + off, static_cast<size_t>(cur) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        launch_mtp_megatron_concat_norm(
            d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr),
            h_prev + static_cast<size_t>(off) * D,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, cur, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, cur, D, 2 * D); !r.ok()) return r;
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, cur, D, g.norm_eps, stream_);
        if (auto r = run_dsa_layer("mtp.0.", 0, /*is_mtp=*/true, h_mixer_, nullptr, cur, start_mtp_pos + off); !r.ok()) return r;
    }
    mtp_kv_pos_ = start_mtp_pos + count;
    return {};
}

model::Result NemoChonkForward::run_trunk(const int32_t* tokens, int n_tokens, int64_t pos,
                                          bool compute_logits, bool save_gdp_snapshots) {
    if (!initialized_) return {model::Status::Error, "nemochonk: forward not initialized"};
    if (n_tokens <= 0) return {};
    if (n_tokens > kPrefillChunk) return {model::Status::Error, "nemochonk: chunk exceeds kPrefillChunk"};
    if (pos + n_tokens > max_context_) return {model::Status::Refused, "nemochonk: context limit exceeded"};

    if (pos == 0) {
        reset();
    } else if (last_window_n_ > 0) {
        const int auto_kept = static_cast<int>(pos - last_window_pos_);
        if (auto_kept >= 1 && auto_kept <= last_window_n_) {
            if (auto r = commit_window(auto_kept); !r.ok()) return r;
        }
    }
    if (model_.tier()) model_.tier()->begin_token(n_tokens);

    const Geometry& g = model_.geo();
    const int D = g.n_embd;
    const int gdp_q_dim = g.gdp_heads * g.gdp_k_dim;
    const int gdp_k_dim = g.gdp_heads * g.gdp_householder * g.gdp_k_dim;
    const int gdp_v_dim = g.gdp_heads * g.gdp_householder * g.gdp_v_dim;
    const bool use_overlap = model_.config().shortcut_moe_overlap && n_tokens <= kMaxWindowTokens && model_.tier() != nullptr;

    // 1. Upload tokens & tile 3-stream wide_residual
    cudaMemcpyAsync(d_tokens_, tokens, static_cast<size_t>(n_tokens) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    const DevTensor* emb = model_.tensor("token_embd.weight");
    if (!emb || !emb->ptr) return {model::Status::Error, "nemochonk: missing token_embd.weight"};
    launch_embed_tile_wide(d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr), wide_streams_, n_tokens, D, g.wide_streams, stream_);

    // 2. Run all 40 logical hybrid blocks
    int gi = 0;
    int di = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        const BlockSpec& bs = g.blocks[static_cast<size_t>(b)];
        const std::string pfx = "blk." + std::to_string(b) + ".";
        auto Tget = [&](const char* suf) -> const DevTensor* { return model_.tensor(pfx + suf); };

        // Step A: Dual read from pre-mixer wide_streams (mixer input + optional shortcut_moe_pos1 input)
        const DevTensor* arl = Tget("wr_attn.read_logit");
        const DevTensor* anw = Tget("attn_norm.weight");
        const DevTensor* srl = (bs.ffn == FfnKind::Moe) ? Tget("wr_sc.read_logit") : nullptr;
        const DevTensor* snw = (bs.ffn == FfnKind::Moe) ? Tget("sc_norm.weight") : nullptr;
        launch_wide_residual_write_dual_read(
            wide_streams_, nullptr, nullptr, nullptr, nullptr, g.max_forget,
            static_cast<const float*>(arl->ptr), static_cast<const float*>(anw->ptr), h_mixer_,
            nullptr, nullptr,
            srl ? static_cast<const float*>(srl->ptr) : nullptr,
            snw ? static_cast<const float*>(snw->ptr) : nullptr,
            srl ? h_sc_ : nullptr,
            n_tokens, D, g.norm_eps, stream_);

        // Step B: Async shortcut_moe_pos1 early dispatch BEFORE GPU mixer!
        MoeDispatch moe_disp;
        if (bs.ffn == FfnKind::Moe && use_overlap) {
            const int moe_idx = model_.moe_tier_index(b);
            if (auto r = start_moe_routed(pfx, moe_idx, model_.tier(), h_sc_, n_tokens, moe_disp); !r.ok()) return r;
        }

        // Step C: Mixer (GDP rank-3 or DSA sparse MQA)
        if (bs.mixer == MixerKind::Gdp) {
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_q.weight"), h_mixer_, gdp_q_, n_tokens, gdp_q_dim, D); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_k.weight"), h_mixer_, gdp_k_, n_tokens, gdp_k_dim, D); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_v.weight"), h_mixer_, gdp_v_, n_tokens, gdp_v_dim, D); !r.ok()) return r;
            const size_t dpitch = static_cast<size_t>(gdp_d_conv_) * sizeof(__nv_bfloat16);
            cudaMemcpy2DAsync(gdp_qkv_, dpitch, gdp_q_, gdp_q_dim * sizeof(__nv_bfloat16),
                              gdp_q_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpy2DAsync(gdp_qkv_ + gdp_q_dim, dpitch, gdp_k_, gdp_k_dim * sizeof(__nv_bfloat16),
                              gdp_k_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpy2DAsync(gdp_qkv_ + gdp_q_dim + gdp_k_dim, dpitch, gdp_v_, gdp_v_dim * sizeof(__nv_bfloat16),
                              gdp_v_dim * sizeof(__nv_bfloat16), n_tokens, cudaMemcpyDeviceToDevice, stream_);

            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_gate.weight"), h_mixer_, gdp_z_, n_tokens, g.gdp_heads * g.gdp_v_dim, D); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_decay.weight"), h_mixer_, gdp_decay_, n_tokens, g.gdp_heads, D); !r.ok()) return r;
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_beta.weight"), h_mixer_, gdp_beta_, n_tokens, g.gdp_heads * g.gdp_householder, D); !r.ok()) return r;

            const bool snaps = save_gdp_snapshots && n_tokens <= kGdpRollbackSlots;
            launch_gdp_conv1d_silu(
                gdp_qkv_, gdp_conv_w_[static_cast<size_t>(gi)],
                conv_state_[static_cast<size_t>(gi)], snaps ? conv_snap_[static_cast<size_t>(gi)] : nullptr,
                gdp_qkv_silu_, n_tokens, gdp_d_conv_, stream_);
            launch_gdp_rank3_step(
                gdp_qkv_silu_, gdp_z_, gdp_decay_, gdp_beta_,
                static_cast<const float*>(Tget("gdp_a_log")->ptr),
                static_cast<const float*>(Tget("gdp_dt_bias")->ptr),
                static_cast<const float*>(Tget("gdp_o_norm.weight")->ptr),
                ssm_state_[static_cast<size_t>(gi)], snaps ? ssm_snap_[static_cast<size_t>(gi)] : nullptr,
                gdp_out_, n_tokens, g.gdp_heads, g.norm_eps, stream_);
            if (auto r = linear_bf16_or_mxfp8(Tget("gdp_o.weight"), gdp_out_, u_mixer_, n_tokens, D, g.gdp_heads * g.gdp_v_dim); !r.ok()) return r;
            ++gi;
        } else {
            if (auto r = run_dsa_layer(pfx, di, /*is_mtp=*/false, h_mixer_, u_mixer_, n_tokens, pos); !r.ok()) return r;
            ++di;
        }

        // Step D: Write mixer update + fused FFN read (if block has FFN)
        const DevTensor* awl = Tget("wr_attn.write_logit");
        const DevTensor* aret = Tget("wr_attn.retention_logit");
        if (bs.ffn == FfnKind::None) {
            launch_wide_residual_write_dual_read(
                wide_streams_, u_mixer_, nullptr,
                static_cast<const float*>(awl->ptr), static_cast<const float*>(aret->ptr), g.max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_tokens, D, g.norm_eps, stream_);
            continue;
        }

        const DevTensor* frl = Tget("wr_ffn.read_logit");
        const DevTensor* fnw = Tget("ffn_norm.weight");
        launch_wide_residual_write_dual_read(
            wide_streams_, u_mixer_, nullptr,
            static_cast<const float*>(awl->ptr), static_cast<const float*>(aret->ptr), g.max_forget,
            static_cast<const float*>(frl->ptr), static_cast<const float*>(fnw->ptr), h_ffn_,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            n_tokens, D, g.norm_eps, stream_);

        // Step E: Dense FFN or Latent Shortcut MoE + FFN wide_residual write
        const DevTensor* fwl = Tget("wr_ffn.write_logit");
        const DevTensor* fret = Tget("wr_ffn.retention_logit");
        if (bs.ffn == FfnKind::Dense) {
            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w1.weight"), h_ffn_, dense_mid_, n_tokens, g.n_ff_dense, D); !r.ok()) return r;
            launch_clamped_relu2(dense_mid_, dense_mid_, static_cast<int64_t>(n_tokens) * g.n_ff_dense,
                                 g.clamped_relu2_limit, /*round_before_sq=*/false, stream_);
            if (auto r = linear_bf16_or_mxfp8(Tget("ffn_w2.weight"), dense_mid_, u_routed_, n_tokens, D, g.n_ff_dense); !r.ok()) return r;
            launch_wide_residual_write_dual_read(
                wide_streams_, u_routed_, nullptr,
                static_cast<const float*>(fwl->ptr), static_cast<const float*>(fret->ptr), g.max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_tokens, D, g.norm_eps, stream_);
        } else {
            const int moe_idx = model_.moe_tier_index(b);
            if (moe_disp.launched) {
                if (auto r = finish_moe_routed(pfx, h_ffn_, u_routed_, u_shared_, n_tokens, moe_disp); !r.ok()) return r;
            } else {
                if (auto r = run_moe_chunked(pfx, moe_idx, model_.tier(), h_sc_, h_ffn_, u_routed_, u_shared_, n_tokens); !r.ok()) return r;
            }
            launch_wide_residual_write_dual_read(
                wide_streams_, u_routed_, u_shared_,
                static_cast<const float*>(fwl->ptr), static_cast<const float*>(fret->ptr), g.max_forget,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                n_tokens, D, g.norm_eps, stream_);
        }
    }

    // 3. Final 3-stream readout + RMSNorm -> h_final_ [n_tokens, D]
    const DevTensor* ro_l = model_.tensor("wide_readout.read_logit");
    const DevTensor* out_n = model_.tensor("output_norm.weight");
    launch_wide_residual_readout(
        wide_streams_, static_cast<const float*>(ro_l->ptr), static_cast<const float*>(out_n->ptr),
        h_final_, n_tokens, D, g.norm_eps, stream_);

    if (compute_logits) {
        if (n_tokens > kMaxWindowTokens) {
            return {model::Status::Error, "nemochonk: compute_logits requires n_tokens <= kMaxWindowTokens"};
        }
        const DevTensor* out_w = model_.tensor("output.weight");
        if (auto r = linear_bf16_to_f32(out_w, h_final_, d_logits_, n_tokens, g.n_vocab, D); !r.ok()) return r;
        cudaMemcpyAsync(window_final_h_, h_final_, static_cast<size_t>(n_tokens) * D * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream_);
        last_window_n_ = n_tokens;
        last_window_pos_ = pos;
        last_window_has_snaps_ = save_gdp_snapshots && n_tokens <= kGdpRollbackSlots;
        last_window_tokens_.assign(tokens, tokens + n_tokens);
    } else {
        // Prefill chunk: advance MTP KV cache incrementally for all completed (next_tok, h_prev) pairs
        if (g.has_mtp && model_.config().mtp_depth > 0) {
            if (has_prev_h_ && pos > 0) {
                if (auto r = advance_mtp_kv(tokens, last_trunk_h_, 1, pos - 1); !r.ok()) return r;
            }
            if (n_tokens > 1) {
                if (auto r = advance_mtp_kv(tokens + 1, h_final_, n_tokens - 1, pos); !r.ok()) return r;
            }
        }
        cudaMemcpyAsync(last_trunk_h_, h_final_ + static_cast<size_t>(n_tokens - 1) * D,
                        static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
        has_prev_h_ = true;
        committed_pos_ = pos + n_tokens;
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("run_trunk sync");
    return {};
}

model::Result NemoChonkForward::sample_window(const model::DecodeRequest& r) {
    const int T = r.n_tokens;
    const int n_vocab = model_.geo().n_vocab;
    const bool greedy = (r.sampling == nullptr || r.sampling->greedy || r.sampling->temperature <= 0.0f);

    if (greedy && (r.sampling == nullptr || (r.sampling->logit_bias == nullptr && r.sampling->penalty_last_n <= 0))) {
        launch_argmax_f32(d_logits_, d_picks_, T, n_vocab, stream_);
    } else {
        const int* d_hist = nullptr;
        if (r.history != nullptr && r.history_len > 0) {
            const size_t need = static_cast<size_t>(T) * static_cast<size_t>(r.history_len);
            if (need > d_history_cap_) {
                free_dev(d_history_);
                if (!alloc_dev(d_history_, need)) return cuda_err("allocate sampler history");
                d_history_cap_ = need;
            }
            cudaMemcpyAsync(d_history_, r.history, need * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            d_hist = d_history_;
        }
        kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
        kernels::sample_tokens(d_logits_, T, n_vocab, d_hist, r.history_len, sp, d_picks_, stream_);
    }

    cudaMemcpyAsync(h_picks_, d_picks_, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
    if (r.logits != nullptr) {
        cudaMemcpyAsync(r.logits, d_logits_ + static_cast<size_t>(T - 1) * n_vocab,
                        static_cast<size_t>(n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("sample_window sync");

    if (r.row_tokens != nullptr) {
        for (int t = 0; t < T; ++t) r.row_tokens[t] = h_picks_[t];
    }
    if (r.next_token != nullptr) {
        *r.next_token = h_picks_[T - 1];
    }
    if (T == 1) {
        // Plain single-token decode commits immediately
        return commit_window(1);
    }
    return {};
}

model::Result NemoChonkForward::commit_window(int kept) {
    if (last_window_n_ <= 0) return {};
    const int k = std::clamp(kept, 1, last_window_n_);
    const int accept_idx = k - 1;
    const int D = model_.geo().n_embd;

    // 1. Roll back all 32 GDP layers to accepted slot `accept_idx` when rejected draft rows exist
    if (last_window_has_snaps_ && k < last_window_n_) {
        for (int gi = 0; gi < n_gdp_; ++gi) {
            launch_gdp_rollback(
                ssm_snap_[static_cast<size_t>(gi)], ssm_state_[static_cast<size_t>(gi)],
                conv_snap_[static_cast<size_t>(gi)], conv_state_[static_cast<size_t>(gi)],
                accept_idx, static_cast<int>(gdp_ssm_elems_), static_cast<int>(gdp_conv_elems_), stream_);
        }
    }

    // 2. Sync MTP DSA KV cache for the accepted window pairs
    if (model_.geo().has_mtp && model_.config().mtp_depth > 0) {
        if (has_prev_h_ && last_window_pos_ > 0) {
            if (auto r = advance_mtp_kv(last_window_tokens_.data(), last_trunk_h_, 1, last_window_pos_ - 1); !r.ok()) return r;
        }
        if (k > 1) {
            if (auto r = advance_mtp_kv(last_window_tokens_.data() + 1, window_final_h_, k - 1, last_window_pos_); !r.ok()) return r;
        }
    }

    // 3. Latch accepted row's final_hidden for the next decode / draft_begin step
    cudaMemcpyAsync(last_trunk_h_, window_final_h_ + static_cast<size_t>(accept_idx) * D,
                    static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    has_prev_h_ = true;
    committed_pos_ = last_window_pos_ + k;
    last_window_n_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("commit_window sync");
    return {};
}

model::Result NemoChonkForward::copy_logits(int row, float* out) const {
    if (!initialized_ || !out) return {model::Status::Error, "nemochonk: invalid copy_logits call"};
    if (row < 0 || row >= kMaxWindowTokens) return {model::Status::Refused, "nemochonk: logit row out of range"};
    const size_t n_vocab = static_cast<size_t>(model_.geo().n_vocab);
    if (cudaMemcpyAsync(out, d_logits_ + static_cast<size_t>(row) * n_vocab, n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) {
        return cuda_err("copy_logits");
    }
    return {};
}

model::Result NemoChonkForward::draft(int32_t anchor, int64_t pos, int max_n,
                                      std::vector<int32_t>& out_ids, std::vector<float>& out_conf) {
    out_ids.clear();
    out_conf.clear();
    const Geometry& g = model_.geo();
    if (!g.has_mtp || model_.config().mtp_depth <= 0 || !has_prev_h_ || max_n <= 0) return {};

    // Dynamic `--mtp-adaptive` VRAM hit-rate gate (PREP_DOSSIER §5.4)
    double hit_rate = 1.0;
    if (model_.tier() && model_.tier()->lookups() > 0) {
        hit_rate = static_cast<double>(model_.tier()->hits()) / static_cast<double>(model_.tier()->lookups());
    }
    const int eff_depth = std::min(
        max_n, adaptive_mtp_depth(model_.config().mtp_depth, hit_rate, model_.config().mtp_adaptive));
    if (eff_depth <= 0) return {};

    const int D = g.n_embd;
    const DevTensor* emb = model_.tensor("token_embd.weight");
    const DevTensor* ne = model_.tensor("mtp.norm_e.weight");
    const DevTensor* nh = model_.tensor("mtp.norm_h.weight");
    const DevTensor* lin = model_.tensor("mtp.linear.weight");
    const DevTensor* fn = model_.tensor("mtp.norm.weight");
    const DevTensor* an = model_.tensor("mtp.0.attn_norm.weight");
    const DevTensor* ffn_n = model_.tensor("mtp.0.ffn_norm.weight");
    const DevTensor* sc_n = model_.tensor("mtp.0.sc_norm.weight");
    const DevTensor* out_w = model_.tensor("output.weight");
    if (!emb || !ne || !nh || !lin || !fn || !an || !ffn_n || !sc_n || !out_w) {
        return {model::Status::Error, "nemochonk: incomplete MTP tensors"};
    }

    // Start from `last_trunk_h_` (position `pos - 1`) and `anchor` (token at `pos`)
    cudaMemcpyAsync(mtp_h_cur_, last_trunk_h_, static_cast<size_t>(D) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_);
    int32_t cur_tok = anchor;

    for (int step = 0; step < eff_depth; ++step) {
        const int64_t mtp_pos = (pos > 0 ? pos - 1 : 0) + step;
        if (mtp_pos >= max_context_) break;

        if (model_.draft_tier()) model_.draft_tier()->begin_token(1);
        cudaMemcpyAsync(d_tokens_, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);

        // 1. Megatron concat-norm + mtp.linear [1, 6144] -> [1, 3072]
        launch_mtp_megatron_concat_norm(
            d_tokens_, static_cast<const __nv_bfloat16*>(emb->ptr), mtp_h_cur_,
            static_cast<const float*>(ne->ptr), static_cast<const float*>(nh->ptr),
            mtp_eh_, 1, D, g.norm_eps, stream_);
        if (auto r = linear_bf16_or_mxfp8(lin, mtp_eh_, mtp_x0_, 1, D, 2 * D); !r.ok()) return r;

        // 2. Single-stream MTP decoder layer: pre-mixer shortcut input = RMSNorm(mtp_x0_, mtp.0.sc_norm)
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(an->ptr), h_mixer_, 1, D, g.norm_eps, stream_);
        launch_rmsnorm_bf16(mtp_x0_, static_cast<const float*>(sc_n->ptr), h_sc_, 1, D, g.norm_eps, stream_);

        MoeDispatch md;
        const bool mtp_overlap = model_.config().shortcut_moe_overlap && model_.draft_tier() != nullptr;
        if (mtp_overlap) {
            if (auto r = start_moe_routed("mtp.0.", 0, model_.draft_tier(), h_sc_, 1, md); !r.ok()) return r;
        }

        // 3. MTP DSA sparse MQA (fp8_kv_cache = false -> BF16 KV cache!)
        if (auto r = run_dsa_layer("mtp.0.", 0, /*is_mtp=*/true, h_mixer_, u_mixer_, 1, mtp_pos); !r.ok()) return r;

        // 4. Residual + FFN norm + Shortcut MoE
        launch_bf16_add(mtp_x0_, u_mixer_, mtp_res_, D, stream_);
        launch_rmsnorm_bf16(mtp_res_, static_cast<const float*>(ffn_n->ptr), h_ffn_, 1, D, g.norm_eps, stream_);
        if (md.launched) {
            if (auto r = finish_moe_routed("mtp.0.", h_ffn_, u_routed_, u_shared_, 1, md); !r.ok()) return r;
        } else if (model_.draft_tier() != nullptr) {
            if (auto r = run_moe_chunked("mtp.0.", 0, model_.draft_tier(), h_sc_, h_ffn_, u_routed_, u_shared_, 1); !r.ok()) return r;
        }

        // 5. h_mtp = residual + u_routed + u_shared; h_mtp_normed = RMSNorm(h_mtp, mtp.norm)
        launch_bf16_add(u_routed_, u_shared_, u_mixer_, D, stream_);
        launch_bf16_add(mtp_res_, u_mixer_, mtp_h_cur_, D, stream_);
        launch_rmsnorm_bf16(mtp_h_cur_, static_cast<const float*>(fn->ptr), mtp_h_norm_, 1, D, g.norm_eps, stream_);

        // 6. Draft-only lm_head (`--draft-lm-head q80-screen` vs exact BF16)
        if (model_.config().draft_lm_head == DraftLmHeadMode::Q80Screen &&
            model_.draft_head_screen() != nullptr && model_.draft_head_q80() != nullptr) {
            launch_bf16_to_f32(mtp_h_norm_, mtp_h_f32_, D, stream_);
            kernels::native_quantize_q8_1(mtp_h_f32_, mtp_act_q8_1_, D, 1, stream_);
            kernels::q80_screen_top1(
                model_.draft_head_screen(), model_.draft_head_q80(), mtp_act_q8_1_,
                D, g.n_vocab, screen_scratch_, d_picks_, stream_, d_draft_logit_);
        } else {
            if (auto r = linear_bf16_to_f32(out_w, mtp_h_norm_, d_logits_, 1, g.n_vocab, D); !r.ok()) return r;
            launch_argmax_f32(d_logits_, d_picks_, 1, g.n_vocab, stream_);
        }

        cudaMemcpyAsync(h_picks_, d_picks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return cuda_err("MTP draft sync");
        cur_tok = h_picks_[0];
        out_ids.push_back(cur_tok);
        out_conf.push_back(step == 0 ? 0.85f : (step == 1 ? 0.72f : 0.60f));
    }
    return {};
}

void NemoChonkForward::fill_running_state(core::RunningState& s) const {
    s = core::RunningState{};
    s.stream = stream_;
    s.regions.reserve(static_cast<size_t>(n_gdp_) * 2);
    for (int gi = 0; gi < n_gdp_; ++gi) {
        s.regions.push_back({ssm_state_[static_cast<size_t>(gi)], gdp_ssm_elems_ * sizeof(float)});
        s.regions.push_back({conv_state_[static_cast<size_t>(gi)], gdp_conv_elems_ * sizeof(__nv_bfloat16)});
    }
}

}  // namespace basalt::models::nemochonk
