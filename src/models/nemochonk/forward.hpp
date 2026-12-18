// src/models/nemochonk/forward.hpp - End-to-end 40-block NemoChonk trunk + sequential MoE MTP depth-3 GPU forward engine.
//
// Owns per-session CUDA stream, cuBLAS handle, 32 GDP rank-3 recurrent states + 4-slot rollback snapshots,
// 8 DSA paged FP8 KV/indexer caches, 1 MTP BF16 KV + FP8 indexer cache, and per-window scratch buffers.
#pragma once

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/model/adapter.hpp"
#include "models/nemochonk/model.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

inline constexpr int kPrefillChunk = 64;
inline constexpr int kGdpRollbackSlots = 4;

class NemoChonkForward {
public:
    explicit NemoChonkForward(const NemoChonkModel& model);
    ~NemoChonkForward();

    NemoChonkForward(const NemoChonkForward&) = delete;
    NemoChonkForward& operator=(const NemoChonkForward&) = delete;

    model::Result init(int64_t max_context);
    void reset();

    /// Run 40-block trunk over `tokens[0..n_tokens)` starting at sequence position `pos`.
    /// When `compute_logits` is true, computes exact BF16->FP32 logits `[n_tokens, n_vocab]`.
    /// When `save_gdp_snapshots` is true (verify window `n_tokens <= 4`), records per-slot GDP rollback states.
    model::Result run_trunk(const int32_t* tokens, int n_tokens, int64_t pos,
                            bool compute_logits, bool save_gdp_snapshots);

    /// Commit `kept` rows (`1..last_window_n_`) of the last decode window: rolls back all 32 GDP states to slot `kept-1`,
    /// updates MTP DSA KV cache for accepted pairs, and records `last_trunk_h_` for `draft_begin`.
    model::Result commit_window(int kept);

    /// Sample or greedy-pick tokens from the last `run_trunk` FP32 logits into `r.next_token` / `r.row_tokens` / `r.logits`.
    model::Result sample_window(const model::DecodeRequest& r);

    /// Copy FP32 logits of row `row` of the last decoded window to host `out`.
    model::Result copy_logits(int row, float* out) const;

    /// Run sequential MoE MTP (`mtp_layers.0`) up to `max_n` drafts (gated by `--mtp-adaptive` live VRAM hit rate).
    model::Result draft(int32_t anchor, int64_t pos, int max_n,
                        std::vector<int32_t>& out_ids, std::vector<float>& out_conf);

    /// Expose all 32 GDP SSM + 32 GDP conv1d device buffers for `--prefix-cache` checkpoints.
    void fill_running_state(core::RunningState& s) const;

    size_t kv_bytes() const { return kv_bytes_; }
    size_t gdp_state_bytes() const { return gdp_state_bytes_; }
    int64_t committed_pos() const { return committed_pos_; }
    void set_committed_pos(int64_t pos) {
        committed_pos_ = pos;
        mtp_kv_pos_ = pos > 0 ? pos - 1 : 0;
        has_prev_h_ = false;
    }

private:
    model::Result linear_bf16_or_mxfp8(const DevTensor* w, const __nv_bfloat16* x, __nv_bfloat16* y,
                                       int T, int N, int K);
    model::Result linear_bf16_to_f32(const DevTensor* w, const __nv_bfloat16* x, float* y_f32,
                                     int T, int N, int K);
    model::Result run_dsa_layer(const std::string& prefix, int dsa_idx, bool is_mtp,
                                const __nv_bfloat16* h_in, __nv_bfloat16* u_out,
                                int T, int64_t pos);

    struct MoeDispatch {
        bool launched = false;
        int moe_idx = -1;
        core::ExpertTier* tier = nullptr;
        core::ExpertTier::Lookup lk;
        int n_gpu = 0;
        int n_cpu = 0;
        std::vector<const uint8_t*> h_gpu_blobs;
        std::vector<int32_t> h_gpu_tok;
        std::vector<float> h_gpu_w;
        std::vector<int32_t> h_cpu_tok;
        std::vector<int32_t> h_cpu_row;
        std::vector<float> h_cpu_w;
    };

    model::Result start_moe_routed(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                   const __nv_bfloat16* h_sc, int T, MoeDispatch& d);
    model::Result finish_moe_routed(const std::string& prefix, const __nv_bfloat16* h_ffn,
                                    __nv_bfloat16* u_routed, __nv_bfloat16* u_shared,
                                    int T, MoeDispatch& d);
    model::Result run_moe_chunked(const std::string& prefix, int moe_idx, core::ExpertTier* tier,
                                  const __nv_bfloat16* h_sc, const __nv_bfloat16* h_ffn,
                                  __nv_bfloat16* u_routed, __nv_bfloat16* u_shared, int T);
    model::Result advance_mtp_kv(const int32_t* next_tokens, const __nv_bfloat16* h_prev,
                                 int count, int64_t start_mtp_pos);

    const NemoChonkModel& model_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    int64_t max_context_ = 0;
    bool initialized_ = false;

    int n_gdp_ = 0;
    int n_dsa_ = 0;
    int gdp_d_conv_ = 0;
    size_t gdp_ssm_elems_ = 0;
    size_t gdp_conv_elems_ = 0;
    size_t gdp_state_bytes_ = 0;
    size_t kv_bytes_ = 0;

    // 32 GDP recurrent states + concatenated [16896, 4] conv weights + 4-slot MTP rollback snapshots
    std::vector<float*> ssm_state_;
    std::vector<__nv_bfloat16*> conv_state_;
    std::vector<float*> ssm_snap_;
    std::vector<__nv_bfloat16*> conv_snap_;
    std::vector<__nv_bfloat16*> gdp_conv_w_;

    // 8 trunk DSA paged caches (132B/tok indexer K + 528B/tok FP8 KV)
    std::vector<uint8_t*> dsa_idx_k_cache_;
    std::vector<uint8_t*> dsa_kv_cache_;

    // 1 MTP DSA cache (132B/tok indexer K + 1024B/tok BF16 KV)
    uint8_t* mtp_idx_k_cache_ = nullptr;
    __nv_bfloat16* mtp_kv_cache_bf16_ = nullptr;

    // Trunk activation & scratch buffers (sized for up to kPrefillChunk tokens)
    int32_t* d_tokens_ = nullptr;
    int32_t* d_slots_ = nullptr;
    int32_t* d_seq_lens_ = nullptr;
    __nv_bfloat16* wide_streams_ = nullptr;   // [kPrefillChunk, 3 * D]
    __nv_bfloat16* h_mixer_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* h_sc_ = nullptr;           // [kPrefillChunk, D]
    __nv_bfloat16* h_ffn_ = nullptr;          // [kPrefillChunk, D]
    __nv_bfloat16* u_mixer_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* u_routed_ = nullptr;       // [kPrefillChunk, D]
    __nv_bfloat16* u_shared_ = nullptr;       // [kPrefillChunk, D]
    __nv_bfloat16* h_final_ = nullptr;        // [kPrefillChunk, D]
    __nv_bfloat16* window_final_h_ = nullptr; // [kMaxWindowTokens, D]
    __nv_bfloat16* last_trunk_h_ = nullptr;   // [1, D]

    // GDP scratch
    __nv_bfloat16* gdp_q_ = nullptr;          // [kPrefillChunk, 3072]
    __nv_bfloat16* gdp_k_ = nullptr;          // [kPrefillChunk, 9216]
    __nv_bfloat16* gdp_v_ = nullptr;          // [kPrefillChunk, 4608]
    __nv_bfloat16* gdp_qkv_ = nullptr;        // [kPrefillChunk, 16896]
    __nv_bfloat16* gdp_qkv_silu_ = nullptr;   // [kPrefillChunk, 16896]
    __nv_bfloat16* gdp_z_ = nullptr;          // [kPrefillChunk, 1536]
    __nv_bfloat16* gdp_decay_ = nullptr;      // [kPrefillChunk, 24]
    __nv_bfloat16* gdp_beta_ = nullptr;       // [kPrefillChunk, 72]
    __nv_bfloat16* gdp_out_ = nullptr;        // [kPrefillChunk, 1536]

    // DSA scratch
    __nv_bfloat16* dsa_q_ = nullptr;          // [kPrefillChunk, 4096]
    __nv_bfloat16* dsa_k_ = nullptr;          // [kPrefillChunk, 256]
    __nv_bfloat16* dsa_v_ = nullptr;          // [kPrefillChunk, 256]
    __nv_bfloat16* dsa_attn_out_ = nullptr;   // [kPrefillChunk, 4096]
    __nv_bfloat16* idx_q_normed_ = nullptr;   // [kPrefillChunk, D]
    __nv_bfloat16* idx_q_ = nullptr;          // [kPrefillChunk, 512]
    __nv_bfloat16* idx_k_ = nullptr;          // [kPrefillChunk, 128]
    __nv_bfloat16* idx_w_ = nullptr;          // [kPrefillChunk, 4]
    uint8_t* idx_q_fp8_ = nullptr;            // [kPrefillChunk, 512]
    float* idx_w_eff_ = nullptr;              // [kPrefillChunk, 4]
    float* idx_scores_ = nullptr;             // [kPrefillChunk, max_context]
    int32_t* idx_topk_ = nullptr;             // [kPrefillChunk, dsa_topk]

    // Dense FFN & MoE scratch
    __nv_bfloat16* dense_mid_ = nullptr;      // [kPrefillChunk, 14336]
    __nv_bfloat16* sh_mid_ = nullptr;         // [kPrefillChunk, 4096]
    float* router_logits_ = nullptr;          // [kMaxWindowTokens, 512]
    int32_t* d_topk_ids_ = nullptr;           // [kMaxWindowTokens, 8]
    float* d_topk_w_ = nullptr;               // [kMaxWindowTokens, 8]
    __nv_bfloat16* h_lat_ = nullptr;          // [kMaxWindowTokens, 768]
    float* h_lat_f32_ = nullptr;              // [kMaxWindowTokens, 768]
    float* y_lat_accum_ = nullptr;            // [kMaxWindowTokens, 768]
    __nv_bfloat16* y_lat_normed_ = nullptr;   // [kMaxWindowTokens, 768]
    __nv_bfloat16* moe_mid_ = nullptr;        // [kMaxWindowTokens * 8, 4096]
    const uint8_t** d_gpu_blobs_ = nullptr;   // [kMaxWindowTokens * 8]
    int32_t* d_gpu_tok_ = nullptr;            // [kMaxWindowTokens * 8]
    float* d_gpu_w_ = nullptr;                // [kMaxWindowTokens * 8]
    int32_t* d_cpu_tok_ = nullptr;            // [kMaxWindowTokens * 8]
    int32_t* d_cpu_row_ = nullptr;            // [kMaxWindowTokens * 8]
    float* d_cpu_w_ = nullptr;                // [kMaxWindowTokens * 8]

    // MXFP8 activation quant + prefill weight dequant scratch
    uint8_t* act_fp8_ = nullptr;              // [kMaxWindowTokens, 14336]
    uint8_t* act_scale_ = nullptr;            // [kMaxWindowTokens, 14336/32]
    __nv_bfloat16* mx8_w_bf16_tmp_ = nullptr; // [14336 * 3072] BF16 (88 MiB, prefill only)

    // Logits, sampling & MTP draft scratch
    float* d_logits_ = nullptr;               // [kMaxWindowTokens, n_vocab]
    int32_t* d_picks_ = nullptr;              // [kMaxWindowTokens]
    int32_t* d_history_ = nullptr;
    size_t d_history_cap_ = 0;
    __nv_bfloat16* mtp_eh_ = nullptr;         // [kPrefillChunk, 2 * D]
    __nv_bfloat16* mtp_x0_ = nullptr;         // [kPrefillChunk, D]
    __nv_bfloat16* mtp_res_ = nullptr;        // [kMaxWindowTokens, D]
    __nv_bfloat16* mtp_h_cur_ = nullptr;      // [1, D]
    __nv_bfloat16* mtp_h_norm_ = nullptr;     // [1, D]
    float* mtp_h_f32_ = nullptr;              // [D]
    uint8_t* mtp_act_q8_1_ = nullptr;         // [D/32 * 36]
    void* screen_scratch_ = nullptr;          // q80_screen_scratch_bytes(n_vocab)
    float* d_draft_logit_ = nullptr;          // [1]

    // Pinned host staging for router/picks
    int32_t* h_topk_ids_ = nullptr;
    float* h_topk_w_ = nullptr;
    int32_t* h_picks_ = nullptr;

    // Bookkeeping for rollback & MTP synchronization
    int64_t committed_pos_ = 0;
    int64_t mtp_kv_pos_ = 0;
    bool has_prev_h_ = false;
    int last_window_n_ = 0;
    int64_t last_window_pos_ = 0;
    bool last_window_has_snaps_ = false;
    std::vector<int32_t> last_window_tokens_;
};

}  // namespace basalt::models::nemochonk
