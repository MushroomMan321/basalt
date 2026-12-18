// include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp - Opt-in BF16 DFly2-QSA drafter for Qwen4-35B-A3B.
//
// Zero persistent drafter history KV cache: each of the 5 bidirectional GQA draft layers pairs 1-to-1
// with an upper target QSA layer (23, 27, 31, 35, 39 -> qsa_slot 5..9), reading the target's resident
// QSA KV cache directly at the committed top-2048 cell indices for the anchor's predecessor row (a - 1).
// After the 5-layer bidirectional trunk and final norm, sequential HiddenStatesCorrectionQSA (SwiGLU +
// causal AttentiveCorrectionQSA over target layer 39 + local prefix 0..j) refines slots j = 1..7 and
// scores against the target's own NativeHead. Optional D0c confidence clipping is disabled by default.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/qwen4exp/decode/dfly2_timing.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

inline constexpr int kDflyQsaLayers = 5;
inline constexpr int kDflyQsaBlock = 8;        ///< 1 anchor + 7 mask proposals
inline constexpr int kDflyQsaDrafts = 7;       ///< B - 1 proposals
inline constexpr int kDflyQsaWidth = 2048;     ///< Qwen4-35B-A3B hidden_size
inline constexpr int kDflyQsaInter = 6144;     ///< trunk MLP intermediate_size
inline constexpr int kDflyQsaHcInter = 2048;   ///< hidden_correction SwiGLU intermediate_size
inline constexpr int kDflyQsaHeads = 16;       ///< GQA query heads
inline constexpr int kDflyQsaKvHeads = 2;      ///< GQA KV heads
inline constexpr int kDflyQsaHeadDim = 256;    ///< head_dim
inline constexpr int kDflyQsaRot = 64;         ///< partial RoPE 0.25 * 256
inline constexpr int kDflyQsaMaskId = 248077;  ///< Qwen4 mask token ID
inline constexpr int kDflyQsaSelCap = 2051;    ///< idx_top_k (2048) + idx_block (4) - 1
inline constexpr int kDflyQsaTensors = 73;     ///< 5*11 layer + 18 head/fusion/HC/conf tensors
inline constexpr std::array<int, kDflyQsaLayers> kDflyQsaTargetLayers = {23, 27, 31, 35, 39};

struct DflyQsaDims {
    int layers = kDflyQsaLayers;
    int block_size = kDflyQsaBlock;
    int E = kDflyQsaWidth;
    int ffn = kDflyQsaInter;
    int hc_ffn = kDflyQsaHcInter;
    int heads = kDflyQsaHeads;
    int kv_heads = kDflyQsaKvHeads;
    int head_dim = kDflyQsaHeadDim;
    int rot_dim = kDflyQsaRot;
    int mask_id = kDflyQsaMaskId;
    int topk_cap = kDflyQsaSelCap;
    int vocab = 248320;
    float rms_eps = 1e-6f;
    float rope_theta = 1e7f;
    float conf_clip = 0.0f;   ///< opt-in D0c confidence clip threshold (0 = disabled, default)
    std::array<int, kDflyQsaLayers> qsa_layers = kDflyQsaTargetLayers;
};

struct DflyQsaSpec {
    std::string name;
    std::vector<uint64_t> shape;
    bool f32 = false;      ///< widened to FP32 on device
    bool add_one = false;  ///< Gemma/Qwen4 RMSNorm weight: effective gamma = 1.0f + w
    uint64_t elems() const;
    uint64_t file_bytes() const { return elems() * 2; }            ///< BF16 on disk
    uint64_t dev_bytes() const { return elems() * (f32 ? 4 : 2); } ///< BF16 matrices / FP32 vectors
};

struct DflyQsaTensor {
    uint64_t offset = 0;   ///< absolute file offset
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

struct DflyQsaHeader {
    std::string file_path;
    uint64_t file_bytes = 0;
    uint64_t data_base = 0;
    std::map<std::string, DflyQsaTensor> tensors;
};

/// Inputs checked before enabling DFly2-QSA (fail closed on any unsupported configuration).
struct DflyQsaCompatInputs {
    bool serve = false;
    bool multi_gpu = false;
    bool looped = false;
    std::string kv = "fp16";
    int64_t kv_resident = 0;
    bool dflash2_dir_given = false;
    std::string drafter;
    std::string dfly2_qsa_path;
    float conf_clip = 0.0f;
};

// ---- Host-only validation, sizing, and draft loop (dfly2_qsa_meta.cpp, no CUDA) ----

/// All 73 expected tensors for the DFly2-QSA checkpoint (BF16 on disk, 27 Gemma 1+w RMSNorms).
std::vector<DflyQsaSpec> dfly2_qsa_specs(const DflyQsaDims& d);

/// Resolves a standalone `.safetensors` file or a directory containing `drafter_best.safetensors` /
/// `model.safetensors`, validates header JSON, strict BF16 dtype, bounds, and exact 73-tensor schema.
bool dfly2_qsa_parse_safetensors(const std::string& path_or_dir, const DflyQsaDims& d,
                                 DflyQsaHeader& out, std::string& err);

/// Validates the parsed header against an in-memory safetensors JSON string (for unit tests).
bool dfly2_qsa_parse_header_json(const char* json_text, size_t json_len, uint64_t data_base,
                                 uint64_t file_bytes, const DflyQsaDims& d,
                                 DflyQsaHeader& out, std::string& err);

/// Fails closed if the target model's geometry does not match the DFly2-QSA contract.
bool dfly2_qsa_check_target(const basalt::core::ModelGeometry& g, int64_t n_vocab,
                            const DflyQsaDims& d, std::string& err);

/// Fails closed on incompatible runtime flags (split GPU, looped, rotated/hybrid/streamed KV, etc.).
bool dfly2_qsa_check_runtime_compat(const DflyQsaCompatInputs& in, std::string& err);

/// 32-row tiles, each 64 weights stored as one uint4 plus two half scales.
inline uint64_t dfly2_qsa_screen_bytes(const DflyQsaDims& d) {
    return ((uint64_t(d.vocab) + 31) / 32) * 32 * (uint64_t(d.E) / 64) * 20;
}

/// Exact device bytes required by DFly2-QSA weights, per-slot committed taps, verify tap, and shared
/// runner scratch (zero persistent drafter KV cache).
uint64_t dfly2_qsa_plan_bytes(const DflyQsaDims& d, int max_slots, int max_t, bool screen = false);

/// Separate controls for on-load BF16 -> NVFP4_PLANES packing of DFly2-QSA linear projections.
/// Both default on for the fast path and remain overridable to 0 via --exp. Target weights and shared lm_head are never modified.
struct DflyQsaNvfp4Config {
    bool trunk = false;   ///< --exp dfly2_nvfp4_trunk: mtp_fusion.eh_proj + layers.0..4 linear projections (36 mats)
    bool head = false;    ///< --exp dfly2_nvfp4_head:  hidden_correction linear projections (7 mats)
    bool any() const { return trunk || head; }
    bool operator==(const DflyQsaNvfp4Config& o) const { return trunk == o.trunk && head == o.head; }
    bool operator!=(const DflyQsaNvfp4Config& o) const { return !(*this == o); }
};

/// Reads the separate controls `dfly2_nvfp4_trunk` and `dfly2_nvfp4_head` (both default on).
DflyQsaNvfp4Config dfly2_qsa_nvfp4_config_from_exp();

/// Runtime regime-gated drafting decision (concurrency bucket, context length, online acceptance EMA).
struct DflyQsaRegimeDecision {
    int max_drafts = kDflyQsaDrafts;   ///< Max drafts [1..7] for this concurrency bucket
    float cum_clip = -0.06f;           ///< Expected-rate threshold (-rc) for conditional IF / batch clipping
};

/// Returns whether the Q8_0 screen draft LM head should be enabled by default (true unless overridden
/// via dfly2_q80_screen=0 or an alternative draft LM head flag such as dfly2_nvfp4_lm_head=1).
bool dfly2_qsa_default_q80_screen();

/// Returns the default draft LM shortlist row count (98,304 when vocab >= 98,304, overridable via dfly2_lm_rows).
int dfly2_qsa_default_lm_rows(int vocab);

/// Selects per-slot draft depth and expected-rate clipping threshold by active concurrency bucket,
/// sequence position, online accepted-tokens EMA, and GPU SM count (zero host sync, zero graph recapture).
DflyQsaRegimeDecision dfly2_qsa_regime_policy(int active_slots, int64_t pos, float tau_ema, int obs_windows,
                                              int sm_count = 0);

/// Logical tensor group used to route separate trunk vs draft-head NVFP4 opt-ins.
enum class DflyQsaTensorGroup : uint8_t {
    Other = 0,   ///< Norms, gates, confidence head, non-linear vectors (always preserved as FP32)
    Trunk = 1,   ///< mtp_fusion.eh_proj + 5-layer trunk Q/K/V/O/gate/up/down projections
    Head  = 2,   ///< hidden_correction gate/up/down/q_in/k_in/v_in/o_proj projections
};

/// Classifies a DFly2-QSA tensor spec into Trunk, Head, or Other.
DflyQsaTensorGroup dfly2_qsa_tensor_group(const DflyQsaSpec& s);

/// Returns true iff `s` is a 2D BF16 linear projection satisfying both `nvfp4p::fits(rows, K)`
/// (rows % 128 == 0 && K % 64 == 0) and the `wgemm::Format::Nvfp4` chunk requirement (K % 256 == 0).
bool dfly2_qsa_nvfp4_shape_supported(const DflyQsaSpec& s);

/// Returns true iff `s` should be packed to NVFP4_PLANES under `cfg`.
bool dfly2_qsa_should_pack_nvfp4(const DflyQsaSpec& s, const DflyQsaNvfp4Config& cfg, const DflyQsaDims& d);

/// Explicit load-time NVFP4 packing, preservation, and transient BF16 memory accounting.
struct DflyQsaNvfp4PackStats {
    DflyQsaNvfp4Config cfg{};
    int total_tensors = 0;                 ///< 73
    int trunk_packed = 0;                  ///< Trunk matrices packed to NVFP4_PLANES
    int head_packed = 0;                   ///< Draft-head (HC) matrices packed to NVFP4_PLANES
    int trunk_kept_bf16 = 0;               ///< Trunk matrices kept in BF16 (opt-in off)
    int head_kept_bf16 = 0;                ///< Draft-head matrices kept in BF16 (opt-in off)
    int preserved_norms = 0;               ///< RMSNorm tensors preserved as FP32 (27)
    int preserved_small = 0;               ///< Small/vector FP32 tensors preserved (mtp_gate, conf_w, conf_b = 3)
    int preserved_unsupported = 0;         ///< Opted-in 2D BF16 tensors preserved due to unsupported shape
    uint64_t bf16_source_bytes = 0;        ///< BF16 byte size of packed matrices before conversion
    uint64_t nvfp4_plane_bytes = 0;        ///< Tight NVFP4_PLANES bytes allocated for packed matrices
    uint64_t nvfp4_scale_bytes = 0;        ///< Device FP32 global scale bytes (4 B per packed matrix)
    uint64_t transient_bf16_peak_bytes = 0;  ///< Peak transient BF16 device staging bytes during on-load packing
    uint64_t transient_bf16_freed_bytes = 0; ///< Transient BF16 bytes freed after conversion completes
    uint64_t resident_weight_bytes = 0;      ///< Total resident device weight bytes (NVFP4 + scales + kept BF16 + FP32)
    uint64_t bf16_baseline_weight_bytes = 0; ///< Equivalent pure-BF16 resident device weight bytes
    uint64_t saved_weight_bytes = 0;         ///< Resident weight bytes saved vs BF16 baseline

    int total_packed() const { return trunk_packed + head_packed; }
    int total_preserved() const {
        return trunk_kept_bf16 + head_kept_bf16 + preserved_norms + preserved_small + preserved_unsupported;
    }
};

/// Computes the deterministic packing and byte accounting plan for `d` and `cfg` (host-only).
DflyQsaNvfp4PackStats dfly2_qsa_plan_nvfp4_pack(const DflyQsaDims& d, const DflyQsaNvfp4Config& cfg);

/// Exact device bytes required by DFly2-QSA under `cfg` (matches the 3-arg overload when `!cfg.any()`).
uint64_t dfly2_qsa_plan_bytes(const DflyQsaDims& d, int max_slots, int max_t, const DflyQsaNvfp4Config& cfg, bool screen = false,
                              bool nvfp4_lm_head = false, bool q4_lm_head = false);

/// Host-only per-call dispatch counters for DFly2-QSA trunk and draft-head linear projections.
struct DflyQsaLinearStats {
    int64_t draft_windows = 0;          ///< Draft calls that executed the 5-layer trunk
    int64_t head_steps = 0;             ///< Sequential HC steps executed (up to 7 per window)
    int64_t trunk_nvfp4_launches = 0;   ///< Actual wgemm(Format::Nvfp4) kernel launches in trunk
    int64_t trunk_nvfp4_matrices = 0;   ///< Logical trunk linear matrices evaluated in NVFP4_PLANES
    int64_t trunk_bf16_launches = 0;    ///< Actual BF16 GEMV launches in trunk
    int64_t trunk_bf16_matrices = 0;    ///< Logical trunk linear matrices evaluated in BF16
    int64_t head_nvfp4_launches = 0;    ///< Actual wgemm(Format::Nvfp4) kernel launches in draft head (HC)
    int64_t head_nvfp4_matrices = 0;    ///< Logical draft-head linear matrices evaluated in NVFP4_PLANES
    int64_t head_bf16_launches = 0;     ///< Actual BF16 GEMV launches in draft head (HC)
    int64_t head_bf16_matrices = 0;     ///< Logical draft-head linear matrices evaluated in BF16
    int64_t fallback_bf16_matrices = 0; ///< Opted-in matrices that fell back to BF16

    int64_t total_nvfp4_matrices() const { return trunk_nvfp4_matrices + head_nvfp4_matrices; }
    int64_t total_bf16_matrices() const { return trunk_bf16_matrices + head_bf16_matrices; }
    int64_t total_matrices() const { return total_nvfp4_matrices() + total_bf16_matrices(); }
};

/// Formats one parseable JSON line (`DFLY2_NVFP4_PACK {...}`) summarizing load-time packing & accounting.
std::string dfly2_qsa_format_nvfp4_pack_line(const DflyQsaNvfp4PackStats& st);

/// Formats one parseable JSON line (`DFLY2_LINEAR_DISPATCH {...}`) outside timed work proving linear dispatch.
std::string dfly2_qsa_format_linear_dispatch_line(const char* scope, uint64_t req_id,
                                                  const DflyQsaNvfp4PackStats& pack,
                                                  const DflyQsaLinearStats& st);

/// Target layer mask (bits for layers 23, 27, 31, 35, 39) for prefill/verify capture hooks.
uint64_t dfly2_qsa_layer_mask(const DflyQsaDims& d);

/// Maps target layer id -> draft layer index [0..4], or -1 if not one of the 5 paired QSA layers.
int dfly2_qsa_layer_slot(const DflyQsaDims& d, int target_layer);

/// Gemma/Qwen4 RMSNorm conversion helper: 1.0f + bf16_to_f32(raw).
float dfly2_qsa_norm_weight(uint16_t bf16_bits);

/// Host-only per-call dispatch counters for the 5 DFly2-QSA trunk sparse attention layers.
/// Always active with zero GPU overhead and zero hot-path logging (works identically with timers off).
struct DflyQsaTrunkStats {
    int64_t draft_windows = 0;    ///< Draft calls that executed the 5-layer trunk
    int64_t control_calls = 0;    ///< Actual control gqa_block_kernel launches
    int64_t opt_calls = 0;        ///< Actual optimized gqa_trunk_opt_splitk_kernel launches
    int64_t fallback_calls = 0;   ///< Opt-path calls that fell back to gqa_block_kernel
    int64_t fb_null_scratch = 0;
    int64_t fb_short_scratch = 0;
    int64_t fb_small_nq = 0;
    int64_t fb_empty_ctx = 0;
    int64_t fb_head_group = 0;
    int64_t fb_unaligned_scratch = 0;

    void record(basalt::kernels::DflyQsaTrunkDispatch d) {
        using D = basalt::kernels::DflyQsaTrunkDispatch;
        switch (d) {
            case D::ControlBlock: ++control_calls; break;
            case D::OptSplitK: ++opt_calls; break;
            case D::FallbackNullScratch: ++fallback_calls; ++fb_null_scratch; break;
            case D::FallbackShortScratch: ++fallback_calls; ++fb_short_scratch; break;
            case D::FallbackSmallNq: ++fallback_calls; ++fb_small_nq; break;
            case D::FallbackEmptyCtx: ++fallback_calls; ++fb_empty_ctx; break;
            case D::FallbackHeadGroup: ++fallback_calls; ++fb_head_group; break;
            case D::FallbackUnalignedScratch: ++fallback_calls; ++fb_unaligned_scratch; break;
        }
    }
    int64_t total_calls() const { return control_calls + opt_calls + fallback_calls; }
};

/// Formats one parseable JSON summary line (`DFLY2_TRUNK_DISPATCH {...}`) outside timed work.
std::string dfly2_qsa_format_trunk_dispatch_line(const char* scope, uint64_t req_id, bool opt_flag,
                                                 const DflyQsaTrunkStats& st);

/// Host-testable B8 7-proposal sequential HC loop with optional D0c confidence clipping.
/// When `conf_clip > 0.0f`, `eval_conf(j, prev, conf)` runs BEFORE `sample_head(j, tok)`: if
/// `conf < conf_clip`, the loop ends before scoring slot `j`'s LM head.
bool dfly2_qsa_draft_loop(int n, int32_t anchor, float conf_clip,
                          const std::function<bool(int j, int32_t prev, float& conf)>& eval_conf,
                          const std::function<bool(int j, int32_t& tok)>& sample_head,
                          int32_t* ids, float* confs, int& made);

// ---- Device weights, per-slot committed tap, and shared runner (dfly2_qsa.cpp) ----

/// Device handle for one NVFP4_PLANES projection (planes buffer + device FP32 global scale).
struct DflyQsaNvfp4Mat {
    const void* planes = nullptr;
    const float* scale = nullptr;
    bool active() const { return planes != nullptr && scale != nullptr; }
};

struct DflyQsaLayerWeights {
    const float* in_ln = nullptr;        ///< [2048] FP32 (1 + w)
    const float* post_attn_ln = nullptr; ///< [2048] FP32 (1 + w)
    const float* q_norm = nullptr;       ///< [256]  FP32 (1 + w)
    const float* k_norm = nullptr;       ///< [256]  FP32 (1 + w)
    const uint16_t* q_proj = nullptr;    ///< [8192, 2048] BF16 (query + gate)
    const uint16_t* k_proj = nullptr;    ///< [512, 2048]  BF16
    const uint16_t* v_proj = nullptr;    ///< [512, 2048]  BF16
    const uint16_t* o_proj = nullptr;    ///< [2048, 4096] BF16
    const uint16_t* mlp_gate = nullptr;  ///< [6144, 2048] BF16
    const uint16_t* mlp_up = nullptr;    ///< [6144, 2048] BF16
    const uint16_t* mlp_down = nullptr;  ///< [2048, 6144] BF16
    // Opt-in NVFP4_PLANES handles (non-null iff packed on load; corresponding BF16 pointer is null)
    DflyQsaNvfp4Mat q_fp4{};
    DflyQsaNvfp4Mat k_fp4{};
    DflyQsaNvfp4Mat v_fp4{};
    DflyQsaNvfp4Mat o_fp4{};
    DflyQsaNvfp4Mat mlp_gate_fp4{};
    DflyQsaNvfp4Mat mlp_up_fp4{};
    DflyQsaNvfp4Mat mlp_down_fp4{};
};

/// BF16 (or opt-in NVFP4_PLANES) weights on GPU + read-only borrows of target NativeHead and NativeEmbed.
class DflyQsaWeights {
public:
    ~DflyQsaWeights();
    DflyQsaWeights() = default;
    DflyQsaWeights(const DflyQsaWeights&) = delete;
    DflyQsaWeights& operator=(const DflyQsaWeights&) = delete;

    /// Validates and uploads all 73 tensors from `path_or_dir` using opt-in exp flags for NVFP4 packing.
    bool load(const std::string& path_or_dir, const basalt::core::ModelGeometry& g,
              int64_t n_vocab, float conf_clip, std::string& err);

    /// Validates and uploads all 73 tensors with an explicit `nvfp4_cfg` (for tests and callers).
    bool load(const std::string& path_or_dir, const basalt::core::ModelGeometry& g,
              int64_t n_vocab, float conf_clip, const DflyQsaNvfp4Config& nvfp4_cfg, std::string& err);

    /// Binds target NativeHead and NativeEmbed once target weights have landed.
    bool bind_target(const basalt::core::NativeHead& head, const basalt::core::NativeEmbed& embed,
                     std::string& err);

    /// Allocates device buffers from `dims` alone (for synthetic parity tests).
    bool allocate_for_test(const DflyQsaDims& d, std::string& err);
    /// Converts already-populated BF16 device slots to tight NVFP4_PLANES via nvfp4p::from_bf16 and
    /// frees the superseded BF16 device buffers (for synthetic GPU parity tests).
    bool pack_nvfp4_from_loaded_for_test(const DflyQsaNvfp4Config& nvfp4_cfg, std::string& err);
    void* slot(const std::string& name) const;
    const float* scale_slot(const std::string& name) const;
    void bind_raw_for_test(const basalt::core::NativeHead* head, const basalt::core::NativeEmbed* embed) {
        head_ = head;
        embed_ = embed;
    }

    bool loaded() const { return !slots_.empty(); }
    uint64_t bytes() const { return bytes_; }
    const DflyQsaDims& dims() const { return dims_; }
    const DflyQsaNvfp4Config& nvfp4_cfg() const { return nvfp4_cfg_; }
    const DflyQsaNvfp4PackStats& nvfp4_pack_stats() const { return pack_stats_; }
    std::vector<int> target_layers_vec() const {
        return std::vector<int>(dims_.qsa_layers.begin(), dims_.qsa_layers.end());
    }

    std::array<DflyQsaLayerWeights, kDflyQsaLayers> layer{};
    const float* final_norm = nullptr;       ///< [2048] FP32 (1 + w)
    const float* mtp_enorm = nullptr;        ///< [2048] FP32 (1 + w)
    const float* mtp_hnorm = nullptr;        ///< [2048] FP32 (1 + w)
    const float* mtp_gate = nullptr;         ///< [2048] FP32 (raw)
    const uint16_t* mtp_eh_proj = nullptr;   ///< [2048, 4096] BF16
    DflyQsaNvfp4Mat mtp_eh_proj_fp4{};
    const float* hc_hidden_norm = nullptr;   ///< [2048] FP32 (1 + w)
    const float* hc_embed_norm = nullptr;    ///< [2048] FP32 (1 + w)
    const uint16_t* hc_gate = nullptr;       ///< [2048, 4096] BF16
    const uint16_t* hc_up = nullptr;         ///< [2048, 4096] BF16
    const uint16_t* hc_down = nullptr;       ///< [2048, 2048] BF16
    const uint16_t* hc_q_in = nullptr;       ///< [4096, 4096] BF16
    const uint16_t* hc_k_in = nullptr;       ///< [512, 2048]  BF16
    const uint16_t* hc_v_in = nullptr;       ///< [512, 2048]  BF16
    const float* hc_q_norm = nullptr;        ///< [256]  FP32 (1 + w)
    const float* hc_k_norm = nullptr;        ///< [256]  FP32 (1 + w)
    const uint16_t* hc_o_proj = nullptr;     ///< [2048, 4096] BF16
    DflyQsaNvfp4Mat hc_gate_fp4{};
    DflyQsaNvfp4Mat hc_up_fp4{};
    DflyQsaNvfp4Mat hc_down_fp4{};
    DflyQsaNvfp4Mat hc_q_in_fp4{};
    DflyQsaNvfp4Mat hc_k_in_fp4{};
    DflyQsaNvfp4Mat hc_v_in_fp4{};
    DflyQsaNvfp4Mat hc_o_proj_fp4{};
    const float* conf_w = nullptr;           ///< [2048] FP32 (raw)
    const float* conf_b = nullptr;           ///< [1]    FP32 (raw)

    const basalt::core::NativeHead* head() const { return head_; }
    const basalt::core::NativeEmbed* embed() const { return embed_; }

private:
    void release_weights();
    bool allocate_impl(const DflyQsaDims& d, const DflyQsaNvfp4Config& nvfp4_cfg, std::string& err);
    void wire_pointers();

    DflyQsaDims dims_{};
    DflyQsaNvfp4Config nvfp4_cfg_{};
    DflyQsaNvfp4PackStats pack_stats_{};
    std::map<std::string, void*> slots_;
    std::map<std::string, float*> fp4_scales_;
    float* fp4_scale_buf_ = nullptr;
    uint64_t bytes_ = 0;
    int device_ = -1;
    const basalt::core::NativeHead* head_ = nullptr;
    const basalt::core::NativeEmbed* embed_ = nullptr;
};

/// Per-slot committed tap (only ~49 KiB/slot; zero drafter KV cache).
/// Stores ONLY the last committed row (pos = a - 1) so rejected tail rows never pollute drafting,
/// and invalidates cleanly on slot reset, KV trim, or checkpoint restore.
class DflyQsaSlotTap {
public:
    ~DflyQsaSlotTap();
    DflyQsaSlotTap() = default;
    DflyQsaSlotTap(const DflyQsaSlotTap&) = delete;
    DflyQsaSlotTap& operator=(const DflyQsaSlotTap&) = delete;
    DflyQsaSlotTap(DflyQsaSlotTap&&) noexcept;
    DflyQsaSlotTap& operator=(DflyQsaSlotTap&&) noexcept;

    bool init(const DflyQsaDims& d, std::string& err);
    void invalidate();

    /// Captures the committed row `row` (at sequence position `committed_pos = a - 1`) from the
    /// verifier's `head_mixed` and per-layer `dfly_qsa_sel` tap buffers on `stream`.
    bool capture_verify_row(const float* head_mixed_row, const int32_t* const* sel_rows,
                            int64_t committed_pos, void* stream, std::string& err);

    /// Prepares metadata and returns device destination buffers for batched 5-layer capture.
    bool prepare_batch_capture(int64_t committed_pos, float*& dst_hidden, int32_t*& dst_sel, int& width) {
        if (!hidden_ || !sel_ || committed_pos < 0 || layers_ != kDflyQsaLayers) {
            invalidate();
            return false;
        }
        width = (int) std::min<int64_t>(committed_pos + 1, cap_);
        sel_mask_ = (1u << layers_) - 1u;
        for (int i = 0; i < layers_; ++i) sel_n_[(size_t) i] = width;
        valid_pos_ = committed_pos;
        dst_hidden = hidden_;
        dst_sel = sel_;
        return true;
    }

    /// Captures one upper-5 QSA layer's selected indices for the last prompt token during prefill.
    bool capture_prefill_sel(int slot_idx, const int32_t* sel_row, int64_t committed_pos,
                             void* stream, std::string& err);

    /// Captures the final prompt token's post-output_hc hidden state and commits `valid_pos`.
    bool capture_prefill_hidden(const float* hidden_row, int64_t committed_pos,
                                void* stream, std::string& err);

    bool valid_for(int64_t anchor_pos) const {
        return valid_pos_ >= 0 && anchor_pos == valid_pos_ + 1 &&
               sel_mask_ == ((1u << layers_) - 1u);
    }
    int64_t valid_pos() const { return valid_pos_; }
    const float* hidden() const { return hidden_; }
    const int32_t* sel(int i) const { return sel_ + (size_t) i * (size_t) cap_; }
    int sel_count(int i) const { return sel_n_[(size_t) i]; }

    /// Online per-slot acceptance tracker (tokens kept per verified draft window), reset on invalidate().
    static constexpr float kInitTauEma = 3.2f;
    static constexpr float kInitRawTauEma = 2.0f;
    void observe_kept(int kept, int offered) {
        if (offered <= 0 || kept < 1) return;
        const float raw_k = (float) std::clamp(kept, 1, kDflyQsaBlock);
        float k = raw_k;
        // When every proposed draft is accepted under a clipped budget, nudge upward so a
        // recovering high-tau span escapes tight clipping immediately (no feedback starvation).
        if (kept >= offered + 1 && offered < kDflyQsaDrafts) {
            k = std::min<float>((float) kDflyQsaBlock, k + 1.0f);
        }
        const float alpha = obs_windows_ < 4 ? 0.30f : 0.25f;
        const float raw_alpha = obs_windows_ < 4 ? 0.25f : 0.15f;
        tau_ema_ = (1.0f - alpha) * tau_ema_ + alpha * k;
        raw_tau_ema_ = (1.0f - raw_alpha) * raw_tau_ema_ + raw_alpha * raw_k;
        ++obs_windows_;
    }
    float tau_ema() const { return tau_ema_; }
    float raw_tau_ema() const { return raw_tau_ema_; }
    int obs_windows() const { return obs_windows_; }

private:
    void release();
    int device_ = -1;
    int E_ = 0, cap_ = 0, layers_ = 0;
    float* hidden_ = nullptr;
    int32_t* sel_ = nullptr;
    int64_t valid_pos_ = -1;
    unsigned sel_mask_ = 0;
    std::array<int, kDflyQsaLayers> sel_n_{};
    float tau_ema_ = kInitTauEma;
    float raw_tau_ema_ = kInitRawTauEma;
    int obs_windows_ = 0;
};

/// Shared single-instance BF16 DFly2-QSA runner (zero per-slot KV, zero allocations per draft).
class DflyQsaRunner {
public:
    ~DflyQsaRunner();
    DflyQsaRunner() = default;
    DflyQsaRunner(const DflyQsaRunner&) = delete;
    DflyQsaRunner& operator=(const DflyQsaRunner&) = delete;

    bool init(const DflyQsaWeights* w, std::string& err);
    bool on() const { return w_ != nullptr && ready_; }

    /// Runs a B8 block pass (5 bidirectional GQA layers + 7-step causal AttentiveCorrectionQSA +
    /// optional D0c confidence clip + target NativeHead argmax) for one slot on `stream`.
    /// Reads target `qsa_states[5..9]` directly (read-only). When `tap` is not valid for `pos`,
    /// sets `made = 0` and returns true (safe fallback to plain verify for that step).
    bool draft(const DflyQsaSlotTap& tap, int32_t anchor, int64_t pos, int max_drafts,
               const basalt::core::SessionState& ss, int32_t rope_offset, void* stream,
               int32_t* ids_out, float* conf_out, int& made, std::string& err);

    /// Non-blocking graph launch when conditional draft graph is active (`has_pending_graph()` becomes true);
    /// otherwise runs synchronously and writes `ids_out`/`conf_out`/`made` immediately.
    bool draft_begin(const DflyQsaSlotTap& tap, int32_t anchor, int64_t pos, int max_drafts,
                     const basalt::core::SessionState& ss, int32_t rope_offset, void* stream,
                     int32_t* ids_out, float* conf_out, int& made, std::string& err);

    /// Completes a pending async `draft_begin` (single sync on `stream`), filling `ids_out`/`conf_out`/`made`.
    bool draft_end(int32_t* ids_out, float* conf_out, int max_n, int& made, void* stream, std::string& err);

    /// Batched multi-slot draft: enqueues all `count` slots back-to-back on `stream` with per-slot pinned
    /// host meta/out slots (1 single sync per batch instead of `count` syncs).
    bool draft_batch(const DflyQsaSlotTap* const* taps, const int32_t* anchors, const int64_t* pos,
                     const int* max_drafts, const basalt::core::SessionState* const* ss,
                     const int32_t* rope_offsets, int count, void* stream,
                     int32_t* const* ids_out, float* const* conf_out, int* made_out, std::string& err);

    bool has_pending_graph() const { return pending_graph_; }
    void clear_pending_graph() { pending_graph_ = false; pending_want_ = 0; pending_slot_ = 0; }

    /// Copies the pre-correction block hidden states `z [rows, E]` to host (for parity tests).
    bool copy_block_hidden(float* host, int rows, void* stream, std::string& err) const;

    /// Custom embedding/head callbacks for synthetic GPU parity tests (when NativeEmbed/NativeHead
    /// are not loaded).
    using EmbedFn = std::function<bool(int32_t token, float* dev_out, void* stream)>;
    using HeadArgmaxFn = std::function<bool(const float* dev_h, int32_t& tok_out, void* stream)>;
    void set_test_callbacks(EmbedFn embed_fn, HeadArgmaxFn head_fn);
    /// Default-off per-window decode timing hook (null or disabled = zero overhead).
    void set_timing(DflyDecodeTiming* timing) { timing_ = timing; }
    /// Opt-in split-K KV-grouped trunk sparse attention toggle (default off = frozen gqa_block_kernel control).
    void set_trunk_attn_opt(bool on) { trunk_attn_opt_ = on; }
    bool trunk_attn_opt() const { return trunk_attn_opt_; }
    /// Cumulative host dispatch counts across the session (works identically with timers off).
    const DflyQsaTrunkStats& trunk_stats() const { return trunk_stats_; }
    /// Returns and resets per-turn host dispatch counts (cumulative trunk_stats() stays intact).
    DflyQsaTrunkStats take_turn_trunk_stats() {
        const DflyQsaTrunkStats out = turn_trunk_stats_;
        turn_trunk_stats_ = DflyQsaTrunkStats{};
        return out;
    }
    struct HeadStats {
        int64_t attention = 0, grouped = 0, clipped = 0, projected = 0, screened = 0, nvfp4_lm = 0, q4_lm = 0;
    };
    const HeadStats& head_stats() const { return head_stats_; }
    void reset_trunk_stats() {
        trunk_stats_ = DflyQsaTrunkStats{};
        turn_trunk_stats_ = DflyQsaTrunkStats{};
    }
    /// Cumulative host linear-projection dispatch counts across the session (NVFP4_PLANES vs BF16).
    const DflyQsaLinearStats& linear_stats() const { return linear_stats_; }
    /// Returns and resets per-turn linear-projection dispatch counts (cumulative linear_stats() stays intact).
    DflyQsaLinearStats take_turn_linear_stats() {
        const DflyQsaLinearStats out = turn_linear_stats_;
        turn_linear_stats_ = DflyQsaLinearStats{};
        return out;
    }
    void reset_linear_stats() {
        linear_stats_ = DflyQsaLinearStats{};
        turn_linear_stats_ = DflyQsaLinearStats{};
    }

private:
    void release();
    bool init_nvfp4_scratch(std::string& err);
    bool init_batch_scratch(std::string& err);
    void* alloc_dev(size_t bytes, bool& ok);
    void* alloc_host(size_t bytes, bool& ok);

    const DflyQsaWeights* w_ = nullptr;
    int device_ = -1;
    bool ready_ = false;
    std::vector<void*> dev_bufs_;
    std::vector<void*> pinned_bufs_;

    // Pre-allocated scratch (zero dynamic allocs during draft)
    float *emb0_ = nullptr, *mask_emb_ = nullptr;
    bool mask_loaded_ = false;
    float *X_ = nullptr, *X1_ = nullptr, *xn_ = nullptr, *qraw_ = nullptr, *q_ = nullptr;
    float *kloc_ = nullptr, *vloc_ = nullptr, *attn_ = nullptr, *attn_g_ = nullptr, *o_ = nullptr;
    float *mlp_g_ = nullptr, *mlp_u_ = nullptr, *mlp_h_ = nullptr, *mlp_out_ = nullptr;
    float *z_ = nullptr, *h_norm_ = nullptr, *hc_kloc_ = nullptr, *hc_vloc_ = nullptr;
    float *cat_ = nullptr, *fused_ = nullptr, *pe_ = nullptr, *e_norm_ = nullptr;
    float *hc_g_ = nullptr, *hc_u_ = nullptr, *hc_swi_ = nullptr, *hc_down_ = nullptr;
    float *hc_q_ = nullptr, *hc_attn_ = nullptr, *hc_o_ = nullptr, *hc_h_ = nullptr;
    float *attn_scratch_ = nullptr;
    float *trunk_attn_scratch_ = nullptr;
    void *head_xq_ = nullptr;
    void *head_screen_ = nullptr;
    void* lm_q4_ = nullptr;
    DflyQsaNvfp4Mat lm_fp4_{};   ///< Draft-only copy. The verifier retains the original NativeHead.
    bool screen_pdl_ = false;
    float *head_logits_ = nullptr;
    int32_t *pos_d_ = nullptr, *pos_k_d_ = nullptr, *pick_d_ = nullptr;
    float *conf_d_ = nullptr;

    struct DraftMetaBuf {
        int32_t anchor = 0;
        int32_t base_pos = 0;
        int32_t sel_count[kDflyQsaLayers] = {};
        int32_t want = 0;
        float cum_clip = 0.0f;
    };
    DraftMetaBuf *meta_d_ = nullptr, *meta_h_ = nullptr;

    struct DraftOutBuf {
        int32_t ids[kDflyQsaDrafts];
        float conf[kDflyQsaDrafts];
        int32_t made;
    };
    DraftOutBuf *out_d_ = nullptr, *out_h_ = nullptr;

    int32_t *pos_h_ = nullptr, *pick_h_ = nullptr;
    float *conf_h_ = nullptr;

    struct DraftGraphKey {
        const float* tap_hidden = nullptr;
        const int32_t* tap_sel0 = nullptr;
        const void* kv_k[kDflyQsaLayers] = {};
        const void* kv_v[kDflyQsaLayers] = {};
        const int32_t* kv_pt[kDflyQsaLayers] = {};
        uint8_t kv_int8_mask = 0;
        float conf_clip = 0.0f;
        bool operator==(const DraftGraphKey& o) const {
            if (tap_hidden != o.tap_hidden || tap_sel0 != o.tap_sel0 ||
                kv_int8_mask != o.kv_int8_mask || conf_clip != o.conf_clip)
                return false;
            for (int i = 0; i < kDflyQsaLayers; ++i)
                if (kv_k[i] != o.kv_k[i] || kv_v[i] != o.kv_v[i] || kv_pt[i] != o.kv_pt[i]) return false;
            return true;
        }
    };
    struct DraftGraphEntry {
        DraftGraphKey key{};
        void* exec = nullptr;   // cudaGraphExec_t
    };
    static constexpr int kMaxDraftGraphs = 16;
    DraftGraphEntry draft_graphs_[kMaxDraftGraphs]{};
    int draft_graph_next_ = 0;
    bool draft_graph_opt_ = false;
    bool draft_graph_failed_ = false;
    bool pending_graph_ = false;
    int pending_want_ = 0;
    int pending_slot_ = 0;

    EmbedFn test_embed_;
    HeadArgmaxFn test_head_;
    DflyDecodeTiming* timing_ = nullptr;
    bool trunk_attn_opt_ = false;
    bool head_attn_opt_ = false;
    bool fused_rope_opt_ = true;
    bool batch_draft_opt_ = true;
    bool adaptive_opt_ = true;
    bool cum_clip_override_ = false;
    bool max_drafts_override_ = false;
    int lm_rows_ = 0;
    int max_drafts_cap_ = kDflyQsaDrafts;
    float cum_clip_ = 0.0f;
    HeadStats head_stats_{};
    DflyQsaTrunkStats trunk_stats_{};
    DflyQsaTrunkStats turn_trunk_stats_{};
    void* wg_act_a_ = nullptr;
    void* wg_act_h_ = nullptr;
    void* wg_act_o_ = nullptr;
    void* wg_act_lm_ = nullptr;
    basalt::kernels::wgemm::Workspace wg_ws_{};
    basalt::kernels::wgemm::Workspace wg_ws_aux_{};
    void* hc_aux_stream_ = nullptr;
    void* hc_fork_ev_ = nullptr;
    void* hc_join_ev_ = nullptr;
    DflyQsaLinearStats linear_stats_{};
    DflyQsaLinearStats turn_linear_stats_{};

    // Lazy batched multi-stream draft scratch (allocated on first count > 1 call, zero cost at c=1)
    static constexpr int kMaxBatch = 16;
    static constexpr int kBatchTrunkSplits = 8;
    static constexpr int kBatchHeadSplits = 16;
    static constexpr int kMaxBatchGraphs = 16;
    struct BatchGraphKey {
        int B = 0;
        int max_want = 0;
        uint8_t kv_int8_mask = 0;
        bool operator==(const BatchGraphKey& o) const {
            return B == o.B && max_want == o.max_want && kv_int8_mask == o.kv_int8_mask;
        }
    };
    struct BatchGraphEntry {
        BatchGraphKey key{};
        void* exec = nullptr;
    };
    BatchGraphEntry batch_graphs_[kMaxBatchGraphs]{};
    int batch_graph_next_ = 0;
    bool batch_graph_failed_ = false;
    bool batch_ready_ = false;
    bool batch_failed_ = false;
    DflyQsaNvfp4Mat batch_lm_fp4_{};
    float *b_X_ = nullptr, *b_qraw_ = nullptr, *b_q_ = nullptr;
    float *b_kloc_ = nullptr, *b_vloc_ = nullptr, *b_attn_ = nullptr, *b_attn_g_ = nullptr;
    float *b_z_ = nullptr, *b_h_norm_ = nullptr, *b_hc_kloc_ = nullptr, *b_hc_vloc_ = nullptr;
    float *b_emb0_ = nullptr, *b_hidden_ = nullptr, *b_cat_ = nullptr, *b_fused_ = nullptr;
    float *b_pe_ = nullptr, *b_hc_down_ = nullptr, *b_hc_q_ = nullptr, *b_hc_attn_ = nullptr;
    float *b_hc_o_ = nullptr, *b_hc_h_ = nullptr, *b_logits_ = nullptr, *b_trunk_scratch_ = nullptr;
    struct BatchMetaBuf {
        basalt::kernels::DflyQsaKvView kv_views[kDflyQsaLayers * kMaxBatch];
        const int32_t* sel_ptrs[kDflyQsaLayers * kMaxBatch];
        int32_t n_ctx[kDflyQsaLayers * kMaxBatch];
        const float* hidden_ptrs[kMaxBatch];
        int32_t anchors[kMaxBatch];
        int32_t base_pos[kMaxBatch];
    };
    void *b_wg_act_a_ = nullptr, *b_wg_act_h_ = nullptr, *b_wg_act_o_ = nullptr;
    void *b_head_xq_ = nullptr;
    basalt::kernels::wgemm::Workspace b_wg_ws_{};
    basalt::kernels::wgemm::Workspace b_wg_ws_aux_{};
    BatchMetaBuf *b_meta_d_ = nullptr, *b_meta_h_ = nullptr;
    int32_t *b_pos_q_d_ = nullptr, *b_pos_k_d_ = nullptr;
    int32_t *b_ids_d_ = nullptr, *b_ids_h_ = nullptr;
    float *b_conf_d_ = nullptr, *b_conf_h_ = nullptr;
};

}  // namespace basalt::models::qwen4exp
