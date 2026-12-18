// src/models/qwen4exp/decode/dfly2_qsa.cpp - Opt-in BF16 DFly2-QSA weights, per-slot committed tap,
// and shared runner (zero persistent drafter KV cache, direct target QSA KV + top-2048 index share).
#include "basalt/models/qwen4exp/decode/dfly2_qsa.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace basalt::models::qwen4exp {
namespace {

namespace bk = basalt::kernels;

float bf16_to_f32(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

bool make_kv_view(const basalt::core::QsaState& st, bk::DflyQsaKvView& out, std::string& err) {
    if (st.kv_mode != 0 || st.kv_rot || st.kv_hybrid || st.kv_k8v5 || st.kv_q4) {
        err = "dfly2-qsa: target QSA layer uses an unsupported KV layout (requires resident fp16 or int8)";
        return false;
    }
    if (st.page_table == nullptr) {
        err = "dfly2-qsa: target QSA layer has null page_table";
        return false;
    }
    out = bk::DflyQsaKvView{};
    out.kv_int8 = st.kv_int8;
    out.page_table = st.page_table;
    out.page_size = 4;
    if (st.kv_int8) {
        if (!st.k_q || !st.v_q || !st.k_scale || !st.v_scale) {
            err = "dfly2-qsa: target QSA INT8 pool pointers are null";
            return false;
        }
        out.k_q = st.k_q;
        out.v_q = st.v_q;
        out.k_scale = st.k_scale;
        out.v_scale = st.v_scale;
    } else {
        if (!st.k_pool || !st.v_pool) {
            err = "dfly2-qsa: target QSA FP16 pool pointers are null";
            return false;
        }
        out.k_pool = st.k_pool;
        out.v_pool = st.v_pool;
    }
    return true;
}

}  // namespace

// ---- DflyQsaWeights ----------------------------------------------------------------------------

DflyQsaWeights::~DflyQsaWeights() { release_weights(); }

void DflyQsaWeights::release_weights() {
    if (device_ >= 0) {
        const basalt::core::OnDevice on(device_);
        for (auto& [name, ptr] : slots_)
            if (ptr) cudaFree(ptr);
        if (fp4_scale_buf_) cudaFree(fp4_scale_buf_);
    }
    slots_.clear();
    fp4_scales_.clear();
    fp4_scale_buf_ = nullptr;
    bytes_ = 0;
    nvfp4_cfg_ = DflyQsaNvfp4Config{};
    pack_stats_ = DflyQsaNvfp4PackStats{};
    layer = {};
    final_norm = mtp_enorm = mtp_hnorm = mtp_gate = nullptr;
    mtp_eh_proj = nullptr;
    mtp_eh_proj_fp4 = {};
    hc_hidden_norm = hc_embed_norm = nullptr;
    hc_gate = hc_up = hc_down = hc_q_in = hc_k_in = hc_v_in = hc_o_proj = nullptr;
    hc_q_norm = hc_k_norm = nullptr;
    hc_gate_fp4 = hc_up_fp4 = hc_down_fp4 = hc_q_in_fp4 = hc_k_in_fp4 = hc_v_in_fp4 = hc_o_proj_fp4 = {};
    conf_w = conf_b = nullptr;
}

void* DflyQsaWeights::slot(const std::string& name) const {
    auto it = slots_.find(name);
    return it == slots_.end() ? nullptr : it->second;
}

const float* DflyQsaWeights::scale_slot(const std::string& name) const {
    auto it = fp4_scales_.find(name);
    return it == fp4_scales_.end() ? nullptr : it->second;
}

bool DflyQsaWeights::allocate_impl(const DflyQsaDims& d, const DflyQsaNvfp4Config& nvfp4_cfg, std::string& err) {
    release_weights();
    if (cudaGetDevice(&device_) != cudaSuccess) {
        err = "dfly2-qsa: cannot query CUDA device";
        return false;
    }
    dims_ = d;
    nvfp4_cfg_ = nvfp4_cfg;
    pack_stats_ = dfly2_qsa_plan_nvfp4_pack(d, nvfp4_cfg);
    bytes_ = 0;

    const int n_packed = pack_stats_.total_packed();
    if (n_packed > 0) {
        const size_t sb = (size_t) n_packed * sizeof(float);
        if (cudaMalloc(&fp4_scale_buf_, std::max<size_t>(sb, 16)) != cudaSuccess) {
            release_weights();
            err = "dfly2-qsa: out of GPU memory allocating NVFP4 global scales";
            return false;
        }
        bytes_ += sb;
    }

    int scale_idx = 0;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(d)) {
        const bool pack_fp4 = dfly2_qsa_should_pack_nvfp4(s, nvfp4_cfg, d);
        const uint64_t b = pack_fp4
            ? (uint64_t) bk::nvfp4p::bytes((int64_t) s.shape[0], (int64_t) s.shape[1])
            : s.dev_bytes();
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) std::max<uint64_t>(b, 16)) != cudaSuccess) {
            release_weights();
            err = "dfly2-qsa: out of GPU memory allocating " + s.name;
            return false;
        }
        slots_[s.name] = p;
        if (pack_fp4) fp4_scales_[s.name] = fp4_scale_buf_ + scale_idx++;
        bytes_ += b;
    }
    wire_pointers();
    return true;
}

void DflyQsaWeights::wire_pointers() {
    auto bf = [&](const std::string& n) -> const uint16_t* {
        return fp4_scales_.count(n) ? nullptr : static_cast<const uint16_t*>(slot(n));
    };
    auto fp4 = [&](const std::string& n) -> DflyQsaNvfp4Mat {
        const float* sc = scale_slot(n);
        return sc ? DflyQsaNvfp4Mat{slot(n), sc} : DflyQsaNvfp4Mat{};
    };
    auto f32 = [&](const std::string& n) { return static_cast<const float*>(slot(n)); };
    for (int i = 0; i < dims_.layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        DflyQsaLayerWeights& l = layer[(size_t) i];
        l.in_ln = f32(p + "input_layernorm.weight");
        l.post_attn_ln = f32(p + "post_attention_layernorm.weight");
        l.q_norm = f32(p + "self_attn.q_norm.weight");
        l.k_norm = f32(p + "self_attn.k_norm.weight");
        l.q_proj = bf(p + "self_attn.q_proj.weight");
        l.k_proj = bf(p + "self_attn.k_proj.weight");
        l.v_proj = bf(p + "self_attn.v_proj.weight");
        l.o_proj = bf(p + "self_attn.o_proj.weight");
        l.mlp_gate = bf(p + "mlp.gate_proj.weight");
        l.mlp_up = bf(p + "mlp.up_proj.weight");
        l.mlp_down = bf(p + "mlp.down_proj.weight");
        l.q_fp4 = fp4(p + "self_attn.q_proj.weight");
        l.k_fp4 = fp4(p + "self_attn.k_proj.weight");
        l.v_fp4 = fp4(p + "self_attn.v_proj.weight");
        l.o_fp4 = fp4(p + "self_attn.o_proj.weight");
        l.mlp_gate_fp4 = fp4(p + "mlp.gate_proj.weight");
        l.mlp_up_fp4 = fp4(p + "mlp.up_proj.weight");
        l.mlp_down_fp4 = fp4(p + "mlp.down_proj.weight");
    }
    final_norm = f32("norm.weight");
    mtp_enorm = f32("mtp_fusion.enorm.weight");
    mtp_hnorm = f32("mtp_fusion.hnorm.weight");
    mtp_gate = f32("mtp_fusion.gate");
    mtp_eh_proj = bf("mtp_fusion.eh_proj.weight");
    mtp_eh_proj_fp4 = fp4("mtp_fusion.eh_proj.weight");
    hc_hidden_norm = f32("hidden_correction.hidden_norm.weight");
    hc_embed_norm = f32("hidden_correction.embed_norm.weight");
    hc_gate = bf("hidden_correction.gate_proj.weight");
    hc_up = bf("hidden_correction.up_proj.weight");
    hc_down = bf("hidden_correction.down_proj.weight");
    hc_q_in = bf("hidden_correction.attention.q_in.weight");
    hc_k_in = bf("hidden_correction.attention.k_in.weight");
    hc_v_in = bf("hidden_correction.attention.v_in.weight");
    hc_q_norm = f32("hidden_correction.attention.q_norm.weight");
    hc_k_norm = f32("hidden_correction.attention.k_norm.weight");
    hc_o_proj = bf("hidden_correction.attention.o_proj.weight");
    hc_gate_fp4 = fp4("hidden_correction.gate_proj.weight");
    hc_up_fp4 = fp4("hidden_correction.up_proj.weight");
    hc_down_fp4 = fp4("hidden_correction.down_proj.weight");
    hc_q_in_fp4 = fp4("hidden_correction.attention.q_in.weight");
    hc_k_in_fp4 = fp4("hidden_correction.attention.k_in.weight");
    hc_v_in_fp4 = fp4("hidden_correction.attention.v_in.weight");
    hc_o_proj_fp4 = fp4("hidden_correction.attention.o_proj.weight");
    conf_w = f32("confidence_head.proj.weight");
    conf_b = f32("confidence_head.proj.bias");
}

bool DflyQsaWeights::allocate_for_test(const DflyQsaDims& d, std::string& err) {
    return allocate_impl(d, DflyQsaNvfp4Config{}, err);
}

bool DflyQsaWeights::pack_nvfp4_from_loaded_for_test(const DflyQsaNvfp4Config& nvfp4_cfg, std::string& err) {
    if (!loaded()) {
        err = "dfly2-qsa: cannot pack NVFP4 before weights are allocated";
        return false;
    }
    if (!nvfp4_cfg.any()) {
        nvfp4_cfg_ = DflyQsaNvfp4Config{};
        pack_stats_ = dfly2_qsa_plan_nvfp4_pack(dims_, nvfp4_cfg_);
        return true;
    }
    if (fp4_scale_buf_ != nullptr || !fp4_scales_.empty()) {
        err = "dfly2-qsa: weights are already packed for NVFP4";
        return false;
    }
    const basalt::core::OnDevice on(device_);
    DflyQsaNvfp4PackStats plan = dfly2_qsa_plan_nvfp4_pack(dims_, nvfp4_cfg);
    const int n_packed = plan.total_packed();
    if (n_packed == 0) {
        nvfp4_cfg_ = nvfp4_cfg;
        pack_stats_ = plan;
        return true;
    }
    const size_t sb = (size_t) n_packed * sizeof(float);
    float* scales_d = nullptr;
    if (cudaMalloc(&scales_d, std::max<size_t>(sb, 16)) != cudaSuccess) {
        err = "dfly2-qsa: out of GPU memory allocating NVFP4 scales";
        return false;
    }
    fp4_scale_buf_ = scales_d;
    bytes_ += sb;

    int scale_idx = 0;
    uint64_t freed_bf16 = 0;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(dims_)) {
        if (!dfly2_qsa_should_pack_nvfp4(s, nvfp4_cfg, dims_)) continue;
        void* old_bf16 = slot(s.name);
        if (!old_bf16) {
            err = "dfly2-qsa: missing BF16 slot " + s.name;
            return false;
        }
        const int64_t rows = (int64_t) s.shape[0];
        const int64_t K = (int64_t) s.shape[1];
        const size_t fp4_b = bk::nvfp4p::bytes(rows, K);
        void* planes = nullptr;
        if (cudaMalloc(&planes, std::max<size_t>(fp4_b, 16)) != cudaSuccess) {
            err = "dfly2-qsa: out of GPU memory packing NVFP4 " + s.name;
            return false;
        }
        float* sc = scales_d + scale_idx++;
        bk::nvfp4p::from_bf16(old_bf16, rows, K, planes, sc, nullptr);
        const cudaError_t e1 = cudaGetLastError();
        const cudaError_t e2 = cudaDeviceSynchronize();
        if (e1 != cudaSuccess || e2 != cudaSuccess) {
            cudaFree(planes);
            err = std::string("dfly2-qsa: nvfp4p::from_bf16 failed for ") + s.name + ": " +
                  cudaGetErrorString(e1 != cudaSuccess ? e1 : e2);
            return false;
        }
        cudaFree(old_bf16);
        slots_[s.name] = planes;
        fp4_scales_[s.name] = sc;
        const uint64_t old_b = s.dev_bytes();
        bytes_ = bytes_ - old_b + fp4_b;
        freed_bf16 += old_b;
    }
    plan.transient_bf16_peak_bytes = freed_bf16;
    plan.transient_bf16_freed_bytes = freed_bf16;
    nvfp4_cfg_ = nvfp4_cfg;
    pack_stats_ = plan;
    wire_pointers();
    return true;
}

bool DflyQsaWeights::load(const std::string& path_or_dir, const basalt::core::ModelGeometry& g,
                          int64_t n_vocab, float conf_clip, std::string& err) {
    return load(path_or_dir, g, n_vocab, conf_clip, dfly2_qsa_nvfp4_config_from_exp(), err);
}

bool DflyQsaWeights::load(const std::string& path_or_dir, const basalt::core::ModelGeometry& g,
                          int64_t n_vocab, float conf_clip, const DflyQsaNvfp4Config& nvfp4_cfg,
                          std::string& err) {
    DflyQsaDims d;
    d.vocab = (int) n_vocab;
    // Verified against staged DFly2QSAConfig.rms_norm_eps (1e-6) and qwen4exp decode/layer.cpp RMS_EPS (1e-6f);
    // basalt::core::ModelGeometry (decode/layout.hpp) carries no rms_eps member.
    d.rms_eps = 1e-6f;
    d.conf_clip = conf_clip;
    if (!dfly2_qsa_check_target(g, n_vocab, d, err)) return false;

    DflyQsaHeader hdr;
    if (!dfly2_qsa_parse_safetensors(path_or_dir, d, hdr, err)) return false;
    if (!allocate_impl(d, nvfp4_cfg, err)) return false;

    std::FILE* f = basalt::platform::open_file_utf8(hdr.file_path, "rb");
    if (!f) {
        release_weights();
        err = "dfly2-qsa: cannot reopen " + hdr.file_path;
        return false;
    }
    struct FileClose {
        std::FILE* fp = nullptr;
        ~FileClose() { if (fp) std::fclose(fp); }
    } guard{f};

    // Single reusable transient BF16 staging buffer for on-load nvfp4p::from_bf16 conversion (freed immediately after).
    struct DevTmp {
        void* p = nullptr;
        void free_now() {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        }
        ~DevTmp() { free_now(); }
    } tmp_bf16;
    if (pack_stats_.transient_bf16_peak_bytes > 0) {
        if (cudaMalloc(&tmp_bf16.p, (size_t) pack_stats_.transient_bf16_peak_bytes) != cudaSuccess) {
            release_weights();
            err = "dfly2-qsa: out of GPU memory allocating transient BF16 staging buffer for NVFP4 packing";
            return false;
        }
    }

    std::vector<uint8_t> raw;
    std::vector<float> fbuf;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(d)) {
        const DflyQsaTensor& t = hdr.tensors.at(s.name);
        raw.resize((size_t) t.bytes);
        if (basalt::platform::fseek64(f, (int64_t) t.offset, SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, (size_t) t.bytes, f) != (size_t) t.bytes) {
            release_weights();
            err = "dfly2-qsa: failed reading tensor " + s.name + " from " + hdr.file_path;
            return false;
        }
        void* dst = slot(s.name);
        if (float* scale_d = fp4_scales_.count(s.name) ? fp4_scales_.at(s.name) : nullptr) {
            if (cudaMemcpy(tmp_bf16.p, raw.data(), (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                release_weights();
                err = "dfly2-qsa: transient BF16 upload failed for " + s.name;
                return false;
            }
            bk::nvfp4p::from_bf16(tmp_bf16.p, (int64_t) s.shape[0], (int64_t) s.shape[1], dst, scale_d, nullptr);
            const cudaError_t e1 = cudaGetLastError();
            const cudaError_t e2 = cudaDeviceSynchronize();
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                release_weights();
                err = std::string("dfly2-qsa: nvfp4p::from_bf16 failed for ") + s.name + ": " +
                      cudaGetErrorString(e1 != cudaSuccess ? e1 : e2);
                return false;
            }
        } else if (s.f32) {
            const size_t n = (size_t) s.elems();
            fbuf.resize(n);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(raw.data());
            if (s.add_one) {
                for (size_t i = 0; i < n; ++i) fbuf[i] = dfly2_qsa_norm_weight(src[i]);
            } else {
                for (size_t i = 0; i < n; ++i) fbuf[i] = bf16_to_f32(src[i]);
            }
            if (cudaMemcpy(dst, fbuf.data(), n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                release_weights();
                err = "dfly2-qsa: upload failed for " + s.name;
                return false;
            }
        } else {
            if (cudaMemcpy(dst, raw.data(), (size_t) t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                release_weights();
                err = "dfly2-qsa: upload failed for " + s.name;
                return false;
            }
        }
    }
    if (tmp_bf16.p != nullptr) {
        tmp_bf16.free_now();
        pack_stats_.transient_bf16_freed_bytes = pack_stats_.transient_bf16_peak_bytes;
    }

    const std::string clip_str = d.conf_clip > 0.0f ? std::to_string(d.conf_clip) : std::string("off");
    if (nvfp4_cfg_.any()) {
        const char* mode_str = (nvfp4_cfg_.trunk && nvfp4_cfg_.head) ? "nvfp4-trunk+head"
                             : nvfp4_cfg_.trunk                      ? "nvfp4-trunk"
                                                                     : "nvfp4-head";
        basalt::log::info("basalt dfly2-qsa",
                          "drafter: dfly2-qsa (%s, B=%d, %d proposals, layers %d/%d/%d/%d/%d, "
                          "conf_clip=%s, %.2f MiB weights [packed=%d/%d, preserved=%d, saved=%.2f MiB, "
                          "transient_bf16_freed=%.2f MiB], 0 B drafter KV)",
                          mode_str, d.block_size, kDflyQsaDrafts,
                          d.qsa_layers[0], d.qsa_layers[1], d.qsa_layers[2], d.qsa_layers[3], d.qsa_layers[4],
                          clip_str.c_str(),
                          (double) bytes_ / (1024.0 * 1024.0),
                          pack_stats_.total_packed(), pack_stats_.total_tensors,
                          pack_stats_.total_preserved(),
                          (double) pack_stats_.saved_weight_bytes / (1024.0 * 1024.0),
                          (double) pack_stats_.transient_bf16_freed_bytes / (1024.0 * 1024.0));
        basalt::log::info("basalt dfly2-nvfp4", "%s", dfly2_qsa_format_nvfp4_pack_line(pack_stats_).c_str());
    } else {
        basalt::log::info("basalt dfly2-qsa",
                          "drafter: dfly2-qsa (bf16, B=%d, %d proposals, layers %d/%d/%d/%d/%d, "
                          "conf_clip=%s, %.2f MiB weights, 0 B drafter KV)",
                          d.block_size, kDflyQsaDrafts,
                          d.qsa_layers[0], d.qsa_layers[1], d.qsa_layers[2], d.qsa_layers[3], d.qsa_layers[4],
                          clip_str.c_str(),
                          (double) bytes_ / (1024.0 * 1024.0));
    }
    return true;
}

bool DflyQsaWeights::bind_target(const basalt::core::NativeHead& head,
                                 const basalt::core::NativeEmbed& embed,
                                 std::string& err) {
    if (!head.loaded()) {
        err = "dfly2-qsa: requires target NativeHead";
        return false;
    }
    head_ = &head;
    embed_ = &embed;
    return true;
}

// ---- DflyQsaSlotTap ----------------------------------------------------------------------------

DflyQsaSlotTap::~DflyQsaSlotTap() { release(); }

DflyQsaSlotTap::DflyQsaSlotTap(DflyQsaSlotTap&& o) noexcept
    : device_(o.device_), E_(o.E_), cap_(o.cap_), layers_(o.layers_),
      hidden_(o.hidden_), sel_(o.sel_), valid_pos_(o.valid_pos_),
      sel_mask_(o.sel_mask_), sel_n_(o.sel_n_),
      tau_ema_(o.tau_ema_), raw_tau_ema_(o.raw_tau_ema_), obs_windows_(o.obs_windows_) {
    o.device_ = -1;
    o.hidden_ = nullptr;
    o.sel_ = nullptr;
    o.valid_pos_ = -1;
    o.sel_mask_ = 0;
    o.tau_ema_ = kInitTauEma;
    o.raw_tau_ema_ = kInitRawTauEma;
    o.obs_windows_ = 0;
}

DflyQsaSlotTap& DflyQsaSlotTap::operator=(DflyQsaSlotTap&& o) noexcept {
    if (this != &o) {
        release();
        device_ = o.device_;
        E_ = o.E_;
        cap_ = o.cap_;
        layers_ = o.layers_;
        hidden_ = o.hidden_;
        sel_ = o.sel_;
        valid_pos_ = o.valid_pos_;
        sel_mask_ = o.sel_mask_;
        sel_n_ = o.sel_n_;
        tau_ema_ = o.tau_ema_;
        raw_tau_ema_ = o.raw_tau_ema_;
        obs_windows_ = o.obs_windows_;
        o.device_ = -1;
        o.hidden_ = nullptr;
        o.sel_ = nullptr;
        o.valid_pos_ = -1;
        o.sel_mask_ = 0;
        o.tau_ema_ = kInitTauEma;
        o.raw_tau_ema_ = kInitRawTauEma;
        o.obs_windows_ = 0;
    }
    return *this;
}

void DflyQsaSlotTap::release() {
    if (device_ >= 0) {
        const basalt::core::OnDevice on(device_);
        if (hidden_) cudaFree(hidden_);
        if (sel_) cudaFree(sel_);
    }
    hidden_ = nullptr;
    sel_ = nullptr;
    device_ = -1;
    valid_pos_ = -1;
    sel_mask_ = 0;
}

bool DflyQsaSlotTap::init(const DflyQsaDims& d, std::string& err) {
    release();
    if (cudaGetDevice(&device_) != cudaSuccess) {
        err = "dfly2-qsa tap: cannot query CUDA device";
        return false;
    }
    E_ = d.E;
    cap_ = d.topk_cap;
    layers_ = d.layers;
    if (cudaMalloc(&hidden_, (size_t) E_ * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sel_, (size_t) layers_ * (size_t) cap_ * sizeof(int32_t)) != cudaSuccess) {
        release();
        err = "dfly2-qsa tap: out of GPU memory for per-slot committed tap";
        return false;
    }
    invalidate();
    return true;
}

void DflyQsaSlotTap::invalidate() {
    valid_pos_ = -1;
    sel_mask_ = 0;
    sel_n_.fill(0);
    tau_ema_ = kInitTauEma;
    raw_tau_ema_ = kInitRawTauEma;
    obs_windows_ = 0;
}

bool DflyQsaSlotTap::capture_verify_row(const float* head_mixed_row, const int32_t* const* sel_rows,
                                        int64_t committed_pos, void* stream, std::string& err) {
    if (!hidden_ || !sel_ || !head_mixed_row || !sel_rows || committed_pos < 0) {
        invalidate();
        return true;
    }
    const basalt::core::OnDevice on(device_);
    const int width = (int) std::min<int64_t>(committed_pos + 1, cap_);
    sel_mask_ = 0;
    for (int i = 0; i < layers_; ++i) {
        if (!sel_rows[i]) {
            invalidate();
            err = "dfly2-qsa tap: missing layer selection row";
            return false;
        }
        sel_n_[(size_t) i] = width;
        sel_mask_ |= (1u << i);
    }
    if (layers_ == kDflyQsaLayers) {
        try {
            bk::dfly2_qsa_capture_row(head_mixed_row, hidden_, E_,
                                      sel_rows[0], sel_rows[1], sel_rows[2], sel_rows[3], sel_rows[4],
                                      sel_, cap_, width, stream);
        } catch (const std::exception& ex) {
            invalidate();
            err = ex.what();
            return false;
        }
    } else {
        if (cudaMemcpyAsync(hidden_, head_mixed_row, (size_t) E_ * sizeof(float),
                            cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
            invalidate();
            err = std::string("dfly2-qsa tap hidden copy: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int i = 0; i < layers_; ++i) {
            if (width > 0 &&
                cudaMemcpyAsync(sel_ + (size_t) i * (size_t) cap_, sel_rows[i],
                                (size_t) width * sizeof(int32_t),
                                cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
                invalidate();
                err = std::string("dfly2-qsa tap sel copy: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    valid_pos_ = committed_pos;
    return true;
}

bool DflyQsaSlotTap::capture_prefill_sel(int slot_idx, const int32_t* sel_row, int64_t committed_pos,
                                         void* stream, std::string& err) {
    if (!sel_ || !sel_row || slot_idx < 0 || slot_idx >= layers_ || committed_pos < 0) return true;
    const basalt::core::OnDevice on(device_);
    const int width = (int) std::min<int64_t>(committed_pos + 1, cap_);
    if (width > 0 &&
        cudaMemcpyAsync(sel_ + (size_t) slot_idx * (size_t) cap_, sel_row,
                        (size_t) width * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
        invalidate();
        err = std::string("dfly2-qsa prefill sel copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    sel_n_[(size_t) slot_idx] = width;
    sel_mask_ |= (1u << slot_idx);
    return true;
}

bool DflyQsaSlotTap::capture_prefill_hidden(const float* hidden_row, int64_t committed_pos,
                                            void* stream, std::string& err) {
    if (!hidden_ || !hidden_row || committed_pos < 0) {
        invalidate();
        return true;
    }
    if (sel_mask_ != ((1u << layers_) - 1u)) {
        invalidate();
        return true;
    }
    const basalt::core::OnDevice on(device_);
    if (cudaMemcpyAsync(hidden_, hidden_row, (size_t) E_ * sizeof(float),
                        cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
        invalidate();
        err = std::string("dfly2-qsa prefill hidden copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    valid_pos_ = committed_pos;
    return true;
}

// ---- DflyQsaRunner -----------------------------------------------------------------------------

DflyQsaRunner::~DflyQsaRunner() { release(); }

void DflyQsaRunner::release() {
    if (device_ >= 0) {
        const basalt::core::OnDevice on(device_);
        for (auto& g : draft_graphs_) {
            if (g.exec) {
                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(g.exec));
                g.exec = nullptr;
            }
            g.key = {};
        }
        for (auto& bg : batch_graphs_) {
            if (bg.exec) {
                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(bg.exec));
                bg.exec = nullptr;
            }
            bg.key = {};
        }
        if (hc_fork_ev_) { cudaEventDestroy(static_cast<cudaEvent_t>(hc_fork_ev_)); hc_fork_ev_ = nullptr; }
        if (hc_join_ev_) { cudaEventDestroy(static_cast<cudaEvent_t>(hc_join_ev_)); hc_join_ev_ = nullptr; }
        if (hc_aux_stream_) { cudaStreamDestroy(static_cast<cudaStream_t>(hc_aux_stream_)); hc_aux_stream_ = nullptr; }
        for (void* p : dev_bufs_) cudaFree(p);
        for (void* p : pinned_bufs_) cudaFreeHost(p);
    }
    dev_bufs_.clear();
    pinned_bufs_.clear();
    trunk_attn_scratch_ = nullptr;
    pos_k_d_ = nullptr;
    meta_d_ = nullptr;
    meta_h_ = nullptr;
    out_d_ = nullptr;
    out_h_ = nullptr;
    draft_graph_next_ = 0;
    draft_graph_opt_ = false;
    draft_graph_failed_ = false;
    pending_graph_ = false;
    pending_want_ = 0;
    pending_slot_ = 0;
    head_screen_ = nullptr;
    lm_q4_ = nullptr;
    lm_fp4_ = {};
    wg_act_a_ = nullptr;
    wg_act_h_ = nullptr;
    wg_act_o_ = nullptr;
    wg_act_lm_ = nullptr;
    wg_ws_ = bk::wgemm::Workspace{};
    wg_ws_aux_ = bk::wgemm::Workspace{};
    batch_graph_next_ = 0;
    batch_graph_failed_ = false;
    batch_ready_ = false;
    batch_failed_ = false;
    batch_lm_fp4_ = {};
    b_X_ = b_qraw_ = b_q_ = b_kloc_ = b_vloc_ = b_attn_ = b_attn_g_ = nullptr;
    b_z_ = b_h_norm_ = b_hc_kloc_ = b_hc_vloc_ = nullptr;
    b_emb0_ = b_hidden_ = b_cat_ = b_fused_ = b_pe_ = b_hc_down_ = nullptr;
    b_hc_q_ = b_hc_attn_ = b_hc_o_ = b_hc_h_ = b_logits_ = b_trunk_scratch_ = nullptr;
    b_wg_act_a_ = b_wg_act_h_ = b_wg_act_o_ = nullptr;
    b_head_xq_ = nullptr;
    b_wg_ws_ = bk::wgemm::Workspace{};
    b_wg_ws_aux_ = bk::wgemm::Workspace{};
    b_meta_d_ = b_meta_h_ = nullptr;
    b_pos_q_d_ = b_pos_k_d_ = nullptr;
    b_ids_d_ = b_ids_h_ = nullptr;
    b_conf_d_ = b_conf_h_ = nullptr;
    lm_rows_ = 0;
    max_drafts_cap_ = kDflyQsaDrafts;
    w_ = nullptr;
    device_ = -1;
    ready_ = false;
    mask_loaded_ = false;
}

bool DflyQsaRunner::init_batch_scratch(std::string& err) {
    if (batch_ready_) return true;
    if (batch_failed_) return false;
    namespace wg = bk::wgemm;
    const basalt::core::OnDevice on(device_);
    const DflyQsaDims& d = w_->dims();
    const auto* head = w_->head();
    const size_t E = (size_t) d.E;
    const size_t S = (size_t) d.block_size;
    const size_t F = (size_t) d.ffn;
    const size_t C = (size_t) d.hc_ffn;
    const size_t Q = (size_t) d.heads * (size_t) d.head_dim;
    const size_t KV = (size_t) d.kv_heads * (size_t) d.head_dim;
    const int lm_rows = lm_rows_ > 0 ? lm_rows_ : d.vocab;
    const size_t row_bytes = 34 * (E / 32);
    if (!head || !head->loaded() || head->type() != 8 || head->planes() ||
        E != 2048 || lm_rows <= 0 || (!head_screen_ && (lm_rows % 128) != 0) ||
        head->row_bytes() != row_bytes || head->weight_bytes() < row_bytes * (size_t) lm_rows) {
        batch_failed_ = true;
        return false;
    }

    size_t partial = 0;
    size_t tickets = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi, size_t groups) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p * groups);
        tickets = std::max(tickets, t * groups);
    };
    const size_t trunk_groups = ((size_t) kMaxBatch * S + (size_t) wg::kRows - 1) / (size_t) wg::kRows;
    need(2 * (int64_t) E, {(int64_t) E}, wg::Epilogue::Store, 1);
    need((int64_t) E, {2 * (int64_t) Q, (int64_t) KV, (int64_t) KV}, wg::Epilogue::Store, trunk_groups);
    need((int64_t) Q, {(int64_t) E}, wg::Epilogue::Add, trunk_groups);
    need((int64_t) E, {(int64_t) F, (int64_t) F}, wg::Epilogue::SwiGLU, trunk_groups);
    need((int64_t) F, {(int64_t) E}, wg::Epilogue::Add, trunk_groups);
    need((int64_t) E, {(int64_t) KV, (int64_t) KV}, wg::Epilogue::Store, trunk_groups);
    need(2 * (int64_t) E, {(int64_t) C, (int64_t) C}, wg::Epilogue::SwiGLU, 1);
    need((int64_t) C, {(int64_t) E}, wg::Epilogue::Store, 1);
    need(2 * (int64_t) E, {(int64_t) Q}, wg::Epilogue::Store, 1);
    need((int64_t) Q, {(int64_t) E}, wg::Epilogue::Store, 1);
    if (!head_screen_) need((int64_t) E, {(int64_t) lm_rows}, wg::Epilogue::Store, 1);

    bool ok = true;
    auto df = [&](size_t n) { return static_cast<float*>(alloc_dev(n * sizeof(float), ok)); };
    const size_t BS = (size_t) kMaxBatch * S;
    const size_t B = (size_t) kMaxBatch;

    b_X_ = df(BS * E);
    b_qraw_ = df(BS * 2 * Q);
    b_q_ = df(BS * Q);
    b_kloc_ = df(BS * KV);
    b_vloc_ = df(BS * KV);
    b_attn_ = df(BS * Q);
    b_attn_g_ = df(BS * Q);
    b_z_ = df(BS * E);
    b_h_norm_ = df(BS * E);
    b_hc_kloc_ = df(BS * KV);
    b_hc_vloc_ = df(BS * KV);
    b_emb0_ = df(B * E);
    b_hidden_ = df(B * E);
    b_cat_ = df(B * 2 * E);
    b_fused_ = df(B * E);
    b_pe_ = df(B * E);
    b_hc_down_ = df(B * E);
    b_hc_q_ = df(B * Q);
    b_hc_attn_ = df(B * Q);
    b_hc_o_ = df(B * E);
    b_hc_h_ = df(B * E);
    const size_t logit_bytes = head_screen_
        ? bk::q80_screen_batch_scratch_bytes(lm_rows, kMaxBatch)
        : (B * (size_t) lm_rows * sizeof(float));
    b_logits_ = static_cast<float*>(alloc_dev(logit_bytes, ok));
    if (head_screen_) {
        b_head_xq_ = alloc_dev(bk::native_q8_1_bytes((int) E, kMaxBatch), ok);
    }
    const size_t trunk_sc = BS * (size_t) d.heads * (size_t) kBatchTrunkSplits * (size_t) bk::kDflyQsaTrunkOptScratchStride;
    const size_t head_sc = B * (size_t) d.heads * (size_t) kBatchHeadSplits * (size_t) bk::kDflyQsaTrunkOptScratchStride;
    b_trunk_scratch_ = df(std::max(trunk_sc, head_sc));

    b_wg_act_a_ = alloc_dev(trunk_groups * wg::act_bytes(std::max<int64_t>(2 * (int64_t) E, (int64_t) Q)), ok);
    b_wg_act_h_ = alloc_dev(trunk_groups * wg::act_bytes(std::max<int64_t>((int64_t) F, (int64_t) C)), ok);
    b_wg_act_o_ = alloc_dev(wg::act_bytes((int64_t) Q), ok);
    b_wg_ws_.partial_floats = partial;
    b_wg_ws_.tickets_n = tickets;
    b_wg_ws_.partial = static_cast<float*>(alloc_dev(std::max<size_t>(partial, 1) * sizeof(float), ok));
    const size_t tk_bytes = std::max<size_t>(tickets, 1) * sizeof(int32_t);
    b_wg_ws_.tickets = static_cast<int32_t*>(alloc_dev(tk_bytes, ok));
    b_wg_ws_aux_.partial_floats = partial;
    b_wg_ws_aux_.tickets_n = tickets;
    b_wg_ws_aux_.partial = static_cast<float*>(alloc_dev(std::max<size_t>(partial, 1) * sizeof(float), ok));
    b_wg_ws_aux_.tickets = static_cast<int32_t*>(alloc_dev(tk_bytes, ok));

    b_meta_d_ = static_cast<BatchMetaBuf*>(alloc_dev(sizeof(BatchMetaBuf), ok));
    b_meta_h_ = static_cast<BatchMetaBuf*>(alloc_host(sizeof(BatchMetaBuf), ok));
    b_pos_q_d_ = static_cast<int32_t*>(alloc_dev(BS * (size_t) d.heads * sizeof(int32_t), ok));
    b_pos_k_d_ = static_cast<int32_t*>(alloc_dev(BS * (size_t) d.kv_heads * sizeof(int32_t), ok));
    b_ids_d_ = static_cast<int32_t*>(alloc_dev((size_t) kDflyQsaDrafts * B * sizeof(int32_t), ok));
    b_ids_h_ = static_cast<int32_t*>(alloc_host((size_t) kDflyQsaDrafts * B * sizeof(int32_t), ok));
    b_conf_d_ = static_cast<float*>(alloc_dev((size_t) kDflyQsaDrafts * B * sizeof(float), ok));
    b_conf_h_ = static_cast<float*>(alloc_host((size_t) kDflyQsaDrafts * B * sizeof(float), ok));

    if (!ok || cudaMemset(b_wg_ws_.tickets, 0, tk_bytes) != cudaSuccess ||
        cudaMemset(b_wg_ws_aux_.tickets, 0, tk_bytes) != cudaSuccess) {
        batch_failed_ = true;
        err = "dfly2-qsa: failed allocating batched draft scratch";
        return false;
    }

    if (!head_screen_) {
        if (lm_fp4_.active()) {
            batch_lm_fp4_ = lm_fp4_;
        } else {
            const size_t bytes = bk::nvfp4p::bytes(lm_rows, (int64_t) E);
            auto* planes = static_cast<uint8_t*>(alloc_dev(bytes + sizeof(float), ok));
            if (!ok) {
                batch_failed_ = true;
                err = "dfly2-qsa: failed allocating batched NVFP4 LM head";
                return false;
            }
            auto* scale = reinterpret_cast<float*>(planes + bytes);
            bk::nvfp4p::from_q8(head->weights(), lm_rows, (int64_t) E, planes, scale, nullptr);
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                batch_failed_ = true;
                err = "dfly2-qsa: failed packing batched NVFP4 LM head";
                return false;
            }
            batch_lm_fp4_ = {planes, scale};
            basalt::log::info("basalt dfly2-qsa", "lazy batched NVFP4 LM head packed (rows=%d, bytes=%zu)",
                              lm_rows, bytes + sizeof(float));
        }
    }

    batch_ready_ = true;
    basalt::log::info("basalt dfly2-qsa",
                      "batched multi-stream drafter initialized (max_B=%d, lm_rows=%d, head=%s, trunk_splits=%d, head_splits=%d)",
                      kMaxBatch, lm_rows, head_screen_ ? "q80_screen" : "nvfp4", kBatchTrunkSplits, kBatchHeadSplits);
    return true;
}

bool DflyQsaRunner::init_nvfp4_scratch(std::string& err) {
    namespace wg = bk::wgemm;
    const DflyQsaDims& d = w_->dims();
    const DflyQsaNvfp4Config cfg = w_->nvfp4_cfg();
    if (!cfg.any() || w_->nvfp4_pack_stats().total_packed() == 0) return true;

    const int64_t E = d.E;
    const int64_t F = d.ffn;
    const int64_t C = d.hc_ffn;
    const int64_t Q = (int64_t) d.heads * d.head_dim;
    const int64_t KV = (int64_t) d.kv_heads * d.head_dim;

    size_t partial = 0;
    size_t tickets = 0;
    auto need = [&](int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    const DflyQsaLayerWeights& L0 = w_->layer[0];
    if (w_->mtp_eh_proj_fp4.active()) need(2 * E, {E}, wg::Epilogue::Store);
    if (L0.q_fp4.active() && L0.k_fp4.active() && L0.v_fp4.active()) need(E, {2 * Q, KV, KV}, wg::Epilogue::Store);
    if (L0.o_fp4.active()) need(Q, {E}, wg::Epilogue::Add);
    if (L0.mlp_gate_fp4.active() && L0.mlp_up_fp4.active() && L0.mlp_down_fp4.active()) {
        need(E, {F, F}, wg::Epilogue::SwiGLU);
        need(F, {E}, wg::Epilogue::Add);
    }
    if (w_->hc_k_in_fp4.active() && w_->hc_v_in_fp4.active()) need(E, {KV, KV}, wg::Epilogue::Store);
    if (w_->hc_gate_fp4.active() && w_->hc_up_fp4.active() && w_->hc_down_fp4.active()) {
        need(2 * E, {C, C}, wg::Epilogue::SwiGLU);
        need(C, {E}, wg::Epilogue::Store);
    }
    if (w_->hc_q_in_fp4.active()) need(2 * E, {Q}, wg::Epilogue::Store);
    if (w_->hc_o_proj_fp4.active()) need(Q, {E}, wg::Epilogue::Store);

    bool ok = true;
    wg_act_a_ = alloc_dev(wg::act_bytes(std::max<int64_t>(2 * E, Q)), ok);
    wg_act_h_ = alloc_dev(wg::act_bytes(std::max<int64_t>(F, C)), ok);
    wg_act_o_ = alloc_dev(wg::act_bytes(Q), ok);
    wg_act_lm_ = alloc_dev(wg::act_bytes(E), ok);
    wg_ws_.partial_floats = partial;
    wg_ws_.tickets_n = tickets;
    wg_ws_.partial = static_cast<float*>(alloc_dev(std::max<size_t>(partial, 1) * sizeof(float), ok));
    const size_t tk_bytes = std::max<size_t>(tickets, 1) * sizeof(int32_t);
    wg_ws_.tickets = static_cast<int32_t*>(alloc_dev(tk_bytes, ok));
    wg_ws_aux_.partial_floats = partial;
    wg_ws_aux_.tickets_n = tickets;
    wg_ws_aux_.partial = static_cast<float*>(alloc_dev(std::max<size_t>(partial, 1) * sizeof(float), ok));
    wg_ws_aux_.tickets = static_cast<int32_t*>(alloc_dev(tk_bytes, ok));
    if (!hc_aux_stream_) {
        cudaStream_t aux = nullptr;
        cudaEvent_t ev_f = nullptr, ev_j = nullptr;
        int least_p = 0, greatest_p = 0;
        const bool hi_prio = cudaDeviceGetStreamPriorityRange(&least_p, &greatest_p) == cudaSuccess;
        const cudaError_t se = hi_prio
            ? cudaStreamCreateWithPriority(&aux, cudaStreamNonBlocking, greatest_p)
            : cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking);
        if (se == cudaSuccess &&
            cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev_j, cudaEventDisableTiming) == cudaSuccess) {
            hc_aux_stream_ = aux;
            hc_fork_ev_ = ev_f;
            hc_join_ev_ = ev_j;
        } else {
            if (ev_j) cudaEventDestroy(ev_j);
            if (ev_f) cudaEventDestroy(ev_f);
            if (aux) cudaStreamDestroy(aux);
        }
    }
    if (!ok || cudaMemset(wg_ws_.tickets, 0, tk_bytes) != cudaSuccess ||
        cudaMemset(wg_ws_aux_.tickets, 0, tk_bytes) != cudaSuccess) {
        err = "dfly2-qsa runner: out of memory allocating NVFP4 wgemm scratch";
        return false;
    }
    return true;
}

void* DflyQsaRunner::alloc_dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    dev_bufs_.push_back(p);
    return p;
}

void* DflyQsaRunner::alloc_host(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMallocHost(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    pinned_bufs_.push_back(p);
    return p;
}

void DflyQsaRunner::set_test_callbacks(EmbedFn embed_fn, HeadArgmaxFn head_fn) {
    test_embed_ = std::move(embed_fn);
    test_head_ = std::move(head_fn);
}

bool DflyQsaRunner::init(const DflyQsaWeights* w, std::string& err) {
    release();
    if (!w || !w->loaded()) {
        err = "dfly2-qsa runner: weights not loaded";
        return false;
    }
    if (cudaGetDevice(&device_) != cudaSuccess) {
        err = "dfly2-qsa runner: cannot query CUDA device";
        return false;
    }
    w_ = w;
    const DflyQsaDims& d = w->dims();
    const size_t S = (size_t) d.block_size;
    const size_t E = (size_t) d.E;
    const size_t F = (size_t) d.ffn;
    const size_t C = (size_t) d.hc_ffn;
    const size_t Q = (size_t) d.heads * (size_t) d.head_dim;
    const size_t KV = (size_t) d.kv_heads * (size_t) d.head_dim;

    bool ok = true;
    auto df = [&](size_t n) { return static_cast<float*>(alloc_dev(n * sizeof(float), ok)); };

    emb0_ = df(E);
    mask_emb_ = df(E);
    X_ = df(S * E);
    X1_ = df(S * E);
    xn_ = df(S * E);
    qraw_ = df(S * 2 * Q);
    q_ = df(S * Q);
    kloc_ = df(S * KV);
    vloc_ = df(S * KV);
    attn_ = df(S * Q);
    attn_g_ = df(S * Q);
    o_ = df(S * E);
    mlp_g_ = df(S * F);
    mlp_u_ = df(S * F);
    mlp_h_ = df(S * F);
    mlp_out_ = df(S * E);
    z_ = df(S * E);
    h_norm_ = df(S * E);
    hc_kloc_ = df(S * KV);
    hc_vloc_ = df(S * KV);
    cat_ = df(2 * E);
    fused_ = df(E);
    pe_ = df(E);
    e_norm_ = df(E);
    hc_g_ = df(C);
    hc_u_ = df(C);
    hc_swi_ = df(C);
    hc_down_ = df(E);
    hc_q_ = df(Q);
    hc_attn_ = df(Q);
    hc_o_ = df(E);
    hc_h_ = df(E);
    attn_scratch_ = df((size_t) bk::dfly2_qsa_attn_scratch_floats(d.heads, d.head_dim));
    trunk_attn_scratch_ = df((size_t) bk::kDflyQsaTrunkFastSplits * S * (size_t) d.heads *
                             (size_t) bk::kDflyQsaTrunkOptScratchStride);
    head_xq_ = alloc_dev(bk::native_q8_1_bytes((int) E, 1), ok);
    head_logits_ = df((size_t) d.vocab);
    pos_d_ = static_cast<int32_t*>(alloc_dev(S * (size_t) d.heads * sizeof(int32_t), ok));
    pos_k_d_ = static_cast<int32_t*>(alloc_dev(S * (size_t) d.kv_heads * sizeof(int32_t), ok));
    pick_d_ = static_cast<int32_t*>(alloc_dev(sizeof(int32_t), ok));
    meta_d_ = static_cast<DraftMetaBuf*>(alloc_dev(sizeof(DraftMetaBuf), ok));
    out_d_ = static_cast<DraftOutBuf*>(alloc_dev(sizeof(DraftOutBuf), ok));
    conf_d_ = df(1);

    pos_h_ = static_cast<int32_t*>(alloc_host(S * (size_t) d.heads * sizeof(int32_t), ok));
    pick_h_ = static_cast<int32_t*>(alloc_host(sizeof(int32_t), ok));
    meta_h_ = static_cast<DraftMetaBuf*>(alloc_host((size_t) kMaxDraftGraphs * sizeof(DraftMetaBuf), ok));
    out_h_ = static_cast<DraftOutBuf*>(alloc_host((size_t) kMaxDraftGraphs * sizeof(DraftOutBuf), ok));
    conf_h_ = static_cast<float*>(alloc_host(sizeof(float), ok));

    if (!ok) {
        release();
        err = "dfly2-qsa runner: out of memory allocating shared scratch";
        return false;
    }
    if (w_->nvfp4_cfg().any() && !init_nvfp4_scratch(err)) {
        release();
        return false;
    }
    lm_rows_ = dfly2_qsa_default_lm_rows(d.vocab);
    max_drafts_override_ = basalt::core::exp_flag_set("dfly2_max_drafts");
    const int req_max_drafts = (int) basalt::core::exp_flag("dfly2_max_drafts", (double) kDflyQsaDrafts);
    max_drafts_cap_ = std::clamp(req_max_drafts, 1, kDflyQsaDrafts);
    adaptive_opt_ = basalt::core::exp_flag("dfly2_adaptive", 1.0) > 0.0;
    cum_clip_override_ = basalt::core::exp_flag_set("dfly2_cum_clip") || d.conf_clip > 0.0f;
    cum_clip_ = (float) basalt::core::exp_flag("dfly2_cum_clip", d.conf_clip > 0.0f ? 0.0 : -0.06);
    fused_rope_opt_ = basalt::core::exp_flag("dfly2_fused_rope", 1.0) > 0.0;
    batch_draft_opt_ = basalt::core::exp_flag("dfly2_batch_draft", 1.0) > 0.0;

    const bool screen_explicit = basalt::core::exp_flag_set("dfly2_q80_screen");
    const bool screen_req = dfly2_qsa_default_q80_screen();
    const bool pdl_explicit = basalt::core::exp_flag_set("dfly2_screen_pdl");
    if (screen_req) {
        const auto* head = w->head();
        const size_t row = 34 * (E / 32);
        const bool screen_compat = head && head->loaded() && head->type() == 8 && !head->planes() &&
                                   E == 2048 && bk::q80_screen_supported((int) E) && lm_rows_ > 0 &&
                                   head->row_bytes() == row && head->weight_bytes() == row * (size_t) d.vocab &&
                                   bk::q80_screen_bytes((int) E, lm_rows_) <= dfly2_qsa_screen_bytes(d) &&
                                   bk::q80_screen_scratch_bytes(lm_rows_) <= (size_t) d.vocab * sizeof(float);
        if (!screen_compat) {
            if (screen_explicit) {
                err = "dfly2-qsa: screen requires plain 2048-wide Q8_0 rows and sufficient logits scratch";
                release();
                return false;
            }
        } else {
            const size_t bytes = bk::q80_screen_bytes((int) E, lm_rows_);
            head_screen_ = alloc_dev(bytes, ok);
            if (!ok) {
                err = "dfly2-qsa: cannot allocate draft head screen";
                release();
                return false;
            }
            bk::q80_screen_pack(head->weights(), (int) E, lm_rows_, head_screen_, nullptr);
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                err = "dfly2-qsa: draft head screen pack failed";
                release();
                return false;
            }
            screen_pdl_ = basalt::core::exp_flag("dfly2_screen_pdl", 1.0) > 0.0;
            basalt::log::info("basalt dfly2-qsa", "draft Q8_0 screen rows=%d/%d bytes=%zu pdl_requested=%d",
                              lm_rows_, d.vocab, bytes, (int) screen_pdl_);
        }
    }
    if (!head_screen_) {
        screen_pdl_ = basalt::core::exp_flag("dfly2_screen_pdl", 0.0) > 0.0;
        if (pdl_explicit && screen_pdl_) {
            err = "dfly2-qsa: dfly2_screen_pdl requires dfly2_q80_screen";
            release();
            return false;
        }
        screen_pdl_ = false;
    }
    const bool screen = (head_screen_ != nullptr);
    const bool lm_fp4 = basalt::core::exp_flag("dfly2_nvfp4_lm_head", 0.0) > 0.0;
    const bool lm_q4 = basalt::core::exp_flag("dfly2_q4_lm_head", 0.0) > 0.0;
    if (lm_q4 && lm_fp4) {
        err = "dfly2-qsa: select only one draft LM head";
        release();
        return false;
    }
    if (lm_fp4 || lm_q4) {
        const auto* head = w->head();
        const size_t row = 34 * (E / 32);
        if (screen || !w->nvfp4_cfg().head || !wg_act_a_ || !head || !head->loaded() ||
            head->type() != 8 || head->planes() || E != 2048 || lm_rows_ <= 0 || lm_rows_ % 128 ||
            head->row_bytes() != row || head->weight_bytes() != row * (size_t) d.vocab) {
            err = "dfly2-qsa: packed LM head requires NVFP4 HC, no screen, and plain 2048-wide Q8_0 in 128-row tiles";
            release();
            return false;
        }
        if (lm_q4) {
            const size_t blocks = size_t(lm_rows_) * (E / 32);
            if (blocks > 0x7fffff00u || !(lm_q4_ = alloc_dev(blocks * 18, ok)) || !ok) {
                err = "dfly2-qsa: cannot allocate draft Q4_0 LM head";
                release();
                return false;
            }
            bk::dfly2_qsa_pack_q4(head->weights(), lm_q4_, int(blocks), nullptr);
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                err = "dfly2-qsa: failed to pack draft Q4_0 LM head";
                release();
                return false;
            }
            basalt::log::info("basalt dfly2-qsa", "draft Q4_0 LM head rows=%d/%d bytes=%zu", lm_rows_, d.vocab, blocks * 18);
        } else {
            // Reuse the HC activation and scratch on the same stream. A full vocabulary normally
            // has enough output tiles to avoid split-K. Check the actual device plan before packing.
            bk::wgemm::Call call;
            call.fmt = bk::wgemm::Format::Nvfp4;
            call.K = d.E;
            call.m[0].rows = lm_rows_;
            size_t partial = 0, tickets = 0;
            bk::wgemm::workspace_need(call, partial, tickets);
            if (partial > wg_ws_.partial_floats || tickets > wg_ws_.tickets_n) {
                err = "dfly2-qsa: NVFP4 LM head exceeds shared wgemm workspace";
                release();
                return false;
            }
            const size_t bytes = bk::nvfp4p::bytes(lm_rows_, d.E);
            auto* planes = static_cast<uint8_t*>(alloc_dev(bytes + sizeof(float), ok));
            if (!ok) {
                err = "dfly2-qsa: cannot allocate draft NVFP4 LM head";
                release();
                return false;
            }
            auto* scale = reinterpret_cast<float*>(planes + bytes);
            bk::nvfp4p::from_q8(head->weights(), lm_rows_, d.E, planes, scale, nullptr);
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                err = "dfly2-qsa: failed to pack draft NVFP4 LM head";
                release();
                return false;
            }
            lm_fp4_ = {planes, scale};
            basalt::log::info("basalt dfly2-qsa", "draft NVFP4 LM head rows=%d/%d bytes=%zu",
                              lm_rows_, d.vocab, bytes + sizeof(float));
        }
    }
    ready_ = true;
    reset_trunk_stats();
    head_stats_ = {};
    head_attn_opt_ = basalt::core::exp_flag("dfly2_head_attn_opt", 1.0) > 0.0;
    reset_linear_stats();
    trunk_attn_opt_ = (basalt::core::exp_flag("dfly2_trunk_attn_opt", 1.0) > 0.0);
    draft_graph_opt_ = (basalt::core::exp_flag("dfly2_draft_graph", 1.0) > 0.0);
    if (trunk_attn_opt_) {
        basalt::log::info("basalt dfly2-qsa",
                          "trunk sparse attention: opt-in split-K KV-grouped kernel enabled (splits=%d, tile_k=16, head_group=4, scratch_reused=head_logits)",
                          bk::kDflyQsaTrunkOptSplits);
    }
    return true;
}

bool DflyQsaRunner::draft(const DflyQsaSlotTap& tap, int32_t anchor, int64_t pos, int max_drafts,
                          const basalt::core::SessionState& ss, int32_t rope_offset, void* stream,
                          int32_t* ids_out, float* conf_out, int& made, std::string& err) {
    if (!draft_begin(tap, anchor, pos, max_drafts, ss, rope_offset, stream, ids_out, conf_out, made, err))
        return false;
    if (pending_graph_) {
        return draft_end(ids_out, conf_out, max_drafts, made, stream, err);
    }
    return true;
}

bool DflyQsaRunner::draft_end(int32_t* ids_out, float* conf_out, int max_n, int& made, void* stream, std::string& err) {
    if (!pending_graph_) return true;
    pending_graph_ = false;
    const int want = pending_want_;
    const int slot = pending_slot_;
    pending_want_ = 0;
    pending_slot_ = 0;
    const basalt::core::OnDevice on(device_);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        err = std::string("dfly2-qsa: draft graph sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const DflyQsaDims& d = w_->dims();
    const int lim = std::min(want, max_n);
    const DraftOutBuf& ob = out_h_[slot];
    made = std::clamp<int>(ob.made, 0, lim);
    for (int j = 0; j < made; ++j) {
        ids_out[j] = ob.ids[j];
        conf_out[j] = ob.conf[j];
    }
    // Maintain exact dispatch stats.
    ++trunk_stats_.draft_windows;
    ++turn_trunk_stats_.draft_windows;
    ++linear_stats_.draft_windows;
    ++turn_linear_stats_.draft_windows;
    for (int i = 0; i < d.layers; ++i) {
        trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
        turn_trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
    }
    linear_stats_.trunk_nvfp4_launches += 21;
    linear_stats_.trunk_nvfp4_matrices += 36;
    turn_linear_stats_.trunk_nvfp4_launches += 21;
    turn_linear_stats_.trunk_nvfp4_matrices += 36;
    linear_stats_.head_nvfp4_launches += 1;
    linear_stats_.head_nvfp4_matrices += 2;
    turn_linear_stats_.head_nvfp4_launches += 1;
    turn_linear_stats_.head_nvfp4_matrices += 2;
    const int hc_steps = (d.conf_clip > 0.0f && made < want) ? (made + 1) : made;
    linear_stats_.head_steps += hc_steps;
    turn_linear_stats_.head_steps += hc_steps;
    linear_stats_.head_nvfp4_launches += 4ll * hc_steps;
    linear_stats_.head_nvfp4_matrices += 5ll * hc_steps;
    turn_linear_stats_.head_nvfp4_launches += 4ll * hc_steps;
    turn_linear_stats_.head_nvfp4_matrices += 5ll * hc_steps;
    head_stats_.attention += hc_steps;
    head_stats_.grouped += hc_steps;
    head_stats_.clipped += (d.conf_clip > 0.0f && made < want) ? 1 : 0;
    head_stats_.projected += made;
    if (head_screen_) head_stats_.screened += made;
    else if (lm_fp4_.active()) head_stats_.nvfp4_lm += made;
    else if (lm_q4_) head_stats_.q4_lm += made;
    return true;
}

bool DflyQsaRunner::draft_batch(const DflyQsaSlotTap* const* taps, const int32_t* anchors, const int64_t* pos,
                                const int* max_drafts, const basalt::core::SessionState* const* ss,
                                const int32_t* rope_offsets, int count, void* stream,
                                int32_t* const* ids_out, float* const* conf_out, int* made_out, std::string& err) {
    if (count <= 0) return true;
    for (int i = 0; i < count; ++i) made_out[i] = 0;

    // Collect valid active streams for true batched multi-stream drafting (trunk T=B*8 + HC/LM T=B).
    const DflyQsaDims& d = w_->dims();
    const DflyQsaNvfp4Config ncfg = w_->nvfp4_cfg();
    const bool can_batch = batch_draft_opt_ && !batch_failed_ && !test_embed_ && !test_head_ &&
                           (timing_ == nullptr || !timing_->enabled()) &&
                           w_->embed() != nullptr && w_->head() != nullptr && w_->head()->loaded() &&
                           trunk_attn_opt_ && head_attn_opt_ && ncfg.trunk && ncfg.head &&
                           d.layers == kDflyQsaLayers &&
                           w_->mtp_eh_proj_fp4.active() &&
                           w_->hc_k_in_fp4.active() && w_->hc_v_in_fp4.active() &&
                           w_->hc_gate_fp4.active() && w_->hc_up_fp4.active() && w_->hc_down_fp4.active() &&
                           w_->hc_q_in_fp4.active() && w_->hc_o_proj_fp4.active();
    std::vector<int> active;
    active.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        if (max_drafts[i] > 0 && pos[i] > 0 && taps[i] && taps[i]->valid_for(pos[i])) {
            active.push_back(i);
        }
    }
    if (active.empty()) return true;

    if (can_batch && active.size() > 1 && init_batch_scratch(err)) {
        const basalt::core::OnDevice on(device_);
        cudaStream_t st = static_cast<cudaStream_t>(stream);
        namespace wg = bk::wgemm;
        const auto wg_mat = [](const DflyQsaNvfp4Mat& m, int64_t rows, float* y, int64_t ld_y) {
            return wg::Matrix{static_cast<const uint8_t*>(m.planes), rows, m.scale, y, ld_y};
        };
        const int S = d.block_size;
        const int E = d.E;
        const int F = d.ffn;
        const int NH = d.heads;
        const int NKV = d.kv_heads;
        const int HD = d.head_dim;
        const int Q = NH * HD;
        const int KV = NKV * HD;
        const float eps = d.rms_eps;
        const float scale = 1.0f / std::sqrt((float) HD);
        const int lm_rows = lm_rows_ > 0 ? lm_rows_ : d.vocab;
        const int last_layer = d.layers - 1;

        try {
            if (!mask_loaded_) {
                w_->embed()->gather_one(d.mask_id, mask_emb_, stream);
                mask_loaded_ = true;
            }
            for (size_t off = 0; off < active.size(); off += (size_t) kMaxBatch) {
                const int B = (int) std::min<size_t>((size_t) kMaxBatch, active.size() - off);
                if (B == 1) {
                    const int idx = active[off];
                    if (!draft(*taps[idx], anchors[idx], pos[idx], max_drafts[idx], *ss[idx],
                               rope_offsets[idx], stream, ids_out[idx], conf_out[idx], made_out[idx], err))
                        return false;
                    continue;
                }
                const int dev_sms = bk::dfly2_qsa_device_sm_count();
                float batch_tau_sum = 0.0f;
                int batch_min_obs = taps[active[off]]->obs_windows();
                int64_t batch_min_pos = pos[active[off]];
                for (int b = 0; b < B; ++b) {
                    const int idx = active[off + (size_t) b];
                    batch_tau_sum += taps[idx]->raw_tau_ema();
                    batch_min_obs = std::min(batch_min_obs, taps[idx]->obs_windows());
                    batch_min_pos = std::min(batch_min_pos, pos[idx]);
                }
                const float batch_tau_mean = batch_tau_sum / (float) B;
                const int batch_cap = (adaptive_opt_ && !max_drafts_override_)
                    ? dfly2_qsa_regime_policy(B, batch_min_pos, batch_tau_mean, batch_min_obs, dev_sms).max_drafts
                    : max_drafts_cap_;
                int slot_cap[kMaxBatch] = {};
                int max_want = 0;
                int layer_int8[kDflyQsaLayers] = {};
                bool mixed_kv = false;
                for (int b = 0; b < B; ++b) {
                    const int idx = active[off + (size_t) b];
                    const int cap_b = batch_cap;
                    slot_cap[b] = cap_b;
                    const int want_b = std::min({max_drafts[idx], kDflyQsaDrafts, cap_b});
                    if (want_b > max_want) max_want = want_b;
                    b_meta_h_->anchors[b] = anchors[idx];
                    b_meta_h_->base_pos[b] = rope_offsets[idx] + (int32_t) pos[idx];
                    b_meta_h_->hidden_ptrs[b] = taps[idx]->hidden();
                    for (int li = 0; li < d.layers; ++li) {
                        const int qi = d.qsa_layers[(size_t) li] / 4;
                        if (qi < ss[idx]->qsa_ord0 || qi >= ss[idx]->qsa_ord0 + ss[idx]->qsa_alloc) {
                            err = "dfly2-qsa batch: paired target QSA layer out of session range";
                            return false;
                        }
                        bk::DflyQsaKvView kv{};
                        if (!make_kv_view(ss[idx]->qsa_states[qi], kv, err)) return false;
                        const size_t slot_off = (size_t) li * (size_t) kMaxBatch + (size_t) b;
                        b_meta_h_->kv_views[slot_off] = kv;
                        b_meta_h_->sel_ptrs[slot_off] = taps[idx]->sel(li);
                        b_meta_h_->n_ctx[slot_off] = taps[idx]->sel_count(li);
                        if (b == 0) layer_int8[li] = kv.kv_int8 ? 1 : 0;
                        else if (layer_int8[li] != (kv.kv_int8 ? 1 : 0)) mixed_kv = true;
                    }
                }
                if (max_want <= 0) {
                    for (int b = 0; b < B; ++b) made_out[active[off + (size_t) b]] = 0;
                    continue;
                }
                if (mixed_kv) {
                    for (int b = 0; b < B; ++b) {
                        const int idx = active[off + (size_t) b];
                        if (!draft(*taps[idx], anchors[idx], pos[idx], max_drafts[idx], *ss[idx],
                                   rope_offsets[idx], stream, ids_out[idx], conf_out[idx], made_out[idx], err))
                            return false;
                    }
                    continue;
                }

                uint8_t kv_int8_mask = 0;
                for (int li = 0; li < d.layers; ++li) {
                    if (layer_int8[li]) kv_int8_mask |= (uint8_t) (1u << li);
                }
                const BatchGraphKey bkey{B, max_want, kv_int8_mask};
                cudaGraphExec_t bexec = nullptr;
                if (!batch_graph_failed_) {
                    for (int gi = 0; gi < kMaxBatchGraphs; ++gi) {
                        if (batch_graphs_[gi].exec && batch_graphs_[gi].key == bkey) {
                            bexec = static_cast<cudaGraphExec_t>(batch_graphs_[gi].exec);
                            break;
                        }
                    }
                }

                const int BS = B * S;
                const int max_trunk_buf = std::min((kMaxBatch * kBatchTrunkSplits) / B, 24);
                const int trunk_splits = bk::dfly2_qsa_opt_trunk_splits(B, max_trunk_buf);
                const int head_splits = bk::dfly2_qsa_opt_head_splits(B, kBatchHeadSplits);
                const size_t n_out = (size_t) max_want * (size_t) kMaxBatch;
                auto emit_batch_body = [&]() -> bool {
                    if (cudaMemcpyAsync(b_meta_d_, b_meta_h_, sizeof(BatchMetaBuf),
                                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
                        return false;
                    }
                    // 1. Prep positions + mask broadcast + anchor fusion for all B streams.
                    bk::dfly2_qsa_prep_pos_mask_batch(b_meta_d_->base_pos, mask_emb_, b_pos_q_d_, b_pos_k_d_, b_X_,
                                                      B, S, NH, NKV, E, stream);
                    w_->embed()->gather_dev(b_meta_d_->anchors, B, b_emb0_, stream);
                    bk::dfly2_qsa_gather_ptrs_f32(b_meta_d_->hidden_ptrs, b_hidden_, B, E, stream);
                    bk::rms_norm_rows(b_emb0_, w_->mtp_enorm, b_cat_, B, E, eps, stream, 2 * E);
                    bk::rms_norm_rows(b_hidden_, w_->mtp_hnorm, b_cat_ + E, B, E, eps, stream, 2 * E);
                    {
                        bk::PdlScope pdl(true, true);
                        wg::pack(b_cat_, 2 * E, 2 * E, B, b_wg_act_a_, stream);
                        wg::Call eh;
                        eh.fmt = wg::Format::Nvfp4;
                        eh.K = 2 * E;
                        eh.n = 1;
                        eh.m[0] = wg_mat(w_->mtp_eh_proj_fp4, E, b_fused_, E);
                        wg::gemm(eh, b_wg_act_a_, B, b_wg_ws_, stream);
                    }
                    bk::dfly2_qsa_gate_add_batch(b_emb0_, b_fused_, w_->mtp_gate, B, S, E, b_X_, stream);

                    // 2. Five bidirectional trunk layers batched across T = B * S rows (weights loaded ONCE!).
                    for (int li = 0; li < d.layers; ++li) {
                        const DflyQsaLayerWeights& L = w_->layer[(size_t) li];
                        {
                            bk::PdlScope pdl(true, true);
                            wg::norm_pack(b_X_, L.in_ln, eps, E, BS, b_wg_act_a_, nullptr, stream);
                            wg::Call qkv;
                            qkv.fmt = wg::Format::Nvfp4;
                            qkv.K = E;
                            qkv.n = 3;
                            qkv.batch_independent = false;
                            qkv.m[0] = wg_mat(L.q_fp4, 2 * Q, b_qraw_, 2 * Q);
                            qkv.m[1] = wg_mat(L.k_fp4, KV, b_kloc_, KV);
                            qkv.m[2] = wg_mat(L.v_fp4, KV, b_vloc_, KV);
                            wg::gemm(qkv, b_wg_act_a_, BS, b_wg_ws_, stream);
                        }
                        bk::dfly2_qsa_qk_norm_rope(b_qraw_, b_q_, L.q_norm, b_kloc_, L.k_norm,
                                                   BS, NH, NKV, HD, d.rot_dim, eps, b_pos_q_d_, b_pos_k_d_, stream);
                        const int sp = layer_int8[li] ? -trunk_splits : trunk_splits;
                        const size_t loff = (size_t) li * (size_t) kMaxBatch;
                        bk::dfly2_qsa_gqa_attn_batch_dev(
                            b_q_, b_meta_d_->kv_views + loff, b_meta_d_->sel_ptrs + loff, b_meta_d_->n_ctx + loff,
                            b_kloc_, b_vloc_, S, S, B, S, NH, NKV, HD, scale, sp, b_trunk_scratch_, b_attn_, stream);
                        bk::native_qsa_gate_apply(b_attn_, b_qraw_, b_attn_g_, BS * NH, HD, stream);
                        {
                            bk::PdlScope pdl(true, true);
                            wg::pack(b_attn_g_, Q, Q, BS, b_wg_act_a_, stream);
                            wg::Call oc;
                            oc.fmt = wg::Format::Nvfp4;
                            oc.K = Q;
                            oc.n = 1;
                            oc.epi = wg::Epilogue::Add;
                            oc.batch_independent = false;
                            oc.m[0] = wg_mat(L.o_fp4, E, b_X_, E);
                            wg::gemm(oc, b_wg_act_a_, BS, b_wg_ws_, stream);

                            wg::norm_pack(b_X_, L.post_attn_ln, eps, E, BS, b_wg_act_a_, nullptr, stream);
                            wg::Call gu;
                            gu.fmt = wg::Format::Nvfp4;
                            gu.K = E;
                            gu.n = 2;
                            gu.epi = wg::Epilogue::SwiGLU;
                            gu.batch_independent = false;
                            gu.m[0] = wg_mat(L.mlp_gate_fp4, F, nullptr, F);
                            gu.m[1] = wg_mat(L.mlp_up_fp4, F, nullptr, F);
                            gu.act_out = b_wg_act_h_;
                            wg::gemm(gu, b_wg_act_a_, BS, b_wg_ws_, stream);

                            wg::Call dn;
                            dn.fmt = wg::Format::Nvfp4;
                            dn.K = F;
                            dn.n = 1;
                            dn.epi = wg::Epilogue::Add;
                            dn.batch_independent = false;
                            dn.m[0] = wg_mat(L.mlp_down_fp4, E, b_X_, E);
                            wg::gemm(dn, b_wg_act_h_, BS, b_wg_ws_, stream);
                        }
                    }

                    // 3. Final norm + HC local KV prep for all B * S rows.
                    bk::rms_norm_rows(b_X_, w_->final_norm, b_z_, BS, E, eps, stream);
                    {
                        bk::PdlScope pdl(true, true);
                        wg::norm_pack(b_z_, w_->hc_hidden_norm, eps, E, BS, b_wg_act_a_, b_h_norm_, stream);
                        wg::Call hkv;
                        hkv.fmt = wg::Format::Nvfp4;
                        hkv.K = E;
                        hkv.n = 2;
                        hkv.batch_independent = false;
                        hkv.m[0] = wg_mat(w_->hc_k_in_fp4, KV, b_hc_kloc_, KV);
                        hkv.m[1] = wg_mat(w_->hc_v_in_fp4, KV, b_hc_vloc_, KV);
                        wg::gemm(hkv, b_wg_act_a_, BS, b_wg_ws_, stream);
                    }
                    bk::dfly2_qsa_norm_rope_inplace(b_hc_kloc_, w_->hc_k_norm, BS * NKV, HD, d.rot_dim,
                                                    eps, b_pos_k_d_, stream);

                    // 4. Batched sequential HC + LM head across all B streams (weights loaded ONCE per slot!).
                    const int hsp = layer_int8[last_layer] ? -head_splits : head_splits;
                    const size_t hloff = (size_t) last_layer * (size_t) kMaxBatch;
                    const bool par_hc = (hc_aux_stream_ != nullptr && hc_fork_ev_ != nullptr && hc_join_ev_ != nullptr &&
                                         b_wg_act_o_ != nullptr && b_wg_ws_aux_.partial != nullptr);
                    for (int j = 0; j < max_want; ++j) {
                        const int slot_r = j + 1;
                        const int32_t* prev_toks = (j == 0) ? b_meta_d_->anchors : (b_ids_d_ + (size_t) (j - 1) * (size_t) kMaxBatch);
                        w_->embed()->gather_dev(prev_toks, B, b_pe_, stream);
                        bk::dfly2_qsa_hc_norm_concat_pack_batch(b_h_norm_, b_pe_, w_->hc_embed_norm, b_wg_act_a_,
                                                                B, S, slot_r, E, eps, stream);
                        if (par_hc) {
                            cudaStream_t aux = static_cast<cudaStream_t>(hc_aux_stream_);
                            cudaEvent_t ev_f = static_cast<cudaEvent_t>(hc_fork_ev_);
                            cudaEvent_t ev_j = static_cast<cudaEvent_t>(hc_join_ev_);
                            cudaEventRecord(ev_f, st);
                            cudaStreamWaitEvent(aux, ev_f, 0);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hgu;
                                hgu.fmt = wg::Format::Nvfp4;
                                hgu.K = 2 * E;
                                hgu.n = 2;
                                hgu.epi = wg::Epilogue::SwiGLU;
                                hgu.m[0] = wg_mat(w_->hc_gate_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.m[1] = wg_mat(w_->hc_up_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.act_out = b_wg_act_h_;
                                wg::gemm(hgu, b_wg_act_a_, B, b_wg_ws_aux_, aux);

                                wg::Call hdn;
                                hdn.fmt = wg::Format::Nvfp4;
                                hdn.K = d.hc_ffn;
                                hdn.n = 1;
                                hdn.m[0] = wg_mat(w_->hc_down_fp4, E, b_hc_down_, E);
                                wg::gemm(hdn, b_wg_act_h_, B, b_wg_ws_aux_, aux);
                            }
                            cudaEventRecord(ev_j, aux);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hq;
                                hq.fmt = wg::Format::Nvfp4;
                                hq.K = 2 * E;
                                hq.n = 1;
                                hq.m[0] = wg_mat(w_->hc_q_in_fp4, Q, b_hc_q_, Q);
                                wg::gemm(hq, b_wg_act_a_, B, b_wg_ws_, stream);
                            }
                            bk::dfly2_qsa_norm_rope_inplace(b_hc_q_, w_->hc_q_norm, B * NH, HD, d.rot_dim,
                                                            eps, b_meta_d_->base_pos, stream, NH, slot_r);
                            bk::dfly2_qsa_gqa_attn_batch_dev(
                                b_hc_q_, b_meta_d_->kv_views + hloff, b_meta_d_->sel_ptrs + hloff, b_meta_d_->n_ctx + hloff,
                                b_hc_kloc_, b_hc_vloc_, S, slot_r + 1, B, 1, NH, NKV, HD, scale, hsp,
                                b_trunk_scratch_, b_hc_attn_, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(b_hc_attn_, Q, Q, B, b_wg_act_o_, stream);
                                wg::Call ho;
                                ho.fmt = wg::Format::Nvfp4;
                                ho.K = Q;
                                ho.n = 1;
                                ho.m[0] = wg_mat(w_->hc_o_proj_fp4, E, b_hc_o_, E);
                                wg::gemm(ho, b_wg_act_o_, B, b_wg_ws_, stream);
                            }
                            cudaStreamWaitEvent(st, ev_j, 0);
                        } else {
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hgu;
                                hgu.fmt = wg::Format::Nvfp4;
                                hgu.K = 2 * E;
                                hgu.n = 2;
                                hgu.epi = wg::Epilogue::SwiGLU;
                                hgu.m[0] = wg_mat(w_->hc_gate_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.m[1] = wg_mat(w_->hc_up_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.act_out = b_wg_act_h_;
                                wg::gemm(hgu, b_wg_act_a_, B, b_wg_ws_, stream);

                                wg::Call hdn;
                                hdn.fmt = wg::Format::Nvfp4;
                                hdn.K = d.hc_ffn;
                                hdn.n = 1;
                                hdn.m[0] = wg_mat(w_->hc_down_fp4, E, b_hc_down_, E);
                                wg::gemm(hdn, b_wg_act_h_, B, b_wg_ws_, stream);

                                wg::Call hq;
                                hq.fmt = wg::Format::Nvfp4;
                                hq.K = 2 * E;
                                hq.n = 1;
                                hq.m[0] = wg_mat(w_->hc_q_in_fp4, Q, b_hc_q_, Q);
                                wg::gemm(hq, b_wg_act_a_, B, b_wg_ws_, stream);
                            }
                            bk::dfly2_qsa_norm_rope_inplace(b_hc_q_, w_->hc_q_norm, B * NH, HD, d.rot_dim,
                                                            eps, b_meta_d_->base_pos, stream, NH, slot_r);
                            bk::dfly2_qsa_gqa_attn_batch_dev(
                                b_hc_q_, b_meta_d_->kv_views + hloff, b_meta_d_->sel_ptrs + hloff, b_meta_d_->n_ctx + hloff,
                                b_hc_kloc_, b_hc_vloc_, S, slot_r + 1, B, 1, NH, NKV, HD, scale, hsp,
                                b_trunk_scratch_, b_hc_attn_, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(b_hc_attn_, Q, Q, B, b_wg_act_a_, stream);
                                wg::Call ho;
                                ho.fmt = wg::Format::Nvfp4;
                                ho.K = Q;
                                ho.n = 1;
                                ho.m[0] = wg_mat(w_->hc_o_proj_fp4, E, b_hc_o_, E);
                                wg::gemm(ho, b_wg_act_a_, B, b_wg_ws_, stream);
                            }
                        }
                        int32_t* dst_ids = b_ids_d_ + (size_t) j * (size_t) kMaxBatch;
                        if (head_screen_) {
                            bk::dfly2_qsa_add3_conf_q81_batch(b_z_, b_hc_down_, b_hc_o_, b_hc_h_, b_head_xq_,
                                                              w_->conf_w, w_->conf_b, B, S, slot_r, E,
                                                              b_conf_d_ + (size_t) j * (size_t) kMaxBatch, stream);
                            bk::PdlScope pdl(screen_pdl_, true);
                            bk::q80_screen_top1_batch(head_screen_, w_->head()->weights(), b_head_xq_,
                                                      E, lm_rows, B, b_logits_, dst_ids, stream);
                        } else {
                            bk::dfly2_qsa_add3_batch(b_z_, b_hc_down_, b_hc_o_, b_hc_h_, B, S, slot_r, E, stream);
                            bk::dfly2_qsa_conf_batch(b_hc_h_, w_->conf_w, w_->conf_b, B, E,
                                                     b_conf_d_ + (size_t) j * (size_t) kMaxBatch, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(b_hc_h_, E, E, B, b_wg_act_a_, stream);
                                wg::Call lm;
                                lm.fmt = wg::Format::Nvfp4;
                                lm.K = E;
                                lm.n = 1;
                                lm.m[0] = wg_mat(batch_lm_fp4_, lm_rows, b_logits_, lm_rows);
                                wg::gemm(lm, b_wg_act_a_, B, b_wg_ws_, stream);
                            }
                            bk::dfly2_qsa_argmax_f32_batch(b_logits_, B, lm_rows, dst_ids, stream);
                        }
                    }
                    return cudaMemcpyAsync(b_ids_h_, b_ids_d_, n_out * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, st) == cudaSuccess &&
                           cudaMemcpyAsync(b_conf_h_, b_conf_d_, n_out * sizeof(float),
                                           cudaMemcpyDeviceToHost, st) == cudaSuccess;
                };

                if (bexec != nullptr) {
                    if (cudaGraphLaunch(bexec, st) != cudaSuccess) {
                        err = std::string("dfly2-qsa batch graph launch: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                } else if (!batch_graph_failed_) {
                    cudaGraph_t bg = nullptr;
                    bool cap_ok = (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                    if (cap_ok) cap_ok = emit_batch_body();
                    if (cap_ok) cap_ok = (cudaStreamEndCapture(st, &bg) == cudaSuccess && bg != nullptr);
                    else {
                        cudaGraph_t orphan = nullptr;
                        (void) cudaStreamEndCapture(st, &orphan);
                        if (orphan) cudaGraphDestroy(orphan);
                    }
                    if (cap_ok) {
                        cudaGraphExec_t new_exec = nullptr;
                        if (cudaGraphInstantiate(&new_exec, bg, nullptr, nullptr, 0) == cudaSuccess && new_exec != nullptr) {
                            cudaGraphDestroy(bg);
                            int slot = batch_graph_next_;
                            batch_graph_next_ = (batch_graph_next_ + 1) % kMaxBatchGraphs;
                            if (batch_graphs_[slot].exec) {
                                cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(batch_graphs_[slot].exec));
                            }
                            batch_graphs_[slot].key = bkey;
                            batch_graphs_[slot].exec = new_exec;
                            if (cudaGraphLaunch(new_exec, st) != cudaSuccess) {
                                err = std::string("dfly2-qsa batch graph first launch: ") + cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                        } else {
                            if (bg) cudaGraphDestroy(bg);
                            batch_graph_failed_ = true;
                            if (!emit_batch_body()) {
                                err = "dfly2-qsa batch fallback emit failed";
                                return false;
                            }
                        }
                    } else {
                        batch_graph_failed_ = true;
                        if (!emit_batch_body()) {
                            err = "dfly2-qsa batch fallback emit failed";
                            return false;
                        }
                    }
                } else {
                    if (!emit_batch_body()) {
                        err = "dfly2-qsa batch emit failed";
                        return false;
                    }
                }

                // 5. Single sync for all B streams x max_want slots.
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    err = std::string("dfly2-qsa batch: output sync failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }

                // 6. Apply per-stream max_drafts and confidence clipping on host + update stats.
                for (int b = 0; b < B; ++b) {
                    const int idx = active[off + (size_t) b];
                    const int want_b = std::min({max_drafts[idx], kDflyQsaDrafts, slot_cap[b]});
                    const float eff_cum = (adaptive_opt_ && !cum_clip_override_)
                        ? dfly2_qsa_regime_policy(B, pos[idx], taps[idx]->tau_ema(), taps[idx]->obs_windows(), dev_sms).cum_clip
                        : cum_clip_;
                    int m = 0;
                    float cum = 1.0f;
                    float exp_prev = 1.0f;
                    for (int j = 0; j < want_b; ++j) {
                        const float c = b_conf_h_[(size_t) j * (size_t) kMaxBatch + (size_t) b];
                        cum = bk::dfly2_qsa_corr_surv_step(cum, c, j);
                        bool cum_ok = true;
                        if (eff_cum > 0.0f) {
                            cum_ok = (cum >= eff_cum);
                        } else if (eff_cum < 0.0f) {
                            const float rc = -eff_cum;
                            cum_ok = (cum >= rc * exp_prev / (1.0f + rc * (float) j));
                        }
                        if ((d.conf_clip > 0.0f && c < d.conf_clip) || !cum_ok) break;
                        exp_prev += cum;
                        ids_out[idx][m] = b_ids_h_[(size_t) j * (size_t) kMaxBatch + (size_t) b];
                        conf_out[idx][m] = c;
                        ++m;
                    }
                    made_out[idx] = m;
                    ++trunk_stats_.draft_windows;
                    ++turn_trunk_stats_.draft_windows;
                    ++linear_stats_.draft_windows;
                    ++turn_linear_stats_.draft_windows;
                    for (int li = 0; li < d.layers; ++li) {
                        trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
                        turn_trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
                    }
                    head_stats_.attention += max_want;
                    head_stats_.grouped += max_want;
                    head_stats_.clipped += (d.conf_clip > 0.0f && m < want_b) ? 1 : 0;
                    head_stats_.projected += m;
                    if (head_screen_) head_stats_.screened += m;
                    else head_stats_.nvfp4_lm += m;
                }
                linear_stats_.trunk_nvfp4_launches += 21;
                linear_stats_.trunk_nvfp4_matrices += 36;
                turn_linear_stats_.trunk_nvfp4_launches += 21;
                turn_linear_stats_.trunk_nvfp4_matrices += 36;
                linear_stats_.head_nvfp4_launches += 1 + 4ll * max_want;
                linear_stats_.head_nvfp4_matrices += 2 + 5ll * max_want;
                turn_linear_stats_.head_nvfp4_launches += 1 + 4ll * max_want;
                turn_linear_stats_.head_nvfp4_matrices += 2 + 5ll * max_want;
                linear_stats_.head_steps += max_want;
                turn_linear_stats_.head_steps += max_want;
            }
            return true;
        } catch (const std::exception& ex) {
            err = std::string("dfly2-qsa batch: ") + ex.what();
            return false;
        }
    }

    struct Pending {
        int req_idx;
        int slot;
        int want;
    };
    std::vector<Pending> pend;
    pend.reserve((size_t) count);
    uint32_t used_mask = 0;

    auto flush_pending = [&]() -> bool {
        if (pend.empty()) return true;
        const basalt::core::OnDevice on(device_);
        cudaStream_t st = static_cast<cudaStream_t>(stream);
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            err = std::string("dfly2-qsa: draft batch sync failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const DflyQsaDims& d = w_->dims();
        for (const Pending& p : pend) {
            const DraftOutBuf& ob = out_h_[p.slot];
            const int made = std::clamp<int>(ob.made, 0, p.want);
            made_out[p.req_idx] = made;
            for (int j = 0; j < made; ++j) {
                ids_out[p.req_idx][j] = ob.ids[j];
                conf_out[p.req_idx][j] = ob.conf[j];
            }
            ++trunk_stats_.draft_windows;
            ++turn_trunk_stats_.draft_windows;
            ++linear_stats_.draft_windows;
            ++turn_linear_stats_.draft_windows;
            for (int i = 0; i < d.layers; ++i) {
                trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
                turn_trunk_stats_.record(bk::DflyQsaTrunkDispatch::OptSplitK);
            }
            linear_stats_.trunk_nvfp4_launches += 21;
            linear_stats_.trunk_nvfp4_matrices += 36;
            turn_linear_stats_.trunk_nvfp4_launches += 21;
            turn_linear_stats_.trunk_nvfp4_matrices += 36;
            linear_stats_.head_nvfp4_launches += 1;
            linear_stats_.head_nvfp4_matrices += 2;
            turn_linear_stats_.head_nvfp4_launches += 1;
            turn_linear_stats_.head_nvfp4_matrices += 2;
            const int hc_steps = (d.conf_clip > 0.0f && made < p.want) ? (made + 1) : made;
            linear_stats_.head_steps += hc_steps;
            turn_linear_stats_.head_steps += hc_steps;
            linear_stats_.head_nvfp4_launches += 4ll * hc_steps;
            linear_stats_.head_nvfp4_matrices += 5ll * hc_steps;
            turn_linear_stats_.head_nvfp4_launches += 4ll * hc_steps;
            turn_linear_stats_.head_nvfp4_matrices += 5ll * hc_steps;
            head_stats_.attention += hc_steps;
            head_stats_.grouped += hc_steps;
            head_stats_.clipped += (d.conf_clip > 0.0f && made < p.want) ? 1 : 0;
            head_stats_.projected += made;
            if (head_screen_) head_stats_.screened += made;
            else if (lm_fp4_.active()) head_stats_.nvfp4_lm += made;
            else if (lm_q4_) head_stats_.q4_lm += made;
        }
        pend.clear();
        used_mask = 0;
        return true;
    };

    for (int i = 0; i < count; ++i) {
        made_out[i] = 0;
        // Flush if all kMaxDraftGraphs slots are in flight so we never alias host meta/out buffers.
        if ((int) pend.size() >= kMaxDraftGraphs && !flush_pending()) return false;
        int made_i = 0;
        if (!draft_begin(*taps[i], anchors[i], pos[i], max_drafts[i], *ss[i], rope_offsets[i], stream,
                         ids_out[i], conf_out[i], made_i, err)) {
            return false;
        }
        if (pending_graph_) {
            const int sl = pending_slot_;
            const int w = pending_want_;
            pending_graph_ = false;
            pending_want_ = 0;
            pending_slot_ = 0;
            if ((used_mask & (1u << sl)) != 0u) {
                // Defensive: slot collided with an in-flight entry (only possible if >16 distinct keys in one batch).
                if (!flush_pending()) return false;
            }
            used_mask |= (1u << sl);
            pend.push_back({i, sl, w});
        } else {
            made_out[i] = made_i;
        }
    }
    return flush_pending();
}

bool DflyQsaRunner::draft_begin(const DflyQsaSlotTap& tap, int32_t anchor, int64_t pos, int max_drafts,
                                const basalt::core::SessionState& ss, int32_t rope_offset, void* stream,
                                int32_t* ids_out, float* conf_out, int& made, std::string& err) {
    made = 0;
    pending_graph_ = false;
    pending_want_ = 0;
    pending_slot_ = 0;
    if (!ready_ || !w_) {
        err = "dfly2-qsa runner: not initialized";
        return false;
    }
    if (max_drafts <= 0 || pos <= 0 || !tap.valid_for(pos)) {
        return true;   // Safe fallback to plain verify when no committed tap exists for pos - 1
    }

    const basalt::core::OnDevice on(device_);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const DflyQsaDims& d = w_->dims();
    const int S = d.block_size;
    const int E = d.E;
    const int F = d.ffn;
    const int NH = d.heads;
    const int NKV = d.kv_heads;
    const int HD = d.head_dim;
    const int Q = NH * HD;
    const int KV = NKV * HD;
    const float eps = d.rms_eps;
    const float scale = 1.0f / std::sqrt((float) HD);
    const int want = std::min({max_drafts, kDflyQsaDrafts, max_drafts_cap_});
    const int lm_rows = lm_rows_ > 0 ? lm_rows_ : d.vocab;
    const bool dtiming = (timing_ != nullptr && timing_->enabled());
    const bool sub_ev = dtiming && timing_->record_draft_substages();
    DflyWindowRecord* wrec = dtiming ? timing_->current() : nullptr;
    const int64_t t_prep0 = dtiming ? timing_->now_ns() : 0;

    // Validate all 5 paired target QSA caches before launching any kernel (fail closed).
    bk::DflyQsaKvView kv_views[kDflyQsaLayers];
    for (int i = 0; i < d.layers; ++i) {
        const int qi = d.qsa_layers[(size_t) i] / 4;
        if (qi < ss.qsa_ord0 || qi >= ss.qsa_ord0 + ss.qsa_alloc) {
            err = "dfly2-qsa: paired target QSA layer out of session range";
            return false;
        }
        if (!make_kv_view(ss.qsa_states[qi], kv_views[i], err)) return false;
    }

    auto gather_embed = [&](int32_t tok, float* dst) -> bool {
        if (test_embed_) return test_embed_(tok, dst, stream);
        if (!w_->embed()) {
            err = "dfly2-qsa: target NativeEmbed is not bound";
            return false;
        }
        w_->embed()->gather_one(tok, dst, stream);
        return true;
    };

    namespace wg = bk::wgemm;
    const DflyQsaNvfp4Config ncfg = w_->nvfp4_cfg();
    const auto wg_mat = [](const DflyQsaNvfp4Mat& m, int64_t rows, float* y, int64_t ld_y) {
        return wg::Matrix{static_cast<const uint8_t*>(m.planes), rows, m.scale, y, ld_y};
    };
    const auto rec_trunk_fp4 = [&](int64_t launches, int64_t mats) {
        linear_stats_.trunk_nvfp4_launches += launches;
        linear_stats_.trunk_nvfp4_matrices += mats;
        turn_linear_stats_.trunk_nvfp4_launches += launches;
        turn_linear_stats_.trunk_nvfp4_matrices += mats;
    };
    const auto rec_trunk_bf16 = [&](int64_t launches, int64_t mats) {
        linear_stats_.trunk_bf16_launches += launches;
        linear_stats_.trunk_bf16_matrices += mats;
        turn_linear_stats_.trunk_bf16_launches += launches;
        turn_linear_stats_.trunk_bf16_matrices += mats;
        if (ncfg.trunk) {
            linear_stats_.fallback_bf16_matrices += mats;
            turn_linear_stats_.fallback_bf16_matrices += mats;
        }
    };
    const auto rec_head_fp4 = [&](int64_t launches, int64_t mats) {
        linear_stats_.head_nvfp4_launches += launches;
        linear_stats_.head_nvfp4_matrices += mats;
        turn_linear_stats_.head_nvfp4_launches += launches;
        turn_linear_stats_.head_nvfp4_matrices += mats;
    };
    const auto rec_head_bf16 = [&](int64_t launches, int64_t mats) {
        linear_stats_.head_bf16_launches += launches;
        linear_stats_.head_bf16_matrices += mats;
        turn_linear_stats_.head_bf16_launches += launches;
        turn_linear_stats_.head_bf16_matrices += mats;
        if (ncfg.head) {
            linear_stats_.fallback_bf16_matrices += mats;
            turn_linear_stats_.fallback_bf16_matrices += mats;
        }
    };

    try {
        // 1. Precompute mask embedding once.
        if (!mask_loaded_) {
            if (!gather_embed(d.mask_id, mask_emb_)) return false;
            mask_loaded_ = true;
        }

        // Fast path: single zero-sync Blackwell conditional CUDA graph (trunk + all 7 gated HC/LM slots + D2H).
        const bool can_graph = draft_graph_opt_ && !draft_graph_failed_ && !dtiming &&
                               !test_embed_ && !test_head_ && st != nullptr &&
                               w_->embed() != nullptr && w_->head() != nullptr && w_->head()->loaded() &&
                               trunk_attn_opt_ && head_attn_opt_ &&
                               ncfg.trunk && ncfg.head &&
                               d.layers == kDflyQsaLayers && want >= 1 && want <= kDflyQsaDrafts &&
                               w_->mtp_eh_proj_fp4.active() &&
                               w_->hc_k_in_fp4.active() && w_->hc_v_in_fp4.active() &&
                               w_->hc_gate_fp4.active() && w_->hc_up_fp4.active() && w_->hc_down_fp4.active() &&
                               w_->hc_q_in_fp4.active() && w_->hc_o_proj_fp4.active();
        if (can_graph) {
            const DflyQsaRegimeDecision reg = dfly2_qsa_regime_policy(
                1, pos, tap.tau_ema(), tap.obs_windows(), bk::dfly2_qsa_device_sm_count());
            const int eff_want = (adaptive_opt_ && !max_drafts_override_)
                ? std::min({max_drafts, kDflyQsaDrafts, reg.max_drafts})
                : want;
            const float eff_cum_clip = (adaptive_opt_ && !cum_clip_override_) ? reg.cum_clip : cum_clip_;
            DraftGraphKey key{};
            key.tap_hidden = tap.hidden();
            key.tap_sel0 = tap.sel(0);
            key.conf_clip = d.conf_clip;
            for (int i = 0; i < kDflyQsaLayers; ++i) {
                key.kv_k[i] = kv_views[i].kv_int8 ? (const void*) kv_views[i].k_q : (const void*) kv_views[i].k_pool;
                key.kv_v[i] = kv_views[i].kv_int8 ? (const void*) kv_views[i].v_q : (const void*) kv_views[i].v_pool;
                key.kv_pt[i] = kv_views[i].page_table;
                if (kv_views[i].kv_int8) key.kv_int8_mask |= (uint8_t) (1u << i);
            }
            DraftGraphEntry* hit = nullptr;
            int hit_idx = -1;
            for (int gi = 0; gi < kMaxDraftGraphs; ++gi) {
                if (draft_graphs_[gi].exec && draft_graphs_[gi].key == key) {
                    hit = &draft_graphs_[gi];
                    hit_idx = gi;
                    break;
                }
            }
            if (!hit) {
                const int new_idx = draft_graph_next_;
                DraftMetaBuf* const slot_meta_h = meta_h_ + new_idx;
                DraftOutBuf* const slot_out_h = out_h_ + new_idx;
                // Capture new want-invariant conditional draft graph (covers want in [1..kDflyQsaDrafts]).
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    draft_graph_failed_ = true;
                } else {
                    cudaGraph_t root = nullptr;
                    bool cap_ok = (cudaGraphCreate(&root, 0) == cudaSuccess);
                    cudaGraphConditionalHandle h_lm[kDflyQsaDrafts]{};
                    cudaGraphConditionalHandle h_step[kDflyQsaDrafts]{};
                    for (int j = 0; cap_ok && j < kDflyQsaDrafts; ++j) {
                        cap_ok = (cudaGraphConditionalHandleCreate(&h_lm[j], root, 0, cudaGraphCondAssignDefault) == cudaSuccess);
                        if (cap_ok && j > 0) {
                            cap_ok = (cudaGraphConditionalHandleCreate(&h_step[j], root, 0, cudaGraphCondAssignDefault) == cudaSuccess);
                        }
                    }
                    cudaGraphNode_t prev_node = nullptr;
                    auto add_captured_child = [&](auto&& fn) -> bool {
                        if (!cap_ok) return false;
                        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                        fn();
                        cudaGraph_t child = nullptr;
                        if (cudaStreamEndCapture(st, &child) != cudaSuccess || !child) return false;
                        cudaGraphNode_t node = nullptr;
                        const cudaError_t ae = cudaGraphAddChildGraphNode(
                            &node, root, prev_node ? &prev_node : nullptr, prev_node ? 1 : 0, child);
                        cudaGraphDestroy(child);
                        if (ae != cudaSuccess) return false;
                        prev_node = node;
                        return true;
                    };
                    auto add_cond_if = [&](cudaGraphConditionalHandle handle, auto&& fn) -> bool {
                        if (!cap_ok) return false;
                        cudaGraphNodeParams np{};
                        np.type = cudaGraphNodeTypeConditional;
                        np.conditional.handle = handle;
                        np.conditional.type = cudaGraphCondTypeIf;
                        np.conditional.size = 1;
                        cudaGraphNode_t cnode = nullptr;
                        if (cudaGraphAddNode(&cnode, root, &prev_node, nullptr, 1, &np) != cudaSuccess) return false;
                        cudaGraph_t body = np.conditional.phGraph_out[0];
                        if (cudaStreamBeginCaptureToGraph(st, body, nullptr, nullptr, 0,
                                                          cudaStreamCaptureModeThreadLocal) != cudaSuccess)
                            return false;
                        fn();
                        cudaGraph_t out_g = nullptr;
                        if (cudaStreamEndCapture(st, &out_g) != cudaSuccess) return false;
                        prev_node = cnode;
                        return true;
                    };
                    const int single_trunk_splits = bk::dfly2_qsa_opt_trunk_splits(1, bk::kDflyQsaTrunkFastSplits);
                    const int single_head_splits = bk::dfly2_qsa_opt_head_splits(1, bk::kDflyQsaHeadOptSplits);
                    const bool par_hc = (hc_aux_stream_ != nullptr && hc_fork_ev_ != nullptr && hc_join_ev_ != nullptr &&
                                         wg_act_o_ != nullptr && wg_ws_aux_.partial != nullptr);
                    auto emit_hc_step = [&](int j, const int32_t* prev_tok_dev) {
                        const int slot_r = j + 1;
                        w_->embed()->gather_dev(prev_tok_dev, 1, pe_, stream);
                        bk::dfly2_qsa_hc_norm_concat_pack(h_norm_ + (size_t) slot_r * E, pe_, w_->hc_embed_norm,
                                                          wg_act_a_, E, eps, stream);
                        if (par_hc) {
                            cudaStream_t aux = static_cast<cudaStream_t>(hc_aux_stream_);
                            cudaEvent_t ev_f = static_cast<cudaEvent_t>(hc_fork_ev_);
                            cudaEvent_t ev_j = static_cast<cudaEvent_t>(hc_join_ev_);
                            cudaEventRecord(ev_f, st);
                            cudaStreamWaitEvent(aux, ev_f, 0);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hgu;
                                hgu.fmt = wg::Format::Nvfp4;
                                hgu.K = 2 * E;
                                hgu.n = 2;
                                hgu.epi = wg::Epilogue::SwiGLU;
                                hgu.m[0] = wg_mat(w_->hc_gate_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.m[1] = wg_mat(w_->hc_up_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.act_out = wg_act_h_;
                                wg::gemm(hgu, wg_act_a_, 1, wg_ws_aux_, aux);

                                wg::Call hdn;
                                hdn.fmt = wg::Format::Nvfp4;
                                hdn.K = d.hc_ffn;
                                hdn.n = 1;
                                hdn.m[0] = wg_mat(w_->hc_down_fp4, E, hc_down_, E);
                                wg::gemm(hdn, wg_act_h_, 1, wg_ws_aux_, aux);
                            }
                            cudaEventRecord(ev_j, aux);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hq;
                                hq.fmt = wg::Format::Nvfp4;
                                hq.K = 2 * E;
                                hq.n = 1;
                                hq.m[0] = wg_mat(w_->hc_q_in_fp4, Q, hc_q_, Q);
                                wg::gemm(hq, wg_act_a_, 1, wg_ws_, stream);
                            }
                            if (fused_rope_opt_) {
                                bk::dfly2_qsa_norm_rope_inplace(hc_q_, w_->hc_q_norm, NH, HD, d.rot_dim,
                                                                eps, pos_d_ + slot_r * NH, stream);
                            } else {
                                bk::native_qsa_rms_norm_weighted(hc_q_, w_->hc_q_norm, hc_q_, HD, NH, eps, stream);
                                bk::native_rope_apply(hc_q_, hc_q_, NH, HD, d.rot_dim, bk::rope_scaling(),
                                                      pos_d_ + slot_r * NH, stream);
                            }
                            bk::dfly2_qsa_gqa_attn_opt_dev(
                                hc_q_, kv_views[d.layers - 1], tap.sel(d.layers - 1), &meta_d_->sel_count[d.layers - 1],
                                hc_kloc_, hc_vloc_, slot_r + 1, 1, NH, NKV, HD, scale,
                                single_head_splits, head_logits_, hc_attn_, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(hc_attn_, Q, Q, 1, wg_act_o_, stream);
                                wg::Call ho;
                                ho.fmt = wg::Format::Nvfp4;
                                ho.K = Q;
                                ho.n = 1;
                                ho.m[0] = wg_mat(w_->hc_o_proj_fp4, E, hc_o_, E);
                                wg::gemm(ho, wg_act_o_, 1, wg_ws_, stream);
                            }
                            cudaStreamWaitEvent(st, ev_j, 0);
                        } else {
                            {
                                bk::PdlScope pdl(true, true);
                                wg::Call hgu;
                                hgu.fmt = wg::Format::Nvfp4;
                                hgu.K = 2 * E;
                                hgu.n = 2;
                                hgu.epi = wg::Epilogue::SwiGLU;
                                hgu.m[0] = wg_mat(w_->hc_gate_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.m[1] = wg_mat(w_->hc_up_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                                hgu.act_out = wg_act_h_;
                                wg::gemm(hgu, wg_act_a_, 1, wg_ws_, stream);

                                wg::Call hdn;
                                hdn.fmt = wg::Format::Nvfp4;
                                hdn.K = d.hc_ffn;
                                hdn.n = 1;
                                hdn.m[0] = wg_mat(w_->hc_down_fp4, E, hc_down_, E);
                                wg::gemm(hdn, wg_act_h_, 1, wg_ws_, stream);

                                wg::Call hq;
                                hq.fmt = wg::Format::Nvfp4;
                                hq.K = 2 * E;
                                hq.n = 1;
                                hq.m[0] = wg_mat(w_->hc_q_in_fp4, Q, hc_q_, Q);
                                wg::gemm(hq, wg_act_a_, 1, wg_ws_, stream);
                            }
                            if (fused_rope_opt_) {
                                bk::dfly2_qsa_norm_rope_inplace(hc_q_, w_->hc_q_norm, NH, HD, d.rot_dim,
                                                                eps, pos_d_ + slot_r * NH, stream);
                            } else {
                                bk::native_qsa_rms_norm_weighted(hc_q_, w_->hc_q_norm, hc_q_, HD, NH, eps, stream);
                                bk::native_rope_apply(hc_q_, hc_q_, NH, HD, d.rot_dim, bk::rope_scaling(),
                                                      pos_d_ + slot_r * NH, stream);
                            }
                            bk::dfly2_qsa_gqa_attn_opt_dev(
                                hc_q_, kv_views[d.layers - 1], tap.sel(d.layers - 1), &meta_d_->sel_count[d.layers - 1],
                                hc_kloc_, hc_vloc_, slot_r + 1, 1, NH, NKV, HD, scale,
                                single_head_splits, head_logits_, hc_attn_, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(hc_attn_, Q, Q, 1, wg_act_a_, stream);
                                wg::Call ho;
                                ho.fmt = wg::Format::Nvfp4;
                                ho.K = Q;
                                ho.n = 1;
                                ho.m[0] = wg_mat(w_->hc_o_proj_fp4, E, hc_o_, E);
                                wg::gemm(ho, wg_act_a_, 1, wg_ws_, stream);
                            }
                        }
                        bk::dfly2_qsa_add3_conf_cond_pack(
                            z_ + (size_t) slot_r * E, hc_down_, hc_o_, hc_h_,
                            lm_fp4_.active() ? wg_act_lm_ : nullptr,
                            w_->conf_w, w_->conf_b, E, &out_d_->conf[j], &out_d_->made, d.conf_clip,
                            j, &meta_d_->want, static_cast<uint64_t>(h_lm[j]),
                            (j + 1 < kDflyQsaDrafts) ? static_cast<uint64_t>(h_step[j + 1]) : 0ull,
                            (j + 1 < kDflyQsaDrafts), stream, cum_clip_, &meta_d_->cum_clip,
                            head_screen_ ? head_xq_ : nullptr);
                    };
                    auto emit_lm_step = [&](int j) {
                        const basalt::core::NativeHead* head = w_->head();
                        int32_t* dst_id = &out_d_->ids[j];
                        if (lm_fp4_.active()) {
                            bk::PdlScope pdl(true, true);
                            wg::Call call;
                            call.fmt = wg::Format::Nvfp4;
                            call.K = E;
                            call.m[0] = wg_mat(lm_fp4_, lm_rows, head_logits_, lm_rows);
                            wg::gemm(call, wg_act_lm_, 1, wg_ws_, stream);
                            bk::dfly2_qsa_argmax_f32(head_logits_, lm_rows, dst_id, stream);
                        } else if (head_screen_) {
                            bk::PdlScope pdl(screen_pdl_, true);
                            bk::q80_screen_top1(head_screen_, head->weights(), head_xq_, E, lm_rows,
                                                head_logits_, dst_id, stream);
                        } else {
                            bk::native_quantize_q8_1(hc_h_, head_xq_, E, 1, stream);
                            if (lm_q4_)
                                bk::native_q4_0_mmvq(lm_q4_, head_xq_, head_logits_, E, lm_rows, 1, stream);
                            else if (head->type() == 13 && bk::q5k_head_supported(E, 1))
                                bk::q5k_head_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                            else if (head->type() == 14 && bk::q6k_head_supported(E, 1))
                                bk::q6k_head_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                            else if (head->planes())
                                bk::q80p_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                            else
                                bk::native_mmvq(head->type(), head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                            bk::dfly2_qsa_argmax_f32(head_logits_, lm_rows, dst_id, stream);
                        }
                    };

                    // Stage A: H2D meta + trunk + HC KV prep + slot-0 HC
                    cap_ok = add_captured_child([&] {
                        cudaMemcpyAsync(meta_d_, slot_meta_h, sizeof(DraftMetaBuf), cudaMemcpyHostToDevice, st);
                        bk::dfly2_qsa_prep_pos_mask(&meta_d_->base_pos, mask_emb_, pos_d_, pos_k_d_, X_, S, NH, NKV, E, stream);
                        w_->embed()->gather_dev(&meta_d_->anchor, 1, emb0_, stream);
                        bk::rms_norm_rows(emb0_, w_->mtp_enorm, cat_, 1, E, eps, stream, 2 * E);
                        bk::rms_norm_rows(tap.hidden(), w_->mtp_hnorm, cat_ + E, 1, E, eps, stream, 2 * E);
                        {
                            bk::PdlScope pdl(true, true);
                            wg::pack(cat_, 2 * E, 2 * E, 1, wg_act_a_, stream);
                            wg::Call eh;
                            eh.fmt = wg::Format::Nvfp4;
                            eh.K = 2 * E;
                            eh.n = 1;
                            eh.m[0] = wg_mat(w_->mtp_eh_proj_fp4, E, fused_, E);
                            wg::gemm(eh, wg_act_a_, 1, wg_ws_, stream);
                        }
                        bk::dfly2_qsa_gate_add(emb0_, fused_, w_->mtp_gate, E, 1.0f, X_, stream);
                        for (int i = 0; i < d.layers; ++i) {
                            const DflyQsaLayerWeights& L = w_->layer[(size_t) i];
                            {
                                bk::PdlScope pdl(true, true);
                                wg::norm_pack(X_, L.in_ln, eps, E, S, wg_act_a_, nullptr, stream);
                                wg::Call qkv;
                                qkv.fmt = wg::Format::Nvfp4;
                                qkv.K = E;
                                qkv.n = 3;
                                qkv.m[0] = wg_mat(L.q_fp4, 2 * Q, qraw_, 2 * Q);
                                qkv.m[1] = wg_mat(L.k_fp4, KV, kloc_, KV);
                                qkv.m[2] = wg_mat(L.v_fp4, KV, vloc_, KV);
                                wg::gemm(qkv, wg_act_a_, S, wg_ws_, stream);
                            }
                            if (fused_rope_opt_) {
                                bk::dfly2_qsa_qk_norm_rope(qraw_, q_, L.q_norm, kloc_, L.k_norm,
                                                           S, NH, NKV, HD, d.rot_dim, eps, pos_d_, pos_k_d_, stream);
                            } else {
                                bk::dfly2_qsa_split_q(qraw_, q_, S, NH, HD, stream);
                                bk::native_qsa_rms_norm_weighted(q_, L.q_norm, q_, HD, S * NH, eps, stream);
                                bk::native_rope_apply(q_, q_, S * NH, HD, d.rot_dim, bk::rope_scaling(), pos_d_, stream);
                                bk::native_qsa_rms_norm_weighted(kloc_, L.k_norm, kloc_, HD, S * NKV, eps, stream);
                                bk::native_rope_apply(kloc_, kloc_, S * NKV, HD, d.rot_dim, bk::rope_scaling(), pos_k_d_, stream);
                            }
                            bk::dfly2_qsa_gqa_attn_opt_dev(
                                q_, kv_views[i], tap.sel(i), &meta_d_->sel_count[i], kloc_, vloc_, S, S, NH, NKV, HD, scale,
                                single_trunk_splits, trunk_attn_scratch_, attn_, stream);
                            bk::native_qsa_gate_apply(attn_, qraw_, attn_g_, S * NH, HD, stream);
                            {
                                bk::PdlScope pdl(true, true);
                                wg::pack(attn_g_, Q, Q, S, wg_act_a_, stream);
                                wg::Call oc;
                                oc.fmt = wg::Format::Nvfp4;
                                oc.K = Q;
                                oc.n = 1;
                                oc.epi = wg::Epilogue::Add;
                                oc.m[0] = wg_mat(L.o_fp4, E, X_, E);
                                wg::gemm(oc, wg_act_a_, S, wg_ws_, stream);

                                wg::norm_pack(X_, L.post_attn_ln, eps, E, S, wg_act_a_, nullptr, stream);
                                wg::Call gu;
                                gu.fmt = wg::Format::Nvfp4;
                                gu.K = E;
                                gu.n = 2;
                                gu.epi = wg::Epilogue::SwiGLU;
                                gu.m[0] = wg_mat(L.mlp_gate_fp4, F, nullptr, F);
                                gu.m[1] = wg_mat(L.mlp_up_fp4, F, nullptr, F);
                                gu.act_out = wg_act_h_;
                                wg::gemm(gu, wg_act_a_, S, wg_ws_, stream);

                                wg::Call dn;
                                dn.fmt = wg::Format::Nvfp4;
                                dn.K = F;
                                dn.n = 1;
                                dn.epi = wg::Epilogue::Add;
                                dn.m[0] = wg_mat(L.mlp_down_fp4, E, X_, E);
                                wg::gemm(dn, wg_act_h_, S, wg_ws_, stream);
                            }
                        }
                        bk::rms_norm_rows(X_, w_->final_norm, z_, S, E, eps, stream);
                        {
                            bk::PdlScope pdl(true, true);
                            wg::norm_pack(z_, w_->hc_hidden_norm, eps, E, S, wg_act_a_, h_norm_, stream);
                            wg::Call hkv;
                            hkv.fmt = wg::Format::Nvfp4;
                            hkv.K = E;
                            hkv.n = 2;
                            hkv.m[0] = wg_mat(w_->hc_k_in_fp4, KV, hc_kloc_, KV);
                            hkv.m[1] = wg_mat(w_->hc_v_in_fp4, KV, hc_vloc_, KV);
                            wg::gemm(hkv, wg_act_a_, S, wg_ws_, stream);
                        }
                        if (fused_rope_opt_) {
                            bk::dfly2_qsa_norm_rope_inplace(hc_kloc_, w_->hc_k_norm, S * NKV, HD, d.rot_dim,
                                                            eps, pos_k_d_, stream);
                        } else {
                            bk::native_qsa_rms_norm_weighted(hc_kloc_, w_->hc_k_norm, hc_kloc_, HD, S * NKV, eps, stream);
                            bk::native_rope_apply(hc_kloc_, hc_kloc_, S * NKV, HD, d.rot_dim, bk::rope_scaling(), pos_k_d_, stream);
                        }
                        emit_hc_step(0, &meta_d_->anchor);
                    });

                    // Stage B: Conditional IF nodes for LM[0], HC[1], LM[1], ..., HC[6], LM[6]
                    cap_ok = cap_ok && add_cond_if(h_lm[0], [&] { emit_lm_step(0); });
                    for (int j = 1; cap_ok && j < kDflyQsaDrafts; ++j) {
                        cap_ok = add_cond_if(h_step[j], [&] { emit_hc_step(j, &out_d_->ids[j - 1]); });
                        cap_ok = cap_ok && add_cond_if(h_lm[j], [&] { emit_lm_step(j); });
                    }

                    // Stage C: Final compact D2H copy (60 bytes)
                    cap_ok = cap_ok && add_captured_child([&] {
                        cudaMemcpyAsync(slot_out_h, out_d_, sizeof(DraftOutBuf), cudaMemcpyDeviceToHost, st);
                    });

                    cudaGraphExec_t exec = nullptr;
                    if (cap_ok) {
                        const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, root, 0);
                        if (ie != cudaSuccess) {
                            basalt::log::warn("basalt dfly2-qsa", "conditional draft graph instantiate failed: %s (falling back to eager)",
                                              cudaGetErrorString(ie));
                            cap_ok = false;
                        }
                    } else {
                        basalt::log::warn("basalt dfly2-qsa", "conditional draft graph capture failed: %s (falling back to eager)",
                                          cudaGetErrorString(cudaGetLastError()));
                    }
                    if (root) cudaGraphDestroy(root);
                    if (cap_ok && exec) {
                        hit_idx = new_idx;
                        hit = &draft_graphs_[hit_idx];
                        draft_graph_next_ = (draft_graph_next_ + 1) % kMaxDraftGraphs;
                        if (hit->exec) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(hit->exec));
                        hit->key = key;
                        hit->exec = exec;
                        basalt::log::info("basalt dfly2-qsa",
                                          "captured want-invariant conditional draft graph (slot=%d, max_drafts=%d, clip=%.3f, trunk_splits=%d, head_splits=%d)",
                                          hit_idx, kDflyQsaDrafts, d.conf_clip, single_trunk_splits, single_head_splits);
                    } else {
                        draft_graph_failed_ = true;
                    }
                }
            }
            if (hit && hit->exec && hit_idx >= 0) {
                DraftMetaBuf* const sm = meta_h_ + hit_idx;
                sm->anchor = anchor;
                sm->base_pos = rope_offset + (int32_t) pos;
                for (int i = 0; i < kDflyQsaLayers; ++i) sm->sel_count[i] = tap.sel_count(i);
                sm->want = eff_want;
                sm->cum_clip = eff_cum_clip;
                const cudaError_t le = cudaGraphLaunch(static_cast<cudaGraphExec_t>(hit->exec), st);
                if (le != cudaSuccess) {
                    err = std::string("dfly2-qsa: draft graph launch failed: ") + cudaGetErrorString(le);
                    return false;
                }
                pending_graph_ = true;
                pending_want_ = eff_want;
                pending_slot_ = hit_idx;
                return true;
            }
        }

        if (!gather_embed(anchor, emb0_)) return false;
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftMaskCopyStart, stream);
        for (int r = 1; r < S; ++r) {
            if (cudaMemcpyAsync(X_ + (size_t) r * E, mask_emb_, (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                err = "dfly2-qsa: mask broadcast copy failed";
                return false;
            }
        }
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftMaskCopyEnd, stream);

        // 2. Slot-0 Anchor Fusion: x0 = e(anchor) + gate * eh_proj(enorm(e) :: hnorm(h_{a-1})).
        bk::rms_norm_rows(emb0_, w_->mtp_enorm, cat_, 1, E, eps, stream, 2 * E);
        bk::rms_norm_rows(tap.hidden(), w_->mtp_hnorm, cat_ + E, 1, E, eps, stream, 2 * E);
        if (w_->mtp_eh_proj_fp4.active()) {
            bk::PdlScope pdl(true, true);
            wg::pack(cat_, 2 * E, 2 * E, 1, wg_act_a_, stream);
            wg::Call eh;
            eh.fmt = wg::Format::Nvfp4;
            eh.K = 2 * E;
            eh.n = 1;
            eh.m[0] = wg_mat(w_->mtp_eh_proj_fp4, E, fused_, E);
            wg::gemm(eh, wg_act_a_, 1, wg_ws_, stream);
            rec_trunk_fp4(1, 1);
        } else {
            bk::bf16_gemv_fp32_mmvf_multi(cat_, 2 * E, w_->mtp_eh_proj, fused_, E, 2 * E, E, 1, stream);
            rec_trunk_bf16(1, 1);
        }
        bk::dfly2_qsa_gate_add(emb0_, fused_, w_->mtp_gate, E, 1.0f, X_, stream);

        // 3. Stage per-head rotary positions for slots pos .. pos + 7 (supports M-RoPE offset).
        for (int r = 0; r < S; ++r) {
            const int32_t rp = rope_offset + (int32_t) (pos + r);
            for (int h = 0; h < NH; ++h) pos_h_[r * NH + h] = rp;
        }
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftPosCopyStart, stream);
        if (cudaMemcpyAsync(pos_d_, pos_h_, (size_t) S * (size_t) NH * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "dfly2-qsa: position upload failed";
            return false;
        }
        if (sub_ev) {
            timing_->record_event(DflyEventSlot::kDraftPosCopyEnd, stream);
            timing_->record_event(DflyEventSlot::kDraftPrepEnd, stream);
        }
        const int64_t t_prep1 = dtiming ? timing_->now_ns() : 0;
        if (wrec != nullptr) wrec->host_draft_kv_prep_ms += static_cast<double>(t_prep1 - t_prep0) * 1e-6;
        // Build compact K positions in the same host/device buffer tail? No: pass per-slot stride via helper loop
        // over S slots for NKV (tiny 8*2=16 heads) or upload separate NKV positions in pos_d_? Better: pack
        // [0..S*NH) for Q and call native_rope_apply per row for K using pos_d_ + r * NH (first NKV entries of each NH block!).
        // Notice: pos_d_[r * NH .. r * NH + NKV - 1] all equal rope_offset + pos + r!

        // 4. Five bidirectional GQA trunk layers sharing upper-5 target QSA KV + top-2048 indices.
        ++trunk_stats_.draft_windows;
        ++turn_trunk_stats_.draft_windows;
        ++linear_stats_.draft_windows;
        ++turn_linear_stats_.draft_windows;
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftTrunkStart, stream);
        for (int i = 0; i < d.layers; ++i) {
            const DflyQsaLayerWeights& L = w_->layer[(size_t) i];
            if (L.q_fp4.active() && L.k_fp4.active() && L.v_fp4.active()) {
                bk::PdlScope pdl(true, true);
                wg::norm_pack(X_, L.in_ln, eps, E, S, wg_act_a_, nullptr, stream);
                wg::Call qkv;
                qkv.fmt = wg::Format::Nvfp4;
                qkv.K = E;
                qkv.n = 3;
                qkv.m[0] = wg_mat(L.q_fp4, 2 * Q, qraw_, 2 * Q);
                qkv.m[1] = wg_mat(L.k_fp4, KV, kloc_, KV);
                qkv.m[2] = wg_mat(L.v_fp4, KV, vloc_, KV);
                wg::gemm(qkv, wg_act_a_, S, wg_ws_, stream);
                rec_trunk_fp4(1, 3);
            } else {
                bk::rms_norm_rows(X_, L.in_ln, xn_, S, E, eps, stream);
                bk::bf16_gemv_fp32_mmvf_multi(xn_, E, L.q_proj, qraw_, 2 * Q, E, 2 * Q, S, stream);
                bk::bf16_gemv_fp32_mmvf_multi(xn_, E, L.k_proj, kloc_, KV, E, KV, S, stream);
                bk::bf16_gemv_fp32_mmvf_multi(xn_, E, L.v_proj, vloc_, KV, E, KV, S, stream);
                rec_trunk_bf16(3, 3);
            }

            bk::dfly2_qsa_split_q(qraw_, q_, S, NH, HD, stream);
            bk::native_qsa_rms_norm_weighted(q_, L.q_norm, q_, HD, S * NH, eps, stream);
            bk::native_rope_apply(q_, q_, S * NH, HD, d.rot_dim, bk::rope_scaling(), pos_d_, stream);

            bk::native_qsa_rms_norm_weighted(kloc_, L.k_norm, kloc_, HD, S * NKV, eps, stream);
            for (int r = 0; r < S; ++r) {
                bk::native_rope_apply(kloc_ + (size_t) r * KV, kloc_ + (size_t) r * KV, NKV, HD,
                                      d.rot_dim, bk::rope_scaling(), pos_d_ + r * NH, stream);
            }

            // Bidirectional intra-block attention (s_loc_active = S = 8) + direct target QSA KV share.
            if (sub_ev && i < kDflyTimingTrunkLayers) timing_->record_event_index(dfly_trunk_qsa_start_slot(i), stream);
            bk::DflyQsaTrunkDispatch disp = bk::DflyQsaTrunkDispatch::ControlBlock;
            if (trunk_attn_opt_) {
                disp = bk::dfly2_qsa_gqa_attn_trunk_opt(q_, kv_views[i], tap.sel(i), tap.sel_count(i),
                                                        kloc_, vloc_, S, S, NH, NKV, HD, scale,
                                                        head_logits_, (int64_t) d.vocab, attn_, stream);
            } else {
                bk::dfly2_qsa_gqa_attn(q_, kv_views[i], tap.sel(i), tap.sel_count(i),
                                       kloc_, vloc_, S, S, NH, NKV, HD, scale, nullptr, attn_, stream);
            }
            trunk_stats_.record(disp);
            turn_trunk_stats_.record(disp);
            if (sub_ev && i < kDflyTimingTrunkLayers) timing_->record_event_index(dfly_trunk_qsa_end_slot(i), stream);

            bk::native_qsa_gate_apply(attn_, qraw_, attn_g_, S * NH, HD, stream);
            if (L.o_fp4.active()) {
                bk::PdlScope pdl(true, true);
                wg::pack(attn_g_, Q, Q, S, wg_act_a_, stream);
                wg::Call oc;
                oc.fmt = wg::Format::Nvfp4;
                oc.K = Q;
                oc.n = 1;
                oc.epi = wg::Epilogue::Add;
                oc.m[0] = wg_mat(L.o_fp4, E, X_, E);
                wg::gemm(oc, wg_act_a_, S, wg_ws_, stream);
                rec_trunk_fp4(1, 1);
            } else {
                bk::bf16_gemv_fp32_mmvf_multi(attn_g_, Q, L.o_proj, o_, E, Q, E, S, stream);
                bk::add_scaled(X_, o_, nullptr, (int64_t) S * E, stream);
                rec_trunk_bf16(1, 1);
            }

            if (L.mlp_gate_fp4.active() && L.mlp_up_fp4.active() && L.mlp_down_fp4.active()) {
                bk::PdlScope pdl(true, true);
                wg::norm_pack(X_, L.post_attn_ln, eps, E, S, wg_act_a_, nullptr, stream);
                wg::Call gu;
                gu.fmt = wg::Format::Nvfp4;
                gu.K = E;
                gu.n = 2;
                gu.epi = wg::Epilogue::SwiGLU;
                gu.m[0] = wg_mat(L.mlp_gate_fp4, F, nullptr, F);
                gu.m[1] = wg_mat(L.mlp_up_fp4, F, nullptr, F);
                gu.act_out = wg_act_h_;
                wg::gemm(gu, wg_act_a_, S, wg_ws_, stream);

                wg::Call dn;
                dn.fmt = wg::Format::Nvfp4;
                dn.K = F;
                dn.n = 1;
                dn.epi = wg::Epilogue::Add;
                dn.m[0] = wg_mat(L.mlp_down_fp4, E, X_, E);
                wg::gemm(dn, wg_act_h_, S, wg_ws_, stream);
                rec_trunk_fp4(2, 3);
            } else {
                bk::rms_norm_rows(X_, L.post_attn_ln, xn_, S, E, eps, stream);
                bk::bf16_gemv_fp32_mmvf_multi(xn_, E, L.mlp_gate, mlp_g_, F, E, F, S, stream);
                bk::bf16_gemv_fp32_mmvf_multi(xn_, E, L.mlp_up, mlp_u_, F, E, F, S, stream);
                bk::swiglu_scaled(mlp_g_, mlp_u_, nullptr, nullptr, mlp_h_, S, F, F, stream);
                bk::bf16_gemv_fp32_mmvf_multi(mlp_h_, F, L.mlp_down, mlp_out_, E, F, E, S, stream);
                bk::add_scaled(X_, mlp_out_, nullptr, (int64_t) S * E, stream);
                rec_trunk_bf16(3, 3);
            }
        }

        // 5. Final trunk RMSNorm -> z_ [S, E].
        bk::rms_norm_rows(X_, w_->final_norm, z_, S, E, eps, stream);
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftTrunkEnd, stream);

        // 6. Precompute HiddenStatesCorrectionQSA h_norm & local causal (hc_kloc, hc_vloc) once.
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftHcKvPrepStart, stream);
        if (w_->hc_k_in_fp4.active() && w_->hc_v_in_fp4.active()) {
            bk::PdlScope pdl(true, true);
            wg::norm_pack(z_, w_->hc_hidden_norm, eps, E, S, wg_act_a_, h_norm_, stream);
            wg::Call hkv;
            hkv.fmt = wg::Format::Nvfp4;
            hkv.K = E;
            hkv.n = 2;
            hkv.m[0] = wg_mat(w_->hc_k_in_fp4, KV, hc_kloc_, KV);
            hkv.m[1] = wg_mat(w_->hc_v_in_fp4, KV, hc_vloc_, KV);
            wg::gemm(hkv, wg_act_a_, S, wg_ws_, stream);
            rec_head_fp4(1, 2);
        } else {
            bk::rms_norm_rows(z_, w_->hc_hidden_norm, h_norm_, S, E, eps, stream);
            bk::bf16_gemv_fp32_mmvf_multi(h_norm_, E, w_->hc_k_in, hc_kloc_, KV, E, KV, S, stream);
            bk::bf16_gemv_fp32_mmvf_multi(h_norm_, E, w_->hc_v_in, hc_vloc_, KV, E, KV, S, stream);
            rec_head_bf16(2, 2);
        }
        bk::native_qsa_rms_norm_weighted(hc_kloc_, w_->hc_k_norm, hc_kloc_, HD, S * NKV, eps, stream);
        for (int r = 0; r < S; ++r) {
            bk::native_rope_apply(hc_kloc_ + (size_t) r * KV, hc_kloc_ + (size_t) r * KV, NKV, HD,
                                  d.rot_dim, bk::rope_scaling(), pos_d_ + r * NH, stream);
        }
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftHcKvPrepEnd, stream);
        const int64_t t_trunk1 = dtiming ? timing_->now_ns() : 0;
        if (wrec != nullptr) wrec->host_draft_trunk_launch_ms += static_cast<double>(t_trunk1 - t_prep1) * 1e-6;

        // 7. Sequential 7-proposal HiddenStatesCorrectionQSA + optional D0c confidence clip + target LM head.
        const int last_layer = d.layers - 1;
        const int64_t t_heads0 = dtiming ? timing_->now_ns() : 0;
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftHeadsStart, stream);
        auto eval_conf = [&](int j, int32_t prev, float& out_c) -> bool {
            ++linear_stats_.head_steps;
            ++turn_linear_stats_.head_steps;
            const int64_t t_step0 = dtiming ? timing_->now_ns() : 0;
            if (wrec != nullptr && sub_ev && j + 1 > wrec->head_steps_run) wrec->head_steps_run = j + 1;
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_step_start_slot(j), stream);
            const int slot_r = j + 1;   // block slots 1..7
            if (!gather_embed(prev, pe_)) return false;
            bk::rms_norm_rows(pe_, w_->hc_embed_norm, e_norm_, 1, E, eps, stream);
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_copy_start_slot(j), stream);
            if (cudaMemcpyAsync(cat_, h_norm_ + (size_t) slot_r * E, (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(cat_ + E, e_norm_, (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                err = "dfly2-qsa: HC concat copy failed";
                return false;
            }
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_copy_end_slot(j), stream);
            // SwiGLU correction branch + hc_q_in (sharing packed cat_ [1, 2*E] when NVFP4 head is active)
            bool cat_packed = false;
            if (w_->hc_gate_fp4.active() && w_->hc_up_fp4.active() && w_->hc_down_fp4.active()) {
                bk::PdlScope pdl(true, true);
                wg::pack(cat_, 2 * E, 2 * E, 1, wg_act_a_, stream);
                cat_packed = true;
                wg::Call hgu;
                hgu.fmt = wg::Format::Nvfp4;
                hgu.K = 2 * E;
                hgu.n = 2;
                hgu.epi = wg::Epilogue::SwiGLU;
                hgu.m[0] = wg_mat(w_->hc_gate_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                hgu.m[1] = wg_mat(w_->hc_up_fp4, d.hc_ffn, nullptr, d.hc_ffn);
                hgu.act_out = wg_act_h_;
                wg::gemm(hgu, wg_act_a_, 1, wg_ws_, stream);

                wg::Call hdn;
                hdn.fmt = wg::Format::Nvfp4;
                hdn.K = d.hc_ffn;
                hdn.n = 1;
                hdn.m[0] = wg_mat(w_->hc_down_fp4, E, hc_down_, E);
                wg::gemm(hdn, wg_act_h_, 1, wg_ws_, stream);
                rec_head_fp4(2, 3);
            } else {
                bk::bf16_gemv_fp32_mmvf_multi(cat_, 2 * E, w_->hc_gate, hc_g_, d.hc_ffn, 2 * E, d.hc_ffn, 1, stream);
                bk::bf16_gemv_fp32_mmvf_multi(cat_, 2 * E, w_->hc_up, hc_u_, d.hc_ffn, 2 * E, d.hc_ffn, 1, stream);
                bk::swiglu_scaled(hc_g_, hc_u_, nullptr, nullptr, hc_swi_, 1, d.hc_ffn, d.hc_ffn, stream);
                bk::bf16_gemv_fp32_mmvf_multi(hc_swi_, d.hc_ffn, w_->hc_down, hc_down_, E, d.hc_ffn, E, 1, stream);
                rec_head_bf16(3, 3);
            }

            // Causal AttentiveCorrectionQSA branch over target layer 39 + local prefix [0..slot_r]
            if (w_->hc_q_in_fp4.active()) {
                bk::PdlScope pdl(true, true);
                if (!cat_packed) wg::pack(cat_, 2 * E, 2 * E, 1, wg_act_a_, stream);
                wg::Call hq;
                hq.fmt = wg::Format::Nvfp4;
                hq.K = 2 * E;
                hq.n = 1;
                hq.m[0] = wg_mat(w_->hc_q_in_fp4, Q, hc_q_, Q);
                wg::gemm(hq, wg_act_a_, 1, wg_ws_, stream);
                rec_head_fp4(1, 1);
            } else {
                bk::bf16_gemv_fp32_mmvf_multi(cat_, 2 * E, w_->hc_q_in, hc_q_, Q, 2 * E, Q, 1, stream);
                rec_head_bf16(1, 1);
            }
            bk::native_qsa_rms_norm_weighted(hc_q_, w_->hc_q_norm, hc_q_, HD, NH, eps, stream);
            bk::native_rope_apply(hc_q_, hc_q_, NH, HD, d.rot_dim, bk::rope_scaling(), pos_d_ + slot_r * NH, stream);
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_qsa_start_slot(j), stream);
            ++head_stats_.attention;
            if (head_attn_opt_) {
                const auto dispatch = bk::dfly2_qsa_gqa_attn_trunk_opt(
                    hc_q_, kv_views[last_layer], tap.sel(last_layer), tap.sel_count(last_layer),
                    hc_kloc_, hc_vloc_, slot_r + 1, 1, NH, NKV, HD, scale,
                    head_logits_, d.vocab, hc_attn_, stream, true);
                head_stats_.grouped += dispatch == bk::DflyQsaTrunkDispatch::OptSplitK;
            } else {
                bk::dfly2_qsa_gqa_attn(hc_q_, kv_views[last_layer], tap.sel(last_layer), tap.sel_count(last_layer),
                                       hc_kloc_, hc_vloc_, slot_r + 1, 1, NH, NKV, HD, scale,
                                       attn_scratch_, hc_attn_, stream);
            }
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_qsa_end_slot(j), stream);
            if (w_->hc_o_proj_fp4.active()) {
                bk::PdlScope pdl(true, true);
                wg::pack(hc_attn_, Q, Q, 1, wg_act_a_, stream);
                wg::Call ho;
                ho.fmt = wg::Format::Nvfp4;
                ho.K = Q;
                ho.n = 1;
                ho.m[0] = wg_mat(w_->hc_o_proj_fp4, E, hc_o_, E);
                wg::gemm(ho, wg_act_a_, 1, wg_ws_, stream);
                rec_head_fp4(1, 1);
            } else {
                bk::bf16_gemv_fp32_mmvf_multi(hc_attn_, Q, w_->hc_o_proj, hc_o_, E, Q, E, 1, stream);
                rec_head_bf16(1, 1);
            }

            // Residual combine: hc_h = z[slot_r] + hc_down + hc_o
            bk::dfly2_qsa_add3(z_ + (size_t) slot_r * E, hc_down_, hc_o_, hc_h_, E, stream);

            // Confidence logit (optional D0c clipping checks before scoring LM head when conf_clip > 0)
            bk::dfly2_qsa_conf_sigmoid(hc_h_, w_->conf_w, w_->conf_b, E, conf_d_, stream);
            if (cudaMemcpyAsync(conf_h_, conf_d_, sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                err = "dfly2-qsa: conf D2H failed";
                return false;
            }
            const int64_t t_cs0 = dtiming ? timing_->now_ns() : 0;
            if (wrec != nullptr) wrec->host_draft_heads_launch_ms += static_cast<double>(t_cs0 - t_step0) * 1e-6;
            if (d.conf_clip > 0.0f) {
                if (cudaStreamSynchronize(st) != cudaSuccess) {
                    err = std::string("dfly2-qsa: conf sync failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (wrec != nullptr) {
                    wrec->host_draft_heads_conf_sync_ms += static_cast<double>(timing_->now_ns() - t_cs0) * 1e-6;
                    ++wrec->host_draft_conf_sync_count;
                }
                out_c = *conf_h_;
                head_stats_.clipped += out_c < d.conf_clip;
                if (out_c < d.conf_clip && sub_ev && j < kDflyTimingMaxHeads) {
                    timing_->record_event_index(dfly_head_step_end_slot(j), stream);
                }
            } else {
                out_c = 1.0f;   // updated from *conf_h_ after head sync below
            }
            return true;
        };

        auto sample_head = [&](int j, int32_t& tok) -> bool {
            ++head_stats_.projected;
            const int64_t t_lm0 = dtiming ? timing_->now_ns() : 0;
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_lm_start_slot(j), stream);
            if (test_head_) {
                if (!test_head_(hc_h_, tok, stream)) {
                    err = "dfly2-qsa: test head callback failed";
                    return false;
                }
                if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_step_end_slot(j), stream);
                const int64_t t_hs0 = dtiming ? timing_->now_ns() : 0;
                if (wrec != nullptr) wrec->host_draft_heads_launch_ms += static_cast<double>(t_hs0 - t_lm0) * 1e-6;
                if (d.conf_clip <= 0.0f) {
                    if (cudaStreamSynchronize(st) != cudaSuccess) {
                        err = std::string("dfly2-qsa: sync failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    if (wrec != nullptr) {
                        wrec->host_draft_heads_head_sync_ms += static_cast<double>(timing_->now_ns() - t_hs0) * 1e-6;
                        ++wrec->host_draft_head_sync_count;
                    }
                    conf_out[j] = *conf_h_;
                }
                return true;
            }
            const basalt::core::NativeHead* head = w_->head();
            if (!head || !head->loaded()) {
                err = "dfly2-qsa: target NativeHead is not bound";
                return false;
            }
            if (lm_fp4_.active()) {
                bk::PdlScope pdl(true, true);
                wg::Call call;
                call.fmt = wg::Format::Nvfp4;
                call.K = E;
                call.m[0] = wg_mat(lm_fp4_, lm_rows, head_logits_, lm_rows);
                wg::pack(hc_h_, E, E, 1, wg_act_a_, stream);
                wg::gemm(call, wg_act_a_, 1, wg_ws_, stream);
                bk::dfly2_qsa_argmax_f32(head_logits_, lm_rows, pick_d_, stream);
                ++head_stats_.nvfp4_lm;
            } else {
                bk::native_quantize_q8_1(hc_h_, head_xq_, E, 1, stream);
                if (head_screen_) {
                    // Approximate shortlist, exact Q8_0 rescoring. Only the drafter reads the screen.
                    bk::PdlScope pdl(screen_pdl_, true);
                    bk::q80_screen_top1(head_screen_, head->weights(), head_xq_, E, lm_rows,
                                        head_logits_, pick_d_, stream);
                    ++head_stats_.screened;
                } else {
                    if (lm_q4_) {
                        bk::native_q4_0_mmvq(lm_q4_, head_xq_, head_logits_, E, lm_rows, 1, stream);
                        ++head_stats_.q4_lm;
                    } else if (head->type() == 13 && bk::q5k_head_supported(E, 1))
                        bk::q5k_head_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                    else if (head->type() == 14 && bk::q6k_head_supported(E, 1))
                        bk::q6k_head_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                    else if (head->planes())
                        bk::q80p_mmvq(head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);
                    else
                        bk::native_mmvq(head->type(), head->weights(), head_xq_, head_logits_, E, lm_rows, 1, stream);

                    bk::dfly2_qsa_argmax_f32(head_logits_, lm_rows, pick_d_, stream);
                }
            }
            if (cudaMemcpyAsync(pick_h_, pick_d_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                err = std::string("dfly2-qsa: head readback failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (sub_ev && j < kDflyTimingMaxHeads) timing_->record_event_index(dfly_head_step_end_slot(j), stream);
            const int64_t t_hs0 = dtiming ? timing_->now_ns() : 0;
            if (wrec != nullptr) wrec->host_draft_heads_launch_ms += static_cast<double>(t_hs0 - t_lm0) * 1e-6;
            if (cudaStreamSynchronize(st) != cudaSuccess) {
                err = std::string("dfly2-qsa: head readback failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (wrec != nullptr) {
                wrec->host_draft_heads_head_sync_ms += static_cast<double>(timing_->now_ns() - t_hs0) * 1e-6;
                ++wrec->host_draft_head_sync_count;
            }
            tok = *pick_h_;
            if (d.conf_clip <= 0.0f) conf_out[j] = *conf_h_;
            return true;
        };

        if (!dfly2_qsa_draft_loop(want, anchor, d.conf_clip, eval_conf, sample_head, ids_out, conf_out, made)) {
            if (err.empty()) err = "dfly2-qsa: sequential correction loop failed";
            return false;
        }
        if (sub_ev) timing_->record_event(DflyEventSlot::kDraftHeadsEnd, stream);
        if (wrec != nullptr) wrec->host_draft_heads_total_ms += static_cast<double>(timing_->now_ns() - t_heads0) * 1e-6;
    } catch (const std::exception& ex) {
        err = std::string("dfly2-qsa: ") + ex.what();
        return false;
    }
    return true;
}

bool DflyQsaRunner::copy_block_hidden(float* host, int rows, void* stream, std::string& err) const {
    if (!ready_ || !w_ || rows < 1 || rows > w_->dims().block_size) {
        err = "dfly2-qsa: invalid copy_block_hidden rows";
        return false;
    }
    const basalt::core::OnDevice on(device_);
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(host, z_, (size_t) rows * (size_t) w_->dims().E * sizeof(float),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        err = std::string("dfly2-qsa: copy_block_hidden failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp
