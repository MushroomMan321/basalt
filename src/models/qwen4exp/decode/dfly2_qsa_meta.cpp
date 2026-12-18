// src/models/qwen4exp/decode/dfly2_qsa_meta.cpp - Host-only DFly2-QSA metadata, safetensors schema
// validation, fail-closed compatibility checks, VRAM accounting, and B8 draft loop (no CUDA).
#include "basalt/models/qwen4exp/decode/dfly2_qsa.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace basalt::models::qwen4exp {

uint64_t DflyQsaSpec::elems() const {
    uint64_t n = 1;
    for (uint64_t dim : shape) n *= dim;
    return n;
}

float dfly2_qsa_norm_weight(uint16_t bf16_bits) {
    const uint32_t u = (uint32_t) bf16_bits << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return 1.0f + f;
}

std::vector<DflyQsaSpec> dfly2_qsa_specs(const DflyQsaDims& d) {
    const uint64_t E = (uint64_t) d.E;
    const uint64_t F = (uint64_t) d.ffn;
    const uint64_t C = (uint64_t) d.hc_ffn;
    const uint64_t Q = (uint64_t) d.heads * (uint64_t) d.head_dim;       // 4096
    const uint64_t KV = (uint64_t) d.kv_heads * (uint64_t) d.head_dim;   // 512
    const uint64_t HD = (uint64_t) d.head_dim;                           // 256

    std::vector<DflyQsaSpec> v;
    v.reserve(kDflyQsaTensors);
    auto bf = [&](std::string n, std::vector<uint64_t> sh) {
        v.push_back({std::move(n), std::move(sh), false, false});
    };
    auto norm = [&](std::string n, std::vector<uint64_t> sh) {
        v.push_back({std::move(n), std::move(sh), true, true});
    };
    auto vec = [&](std::string n, std::vector<uint64_t> sh) {
        v.push_back({std::move(n), std::move(sh), true, false});
    };

    for (int i = 0; i < d.layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        norm(p + "input_layernorm.weight", {E});
        norm(p + "post_attention_layernorm.weight", {E});
        bf(p + "self_attn.q_proj.weight", {2 * Q, E});
        bf(p + "self_attn.k_proj.weight", {KV, E});
        bf(p + "self_attn.v_proj.weight", {KV, E});
        bf(p + "self_attn.o_proj.weight", {E, Q});
        norm(p + "self_attn.q_norm.weight", {HD});
        norm(p + "self_attn.k_norm.weight", {HD});
        bf(p + "mlp.gate_proj.weight", {F, E});
        bf(p + "mlp.up_proj.weight", {F, E});
        bf(p + "mlp.down_proj.weight", {E, F});
    }

    norm("norm.weight", {E});
    norm("mtp_fusion.enorm.weight", {E});
    norm("mtp_fusion.hnorm.weight", {E});
    bf("mtp_fusion.eh_proj.weight", {E, 2 * E});
    vec("mtp_fusion.gate", {E});

    norm("hidden_correction.hidden_norm.weight", {E});
    norm("hidden_correction.embed_norm.weight", {E});
    bf("hidden_correction.gate_proj.weight", {C, 2 * E});
    bf("hidden_correction.up_proj.weight", {C, 2 * E});
    bf("hidden_correction.down_proj.weight", {E, C});
    bf("hidden_correction.attention.q_in.weight", {Q, 2 * E});
    bf("hidden_correction.attention.k_in.weight", {KV, E});
    bf("hidden_correction.attention.v_in.weight", {KV, E});
    norm("hidden_correction.attention.q_norm.weight", {HD});
    norm("hidden_correction.attention.k_norm.weight", {HD});
    bf("hidden_correction.attention.o_proj.weight", {E, Q});

    vec("confidence_head.proj.weight", {1, E});
    vec("confidence_head.proj.bias", {1});
    return v;
}

bool dfly2_qsa_parse_header_json(const char* json_text, size_t json_len, uint64_t data_base,
                                 uint64_t file_bytes, const DflyQsaDims& d,
                                 DflyQsaHeader& out, std::string& err) {
    out.data_base = data_base;
    out.file_bytes = file_bytes;
    out.tensors.clear();

    basalt::core::Json hdr;
    if (!basalt::core::parse_json(json_text, json_len, hdr, err) || !hdr.is_object()) {
        if (err.empty()) err = "dfly2-qsa: corrupt SafeTensors header JSON";
        return false;
    }

    for (const auto& [name, entry] : hdr.members) {
        if (name == "__metadata__") continue;
        if (!entry.is_object()) {
            err = "dfly2-qsa: malformed tensor entry " + name;
            return false;
        }
        const basalt::core::Json* dt = entry.get("dtype");
        const basalt::core::Json* sh = entry.get("shape");
        const basalt::core::Json* offs = entry.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !offs || !offs->is_array() ||
            offs->items.size() != 2 || offs->count != 2) {
            err = "dfly2-qsa: incomplete metadata for tensor " + name;
            return false;
        }
        if (dt->s != "BF16") {
            err = "dfly2-qsa: tensor " + name + " has dtype '" + dt->s + "', expected BF16";
            return false;
        }
        if (offs->items[0].neg || offs->items[1].neg || !offs->items[0].is_number() || !offs->items[1].is_number()) {
            err = "dfly2-qsa: negative or invalid data_offsets for tensor " + name;
            return false;
        }
        const uint64_t lo = offs->items[0].u64();
        const uint64_t hi = offs->items[1].u64();
        if (hi < lo || data_base + hi > file_bytes) {
            err = "dfly2-qsa: tensor " + name + " range exceeds file size";
            return false;
        }
        DflyQsaTensor t;
        t.offset = data_base + lo;
        t.bytes = hi - lo;
        uint64_t elems = 1;
        for (const basalt::core::Json& dim : sh->items) {
            if (!dim.is_number() || dim.neg) {
                err = "dfly2-qsa: negative shape dimension in " + name;
                return false;
            }
            const uint64_t dv = dim.u64();
            if (dv > 0 && elems > UINT64_MAX / dv) {
                err = "dfly2-qsa: shape overflow in " + name;
                return false;
            }
            elems *= dv;
            t.shape.push_back(dv);
        }
        if (t.bytes != elems * 2) {
            err = "dfly2-qsa: tensor " + name + " byte size disagrees with BF16 shape";
            return false;
        }
        out.tensors.emplace(name, std::move(t));
    }

    const std::vector<DflyQsaSpec> specs = dfly2_qsa_specs(d);
    if (out.tensors.size() != specs.size()) {
        err = "dfly2-qsa: checkpoint has " + std::to_string(out.tensors.size()) +
              " tensors, expected " + std::to_string(specs.size());
        return false;
    }
    for (const DflyQsaSpec& s : specs) {
        auto it = out.tensors.find(s.name);
        if (it == out.tensors.end()) {
            err = "dfly2-qsa: missing required tensor " + s.name;
            return false;
        }
        if (it->second.shape != s.shape || it->second.bytes != s.file_bytes()) {
            err = "dfly2-qsa: tensor " + s.name + " shape or byte count does not match DFly2-QSA B8 contract";
            return false;
        }
    }
    return true;
}

bool dfly2_qsa_parse_safetensors(const std::string& path_or_dir, const DflyQsaDims& d,
                                 DflyQsaHeader& out, std::string& err) {
    out = DflyQsaHeader{};
    if (path_or_dir.empty()) {
        err = "dfly2-qsa: empty checkpoint path (--dfly2-qsa PATH)";
        return false;
    }

    // Resolve either a direct .safetensors file or a directory containing drafter_best.safetensors / model.safetensors.
    std::string chosen = path_or_dir;
    uint64_t file_sz = 0;
    auto probe_file = [&](const std::string& candidate) -> bool {
        uint64_t sz = 0;
        if (!basalt::platform::file_size(candidate, sz) || sz < 16) return false;
        std::FILE* f = basalt::platform::open_file_utf8(candidate, "rb");
        if (!f) return false;
        std::fclose(f);
        chosen = candidate;
        file_sz = sz;
        return true;
    };

    const bool looks_st = path_or_dir.size() >= 12 &&
                          path_or_dir.compare(path_or_dir.size() - 12, 12, ".safetensors") == 0;
    if (!looks_st) {
        if (!probe_file(path_or_dir + "/drafter_best.safetensors") &&
            !probe_file(path_or_dir + "/model.safetensors") &&
            !probe_file(path_or_dir)) {
            err = "dfly2-qsa: cannot open SafeTensors file at " + path_or_dir +
                  " (expected file or directory with drafter_best.safetensors / model.safetensors)";
            return false;
        }
    } else if (!probe_file(path_or_dir)) {
        err = "dfly2-qsa: cannot open SafeTensors file " + path_or_dir;
        return false;
    }

    std::FILE* f = basalt::platform::open_file_utf8(chosen, "rb");
    if (!f) {
        err = "dfly2-qsa: failed to open " + chosen;
        return false;
    }
    struct FileClose {
        std::FILE* fp = nullptr;
        ~FileClose() { if (fp) std::fclose(fp); }
    } guard{f};

    uint64_t hlen = 0;
    if (std::fread(&hlen, 8, 1, f) != 1 || hlen == 0 || hlen > (64ull << 20) || 8ull + hlen > file_sz) {
        err = "dfly2-qsa: invalid SafeTensors header length in " + chosen;
        return false;
    }
    std::string htxt((size_t) hlen, '\0');
    if (std::fread(htxt.data(), 1, (size_t) hlen, f) != (size_t) hlen) {
        err = "dfly2-qsa: truncated SafeTensors header in " + chosen;
        return false;
    }
    out.file_path = chosen;
    return dfly2_qsa_parse_header_json(htxt.data(), htxt.size(), 8ull + hlen, file_sz, d, out, err);
}

bool dfly2_qsa_check_target(const basalt::core::ModelGeometry& g, int64_t n_vocab,
                            const DflyQsaDims& d, std::string& err) {
    if (d.layers != kDflyQsaLayers || d.block_size != kDflyQsaBlock) {
        err = "dfly2-qsa: only 5-layer B=8 (7-proposal) drafters are supported";
        return false;
    }
    if (g.n_embd != d.E || g.n_head != d.heads || g.n_head_kv != d.kv_heads ||
        g.head_dim != d.head_dim || g.n_rot != d.rot_dim) {
        err = "dfly2-qsa: target attention geometry does not match 2048/16Q/2KV/HD256/rot64";
        return false;
    }
    if (g.n_layers != 40 || g.qsa_interval != 4 || g.idx_block != 4 || g.idx_top_k != 2048) {
        err = "dfly2-qsa: target layer/indexer contract does not match 40L qsa_interval=4 idx_block=4 top_k=2048";
        return false;
    }
    if (d.mask_id < 0 || d.mask_id >= n_vocab) {
        err = "dfly2-qsa: mask_token_id out of target vocabulary range";
        return false;
    }
    for (int i = 0; i < d.layers; ++i) {
        const int lid = d.qsa_layers[(size_t) i];
        if (lid < 0 || lid >= g.n_layers || (lid % g.qsa_interval) != (g.qsa_interval - 1)) {
            err = "dfly2-qsa: paired layer " + std::to_string(lid) + " is not a target QSA layer";
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (d.qsa_layers[(size_t) j] == lid) {
                err = "dfly2-qsa: duplicate paired target QSA layer " + std::to_string(lid);
                return false;
            }
        }
    }
    return true;
}

bool dfly2_qsa_check_runtime_compat(const DflyQsaCompatInputs& in, std::string& err) {
    if (in.dfly2_qsa_path.empty()) {
        err = "dfly2-qsa: --drafter dfly2-qsa requires --dfly2-qsa <path/to/drafter_best.safetensors>";
        return false;
    }
    if (in.dflash2_dir_given) {
        err = "dfly2-qsa: --dfly2-qsa cannot be combined with --dflash2";
        return false;
    }
    if (!in.drafter.empty() && in.drafter != "dfly2-qsa") {
        err = "dfly2-qsa: --dfly2-qsa conflicts with --drafter " + in.drafter;
        return false;
    }
    if (!in.serve) {
        err = "dfly2-qsa: runs with `basalt serve` only";
        return false;
    }
    if (in.multi_gpu) {
        err = "dfly2-qsa: runs on one GPU only (not with --gpu-mode split)";
        return false;
    }
    if (in.looped) {
        err = "dfly2-qsa: incompatible with --looped (extra QSA state ordinals)";
        return false;
    }
    if (in.kv != "fp16" && in.kv != "int8") {
        err = "dfly2-qsa: unsupported --kv '" + in.kv + "' (direct target KV supports fp16 and int8 only)";
        return false;
    }
    if (in.kv_resident > 0) {
        err = "dfly2-qsa: unsupported --kv-resident streaming (direct target KV requires resident pages)";
        return false;
    }
    if (std::isnan(in.conf_clip) || in.conf_clip < 0.0f || in.conf_clip > 1.0f) {
        err = "dfly2-qsa: --dfly2-conf-clip must be in [0.0, 1.0] (0 disables)";
        return false;
    }
    return true;
}

uint64_t dfly2_qsa_plan_bytes(const DflyQsaDims& d, int max_slots, int max_t, bool screen) {
    // 256-byte aligned device allocation size (matching cudaMalloc minimum granularity and DflyQsaRunner::alloc_dev).
    const auto a256 = [](uint64_t b) -> uint64_t {
        const uint64_t n = b < 16ull ? 16ull : b;
        return (n + 255ull) & ~255ull;
    };

    // 1. 73 DFly2-QSA weight tensors (DflyQsaWeights::allocate_impl: 43 BF16 matrices + 30 FP32 vectors).
    uint64_t weights_bytes = 0;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(d)) {
        weights_bytes += a256(s.dev_bytes());
    }

    const uint64_t slots = (uint64_t) std::max(max_slots, 1);
    const uint64_t mt = (uint64_t) std::max(max_t, kDflyQsaBlock);
    const uint64_t S = (uint64_t) d.block_size;
    const uint64_t E = (uint64_t) d.E;
    const uint64_t F = (uint64_t) d.ffn;
    const uint64_t C = (uint64_t) d.hc_ffn;
    const uint64_t NH = (uint64_t) d.heads;
    const uint64_t Q = NH * (uint64_t) d.head_dim;
    const uint64_t KV = (uint64_t) d.kv_heads * (uint64_t) d.head_dim;
    const uint64_t L = (uint64_t) d.layers;
    const uint64_t CAP = (uint64_t) d.topk_cap;

    // 2. Per-slot committed tap (DflyQsaSlotTap::init: hidden [E] fp32 + sel [L][CAP] int32; 0 B persistent drafter KV).
    const uint64_t slot_tap = a256(E * 4ull) + a256(L * CAP * 4ull);

    // 3. Verifier transient selection tap (Verifier::init: dfly_sel_tap_ [L][max_t][CAP] int32).
    const uint64_t ver_tap = a256(L * mt * CAP * 4ull);

    // 4. Shared runner scratch (exact 1-to-1 sum of all 38 device buffers in DflyQsaRunner::init):
    //    emb0_, mask_emb_, X_, X1_, xn_, qraw_, q_, kloc_, vloc_, attn_, attn_g_, o_,
    //    mlp_g_, mlp_u_, mlp_h_, mlp_out_, z_, h_norm_, hc_kloc_, hc_vloc_,
    //    cat_, fused_, pe_, e_norm_, hc_g_, hc_u_, hc_swi_, hc_down_, hc_q_, hc_attn_, hc_o_, hc_h_,
    //    attn_scratch_, head_xq_ ((E/32)*36 Q8_1 bytes), head_logits_, pos_d_, pick_d_, conf_d_.
    uint64_t runner_scratch = screen ? a256(dfly2_qsa_screen_bytes(d)) : 0;
    runner_scratch += 2ull * a256(E * 4ull);              // emb0_, mask_emb_
    runner_scratch += 7ull * a256(S * E * 4ull);          // X_, X1_, xn_, o_, mlp_out_, z_, h_norm_
    runner_scratch += a256(S * 2ull * Q * 4ull);          // qraw_
    runner_scratch += 3ull * a256(S * Q * 4ull);          // q_, attn_, attn_g_
    runner_scratch += 4ull * a256(S * KV * 4ull);         // kloc_, vloc_, hc_kloc_, hc_vloc_
    runner_scratch += 3ull * a256(S * F * 4ull);          // mlp_g_, mlp_u_, mlp_h_
    runner_scratch += a256(2ull * E * 4ull);              // cat_
    runner_scratch += 6ull * a256(E * 4ull);              // fused_, pe_, e_norm_, hc_down_, hc_o_, hc_h_
    runner_scratch += 3ull * a256(C * 4ull);              // hc_g_, hc_u_, hc_swi_
    runner_scratch += 2ull * a256(Q * 4ull);              // hc_q_, hc_attn_
    runner_scratch += a256((uint64_t) basalt::kernels::dfly2_qsa_attn_scratch_floats(d.heads, d.head_dim) * 4ull);
    runner_scratch += a256((E / 32ull) * 36ull);          // head_xq_ == native_q8_1_bytes(E, 1)
    runner_scratch += a256((uint64_t) d.vocab * 4ull);    // head_logits_
    runner_scratch += a256(S * NH * 4ull);                // pos_d_
    runner_scratch += 2ull * a256(4ull);                  // pick_d_, conf_d_

    // 5. Explicit 2 MiB CUDA allocator fragmentation / stream metadata margin.
    constexpr uint64_t kAllocMargin = 2ull << 20;
    return weights_bytes + slots * slot_tap + ver_tap + runner_scratch + kAllocMargin;
}

DflyQsaNvfp4Config dfly2_qsa_nvfp4_config_from_exp() {
    DflyQsaNvfp4Config cfg{};
    cfg.trunk = basalt::core::exp_flag("dfly2_nvfp4_trunk", 1.0) > 0.0;
    cfg.head = basalt::core::exp_flag("dfly2_nvfp4_head", 1.0) > 0.0;
    return cfg;
}

bool dfly2_qsa_default_q80_screen() {
    if (basalt::core::exp_flag_set("dfly2_q80_screen")) {
        return basalt::core::exp_flag("dfly2_q80_screen", 0.0) > 0.0;
    }
    if (basalt::core::exp_flag("dfly2_nvfp4_lm_head", 0.0) > 0.0 ||
        basalt::core::exp_flag("dfly2_q4_lm_head", 0.0) > 0.0) {
        return false;
    }
    return true;
}

int dfly2_qsa_default_lm_rows(int vocab) {
    constexpr int kDefaultShortlist = 98304;
    if (basalt::core::exp_flag_set("dfly2_lm_rows")) {
        const int req = (int) basalt::core::exp_flag("dfly2_lm_rows", 0.0);
        if (req > 0 && req < vocab) {
            return std::clamp((req / 128) * 128, 32768, vocab);
        }
        return vocab;
    }
    return vocab >= kDefaultShortlist ? kDefaultShortlist : vocab;
}

DflyQsaRegimeDecision dfly2_qsa_regime_policy(int active_slots, int64_t pos, float tau_ema, int obs_windows,
                                              int sm_count) {
    DflyQsaRegimeDecision out{};
    const float tau = obs_windows > 0 ? std::clamp(tau_ema, 1.0f, (float) kDflyQsaBlock) : DflyQsaSlotTap::kInitTauEma;
    const float t = std::clamp((tau - 2.2f) / (4.4f - 2.2f), 0.0f, 1.0f);
    const bool narrow_sm = (sm_count > 0 && sm_count <= 96);
    const bool wide_sm = (sm_count > 96);

    if (active_slots <= 1) {
        out.max_drafts = kDflyQsaDrafts;
        float rc = 0.095f * (1.0f - t) + 0.035f * t;
        if (pos >= 16384 && tau < 2.65f) {
            rc += 0.040f;
        }
        out.cum_clip = -rc;
        return out;
    }
    if (active_slots <= 4) {
        out.max_drafts = 4;
        const float rc = 0.14f * (1.0f - t) + 0.06f * t;
        out.cum_clip = -rc;
        return out;
    }
    if (wide_sm && active_slots <= 10) {
        if (obs_windows >= 10 && tau < 1.66f) {
            out.max_drafts = ((pos & 31) == 0) ? 2 : 0;
            out.cum_clip = -0.14f;
            return out;
        }
        if (obs_windows >= 6 && tau >= 2.02f) {
            out.max_drafts = 4;
            const float rc = 0.14f * (1.0f - t) + 0.08f * t;
            out.cum_clip = -rc;
            return out;
        }
        out.max_drafts = 3;
        const float rc = 0.14f * (1.0f - t) + 0.08f * t;
        out.cum_clip = -rc;
        return out;
    }
    out.max_drafts = narrow_sm ? 2 : 3;
    const float rc = 0.14f * (1.0f - t) + 0.08f * t;
    out.cum_clip = -rc;
    return out;
}

DflyQsaTensorGroup dfly2_qsa_tensor_group(const DflyQsaSpec& s) {
    if (s.f32) return DflyQsaTensorGroup::Other;
    if (s.name == "mtp_fusion.eh_proj.weight" || s.name.rfind("layers.", 0) == 0) {
        return DflyQsaTensorGroup::Trunk;
    }
    if (s.name.rfind("hidden_correction.", 0) == 0) {
        return DflyQsaTensorGroup::Head;
    }
    return DflyQsaTensorGroup::Other;
}

bool dfly2_qsa_nvfp4_shape_supported(const DflyQsaSpec& s) {
    if (s.f32 || s.shape.size() != 2) return false;
    const int64_t rows = (int64_t) s.shape[0];
    const int64_t K = (int64_t) s.shape[1];
    // nvfp4p::fits checks rows % 128 == 0 && K % 64 == 0; wgemm::Format::Nvfp4 uses CH = 256 (K % 256 == 0).
    return rows > 0 && K > 0 && basalt::kernels::nvfp4p::fits(rows, K) && (K % 256 == 0);
}

bool dfly2_qsa_should_pack_nvfp4(const DflyQsaSpec& s, const DflyQsaNvfp4Config& cfg, const DflyQsaDims& d) {
    const DflyQsaTensorGroup grp = dfly2_qsa_tensor_group(s);
    const bool opted_in = (grp == DflyQsaTensorGroup::Trunk && cfg.trunk) ||
                          (grp == DflyQsaTensorGroup::Head && cfg.head);
    if (!opted_in || !dfly2_qsa_nvfp4_shape_supported(s)) return false;
    // Fused groups either keep all their original pointers or use packed weights throughout.
    auto fits = [](int64_t rows, int64_t k) {
        return rows > 0 && k > 0 && basalt::kernels::nvfp4p::fits(rows, k) && k % 256 == 0;
    };
    const int64_t e = d.E;
    if (grp == DflyQsaTensorGroup::Trunk) {
        if (s.name.find(".mlp.") != std::string::npos)
            return fits(d.ffn, e) && fits(e, d.ffn);
        if (s.name.find(".self_attn.") != std::string::npos &&
            s.name.find(".o_proj.") == std::string::npos)
            return fits(2ll * d.heads * d.head_dim, e) && fits((int64_t) d.kv_heads * d.head_dim, e);
    } else if (s.name.find(".attention.") == std::string::npos) {
        return fits(d.hc_ffn, 2 * e) && fits(e, d.hc_ffn);
    }
    return true;
}

DflyQsaNvfp4PackStats dfly2_qsa_plan_nvfp4_pack(const DflyQsaDims& d, const DflyQsaNvfp4Config& cfg) {
    DflyQsaNvfp4PackStats st{};
    st.cfg = cfg;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(d)) {
        ++st.total_tensors;
        const uint64_t base_b = s.dev_bytes();
        st.bf16_baseline_weight_bytes += base_b;
        if (s.f32) {
            if (s.add_one) ++st.preserved_norms;
            else ++st.preserved_small;
            st.resident_weight_bytes += base_b;
            continue;
        }
        const DflyQsaTensorGroup grp = dfly2_qsa_tensor_group(s);
        const bool opted_in = (grp == DflyQsaTensorGroup::Trunk && cfg.trunk) ||
                              (grp == DflyQsaTensorGroup::Head && cfg.head);
        if (dfly2_qsa_should_pack_nvfp4(s, cfg, d)) {
            const int64_t rows = (int64_t) s.shape[0];
            const int64_t K = (int64_t) s.shape[1];
            const uint64_t fp4_b = (uint64_t) basalt::kernels::nvfp4p::bytes(rows, K);
            if (grp == DflyQsaTensorGroup::Trunk) ++st.trunk_packed;
            else ++st.head_packed;
            st.bf16_source_bytes += base_b;
            st.nvfp4_plane_bytes += fp4_b;
            st.nvfp4_scale_bytes += sizeof(float);
            st.transient_bf16_peak_bytes = std::max(st.transient_bf16_peak_bytes, base_b);
            st.resident_weight_bytes += fp4_b;
        } else if (opted_in) {
            ++st.preserved_unsupported;
            st.resident_weight_bytes += base_b;
        } else if (grp == DflyQsaTensorGroup::Trunk) {
            ++st.trunk_kept_bf16;
            st.resident_weight_bytes += base_b;
        } else if (grp == DflyQsaTensorGroup::Head) {
            ++st.head_kept_bf16;
            st.resident_weight_bytes += base_b;
        } else {
            ++st.preserved_unsupported;
            st.resident_weight_bytes += base_b;
        }
    }
    st.resident_weight_bytes += st.nvfp4_scale_bytes;
    if (st.bf16_baseline_weight_bytes > st.resident_weight_bytes) {
        st.saved_weight_bytes = st.bf16_baseline_weight_bytes - st.resident_weight_bytes;
    }
    return st;
}

uint64_t dfly2_qsa_plan_bytes(const DflyQsaDims& d, int max_slots, int max_t, const DflyQsaNvfp4Config& cfg, bool screen,
                              bool nvfp4_lm_head, bool q4_lm_head) {
    uint64_t base_total = dfly2_qsa_plan_bytes(d, max_slots, max_t, screen);
    // One allocation, with the device FP32 global scale directly after the aligned planes.
    if (q4_lm_head) {
        const uint64_t bytes = uint64_t(d.vocab) * (d.E / 32) * 18;
        base_total += (bytes + 255ull) & ~255ull;
    }
    if (nvfp4_lm_head) {
        const uint64_t bytes = basalt::kernels::nvfp4p::bytes(d.vocab, d.E) + sizeof(float);
        base_total += (bytes + 255ull) & ~255ull;
    }
    if (!cfg.any()) return base_total;

    const auto a256 = [](uint64_t b) -> uint64_t {
        const uint64_t n = b < 16ull ? 16ull : b;
        return (n + 255ull) & ~255ull;
    };

    uint64_t bf16_w_a256 = 0;
    uint64_t nvfp4_w_a256 = 0;
    int packed_cnt = 0;
    for (const DflyQsaSpec& s : dfly2_qsa_specs(d)) {
        bf16_w_a256 += a256(s.dev_bytes());
        if (dfly2_qsa_should_pack_nvfp4(s, cfg, d)) {
            const uint64_t fp4_b = (uint64_t) basalt::kernels::nvfp4p::bytes((int64_t) s.shape[0], (int64_t) s.shape[1]);
            nvfp4_w_a256 += a256(fp4_b);
            ++packed_cnt;
        } else {
            nvfp4_w_a256 += a256(s.dev_bytes());
        }
    }
    if (packed_cnt > 0) {
        nvfp4_w_a256 += a256((uint64_t) packed_cnt * sizeof(float));
    }

    // Conservative upper bound for wgemm::Format::Nvfp4 activation & split-K scratch (CH = 256, kRows = 64, RS >= 32).
    const uint64_t E = (uint64_t) d.E;
    const uint64_t F = (uint64_t) d.ffn;
    const uint64_t C = (uint64_t) d.hc_ffn;
    const uint64_t Q = (uint64_t) d.heads * (uint64_t) d.head_dim;
    const uint64_t KV = (uint64_t) d.kv_heads * (uint64_t) d.head_dim;
    constexpr uint64_t kWgRows = (uint64_t) basalt::kernels::wgemm::kRows;
    uint64_t max_part_floats = 0;
    uint64_t max_tickets = 0;
    auto consider_call = [&](uint64_t K, uint64_t part_rows, uint64_t rs) {
        const uint64_t nchunks = std::max<uint64_t>(uint64_t{1}, K / uint64_t{256});
        const uint64_t ks_max = std::min<uint64_t>(nchunks, uint64_t{64});
        max_part_floats = std::max<uint64_t>(max_part_floats, ks_max * kWgRows * part_rows);
        max_tickets = std::max<uint64_t>(max_tickets, (part_rows + rs - uint64_t{1}) / rs);
    };
    if (cfg.trunk) {
        consider_call(2ull * E, E, 64ull);               // mtp_eh_proj
        consider_call(E, 2ull * Q + 2ull * KV, 64ull);   // q_proj + k_proj + v_proj
        consider_call(Q, E, 64ull);                      // o_proj
        consider_call(E, 2ull * F, 32ull);               // mlp_gate + mlp_up (SwiGLU, RS=32)
        consider_call(F, E, 64ull);                      // mlp_down
    }
    if (cfg.head) {
        consider_call(E, 2ull * KV, 64ull);              // hc_k_in + hc_v_in
        consider_call(2ull * E, 2ull * C, 32ull);        // hc_gate + hc_up (SwiGLU, RS=32)
        consider_call(C, E, 64ull);                      // hc_down
        consider_call(2ull * E, Q, 64ull);               // hc_q_in
        consider_call(Q, E, 64ull);                      // hc_o_proj
    }
    uint64_t wg_scratch = 0;
    if (packed_cnt > 0) {
        wg_scratch += a256(kWgRows * std::max<uint64_t>(2ull * E, Q) * sizeof(uint16_t));   // wg_act_a_
        wg_scratch += a256(kWgRows * std::max<uint64_t>(F, C) * sizeof(uint16_t));          // wg_act_h_
        wg_scratch += a256(std::max<uint64_t>(max_part_floats, 1ull) * sizeof(float));      // wg_ws_.partial
        wg_scratch += a256(std::max<uint64_t>(max_tickets, 1ull) * sizeof(int32_t));        // wg_ws_.tickets
    }

    return (base_total - bf16_w_a256) + nvfp4_w_a256 + wg_scratch;
}

uint64_t dfly2_qsa_layer_mask(const DflyQsaDims& d) {
    uint64_t mask = 0;
    for (int i = 0; i < d.layers; ++i) {
        const int lid = d.qsa_layers[(size_t) i];
        if (lid >= 0 && lid < 64) mask |= (1ull << lid);
    }
    return mask;
}

int dfly2_qsa_layer_slot(const DflyQsaDims& d, int target_layer) {
    for (int i = 0; i < d.layers; ++i)
        if (d.qsa_layers[(size_t) i] == target_layer) return i;
    return -1;
}

bool dfly2_qsa_draft_loop(int n, int32_t anchor, float conf_clip,
                          const std::function<bool(int j, int32_t prev, float& conf)>& eval_conf,
                          const std::function<bool(int j, int32_t& tok)>& sample_head,
                          int32_t* ids, float* confs, int& made) {
    made = 0;
    if (n < 0 || n > kDflyQsaDrafts) return false;
    int32_t prev = anchor;
    for (int j = 0; j < n; ++j) {
        float c = 1.0f;
        if (!eval_conf(j, prev, c)) return false;
        confs[j] = c;
        if (conf_clip > 0.0f && c < conf_clip) break;
        int32_t tok = 0;
        if (!sample_head(j, tok)) return false;
        ids[j] = tok;
        prev = tok;
        made = j + 1;
    }
    return true;
}

std::string dfly2_qsa_format_trunk_dispatch_line(const char* scope, uint64_t req_id, bool opt_flag,
                                                 const DflyQsaTrunkStats& st) {
    const int64_t total = st.total_calls();
    const double cpw = st.draft_windows > 0 ? static_cast<double>(total) / static_cast<double>(st.draft_windows) : 0.0;
    char buf[512];
    std::snprintf(
        buf, sizeof buf,
        "DFLY2_TRUNK_DISPATCH {\"scope\":\"%s\",\"req_id\":%llu,\"opt_flag\":%s,"
        "\"draft_windows\":%lld,\"total_calls\":%lld,\"control_calls\":%lld,"
        "\"opt_calls\":%lld,\"fallback_calls\":%lld,"
        "\"fallback_reasons\":{\"null_scratch\":%lld,\"short_scratch\":%lld,"
        "\"small_nq\":%lld,\"empty_ctx\":%lld,\"head_group\":%lld,\"unaligned_scratch\":%lld},"
        "\"calls_per_window\":%.4f,\"layers_expected\":%d}",
        (scope != nullptr && scope[0] != '\0') ? scope : "unknown",
        static_cast<unsigned long long>(req_id),
        opt_flag ? "true" : "false",
        static_cast<long long>(st.draft_windows),
        static_cast<long long>(total),
        static_cast<long long>(st.control_calls),
        static_cast<long long>(st.opt_calls),
        static_cast<long long>(st.fallback_calls),
        static_cast<long long>(st.fb_null_scratch),
        static_cast<long long>(st.fb_short_scratch),
        static_cast<long long>(st.fb_small_nq),
        static_cast<long long>(st.fb_empty_ctx),
        static_cast<long long>(st.fb_head_group),
        static_cast<long long>(st.fb_unaligned_scratch),
        cpw,
        kDflyQsaLayers);
    return std::string(buf);
}

std::string dfly2_qsa_format_nvfp4_pack_line(const DflyQsaNvfp4PackStats& st) {
    char buf[768];
    std::snprintf(
        buf, sizeof buf,
        "DFLY2_NVFP4_PACK {\"opt_trunk\":%s,\"opt_head\":%s,\"total_tensors\":%d,"
        "\"packed\":{\"total\":%d,\"trunk\":%d,\"head\":%d},"
        "\"preserved\":{\"total\":%d,\"trunk_bf16\":%d,\"head_bf16\":%d,\"norms\":%d,\"small\":%d,\"unsupported\":%d},"
        "\"bytes\":{\"bf16_source\":%llu,\"nvfp4_planes\":%llu,\"nvfp4_scales\":%llu,"
        "\"transient_bf16_peak\":%llu,\"transient_bf16_freed\":%llu,"
        "\"resident_weights\":%llu,\"bf16_baseline_weights\":%llu,\"saved_weights\":%llu}}",
        st.cfg.trunk ? "true" : "false",
        st.cfg.head ? "true" : "false",
        st.total_tensors,
        st.total_packed(),
        st.trunk_packed,
        st.head_packed,
        st.total_preserved(),
        st.trunk_kept_bf16,
        st.head_kept_bf16,
        st.preserved_norms,
        st.preserved_small,
        st.preserved_unsupported,
        static_cast<unsigned long long>(st.bf16_source_bytes),
        static_cast<unsigned long long>(st.nvfp4_plane_bytes),
        static_cast<unsigned long long>(st.nvfp4_scale_bytes),
        static_cast<unsigned long long>(st.transient_bf16_peak_bytes),
        static_cast<unsigned long long>(st.transient_bf16_freed_bytes),
        static_cast<unsigned long long>(st.resident_weight_bytes),
        static_cast<unsigned long long>(st.bf16_baseline_weight_bytes),
        static_cast<unsigned long long>(st.saved_weight_bytes));
    return std::string(buf);
}

std::string dfly2_qsa_format_linear_dispatch_line(const char* scope, uint64_t req_id,
                                                  const DflyQsaNvfp4PackStats& pack,
                                                  const DflyQsaLinearStats& st) {
    char buf[768];
    std::snprintf(
        buf, sizeof buf,
        "DFLY2_LINEAR_DISPATCH {\"scope\":\"%s\",\"req_id\":%llu,\"opt_trunk\":%s,\"opt_head\":%s,"
        "\"packed\":{\"trunk\":%d,\"head\":%d,\"preserved\":%d},"
        "\"draft_windows\":%lld,\"head_steps\":%lld,"
        "\"trunk\":{\"nvfp4_launches\":%lld,\"nvfp4_matrices\":%lld,\"bf16_launches\":%lld,\"bf16_matrices\":%lld},"
        "\"head\":{\"nvfp4_launches\":%lld,\"nvfp4_matrices\":%lld,\"bf16_launches\":%lld,\"bf16_matrices\":%lld},"
        "\"fallback_bf16_matrices\":%lld,\"total_nvfp4_matrices\":%lld,\"total_bf16_matrices\":%lld}",
        (scope != nullptr && scope[0] != '\0') ? scope : "unknown",
        static_cast<unsigned long long>(req_id),
        pack.cfg.trunk ? "true" : "false",
        pack.cfg.head ? "true" : "false",
        pack.trunk_packed,
        pack.head_packed,
        pack.total_preserved(),
        static_cast<long long>(st.draft_windows),
        static_cast<long long>(st.head_steps),
        static_cast<long long>(st.trunk_nvfp4_launches),
        static_cast<long long>(st.trunk_nvfp4_matrices),
        static_cast<long long>(st.trunk_bf16_launches),
        static_cast<long long>(st.trunk_bf16_matrices),
        static_cast<long long>(st.head_nvfp4_launches),
        static_cast<long long>(st.head_nvfp4_matrices),
        static_cast<long long>(st.head_bf16_launches),
        static_cast<long long>(st.head_bf16_matrices),
        static_cast<long long>(st.fallback_bf16_matrices),
        static_cast<long long>(st.total_nvfp4_matrices()),
        static_cast<long long>(st.total_bf16_matrices()));
    return std::string(buf);
}

}  // namespace basalt::models::qwen4exp
