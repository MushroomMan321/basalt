// tests/models/qwen4exp/dfly2_qsa_test.cpp - host-only unit tests for opt-in BF16 DFly2-QSA:
// 73-tensor schema, Gemma (1+w) RMSNorm conversion, safetensors JSON validation (fail closed),
// target geometry & runtime compatibility matrix, 32 GB memory accounting, and B8 + D0c loop.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_q4.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/qwen4exp/decode/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"
#include "program/serve/parity_prefill.hpp"

#include "dfly2_activation_check.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::qwen4exp;

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

basalt::core::ModelGeometry make_qwen4_a3b_geom() {
    basalt::core::ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.qsa_interval = 4;
    g.n_ff = 768;
    g.n_expert = 256;
    g.n_expert_used = 10;
    g.hc = 4;
    g.hc_lr = 16;
    return g;
}

std::string build_valid_header_json(const DflyQsaDims& d, uint64_t& total_bytes_out,
                                    const std::string& skip_name = "",
                                    const std::string& bad_dtype_name = "",
                                    const std::string& bad_shape_name = "",
                                    bool add_extra = false) {
    const auto specs = dfly2_qsa_specs(d);
    std::ostringstream oss;
    oss << "{";
    uint64_t off = 0;
    bool first = true;
    for (const auto& sp : specs) {
        if (sp.name == skip_name) continue;
        if (!first) oss << ",";
        first = false;
        uint64_t ne = 1;
        std::vector<uint64_t> sh = sp.shape;
        if (sp.name == bad_shape_name && !sh.empty()) sh[0] += 1;
        for (uint64_t v : sh) ne *= v;
        const std::string dt = (sp.name == bad_dtype_name) ? "F32" : "BF16";
        const uint64_t nb = ne * (dt == "F32" ? 4ull : 2ull);
        oss << "\"" << sp.name << "\":{\"dtype\":\"" << dt << "\",\"shape\":[";
        for (size_t i = 0; i < sh.size(); ++i) {
            if (i) oss << ",";
            oss << sh[i];
        }
        oss << "],\"data_offsets\":[" << off << "," << (off + nb) << "]}";
        off += nb;
    }
    if (add_extra) {
        oss << ",\"unexpected.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":["
            << off << "," << (off + 8) << "]}";
        off += 8;
    }
    oss << "}";
    total_bytes_out = off;
    return oss.str();
}

void test_schema_and_norm() {
    DflyQsaDims d;
    const auto specs = dfly2_qsa_specs(d);
    check(specs.size() == 73, "dfly2-qsa spec count is 73");

    int n_norm = 0, n_f32_raw = 0, n_bf16 = 0;
    uint64_t disk_bytes = 0;
    for (const auto& sp : specs) {
        uint64_t ne = 1;
        for (uint64_t v : sp.shape) ne *= v;
        disk_bytes += ne * 2ull;
        if (sp.add_one) ++n_norm;
        else if (sp.f32) ++n_f32_raw;
        else ++n_bf16;
    }
    check(n_norm == 27, "27 Gemma (1+w) RMSNorm tensors");
    check(n_f32_raw == 3, "3 raw F32 vector/bias tensors (mtp_gate, conf_head w/b)");
    check(n_bf16 == 43, "43 BF16 linear projection matrices");
    check(disk_bytes == 763439106ull, "exact BF16 tensor payload is 763,439,106 bytes");

    // Gemma 1 + bf16(raw) conversion
    check(std::fabs(dfly2_qsa_norm_weight(0x0000u) - 1.0f) < 1e-7f, "norm_weight(0.0) == 1.0");
    check(std::fabs(dfly2_qsa_norm_weight(0x3f80u) - 2.0f) < 1e-7f, "norm_weight(+1.0) == 2.0");
    check(std::fabs(dfly2_qsa_norm_weight(0xbf80u) - 0.0f) < 1e-7f, "norm_weight(-1.0) == 0.0");
    check(std::fabs(dfly2_qsa_norm_weight(0x3f00u) - 1.5f) < 1e-7f, "norm_weight(+0.5) == 1.5");
}

void test_header_validation() {
    DflyQsaDims d;
    uint64_t payload = 0;
    const std::string ok_json = build_valid_header_json(d, payload);
    const uint64_t data_base = 8 + ok_json.size();
    DflyQsaHeader hdr;
    std::string err;
    check(dfly2_qsa_parse_header_json(ok_json.data(), ok_json.size(), data_base, data_base + payload, d, hdr, err),
          "valid 73-tensor BF16 safetensors header parses");
    check(hdr.tensors.size() == 73, "parsed header contains all 73 tensors");

    // Fail closed on truncated file
    err.clear();
    check(!dfly2_qsa_parse_header_json(ok_json.data(), ok_json.size(), data_base, data_base + payload - 2, d, hdr, err),
          "truncated safetensors file fails closed");

    // Fail closed on missing tensor
    uint64_t p_miss = 0;
    const std::string j_miss = build_valid_header_json(d, p_miss, "layers.4.self_attn.q_proj.weight");
    check(!dfly2_qsa_parse_header_json(j_miss.data(), j_miss.size(), 8 + j_miss.size(), 8 + j_miss.size() + p_miss, d, hdr, err),
          "missing tensor fails closed");

    // Fail closed on wrong dtype
    uint64_t p_dt = 0;
    const std::string j_dt = build_valid_header_json(d, p_dt, "", "confidence_head.proj.weight");
    check(!dfly2_qsa_parse_header_json(j_dt.data(), j_dt.size(), 8 + j_dt.size(), 8 + j_dt.size() + p_dt, d, hdr, err),
          "non-BF16 dtype fails closed");

    // Fail closed on wrong shape
    uint64_t p_sh = 0;
    const std::string j_sh = build_valid_header_json(d, p_sh, "", "", "hidden_correction.attention.q_in.weight");
    check(!dfly2_qsa_parse_header_json(j_sh.data(), j_sh.size(), 8 + j_sh.size(), 8 + j_sh.size() + p_sh, d, hdr, err),
          "wrong tensor shape fails closed");

    // Fail closed on unexpected extra tensor
    uint64_t p_ex = 0;
    const std::string j_ex = build_valid_header_json(d, p_ex, "", "", "", true);
    check(!dfly2_qsa_parse_header_json(j_ex.data(), j_ex.size(), 8 + j_ex.size(), 8 + j_ex.size() + p_ex, d, hdr, err),
          "unexpected extra tensor fails closed");
}

void test_target_and_runtime_compat() {
    DflyQsaDims d;
    std::string err;
    const auto g_ok = make_qwen4_a3b_geom();
    check(dfly2_qsa_check_target(g_ok, 248320, d, err), "Qwen4-35B-A3B target geometry passes");

    {
        auto g_bad = g_ok;
        g_bad.n_layers = 48;
        check(!dfly2_qsa_check_target(g_bad, 248320, d, err), "48-layer target rejected");
    }
    {
        auto g_bad = g_ok;
        g_bad.n_embd = 4096;
        check(!dfly2_qsa_check_target(g_bad, 248320, d, err), "4096-wide target rejected");
    }
    {
        auto g_bad = g_ok;
        g_bad.qsa_interval = 3;
        check(!dfly2_qsa_check_target(g_bad, 248320, d, err), "mismatched qsa_interval rejected");
    }
    check(!dfly2_qsa_check_target(g_ok, 151936, d, err), "mask_id >= vocab rejected");

    DflyQsaCompatInputs ok;
    ok.serve = true;
    ok.kv = "int8";
    ok.dfly2_qsa_path = "/tmp/drafter_best.safetensors";
    check(dfly2_qsa_check_runtime_compat(ok, err), "valid serve + int8 + single-GPU passes");

    ok.kv = "fp16";
    check(dfly2_qsa_check_runtime_compat(ok, err), "valid serve + fp16 + single-GPU passes");

    { auto c = ok; c.serve = false; check(!dfly2_qsa_check_runtime_compat(c, err), "non-serve rejected"); }
    { auto c = ok; c.multi_gpu = true; check(!dfly2_qsa_check_runtime_compat(c, err), "multi-gpu/split rejected"); }
    { auto c = ok; c.looped = true; check(!dfly2_qsa_check_runtime_compat(c, err), "looped adapter rejected"); }
    { auto c = ok; c.kv = "q4_0"; check(!dfly2_qsa_check_runtime_compat(c, err), "kv=q4_0 rejected"); }
    { auto c = ok; c.kv = "nvfp4"; check(!dfly2_qsa_check_runtime_compat(c, err), "kv=nvfp4 rejected"); }
    { auto c = ok; c.kv = "k8v4"; check(!dfly2_qsa_check_runtime_compat(c, err), "kv=k8v4 rejected"); }
    { auto c = ok; c.kv = "k8v5"; check(!dfly2_qsa_check_runtime_compat(c, err), "kv=k8v5 rejected"); }
    { auto c = ok; c.kv_resident = 4096; check(!dfly2_qsa_check_runtime_compat(c, err), "kv-resident streaming rejected"); }
    { auto c = ok; c.dflash2_dir_given = true; check(!dfly2_qsa_check_runtime_compat(c, err), "conflict with --dflash2 rejected"); }
    { auto c = ok; c.drafter = "mtp"; check(!dfly2_qsa_check_runtime_compat(c, err), "conflict with --drafter mtp rejected"); }
    { auto c = ok; c.dfly2_qsa_path.clear(); check(!dfly2_qsa_check_runtime_compat(c, err), "empty checkpoint path rejected"); }
    { auto c = ok; c.conf_clip = -0.1f; check(!dfly2_qsa_check_runtime_compat(c, err), "negative conf_clip rejected"); }
    { auto c = ok; c.conf_clip = 1.1f; check(!dfly2_qsa_check_runtime_compat(c, err), "conf_clip > 1 rejected"); }
    { auto c = ok; c.conf_clip = std::numeric_limits<float>::quiet_NaN(); check(!dfly2_qsa_check_runtime_compat(c, err), "NaN conf_clip rejected"); }
}

void test_layers_memory_and_loop() {
    DflyQsaDims d;
    const uint64_t mask = dfly2_qsa_layer_mask(d);
    const uint64_t want_mask = (1ull << 23) | (1ull << 27) | (1ull << 31) | (1ull << 35) | (1ull << 39);
    check(mask == want_mask, "QSA layer mask matches 23/27/31/35/39");
    check(dfly2_qsa_layer_slot(d, 23) == 0 && dfly2_qsa_layer_slot(d, 27) == 1 &&
          dfly2_qsa_layer_slot(d, 31) == 2 && dfly2_qsa_layer_slot(d, 35) == 3 &&
          dfly2_qsa_layer_slot(d, 39) == 4 && dfly2_qsa_layer_slot(d, 19) == -1 &&
          dfly2_qsa_layer_slot(d, 0) == -1,
          "QSA layer slot mapping 23/27/31/35/39 -> 0..4, others -> -1");

    // Independently derived component byte accounting (256B-aligned per allocation, 0 B persistent drafter KV):
    //   1. Weights (73 tensors: 43 BF16 matrices + 30 FP32 vectors): 763,515,136 B (728.14 MiB)
    //   2. Per-slot committed tap (hidden[E] + sel[5][2051]):        49,408 B / slot
    //   3. Verifier transient sel tap ([5][max_t][2051] int32):      328,192 B (c1) / 1,312,768 B (c4) / 2,625,280 B (c8)
    //   4. Shared runner scratch (38 device buffers in Runner::init): 3,037,440 B (2.90 MiB)
    //   5. Allocator margin:                                         2,097,152 B (2.00 MiB)
    auto a256 = [](uint64_t b) -> uint64_t {
        const uint64_t n = b < 16ull ? 16ull : b;
        return (n + 255ull) & ~255ull;
    };
    uint64_t exp_weights = 0;
    for (const auto& sp : dfly2_qsa_specs(d)) exp_weights += a256(sp.dev_bytes());
    const uint64_t exp_slot_tap = a256((uint64_t) d.E * 4ull) + a256((uint64_t) d.layers * (uint64_t) d.topk_cap * 4ull);
    const uint64_t S = (uint64_t) d.block_size, E = (uint64_t) d.E, F = (uint64_t) d.ffn, C = (uint64_t) d.hc_ffn;
    const uint64_t Q = (uint64_t) d.heads * (uint64_t) d.head_dim;
    const uint64_t KV = (uint64_t) d.kv_heads * (uint64_t) d.head_dim;
    const uint64_t exp_runner =
        2ull * a256(E * 4ull) + 7ull * a256(S * E * 4ull) + a256(S * 2ull * Q * 4ull) +
        3ull * a256(S * Q * 4ull) + 4ull * a256(S * KV * 4ull) + 3ull * a256(S * F * 4ull) +
        a256(2ull * E * 4ull) + 6ull * a256(E * 4ull) + 3ull * a256(C * 4ull) + 2ull * a256(Q * 4ull) +
        a256((uint64_t) basalt::kernels::dfly2_qsa_attn_scratch_floats(d.heads, d.head_dim) * 4ull) +
        a256((E / 32ull) * 36ull) + a256((uint64_t) d.vocab * 4ull) +
        a256(S * (uint64_t) d.heads * 4ull) + 2ull * a256(4ull);
    const uint64_t exp_margin = 2ull << 20;
    const uint64_t exp_ver_c1 = a256((uint64_t) d.layers * 8ull * (uint64_t) d.topk_cap * 4ull);
    const uint64_t exp_ver_c4 = a256((uint64_t) d.layers * 32ull * (uint64_t) d.topk_cap * 4ull);
    const uint64_t exp_ver_c8 = a256((uint64_t) d.layers * 64ull * (uint64_t) d.topk_cap * 4ull);

    check(exp_weights == 763515136ull, "73 aligned device weight tensors == 763,515,136 B (728.14 MiB)");
    check(exp_slot_tap == 49408ull, "per-slot aligned tap == 49,408 B (0 B persistent drafter KV)");
    check(exp_runner == 3037440ull, "38 aligned runner scratch buffers == 3,037,440 B (2.90 MiB)");

    const uint64_t b_c1 = dfly2_qsa_plan_bytes(d, 1, 8);
    const uint64_t b_c4 = dfly2_qsa_plan_bytes(d, 4, 32);
    const uint64_t b_c8 = dfly2_qsa_plan_bytes(d, 8, 64);
    check(dfly2_qsa_plan_bytes(d, 1, 8, true) - b_c1 == 158924800ull &&
          dfly2_qsa_plan_bytes(d, 8, 64, true) - b_c8 == 158924800ull,
          "Q8 screen charged once per runner across slots");
    const DflyQsaNvfp4Config lm_cfg{true, true};
    const uint64_t lm_bytes = a256(uint64_t(d.vocab) * E * 9ull / 16ull + sizeof(float));
    check(dfly2_qsa_plan_bytes(d, 1, 8, lm_cfg, false, true) - dfly2_qsa_plan_bytes(d, 1, 8, lm_cfg) == lm_bytes &&
          dfly2_qsa_plan_bytes(d, 8, 64, lm_cfg, false, true) - dfly2_qsa_plan_bytes(d, 8, 64, lm_cfg) == lm_bytes,
          "NVFP4 LM head planes plus one scale charged once across slots");
    const uint64_t q4_bytes = a256(uint64_t(d.vocab) * (E / 32) * 18ull);
    check(dfly2_qsa_plan_bytes(d, 1, 8, lm_cfg, false, false, true) -
          dfly2_qsa_plan_bytes(d, 1, 8, lm_cfg) == q4_bytes, "Q4_0 LM head packed bytes");
    bool q4_ok = true;
    for (int peak = -128; peak <= 127; ++peak) {
        const int mag = std::abs(peak);
        for (int x = -mag; x <= mag && x < 128; ++x) {
            uint8_t src[34] = {0, 0x3c}, dst[18]{}; // Q8_0 unit scale
            src[2] = uint8_t(peak);
            src[3] = uint8_t(x);
            src[19] = uint8_t(x == -128 ? 0 : -x);
            basalt::kernels::dfly2_q4_block(src, dst);
            const float scale = basalt::kernels::f32_from_f16(dst[0] | (dst[1] << 8));
            q4_ok &= scale == -peak / 8.0f;
            for (int t = 0; t < 32; ++t) {
                const int v = int8_t(src[t + 2]);
                const int expected = peak ? std::min(15, int(std::floor(8.5 - 8.0 * v / peak))) : 8;
                const int got = (dst[2 + t % 16] >> (4 * (t / 16))) & 15;
                q4_ok &= got == expected;
            }
        }
    }
    check(q4_ok, "Q4_0 codes, signed scale, ties, zeros and nibble order for all signed Q8 peaks");
    check(b_c1 == exp_weights + 1ull * exp_slot_tap + exp_ver_c1 + exp_runner + exp_margin && b_c1 == 769027328ull,
          "c=1 plan_bytes == exact independent sum 769,027,328 B (733.40 MiB)");
    check(b_c4 == exp_weights + 4ull * exp_slot_tap + exp_ver_c4 + exp_runner + exp_margin && b_c4 == 770160128ull,
          "c=4 plan_bytes == exact independent sum 770,160,128 B (734.48 MiB)");
    check(b_c8 == exp_weights + 8ull * exp_slot_tap + exp_ver_c8 + exp_runner + exp_margin && b_c8 == 771670272ull,
          "c=8 plan_bytes == exact independent sum 771,670,272 B (735.92 MiB)");
    check(b_c4 - b_c1 == 1132800ull && b_c8 - b_c1 == 2642944ull,
          "c=1->4 (+1.08 MiB) and c=1->8 (+2.52 MiB) deltas match slot taps + verify sel taps exactly");

    // Component omission guards: varying hc_ffn, vocab, slots, or max_t must move plan_bytes by exact deltas.
    {
        DflyQsaDims d2 = d;
        d2.hc_ffn = d.hc_ffn + 256;
        const uint64_t w_delta = (uint64_t) (2 * d.E + 2 * d.E + d.E) * 256ull * 2ull;  // gate/up/down BF16
        const uint64_t r_delta = 3ull * 256ull * 4ull;                                  // hc_g/hc_u/hc_swi FP32
        check(dfly2_qsa_plan_bytes(d2, 1, 8) - b_c1 == w_delta + r_delta,
              "plan_bytes accounts for hc_ffn weights and runner scratch (no omission)");
    }
    {
        DflyQsaDims d2 = d;
        d2.vocab = d.vocab + 1024;
        check(dfly2_qsa_plan_bytes(d2, 1, 8) - b_c1 == 1024ull * 4ull,
              "plan_bytes accounts for head_logits vocab size (no omission)");
    }
    check(dfly2_qsa_plan_bytes(d, 2, 8) - b_c1 == exp_slot_tap,
          "adding 1 batch slot at fixed max_t adds exactly 1 slot_tap (49,408 B, 0 B drafter KV)");

    // B8 7-proposal loop without D0c clip
    const float mock_confs[7] = {0.9f, 0.8f, 0.4f, 0.7f, 0.3f, 0.6f, 0.2f};
    int head_calls = 0;
    int32_t ids[7] = {};
    float confs[7] = {};
    int made = 0;
    bool ok = dfly2_qsa_draft_loop(
        7, 100, 0.0f,
        [&](int j, int32_t prev, float& c) {
            if (j == 0 && prev != 100) return false;
            c = mock_confs[j];
            return true;
        },
        [&](int j, int32_t& tok) {
            ++head_calls;
            tok = 200 + j;
            return true;
        },
        ids, confs, made);
    check(ok && made == 7 && head_calls == 7 && ids[0] == 200 && ids[6] == 206,
          "B8 loop with conf_clip=0.0 produces all 7 proposals");

    // B8 loop with D0c clip=0.5 stops BEFORE head call at j=2 (conf=0.4 < 0.5)
    head_calls = 0;
    made = 0;
    ok = dfly2_qsa_draft_loop(
        7, 100, 0.5f,
        [&](int j, int32_t, float& c) { c = mock_confs[j]; return true; },
        [&](int j, int32_t& tok) { ++head_calls; tok = 300 + j; return true; },
        ids, confs, made);
    check(ok && made == 2 && head_calls == 2 && ids[0] == 300 && ids[1] == 301,
          "D0c clip=0.5 clips at j=2 BEFORE head scoring (2 proposals, 2 head calls)");

    // D0c clip above slot 0 produces 0 proposals and 0 head calls
    head_calls = 0;
    made = -1;
    ok = dfly2_qsa_draft_loop(
        7, 100, 0.95f,
        [&](int j, int32_t, float& c) { c = mock_confs[j]; return true; },
        [&](int j, int32_t& tok) { ++head_calls; tok = 400 + j; return true; },
        ids, confs, made);
    check(ok && made == 0 && head_calls == 0,
          "D0c clip=0.95 clips at j=0 with 0 head calls");
}

void test_parity_prefill_proof() {
    using basalt::program::serve::format_parity_prefill_payload;
    using basalt::program::serve::parity_prefill_proof_enabled;
    using basalt::program::serve::parity_prefill_token_ids_sha256;

    // Default off & all 4 combinations of (--parity-logits, --parity-prefill-proof)
    check(!parity_prefill_proof_enabled("", false),
          "parity-prefill proof defaults OFF when both --parity-logits and --parity-prefill-proof are unset");
    check(parity_prefill_proof_enabled("", true),
          "parity-prefill proof enables via --parity-prefill-proof alone (no BPLT logits)");
    check(parity_prefill_proof_enabled("/tmp/out.bplt", false),
          "parity-prefill proof enables via --parity-logits alone");
    check(parity_prefill_proof_enabled("/tmp/out.bplt", true),
          "parity-prefill proof enables via both flags combined (single OR gate, emits once)");

    // Empty / null input returns empty digest (fail-safe, never crashes)
    check(parity_prefill_token_ids_sha256(nullptr, 0).empty(), "parity-prefill SHA256 rejects null/empty");
    const int32_t single0[1] = {0};
    const int32_t seq123[3] = {1, 2, 3};
    const int32_t qwen4[4] = {151644, 8948, 198, 248077};
    const int32_t mut_first[4] = {151645, 8948, 198, 248077};
    const int32_t mut_mid[4] = {151644, 8949, 198, 248077};
    const int32_t mut_last[4] = {151644, 8948, 198, 248078};
    const int32_t swapped[4] = {151644, 198, 8948, 248077};

    // Known-answer SHA-256 vectors (comma-joined decimal, no trailing comma, no newline)
    const std::string h0 = parity_prefill_token_ids_sha256(single0, 1);
    const std::string h123 = parity_prefill_token_ids_sha256(seq123, 3);
    const std::string hq = parity_prefill_token_ids_sha256(qwen4, 4);
    check(h0 == "5feceb66ffc86f38d952786c6d696c79c2dbc239dd4e91b46729d73a27fb57e9",
          "parity-prefill SHA256 known-answer [0]");
    check(h123 == "8a6ae15122001229edb8866f56e342af12ae8187203c3e3b33931743e7c0c48d",
          "parity-prefill SHA256 known-answer [1,2,3] (no trailing comma/newline)");
    check(hq == "968246b90604a77b720b9dc8e206efe3f43f3cd2a037be2df19117cb90f47564",
          "parity-prefill SHA256 known-answer [151644,8948,198,248077]");

    // Same-length mutation & permutation sensitivity
    const std::string hmf = parity_prefill_token_ids_sha256(mut_first, 4);
    const std::string hmm = parity_prefill_token_ids_sha256(mut_mid, 4);
    const std::string hml = parity_prefill_token_ids_sha256(mut_last, 4);
    const std::string hsw = parity_prefill_token_ids_sha256(swapped, 4);
    check(hmf == "6e2582d5123c6332e755916ef8eb3af2f49d8468a2f6855e29380bb9b4d3a365" && hmf != hq,
          "parity-prefill SHA256 detects same-length first-token mutation");
    check(hmm == "10a457b89feaa9e75799cf8ff58e4747a5ac0bacbda8207ead89c590ad12bb2a" && hmm != hq,
          "parity-prefill SHA256 detects same-length middle-token mutation");
    check(hml == "37001b93d72f5b787e7b4c82e885109ac05bf235c721a51ae6561ab5704e36bb" && hml != hq,
          "parity-prefill SHA256 detects same-length last-token mutation");
    check(hsw == "966c34bd68a6bf1c609e8e8f1b79d50579bab997918ef8a439b3f3a076170d59" && hsw != hq,
          "parity-prefill SHA256 detects same-length adjacent swap");

    // Exact INFO line rendering across c=1 (slot=0), c=4 (slots 0..3), c=8 (slots 0..7); never leaks raw IDs
    const std::string solo_line = basalt::log::line(
        basalt::log::Level::info, "INFO basalt parity-prefill", format_parity_prefill_payload(-1, 4, hq));
    check(solo_line == "INFO basalt parity-prefill: slot=0 n_prompt=4 prefill_token_ids_sha256=" + hq,
          "c=1 solo slot=-1 normalizes to slot=0 with exact INFO basalt parity-prefill format");
    check(solo_line.find("151644") == std::string::npos && solo_line.find("248077") == std::string::npos,
          "parity-prefill INFO line never logs raw token IDs");

    bool slots_ok = true;
    for (int s = 0; s < 8; ++s) {
        const std::string line = basalt::log::line(
            basalt::log::Level::info, "INFO basalt parity-prefill", format_parity_prefill_payload(s, 1024 + s, hq));
        const std::string want = "INFO basalt parity-prefill: slot=" + std::to_string(s) +
                                 " n_prompt=" + std::to_string(1024 + s) +
                                 " prefill_token_ids_sha256=" + hq;
        if (line != want) slots_ok = false;
    }
    check(slots_ok, "c=4 and c=8 slots 0..7 format exact INFO basalt parity-prefill lines");
}

void test_trunk_dispatch_and_fallback_accounting() {
    using basalt::kernels::DflyQsaKvView;
    using basalt::kernels::DflyQsaTrunkDispatch;
    using basalt::kernels::dfly2_qsa_classify_trunk_dispatch;
    using basalt::kernels::dfly2_qsa_trunk_opt_inputs_aligned;
    using basalt::kernels::dfly2_qsa_trunk_opt_scratch_floats;
    using basalt::kernels::dfly2_qsa_trunk_opt_scratch_stride;
    using basalt::kernels::kDflyQsaTrunkOptScratchStride;
    using basalt::kernels::kDflyQsaTrunkOptSplits;

    const int stride = dfly2_qsa_trunk_opt_scratch_stride(256);
    check(stride == 260 && stride == kDflyQsaTrunkOptScratchStride && ((stride * 4) % 16) == 0,
          "trunk opt scratch stride == 260 floats (1,040 B, 16-byte aligned for float4)");
    const int64_t need = dfly2_qsa_trunk_opt_scratch_floats(8, 16, 256);
    check(need == 232960ll && need <= 248320ll,
          "trunk opt scratch need == 232,960 floats (fits inside head_logits_[248320])");

    // Exhaustive alignment regression: every split slot (even and odd, 0..895) x 32 lanes x 2 float4 stores
    // must land on 16-byte boundaries and remain strictly inside the 232,960-float scratch bound.
    bool all_slots_aligned = true;
    constexpr int kSlots = 8 * 16 * kDflyQsaTrunkOptSplits;
    for (int idx = 0; idx < kSlots; ++idx) {
        const size_t base_elem = (size_t) idx * (size_t) kDflyQsaTrunkOptScratchStride;
        for (int lane = 0; lane < 32; ++lane) {
            const size_t e0 = base_elem + (size_t) lane * 8u;
            const size_t e1 = e0 + 4u;
            if (((e0 * sizeof(float)) % 16u) != 0u || ((e1 * sizeof(float)) % 16u) != 0u ||
                e1 + 4u > (size_t) need) {
                all_slots_aligned = false;
            }
        }
        if (base_elem + 257u >= (size_t) need) all_slots_aligned = false;
    }
    check(all_slots_aligned, "all 896 split slots x 32 lanes x 2 float4 stores are 16-byte aligned and in-bounds");

    alignas(16) float aligned_buf[8] = {};
    const void* aligned_ptr = aligned_buf;

    const int64_t head_need = dfly2_qsa_trunk_opt_scratch_floats(1, 16, 256, true);
    check(head_need == 199680 && head_need <= 248320, "48 causal splits fit the idle LM buffer");
    auto causal = [&](int n, int ctx, int64_t cap) {
        return dfly2_qsa_classify_trunk_dispatch(true, n, ctx, 16, 2, 256, aligned_ptr, cap, true);
    };
    check(causal(1, 2051, head_need) == DflyQsaTrunkDispatch::OptSplitK &&
          causal(1, 1, head_need) == DflyQsaTrunkDispatch::OptSplitK, "causal single query dispatch");
    check(causal(1, 2051, head_need - 1) == DflyQsaTrunkDispatch::FallbackShortScratch &&
          causal(1, 0, head_need) == DflyQsaTrunkDispatch::FallbackEmptyCtx &&
          causal(2, 2051, head_need) == DflyQsaTrunkDispatch::FallbackSmallNq,
          "causal guard rejects undersized scratch, empty context and multiple rows");

    // All 8 exact host dispatch outcomes
    check(dfly2_qsa_classify_trunk_dispatch(false, 8, 2051, 16, 2, 256, aligned_ptr, 248320) == DflyQsaTrunkDispatch::ControlBlock,
          "opt=false classifies as ControlBlock");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_ptr, 248320) == DflyQsaTrunkDispatch::OptSplitK,
          "opt=true with aligned valid scratch (248320 >= 232960) classifies as OptSplitK");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_ptr, need) == DflyQsaTrunkDispatch::OptSplitK,
          "opt=true at exact 232,960 boundary classifies as OptSplitK");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, nullptr, 248320) == DflyQsaTrunkDispatch::FallbackNullScratch,
          "opt=true with null scratch classifies as FallbackNullScratch");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_buf + 1, 248320) == DflyQsaTrunkDispatch::FallbackUnalignedScratch &&
              dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_buf + 2, 248320) == DflyQsaTrunkDispatch::FallbackUnalignedScratch &&
              dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_buf + 3, 248320) == DflyQsaTrunkDispatch::FallbackUnalignedScratch,
          "opt=true with +4B/+8B/+12B misaligned scratch classifies as FallbackUnalignedScratch");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 16, 2, 256, aligned_ptr, need - 1) == DflyQsaTrunkDispatch::FallbackShortScratch,
          "opt=true with short scratch (232,959) classifies as FallbackShortScratch");
    check(dfly2_qsa_classify_trunk_dispatch(true, 1, 2051, 16, 2, 256, aligned_ptr, 248320) == DflyQsaTrunkDispatch::FallbackSmallNq,
          "opt=true with n_q=1 classifies as FallbackSmallNq");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 0, 16, 2, 256, aligned_ptr, 248320) == DflyQsaTrunkDispatch::FallbackEmptyCtx,
          "opt=true with n_ctx=0 classifies as FallbackEmptyCtx");
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 2051, 6, 2, 256, aligned_ptr, 248320) == DflyQsaTrunkDispatch::FallbackHeadGroup,
          "opt=true with G=3 (not div by 4) classifies as FallbackHeadGroup");

    // Input vector alignment helper checks for FP16 and INT8 KV views
    alignas(16) uint16_t aligned_u16[16] = {};
    alignas(16) int8_t aligned_i8[32] = {};
    DflyQsaKvView fp16_kv{};
    fp16_kv.kv_int8 = false;
    fp16_kv.k_pool = aligned_u16;
    fp16_kv.v_pool = aligned_u16;
    check(dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf, fp16_kv, aligned_buf, aligned_buf, aligned_buf),
          "FP16 inputs_aligned accepts 16B-aligned q/k_loc/v_loc/scratch/k_pool/v_pool");
    check(!dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf + 1, fp16_kv, aligned_buf, aligned_buf, aligned_buf) &&
              !dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf, fp16_kv, aligned_buf, aligned_buf, aligned_buf + 2),
          "FP16 inputs_aligned rejects misaligned q or scratch");
    fp16_kv.k_pool = aligned_u16 + 1;
    check(!dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf, fp16_kv, aligned_buf, aligned_buf, aligned_buf),
          "FP16 inputs_aligned rejects misaligned k_pool");

    DflyQsaKvView int8_kv{};
    int8_kv.kv_int8 = true;
    int8_kv.k_q = aligned_i8;
    int8_kv.v_q = aligned_i8;
    int8_kv.k_scale = aligned_u16;
    int8_kv.v_scale = aligned_u16 + 4;  // +8B: valid 8B alignment for uint2
    check(dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf, int8_kv, aligned_buf, aligned_buf, aligned_buf),
          "INT8 inputs_aligned accepts 16B k_q/v_q and 8B k_scale/v_scale");
    int8_kv.k_scale = aligned_u16 + 1;  // +2B: misaligned for uint2
    check(!dfly2_qsa_trunk_opt_inputs_aligned(aligned_buf, int8_kv, aligned_buf, aligned_buf, aligned_buf),
          "INT8 inputs_aligned rejects non-8B-aligned k_scale");

    // 52 draft windows x 5 layers = 260 calls: control arm proof
    DflyQsaTrunkStats ctrl{};
    for (int w = 0; w < 52; ++w) {
        ++ctrl.draft_windows;
        for (int l = 0; l < kDflyQsaLayers; ++l) ctrl.record(DflyQsaTrunkDispatch::ControlBlock);
    }
    check(ctrl.draft_windows == 52 && ctrl.total_calls() == 260 && ctrl.control_calls == 260 &&
          ctrl.opt_calls == 0 && ctrl.fallback_calls == 0,
          "control stats: 52 windows -> 260 control, 0 opt, 0 fallback");
    const std::string ctrl_line = dfly2_qsa_format_trunk_dispatch_line("turn_done", 1, false, ctrl);
    check(ctrl_line.find("DFLY2_TRUNK_DISPATCH ") == 0 &&
          ctrl_line.find("\"opt_flag\":false") != std::string::npos &&
          ctrl_line.find("\"control_calls\":260") != std::string::npos &&
          ctrl_line.find("\"opt_calls\":0") != std::string::npos &&
          ctrl_line.find("\"fallback_calls\":0") != std::string::npos &&
          ctrl_line.find("\"calls_per_window\":5.0000") != std::string::npos,
          "control DFLY2_TRUNK_DISPATCH line matches exact parseable schema");

    // 52 draft windows x 5 layers = 260 calls: opt arm proof
    DflyQsaTrunkStats opt{};
    for (int w = 0; w < 52; ++w) {
        ++opt.draft_windows;
        for (int l = 0; l < kDflyQsaLayers; ++l) opt.record(DflyQsaTrunkDispatch::OptSplitK);
    }
    const std::string opt_line = dfly2_qsa_format_trunk_dispatch_line("shutdown", 0, true, opt);
    check(opt_line.find("\"scope\":\"shutdown\"") != std::string::npos &&
          opt_line.find("\"opt_flag\":true") != std::string::npos &&
          opt_line.find("\"control_calls\":0") != std::string::npos &&
          opt_line.find("\"opt_calls\":260") != std::string::npos &&
          opt_line.find("\"fallback_calls\":0") != std::string::npos,
          "opt DFLY2_TRUNK_DISPATCH line matches exact parseable schema");

    // Null + short + unaligned scratch fallback accounting proof
    DflyQsaTrunkStats fb{};
    fb.draft_windows = 1;
    fb.record(DflyQsaTrunkDispatch::FallbackNullScratch);
    fb.record(DflyQsaTrunkDispatch::FallbackShortScratch);
    fb.record(DflyQsaTrunkDispatch::FallbackUnalignedScratch);
    fb.record(DflyQsaTrunkDispatch::FallbackEmptyCtx);
    fb.record(DflyQsaTrunkDispatch::OptSplitK);
    check(fb.total_calls() == 5 && fb.opt_calls == 1 && fb.fallback_calls == 4 &&
          fb.fb_null_scratch == 1 && fb.fb_short_scratch == 1 && fb.fb_unaligned_scratch == 1 && fb.fb_empty_ctx == 1,
          "fallback stats count null/short/unaligned scratch and empty_ctx separately");
    const std::string fb_line = dfly2_qsa_format_trunk_dispatch_line("turn_done", 2, true, fb);
    check(fb_line.find("\"fallback_calls\":4") != std::string::npos &&
          fb_line.find("\"null_scratch\":1") != std::string::npos &&
          fb_line.find("\"short_scratch\":1") != std::string::npos &&
          fb_line.find("\"unaligned_scratch\":1") != std::string::npos &&
          fb_line.find("\"empty_ctx\":1") != std::string::npos,
          "fallback reasons serialized in DFLY2_TRUNK_DISPATCH JSON");
}

void test_nvfp4_packing_accounting_and_dispatch() {
    DflyQsaDims d;

    // 1. Separate NVFP4 controls default on and toggle independently to off via =0
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_trunk");
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_head");
    const DflyQsaNvfp4Config def_cfg = dfly2_qsa_nvfp4_config_from_exp();
    check(def_cfg.trunk && def_cfg.head && def_cfg.any(),
          "dfly2_nvfp4_trunk and dfly2_nvfp4_head default on");

    basalt::core::diagnostics().exp["dfly2_nvfp4_trunk"] = 0.0;
    const DflyQsaNvfp4Config hd_only_exp = dfly2_qsa_nvfp4_config_from_exp();
    check(!hd_only_exp.trunk && hd_only_exp.head && hd_only_exp.any(),
          "dfly2_nvfp4_trunk disables independently via =0");

    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_trunk");
    basalt::core::diagnostics().exp["dfly2_nvfp4_head"] = 0.0;
    const DflyQsaNvfp4Config tr_only_exp = dfly2_qsa_nvfp4_config_from_exp();
    check(tr_only_exp.trunk && !tr_only_exp.head && tr_only_exp.any(),
          "dfly2_nvfp4_head disables independently via =0");

    basalt::core::diagnostics().exp["dfly2_nvfp4_trunk"] = 0.0;
    const DflyQsaNvfp4Config both_off_exp = dfly2_qsa_nvfp4_config_from_exp();
    check(!both_off_exp.trunk && !both_off_exp.head && !both_off_exp.any(),
          "both dfly2_nvfp4_trunk and dfly2_nvfp4_head disable together via =0");
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_trunk");
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_head");

    // 1b. Default Q8_0 screen, 98,304 vocab shortlist, and regime-gated adaptive policy
    basalt::core::diagnostics().exp.erase("dfly2_q80_screen");
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_lm_head");
    basalt::core::diagnostics().exp.erase("dfly2_q4_lm_head");
    basalt::core::diagnostics().exp.erase("dfly2_lm_rows");
    check(dfly2_qsa_default_q80_screen(), "dfly2_q80_screen defaults on when no other draft LM head is requested");
    basalt::core::diagnostics().exp["dfly2_nvfp4_lm_head"] = 1.0;
    check(!dfly2_qsa_default_q80_screen(), "dfly2_q80_screen yields automatically when dfly2_nvfp4_lm_head=1");
    basalt::core::diagnostics().exp.erase("dfly2_nvfp4_lm_head");
    basalt::core::diagnostics().exp["dfly2_q80_screen"] = 0.0;
    check(!dfly2_qsa_default_q80_screen(), "dfly2_q80_screen disables explicitly via =0");
    basalt::core::diagnostics().exp.erase("dfly2_q80_screen");

    check(dfly2_qsa_default_lm_rows(248320) == 98304, "dfly2_lm_rows defaults to 98304 on 248320 vocab");
    check(dfly2_qsa_default_lm_rows(65536) == 65536, "dfly2_lm_rows preserves smaller vocabularies");
    basalt::core::diagnostics().exp["dfly2_lm_rows"] = 0.0;
    check(dfly2_qsa_default_lm_rows(248320) == 248320, "dfly2_lm_rows=0 explicitly restores full vocab");
    basalt::core::diagnostics().exp["dfly2_lm_rows"] = 65536.0;
    check(dfly2_qsa_default_lm_rows(248320) == 65536, "dfly2_lm_rows=65536 honors explicit override");
    basalt::core::diagnostics().exp.erase("dfly2_lm_rows");

    const DflyQsaRegimeDecision r_c1_lo_short = dfly2_qsa_regime_policy(1, 8192, 2.1f, 5);
    const DflyQsaRegimeDecision r_c1_lo_long  = dfly2_qsa_regime_policy(1, 32768, 2.1f, 5);
    const DflyQsaRegimeDecision r_c1_hi_long  = dfly2_qsa_regime_policy(1, 29200, 5.2f, 5);
    const DflyQsaRegimeDecision r_c4_lo       = dfly2_qsa_regime_policy(4, 8192, 1.9f, 5);
    const DflyQsaRegimeDecision r_c16_lo      = dfly2_qsa_regime_policy(16, 8192, 1.8f, 5);
    check(r_c1_lo_short.max_drafts == 7 && std::fabs(r_c1_lo_short.cum_clip - (-0.095f)) < 1e-5f,
          "regime c=1 low-tau short selects k=7 rc=0.095");
    check(r_c1_lo_long.max_drafts == 7 && std::fabs(r_c1_lo_long.cum_clip - (-0.135f)) < 1e-5f,
          "regime c=1 low-tau long (>=16K) selects k=7 rc=0.135");
    check(r_c1_hi_long.max_drafts == 7 && std::fabs(r_c1_hi_long.cum_clip - (-0.035f)) < 1e-5f,
          "regime c=1 high-tau retrieval relaxes to k=7 rc=0.035");
    check(r_c4_lo.max_drafts == 4 && std::fabs(r_c4_lo.cum_clip - (-0.14f)) < 1e-5f,
          "regime c=4 low-tau selects k=4 rc=0.14");
    check(r_c16_lo.max_drafts == 3 && std::fabs(r_c16_lo.cum_clip - (-0.14f)) < 1e-5f,
          "regime c>=8 low-tau selects k=3 rc=0.14");

    // Correlated prefix survival: slots 0..2 exact, deep tail (j >= 3, S_{j-1} >= 0.55) lifts strong prefixes monotonically.
    const float s0_hi = basalt::kernels::dfly2_qsa_corr_surv_step(1.0f, 0.9f, 0);
    const float s1_hi = basalt::kernels::dfly2_qsa_corr_surv_step(s0_hi, 0.9f, 1);
    const float s2_hi = basalt::kernels::dfly2_qsa_corr_surv_step(s1_hi, 0.8f, 2);
    const float s3_hi = basalt::kernels::dfly2_qsa_corr_surv_step(s2_hi, 0.6f, 3);
    const float exp_s2 = 0.9f * 0.9f * 0.8f;
    const float exp_s3 = exp_s2 * (0.6f + basalt::kernels::kDflyQsaCorrSurvAlpha * 0.4f * exp_s2);
    check(std::fabs(s0_hi - 0.9f) < 1e-6f && std::fabs(s1_hi - 0.81f) < 1e-6f &&
          std::fabs(s2_hi - exp_s2) < 1e-6f && std::fabs(s3_hi - exp_s3) < 1e-6f &&
          s3_hi <= s2_hi && s3_hi > exp_s2 * 0.6f,
          "correlated prefix survival preserves slots 0..2 exact and lifts high-survival deep tail (j>=3) monotonically");
    const float s0_lo = basalt::kernels::dfly2_qsa_corr_surv_step(1.0f, 0.4f, 0);
    const float s1_lo = basalt::kernels::dfly2_qsa_corr_surv_step(s0_lo, 0.5f, 1);
    const float s2_lo = basalt::kernels::dfly2_qsa_corr_surv_step(s1_lo, 0.5f, 2);
    const float s3_lo = basalt::kernels::dfly2_qsa_corr_surv_step(s2_lo, 0.5f, 3);
    check(std::fabs(s3_lo - (0.4f * 0.5f * 0.5f * 0.5f)) < 1e-6f,
          "correlated prefix survival keeps low-survival prefixes strictly unlifted (exact pruning)");

    // 2. Shape eligibility: nvfp4p::fits (rows%128==0, K%64==0) + wgemm NVFP4 chunk (K%256==0)
    check(dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.self_attn.q_proj.weight", {8192, 2048}, false, false}),
          "q_proj [8192,2048] is NVFP4 eligible");
    check(dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"hidden_correction.attention.k_in.weight", {512, 2048}, false, false}),
          "hc k_in [512,2048] is NVFP4 eligible");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.input_layernorm.weight", {2048}, true, true}),
          "1D RMSNorm is never NVFP4 eligible");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"confidence_head.proj.weight", {1, 2048}, true, false}),
          "confidence_head [1,2048] is never NVFP4 eligible");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"mtp_fusion.gate", {2048}, true, false}),
          "mtp_fusion.gate [2048] is never NVFP4 eligible");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.bad_rows.weight", {192, 2048}, false, false}),
          "rows not divisible by 128 rejected");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.bad_k64.weight", {256, 96}, false, false}),
          "K not divisible by 64 rejected");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.bad_k256.weight", {256, 192}, false, false}),
          "K divisible by 64 but not wgemm CH=256 rejected");
    check(!dfly2_qsa_nvfp4_shape_supported(DflyQsaSpec{"layers.0.bad_rank3.weight", {2, 256, 256}, false, false}),
          "rank-3 tensor rejected");

    // 3. Explicit packing + preservation accounting across all 4 opt-in combinations
    const DflyQsaNvfp4PackStats p_off = dfly2_qsa_plan_nvfp4_pack(d, {false, false});
    check(p_off.total_tensors == 73 && p_off.total_packed() == 0 && p_off.total_preserved() == 73 &&
          p_off.trunk_kept_bf16 == 36 && p_off.head_kept_bf16 == 7 &&
          p_off.preserved_norms == 27 && p_off.preserved_small == 3 && p_off.preserved_unsupported == 0 &&
          p_off.bf16_source_bytes == 0 && p_off.nvfp4_plane_bytes == 0 && p_off.nvfp4_scale_bytes == 0 &&
          p_off.transient_bf16_peak_bytes == 0 && p_off.saved_weight_bytes == 0 &&
          p_off.resident_weight_bytes == p_off.bf16_baseline_weight_bytes,
          "default off pack stats preserve all 73 tensors with zero NVFP4 bytes");

    const DflyQsaNvfp4PackStats p_tr = dfly2_qsa_plan_nvfp4_pack(d, {true, false});
    check(p_tr.total_tensors == 73 && p_tr.trunk_packed == 36 && p_tr.head_packed == 0 &&
          p_tr.trunk_kept_bf16 == 0 && p_tr.head_kept_bf16 == 7 &&
          p_tr.preserved_norms == 27 && p_tr.preserved_small == 3 && p_tr.preserved_unsupported == 0 &&
          p_tr.total_packed() + p_tr.total_preserved() == 73 &&
          p_tr.bf16_source_bytes == 666894336ull &&
          p_tr.nvfp4_plane_bytes == 187564032ull &&
          p_tr.nvfp4_scale_bytes == 36ull * 4ull &&
          p_tr.transient_bf16_peak_bytes == 33554432ull &&
          p_tr.saved_weight_bytes == (666894336ull - 187564032ull - 36ull * 4ull),
          "trunk-only NVFP4 packs exact 36 matrices (636 MiB -> 178.88 MiB), preserves 7 head + 30 FP32");

    const DflyQsaNvfp4PackStats p_hd = dfly2_qsa_plan_nvfp4_pack(d, {false, true});
    check(p_hd.total_tensors == 73 && p_hd.trunk_packed == 0 && p_hd.head_packed == 7 &&
          p_hd.trunk_kept_bf16 == 36 && p_hd.head_kept_bf16 == 0 &&
          p_hd.preserved_norms == 27 && p_hd.preserved_small == 3 && p_hd.preserved_unsupported == 0 &&
          p_hd.total_packed() + p_hd.total_preserved() == 73 &&
          p_hd.bf16_source_bytes == 96468992ull &&
          p_hd.nvfp4_plane_bytes == 27131904ull &&
          p_hd.nvfp4_scale_bytes == 7ull * 4ull &&
          p_hd.transient_bf16_peak_bytes == 33554432ull &&
          p_hd.saved_weight_bytes == (96468992ull - 27131904ull - 7ull * 4ull),
          "head-only NVFP4 packs exact 7 HC matrices (92 MiB -> 25.88 MiB), preserves 36 trunk + 30 FP32");

    const DflyQsaNvfp4PackStats p_both = dfly2_qsa_plan_nvfp4_pack(d, {true, true});
    check(p_both.total_tensors == 73 && p_both.trunk_packed == 36 && p_both.head_packed == 7 &&
          p_both.trunk_kept_bf16 == 0 && p_both.head_kept_bf16 == 0 &&
          p_both.preserved_norms == 27 && p_both.preserved_small == 3 && p_both.preserved_unsupported == 0 &&
          p_both.total_packed() == 43 && p_both.total_preserved() == 30 &&
          p_both.bf16_source_bytes == 763363328ull &&
          p_both.nvfp4_plane_bytes == 214695936ull &&
          p_both.nvfp4_scale_bytes == 43ull * 4ull &&
          p_both.transient_bf16_peak_bytes == 33554432ull &&
          p_both.saved_weight_bytes == (763363328ull - 214695936ull - 43ull * 4ull),
          "trunk+head NVFP4 packs all 43 linear matrices (728 MiB -> 204.75 MiB), preserves exact 30 FP32");

    // 4. Unsupported-shape synthetic dimensions are counted explicitly in preserved_unsupported
    DflyQsaDims d_odd = d;
    d_odd.hc_ffn = 192;   // 192 % 128 != 0 -> hc_gate/up/down fail nvfp4p::fits
    const DflyQsaNvfp4PackStats p_odd = dfly2_qsa_plan_nvfp4_pack(d_odd, {false, true});
    check(p_odd.head_packed == 4 && p_odd.preserved_unsupported == 3 &&
          p_odd.total_packed() + p_odd.total_preserved() == 73,
          "unsupported HC shape (hc_ffn=192) packs 4 fitting HC matrices and preserves 3 as unsupported");

    // 5. VRAM planning: default matches exact BF16 baseline, opt-in strictly reduces planned VRAM
    d_odd.hc_ffn = 384;  // gate/up fit individually, down is not a full K chunk
    d_odd.ffn = 6016;
    const auto mixed = dfly2_qsa_plan_nvfp4_pack(d_odd, {true, true});
    check(mixed.head_packed == 4 && mixed.trunk_packed == 21 && mixed.preserved_unsupported == 18,
          "partial SwiGLU groups preserve all three BF16 pointers per group");
    const uint64_t plan_base = dfly2_qsa_plan_bytes(d, 1, 8);
    check(dfly2_qsa_plan_bytes(d, 1, 8, {false, false}) == plan_base,
          "dfly2_qsa_plan_bytes(..., {false,false}) equals exact BF16 baseline");
    const uint64_t plan_tr = dfly2_qsa_plan_bytes(d, 1, 8, {true, false});
    const uint64_t plan_hd = dfly2_qsa_plan_bytes(d, 1, 8, {false, true});
    const uint64_t plan_both = dfly2_qsa_plan_bytes(d, 1, 8, {true, true});
    check(dfly2_qsa_plan_bytes(d, 1, 8, {true, true}, true) == plan_both + 158924800ull,
          "Q8 draft screen reserved on top of NVFP4 projections and wgemm scratch");
    check(plan_tr < plan_base && plan_hd < plan_base && plan_both < plan_tr && plan_both < plan_hd,
          "NVFP4 opt-in plans strictly reduce total planned VRAM vs BF16 baseline");

    // 6. Proof-of-dispatch JSON formatting (DFLY2_NVFP4_PACK + DFLY2_LINEAR_DISPATCH)
    DflyQsaNvfp4PackStats p_done = p_both;
    p_done.transient_bf16_freed_bytes = p_done.transient_bf16_peak_bytes;
    const std::string pack_line = dfly2_qsa_format_nvfp4_pack_line(p_done);
    check(pack_line.find("DFLY2_NVFP4_PACK {") == 0 &&
          pack_line.find("\"opt_trunk\":true,\"opt_head\":true") != std::string::npos &&
          pack_line.find("\"packed\":{\"total\":43,\"trunk\":36,\"head\":7}") != std::string::npos &&
          pack_line.find("\"preserved\":{\"total\":30,\"trunk_bf16\":0,\"head_bf16\":0,\"norms\":27,\"small\":3,\"unsupported\":0}") != std::string::npos &&
          pack_line.find("\"transient_bf16_freed\":33554432") != std::string::npos,
          "DFLY2_NVFP4_PACK JSON line serializes exact counts and freed transient bytes");

    DflyQsaLinearStats lstat{};
    lstat.draft_windows = 52;
    lstat.head_steps = 364;
    lstat.trunk_nvfp4_launches = 52 * 21;
    lstat.trunk_nvfp4_matrices = 52 * 36;
    lstat.head_nvfp4_launches = 52 + 364 * 4;
    lstat.head_nvfp4_matrices = 52 * 2 + 364 * 5;
    const std::string lin_line = dfly2_qsa_format_linear_dispatch_line("turn_done", 7, p_done, lstat);
    check(lin_line.find("DFLY2_LINEAR_DISPATCH {") == 0 &&
          lin_line.find("\"draft_windows\":52,\"head_steps\":364") != std::string::npos &&
          lin_line.find("\"trunk\":{\"nvfp4_launches\":1092,\"nvfp4_matrices\":1872,\"bf16_launches\":0,\"bf16_matrices\":0}") != std::string::npos &&
          lin_line.find("\"head\":{\"nvfp4_launches\":1508,\"nvfp4_matrices\":1924,\"bf16_launches\":0,\"bf16_matrices\":0}") != std::string::npos &&
          lin_line.find("\"fallback_bf16_matrices\":0") != std::string::npos,
          "DFLY2_LINEAR_DISPATCH JSON line serializes exact trunk/head NVFP4 launch & matrix counts");
}

void test_regime_policy_sm_aware() {
    // Solo regime: identical across narrow and wide SM counts (keeps proven expected-rate schedule).
    const auto c1_def = dfly2_qsa_regime_policy(1, 8192, 2.4f, 4);
    const auto c1_narrow = dfly2_qsa_regime_policy(1, 8192, 2.4f, 4, 82);
    const auto c1_wide = dfly2_qsa_regime_policy(1, 8192, 2.4f, 4, 188);
    check(c1_def.max_drafts == kDflyQsaDrafts && c1_narrow.max_drafts == kDflyQsaDrafts &&
          c1_wide.max_drafts == kDflyQsaDrafts &&
          std::fabs(c1_narrow.cum_clip - c1_def.cum_clip) < 1e-6f &&
          std::fabs(c1_wide.cum_clip - c1_def.cum_clip) < 1e-6f,
          "regime policy c=1 keeps identical max_drafts and cum_clip across SM counts");

    // Medium batch (c=4): preserves 4 drafts across narrow and wide SM counts.
    const auto c4_narrow = dfly2_qsa_regime_policy(4, 8192, 2.4f, 4, 82);
    const auto c4_wide = dfly2_qsa_regime_policy(4, 8192, 2.4f, 4, 188);
    check(c4_narrow.max_drafts == 4 && c4_wide.max_drafts == 4 &&
          std::fabs(c4_narrow.cum_clip - c4_wide.cum_clip) < 1e-6f,
          "regime policy c=4 preserves 4 drafts and matching cum_clip");

    // Large batch (c=8): narrow SM (<= 96) caps max_drafts to 2; wide SM (> 96) adapts by tau_ema.
    const auto c8_def = dfly2_qsa_regime_policy(8, 8192, 2.4f, 4);
    const auto c8_narrow = dfly2_qsa_regime_policy(8, 8192, 2.4f, 4, 82);
    const auto c8_boundary = dfly2_qsa_regime_policy(8, 8192, 2.4f, 4, 96);
    const auto c8_wide_mid = dfly2_qsa_regime_policy(8, 8192, 1.92f, 12, 188);
    const auto c8_wide_hi = dfly2_qsa_regime_policy(8, 8192, 2.08f, 12, 188);
    const auto c8_wide_lo = dfly2_qsa_regime_policy(8, 8193, 1.60f, 12, 188);
    const auto c8_wide_probe = dfly2_qsa_regime_policy(8, 8192, 1.60f, 12, 188);
    const auto c16_wide = dfly2_qsa_regime_policy(16, 8192, 1.82f, 12, 188);
    check(c8_def.max_drafts == 3 && c8_wide_mid.max_drafts == 3 &&
          c8_narrow.max_drafts == 2 && c8_boundary.max_drafts == 2 &&
          c8_wide_hi.max_drafts == 4 && c8_wide_lo.max_drafts == 0 &&
          c8_wide_probe.max_drafts == 2 && c16_wide.max_drafts == 3,
          "regime policy c=8 adapts on wide SM (>96: lo=0/probe2, mid=3, hi=4), caps narrow SM to 2, keeps c=16 at 3");
}

}  // namespace

int main() {
    using dfly2_test::valid_activation;
    check(valid_activation(1., 0x3f80, 0x3f80) && valid_activation(1.00390624, 0x3f80, 0x3f81) &&
          valid_activation(-1.00390624, 0xbf80, 0xbf81), "BF16 nearest cell and near-midpoint FP32 drift");
    check(!valid_activation(1., 0x3f80, 0x3f81) && !valid_activation(1.00390624, 0x3f80, 0x3f82) &&
          !valid_activation(1., 0x3f80, 0xbf80) && !valid_activation(1., 0x3f80, 0x7fc0) &&
          !valid_activation(std::numeric_limits<double>::infinity(), 0x7f80, 0x7f80),
          "BF16 activation rejects unreachable cells and nonfinite values");
    using dfly2_test::round_bf16;
    check(round_bf16(1.00390625) == 0x3f80 && round_bf16(1.01171875) == 0x3f82 &&
          round_bf16(-1.01171875) == 0xbf82, "BF16 ties round to even");
    for (double sign : {-1., 1.}) {
        const auto reachable = [sign](double x, double y) {
            return valid_activation(sign * x, round_bf16(sign * x), round_bf16(sign * y));
        };
        check(reachable(8.08963281e-7, 8.15838575e-7) && reachable(0.00015565234, 0.000157356262) &&
              reachable(6.90558343e-7, 6.96629286e-7) && reachable(5.2743189e-6, 5.36441803e-6) &&
              reachable(1.94676341e-6, 1.92224979e-6), "BF16 small activation cells within FP32 budget");
        check(reachable(0., 2e-5) && reachable(1e-6, -1e-6) && !reachable(0., 2.02e-5) &&
              !reachable(0., 3e-5) && !reachable(1e-6, -3e-5) && !reachable(0.00015565234, 0.00018),
              "BF16 absolute budget bounds both sides of zero");
    }
    check(!valid_activation(1., 0x3f81, 0x3f81) && !valid_activation(0., 0, 0xff80) &&
          !valid_activation(std::numeric_limits<double>::quiet_NaN(), 0, 0),
          "BF16 activation rejects incorrect nearest, infinity and NaN");
    alignas(128) float scratch[1] = {};
    using namespace basalt::kernels;
    check(dfly2_qsa_classify_trunk_dispatch(true, 8, 16, 16, 2, 256, scratch, 4096) ==
          DflyQsaTrunkDispatch::FallbackShortScratch &&
          dfly2_qsa_classify_trunk_dispatch(true, 8, 16, 16, 2, 256, scratch, DflyQsaDims{}.vocab) ==
          DflyQsaTrunkDispatch::OptSplitK, "NVFP4 fixture must use production logits scratch");
    test_schema_and_norm();
    test_header_validation();
    test_target_and_runtime_compat();
    test_layers_memory_and_loop();
    test_parity_prefill_proof();
    test_trunk_dispatch_and_fallback_accounting();
    test_nvfp4_packing_accounting_and_dispatch();
    test_regime_policy_sm_aware();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
