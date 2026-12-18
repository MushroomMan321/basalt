// src/models/nemochonk/gpu_parity_test.cpp - Live GPU unit parity tests against all 5 Tier A FP64/FP32 oracles.
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"
#include "models/nemochonk/kernels/gdp_rank3.hpp"
#include "models/nemochonk/kernels/latent_moe.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/wide_residual.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

namespace {

std::string g_tier_a_dir = "/home/lasse/Work/runs/nemochonk-95b-20261217/golden/tier_a";

template <typename T>
std::vector<T> load_bin(const std::string& rel) {
    const std::string path = g_tier_a_dir + "/" + rel;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "FATAL: cannot open oracle file %s\n", path.c_str());
        std::exit(1);
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz));
    return v;
}

float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = bf16_to_f32(v[i]);
    return out;
}

template <typename T>
T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "CUDA alloc/H2D failed\n");
        std::exit(1);
    }
    return d;
}

template <typename T>
std::vector<T> from_dev(const T* d, size_t n) {
    std::vector<T> h(n);
    if (cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "CUDA D2H failed\n");
        std::exit(1);
    }
    return h;
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
};

ErrStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    ErrStats s;
    double num = 0.0, den = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = got[i], r = ref[i];
        const double d = std::abs(g - r);
        if (d > s.max_abs) s.max_abs = d;
        num += (g - r) * (g - r);
        den += r * r;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    s.rel_l2 = std::sqrt(num) / (std::sqrt(den) + 1e-12);
    s.cos_sim = dot / (std::sqrt(ng) * std::sqrt(nr) + 1e-12);
    return s;
}

// Repack OCP MXFP4 (nibbles [rows, cols/2], scales [rows, cols/32]) into Basalt block_mxfp4 (17B / 32 elems)
std::vector<uint8_t> repack_ocp_to_block_mxfp4(const std::vector<uint8_t>& nibs,
                                               const std::vector<uint8_t>& scales,
                                               int rows, int cols) {
    const int nb = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 17u);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 17u;
            dst[0] = scales[static_cast<size_t>(r) * nb + b];
            const uint8_t* src = nibs.data() + static_cast<size_t>(r) * (cols / 2) + b * 16;
            // OCP stores pairs (2j, 2j+1) in byte j; ggml block_mxfp4 stores (j, j+16) in byte j!
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                vals[2 * j] = src[j] & 0x0Fu;
                vals[2 * j + 1] = (src[j] >> 4) & 0x0Fu;
            }
            for (int j = 0; j < 16; ++j) {
                dst[1 + j] = static_cast<uint8_t>((vals[j] & 0x0Fu) | ((vals[j + 16] & 0x0Fu) << 4));
            }
        }
    }
    return out;
}

// Pack E4M3 [N, K] + UE8M0 [N, K/32] into Basalt block_mxfp8 (132B / 128 elems: 4 UE8M0 + 128 E4M3)
std::vector<uint8_t> pack_block_mxfp8(const std::vector<uint8_t>& qw,
                                      const std::vector<uint8_t>& ew,
                                      int N, int K) {
    const int nb = K / 128;
    std::vector<uint8_t> out(static_cast<size_t>(N) * nb * 132u);
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 132u;
            std::memcpy(dst, ew.data() + static_cast<size_t>(r) * (K / 32) + b * 4, 4);
            std::memcpy(dst + 4, qw.data() + static_cast<size_t>(r) * K + b * 128, 128);
        }
    }
    return out;
}

bool test_wide_residual() {
    auto streams = load_bin<uint16_t>("wide_residual/streams.bin");
    auto update = load_bin<uint16_t>("wide_residual/update.bin");
    auto wl = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/write_logit.bin"));
    auto ret = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/retention_logit.bin"));
    auto rl1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/read_logit1.bin"));
    auto rl2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/read_logit2.bin"));
    auto nw1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/norm_w1.bin"));
    auto nw2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/norm_w2.bin"));
    auto ref_streams = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/new_streams.bin"));
    auto ref_n1 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/normed1.bin"));
    auto ref_n2 = bf16_vec_to_f32(load_bin<uint16_t>("wide_residual/normed2.bin"));
    auto ref_q1 = load_bin<uint8_t>("wide_residual/normed1_q_mxfp8.bin");
    auto ref_s1 = load_bin<uint8_t>("wide_residual/normed1_scale_ue8m0.bin");

    auto* d_streams = reinterpret_cast<__nv_bfloat16*>(to_dev(streams));
    auto* d_update = reinterpret_cast<__nv_bfloat16*>(to_dev(update));
    auto* d_wl = to_dev(wl);
    auto* d_ret = to_dev(ret);
    auto* d_rl1 = to_dev(rl1);
    auto* d_rl2 = to_dev(rl2);
    auto* d_nw1 = to_dev(nw1);
    auto* d_nw2 = to_dev(nw2);
    __nv_bfloat16 *d_o1 = nullptr, *d_o2 = nullptr;
    uint8_t *d_q1 = nullptr, *d_s1 = nullptr;
    cudaMalloc(&d_o1, 4 * 3072 * 2);
    cudaMalloc(&d_o2, 4 * 3072 * 2);
    cudaMalloc(&d_q1, 4 * 3072);
    cudaMalloc(&d_s1, 4 * 96);

    launch_wide_residual_write_dual_read(
        d_streams, d_update, nullptr, d_wl, d_ret, 0.1f,
        d_rl1, d_nw1, d_o1, d_q1, d_s1,
        d_rl2, d_nw2, d_o2, 4, 3072, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto got_s = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_streams), 4 * 9216));
    auto got_n1 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_o1), 4 * 3072));
    auto got_n2 = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_o2), 4 * 3072));
    auto got_q1 = from_dev(d_q1, 4 * 3072);
    auto got_s1 = from_dev(d_s1, 4 * 96);

    auto es = compare_f32(got_s, ref_streams);
    auto en1 = compare_f32(got_n1, ref_n1);
    auto en2 = compare_f32(got_n2, ref_n2);
    int s_diff = 0, q_diff = 0;
    for (size_t i = 0; i < ref_s1.size(); ++i) if (got_s1[i] != ref_s1[i]) ++s_diff;
    for (size_t i = 0; i < ref_q1.size(); ++i) if (got_q1[i] != ref_q1[i]) ++q_diff;

    std::printf("[wide_residual] streams rel=%.2e max=%.2e | n1 rel=%.2e | n2 rel=%.2e | scale_diff=%d/%zu fp8_diff=%d/%zu\n",
                es.rel_l2, es.max_abs, en1.rel_l2, en2.rel_l2, s_diff, ref_s1.size(), q_diff, ref_q1.size());

    cudaFree(d_streams); cudaFree(d_update); cudaFree(d_wl); cudaFree(d_ret);
    cudaFree(d_rl1); cudaFree(d_rl2); cudaFree(d_nw1); cudaFree(d_nw2);
    cudaFree(d_o1); cudaFree(d_o2); cudaFree(d_q1); cudaFree(d_s1);
    return es.rel_l2 < 1e-3 && en1.rel_l2 < 2e-3 && en2.rel_l2 < 2e-3 && s_diff == 0;
}

bool test_gdp_rank3() {
    constexpr int L = 17, W = 4, D_CONV = 16896, H = 24, K = 128, V = 64;
    auto conv_w = load_bin<uint16_t>("gdp_rank3/conv_w.bin");
    auto a_log = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/a_log.bin"));
    auto dt_bias = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/dt_bias.bin"));
    auto o_norm_w = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/o_norm_w.bin"));

    auto pack_qkv = [](const std::vector<uint16_t>& q, const std::vector<uint16_t>& k,
                       const std::vector<uint16_t>& v, int T) {
        std::vector<uint16_t> out(static_cast<size_t>(T) * D_CONV);
        for (int t = 0; t < T; ++t) {
            std::memcpy(out.data() + t * D_CONV, q.data() + t * 3072, 3072 * 2);
            std::memcpy(out.data() + t * D_CONV + 3072, k.data() + t * 9216, 9216 * 2);
            std::memcpy(out.data() + t * D_CONV + 12288, v.data() + t * 4608, 4608 * 2);
        }
        return out;
    };

    auto qkv_p = pack_qkv(load_bin<uint16_t>("gdp_rank3/q_prefill.bin"),
                          load_bin<uint16_t>("gdp_rank3/k_prefill.bin"),
                          load_bin<uint16_t>("gdp_rank3/v_prefill.bin"), L);
    auto z_p = load_bin<uint16_t>("gdp_rank3/z_prefill.bin");
    auto d_p = load_bin<uint16_t>("gdp_rank3/decay_prefill.bin");
    auto b_p = load_bin<uint16_t>("gdp_rank3/beta_prefill.bin");
    auto ref_out_p = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/out_prefill.bin"));
    auto ref_cstate_p = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/conv_state_after_prefill.bin"));
    auto ref_sstate_p = load_bin<float>("gdp_rank3/ssm_state_after_prefill.bin");

    auto qkv_w = pack_qkv(load_bin<uint16_t>("gdp_rank3/q_decode4.bin"),
                          load_bin<uint16_t>("gdp_rank3/k_decode4.bin"),
                          load_bin<uint16_t>("gdp_rank3/v_decode4.bin"), W);
    auto z_w = load_bin<uint16_t>("gdp_rank3/z_decode4.bin");
    auto d_w = load_bin<uint16_t>("gdp_rank3/decay_decode4.bin");
    auto b_w = load_bin<uint16_t>("gdp_rank3/beta_decode4.bin");
    auto ref_out_w = bf16_vec_to_f32(load_bin<uint16_t>("gdp_rank3/out_decode4.bin"));
    auto ref_slot0 = load_bin<float>("gdp_rank3/ssm_state_slot0.bin");
    auto ref_slot1 = load_bin<float>("gdp_rank3/ssm_state_slot1.bin");
    auto ref_slot3 = load_bin<float>("gdp_rank3/ssm_state_slot3.bin");

    auto* d_cw = reinterpret_cast<__nv_bfloat16*>(to_dev(conv_w));
    auto* d_al = to_dev(a_log);
    auto* d_dt = to_dev(dt_bias);
    auto* d_onw = to_dev(o_norm_w);
    auto* d_qkv_p = reinterpret_cast<__nv_bfloat16*>(to_dev(qkv_p));
    auto* d_zp = reinterpret_cast<__nv_bfloat16*>(to_dev(z_p));
    auto* d_dp = reinterpret_cast<__nv_bfloat16*>(to_dev(d_p));
    auto* d_bp = reinterpret_cast<__nv_bfloat16*>(to_dev(b_p));

    __nv_bfloat16 *d_cstate = nullptr, *d_csnap = nullptr, *d_silu = nullptr, *d_out = nullptr;
    float *d_sstate = nullptr, *d_ssnap = nullptr;
    cudaMalloc(&d_cstate, D_CONV * 3 * 2);
    cudaMalloc(&d_csnap, 4 * D_CONV * 3 * 2);
    cudaMalloc(&d_silu, L * D_CONV * 2);
    cudaMalloc(&d_out, L * H * V * 2);
    cudaMalloc(&d_sstate, H * V * K * sizeof(float));
    cudaMalloc(&d_ssnap, 4 * H * V * K * sizeof(float));
    cudaMemset(d_cstate, 0, D_CONV * 3 * 2);
    cudaMemset(d_sstate, 0, H * V * K * sizeof(float));

    launch_gdp_conv1d_silu(d_qkv_p, d_cw, d_cstate, nullptr, d_silu, L, D_CONV, nullptr);
    launch_gdp_rank3_step(d_silu, d_zp, d_dp, d_bp, d_al, d_dt, d_onw, d_sstate, nullptr, d_out, L, H, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto ep = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), L * H * V)), ref_out_p);
    auto ecs = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_cstate), D_CONV * 3)), ref_cstate_p);
    auto ess = compare_f32(from_dev(d_sstate, H * V * K), ref_sstate_p);

    // Decode window W=4 + rollback to slot 1
    auto* d_qkv_w = reinterpret_cast<__nv_bfloat16*>(to_dev(qkv_w));
    auto* d_zw = reinterpret_cast<__nv_bfloat16*>(to_dev(z_w));
    auto* d_dw = reinterpret_cast<__nv_bfloat16*>(to_dev(d_w));
    auto* d_bw = reinterpret_cast<__nv_bfloat16*>(to_dev(b_w));

    launch_gdp_conv1d_silu(d_qkv_w, d_cw, d_cstate, d_csnap, d_silu, W, D_CONV, nullptr);
    launch_gdp_rank3_step(d_silu, d_zw, d_dw, d_bw, d_al, d_dt, d_onw, d_sstate, d_ssnap, d_out, W, H, 1e-5f, nullptr);
    cudaDeviceSynchronize();

    auto ew = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), W * H * V)), ref_out_w);
    auto es0 = compare_f32(from_dev(d_ssnap, H * V * K), ref_slot0);
    auto es3 = compare_f32(from_dev(d_ssnap + 3 * H * V * K, H * V * K), ref_slot3);

    launch_gdp_rollback(d_ssnap, d_sstate, d_csnap, d_cstate, 1, H * V * K, D_CONV * 3, nullptr);
    cudaDeviceSynchronize();
    auto es1 = compare_f32(from_dev(d_sstate, H * V * K), ref_slot1);

    std::printf("[gdp_rank3] prefill out rel=%.2e conv rel=%.2e ssm rel=%.2e | dec4 out rel=%.2e s0=%.2e rb_s1=%.2e s3=%.2e\n",
                ep.rel_l2, ecs.rel_l2, ess.rel_l2, ew.rel_l2, es0.rel_l2, es1.rel_l2, es3.rel_l2);

    cudaFree(d_cw); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_onw);
    cudaFree(d_qkv_p); cudaFree(d_zp); cudaFree(d_dp); cudaFree(d_bp);
    cudaFree(d_qkv_w); cudaFree(d_zw); cudaFree(d_dw); cudaFree(d_bw);
    cudaFree(d_cstate); cudaFree(d_csnap); cudaFree(d_silu); cudaFree(d_out);
    cudaFree(d_sstate); cudaFree(d_ssnap);
    return ep.rel_l2 < 5e-3 && ecs.rel_l2 < 1e-5 && ess.rel_l2 < 1e-3 && ew.rel_l2 < 5e-3 && es1.rel_l2 < 1e-3;
}

bool test_dsa_sparse_mqa() {
    constexpr int T = 64, TOPK = 16;
    auto q_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/q_mqa.bin");
    auto k_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/k_mqa.bin");
    auto v_mqa = load_bin<uint16_t>("dsa_indexer_and_mqa/v_mqa.bin");
    auto q_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/q_idx.bin");
    auto k_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx.bin");
    auto w_idx = load_bin<uint16_t>("dsa_indexer_and_mqa/w_idx.bin");
    auto kn_w = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx_norm_w.bin"));
    auto kn_b = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/k_idx_norm_b.bin"));
    auto ref_out = bf16_vec_to_f32(load_bin<uint16_t>("dsa_indexer_and_mqa/out.bin"));
    auto ref_scores = load_bin<float>("dsa_indexer_and_mqa/scores.bin");
    auto ref_k132 = load_bin<uint8_t>("dsa_indexer_and_mqa/k_cache_132.bin");
    auto ref_kv528 = load_bin<uint8_t>("dsa_indexer_and_mqa/kv_cache_528.bin");

    std::vector<int32_t> slots(T), lens(T);
    for (int t = 0; t < T; ++t) { slots[t] = t; lens[t] = t + 1; }

    auto* d_qm = reinterpret_cast<__nv_bfloat16*>(to_dev(q_mqa));
    auto* d_km = reinterpret_cast<__nv_bfloat16*>(to_dev(k_mqa));
    auto* d_vm = reinterpret_cast<__nv_bfloat16*>(to_dev(v_mqa));
    auto* d_qi = reinterpret_cast<__nv_bfloat16*>(to_dev(q_idx));
    auto* d_ki = reinterpret_cast<__nv_bfloat16*>(to_dev(k_idx));
    auto* d_wi = reinterpret_cast<__nv_bfloat16*>(to_dev(w_idx));
    auto* d_knw = to_dev(kn_w);
    auto* d_knb = to_dev(kn_b);
    auto* d_slots = to_dev(slots);
    auto* d_lens = to_dev(lens);

    uint8_t *d_qfp8 = nullptr, *d_k132 = nullptr, *d_kv528 = nullptr;
    float *d_weff = nullptr, *d_scores = nullptr;
    int32_t* d_topk = nullptr;
    __nv_bfloat16* d_out = nullptr;
    cudaMalloc(&d_qfp8, T * 512);
    cudaMalloc(&d_weff, T * 4 * sizeof(float));
    cudaMalloc(&d_k132, T * 132);
    cudaMalloc(&d_kv528, T * 528);
    cudaMalloc(&d_scores, T * T * sizeof(float));
    cudaMalloc(&d_topk, T * TOPK * sizeof(int32_t));
    cudaMalloc(&d_out, T * 16 * 256 * 2);

    launch_dsa_kv_write_528(d_km, d_vm, d_slots, d_kv528, T, nullptr);
    launch_dsa_indexer_prep_cache(d_qi, d_ki, d_wi, d_knw, d_knb, d_slots, d_qfp8, d_weff, d_k132, T, 1e-6f, 1e-4f, nullptr);
    launch_dsa_indexer_score(d_qfp8, d_weff, d_k132, d_lens, d_scores, T, T, nullptr);
    launch_dsa_indexer_topk(d_scores, d_lens, d_topk, T, T, TOPK, nullptr);
    launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_topk, d_out, T, TOPK, nullptr);
    cudaDeviceSynchronize();

    auto got_k132 = from_dev(d_k132, T * 132);
    auto got_kv528 = from_dev(d_kv528, T * 528);
    auto got_scores = from_dev(d_scores, T * T);
    auto got_topk = from_dev(d_topk, T * TOPK);
    auto ref_topk = load_bin<int32_t>("dsa_indexer_and_mqa/topk_indices.bin");
    auto got_out = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), T * 16 * 256));

    // Verify top-k set optimality (exact score sum match, allowing arbitrary tie-breaking at 0.0)
    double topk_score_diff = 0.0;
    for (int t = 0; t < T; ++t) {
        double gsum = 0.0, rsum = 0.0;
        std::set<int32_t> seen;
        for (int k = 0; k < TOPK; ++k) {
            const int32_t gi = got_topk[t * TOPK + k];
            const int32_t ri = ref_topk[t * TOPK + k];
            if (gi >= 0) { seen.insert(gi); gsum += got_scores[t * T + gi]; }
            if (ri >= 0) { rsum += ref_scores[t * T + ri]; }
        }
        const int expected_valid = std::min(TOPK, t + 1);
        if (static_cast<int>(seen.size()) != expected_valid) topk_score_diff += 1e6;
        topk_score_diff = std::max(topk_score_diff, std::abs(gsum - rsum));
    }

    // Also evaluate dsa_sparse_mqa_attn using ref_topk (isolating tie-breaking from attention kernel precision)
    int32_t* d_ref_topk = to_dev(ref_topk);
    launch_dsa_sparse_mqa_attn(d_qm, d_kv528, d_ref_topk, d_out, T, TOPK, nullptr);
    cudaDeviceSynchronize();
    auto got_out_reftk = bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_out), T * 16 * 256));
    cudaFree(d_ref_topk);

    int k132_diff = 0, kv528_diff = 0;
    for (size_t i = 0; i < ref_k132.size(); ++i) if (got_k132[i] != ref_k132[i]) ++k132_diff;
    for (size_t i = 0; i < ref_kv528.size(); ++i) if (got_kv528[i] != ref_kv528[i]) ++kv528_diff;
    // Compare causal lower-triangle scores
    std::vector<float> s_got_c, s_ref_c;
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j <= t; ++j) {
            s_got_c.push_back(got_scores[t * T + j]);
            s_ref_c.push_back(ref_scores[t * T + j]);
        }
    }
    auto es = compare_f32(s_got_c, s_ref_c);
    auto eo = compare_f32(got_out_reftk, ref_out);
    std::printf("[dsa_sparse_mqa] k132_diff=%d/%zu kv528_diff=%d/%zu | scores rel=%.2e topk_sum_diff=%.2e | attn rel=%.2e max=%.2e cos=%.6f\n",
                k132_diff, ref_k132.size(), kv528_diff, ref_kv528.size(), es.rel_l2, topk_score_diff, eo.rel_l2, eo.max_abs, eo.cos_sim);

    cudaFree(d_qm); cudaFree(d_km); cudaFree(d_vm); cudaFree(d_qi); cudaFree(d_ki); cudaFree(d_wi);
    cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_slots); cudaFree(d_lens);
    cudaFree(d_qfp8); cudaFree(d_weff); cudaFree(d_k132); cudaFree(d_kv528);
    cudaFree(d_scores); cudaFree(d_topk); cudaFree(d_out);
    return k132_diff == 0 && kv528_diff == 0 && es.rel_l2 < 1e-5 && topk_score_diff < 1e-5 && eo.rel_l2 < 1e-3;
}

bool test_latent_moe() {
    auto rlogits = load_bin<float>("latent_shortcut_moe/router_logits.bin");
    auto rbiases = load_bin<float>("latent_shortcut_moe/router_biases.bin");
    auto ref_w = load_bin<float>("latent_shortcut_moe/topk_weights.bin");
    auto ref_ids = load_bin<int32_t>("latent_shortcut_moe/topk_ids.bin");

    auto* d_rl = to_dev(rlogits);
    auto* d_rb = to_dev(rbiases);
    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    cudaMalloc(&d_ids, 4 * 10 * sizeof(int32_t));
    cudaMalloc(&d_w, 4 * 10 * sizeof(float));
    launch_latent_moe_router_topk(d_rl, d_rb, d_ids, d_w, 4, 512, 10, 3.16f, nullptr);
    cudaDeviceSynchronize();

    auto got_ids = from_dev(d_ids, 40);
    auto got_w = from_dev(d_w, 40);
    int id_mismatch = 0;
    for (int i = 0; i < 40; ++i) if (got_ids[i] != ref_ids[i]) ++id_mismatch;
    auto ew = compare_f32(got_w, ref_w);

    // Non-gated MXFP4 expert W1 + Clamped-ReLU^2 -> W2
    auto h_lat = load_bin<uint16_t>("latent_shortcut_moe/h_lat.bin");
    auto w1_u8 = load_bin<uint8_t>("latent_shortcut_moe/w1_ocp_u8.bin");
    auto w1_sc = load_bin<uint8_t>("latent_shortcut_moe/w1_scale_u8.bin");
    auto w2_u8 = load_bin<uint8_t>("latent_shortcut_moe/w2_ocp_u8.bin");
    auto w2_sc = load_bin<uint8_t>("latent_shortcut_moe/w2_scale_u8.bin");
    auto ref_y = bf16_vec_to_f32(load_bin<uint16_t>("latent_shortcut_moe/y_lat_bf16.bin"));

    auto b1 = repack_ocp_to_block_mxfp4(w1_u8, w1_sc, 4096, 768);
    auto b2 = repack_ocp_to_block_mxfp4(w2_u8, w2_sc, 768, 4096);
    std::vector<uint8_t> blob(b1.size() + b2.size());
    std::memcpy(blob.data(), b1.data(), b1.size());
    std::memcpy(blob.data() + b1.size(), b2.data(), b2.size());

    uint8_t* d_blob = to_dev(blob);
    std::vector<const uint8_t*> ptrs(4, d_blob);
    std::vector<int32_t> toks = {0, 1, 2, 3};
    std::vector<float> ones = {1.f, 1.f, 1.f, 1.f};
    const uint8_t** d_ptrs = to_dev(ptrs);
    int32_t* d_toks = to_dev(toks);
    float* d_ones = to_dev(ones);
    auto* d_hlat = reinterpret_cast<__nv_bfloat16*>(to_dev(h_lat));
    __nv_bfloat16* d_mid = nullptr;
    float* d_y = nullptr;
    cudaMalloc(&d_mid, 4 * 4096 * 2);
    cudaMalloc(&d_y, 4 * 768 * sizeof(float));
    cudaMemset(d_y, 0, 4 * 768 * sizeof(float));

    launch_mxfp4_nongated_w1_clamped_relu2(d_ptrs, d_toks, d_hlat, d_mid, 4, 768, 4096, 16.0f, nullptr);
    launch_mxfp4_nongated_w2_accum(d_ptrs, b1.size(), d_toks, d_ones, d_mid, d_y, 4, 768, 4096, nullptr);
    cudaDeviceSynchronize();

    auto ey = compare_f32(from_dev(d_y, 4 * 768), ref_y);

    // Also test Grouped Blackwell Tensor Core MXFP4 MMA path (T=4 sharing 1 expert -> batch-width invariance!)
    const uint8_t* exp_tab_h[1] = {d_blob};
    const uint8_t** d_exp_tab = to_dev(std::vector<const uint8_t*>(exp_tab_h, exp_tab_h + 1));
    std::vector<int32_t> g_ids(4, 0);
    int32_t* d_gids = to_dev(g_ids);
    int32_t *d_teid = nullptr, *d_tstart = nullptr, *d_tcnt = nullptr, *d_ntiles = nullptr;
    int32_t *d_stok = nullptr, *d_spair = nullptr;
    float *d_sw = nullptr, *d_yg = nullptr, *d_yg32 = nullptr;
    cudaMalloc(&d_teid, 4 * sizeof(int32_t));
    cudaMalloc(&d_tstart, 4 * sizeof(int32_t));
    cudaMalloc(&d_tcnt, 4 * sizeof(int32_t));
    cudaMalloc(&d_ntiles, sizeof(int32_t));
    cudaMalloc(&d_stok, 4 * sizeof(int32_t));
    cudaMalloc(&d_spair, 4 * sizeof(int32_t));
    cudaMalloc(&d_sw, 4 * sizeof(float));
    cudaMalloc(&d_yg, 4 * 768 * sizeof(float));
    cudaMalloc(&d_yg32, 4 * 768 * sizeof(float));
    cudaMemset(d_yg, 0, 4 * 768 * sizeof(float));
    cudaMemset(d_yg32, 0, 4 * 768 * sizeof(float));
    launch_latent_moe_group_tiles(d_gids, d_ones, 4, 1, 1, kMoeDecodeTileM, d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw, nullptr);
    launch_mxfp4_grouped_native_pair(
        d_exp_tab, b1.size(), d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw,
        d_hlat, d_mid, d_yg, 4, 1, 4, kMoeDecodeTileM, 768, 4096, 16.0f, nullptr);
    launch_latent_moe_group_tiles(d_gids, d_ones, 4, 1, 1, kMoePrefillTileM, d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw, nullptr);
    launch_mxfp4_grouped_native_pair(
        d_exp_tab, b1.size(), d_teid, d_tstart, d_tcnt, d_ntiles, d_stok, d_spair, d_sw,
        d_hlat, d_mid, d_yg32, 4, 1, 4, kMoePrefillTileM, 768, 4096, 16.0f, nullptr);
    cudaDeviceSynchronize();
    auto v_yg = from_dev(d_yg, 4 * 768);
    auto v_yg32 = from_dev(d_yg32, 4 * 768);
    auto eyg = compare_f32(v_yg, ref_y);
    auto e_inv = compare_f32(v_yg32, v_yg);
    cudaFree(d_exp_tab); cudaFree(d_gids); cudaFree(d_teid); cudaFree(d_tstart);
    cudaFree(d_tcnt); cudaFree(d_ntiles); cudaFree(d_stok); cudaFree(d_spair);
    cudaFree(d_sw); cudaFree(d_yg); cudaFree(d_yg32);

    std::printf("[latent_moe] router id_diff=%d/40 w_rel=%.2e | mxfp4_t1 rel=%.2e cos=%.6f | grouped_mma rel=%.2e cos=%.6f m16_vs_m32=%.2e\n",
                id_mismatch, ew.rel_l2, ey.rel_l2, ey.cos_sim, eyg.rel_l2, eyg.cos_sim, e_inv.rel_l2);

    cudaFree(d_rl); cudaFree(d_rb); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(d_blob); cudaFree(d_ptrs); cudaFree(d_toks); cudaFree(d_ones);
    cudaFree(d_hlat); cudaFree(d_mid); cudaFree(d_y);
    return id_mismatch == 0 && ew.rel_l2 < 1e-5 && ey.rel_l2 < 5e-3 && eyg.rel_l2 < 5e-2 && eyg.cos_sim > 0.998 && e_inv.rel_l2 < 1e-5;
}

bool test_mxfp8_linear() {
    constexpr int M = 4, N = 256, K = 3072;
    auto x = load_bin<uint16_t>("mxfp8_linear/x.bin");
    auto qw = load_bin<uint8_t>("mxfp8_linear/qw_e4m3.bin");
    auto ew = load_bin<uint8_t>("mxfp8_linear/ew_ue8m0.bin");
    auto ref_qx = load_bin<uint8_t>("mxfp8_linear/qx_e4m3.bin");
    auto ref_ex = load_bin<uint8_t>("mxfp8_linear/ex_ue8m0.bin");
    auto ref_y = bf16_vec_to_f32(load_bin<uint16_t>("mxfp8_linear/y_bf16.bin"));

    auto w_packed = pack_block_mxfp8(qw, ew, N, K);
    auto* d_x = reinterpret_cast<__nv_bfloat16*>(to_dev(x));
    auto* d_w = to_dev(w_packed);
    uint8_t *d_w_planar = nullptr;
    uint8_t *d_qx = nullptr, *d_ex = nullptr;
    __nv_bfloat16 *d_y = nullptr, *d_wbf16 = nullptr, *d_y_gemm = nullptr, *d_y_mma = nullptr, *d_y_t1 = nullptr;
    float* d_sk = nullptr;
    int32_t* d_tk = nullptr;
    cudaMalloc(&d_w_planar, w_packed.size());
    cudaMalloc(&d_qx, M * K);
    cudaMalloc(&d_ex, M * (K / 32));
    cudaMalloc(&d_y, M * N * 2);
    cudaMalloc(&d_wbf16, N * K * 2);
    cudaMalloc(&d_y_gemm, M * N * 2);
    cudaMalloc(&d_y_mma, M * N * 2);
    cudaMalloc(&d_y_t1, N * 2);
    cudaMalloc(&d_sk, 8 * M * N * sizeof(float));
    cudaMalloc(&d_tk, 4096 * sizeof(int32_t));
    cudaMemset(d_tk, 0, 4096 * sizeof(int32_t));

    launch_mxfp8_repack_planar(d_w, d_w_planar, N, K, nullptr);
    launch_quant_act_mxfp8_1x32(d_x, d_qx, d_ex, M, K, nullptr);
    launch_mxfp8_linear_gemv(d_qx, d_ex, d_w, d_y, M, N, K, nullptr);
    launch_mxfp8_planar_fused_t1_bf16(d_x, d_w_planar, d_y_t1, N, K, 0.0f, nullptr);
    launch_mxfp8_planar_mma_bf16(
        d_x, d_w_planar, d_y_mma, M, N, K, 0.0f,
        reinterpret_cast<uint32_t*>(d_qx), reinterpret_cast<uint32_t*>(d_ex), d_sk, d_tk, nullptr);
    launch_mxfp8_planar_dequant_to_bf16(d_w_planar, d_wbf16, N, K, nullptr);

    cublasHandle_t cb;
    cublasCreate(&cb);
    const float alpha = 1.f, beta = 0.f;
    cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                 d_wbf16, CUDA_R_16BF, K, d_x, CUDA_R_16BF, K,
                 &beta, d_y_gemm, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();
    cublasDestroy(cb);

    auto got_qx = from_dev(d_qx, M * K);
    auto got_ex = from_dev(d_ex, M * (K / 32));
    int ex_diff = 0, qx_diff = 0;
    for (size_t i = 0; i < ref_ex.size(); ++i) if (got_ex[i] != ref_ex[i]) ++ex_diff;
    for (size_t i = 0; i < ref_qx.size(); ++i) if (got_qx[i] != ref_qx[i]) ++qx_diff;

    auto ey = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y), M * N)), ref_y);
    auto em = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_mma), M * N)), ref_y);
    std::vector<float> ref_y_row0(ref_y.begin(), ref_y.begin() + N);
    auto et1 = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_t1), N)), ref_y_row0);
    auto eg = compare_f32(bf16_vec_to_f32(from_dev(reinterpret_cast<uint16_t*>(d_y_gemm), M * N)), ref_y);
    std::printf("[mxfp8_linear] ex_diff=%d/%zu qx_diff=%d/%zu | gemv rel=%.2e | planar_t1 rel=%.2e max=%.2e | planar_mma rel=%.2e max=%.2e | planar_dq+cublas rel=%.2e\n",
                ex_diff, ref_ex.size(), qx_diff, ref_qx.size(), ey.rel_l2, et1.rel_l2, et1.max_abs, em.rel_l2, em.max_abs, eg.rel_l2);

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_w_planar); cudaFree(d_qx); cudaFree(d_ex);
    cudaFree(d_y); cudaFree(d_wbf16); cudaFree(d_y_gemm); cudaFree(d_y_mma); cudaFree(d_y_t1); cudaFree(d_sk); cudaFree(d_tk);
    return ex_diff == 0 && ey.rel_l2 < 5e-3 && et1.rel_l2 < 5e-3 && em.rel_l2 < 5e-3 && eg.rel_l2 < 5e-2;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0) g_tier_a_dir = argv[++i];
    }
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaSetDevice(dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::fprintf(stderr, "FATAL: no CUDA device available\n");
        return 1;
    }
    std::printf("Running NemoChonk Tier A GPU parity on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    bool ok = true;
    ok &= test_wide_residual();
    ok &= test_gdp_rank3();
    ok &= test_dsa_sparse_mqa();
    ok &= test_latent_moe();
    ok &= test_mxfp8_linear();
    std::printf("nemochonk_gpu_parity_test: %s\n", ok ? "ALL 5/5 TIER A ORACLES PASSED" : "FAILED");
    return ok ? 0 : 1;
}
