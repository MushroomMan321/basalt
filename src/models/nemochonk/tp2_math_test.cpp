// src/models/nemochonk/tp2_math_test.cpp - Unit test verifying tp_plan.hpp geometry and exact TP=2 sharding math
// (GDP, DSA, Dense FFN, Intra-Expert MoE, Shared Expert, Vocab-Sharded LM Head + argmax/softmax tiebreak).
#include "models/nemochonk/tp_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace basalt::models::nemochonk;

namespace {

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

double softmax_kl(const std::vector<float>& p_logits, const std::vector<float>& q_logits) {
    const size_t n = p_logits.size();
    double mp = -1e30, mq = -1e30;
    for (size_t i = 0; i < n; ++i) {
        mp = std::max(mp, static_cast<double>(p_logits[i]));
        mq = std::max(mq, static_cast<double>(q_logits[i]));
    }
    double sp = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sp += std::exp(static_cast<double>(p_logits[i]) - mp);
        sq += std::exp(static_cast<double>(q_logits[i]) - mq);
    }
    const double lp_z = mp + std::log(sp);
    const double lq_z = mq + std::log(sq);
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = static_cast<double>(p_logits[i]) - lp_z;
        const double log_q = static_cast<double>(q_logits[i]) - lq_z;
        const double p = std::exp(log_p);
        if (p > 1e-30) kl += p * (log_p - log_q);
    }
    return kl;
}

float clamped_relu2(float x, float limit) {
    const float c = limit * std::tanh(x / limit);
    const float r = std::max(0.0f, c);
    return r * r;
}

void test_tp_plan_geometry() {
    // 1. Replicated tensors
    for (const char* name : {"token_embd.weight", "blk.0.attn_norm.weight", "blk.0.wr_attn.read_logit",
                             "blk.1.attn_k.weight", "blk.1.attn_v.weight", "blk.1.idx_wq_b.weight",
                             "blk.2.ffn_gate_inp.weight", "blk.2.exp_probs_b.bias",
                             "blk.2.ffn_routed_down.weight", "blk.2.ffn_routed_up.weight",
                             "blk.2.ffn_latent_norm.weight", "mtp.linear.weight"}) {
        const auto s0 = plan_tensor_shard(name, {3072, 256}, 0, 2);
        const auto s1 = plan_tensor_shard(name, {3072, 256}, 1, 2);
        CHECK(s0.kind == ShardKind::Replicated);
        CHECK(s1.kind == ShardKind::Replicated);
    }

    // 2. GDP column-split inputs + 1D params + row-split output
    {
        const auto q0 = plan_tensor_shard("blk.0.gdp_q.weight", {3072, 3072}, 0, 2);
        const auto q1 = plan_tensor_shard("blk.0.gdp_q.weight", {3072, 3072}, 1, 2);
        CHECK(q0.kind == ShardKind::RowSlice && q0.offset == 0 && q0.count == 1536);
        CHECK(q1.kind == ShardKind::RowSlice && q1.offset == 1536 && q1.count == 1536);

        const auto k1 = plan_tensor_shard("blk.0.gdp_k.weight", {3072, 9216}, 1, 2);
        CHECK(k1.kind == ShardKind::RowSlice && k1.offset == 4608 && k1.count == 4608);

        const auto al1 = plan_tensor_shard("blk.0.gdp_a_log", {24}, 1, 2);
        CHECK(al1.kind == ShardKind::Vec1DSlice && al1.offset == 12 && al1.count == 12);

        const auto on1 = plan_tensor_shard("blk.0.gdp_o_norm.weight", {1536}, 1, 2);
        CHECK(on1.kind == ShardKind::Vec1DSlice && on1.offset == 768 && on1.count == 768);

        const auto o0 = plan_tensor_shard("blk.0.gdp_o.weight", {1536, 3072}, 0, 2);
        const auto o1 = plan_tensor_shard("blk.0.gdp_o.weight", {1536, 3072}, 1, 2);
        CHECK(o0.kind == ShardKind::ColSlice && o0.offset == 0 && o0.count == 768);
        CHECK(o1.kind == ShardKind::ColSlice && o1.offset == 768 && o1.count == 768);
    }

    // 3. DSA (trunk + MTP), Dense FFN, Shared Expert, LM Head
    {
        const auto aq1 = plan_tensor_shard("mtp.0.attn_q.weight", {3072, 4096}, 1, 2);
        CHECK(aq1.kind == ShardKind::RowSlice && aq1.offset == 2048 && aq1.count == 2048);

        const auto ao1 = plan_tensor_shard("mtp.0.attn_output.weight", {4096, 3072}, 1, 2);
        CHECK(ao1.kind == ShardKind::ColSlice && ao1.offset == 2048 && ao1.count == 2048);

        const auto dw1 = plan_tensor_shard("blk.0.ffn_w1.weight", {3072, 12288}, 1, 2);
        const auto dw2 = plan_tensor_shard("blk.0.ffn_w2.weight", {12288, 3072}, 1, 2);
        CHECK(dw1.kind == ShardKind::RowSlice && dw1.offset == 6144 && dw1.count == 6144);
        CHECK(dw2.kind == ShardKind::ColSlice && dw2.offset == 6144 && dw2.count == 6144);

        const auto sw1 = plan_tensor_shard("blk.5.ffn_w1_shexp.weight", {3072, 4096}, 0, 2);
        const auto sw2 = plan_tensor_shard("blk.5.ffn_w2_shexp.weight", {4096, 3072}, 1, 2);
        CHECK(sw1.kind == ShardKind::RowSlice && sw1.offset == 0 && sw1.count == 2048);
        CHECK(sw2.kind == ShardKind::ColSlice && sw2.offset == 2048 && sw2.count == 2048);

        const auto lm0 = plan_tensor_shard("output.weight", {3072, 262144}, 0, 2);
        const auto lm1 = plan_tensor_shard("output.weight", {3072, 262144}, 1, 2);
        CHECK(lm0.kind == ShardKind::RowSlice && lm0.offset == 0 && lm0.count == 131072);
        CHECK(lm1.kind == ShardKind::RowSlice && lm1.offset == 131072 && lm1.count == 131072);
    }

    // 4. Intra-expert MXFP4 geometry (n_latent=768, n_ff_exp=4096 -> 2048/rank)
    {
        const auto e0 = plan_expert_shard(768, 4096, 0, 2);
        const auto e1 = plan_expert_shard(768, 4096, 1, 2);
        CHECK(e0.n_ff_local == 2048 && e1.n_ff_local == 2048);
        CHECK(e0.w1_src_off == 0 && e0.w1_bytes == 2048ull * 408ull);
        CHECK(e1.w1_src_off == 2048ull * 408ull && e1.w1_bytes == 2048ull * 408ull);
        CHECK(e0.w2_src_base == 4096ull * 408ull && e0.w2_full_row == 2176ull);
        CHECK(e0.w2_row_off == 0 && e0.w2_row_bytes == 1088ull);
        CHECK(e1.w2_row_off == 1088ull && e1.w2_row_bytes == 1088ull);
        CHECK(e0.blob_bytes == 1671168ull && e1.blob_bytes == 1671168ull);
        CHECK(e0.blob_bytes * 2ull == 3342336ull);
    }
}

void test_tp2_sharded_forward_math() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    // Simulate one complete NemoChonk MoE + Shared Expert + Vocab-Sharded LM Head block at scaled dims
    constexpr int D = 64;
    constexpr int n_lat = 32;
    constexpr int n_ff_exp = 64;
    constexpr int n_exp = 8;
    constexpr int top_k = 3;
    constexpr int V = 256;
    constexpr float kLimit = 16.0f;

    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };

    const auto h_lat = rand_vec(n_lat);
    const auto h_ffn = rand_vec(D);
    const auto sh_w1 = rand_vec(n_ff_exp * D);
    const auto sh_w2 = rand_vec(D * n_ff_exp);
    const auto exp_w1 = rand_vec(n_exp * n_ff_exp * n_lat);
    const auto exp_w2 = rand_vec(n_exp * n_lat * n_ff_exp);
    const auto lm_w = rand_vec(V * D);
    const int top_ids[top_k] = {1, 4, 6};
    const float top_w[top_k] = {1.35f, 1.05f, 0.76f};

    // TP=1 Reference:
    std::vector<float> y_lat_ref(n_lat, 0.0f);
    for (int k = 0; k < top_k; ++k) {
        const int e = top_ids[k];
        std::vector<float> mid(n_ff_exp, 0.0f);
        for (int i = 0; i < n_ff_exp; ++i) {
            float s = 0.0f;
            for (int j = 0; j < n_lat; ++j) s += exp_w1[(e * n_ff_exp + i) * n_lat + j] * h_lat[j];
            mid[i] = clamped_relu2(s, kLimit);
        }
        for (int o = 0; o < n_lat; ++o) {
            float s = 0.0f;
            for (int i = 0; i < n_ff_exp; ++i) s += exp_w2[(e * n_lat + o) * n_ff_exp + i] * mid[i];
            y_lat_ref[o] += top_w[k] * s;
        }
    }

    std::vector<float> u_sh_ref(D, 0.0f);
    {
        std::vector<float> mid(n_ff_exp, 0.0f);
        for (int i = 0; i < n_ff_exp; ++i) {
            float s = 0.0f;
            for (int j = 0; j < D; ++j) s += sh_w1[i * D + j] * h_ffn[j];
            mid[i] = clamped_relu2(s, kLimit);
        }
        for (int o = 0; o < D; ++o) {
            float s = 0.0f;
            for (int i = 0; i < n_ff_exp; ++i) s += sh_w2[o * n_ff_exp + i] * mid[i];
            u_sh_ref[o] = s;
        }
    }

    // TP=2 Sharded Rank 0 + Rank 1 + AllReduce(SUM):
    std::vector<float> y_lat_tp(n_lat, 0.0f);
    std::vector<float> u_sh_tp(D, 0.0f);
    constexpr int half_ff = n_ff_exp / 2;
    for (int r = 0; r < 2; ++r) {
        const int ff_off = r * half_ff;
        std::vector<float> y_part(n_lat, 0.0f);
        for (int k = 0; k < top_k; ++k) {
            const int e = top_ids[k];
            std::vector<float> mid(half_ff, 0.0f);
            for (int i = 0; i < half_ff; ++i) {
                float s = 0.0f;
                for (int j = 0; j < n_lat; ++j) s += exp_w1[(e * n_ff_exp + ff_off + i) * n_lat + j] * h_lat[j];
                mid[i] = clamped_relu2(s, kLimit);
            }
            for (int o = 0; o < n_lat; ++o) {
                float s = 0.0f;
                for (int i = 0; i < half_ff; ++i) s += exp_w2[(e * n_lat + o) * n_ff_exp + ff_off + i] * mid[i];
                y_part[o] += top_w[k] * s;
            }
        }
        for (int o = 0; o < n_lat; ++o) y_lat_tp[o] += y_part[o];

        std::vector<float> sh_mid(half_ff, 0.0f);
        for (int i = 0; i < half_ff; ++i) {
            float s = 0.0f;
            for (int j = 0; j < D; ++j) s += sh_w1[(ff_off + i) * D + j] * h_ffn[j];
            sh_mid[i] = clamped_relu2(s, kLimit);
        }
        for (int o = 0; o < D; ++o) {
            float s = 0.0f;
            for (int i = 0; i < half_ff; ++i) s += sh_w2[o * n_ff_exp + ff_off + i] * sh_mid[i];
            u_sh_tp[o] += s;
        }
    }

    float max_y_diff = 0.0f;
    for (int i = 0; i < n_lat; ++i) max_y_diff = std::max(max_y_diff, std::fabs(y_lat_ref[i] - y_lat_tp[i]));
    float max_sh_diff = 0.0f;
    for (int i = 0; i < D; ++i) max_sh_diff = std::max(max_sh_diff, std::fabs(u_sh_ref[i] - u_sh_tp[i]));
    CHECK(max_y_diff < 1e-5f);
    CHECK(max_sh_diff < 1e-5f);

    // Vocab-sharded LM head + 8-byte argmax + 16-byte global softmax merge parity
    std::vector<float> h_final(D);
    for (int i = 0; i < D; ++i) h_final[i] = u_sh_tp[i] + y_lat_tp[i % n_lat];

    std::vector<float> logits_ref(V, 0.0f);
    float ref_max = -INFINITY;
    int32_t ref_id = 0;
    for (int v = 0; v < V; ++v) {
        float s = 0.0f;
        for (int j = 0; j < D; ++j) s += lm_w[v * D + j] * h_final[j];
        logits_ref[v] = s;
        if (s > ref_max || (s == ref_max && v < ref_id)) { ref_max = s; ref_id = v; }
    }
    double ref_z = 0.0;
    for (int v = 0; v < V; ++v) ref_z += std::exp(static_cast<double>(logits_ref[v] - ref_max));
    const double ref_prob = 1.0 / ref_z;

    std::vector<float> logits_tp(V, 0.0f);
    float part_max[2] = {-INFINITY, -INFINITY};
    int32_t part_id[2] = {0, 0};
    float part_z[2] = {0.0f, 0.0f};
    constexpr int half_v = V / 2;
    for (int r = 0; r < 2; ++r) {
        const int v_off = r * half_v;
        for (int v = 0; v < half_v; ++v) {
            float s = 0.0f;
            for (int j = 0; j < D; ++j) s += lm_w[(v_off + v) * D + j] * h_final[j];
            logits_tp[v_off + v] = s;
            if (s > part_max[r] || (s == part_max[r] && (v_off + v) < part_id[r])) {
                part_max[r] = s;
                part_id[r] = v_off + v;
            }
        }
        for (int v = 0; v < half_v; ++v) part_z[r] += std::exp(logits_tp[v_off + v] - part_max[r]);
    }
    const double kl = softmax_kl(logits_ref, logits_tp);
    const int win = (part_max[0] > part_max[1] || (part_max[0] == part_max[1] && part_id[0] < part_id[1])) ? 0 : 1;
    const int32_t tp_id = part_id[win];
    const float global_m = part_max[win];
    const float tp_z = part_z[0] * std::exp(part_max[0] - global_m) + part_z[1] * std::exp(part_max[1] - global_m);
    const double tp_prob = 1.0 / static_cast<double>(tp_z);

    CHECK(kl < 1e-12);
    CHECK(tp_id == ref_id);
    CHECK(std::fabs(tp_prob - ref_prob) < 1e-6);
    std::printf("nemochonk_tp2_math_test: PASSED (y_lat_diff=%.2e, sh_diff=%.2e, KL=%.2e, argmax=%d, prob_diff=%.2e)\n",
                max_y_diff, max_sh_diff, kl, tp_id, std::fabs(tp_prob - ref_prob));
}

}  // namespace

int main() {
    test_tp_plan_geometry();
    test_tp2_sharded_forward_math();
    return 0;
}
