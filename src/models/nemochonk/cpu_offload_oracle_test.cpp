// src/models/nemochonk/cpu_offload_oracle_test.cpp - Verifies Basalt's CPU offload MXFP4 non-gated w1/w2 +
// Clamped-ReLU^2 kernels (native_expert.cpp + mxfp4_avx2_rows.inc) AND ShortcutMoeOverlap async execution
// directly against the Tier A FP64/FP32 golden reference oracle.
#include "basalt/ggml/ggml.h"
#include "basalt/ggml/ggml_common.h"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "models/nemochonk/shortcut_overlap.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);  \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

namespace {

std::vector<uint8_t> read_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK(f.good());
    const size_t n = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> buf(n);
    f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
    CHECK(f.good());
    return buf;
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// Repack OCP MXFP4 (linear-pair nibbles [rows, cols/2] + scales [rows, cols/32]) into Basalt block_mxfp4 (17B/32).
std::vector<uint8_t> repack_ocp_to_block_mxfp4(const std::vector<uint8_t>& codes,
                                               const std::vector<uint8_t>& scales,
                                               int rows, int cols) {
    const int nb = cols / 32;
    std::vector<uint8_t> out(static_cast<size_t>(rows) * static_cast<size_t>(nb) * 17u);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* cr = codes.data() + static_cast<size_t>(r) * (cols / 2);
        const uint8_t* sr = scales.data() + static_cast<size_t>(r) * nb;
        for (int b = 0; b < nb; ++b) {
            uint8_t vals[32];
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = cr[b * 16 + j];
                vals[2 * j + 0] = byte & 0x0Fu;
                vals[2 * j + 1] = (byte >> 4) & 0x0Fu;
            }
            uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 17u;
            dst[0] = sr[b];
            for (int j = 0; j < 16; ++j) {
                dst[1 + j] = static_cast<uint8_t>(vals[j] | (vals[j + 16] << 4));
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace basalt::kernels::cpu;
    using namespace basalt::models::nemochonk;

    std::string dir = "/home/lasse/Work/runs/nemochonk-95b-20261217/golden/tier_a/latent_shortcut_moe";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0) dir = argv[++i];
    }
    constexpr int T = 4;
    constexpr int D_LAT = 768;
    constexpr int D_FF = 4096;

    const auto h_lat_raw = read_bin(dir + "/h_lat.bin");
    const auto w1_ocp = read_bin(dir + "/w1_ocp_u8.bin");
    const auto w1_sc = read_bin(dir + "/w1_scale_u8.bin");
    const auto w2_ocp = read_bin(dir + "/w2_ocp_u8.bin");
    const auto w2_sc = read_bin(dir + "/w2_scale_u8.bin");
    const auto y_f64_raw = read_bin(dir + "/y_lat_f64.bin");

    std::vector<float> h_lat(T * D_LAT);
    for (int i = 0; i < T * D_LAT; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, h_lat_raw.data() + i * 2, 2);
        h_lat[i] = bf16_to_f32(h);
    }
    std::vector<double> y_ref(T * D_LAT);
    std::memcpy(y_ref.data(), y_f64_raw.data(), y_f64_raw.size());

    // Build exact Basalt non-gated [w1 | w2] MXFP4 expert blob (3,342,336 B)
    const auto w1_ggml = repack_ocp_to_block_mxfp4(w1_ocp, w1_sc, D_FF, D_LAT);
    const auto w2_ggml = repack_ocp_to_block_mxfp4(w2_ocp, w2_sc, D_LAT, D_FF);
    std::vector<uint8_t> blob;
    blob.reserve(w1_ggml.size() + w2_ggml.size());
    blob.insert(blob.end(), w1_ggml.begin(), w1_ggml.end());
    blob.insert(blob.end(), w2_ggml.begin(), w2_ggml.end());
    CHECK(blob.size() == 3342336u);

    NativeFmt fmt;
    std::string err;
    CHECK(native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, D_LAT, D_FF, fmt, err, 0.f, -1, true, 16.0f));
    CHECK(fmt.bytes == blob.size());

    // 1. Verify AVX2/VNNI mxfp4_256_nongated_rows matches ggml single-token vec_dot BIT-EXACTLY
    std::vector<uint8_t> act_buf(T * fmt.act_bytes);
    const void* act_ptrs[T];
    for (int t = 0; t < T; ++t) {
        native_quant_act(fmt, h_lat.data() + t * D_LAT, act_buf.data() + t * fmt.act_bytes);
        act_ptrs[t] = act_buf.data() + t * fmt.act_bytes;
    }

    std::vector<float> ff_avx(T * D_FF, 0.f);
    float* ff_ptrs[T];
    for (int t = 0; t < T; ++t) ff_ptrs[t] = ff_avx.data() + t * D_FF;
    native_gu_rows(fmt, blob.data(), act_ptrs, T, ff_ptrs, 0, D_FF);

    const auto* tr = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
    float max_bit_diff = 0.f;
    for (int r = 0; r < D_FF; ++r) {
        const uint8_t* row = blob.data() + static_cast<size_t>(r) * fmt.gu_row;
        for (int t = 0; t < T; ++t) {
            float g = 0.f;
            tr->vec_dot(D_LAT, &g, 0, row, 0, act_ptrs[t], 0, 1);
            const float want = clamped_relu2(16.0f, g);
            const float diff = std::fabs(ff_avx[t * D_FF + r] - want);
            if (diff > max_bit_diff) max_bit_diff = diff;
        }
    }
    std::printf("AVX2/VNNI nongated w1 + Clamped-ReLU^2 vs ggml vec_dot max_diff = %.3e\n", max_bit_diff);
    CHECK(max_bit_diff == 0.0f);

    // 2. Run full expert W1 -> Clamped-ReLU^2 -> W2 via ShortcutMoeOverlap (both sync & async) and compare vs Tier A FP64
    std::vector<CpuExpertTask> tasks;
    for (int t = 0; t < T; ++t) tasks.push_back({blob.data(), t, 1.0f});

    ShortcutMoeOverlap sync_ov, async_ov;
    sync_ov.launch(fmt, h_lat.data(), T, tasks, /*async_overlap=*/false);
    async_ov.launch(fmt, h_lat.data(), T, tasks, /*async_overlap=*/true);
    const auto& y_sync = sync_ov.join();
    const auto& y_async = async_ov.join();
    CHECK(y_sync == y_async);

    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
    for (int i = 0; i < T * D_LAT; ++i) {
        const double e = std::fabs(static_cast<double>(y_sync[i]) - y_ref[i]);
        if (e > max_abs) max_abs = e;
        sum_sq_err += e * e;
        sum_sq_ref += y_ref[i] * y_ref[i];
    }
    const double rel_l2 = std::sqrt(sum_sq_err / sum_sq_ref);
    std::printf("CPU offload full non-gated MXFP4 expert vs Tier A FP64 oracle: rel_l2 = %.4e, max_abs = %.4e\n",
                rel_l2, max_abs);
    CHECK(rel_l2 < 1.5e-2);

    std::printf("nemochonk_cpu_offload_oracle_test: ALL PASSED\n");
    return 0;
}
