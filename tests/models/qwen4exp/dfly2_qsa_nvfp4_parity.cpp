// tests/models/qwen4exp/dfly2_qsa_nvfp4_parity.cpp - Synthetic GPU vs FP64 CPU parity and dispatch proof
// for opt-in on-load BF16 -> NVFP4_PLANES packing of Qwen4 DFly2-QSA trunk and draft-head linear projections.
// Exit 77 without a CUDA GPU.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include "dfly2_parity_checks.hpp"
#include "dfly2_activation_check.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::qwen4exp;
namespace bk = basalt::kernels;
namespace nvfp4p = basalt::kernels::nvfp4p;
namespace wg = basalt::kernels::wgemm;


// Only the Linux parity executable wraps this symbol. The first run is
// untouched. The second captures the packed *inputs*, never GPU products.
struct Activation {
    const void* weight;
    int rows, width, outputs;
    std::vector<uint16_t> bits;
};
struct Trace {
    std::vector<Activation> inputs;
    std::map<const double*, const void*> weights;
    size_t cursor = 0, checked = 0, edges = 0, errors = 0;
};
thread_local Trace* capture = nullptr;
thread_local Trace* reference = nullptr;
} // namespace

#ifdef DFLY_TEST_WRAP
extern "C" void actual_gemm(const wg::Call&, const void*, int, const wg::Workspace&, void*)
    asm("__real_" DFLY_TEST_WRAP);
extern "C" void record_gemm(const wg::Call&, const void*, int, const wg::Workspace&, void*)
    asm("__wrap_" DFLY_TEST_WRAP);
extern "C" void record_gemm(const wg::Call& c, const void* act, int rows, const wg::Workspace& ws, void* stream) {
    if (capture && c.fmt == wg::Format::Nvfp4) {
        std::vector<uint16_t> bits((size_t) rows * c.K);
        if (cudaMemcpyAsync(bits.data(), act, bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                            (cudaStream_t) stream) != cudaSuccess ||
            cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) ++capture->errors;
        for (int i = 0; i < c.n; ++i)
            capture->inputs.push_back({c.m[i].w, rows, int(c.K), int(c.m[i].rows), bits});
    }
    actual_gemm(c, act, rows, ws, stream);
}
#endif
namespace {

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    const __half_raw hr = __float2half_rn(x);
    return hr.x;
}

float f16_to_f32(uint16_t bits) {
    __half_raw hr{};
    hr.x = bits;
    return __half2float(__half(hr));
}

// Exact FP8 E4M3FN unsigned/signed decode matching __nv_cvt_fp8_to_halfraw(__NV_E4M3)
double e4m3_to_f64(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    if (e == 15 && m == 7) return 0.0;   // NaN never produced by SATFINITE
    double v = 0.0;
    if (e == 0) v = std::ldexp((double) m, -9);
    else v = std::ldexp(1.0 + (double) m / 8.0, e - 7);
    return s ? -v : v;
}

double e2m1_to_f64(uint32_t code) {
    static constexpr double kLut[16] = {
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    return kLut[code & 15u];
}

// Independently dequantizes an NVFP4_PLANES buffer + device global scale into FP64 [rows][K].
std::vector<double> dequant_nvfp4_planes_f64(const std::vector<uint8_t>& planes, float gs, int64_t rows, int64_t K) {
    const size_t sc_off = nvfp4p::scale_offset(rows, K);
    std::vector<double> out((size_t) rows * (size_t) K, 0.0);
    for (int64_t r = 0; r < rows; ++r) {
        const size_t rb = (size_t) r * (size_t) (K / 2);
        for (int64_t k = 0; k < K; ++k) {
            const uint8_t byte = planes[rb + (size_t) (k >> 1)];
            const uint32_t nib = (k & 1) ? ((uint32_t) byte >> 4) : ((uint32_t) byte & 15u);
            const uint8_t sb = planes[sc_off + (size_t) nvfp4p::scale_index(r, k >> 4, K)];
            out[(size_t) r * (size_t) K + (size_t) k] = e2m1_to_f64(nib) * e4m3_to_f64(sb) * (double) gs;
        }
    }
    return out;
}

struct Rng {
    uint64_t s = 0x51a7c4df24501234ull;
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float next_f32(float lo = -0.15f, float hi = 0.15f) {
        const float u = (float) (next_u32() & 0xffffffu) / 16777216.0f;
        return lo + u * (hi - lo);
    }
};

void cpu_rmsnorm(const double* x, const std::vector<double>& w, double eps, double* y, int D) {
    double ss = 0.0;
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(ss / (double) D + eps);
    for (int i = 0; i < D; ++i) y[i] = x[i] * inv * w[(size_t) i];
}

void cpu_linear_bf16_act(const double* x, const std::vector<double>& W, double* y, int R, int out_d, int in_d,
                         bool round_act_bf16) {
    std::vector<double> rounded;
    if (round_act_bf16) {
        const size_t count = (size_t) R * in_d;
        rounded.resize(count);
        const Activation* a = nullptr;
        if (reference) {
            if (reference->cursor < reference->inputs.size()) {
                const auto& input = reference->inputs[reference->cursor++];
                if (input.weight == reference->weights.at(W.data()) && input.rows == R &&
                    input.width == in_d && input.outputs == out_d && input.bits.size() == count) a = &input;
            }
            if (!a) ++reference->errors;
        }
        for (size_t i = 0; i < count; ++i) {
            const uint16_t nearest = f32_to_bf16((float) x[i]);
            uint16_t bits = nearest;
            if (a) {
                ++reference->checked;
                if (!dfly2_test::valid_activation(x[i], nearest, a->bits[i])) {
                    if (reference->errors++ == 0)
                        std::printf("FAIL  activation matrix=%zu index=%zu reference=%.9g observed=%.9g\n",
                                    reference->cursor, i, x[i], bf16_to_f32(a->bits[i]));
                } else {
                    bits = a->bits[i];
                    if (bits != nearest) ++reference->edges;
                }
            }
            rounded[i] = bf16_to_f32(bits);
        }
        x = rounded.data();
    }
    for (int r = 0; r < R; ++r) {
        const double* xr = x + (size_t) r * (size_t) in_d;
        for (int o = 0; o < out_d; ++o) {
            const double* wo = W.data() + (size_t) o * (size_t) in_d;
            double acc = 0.0;
            for (int k = 0; k < in_d; ++k) {
                const double xv = xr[k];
                acc += xv * wo[k];
            }
            y[(size_t) r * (size_t) out_d + (size_t) o] = acc;
        }
    }
}

void cpu_partial_rope(double* x, int n_heads, int hd, int rot_d, int pos, double theta) {
    const int half = rot_d / 2;
    for (int h = 0; h < n_heads; ++h) {
        double* v = x + (size_t) h * hd;
        for (int i = 0; i < half; ++i) {
            const double freq = std::pow(theta, -2.0 * (double) i / (double) rot_d);
            const double ang = (double) pos * freq;
            const double c = std::cos(ang), s = std::sin(ang);
            const double a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }
}

double cpu_silu(double x) { return x / (1.0 + std::exp(-x)); }
double cpu_sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- Section 1: Isolated nvfp4p::from_bf16 + wgemm::gemm(Format::Nvfp4) parity across all 7 DFly2 shapes ----

bool test_isolated_nvfp4_shape(const char* label, int64_t rows, int64_t K, int T, bool all_zero, Rng& rng) {
    const size_t n_w = (size_t) rows * (size_t) K;
    std::vector<uint16_t> h_bf16(n_w, 0);
    if (!all_zero) {
        for (size_t i = 0; i < n_w; ++i) h_bf16[i] = f32_to_bf16(rng.next_f32(-0.18f, 0.18f));
    }
    std::vector<float> h_x((size_t) T * (size_t) K, 0.0f);
    for (float& v : h_x) v = rng.next_f32(-0.5f, 0.5f);

    const size_t fp4_b = nvfp4p::bytes(rows, K);
    void *d_bf16 = nullptr, *d_planes = nullptr, *d_act = nullptr;
    float *d_scale = nullptr, *d_x = nullptr, *d_y = nullptr;
    wg::Workspace ws{};
    auto cleanup = [&]() {
        if (d_bf16) cudaFree(d_bf16);
        if (d_planes) cudaFree(d_planes);
        if (d_scale) cudaFree(d_scale);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        if (d_act) cudaFree(d_act);
        if (ws.partial) cudaFree(ws.partial);
        if (ws.tickets) cudaFree(ws.tickets);
    };

    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.n = 1;
    c.m[0].rows = rows;
    wg::workspace_need(c, ws.partial_floats, ws.tickets_n);

    if (cudaMalloc(&d_bf16, n_w * 2) != cudaSuccess ||
        cudaMalloc(&d_planes, fp4_b) != cudaSuccess ||
        cudaMalloc(&d_scale, 16) != cudaSuccess ||
        cudaMalloc(&d_x, h_x.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_y, (size_t) T * (size_t) rows * 4) != cudaSuccess ||
        cudaMalloc(&d_act, wg::act_bytes(K)) != cudaSuccess ||
        cudaMalloc(&ws.partial, std::max<size_t>(ws.partial_floats, 1) * 4) != cudaSuccess ||
        cudaMalloc(&ws.tickets, std::max<size_t>(ws.tickets_n, 1) * 4) != cudaSuccess ||
        cudaMemset(ws.tickets, 0, std::max<size_t>(ws.tickets_n, 1) * 4) != cudaSuccess ||
        cudaMemcpy(d_bf16, h_bf16.data(), n_w * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("FAIL  %s: CUDA setup failed\n", label);
        cleanup();
        return false;
    }

    nvfp4p::from_bf16(d_bf16, rows, K, d_planes, d_scale, nullptr);
    cudaFree(d_bf16);
    d_bf16 = nullptr;   // prove transient BF16 freed before GEMM dispatch

    wg::pack(d_x, K, K, T, d_act, nullptr);
    c.m[0] = wg::Matrix{static_cast<const uint8_t*>(d_planes), rows, d_scale, d_y, rows};
    wg::gemm(c, d_act, T, ws, nullptr);

    std::vector<uint8_t> h_planes(fp4_b);
    float h_gs = 0.0f;
    std::vector<float> h_y((size_t) T * (size_t) rows, 0.0f);
    if (cudaMemcpy(h_planes.data(), d_planes, fp4_b, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&h_gs, d_scale, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL  %s: CUDA readback failed\n", label);
        cleanup();
        return false;
    }
    cleanup();

    if (!dfly2_test::finite_values(h_y) ||
        !dfly2_test::packed_bytes_match(h_bf16, h_planes, h_gs, rows, K)) {
        std::printf("FAIL  %s: nonfinite output or BF16 to NVFP4 byte mismatch\n", label);
        return false;
    }
    if (all_zero) {
        double max_abs = 0.0;
        for (float v : h_y) max_abs = std::max(max_abs, std::fabs((double) v));
        const bool pass = (h_gs == 1.0f && max_abs == 0.0);
        std::printf("%s  %-34s  gs=%.3f  max_abs=%.2e\n", pass ? "ok  " : "FAIL", label, h_gs, max_abs);
        return pass;
    }

    const std::vector<double> W_deq = dequant_nvfp4_planes_f64(h_planes, h_gs, rows, K);
    std::vector<double> x_d(h_x.begin(), h_x.end());
    std::vector<double> y_ref((size_t) T * (size_t) rows, 0.0);
    cpu_linear_bf16_act(x_d.data(), W_deq, y_ref.data(), T, (int) rows, (int) K, /*round_act_bf16=*/true);

    double max_abs = 0.0, max_rel = 0.0;
    bool finite = true;
    for (size_t i = 0; i < h_y.size(); ++i) {
        if (!std::isfinite(y_ref[i])) finite = false;
        const double ae = std::fabs((double) h_y[i] - y_ref[i]);
        max_abs = std::max(max_abs, ae);
        max_rel = std::max(max_rel, ae / std::max(std::fabs(y_ref[i]), 1.0));
    }
    const bool pass = finite && h_gs > 0.0f && max_rel < 5e-5 && max_abs < 2e-4;
    std::printf("%s  %-34s  [%lldx%lld] T=%d  gs=%.2e  max_rel=%.2e  max_abs=%.2e\n",
                pass ? "ok  " : "FAIL", label, (long long) rows, (long long) K, T, h_gs, max_rel, max_abs);
    return pass;
}

// ---- Section 2: End-to-End 5-Layer Trunk + 7-Step HC Synthetic Parity & Dispatch Proof ----

struct SynthKv {
    bool kv_int8 = false;
    int max_cells = 64;
    int page_size = 4;
    int n_kv_heads = 2;
    int hd = 256;
    std::vector<int32_t> page_table;
    std::vector<double> k_ref, v_ref;
    uint16_t *d_kp = nullptr, *d_vp = nullptr, *d_ks = nullptr, *d_vs = nullptr;
    int8_t *d_kq = nullptr, *d_vq = nullptr;
    int32_t* d_pt = nullptr;

    ~SynthKv() {
        if (d_kp) cudaFree(d_kp);
        if (d_vp) cudaFree(d_vp);
        if (d_kq) cudaFree(d_kq);
        if (d_vq) cudaFree(d_vq);
        if (d_ks) cudaFree(d_ks);
        if (d_vs) cudaFree(d_vs);
        if (d_pt) cudaFree(d_pt);
    }

    bool init(bool int8_mode, Rng& rng) {
        kv_int8 = int8_mode;
        const int n_pages = max_cells / page_size;
        page_table.resize((size_t) n_pages);
        for (int p = 0; p < n_pages; ++p) page_table[(size_t) p] = n_pages - 1 - p;
        const size_t total = (size_t) max_cells * n_kv_heads * hd;
        k_ref.assign(total, 0.0);
        v_ref.assign(total, 0.0);
        if (cudaMalloc(&d_pt, (size_t) n_pages * 4) != cudaSuccess ||
            cudaMemcpy(d_pt, page_table.data(), (size_t) n_pages * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        if (!kv_int8) {
            std::vector<uint16_t> hkp(total, 0), hvp(total, 0);
            for (int c = 0; c < max_cells; ++c) {
                const int pp = page_table[(size_t) (c / page_size)], off = c % page_size;
                for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                    const size_t pr = ((size_t) pp * n_kv_heads + kvh) * page_size + off;
                    const size_t lr = (size_t) c * n_kv_heads + kvh;
                    for (int d = 0; d < hd; ++d) {
                        const uint16_t kh = f32_to_f16(rng.next_f32(-0.35f, 0.35f));
                        const uint16_t vh = f32_to_f16(rng.next_f32(-0.35f, 0.35f));
                        hkp[pr * hd + d] = kh;
                        hvp[pr * hd + d] = vh;
                        k_ref[lr * hd + d] = (double) f16_to_f32(kh);
                        v_ref[lr * hd + d] = (double) f16_to_f32(vh);
                    }
                }
            }
            return cudaMalloc(&d_kp, total * 2) == cudaSuccess &&
                   cudaMalloc(&d_vp, total * 2) == cudaSuccess &&
                   cudaMemcpy(d_kp, hkp.data(), total * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
                   cudaMemcpy(d_vp, hvp.data(), total * 2, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        const int ng = hd / bk::KV_Q8_GROUP;
        std::vector<int8_t> hkq(total, 0), hvq(total, 0);
        std::vector<uint16_t> hks((size_t) max_cells * n_kv_heads * ng, 0);
        std::vector<uint16_t> hvs((size_t) max_cells * n_kv_heads * ng, 0);
        for (int c = 0; c < max_cells; ++c) {
            const int pp = page_table[(size_t) (c / page_size)], off = c % page_size;
            for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                const size_t pr = ((size_t) pp * n_kv_heads + kvh) * page_size + off;
                const size_t lr = (size_t) c * n_kv_heads + kvh;
                for (int g = 0; g < ng; ++g) {
                    const uint16_t ks = f32_to_f16(rng.next_f32(0.002f, 0.009f));
                    const uint16_t vs = f32_to_f16(rng.next_f32(0.002f, 0.009f));
                    hks[pr * ng + g] = ks;
                    hvs[pr * ng + g] = vs;
                    const double ksf = (double) f16_to_f32(ks), vsf = (double) f16_to_f32(vs);
                    for (int j = 0; j < bk::KV_Q8_GROUP; ++j) {
                        const int d = g * bk::KV_Q8_GROUP + j;
                        const int8_t kc = (int8_t) ((int) (rng.next_u32() % 201u) - 100);
                        const int8_t vc = (int8_t) ((int) (rng.next_u32() % 201u) - 100);
                        hkq[pr * hd + d] = kc;
                        hvq[pr * hd + d] = vc;
                        k_ref[lr * hd + d] = (double) kc * ksf;
                        v_ref[lr * hd + d] = (double) vc * vsf;
                    }
                }
            }
        }
        return cudaMalloc(&d_kq, total) == cudaSuccess &&
               cudaMalloc(&d_vq, total) == cudaSuccess &&
               cudaMalloc(&d_ks, hks.size() * 2) == cudaSuccess &&
               cudaMalloc(&d_vs, hvs.size() * 2) == cudaSuccess &&
               cudaMemcpy(d_kq, hkq.data(), total, cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_vq, hvq.data(), total, cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_ks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
               cudaMemcpy(d_vs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    }

    basalt::core::QsaState make_state() const {
        basalt::core::QsaState st{};
        st.kv_mode = 0;
        st.kv_int8 = kv_int8;
        st.n_pages = max_cells / page_size;
        st.max_cells = max_cells;
        st.page_table = d_pt;
        st.k_pool = d_kp;
        st.v_pool = d_vp;
        st.k_q = d_kq;
        st.v_q = d_vq;
        st.k_scale = d_ks;
        st.v_scale = d_vs;
        return st;
    }
};

void cpu_gqa(const double* q, const SynthKv& kv, const std::vector<int32_t>& sel, const double* k_loc,
             const double* v_loc, int s_loc_active, int n_q, int nh, int nkv, int hd, double* out) {
    const double scale = 1.0 / std::sqrt((double) hd);
    const int n_ctx = (int) sel.size();
    const int total = n_ctx + s_loc_active;
    const int g = nh / nkv;
    std::vector<double> scores((size_t) total);
    for (int qi = 0; qi < n_q; ++qi) {
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / g;
            const double* qv = q + ((size_t) qi * nh + h) * hd;
            double m = -1e30;
            for (int t = 0; t < total; ++t) {
                const double* kvp = t < n_ctx
                    ? kv.k_ref.data() + ((size_t) sel[(size_t) t] * nkv + kvh) * hd
                    : k_loc + ((size_t) (t - n_ctx) * nkv + kvh) * hd;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += qv[d] * kvp[d];
                scores[(size_t) t] = dot * scale;
                m = std::max(m, scores[(size_t) t]);
            }
            double sum = 0.0;
            for (int t = 0; t < total; ++t) {
                scores[(size_t) t] = std::exp(scores[(size_t) t] - m);
                sum += scores[(size_t) t];
            }
            double* ov = out + ((size_t) qi * nh + h) * hd;
            for (int d = 0; d < hd; ++d) ov[d] = 0.0;
            for (int t = 0; t < total; ++t) {
                const double w = scores[(size_t) t] / sum;
                const double* vvp = t < n_ctx
                    ? kv.v_ref.data() + ((size_t) sel[(size_t) t] * nkv + kvh) * hd
                    : v_loc + ((size_t) (t - n_ctx) * nkv + kvh) * hd;
                for (int d = 0; d < hd; ++d) ov[d] += w * vvp[d];
            }
        }
    }
}

bool run_e2e_nvfp4_case(const char* label, bool kv_int8, const DflyQsaNvfp4Config& ncfg, bool trunk_attn_opt) {
    Rng rng;
    rng.s ^= (kv_int8 ? 0x1111ull : 0x2222ull) ^ (ncfg.trunk ? 0x4444ull : 0ull) ^ (ncfg.head ? 0x8888ull : 0ull);
    DflyQsaDims d;
    // Use production head_logits_ capacity for the split-K scratch alias.
    if (d.vocab < bk::dfly2_qsa_trunk_opt_scratch_floats(d.block_size, d.heads, d.head_dim)) return false;
    Trace trace;
    d.conf_clip = 0.0f;

    std::string err;
    DflyQsaWeights w;
    if (!w.allocate_for_test(d, err)) {
        std::printf("FAIL  %s: allocate_for_test: %s\n", label, err.c_str());
        return false;
    }
    const uint64_t bf16_bytes_before = w.bytes();

    std::map<std::string, std::vector<double>> cpu_w;
    const auto specs = dfly2_qsa_specs(d);
    for (const DflyQsaSpec& sp : specs) {
        const size_t n = (size_t) sp.elems();
        std::vector<double> dv(n);
        if (sp.f32) {
            std::vector<float> fv(n);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t raw = f32_to_bf16(rng.next_f32(-0.08f, 0.08f));
                fv[i] = sp.add_one ? dfly2_qsa_norm_weight(raw) : bf16_to_f32(raw);
                dv[i] = (double) fv[i];
            }
            if (cudaMemcpy(w.slot(sp.name), fv.data(), n * 4, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        } else {
            const float amp = 0.03f;
            std::vector<uint16_t> bv(n);
            for (size_t i = 0; i < n; ++i) {
                bv[i] = f32_to_bf16(rng.next_f32(-amp, amp));
                dv[i] = (double) bf16_to_f32(bv[i]);
            }
            if (cudaMemcpy(w.slot(sp.name), bv.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
        cpu_w.emplace(sp.name, std::move(dv));
    }

    if (!w.pack_nvfp4_from_loaded_for_test(ncfg, err)) {
        std::printf("FAIL  %s: pack_nvfp4_from_loaded_for_test: %s\n", label, err.c_str());
        return false;
    }
    const DflyQsaNvfp4PackStats& ps = w.nvfp4_pack_stats();
    const int exp_tr_pack = ncfg.trunk ? 36 : 0;
    const int exp_hd_pack = ncfg.head ? 7 : 0;
    const uint64_t exp_bytes_after = bf16_bytes_before - ps.saved_weight_bytes;
    if (ps.trunk_packed != exp_tr_pack || ps.head_packed != exp_hd_pack ||
        ps.preserved_norms != 27 || ps.preserved_small != 3 || ps.preserved_unsupported != 0 ||
        w.bytes() != exp_bytes_after || ps.transient_bf16_freed_bytes != ps.bf16_source_bytes) {
        std::printf("FAIL  %s: pack accounting mismatch (tr=%d hd=%d bytes=%llu exp=%llu freed=%llu src=%llu)\n",
                    label, ps.trunk_packed, ps.head_packed, (unsigned long long) w.bytes(),
                    (unsigned long long) exp_bytes_after, (unsigned long long) ps.transient_bf16_freed_bytes,
                    (unsigned long long) ps.bf16_source_bytes);
        return false;
    }

    // Replace cpu_w entries for packed tensors with exact dequantized NVFP4 planes read back from GPU
    for (const DflyQsaSpec& sp : specs) {
        const float* sc_d = w.scale_slot(sp.name);
        if (!sc_d) continue;
        const int64_t rows = (int64_t) sp.shape[0], K = (int64_t) sp.shape[1];
        const size_t fp4_b = nvfp4p::bytes(rows, K);
        std::vector<uint8_t> h_pl(fp4_b);
        float h_gs = 0.0f;
        if (cudaMemcpy(h_pl.data(), w.slot(sp.name), fp4_b, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(&h_gs, sc_d, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        if (!std::isfinite(h_gs) || h_gs <= 0.0f ||
            std::any_of(h_pl.begin() + nvfp4p::scale_offset(rows, K), h_pl.end(),
                        [](uint8_t code) { return code > 126; })) return false;
        cpu_w[sp.name] = dequant_nvfp4_planes_f64(h_pl, h_gs, rows, K);
        trace.weights.emplace(cpu_w.at(sp.name).data(), w.slot(sp.name));
    }

    const int S = d.block_size, E = d.E, F = d.ffn, C = d.hc_ffn, NH = d.heads, NKV = d.kv_heads, HD = d.head_dim;
    const int Q = NH * HD, KV = NKV * HD;
    std::vector<int32_t> sel(16);
    for (int i = 0; i < 16; ++i) sel[(size_t) i] = i;

    SynthKv kvs[kDflyQsaLayers];
    // SessionState borrows a table indexed by absolute target QSA ordinal.
    constexpr int first_qsa = 5;
    std::vector<basalt::core::QsaState> qsa_states(first_qsa + kDflyQsaLayers);
    basalt::core::SessionState ss{};
    ss.qsa_states = qsa_states.data();
    ss.qsa_ord0 = first_qsa;
    ss.qsa_alloc = kDflyQsaLayers;
    for (int i = 0; i < kDflyQsaLayers; ++i) {
        if (!kvs[i].init(kv_int8, rng)) return false;
        if (d.qsa_layers[i] / 4 != first_qsa + i) return false;
        ss.qsa_states[first_qsa + i] = kvs[i].make_state();
    }

    std::vector<float> h_prev_hid((size_t) E);
    for (float& v : h_prev_hid) v = rng.next_f32(-0.3f, 0.3f);
    float* d_prev_hid = nullptr;
    int32_t* d_sel = nullptr;
    if (cudaMalloc(&d_prev_hid, (size_t) E * 4) != cudaSuccess ||
        cudaMalloc(&d_sel, sel.size() * 4) != cudaSuccess ||
        cudaMemcpy(d_prev_hid, h_prev_hid.data(), (size_t) E * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;

    DflyQsaSlotTap tap;
    if (!tap.init(d, err)) return false;
    const int32_t* sel_ptrs[kDflyQsaLayers] = {d_sel, d_sel, d_sel, d_sel, d_sel};
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;
    if (!tap.capture_verify_row(d_prev_hid, sel_ptrs, 15, stream, err)) return false;

    std::map<int32_t, std::vector<float>> emb_table;
    auto get_emb = [&](int32_t tok) -> const std::vector<float>& {
        auto it = emb_table.find(tok);
        if (it != emb_table.end()) return it->second;
        std::vector<float> v((size_t) E);
        for (int i = 0; i < E; ++i) {
            const uint32_t h = (uint32_t) tok * 2654435761u ^ (uint32_t) i * 2246822519u;
            v[(size_t) i] = ((float) (h & 0xffffu) / 65536.0f - 0.5f) * 0.4f;
        }
        return emb_table.emplace(tok, std::move(v)).first->second;
    };

    DflyQsaRunner runner;
    if (!runner.init(&w, err)) {
        std::printf("FAIL  %s: runner.init: %s\n", label, err.c_str());
        return false;
    }
    runner.set_trunk_attn_opt(trunk_attn_opt);
    runner.set_test_callbacks(
        [&](int32_t tok, float* dev_out, void* st) {
            const auto& v = get_emb(tok);
            return cudaMemcpyAsync(dev_out, v.data(), (size_t) E * 4, cudaMemcpyHostToDevice, (cudaStream_t) st) ==
                   cudaSuccess;
        },
        [&](const float* dev_h, int32_t& tok_out, void* st) {
            std::vector<float> h((size_t) E);
            if (cudaMemcpyAsync(h.data(), dev_h, (size_t) E * 4, cudaMemcpyDeviceToHost, (cudaStream_t) st) !=
                    cudaSuccess ||
                cudaStreamSynchronize((cudaStream_t) st) != cudaSuccess)
                return false;
            if (!dfly2_test::finite_values(h)) return false;
            int best = 0;
            for (int i = 1; i < E; ++i)
                if (h[(size_t) i] > h[(size_t) best]) best = i;
            tok_out = 100 + best;
            return true;
        });

    int32_t gpu_ids[kDflyQsaDrafts] = {};
    float gpu_confs[kDflyQsaDrafts] = {};
    int gpu_made = 0;
    const int32_t anchor = 42;
    const int64_t pos = 16;
    if (!runner.draft(tap, anchor, pos, kDflyQsaDrafts, ss, 0, stream, gpu_ids, gpu_confs, gpu_made, err)) {
        std::printf("FAIL  %s: runner.draft: %s\n", label, err.c_str());
        return false;
    }
    std::vector<float> gpu_z((size_t) S * E);
    if (!runner.copy_block_hidden(gpu_z.data(), S, stream, err) || cudaStreamSynchronize(stream) != cudaSuccess)
        return false;

    const auto ls = runner.linear_stats();
    const auto ts = runner.trunk_stats();
#ifdef DFLY_TEST_WRAP
    if (ncfg.head || ncfg.trunk) {
        int32_t ids[kDflyQsaDrafts] = {};
        float confs[kDflyQsaDrafts] = {};
        int made = 0;
        std::vector<float> z(gpu_z.size());
        capture = &trace;
        const bool ok = runner.draft(tap, anchor, pos, kDflyQsaDrafts, ss, 0, stream, ids, confs, made, err);
        capture = nullptr;
        if (!ok || !runner.copy_block_hidden(z.data(), S, stream, err) ||
            cudaStreamSynchronize(stream) != cudaSuccess || made != gpu_made ||
            std::memcmp(z.data(), gpu_z.data(), z.size() * sizeof(float)) ||
            std::memcmp(ids, gpu_ids, sizeof(ids)) || std::memcmp(confs, gpu_confs, sizeof(confs))) {
            std::printf("FAIL  %s: capture replay mismatch\n", label);
            return false;
        }
    }
#endif
    cudaStreamDestroy(stream);
    cudaFree(d_prev_hid);
    cudaFree(d_sel);

    // Verify exact dispatch proof (linear_stats + trunk_stats)
#ifdef DFLY_TEST_WRAP
    struct ResetTrace { ~ResetTrace() { reference = nullptr; } } reset_trace;
    reference = &trace;
#endif
    const bool lin_ok =
        ls.draft_windows == 1 && ls.head_steps == kDflyQsaDrafts && ls.fallback_bf16_matrices == 0 &&
        ls.trunk_nvfp4_launches == (ncfg.trunk ? 21 : 0) &&
        ls.trunk_nvfp4_matrices == (ncfg.trunk ? 36 : 0) &&
        ls.trunk_bf16_launches == (ncfg.trunk ? 0 : 36) &&
        ls.trunk_bf16_matrices == (ncfg.trunk ? 0 : 36) &&
        ls.head_nvfp4_launches == (ncfg.head ? (1 + 4 * kDflyQsaDrafts) : 0) &&
        ls.head_nvfp4_matrices == (ncfg.head ? (2 + 5 * kDflyQsaDrafts) : 0) &&
        ls.head_bf16_launches == (ncfg.head ? 0 : (2 + 5 * kDflyQsaDrafts)) &&
        ls.head_bf16_matrices == (ncfg.head ? 0 : (2 + 5 * kDflyQsaDrafts));
    const bool trk_ok = trunk_attn_opt
        ? (ts.control_calls == 0 && ts.opt_calls == 5 && ts.fallback_calls == 0)
        : (ts.control_calls == 5 && ts.opt_calls == 0 && ts.fallback_calls == 0);

    // Independent FP64 CPU reference (with exact dequantized NVFP4 planes for packed matrices & BF16 act rounding)
    const auto& em0_f = get_emb(anchor);
    const auto& mask_f = get_emb(d.mask_id);
    std::vector<double> X((size_t) S * E, 0.0);
    for (int r = 1; r < S; ++r)
        for (int i = 0; i < E; ++i) X[(size_t) r * E + i] = (double) mask_f[(size_t) i];
    std::vector<double> e0_d(em0_f.begin(), em0_f.end()), ph_d(h_prev_hid.begin(), h_prev_hid.end());
    std::vector<double> cat(2 * E), fused(E);
    cpu_rmsnorm(e0_d.data(), cpu_w.at("mtp_fusion.enorm.weight"), d.rms_eps, cat.data(), E);
    cpu_rmsnorm(ph_d.data(), cpu_w.at("mtp_fusion.hnorm.weight"), d.rms_eps, cat.data() + E, E);
    cpu_linear_bf16_act(cat.data(), cpu_w.at("mtp_fusion.eh_proj.weight"), fused.data(), 1, E, 2 * E, ncfg.trunk);
    const auto& gate_v = cpu_w.at("mtp_fusion.gate");
    for (int i = 0; i < E; ++i) X[(size_t) i] = e0_d[(size_t) i] + gate_v[(size_t) i] * fused[(size_t) i];

    std::vector<double> xn((size_t) S * E), qraw((size_t) S * 2 * Q), q((size_t) S * Q);
    std::vector<double> kl((size_t) S * KV), vl((size_t) S * KV), att((size_t) S * Q), ag((size_t) S * Q);
    std::vector<double> oo((size_t) S * E), mg((size_t) S * F), mu((size_t) S * F), mh((size_t) S * F);
    for (int l = 0; l < d.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (int r = 0; r < S; ++r)
            cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w.at(p + "input_layernorm.weight"), d.rms_eps,
                        xn.data() + (size_t) r * E, E);
        cpu_linear_bf16_act(xn.data(), cpu_w.at(p + "self_attn.q_proj.weight"), qraw.data(), S, 2 * Q, E, ncfg.trunk);
        cpu_linear_bf16_act(xn.data(), cpu_w.at(p + "self_attn.k_proj.weight"), kl.data(), S, KV, E, ncfg.trunk);
        cpu_linear_bf16_act(xn.data(), cpu_w.at(p + "self_attn.v_proj.weight"), vl.data(), S, KV, E, ncfg.trunk);
        for (int r = 0; r < S; ++r)
            for (int h = 0; h < NH; ++h)
                for (int k = 0; k < HD; ++k)
                    q[((size_t) r * NH + h) * HD + k] = qraw[((size_t) r * NH + h) * (2 * HD) + k];
        for (int r = 0; r < S; ++r) {
            for (int h = 0; h < NH; ++h)
                cpu_rmsnorm(q.data() + ((size_t) r * NH + h) * HD, cpu_w.at(p + "self_attn.q_norm.weight"), d.rms_eps,
                            q.data() + ((size_t) r * NH + h) * HD, HD);
            cpu_partial_rope(q.data() + (size_t) r * Q, NH, HD, d.rot_dim, (int) (pos + r), d.rope_theta);
            for (int h = 0; h < NKV; ++h)
                cpu_rmsnorm(kl.data() + ((size_t) r * NKV + h) * HD, cpu_w.at(p + "self_attn.k_norm.weight"), d.rms_eps,
                            kl.data() + ((size_t) r * NKV + h) * HD, HD);
            cpu_partial_rope(kl.data() + (size_t) r * KV, NKV, HD, d.rot_dim, (int) (pos + r), d.rope_theta);
        }
        cpu_gqa(q.data(), kvs[l], sel, kl.data(), vl.data(), S, S, NH, NKV, HD, att.data());
        for (int r = 0; r < S; ++r)
            for (int h = 0; h < NH; ++h)
                for (int k = 0; k < HD; ++k) {
                    const double gv = qraw[((size_t) r * NH + h) * (2 * HD) + HD + k];
                    ag[((size_t) r * NH + h) * HD + k] = att[((size_t) r * NH + h) * HD + k] * cpu_sigmoid(gv);
                }
        cpu_linear_bf16_act(ag.data(), cpu_w.at(p + "self_attn.o_proj.weight"), oo.data(), S, E, Q, ncfg.trunk);
        for (size_t i = 0; i < X.size(); ++i) X[i] += oo[i];
        for (int r = 0; r < S; ++r)
            cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w.at(p + "post_attention_layernorm.weight"), d.rms_eps,
                        xn.data() + (size_t) r * E, E);
        cpu_linear_bf16_act(xn.data(), cpu_w.at(p + "mlp.gate_proj.weight"), mg.data(), S, F, E, ncfg.trunk);
        cpu_linear_bf16_act(xn.data(), cpu_w.at(p + "mlp.up_proj.weight"), mu.data(), S, F, E, ncfg.trunk);
        for (size_t i = 0; i < mh.size(); ++i) mh[i] = cpu_silu(mg[i]) * mu[i];
        cpu_linear_bf16_act(mh.data(), cpu_w.at(p + "mlp.down_proj.weight"), oo.data(), S, E, F, ncfg.trunk);
        for (size_t i = 0; i < X.size(); ++i) X[i] += oo[i];
    }

    std::vector<double> z_ref((size_t) S * E);
    for (int r = 0; r < S; ++r)
        cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w.at("norm.weight"), d.rms_eps, z_ref.data() + (size_t) r * E, E);

    // HC reference
    std::vector<double> hn((size_t) S * E), hkl((size_t) S * KV), hvl((size_t) S * KV);
    for (int r = 0; r < S; ++r)
        cpu_rmsnorm(z_ref.data() + (size_t) r * E, cpu_w.at("hidden_correction.hidden_norm.weight"), d.rms_eps,
                    hn.data() + (size_t) r * E, E);
    cpu_linear_bf16_act(hn.data(), cpu_w.at("hidden_correction.attention.k_in.weight"), hkl.data(), S, KV, E, ncfg.head);
    cpu_linear_bf16_act(hn.data(), cpu_w.at("hidden_correction.attention.v_in.weight"), hvl.data(), S, KV, E, ncfg.head);
    for (int r = 0; r < S; ++r) {
        for (int h = 0; h < NKV; ++h)
            cpu_rmsnorm(hkl.data() + ((size_t) r * NKV + h) * HD, cpu_w.at("hidden_correction.attention.k_norm.weight"),
                        d.rms_eps, hkl.data() + ((size_t) r * NKV + h) * HD, HD);
        cpu_partial_rope(hkl.data() + (size_t) r * KV, NKV, HD, d.rot_dim, (int) (pos + r), d.rope_theta);
    }

    int32_t cpu_ids[kDflyQsaDrafts] = {};
    double cpu_confs[kDflyQsaDrafts] = {};
    int32_t prev = anchor;
    for (int j = 0; j < kDflyQsaDrafts; ++j) {
        const int sr = j + 1;
        const auto& pf = get_emb(prev);
        std::vector<double> pe_d(pf.begin(), pf.end()), en_d((size_t) E);
        cpu_rmsnorm(pe_d.data(), cpu_w.at("hidden_correction.embed_norm.weight"), d.rms_eps, en_d.data(), E);
        for (int i = 0; i < E; ++i) {
            cat[(size_t) i] = hn[(size_t) sr * E + i];
            cat[(size_t) (E + i)] = en_d[(size_t) i];
        }
        std::vector<double> hg(C), hu(C), hs(C), hd_out(E), hq(Q), ha(Q), ho(E), hh(E);
        cpu_linear_bf16_act(cat.data(), cpu_w.at("hidden_correction.gate_proj.weight"), hg.data(), 1, C, 2 * E, ncfg.head);
        cpu_linear_bf16_act(cat.data(), cpu_w.at("hidden_correction.up_proj.weight"), hu.data(), 1, C, 2 * E, ncfg.head);
        for (int i = 0; i < C; ++i) hs[(size_t) i] = cpu_silu(hg[(size_t) i]) * hu[(size_t) i];
        cpu_linear_bf16_act(hs.data(), cpu_w.at("hidden_correction.down_proj.weight"), hd_out.data(), 1, E, C, ncfg.head);
        cpu_linear_bf16_act(cat.data(), cpu_w.at("hidden_correction.attention.q_in.weight"), hq.data(), 1, Q, 2 * E, ncfg.head);
        for (int h = 0; h < NH; ++h)
            cpu_rmsnorm(hq.data() + (size_t) h * HD, cpu_w.at("hidden_correction.attention.q_norm.weight"), d.rms_eps,
                        hq.data() + (size_t) h * HD, HD);
        cpu_partial_rope(hq.data(), NH, HD, d.rot_dim, (int) (pos + sr), d.rope_theta);
        cpu_gqa(hq.data(), kvs[d.layers - 1], sel, hkl.data(), hvl.data(), sr + 1, 1, NH, NKV, HD, ha.data());
        cpu_linear_bf16_act(ha.data(), cpu_w.at("hidden_correction.attention.o_proj.weight"), ho.data(), 1, E, Q, ncfg.head);
        for (int i = 0; i < E; ++i) hh[(size_t) i] = z_ref[(size_t) sr * E + i] + hd_out[(size_t) i] + ho[(size_t) i];
        double dot = cpu_w.at("confidence_head.proj.bias")[0];
        const auto& cw = cpu_w.at("confidence_head.proj.weight");
        for (int i = 0; i < E; ++i) dot += hh[(size_t) i] * cw[(size_t) i];
        if (!dfly2_test::finite_values(hh) || !std::isfinite(dot)) return false;
        cpu_confs[j] = cpu_sigmoid(dot);
        int best = 0;
        for (int i = 1; i < E; ++i)
            if (hh[(size_t) i] > hh[(size_t) best]) best = i;
        cpu_ids[j] = 100 + best;
        prev = cpu_ids[j];
    }

    if (gpu_made != kDflyQsaDrafts || !dfly2_test::finite_values(gpu_z) ||
        !dfly2_test::finite_values(z_ref)) return false;
    double max_z_err = 0.0, max_conf_err = 0.0;
    for (size_t i = 0; i < gpu_z.size(); ++i)
        max_z_err = std::max(max_z_err, std::fabs((double) gpu_z[i] - z_ref[i]));
    bool tok_eq = (gpu_made == kDflyQsaDrafts);
    for (int j = 0; j < gpu_made; ++j) {
        if (!std::isfinite(gpu_confs[j]) || !std::isfinite(cpu_confs[j])) return false;
        max_conf_err = std::max(max_conf_err, std::fabs((double) gpu_confs[j] - cpu_confs[j]));
        if (gpu_ids[j] != cpu_ids[j]) tok_eq = false;
    }

    bool act_ok = true;
#ifdef DFLY_TEST_WRAP
    act_ok = trace.errors == 0 && trace.cursor == trace.inputs.size() &&
             trace.cursor == (size_t) (ls.trunk_nvfp4_matrices + ls.head_nvfp4_matrices) &&
             ((ncfg.head || ncfg.trunk) == (trace.checked > 0));
    if (!act_ok || !lin_ok || !trk_ok)
        std::printf("FAIL  %s: linear=%d attention=%d matrices=%zu checked=%zu edges=%zu errors=%zu\n",
                    label, lin_ok, trk_ok, trace.cursor, trace.checked, trace.edges, trace.errors);
#endif
    const bool pass = act_ok && lin_ok && trk_ok && tok_eq && max_z_err < 2e-3 && max_conf_err < 2e-3;
    std::printf("%s  %-34s  z_err=%.2e  conf_err=%.2e  tok_eq=%s  packed=%d/%d  "
                "tr(fp4=%lld/%lld,bf16=%lld)  hd(fp4=%lld/%lld,bf16=%lld)  fb=%lld\n",
                pass ? "ok  " : "FAIL", label, max_z_err, max_conf_err, tok_eq ? "yes" : "NO",
                ps.trunk_packed, ps.head_packed,
                (long long) ls.trunk_nvfp4_launches, (long long) ls.trunk_nvfp4_matrices,
                (long long) ls.trunk_bf16_matrices,
                (long long) ls.head_nvfp4_launches, (long long) ls.head_nvfp4_matrices,
                (long long) ls.head_bf16_matrices,
                (long long) ls.fallback_bf16_matrices);
    return pass;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;

    // Initialize identity M-RoPE + QSA RoPE scaling.
    const int64_t max_pos = 128;
    bk::RopeScaling rs{};
    rs.freq_base = 1e7;
    bk::rope_scaling_set(rs);
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> h_mrope((size_t) max_pos * 3);
    for (int64_t p = 0; p < max_pos; ++p)
        h_mrope[(size_t) p * 3] = h_mrope[(size_t) p * 3 + 1] = h_mrope[(size_t) p * 3 + 2] = (int32_t) p;
    if (cudaMalloc(&d_mrope, h_mrope.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d_mrope, h_mrope.data(), h_mrope.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
        return 1;
    bk::mrope_table_set(d_mrope);

    Rng rng;
    int fails = 0;
    auto run = [&](bool ok) { if (!ok) ++fails; };

    // Section 1: Isolated nvfp4p::from_bf16 + wgemm::gemm(Format::Nvfp4) across all 7 unique DFly2-QSA shapes
    run(test_isolated_nvfp4_shape("iso_zero_256x256_T1", 256, 256, 1, true, rng));
    run(test_isolated_nvfp4_shape("iso_q_proj_8192x2048_T8", 8192, 2048, 8, false, rng));
    run(test_isolated_nvfp4_shape("iso_kv_proj_512x2048_T8", 512, 2048, 8, false, rng));
    run(test_isolated_nvfp4_shape("iso_o_proj_2048x4096_T8", 2048, 4096, 8, false, rng));
    run(test_isolated_nvfp4_shape("iso_mlp_gu_6144x2048_T8", 6144, 2048, 8, false, rng));
    run(test_isolated_nvfp4_shape("iso_mlp_down_2048x6144_T8", 2048, 6144, 8, false, rng));
    run(test_isolated_nvfp4_shape("iso_hc_q_in_4096x4096_T1", 4096, 4096, 1, false, rng));
    run(test_isolated_nvfp4_shape("iso_hc_down_2048x2048_T1", 2048, 2048, 1, false, rng));

    // Section 2: End-to-end 5-layer trunk + 7-step HC parity & dispatch proof across all 4 opt-in configs
    run(run_e2e_nvfp4_case("e2e_fp16_bf16_ctrl", false, {false, false}, true));
    run(run_e2e_nvfp4_case("e2e_fp16_nvfp4_trunk_only", false, {true, false}, true));
    run(run_e2e_nvfp4_case("e2e_fp16_nvfp4_head_only", false, {false, true}, true));
    run(run_e2e_nvfp4_case("e2e_fp16_nvfp4_trunk_and_head", false, {true, true}, true));
    run(run_e2e_nvfp4_case("e2e_int8_nvfp4_trunk_and_head", true, {true, true}, true));
    run(run_e2e_nvfp4_case("e2e_int8_nvfp4_ctrl_attn", true, {true, true}, false));

    cudaFree(d_mrope);
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
