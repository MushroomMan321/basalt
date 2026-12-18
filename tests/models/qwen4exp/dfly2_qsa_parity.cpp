// tests/models/qwen4exp/dfly2_qsa_parity.cpp - Synthetic GPU vs FP64 CPU reference parity for BF16 DFly2-QSA:
// tests FP16 & INT8 (kv_q8) paged target QSA KV caches with non-identity page_table, dense & sparse selections,
// Slot-0 Anchor Fusion, 5-layer bidirectional GQA + partial RoPE, 7-step causal AttentiveCorrectionQSA,
// and optional D0c confidence clipping.
#include "basalt/models/qwen4exp/decode/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include "dfly2_parity_checks.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <string>
#include <vector>

namespace {

using namespace basalt::models::qwen4exp;

void print_cuda_err(const char* label, const char* op, cudaError_t e) {
    std::printf("FAIL  %s: %s failed: %s (%d): %s\n",
                label, op, cudaGetErrorName(e), static_cast<int>(e), cudaGetErrorString(e));
}

bool cuda_context_failed(cudaError_t& out_err) {
    out_err = cudaPeekAtLastError();
    if (out_err != cudaSuccess) return true;
    out_err = cudaDeviceSynchronize();
    return out_err != cudaSuccess;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_f16(float x) {
    __half h = __float2half_rn(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float f16_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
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

void cpu_linear(const double* x, const std::vector<double>& W, double* y, int R, int out_d, int in_d) {
    for (int r = 0; r < R; ++r) {
        for (int o = 0; o < out_d; ++o) {
            double acc = 0.0;
            const double* xr = x + (size_t) r * in_d;
            const double* wo = W.data() + (size_t) o * in_d;
            for (int k = 0; k < in_d; ++k) acc += xr[k] * wo[k];
            y[(size_t) r * out_d + o] = acc;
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

struct SynthKv {
    bool kv_int8 = false;
    int max_cells = 128;
    int page_size = 4;   // matches qsa_real_shapes().page_size (qsa.hpp:112) and dfly2_qsa.cpp:52
    int n_kv_heads = 2;
    int hd = 256;
    std::vector<int32_t> page_table;
    std::vector<double> k_ref;   // [max_cells, n_kv_heads, hd] exact dequantized values
    std::vector<double> v_ref;
    uint16_t* d_kp = nullptr;
    uint16_t* d_vp = nullptr;
    int8_t* d_kq = nullptr;
    int8_t* d_vq = nullptr;
    uint16_t* d_ks = nullptr;
    uint16_t* d_vs = nullptr;
    int32_t* d_pt = nullptr;

    void release() {
        if (d_kp) cudaFree(d_kp);
        if (d_vp) cudaFree(d_vp);
        if (d_kq) cudaFree(d_kq);
        if (d_vq) cudaFree(d_vq);
        if (d_ks) cudaFree(d_ks);
        if (d_vs) cudaFree(d_vs);
        if (d_pt) cudaFree(d_pt);
        d_kp = d_vp = d_ks = d_vs = nullptr;
        d_kq = d_vq = nullptr;
        d_pt = nullptr;
    }
    ~SynthKv() { release(); }

    bool init(bool int8_mode, Rng& rng, int cells = 128, int unmapped_page = -1, cudaError_t* out_err = nullptr) {
        auto fail_cuda = [&](cudaError_t e) -> bool {
            if (out_err) *out_err = e;
            return false;
        };
        if (out_err) *out_err = cudaSuccess;
        kv_int8 = int8_mode;
        max_cells = cells;
        const int n_pages = max_cells / page_size;
        page_table.resize((size_t) n_pages);
        // Non-identity reversed page permutation to verify page_table indirection!
        for (int p = 0; p < n_pages; ++p) page_table[(size_t) p] = (p == unmapped_page) ? -1 : (n_pages - 1 - p);

        const size_t total_elems = (size_t) max_cells * n_kv_heads * hd;
        k_ref.assign(total_elems, 0.0);
        v_ref.assign(total_elems, 0.0);

        cudaError_t ce = cudaMalloc(&d_pt, (size_t) n_pages * sizeof(int32_t));
        if (ce != cudaSuccess) return fail_cuda(ce);
        ce = cudaMemcpy(d_pt, page_table.data(), (size_t) n_pages * sizeof(int32_t), cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) return fail_cuda(ce);

        if (!kv_int8) {
            std::vector<uint16_t> h_kp(total_elems, 0), h_vp(total_elems, 0);
            for (int c = 0; c < max_cells; ++c) {
                const int phys_page = page_table[(size_t) (c / page_size)];
                if (phys_page < 0) continue;
                const int off = c % page_size;
                for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                    const size_t phys_row = ((size_t) phys_page * n_kv_heads + kvh) * page_size + off;
                    const size_t log_row = (size_t) c * n_kv_heads + kvh;
                    for (int d = 0; d < hd; ++d) {
                        const uint16_t kh = f32_to_f16(rng.next_f32(-0.4f, 0.4f));
                        const uint16_t vh = f32_to_f16(rng.next_f32(-0.4f, 0.4f));
                        h_kp[phys_row * hd + d] = kh;
                        h_vp[phys_row * hd + d] = vh;
                        k_ref[log_row * hd + d] = (double) f16_to_f32(kh);
                        v_ref[log_row * hd + d] = (double) f16_to_f32(vh);
                    }
                }
            }
            if ((ce = cudaMalloc(&d_kp, total_elems * 2)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMalloc(&d_vp, total_elems * 2)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_kp, h_kp.data(), total_elems * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_vp, h_vp.data(), total_elems * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
        } else {
            const int ng = hd / basalt::kernels::KV_Q8_GROUP;
            std::vector<int8_t> h_kq(total_elems, 0), h_vq(total_elems, 0);
            std::vector<uint16_t> h_ks((size_t) max_cells * n_kv_heads * ng, 0);
            std::vector<uint16_t> h_vs((size_t) max_cells * n_kv_heads * ng, 0);
            for (int c = 0; c < max_cells; ++c) {
                const int phys_page = page_table[(size_t) (c / page_size)];
                if (phys_page < 0) continue;
                const int off = c % page_size;
                for (int kvh = 0; kvh < n_kv_heads; ++kvh) {
                    const size_t phys_row = ((size_t) phys_page * n_kv_heads + kvh) * page_size + off;
                    const size_t log_row = (size_t) c * n_kv_heads + kvh;
                    for (int g = 0; g < ng; ++g) {
                        const uint16_t ks = f32_to_f16(rng.next_f32(0.002f, 0.01f));
                        const uint16_t vs = f32_to_f16(rng.next_f32(0.002f, 0.01f));
                        h_ks[phys_row * ng + g] = ks;
                        h_vs[phys_row * ng + g] = vs;
                        const double ksf = (double) f16_to_f32(ks);
                        const double vsf = (double) f16_to_f32(vs);
                        for (int j = 0; j < basalt::kernels::KV_Q8_GROUP; ++j) {
                            const int d = g * basalt::kernels::KV_Q8_GROUP + j;
                            const int8_t kc = (int8_t) ((int) (rng.next_u32() % 201u) - 100);
                            const int8_t vc = (int8_t) ((int) (rng.next_u32() % 201u) - 100);
                            h_kq[phys_row * hd + d] = kc;
                            h_vq[phys_row * hd + d] = vc;
                            k_ref[log_row * hd + d] = (double) kc * ksf;
                            v_ref[log_row * hd + d] = (double) vc * vsf;
                        }
                    }
                }
            }
            if ((ce = cudaMalloc(&d_kq, total_elems)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMalloc(&d_vq, total_elems)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMalloc(&d_ks, h_ks.size() * 2)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMalloc(&d_vs, h_vs.size() * 2)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_kq, h_kq.data(), total_elems, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_vq, h_vq.data(), total_elems, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
            if ((ce = cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return fail_cuda(ce);
        }
        return true;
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

void cpu_gqa(const double* Q_in, const SynthKv& kv, const std::vector<int32_t>& sel,
             const double* K_loc, const double* V_loc, int n_q, int s_loc,
             int n_heads, int n_kv_heads, int hd, double* out) {
    const int n_sel = (int) sel.size();
    const int g = n_heads / n_kv_heads;
    const double scale = 1.0 / std::sqrt((double) hd);
    for (int qi = 0; qi < n_q; ++qi) {
        for (int h = 0; h < n_heads; ++h) {
            const int kvh = h / g;
            const double* q = Q_in + ((size_t) qi * n_heads + h) * hd;
            const int total = n_sel + s_loc;
            std::vector<double> scores((size_t) total);
            double mx = -1e30;
            for (int t = 0; t < total; ++t) {
                const double* k = t < n_sel
                                      ? (kv.k_ref.data() + ((size_t) sel[(size_t) t] * n_kv_heads + kvh) * hd)
                                      : (K_loc + ((size_t) (t - n_sel) * n_kv_heads + kvh) * hd);
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) dot += q[d] * k[d];
                scores[(size_t) t] = dot * scale;
                mx = std::max(mx, scores[(size_t) t]);
            }
            double sum = 0.0;
            for (int t = 0; t < total; ++t) {
                scores[(size_t) t] = std::exp(scores[(size_t) t] - mx);
                sum += scores[(size_t) t];
            }
            double* o = out + ((size_t) qi * n_heads + h) * hd;
            for (int d = 0; d < hd; ++d) o[d] = 0.0;
            for (int t = 0; t < total; ++t) {
                const double w = scores[(size_t) t] / sum;
                const double* v = t < n_sel
                                      ? (kv.v_ref.data() + ((size_t) sel[(size_t) t] * n_kv_heads + kvh) * hd)
                                      : (V_loc + ((size_t) (t - n_sel) * n_kv_heads + kvh) * hd);
                for (int d = 0; d < hd; ++d) o[d] += w * v[d];
            }
        }
    }
}

bool run_case(const char* label, bool kv_int8, int64_t pos, const std::vector<int32_t>& sel_cells, float conf_clip,
              bool trunk_opt = false) {
    Rng rng;
    rng.s ^= (uint64_t) pos * 0x9e3779b97f4a7c15ull ^ (kv_int8 ? 0x55aa55aaull : 0x11223344ull);

    DflyQsaDims dims;
    dims.conf_clip = conf_clip;
    DflyQsaWeights W;
    std::string err;
    if (!W.allocate_for_test(dims, err)) {
        std::printf("FAIL  %s: allocate_for_test: %s\n", label, err.c_str());
        return false;
    }

    // Populate synthetic BF16 weights on both host (FP64 exact BF16-rounded) and device.
    std::map<std::string, std::vector<double>> cpu_w;
    for (const auto& sp : dfly2_qsa_specs(dims)) {
        uint64_t ne = 1;
        for (uint64_t v : sp.shape) ne *= v;
        std::vector<double> host_d(ne);
        if (sp.f32) {
            std::vector<float> f32(ne);
            for (uint64_t i = 0; i < ne; ++i) {
                const uint16_t raw = f32_to_bf16(rng.next_f32(-0.08f, 0.08f));
                const float val = sp.add_one ? dfly2_qsa_norm_weight(raw) : bf16_to_f32(raw);
                f32[i] = val;
                host_d[i] = (double) val;
            }
            if (cudaMemcpy(W.slot(sp.name), f32.data(), ne * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        } else {
            std::vector<uint16_t> bf16(ne);
            for (uint64_t i = 0; i < ne; ++i) {
                const uint16_t raw = f32_to_bf16(rng.next_f32(-0.03f, 0.03f));
                bf16[i] = raw;
                host_d[i] = (double) bf16_to_f32(raw);
            }
            if (cudaMemcpy(W.slot(sp.name), bf16.data(), ne * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
        cpu_w[sp.name] = std::move(host_d);
    }

    // Synthetic target QSA states for all 10 QSA slots (upper 5 slots 5..9 populated).
    std::vector<SynthKv> kvs(5);
    std::vector<basalt::core::QsaState> qsa_states(10);
    for (int i = 0; i < 5; ++i) {
        cudaError_t kv_err = cudaSuccess;
        if (!kvs[(size_t) i].init(kv_int8, rng, 128, -1, &kv_err)) {
            print_cuda_err(label, "SynthKv::init", kv_err);
            return false;
        }
        qsa_states[(size_t) (5 + i)] = kvs[(size_t) i].make_state();
    }
    basalt::core::SessionState ss{};
    ss.qsa_states = qsa_states.data();
    ss.qsa_ord0 = 0;
    ss.qsa_alloc = 10;

    // Synthetic hidden state h_{a-1}, embeddings, and linear head (small test vocab = 64).
    const int E = dims.E;
    const int S = dims.block_size;
    const int V = 64;
    std::vector<float> h_prev_f(E);
    std::vector<double> h_prev(E);
    for (int i = 0; i < E; ++i) { h_prev_f[i] = rng.next_f32(-0.5f, 0.5f); h_prev[i] = (double) h_prev_f[i]; }

    std::vector<std::vector<float>> emb_table(V + 1, std::vector<float>(E));
    for (int t = 0; t <= V; ++t)
        for (int i = 0; i < E; ++i) emb_table[(size_t) t][(size_t) i] = rng.next_f32(-0.4f, 0.4f);
    std::vector<std::vector<double>> head_W(V, std::vector<double>(E));
    for (int v = 0; v < V; ++v)
        for (int i = 0; i < E; ++i) head_W[(size_t) v][(size_t) i] = (double) rng.next_f32(-0.2f, 0.2f);

    const int32_t anchor = 7;
    auto emb_idx = [&](int32_t tok) -> int { return tok == dims.mask_id ? V : (tok % V); };

    // Populate slot tap on GPU
    float* d_hprev = nullptr;
    int32_t* d_sel = nullptr;
    if (cudaMalloc(&d_hprev, (size_t) E * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sel, (size_t) dims.topk_cap * sizeof(int32_t)) != cudaSuccess) return false;
    cudaMemcpy(d_hprev, h_prev_f.data(), (size_t) E * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sel, sel_cells.data(), sel_cells.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::printf("FAIL  %s: cudaStreamCreateWithFlags failed\n", label);
        cudaFree(d_hprev);
        cudaFree(d_sel);
        return false;
    }
    struct StreamGuard {
        cudaStream_t s = nullptr;
        ~StreamGuard() { if (s) cudaStreamDestroy(s); }
    } stream_guard{stream};

    DflyQsaSlotTap tap;
    if (!tap.init(dims, err)) { std::printf("FAIL  %s: tap init: %s\n", label, err.c_str()); cudaFree(d_hprev); cudaFree(d_sel); return false; }
    // For sparse test where sel_cells.size() < pos, capture directly via prefill helper using committed_pos = sel_cells.size() - 1
    // Wait: tap.valid_for(pos) requires committed_pos == pos - 1 and sel_n == min(pos, cap).
    // When testing sparse indices (pos > sel_cells.size()), pad sel_cells to min(pos, cap) with valid cell ids!
    const int32_t* sel_ptrs[5] = {d_sel, d_sel, d_sel, d_sel, d_sel};
    if (!tap.capture_verify_row(d_hprev, sel_ptrs, pos - 1, stream, err)) {
        std::printf("FAIL  %s: tap capture: %s\n", label, err.c_str());
        cudaFree(d_hprev);
        cudaFree(d_sel);
        return false;
    }

    DflyQsaRunner runner;
    if (!runner.init(&W, err)) { std::printf("FAIL  %s: runner init: %s\n", label, err.c_str()); cudaFree(d_hprev); cudaFree(d_sel); return false; }
    runner.set_trunk_attn_opt(trunk_opt);
    runner.set_test_callbacks(
        [&](int32_t tok, float* dev_out, void* st) -> bool {
            const auto& row = emb_table[(size_t) emb_idx(tok)];
            return cudaMemcpyAsync(dev_out, row.data(), (size_t) E * sizeof(float),
                                   cudaMemcpyHostToDevice, (cudaStream_t) st) == cudaSuccess;
        },
        [&](const float* dev_h, int32_t& tok_out, void* st) -> bool {
            std::vector<float> hh(E);
            if (cudaMemcpyAsync(hh.data(), dev_h, (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess ||
                cudaStreamSynchronize((cudaStream_t) st) != cudaSuccess) return false;
            int best = 0;
            double best_v = -1e30;
            for (int v = 0; v < V; ++v) {
                double acc = 0.0;
                for (int i = 0; i < E; ++i) acc += (double) hh[(size_t) i] * head_W[(size_t) v][(size_t) i];
                if (!std::isfinite(acc)) return false;
                if (acc > best_v) { best_v = acc; best = v; }
            }
            tok_out = best;
            return true;
        });

    int32_t gpu_ids[7] = {};
    float gpu_conf[7] = {};
    int gpu_made = 0;
    if (!runner.draft(tap, anchor, pos, 7, ss, 0, stream, gpu_ids, gpu_conf, gpu_made, err)) {
        std::printf("FAIL  %s: runner.draft: %s\n", label, err.c_str());
        cudaFree(d_hprev);
        cudaFree(d_sel);
        return false;
    }
    std::vector<float> gpu_z((size_t) S * E);
    runner.copy_block_hidden(gpu_z.data(), S, stream, err);
    cudaFree(d_hprev);
    cudaFree(d_sel);

    // ---- Exact FP64 CPU reference ----
    std::vector<double> X((size_t) S * E);
    for (int i = 0; i < E; ++i) X[i] = (double) emb_table[(size_t) emb_idx(anchor)][(size_t) i];
    for (int b = 1; b < S; ++b)
        for (int i = 0; i < E; ++i) X[(size_t) b * E + i] = (double) emb_table[(size_t) V][(size_t) i];

    // Slot-0 Anchor Fusion: x0 = e(anchor) + gate * eh_proj(enorm(e) :: hnorm(h_{a-1}))
    std::vector<double> e0_n(E), h_n(E), cat(2 * E), fused(E);
    cpu_rmsnorm(X.data(), cpu_w["mtp_fusion.enorm.weight"], dims.rms_eps, e0_n.data(), E);
    cpu_rmsnorm(h_prev.data(), cpu_w["mtp_fusion.hnorm.weight"], dims.rms_eps, h_n.data(), E);
    std::copy(e0_n.begin(), e0_n.end(), cat.begin());
    std::copy(h_n.begin(), h_n.end(), cat.begin() + E);
    cpu_linear(cat.data(), cpu_w["mtp_fusion.eh_proj.weight"], fused.data(), 1, E, 2 * E);
    for (int i = 0; i < E; ++i) X[i] += cpu_w["mtp_fusion.gate"][i] * fused[i];

    // 5 Bidirectional GQA layers
    const int NH = dims.heads, NKV = dims.kv_heads, HD = dims.head_dim, F = dims.ffn;
    const int Q = NH * HD, KV = NKV * HD;
    std::vector<double> xn((size_t) S * E), qraw((size_t) S * 2 * Q), q((size_t) S * Q), gate((size_t) S * Q);
    std::vector<double> kloc((size_t) S * KV), vloc((size_t) S * KV), attn((size_t) S * Q), o((size_t) S * E);
    std::vector<double> mg((size_t) S * F), mu((size_t) S * F), mh((size_t) S * F), mo((size_t) S * E);

    for (int l = 0; l < dims.layers; ++l) {
        const std::string pfx = "layers." + std::to_string(l) + ".";
        for (int r = 0; r < S; ++r)
            cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w[pfx + "input_layernorm.weight"], dims.rms_eps,
                        xn.data() + (size_t) r * E, E);
        cpu_linear(xn.data(), cpu_w[pfx + "self_attn.q_proj.weight"], qraw.data(), S, 2 * Q, E);
        cpu_linear(xn.data(), cpu_w[pfx + "self_attn.k_proj.weight"], kloc.data(), S, KV, E);
        cpu_linear(xn.data(), cpu_w[pfx + "self_attn.v_proj.weight"], vloc.data(), S, KV, E);
        for (int r = 0; r < S; ++r) {
            for (int h = 0; h < NH; ++h) {
                for (int d = 0; d < HD; ++d) {
                    q[((size_t) r * NH + h) * HD + d] = qraw[((size_t) r * NH + h) * 2 * HD + d];
                    gate[((size_t) r * NH + h) * HD + d] = qraw[((size_t) r * NH + h) * 2 * HD + HD + d];
                }
                cpu_rmsnorm(q.data() + ((size_t) r * NH + h) * HD, cpu_w[pfx + "self_attn.q_norm.weight"],
                            dims.rms_eps, q.data() + ((size_t) r * NH + h) * HD, HD);
            }
            for (int kvh = 0; kvh < NKV; ++kvh) {
                cpu_rmsnorm(kloc.data() + ((size_t) r * NKV + kvh) * HD, cpu_w[pfx + "self_attn.k_norm.weight"],
                            dims.rms_eps, kloc.data() + ((size_t) r * NKV + kvh) * HD, HD);
            }
            cpu_partial_rope(q.data() + (size_t) r * Q, NH, HD, dims.rot_dim, (int) (pos + r), dims.rope_theta);
            cpu_partial_rope(kloc.data() + (size_t) r * KV, NKV, HD, dims.rot_dim, (int) (pos + r), dims.rope_theta);
        }
        cpu_gqa(q.data(), kvs[(size_t) l], sel_cells, kloc.data(), vloc.data(), S, S, NH, NKV, HD, attn.data());
        for (size_t i = 0; i < (size_t) S * Q; ++i) attn[i] *= cpu_sigmoid(gate[i]);
        cpu_linear(attn.data(), cpu_w[pfx + "self_attn.o_proj.weight"], o.data(), S, E, Q);
        for (size_t i = 0; i < (size_t) S * E; ++i) X[i] += o[i];

        for (int r = 0; r < S; ++r)
            cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w[pfx + "post_attention_layernorm.weight"], dims.rms_eps,
                        xn.data() + (size_t) r * E, E);
        cpu_linear(xn.data(), cpu_w[pfx + "mlp.gate_proj.weight"], mg.data(), S, F, E);
        cpu_linear(xn.data(), cpu_w[pfx + "mlp.up_proj.weight"], mu.data(), S, F, E);
        for (size_t i = 0; i < (size_t) S * F; ++i) mh[i] = cpu_silu(mg[i]) * mu[i];
        cpu_linear(mh.data(), cpu_w[pfx + "mlp.down_proj.weight"], mo.data(), S, E, F);
        for (size_t i = 0; i < (size_t) S * E; ++i) X[i] += mo[i];
    }

    std::vector<double> Z((size_t) S * E);
    for (int r = 0; r < S; ++r)
        cpu_rmsnorm(X.data() + (size_t) r * E, cpu_w["norm.weight"], dims.rms_eps, Z.data() + (size_t) r * E, E);

    if (!dfly2_test::finite_values(Z) || !dfly2_test::finite_values(gpu_z)) return false;
    double max_z_err = 0.0;
    for (size_t i = 0; i < (size_t) S * E; ++i) max_z_err = std::max(max_z_err, std::fabs(Z[i] - (double) gpu_z[i]));

    // Sequential 7-step HC + causal AttentiveCorrectionQSA
    std::vector<double> h_norm((size_t) S * E), hc_kloc((size_t) S * KV), hc_vloc((size_t) S * KV);
    for (int r = 0; r < S; ++r)
        cpu_rmsnorm(Z.data() + (size_t) r * E, cpu_w["hidden_correction.hidden_norm.weight"], dims.rms_eps, h_norm.data() + (size_t) r * E, E);
    cpu_linear(h_norm.data(), cpu_w["hidden_correction.attention.k_in.weight"], hc_kloc.data(), S, KV, E);
    cpu_linear(h_norm.data(), cpu_w["hidden_correction.attention.v_in.weight"], hc_vloc.data(), S, KV, E);
    for (int r = 0; r < S; ++r) {
        for (int kvh = 0; kvh < NKV; ++kvh)
            cpu_rmsnorm(hc_kloc.data() + ((size_t) r * NKV + kvh) * HD, cpu_w["hidden_correction.attention.k_norm.weight"],
                        dims.rms_eps, hc_kloc.data() + ((size_t) r * NKV + kvh) * HD, HD);
        cpu_partial_rope(hc_kloc.data() + (size_t) r * KV, NKV, HD, dims.rot_dim, (int) (pos + r), dims.rope_theta);
    }

    std::vector<int32_t> cpu_ids;
    std::vector<double> cpu_confs;
    int32_t prev = anchor;
    for (int j = 0; j < 7; ++j) {
        const int slot = j + 1;
        std::vector<double> pe(E), en(E), hc_cat(2 * E), hg(E), hu(E), hs(E), hd_out(E);
        for (int i = 0; i < E; ++i) pe[i] = (double) emb_table[(size_t) emb_idx(prev)][(size_t) i];
        cpu_rmsnorm(pe.data(), cpu_w["hidden_correction.embed_norm.weight"], dims.rms_eps, en.data(), E);
        std::copy(h_norm.begin() + (size_t) slot * E, h_norm.begin() + (size_t) (slot + 1) * E, hc_cat.begin());
        std::copy(en.begin(), en.end(), hc_cat.begin() + E);

        cpu_linear(hc_cat.data(), cpu_w["hidden_correction.gate_proj.weight"], hg.data(), 1, E, 2 * E);
        cpu_linear(hc_cat.data(), cpu_w["hidden_correction.up_proj.weight"], hu.data(), 1, E, 2 * E);
        for (int i = 0; i < E; ++i) hs[i] = cpu_silu(hg[i]) * hu[i];
        cpu_linear(hs.data(), cpu_w["hidden_correction.down_proj.weight"], hd_out.data(), 1, E, E);

        std::vector<double> hq(Q), ha(Q), ho(E);
        cpu_linear(hc_cat.data(), cpu_w["hidden_correction.attention.q_in.weight"], hq.data(), 1, Q, 2 * E);
        for (int h = 0; h < NH; ++h)
            cpu_rmsnorm(hq.data() + (size_t) h * HD, cpu_w["hidden_correction.attention.q_norm.weight"], dims.rms_eps,
                        hq.data() + (size_t) h * HD, HD);
        cpu_partial_rope(hq.data(), NH, HD, dims.rot_dim, (int) (pos + slot), dims.rope_theta);
        // Causal intra-block prefix: slot j attends to local slots [0..slot] inclusive (slot + 1 entries).
        cpu_gqa(hq.data(), kvs[4], sel_cells, hc_kloc.data(), hc_vloc.data(), 1, slot + 1, NH, NKV, HD, ha.data());
        cpu_linear(ha.data(), cpu_w["hidden_correction.attention.o_proj.weight"], ho.data(), 1, E, Q);

        std::vector<double> h_j(E);
        for (int i = 0; i < E; ++i) h_j[i] = Z[(size_t) slot * E + i] + hd_out[i] + ho[i];

        double logit = cpu_w["confidence_head.proj.bias"][0];
        for (int i = 0; i < E; ++i) logit += h_j[i] * cpu_w["confidence_head.proj.weight"][i];
        if (!std::isfinite(logit)) return false;
        const double prob = cpu_sigmoid(logit);
        if (conf_clip > 0.0f && prob < (double) conf_clip) break;

        int best = 0;
        double best_v = -1e30;
        for (int v = 0; v < V; ++v) {
            double acc = 0.0;
            for (int i = 0; i < E; ++i) acc += h_j[i] * head_W[(size_t) v][(size_t) i];
            if (!std::isfinite(acc)) return false;
            if (acc > best_v) { best_v = acc; best = v; }
        }
        cpu_ids.push_back(best);
        cpu_confs.push_back(prob);
        prev = best;
    }

    double max_c_err = 0.0;
    bool tok_ok = (gpu_made == (int) cpu_ids.size());
    for (int j = 0; j < gpu_made && j < (int) cpu_ids.size(); ++j) {
        if (gpu_ids[j] != cpu_ids[(size_t) j]) tok_ok = false;
        if (!std::isfinite(gpu_conf[j]) || !std::isfinite(cpu_confs[(size_t) j])) return false;
        max_c_err = std::max(max_c_err, std::fabs(cpu_confs[(size_t) j] - (double) gpu_conf[j]));
    }
    const DflyQsaTrunkStats& tst = runner.trunk_stats();
    const bool dispatch_ok = (tst.draft_windows == 1 && tst.total_calls() == dims.layers && tst.fallback_calls == 0 &&
                              (trunk_opt ? (tst.opt_calls == dims.layers && tst.control_calls == 0)
                                         : (tst.control_calls == dims.layers && tst.opt_calls == 0)));
    const bool pass = max_z_err < 2e-3 && max_c_err < 2e-3 && tok_ok && dispatch_ok;
    std::printf("%s  %-28s  z_err=%.2e  conf_err=%.2e  made=%d/%zu  tok_eq=%s  disp(c=%lld,o=%lld,fb=%lld)\n",
                pass ? "ok  " : "FAIL", label, max_z_err, max_c_err, gpu_made, cpu_ids.size(),
                tok_ok ? "yes" : "NO", (long long) tst.control_calls, (long long) tst.opt_calls,
                (long long) tst.fallback_calls);
    return pass;
}

// Direct kernel parity: dfly2_qsa_gqa_attn_trunk_opt vs frozen gqa_block_kernel vs FP64 CPU reference,
// including non-multiple n_ctx (65, 2051), masked cells (-1), unmapped pages (-1), zero n_ctx, and null/short/unaligned scratch fallback.
enum class ScratchCase { Valid, Null, Short, Unaligned };

bool run_trunk_kernel_parity(const char* label, bool kv_int8, int max_cells, int unmapped_page,
                             const std::vector<int32_t>& sel_cells, ScratchCase scratch_case,
                             basalt::kernels::DflyQsaTrunkDispatch expected_dispatch, int prefix = 0) {
    const int S = prefix ? 1 : 8;
    const int local = prefix ? prefix : S;
    constexpr int NH = 16, NKV = 2, HD = 256;
    const float scale = 1.0f / std::sqrt((float) HD);
    Rng rng;
    rng.s ^= (uint64_t) max_cells * 0x517cc1b727220a95ull ^ (kv_int8 ? 0xdeadbeefull : 0xfeedfaceull) ^ (uint64_t) sel_cells.size();

    SynthKv kv;
    cudaError_t kv_err = cudaSuccess;
    if (!kv.init(kv_int8, rng, max_cells, unmapped_page, &kv_err)) {
        print_cuda_err(label, "SynthKv::init", kv_err);
        return false;
    }
    basalt::kernels::DflyQsaKvView view{};
    view.kv_int8 = kv_int8;
    view.k_pool = kv.d_kp;
    view.v_pool = kv.d_vp;
    view.k_q = kv.d_kq;
    view.v_q = kv.d_vq;
    view.k_scale = kv.d_ks;
    view.v_scale = kv.d_vs;
    view.page_table = kv.d_pt;
    view.page_size = kv.page_size;

    std::vector<float> h_q((size_t) S * NH * HD), h_kl((size_t) local * NKV * HD), h_vl((size_t) local * NKV * HD);
    for (float& v : h_q) v = rng.next_f32(-0.5f, 0.5f);
    for (float& v : h_kl) v = rng.next_f32(-0.4f, 0.4f);
    for (float& v : h_vl) v = rng.next_f32(-0.4f, 0.4f);

    float *d_q = nullptr, *d_kl = nullptr, *d_vl = nullptr, *d_out_ref = nullptr, *d_out_opt = nullptr, *d_scr = nullptr;
    int32_t* d_sel = nullptr;
    const int64_t scr_floats = basalt::kernels::dfly2_qsa_trunk_opt_scratch_floats(S, NH, HD, prefix != 0);
    const size_t alloc_scr_floats = (size_t) scr_floats + (scratch_case == ScratchCase::Unaligned ? 4u : 0u);
    cudaStream_t stream = nullptr;

    auto cleanup = [&]() {
        if (d_q) cudaFree(d_q);
        if (d_kl) cudaFree(d_kl);
        if (d_vl) cudaFree(d_vl);
        if (d_out_ref) cudaFree(d_out_ref);
        if (d_out_opt) cudaFree(d_out_opt);
        if (d_scr) cudaFree(d_scr);
        if (d_sel) cudaFree(d_sel);
        if (stream) cudaStreamDestroy(stream);
    };

    cudaError_t setup_err = cudaSuccess;
    const char* setup_op = "setup";
    auto step = [&](const char* op, cudaError_t e) -> bool {
        if (e != cudaSuccess) {
            setup_op = op;
            setup_err = e;
            return false;
        }
        return true;
    };
    const bool ok = step("cudaStreamCreateWithFlags", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))
                 && step("cudaMalloc(d_q)", cudaMalloc(&d_q, h_q.size() * 4))
                 && step("cudaMalloc(d_kl)", cudaMalloc(&d_kl, h_kl.size() * 4))
                 && step("cudaMalloc(d_vl)", cudaMalloc(&d_vl, h_vl.size() * 4))
                 && step("cudaMalloc(d_out_ref)", cudaMalloc(&d_out_ref, h_q.size() * 4))
                 && step("cudaMalloc(d_out_opt)", cudaMalloc(&d_out_opt, h_q.size() * 4))
                 && step("cudaMalloc(d_scr)", cudaMalloc(&d_scr, alloc_scr_floats * 4))
                 && step("cudaMalloc(d_sel)", cudaMalloc(&d_sel, std::max<size_t>(sel_cells.size(), 1) * 4))
                 && step("cudaMemcpy(d_q)", cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice))
                 && step("cudaMemcpy(d_kl)", cudaMemcpy(d_kl, h_kl.data(), h_kl.size() * 4, cudaMemcpyHostToDevice))
                 && step("cudaMemcpy(d_vl)", cudaMemcpy(d_vl, h_vl.data(), h_vl.size() * 4, cudaMemcpyHostToDevice))
                 && (sel_cells.empty() || step("cudaMemcpy(d_sel)", cudaMemcpy(d_sel, sel_cells.data(), sel_cells.size() * 4, cudaMemcpyHostToDevice)));
    if (!ok) {
        print_cuda_err(label, setup_op, setup_err);
        cleanup();
        return false;
    }

    const int n_ctx = (int) sel_cells.size();
    float* use_scr = (scratch_case == ScratchCase::Null)      ? nullptr
                   : (scratch_case == ScratchCase::Unaligned) ? (d_scr + 2)  // +8B: 8 mod 16 misaligned for float4
                                                              : d_scr;
    const int64_t use_floats = (scratch_case == ScratchCase::Null)  ? 0
                             : (scratch_case == ScratchCase::Short) ? (scr_floats - 1)
                                                                    : scr_floats;
    basalt::kernels::DflyQsaTrunkDispatch got_dispatch = basalt::kernels::DflyQsaTrunkDispatch::ControlBlock;
    try {
        basalt::kernels::dfly2_qsa_gqa_attn(d_q, view, d_sel, n_ctx, d_kl, d_vl, local, S, NH, NKV, HD, scale,
                                            prefix ? d_scr : nullptr, d_out_ref, stream);
        got_dispatch = basalt::kernels::dfly2_qsa_gqa_attn_trunk_opt(
            d_q, view, d_sel, n_ctx, d_kl, d_vl, local, S, NH, NKV, HD, scale, use_scr, use_floats, d_out_opt, stream, prefix != 0);
    } catch (const std::exception& ex) {
        std::printf("FAIL  %s: kernel launch threw: %s\n", label, ex.what());
        cleanup();
        return false;
    }

    std::vector<float> h_ref(h_q.size()), h_opt(h_q.size());
    const cudaError_t cp_ref_err = cudaMemcpyAsync(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost, stream);
    const cudaError_t cp_opt_err = cudaMemcpyAsync(h_opt.data(), d_out_opt, h_opt.size() * 4, cudaMemcpyDeviceToHost, stream);
    const cudaError_t sync_err = cudaStreamSynchronize(stream);

    cleanup();
    if (cp_ref_err != cudaSuccess) {
        print_cuda_err(label, "cudaMemcpyAsync(d_out_ref)", cp_ref_err);
        return false;
    }
    if (cp_opt_err != cudaSuccess) {
        print_cuda_err(label, "cudaMemcpyAsync(d_out_opt)", cp_opt_err);
        return false;
    }
    if (sync_err != cudaSuccess) {
        print_cuda_err(label, "cudaStreamSynchronize", sync_err);
        return false;
    }

    // Exact FP64 reference respecting cell < 0 and page_table[page] < 0 masks
    std::vector<int32_t> valid_sel;
    for (int32_t cell : sel_cells) {
        if (cell < 0 || cell >= max_cells) continue;
        if (kv.page_table[(size_t) (cell / kv.page_size)] < 0) continue;
        valid_sel.push_back(cell);
    }
    std::vector<double> q_d(h_q.begin(), h_q.end()), kl_d(h_kl.begin(), h_kl.end()), vl_d(h_vl.begin(), h_vl.end());
    std::vector<double> cpu_out(h_q.size(), 0.0);
    cpu_gqa(q_d.data(), kv, valid_sel, kl_d.data(), vl_d.data(), S, local, NH, NKV, HD, cpu_out.data());

    double max_opt_vs_ref = 0.0, max_opt_vs_cpu = 0.0;
    bool finite = true;
    for (size_t i = 0; i < h_opt.size(); ++i) {
        if (!std::isfinite(h_opt[i]) || !std::isfinite(h_ref[i]) || !std::isfinite(cpu_out[i])) finite = false;
        max_opt_vs_ref = std::max(max_opt_vs_ref, std::fabs((double) h_opt[i] - (double) h_ref[i]));
        max_opt_vs_cpu = std::max(max_opt_vs_cpu, std::fabs((double) h_opt[i] - cpu_out[i]));
    }
    const bool disp_match = (got_dispatch == expected_dispatch);
    const bool pass = finite && disp_match && max_opt_vs_ref < 5e-5 && max_opt_vs_cpu < 5e-5;
    std::printf("%s  %-32s  opt_vs_blk=%.2e  opt_vs_fp64=%.2e  n_ctx=%d  disp=%d(exp=%d)\n",
                pass ? "ok  " : "FAIL", label, max_opt_vs_ref, max_opt_vs_cpu, n_ctx,
                (int) got_dispatch, (int) expected_dispatch);
    return pass;
}

// A separated winner in the last tile, or a tie across tiles. Only the shortlisted rows
// are rescored exactly. General shortlist recall is a separate model-level measurement.
bool screen_parity(int width, int rows, bool tie) {
    namespace bk = basalt::kernels;
    struct W { uint16_t scale; int8_t qs[32]; };
    struct X { uint16_t scale, sum; int8_t qs[32]; };
    static_assert(sizeof(W) == 34 && sizeof(X) == 36);
    const int nb = width / 32;
    const int expected = tie ? 3 : rows - 1;
    std::vector<X> x(nb);
    std::vector<W> row(nb);
    double reference = 0;
    for (int b = 0; b < nb; ++b) {
        row[b].scale = f32_to_f16(0.125f);
        x[b].scale = f32_to_f16(0.0625f);
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            const int v = ((b * 17 + j * 7) % 31) - 15;
            row[b].qs[j] = (int8_t) v;
            x[b].qs[j] = (int8_t) v;
            sum += v;
            reference += v * v / 128.0;
        }
        x[b].sum = f32_to_f16(sum / 16.0f);
    }
    struct Device {
        cudaStream_t stream = nullptr;
        void *w = nullptr, *x = nullptr, *proxy = nullptr;
        int32_t* pick = nullptr;
        float *logits = nullptr, *score = nullptr;
        ~Device() {
            if (stream) cudaStreamDestroy(stream);
            cudaFree(w); cudaFree(x); cudaFree(proxy); cudaFree(pick); cudaFree(logits); cudaFree(score);
        }
    } d;
    const size_t stride = sizeof(W) * nb, bytes = stride * rows;
    if (!bk::q80_screen_supported(width) || bk::q80_screen_supported(2560) ||
        bk::q80_screen_scratch_bytes(rows) > rows * sizeof(float) ||
        cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d.w, bytes) != cudaSuccess || cudaMalloc(&d.x, sizeof(X) * nb) != cudaSuccess ||
        cudaMalloc(&d.proxy, bk::q80_screen_bytes(width, rows)) != cudaSuccess ||
        cudaMalloc(&d.pick, sizeof(int32_t)) != cudaSuccess || cudaMalloc(&d.score, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d.logits, sizeof(float) * rows) != cudaSuccess) return false;
    auto put = [&](int id) {
        return cudaMemcpyAsync((char*) d.w + id * stride, row.data(), stride, cudaMemcpyHostToDevice, d.stream);
    };
    if (cudaMemsetAsync(d.w, 0, bytes, d.stream) != cudaSuccess || put(rows - 1) != cudaSuccess ||
        (tie && put(expected) != cudaSuccess) ||
        cudaMemcpyAsync(d.x, x.data(), sizeof(X) * nb, cudaMemcpyHostToDevice, d.stream) != cudaSuccess) return false;
    bk::q80_screen_pack(d.w, width, rows, d.proxy, d.stream);
    bk::native_mmvq(8, d.w, d.x, d.logits, width, rows, 1, d.stream);
    std::vector<float> logits(rows);
    if (cudaMemcpyAsync(logits.data(), d.logits, sizeof(float) * rows, cudaMemcpyDeviceToHost, d.stream) != cudaSuccess ||
        cudaStreamSynchronize(d.stream) != cudaSuccess) return false;
    if (!dfly2_test::finite_values(logits)) return false;
    const int best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    if (best != expected || logits[best] != reference) return false;
    for (bool use_pdl : {false, true}) {
        int32_t id = -1;
        float score = 0;
        bk::PdlScope pdl(use_pdl, true);
        bk::q80_screen_top1(d.proxy, d.w, d.x, width, rows, d.logits, d.pick, d.stream, d.score);
        if (cudaMemcpyAsync(&id, d.pick, sizeof(id), cudaMemcpyDeviceToHost, d.stream) != cudaSuccess ||
            cudaMemcpyAsync(&score, d.score, sizeof(score), cudaMemcpyDeviceToHost, d.stream) != cudaSuccess ||
            cudaStreamSynchronize(d.stream) != cudaSuccess || id != best || score != logits[best]) return false;
    }
    std::printf("PASS  screen width=%d rows=%d tie=%d id=%d exact=%.5f\n", width, rows, (int) tie, best, reference);
    return true;
}

}  // namespace

int main() {
    // Initialize identity M-RoPE + QSA RoPE scaling before running GPU kernels.
    const int64_t max_pos = 256;
    basalt::kernels::RopeScaling rs{};
    rs.freq_base = 1e7;
    basalt::kernels::rope_scaling_set(rs);
    int32_t* d_mrope = nullptr;
    std::vector<int32_t> h_mrope((size_t) max_pos * 3);
    for (int64_t p = 0; p < max_pos; ++p) h_mrope[(size_t) p * 3] = h_mrope[(size_t) p * 3 + 1] = h_mrope[(size_t) p * 3 + 2] = (int32_t) p;
    cudaMalloc(&d_mrope, h_mrope.size() * sizeof(int32_t));
    cudaMemcpy(d_mrope, h_mrope.data(), h_mrope.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    basalt::kernels::mrope_table_set(d_mrope);

    std::vector<int32_t> dense16(16);
    for (int i = 0; i < 16; ++i) dense16[(size_t) i] = i;
    std::vector<int32_t> dense48(48);
    for (int i = 0; i < 48; ++i) dense48[(size_t) i] = i;
    // Non-contiguous/permuted selection spanning multiple reversed KV pages
    std::vector<int32_t> sparse32(32);
    for (int i = 0; i < 32; ++i) sparse32[(size_t) i] = (i * 3 + 1) % 96;

    // Production-scale 2051-cell selection + non-multiple 65-cell masked selection + zero/all-masked edge cases
    std::vector<int32_t> prod2051(2051);
    for (int i = 0; i < 2051; ++i) prod2051[(size_t) i] = (i * 7 + 3) % 2100;
    std::vector<int32_t> masked65(65);
    for (int i = 0; i < 65; ++i) masked65[(size_t) i] = (i % 7 == 0) ? -1 : ((i * 5 + 2) % 128);
    std::vector<int32_t> all_masked(19, -1);
    std::vector<int32_t> empty_sel;

    int fails = 0;
    bool bailed = false;
    auto run_step = [&](const char* name, auto&& fn) {
        if (bailed) return;
        if (!fn()) {
            ++fails;
            cudaError_t ctx_err = cudaSuccess;
            if (cuda_context_failed(ctx_err)) {
                std::printf("BAIL  %s: CUDA context failure (%s (%d): %s); aborting remaining cases\n",
                            name, cudaGetErrorName(ctx_err), static_cast<int>(ctx_err), cudaGetErrorString(ctx_err));
                bailed = true;
            }
        }
    };

    run_step("q80_screen_2048", [] { return screen_parity(2048, 248320, false); });
    run_step("q80_screen_2048_tail", [] { return screen_parity(2048, 67, true); });
    run_step("q80_screen_3072_tail", [] { return screen_parity(3072, 67, false); });
    using D = basalt::kernels::DflyQsaTrunkDispatch;
    // Direct trunk kernel parity: optimized split-K KV-grouped vs frozen gqa_block_kernel vs FP64 CPU reference
    for (int prefix = 2; prefix <= 8; ++prefix) {
        for (bool int8 : {false, true}) {
            const std::string name = std::string("head_grouped_") + (int8 ? "int8_" : "fp16_") + std::to_string(prefix);
            run_step(name.c_str(), [&]() {
                return run_trunk_kernel_parity(name.c_str(), int8, 2100, -1, prod2051, ScratchCase::Valid, D::OptSplitK, prefix);
            });
        }
    }
    run_step("head_short", [&]() { return run_trunk_kernel_parity("head_short", true, 128, 3, masked65, ScratchCase::Short, D::FallbackShortScratch, 3); });
    run_step("head_masked", [&]() { return run_trunk_kernel_parity("head_masked", false, 128, 3, masked65, ScratchCase::Valid, D::OptSplitK, 7); });
    run_step("trunk_opt_fp16_n2051", [&]() { return run_trunk_kernel_parity("trunk_opt_fp16_n2051", false, 2100, -1, prod2051, ScratchCase::Valid, D::OptSplitK); });
    run_step("trunk_opt_int8_n2051", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_n2051", true, 2100, -1, prod2051, ScratchCase::Valid, D::OptSplitK); });
    run_step("trunk_opt_fp16_masked65_unmap", [&]() { return run_trunk_kernel_parity("trunk_opt_fp16_masked65_unmap", false, 128, 3, masked65, ScratchCase::Valid, D::OptSplitK); });
    run_step("trunk_opt_int8_masked65_unmap", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_masked65_unmap", true, 128, 3, masked65, ScratchCase::Valid, D::OptSplitK); });
    run_step("trunk_opt_int8_all_masked", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_all_masked", true, 128, -1, all_masked, ScratchCase::Valid, D::OptSplitK); });
    run_step("trunk_opt_fp16_zero_ctx", [&]() { return run_trunk_kernel_parity("trunk_opt_fp16_zero_ctx", false, 128, -1, empty_sel, ScratchCase::Valid, D::FallbackEmptyCtx); });
    run_step("trunk_opt_int8_null_scratch_fb", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_null_scratch_fb", true, 128, -1, masked65, ScratchCase::Null, D::FallbackNullScratch); });
    run_step("trunk_opt_int8_short_scratch_fb", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_short_scratch_fb", true, 128, -1, masked65, ScratchCase::Short, D::FallbackShortScratch); });
    run_step("trunk_opt_int8_unaligned_scratch_fb", [&]() { return run_trunk_kernel_parity("trunk_opt_int8_unaligned_scratch_fb", true, 128, -1, masked65, ScratchCase::Unaligned, D::FallbackUnalignedScratch); });

    // End-to-end 5-layer trunk + 7-step HC parity (control baseline)
    run_step("fp16_paged_dense16_noclip", [&]() { return run_case("fp16_paged_dense16_noclip", false, 16, dense16, 0.0f, false); });
    run_step("int8_paged_dense16_noclip", [&]() { return run_case("int8_paged_dense16_noclip", true, 16, dense16, 0.0f, false); });
    run_step("int8_paged_dense48_clip05", [&]() { return run_case("int8_paged_dense48_clip05", true, 48, dense48, 0.5f, false); });
    run_step("int8_paged_sparse32_noclip", [&]() { return run_case("int8_paged_sparse32_noclip", true, 32, sparse32, 0.0f, false); });

    // End-to-end 5-layer trunk + 7-step HC parity (opt-in split-K trunk enabled)
    run_step("opt_fp16_paged_dense16_noclip", [&]() { return run_case("opt_fp16_paged_dense16_noclip", false, 16, dense16, 0.0f, true); });
    run_step("opt_int8_paged_dense16_noclip", [&]() { return run_case("opt_int8_paged_dense16_noclip", true, 16, dense16, 0.0f, true); });
    run_step("opt_int8_paged_dense48_clip05", [&]() { return run_case("opt_int8_paged_dense48_clip05", true, 48, dense48, 0.5f, true); });
    run_step("opt_int8_paged_sparse32_noclip", [&]() { return run_case("opt_int8_paged_sparse32_noclip", true, 32, sparse32, 0.0f, true); });

    cudaFree(d_mrope);
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
