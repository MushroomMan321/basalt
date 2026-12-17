// include/basalt/kernels/cpu/swiglu.hpp - the SwiGLU of the CPU's expert rows: one expression for every row kernel.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::cpu {

/// Which activation a layer's experts take. All off: silu(g) * u.
struct SwiGlu {
    float limit = 0.f;                ///< > 0: g capped above at it and u clamped to [-limit, limit] first (the limited SwiGLU)
    float gate_softcap = 0.f;         ///< > 0: the softcapped SwiGLU instead, as the card's grouped experts compute it:
    float up_softcap = 0.f;           ///< h = cg tanh(g / cg) * sigmoid(g) * cu tanh(u / cu), the sigmoid on the raw gate
    bool gelu = false;                ///< the GELU gate (tanh form) instead: h = gelu_tanh(g) * u, as the card's grouped experts
    float clamped_relu2_limit = 0.f;  ///< > 0: non-gated Clamped-ReLU^2: relu(bf16(c * tanh(x / c)))^2
};

// Round FP32 to BF16 (RTNE) and back to FP32, matching the BF16 rounding point before relu^2.
static inline float bf16_round_f32(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u = (u + rounding_bias) & 0xFFFF0000u;
    float out = 0.f;
    std::memcpy(&out, &u, sizeof out);
    return out;
}

static inline float clamped_relu2(float limit, float x) {
    const float c = limit > 0.f ? bf16_round_f32(limit * std::tanh(x / limit)) : x;
    const float r = c > 0.f ? c : 0.f;
    return r * r;
}

// static: every kernel's object keeps its own copy, built for that object's instruction set
static inline float swiglu(const SwiGlu& s, float g, float u) {
    if (s.clamped_relu2_limit > 0.f) return clamped_relu2(s.clamped_relu2_limit, g);
    if (s.gelu) return 0.5f * g * (1.f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    if (s.gate_softcap > 0.f) {
        const float uc = s.up_softcap > 0.f ? s.up_softcap * std::tanh(u / s.up_softcap) : u;
        return (s.gate_softcap * std::tanh(g / s.gate_softcap)) * (1.f / (1.f + std::exp(-g))) * uc;
    }
    if (s.limit > 0.f) {
        g = std::fmin(g, s.limit);
        u = std::fmax(std::fmin(u, s.limit), -s.limit);
    }
    return (g / (1.f + std::exp(-g))) * u;
}

}  // namespace basalt::kernels::cpu
