// Activation parity helper by Lasse (Maxrio9) and Niklas Lenz (Nipale-ai).
#pragma once
#include <cmath>
#include <cstdint>
#include <bit>
#include <algorithm>
namespace dfly2_test {
inline float widen_bf16(uint16_t bits) {
    return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16);
}
inline uint16_t round_bf16(double x) {
    const uint32_t u = std::bit_cast<uint32_t>(static_cast<float>(x));
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// BF16 spacing shrinks toward zero. Monotone round-to-nearest-even maps the
// FP32 reduction interval to every reachable BF16 value, including edge ties.
inline bool valid_activation(double x, uint16_t nearest, uint16_t observed) {
    const double a = widen_bf16(nearest), b = widen_bf16(observed);
    if (!std::isfinite(x) || !std::isfinite(a) || !std::isfinite(b)) return false;
    if (std::abs(x) > widen_bf16(0x7f7f) || nearest != round_bf16(x)) return false;
    if (a == b) return true;
    const double budget = 2e-5 * std::max(1.0, std::abs(x));
    return widen_bf16(round_bf16(x - budget)) <= b && b <= widen_bf16(round_bf16(x + budget));
}
}  // namespace dfly2_test
