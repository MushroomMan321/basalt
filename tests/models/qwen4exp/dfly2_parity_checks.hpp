#pragma once

// Host-only checks for synthetic DFly2 parity. Reject NaNs before max or argmax.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace dfly2_test {
template<class T>
bool finite_values(const std::vector<T>& xs) {
    return std::all_of(xs.begin(), xs.end(), [](T v) { return std::isfinite(v); });
}

inline float bf16_value(uint16_t word) {
    return std::bit_cast<float>(static_cast<uint32_t>(word) << 16);
}

// Find the nearest code in a monotone unsigned table. Resolve ties to even.
template<std::size_t N>
unsigned nearest(float x, const std::array<float, N>& table) {
    auto it = std::lower_bound(table.begin(), table.end(), x);
    if (it == table.end()) return N - 1;
    const unsigned i = static_cast<unsigned>(it - table.begin());
    if (!i) return 0;
    const float midpoint = 0.5f * (table[i - 1] + table[i]);
    return x < midpoint || (x == midpoint && (i & 1u)) ? i - 1 : i;
}

// Compare the packed bytes to the BF16 input independently of device dequantization.
// Intended for the bounded synthetic distributions used in the parity test.
inline bool packed_bytes_match(const std::vector<uint16_t>& src, const std::vector<uint8_t>& planes,
                               float gs, std::size_t rows, std::size_t k) {
    if (!rows || !k || rows % 128 || k % 64 || src.size() / k != rows || src.size() % k ||
        planes.size() != src.size() / 16 * 9 || !std::isfinite(gs) || gs <= 0) return false;
    float amax = 0;
    for (auto v : src) {
        const float x = bf16_value(v);
        if (!std::isfinite(x)) return false;
        amax = std::max(amax, std::abs(x));
    }
    if (gs != (amax ? amax / 2688.f : 1.f)) return false;
    std::array<float, 127> scale{};
    for (unsigned i = 0; i < scale.size(); ++i)
        scale[i] = i < 8 ? std::ldexp(float(i), -9) : std::ldexp(float(8 + i % 8), int(i / 8) - 10);
    constexpr std::array<float, 8> levels{0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (std::size_t i = 0; i < src.size(); i += 16) {
        const auto row = i / k, col = i % k;
        const auto tile = (row / 128) * (k / 64) + col / 64;
        const auto offset = 512 * tile + 16 * (row % 32) + 4 * (row / 32 % 4) + col / 16 % 4;
        float peak = 0;
        for (auto j = i; j < i + 16; ++j) peak = std::max(peak, std::abs(bf16_value(src[j])));
        const auto s = nearest(peak / (6.f * gs), scale);
        if (planes[src.size()/2 + offset] != s) return false;
        const float inv = s ? 1.f / (scale[s] * gs) : 0.f;
        for (auto j = i; j < i + 16; ++j) {
            const float x = bf16_value(src[j]) * inv;
            const auto code = nearest(std::abs(x), levels);
            const auto expected = code | ((code && x < 0) ? 8u : 0u);
            if (((planes[j/2] >> (4*(j%2))) & 15u) != expected) return false;
        }
    }
    return true;
}
}  // namespace dfly2_test
