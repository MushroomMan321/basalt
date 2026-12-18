#pragma once

#include "basalt/kernels/f16_bits.hpp"
#include <cstdint>

namespace basalt::kernels {

// GGML Q8_0 -> Q4_0, selecting the first signed maximum in each 32-weight block.
// Signed scale makes the maximum magnitude exactly representable at code zero.
// Integer arithmetic fixes tie behavior across host and device.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline void dfly2_q4_block(const uint8_t* src, uint8_t* dst) {
    const auto* q = reinterpret_cast<const int8_t*>(src + 2);
    int peak = 0;
    for (int i = 0; i < 32; ++i) {
        const int v = q[i];
        if ((v < 0 ? -v : v) > (peak < 0 ? -peak : peak)) peak = v;
    }
    const float d = f32_from_f16(uint16_t(src[0]) | (uint16_t(src[1]) << 8));
    const uint16_t scale = f16_from_f32(d * (float(peak) * -0.125f));
    dst[0] = uint8_t(scale);
    dst[1] = uint8_t(scale >> 8);
    const int mag = peak < 0 ? -peak : peak;
    for (int i = 0; i < 16; ++i) {
        int packed = 0;
        for (int j = 0; j < 2; ++j) {
            const int v = q[i + j * 16];
            const int offset = peak < 0 ? v : -v;
            const int code = mag && (scale & 0x7fff) ? (17 * mag + 16 * offset) / (2 * mag) : 8;
            packed |= (code > 15 ? 15 : code) << (j * 4);
        }
        dst[2 + i] = uint8_t(packed);
    }
}

}  // namespace basalt::kernels
