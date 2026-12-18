#include "dfly2_parity_checks.hpp"
#include <cstdio>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } } while (0)

int main() {
    using namespace dfly2_test;
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(finite_values(std::vector<float>{1,0,-1}));
    CHECK(!finite_values(std::vector<float>{1,nan,-1}));
    CHECK(!finite_values(std::vector<double>{1,std::numeric_limits<double>::infinity()}));
    constexpr std::size_t rows = 256, k = 128, base = rows*k/2;
    std::vector<uint16_t> src(rows*k);
    std::vector<uint8_t> planes(rows*k/16*9);
    auto valid = [&](float gs = 1.f) { return packed_bytes_match(src, planes, gs, rows, k); };
    CHECK(valid());
    CHECK(!valid(nan) && !valid(0.f) && !valid(2.f));
    auto put = [&](std::size_t at, float value) {
        src[at] = static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
        return bf16_value(src[at]) == value;
    };
    CHECK(put(0,2688.f) && put(1,-2688.f));
    planes[0] = 0xf7;
    planes[base] = 126;
    // Last 128-row tile, second K tile, row 33 and group 2. Scale 1.
    const std::size_t i = 161*k + 96, s = base + 3*512 + 16 + 4 + 2;
    CHECK(put(i,6.f) && put(i+1,-1.25f) && put(i+2,1.75f) && put(i+3,-.25f));
    planes[i/2] = 0xa7;
    planes[i/2+1] = 0x04;
    planes[s] = 56;
    CHECK(valid());
    planes[i/2] ^= 0x80;
    CHECK(!valid());
    planes[i/2] ^= 0x80;
    planes[s] = 127;
    CHECK(!valid());
    planes[s] = 56;
    CHECK(valid());
    src.back() = 0x7fc0;
    CHECK(!valid());
    src.back() = 0;
    planes.pop_back();
    CHECK(!valid());
    std::puts("DFly2 finite checks, planes, ties, layout and corruption cases passed");
}
