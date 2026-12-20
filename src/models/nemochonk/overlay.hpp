// src/models/nemochonk/overlay.hpp - Calibrated EXL3 trunk/head overlay (.ncto v1) reader and device buffer layout.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

inline constexpr char kOverlayMagic[8] = {'N', 'C', 'T', 'O', '0', '0', '0', '1'};
inline constexpr uint32_t kOverlayVersion = 1;
inline constexpr uint64_t kOverlayAlign = 64;

struct Exl3DevLayout {
    uint64_t trellis_bytes = 0;
    uint64_t suh_off = 0;
    uint64_t suh_bytes = 0;
    uint64_t svh_off = 0;
    uint64_t svh_bytes = 0;
    uint64_t total_bytes = 0;
};

inline uint64_t overlay_align64(uint64_t n) noexcept {
    return (n + (kOverlayAlign - 1)) & ~(kOverlayAlign - 1);
}

inline Exl3DevLayout exl3_dev_layout(int k2, uint64_t n_in, uint64_t n_out) noexcept {
    Exl3DevLayout L;
    L.trellis_bytes = (n_out * n_in * static_cast<uint64_t>(k2)) / 16ull;
    L.suh_off = overlay_align64(L.trellis_bytes);
    L.suh_bytes = n_in * 2ull;
    L.svh_off = overlay_align64(L.suh_off + L.suh_bytes);
    L.svh_bytes = n_out * 2ull;
    L.total_bytes = overlay_align64(L.svh_off + L.svh_bytes);
    return L;
}

struct OverlayHeader {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_tensors;
    uint32_t reserved;
    uint64_t meta_off;
    uint64_t meta_bytes;
    uint64_t table_off;
    uint64_t payload_off;
    uint64_t total_bytes;
};
static_assert(sizeof(OverlayHeader) == 64, "OverlayHeader must be 64 bytes");

struct OverlayTensorDisk {
    char name[64];
    int32_t type;
    int32_t k2;
    uint64_t n_in;
    uint64_t n_out;
    uint64_t trellis_off;
    uint64_t trellis_bytes;
    uint64_t suh_off;
    uint64_t svh_off;
    uint64_t pad;
};
static_assert(sizeof(OverlayTensorDisk) == 128, "OverlayTensorDisk must be 128 bytes");

struct OverlayTensor {
    std::string name;
    int type = 0;
    int k2 = 0;
    uint64_t n_in = 0;
    uint64_t n_out = 0;
    uint64_t trellis_off = 0;
    uint64_t trellis_bytes = 0;
    uint64_t suh_off = 0;
    uint64_t svh_off = 0;
};

struct TrunkOverlay {
    std::string path;
    std::string meta_json;
    uint64_t total_bytes = 0;
    std::vector<OverlayTensor> tensors;

    const OverlayTensor* find(const std::string& name) const;
};

/// Open and validate a calibrated EXL3 trunk overlay (.ncto v1) file.
bool open_trunk_overlay(const std::string& path, TrunkOverlay& out, std::string& err);

/// Read one overlay tensor's payload (trellis + suh + svh) into a contiguous host buffer laid out per exl3_dev_layout().
bool read_overlay_tensor_host(int fd, const OverlayTensor& t, std::vector<uint8_t>& dst, std::string& err);

}  // namespace basalt::models::nemochonk
