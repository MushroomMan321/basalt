// src/models/nemochonk/overlay.cpp - Platform-neutral calibrated EXL3 trunk overlay (.ncto v1) reader.
#include "models/nemochonk/overlay.hpp"

#include "basalt/platform/file.hpp"

#include <cstring>
#include <unordered_set>

namespace basalt::models::nemochonk {

const OverlayTensor* TrunkOverlay::find(const std::string& name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

bool open_trunk_overlay(const std::string& path, TrunkOverlay& out, std::string& err) {
    out = TrunkOverlay{};
    out.path = path;

    uint64_t fsz = 0;
    if (!platform::file_size(path, fsz)) {
        err = "cannot stat trunk overlay '" + path + "'";
        return false;
    }
    if (fsz < sizeof(OverlayHeader)) {
        err = "trunk overlay '" + path + "' is truncated (smaller than header)";
        return false;
    }

    const int fd = platform::open_fd_utf8(path);
    if (fd < 0) {
        err = "cannot open trunk overlay '" + path + "'";
        return false;
    }
    struct FdGuard {
        int fd;
        ~FdGuard() {
            if (fd >= 0) platform::close_fd(fd);
        }
    } guard{fd};

    OverlayHeader hdr{};
    if (!platform::pread_all(fd, &hdr, sizeof(hdr), 0)) {
        err = "failed reading trunk overlay header";
        return false;
    }
    if (std::memcmp(hdr.magic, kOverlayMagic, sizeof(kOverlayMagic)) != 0) {
        err = "invalid trunk overlay magic (expected NCTO0001)";
        return false;
    }
    if (hdr.version != kOverlayVersion) {
        err = "unsupported trunk overlay version " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.total_bytes != fsz) {
        err = "trunk overlay size mismatch: header=" + std::to_string(hdr.total_bytes) +
              " actual=" + std::to_string(fsz);
        return false;
    }
    if (hdr.n_tensors == 0 || hdr.n_tensors > 4096) {
        err = "trunk overlay invalid tensor count " + std::to_string(hdr.n_tensors);
        return false;
    }
    if (hdr.meta_bytes > (16ull << 20) || hdr.meta_off > fsz || hdr.meta_bytes > fsz - hdr.meta_off) {
        err = "trunk overlay metadata out of bounds";
        return false;
    }
    const uint64_t table_bytes = static_cast<uint64_t>(hdr.n_tensors) * sizeof(OverlayTensorDisk);
    if (hdr.table_off > fsz || table_bytes > fsz - hdr.table_off) {
        err = "trunk overlay tensor table out of bounds";
        return false;
    }

    if (hdr.meta_bytes > 0) {
        out.meta_json.resize(static_cast<size_t>(hdr.meta_bytes));
        if (!platform::pread_all(fd, out.meta_json.data(), static_cast<size_t>(hdr.meta_bytes), hdr.meta_off)) {
            err = "failed reading trunk overlay metadata";
            return false;
        }
    }

    std::vector<OverlayTensorDisk> disk(hdr.n_tensors);
    if (!platform::pread_all(fd, disk.data(), static_cast<size_t>(table_bytes), hdr.table_off)) {
        err = "failed reading trunk overlay tensor table";
        return false;
    }

    out.total_bytes = fsz;
    out.tensors.reserve(hdr.n_tensors);
    std::unordered_set<std::string> seen;

    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
        const OverlayTensorDisk& d = disk[i];
        size_t nlen = 0;
        while (nlen < sizeof(d.name) && d.name[nlen] != '\0') ++nlen;
        if (nlen == 0 || nlen == sizeof(d.name)) {
            err = "trunk overlay tensor entry " + std::to_string(i) + " has invalid name";
            return false;
        }
        std::string name(d.name, nlen);
        if (!seen.insert(name).second) {
            err = "trunk overlay duplicate tensor '" + name + "'";
            return false;
        }
        if (!kernels::cpu::exl3_supported(d.type) || kernels::cpu::exl3_k2(d.type) != d.k2) {
            err = "trunk overlay tensor '" + name + "' has unsupported EXL3 type=" + std::to_string(d.type) +
                  " k2=" + std::to_string(d.k2);
            return false;
        }
        if (d.n_in == 0 || d.n_out == 0 || (d.n_in % kernels::cpu::kExl3Had) != 0 ||
            (d.n_out % kernels::cpu::kExl3Had) != 0) {
            err = "trunk overlay tensor '" + name + "' dimensions [" + std::to_string(d.n_out) + ", " +
                  std::to_string(d.n_in) + "] must be nonzero multiples of 128";
            return false;
        }
        const uint64_t expect_tb = (d.n_out * d.n_in * static_cast<uint64_t>(d.k2)) / 16ull;
        const uint64_t suh_b = d.n_in * 2ull;
        const uint64_t svh_b = d.n_out * 2ull;
        if (d.trellis_bytes != expect_tb) {
            err = "trunk overlay tensor '" + name + "' trellis_bytes mismatch";
            return false;
        }
        if (d.trellis_off > fsz || d.trellis_bytes > fsz - d.trellis_off ||
            d.suh_off > fsz || suh_b > fsz - d.suh_off ||
            d.svh_off > fsz || svh_b > fsz - d.svh_off) {
            err = "trunk overlay tensor '" + name + "' payload out of bounds";
            return false;
        }
        if ((d.trellis_off % kOverlayAlign) != 0) {
            err = "trunk overlay tensor '" + name + "' trellis_off is not 64-byte aligned";
            return false;
        }

        OverlayTensor t;
        t.name = std::move(name);
        t.type = d.type;
        t.k2 = d.k2;
        t.n_in = d.n_in;
        t.n_out = d.n_out;
        t.trellis_off = d.trellis_off;
        t.trellis_bytes = d.trellis_bytes;
        t.suh_off = d.suh_off;
        t.svh_off = d.svh_off;
        out.tensors.push_back(std::move(t));
    }

    return true;
}

bool read_overlay_tensor_host(int fd, const OverlayTensor& t, std::vector<uint8_t>& dst, std::string& err) {
    const Exl3DevLayout L = exl3_dev_layout(t.k2, t.n_in, t.n_out);
    dst.assign(static_cast<size_t>(L.total_bytes), 0);
    if (!platform::pread_all(fd, dst.data(), static_cast<size_t>(L.trellis_bytes), t.trellis_off)) {
        err = "failed reading trellis for '" + t.name + "'";
        return false;
    }
    if (!platform::pread_all(fd, dst.data() + L.suh_off, static_cast<size_t>(L.suh_bytes), t.suh_off)) {
        err = "failed reading suh for '" + t.name + "'";
        return false;
    }
    if (!platform::pread_all(fd, dst.data() + L.svh_off, static_cast<size_t>(L.svh_bytes), t.svh_off)) {
        err = "failed reading svh for '" + t.name + "'";
        return false;
    }
    return true;
}

}  // namespace basalt::models::nemochonk
