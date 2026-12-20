// src/models/nemochonk/overlay_test.cpp - CPU unit tests for .ncto v1 calibrated EXL3 trunk overlay parsing and layout.
#include "basalt/platform/file.hpp"
#include "models/nemochonk/overlay.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::nemochonk;

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

bool write_raw_file(const std::string& path, const void* data, size_t n) {
    const int fd = platform::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = platform::pwrite_all(fd, data, n, 0);
    platform::close_fd(fd);
    return ok;
}

std::vector<uint8_t> make_valid_overlay_bytes() {
    const std::string meta = "{\"calib\":\"test\",\"bpw\":4.0}";
    const uint64_t meta_off = sizeof(OverlayHeader);
    const uint64_t table_off = overlay_align64(meta_off + meta.size());
    const uint32_t n_tensors = 2;
    const uint64_t payload_off = overlay_align64(table_off + n_tensors * sizeof(OverlayTensorDisk));

    struct Spec {
        const char* name;
        int k2;
        uint64_t n_in;
        uint64_t n_out;
    };
    const Spec specs[2] = {
        {"blk.0.gdp_o.weight", 8, 256, 128},
        {"output.weight", 12, 128, 256},
    };

    OverlayTensorDisk entries[2]{};
    uint64_t cur = payload_off;
    for (int i = 0; i < 2; ++i) {
        std::strncpy(entries[i].name, specs[i].name, sizeof(entries[i].name) - 1);
        entries[i].type = kernels::cpu::kExl3TypeBase + specs[i].k2;
        entries[i].k2 = specs[i].k2;
        entries[i].n_in = specs[i].n_in;
        entries[i].n_out = specs[i].n_out;
        const uint64_t tb = (specs[i].n_out * specs[i].n_in * static_cast<uint64_t>(specs[i].k2)) / 16ull;
        entries[i].trellis_off = cur;
        entries[i].trellis_bytes = tb;
        cur = overlay_align64(cur + tb);
        entries[i].suh_off = cur;
        cur = overlay_align64(cur + specs[i].n_in * 2ull);
        entries[i].svh_off = cur;
        cur = overlay_align64(cur + specs[i].n_out * 2ull);
    }

    const uint64_t total = cur;
    std::vector<uint8_t> buf(static_cast<size_t>(total), 0);

    OverlayHeader hdr{};
    std::memcpy(hdr.magic, kOverlayMagic, sizeof(kOverlayMagic));
    hdr.version = kOverlayVersion;
    hdr.n_tensors = n_tensors;
    hdr.meta_off = meta_off;
    hdr.meta_bytes = meta.size();
    hdr.table_off = table_off;
    hdr.payload_off = payload_off;
    hdr.total_bytes = total;

    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    std::memcpy(buf.data() + meta_off, meta.data(), meta.size());
    std::memcpy(buf.data() + table_off, entries, sizeof(entries));

    // Fill distinct byte patterns for trellis, suh, svh
    for (int i = 0; i < 2; ++i) {
        const auto& e = entries[i];
        std::memset(buf.data() + e.trellis_off, 0x10 + i, static_cast<size_t>(e.trellis_bytes));
        std::memset(buf.data() + e.suh_off, 0x30 + i, static_cast<size_t>(e.n_in * 2ull));
        std::memset(buf.data() + e.svh_off, 0x50 + i, static_cast<size_t>(e.n_out * 2ull));
    }
    return buf;
}

}  // namespace

int main() {
    // 1. Device layout alignment & size math
    {
        const Exl3DevLayout L4 = exl3_dev_layout(8, 3072, 18432);
        check(L4.trellis_bytes == 18432ull * 3072ull / 2ull, "k2=8 trellis bytes");
        check((L4.suh_off % kOverlayAlign) == 0 && L4.suh_bytes == 3072ull * 2ull, "k2=8 suh layout");
        check((L4.svh_off % kOverlayAlign) == 0 && L4.svh_bytes == 18432ull * 2ull, "k2=8 svh layout");
        check((L4.total_bytes % kOverlayAlign) == 0 && L4.total_bytes >= L4.svh_off + L4.svh_bytes, "k2=8 total align");

        const Exl3DevLayout L6 = exl3_dev_layout(12, 3072, 262144);
        check(L6.trellis_bytes == 262144ull * 3072ull * 3ull / 4ull, "k2=12 trellis bytes");
        check((L6.total_bytes % kOverlayAlign) == 0, "k2=12 total align");
    }

    const std::string path = platform::temp_dir() + "/basalt_nemochonk_overlay_test.ncto";
    auto valid = make_valid_overlay_bytes();
    check(write_raw_file(path, valid.data(), valid.size()), "write valid overlay");

    // 2. Parse valid overlay and verify tensor readback into device layout
    {
        TrunkOverlay ov;
        std::string err;
        check(open_trunk_overlay(path, ov, err), ("open valid overlay: " + err).c_str());
        check(ov.tensors.size() == 2, "tensor count");
        check(ov.meta_json == "{\"calib\":\"test\",\"bpw\":4.0}", "meta json match");
        const OverlayTensor* t0 = ov.find("blk.0.gdp_o.weight");
        const OverlayTensor* t1 = ov.find("output.weight");
        check(t0 != nullptr && t0->k2 == 8 && t0->n_in == 256 && t0->n_out == 128, "t0 fields");
        check(t1 != nullptr && t1->k2 == 12 && t1->n_in == 128 && t1->n_out == 256, "t1 fields");

        const int fd = platform::open_fd_utf8(path);
        check(fd >= 0, "open overlay fd");
        std::vector<uint8_t> host0, host1;
        check(read_overlay_tensor_host(fd, *t0, host0, err), "read t0");
        check(read_overlay_tensor_host(fd, *t1, host1, err), "read t1");
        platform::close_fd(fd);

        const Exl3DevLayout L0 = exl3_dev_layout(8, 256, 128);
        check(host0.size() == L0.total_bytes, "host0 size");
        check(host0[0] == 0x10 && host0[L0.trellis_bytes - 1] == 0x10, "host0 trellis bytes");
        check(host0[L0.suh_off] == 0x30 && host0[L0.suh_off + L0.suh_bytes - 1] == 0x30, "host0 suh bytes");
        check(host0[L0.svh_off] == 0x50 && host0[L0.svh_off + L0.svh_bytes - 1] == 0x50, "host0 svh bytes");

        const Exl3DevLayout L1 = exl3_dev_layout(12, 128, 256);
        check(host1.size() == L1.total_bytes, "host1 size");
        check(host1[0] == 0x11 && host1[L1.suh_off] == 0x31 && host1[L1.svh_off] == 0x51, "host1 bytes");
    }

    // 3. Reject corrupted magic, truncated payload, and bad dimensions
    {
        auto bad_magic = valid;
        bad_magic[0] = 'X';
        check(write_raw_file(path, bad_magic.data(), bad_magic.size()), "write bad magic");
        TrunkOverlay ov;
        std::string err;
        check(!open_trunk_overlay(path, ov, err), "reject bad magic");
    }
    {
        auto trunc = valid;
        trunc.resize(trunc.size() - 64);
        check(write_raw_file(path, trunc.data(), trunc.size()), "write truncated");
        TrunkOverlay ov;
        std::string err;
        check(!open_trunk_overlay(path, ov, err), "reject truncated");
    }
    {
        auto bad_dim = valid;
        OverlayHeader hdr{};
        std::memcpy(&hdr, bad_dim.data(), sizeof(hdr));
        OverlayTensorDisk td{};
        std::memcpy(&td, bad_dim.data() + hdr.table_off, sizeof(td));
        td.n_in = 96;  // not a multiple of 128
        std::memcpy(bad_dim.data() + hdr.table_off, &td, sizeof(td));
        check(write_raw_file(path, bad_dim.data(), bad_dim.size()), "write bad dim");
        TrunkOverlay ov;
        std::string err;
        check(!open_trunk_overlay(path, ov, err), "reject non-128 dim");
    }

    platform::remove_file(path);
    std::printf("nemochonk_overlay_test: PASSED\n");
    return 0;
}
