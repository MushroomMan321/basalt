// src/program/serve/parity_prefill.hpp - Opt-in canonical prefill token-ID SHA-256 proof helper.
//
// Emits one INFO stderr line per request (GEN and BGEN including prefix/cache reuse) ONLY when
// --parity-logits OR --parity-prefill-proof is active:
//   INFO basalt parity-prefill: slot=<S> n_prompt=<N> prefill_token_ids_sha256=<64-hex>
// Hashes comma-joined decimal int32 token IDs without trailing comma or newline, matching
// TensorFold's tokens.zig:tokenSha256. Never logs raw token IDs. Zero default overhead when both flags are off.
#pragma once

#include "basalt/log.hpp"
#include "basalt/program/community_row.hpp"

#include <charconv>
#include <cstdint>
#include <string>

namespace basalt::program::serve {

/// True when opt-in per-request prefill SHA-256 proof emission is requested.
inline bool parity_prefill_proof_enabled(const std::string& parity_logits, bool parity_prefill_proof) {
    return !parity_logits.empty() || parity_prefill_proof;
}

/// Canonical SHA-256 (64 lowercase hex chars) of comma-joined decimal int32 prefill token IDs
/// with no trailing comma and no newline. Returns empty string on empty/null input.
inline std::string parity_prefill_token_ids_sha256(const int32_t* ids, int64_t n) {
    if (ids == nullptr || n <= 0) return {};
    std::string joined;
    joined.reserve((size_t) n * 7u);
    char buf[16];
    for (int64_t i = 0; i < n; ++i) {
        if (i > 0) joined.push_back(',');
        auto [ptr, ec] = std::to_chars(buf, buf + sizeof buf, ids[i]);
        if (ec != std::errc{}) return {};
        joined.append(buf, (size_t) (ptr - buf));
    }
    return basalt::program::sha256_hex(joined);
}

/// Formats the parity-prefill payload (never includes raw token IDs).
inline std::string format_parity_prefill_payload(int slot, int64_t n, const std::string& sha) {
    const int s = slot >= 0 ? slot : 0;
    return "slot=" + std::to_string(s) + " n_prompt=" + std::to_string((long long) n) +
           " prefill_token_ids_sha256=" + sha;
}

/// Emits one opt-in INFO stderr line binding `slot` and `n_prompt` to the SHA-256 of the actual
/// full prefill token IDs after input processing.
inline void emit_parity_prefill_proof(int slot, const int32_t* ids, int64_t n) {
    const std::string sha = parity_prefill_token_ids_sha256(ids, n);
    if (sha.empty()) return;
    const std::string payload = format_parity_prefill_payload(slot, n, sha);
    basalt::log::info("INFO basalt parity-prefill", "%s", payload.c_str());
}

}  // namespace basalt::program::serve
