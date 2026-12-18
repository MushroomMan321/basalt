// include/basalt/core/tp_comm.hpp - RAII Tensor-Parallel collective communication (NCCL RoCEv2, RoCEnante RDMA, Loopback).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

namespace basalt::core {

enum class TpBackend { Auto, Nccl, Rdma, Loopback };

struct TpConfig {
    int world_size = 1;
    int rank = 0;
    std::string master;                   ///< "host:port", e.g. "192.0.2.1:29500"
    TpBackend backend = TpBackend::Auto;  ///< auto | nccl | rdma | loopback
};

/// Parse backend string ("auto", "nccl", "rdma", "loopback"); returns false on unknown value.
bool parse_tp_backend(const std::string& s, TpBackend& out);
const char* tp_backend_name(TpBackend b);

/// Tensor-Parallel communicator for TP=1 (zero-overhead no-op) and TP=2 across NCCL RoCEv2,
/// RoCEnante one-shot libibverbs RDMA, TCP loopback, or an in-process shared-memory pair (for unit tests).
class TpComm {
public:
    static constexpr size_t kRdmaSmallThresholdBytes = 65536u;

    TpComm();
    ~TpComm();

    TpComm(const TpComm&) = delete;
    TpComm& operator=(const TpComm&) = delete;
    TpComm(TpComm&&) noexcept;
    TpComm& operator=(TpComm&&) noexcept;

    /// Zero-overhead TP=1 no-op communicator.
    static std::shared_ptr<TpComm> single();

    /// Initialize a TP=1 or TP=2 communicator from CLI config.
    static std::shared_ptr<TpComm> create(const TpConfig& cfg, std::string& err);

    /// Create an in-process 2-rank pair sharing synchronized host/device staging (for deterministic 2-rank math tests).
    static std::pair<std::shared_ptr<TpComm>, std::shared_ptr<TpComm>> create_inprocess_pair();

    int world_size() const { return world_size_; }
    int rank() const { return rank_; }
    bool enabled() const { return world_size_ > 1; }
    TpBackend active_backend() const { return active_backend_; }
    bool has_rdma_fast_path() const;
    bool supports_cuda_graph() const;
    bool supports_async_stream() const;
    std::string summary() const;

    /// In-place AllReduce(SUM) of `elems` BF16 values on device buffer `dev_buf`.
    bool allreduce_sum_bf16(void* dev_buf, size_t elems, cudaStream_t stream, std::string* err = nullptr);

    /// In-place AllReduce(SUM) of `elems` FP32 values on device buffer `dev_buf`.
    bool allreduce_sum_f32(float* dev_buf, size_t elems, cudaStream_t stream, std::string* err = nullptr);

    /// 8-byte `(max_val, argmax_idx)` reduction per item (`count` items, lowest ID wins on tie).
    /// Updates `dev_vals[0..count)` and `dev_ids[0..count)` in place on both ranks.
    bool allreduce_argmax_f32(float* dev_vals, int32_t* dev_ids, int count, cudaStream_t stream,
                              std::string* err = nullptr);

    /// 16-byte `(max_val, argmax_idx, local_z)` global softmax top-1 reduction for vocab-sharded MTP heads.
    /// If `z_is_prob` is true, `dev_z_or_prob` holds local softmax probability `p = 1/Z` (q80_screen);
    /// otherwise it holds `Z = sum exp(x - max_val)`. Writes global winning IDs to `out_ids` and exact
    /// global top-1 softmax probabilities to `out_probs`.
    bool allreduce_argmax_softmax_f32(const float* dev_vals, const int32_t* dev_ids, const float* dev_z_or_prob,
                                      int32_t vocab_offset, bool z_is_prob,
                                      int32_t* out_ids, float* out_probs, int count, cudaStream_t stream,
                                      std::string* err = nullptr);

    /// AllGather `elems_per_rank` FP32 elements per rank into `recv_buf` (`[world_size * elems_per_rank]`).
    bool allgather_f32(const float* send_buf, float* recv_buf, size_t elems_per_rank, cudaStream_t stream,
                       std::string* err = nullptr);

    /// Host-side control broadcasts (rank 0 -> rank 1 over bootstrap channel) for `--serve` lockstep sync.
    bool broadcast_bytes(void* buf, size_t bytes, std::string* err = nullptr);
    bool broadcast_i32(int32_t* buf, size_t count, std::string* err = nullptr);
    bool broadcast_string(std::string& s, std::string* err = nullptr);

private:
    struct Impl;
    int world_size_ = 1;
    int rank_ = 0;
    TpBackend active_backend_ = TpBackend::Auto;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::core
