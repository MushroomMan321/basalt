// src/core/tp_comm.cpp - Tensor-Parallel communicator: NCCL RoCEv2, RoCEnante one-shot libibverbs RDMA, TCP Loopback, In-Process Pair.
#include "basalt/core/tp_comm.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/platform/tcp.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(BASALT_HAVE_IBVERBS)
#include <infiniband/verbs.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::core {

namespace tp_detail {
void launch_bf16_add_inplace(void* dst, const void* peer, size_t count, cudaStream_t stream);
void launch_f32_add_inplace(float* dst, const float* peer, size_t count, cudaStream_t stream);
void launch_pack_argmax_u64(const float* vals, const int32_t* ids, uint64_t* keys, int count, cudaStream_t stream);
void launch_unpack_argmax_u64(const uint64_t* keys, float* vals, int32_t* ids, int count, cudaStream_t stream);
void launch_pack_softmax_part(const float* vals, const int32_t* ids, const float* z_or_prob,
                              int32_t vocab_offset, bool z_is_prob, void* out_part_u4, int count, cudaStream_t stream);
void launch_combine_softmax_parts(const void* all_parts_u4, int world_size,
                                  int32_t* out_ids, float* out_probs, int count, cudaStream_t stream);
}  // namespace tp_detail

bool parse_tp_backend(const std::string& s, TpBackend& out) {
    if (s == "auto") { out = TpBackend::Auto; return true; }
    if (s == "nccl") { out = TpBackend::Nccl; return true; }
    if (s == "rdma") { out = TpBackend::Rdma; return true; }
    if (s == "loopback") { out = TpBackend::Loopback; return true; }
    return false;
}

const char* tp_backend_name(TpBackend b) {
    switch (b) {
        case TpBackend::Auto: return "auto";
        case TpBackend::Nccl: return "nccl";
        case TpBackend::Rdma: return "rdma";
        case TpBackend::Loopback: return "loopback";
    }
    return "unknown";
}

namespace {

// Minimal stable NCCL C ABI matching libnccl.so.2.28.9+ (verified against nccl.h).
constexpr int kNcclSuccess = 0;
constexpr int kNcclSum = 0;
constexpr int kNcclMax = 2;
constexpr int kNcclUint64 = 5;
constexpr int kNcclFloat32 = 7;
constexpr int kNcclBfloat16 = 9;

struct NcclUniqueId {
    char internal[128];
};

using NcclComm = void*;
using FnNcclGetUniqueId = int (*)(NcclUniqueId*);
using FnNcclCommInitRank = int (*)(NcclComm*, int, NcclUniqueId, int);
using FnNcclCommDestroy = int (*)(NcclComm);
using FnNcclAllReduce = int (*)(const void*, void*, size_t, int, int, NcclComm, cudaStream_t);
using FnNcclAllGather = int (*)(const void*, void*, size_t, int, NcclComm, cudaStream_t);
using FnNcclGetErrorString = const char* (*)(int);

struct NcclApi {
    platform::DynLib lib;
    FnNcclGetUniqueId get_unique_id = nullptr;
    FnNcclCommInitRank comm_init_rank = nullptr;
    FnNcclCommDestroy comm_destroy = nullptr;
    FnNcclAllReduce all_reduce = nullptr;
    FnNcclAllGather all_gather = nullptr;
    FnNcclGetErrorString get_error_string = nullptr;

    bool load(std::string& err) {
        static const char* kCandidates[] = {"libnccl.so.2", "libnccl.so"};
        for (const char* name : kCandidates) {
            lib = platform::DynLib::open_app(name);
            if (lib) break;
        }
        if (!lib) {
            err = "tp_comm: failed to load libnccl.so.2 from system library paths";
            return false;
        }
        get_unique_id = lib.sym<FnNcclGetUniqueId>("ncclGetUniqueId");
        comm_init_rank = lib.sym<FnNcclCommInitRank>("ncclCommInitRank");
        comm_destroy = lib.sym<FnNcclCommDestroy>("ncclCommDestroy");
        all_reduce = lib.sym<FnNcclAllReduce>("ncclAllReduce");
        all_gather = lib.sym<FnNcclAllGather>("ncclAllGather");
        get_error_string = lib.sym<FnNcclGetErrorString>("ncclGetErrorString");
        if (!get_unique_id || !comm_init_rank || !comm_destroy || !all_reduce || !all_gather) {
            err = "tp_comm: loaded NCCL library is missing required symbols (" + lib.path() + ")";
            return false;
        }
        return true;
    }

    std::string err_str(int code) const {
        if (get_error_string) {
            const char* s = get_error_string(code);
            if (s) return std::string(s);
        }
        return "nccl error " + std::to_string(code);
    }
};

void apply_rocev2_nccl_defaults() {
    // Default dual-port CX-7 RoCEv2 NCCL settings (never override explicit user env).
    platform::set_env_default("NCCL_PROTO", "^LL128");
    platform::set_env_default("NCCL_IB_HCA", "rocep1s0f0:1,roceP2p1s0f0:1");
    platform::set_env_default("NCCL_SOCKET_IFNAME", "enp1s0f0np0");
    platform::set_env_default("NCCL_BUFFSIZE", "1048576");
    platform::set_env_default("NCCL_MAX_NCHANNELS", "8");
    platform::set_env_default("NCCL_IB_GID_INDEX", "3");
    platform::set_env_default("NCCL_CROSS_NIC", "1");
}

#if defined(BASALT_HAVE_IBVERBS)
struct IbvApi {
    platform::DynLib lib;
    ibv_device** (*get_device_list)(int*) = nullptr;
    void (*free_device_list)(ibv_device**) = nullptr;
    const char* (*get_device_name)(ibv_device*) = nullptr;
    ibv_context* (*open_device)(ibv_device*) = nullptr;
    int (*close_device)(ibv_context*) = nullptr;
    int (*query_port)(ibv_context*, uint8_t, ibv_port_attr*) = nullptr;
    int (*query_gid)(ibv_context*, uint8_t, int, ibv_gid*) = nullptr;
    ibv_pd* (*alloc_pd)(ibv_context*) = nullptr;
    int (*dealloc_pd)(ibv_pd*) = nullptr;
    ibv_cq* (*create_cq)(ibv_context*, int, void*, ibv_comp_channel*, int) = nullptr;
    int (*destroy_cq)(ibv_cq*) = nullptr;
    ibv_qp* (*create_qp)(ibv_pd*, ibv_qp_init_attr*) = nullptr;
    int (*destroy_qp)(ibv_qp*) = nullptr;
    int (*modify_qp)(ibv_qp*, ibv_qp_attr*, int) = nullptr;
    ibv_mr* (*reg_mr)(ibv_pd*, void*, size_t, int) = nullptr;
    int (*dereg_mr)(ibv_mr*) = nullptr;

    bool load(std::string& err) {
        lib = platform::DynLib::open_app("libibverbs.so.1");
        if (!lib) lib = platform::DynLib::open_app("libibverbs.so");
        if (!lib) {
            err = "tp_comm: libibverbs.so.1 not available";
            return false;
        }
        get_device_list = lib.sym<decltype(get_device_list)>("ibv_get_device_list");
        free_device_list = lib.sym<decltype(free_device_list)>("ibv_free_device_list");
        get_device_name = lib.sym<decltype(get_device_name)>("ibv_get_device_name");
        open_device = lib.sym<decltype(open_device)>("ibv_open_device");
        close_device = lib.sym<decltype(close_device)>("ibv_close_device");
        query_port = lib.sym<decltype(query_port)>("ibv_query_port");
        query_gid = lib.sym<decltype(query_gid)>("ibv_query_gid");
        alloc_pd = lib.sym<decltype(alloc_pd)>("ibv_alloc_pd");
        dealloc_pd = lib.sym<decltype(dealloc_pd)>("ibv_dealloc_pd");
        create_cq = lib.sym<decltype(create_cq)>("ibv_create_cq");
        destroy_cq = lib.sym<decltype(destroy_cq)>("ibv_destroy_cq");
        create_qp = lib.sym<decltype(create_qp)>("ibv_create_qp");
        destroy_qp = lib.sym<decltype(destroy_qp)>("ibv_destroy_qp");
        modify_qp = lib.sym<decltype(modify_qp)>("ibv_modify_qp");
        reg_mr = lib.sym<decltype(reg_mr)>("ibv_reg_mr");
        dereg_mr = lib.sym<decltype(dereg_mr)>("ibv_dereg_mr");
        if (!get_device_list || !free_device_list || !get_device_name || !open_device || !close_device ||
            !query_gid || !alloc_pd || !dealloc_pd || !create_cq || !destroy_cq ||
            !create_qp || !destroy_qp || !modify_qp || !reg_mr || !dereg_mr) {
            err = "tp_comm: libibverbs missing required symbols";
            return false;
        }
        return true;
    }
};

struct RdmaWireEndpoint {
    uint32_t valid = 0;
    uint32_t qp_num = 0;
    uint32_t rkey = 0;
    uint16_t lid = 0;
    uint16_t pad = 0;
    uint64_t rx_addr = 0;
    uint8_t gid[16] = {};
};

struct RdmaPort {
    std::string hca_name;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    ibv_mr* mr_tx = nullptr;
    ibv_mr* mr_rx = nullptr;
    RdmaWireEndpoint local{};
    RdmaWireEndpoint remote{};
    bool active = false;
};

struct RocenanteRdma {
    static constexpr int kMaxPorts = 2;
    static constexpr int kRecvDepth = 32;
    static constexpr size_t kBufBytes = TpComm::kRdmaSmallThresholdBytes;

    IbvApi api;
    RdmaPort ports[kMaxPorts];
    int n_active = 0;
    uint8_t* h_tx = nullptr;      ///< pinned UMA mapped send buffer [kBufBytes]
    uint8_t* d_tx = nullptr;      ///< device alias of h_tx
    uint8_t* h_rx = nullptr;      ///< pinned UMA mapped recv buffer [kBufBytes]
    uint8_t* d_rx = nullptr;      ///< device alias of h_rx
    uint32_t seq = 1;

    ~RocenanteRdma() { teardown(); }

    void teardown() {
        for (int i = 0; i < kMaxPorts; ++i) {
            RdmaPort& p = ports[i];
            if (p.qp && api.destroy_qp) api.destroy_qp(p.qp);
            if (p.mr_tx && api.dereg_mr) api.dereg_mr(p.mr_tx);
            if (p.mr_rx && api.dereg_mr) api.dereg_mr(p.mr_rx);
            if (p.cq && api.destroy_cq) api.destroy_cq(p.cq);
            if (p.pd && api.dealloc_pd) api.dealloc_pd(p.pd);
            if (p.ctx && api.close_device) api.close_device(p.ctx);
            p = RdmaPort{};
        }
        if (h_tx) { cudaFreeHost(h_tx); h_tx = nullptr; d_tx = nullptr; }
        if (h_rx) { cudaFreeHost(h_rx); h_rx = nullptr; d_rx = nullptr; }
        n_active = 0;
    }

    bool post_empty_recv(RdmaPort& p, uint64_t wr_id) {
        ibv_recv_wr wr{};
        wr.wr_id = wr_id;
        ibv_recv_wr* bad = nullptr;
        return ibv_post_recv(p.qp, &wr, &bad) == 0;
    }

    bool init(int rank, platform::TcpChannel& tcp, std::string& err) {
        if (!api.load(err)) return false;

        if (cudaHostAlloc(&h_tx, kBufBytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_tx, h_tx, 0) != cudaSuccess ||
            cudaHostAlloc(&h_rx, kBufBytes, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_rx, h_rx, 0) != cudaSuccess) {
            err = "tp_comm: failed allocating mapped UMA RDMA staging buffers";
            teardown();
            return false;
        }
        std::memset(h_tx, 0, kBufBytes);
        std::memset(h_rx, 0, kBufBytes);

        int n_devs = 0;
        ibv_device** devs = api.get_device_list(&n_devs);
        if (!devs || n_devs <= 0) {
            if (devs) api.free_device_list(devs);
            err = "tp_comm: no InfiniBand/RoCEv2 HCAs found";
            teardown();
            return false;
        }

        const char* kPreferredHcas[kMaxPorts] = {"rocep1s0f0", "roceP2p1s0f0"};
        const int gid_index = 3;  // RoCEv2 IPv4

        auto open_port = [&](int idx, const char* target_name) -> bool {
            ibv_device* found = nullptr;
            for (int d = 0; d < n_devs; ++d) {
                const char* dn = api.get_device_name(devs[d]);
                if (dn && std::strcmp(dn, target_name) == 0) {
                    found = devs[d];
                    break;
                }
            }
            if (!found) return false;
            RdmaPort& p = ports[idx];
            p.hca_name = target_name;
            p.ctx = api.open_device(found);
            if (!p.ctx) return false;

            ibv_port_attr pattr{};
            if (api.query_port && api.query_port(p.ctx, 1, &pattr) == 0) {
                if (pattr.state != IBV_PORT_ACTIVE) return false;
                p.local.lid = pattr.lid;
            }
            ibv_gid gid{};
            if (api.query_gid(p.ctx, 1, gid_index, &gid) != 0) return false;
            bool nonzero_gid = false;
            for (int b = 0; b < 16; ++b) nonzero_gid |= (gid.raw[b] != 0);
            if (!nonzero_gid) return false;
            std::memcpy(p.local.gid, gid.raw, 16);

            p.pd = api.alloc_pd(p.ctx);
            p.cq = p.pd ? api.create_cq(p.ctx, 128, nullptr, nullptr, 0) : nullptr;
            const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
            p.mr_tx = p.pd ? api.reg_mr(p.pd, h_tx, kBufBytes, access) : nullptr;
            p.mr_rx = p.pd ? api.reg_mr(p.pd, h_rx, kBufBytes, access) : nullptr;
            if (!p.pd || !p.cq || !p.mr_tx || !p.mr_rx) return false;

            ibv_qp_init_attr qia{};
            qia.send_cq = p.cq;
            qia.recv_cq = p.cq;
            qia.qp_type = IBV_QPT_RC;
            qia.sq_sig_all = 0;
            qia.cap.max_send_wr = 64;
            qia.cap.max_recv_wr = kRecvDepth * 2;
            qia.cap.max_send_sge = 1;
            qia.cap.max_recv_sge = 1;
            qia.cap.max_inline_data = 256;
            p.qp = api.create_qp(p.pd, &qia);
            if (!p.qp) return false;

            ibv_qp_attr qa{};
            qa.qp_state = IBV_QPS_INIT;
            qa.pkey_index = 0;
            qa.port_num = 1;
            qa.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_LOCAL_WRITE;
            if (api.modify_qp(p.qp, &qa, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                return false;
            }

            p.local.valid = 1;
            p.local.qp_num = p.qp->qp_num;
            p.local.rkey = p.mr_rx->rkey;
            p.local.rx_addr = reinterpret_cast<uint64_t>(h_rx);
            return true;
        };

        for (int i = 0; i < kMaxPorts; ++i) {
            if (!open_port(i, kPreferredHcas[i])) {
                ports[i].local.valid = 0;
            }
        }
        api.free_device_list(devs);

        // Exchange endpoint descriptors over TCP bootstrap
        RdmaWireEndpoint local_ep[kMaxPorts] = {ports[0].local, ports[1].local};
        RdmaWireEndpoint remote_ep[kMaxPorts] = {};
        if (rank == 0) {
            if (!tcp.send_all(local_ep, sizeof(local_ep), err) || !tcp.recv_all(remote_ep, sizeof(remote_ep), err)) {
                teardown();
                return false;
            }
        } else {
            if (!tcp.recv_all(remote_ep, sizeof(remote_ep), err) || !tcp.send_all(local_ep, sizeof(local_ep), err)) {
                teardown();
                return false;
            }
        }

        // Transition every mutually valid port INIT -> RTR -> RTS and pre-post receive WQEs
        n_active = 0;
        for (int i = 0; i < kMaxPorts; ++i) {
            RdmaPort& p = ports[i];
            if (!p.local.valid || !remote_ep[i].valid) continue;
            p.remote = remote_ep[i];

            ibv_qp_attr rtr{};
            rtr.qp_state = IBV_QPS_RTR;
            rtr.path_mtu = IBV_MTU_4096;
            rtr.dest_qp_num = p.remote.qp_num;
            rtr.rq_psn = 0;
            rtr.max_dest_rd_atomic = 1;
            rtr.min_rnr_timer = 12;
            rtr.ah_attr.is_global = 1;
            rtr.ah_attr.port_num = 1;
            rtr.ah_attr.dlid = p.remote.lid;
            rtr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_index);
            rtr.ah_attr.grh.hop_limit = 1;
            std::memcpy(rtr.ah_attr.grh.dgid.raw, p.remote.gid, 16);

            const int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                 IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
            if (api.modify_qp(p.qp, &rtr, rtr_mask) != 0) continue;

            ibv_qp_attr rts{};
            rts.qp_state = IBV_QPS_RTS;
            rts.sq_psn = 0;
            rts.timeout = 14;
            rts.retry_cnt = 7;
            rts.rnr_retry = 7;
            rts.max_rd_atomic = 1;
            const int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                                 IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
            if (api.modify_qp(p.qp, &rts, rts_mask) != 0) continue;

            bool r_ok = true;
            for (int r = 0; r < kRecvDepth; ++r) {
                r_ok &= post_empty_recv(p, 0x2000ull + static_cast<uint64_t>(r));
            }
            if (!r_ok) continue;

            p.active = true;
            ++n_active;
        }

        if (n_active == 0) {
            err = "tp_comm: no RoCEv2 CX-7 ports reached RTS state";
            teardown();
            return false;
        }
        // Barrier byte over TCP to ensure both ranks finished pre-posting RQs before first RDMA write
        uint8_t ready = 1;
        uint8_t peer_ready = 0;
        if (rank == 0) {
            if (!tcp.send_all(&ready, 1, err) || !tcp.recv_all(&peer_ready, 1, err)) { teardown(); return false; }
        } else {
            if (!tcp.recv_all(&peer_ready, 1, err) || !tcp.send_all(&ready, 1, err)) { teardown(); return false; }
        }
        return true;
    }

    // One-shot RDMA write+poll exchanging h_tx[0..bytes) <-> peer's h_rx[0..bytes).
    bool exchange(size_t bytes, std::string& err) {
        if (bytes == 0 || bytes > kBufBytes || n_active <= 0) {
            err = "tp_comm: invalid RDMA exchange size";
            return false;
        }
        const uint32_t tag = seq++;
        const bool stripe = (n_active == 2 && ports[0].active && ports[1].active && bytes >= 4096u);
        const int active_idxs[2] = {ports[0].active ? 0 : 1, 1};
        const int n_ops = stripe ? 2 : 1;
        const size_t half = stripe ? ((bytes / 2u) & ~static_cast<size_t>(63u)) : bytes;

        for (int k = 0; k < n_ops; ++k) {
            RdmaPort& p = ports[stripe ? k : active_idxs[0]];
            const size_t off = (k == 0) ? 0u : half;
            const size_t len = (k == 0) ? half : (bytes - half);

            ibv_sge sge{};
            sge.addr = reinterpret_cast<uint64_t>(h_tx + off);
            sge.length = static_cast<uint32_t>(len);
            sge.lkey = p.mr_tx->lkey;

            ibv_send_wr wr{};
            wr.wr_id = 0x1000ull + tag;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = IBV_SEND_SIGNALED | (len <= 256u ? IBV_SEND_INLINE : 0u);
            wr.imm_data = tag;
            wr.wr.rdma.remote_addr = p.remote.rx_addr + off;
            wr.wr.rdma.rkey = p.remote.rkey;

            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(p.qp, &wr, &bad) != 0) {
                err = "tp_comm: ibv_post_send failed on " + p.hca_name;
                return false;
            }
        }

        // Poll send + recv CQEs on every participating port
        for (int k = 0; k < n_ops; ++k) {
            RdmaPort& p = ports[stripe ? k : active_idxs[0]];
            bool got_send = false;
            bool got_recv = false;
            while (!got_send || !got_recv) {
                ibv_wc wc[4];
                const int n = ibv_poll_cq(p.cq, 4, wc);
                if (n < 0) {
                    err = "tp_comm: ibv_poll_cq failed on " + p.hca_name;
                    return false;
                }
                for (int i = 0; i < n; ++i) {
                    if (wc[i].status != IBV_WC_SUCCESS) {
                        err = "tp_comm: RDMA completion error status=" + std::to_string(wc[i].status) + " on " + p.hca_name;
                        return false;
                    }
                    if (wc[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                        got_recv = true;
                        if (!post_empty_recv(p, wc[i].wr_id)) {
                            err = "tp_comm: failed replenishing RDMA recv WQE";
                            return false;
                        }
                    } else {
                        got_send = true;
                    }
                }
            }
        }
        return true;
    }
};
#endif

// Shared synchronization mailbox for TpComm::create_inprocess_pair() (zero-network 2-rank unit test).
struct InProcessBus {
    std::mutex mu;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t gen = 0;
    std::vector<uint8_t> slot[2];
    std::vector<uint8_t> bcast_buf;

    void exchange(int rank, const void* send_ptr, void* recv_ptr, size_t bytes) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_gen = gen;
        slot[rank].resize(bytes);
        if (bytes > 0) std::memcpy(slot[rank].data(), send_ptr, bytes);
        if (++arrived == 2) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
        const int peer = 1 - rank;
        if (bytes > 0) std::memcpy(recv_ptr, slot[peer].data(), bytes);
        // Second barrier ensures peer finished reading our slot before next call overwrites it
        const uint64_t my_gen2 = gen;
        if (++arrived == 2) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen2; });
        }
    }

    void broadcast(int rank, void* buf, size_t bytes) {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my_gen = gen;
        if (rank == 0) {
            bcast_buf.resize(bytes);
            if (bytes > 0) std::memcpy(bcast_buf.data(), buf, bytes);
        }
        if (++arrived == 2) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
        if (rank != 0 && bytes > 0) std::memcpy(buf, bcast_buf.data(), bytes);
        const uint64_t my_gen2 = gen;
        if (++arrived == 2) {
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen2; });
        }
    }
};

}  // namespace

struct TpComm::Impl {
    TpConfig cfg{};
    platform::TcpChannel tcp;

    // NCCL state
    NcclApi nccl;
    NcclComm nccl_comm = nullptr;

    // RoCEnante libibverbs RDMA fast path
#if defined(BASALT_HAVE_IBVERBS)
    std::unique_ptr<RocenanteRdma> rdma;
#endif

    // In-process pair bus (optional, for unit tests)
    std::shared_ptr<InProcessBus> inproc;

    // Device scratch for argmax (8B/tok) & softmax top-1 (16B/tok * world_size)
    uint64_t* d_argmax_keys = nullptr;
    size_t d_argmax_cap = 0;
    uint32_t* d_sm_send = nullptr;  // 4 u32 per token
    uint32_t* d_sm_recv = nullptr;  // world_size * 4 u32 per token
    size_t d_sm_cap = 0;

    // Reusable host + device staging for Loopback / InProcess collectives
    uint8_t* h_tx = nullptr;
    uint8_t* h_rx = nullptr;
    size_t h_cap = 0;
    uint8_t* d_peer = nullptr;
    size_t d_peer_cap = 0;

    ~Impl() {
        if (nccl_comm && nccl.comm_destroy) {
            nccl.comm_destroy(nccl_comm);
            nccl_comm = nullptr;
        }
#if defined(BASALT_HAVE_IBVERBS)
        rdma.reset();
#endif
        if (d_argmax_keys) cudaFree(d_argmax_keys);
        if (d_sm_send) cudaFree(d_sm_send);
        if (d_sm_recv) cudaFree(d_sm_recv);
        if (d_peer) cudaFree(d_peer);
        if (h_tx) cudaFreeHost(h_tx);
        if (h_rx) cudaFreeHost(h_rx);
    }

    bool ensure_argmax_cap(size_t count) {
        if (count <= d_argmax_cap) return true;
        if (d_argmax_keys) { cudaFree(d_argmax_keys); d_argmax_keys = nullptr; }
        const size_t cap = std::max<size_t>(count, 64u);
        if (cudaMalloc(&d_argmax_keys, cap * sizeof(uint64_t)) != cudaSuccess) return false;
        d_argmax_cap = cap;
        return true;
    }

    bool ensure_sm_cap(size_t count, int world_size) {
        if (count <= d_sm_cap) return true;
        if (d_sm_send) { cudaFree(d_sm_send); d_sm_send = nullptr; }
        if (d_sm_recv) { cudaFree(d_sm_recv); d_sm_recv = nullptr; }
        const size_t cap = std::max<size_t>(count, 64u);
        if (cudaMalloc(&d_sm_send, cap * 4u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_sm_recv, cap * static_cast<size_t>(world_size) * 4u * sizeof(uint32_t)) != cudaSuccess) {
            return false;
        }
        d_sm_cap = cap;
        return true;
    }

    bool ensure_host_staging(size_t bytes) {
        if (bytes <= h_cap) return true;
        if (h_tx) { cudaFreeHost(h_tx); h_tx = nullptr; }
        if (h_rx) { cudaFreeHost(h_rx); h_rx = nullptr; }
        const size_t cap = std::max<size_t>(bytes, 65536u);
        if (cudaHostAlloc(&h_tx, cap, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc(&h_rx, cap, cudaHostAllocDefault) != cudaSuccess) {
            return false;
        }
        h_cap = cap;
        return true;
    }

    bool ensure_peer_dev(size_t bytes) {
        if (bytes <= d_peer_cap) return true;
        if (d_peer) { cudaFree(d_peer); d_peer = nullptr; }
        const size_t cap = std::max<size_t>(bytes, 65536u);
        if (cudaMalloc(&d_peer, cap) != cudaSuccess) return false;
        d_peer_cap = cap;
        return true;
    }

    // Blocking host-side peer exchange for Loopback (TCP) or InProcessBus.
    bool host_exchange(int rank, size_t bytes, std::string& err) {
        if (inproc) {
            inproc->exchange(rank, h_tx, h_rx, bytes);
            return true;
        }
        if (rank == 0) {
            return tcp.send_all(h_tx, bytes, err) && tcp.recv_all(h_rx, bytes, err);
        }
        return tcp.recv_all(h_rx, bytes, err) && tcp.send_all(h_tx, bytes, err);
    }

    bool is_capturing(cudaStream_t stream) const {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return cudaStreamIsCapturing(stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusActive;
    }
};

TpComm::TpComm() = default;
TpComm::~TpComm() = default;
TpComm::TpComm(TpComm&&) noexcept = default;
TpComm& TpComm::operator=(TpComm&&) noexcept = default;

std::shared_ptr<TpComm> TpComm::single() {
    auto c = std::make_shared<TpComm>();
    c->world_size_ = 1;
    c->rank_ = 0;
    c->active_backend_ = TpBackend::Auto;
    return c;
}

std::pair<std::shared_ptr<TpComm>, std::shared_ptr<TpComm>> TpComm::create_inprocess_pair() {
    auto bus = std::make_shared<InProcessBus>();
    auto make_one = [&](int r) {
        auto c = std::make_shared<TpComm>();
        c->world_size_ = 2;
        c->rank_ = r;
        c->active_backend_ = TpBackend::Loopback;
        c->impl_ = std::make_unique<Impl>();
        c->impl_->cfg.world_size = 2;
        c->impl_->cfg.rank = r;
        c->impl_->cfg.backend = TpBackend::Loopback;
        c->impl_->inproc = bus;
        return c;
    };
    return {make_one(0), make_one(1)};
}

std::shared_ptr<TpComm> TpComm::create(const TpConfig& cfg, std::string& err) {
    if (cfg.world_size <= 1) {
        return single();
    }
    if (cfg.world_size != 2) {
        err = "tp_comm: only --tp 1 or --tp 2 is supported (got " + std::to_string(cfg.world_size) + ")";
        return nullptr;
    }
    if (cfg.rank < 0 || cfg.rank >= cfg.world_size) {
        err = "tp_comm: --tp-rank must be 0 or 1 (got " + std::to_string(cfg.rank) + ")";
        return nullptr;
    }
    std::string host;
    int port = 0;
    if (!platform::TcpChannel::parse_host_port(cfg.master, host, port)) {
        err = "tp_comm: --tp-master must be <host:port> (e.g. 192.0.2.1:29500), got '" + cfg.master + "'";
        return nullptr;
    }

    auto comm = std::make_shared<TpComm>();
    comm->world_size_ = cfg.world_size;
    comm->rank_ = cfg.rank;
    comm->impl_ = std::make_unique<Impl>();
    comm->impl_->cfg = cfg;

    // 1. Establish TCP bootstrap & control channel between rank 0 and rank 1
    basalt::log::info("tp", "rank %d/%d connecting bootstrap channel %s (%s)",
                      cfg.rank, cfg.world_size, cfg.master.c_str(), tp_backend_name(cfg.backend));
    const bool tcp_ok = (cfg.rank == 0)
        ? comm->impl_->tcp.listen_and_accept(host, port, 60000, err)
        : comm->impl_->tcp.connect_with_retry(host, port, 60000, err);
    if (!tcp_ok) return nullptr;

    if (cfg.backend == TpBackend::Loopback) {
        comm->active_backend_ = TpBackend::Loopback;
        basalt::log::info("tp", "rank %d/%d ready (backend=loopback TCP %s)",
                          cfg.rank, cfg.world_size, cfg.master.c_str());
        return comm;
    }

    // 2. Enforce RoCEv2 NCCL defaults and initialize NCCL communicator
    apply_rocev2_nccl_defaults();
    if (!comm->impl_->nccl.load(err)) return nullptr;

    NcclUniqueId uid{};
    if (cfg.rank == 0) {
        const int rc = comm->impl_->nccl.get_unique_id(&uid);
        if (rc != kNcclSuccess) {
            err = "tp_comm: ncclGetUniqueId failed: " + comm->impl_->nccl.err_str(rc);
            return nullptr;
        }
        if (!comm->impl_->tcp.send_all(&uid, sizeof(uid), err)) return nullptr;
    } else {
        if (!comm->impl_->tcp.recv_all(&uid, sizeof(uid), err)) return nullptr;
    }

    const int irc = comm->impl_->nccl.comm_init_rank(&comm->impl_->nccl_comm, cfg.world_size, uid, cfg.rank);
    if (irc != kNcclSuccess) {
        err = "tp_comm: ncclCommInitRank failed: " + comm->impl_->nccl.err_str(irc);
        return nullptr;
    }
    comm->active_backend_ = TpBackend::Nccl;

    // 3. Optionally bring up RoCEnante one-shot libibverbs RDMA fast path (<= 64 KiB decode payloads)
    if (cfg.backend == TpBackend::Auto || cfg.backend == TpBackend::Rdma) {
#if defined(BASALT_HAVE_IBVERBS)
        auto rdma = std::make_unique<RocenanteRdma>();
        std::string rerr;
        if (rdma->init(cfg.rank, comm->impl_->tcp, rerr)) {
            comm->impl_->rdma = std::move(rdma);
            if (cfg.backend == TpBackend::Rdma) comm->active_backend_ = TpBackend::Rdma;
            basalt::log::info("tp", "rank %d/%d RoCEnante RDMA fast path active (%d CX-7 port%s, <= %zu KiB)",
                              cfg.rank, cfg.world_size, comm->impl_->rdma->n_active,
                              comm->impl_->rdma->n_active == 1 ? "" : "s",
                              kRdmaSmallThresholdBytes / 1024u);
        } else if (cfg.backend == TpBackend::Rdma) {
            err = "tp_comm: --tp-backend rdma requested but RDMA init failed: " + rerr;
            return nullptr;
        } else {
            basalt::log::info("tp", "rank %d/%d RoCEnante RDMA unavailable (%s); using NCCL RoCEv2",
                              cfg.rank, cfg.world_size, rerr.c_str());
        }
#else
        if (cfg.backend == TpBackend::Rdma) {
            err = "tp_comm: --tp-backend rdma requested but build has no libibverbs headers";
            return nullptr;
        }
#endif
    }

    basalt::log::info("tp", "rank %d/%d ready (%s)", cfg.rank, cfg.world_size, comm->summary().c_str());
    return comm;
}

bool TpComm::has_rdma_fast_path() const {
#if defined(BASALT_HAVE_IBVERBS)
    return impl_ && impl_->rdma && impl_->rdma->n_active > 0;
#else
    return false;
#endif
}

bool TpComm::supports_cuda_graph() const {
    if (!enabled() || !impl_) return true;
    return impl_->nccl_comm != nullptr && active_backend_ != TpBackend::Loopback;
}

bool TpComm::supports_async_stream() const {
    if (!enabled() || !impl_) return true;
    return impl_->nccl_comm != nullptr && active_backend_ != TpBackend::Loopback;
}

std::string TpComm::summary() const {
    if (!enabled()) return "tp=1";
    std::ostringstream os;
    os << "tp=" << world_size_ << " rank=" << rank_ << " backend=" << tp_backend_name(active_backend_);
    if (has_rdma_fast_path()) os << "+rocenante";
    return os.str();
}

bool TpComm::allreduce_sum_bf16(void* dev_buf, size_t elems, cudaStream_t stream, std::string* err) {
    if (!enabled() || elems == 0) return true;
    const size_t bytes = elems * sizeof(__nv_bfloat16);

#if defined(BASALT_HAVE_IBVERBS)
    // RoCEnante one-shot RDMA fast path for eager small decode payloads (<= 64 KiB)
    if (impl_->rdma && bytes <= kRdmaSmallThresholdBytes && !impl_->is_capturing(stream) &&
        (active_backend_ == TpBackend::Rdma || impl_->cfg.backend == TpBackend::Auto)) {
        cudaMemcpyAsync(impl_->rdma->h_tx, dev_buf, bytes, cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            if (err) *err = "tp_comm: CUDA sync before RDMA bf16 allreduce failed";
            return false;
        }
        std::string rerr;
        if (!impl_->rdma->exchange(bytes, rerr)) {
            if (err) *err = rerr;
            return false;
        }
        tp_detail::launch_bf16_add_inplace(dev_buf, impl_->rdma->d_rx, elems, stream);
        return true;
    }
#endif

    if (impl_->nccl_comm) {
        const int rc = impl_->nccl.all_reduce(dev_buf, dev_buf, elems, kNcclBfloat16, kNcclSum, impl_->nccl_comm, stream);
        if (rc != kNcclSuccess) {
            if (err) *err = "tp_comm: ncclAllReduce(bf16) failed: " + impl_->nccl.err_str(rc);
            return false;
        }
        return true;
    }

    // Loopback / In-Process path
    if (!impl_->ensure_host_staging(bytes) || !impl_->ensure_peer_dev(bytes)) {
        if (err) *err = "tp_comm: staging alloc failed";
        return false;
    }
    cudaMemcpyAsync(impl_->h_tx, dev_buf, bytes, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        if (err) *err = "tp_comm: sync before loopback bf16 exchange failed";
        return false;
    }
    std::string lerr;
    if (!impl_->host_exchange(rank_, bytes, lerr)) {
        if (err) *err = lerr;
        return false;
    }
    cudaMemcpyAsync(impl_->d_peer, impl_->h_rx, bytes, cudaMemcpyHostToDevice, stream);
    tp_detail::launch_bf16_add_inplace(dev_buf, impl_->d_peer, elems, stream);
    return true;
}

bool TpComm::allreduce_sum_f32(float* dev_buf, size_t elems, cudaStream_t stream, std::string* err) {
    if (!enabled() || elems == 0) return true;
    const size_t bytes = elems * sizeof(float);

#if defined(BASALT_HAVE_IBVERBS)
    if (impl_->rdma && bytes <= kRdmaSmallThresholdBytes && !impl_->is_capturing(stream) &&
        (active_backend_ == TpBackend::Rdma || impl_->cfg.backend == TpBackend::Auto)) {
        cudaMemcpyAsync(impl_->rdma->h_tx, dev_buf, bytes, cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            if (err) *err = "tp_comm: CUDA sync before RDMA f32 allreduce failed";
            return false;
        }
        std::string rerr;
        if (!impl_->rdma->exchange(bytes, rerr)) {
            if (err) *err = rerr;
            return false;
        }
        tp_detail::launch_f32_add_inplace(dev_buf, reinterpret_cast<const float*>(impl_->rdma->d_rx), elems, stream);
        return true;
    }
#endif

    if (impl_->nccl_comm) {
        const int rc = impl_->nccl.all_reduce(dev_buf, dev_buf, elems, kNcclFloat32, kNcclSum, impl_->nccl_comm, stream);
        if (rc != kNcclSuccess) {
            if (err) *err = "tp_comm: ncclAllReduce(f32) failed: " + impl_->nccl.err_str(rc);
            return false;
        }
        return true;
    }

    if (!impl_->ensure_host_staging(bytes) || !impl_->ensure_peer_dev(bytes)) {
        if (err) *err = "tp_comm: staging alloc failed";
        return false;
    }
    cudaMemcpyAsync(impl_->h_tx, dev_buf, bytes, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        if (err) *err = "tp_comm: sync before loopback f32 exchange failed";
        return false;
    }
    std::string lerr;
    if (!impl_->host_exchange(rank_, bytes, lerr)) {
        if (err) *err = lerr;
        return false;
    }
    cudaMemcpyAsync(impl_->d_peer, impl_->h_rx, bytes, cudaMemcpyHostToDevice, stream);
    tp_detail::launch_f32_add_inplace(dev_buf, reinterpret_cast<const float*>(impl_->d_peer), elems, stream);
    return true;
}

bool TpComm::allreduce_argmax_f32(float* dev_vals, int32_t* dev_ids, int count, cudaStream_t stream,
                                  std::string* err) {
    if (!enabled() || count <= 0) return true;
    const size_t n = static_cast<size_t>(count);
    const size_t bytes = n * sizeof(uint64_t);
    if (!impl_->ensure_argmax_cap(n)) {
        if (err) *err = "tp_comm: argmax scratch alloc failed";
        return false;
    }
    tp_detail::launch_pack_argmax_u64(dev_vals, dev_ids, impl_->d_argmax_keys, count, stream);

#if defined(BASALT_HAVE_IBVERBS)
    if (impl_->rdma && bytes <= kRdmaSmallThresholdBytes && !impl_->is_capturing(stream) &&
        (active_backend_ == TpBackend::Rdma || impl_->cfg.backend == TpBackend::Auto)) {
        cudaMemcpyAsync(impl_->rdma->h_tx, impl_->d_argmax_keys, bytes, cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            if (err) *err = "tp_comm: sync before RDMA argmax failed";
            return false;
        }
        std::string rerr;
        if (!impl_->rdma->exchange(bytes, rerr)) {
            if (err) *err = rerr;
            return false;
        }
        auto* tx = reinterpret_cast<uint64_t*>(impl_->rdma->h_tx);
        const auto* rx = reinterpret_cast<const uint64_t*>(impl_->rdma->h_rx);
        for (size_t i = 0; i < n; ++i) {
            if (rx[i] > tx[i]) tx[i] = rx[i];
        }
        cudaMemcpyAsync(impl_->d_argmax_keys, tx, bytes, cudaMemcpyHostToDevice, stream);
        tp_detail::launch_unpack_argmax_u64(impl_->d_argmax_keys, dev_vals, dev_ids, count, stream);
        return true;
    }
#endif

    if (impl_->nccl_comm) {
        const int rc = impl_->nccl.all_reduce(
            impl_->d_argmax_keys, impl_->d_argmax_keys, n, kNcclUint64, kNcclMax, impl_->nccl_comm, stream);
        if (rc != kNcclSuccess) {
            if (err) *err = "tp_comm: ncclAllReduce(argmax u64) failed: " + impl_->nccl.err_str(rc);
            return false;
        }
        tp_detail::launch_unpack_argmax_u64(impl_->d_argmax_keys, dev_vals, dev_ids, count, stream);
        return true;
    }

    // Loopback / In-Process path
    if (!impl_->ensure_host_staging(bytes)) {
        if (err) *err = "tp_comm: staging alloc failed";
        return false;
    }
    cudaMemcpyAsync(impl_->h_tx, impl_->d_argmax_keys, bytes, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        if (err) *err = "tp_comm: sync before loopback argmax failed";
        return false;
    }
    std::string lerr;
    if (!impl_->host_exchange(rank_, bytes, lerr)) {
        if (err) *err = lerr;
        return false;
    }
    auto* tx = reinterpret_cast<uint64_t*>(impl_->h_tx);
    const auto* rx = reinterpret_cast<const uint64_t*>(impl_->h_rx);
    for (size_t i = 0; i < n; ++i) {
        if (rx[i] > tx[i]) tx[i] = rx[i];
    }
    cudaMemcpyAsync(impl_->d_argmax_keys, tx, bytes, cudaMemcpyHostToDevice, stream);
    tp_detail::launch_unpack_argmax_u64(impl_->d_argmax_keys, dev_vals, dev_ids, count, stream);
    return true;
}

bool TpComm::allreduce_argmax_softmax_f32(const float* dev_vals, const int32_t* dev_ids, const float* dev_z_or_prob,
                                          int32_t vocab_offset, bool z_is_prob,
                                          int32_t* out_ids, float* out_probs, int count, cudaStream_t stream,
                                          std::string* err) {
    if (!enabled() || count <= 0) return true;
    const size_t n = static_cast<size_t>(count);
    const size_t send_bytes = n * 4u * sizeof(uint32_t);
    if (!impl_->ensure_sm_cap(n, world_size_)) {
        if (err) *err = "tp_comm: softmax scratch alloc failed";
        return false;
    }
    tp_detail::launch_pack_softmax_part(dev_vals, dev_ids, dev_z_or_prob, vocab_offset, z_is_prob,
                                        impl_->d_sm_send, count, stream);

    if (impl_->nccl_comm && (impl_->is_capturing(stream) || !has_rdma_fast_path())) {
        const int rc = impl_->nccl.all_gather(
            impl_->d_sm_send, impl_->d_sm_recv, n * 2u, kNcclUint64, impl_->nccl_comm, stream);
        if (rc != kNcclSuccess) {
            if (err) *err = "tp_comm: ncclAllGather(softmax) failed: " + impl_->nccl.err_str(rc);
            return false;
        }
        tp_detail::launch_combine_softmax_parts(impl_->d_sm_recv, world_size_, out_ids, out_probs, count, stream);
        return true;
    }

#if defined(BASALT_HAVE_IBVERBS)
    if (impl_->rdma && send_bytes <= kRdmaSmallThresholdBytes && !impl_->is_capturing(stream)) {
        cudaMemcpyAsync(impl_->rdma->h_tx, impl_->d_sm_send, send_bytes, cudaMemcpyDeviceToHost, stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            if (err) *err = "tp_comm: sync before RDMA softmax failed";
            return false;
        }
        std::string rerr;
        if (!impl_->rdma->exchange(send_bytes, rerr)) {
            if (err) *err = rerr;
            return false;
        }
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(impl_->d_sm_recv) + static_cast<size_t>(rank_) * send_bytes,
                        impl_->rdma->h_tx, send_bytes, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(impl_->d_sm_recv) + static_cast<size_t>(1 - rank_) * send_bytes,
                        impl_->rdma->h_rx, send_bytes, cudaMemcpyHostToDevice, stream);
        tp_detail::launch_combine_softmax_parts(impl_->d_sm_recv, world_size_, out_ids, out_probs, count, stream);
        return true;
    }
#endif

    // Loopback / In-Process path
    if (!impl_->ensure_host_staging(send_bytes)) {
        if (err) *err = "tp_comm: staging alloc failed";
        return false;
    }
    cudaMemcpyAsync(impl_->h_tx, impl_->d_sm_send, send_bytes, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        if (err) *err = "tp_comm: sync before loopback softmax failed";
        return false;
    }
    std::string lerr;
    if (!impl_->host_exchange(rank_, send_bytes, lerr)) {
        if (err) *err = lerr;
        return false;
    }
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(impl_->d_sm_recv) + static_cast<size_t>(rank_) * send_bytes,
                    impl_->h_tx, send_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(reinterpret_cast<uint8_t*>(impl_->d_sm_recv) + static_cast<size_t>(1 - rank_) * send_bytes,
                    impl_->h_rx, send_bytes, cudaMemcpyHostToDevice, stream);
    tp_detail::launch_combine_softmax_parts(impl_->d_sm_recv, world_size_, out_ids, out_probs, count, stream);
    return true;
}

bool TpComm::allgather_f32(const float* send_buf, float* recv_buf, size_t elems_per_rank, cudaStream_t stream,
                           std::string* err) {
    if (!enabled() || elems_per_rank == 0) {
        if (send_buf != recv_buf && elems_per_rank > 0) {
            cudaMemcpyAsync(recv_buf, send_buf, elems_per_rank * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        return true;
    }

    if (impl_->nccl_comm) {
        const int rc = impl_->nccl.all_gather(
            send_buf, recv_buf, elems_per_rank, kNcclFloat32, impl_->nccl_comm, stream);
        if (rc != kNcclSuccess) {
            if (err) *err = "tp_comm: ncclAllGather(f32) failed: " + impl_->nccl.err_str(rc);
            return false;
        }
        return true;
    }

    const size_t bytes = elems_per_rank * sizeof(float);
    if (!impl_->ensure_host_staging(bytes)) {
        if (err) *err = "tp_comm: staging alloc failed";
        return false;
    }
    cudaMemcpyAsync(impl_->h_tx, send_buf, bytes, cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        if (err) *err = "tp_comm: sync before loopback allgather failed";
        return false;
    }
    std::string lerr;
    if (!impl_->host_exchange(rank_, bytes, lerr)) {
        if (err) *err = lerr;
        return false;
    }
    cudaMemcpyAsync(recv_buf + static_cast<size_t>(rank_) * elems_per_rank,
                    impl_->h_tx, bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(recv_buf + static_cast<size_t>(1 - rank_) * elems_per_rank,
                    impl_->h_rx, bytes, cudaMemcpyHostToDevice, stream);
    return true;
}

bool TpComm::broadcast_bytes(void* buf, size_t bytes, std::string* err) {
    if (!enabled() || bytes == 0) return true;
    if (impl_->inproc) {
        impl_->inproc->broadcast(rank_, buf, bytes);
        return true;
    }
    std::string berr;
    const bool ok = (rank_ == 0) ? impl_->tcp.send_all(buf, bytes, berr) : impl_->tcp.recv_all(buf, bytes, berr);
    if (!ok && err) *err = berr;
    return ok;
}

bool TpComm::broadcast_i32(int32_t* buf, size_t count, std::string* err) {
    return broadcast_bytes(buf, count * sizeof(int32_t), err);
}

bool TpComm::broadcast_string(std::string& s, std::string* err) {
    if (!enabled()) return true;
    uint64_t len = (rank_ == 0) ? static_cast<uint64_t>(s.size()) : 0ull;
    if (!broadcast_bytes(&len, sizeof(len), err)) return false;
    if (rank_ != 0) s.resize(static_cast<size_t>(len));
    if (len == 0) return true;
    return broadcast_bytes(s.data(), static_cast<size_t>(len), err);
}

}  // namespace basalt::core
