// src/models/nemochonk/model.cpp - NemoChonk model plan/attach: LoadPlan GPU weight placement,
// 4-tier ExpertTier (VRAM LRU + pinned RAM + CPU MXFP4 pool), draft Q8_0 screen head, and separable vision.
#include "models/nemochonk/model.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/nemochonk/kernels/mxfp8_linear.hpp"
#include "models/nemochonk/kernels/nemochonk_ops.hpp"
#include "models/nemochonk/session.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>

namespace basalt::models::nemochonk {
namespace {

constexpr uint64_t kModuleRoom = 256ull << 20;
constexpr uint64_t kScratchRoom = 512ull << 20;
constexpr uint64_t kExpertLendSeg = 256ull << 20;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;

}  // namespace

NemoChonkModel::NemoChonkModel(NemoChonkOptions cfg) : cfg_(std::move(cfg)) {}

NemoChonkModel::~NemoChonkModel() {
    tier_.reset();
    draft_tier_.reset();
    for (auto& [_, t] : dev_) {
        if (t.ptr) cudaFree(t.ptr);
    }
    if (draft_head_q80_) cudaFree(draft_head_q80_);
    if (draft_head_screen_) cudaFree(draft_head_screen_);
    if (vision_dev_) cudaFree(vision_dev_);
    if (h_rows_) cudaFreeHost(h_rows_);
    if (h_act_) cudaFreeHost(h_act_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

const DevTensor* NemoChonkModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

int NemoChonkModel::moe_tier_index(int block) const {
    if (block < 0 || block >= static_cast<int>(block_to_moe_idx_.size())) return -1;
    return block_to_moe_idx_[static_cast<size_t>(block)];
}

model::PeerHooks* NemoChonkModel::peer() const { return tier_.get(); }

bool NemoChonkModel::open_tiers(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    block_to_moe_idx_.assign(static_cast<size_t>(g.n_blocks), -1);

    std::vector<core::ExpertTierSpec::Layer> layers;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (!pack_.has_experts(b)) continue;
        const ExpertLayerInfo& ei = pack_.experts[static_cast<size_t>(b)];
        block_to_moe_idx_[static_cast<size_t>(b)] = static_cast<int>(layers.size());
        core::ExpertTierSpec::Layer l;
        l.gu_type = ei.gu_type;
        l.d_type = ei.d_type;
        l.offset = ei.offset;
        l.blob_bytes = ei.blob_bytes;
        l.non_gated = ei.non_gated;
        l.clamped_relu2_limit = g.clamped_relu2_limit;
        layers.push_back(l);
    }
    if (layers.empty()) return true;

    const size_t rows_elems =
        static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(g.n_expert_used) * static_cast<size_t>(g.n_latent);
    if (cudaHostAlloc(&h_rows_, rows_elems * sizeof(float), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&h_rows_dev_, h_rows_, 0) != cudaSuccess) {
        err = "nemochonk: failed to allocate mapped host_rows for CPU expert offload";
        return false;
    }
    const size_t act_elems = static_cast<size_t>(kMaxWindowTokens) * static_cast<size_t>(g.n_latent);
    if (cudaHostAlloc(&h_act_, act_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "nemochonk: failed to allocate pinned host_act buffer";
        return false;
    }

    core::ExpertTierSpec spec;
    spec.area = "basalt nemochonk";
    spec.name = "nemochonk";
    spec.n_layers = static_cast<int>(layers.size());
    spec.n_expert = g.n_expert;
    spec.top_k = g.n_expert_used;
    spec.n_embd = g.n_latent;
    spec.n_ff = g.n_ff_exp;
    spec.layers = std::move(layers);
    spec.path = pack_.file.path();
    spec.fd = read_fd_;
    spec.range = pack_.experts_range;
    spec.gpus = req.gpus;
    spec.diag_tier_ram = req.diag_tier_ram;
    spec.diag_tier_vram = req.diag_tier_vram;
    spec.diag_tier_frozen = req.diag_tier_frozen;
    spec.vram_reserve_mib = req.vram_reserve_mib;
    spec.peer_reserve_mib = req.peer_reserve_mib;
    spec.expert_cache = req.expert_cache;
    spec.resident_budget = req.resident_budget;
    spec.pool_workers = req.pool_workers;
    spec.pool_affinity = req.pool_affinity;
    spec.pool_affinity_given = req.pool_affinity_given;
    spec.expert_profile = req.expert_profile;
    spec.claims_per_row = kClaimsPerRow;
    spec.victim_half_life = kVictimHalfLife;
    spec.admit_margin = kAdmitMargin;
    spec.keep_homes = true;
    spec.lend_segment = kExpertLendSeg;

    tier_ = std::make_unique<core::ExpertTier>(std::move(spec));
    core::ExpertTier::Reserve res;
    res.copies = kScratchRoom;
    res.homes = kScratchRoom;
    res.beside_homes = kScratchRoom;
    res.modules = kModuleRoom;
    if (!tier_->open(res, h_rows_, reads, err)) return false;

    // Optional MTP drafter expert tier (`mtp/experts`, 1 layer x 512 non-gated MXFP4 experts)
    if (g.has_mtp && cfg_.mtp_depth > 0 && pack_.mtp_experts.blob_bytes > 0) {
        core::ExpertTierSpec dspec;
        dspec.area = "basalt nemochonk-mtp";
        dspec.name = "nemochonk-mtp";
        dspec.n_layers = 1;
        dspec.n_expert = g.n_expert;
        dspec.top_k = g.n_expert_used;
        dspec.n_embd = g.n_latent;
        dspec.n_ff = g.n_ff_exp;
        core::ExpertTierSpec::Layer dl;
        dl.gu_type = pack_.mtp_experts.gu_type;
        dl.d_type = pack_.mtp_experts.d_type;
        dl.offset = pack_.mtp_experts.offset;
        dl.blob_bytes = pack_.mtp_experts.blob_bytes;
        dl.non_gated = pack_.mtp_experts.non_gated;
        dl.clamped_relu2_limit = g.clamped_relu2_limit;
        dspec.layers.push_back(dl);
        dspec.path = pack_.file.path();
        dspec.fd = read_fd_;
        dspec.range = pack_.mtp_experts_range;
        dspec.gpus = req.gpus;
        dspec.vram_reserve_mib = req.vram_reserve_mib;
        dspec.pool_workers = req.pool_workers;
        dspec.pool_affinity = req.pool_affinity;
        dspec.pool_affinity_given = req.pool_affinity_given;
        dspec.claims_per_row = kClaimsPerRow;
        dspec.victim_half_life = kVictimHalfLife;
        dspec.admit_margin = kAdmitMargin;
        dspec.keep_homes = true;

        draft_tier_ = std::make_unique<core::ExpertTier>(std::move(dspec));
        if (!draft_tier_->open(res, h_rows_, reads, err)) return false;
    }
    return true;
}

bool NemoChonkModel::build_draft_q80_screen(std::string& err) {
    if (cfg_.draft_lm_head != DraftLmHeadMode::Q80Screen || !pack_.geo.has_mtp || cfg_.mtp_depth <= 0) {
        return true;
    }
    const DevTensor* out_w = tensor("output.weight");
    if (!out_w || !out_w->ptr) return true;
    const int n_in = pack_.geo.n_embd;
    const int64_t n_vocab = pack_.geo.n_vocab;
    if (!kernels::q80_screen_supported(n_in)) {
        basalt::log::warn("nemochonk", "q80-screen unsupported for n_embd=%d; falling back to BF16 draft lm_head", n_in);
        cfg_.draft_lm_head = DraftLmHeadMode::Bf16;
        return true;
    }
    const size_t q80_bytes = static_cast<size_t>(n_vocab) * static_cast<size_t>(n_in / 32) * 34u;
    const size_t scr_bytes = kernels::q80_screen_bytes(n_in, n_vocab);
    if (cudaMalloc(&draft_head_q80_, q80_bytes) != cudaSuccess ||
        cudaMalloc(&draft_head_screen_, scr_bytes) != cudaSuccess) {
        if (draft_head_q80_) { cudaFree(draft_head_q80_); draft_head_q80_ = nullptr; }
        if (draft_head_screen_) { cudaFree(draft_head_screen_); draft_head_screen_ = nullptr; }
        basalt::log::warn("nemochonk", "insufficient VRAM for draft q80-screen head (%.1f MiB); using BF16 draft head",
                          static_cast<double>(q80_bytes + scr_bytes) / (1024.0 * 1024.0));
        cfg_.draft_lm_head = DraftLmHeadMode::Bf16;
        return true;
    }
    launch_bf16_to_q8_0_rows(static_cast<const __nv_bfloat16*>(out_w->ptr),
                             static_cast<uint8_t*>(draft_head_q80_), n_vocab, n_in, nullptr);
    kernels::q80_screen_pack(draft_head_q80_, n_in, n_vocab, draft_head_screen_, nullptr);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = "nemochonk: failed building draft q80-screen lm_head";
        return false;
    }
    basalt::log::info("nemochonk", "packed draft-only Q8_0 screening lm_head (%.1f MiB; verify remains exact BF16->FP32)",
                      static_cast<double>(q80_bytes + scr_bytes) / (1024.0 * 1024.0));
    return true;
}

model::Result NemoChonkModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) sessions;
    if (req.paths.empty()) {
        return {model::Status::Error, "nemochonk: no model pack path provided"};
    }
    std::string err;
    if (!open_pack(req.paths[0], pack_, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }
    if (req.spec == 1) {
        cfg_.mtp_depth = 0;
    } else if (req.spec > 1) {
        cfg_.mtp_depth = std::min(3, req.spec - 1);
    }
    if (!req.vision && cfg_.vision_mode == VisionMode::Resident) {
        cfg_.vision_mode = VisionMode::Off;
    }
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;

    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_blocks;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_expert_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    max_context_ = req.max_context > 0 ? req.max_context : g.context_length;

    read_fd_ = platform::open_fd_utf8(req.paths[0]);
    if (read_fd_ < 0) {
        return {model::Status::Error, "nemochonk: cannot open pack " + req.paths[0]};
    }
    const int file_id = reads.file_fd(read_fd_);

    // Queue every non-routed trunk + MTP tensor to GPU VRAM via Basalt's LoadPlan.
    uint64_t dense_bytes = 0;
    for (const auto& [name, tr] : pack_.tensors) {
        if (name.rfind("mtp.", 0) == 0 && cfg_.mtp_depth <= 0) continue;
        DevTensor dt;
        dt.name = name;
        dt.type = tr.type;
        dt.bytes = tr.bytes;
        dt.shape = tr.shape;
        if (cudaMalloc(&dt.ptr, dt.bytes) != cudaSuccess) {
            return {model::Status::Error, "nemochonk: out of VRAM allocating " + name};
        }
        core::LoadItem it;
        it.file = file_id;
        it.off = tr.offset;
        it.bytes = tr.bytes;
        it.dev = dt.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        reads.add(it);
        dense_bytes += dt.bytes;
        dev_.emplace(name, std::move(dt));
    }

    // Separable Pixtral vision encoder placement (`--vision resident|cpu-stage|off`)
    if (g.has_vision && cfg_.vision_mode == VisionMode::Resident && pack_.vision_range.bytes > 0) {
        if (cudaMalloc(&vision_dev_, pack_.vision_range.bytes) != cudaSuccess) {
            basalt::log::warn("nemochonk", "insufficient VRAM for resident Pixtral vision (%.2f GiB); falling back to cpu-stage",
                              static_cast<double>(pack_.vision_range.bytes) / (1024.0 * 1024.0 * 1024.0));
            cfg_.vision_mode = VisionMode::CpuStage;
        } else {
            core::LoadItem vit;
            vit.file = file_id;
            vit.off = pack_.vision_range.offset;
            vit.bytes = pack_.vision_range.bytes;
            vit.dev = vision_dev_;
            vit.device = device_;
            vit.conv = core::Conv::Copy;
            reads.add(vit);
        }
    }

    // Open 4-tier ExpertTier for trunk MoE (+ optional MTP MoE)
    if (!open_tiers(req, reads, err)) {
        return {model::Status::Error, err};
    }

    const char* vis_label = cfg_.vision_mode == VisionMode::Resident ? "resident"
                          : cfg_.vision_mode == VisionMode::CpuStage ? "cpu-stage"
                                                                     : "off";
    const char* head_label = cfg_.draft_lm_head == DraftLmHeadMode::Q80Screen ? "q80-screen" : "bf16";
    basalt::log::info("nemochonk",
                      "planned %d blocks, %zu non-routed tensors (%.2f GiB), mtp_depth=%d adaptive=%d draft_head=%s "
                      "shortcut_overlap=%d vision=%s prefix_cache=%d",
                      g.n_blocks, dev_.size(), static_cast<double>(dense_bytes) / (1024.0 * 1024.0 * 1024.0),
                      cfg_.mtp_depth, cfg_.mtp_adaptive ? 1 : 0, head_label,
                      cfg_.shortcut_moe_overlap ? 1 : 0, vis_label, cfg_.prefix_cache ? 1 : 0);
    return {};
}

bool NemoChonkModel::fuse_gdp_inputs(std::string& err) {
    static const char* kParts[6] = {
        "gdp_q.weight", "gdp_k.weight", "gdp_v.weight",
        "gdp_gate.weight", "gdp_decay.weight", "gdp_beta.weight",
    };
    const Geometry& g = pack_.geo;
    int fused_count = 0;
    for (int b = 0; b < g.n_blocks; ++b) {
        if (g.blocks[static_cast<size_t>(b)].mixer != MixerKind::Gdp) continue;
        const std::string pfx = "blk." + std::to_string(b) + ".";
        uint64_t total_bytes = 0;
        uint64_t total_rows = 0;
        const DevTensor* parts[6] = {};
        for (int i = 0; i < 6; ++i) {
            parts[i] = tensor(pfx + kParts[i]);
            if (!parts[i] || !parts[i]->ptr || parts[i]->type != 30) {
                err = "nemochonk: missing BF16 GDP input weight " + pfx + kParts[i];
                return false;
            }
            total_bytes += parts[i]->bytes;
            if (parts[i]->shape.size() >= 2) total_rows += parts[i]->shape[1];
        }
        void* fused_ptr = nullptr;
        if (cudaMalloc(&fused_ptr, total_bytes) != cudaSuccess) {
            // Non-fatal fallback: keep unfused tensors if VRAM is tight
            return true;
        }
        uint64_t off = 0;
        for (int i = 0; i < 6; ++i) {
            cudaMemcpy(static_cast<uint8_t*>(fused_ptr) + off, parts[i]->ptr, parts[i]->bytes, cudaMemcpyDeviceToDevice);
            off += parts[i]->bytes;
        }
        for (int i = 0; i < 6; ++i) {
            auto it = dev_.find(pfx + kParts[i]);
            if (it != dev_.end()) {
                if (it->second.ptr) cudaFree(it->second.ptr);
                dev_.erase(it);
            }
        }
        DevTensor dt;
        dt.name = pfx + "gdp_in.weight";
        dt.shape = {static_cast<uint64_t>(g.n_embd), total_rows};
        if (cfg_.pack_gdp_mxfp8 && (g.n_embd % 128 == 0)) {
            const uint64_t mx8_bytes = total_rows * static_cast<uint64_t>(g.n_embd / 128) * 132ull;
            void* mx8_ptr = nullptr;
            if (cudaMalloc(&mx8_ptr, mx8_bytes) == cudaSuccess) {
                launch_bf16_to_mxfp8_planar_pack(
                    static_cast<const __nv_bfloat16*>(fused_ptr),
                    static_cast<uint8_t*>(mx8_ptr),
                    static_cast<int>(total_rows), g.n_embd, nullptr);
                cudaDeviceSynchronize();
                cudaFree(fused_ptr);
                dt.ptr = mx8_ptr;
                dt.type = 46;
                dt.bytes = mx8_bytes;
            } else {
                dt.ptr = fused_ptr;
                dt.type = 30;
                dt.bytes = total_bytes;
            }
        } else {
            dt.ptr = fused_ptr;
            dt.type = 30;
            dt.bytes = total_bytes;
        }
        dev_.emplace(dt.name, std::move(dt));
        ++fused_count;
    }
    if (fused_count > 0) {
        basalt::log::info("nemochonk", "fused 6 BF16 GDP input projections -> 1 %s matrix across %d GDP blocks",
                          cfg_.pack_gdp_mxfp8 ? "planar MXFP8" : "BF16", fused_count);
    }
    return true;
}

bool NemoChonkModel::repack_mxfp8_planar(std::string& err) {
    uint64_t max_bytes = 0;
    for (const auto& [name, dt] : dev_) {
        if (dt.type != 46 || !dt.ptr || dt.shape.size() < 2) continue;
        if (name.size() >= 13 && name.compare(name.size() - 13, 13, "gdp_in.weight") == 0) continue;
        if (dt.bytes > max_bytes) max_bytes = dt.bytes;
    }
    if (max_bytes == 0) return true;

    void* scratch = nullptr;
    if (cudaMalloc(&scratch, max_bytes) != cudaSuccess) {
        err = "nemochonk: out of VRAM allocating planar MXFP8 repack scratch";
        return false;
    }
    int count = 0;
    for (auto& [name, dt] : dev_) {
        if (dt.type != 46 || !dt.ptr || dt.shape.size() < 2) continue;
        if (name.size() >= 13 && name.compare(name.size() - 13, 13, "gdp_in.weight") == 0) continue;
        const int K = static_cast<int>(dt.shape[0]);
        const int N = static_cast<int>(dt.shape[1]);
        const uint64_t expect = static_cast<uint64_t>(N) * static_cast<uint64_t>(K / 128) * 132ull;
        if ((K % 128) != 0 || dt.bytes != expect) continue;
        launch_mxfp8_repack_planar(
            static_cast<const uint8_t*>(dt.ptr), static_cast<uint8_t*>(scratch), N, K, nullptr);
        cudaMemcpy(dt.ptr, scratch, dt.bytes, cudaMemcpyDeviceToDevice);
        ++count;
    }
    cudaDeviceSynchronize();
    cudaFree(scratch);
    if (count > 0) {
        basalt::log::info("nemochonk", "repacked %d block_mxfp8 tensors to 32B-aligned planar MXFP8 (0 extra VRAM)", count);
    }
    return true;
}

model::Result NemoChonkModel::attach(const model::LoadRequest& req,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (tier_ && !tier_->attach(err)) {
        return {model::Status::Error, "nemochonk: trunk tier attach: " + err};
    }
    if (draft_tier_ && !draft_tier_->attach(err)) {
        return {model::Status::Error, "nemochonk: mtp tier attach: " + err};
    }
    if (!build_draft_q80_screen(err)) {
        return {model::Status::Error, err};
    }
    if (!fuse_gdp_inputs(err)) {
        return {model::Status::Error, err};
    }
    if (!repack_mxfp8_planar(err)) {
        return {model::Status::Error, err};
    }

    const int n_sess = req.sessions > 0 ? req.sessions : 1;
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sess));
    for (int i = 0; i < n_sess; ++i) {
        auto s = std::make_unique<NemoChonkSession>(*this);
        if (model::Result r = s->init_device(max_context_); !r.ok()) return r;
        sessions.push_back(std::move(s));
    }
    return {};
}

}  // namespace basalt::models::nemochonk
