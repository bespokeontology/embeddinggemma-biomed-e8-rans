// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11: Lock-Free Coherent Pinned Host DDR4 Channel & Dedicated 16 GiB Offload GPU Engine
// for 100% Uniform WHT128-HLUT4 on dev3 (c9:00.0, 21/L = 840 backbone experts) and
// dev4 (04:00.0, 384/384 DSpark MTP experts + 10/L = 400 backbone experts + Wayland reserve).
//
// Architectural invariants:
//   1. Zero duplicate overlay files on disk: streams assigned experts directly from
//      experts_hlut4/{layer_XX,mtp_X}_hlut4.safetensors (+ optional router_perm.bin).
//   2. Hard runtime HBM2 cap enforced BEFORE & AFTER allocation (15,360 MiB on headless dev3,
//      15,104 MiB on Wayland dev4 leaving >= 1.25..1.90 GiB free headroom).
//   3. Zero __HIP_MEMORY_SCOPE_SYSTEM RMW atomics across PCIe: single-producer release/acquire
//      sequence numbers + local HBM2 __HIP_MEMORY_SCOPE_AGENT synchronization only.

#include "dsv41_hlut4_kernels.hpp"
#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "dsv41_ddr4_avx2.hpp"
#include "dsv41_wave9_3_rocblas.hpp"
#include "../src/dsv41_e8_rans4_file.hpp"
#include "../src/dsv41_hlut4_file.hpp"
#include "../src/dsv41_router_perm.hpp"
#include "../src/safetensors_mmap.hpp"

#include <hip/hip_runtime.h>
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

class Hlut4OffloadEngine {
public:
    static constexpr int      kNumBackboneLayers   = 40;
    static constexpr int      kNumMtpBlocks        = 3;
    static constexpr int      kTotalBlocks         = 43;
    static constexpr int      kHidden              = 5120;
    static constexpr int      kInter               = 2304;
    static constexpr int      kTp3Inter            = 768;
    static constexpr int      kMaxChunkM           = 2048;
    static constexpr int      kMaxHostPrefillM     = 4096;
    static constexpr int      kMaxMtpShChunkM      = 512;
    static constexpr int      kMaxScratchPairs     = 512;
    static constexpr int      kMaxColdPairs        = 4096;
    static constexpr size_t   kUnshardedProjTiles  = size_t(kInter / 32) * size_t(kHidden / 32); // 11,520
    static constexpr size_t   kUnshardedProjBytes  = kUnshardedProjTiles * sizeof(Hlut4Tile32x32); // 6,082,560 B
    static constexpr size_t   kUnshardedExpertBytes= 3u * kUnshardedProjBytes; // 18,247,680 B
    static constexpr int      kColdSdmaBatchE      = 3;

    // Split-SRAM Stage I: 1-DMA Contiguous CA-21S 4.000 bpw D8-Coset Cold-Expert SDMA Buffer Cap
    static constexpr size_t kE8SdmaOneExpertBytes = e8_cold_layout::kMaxExpertBytes; // 20.00 MiB (0 coset, inline CSR outliers)
    static_assert(Dsv41Ddr4ColdEngine::kE8OffOutBase == e8_cold_layout::kOffOutBase,
                  "DDR4 and GPU E8 cold-expert blob layout mismatch");
    static_assert(Dsv41Ddr4ColdEngine::kE8MaxExpertBytes == e8_cold_layout::kMaxExpertBytes,
                  "DDR4 and GPU E8 cold-expert max bytes mismatch");

    struct ColdStreamExpert {
        int32_t cold_slot = 0; // index in [0..118) inside DDR4 layer arena
        int32_t pair_off  = 0; // offset inside shared flat cold pairs buffer
        int32_t pair_cnt  = 0;
    };

    struct BlockWeightsOffload {
        int n_experts = 0;
        int exp_begin = 0; // canonical rank_slot start (0 for MTP)
        int exp_end   = 0; // canonical rank_slot end (128 for MTP)
        Hlut4Tile32x32* d_gate_tiles = nullptr; // [n_experts, 72, 160]
        Hlut4Tile32x32* d_up_tiles   = nullptr; // [n_experts, 72, 160]
        Hlut4Tile32x32* d_down_tiles = nullptr; // [n_experts, 160, 72]
        uint64_t*       d_signs_i    = nullptr; // [36] full 2304-dim WHT128 Rademacher words
        float*          d_levels8    = nullptr; // [8] positive Lloyd-Max HLUT4 magnitudes

        // Unsharded MTP shared_experts (populated for blocks 40..42 on dev4 -> 0 TP3 MoE AllReduce)
        uint8_t* d_sh_w13_w = nullptr; // [4608, 5120] FP8
        uint8_t* d_sh_w13_s = nullptr; // [144, 160]   UE8M0
        uint8_t* d_sh_w2_w  = nullptr; // [5120, 2304] FP8
        uint8_t* d_sh_w2_s  = nullptr; // [160, 72]    UE8M0

        // Native Zero-HLUT4 E8-RANS4 unsharded weights (active when e8_rans4_mode_ == true)
        E8Rans4LayerGpu e8_gpu;
    };

    Hlut4OffloadEngine() = default;
    ~Hlut4OffloadEngine() { shutdown(); }

    Hlut4OffloadEngine(const Hlut4OffloadEngine&) = delete;
    Hlut4OffloadEngine& operator=(const Hlut4OffloadEngine&) = delete;

    bool active() const noexcept { return active_; }
    bool e8_rans4_mode() const noexcept { return e8_rans4_mode_; }
    bool has_mtp() const noexcept { return has_mtp_; }
    bool has_backbone() const noexcept { return total_backbone_experts_ > 0; }
    int  dev_id() const noexcept { return dev_id_; }
    int  bb_exp_begin() const noexcept { return bb_exp_begin_; }
    int  bb_exp_end() const noexcept { return bb_exp_end_; }
    int  total_mtp_experts() const noexcept { return total_mtp_experts_; }
    int  total_backbone_experts() const noexcept { return total_backbone_experts_; }
    int  block_expert_count(int bid) const noexcept {
        return (bid >= 0 && bid < kTotalBlocks) ? blocks_[size_t(bid)].n_experts : 0;
    }

    Hlut4OffloadSlot* mtp_fast_slot(uint32_t seq) noexcept {
        return &h_mtp_ring_[(seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
    }
    Hlut4OffloadSlot* bb_fast_slot(uint32_t seq) noexcept {
        return &h_bb_ring_[(seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
    }
    const Hlut4OffloadSlot* bb_ring_base() const noexcept { return h_bb_ring_; }

    uint32_t next_mtp_fast_seq() noexcept { return ++mtp_seq_issued_; }
    uint32_t next_bb_fast_seq() noexcept { return ++bb_seq_issued_; }

    uint64_t dispatches() const noexcept { return stat_dispatches_.load(std::memory_order_relaxed); }
    double   busy_ms() const noexcept { return double(stat_busy_ns_.load(std::memory_order_relaxed)) * 1e-6; }

    void init(const std::string& experts_hlut4_dir,
              const std::string& spine_root,
              int dev_id,
              int bb_exp_begin,
              int bb_exp_end,
              bool load_mtp,
              const std::string& router_perm_path = "",
              bool enable_rocblas_prefill = true,
              int rocblas_expert_thresh = RocblasPrefillEngine::kDefaultExpertThreshM,
              int pin_core = 24,
              uint64_t hard_cap_mib = 15360ULL)
    {
        shutdown();
        dev_id_ = dev_id;
        pin_core_ = pin_core;
        bb_exp_begin_ = bb_exp_begin;
        bb_exp_end_ = std::max(bb_exp_begin, bb_exp_end);
        enable_rocblas_prefill_ = enable_rocblas_prefill;
        rocblas_expert_thresh_ = std::max(4, rocblas_expert_thresh);
        hard_cap_bytes_ = hard_cap_mib * 1024ULL * 1024ULL;
        tag_ = (dev_id == 4) ? "DSV41_DEV4" : "DSV41_DEV3";

        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_id_ < 0 || dev_id_ >= dev_count) {
            throw std::runtime_error("[" + tag_ + "] Requires HIP device " + std::to_string(dev_id_) +
                                     " (set HIP_VISIBLE_DEVICES=1,2,3,0,4); visible count=" + std::to_string(dev_count));
        }

        // Load optional router permutation [40, 384] mapping canonical rank_slot -> raw_eid (supports 38,912 B .safetensors!)
        std::array<std::array<uint16_t, 384>, kNumBackboneLayers> rank_to_raw{};
        for (int l = 0; l < kNumBackboneLayers; ++l) {
            for (int r = 0; r < 384; ++r) rank_to_raw[size_t(l)][size_t(r)] = uint16_t(r);
        }
        if (!router_perm_path.empty()) {
            std::string rerr;
            if (!load_router_perm_table(router_perm_path, rank_to_raw, &rerr)) {
                throw std::runtime_error("[" + tag_ + "] " + rerr);
            }
            std::printf("[%s] Loaded & bijection-verified router permutation %s (40 x 384)\n",
                        tag_.c_str(), router_perm_path.c_str());
        }

        const int bb_per_layer = bb_exp_end_ - bb_exp_begin_;
        const uint64_t tile_bytes_needed =
            uint64_t(bb_per_layer) * uint64_t(kNumBackboneLayers) * kUnshardedExpertBytes +
            (load_mtp ? (uint64_t(kNumMtpBlocks) * 128ULL * kUnshardedExpertBytes) : 0ULL);
        const uint64_t mtp_shared_bytes = load_mtp
            ? uint64_t(kNumMtpBlocks) * (2ULL * 2304ULL * 5120ULL + 2ULL * 72ULL * 160ULL +
                                         5120ULL * 2304ULL + 160ULL * 72ULL)
            : 0ULL;
        const uint64_t mtp_scratch_bytes = load_mtp
            ? (uint64_t(kMaxMtpShChunkM) * kHidden * sizeof(uint16_t) +
               uint64_t(kMaxMtpShChunkM) * (kHidden + 160ULL) +
               uint64_t(kMaxMtpShChunkM) * (2ULL * kInter) * sizeof(uint16_t))
            : 0ULL;

        check_hip(hipSetDevice(dev_id_), "hipSetDevice(offload)");
        size_t free_b = 0, total_b = 0;
        check_hip(hipMemGetInfo(&free_b, &total_b), "hipMemGetInfo(offload)");
        const uint64_t base_used = (total_b >= free_b) ? uint64_t(total_b - free_b) : 0ULL;

        const int chosen_offload_max_b = 3;
        // Enable 2 x 3-expert (104.4 MiB) double-buffered pinned SDMA cold-expert streaming on dev3 & dev4
        // (dev4 stays at ~1,775 MiB free HBM2, +525 MiB above the 1,250 MiB Wayland reserve!).
        const bool want_cold_sdma = (dev_id_ == 3 || dev_id_ == 4);
        const uint64_t cold_sdma_bytes = want_cold_sdma ? (2ULL * uint64_t(kColdSdmaBatchE) * kUnshardedExpertBytes) : 0ULL;
        const uint64_t base_scratch_no_rb =
            uint64_t(kMaxChunkM) * kHidden * sizeof(uint16_t) +
            mtp_scratch_bytes +
            uint64_t(kMaxChunkM) * kHidden * sizeof(float) +
            uint64_t(kMaxScratchPairs) * kInter * sizeof(float) +
            uint64_t(kMaxScratchPairs) * kHidden * sizeof(float) +
            cold_sdma_bytes +
            2ULL * 1024ULL * 1024ULL;
        const uint64_t rb_bytes = enable_rocblas_prefill_ ? (196ULL << 20) : 0ULL;
        const uint64_t scratch_bytes = base_scratch_no_rb + rb_bytes;
        validate_hbm_budget(base_used, free_b, total_b, tile_bytes_needed, mtp_shared_bytes, scratch_bytes, hard_cap_mib);

        int lo_pri = 0, hi_pri = 0;
        check_hip(hipDeviceGetStreamPriorityRange(&lo_pri, &hi_pri), "hipDeviceGetStreamPriorityRange(offload)");
        check_hip(hipStreamCreateWithPriority(&stream_, hipStreamNonBlocking, hi_pri), "hipStreamCreate(offload)");
        if (want_cold_sdma) {
            check_hip(hipStreamCreateWithFlags(&cold_h2d_stream_, hipStreamNonBlocking), "hipStreamCreate(cold_h2d)");
            for (int s = 0; s < 2; ++s) {
                check_hip(hipEventCreateWithFlags(&ev_cold_h2d_[s], hipEventDisableTiming), "ev_cold_h2d");
                check_hip(hipEventCreateWithFlags(&ev_cold_comp_[s], hipEventDisableTiming), "ev_cold_comp");
                d_cold_w1_[s] = alloc_dev<Hlut4Tile32x32>(size_t(kColdSdmaBatchE) * kUnshardedProjTiles);
                d_cold_w3_[s] = alloc_dev<Hlut4Tile32x32>(size_t(kColdSdmaBatchE) * kUnshardedProjTiles);
                d_cold_w2_[s] = alloc_dev<Hlut4Tile32x32>(size_t(kColdSdmaBatchE) * kUnshardedProjTiles);
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_stage_[s]),
                                        size_t(kColdSdmaBatchE) * kUnshardedExpertBytes, hipHostMallocDefault),
                          "hipHostMalloc(dev3 h_cold_stage)");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_act_[s]), 16u * sizeof(int32_t), hipHostMallocDefault), "hipHostMalloc(h_cold_act)");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_off_[s]), 17u * sizeof(int32_t), hipHostMallocDefault), "hipHostMalloc(h_cold_off)");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_pairs_[s]), size_t(kMaxColdPairs) * sizeof(Mi50RoutedPair), hipHostMallocDefault), "hipHostMalloc(h_cold_pairs)");
                d_cold_act_[s]   = alloc_dev<int32_t>(16u);
                d_cold_off_[s]   = alloc_dev<int32_t>(17u);
                d_cold_pairs_[s] = alloc_dev<Mi50RoutedPair>(size_t(kMaxColdPairs));
            }
            cold_sdma_ready_ = true;
        }

        // Allocate coherent mapped pinned host DDR4 rings & prefill staging buffers
        if (load_mtp) {
            void* h_mtp_raw = nullptr;
            check_hip(hipHostMalloc(&h_mtp_raw, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot),
                                    hipHostMallocMapped | hipHostMallocCoherent),
                      "hipHostMalloc(h_mtp_ring_)");
            std::memset(h_mtp_raw, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
            h_mtp_ring_ = static_cast<Hlut4OffloadSlot*>(h_mtp_raw);
        }
        void* h_bb_raw = nullptr;
        check_hip(hipHostMalloc(&h_bb_raw, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot),
                                hipHostMallocMapped | hipHostMallocCoherent),
                  "hipHostMalloc(h_bb_ring_)");
        std::memset(h_bb_raw, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
        h_bb_ring_ = static_cast<Hlut4OffloadSlot*>(h_bb_raw);

        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_rot_f16_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(uint16_t), hipHostMallocDefault),
                  "hipHostMalloc(h_prefill_x_rot_f16_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_i8_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(int8_t), hipHostMallocDefault),
                  "hipHostMalloc(h_prefill_x_i8_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_scales_f16_),
                                size_t(kMaxHostPrefillM) * size_t(kHidden / 128) * sizeof(uint16_t), hipHostMallocDefault),
                  "hipHostMalloc(h_prefill_x_scales_f16_)");
        if (load_mtp) {
            check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_norm_bf16_),
                                    size_t(kMaxMtpShChunkM) * kHidden * sizeof(uint16_t), hipHostMallocDefault),
                      "hipHostMalloc(h_prefill_x_norm_bf16_)");
        }
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_pairs_),
                                size_t(kMaxHostPrefillM) * kHlut4OffloadMaxTopk * sizeof(Mi50RoutedPair), hipHostMallocDefault),
                  "hipHostMalloc(h_prefill_pairs_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_rb_pairs_pinned_),
                                size_t(kMaxChunkM) * kHlut4OffloadMaxTopk * sizeof(Mi50RoutedPair), hipHostMallocDefault),
                  "hipHostMalloc(h_rb_pairs_pinned_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_act_), 256u * sizeof(int32_t), hipHostMallocDefault),
                  "hipHostMalloc(h_csr_act_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_off_), 257u * sizeof(int32_t), hipHostMallocDefault),
                  "hipHostMalloc(h_csr_off_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_pairs_), size_t(kMaxScratchPairs) * sizeof(Mi50RoutedPair), hipHostMallocDefault),
                  "hipHostMalloc(h_csr_pairs_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_y_out_f32_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(float),
                                hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent),
                  "hipHostMalloc(h_prefill_y_out_f32_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_y_out_bf16_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(uint16_t),
                                hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent),
                  "hipHostMalloc(h_prefill_y_out_bf16_)");

        // Allocate device scratch on offload GPU
        d_x_rot_f16_     = alloc_dev<uint16_t>(size_t(kMaxChunkM) * kHidden);
        d_x_scales_f16_  = alloc_dev<uint16_t>(size_t(kMaxChunkM) * size_t(kHidden / 128));
        if (load_mtp) {
            d_x_norm_bf16_    = alloc_dev<uint16_t>(size_t(kMaxMtpShChunkM) * kHidden);
            d_fp8_act_        = alloc_dev<uint8_t>(size_t(kMaxMtpShChunkM) * kHidden);
            d_fp8_scale_      = alloc_dev<uint8_t>(size_t(kMaxMtpShChunkM) * (kHidden / 32));
            d_sh_gateup_bf16_ = alloc_dev<uint16_t>(size_t(kMaxMtpShChunkM) * 2u * kInter);
        }
        d_out_f32_       = alloc_dev<float>(size_t(kMaxChunkM) * kHidden);
        d_inter_z_f32_   = alloc_dev<float>(size_t(kMaxScratchPairs) * kInter);
        d_pair_out_f32_  = alloc_dev<float>(size_t(kMaxScratchPairs) * kHidden);
        d_row_pair_idx_  = alloc_dev<int32_t>(size_t(kMaxChunkM) * 8u);
        d_row_pair_cnt_  = alloc_dev<int32_t>(size_t(kMaxChunkM));
        d_pairs_         = alloc_dev<Mi50RoutedPair>(size_t(kMaxChunkM) * kHlut4OffloadMaxTopk);
        d_active_exp_    = alloc_dev<int32_t>(256u);
        d_csr_offsets_   = alloc_dev<int32_t>(257u);
        d_num_act_       = alloc_dev<int32_t>(4u);
        d_publish_sync_  = alloc_dev<uint32_t>(2u * kHlut4OffloadRingSlots * 16u);
        check_hip(hipMemset(d_publish_sync_, 0, 2u * kHlut4OffloadRingSlots * 16u * sizeof(uint32_t)), "zero d_publish_sync_");

        // Reusable pinned host staging buffer for fast streaming H2D expert uploads
        std::vector<uint8_t> h_stage(kUnshardedProjBytes);

        // Upload backbone layers 0..39 assigned range [bb_exp_begin_, bb_exp_end_)
        int bb_loaded_total = 0;
        if (bb_per_layer > 0) {
            for (int l = 0; l < kNumBackboneLayers; ++l) {
                SafetensorsMmap st(resolve_hlut4_layer_path(experts_hlut4_dir, l, false));
                const auto hl = inspect_hlut4_layer(st, l, false);

                auto& b = blocks_[size_t(l)];
                b.n_experts = bb_per_layer;
                b.exp_begin = bb_exp_begin_;
                b.exp_end   = bb_exp_end_;

                b.d_signs_i = alloc_dev<uint64_t>(36u);
                check_hip(hipMemcpy(b.d_signs_i, hl.signs_i_ptr, 36u * sizeof(uint64_t), hipMemcpyHostToDevice), "cp signs_i");
                b.d_levels8 = alloc_dev<float>(8u);
                check_hip(hipMemcpy(b.d_levels8, hl.levels_ptr, 8u * sizeof(float), hipMemcpyHostToDevice), "cp levels8");

                const size_t n_tiles = size_t(bb_per_layer) * kUnshardedProjTiles;
                b.d_gate_tiles = alloc_dev<Hlut4Tile32x32>(n_tiles);
                b.d_up_tiles   = alloc_dev<Hlut4Tile32x32>(n_tiles);
                b.d_down_tiles = alloc_dev<Hlut4Tile32x32>(n_tiles);

                const auto* w1_base = hl.w1_ptr;
                const auto* w3_base = hl.w3_ptr;
                const auto* w2_base = hl.w2_ptr;

                for (int li = 0; li < bb_per_layer; ++li) {
                    const int rank_slot = bb_exp_begin_ + li;
                    const int raw_eid   = int(rank_to_raw[size_t(l)][size_t(rank_slot)]);
                    const size_t src_off = size_t(raw_eid) * kUnshardedProjBytes;
                    const size_t dst_tile_off = size_t(li) * kUnshardedProjTiles;
                    check_hip(hipMemcpy(b.d_gate_tiles + dst_tile_off, w1_base + src_off, kUnshardedProjBytes, hipMemcpyHostToDevice), "cp bb w1");
                    check_hip(hipMemcpy(b.d_up_tiles   + dst_tile_off, w3_base + src_off, kUnshardedProjBytes, hipMemcpyHostToDevice), "cp bb w3");
                    check_hip(hipMemcpy(b.d_down_tiles + dst_tile_off, w2_base + src_off, kUnshardedProjBytes, hipMemcpyHostToDevice), "cp bb w2");
                }
                bb_loaded_total += bb_per_layer;
            }
        }

        // Upload all 384/384 DSpark MTP experts (blocks 40..42) + stitched unsharded FP8 shared_experts on dev4
        int mtp_loaded_total = 0;
        if (load_mtp) {
            for (int m = 0; m < kNumMtpBlocks; ++m) {
                const int bid = kNumBackboneLayers + m;
                SafetensorsMmap st(resolve_hlut4_layer_path(experts_hlut4_dir, m, true));
                const auto hl = inspect_hlut4_layer(st, m, true);

                auto& b = blocks_[size_t(bid)];
                b.n_experts = 128;
                b.exp_begin = 0;
                b.exp_end   = 128;

                b.d_signs_i = alloc_dev<uint64_t>(36u);
                check_hip(hipMemcpy(b.d_signs_i, hl.signs_i_ptr, 36u * sizeof(uint64_t), hipMemcpyHostToDevice), "cp mtp signs_i");
                b.d_levels8 = alloc_dev<float>(8u);
                check_hip(hipMemcpy(b.d_levels8, hl.levels_ptr, 8u * sizeof(float), hipMemcpyHostToDevice), "cp mtp levels8");

                const size_t n_tiles = 128u * kUnshardedProjTiles;
                const size_t proj_b  = n_tiles * sizeof(Hlut4Tile32x32);
                b.d_gate_tiles = alloc_dev<Hlut4Tile32x32>(n_tiles);
                b.d_up_tiles   = alloc_dev<Hlut4Tile32x32>(n_tiles);
                b.d_down_tiles = alloc_dev<Hlut4Tile32x32>(n_tiles);
                check_hip(hipMemcpy(b.d_gate_tiles, hl.w1_ptr, proj_b, hipMemcpyHostToDevice), "cp mtp w1");
                check_hip(hipMemcpy(b.d_up_tiles,   hl.w3_ptr, proj_b, hipMemcpyHostToDevice), "cp mtp w3");
                check_hip(hipMemcpy(b.d_down_tiles, hl.w2_ptr, proj_b, hipMemcpyHostToDevice), "cp mtp w2");

                // Stitch TP3-sliced FP8 shared_experts into unsharded [4608, 5120] w13 and [5120, 2304] w2
                char stag[64];
                std::snprintf(stag, sizeof(stag), "/mtp_%d.safetensors", m);
                std::array<std::unique_ptr<SafetensorsMmap>, 3> tp_st;
                for (int r = 0; r < 3; ++r) {
                    tp_st[size_t(r)] = std::make_unique<SafetensorsMmap>(
                        spine_root + "/tp" + std::to_string(r) + stag);
                }
                constexpr size_t kW1RankBytes = size_t(kTp3Inter) * kHidden;
                constexpr size_t kS1RankBytes = size_t(kTp3Inter / 32) * (kHidden / 32);
                std::vector<uint8_t> w13_w(6u * kW1RankBytes);
                std::vector<uint8_t> w13_s(6u * kS1RankBytes);
                for (int r = 0; r < 3; ++r) {
                    std::memcpy(w13_w.data() + size_t(r) * kW1RankBytes,
                                tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w1.weight"), kW1RankBytes);
                    std::memcpy(w13_w.data() + size_t(3 + r) * kW1RankBytes,
                                tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w3.weight"), kW1RankBytes);
                    std::memcpy(w13_s.data() + size_t(r) * kS1RankBytes,
                                tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w1.scale"), kS1RankBytes);
                    std::memcpy(w13_s.data() + size_t(3 + r) * kS1RankBytes,
                                tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w3.scale"), kS1RankBytes);
                }
                std::vector<uint8_t> w2_w(size_t(kHidden) * kInter);
                std::vector<uint8_t> w2_s(size_t(kHidden / 32) * (kInter / 32));
                for (int row = 0; row < kHidden; ++row) {
                    for (int r = 0; r < 3; ++r) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(
                            tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w2.weight")) + size_t(row) * kTp3Inter;
                        std::memcpy(w2_w.data() + size_t(row) * kInter + size_t(r) * kTp3Inter, src, kTp3Inter);
                    }
                }
                for (int rb = 0; rb < kHidden / 32; ++rb) {
                    for (int r = 0; r < 3; ++r) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(
                            tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w2.scale")) + size_t(rb) * (kTp3Inter / 32);
                        std::memcpy(w2_s.data() + size_t(rb) * (kInter / 32) + size_t(r) * (kTp3Inter / 32),
                                    src, kTp3Inter / 32);
                    }
                }
                b.d_sh_w13_w = alloc_dev<uint8_t>(w13_w.size());
                b.d_sh_w13_s = alloc_dev<uint8_t>(w13_s.size());
                b.d_sh_w2_w  = alloc_dev<uint8_t>(w2_w.size());
                b.d_sh_w2_s  = alloc_dev<uint8_t>(w2_s.size());
                check_hip(hipMemcpy(b.d_sh_w13_w, w13_w.data(), w13_w.size(), hipMemcpyHostToDevice), "cp mtp w13_w");
                check_hip(hipMemcpy(b.d_sh_w13_s, w13_s.data(), w13_s.size(), hipMemcpyHostToDevice), "cp mtp w13_s");
                check_hip(hipMemcpy(b.d_sh_w2_w,  w2_w.data(),  w2_w.size(),  hipMemcpyHostToDevice), "cp mtp w2_w");
                check_hip(hipMemcpy(b.d_sh_w2_s,  w2_s.data(),  w2_s.size(),  hipMemcpyHostToDevice), "cp mtp w2_s");
                mtp_loaded_total += 128;
            }
        }

        {
            std::lock_guard<std::mutex> rb_lk(rb_prewarm_mutex());
            check_hip(hipSetDevice(dev_id_), "hipSetDevice(rb_init)");
            if (enable_rocblas_prefill_) {
                rb_prefill_.init(dev_id_, stream_, /*is_dev3=*/true, /*max_bucket_m=*/1024, chosen_offload_max_b);
            }
        }

        size_t free_after = 0, total_after = 0;
        check_hip(hipMemGetInfo(&free_after, &total_after), "hipMemGetInfo(offload after)");
        const uint64_t actual_used = (total_after >= free_after) ? uint64_t(total_after - free_after) : 0ULL;
        if (actual_used > hard_cap_bytes_) {
            shutdown();
            throw std::runtime_error("[" + tag_ + "] ABORT: actual HBM2 used exceeded hard cap (" +
                                     std::to_string(actual_used >> 20) + " MiB > " + std::to_string(hard_cap_mib) + " MiB)");
        }

        has_mtp_ = load_mtp && (mtp_loaded_total == 384);
        total_mtp_experts_ = mtp_loaded_total;
        total_backbone_experts_ = bb_loaded_total;

        // Pre-warm HIP fatbin code objects on offload GPU at boot
        {
            std::lock_guard<std::mutex> rb_lk(rb_prewarm_mutex());
            check_hip(hipSetDevice(dev_id_), "hipSetDevice(prewarm)");
            int warm_bid = -1;
            for (int bid = 0; bid < kTotalBlocks; ++bid) {
                if (blocks_[size_t(bid)].n_experts > 0) { warm_bid = bid; break; }
            }
            if (warm_bid >= 0) {
                const auto& wb = blocks_[size_t(warm_bid)];
                Hlut4OffloadSlot* warm_slot = h_mtp_ring_ ? &h_mtp_ring_[0] : &h_bb_ring_[0];
                warm_slot->topk_ids[0] = -1;
                warm_slot->topk_weights[0] = 0.0f;
                launch_offload_ingest_and_pack_csr(
                    warm_slot, d_x_rot_f16_, d_x_norm_bf16_,
                    d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                    1, 1, wb.exp_begin, wb.exp_end, (wb.d_sh_w13_w != nullptr), stream_);
                if (wb.d_sh_w13_w != nullptr && d_x_norm_bf16_ != nullptr) {
                    run_mtp_shared_fp8(wb, 1);
                } else if (d_x_norm_bf16_ != nullptr) {
                    launch_act_quant_ue8m0_32(d_x_norm_bf16_, d_fp8_act_, d_fp8_scale_, nullptr, 1, kHidden, false, stream_);
                }
                launch_hlut4_fdot2_grouped_f16(
                    d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                    1, wb.n_experts, kInter,
                    wb.d_gate_tiles, wb.d_up_tiles, wb.d_down_tiles,
                    wb.d_levels8, wb.d_signs_i,
                    reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_, stream_,
                    d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, 1);
                if (rb_prefill_.active()) {
                    Mi50RoutedPair dummy_pr{0, 0, 0.0f, 0};
                    check_hip(hipMemcpyAsync(d_pairs_, &dummy_pr, sizeof(dummy_pr), hipMemcpyHostToDevice, stream_), "cp dummy");
                    rb_prefill_.run_hlut4_expert_bucket(
                        d_x_rot_f16_, d_pairs_, 0, 0, 1, kInter,
                        wb.d_gate_tiles, wb.d_up_tiles, wb.d_down_tiles,
                        wb.d_levels8, wb.d_signs_i, d_out_f32_, stream_);
                }
                launch_offload_publish_f32(d_out_f32_, warm_slot, d_publish_sync_, 1, 1u, stream_);
                check_hip(hipStreamSynchronize(stream_), "prewarm offload kernels");
                if (h_mtp_ring_) std::memset(h_mtp_ring_, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
                std::memset(h_bb_ring_,  0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
                check_hip(hipMemset(d_publish_sync_, 0, 2u * kHlut4OffloadRingSlots * 16u * sizeof(uint32_t)), "re-zero d_publish_sync_");
                check_hip(hipStreamSynchronize(nullptr), "sync stream0 after offload re-zero");
            }
        }

        active_ = true;
        stop_worker_.store(false, std::memory_order_relaxed);
        mtp_seq_issued_ = 0u;
        bb_seq_issued_  = 0u;
        prefill_req_seq_.store(0u, std::memory_order_relaxed);
        prefill_done_seq_.store(0u, std::memory_order_relaxed);

        worker_ = std::thread([this]() { worker_loop(); });

        std::printf("[%s] Offload GPU dev=%d (core=%d, rb_B=%d, bb=[%d..%d)) READY: mtp_experts=%d backbone_experts=%d HBM=%.2f / %.2f GiB used (free=%.1f MiB, cap=%llu MiB)\n",
                    tag_.c_str(), dev_id_, pin_core_, chosen_offload_max_b, bb_exp_begin_, bb_exp_end_,
                    total_mtp_experts_, total_backbone_experts_,
                    double(actual_used) / double(1ULL << 30),
                    double(total_after) / double(1ULL << 30),
                    double(free_after) / 1048576.0,
                    static_cast<unsigned long long>(hard_cap_mib));
        std::fflush(stdout);
        check_hip(hipSetDevice(0), "restore hipSetDevice(0)");
    }

    // Wave 12 / Stage H2: 100% Native Zero-HLUT4 E8-RANS4 Unsharded Offload GPU Init (dev3 / dev4 + 384/384 MTP)
    void init_e8_rans4(const std::string& experts_e8_rans4_dir,
                       const std::string& spine_root,
                       int dev_id,
                       int bb_exp_begin,
                       int bb_exp_end,
                       bool load_mtp,
                       const std::string& router_perm_path = "",
                       int pin_core = 24,
                       uint64_t hard_cap_mib = 15360ULL)
    {
        shutdown();
        e8_rans4_mode_ = true;
        dev_id_ = dev_id;
        pin_core_ = pin_core;
        bb_exp_begin_ = bb_exp_begin;
        bb_exp_end_ = std::max(bb_exp_begin, bb_exp_end);
        enable_rocblas_prefill_ = true;
        rocblas_expert_thresh_ = 8;
        hard_cap_bytes_ = hard_cap_mib * 1024ULL * 1024ULL;
        tag_ = (dev_id == 4) ? "DSV41_DEV4_E8" : "DSV41_DEV3_E8";

        int dev_count = 0;
        if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_id_ < 0 || dev_id_ >= dev_count) {
            throw std::runtime_error("[" + tag_ + "] Requires HIP device " + std::to_string(dev_id_));
        }

        std::array<std::array<uint16_t, 384>, kNumBackboneLayers> rank_to_raw{};
        for (int l = 0; l < kNumBackboneLayers; ++l) {
            for (int r = 0; r < 384; ++r) rank_to_raw[size_t(l)][size_t(r)] = uint16_t(r);
        }
        if (!router_perm_path.empty()) {
            std::string rerr;
            if (!load_router_perm_table(router_perm_path, rank_to_raw, &rerr)) {
                throw std::runtime_error("[" + tag_ + "] " + rerr);
            }
        }

        check_hip(hipSetDevice(dev_id_), "hipSetDevice(offload_e8)");
        int lo_pri = 0, hi_pri = 0;
        check_hip(hipDeviceGetStreamPriorityRange(&lo_pri, &hi_pri), "hipDeviceGetStreamPriorityRange(offload_e8)");
        check_hip(hipStreamCreateWithPriority(&stream_, hipStreamNonBlocking, hi_pri), "hipStreamCreate(offload_e8)");

        if (load_mtp) {
            void* h_mtp_raw = nullptr;
            check_hip(hipHostMalloc(&h_mtp_raw, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot),
                                    hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc(h_mtp_ring_e8)");
            std::memset(h_mtp_raw, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
            h_mtp_ring_ = static_cast<Hlut4OffloadSlot*>(h_mtp_raw);
        }
        void* h_bb_raw = nullptr;
        check_hip(hipHostMalloc(&h_bb_raw, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot),
                                hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc(h_bb_ring_e8)");
        std::memset(h_bb_raw, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
        h_bb_ring_ = static_cast<Hlut4OffloadSlot*>(h_bb_raw);

        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_rot_f16_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(uint16_t), hipHostMallocDefault), "h_prefill_x_bf16");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_i8_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(int8_t), hipHostMallocDefault), "h_prefill_x_i8");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_scales_f16_),
                                size_t(kMaxHostPrefillM) * size_t(kHidden / 128) * sizeof(uint16_t), hipHostMallocDefault), "h_prefill_x_sc");
        if (load_mtp) {
            check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_x_norm_bf16_),
                                    size_t(kMaxMtpShChunkM) * kHidden * sizeof(uint16_t), hipHostMallocDefault), "h_prefill_x_norm");
        }
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_pairs_),
                                size_t(kMaxHostPrefillM) * kHlut4OffloadMaxTopk * sizeof(Mi50RoutedPair), hipHostMallocDefault), "h_prefill_pairs");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_rb_pairs_pinned_),
                                size_t(kMaxChunkM) * kHlut4OffloadMaxTopk * sizeof(Mi50RoutedPair), hipHostMallocDefault), "h_rb_pairs");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_act_), 256u * sizeof(int32_t), hipHostMallocDefault), "h_csr_act");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_off_), 257u * sizeof(int32_t), hipHostMallocDefault), "h_csr_off");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_csr_pairs_), size_t(kMaxScratchPairs) * sizeof(Mi50RoutedPair), hipHostMallocDefault), "h_csr_pairs");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_y_out_f32_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(float), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent), "h_prefill_y_f32");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_prefill_y_out_bf16_),
                                size_t(kMaxHostPrefillM) * kHidden * sizeof(uint16_t), hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent), "h_prefill_y_bf16");

        d_x_rot_f16_     = alloc_dev<uint16_t>(size_t(kMaxChunkM) * kHidden);
        d_x_scales_f16_  = alloc_dev<uint16_t>(size_t(kMaxChunkM) * size_t(kHidden / 128));
        if (load_mtp) {
            d_x_norm_bf16_    = alloc_dev<uint16_t>(size_t(kMaxMtpShChunkM) * kHidden);
            d_fp8_act_        = alloc_dev<uint8_t>(size_t(kMaxMtpShChunkM) * kHidden);
            d_fp8_scale_      = alloc_dev<uint8_t>(size_t(kMaxMtpShChunkM) * (kHidden / 32));
            d_sh_gateup_bf16_ = alloc_dev<uint16_t>(size_t(kMaxMtpShChunkM) * 2u * kInter);
        }
        d_out_f32_       = alloc_dev<float>(size_t(kMaxChunkM) * kHidden);
        d_inter_z_f32_   = alloc_dev<float>(size_t(kMaxScratchPairs) * kInter);
        d_pair_out_f32_  = alloc_dev<float>(size_t(kMaxScratchPairs) * kHidden);
        d_row_pair_idx_  = alloc_dev<int32_t>(size_t(kMaxChunkM) * 8u);
        d_row_pair_cnt_  = alloc_dev<int32_t>(size_t(kMaxChunkM));
        d_pairs_         = alloc_dev<Mi50RoutedPair>(size_t(kMaxChunkM) * kHlut4OffloadMaxTopk);
        d_active_exp_    = alloc_dev<int32_t>(256u);
        d_csr_offsets_   = alloc_dev<int32_t>(257u);
        d_num_act_       = alloc_dev<int32_t>(4u);
        d_publish_sync_  = alloc_dev<uint32_t>(2u * kHlut4OffloadRingSlots * 16u);
        check_hip(hipMemset(d_publish_sync_, 0, 2u * kHlut4OffloadRingSlots * 16u * sizeof(uint32_t)), "zero d_publish_sync_");

        // Shared single per-GPU rank-24 scratch across all 40/43 layers (saves +30.0 MiB on dev3, +32.25 MiB on dev4!)
        d_e8_xa_scratch_ = alloc_dev<float>(4096u * 24u);
        d_e8_zb_scratch_ = alloc_dev<float>(4096u * 24u);

        const int bb_per_layer = bb_exp_end_ - bb_exp_begin_;
        int bb_loaded_total = 0;
        if (bb_per_layer > 0) {
            for (int l = 0; l < kNumBackboneLayers; ++l) {
                auto& b = blocks_[size_t(l)];
                b.n_experts = bb_per_layer;
                b.exp_begin = bb_exp_begin_;
                b.exp_end   = bb_exp_end_;
                std::vector<uint16_t> raw_eids(static_cast<size_t>(bb_per_layer));
                for (int li = 0; li < bb_per_layer; ++li) {
                    raw_eids[size_t(li)] = rank_to_raw[size_t(l)][size_t(bb_exp_begin_ + li)];
                }
                std::string lerr;
                const std::string p = resolve_e8_rans4_layer_path(experts_e8_rans4_dir, l, false);
                if (!load_e8_rans4_layer_to_gpu(p, raw_eids, dev_id_, -1, b.e8_gpu, lerr,
                                                d_e8_xa_scratch_, d_e8_zb_scratch_)) {
                    shutdown();
                    throw std::runtime_error("[" + tag_ + "] Failed loading E8-RANS4 " + p + ": " + lerr);
                }
                bb_loaded_total += bb_per_layer;
            }
        }

        int mtp_loaded_total = 0;
        if (load_mtp) {
            std::vector<uint16_t> mtp_eids(128u);
            for (int e = 0; e < 128; ++e) mtp_eids[size_t(e)] = uint16_t(e);
            for (int m = 0; m < kNumMtpBlocks; ++m) {
                const int bid = kNumBackboneLayers + m;
                auto& b = blocks_[size_t(bid)];
                b.n_experts = 128;
                b.exp_begin = 0;
                b.exp_end   = 128;
                std::string lerr;
                const std::string p = resolve_e8_rans4_layer_path(experts_e8_rans4_dir, m, true);
                if (!load_e8_rans4_layer_to_gpu(p, mtp_eids, dev_id_, -1, b.e8_gpu, lerr,
                                                d_e8_xa_scratch_, d_e8_zb_scratch_)) {
                    shutdown();
                    throw std::runtime_error("[" + tag_ + "] Failed loading E8-RANS4 MTP " + p + ": " + lerr);
                }
                // Stitch lossless FP8 MTP shared_experts (unchanged)
                char stag[64];
                std::snprintf(stag, sizeof(stag), "/mtp_%d.safetensors", m);
                std::array<std::unique_ptr<SafetensorsMmap>, 3> tp_st;
                for (int r = 0; r < 3; ++r) {
                    tp_st[size_t(r)] = std::make_unique<SafetensorsMmap>(spine_root + "/tp" + std::to_string(r) + stag);
                }
                constexpr size_t kW1RankBytes = size_t(kTp3Inter) * kHidden;
                constexpr size_t kS1RankBytes = size_t(kTp3Inter / 32) * (kHidden / 32);
                std::vector<uint8_t> w13_w(6u * kW1RankBytes);
                std::vector<uint8_t> w13_s(6u * kS1RankBytes);
                for (int r = 0; r < 3; ++r) {
                    std::memcpy(w13_w.data() + size_t(r) * kW1RankBytes, tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w1.weight"), kW1RankBytes);
                    std::memcpy(w13_w.data() + size_t(3 + r) * kW1RankBytes, tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w3.weight"), kW1RankBytes);
                    std::memcpy(w13_s.data() + size_t(r) * kS1RankBytes, tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w1.scale"), kS1RankBytes);
                    std::memcpy(w13_s.data() + size_t(3 + r) * kS1RankBytes, tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w3.scale"), kS1RankBytes);
                }
                std::vector<uint8_t> w2_w(size_t(kHidden) * kInter);
                std::vector<uint8_t> w2_s(size_t(kHidden / 32) * (kInter / 32));
                for (int row = 0; row < kHidden; ++row) {
                    for (int r = 0; r < 3; ++r) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w2.weight")) + size_t(row) * kTp3Inter;
                        std::memcpy(w2_w.data() + size_t(row) * kInter + size_t(r) * kTp3Inter, src, kTp3Inter);
                    }
                }
                for (int rb = 0; rb < kHidden / 32; ++rb) {
                    for (int r = 0; r < 3; ++r) {
                        const uint8_t* src = reinterpret_cast<const uint8_t*>(tp_st[size_t(r)]->tensor_bytes("ffn.shared_experts.w2.scale")) + size_t(rb) * (kTp3Inter / 32);
                        std::memcpy(w2_s.data() + size_t(rb) * (kInter / 32) + size_t(r) * (kTp3Inter / 32), src, kTp3Inter / 32);
                    }
                }
                b.d_sh_w13_w = alloc_dev<uint8_t>(w13_w.size());
                b.d_sh_w13_s = alloc_dev<uint8_t>(w13_s.size());
                b.d_sh_w2_w  = alloc_dev<uint8_t>(w2_w.size());
                b.d_sh_w2_s  = alloc_dev<uint8_t>(w2_s.size());
                check_hip(hipMemcpy(b.d_sh_w13_w, w13_w.data(), w13_w.size(), hipMemcpyHostToDevice), "cp mtp w13_w");
                check_hip(hipMemcpy(b.d_sh_w13_s, w13_s.data(), w13_s.size(), hipMemcpyHostToDevice), "cp mtp w13_s");
                check_hip(hipMemcpy(b.d_sh_w2_w,  w2_w.data(),  w2_w.size(),  hipMemcpyHostToDevice), "cp mtp w2_w");
                check_hip(hipMemcpy(b.d_sh_w2_s,  w2_s.data(),  w2_s.size(),  hipMemcpyHostToDevice), "cp mtp w2_s");
                mtp_loaded_total += 128;
            }
        }

        const uint64_t min_free_reserve = (dev_id_ == 4) ? (1250ULL << 20) : (256ULL << 20);
        size_t free_before_rb = 0, total_before_rb = 0;
        check_hip(hipMemGetInfo(&free_before_rb, &total_before_rb), "hipMemGetInfo(offload_e8 before rb)");
        const uint64_t used_before_rb = (total_before_rb >= free_before_rb) ? uint64_t(total_before_rb - free_before_rb) : 0ULL;
        const uint64_t cap_headroom = (hard_cap_bytes_ > used_before_rb) ? (hard_cap_bytes_ - used_before_rb) : 0ULL;
        const uint64_t free_headroom = (free_before_rb > min_free_reserve) ? (free_before_rb - min_free_reserve) : 0ULL;
        uint64_t rb_headroom = std::min(cap_headroom, free_headroom);

        // Split-SRAM Stage I: 2-slot ping-pong single-expert 1-DMA staging (2 x 20.0 MiB = 40.0 MiB on BOTH dev3 & dev4!)
        // Saves +88 MiB on dev3 and preserves dev4 >= 1,250 MiB Wayland reserve with 100% H2D/compute overlap!
        cold_sdma_batch_e_ = 0;
        if (dev_id_ == 3 || dev_id_ == 4) {
            if (rb_headroom >= (2u * kE8SdmaOneExpertBytes + (190ULL << 20))) {
                cold_sdma_batch_e_ = 1;
            }
        }
        if (cold_sdma_batch_e_ > 0) {
            const size_t slot_bytes = size_t(cold_sdma_batch_e_) * kE8SdmaOneExpertBytes;
            check_hip(hipStreamCreateWithFlags(&cold_h2d_stream_, hipStreamNonBlocking), "hipStreamCreate(e8_cold_h2d)");
            const size_t max_e8_cold_pairs = 65536u; // supports up to M_tot = 8192 x top_k = 8 (K=4 wave coalescing!)
            for (int s = 0; s < 2; ++s) {
                check_hip(hipEventCreateWithFlags(&ev_cold_h2d_[s], hipEventDisableTiming), "ev_e8_cold_h2d");
                check_hip(hipEventCreateWithFlags(&ev_cold_comp_[s], hipEventDisableTiming), "ev_e8_cold_comp");
                d_cold_e8_buf_[s] = alloc_dev<uint8_t>(slot_bytes);
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_stage_[s]),
                                        slot_bytes, hipHostMallocDefault),
                          "hipHostMalloc(e8 h_cold_stage)");
                check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_cold_pairs_[s]),
                                        max_e8_cold_pairs * sizeof(Mi50RoutedPair), hipHostMallocDefault),
                          "hipHostMalloc(e8 h_cold_pairs)");
                d_cold_pairs_[s] = alloc_dev<Mi50RoutedPair>(max_e8_cold_pairs);
            }
            cold_sdma_ready_ = true;
            check_hip(hipMemGetInfo(&free_before_rb, &total_before_rb), "hipMemGetInfo(offload_e8 after sdma)");
            const uint64_t used_now = (total_before_rb >= free_before_rb) ? uint64_t(total_before_rb - free_before_rb) : 0ULL;
            const uint64_t cap_now  = (hard_cap_bytes_ > used_now) ? (hard_cap_bytes_ - used_now) : 0ULL;
            const uint64_t free_now = (free_before_rb > min_free_reserve) ? (free_before_rb - min_free_reserve) : 0ULL;
            rb_headroom = std::min(cap_now, free_now);
        }

        int chosen_offload_max_b = 0;
        if (enable_rocblas_prefill_) {
            if (rb_headroom >= (420ULL << 20))      chosen_offload_max_b = 3;
            else if (rb_headroom >= (310ULL << 20)) chosen_offload_max_b = 2;
            else if (rb_headroom >= (190ULL << 20)) chosen_offload_max_b = 1;
            else                                    enable_rocblas_prefill_ = false;
        }
        {
            std::lock_guard<std::mutex> rb_lk(rb_prewarm_mutex());
            check_hip(hipSetDevice(dev_id_), "hipSetDevice(rb_init_e8)");
            if (enable_rocblas_prefill_) {
                rb_prefill_.init(dev_id_, stream_, /*is_dev3=*/true, /*max_bucket_m=*/2048, chosen_offload_max_b);
            }
        }

        size_t free_after = 0, total_after = 0;
        check_hip(hipMemGetInfo(&free_after, &total_after), "hipMemGetInfo(offload_e8 after)");
        const uint64_t actual_used = (total_after >= free_after) ? uint64_t(total_after - free_after) : 0ULL;
        if (actual_used > hard_cap_bytes_ || free_after < min_free_reserve) {
            shutdown();
            throw std::runtime_error("[" + tag_ + "] ABORT: E8-RANS4 HBM2 cap/reserve violated (used=" +
                                     std::to_string(actual_used >> 20) + " MiB, free=" + std::to_string(free_after >> 20) + " MiB)");
        }

        has_mtp_ = load_mtp && (mtp_loaded_total == 384);
        total_mtp_experts_ = mtp_loaded_total;
        total_backbone_experts_ = bb_loaded_total;

        // Prewarm E8-RANS4 kernels (+ rocBLAS E8 unpack/HHHS path) on offload GPU under mutex
        {
            std::lock_guard<std::mutex> rb_lk(rb_prewarm_mutex());
            check_hip(hipSetDevice(dev_id_), "hipSetDevice(prewarm_e8)");
            int warm_bid = -1;
            for (int bid = 0; bid < kTotalBlocks; ++bid) {
                if (blocks_[size_t(bid)].n_experts > 0) { warm_bid = bid; break; }
            }
            if (warm_bid >= 0) {
                const auto& wb = blocks_[size_t(warm_bid)];
                Hlut4OffloadSlot* warm_slot = h_mtp_ring_ ? &h_mtp_ring_[0] : &h_bb_ring_[0];
                warm_slot->topk_ids[0] = -1;
                warm_slot->topk_weights[0] = 0.0f;
                launch_offload_ingest_and_pack_csr(
                    warm_slot, d_x_rot_f16_, d_x_norm_bf16_,
                    d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                    1, 1, wb.exp_begin, wb.exp_end, (wb.d_sh_w13_w != nullptr), stream_);
                launch_e8_rans4_moe_grouped(
                    wb.e8_gpu, d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                    1, 1, reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_,
                    d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, stream_);
                if (rb_prefill_.active()) {
                    launch_w93_bf16_to_f16(d_x_rot_f16_, d_x_rot_f16_, size_t(kHidden), stream_);
                    Mi50RoutedPair dummy_pr{0, 0, 0.0f, 0};
                    check_hip(hipMemcpyAsync(d_pairs_, &dummy_pr, sizeof(dummy_pr), hipMemcpyHostToDevice, stream_), "cp dummy e8");
                    rb_prefill_.run_e8_rans4_expert_bucket(
                        d_x_rot_f16_, d_pairs_, 0, 0, 1, kInter, wb.e8_gpu, d_out_f32_, stream_);
                }
                launch_offload_publish_f32(d_out_f32_, warm_slot, d_publish_sync_, 1, 1u, stream_);
                check_hip(hipStreamSynchronize(stream_), "prewarm offload_e8");
                if (h_mtp_ring_) std::memset(h_mtp_ring_, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
                std::memset(h_bb_ring_, 0, kHlut4OffloadRingSlots * sizeof(Hlut4OffloadSlot));
                check_hip(hipMemset(d_publish_sync_, 0, 2u * kHlut4OffloadRingSlots * 16u * sizeof(uint32_t)), "re-zero d_publish_sync_");
                check_hip(hipStreamSynchronize(nullptr), "sync stream0 after offload_e8 re-zero");
            }
        }

        active_ = true;
        stop_worker_.store(false, std::memory_order_relaxed);
        mtp_seq_issued_ = 0u;
        bb_seq_issued_  = 0u;
        prefill_req_seq_.store(0u, std::memory_order_relaxed);
        prefill_done_seq_.store(0u, std::memory_order_relaxed);
        worker_ = std::thread([this]() { worker_loop(); });

        std::printf("[%s] Native Zero-HLUT4 E8-RANS4 Offload GPU dev=%d (core=%d, rb_B=%d, rb_thr=%d, cold_sdma=%d, bb=[%d..%d)) READY: mtp=%d bb=%d HBM=%.2f/%.2f GiB (free=%.1f MiB)\n",
                    tag_.c_str(), dev_id_, pin_core_, chosen_offload_max_b, rocblas_expert_thresh_,
                    cold_sdma_ready_ ? 1 : 0, bb_exp_begin_, bb_exp_end_,
                    total_mtp_experts_, total_backbone_experts_,
                    double(actual_used) / double(1ULL << 30), double(total_after) / double(1ULL << 30),
                    double(free_after) / 1048576.0);
        std::fflush(stdout);
        check_hip(hipSetDevice(0), "restore hipSetDevice(0)");
    }

    void validate_hbm_budget(
        uint64_t base_used,
        uint64_t free_b,
        uint64_t total_b,
        uint64_t tile_bytes_needed,
        uint64_t mtp_shared_bytes,
        uint64_t scratch_bytes,
        uint64_t hard_cap_mib) const
    {
        const uint64_t min_free_reserve = (dev_id_ == 4) ? (1250ULL << 20) : (384ULL << 20);
        const uint64_t needed = tile_bytes_needed + mtp_shared_bytes + scratch_bytes;
        const uint64_t projected_used = base_used + needed;
        if (projected_used > hard_cap_bytes_ || free_b < (needed + min_free_reserve)) {
            char msg[448];
            std::snprintf(msg, sizeof(msg),
                          "[%s] ABORT: projected HBM2 usage %.2f MiB exceeds %.0f MiB hard guard or %.0f MiB reserve on dev=%d (total=%.2f MiB, free=%.2f MiB)",
                          tag_.c_str(), double(projected_used) / 1048576.0, double(hard_cap_mib),
                          double(min_free_reserve) / 1048576.0, dev_id_,
                          double(total_b) / 1048576.0, double(free_b) / 1048576.0);
            throw std::runtime_error(msg);
        }
    }

    int8_t*   prefill_x_i8_staging() noexcept { return h_prefill_x_i8_; }
    uint16_t* prefill_x_scales_staging() noexcept { return h_prefill_x_scales_f16_; }

    uint32_t submit_prefill_async(
        int block_id,
        int M,
        const uint16_t* h_x_rot,
        const uint16_t* h_x_norm_bf16,
        const Mi50RoutedPair* h_local_pairs,
        int n_pairs,
        bool include_mtp_shared,
        bool x_is_bf16 = false)
    {
        if (not active_ || block_id < 0 || block_id >= kTotalBlocks || M <= 0 || M > kMaxHostPrefillM ||
            h_x_rot == nullptr || n_pairs < 0 || n_pairs > M * kHlut4OffloadMaxTopk ||
            (n_pairs > 0 && h_local_pairs == nullptr)) {
            throw std::runtime_error("submit_prefill_async bounds violation or inactive Hlut4OffloadEngine");
        }
        const uint32_t cur_req = prefill_req_seq_.load(std::memory_order_acquire);
        if (prefill_done_seq_.load(std::memory_order_acquire) not_eq cur_req) {
            throw std::runtime_error("submit_prefill_async overlap: prior prefill still in flight");
        }
        std::memcpy(h_prefill_x_rot_f16_, h_x_rot, size_t(M) * kHidden * sizeof(uint16_t));
        const bool has_mtp_norm = (include_mtp_shared && h_x_norm_bf16 not_eq nullptr);
        if (has_mtp_norm) {
            std::memcpy(h_prefill_x_norm_bf16_, h_x_norm_bf16, size_t(M) * kHidden * sizeof(uint16_t));
        }
        if (n_pairs > 0) {
            std::memcpy(h_prefill_pairs_, h_local_pairs, size_t(n_pairs) * sizeof(Mi50RoutedPair));
        }
        prefill_block_id_  = block_id;
        prefill_rows_      = M;
        prefill_n_pairs_   = n_pairs;
        prefill_mtp_sh_    = has_mtp_norm;
        prefill_x_is_bf16_ = x_is_bf16;
        prefill_x_is_int8_ = false;
        prefill_out_bf16_  = false;
        prefill_cold_arena_    = nullptr;
        prefill_e8_cold_layer_ = nullptr;
        prefill_cold_exps_     = nullptr;
        prefill_n_cold_exps_   = 0;
        prefill_cold_pairs_    = nullptr;
        prefill_wave_mode_     = false;
        prefill_wave_x_bf16_   = nullptr;
        prefill_wave_out_f32_  = nullptr;
        const uint32_t seq = cur_req + 1u;
        prefill_req_seq_.store(seq, std::memory_order_release);
        return seq;
    }

    // Split-SRAM Stage I: K=2..4 Layer-Major Wave Mode (M_tot <= 8,192, 0 B extra HBM2!)
    // Streams every assigned cold expert across PCIe STRICTLY ONCE for all M_tot tokens!
    uint32_t submit_prefill_e8_wave_async(
        int block_id,
        int M_tot,
        const uint16_t* h_wave_x_bf16_mapped,
        float* h_wave_out_f32_mapped,
        const Mi50RoutedPair* h_local_pairs,
        int n_pairs,
        const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer* cold_e8_layer,
        const ColdStreamExpert* cold_exps,
        int n_cold_exps,
        const Mi50RoutedPair* cold_pairs)
    {
        if (not active_ || not e8_rans4_mode_ || block_id < 0 || block_id >= kTotalBlocks ||
            M_tot <= 0 || M_tot > 8192 || h_wave_x_bf16_mapped == nullptr || h_wave_out_f32_mapped == nullptr ||
            n_pairs < 0 || (n_pairs > 0 && h_local_pairs == nullptr)) {
            throw std::runtime_error("submit_prefill_e8_wave_async bounds violation or inactive E8 engine");
        }
        const uint32_t cur_req = prefill_req_seq_.load(std::memory_order_acquire);
        if (prefill_done_seq_.load(std::memory_order_acquire) not_eq cur_req) {
            throw std::runtime_error("submit_prefill_e8_wave_async overlap: prior prefill still in flight");
        }
        prefill_block_id_      = block_id;
        prefill_rows_          = M_tot;
        prefill_n_pairs_       = n_pairs;
        prefill_mtp_sh_        = false;
        prefill_x_is_bf16_     = true;
        prefill_x_is_int8_     = false;
        prefill_out_bf16_      = false;
        prefill_cold_arena_    = nullptr;
        prefill_wave_mode_     = true;
        prefill_wave_x_bf16_   = h_wave_x_bf16_mapped;
        prefill_wave_out_f32_  = h_wave_out_f32_mapped;
        prefill_wave_local_pairs_.assign(h_local_pairs, h_local_pairs + n_pairs);

        const bool has_cold = (cold_sdma_ready_ && cold_e8_layer not_eq nullptr && cold_e8_layer->loaded &&
                               cold_exps not_eq nullptr && n_cold_exps > 0 && cold_pairs not_eq nullptr);
        if (has_cold) {
            int max_pair_end = 0;
            for (int ce = 0; ce < n_cold_exps; ++ce) {
                const int end_i = cold_exps[ce].pair_off + cold_exps[ce].pair_cnt;
                if (end_i > max_pair_end) max_pair_end = end_i;
            }
            prefill_cold_exps_buf_.assign(cold_exps, cold_exps + n_cold_exps);
            prefill_cold_pairs_buf_.assign(cold_pairs, cold_pairs + max_pair_end);
            prefill_e8_cold_layer_ = cold_e8_layer;
            prefill_cold_exps_     = prefill_cold_exps_buf_.data();
            prefill_n_cold_exps_   = n_cold_exps;
            prefill_cold_pairs_    = prefill_cold_pairs_buf_.data();
        } else {
            prefill_e8_cold_layer_ = nullptr;
            prefill_cold_exps_     = nullptr;
            prefill_n_cold_exps_   = 0;
            prefill_cold_pairs_    = nullptr;
        }
        const uint32_t seq = cur_req + 1u;
        prefill_req_seq_.store(seq, std::memory_order_release);
        return seq;
    }

    void wait_prefill_wave_done(uint32_t seq) {
        while (static_cast<int32_t>(prefill_done_seq_.load(std::memory_order_acquire) - seq) < 0) {
            _mm_pause();
        }
    }

    // Milestone 2: Native Zero-HLUT4 E8-RANS4 BF16-in / BF16-out Prefill + Gen4 x16 Cold-Expert SDMA Offload
    uint32_t submit_prefill_e8_sdma_async(
        int block_id,
        int M,
        const uint16_t* h_x_bf16,
        const Mi50RoutedPair* h_local_pairs,
        int n_pairs,
        bool out_bf16 = true,
        const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer* cold_e8_layer = nullptr,
        const ColdStreamExpert* cold_exps = nullptr,
        int n_cold_exps = 0,
        const Mi50RoutedPair* cold_pairs = nullptr)
    {
        if (not active_ || not e8_rans4_mode_ || block_id < 0 || block_id >= kTotalBlocks || M <= 0 || M > kMaxHostPrefillM ||
            h_x_bf16 == nullptr || n_pairs < 0 || n_pairs > M * kHlut4OffloadMaxTopk ||
            (n_pairs > 0 && h_local_pairs == nullptr)) {
            throw std::runtime_error("submit_prefill_e8_sdma_async bounds violation or inactive E8 engine");
        }
        const uint32_t cur_req = prefill_req_seq_.load(std::memory_order_acquire);
        if (prefill_done_seq_.load(std::memory_order_acquire) not_eq cur_req) {
            throw std::runtime_error("submit_prefill_e8_sdma_async overlap: prior prefill still in flight");
        }
        std::memcpy(h_prefill_x_rot_f16_, h_x_bf16, size_t(M) * kHidden * sizeof(uint16_t));
        if (n_pairs > 0) {
            std::memcpy(h_prefill_pairs_, h_local_pairs, size_t(n_pairs) * sizeof(Mi50RoutedPair));
        }
        prefill_block_id_   = block_id;
        prefill_rows_       = M;
        prefill_n_pairs_    = n_pairs;
        prefill_mtp_sh_     = false;
        prefill_x_is_bf16_  = true;
        prefill_x_is_int8_  = false;
        prefill_out_bf16_   = out_bf16;
        prefill_cold_arena_ = nullptr;
        prefill_wave_mode_  = false;
        prefill_wave_x_bf16_  = nullptr;
        prefill_wave_out_f32_ = nullptr;
        const bool has_cold = (cold_sdma_ready_ && cold_e8_layer not_eq nullptr && cold_e8_layer->loaded &&
                               cold_exps not_eq nullptr && n_cold_exps > 0 && cold_pairs not_eq nullptr);
        if (has_cold) {
            int max_pair_end = 0;
            for (int ce = 0; ce < n_cold_exps; ++ce) {
                if (cold_exps[ce].cold_slot < 0 || cold_exps[ce].cold_slot >= 384 ||
                    cold_exps[ce].pair_off < 0 || cold_exps[ce].pair_cnt < 0 ||
                    cold_exps[ce].pair_cnt > M * kHlut4OffloadMaxTopk) {
                    throw std::runtime_error("submit_prefill_e8_sdma_async invalid cold descriptor");
                }
                const int end_i = cold_exps[ce].pair_off + cold_exps[ce].pair_cnt;
                if (end_i > M * kHlut4OffloadMaxTopk) {
                    throw std::runtime_error("submit_prefill_e8_sdma_async cold pair range overflow");
                }
                if (end_i > max_pair_end) max_pair_end = end_i;
            }
            prefill_cold_exps_buf_.assign(cold_exps, cold_exps + n_cold_exps);
            prefill_cold_pairs_buf_.assign(cold_pairs, cold_pairs + max_pair_end);
            prefill_e8_cold_layer_ = cold_e8_layer;
            prefill_cold_exps_     = prefill_cold_exps_buf_.data();
            prefill_n_cold_exps_   = n_cold_exps;
            prefill_cold_pairs_    = prefill_cold_pairs_buf_.data();
        } else {
            prefill_e8_cold_layer_ = nullptr;
            prefill_cold_exps_     = nullptr;
            prefill_n_cold_exps_   = 0;
            prefill_cold_pairs_    = nullptr;
        }
        const uint32_t seq = cur_req + 1u;
        prefill_req_seq_.store(seq, std::memory_order_release);
        return seq;
    }

    bool has_cold_sdma() const noexcept { return cold_sdma_ready_; }

    // Zero-copy hipHostRegister on all 40 contiguous 1-DMA 2 MiB AnonHugePages DDR4 E8-RANS4 arenas
    // (inline CSR outliers live inside the exact same 2 MiB AnonHugePages slab -> 40 calls total, 0 std::memcpy!)
    static int register_ddr4_e8_arenas(Dsv41Ddr4ColdEngine& ddr4) noexcept {
        if (!ddr4.active() || !ddr4.e8_rans4_mode()) return 0;
        int prev_dev = 0;
        (void)hipGetDevice(&prev_dev);
        (void)hipSetDevice(3);
        int reg_cnt = 0;
        for (int l = 0; l < Dsv41Ddr4ColdEngine::kNumLayers; ++l) {
            auto* cl = ddr4.e8_layer_mut_ptr(l);
            uint8_t* ptr = ddr4.layer_arena_mut_ptr(l);
            const size_t bytes = ddr4.layer_arena_bytes(l);
            if (!cl || !ptr || bytes == 0u || cl->arena_hip_pinned) continue;
            if (hipHostRegister(ptr, bytes, hipHostRegisterMapped) != hipSuccess) continue;
            cl->arena_hip_pinned = true;
            ++reg_cnt;
        }
        (void)hipSetDevice(prev_dev);
        return reg_cnt;
    }

    static void unregister_ddr4_e8_arenas(Dsv41Ddr4ColdEngine& ddr4) noexcept {
        if (!ddr4.active() || !ddr4.e8_rans4_mode()) return;
        for (int l = 0; l < Dsv41Ddr4ColdEngine::kNumLayers; ++l) {
            auto* cl = ddr4.e8_layer_mut_ptr(l);
            uint8_t* ptr = ddr4.layer_arena_mut_ptr(l);
            if (!cl || !cl->arena_hip_pinned) continue;
            if (ptr) (void)hipHostUnregister(ptr);
            cl->arena_hip_pinned = false;
        }
    }

    uint32_t submit_prefill_int8_shared_async(
        int block_id,
        int M,
        const int8_t* shared_x_i8,
        const uint16_t* shared_x_scales_f16,
        const Mi50RoutedPair* h_local_pairs,
        int n_pairs,
        bool out_bf16 = true,
        const uint8_t* cold_arena_ptr = nullptr,
        const ColdStreamExpert* cold_exps = nullptr,
        int n_cold_exps = 0,
        const Mi50RoutedPair* cold_pairs = nullptr)
    {
        if (e8_rans4_mode_) {
            throw std::runtime_error("submit_prefill_int8_shared_async is forbidden in native E8-RANS4 mode (expects BF16)");
        }
        if (not active_ || block_id < 0 || block_id >= kTotalBlocks || M <= 0 || M > kMaxHostPrefillM ||
            n_pairs < 0 || n_pairs > M * kHlut4OffloadMaxTopk ||
            (n_pairs > 0 && h_local_pairs == nullptr)) {
            throw std::runtime_error("submit_prefill_int8_shared_async bounds violation or inactive Hlut4OffloadEngine");
        }
        const uint32_t cur_req = prefill_req_seq_.load(std::memory_order_acquire);
        if (prefill_done_seq_.load(std::memory_order_acquire) not_eq cur_req) {
            throw std::runtime_error("submit_prefill_int8_shared_async overlap: prior prefill still in flight");
        }
        if (n_pairs > 0) {
            std::memcpy(h_prefill_pairs_, h_local_pairs, size_t(n_pairs) * sizeof(Mi50RoutedPair));
        }
        if (shared_x_i8 not_eq nullptr && shared_x_i8 not_eq h_prefill_x_i8_) {
            std::memcpy(h_prefill_x_i8_, shared_x_i8, size_t(M) * kHidden * sizeof(int8_t));
        }
        if (shared_x_scales_f16 not_eq nullptr && shared_x_scales_f16 not_eq h_prefill_x_scales_f16_) {
            std::memcpy(h_prefill_x_scales_f16_, shared_x_scales_f16, size_t(M) * (kHidden / 128u) * sizeof(uint16_t));
        }
        prefill_block_id_     = block_id;
        prefill_rows_         = M;
        prefill_n_pairs_      = n_pairs;
        prefill_mtp_sh_       = false;
        prefill_x_is_bf16_    = false;
        prefill_x_is_int8_    = true;
        prefill_out_bf16_     = out_bf16;
        prefill_x_i8_src_     = h_prefill_x_i8_;
        prefill_x_scales_src_ = h_prefill_x_scales_f16_;
        const bool has_cold = (cold_sdma_ready_ && cold_arena_ptr not_eq nullptr &&
                               cold_exps not_eq nullptr && n_cold_exps > 0 && cold_pairs not_eq nullptr);
        if (has_cold) {
            int max_pair_end = 0;
            for (int ce = 0; ce < n_cold_exps; ++ce) {
                if (cold_exps[ce].cold_slot < 0 || cold_exps[ce].cold_slot >= 119 ||
                    cold_exps[ce].pair_off < 0 || cold_exps[ce].pair_cnt < 0 ||
                    cold_exps[ce].pair_cnt > M * kHlut4OffloadMaxTopk) {
                    throw std::runtime_error("submit_prefill_int8_shared_async invalid cold descriptor");
                }
                const int end_i = cold_exps[ce].pair_off + cold_exps[ce].pair_cnt;
                if (end_i > M * kHlut4OffloadMaxTopk) {
                    throw std::runtime_error("submit_prefill_int8_shared_async cold pair range overflow");
                }
                if (end_i > max_pair_end) max_pair_end = end_i;
            }
            prefill_cold_exps_buf_.assign(cold_exps, cold_exps + n_cold_exps);
            prefill_cold_pairs_buf_.assign(cold_pairs, cold_pairs + max_pair_end);
            prefill_cold_arena_  = cold_arena_ptr;
            prefill_cold_exps_   = prefill_cold_exps_buf_.data();
            prefill_n_cold_exps_ = n_cold_exps;
            prefill_cold_pairs_  = prefill_cold_pairs_buf_.data();
        } else {
            prefill_cold_arena_  = nullptr;
            prefill_cold_exps_   = nullptr;
            prefill_n_cold_exps_ = 0;
            prefill_cold_pairs_  = nullptr;
        }
        const uint32_t seq = cur_req + 1u;
        prefill_req_seq_.store(seq, std::memory_order_release);
        return seq;
    }

    const float* wait_prefill_output(uint32_t seq) {
        while (static_cast<int32_t>(prefill_done_seq_.load(std::memory_order_acquire) - seq) < 0) {
            _mm_pause();
        }
        return h_prefill_y_out_f32_;
    }

    const uint16_t* wait_prefill_output_bf16(uint32_t seq) {
        while (static_cast<int32_t>(prefill_done_seq_.load(std::memory_order_acquire) - seq) < 0) {
            _mm_pause();
        }
        return h_prefill_y_out_bf16_;
    }

    void drain_fast_rings() noexcept {
        if (!active_) return;
        if (h_mtp_ring_ != nullptr && mtp_seq_issued_ > 0u) {
            const uint32_t t = mtp_seq_issued_;
            auto* slot = &h_mtp_ring_[(t - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
            while (static_cast<int32_t>(__atomic_load_n(&slot->done_seq, __ATOMIC_ACQUIRE) - t) < 0) {
                _mm_pause();
            }
        }
        if (h_bb_ring_ != nullptr && bb_seq_issued_ > 0u) {
            const uint32_t t = bb_seq_issued_;
            auto* slot = &h_bb_ring_[(t - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
            while (static_cast<int32_t>(__atomic_load_n(&slot->done_seq, __ATOMIC_ACQUIRE) - t) < 0) {
                _mm_pause();
            }
        }
        if (stream_ != nullptr) {
            int prev_dev = 0;
            (void)hipGetDevice(&prev_dev);
            if (hipSetDevice(dev_id_) == hipSuccess) {
                (void)hipStreamSynchronize(stream_);
            }
            (void)hipSetDevice(prev_dev);
        }
    }

    void drain_prefill() noexcept {
        if (!active_) return;
        const uint32_t target = prefill_req_seq_.load(std::memory_order_acquire);
        while (static_cast<int32_t>(prefill_done_seq_.load(std::memory_order_acquire) - target) < 0) {
            _mm_pause();
        }
        drain_fast_rings();
    }

    void shutdown() {
        if (worker_.joinable()) {
            stop_worker_.store(true, std::memory_order_release);
            worker_.join();
        }
        rb_prefill_.shutdown();
        if (!dev_allocs_.empty() || stream_ != nullptr || cold_h2d_stream_ != nullptr) {
            (void)hipSetDevice(dev_id_);
            if (cold_h2d_stream_ != nullptr) {
                (void)hipStreamSynchronize(cold_h2d_stream_);
                (void)hipStreamDestroy(cold_h2d_stream_);
                cold_h2d_stream_ = nullptr;
            }
            for (int s = 0; s < 2; ++s) {
                if (ev_cold_h2d_[s] != nullptr)  { (void)hipEventDestroy(ev_cold_h2d_[s]);  ev_cold_h2d_[s] = nullptr; }
                if (ev_cold_comp_[s] != nullptr) { (void)hipEventDestroy(ev_cold_comp_[s]); ev_cold_comp_[s] = nullptr; }
                d_cold_w1_[s] = d_cold_w3_[s] = d_cold_w2_[s] = nullptr;
                d_cold_e8_buf_[s] = nullptr;
                d_cold_act_[s] = d_cold_off_[s] = nullptr;
                d_cold_pairs_[s] = nullptr;
            }
            if (stream_ != nullptr) {
                (void)hipStreamSynchronize(stream_);
                (void)hipStreamDestroy(stream_);
                stream_ = nullptr;
            }
            for (void* p : dev_allocs_) {
                if (p != nullptr) (void)hipFree(p);
            }
            dev_allocs_.clear();
        }
        for (int s = 0; s < 2; ++s) {
            if (h_cold_stage_[s] != nullptr) { (void)hipHostFree(h_cold_stage_[s]); h_cold_stage_[s] = nullptr; }
            if (h_cold_act_[s] != nullptr)   { (void)hipHostFree(h_cold_act_[s]);   h_cold_act_[s] = nullptr; }
            if (h_cold_off_[s] != nullptr)   { (void)hipHostFree(h_cold_off_[s]);   h_cold_off_[s] = nullptr; }
            if (h_cold_pairs_[s] != nullptr) { (void)hipHostFree(h_cold_pairs_[s]); h_cold_pairs_[s] = nullptr; }
        }
        cold_sdma_ready_ = false;
        if (h_mtp_ring_ != nullptr)             { (void)hipHostFree(h_mtp_ring_);             h_mtp_ring_ = nullptr; }
        if (h_bb_ring_  != nullptr)             { (void)hipHostFree(h_bb_ring_);              h_bb_ring_  = nullptr; }
        if (h_prefill_x_rot_f16_ != nullptr)    { (void)hipHostFree(h_prefill_x_rot_f16_);    h_prefill_x_rot_f16_ = nullptr; }
        if (h_prefill_x_i8_ != nullptr)         { (void)hipHostFree(h_prefill_x_i8_);         h_prefill_x_i8_ = nullptr; }
        if (h_prefill_x_scales_f16_ != nullptr) { (void)hipHostFree(h_prefill_x_scales_f16_); h_prefill_x_scales_f16_ = nullptr; }
        if (h_prefill_x_norm_bf16_ != nullptr)  { (void)hipHostFree(h_prefill_x_norm_bf16_);  h_prefill_x_norm_bf16_ = nullptr; }
        if (h_prefill_pairs_ != nullptr)        { (void)hipHostFree(h_prefill_pairs_);        h_prefill_pairs_ = nullptr; }
        if (h_rb_pairs_pinned_ != nullptr)      { (void)hipHostFree(h_rb_pairs_pinned_);      h_rb_pairs_pinned_ = nullptr; }
        if (h_csr_act_ != nullptr)              { (void)hipHostFree(h_csr_act_);              h_csr_act_ = nullptr; }
        if (h_csr_off_ != nullptr)              { (void)hipHostFree(h_csr_off_);              h_csr_off_ = nullptr; }
        if (h_csr_pairs_ != nullptr)            { (void)hipHostFree(h_csr_pairs_);            h_csr_pairs_ = nullptr; }
        if (h_prefill_y_out_f32_ != nullptr)    { (void)hipHostFree(h_prefill_y_out_f32_);    h_prefill_y_out_f32_ = nullptr; }
        if (h_prefill_y_out_bf16_ != nullptr)   { (void)hipHostFree(h_prefill_y_out_bf16_);   h_prefill_y_out_bf16_ = nullptr; }
        d_x_norm_bf16_ = nullptr;
        d_fp8_act_ = nullptr;
        d_fp8_scale_ = nullptr;
        d_sh_gateup_bf16_ = nullptr;
        d_pair_out_f32_ = nullptr;
        d_row_pair_idx_ = nullptr;
        d_row_pair_cnt_ = nullptr;
        d_e8_xa_scratch_ = nullptr;
        d_e8_zb_scratch_ = nullptr;
        cold_sdma_batch_e_ = 0;
        for (auto& b : blocks_) {
            if (b.e8_gpu.active) free_e8_rans4_layer_gpu(b.e8_gpu, dev_id_);
        }
        blocks_ = {};
        active_ = false;
        e8_rans4_mode_ = false;
        has_mtp_ = false;
        total_mtp_experts_ = 0;
        total_backbone_experts_ = 0;
    }

private:
    static void check_hip(hipError_t err, const char* what) {
        if (err != hipSuccess) {
            throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
        }
    }

    template <typename T>
    T* alloc_dev(size_t count) {
        if (count == 0) return nullptr;
        void* p = nullptr;
        check_hip(hipMalloc(&p, count * sizeof(T)), "hipMalloc(offload)");
        dev_allocs_.push_back(p);
        return static_cast<T*>(p);
    }

    void run_mtp_shared_fp8(const BlockWeightsOffload& b, int M) {
        launch_act_quant_ue8m0_32(d_x_norm_bf16_, d_fp8_act_, d_fp8_scale_, nullptr, M, kHidden, false, stream_);
        if (M < 1024 || !rb_prefill_.run_fp8_gemm(d_fp8_act_, d_fp8_scale_, b.d_sh_w13_w, b.d_sh_w13_s,
                                      d_sh_gateup_bf16_, nullptr, M, 2 * kInter, kHidden, false, false, stream_)) {
            launch_fp8_gemm(d_fp8_act_, d_fp8_scale_, b.d_sh_w13_w, b.d_sh_w13_s, d_sh_gateup_bf16_, nullptr,
                            M, 2 * kInter, kHidden, false, false, stream_);
        }
        launch_swiglu10_split_quant_ue8m0_32(d_sh_gateup_bf16_, d_fp8_act_, d_fp8_scale_, M, kInter, stream_);
        if (M < 1024 || !rb_prefill_.run_fp8_gemm(d_fp8_act_, d_fp8_scale_, b.d_sh_w2_w, b.d_sh_w2_s,
                                      nullptr, d_out_f32_, M, kHidden, kInter, true, false, stream_)) {
            launch_fp8_gemm(d_fp8_act_, d_fp8_scale_, b.d_sh_w2_w, b.d_sh_w2_s, nullptr, d_out_f32_,
                            M, kHidden, kInter, true, false, stream_);
        }
    }

    void process_fast_slot(Hlut4OffloadSlot* slot, uint32_t seq, size_t sync_base_off) {
        const auto t0 = std::chrono::steady_clock::now();
        const int bid       = int(slot->block_id);
        const int M         = int(slot->rows);
        const int top_k     = int(slot->top_k);
        const int exp_begin = int(slot->exp_begin);
        const int exp_end   = int(slot->exp_end);
        const bool mtp_sh   = (slot->include_mtp_shared != 0u);

        auto fail_slot = [&](int32_t err_code, const char* reason) noexcept {
            (void)hipStreamSynchronize(stream_);
            std::fprintf(stderr, "[%s] fast slot error (code=%d, bid=%d, M=%d, top_k=%d, exp=[%d,%d)): %s\n",
                         tag_.c_str(), err_code, bid, M, top_k, exp_begin, exp_end, reason);
            const int safe_m = (M > 0 && M <= kHlut4OffloadMaxRows) ? M : kHlut4OffloadMaxRows;
            std::memset(slot->y_out_f32, 0, size_t(safe_m) * kHidden * sizeof(float));
            __atomic_store_n(&slot->status, err_code, __ATOMIC_RELAXED);
            __atomic_store_n(&slot->done_seq, seq, __ATOMIC_RELEASE);
        };

        if (bid < 0 || bid >= kTotalBlocks || M <= 0 || M > kHlut4OffloadMaxRows ||
            top_k <= 0 || top_k > kHlut4OffloadMaxTopk || exp_begin < 0 || exp_end < exp_begin) {
            fail_slot(-3, "slot header bounds violation");
            return;
        }
        const auto& b = blocks_[size_t(bid)];
        if (exp_end > exp_begin && (exp_end - exp_begin) > b.n_experts) {
            fail_slot(-4, "expert range exceeds loaded block experts");
            return;
        }

        try {
            launch_offload_ingest_and_pack_csr(
                slot, d_x_rot_f16_, d_x_norm_bf16_,
                d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                M, top_k, exp_begin, exp_end, mtp_sh, stream_);

            if (mtp_sh && b.d_sh_w13_w != nullptr) {
                run_mtp_shared_fp8(b, M);
            } else {
                check_hip(hipMemsetAsync(d_out_f32_, 0, size_t(M) * kHidden * sizeof(float), stream_),
                          "hipMemsetAsync(fast_slot d_out_f32)");
            }

            if (b.n_experts > 0 && exp_end > exp_begin) {
                const int P = M * top_k;
                const int max_act = std::min(b.n_experts, P);
                if (e8_rans4_mode_) {
                    launch_e8_rans4_moe_grouped(
                        b.e8_gpu, d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                        max_act, M, reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_,
                        d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, stream_);
                } else {
                    launch_hlut4_fdot2_grouped_f16(
                        d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, d_num_act_,
                        max_act, b.n_experts, kInter,
                        b.d_gate_tiles, b.d_up_tiles, b.d_down_tiles,
                        b.d_levels8, b.d_signs_i,
                        reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_, stream_,
                        d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, M);
                }
            }

            __atomic_store_n(&slot->status, 0, __ATOMIC_RELAXED);
            uint32_t* d_sync = d_publish_sync_ + sync_base_off + ((seq - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)) * 16u;
            launch_offload_publish_f32(d_out_f32_, slot, d_sync, M, seq, stream_);
            const hipError_t lerr = hipGetLastError();
            if (lerr != hipSuccess && lerr != hipErrorNotReady) {
                check_hip(lerr, "hipGetLastError(fast_slot)");
            }
            const hipError_t qerr = hipStreamQuery(stream_);
            if (qerr != hipSuccess && qerr != hipErrorNotReady) {
                check_hip(qerr, "hipStreamQuery(fast_slot)");
            }
            // Clear benign hipErrorNotReady left by hipStreamQuery in HIP thread-local state
            if (qerr == hipErrorNotReady) {
                (void)hipGetLastError();
            }
        } catch (const std::exception& ex) {
            fail_slot(-1, ex.what());
            return;
        } catch (...) {
            fail_slot(-2, "unknown exception");
            return;
        }

        const auto dt_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count());
        stat_dispatches_.fetch_add(1ULL, std::memory_order_relaxed);
        stat_busy_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
    }

    void process_prefill_subchunk(
        const BlockWeightsOffload& b,
        int row0, int cur_m,
        bool mtp_sh, bool x_bf16, bool x_int8, bool out_bf16,
        const std::vector<Mi50RoutedPair>& sub_pairs,
        std::vector<int32_t>& h_act,
        std::vector<int32_t>& h_off,
        std::vector<Mi50RoutedPair>& h_sorted,
        std::vector<Mi50RoutedPair>& h_rb_pairs,
        std::vector<Mi50RoutedPair>& flat_sorted,
        std::vector<RocblasPrefillEngine::ExpertBucketDesc>& rb_descs)
    {
        if (x_int8) {
            int8_t* d_i8_alias = reinterpret_cast<int8_t*>(d_out_f32_);
            check_hip(hipMemcpyAsync(d_i8_alias, prefill_x_i8_src_ + size_t(row0) * kHidden,
                                     size_t(cur_m) * kHidden * sizeof(int8_t), hipMemcpyHostToDevice, stream_),
                      "hipMemcpyAsync(prefill_i8)");
            check_hip(hipMemcpyAsync(d_x_scales_f16_, prefill_x_scales_src_ + size_t(row0) * size_t(kHidden / 128),
                                     size_t(cur_m) * size_t(kHidden / 128) * sizeof(uint16_t), hipMemcpyHostToDevice, stream_),
                      "hipMemcpyAsync(prefill_scales)");
            launch_w94_dequant_int8_to_f16_rowwise(d_i8_alias, d_x_scales_f16_, d_x_rot_f16_, cur_m, kHidden, stream_);
        } else {
            check_hip(hipMemcpyAsync(d_x_rot_f16_, h_prefill_x_rot_f16_ + size_t(row0) * kHidden,
                                     size_t(cur_m) * kHidden * sizeof(uint16_t), hipMemcpyHostToDevice, stream_),
                      "hipMemcpyAsync(prefill_x_rot)");
            if (x_bf16 && !e8_rans4_mode_) {
                launch_w93_bf16_to_f16(d_x_rot_f16_, d_x_rot_f16_, size_t(cur_m) * kHidden, stream_);
            }
        }
        if (mtp_sh && b.d_sh_w13_w != nullptr) {
            check_hip(hipMemcpyAsync(d_x_norm_bf16_, h_prefill_x_norm_bf16_ + size_t(row0) * kHidden,
                                     size_t(cur_m) * kHidden * sizeof(uint16_t), hipMemcpyHostToDevice, stream_),
                      "hipMemcpyAsync(prefill_x_norm)");
            run_mtp_shared_fp8(b, cur_m);
        } else {
            check_hip(hipMemsetAsync(d_out_f32_, 0, size_t(cur_m) * kHidden * sizeof(float), stream_),
                      "hipMemsetAsync(prefill_d_out_f32)");
        }

        bool x_is_f16_now = (!e8_rans4_mode_ || !x_bf16);
        const int n_pairs = int(sub_pairs.size());
        if (n_pairs > 0 && b.n_experts > 0) {
            const int ne_lim = std::min(b.n_experts, 256);
            std::array<int, 256> counts{};
            std::array<int, 257> offsets{};
            std::array<int, 256> cursors{};
            for (int i = 0; i < n_pairs; ++i) {
                const auto& pr = sub_pairs[size_t(i)];
                if (pr.expert >= 0 && pr.expert < ne_lim && pr.weight != 0.0f) {
                    ++counts[size_t(pr.expert)];
                }
            }
            int total_valid = 0;
            for (int e = 0; e < ne_lim; ++e) {
                offsets[size_t(e)] = total_valid;
                cursors[size_t(e)] = total_valid;
                total_valid += counts[size_t(e)];
            }
            offsets[size_t(ne_lim)] = total_valid;
            for (int i = 0; i < n_pairs; ++i) {
                const auto& pr = sub_pairs[size_t(i)];
                if (pr.expert >= 0 && pr.expert < ne_lim && pr.weight != 0.0f) {
                    flat_sorted[size_t(cursors[size_t(pr.expert)]++)] = pr;
                }
            }

            const bool use_e8_split_sram_res =
                (e8_rans4_mode_ && rb_prefill_.active() && b.e8_gpu.active &&
                 cur_m >= RocblasPrefillEngine::kDefaultDenseThreshM && cur_m <= 2048 && total_valid > 0);
            const float* precomp_xa1 = nullptr;
            const float* precomp_xa3 = nullptr;

            if (use_e8_split_sram_res) {
                // Split-SRAM Stage I: 1-time layer-global xa1/xa3 + Zero-Bounce Grouped LDS+VGPR Resident MoE!
                // Zero BF16->FP16 conversion, zero FP16 weight bounce, zero padding bloat, zero tail split!
                float* xa1_buf = b.e8_gpu.d_xa_scratch;
                float* xa3_buf = b.e8_gpu.d_xa_scratch + 2048ULL * 24ULL;
                launch_e8_rans4_precompute_x_alpha_gu_bf16(
                    d_x_rot_f16_, b.e8_gpu.w1.d_u_layer_bf16, b.e8_gpu.w3.d_u_layer_bf16,
                    xa1_buf, xa3_buf, cur_m, stream_);
                precomp_xa1 = xa1_buf;
                precomp_xa3 = xa3_buf;

                const int max_slice = std::max(64, rb_prefill_.scratch_res_max_pairs(kInter));
                std::memcpy(h_rb_pairs_pinned_, flat_sorted.data(), size_t(total_valid) * sizeof(Mi50RoutedPair));
                (void)hipMemcpyAsync(d_pairs_, h_rb_pairs_pinned_,
                                     size_t(total_valid) * sizeof(Mi50RoutedPair),
                                     hipMemcpyHostToDevice, stream_);

                int e_cur = 0;
                while (e_cur < ne_lim) {
                    while (e_cur < ne_lim && counts[size_t(e_cur)] <= 0) ++e_cur;
                    if (e_cur >= ne_lim) break;
                    const int slice_p0 = offsets[size_t(e_cur)];
                    int slice_pairs = 0;
                    int e_end = e_cur;
                    while (e_end < ne_lim) {
                        const int c_e = counts[size_t(e_end)];
                        if (c_e <= 0) { ++e_end; continue; }
                        if (slice_pairs > 0 && slice_pairs + c_e > max_slice) break;
                        slice_pairs += c_e;
                        ++e_end;
                    }
                    if (slice_pairs <= 0) break;

                    uint8_t* h_meta = rb_prefill_.next_res_meta_host_slot();
                    auto* h_tiles   = reinterpret_cast<E8GroupedTileDesc*>(h_meta + RocblasPrefillEngine::kResMetaOffTiles);
                    auto* h_ridx    = reinterpret_cast<int32_t*>(h_meta + RocblasPrefillEngine::kResMetaOffRowIdx);
                    auto* h_rcnt    = reinterpret_cast<int32_t*>(h_meta + RocblasPrefillEngine::kResMetaOffRowCnt);
                    std::memset(h_rcnt, 0, size_t(cur_m) * sizeof(int32_t));

                    int n_tiles = 0;
                    int p_rel = 0;
                    for (int e = e_cur; e < e_end; ++e) {
                        const int c_e = counts[size_t(e)];
                        if (c_e <= 0) continue;
                        for (int off = 0; off < c_e; off += 64) {
                            const int mc = std::min(64, c_e - off);
                            h_tiles[n_tiles++] = E8GroupedTileDesc{uint16_t(e), uint16_t(mc), p_rel + off};
                        }
                        for (int k = 0; k < c_e; ++k) {
                            const int row = flat_sorted[size_t(slice_p0 + p_rel + k)].row;
                            const int slot = h_rcnt[row];
                            if (slot < 8) {
                                h_ridx[size_t(row) * 8u + size_t(slot)] = p_rel + k;
                                h_rcnt[row] = slot + 1;
                            }
                        }
                        p_rel += c_e;
                    }
                    uint8_t* d_meta = rb_prefill_.scratch_res_meta_dev();
                    (void)hipMemcpyAsync(d_meta, h_meta, RocblasPrefillEngine::kResMetaSlotBytes,
                                         hipMemcpyHostToDevice, stream_);

                    launch_e8_rans4_res_grouped_lds_vgpr_moe(
                        b.e8_gpu, d_x_rot_f16_, precomp_xa1, precomp_xa3,
                        reinterpret_cast<const E8GroupedTileDesc*>(d_meta + RocblasPrefillEngine::kResMetaOffTiles),
                        n_tiles, d_pairs_ + slice_p0, slice_pairs, cur_m,
                        rb_prefill_.scratch_res_gu_f16(),
                        rb_prefill_.scratch_res_z_f16(),
                        rb_prefill_.scratch_res_zb_f32(slice_pairs, kInter),
                        rb_prefill_.scratch_res_pair_out_f32(),
                        reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowIdx),
                        reinterpret_cast<const int32_t*>(d_meta + RocblasPrefillEngine::kResMetaOffRowCnt),
                        d_out_f32_, stream_);
                    e_cur = e_end;
                }

                // Immediately run 1-DMA Cold SDMA reusing the exact same precomputed xa1/xa3!
                if (!prefill_wave_mode_ && cold_sdma_ready_ &&
                    prefill_e8_cold_layer_ != nullptr && prefill_e8_cold_layer_->loaded &&
                    prefill_cold_exps_ != nullptr && prefill_n_cold_exps_ > 0 && prefill_cold_pairs_ != nullptr)
                {
                    run_e8_cold_sdma_lds_vgpr_stream(
                        b.e8_gpu, *prefill_e8_cold_layer_,
                        d_x_rot_f16_, /*x_is_gathered=*/false,
                        row0, cur_m, d_out_f32_, precomp_xa1, precomp_xa3);
                }
            } else {
            const bool use_rb = (rb_prefill_.active() && cur_m >= RocblasPrefillEngine::kDefaultDenseThreshM);
            h_rb_pairs.clear();
            rb_descs.clear();
            if (use_rb) {
                for (int e = 0; e < ne_lim; ++e) {
                    const int cnt = counts[size_t(e)];
                    if (cnt >= rocblas_expert_thresh_) {
                        rb_descs.push_back(RocblasPrefillEngine::ExpertBucketDesc{e, 0, cnt});
                        counts[size_t(e)] = 0;
                    }
                }
                if (!rb_descs.empty()) {
                    std::sort(rb_descs.begin(), rb_descs.end(),
                              [](const auto& a, const auto& c) {
                                  return (a.m_e != c.m_e) ? (a.m_e > c.m_e) : (a.eid < c.eid);
                              });
                    for (auto& bk : rb_descs) {
                        bk.p_start = int(h_rb_pairs.size());
                        const int src0 = offsets[size_t(bk.eid)];
                        h_rb_pairs.insert(h_rb_pairs.end(),
                                          flat_sorted.begin() + src0,
                                          flat_sorted.begin() + src0 + bk.m_e);
                    }
                    if (!e8_rans4_mode_) {
                        std::memcpy(h_rb_pairs_pinned_, h_rb_pairs.data(), h_rb_pairs.size() * sizeof(Mi50RoutedPair));
                        (void)hipMemcpyAsync(d_pairs_, h_rb_pairs_pinned_,
                                             h_rb_pairs.size() * sizeof(Mi50RoutedPair),
                                             hipMemcpyHostToDevice, stream_);
                        rb_prefill_.run_hlut4_expert_buckets_batched(
                            d_x_rot_f16_, d_pairs_,
                            rb_descs.data(), int(rb_descs.size()), kInter,
                            b.d_gate_tiles, b.d_up_tiles, b.d_down_tiles,
                            b.d_levels8, b.d_signs_i, d_out_f32_, stream_);
                    }
                }
            }

            std::array<int, 256> rem_pos{};
            for (int e = 0; e < ne_lim; ++e) rem_pos[size_t(e)] = offsets[size_t(e)];
            int tail_iter = 0;
            for (int e = 0; e < ne_lim;) {
                h_act.clear();
                h_off.clear();
                h_sorted.clear();
                h_off.push_back(0);
                while (e < ne_lim) {
                    const int rem = counts[size_t(e)];
                    if (rem <= 0) { ++e; continue; }
                    if (int(h_sorted.size()) + rem <= kMaxScratchPairs) {
                        h_act.push_back(e);
                        const int p0 = rem_pos[size_t(e)];
                        h_sorted.insert(h_sorted.end(),
                                        flat_sorted.begin() + p0,
                                        flat_sorted.begin() + p0 + rem);
                        h_off.push_back(int(h_sorted.size()));
                        counts[size_t(e)] = 0;
                        ++e;
                    } else if (h_sorted.empty()) {
                        h_act.push_back(e);
                        const int p0 = rem_pos[size_t(e)];
                        h_sorted.insert(h_sorted.end(),
                                        flat_sorted.begin() + p0,
                                        flat_sorted.begin() + p0 + kMaxScratchPairs);
                        rem_pos[size_t(e)] += kMaxScratchPairs;
                        counts[size_t(e)] -= kMaxScratchPairs;
                        h_off.push_back(int(h_sorted.size()));
                        break;
                    } else {
                        break;
                    }
                }
                if (!h_sorted.empty()) {
                    if (tail_iter > 0) {
                        (void)hipStreamSynchronize(stream_);
                    }
                    std::memcpy(h_csr_act_, h_act.data(), h_act.size() * sizeof(int32_t));
                    std::memcpy(h_csr_off_, h_off.data(), h_off.size() * sizeof(int32_t));
                    std::memcpy(h_csr_pairs_, h_sorted.data(), h_sorted.size() * sizeof(Mi50RoutedPair));
                    (void)hipMemcpyAsync(d_active_exp_, h_csr_act_, h_act.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                    (void)hipMemcpyAsync(d_csr_offsets_, h_csr_off_, h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                    (void)hipMemcpyAsync(d_pairs_, h_csr_pairs_, h_sorted.size() * sizeof(Mi50RoutedPair), hipMemcpyHostToDevice, stream_);
                    if (e8_rans4_mode_) {
                        launch_e8_rans4_moe_grouped(
                            b.e8_gpu, d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, nullptr,
                            int(h_act.size()), cur_m, reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_,
                            d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, stream_);
                    } else {
                        launch_hlut4_fdot2_grouped_f16(
                            d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, nullptr,
                            int(h_act.size()), b.n_experts, kInter,
                            b.d_gate_tiles, b.d_up_tiles, b.d_down_tiles,
                            b.d_levels8, b.d_signs_i,
                            reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_, stream_,
                            d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, cur_m);
                    }
                    ++tail_iter;
                }
            }
            if (tail_iter > 0) {
                (void)hipStreamSynchronize(stream_);
            }
            // Split-SRAM Stage I: Run 1-DMA LDS+VGPR Fused Cold-Expert GEMM BEFORE converting d_x_rot_f16_ to FP16!
            // Zero FP16 weight HBM2 bounce, 1 contiguous ~18.9 MiB DMA/expert, single xa1/xa3 precompute for all experts!
            if (e8_rans4_mode_ && !prefill_wave_mode_ && cold_sdma_ready_ &&
                prefill_e8_cold_layer_ != nullptr && prefill_e8_cold_layer_->loaded &&
                prefill_cold_exps_ != nullptr && prefill_n_cold_exps_ > 0 && prefill_cold_pairs_ != nullptr &&
                rb_prefill_.active() && b.e8_gpu.active)
            {
                run_e8_cold_sdma_lds_vgpr_stream(
                    b.e8_gpu, *prefill_e8_cold_layer_,
                    d_x_rot_f16_, /*x_is_gathered=*/false,
                    row0, cur_m, d_out_f32_);
            }

            // Wave 12 Stage H2: Zero-HBM2 in-place BF16->FP16 conversion AFTER BF16 tail + BF16 Cold SDMA finish,
            // then Weight-Unpack-Once rocBLAS HHHS E8-RANS4 buckets for resident dev3/dev4 experts!
            if (e8_rans4_mode_ && use_rb && !rb_descs.empty()) {
                if (!x_is_f16_now) {
                    launch_w93_bf16_to_f16(d_x_rot_f16_, d_x_rot_f16_, size_t(cur_m) * kHidden, stream_);
                    x_is_f16_now = true;
                }
                std::memcpy(h_rb_pairs_pinned_, h_rb_pairs.data(), h_rb_pairs.size() * sizeof(Mi50RoutedPair));
                (void)hipMemcpyAsync(d_pairs_, h_rb_pairs_pinned_,
                                     h_rb_pairs.size() * sizeof(Mi50RoutedPair),
                                     hipMemcpyHostToDevice, stream_);
                rb_prefill_.run_e8_rans4_expert_buckets_batched(
                    d_x_rot_f16_, d_pairs_,
                    rb_descs.data(), int(rb_descs.size()), kInter,
                    b.e8_gpu, d_out_f32_, stream_);
            }
            }
        } else if (e8_rans4_mode_ && !prefill_wave_mode_ && cold_sdma_ready_ &&
                   prefill_e8_cold_layer_ != nullptr && prefill_e8_cold_layer_->loaded &&
                   prefill_cold_exps_ != nullptr && prefill_n_cold_exps_ > 0 && prefill_cold_pairs_ != nullptr &&
                   rb_prefill_.active() && b.e8_gpu.active) {
            run_e8_cold_sdma_lds_vgpr_stream(
                b.e8_gpu, *prefill_e8_cold_layer_,
                d_x_rot_f16_, /*x_is_gathered=*/false,
                row0, cur_m, d_out_f32_);
        }

        // Pass-3 Cut W11-P3.2: Stream assigned DDR4 cold experts via double-buffered pinned SDMA on Gen4 x16 dev3!
        if (cold_sdma_ready_ && prefill_cold_arena_ != nullptr && prefill_cold_exps_ != nullptr &&
            prefill_n_cold_exps_ > 0 && prefill_cold_pairs_ != nullptr)
        {
            const uint8_t* arena = prefill_cold_arena_;
            const int n_ce = prefill_n_cold_exps_;
            std::array<bool, 2> slot_in_flight{false, false};

            for (int e0 = 0; e0 < n_ce; e0 += kColdSdmaBatchE) {
                const int cnt = std::min(kColdSdmaBatchE, n_ce - e0);
                const int slot = (e0 / kColdSdmaBatchE) & 1;
                if (slot_in_flight[size_t(slot)]) {
                    (void)hipEventSynchronize(ev_cold_comp_[slot]);
                }
                // Copy cnt experts from 2 MiB AnonHugePages DDR4 into pinned staging [w1(cnt) | w3(cnt) | w2(cnt)]
                uint8_t* dst_w1 = h_cold_stage_[slot] + 0ULL;
                uint8_t* dst_w3 = dst_w1 + size_t(cnt) * kUnshardedProjBytes;
                uint8_t* dst_w2 = dst_w3 + size_t(cnt) * kUnshardedProjBytes;
                for (int j = 0; j < cnt; ++j) {
                    const uint8_t* src_e = arena + size_t(prefill_cold_exps_[e0 + j].cold_slot) * kUnshardedExpertBytes;
                    std::memcpy(dst_w1 + size_t(j) * kUnshardedProjBytes, src_e + 0ULL * kUnshardedProjBytes, kUnshardedProjBytes);
                    std::memcpy(dst_w3 + size_t(j) * kUnshardedProjBytes, src_e + 1ULL * kUnshardedProjBytes, kUnshardedProjBytes);
                    std::memcpy(dst_w2 + size_t(j) * kUnshardedProjBytes, src_e + 2ULL * kUnshardedProjBytes, kUnshardedProjBytes);
                }
                const size_t proj_cp = size_t(cnt) * kUnshardedProjBytes;
                (void)hipMemcpyAsync(d_cold_w1_[slot], dst_w1, proj_cp, hipMemcpyHostToDevice, cold_h2d_stream_);
                (void)hipMemcpyAsync(d_cold_w3_[slot], dst_w3, proj_cp, hipMemcpyHostToDevice, cold_h2d_stream_);
                (void)hipMemcpyAsync(d_cold_w2_[slot], dst_w2, proj_cp, hipMemcpyHostToDevice, cold_h2d_stream_);
                (void)hipEventRecord(ev_cold_h2d_[slot], cold_h2d_stream_);
                (void)hipStreamWaitEvent(stream_, ev_cold_h2d_[slot], 0);

                // Dispatch sub-batches of <= kMaxScratchPairs pairs against local staged slots [0..cnt)
                int tot_slice_pairs = 0;
                for (int j0 = 0; j0 < cnt; ++j0) {
                    const auto& cj = prefill_cold_exps_[e0 + j0];
                    for (int p = 0; p < cj.pair_cnt; ++p) {
                        const int r = prefill_cold_pairs_[cj.pair_off + p].row;
                        if (r >= row0 && r < row0 + cur_m) ++tot_slice_pairs;
                    }
                }
                if (rb_prefill_.active() && tot_slice_pairs > 0 && tot_slice_pairs <= kMaxColdPairs) {
                    RocblasPrefillEngine::ExpertBucketDesc cold_bks[kColdSdmaBatchE];
                    int n_bks = 0;
                    int n_pairs = 0;
                    for (int j0 = 0; j0 < cnt; ++j0) {
                        const auto& cj = prefill_cold_exps_[e0 + j0];
                        const int p_start = n_pairs;
                        for (int p = 0; p < cj.pair_cnt; ++p) {
                            const auto& pr = prefill_cold_pairs_[cj.pair_off + p];
                            if (pr.row >= row0 && pr.row < row0 + cur_m) {
                                h_cold_pairs_[slot][n_pairs++] = Mi50RoutedPair{pr.row - row0, j0, pr.weight, 0};
                            }
                        }
                        if (n_pairs > p_start) {
                            cold_bks[n_bks++] = RocblasPrefillEngine::ExpertBucketDesc{j0, p_start, n_pairs - p_start};
                        }
                    }
                    if (n_pairs > 0) {
                        (void)hipMemcpyAsync(d_cold_pairs_[slot], h_cold_pairs_[slot],
                                             size_t(n_pairs) * sizeof(Mi50RoutedPair),
                                             hipMemcpyHostToDevice, stream_);
                        rb_prefill_.run_hlut4_expert_buckets_batched(
                            d_x_rot_f16_, d_cold_pairs_[slot],
                            cold_bks, n_bks, kInter,
                            d_cold_w1_[slot], d_cold_w3_[slot], d_cold_w2_[slot],
                            b.d_levels8, b.d_signs_i, d_out_f32_, stream_);
                    }
                } else {
                    int j = 0;
                    int consumed = 0;
                    int sub_iter = 0;
                    while (j < cnt) {
                        if (sub_iter > 0) {
                            (void)hipStreamSynchronize(stream_);
                        }
                        int n_act = 0;
                        int n_pairs = 0;
                        h_cold_off_[slot][0] = 0;
                        int rem_cap = kMaxScratchPairs;
                        while (j < cnt && rem_cap > 0) {
                            const auto& cj = prefill_cold_exps_[e0 + j];
                            const int prev_sz = n_pairs;
                            for (int p = consumed; p < cj.pair_cnt && rem_cap > 0; ++p) {
                                const auto& pr = prefill_cold_pairs_[cj.pair_off + p];
                                consumed = p + 1;
                                if (pr.row >= row0 && pr.row < row0 + cur_m) {
                                    h_cold_pairs_[slot][n_pairs++] = Mi50RoutedPair{pr.row - row0, j, pr.weight, 0};
                                    --rem_cap;
                                }
                            }
                            if (n_pairs > prev_sz) {
                                h_cold_act_[slot][n_act] = j;
                                h_cold_off_[slot][n_act + 1] = n_pairs;
                                ++n_act;
                            }
                            if (consumed >= cj.pair_cnt) {
                                consumed = 0;
                                ++j;
                            } else {
                                break;
                            }
                        }
                        if (n_pairs > 0) {
                            (void)hipMemcpyAsync(d_cold_act_[slot], h_cold_act_[slot], size_t(n_act) * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                            (void)hipMemcpyAsync(d_cold_off_[slot], h_cold_off_[slot], size_t(n_act + 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                            (void)hipMemcpyAsync(d_cold_pairs_[slot], h_cold_pairs_[slot], size_t(n_pairs) * sizeof(Mi50RoutedPair), hipMemcpyHostToDevice, stream_);
                            launch_hlut4_fdot2_grouped_f16(
                                d_x_rot_f16_, d_cold_act_[slot], d_cold_off_[slot], d_cold_pairs_[slot], nullptr,
                                n_act, cnt, kInter,
                                d_cold_w1_[slot], d_cold_w3_[slot], d_cold_w2_[slot],
                                b.d_levels8, b.d_signs_i,
                                reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_, stream_,
                                d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, cur_m);
                        }
                        ++sub_iter;
                    }
                }
                (void)hipEventRecord(ev_cold_comp_[slot], stream_);
                slot_in_flight[size_t(slot)] = true;
            }
            for (int s = 0; s < 2; ++s) {
                if (slot_in_flight[size_t(s)]) {
                    (void)hipEventSynchronize(ev_cold_comp_[s]);
                }
            }
        }

        if (prefill_wave_mode_) {
            // In K=2..4 wave mode, copy resident subchunk FP32 directly into mapped host wave output
            if (prefill_wave_out_f32_ != nullptr) {
                (void)hipMemcpyAsync(prefill_wave_out_f32_ + size_t(row0) * kHidden, d_out_f32_,
                                     size_t(cur_m) * kHidden * sizeof(float), hipMemcpyDeviceToHost, stream_);
            }
        } else if (out_bf16) {
            launch_w93_f32_to_bf16_rne(d_out_f32_, d_x_rot_f16_, size_t(cur_m) * kHidden, stream_);
            (void)hipMemcpyAsync(h_prefill_y_out_bf16_ + size_t(row0) * kHidden, d_x_rot_f16_,
                                 size_t(cur_m) * kHidden * sizeof(uint16_t), hipMemcpyDeviceToHost, stream_);
        } else {
            (void)hipMemcpyAsync(h_prefill_y_out_f32_ + size_t(row0) * kHidden, d_out_f32_,
                                 size_t(cur_m) * kHidden * sizeof(float), hipMemcpyDeviceToHost, stream_);
        }
    }

    // Split-SRAM Stage I: 1-DMA Contiguous Async Ping-Pong Cold-Expert Streamer (LDS+VGPR Fused v_dot2_f32_f16!)
    void run_e8_cold_sdma_lds_vgpr_stream(
        const E8Rans4LayerGpu& layer_shared,
        const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer& cl,
        const uint16_t* d_x_bf16,
        bool x_is_gathered,
        int row0,
        int cur_m,
        float* d_out_accum_f32,
        const float* precomp_xa1 = nullptr,
        const float* precomp_xa3 = nullptr)
    {
        const int n_ce = prefill_n_cold_exps_;
        if (n_ce <= 0 || !layer_shared.active || !rb_prefill_.active()) return;
        constexpr int kMaxPairs = 65536;
        std::vector<int> exp_p_off(size_t(n_ce), 0);
        std::vector<int> exp_p_cnt(size_t(n_ce), 0);
        int n_tot_pairs = 0;
        for (int ce = 0; ce < n_ce; ++ce) {
            const auto& cj = prefill_cold_exps_[ce];
            exp_p_off[size_t(ce)] = n_tot_pairs;
            for (int p = 0; p < cj.pair_cnt && n_tot_pairs < kMaxPairs; ++p) {
                const auto& pr = prefill_cold_pairs_[cj.pair_off + p];
                if (pr.row >= row0 && pr.row < row0 + cur_m) {
                    h_cold_pairs_[0][n_tot_pairs++] = Mi50RoutedPair{pr.row - row0, 0, pr.weight, 0};
                }
            }
            exp_p_cnt[size_t(ce)] = n_tot_pairs - exp_p_off[size_t(ce)];
        }
        if (n_tot_pairs <= 0) return;

        (void)hipMemcpyAsync(d_cold_pairs_[0], h_cold_pairs_[0],
                             size_t(n_tot_pairs) * sizeof(Mi50RoutedPair),
                             hipMemcpyHostToDevice, stream_);

        const float* d_xa1 = precomp_xa1;
        const float* d_xa3 = precomp_xa3;
        if ((d_xa1 == nullptr || d_xa3 == nullptr) && !x_is_gathered && cur_m <= 2048) {
            // Single-pass layer-global x_alpha precompute reused across ALL cold experts!
            float* xa1_buf = layer_shared.d_xa_scratch;
            float* xa3_buf = layer_shared.d_xa_scratch + 2048ULL * 24ULL;
            launch_e8_rans4_precompute_x_alpha_gu_bf16(
                d_x_bf16, layer_shared.w1.d_u_layer_bf16, layer_shared.w3.d_u_layer_bf16,
                xa1_buf, xa3_buf, cur_m, stream_);
            d_xa1 = xa1_buf;
            d_xa3 = xa3_buf;
        }

        const int max_step_m = std::max(32, rb_prefill_.scratch_cold_max_step_m());
        uint16_t* d_gu_f16 = rb_prefill_.scratch_gu_f16();
        uint16_t* d_z_f16  = rb_prefill_.scratch_z_f16();
        uint16_t* d_x_scr  = rb_prefill_.scratch_x_bf16();
        std::array<bool, 2> slot_in_flight{false, false};
        int launched = 0;

        for (int e0 = 0; e0 < n_ce; ++e0) {
            const int pc = exp_p_cnt[size_t(e0)];
            if (pc <= 0) continue;
            const int cs = prefill_cold_exps_[e0].cold_slot;
            if (cs < 0 || size_t(cs) >= cl.experts.size()) continue;
            const auto& meta = cl.experts[size_t(cs)];
            if (meta.total_bytes > kE8SdmaOneExpertBytes) continue;

            const int slot = launched & 1;
            ++launched;
            if (slot_in_flight[size_t(slot)]) {
                if (cl.arena_hip_pinned) {
                    (void)hipStreamWaitEvent(cold_h2d_stream_, ev_cold_comp_[slot], 0);
                } else {
                    (void)hipEventSynchronize(ev_cold_comp_[slot]);
                }
            }
            const uint8_t* src_blob = cl.expert_blob(cs);
            if (cl.arena_hip_pinned) {
                (void)hipMemcpyAsync(d_cold_e8_buf_[slot], src_blob, meta.total_bytes,
                                     hipMemcpyHostToDevice, cold_h2d_stream_);
            } else {
                std::memcpy(h_cold_stage_[slot], src_blob, meta.total_bytes);
                (void)hipMemcpyAsync(d_cold_e8_buf_[slot], h_cold_stage_[slot], meta.total_bytes,
                                     hipMemcpyHostToDevice, cold_h2d_stream_);
            }
            (void)hipEventRecord(ev_cold_h2d_[slot], cold_h2d_stream_);
            (void)hipStreamWaitEvent(stream_, ev_cold_h2d_[slot], 0);

            E8ColdExpertDevice exp_dev{};
            exp_dev.d_blob           = d_cold_e8_buf_[slot];
            exp_dev.w1_out_off_bytes = meta.w1_out_off_bytes;
            exp_dev.w3_out_off_bytes = meta.w3_out_off_bytes;
            exp_dev.w2_out_off_bytes = meta.w2_out_off_bytes;

            launch_e8_cold_sdma_fused_lds_vgpr_moe(
                exp_dev, d_x_bf16, d_xa1, d_xa3, x_is_gathered,
                d_cold_pairs_[0], exp_p_off[size_t(e0)], pc,
                layer_shared, d_gu_f16, d_z_f16, d_x_scr, max_step_m,
                d_out_accum_f32, stream_);

            (void)hipEventRecord(ev_cold_comp_[slot], stream_);
            slot_in_flight[size_t(slot)] = true;
        }
        for (int s = 0; s < 2; ++s) {
            if (slot_in_flight[size_t(s)]) {
                (void)hipStreamWaitEvent(cold_h2d_stream_, ev_cold_comp_[s], 0);
            }
        }
    }

    void worker_loop() {
        if (pin_core_ >= 0) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(pin_core_, &cs);
            (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cs), &cs);
        }
        (void)hipSetDevice(dev_id_);
        uint32_t next_mtp  = 1u;
        uint32_t next_bb   = 1u;
        uint32_t next_pref = 1u;

        std::vector<int32_t> h_act;
        std::vector<int32_t> h_off;
        std::vector<Mi50RoutedPair> h_sorted;
        std::vector<Mi50RoutedPair> h_rb_pairs;
        std::vector<Mi50RoutedPair> flat_sorted;
        std::vector<Mi50RoutedPair> sub_pairs;
        std::vector<RocblasPrefillEngine::ExpertBucketDesc> rb_descs;
        h_act.reserve(256u);
        h_off.reserve(257u);
        h_sorted.reserve(kMaxScratchPairs);
        h_rb_pairs.reserve(size_t(kMaxChunkM) * kHlut4OffloadMaxTopk);
        flat_sorted.resize(size_t(kMaxChunkM) * kHlut4OffloadMaxTopk);
        sub_pairs.reserve(size_t(kMaxChunkM) * kHlut4OffloadMaxTopk);
        rb_descs.reserve(256u);

        while (!stop_worker_.load(std::memory_order_acquire)) {
            if (h_mtp_ring_ != nullptr) {
                Hlut4OffloadSlot* mslot = &h_mtp_ring_[(next_mtp - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
                if (static_cast<int32_t>(__atomic_load_n(&mslot->ready_seq, __ATOMIC_ACQUIRE) - next_mtp) >= 0) {
                    process_fast_slot(mslot, next_mtp, 0u);
                    ++next_mtp;
                    continue;
                }
            }

            Hlut4OffloadSlot* bslot = &h_bb_ring_[(next_bb - 1u) & uint32_t(kHlut4OffloadRingSlots - 1u)];
            if (static_cast<int32_t>(__atomic_load_n(&bslot->ready_seq, __ATOMIC_ACQUIRE) - next_bb) >= 0) {
                process_fast_slot(bslot, next_bb, kHlut4OffloadRingSlots * 16u);
                ++next_bb;
                continue;
            }

            const uint32_t pseq = prefill_req_seq_.load(std::memory_order_acquire);
            if (static_cast<int32_t>(pseq - next_pref) >= 0) {
                const auto t0 = std::chrono::steady_clock::now();
                const int bid       = prefill_block_id_;
                const int M         = prefill_rows_;
                const int n_pairs   = prefill_n_pairs_;
                const bool mtp_sh   = prefill_mtp_sh_;
                const bool x_bf16   = prefill_x_is_bf16_;
                const bool x_int8   = prefill_x_is_int8_;
                const bool out_bf16 = prefill_out_bf16_;
                const auto& b       = blocks_[size_t(bid)];

                if (prefill_wave_mode_) {
                    // K=2..4 Wave Mode:
                    //   1) Resident experts in <= 2048-row slices -> written into mapped host prefill_wave_out_f32_
                    //   2) Cold SDMA experts streamed STRICTLY ONCE across ALL M_tot tokens -> accumulated directly into prefill_wave_out_f32_!
                    const bool has_res = (n_pairs > 0 && b.n_experts > 0);
                    if (has_res) {
                        for (int r0 = 0; r0 < M; r0 += kMaxChunkM) {
                            const int cur_m = std::min(kMaxChunkM, M - r0);
                            std::memcpy(h_prefill_x_rot_f16_ + size_t(0) * kHidden,
                                        prefill_wave_x_bf16_ + size_t(r0) * kHidden,
                                        size_t(cur_m) * kHidden * sizeof(uint16_t));
                            sub_pairs.clear();
                            const size_t max_sub_pairs = size_t(cur_m) * size_t(kHlut4OffloadMaxTopk);
                            for (int i = 0; i < n_pairs; ++i) {
                                const auto& pr = prefill_wave_local_pairs_[size_t(i)];
                                if (pr.row >= r0 && pr.row < r0 + cur_m && sub_pairs.size() < max_sub_pairs) {
                                    Mi50RoutedPair adj = pr;
                                    adj.row -= r0;
                                    sub_pairs.push_back(adj);
                                }
                            }
                            if (sub_pairs.empty()) {
                                std::memset(prefill_wave_out_f32_ + size_t(r0) * kHidden, 0,
                                            size_t(cur_m) * kHidden * sizeof(float));
                                continue;
                            }
                            // Upload slice X directly from prefill_wave_x_bf16_ + r0 via h_prefill_x_rot_f16_[0..cur_m)
                            check_hip(hipMemcpyAsync(d_x_rot_f16_, h_prefill_x_rot_f16_,
                                                     size_t(cur_m) * kHidden * sizeof(uint16_t),
                                                     hipMemcpyHostToDevice, stream_), "cp wave_x_res");
                            check_hip(hipMemsetAsync(d_out_f32_, 0, size_t(cur_m) * kHidden * sizeof(float), stream_), "zero wave_res");
                            // Reuse process_prefill_subchunk resident logic by running sparse tail + rb_prefill_
                            const int ne_lim = std::min(b.n_experts, 256);
                            std::array<int, 256> counts{};
                            std::array<int, 257> offsets{};
                            std::array<int, 256> cursors{};
                            for (const auto& pr : sub_pairs) {
                                if (pr.expert >= 0 && pr.expert < ne_lim && pr.weight != 0.0f) ++counts[size_t(pr.expert)];
                            }
                            int total_valid = 0;
                            for (int e = 0; e < ne_lim; ++e) {
                                offsets[size_t(e)] = total_valid;
                                cursors[size_t(e)] = total_valid;
                                total_valid += counts[size_t(e)];
                            }
                            offsets[size_t(ne_lim)] = total_valid;
                            for (const auto& pr : sub_pairs) {
                                if (pr.expert >= 0 && pr.expert < ne_lim && pr.weight != 0.0f) {
                                    flat_sorted[size_t(cursors[size_t(pr.expert)]++)] = pr;
                                }
                            }
                            const bool use_rb = (rb_prefill_.active() && cur_m >= RocblasPrefillEngine::kDefaultDenseThreshM);
                            h_rb_pairs.clear();
                            rb_descs.clear();
                            if (use_rb) {
                                for (int e = 0; e < ne_lim; ++e) {
                                    if (counts[size_t(e)] >= rocblas_expert_thresh_) {
                                        rb_descs.push_back(RocblasPrefillEngine::ExpertBucketDesc{e, 0, counts[size_t(e)]});
                                        counts[size_t(e)] = 0;
                                    }
                                }
                                if (!rb_descs.empty()) {
                                    std::sort(rb_descs.begin(), rb_descs.end(), [](const auto& a, const auto& c) {
                                        return (a.m_e != c.m_e) ? (a.m_e > c.m_e) : (a.eid < c.eid);
                                    });
                                    for (auto& bk : rb_descs) {
                                        bk.p_start = int(h_rb_pairs.size());
                                        const int src0 = offsets[size_t(bk.eid)];
                                        h_rb_pairs.insert(h_rb_pairs.end(), flat_sorted.begin() + src0, flat_sorted.begin() + src0 + bk.m_e);
                                    }
                                }
                            }
                            std::array<int, 256> rem_pos{};
                            for (int e = 0; e < ne_lim; ++e) rem_pos[size_t(e)] = offsets[size_t(e)];
                            int tail_iter = 0;
                            for (int e = 0; e < ne_lim;) {
                                h_act.clear(); h_off.clear(); h_sorted.clear(); h_off.push_back(0);
                                while (e < ne_lim) {
                                    const int rem = counts[size_t(e)];
                                    if (rem <= 0) { ++e; continue; }
                                    if (int(h_sorted.size()) + rem <= kMaxScratchPairs) {
                                        h_act.push_back(e);
                                        const int p0 = rem_pos[size_t(e)];
                                        h_sorted.insert(h_sorted.end(), flat_sorted.begin() + p0, flat_sorted.begin() + p0 + rem);
                                        h_off.push_back(int(h_sorted.size()));
                                        counts[size_t(e)] = 0;
                                        ++e;
                                    } else if (h_sorted.empty()) {
                                        h_act.push_back(e);
                                        const int p0 = rem_pos[size_t(e)];
                                        h_sorted.insert(h_sorted.end(), flat_sorted.begin() + p0, flat_sorted.begin() + p0 + kMaxScratchPairs);
                                        rem_pos[size_t(e)] += kMaxScratchPairs;
                                        counts[size_t(e)] -= kMaxScratchPairs;
                                        h_off.push_back(int(h_sorted.size()));
                                        break;
                                    } else break;
                                }
                                if (!h_sorted.empty()) {
                                    if (tail_iter > 0) (void)hipStreamSynchronize(stream_);
                                    std::memcpy(h_csr_act_, h_act.data(), h_act.size() * sizeof(int32_t));
                                    std::memcpy(h_csr_off_, h_off.data(), h_off.size() * sizeof(int32_t));
                                    std::memcpy(h_csr_pairs_, h_sorted.data(), h_sorted.size() * sizeof(Mi50RoutedPair));
                                    (void)hipMemcpyAsync(d_active_exp_, h_csr_act_, h_act.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                                    (void)hipMemcpyAsync(d_csr_offsets_, h_csr_off_, h_off.size() * sizeof(int32_t), hipMemcpyHostToDevice, stream_);
                                    (void)hipMemcpyAsync(d_pairs_, h_csr_pairs_, h_sorted.size() * sizeof(Mi50RoutedPair), hipMemcpyHostToDevice, stream_);
                                    launch_e8_rans4_moe_grouped(
                                        b.e8_gpu, d_x_rot_f16_, d_active_exp_, d_csr_offsets_, d_pairs_, nullptr,
                                        int(h_act.size()), cur_m, reinterpret_cast<uint16_t*>(d_inter_z_f32_), d_out_f32_,
                                        d_pair_out_f32_, d_row_pair_idx_, d_row_pair_cnt_, stream_);
                                    ++tail_iter;
                                }
                            }
                            if (tail_iter > 0) (void)hipStreamSynchronize(stream_);
                            if (use_rb && !rb_descs.empty()) {
                                launch_w93_bf16_to_f16(d_x_rot_f16_, d_x_rot_f16_, size_t(cur_m) * kHidden, stream_);
                                std::memcpy(h_rb_pairs_pinned_, h_rb_pairs.data(), h_rb_pairs.size() * sizeof(Mi50RoutedPair));
                                (void)hipMemcpyAsync(d_pairs_, h_rb_pairs_pinned_, h_rb_pairs.size() * sizeof(Mi50RoutedPair), hipMemcpyHostToDevice, stream_);
                                rb_prefill_.run_e8_rans4_expert_buckets_batched(
                                    d_x_rot_f16_, d_pairs_, rb_descs.data(), int(rb_descs.size()), kInter,
                                    b.e8_gpu, d_out_f32_, stream_);
                            }
                            (void)hipMemcpyAsync(prefill_wave_out_f32_ + size_t(r0) * kHidden, d_out_f32_,
                                                 size_t(cur_m) * kHidden * sizeof(float), hipMemcpyDeviceToHost, stream_);
                            (void)hipStreamSynchronize(stream_);
                        }
                    } else {
                        std::memset(prefill_wave_out_f32_, 0, size_t(M) * kHidden * sizeof(float));
                    }
                    if (cold_sdma_ready_ && prefill_e8_cold_layer_ != nullptr && prefill_e8_cold_layer_->loaded &&
                        prefill_cold_exps_ != nullptr && prefill_n_cold_exps_ > 0 && prefill_cold_pairs_ != nullptr &&
                        rb_prefill_.active() && b.e8_gpu.active) {
                        void* d_wave_x = nullptr;
                        void* d_wave_y = nullptr;
                        (void)hipHostGetDevicePointer(&d_wave_x, const_cast<uint16_t*>(prefill_wave_x_bf16_), 0);
                        (void)hipHostGetDevicePointer(&d_wave_y, prefill_wave_out_f32_, 0);
                        run_e8_cold_sdma_lds_vgpr_stream(
                            b.e8_gpu, *prefill_e8_cold_layer_,
                            static_cast<const uint16_t*>(d_wave_x), /*x_is_gathered=*/true,
                            /*row0=*/0, /*cur_m=*/M, static_cast<float*>(d_wave_y));
                    }
                } else {
                    for (int r0 = 0; r0 < M; r0 += kMaxChunkM) {
                        const int cur_m = std::min(kMaxChunkM, M - r0);
                        sub_pairs.clear();
                        const size_t max_sub_pairs = size_t(cur_m) * size_t(kHlut4OffloadMaxTopk);
                        for (int i = 0; i < n_pairs; ++i) {
                            const auto& pr = h_prefill_pairs_[i];
                            if (pr.row >= r0 && pr.row < r0 + cur_m && sub_pairs.size() < max_sub_pairs) {
                                Mi50RoutedPair adj = pr;
                                adj.row -= r0;
                                sub_pairs.push_back(adj);
                            }
                        }
                        process_prefill_subchunk(
                            b, r0, cur_m, mtp_sh, x_bf16, x_int8, out_bf16,
                            sub_pairs, h_act, h_off, h_sorted, h_rb_pairs, flat_sorted, rb_descs);
                    }
                }
                (void)hipStreamSynchronize(stream_);
                prefill_done_seq_.store(next_pref, std::memory_order_release);

                const auto dt_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - t0).count());
                stat_dispatches_.fetch_add(1ULL, std::memory_order_relaxed);
                stat_busy_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
                ++next_pref;
                continue;
            }

            _mm_pause();
        }
    }

    static std::mutex& rb_prewarm_mutex() {
        static std::mutex mtx;
        return mtx;
    }

    int dev_id_ = 3;
    int pin_core_ = 24;
    int bb_exp_begin_ = 105;
    int bb_exp_end_ = 126;
    uint64_t hard_cap_bytes_ = 15360ULL * 1024ULL * 1024ULL;
    std::string tag_ = "DSV41_DEV3";
    bool active_ = false;
    bool e8_rans4_mode_ = false;
    bool has_mtp_ = false;
    bool enable_rocblas_prefill_ = true;
    int rocblas_expert_thresh_ = RocblasPrefillEngine::kDefaultExpertThreshM;
    int total_mtp_experts_ = 0;
    int total_backbone_experts_ = 0;
    RocblasPrefillEngine rb_prefill_;

    hipStream_t stream_ = nullptr;
    hipStream_t cold_h2d_stream_ = nullptr;
    hipEvent_t  ev_cold_h2d_[2]{};
    hipEvent_t  ev_cold_comp_[2]{};
    Hlut4Tile32x32* d_cold_w1_[2]{};
    Hlut4Tile32x32* d_cold_w3_[2]{};
    Hlut4Tile32x32* d_cold_w2_[2]{};
    uint8_t*        d_cold_e8_buf_[2]{};
    uint8_t*        h_cold_stage_[2]{};
    int32_t*        h_cold_act_[2]{};
    int32_t*        h_cold_off_[2]{};
    Mi50RoutedPair* h_cold_pairs_[2]{};
    int32_t*        d_cold_act_[2]{};
    int32_t*        d_cold_off_[2]{};
    Mi50RoutedPair* d_cold_pairs_[2]{};
    bool            cold_sdma_ready_ = false;
    int             cold_sdma_batch_e_ = 0;
    float*          d_e8_xa_scratch_ = nullptr;
    float*          d_e8_zb_scratch_ = nullptr;
    const uint8_t*                                 prefill_cold_arena_    = nullptr;
    const Dsv41Ddr4ColdEngine::E8Rans4Ddr4Layer*   prefill_e8_cold_layer_ = nullptr;
    const ColdStreamExpert* prefill_cold_exps_  = nullptr;
    int                     prefill_n_cold_exps_= 0;
    const Mi50RoutedPair*   prefill_cold_pairs_ = nullptr;
    std::vector<ColdStreamExpert> prefill_cold_exps_buf_;
    std::vector<Mi50RoutedPair>   prefill_cold_pairs_buf_;
    std::vector<void*> dev_allocs_;
    std::array<BlockWeightsOffload, kTotalBlocks> blocks_{};

    uint16_t*       d_x_rot_f16_      = nullptr;
    uint16_t*       d_x_scales_f16_   = nullptr;
    uint16_t*       d_x_norm_bf16_    = nullptr;
    uint8_t*        d_fp8_act_        = nullptr;
    uint8_t*        d_fp8_scale_      = nullptr;
    uint16_t*       d_sh_gateup_bf16_ = nullptr;
    float*          d_out_f32_        = nullptr;
    float*          d_inter_z_f32_    = nullptr;
    float*          d_pair_out_f32_   = nullptr;
    int32_t*        d_row_pair_idx_   = nullptr;
    int32_t*        d_row_pair_cnt_   = nullptr;
    Mi50RoutedPair* d_pairs_          = nullptr;
    int32_t*        d_active_exp_     = nullptr;
    int32_t*        d_csr_offsets_    = nullptr;
    int32_t*        d_num_act_        = nullptr;
    uint32_t*       d_publish_sync_   = nullptr;

    Hlut4OffloadSlot* h_mtp_ring_     = nullptr;
    Hlut4OffloadSlot* h_bb_ring_      = nullptr;
    uint32_t          mtp_seq_issued_ = 0u;
    uint32_t          bb_seq_issued_  = 0u;

    uint16_t*       h_prefill_x_rot_f16_    = nullptr;
    int8_t*         h_prefill_x_i8_         = nullptr;
    uint16_t*       h_prefill_x_scales_f16_ = nullptr;
    const int8_t*   prefill_x_i8_src_       = nullptr;
    const uint16_t* prefill_x_scales_src_   = nullptr;
    uint16_t*       h_prefill_x_norm_bf16_  = nullptr;
    Mi50RoutedPair* h_prefill_pairs_        = nullptr;
    Mi50RoutedPair* h_rb_pairs_pinned_      = nullptr;
    int32_t*        h_csr_act_              = nullptr;
    int32_t*        h_csr_off_              = nullptr;
    Mi50RoutedPair* h_csr_pairs_            = nullptr;
    float*          h_prefill_y_out_f32_    = nullptr;
    uint16_t*       h_prefill_y_out_bf16_   = nullptr;
    int             prefill_block_id_       = 0;
    int             prefill_rows_           = 0;
    int             prefill_n_pairs_        = 0;
    bool            prefill_mtp_sh_         = false;
    bool            prefill_x_is_bf16_      = false;
    bool            prefill_x_is_int8_      = false;
    bool            prefill_out_bf16_       = false;
    bool            prefill_wave_mode_      = false;
    const uint16_t* prefill_wave_x_bf16_    = nullptr;
    float*          prefill_wave_out_f32_   = nullptr;
    std::vector<Mi50RoutedPair> prefill_wave_local_pairs_;
    std::atomic<uint32_t> prefill_req_seq_{0u};
    std::atomic<uint32_t> prefill_done_seq_{0u};

    std::atomic<bool> stop_worker_{false};
    std::thread worker_;
    std::atomic<uint64_t> stat_dispatches_{0ULL};
    std::atomic<uint64_t> stat_busy_ns_{0ULL};
};

}  // namespace dsv41
