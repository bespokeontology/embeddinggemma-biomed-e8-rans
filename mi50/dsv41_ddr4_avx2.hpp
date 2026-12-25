// SPDX-License-Identifier: Apache-2.0
#pragma once
// Persistent Lock-Free 26-Core Pinned EPYC 7542 AVX2+FMA+F16C DDR4 AnonHugePages Tier-3 Engine
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 4.125 bpw, H=5120, I=2304, SwiGLU10).
// Holds the coldest 4,720 / 15,744 tail experts (118/layer x 40 layers = 80.21 GiB) inside
// 2 MiB AnonHugePages (MAP_PRIVATE | MAP_ANONYMOUS + MADV_HUGEPAGE) and executes concurrently
// behind 5x MI50 + 3x Blackhole P150A across pinned cores {2..23, 28..31} (keeping CCD 6 cores
// 24..27 dedicated to Blackhole P150A /dev/shm IPC). Zero heap allocation in the hot path.

#include "../src/dsv41_hlut4_pack.hpp"
#include "../src/safetensors_mmap.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace dsv41 {

struct Dsv41Ddr4ColdRoute {
    int32_t row = 0;         // token index in [0, M)
    int32_t local_slot = 0;  // index in [0, num_cold_per_layer)
    float   weight = 0.0f;   // scaled router weight (routed_scaling_factor * norm_prob)
};

// Forward-declared coherent host DDR4 slot from dsv41_hlut4_kernels.hpp (GPU[0] -> dev3/dev4/DDR4)
struct Hlut4OffloadSlot;

// Cache-line-aligned coherent pinned DDR4 output slot polled by GPU[0..2] inside
// k_host_ring_finish_f32_{mhc_fused,hc_post} (ZERO CPU syncs across all 40 decode layers!)
struct Dsv41Ddr4FastSlot {
    alignas(64) uint32_t done_seq;
    uint32_t has_output;
    uint32_t pad[14];
    alignas(64) float y_out_f32[64u * 5120u];
};

class Dsv41Ddr4ColdEngine {
public:
    static constexpr int kNumLayers        = 40;
    static constexpr int kHidden           = 5120;
    static constexpr int kInter            = 2304;
    static constexpr int kHiddenTiles      = kHidden / 32;  // 160
    static constexpr int kInterTiles       = kInter / 32;   // 72
    static constexpr int kMaxColdPerLayer  = 384;
    static constexpr int kMaxBatchM        = 8192;
    static constexpr int kMaxRoutes        = 65536;
    static constexpr int kDefaultThreads   = 26;

    Dsv41Ddr4ColdEngine() = default;
    ~Dsv41Ddr4ColdEngine();

    Dsv41Ddr4ColdEngine(const Dsv41Ddr4ColdEngine&) = delete;
    Dsv41Ddr4ColdEngine& operator=(const Dsv41Ddr4ColdEngine&) = delete;

    // Load coldest `cold_eids_per_layer[l]` raw expert IDs for each backbone layer l in [0..39]
    // from `<experts_hlut4_dir>/layer_XX_hlut4.safetensors` into contiguous 2 MiB AnonHugePages DDR4.
    // Default core map: 26 physical EPYC 7542 cores {2..23, 28..31} (keeping 24..27 for P150A IPC).
    bool init(const std::string& experts_hlut4_dir,
              const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
              int num_threads = kDefaultThreads,
              bool use_hugepages = true);

    // Lightweight single-layer init for Gate-0/Gate-1 unit testing on any hlut4 .safetensors file.
    bool init_single_layer_test(const std::string& layer_safetensors_path,
                                int layer_idx,
                                const std::vector<uint16_t>& cold_eids,
                                int num_threads = kDefaultThreads,
                                bool use_hugepages = true);

    // Wave 12 / Stage H2: 100% Native Zero-HLUT4 E8-RANS4 (v2_wave64_fast) DDR4 AVX2 Tier-3 Engine.
    // Loads assigned cold experts directly from `<experts_e8_rans4_dir>/e8_rans4_layer_XX.safetensors`
    // into contiguous 2 MiB AnonHugePages with ZERO WHT128 rotation and ZERO HLUT4 tensors.
    bool init_e8_rans4(const std::string& experts_e8_rans4_dir,
                       const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
                       int num_threads = kDefaultThreads,
                       bool use_hugepages = true);

    bool init_e8_rans4_single_layer_test(const std::string& layer_safetensors_path,
                                         int layer_idx,
                                         const std::vector<uint16_t>& cold_eids,
                                         int num_threads = kDefaultThreads,
                                         bool use_hugepages = true);

    bool e8_rans4_mode() const noexcept { return e8_rans4_mode_; }

    // Non-blocking submit for backbone layer `layer_idx` (0..39).
    // x_rot_h_f32: [M, 5120] already WHT128-rotated with layer's signs_h.
    // y_out_f32:   [M, 5120] caller buffer (zeroed internally before accumulate).
    void submit_async(int layer_idx,
                      const float* x_rot_h_f32,
                      int M,
                      const Dsv41Ddr4ColdRoute* routes,
                      int n_routes,
                      float* y_out_f32);

    // Non-blocking submit taking FP16 rotated input [M, 5120] (converts to FP32 in parallel inside workers!).
    void submit_async_f16(int layer_idx,
                          const uint16_t* x_rot_h_f16,
                          int M,
                          const Dsv41Ddr4ColdRoute* routes,
                          int n_routes,
                          float* y_out_f32);

    // Non-blocking submit taking raw unrotated BF16 input [M, 5120] (for Native Zero-HLUT4 E8-RANS4 mode!).
    // Optional y_out_bf16: [M, 5120] barrier-free disjoint-tile RNE BF16 mirror (2x smaller PCIe H2D!).
    void submit_async_bf16(int layer_idx,
                           const uint16_t* x_bf16,
                           int M,
                           const Dsv41Ddr4ColdRoute* routes,
                           int n_routes,
                           float* y_out_f32,
                           uint16_t* y_out_bf16 = nullptr);

    // Non-blocking submit reading zero-duplicate shared INT8-BLK128 prefill buffer [M, 5120] + [M, 40] FP16 scales!
    void submit_async_int8_blk128(int layer_idx,
                                  const int8_t* x_rot_i8,
                                  const uint16_t* x_scales_f16,
                                  int M,
                                  const Dsv41Ddr4ColdRoute* routes,
                                  int n_routes,
                                  float* y_out_f32);

    double wait_done();

    void compute_sync(int layer_idx,
                      const float* x_rot_h_f32,
                      int M,
                      const Dsv41Ddr4ColdRoute* routes,
                      int n_routes,
                      float* y_out_f32) {
        submit_async(layer_idx, x_rot_h_f32, M, routes, n_routes, y_out_f32);
        (void)wait_done();
    }

    void shutdown();

    // Attach GPU-armed coherent ring watcher for zero-CPU-stall M<=64 decode overlap
    void attach_fast_ring(const Hlut4OffloadSlot* src_ring,
                          Dsv41Ddr4FastSlot* out_ring,
                          int ring_slots,
                          int exp_begin,
                          int exp_end);
    void detach_fast_ring();

    bool active() const noexcept { return active_; }
    int  num_threads() const noexcept { return num_threads_; }
    size_t resident_bytes() const noexcept { return total_arena_bytes_; }
    uint64_t total_expert_evals() const noexcept { return total_evals_.load(std::memory_order_relaxed); }
    int last_unique_groups() const noexcept { return job_num_groups_; }
    int layer_cold_count(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_cold_cnt_[size_t(l)] : 0;
    }
    // Contiguous 1-DMA CA-21S 4.000 bpw D8-Coset per-expert layout inside 2 MiB AnonHugePages layer_arena_[l]
    // (Matches dsv41::e8_cold_layout byte-for-byte; 0 separate coset array, 0 separate out_items vector!)
    static constexpr size_t kE8CCoeffBytes    = size_t(kInter) * 24u * sizeof(uint16_t);
    static constexpr size_t kE8D8WordsBytes   = (size_t(kInter) * size_t(kHidden) / 8u) * sizeof(uint32_t);
    static constexpr size_t kE8ScalesBytes    = (size_t(kInter) * size_t(kHidden)) / 32u;
    static constexpr size_t kE8GuRowMaxBytes  = size_t(kInter) * sizeof(float);
    static constexpr size_t kE8GuColRmsBytes  = size_t(kHidden) * sizeof(uint16_t);
    static constexpr size_t kE8GuOutOffBytes  = ((size_t(kInter) + 1u) * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr size_t kE8GuProjBytes    = kE8D8WordsBytes + kE8ScalesBytes + kE8GuRowMaxBytes +
                                                kE8GuColRmsBytes + kE8GuOutOffBytes;
    static constexpr size_t kE8DnRowMaxBytes  = size_t(kHidden) * sizeof(float);
    static constexpr size_t kE8DnColRmsBytes  = size_t(kInter) * sizeof(uint16_t);
    static constexpr size_t kE8DnOutOffBytes  = ((size_t(kHidden) + 1u) * sizeof(uint32_t) + 63u) & ~63u;
    static constexpr size_t kE8DnProjBytes    = kE8D8WordsBytes + kE8ScalesBytes + kE8DnRowMaxBytes +
                                                kE8DnColRmsBytes + kE8DnOutOffBytes;
    static constexpr size_t kE8OffC1          = 0u;
    static constexpr size_t kE8OffC3          = kE8OffC1 + kE8CCoeffBytes;
    static constexpr size_t kE8OffC2          = kE8OffC3 + kE8CCoeffBytes;
    static constexpr size_t kE8OffW1          = kE8OffC2 + kE8CCoeffBytes;
    static constexpr size_t kE8OffW3          = kE8OffW1 + kE8GuProjBytes;
    static constexpr size_t kE8OffW2          = kE8OffW3 + kE8GuProjBytes;
    static constexpr size_t kE8OffOutBase     = kE8OffW2 + kE8DnProjBytes;
    static constexpr size_t kE8ProjOffD8      = 0u;
    static constexpr size_t kE8ProjOffScales  = kE8ProjOffD8 + kE8D8WordsBytes;
    static constexpr size_t kE8ProjOffRowMax  = kE8ProjOffScales + kE8ScalesBytes;
    static constexpr size_t kE8GuOffColRms    = kE8ProjOffRowMax + kE8GuRowMaxBytes;
    static constexpr size_t kE8GuOffOutOff    = kE8GuOffColRms + kE8GuColRmsBytes;
    static constexpr size_t kE8DnOffColRms    = kE8ProjOffRowMax + kE8DnRowMaxBytes;
    static constexpr size_t kE8DnOffOutOff    = kE8DnOffColRms + kE8DnColRmsBytes;
    static constexpr size_t kE8MaxExpertBytes = 20971520u; // 20.00 MiB SDMA slot cap

    struct E8ColdExpertMeta {
        size_t   arena_off_bytes  = 0u; // 64B-aligned byte offset inside layer_arena_[l]
        size_t   total_bytes      = 0u; // 64B-aligned total contiguous bytes (fixed + w1/w3/w2 outliers)
        uint32_t w1_out_off_bytes = 0u; // byte offset from expert base to w1 out_items
        uint32_t w3_out_off_bytes = 0u; // byte offset from expert base to w3 out_items
        uint32_t w2_out_off_bytes = 0u; // byte offset from expert base to w2 out_items
        uint32_t w1_out_cnt       = 0u;
        uint32_t w3_out_cnt       = 0u;
        uint32_t w2_out_cnt       = 0u;
    };

    struct E8Rans4Ddr4Layer {
        std::vector<float> u_w1_f32; // [5120 * 24]
        std::vector<float> u_w3_f32; // [5120 * 24]
        std::vector<float> u_w2_f32; // [5120 * 24]
        const uint8_t* arena_base = nullptr;
        std::vector<E8ColdExpertMeta> experts; // [cold_cnt]
        size_t total_outlier_bytes = 0u;
        bool loaded = false;
        bool arena_hip_pinned = false;

        const uint8_t* expert_blob(int slot) const noexcept {
            return arena_base + experts[size_t(slot)].arena_off_bytes;
        }
    };

    const uint8_t* layer_arena_ptr(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_[size_t(l)] : nullptr;
    }
    uint8_t* layer_arena_mut_ptr(int l) noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_[size_t(l)] : nullptr;
    }
    size_t layer_arena_bytes(int l) const noexcept {
        return (l >= 0 && l < kNumLayers) ? layer_arena_bytes_[size_t(l)] : 0u;
    }
    const E8Rans4Ddr4Layer* e8_layer_ptr(int l) const noexcept {
        return (e8_rans4_mode_ && l >= 0 && l < kNumLayers && e8_layers_[size_t(l)].loaded)
            ? &e8_layers_[size_t(l)] : nullptr;
    }
    E8Rans4Ddr4Layer* e8_layer_mut_ptr(int l) noexcept {
        return (e8_rans4_mode_ && l >= 0 && l < kNumLayers && e8_layers_[size_t(l)].loaded)
            ? &e8_layers_[size_t(l)] : nullptr;
    }

    // Core AVX2+FMA+F16C WHT128-HLUT4 GEMV (dual-cache-line +0/+64 B prefetch)
    static void avx2_hlut4_gemv_rows(
        const float* x_rot,
        const Hlut4Tile32x32* tiles,
        const float levels8[8],
        int n_tile_begin,
        int n_tile_end,
        int kt,
        float* y_out) noexcept;

    // Fused multi-token (B = 1..4) AVX2+FMA WHT128-HLUT4 GEMM (reads weight tiles ONCE across B tokens!)
    static void avx2_hlut4_gemm_b_rows(
        const float* const* x_ptrs,
        int B,
        const Hlut4Tile32x32* tiles,
        const float levels8[8],
        int n_tile_begin,
        int n_tile_end,
        int kt,
        float* const* y_ptrs) noexcept;

private:
    void start_workers(int num_threads);
    void worker_loop(int tid);
    void execute_job_slice(int tid);
    void execute_job_slice_e8_rans4(int tid);

    struct ExpertSlabPtrs {
        const Hlut4Tile32x32* w1 = nullptr;
        const Hlut4Tile32x32* w3 = nullptr;
        const Hlut4Tile32x32* w2 = nullptr;
    };

    inline ExpertSlabPtrs expert_ptrs(int layer_idx, int local_slot) const noexcept {
        const uint8_t* base = layer_arena_[size_t(layer_idx)] +
                              size_t(local_slot) * kDsv41Hlut4ExpertFullBytes;
        constexpr size_t kProjBytes = kDsv41Hlut4TilesPerProjFull * sizeof(Hlut4Tile32x32);
        return {
            reinterpret_cast<const Hlut4Tile32x32*>(base),
            reinterpret_cast<const Hlut4Tile32x32*>(base + kProjBytes),
            reinterpret_cast<const Hlut4Tile32x32*>(base + 2ULL * kProjBytes)
        };
    }

    bool active_ = false;
    bool e8_rans4_mode_ = false;
    int num_threads_ = 0;
    std::vector<int> pinned_cores_;

    // Native E8-RANS4 metadata & views into layer_arena_ when e8_rans4_mode_ == true
    static constexpr int kMaxPrecompXtildeRows = 512;
    static constexpr int kBmE8Prefill          = 64;
    struct E8PrefillTask {
        int32_t g  = 0;
        int32_t c0 = 0;
        int32_t B  = 0;
    };
    std::array<E8Rans4Ddr4Layer, kNumLayers> e8_layers_{};
    std::vector<float> e8_x_alpha_w1_; // [kMaxBatchM * 24]
    std::vector<float> e8_x_alpha_w3_; // [kMaxBatchM * 24]
    std::vector<float> e8_z_beta_;     // [kMaxRoutes * 24]
    std::vector<float> e8_z_blk_sum8_; // [kMaxRoutes * (kInter / 8)] (fused in Phase 1b!)
    std::vector<float> e8_xt_w1_;      // [kMaxPrecompXtildeRows * kHidden] (decode single-pass prep_x_tilde!)
    std::vector<float> e8_bs_w1_;      // [kMaxPrecompXtildeRows * (kHidden / 8)]
    std::vector<float> e8_xt_w3_;      // [kMaxPrecompXtildeRows * kHidden]
    std::vector<float> e8_bs_w3_;      // [kMaxPrecompXtildeRows * (kHidden / 8)]
    std::vector<float> e8_thr_xt_;     // [num_threads_ * kBmE8Prefill * kHidden] (prefill per-thread scratch)
    std::vector<float> e8_thr_bs_;     // [num_threads_ * kBmE8Prefill * (kHidden / 8)]
    std::vector<E8PrefillTask> e8_p1_tasks_;
    std::vector<int32_t> job_uniq_rows_;
    std::vector<uint8_t> job_row_seen_;
    bool job_use_uniq_rows_ = false;

    // Contiguous 2 MiB AnonHugePages slabs per layer: [cold_cnt, 3 * 11520 * 528 B]
    std::array<void*,    kNumLayers> layer_mmap_raw_{};
    std::array<size_t,   kNumLayers> layer_mmap_len_{};
    std::array<uint8_t*, kNumLayers> layer_arena_{};
    std::array<size_t,   kNumLayers> layer_arena_bytes_{};
    std::array<int,      kNumLayers> layer_cold_cnt_{};
    std::array<std::vector<uint64_t>, kNumLayers> signs_i_{};
    size_t total_arena_bytes_ = 0;
    float levels8_[8]{};

    struct UniqueColdGroup {
        int32_t local_slot = 0;
        int32_t count = 0;
        int32_t z_off = 0;
        int32_t rows[kMaxBatchM];
        float   weights[kMaxBatchM];
    };

    int job_layer_ = 0;
    int job_M_ = 0;
    int job_input_mode_ = 0; // 0=FP32, 1=FP16, 2=INT8_BLK128
    const float* job_x_rot_f32_ = nullptr;
    const uint16_t* job_x_rot_f16_ = nullptr;
    const int8_t* job_x_rot_i8_ = nullptr;
    const uint16_t* job_x_scales_f16_ = nullptr;
    float* job_y_out_ = nullptr;
    uint16_t* job_y_out_bf16_ = nullptr;
    int job_num_groups_ = 0;
    std::vector<UniqueColdGroup> job_groups_;
    std::vector<float> x_conv_f32_;     // [kMaxBatchM * kHidden]
    std::vector<float> z_rot_buf_;      // [kMaxRoutes * kInter]
    std::vector<float> y_group_buf_;    // [kMaxRoutes * kHidden]

    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<int>      phase0_done_{0};
    std::atomic<int>      phase1_cursor_{0};
    std::atomic<int>      phase1_done_{0};
    std::atomic<int>      phase2_cursor_{0};
    std::atomic<int>      phase2_done_{0};
    std::atomic<bool>     stop_flag_{false};
    std::atomic<uint64_t> total_evals_{0};
    std::atomic<uint64_t> fast_ring_dispatches_{0};
    std::atomic<uint64_t> fast_ring_hits_{0};
    std::atomic<const Hlut4OffloadSlot*> fast_src_ring_{nullptr};
    Dsv41Ddr4FastSlot* fast_out_ring_ = nullptr;
    int fast_ring_slots_ = 0;
    int fast_exp_begin_ = 266;
    int fast_exp_end_ = 384;
    uint32_t fast_next_seq_ = 1u;
    std::vector<std::thread> threads_;
    double last_us_ = 0.0;
    int64_t submit_t0_ns_ = 0;
    std::atomic<int64_t> phase2_end_ns_{0};
};

}  // namespace dsv41
