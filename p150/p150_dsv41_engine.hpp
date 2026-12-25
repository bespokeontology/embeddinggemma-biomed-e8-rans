// SPDX-License-Identifier: Apache-2.0
#pragma once
// Pure C++20 3x Tenstorrent Blackhole P150A Unified 1x3 FABRIC_1D_RING TP3 WHT128-HLUT4 MoE Engine
// for DeepSeek-V4.1-Flash-1214 (H=5120, I_shard=768, 0.00% zero-padding, 130 experts/layer = 5,200 experts).
// Uses HiFi2+FP32acc (Gate-1 HiFi4 parity) SFPLUTFP32 16-level Lloyd-Max dequant, exact Clamped SwiGLU10 (clamped_silu_glu_tile),
// L1 WHT128, 12 hot L1 shards + L1 partials (340.14 MiB agg L1, 19,392 B bank-0 margin), and 1-hop 1.6 Tbps/edge K_3 Ring (4.8 Tbps).

#include "dsv41_p150_l1.hpp"
#include "dsv41_p150_shm.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace dsv41 {

class P150Dsv41Engine {
public:
    P150Dsv41Engine(
        const std::string& experts_dir,
        const std::string& kernels_dir,
        bool enable_trace = true,
        const std::string& router_perm_path = "",
        uint32_t hot_l1_shards = kP150DefaultHotShards,
        bool x16_relay = true,
        bool use_ring_fabric = true,
        bool e8_rans4_mode = false,
        uint32_t expert_base = DSV41_P150_EXPERT_BASE,
        uint32_t num_experts = DSV41_P150_NUM_EXPERTS);
    ~P150Dsv41Engine();

    P150Dsv41Engine(const P150Dsv41Engine&) = delete;
    P150Dsv41Engine& operator=(const P150Dsv41Engine&) = delete;

    void set_x16_relay(bool enabled) noexcept;
    bool x16_relay_enabled() const noexcept;
    uint32_t active_hot_l1_shards() const noexcept;

    // Loads layer [0..39] directly from `<experts_hlut4_dir>/layer_XX_hlut4.safetensors` into 3x P150A GDDR6.
    bool ensure_layer_loaded(uint32_t layer);

    // Scans layers [0..max_layers-1] and loads all available shards. Returns count of resident layers.
    uint32_t load_available_layers(uint32_t max_layers = 40u);

    uint64_t loaded_layers_mask() const noexcept;
    size_t persistent_l1_bytes_per_card() const noexcept;

    // Executes 100% WHT128-HLUT4 MoE forward for `rows` (1..4096) on `layer` (0..39).
    // Writes TP3-summed BF16 [rows, 5120] into `y_out_bf16` and returns device execution time in ns.
    uint64_t forward_moe(
        uint32_t layer,
        uint32_t rows,
        bool input_is_wht_rotated,
        const int32_t row_slots[][DSV41_P150_MAX_SLOTS],
        const float row_weights[][DSV41_P150_MAX_SLOTS],
        const uint16_t* x_in_bf16,
        uint16_t* y_out_bf16);

    // Gate-1 silicon verification on a loaded layer: M in {1, 6, 8, 256} vs exact CPU FP64/FP32 WHT128-HLUT4
    // SwiGLU10 reference (requires min_cos >= 0.99995 + row0 bit-exact vs M=1 + 0 non-finite/stale reads).
    bool selfcheck_layer(uint32_t layer = 0u);

    // Stage E Ring-vs-Linear silicon verification across M in {1, 6, 8, 64, 256, 2048}:
    // verifies row0 bit-exact vs M=1, min_cos_vs_fp64 >= 0.99995, optional BF16 output dump, and JSON timing receipt.
    bool bench_ring_delta(uint32_t layer, const std::string& dump_bf16_path, const std::string& json_out_path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace dsv41
