// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11 Stage G.1: Zero-Scratch gfx906 Wave64 8,192 B LDS rANS64 + E8-RANS4 Runtime Kernels.
// Consumes the 8,192 B DMA-aligned Stage G.1 output-head calibration overlay produced by
// tools/stage_g_real_shard_calibrator.cpp (E8-RANS4 shell_norm_sq = 162.0, 32-symbol alphabet,
// 4,096 B slot/freq/cum table, global 64-lane rANS64 stream, BF16 V_struct subspace + w_core).

#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct E8Rans4HeadOverlay {
    std::vector<uint8_t>  slot_to_sym;
    std::vector<uint32_t> freq_cum_packed;
    std::vector<uint32_t> init_states;
    std::vector<uint32_t> lane_offsets;
    std::vector<uint16_t> words;
    std::vector<uint8_t>  scales_u8;
    std::vector<float>    row_max_scales;
    std::vector<uint16_t> col_rms_bf16;
    std::vector<uint16_t> v_struct_bf16;
    std::vector<uint16_t> w_core_bf16;
    uint32_t head_rows = 256u;
    uint32_t d_in = 5120u;
    uint32_t rank = 38u;
    uint32_t radial_div_milli = 0u;
    uint32_t shell_norm_sq = 0u;
    bool loaded = false;
};

struct E8Rans4HeadOverlayGpu {
    uint8_t*  d_slot_to_sym = nullptr;
    uint32_t* d_freq_cum_packed = nullptr;
    uint32_t* d_init_states = nullptr;
    uint32_t* d_lane_offsets = nullptr;
    uint16_t* d_words = nullptr;
    uint8_t*  d_scales_u8 = nullptr;
    float*    d_row_max_scales = nullptr;
    uint16_t* d_col_rms_bf16 = nullptr;
    uint16_t* d_v_struct_bf16 = nullptr;
    uint16_t* d_w_core_bf16 = nullptr;
    uint32_t head_rows = 256u;
    uint32_t d_in = 5120u;
    uint32_t rank = 38u;
    uint32_t shell_norm_sq = 0u;
    size_t words_count = 0u;
    bool active = false;
};

// Fail-closed loader for the 8,192 B DMA-aligned Stage G.1 head overlay.
bool load_e8_rans4_head_overlay(const std::string& path,
                                E8Rans4HeadOverlay& host,
                                std::string& err);

// Upload the overlay tensors to one MI50 (TP0) GPU context.
bool upload_e8_rans4_head_overlay(const E8Rans4HeadOverlay& host,
                                  int device_id,
                                  E8Rans4HeadOverlayGpu& gpu,
                                  std::string& err);

void free_e8_rans4_head_overlay(E8Rans4HeadOverlayGpu& gpu);

// Live zero-scratch gfx906 Wave64 8,192 B LDS rANS64 + E8 GEMV dispatch.
// Writes logits for the overlay-covered head rows [0..head_rows) for rows_out input rows.
void launch_e8_rans4_head_gemv(const E8Rans4HeadOverlayGpu& gpu,
                               const uint16_t* d_x_bf16,
                               float* d_logits,
                               uint32_t rows_out,
                               uint32_t vocab_rows,
                               hipStream_t stream);

// Fast standalone loader + host-reference + GPU-kernel parity self-test.
bool run_e8_rans4_selftest(const std::string& path, std::string& out_msg);

} // namespace dsv41
