// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 12 / Stage H2: Zero-Scratch gfx906 4-Wave (256-Thread) Native 4-Bit E8-RANS4 MoE Kernels (v2_wave64_fast).
// Consumes the Wave64 lane-block TP3-zero-split e8_rans4_layer_XX.safetensors format
// (hlut4_tensors_loaded == 0, wht128_tensors_loaded == 0, ScratchSize == 0, 0 atomicAdd, 0 loop barriers):
//   - w1/w3 [2304 x 5120]: chunk_rows = 2  (384 Wave64s = 96 4-wave WGs/MI50 on TP3; 20 8D-blocks/lane)
//   - w2    [5120 x 2304]: chunk_rows = 16, col_tiles = 3 (320 Wave64s = 80 4-wave WGs/MI50 on TP3; 24 8D-blocks/lane)
//   - Lane-local 8-symbol E8 reconstruction (0 __shfl_xor parity!), coalesced [wstep * 64 + lane] GPU refills,
//     shared 4,992 B LDS per 4-wave WG (up to 8 WGs/CU = 32 Wave64s/CU!).

#include "dsv41_mi50_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace dsv41 {

struct E8Rans4ProjGpu {
    uint16_t* d_u_layer_bf16       = nullptr; // [5120, 24] BF16 (shared across layer)
    uint16_t* d_c_coeff_bf16       = nullptr; // [n_exp, n_inter_local, 24] BF16
    uint16_t* d_col_rms_bf16       = nullptr; // [n_exp, cols_local] BF16
    float*    d_row_max_scales     = nullptr; // [n_exp, rows_local] F32
    uint8_t*  d_scales_u8          = nullptr; // [n_exp, rows_local, cols_local/32] U8
    // CA-21S: 0-ULP load-time fixed-stride D8-coset bitpack (4.000 bpw coalesced Wave64 uint32_t + 0.814% CSR outliers)
    uint32_t* d_d8_words           = nullptr; // [n_exp * chunks_per_exp * steps_per_lane * 64] U32
    uint32_t* d_out_off            = nullptr; // [n_exp * rows_local + 1] U32 per-row sparse outlier CSR offsets
    uint16_t* d_out_items          = nullptr; // [total_outliers] U16: (code3 << 13) | col13 (exact even delta in +-2..8)
    uint32_t  steps_per_lane       = 0U;      // 20 (w1/w3) or 24 (w2)
    uint32_t  total_outliers       = 0U;
    int n_experts = 0;
    int rows_local = 0;
    int cols_local = 0;
    int chunk_rows = 2;
    int col_tiles_local = 1;
    int chunks_per_exp = 0;
    size_t gpu_bytes = 0;
};

struct E8Rans4LayerGpu {
    E8Rans4ProjGpu w1;
    E8Rans4ProjGpu w3;
    E8Rans4ProjGpu w2;
    float* d_xa_scratch = nullptr; // [4096, 24] F32 precomputed x_alpha scratch (384 KiB)
    float* d_zb_scratch = nullptr; // [4096, 24] F32 precomputed z_beta scratch (384 KiB)
    bool   owns_scratch = true;
    int n_experts = 0;
    int n_inter_local = 0;   // 768 (TP3) or 2304 (dev3/dev4)
    int tp_rank = -1;        // 0, 1, 2 for TP3; -1 for unsharded dev3/dev4
    size_t total_gpu_bytes = 0;
    bool active = false;
};

bool load_e8_rans4_layer_to_gpu(
    const std::string& safetensors_path,
    const std::vector<uint16_t>& raw_eids,
    int device_id,
    int tp_rank,
    E8Rans4LayerGpu& out_gpu,
    std::string& err,
    float* shared_xa_scratch = nullptr,
    float* shared_zb_scratch = nullptr);

void free_e8_rans4_layer_gpu(E8Rans4LayerGpu& gpu, int device_id);

void launch_e8_rans4_moe_grouped(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const int32_t* d_active_experts,
    const int32_t* d_csr_offsets,
    const Mi50RoutedPair* d_sorted_pairs,
    const int32_t* d_num_act_opt,
    int max_act,
    int M,
    uint16_t* d_inter_f16,
    float* d_out_accum_f32,
    float* d_pair_out_f32,
    int32_t* d_row_pair_idx,
    int32_t* d_row_pair_cnt,
    hipStream_t stream);

void launch_e8_rans4_unpack_proj_f16(
    const E8Rans4ProjGpu& proj,
    bool right_basis,
    int local_expert_id,
    uint16_t* d_out_f16,
    hipStream_t stream);

void launch_e8_rans4_unpack_gateup_batch_f16(
    const E8Rans4ProjGpu& w1,
    const E8Rans4ProjGpu& w3,
    const int32_t* d_eids,
    int b_cur,
    uint16_t* d_out_f16,
    hipStream_t stream);

void launch_e8_rans4_unpack_down_batch_f16(
    const E8Rans4ProjGpu& w2,
    const int32_t* d_eids,
    int b_cur,
    uint16_t* d_out_f16,
    hipStream_t stream);

void launch_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* d_x_f16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream);

void launch_e8_rans4_swiglu10_with_lowrank_f16(
    const uint16_t* d_gu_f16,
    const float* d_xa1_f32,
    const float* d_xa3_f32,
    const uint16_t* d_c1_bf16,
    const uint16_t* d_c3_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    uint16_t* d_z_f16,
    hipStream_t stream);

void launch_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* d_z_f16,
    const uint16_t* d_c2_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    float* d_zb_f32,
    hipStream_t stream);

void launch_e8_rans4_scatter_add_with_lowrank_f16(
    const uint16_t* d_y_f16,
    const float* d_zb_f32,
    const uint16_t* d_u2_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int m_e,
    float* d_out_accum_f32,
    hipStream_t stream);

void launch_e8_rans4_scatter_add_with_lowrank_batch_f16(
    const uint16_t* d_y_f16,
    const float* d_zb_f32,
    const uint16_t* d_u2_bf16,
    const Mi50RoutedPair* d_pairs,
    const int32_t* d_pstarts,
    const int32_t* d_mes,
    int b_cur,
    int m_pad,
    float* d_out_accum_f32,
    hipStream_t stream);

// Milestone 2 / Split-SRAM Stage I: Contiguous 1-DMA CA-21S 4.000 bpw D8-Coset Cold-Expert Layout
// Shared between Dsv41Ddr4ColdEngine (2 MiB AnonHugePages) and 5x MI50 LDS+VGPR Fused Cold GEMM.
// Eliminates separate coset arrays (-553 KiB/expert), 24x fragmented DMAs (-> 1 contiguous 18.9 MiB DMA!),
// and 141.6 MiB/expert FP16 weight HBM2 bounce (-> 0 B FP16 weight HBM2 traffic, ScratchSize == 0!).
namespace e8_cold_layout {
inline constexpr size_t kHidden         = 5120u;
inline constexpr size_t kInter          = 2304u;
inline constexpr size_t kRank           = 24u;
inline constexpr size_t kCCoeffBytes    = kInter * kRank * sizeof(uint16_t);             //   110,592 B
inline constexpr size_t kD8WordsBytes   = (kInter * kHidden / 8u) * sizeof(uint32_t);    // 5,898,240 B
inline constexpr size_t kScalesBytes    = (kInter * kHidden) / 32u;                      //   368,640 B
inline constexpr size_t kGuRowMaxBytes  = kInter * sizeof(float);                        //     9,216 B
inline constexpr size_t kGuColRmsBytes  = kHidden * sizeof(uint16_t);                    //    10,240 B
inline constexpr size_t kGuOutOffBytes  = ((kInter + 1u) * sizeof(uint32_t) + 63u) & ~63u;  // 9,280 B
inline constexpr size_t kGuProjBytes    = kD8WordsBytes + kScalesBytes + kGuRowMaxBytes +
                                          kGuColRmsBytes + kGuOutOffBytes;               // 6,295,616 B
inline constexpr size_t kDnRowMaxBytes  = kHidden * sizeof(float);                       //    20,480 B
inline constexpr size_t kDnColRmsBytes  = kInter * sizeof(uint16_t);                     //     4,608 B
inline constexpr size_t kDnOutOffBytes  = ((kHidden + 1u) * sizeof(uint32_t) + 63u) & ~63u; // 20,544 B
inline constexpr size_t kDnProjBytes    = kD8WordsBytes + kScalesBytes + kDnRowMaxBytes +
                                          kDnColRmsBytes + kDnOutOffBytes;               // 6,312,512 B
inline constexpr size_t kOffC1          = 0u;
inline constexpr size_t kOffC3          = kOffC1 + kCCoeffBytes;                         //   110,592 B
inline constexpr size_t kOffC2          = kOffC3 + kCCoeffBytes;                         //   221,184 B
inline constexpr size_t kOffW1          = kOffC2 + kCCoeffBytes;                         //   331,776 B
inline constexpr size_t kOffW3          = kOffW1 + kGuProjBytes;                         // 6,627,392 B
inline constexpr size_t kOffW2          = kOffW3 + kGuProjBytes;                         // 12,923,008 B
inline constexpr size_t kOffOutBase     = kOffW2 + kDnProjBytes;                         // 19,235,520 B
inline constexpr size_t kProjOffD8      = 0u;
inline constexpr size_t kProjOffScales  = kProjOffD8 + kD8WordsBytes;
inline constexpr size_t kProjOffRowMax  = kProjOffScales + kScalesBytes;
inline constexpr size_t kGuOffColRms    = kProjOffRowMax + kGuRowMaxBytes;
inline constexpr size_t kGuOffOutOff    = kGuOffColRms + kGuColRmsBytes;
inline constexpr size_t kDnOffColRms    = kProjOffRowMax + kDnRowMaxBytes;
inline constexpr size_t kDnOffOutOff    = kDnOffColRms + kDnColRmsBytes;
inline constexpr size_t kMaxExpertBytes = 20971520u; // 20.00 MiB cap (>3.0x mean outlier headroom)
} // namespace e8_cold_layout

struct E8ColdExpertDevice {
    const uint8_t* d_blob     = nullptr; // 1-DMA contiguous expert blob in HBM2
    uint32_t w1_out_off_bytes = 0u;      // byte offset inside d_blob to w1 CSR out_items
    uint32_t w3_out_off_bytes = 0u;      // byte offset inside d_blob to w3 CSR out_items
    uint32_t w2_out_off_bytes = 0u;      // byte offset inside d_blob to w2 CSR out_items
};

// Split-SRAM Stage I: Zero-Padding Grouped Resident E8-RANS4 M-Tile Descriptor (8 B aligned)
struct E8GroupedTileDesc {
    uint16_t eid;      // local expert id [0 .. n_experts)
    uint16_t m_cnt;    // valid routed pairs in this tile [1 .. 32]
    int32_t  p_start;  // starting pair index in d_sorted_pairs (and compact intermediate buffers)
};

// Split-SRAM Zero-Bounce Grouped Resident E8-RANS4 MoE (LDS+VGPR v_dot2_f32_f16, 0 FP16 weight bounce, 0 padding, 0 atomicAdd!)
void launch_e8_rans4_res_grouped_lds_vgpr_moe(
    const E8Rans4LayerGpu& layer,
    const uint16_t* d_x_bf16,
    const float* d_xa1_opt,
    const float* d_xa3_opt,
    const E8GroupedTileDesc* d_tiles,
    int n_tiles,
    const Mi50RoutedPair* d_sorted_pairs,
    int n_pairs,
    int M,
    uint16_t* d_scratch_gu_f16,
    uint16_t* d_scratch_z_f16,
    float*    d_scratch_zb_f32,
    float*    d_pair_out_f32,
    const int32_t* d_row_pair_idx,
    const int32_t* d_row_pair_cnt,
    float* d_out_accum_f32,
    hipStream_t stream,
    hipEvent_t* ev_sub7 = nullptr);

void launch_e8_rans4_precompute_x_alpha_gu_bf16(
    const uint16_t* d_x_bf16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream);

void launch_e8_gather_rows_bf16(
    const uint16_t* d_x_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int cur_m,
    uint16_t* d_out_bf16,
    hipStream_t stream);

// Split-SRAM Zero-HBM2-Bounce LDS + VGPR Fused Cold-Expert GEMM (v_dot2_f32_f16, ScratchSize == 0, 0 atomicAdd)
void launch_e8_cold_sdma_fused_lds_vgpr_moe(
    const E8ColdExpertDevice& exp_dev,
    const uint16_t* d_x_bf16,
    const float* d_xa1_opt,
    const float* d_xa3_opt,
    bool x_is_gathered,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int m_e,
    const E8Rans4LayerGpu& layer_shared,
    uint16_t* d_scratch_gu_f16,
    uint16_t* d_scratch_z_f16,
    uint16_t* d_scratch_x_bf16,
    int max_step_m,
    float* d_out_accum_f32,
    hipStream_t stream);

// Legacy Milestone 2 descriptor kept for backward compatibility with existing unit tests
struct E8ColdSdmaProjDevice {
    const uint8_t*  d_nib4      = nullptr;
    const uint8_t*  d_scales_u8 = nullptr;
    const uint8_t*  d_coset     = nullptr;
    const float*    d_row_max   = nullptr;
    const uint16_t* d_col_rms   = nullptr;
    const uint32_t* d_out_off   = nullptr;
    const uint16_t* d_out_items = nullptr;
    uint32_t out_base_off       = 0u;
    uint32_t out_count          = 0u;
    int rows                    = 0;
    int cols                    = 0;
    int n_halves                = 1;
    int half_cols               = 2304;
};

void launch_e8_unpacked_nib4_to_f16(
    const E8ColdSdmaProjDevice& proj,
    uint16_t* d_out_f16,
    hipStream_t stream);

} // namespace dsv41
