#pragma once
// SPDX-License-Identifier: Apache-2.0
// Wave 11 Prefill Support Kernels: Zero-Scratch gfx906 FP8/BF16/FP16 Conversion,
// Gather, Fused SwiGLU10+WHT128, INT8 Wire & Scatter Kernels (100% WHT128-HLUT4 stack;
// zero HLUT2/HLUT3 kernels, ScratchSize == 0, 0 SGPR/VGPR spills, 0 PCIe RMW atomics).

#include "dsv41_mi50_kernels.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace dsv41 {

// Unpack FP8 E4M3 + UE8M0_32 matrix [N, K] -> row-major FP16 [N, K] (clamped safely to FP16 finite range).
// per_row_scale == true  : scale is [N, K/32] (activations)
// per_row_scale == false : scale is [N/32, K/32] (weights)
void launch_w93_unpack_fp8_to_f16(
    const uint8_t* d_fp8,
    const uint8_t* d_ue8m0,
    uint16_t* d_out_f16,
    int N, int K,
    bool per_row_scale,
    hipStream_t stream);

// Convert BF16 [M, K] -> FP16 [M, K] (clamped safely to [-65504, 65504]).
void launch_w93_bf16_to_f16(
    const uint16_t* d_in_bf16,
    uint16_t* d_out_f16,
    size_t n_elems,
    hipStream_t stream);

// Convert FP32 [M, N] -> BF16 [M, N] (RNE).
void launch_w93_f32_to_bf16_rne(
    const float* d_in_f32,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream);

// Gather m_e token activation rows from d_x_rot_f16[M, 5120] -> contiguous d_gather_f16[m_pad, 5120] (zeros r >= m_e).
void launch_w93_gather_rows_f16(
    const uint16_t* d_x_rot_f16,
    const Mi50RoutedPair* d_pairs,
    int p_start, int m_e,
    uint16_t* d_gather_f16,
    hipStream_t stream,
    int m_pad = 0);

// Fused Clamped-SwiGLU10 + WHT128(signs_i) -> FP16:
// Input d_gu_f32 is [m_e, 2 * N_inter] where row r has gate[0..N_inter-1] followed by up[0..N_inter-1].
// Output d_zrot_f16 is [m_e, N_inter] FP16.
void launch_w93_swiglu10_wht128_f32_to_f16(
    const float* d_gu_f32,
    const uint64_t* d_signs_i,
    uint16_t* d_zrot_f16,
    int m_e, int N_inter,
    hipStream_t stream);

// Weighted scatter-accumulate from contiguous d_y_f32[m_e, 5120] -> d_out_accum_f32[pr.row, 5120] (local HBM2 atomicAdd).
void launch_w93_scatter_add_weighted_f32(
    const float* d_y_f32,
    const Mi50RoutedPair* d_pairs,
    int p_start, int m_e,
    float* d_out_accum_f32,
    hipStream_t stream);

// ---- Wave 11 Wire & Epilogue Kernels (all ScratchSize == 0) ----

// Row-wise symmetric INT8 + FP16 row-scale quantization of WHT128-rotated FP16 activations [M, K] (K multiple of 4)
void launch_w94_quant_f16_to_int8_rowwise(
    const uint16_t* d_in_f16,
    int8_t* d_out_i8,
    uint16_t* d_out_scales_f16,
    int M, int K,
    hipStream_t stream);

// Row-wise symmetric INT8 + FP16 row-scale dequantization -> FP16 [M, K] (K multiple of 4)
void launch_w94_dequant_int8_to_f16_rowwise(
    const int8_t* d_in_i8,
    const uint16_t* d_in_scales_f16,
    uint16_t* d_out_f16,
    int M, int K,
    hipStream_t stream);

// In-place add BF16 vector onto FP32 accumulator (used for 2x smaller dev3 -> TP0 BF16 output transfer!)
void launch_w94_add_bf16_to_f32_inplace(
    float* d_dst_f32,
    const uint16_t* d_src_bf16,
    size_t n_elems,
    hipStream_t stream);

// Wave 9.4 Phase C.2 (HHHS FP16-out FP32-compute Tensile kernels):
// Convert FP16 -> BF16 RNE (2x less HBM2 read traffic than F32->BF16)
void launch_w94_f16_to_bf16_rne(
    const uint16_t* d_in_f16,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream);

// Wave 10 Phase C.1: Vectorized FP16 -> FP32 (used for HHHS FP8 GEMMs targeting F32 accumulators like sh_w2)
void launch_w10_f16_to_f32(
    const uint16_t* d_in_f16,
    float* d_out_f32,
    size_t n_elems,
    hipStream_t stream);

// Wave 10 Phase C: Single-pass fused FP32 + up to 3 optional BF16 offload streams (dev3 + dev4 + P150A) -> BF16 RNE
// Eliminates 3x post-AllReduce P150A hipMemcpyAsync H2D copies and 2x FP32 RMW passes on tp=0!
void launch_w10_add_3bf16_to_f32_and_bf16(
    const float* d_base_f32,
    const uint16_t* d_add0_bf16,
    const uint16_t* d_add1_bf16,
    const uint16_t* d_add2_bf16,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream);

// Fused Clamped-SwiGLU10 + WHT128(signs_i) directly from HHHS FP16 [m_rows, 2*N_inter] -> FP16 [m_rows, N_inter]
void launch_w94_swiglu10_wht128_f16_to_f16(
    const uint16_t* d_gu_f16,
    const uint64_t* d_signs_i,
    uint16_t* d_zrot_f16,
    int m_rows, int N_inter,
    hipStream_t stream);

// Zero-atomic coalesced weighted scatter-add directly from HHHS FP16 [m_e, 5120] -> FP32 [M, 5120]
void launch_w94_scatter_add_weighted_f16(
    const uint16_t* d_y_f16,
    const Mi50RoutedPair* d_pairs,
    int p_start, int m_e,
    float* d_out_accum_f32,
    hipStream_t stream);

// Single-launch batched padded gather for B experts into [B, m_pad, 5120] FP16 (zeros r >= m_e)
void launch_w94_gather_padded_batch_f16(
    const uint16_t* d_x_rot_f16,
    const Mi50RoutedPair* d_pairs,
    const int32_t* d_pstarts,
    const int32_t* d_mes,
    int batch_b, int m_pad,
    uint16_t* d_gather_f16,
    hipStream_t stream);

// ---- Wave 11 Stage C: rocBLAS HHHS Exact SWA + CSA2 Prefill Support Kernels (ScratchSize == 0) ----
void launch_w11_gather_swa_kv_tiles_f16(
    const uint16_t* d_win_kv_ring,
    const uint16_t* d_cur_kv_bf16,
    uint16_t* d_k_tiles_f16,
    uint16_t* d_k_tiles_T_f16,
    int start_pos, int swa_floor, int M,
    hipStream_t stream);

void launch_w11_dequant_comp_kv_f16(
    const uint8_t* d_comp_fp4,
    const uint8_t* d_comp_e4m3,
    const uint8_t* d_ext_comp_fp4,
    const uint8_t* d_ext_comp_e4m3,
    int hot_comp_cap,
    int T_comp,
    uint16_t* d_k_comp_f16,
    uint16_t* d_k_comp_T_f16,
    hipStream_t stream);

void launch_w11_swa_softmax_f32_to_f16(
    const float* d_s_swa_f32,
    const float* d_attn_sink,
    uint16_t* d_p_swa_f16,
    int start_pos, int swa_floor, int M, int h_cnt,
    hipStream_t stream);

void launch_w11_swa_csa2_softmax_f32_to_f16(
    const float* d_s_swa_f32,
    const float* d_s_comp_f32,
    const int32_t* d_comp_idxs,
    const float* d_attn_sink,
    uint16_t* d_p_swa_f16,
    uint16_t* d_p_comp_f16,
    int start_pos, int swa_floor, int q0, int cur_q, int h_cnt, int n_comp, int T_comp,
    hipStream_t stream);

}  // namespace dsv41
