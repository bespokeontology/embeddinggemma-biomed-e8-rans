// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11: Zero-Scratch gfx906 Vega 20 100% Uniform WHT128-HLUT4 Kernels
// (TP3-sharded 32 GiB GPU[0..2] + unsharded 16 GiB GPU[3..4] + rocBLAS FP16 unpack + zero-PCIe-atomic IPC).
// Invariants: ScratchSize == 0, 0 SGPR/VGPR spills, 0 device trig, 0 slc, 0 __HIP_MEMORY_SCOPE_SYSTEM RMW atomics.

#include <hip/hip_runtime.h>
#include <cstdint>

#include "dsv41_mi50_kernels.hpp"
#include "../src/dsv41_hlut4_pack.hpp"

namespace dsv41 {

// Hlut4OffloadSlot & ring constants live in ../src/dsv41_hlut4_pack.hpp (pure C++17, HIP-free)

// Post-noaux_tc in-place remap: d_topk_ids[i] = d_raw_to_rank[d_topk_ids[i]] (preserves exact 8x48 group selection!)
void launch_remap_topk_ids_inplace(
    int32_t* d_topk_ids,
    const int16_t* d_raw_to_rank,
    int total_pairs,
    int num_experts,
    hipStream_t stream);

// Single-expert WHT128-HLUT4 fdot2 GEMV (Gate-1 parity verifier)
void launch_hlut4_gemv_wht128_f16(
    const uint16_t* d_x_rot_f16,      // [M, K] FP16 WHT128-rotated input
    const Hlut4Tile32x32* d_tiles,    // [N/32 * K/32] 528 B tiles
    const float* d_levels8,           // [8] positive Lloyd-Max magnitudes
    float* d_y_f32,                   // [M, N] IEEE FP32
    int M, int N, int K,
    hipStream_t stream);

// Zero-Scratch Grouped-By-Expert v_dot2_f32_f16 (fdot2) 32-bank s_lut256 WHT128-HLUT4
// Fused Gate+Up+SwiGLU10 -> WHT128(signs_i) -> Down (deterministic non-atomic per-pair reduction when
// d_pair_out_f32/d_row_pair_idx/d_row_pair_cnt are supplied; atomicAdd fallback otherwise)
// for BOTH TP3 (n_inter=768) and dev3/dev4 (n_inter=2304).
void launch_hlut4_fdot2_grouped_f16(
    const uint16_t* d_x_rot_f16,
    const int32_t* d_active_experts,
    const int32_t* d_csr_offsets,
    const Mi50RoutedPair* d_sorted_pairs,
    const int32_t* d_num_act_opt,     // optional device count (nullptr => active_experts[ae] < 0 sentinel)
    int max_act,
    int n_experts,
    int n_inter,                      // 768 (TP3) or 2304 (dev3/dev4 unsharded)
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const Hlut4Tile32x32* d_down_tiles,
    const float* d_levels8,
    const uint64_t* d_signs_i,
    uint16_t* d_inter_rot_f16,        // [P_max, n_inter] FP16 scratch
    float* d_out_accum_f32,           // [M, 5120] local HBM2 FP32 accum
    hipStream_t stream,
    float* d_pair_out_f32 = nullptr,  // optional [P_max, 5120] FP32 scratch for deterministic non-atomic reduction
    int32_t* d_row_pair_idx = nullptr,// optional [M_rows, 8] per-row CSR pair indices
    int32_t* d_row_pair_cnt = nullptr,// optional [M_rows] per-row pair counters
    int M_rows = 0);

// Unpack WHT128-HLUT4 projections -> row-major FP16 for rocBLAS HHHS prefill (m_e >= 16)
void launch_hlut4_unpack_expert_f16(
    const Hlut4Tile32x32* d_tiles,
    const float* d_levels8,
    int expert_id, int N, int K,
    uint16_t* d_out_f16,
    hipStream_t stream);

void launch_hlut4_unpack_gateup_f16(
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const float* d_levels8,
    int expert_id, int N_inter, int K,
    uint16_t* d_out_gu_f16,
    hipStream_t stream);

void launch_hlut4_unpack_gateup_batch_f16(
    const Hlut4Tile32x32* d_gate_tiles,
    const Hlut4Tile32x32* d_up_tiles,
    const float* d_levels8,
    const int32_t* d_eids,
    int batch_b, int N_inter, int K,
    uint16_t* d_out_gu_f16,
    hipStream_t stream);

void launch_hlut4_unpack_expert_batch_f16(
    const Hlut4Tile32x32* d_tiles,
    const float* d_levels8,
    const int32_t* d_eids,
    int batch_b, int N, int K,
    uint16_t* d_out_f16,
    hipStream_t stream);

// GPU-side range-filtered CSR builder for [exp_begin, exp_end) (n_exp <= 256)
void launch_hlut4_build_ranged_csr(
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    int32_t* d_active_experts,
    int32_t* d_csr_offsets,
    Mi50RoutedPair* d_sorted_pairs,
    int M, int top_k,
    int exp_begin, int exp_end,
    hipStream_t stream);

// Zero-PCIe-AtomicOp Coherent Host DDR4 IPC Kernels for GPU[3] (c9:00.0) & GPU[4] (04:00.0)
void launch_stage_and_arm_hlut4_single(
    Hlut4OffloadSlot* d_mapped_slot,
    uint32_t* d_local_wg_sync,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint16_t* d_x_rot_f16,
    const uint16_t* d_x_norm_bf16,
    uint32_t block_id,
    int M, int top_k,
    int exp_begin, int exp_end,
    uint32_t include_mtp_shared,
    uint32_t req_seq,
    hipStream_t stream);

void launch_stage_and_arm_hlut4_dual(
    Hlut4OffloadSlot* d_mapped_slot3,
    Hlut4OffloadSlot* d_mapped_slot4,
    uint32_t* d_local_wg_sync,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const uint16_t* d_x_rot_f16,
    uint32_t block_id,
    int M, int top_k,
    int exp3_begin, int exp3_end,
    int exp4_begin, int exp4_end,
    uint32_t req_seq3,
    uint32_t req_seq4,
    hipStream_t stream);

void launch_offload_ingest_and_pack_csr(
    const Hlut4OffloadSlot* d_mapped_slot,
    uint16_t* d_x_rot_f16_dst,
    uint16_t* d_x_norm_bf16_dst,
    int32_t* d_active_exp_out,
    int32_t* d_csr_offsets_out,
    Mi50RoutedPair* d_pairs_out,
    int32_t* d_num_act_out,
    int M, int top_k,
    int exp_begin, int exp_end,
    bool copy_norm_bf16,
    hipStream_t stream);

void launch_offload_publish_f32(
    const float* d_out_f32,
    Hlut4OffloadSlot* d_mapped_slot,
    uint32_t* d_local_wg_sync,
    int M,
    uint32_t done_seq,
    hipStream_t stream);

// Single-pass fused FP32 + up to 4 optional BF16/FP32 offload streams (dev3 + dev4 + P150A + DDR4) -> BF16 RNE
void launch_w11_add_offloads_to_bf16(
    const float* d_base_f32,
    const uint16_t* d_add0_bf16,
    const uint16_t* d_add1_bf16,
    const uint16_t* d_add2_bf16,
    const float*    d_add3_f32,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream);

// Kolmogorov (1974, MATH-DELTA-1..2) Token-0/1-Exact Draft-Tail Hot-Set Coalescer (ScratchSize == 0)
void launch_dsv41_draft_coalesce_top6(
    int32_t* d_topk_ids,
    float*   d_topk_weights,
    int M, int top_k,
    int resident_cutoff,
    float w_thresh,
    hipStream_t stream);

}  // namespace dsv41
