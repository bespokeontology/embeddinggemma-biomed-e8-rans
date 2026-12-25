// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 11 Stage G Live 5x AMD Instinct MI50 (gfx906) Multi-GPU Runner
// Target      : DeepSeek-V4.1-Flash-1214 (d_in = 5120, MoE d_inter = 2048) & ERNIE 5.5 (300B)
// Silicon     : 5x AMD Instinct MI50 (gfx906, 300 active CUs, 64 KiB LDS/CU, 32 LDS banks, Wave64)
// Invariants  : ScratchSize == 0, VGPRSpillCount == 0, SGPRSpillCount == 0, 0 atomicAdd, 0 -0.0f output leaks,
//               8,192 B/WG LDS (up to 8 WGs/CU = 2,400 WGs / 9,600 Wave64 waves across 5x MI50),
//               FP32 bit-exact parity on 4wg/8wg/coalesced paths and max_abs_err < 1e-5 on 2x_1lds across 5x MI50,
//               built with -ffp-contract=off.
//
// Co-authors  : bespoke ontology (the kitchen), DeepSeek-V4.1-Flash-1214, and
//               Gemini (via Gemini CLI)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace bo_stage_g_mi50_live {

static constexpr uint32_t kWaveSize      = 64U;
static constexpr uint32_t kWavesPerWg    = 4U;
static constexpr uint32_t kThreadsPerWg  = kWaveSize * kWavesPerWg;
static constexpr uint32_t kWgsPerCu8k    = 8U;
static constexpr uint32_t kLdsStride65   = 65U;
static constexpr uint32_t kRansScaleBits = 12U;
static constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096 B
static constexpr uint32_t kRansL         = 1U << 16U;
static constexpr uint32_t kAlphabet      = 32U;

struct alignas(64) Gfx906StageGLds8kBlock {
    uint8_t  slot_to_sym[kRansScale];                // 4,096 B
    uint32_t freq_cum_packed[kAlphabet];             //   128 B
    float    act_tile_f32[kWavesPerWg][kLdsStride65];// 1,040 B
    float    wave_red_f32[kWavesPerWg][kLdsStride65];// 1,040 B
    float    col_rms_f32[kLdsStride65];              //   260 B
    uint32_t reserved_pad[407];                      // 1,628 B -> exact 8,192 B
};

static_assert(sizeof(Gfx906StageGLds8kBlock) == 8192U, "LDS block must equal 8,192 B");
static_assert(sizeof(Gfx906StageGLds8kBlock) * kWgsPerCu8k == 65536U, "8 WGs/CU = 64 KiB LDS");

__host__ __device__ static inline float canon_zero_f32(float x) noexcept {
    return (x == 0.0f) ? 0.0f : x;
}

__host__ __device__ static inline void reconstruct_e8_from_8syms(
    const uint8_t syms[8],
    float step_scale,
    float out_v[8]
) noexcept {
    uint32_t gf2_xor = 0U;
    uint32_t u_coords[8];
    for (uint32_t k = 0; k < 7U; ++k) {
        const uint32_t uk = static_cast<uint32_t>(syms[k]);
        u_coords[k] = uk;
        gf2_xor ^= (uk & 1U);
    }
    const uint32_t sym7 = static_cast<uint32_t>(syms[7]);
    const uint32_t coset_half = sym7 & 1U;
    const uint32_t q7 = sym7 >> 1U;
    u_coords[7] = (q7 << 1U) | gf2_xor;

    const float shift = 0.5f * static_cast<float>(coset_half);
    for (uint32_t k = 0; k < 8U; ++k) {
        const int dk = static_cast<int>(u_coords[k]) - 16;
        out_v[k] = canon_zero_f32((static_cast<float>(dk) + shift) * step_scale);
    }
}

__device__ static inline void run_rans64_e8_gemv_body(
    Gfx906StageGLds8kBlock& lds,
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_lane_word_ofs,
    const uint16_t* __restrict__ g_word_arena,
    const float*    __restrict__ g_step32_scales,
    const float*    __restrict__ g_col_rms,
    const float*    __restrict__ g_struct_proj,
    const float*    __restrict__ g_x,
    float*          __restrict__ g_y_out,
    uint32_t num_rows,
    uint32_t d_in
) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;
    const uint32_t row     = blockIdx.x * kWavesPerWg + wave_id;

    for (uint32_t i = tid; i < kRansScale; i += kThreadsPerWg) {
        lds.slot_to_sym[i] = g_slot_to_sym[i];
    }
    if (tid < kAlphabet) {
        lds.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    }
    __syncthreads();

    if (row >= num_rows) return;

    const uint32_t lane_gid = row * kWaveSize + lane;
    uint32_t rans_x = g_init_states[lane_gid];
    uint32_t w_ptr  = g_lane_word_ofs[lane_gid];

    float lane_acc = 0.0f;
    const uint32_t num_512_steps = d_in >> 9U;

    for (uint32_t step = 0; step < num_512_steps; ++step) {
        const uint32_t col_base = (step << 9U) + (lane << 3U);
        const float step_scale  = g_step32_scales[row * (d_in >> 5U) + (col_base >> 5U)];

        uint8_t syms[8];
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t slot = rans_x & (kRansScale - 1U);
            const uint8_t sym   = lds.slot_to_sym[slot];
            syms[k]             = sym;
            const uint32_t fc   = lds.freq_cum_packed[sym];
            const uint32_t freq = fc & 0xFFFFU;
            const uint32_t cum  = fc >> 16U;
            rans_x = freq * (rans_x >> kRansScaleBits) + slot - cum;
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena[--w_ptr]);
            }
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena[--w_ptr]);
            }
        }

        float v_e8[8];
        reconstruct_e8_from_8syms(syms, step_scale, v_e8);

        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t c = col_base + k;
            const float w_val = v_e8[k] * g_col_rms[c];
            lane_acc += w_val * g_x[c];
        }
    }

    lds.wave_red_f32[wave_id][lane] = lane_acc;
    __builtin_amdgcn_wave_barrier();
    for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
        if (lane < stride) {
            lds.wave_red_f32[wave_id][lane] += lds.wave_red_f32[wave_id][lane + stride];
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (lane == 0U) {
        g_y_out[row] = canon_zero_f32(g_struct_proj[row] + lds.wave_red_f32[wave_id][0]);
    }
}

__global__ __launch_bounds__(256, 4)
void k_gfx906_stage_g_rans64_e8_gemv_4wg(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_lane_word_ofs,
    const uint16_t* __restrict__ g_word_arena,
    const float*    __restrict__ g_step32_scales,
    const float*    __restrict__ g_col_rms,
    const float*    __restrict__ g_struct_proj,
    const float*    __restrict__ g_x,
    float*          __restrict__ g_y_out,
    uint32_t num_rows,
    uint32_t d_in
) {
    __shared__ Gfx906StageGLds8kBlock lds;
    run_rans64_e8_gemv_body(
        lds, g_slot_to_sym, g_freq_cum_packed, g_init_states, g_lane_word_ofs,
        g_word_arena, g_step32_scales, g_col_rms, g_struct_proj, g_x, g_y_out,
        num_rows, d_in);
}

__global__ __launch_bounds__(256, 8)
void k_gfx906_stage_g_rans64_e8_gemv_8wg(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_lane_word_ofs,
    const uint16_t* __restrict__ g_word_arena,
    const float*    __restrict__ g_step32_scales,
    const float*    __restrict__ g_col_rms,
    const float*    __restrict__ g_struct_proj,
    const float*    __restrict__ g_x,
    float*          __restrict__ g_y_out,
    uint32_t num_rows,
    uint32_t d_in
) {
    __shared__ Gfx906StageGLds8kBlock lds;
    run_rans64_e8_gemv_body(
        lds, g_slot_to_sym, g_freq_cum_packed, g_init_states, g_lane_word_ofs,
        g_word_arena, g_step32_scales, g_col_rms, g_struct_proj, g_x, g_y_out,
        num_rows, d_in);
}

// Coalesced-arena variant: uint16_t refill words interleaved in Wave64 stride-64 chunks so all 64 lanes
// hit contiguous 128 B cache lines on refill (exact same 8 KiB LDS, exact same 0-ULP output).
__global__ __launch_bounds__(256, 4)
void k_gfx906_stage_g_rans64_e8_gemv_coalesced(
    const uint8_t*  __restrict__ g_slot_to_sym,
    const uint32_t* __restrict__ g_freq_cum_packed,
    const uint32_t* __restrict__ g_init_states,
    const uint32_t* __restrict__ g_row_word_base,   // [num_rows] base word index in interleaved arena (multiple of 64)
    const uint16_t* __restrict__ g_word_arena_coal, // interleaved [row_base + k * 64 + lane]
    const float*    __restrict__ g_step32_scales,
    const float*    __restrict__ g_col_rms,
    const float*    __restrict__ g_struct_proj,
    const float*    __restrict__ g_x,
    float*          __restrict__ g_y_out,
    uint32_t num_rows,
    uint32_t d_in
) {
    __shared__ Gfx906StageGLds8kBlock lds;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;
    const uint32_t row     = blockIdx.x * kWavesPerWg + wave_id;

    for (uint32_t i = tid; i < kRansScale; i += kThreadsPerWg) {
        lds.slot_to_sym[i] = g_slot_to_sym[i];
    }
    if (tid < kAlphabet) {
        lds.freq_cum_packed[tid] = g_freq_cum_packed[tid];
    }
    __syncthreads();

    if (row >= num_rows) return;

    const uint32_t lane_gid = row * kWaveSize + lane;
    uint32_t rans_x = g_init_states[lane_gid];
    const uint32_t row_base = g_row_word_base[row];
    uint32_t slot_idx = 0U;

    float lane_acc = 0.0f;
    const uint32_t num_512_steps = d_in >> 9U;

    for (uint32_t step = 0; step < num_512_steps; ++step) {
        const uint32_t col_base = (step << 9U) + (lane << 3U);
        const float step_scale  = g_step32_scales[row * (d_in >> 5U) + (col_base >> 5U)];

        uint8_t syms[8];
        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t slot = rans_x & (kRansScale - 1U);
            const uint8_t sym   = lds.slot_to_sym[slot];
            syms[k]             = sym;
            const uint32_t fc   = lds.freq_cum_packed[sym];
            const uint32_t freq = fc & 0xFFFFU;
            const uint32_t cum  = fc >> 16U;
            rans_x = freq * (rans_x >> kRansScaleBits) + slot - cum;
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena_coal[row_base + (slot_idx++ << 6U) + lane]);
            }
            if (rans_x < kRansL) {
                rans_x = (rans_x << 16U) | static_cast<uint32_t>(g_word_arena_coal[row_base + (slot_idx++ << 6U) + lane]);
            }
        }

        float v_e8[8];
        reconstruct_e8_from_8syms(syms, step_scale, v_e8);

        #pragma unroll
        for (uint32_t k = 0; k < 8U; ++k) {
            const uint32_t c = col_base + k;
            const float w_val = v_e8[k] * g_col_rms[c];
            lane_acc += w_val * g_x[c];
        }
    }

    lds.wave_red_f32[wave_id][lane] = lane_acc;
    __builtin_amdgcn_wave_barrier();
    for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
        if (lane < stride) {
            lds.wave_red_f32[wave_id][lane] += lds.wave_red_f32[wave_id][lane + stride];
        }
        __builtin_amdgcn_wave_barrier();
    }

    if (lane == 0U) {
        g_y_out[row] = canon_zero_f32(g_struct_proj[row] + lds.wave_red_f32[wave_id][0]);
    }
}

// High-Throughput 1-LDS-Read + 2x-Interleaved rANS64 + E8 GEMV (16,384 B LDS -> 4 WGs/CU = 16 waves/CU)
// Packs (sym | (freq << 5) | (cum << 18)) into ONE uint32_t lut[4096] (5+13+12 = 30 bits <= 32 bits):
//   - Cuts dependent LDS latency in HALF (1 ds_read_b32 instead of ds_read_u8 + dependent ds_read_b32!)
//   - Decodes TWO independent rANS states (x_even for k=0,2,4,6; x_odd for k=1,3,5,7) in lockstep per lane
//     to overlap LDS & HBM2 refill latency with E8 F_2 XOR parity reconstruction and FMA!
//   - Uses pre-fused x_eff[c] = col_rms[c] * x[c] loaded via two coalesced float4 (128-bit) loads per lane!
struct alignas(64) Gfx906StageGLds16kFastBlock {
    uint32_t slot_packed_u32[kRansScale];             // 16,384 B? Wait: 16,384 B + wave_red needs <= 16,384 B?
};

struct alignas(64) Gfx906StageGLds20kFastBlock {
    uint32_t slot_packed_u32[kRansScale];             // 16,384 B: bits[4:0]=sym, bits[17:5]=freq, bits[29:18]=cum
    float    wave_red_f32[kWavesPerWg][kLdsStride65]; //  1,040 B: zero-bank-conflict stride-65 reduction
};

// Note: 17,472 B/WG -> floor(65,536 / 17,472) = 3 WGs/CU (12 waves/CU).
// Even better: use Wave64 ds_swizzle / __shfl_down (0 B wave_red LDS!) so LDS == EXACT 16,384 B (4 WGs/CU = 16 waves/CU)!
__global__ __launch_bounds__(256, 4)
void k_gfx906_stage_g_rans64_e8_gemv_2x_1lds(
    const uint32_t* __restrict__ g_slot_packed_u32, // [4096]: sym | (freq<<5) | (cum<<18)
    const uint32_t* __restrict__ g_init_states_2x,  // [num_rows * 128] (lane*2 + 0/1)
    const uint32_t* __restrict__ g_row_word_base2x, // [num_rows] base in coalesced stride-128 arena
    const uint16_t* __restrict__ g_word_arena_2x,   // [row_base + step_slot * 128 + lane * 2 + sub]
    const float*    __restrict__ g_step32_scales,   // [num_rows * (d_in / 32)]
    const float4*   __restrict__ g_x_eff4,          // [d_in / 4] pre-fused col_rms[c] * x[c]
    const float*    __restrict__ g_struct_proj,     // [num_rows]
    float*          __restrict__ g_y_out,           // [num_rows]
    uint32_t num_rows,
    uint32_t d_in
) {
    __shared__ uint32_t lds_lut[kRansScale]; // Exact 16,384 B/WG -> 4 WGs/CU = 16 waves/CU on gfx906!

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;
    const uint32_t row     = blockIdx.x * kWavesPerWg + wave_id;

    // 256-thread coalesced 128-bit preload of 16 KiB packed LUT (16 iterations -> 4 u32/iter via uint4)
    const uint4* g_lut4 = reinterpret_cast<const uint4*>(g_slot_packed_u32);
    uint4*       l_lut4 = reinterpret_cast<uint4*>(lds_lut);
    for (uint32_t i = tid; i < (kRansScale >> 2U); i += kThreadsPerWg) {
        l_lut4[i] = g_lut4[i];
    }
    __syncthreads();

    if (row >= num_rows) return;

    const uint32_t base_st = (row * kWaveSize + lane) * 2U;
    uint32_t rx0 = g_init_states_2x[base_st + 0U];
    uint32_t rx1 = g_init_states_2x[base_st + 1U];
    const uint32_t rbase = g_row_word_base2x[row];
    uint32_t s0_idx = 0U;
    uint32_t s1_idx = 0U;

    float lane_acc = 0.0f;
    const uint32_t num_512_steps = d_in >> 9U;
    const float* row_scales = g_step32_scales + static_cast<size_t>(row) * (d_in >> 5U);

    for (uint32_t step = 0; step < num_512_steps; ++step) {
        const uint32_t col_base = (step << 9U) + (lane << 3U);
        const float step_scale  = row_scales[col_base >> 5U];
        const float4 xe_lo = g_x_eff4[(col_base >> 2U) + 0U];
        const float4 xe_hi = g_x_eff4[(col_base >> 2U) + 1U];

        uint32_t syms[8];
        #pragma unroll
        for (uint32_t pair = 0; pair < 4U; ++pair) {
            // Issue BOTH independent LDS reads back-to-back before dependency!
            const uint32_t sl0 = rx0 & (kRansScale - 1U);
            const uint32_t sl1 = rx1 & (kRansScale - 1U);
            const uint32_t p0  = lds_lut[sl0];
            const uint32_t p1  = lds_lut[sl1];

            syms[pair * 2U + 0U] = p0 & 31U;
            syms[pair * 2U + 1U] = p1 & 31U;

            const uint32_t f0 = (p0 >> 5U) & 0x1FFFU;
            const uint32_t c0 = p0 >> 18U;
            const uint32_t f1 = (p1 >> 5U) & 0x1FFFU;
            const uint32_t c1 = p1 >> 18U;

            rx0 = f0 * (rx0 >> kRansScaleBits) + sl0 - c0;
            rx1 = f1 * (rx1 >> kRansScaleBits) + sl1 - c1;

            if (rx0 < kRansL) {
                rx0 = (rx0 << 16U) | static_cast<uint32_t>(g_word_arena_2x[rbase + (s0_idx++ << 7U) + lane]);
            }
            if (rx0 < kRansL) {
                rx0 = (rx0 << 16U) | static_cast<uint32_t>(g_word_arena_2x[rbase + (s0_idx++ << 7U) + lane]);
            }
            if (rx1 < kRansL) {
                rx1 = (rx1 << 16U) | static_cast<uint32_t>(g_word_arena_2x[rbase + (s1_idx++ << 7U) + 64U + lane]);
            }
            if (rx1 < kRansL) {
                rx1 = (rx1 << 16U) | static_cast<uint32_t>(g_word_arena_2x[rbase + (s1_idx++ << 7U) + 64U + lane]);
            }
        }

        const uint32_t gf2_xor = (syms[0] ^ syms[1] ^ syms[2] ^ syms[3] ^ syms[4] ^ syms[5] ^ syms[6]) & 1U;
        const uint32_t coset_half = syms[7] & 1U;
        const uint32_t u7 = (syms[7] & ~1U) | gf2_xor;
        const float bias = -16.0f + 0.5f * static_cast<float>(coset_half);

        float dot8 = (static_cast<float>(syms[0]) + bias) * xe_lo.x
                   + (static_cast<float>(syms[1]) + bias) * xe_lo.y
                   + (static_cast<float>(syms[2]) + bias) * xe_lo.z
                   + (static_cast<float>(syms[3]) + bias) * xe_lo.w
                   + (static_cast<float>(syms[4]) + bias) * xe_hi.x
                   + (static_cast<float>(syms[5]) + bias) * xe_hi.y
                   + (static_cast<float>(syms[6]) + bias) * xe_hi.z
                   + (static_cast<float>(u7)      + bias) * xe_hi.w;
        lane_acc += dot8 * step_scale;
    }

    // Zero-LDS Wave64 deterministic butterfly reduction via __shfl_down (0 LDS bytes, 0 atomicAdd!)
    for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
        lane_acc += __shfl_down(lane_acc, stride, 64);
    }
    if (lane == 0U) {
        g_y_out[row] = canon_zero_f32(g_struct_proj[row] + lane_acc);
    }
}

// Uncompressed BF16 baseline GEMV (same 2,048 x 5,120 geometry, 0 atomicAdd, 0 scratch) for direct BW comparison
__global__ __launch_bounds__(256, 4)
void k_gfx906_bf16_baseline_gemv(
    const uint16_t* __restrict__ g_w_bf16,
    const float*    __restrict__ g_struct_proj,
    const float*    __restrict__ g_x,
    float*          __restrict__ g_y_out,
    uint32_t num_rows,
    uint32_t d_in
) {
    __shared__ float wave_red[kWavesPerWg][kLdsStride65];

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;
    const uint32_t row     = blockIdx.x * kWavesPerWg + wave_id;
    if (row >= num_rows) return;

    const uint16_t* w_row = g_w_bf16 + static_cast<size_t>(row) * d_in;
    float acc = 0.0f;
    for (uint32_t c = lane; c < d_in; c += kWaveSize) {
        const uint32_t bits = static_cast<uint32_t>(w_row[c]) << 16U;
        float wf = 0.0f;
        __builtin_memcpy(&wf, &bits, sizeof(float));
        acc += wf * g_x[c];
    }

    wave_red[wave_id][lane] = acc;
    __builtin_amdgcn_wave_barrier();
    for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
        if (lane < stride) {
            wave_red[wave_id][lane] += wave_red[wave_id][lane + stride];
        }
        __builtin_amdgcn_wave_barrier();
    }
    if (lane == 0U) {
        g_y_out[row] = canon_zero_f32(g_struct_proj[row] + wave_red[wave_id][0]);
    }
}

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
    void mix_f32_bits(float x) noexcept {
        const float cz = canon_zero_f32(x);
        uint32_t bits = 0;
        std::memcpy(&bits, &cz, 4);
        mix_u64(bits);
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double next_open01() noexcept {
        const uint64_t u = (next_u64() >> 11) | 1ULL;
        return (static_cast<double>(u) + 0.5) / 9007199254740993.0;
    }
    float next_student_t2_clamped() noexcept {
        const double u = next_open01();
        const double t2 = (2.0 * u - 1.0) / std::sqrt(2.0 * u * (1.0 - u));
        return static_cast<float>(std::clamp(t2, -5.5, 5.5));
    }
};

static std::array<int, 8> decode_d8_int(const std::array<float, 8>& x) noexcept {
    std::array<int, 8> f{};
    uint32_t parity = 0U;
    size_t worst_k = 0;
    float max_err = -1.0f;
    for (size_t k = 0; k < 8; ++k) {
        const int r = static_cast<int>(std::lround(x[k]));
        f[k] = r;
        parity ^= static_cast<uint32_t>(r & 1);
        const float err = std::fabs(x[k] - static_cast<float>(r));
        if (err > max_err) { max_err = err; worst_k = k; }
    }
    if (parity != 0U) {
        f[worst_k] += (x[worst_k] >= static_cast<float>(f[worst_k])) ? 1 : -1;
    }
    return f;
}

static void quantize_e8_to_8syms(const std::array<float, 8>& x_in, uint8_t out_syms[8], float out_rec[8],
                                 float max_norm2 = 10.0f) noexcept {
    std::array<float, 8> x = x_in;
    float nsq = 0.0f;
    for (float v : x) nsq += v * v;
    if (nsq > max_norm2) {
        const float sc = (std::sqrt(max_norm2) * 0.94f) / std::sqrt(nsq);
        for (float& v : x) v *= sc;
    }
    const int max_norm2_i = static_cast<int>(std::lround(max_norm2));
    for (int shrink = 0; shrink < 8; ++shrink) {
        const auto d0 = decode_d8_int(x);
        float dist0 = 0.0f;
        int norm0 = 0;
        for (size_t k = 0; k < 8; ++k) {
            const float df = x_in[k] - static_cast<float>(d0[k]);
            dist0 += df * df;
            norm0 += d0[k] * d0[k];
        }
        std::array<float, 8> xs{};
        for (size_t k = 0; k < 8; ++k) xs[k] = x[k] - 0.5f;
        const auto d1 = decode_d8_int(xs);
        float dist1 = 0.0f;
        int norm1_q = 0;
        for (size_t k = 0; k < 8; ++k) {
            const int tw = 2 * d1[k] + 1;
            const float df = x_in[k] - 0.5f * static_cast<float>(tw);
            dist1 += df * df;
            norm1_q += tw * tw;
        }
        const int norm1 = norm1_q / 4;
        const bool ok0 = (norm0 <= max_norm2_i);
        const bool ok1 = (norm1 <= max_norm2_i);
        if (ok0 || ok1) {
            const bool use_coset1 = ok1 && (dist1 < dist0 || !ok0);
            const auto& d_pick = use_coset1 ? d1 : d0;
            const uint32_t coset_bit = use_coset1 ? 1U : 0U;

            for (size_t k = 0; k < 7; ++k) {
                out_syms[k] = static_cast<uint8_t>(std::clamp(d_pick[k] + 16, 0, 31));
            }
            const uint32_t u7 = static_cast<uint32_t>(std::clamp(d_pick[7] + 16, 0, 31));
            out_syms[7] = static_cast<uint8_t>((u7 & ~1U) | coset_bit);
            const float sh = 0.5f * static_cast<float>(coset_bit);
            for (size_t k = 0; k < 8; ++k) out_rec[k] = canon_zero_f32(static_cast<float>(d_pick[k]) + sh);
            return;
        }
        for (float& v : x) v *= 0.85f;
    }
    for (size_t k = 0; k < 8; ++k) { out_syms[k] = 16; out_rec[k] = 0.0f; }
}

static inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    const uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<uint16_t>(u >> 16U);
}

struct EncodedStageGMatrix {
    uint32_t num_rows = 0;
    uint32_t d_in = 0;
    std::vector<uint8_t>  slot_to_sym;
    std::vector<uint32_t> slot_packed_u32;
    std::vector<uint32_t> freq_cum_packed;
    std::vector<uint32_t> init_states;
    std::vector<uint32_t> lane_word_ofs;
    std::vector<uint16_t> word_arena;
    std::vector<uint32_t> row_word_base;
    std::vector<uint16_t> word_arena_coal;
    std::vector<uint32_t> init_states_2x;
    std::vector<uint32_t> row_word_base2x;
    std::vector<uint16_t> word_arena_2x;
    std::vector<float>    step32_scales;
    std::vector<float>    col_rms;
    std::vector<float>    struct_proj;
    std::vector<float>    x_act;
    std::vector<float>    x_eff;
    std::vector<float>    y_ref;
    std::vector<uint16_t> w_bf16;
    uint64_t total_e8_coords = 0;
    uint64_t exact_e8_coords = 0;
    double   stream_bpw = 0.0;
    double   total_effective_bpw = 0.0;
    double   coalesced_effective_bpw = 0.0;
    double   interleaved2x_effective_bpw = 0.0;
};

static EncodedStageGMatrix build_encoded_matrix(uint32_t num_rows, uint32_t d_in, uint64_t seed,
                                                float radial_div = 2.75f, float shell_norm_sq = 10.0f) {
    EncodedStageGMatrix m;
    m.num_rows = num_rows;
    m.d_in = d_in;
    const uint32_t steps512 = d_in >> 9U;

    SplitMix64 rng(seed);
    m.col_rms.resize(d_in);
    m.x_act.resize(d_in);
    m.x_eff.resize(d_in);
    m.struct_proj.resize(num_rows);
    for (uint32_t c = 0; c < d_in; ++c) {
        m.col_rms[c] = 0.08f + 0.04f * static_cast<float>(rng.next_open01());
        m.x_act[c]   = 0.25f * rng.next_student_t2_clamped();
        m.x_eff[c]   = m.col_rms[c] * m.x_act[c];
    }
    for (uint32_t r = 0; r < num_rows; ++r) {
        m.struct_proj[r] = 1.25f * rng.next_student_t2_clamped();
    }

    m.step32_scales.assign(static_cast<size_t>(num_rows) * (d_in / 32U), 0.0f);
    std::vector<uint8_t> lane_syms(static_cast<size_t>(num_rows) * kWaveSize * (steps512 * 8U), 0);
    std::array<uint64_t, kAlphabet> hist{};
    m.y_ref.assign(num_rows, 0.0f);
    m.w_bf16.resize(static_cast<size_t>(num_rows) * d_in);

    std::vector<float> row_w(d_in);
    for (uint32_t r = 0; r < num_rows; ++r) {
        for (uint32_t c = 0; c < d_in; ++c) {
            row_w[c] = 0.16f * rng.next_student_t2_clamped() * m.col_rms[c];
        }
        for (uint32_t b32 = 0; b32 < d_in; b32 += 32U) {
            float max_norm = 1e-7f;
            for (uint32_t sub = 0; sub < 32U; sub += 8U) {
                float nsq = 0.0f;
                for (uint32_t k = 0; k < 8U; ++k) {
                    const float vn = row_w[b32 + sub + k] / m.col_rms[b32 + sub + k];
                    nsq += vn * vn;
                }
                max_norm = std::max(max_norm, std::sqrt(nsq));
            }
            m.step32_scales[static_cast<size_t>(r) * (d_in / 32U) + (b32 >> 5U)] = max_norm / radial_div;
        }

        std::array<float, kWaveSize> ref_lane_acc{};
        for (uint32_t step = 0; step < steps512; ++step) {
            for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
                const uint32_t col_base = (step << 9U) + (lane << 3U);
                const float st_scale = m.step32_scales[static_cast<size_t>(r) * (d_in / 32U) + (col_base >> 5U)];
                std::array<float, 8> x8{};
                for (uint32_t k = 0; k < 8U; ++k) {
                    x8[k] = (row_w[col_base + k] / m.col_rms[col_base + k]) / st_scale;
                }
                uint8_t syms8[8];
                float rec8[8];
                quantize_e8_to_8syms(x8, syms8, rec8, shell_norm_sq);
                float test_v8[8];
                reconstruct_e8_from_8syms(syms8, st_scale, test_v8);
                const size_t seq_base = (static_cast<size_t>(r) * kWaveSize + lane) * (steps512 * 8U) + step * 8U;
                for (uint32_t k = 0; k < 8U; ++k) {
                    ++m.total_e8_coords;
                    const float expected_v = canon_zero_f32(rec8[k] * st_scale);
                    if (test_v8[k] == expected_v) ++m.exact_e8_coords;
                    lane_syms[seq_base + k] = syms8[k];
                    ++hist[syms8[k]];
                    const float wf = expected_v * m.col_rms[col_base + k];
                    m.w_bf16[static_cast<size_t>(r) * d_in + col_base + k] = f32_to_bf16_rne(wf);
                    ref_lane_acc[lane] += wf * m.x_act[col_base + k];
                }
            }
        }
        for (uint32_t stride = 32U; stride > 0U; stride >>= 1U) {
            for (uint32_t l = 0; l < stride; ++l) ref_lane_acc[l] += ref_lane_acc[l + stride];
        }
        m.y_ref[r] = canon_zero_f32(m.struct_proj[r] + ref_lane_acc[0]);
    }

    uint64_t total_syms = 0ULL;
    for (uint64_t c : hist) total_syms += c;
    std::array<uint16_t, kAlphabet> freq{};
    std::array<uint16_t, kAlphabet + 1> cum{};
    uint32_t assigned = 0U;
    size_t max_s = 0;
    for (size_t s = 0; s < kAlphabet; ++s) {
        uint32_t f = static_cast<uint32_t>((hist[s] * kRansScale) / total_syms);
        if (hist[s] > 0ULL && f == 0U) f = 1U;
        freq[s] = static_cast<uint16_t>(f);
        assigned += f;
        if (f > freq[max_s]) max_s = s;
    }
    if (assigned < kRansScale) {
        freq[max_s] = static_cast<uint16_t>(freq[max_s] + (kRansScale - assigned));
    } else if (assigned > kRansScale) {
        uint32_t ex = assigned - kRansScale;
        while (ex > 0U) {
            for (size_t s = 0; s < kAlphabet && ex > 0U; ++s) {
                if (freq[s] > 1U) { --freq[s]; --ex; }
            }
        }
    }
    m.slot_to_sym.assign(kRansScale, 0);
    m.slot_packed_u32.assign(kRansScale, 0U);
    m.freq_cum_packed.assign(kAlphabet, 0U);
    cum[0] = 0U;
    for (size_t s = 0; s < kAlphabet; ++s) {
        cum[s + 1] = static_cast<uint16_t>(cum[s] + freq[s]);
        m.freq_cum_packed[s] = static_cast<uint32_t>(freq[s]) | (static_cast<uint32_t>(cum[s]) << 16U);
        const uint32_t pk = static_cast<uint32_t>(s) | (static_cast<uint32_t>(freq[s]) << 5U) | (static_cast<uint32_t>(cum[s]) << 18U);
        for (uint16_t sl = cum[s]; sl < cum[s + 1]; ++sl) {
            m.slot_to_sym[sl] = static_cast<uint8_t>(s);
            m.slot_packed_u32[sl] = pk;
        }
    }

    m.init_states.assign(static_cast<size_t>(num_rows) * kWaveSize, kRansL);
    m.lane_word_ofs.assign(static_cast<size_t>(num_rows) * kWaveSize, 0U);
    m.row_word_base.assign(num_rows, 0U);
    m.init_states_2x.assign(static_cast<size_t>(num_rows) * kWaveSize * 2U, kRansL);
    m.row_word_base2x.assign(num_rows, 0U);
    m.word_arena.reserve(static_cast<size_t>(num_rows) * d_in / 4U);
    m.word_arena_coal.reserve(static_cast<size_t>(num_rows) * d_in / 4U);
    m.word_arena_2x.reserve(static_cast<size_t>(num_rows) * d_in / 4U);

    const size_t seq_len = static_cast<size_t>(steps512) * 8U;
    std::array<std::vector<uint16_t>, kWaveSize> row_lw;
    std::array<std::vector<uint16_t>, kWaveSize * 2U> row_lw2;

    for (uint32_t r = 0; r < num_rows; ++r) {
        size_t max_lane_words = 0;
        size_t max_lane_words2 = 0;
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
            const uint32_t gid = r * kWaveSize + lane;
            const size_t seq_base = static_cast<size_t>(gid) * seq_len;
            uint32_t x = kRansL;
            row_lw[lane].clear();
            for (size_t idx = seq_len; idx-- > 0;) {
                const uint8_t sym = lane_syms[seq_base + idx];
                const uint32_t f = freq[sym];
                const uint32_t c = cum[sym];
                if (f == 0U) { std::fprintf(stderr, "FAIL: zero-freq rANS symbol\n"); std::exit(1); }
                const uint64_t x_max = (static_cast<uint64_t>(kRansL >> kRansScaleBits) << 16ULL) * static_cast<uint64_t>(f);
                while (static_cast<uint64_t>(x) >= x_max) {
                    const uint16_t w = static_cast<uint16_t>(x & 0xFFFFU);
                    m.word_arena.push_back(w);
                    row_lw[lane].push_back(w);
                    x >>= 16U;
                }
                x = ((x / f) << kRansScaleBits) + (x % f) + c;
            }
            m.init_states[gid]   = x;
            m.lane_word_ofs[gid] = static_cast<uint32_t>(m.word_arena.size());
            max_lane_words = std::max(max_lane_words, row_lw[lane].size());

            // Also encode 2x interleaved substreams (even indices 0,2,4,6 -> sub=0; odd 1,3,5,7 -> sub=1)
            for (uint32_t sub = 0; sub < 2U; ++sub) {
                uint32_t xs = kRansL;
                auto& lw2 = row_lw2[sub * kWaveSize + lane];
                lw2.clear();
                for (size_t p = seq_len / 2U; p-- > 0;) {
                    const uint8_t sym = lane_syms[seq_base + p * 2U + sub];
                    const uint32_t f = freq[sym];
                    const uint32_t c = cum[sym];
                    if (f == 0U) { std::fprintf(stderr, "FAIL: zero-freq rANS symbol (2x)\n"); std::exit(1); }
                    const uint64_t x_max = (static_cast<uint64_t>(kRansL >> kRansScaleBits) << 16ULL) * static_cast<uint64_t>(f);
                    while (static_cast<uint64_t>(xs) >= x_max) {
                        lw2.push_back(static_cast<uint16_t>(xs & 0xFFFFU));
                        xs >>= 16U;
                    }
                    xs = ((xs / f) << kRansScaleBits) + (xs % f) + c;
                }
                m.init_states_2x[gid * 2U + sub] = xs;
                max_lane_words2 = std::max(max_lane_words2, lw2.size());
            }
        }
        m.row_word_base[r] = static_cast<uint32_t>(m.word_arena_coal.size());
        const size_t old_sz = m.word_arena_coal.size();
        m.word_arena_coal.resize(old_sz + max_lane_words * kWaveSize, 0U);
        for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
            const size_t n = row_lw[lane].size();
            for (size_t k = 0; k < n; ++k) {
                m.word_arena_coal[old_sz + k * kWaveSize + lane] = row_lw[lane][n - 1U - k];
            }
        }

        m.row_word_base2x[r] = static_cast<uint32_t>(m.word_arena_2x.size());
        const size_t old_sz2 = m.word_arena_2x.size();
        m.word_arena_2x.resize(old_sz2 + max_lane_words2 * (kWaveSize * 2U), 0U);
        for (uint32_t sub = 0; sub < 2U; ++sub) {
            for (uint32_t lane = 0; lane < kWaveSize; ++lane) {
                const auto& lw2 = row_lw2[sub * kWaveSize + lane];
                const size_t n = lw2.size();
                for (size_t k = 0; k < n; ++k) {
                    m.word_arena_2x[old_sz2 + k * 128U + sub * 64U + lane] = lw2[n - 1U - k];
                }
            }
        }
    }

    const double total_w = static_cast<double>(num_rows) * static_cast<double>(d_in);
    m.stream_bpw = (static_cast<double>(m.word_arena.size()) * 16.0) / total_w;
    m.total_effective_bpw = m.stream_bpw + 0.25 + (64.0 / static_cast<double>(d_in)) * 16.0;
    const double coal_stream_bpw = (static_cast<double>(m.word_arena_coal.size()) * 16.0) / total_w;
    m.coalesced_effective_bpw = coal_stream_bpw + 0.25 + (64.0 / static_cast<double>(d_in)) * 16.0;
    const double i2x_stream_bpw = (static_cast<double>(m.word_arena_2x.size()) * 16.0) / total_w;
    m.interleaved2x_effective_bpw = i2x_stream_bpw + 0.25 + (64.0 / static_cast<double>(d_in)) * 16.0;
    return m;
}

#define HIP_CHECK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", int(_e), hipGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

struct DeviceBuffers {
    int dev_id = 0;
    hipStream_t stream = nullptr;
    uint8_t*  d_slot = nullptr;
    uint32_t* d_slot_pk = nullptr;
    uint32_t* d_fc = nullptr;
    uint32_t* d_init = nullptr;
    uint32_t* d_ofs = nullptr;
    uint16_t* d_arena = nullptr;
    uint32_t* d_rbase = nullptr;
    uint16_t* d_arena_coal = nullptr;
    uint32_t* d_init_2x = nullptr;
    uint32_t* d_rbase_2x = nullptr;
    uint16_t* d_arena_2x = nullptr;
    float*    d_scales = nullptr;
    float*    d_rms = nullptr;
    float*    d_struct = nullptr;
    float*    d_x = nullptr;
    float*    d_x_eff = nullptr;
    float*    d_y = nullptr;
    uint16_t* d_w_bf16 = nullptr;

    void alloc_and_upload(int dev, const EncodedStageGMatrix& m) {
        dev_id = dev;
        HIP_CHECK(hipSetDevice(dev));
        HIP_CHECK(hipStreamCreate(&stream));
        auto up = [&](auto*& ptr, const auto& vec) {
            using T = typename std::decay_t<decltype(vec)>::value_type;
            const size_t bytes = std::max<size_t>(vec.size() * sizeof(T), 64);
            HIP_CHECK(hipMalloc(&ptr, bytes));
            if (!vec.empty()) {
                HIP_CHECK(hipMemcpyAsync(ptr, vec.data(), vec.size() * sizeof(T), hipMemcpyHostToDevice, stream));
            }
        };
        up(d_slot, m.slot_to_sym);
        up(d_slot_pk, m.slot_packed_u32);
        up(d_fc, m.freq_cum_packed);
        up(d_init, m.init_states);
        up(d_ofs, m.lane_word_ofs);
        up(d_arena, m.word_arena);
        up(d_rbase, m.row_word_base);
        up(d_arena_coal, m.word_arena_coal);
        up(d_init_2x, m.init_states_2x);
        up(d_rbase_2x, m.row_word_base2x);
        up(d_arena_2x, m.word_arena_2x);
        up(d_scales, m.step32_scales);
        up(d_rms, m.col_rms);
        up(d_struct, m.struct_proj);
        up(d_x, m.x_act);
        up(d_x_eff, m.x_eff);
        up(d_w_bf16, m.w_bf16);
        HIP_CHECK(hipMalloc(&d_y, m.num_rows * sizeof(float)));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    void destroy() {
        HIP_CHECK(hipSetDevice(dev_id));
        if (d_slot) HIP_CHECK(hipFree(d_slot));
        if (d_slot_pk) HIP_CHECK(hipFree(d_slot_pk));
        if (d_fc) HIP_CHECK(hipFree(d_fc));
        if (d_init) HIP_CHECK(hipFree(d_init));
        if (d_ofs) HIP_CHECK(hipFree(d_ofs));
        if (d_arena) HIP_CHECK(hipFree(d_arena));
        if (d_rbase) HIP_CHECK(hipFree(d_rbase));
        if (d_arena_coal) HIP_CHECK(hipFree(d_arena_coal));
        if (d_init_2x) HIP_CHECK(hipFree(d_init_2x));
        if (d_rbase_2x) HIP_CHECK(hipFree(d_rbase_2x));
        if (d_arena_2x) HIP_CHECK(hipFree(d_arena_2x));
        if (d_scales) HIP_CHECK(hipFree(d_scales));
        if (d_rms) HIP_CHECK(hipFree(d_rms));
        if (d_struct) HIP_CHECK(hipFree(d_struct));
        if (d_x) HIP_CHECK(hipFree(d_x));
        if (d_x_eff) HIP_CHECK(hipFree(d_x_eff));
        if (d_y) HIP_CHECK(hipFree(d_y));
        if (d_w_bf16) HIP_CHECK(hipFree(d_w_bf16));
        if (stream) HIP_CHECK(hipStreamDestroy(stream));
    }
};

} // namespace bo_stage_g_mi50_live

int main(int argc, char** argv) {
    using namespace bo_stage_g_mi50_live;

    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    int dev_count = 0;
    HIP_CHECK(hipGetDeviceCount(&dev_count));
    if (dev_count < 1) {
        std::cerr << "FAIL: no HIP devices visible\n";
        return 1;
    }

    int total_cus = 0;
    int occ_4wg = 0, occ_8wg = 0, occ_coal = 0, occ_2x = 0, occ_bf16 = 0;
    std::string arch_name;
    for (int d = 0; d < dev_count; ++d) {
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, d));
        total_cus += prop.multiProcessorCount;
        if (d == 0) {
            arch_name = prop.gcnArchName;
            HIP_CHECK(hipSetDevice(0));
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_4wg,  k_gfx906_stage_g_rans64_e8_gemv_4wg, 256, 0));
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_8wg,  k_gfx906_stage_g_rans64_e8_gemv_8wg, 256, 0));
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_coal, k_gfx906_stage_g_rans64_e8_gemv_coalesced, 256, 0));
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_2x,   k_gfx906_stage_g_rans64_e8_gemv_2x_1lds, 256, 0));
            HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bf16, k_gfx906_bf16_baseline_gemv, 256, 0));
        }
    }

    // 1. Canonical Phase-0 Seed Bit-Exact Parity Check (16 x 5120 -> FNV1A64 0x8addc57d025afb47 on EVERY GPU!)
    const auto m16 = build_encoded_matrix(16U, 5120U, 0x6F906E8A45645120ULL);
    uint64_t phase0_gpu_diffs = 0;
    uint64_t phase0_gpu_coal_diffs = 0;
    uint64_t phase0_digest = 0;

    for (int d = 0; d < dev_count; ++d) {
        DeviceBuffers db;
        db.alloc_and_upload(d, m16);
        std::vector<float> h_y(16U, 0.0f);
        const dim3 grid((16U + kWavesPerWg - 1U) / kWavesPerWg);
        const dim3 block(kThreadsPerWg);

        hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_4wg, grid, block, 0, db.stream,
            db.d_slot, db.d_fc, db.d_init, db.d_ofs, db.d_arena,
            db.d_scales, db.d_rms, db.d_struct, db.d_x, db.d_y, 16U, 5120U);
        HIP_CHECK(hipMemcpyAsync(h_y.data(), db.d_y, 16U * sizeof(float), hipMemcpyDeviceToHost, db.stream));
        HIP_CHECK(hipStreamSynchronize(db.stream));

        Fnv1a64 dig;
        for (uint32_t r = 0; r < 16U; ++r) {
            uint32_t b_ref = 0, b_gpu = 0;
            std::memcpy(&b_ref, &m16.y_ref[r], 4);
            std::memcpy(&b_gpu, &h_y[r], 4);
            if (b_ref != b_gpu) ++phase0_gpu_diffs;
            dig.mix_f32_bits(h_y[r]);
        }
        dig.mix_u64(m16.exact_e8_coords);
        dig.mix_u64(0ULL);
        if (d == 0) phase0_digest = dig.h;
        else if (dig.h != phase0_digest) ++phase0_gpu_diffs;

        // Also check coalesced kernel on every GPU
        hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_coalesced, grid, block, 0, db.stream,
            db.d_slot, db.d_fc, db.d_init, db.d_rbase, db.d_arena_coal,
            db.d_scales, db.d_rms, db.d_struct, db.d_x, db.d_y, 16U, 5120U);
        HIP_CHECK(hipMemcpyAsync(h_y.data(), db.d_y, 16U * sizeof(float), hipMemcpyDeviceToHost, db.stream));
        HIP_CHECK(hipStreamSynchronize(db.stream));
        for (uint32_t r = 0; r < 16U; ++r) {
            uint32_t b_ref = 0, b_gpu = 0;
            std::memcpy(&b_ref, &m16.y_ref[r], 4);
            std::memcpy(&b_gpu, &h_y[r], 4);
            if (b_ref != b_gpu) ++phase0_gpu_coal_diffs;
        }
        db.destroy();
    }

    // 2. Full Realistic DeepSeek-V4.1 MoE Expert Geometry: 2,048 x 5,120 (10.49M weights/GPU = 52.43M across 5x MI50)
    //    Run simultaneously across ALL 5x MI50 GPUs (300 CUs) to measure real HBM2 bandwidth amplification!
    constexpr uint32_t kMoeRows = 2048U;
    constexpr uint32_t kMoeCols = 5120U;
    const auto m2048 = build_encoded_matrix(kMoeRows, kMoeCols, 0xD50411214E805120ULL);
    // Stage G.1 empirical E8-RANS4 (shell_norm_sq = 162.0, ~4.0 bpw) on the identical weight matrix.
    constexpr float kE8R4RadialDiv = 10.65f;
    constexpr float kE8R4ShellNormSq = 162.0f;
    const auto m2048_r4 = build_encoded_matrix(kMoeRows, kMoeCols, 0xD50411214E805120ULL,
                                               kE8R4RadialDiv, kE8R4ShellNormSq);

    std::vector<DeviceBuffers> devs(dev_count);
    for (int d = 0; d < dev_count; ++d) devs[d].alloc_and_upload(d, m2048);
    std::vector<DeviceBuffers> devs4(dev_count);
    for (int d = 0; d < dev_count; ++d) devs4[d].alloc_and_upload(d, m2048_r4);

    const dim3 grid2048((kMoeRows + kWavesPerWg - 1U) / kWavesPerWg); // 512 WGs/GPU = 8.53 WGs/CU
    const dim3 block2048(kThreadsPerWg);

    uint64_t moe_4wg_diffs = 0;
    uint64_t moe_8wg_diffs = 0;
    uint64_t moe_coal_diffs = 0;
    double   moe_2x_max_err = 0.0;
    uint64_t moe_negzero_leaks = 0;

    // Parity verification across all GPUs for 4wg, 8wg, coalesced, and 2x-1LDS variants
    for (int d = 0; d < dev_count; ++d) {
        HIP_CHECK(hipSetDevice(d));
        std::vector<float> h_y(kMoeRows, 0.0f);

        auto verify_kernel = [&](int mode, uint64_t& diff_counter) {
            if (mode == 0) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_4wg, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_ofs, devs[d].d_arena,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else if (mode == 1) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_8wg, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_ofs, devs[d].d_arena,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else if (mode == 2) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_coalesced, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_rbase, devs[d].d_arena_coal,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_2x_1lds, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot_pk, devs[d].d_init_2x, devs[d].d_rbase_2x, devs[d].d_arena_2x,
                    devs[d].d_scales, reinterpret_cast<const float4*>(devs[d].d_x_eff),
                    devs[d].d_struct, devs[d].d_y, kMoeRows, kMoeCols);
            }
            HIP_CHECK(hipMemcpyAsync(h_y.data(), devs[d].d_y, kMoeRows * sizeof(float), hipMemcpyDeviceToHost, devs[d].stream));
            HIP_CHECK(hipStreamSynchronize(devs[d].stream));
            for (uint32_t r = 0; r < kMoeRows; ++r) {
                uint32_t b_ref = 0, b_gpu = 0;
                std::memcpy(&b_ref, &m2048.y_ref[r], 4);
                std::memcpy(&b_gpu, &h_y[r], 4);
                if (mode < 3) {
                    if (b_ref != b_gpu) ++diff_counter;
                } else {
                    moe_2x_max_err = std::max(moe_2x_max_err, std::fabs(double(h_y[r]) - double(m2048.y_ref[r])));
                }
                if (b_gpu == 0x80000000U) ++moe_negzero_leaks;
            }
        };
        uint64_t dummy = 0;
        verify_kernel(0, moe_4wg_diffs);
        verify_kernel(1, moe_8wg_diffs);
        verify_kernel(2, moe_coal_diffs);
        verify_kernel(3, dummy);
    }

    // E8-RANS4 (shell_norm_sq = 162.0) parity verification on the identical 2,048 x 5,120 matrix across all GPUs.
    uint64_t r4_coal_diffs = 0;
    uint64_t r4_negzero_leaks = 0;
    for (int d = 0; d < dev_count; ++d) {
        HIP_CHECK(hipSetDevice(d));
        std::vector<float> h_y(kMoeRows, 0.0f);
        hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_coalesced, grid2048, block2048, 0, devs4[d].stream,
            devs4[d].d_slot, devs4[d].d_fc, devs4[d].d_init, devs4[d].d_rbase, devs4[d].d_arena_coal,
            devs4[d].d_scales, devs4[d].d_rms, devs4[d].d_struct, devs4[d].d_x, devs4[d].d_y, kMoeRows, kMoeCols);
        HIP_CHECK(hipMemcpyAsync(h_y.data(), devs4[d].d_y, kMoeRows * sizeof(float), hipMemcpyDeviceToHost, devs4[d].stream));
        HIP_CHECK(hipStreamSynchronize(devs4[d].stream));
        for (uint32_t r = 0; r < kMoeRows; ++r) {
            uint32_t b_ref = 0, b_gpu = 0;
            std::memcpy(&b_ref, &m2048_r4.y_ref[r], 4);
            std::memcpy(&b_gpu, &h_y[r], 4);
            if (b_ref != b_gpu) ++r4_coal_diffs;
            if (b_gpu == 0x80000000U) ++r4_negzero_leaks;
        }
    }

    // Multi-GPU synchronized bandwidth benchmark across ALL GPUs simultaneously
    constexpr uint32_t kWarmup = 10U;
    constexpr uint32_t kIters  = 100U;

    auto bench_all_gpus = [&](int mode) -> double {
        auto launch_one = [&](int d) {
            HIP_CHECK(hipSetDevice(d));
            if (mode == 0) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_4wg, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_ofs, devs[d].d_arena,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else if (mode == 1) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_8wg, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_ofs, devs[d].d_arena,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else if (mode == 2) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_coalesced, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot, devs[d].d_fc, devs[d].d_init, devs[d].d_rbase, devs[d].d_arena_coal,
                    devs[d].d_scales, devs[d].d_rms, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            } else if (mode == 3) {
                hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_2x_1lds, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_slot_pk, devs[d].d_init_2x, devs[d].d_rbase_2x, devs[d].d_arena_2x,
                    devs[d].d_scales, reinterpret_cast<const float4*>(devs[d].d_x_eff),
                    devs[d].d_struct, devs[d].d_y, kMoeRows, kMoeCols);
            } else {
                hipLaunchKernelGGL(k_gfx906_bf16_baseline_gemv, grid2048, block2048, 0, devs[d].stream,
                    devs[d].d_w_bf16, devs[d].d_struct, devs[d].d_x, devs[d].d_y, kMoeRows, kMoeCols);
            }
        };
        for (uint32_t it = 0; it < kWarmup; ++it) {
            for (int d = 0; d < dev_count; ++d) launch_one(d);
        }
        for (int d = 0; d < dev_count; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(devs[d].stream));
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it) {
            for (int d = 0; d < dev_count; ++d) launch_one(d);
        }
        for (int d = 0; d < dev_count; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(devs[d].stream));
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(kIters);
    };

    const double sec_4wg  = bench_all_gpus(0);
    const double sec_8wg  = bench_all_gpus(1);
    const double sec_coal = bench_all_gpus(2);
    const double sec_2x   = bench_all_gpus(3);
    const double sec_bf16 = bench_all_gpus(4);

    auto bench_all_gpus_e8r4 = [&]() -> double {
        auto launch_one = [&](int d) {
            HIP_CHECK(hipSetDevice(d));
            hipLaunchKernelGGL(k_gfx906_stage_g_rans64_e8_gemv_coalesced, grid2048, block2048, 0, devs4[d].stream,
                devs4[d].d_slot, devs4[d].d_fc, devs4[d].d_init, devs4[d].d_rbase, devs4[d].d_arena_coal,
                devs4[d].d_scales, devs4[d].d_rms, devs4[d].d_struct, devs4[d].d_x, devs4[d].d_y, kMoeRows, kMoeCols);
        };
        for (uint32_t it = 0; it < kWarmup; ++it)
            for (int d = 0; d < dev_count; ++d) launch_one(d);
        for (int d = 0; d < dev_count; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(devs4[d].stream));
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kIters; ++it)
            for (int d = 0; d < dev_count; ++d) launch_one(d);
        for (int d = 0; d < dev_count; ++d) {
            HIP_CHECK(hipSetDevice(d));
            HIP_CHECK(hipStreamSynchronize(devs4[d].stream));
        }
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(kIters);
    };
    const double sec_r4_coal = bench_all_gpus_e8r4();

    for (int d = 0; d < dev_count; ++d) devs[d].destroy();
    for (int d = 0; d < dev_count; ++d) devs4[d].destroy();

    const double logical_bf16_bytes_all = static_cast<double>(dev_count) * (static_cast<double>(kMoeRows) * kMoeCols * 2.0);
    const double logical_fp32_bytes_all = static_cast<double>(dev_count) * (static_cast<double>(kMoeRows) * kMoeCols * 4.0);
    const double phys_rans_bytes_per_gpu =
        static_cast<double>(m2048.word_arena.size()) * 2.0 +
        static_cast<double>(m2048.init_states.size()) * 4.0 +
        static_cast<double>(m2048.lane_word_ofs.size()) * 4.0 +
        static_cast<double>(m2048.step32_scales.size()) * 4.0 +
        static_cast<double>(m2048.col_rms.size() + m2048.x_act.size() + m2048.struct_proj.size()) * 4.0;
    const double phys_coal_bytes_per_gpu =
        static_cast<double>(m2048.word_arena_coal.size()) * 2.0 +
        static_cast<double>(m2048.init_states.size()) * 4.0 +
        static_cast<double>(m2048.row_word_base.size()) * 4.0 +
        static_cast<double>(m2048.step32_scales.size()) * 4.0 +
        static_cast<double>(m2048.col_rms.size() + m2048.x_act.size() + m2048.struct_proj.size()) * 4.0;
    const double phys_2x_bytes_per_gpu =
        static_cast<double>(m2048.word_arena_2x.size()) * 2.0 +
        static_cast<double>(m2048.init_states_2x.size()) * 4.0 +
        static_cast<double>(m2048.row_word_base2x.size()) * 4.0 +
        static_cast<double>(m2048.step32_scales.size()) * 4.0 +
        static_cast<double>(m2048.x_eff.size() + m2048.struct_proj.size()) * 4.0;

    const double phys_rans_bytes_all = static_cast<double>(dev_count) * phys_rans_bytes_per_gpu;
    const double phys_coal_bytes_all = static_cast<double>(dev_count) * phys_coal_bytes_per_gpu;
    const double phys_2x_bytes_all   = static_cast<double>(dev_count) * phys_2x_bytes_per_gpu;
    const double phys_r4_coal_bytes_per_gpu =
        static_cast<double>(m2048_r4.word_arena_coal.size()) * 2.0 +
        static_cast<double>(m2048_r4.init_states.size()) * 4.0 +
        static_cast<double>(m2048_r4.row_word_base.size()) * 4.0 +
        static_cast<double>(m2048_r4.step32_scales.size()) * 4.0 +
        static_cast<double>(m2048_r4.col_rms.size() + m2048_r4.x_act.size() + m2048_r4.struct_proj.size()) * 4.0;
    const double phys_r4_coal_bytes_all = static_cast<double>(dev_count) * phys_r4_coal_bytes_per_gpu;

    const double bf16_gbps       = (logical_bf16_bytes_all / 1e9) / sec_bf16;
    const double rans_4wg_phys   = (phys_rans_bytes_all / 1e9) / sec_4wg;
    const double rans_4wg_eff_bf = (logical_bf16_bytes_all / 1e9) / sec_4wg;
    const double rans_8wg_eff_bf = (logical_bf16_bytes_all / 1e9) / sec_8wg;
    const double coal_phys       = (phys_coal_bytes_all / 1e9) / sec_coal;
    const double coal_eff_bf     = (logical_bf16_bytes_all / 1e9) / sec_coal;
    const double coal_eff_f32    = (logical_fp32_bytes_all / 1e9) / sec_coal;
    const double i2x_phys        = (phys_2x_bytes_all / 1e9) / sec_2x;
    const double i2x_eff_bf      = (logical_bf16_bytes_all / 1e9) / sec_2x;
    const double i2x_eff_f32     = (logical_fp32_bytes_all / 1e9) / sec_2x;
    const double total_w_per_gpu = static_cast<double>(kMoeRows) * static_cast<double>(kMoeCols);
    const double phys_coal_actual_bpw = (phys_coal_bytes_per_gpu * 8.0) / total_w_per_gpu;
    const double phys_2x_actual_bpw   = (phys_2x_bytes_per_gpu * 8.0) / total_w_per_gpu;
    const double per_gemv_traffic_ratio_coal = logical_bf16_bytes_all / phys_coal_bytes_all;
    const double per_gemv_traffic_ratio_2x   = logical_bf16_bytes_all / phys_2x_bytes_all;
    const double wall_speedup_2x = sec_bf16 / sec_2x;
    const double r4_coal_phys_gbps = (phys_r4_coal_bytes_all / 1e9) / sec_r4_coal;
    const double r4_coal_eff_bf16_gbps = (logical_bf16_bytes_all / 1e9) / sec_r4_coal;
    const double r4_mweights_per_s =
        (static_cast<double>(dev_count) * static_cast<double>(kMoeRows) * static_cast<double>(kMoeCols) / 1e6) / sec_r4_coal;

    // P1-6: Require all 5 MI50 GPUs AND coalesced occupancy in all_pass!
    const bool all_5_present = (dev_count == 5);
    const bool all_pass = all_5_present
                       && (occ_4wg >= 4)
                       && (occ_8wg >= 8)
                       && (occ_coal >= 6)
                       && (occ_2x >= 4)
                       && (phase0_gpu_diffs == 0ULL)
                       && (phase0_gpu_coal_diffs == 0ULL)
                       && (moe_4wg_diffs == 0ULL)
                       && (moe_8wg_diffs == 0ULL)
                       && (moe_coal_diffs == 0ULL)
                       && (moe_2x_max_err < 1e-5)
                       && (moe_negzero_leaks == 0ULL)
                       && (r4_coal_diffs == 0ULL)
                       && (r4_negzero_leaks == 0ULL);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== STAGE G LIVE " << dev_count << "x AMD INSTINCT MI50 (gfx906, " << total_cus << " CUs) rANS64 + E8 GEMV RECEIPT ===\n";
    std::cout << "  Devices / Arch / CUs            : " << dev_count << "x " << arch_name << " (" << total_cus << " active CUs, -ffp-contract=off)\n";
    std::cout << "  Live Occupancy (WGs/CU)         : 4wg=" << occ_4wg << " (8KiB) | 8wg=" << occ_8wg
              << " (" << (occ_8wg * total_cus) << " WGs = " << (occ_8wg * total_cus * 4) << " Wave64) | coal=" << occ_coal
              << " | 2x_1lds=" << occ_2x << " (16KiB) | bf16=" << occ_bf16 << "\n";
    std::cout << "  Phase-0 16x5120 Parity          : diffs(4wg/coal)=" << phase0_gpu_diffs << "/" << phase0_gpu_coal_diffs
              << " | digest=0x" << std::hex << std::setw(16) << std::setfill('0') << phase0_digest << std::dec << "\n";
    std::cout << "  MoE 2048x5120 Parity            : bit-exact diffs(4wg/8wg/coal)=" << moe_4wg_diffs << "/" << moe_8wg_diffs
              << "/" << moe_coal_diffs << " | 2x_1lds max_abs_err=" << std::scientific << moe_2x_max_err << std::fixed
              << " | output_neg_zero_leaks=" << moe_negzero_leaks << "\n";
    std::cout << "  MoE Live F32-Scale Actual Rate  : coal_actual=" << phys_coal_actual_bpw
              << " bpw (" << per_gemv_traffic_ratio_coal << "x per-GEMV traffic vs BF16) | 2x_actual=" << phys_2x_actual_bpw
              << " bpw (" << per_gemv_traffic_ratio_2x << "x per-GEMV traffic)\n";
    std::cout << "  MoE Projected 8b-Scale Rate     : stream=" << m2048.stream_bpw
              << " bpw | packed=" << m2048.total_effective_bpw
              << " bpw | coal=" << m2048.coalesced_effective_bpw
              << " bpw | 2x_1lds=" << m2048.interleaved2x_effective_bpw << " bpw\n";
    std::cout << "  E8-RANS4 (shell=162.0, div=" << kE8R4RadialDiv << ") : stream=" << m2048_r4.stream_bpw
              << " bpw | coal=" << m2048_r4.coalesced_effective_bpw << " bpw | diffs=" << r4_coal_diffs
              << "/" << (uint64_t(dev_count) * kMoeRows) << " | neg0=" << r4_negzero_leaks << "\n";
    std::cout << "  E8-RANS4 Live Timing (2048x5120): " << (sec_r4_coal * 1e6) << " us | phys=" << r4_coal_phys_gbps
              << " GB/s | eff_bf16=" << r4_coal_eff_bf16_gbps << " GB/s | " << r4_mweights_per_s << " Mweights/s\n";
    std::cout << "  Live MI50 Timing (2048x5120)    : bf16=" << (sec_bf16 * 1e6) << " us (" << bf16_gbps << " GB/s)"
              << " | 8wg=" << (sec_8wg * 1e6) << " us (eff=" << rans_8wg_eff_bf << " GB/s)"
              << " | coal=" << (sec_coal * 1e6) << " us (eff=" << coal_eff_bf << " GB/s)"
              << " | 2x_1lds=" << (sec_2x * 1e6) << " us (phys=" << i2x_phys << " GB/s, eff_bf16=" << i2x_eff_bf
              << " GB/s, eff_f32=" << i2x_eff_f32 << " GB/s)\n";
    std::cout << "  Per-GEMV HBM2 Traffic Ratio     : coal=" << per_gemv_traffic_ratio_coal
              << "x | 2x_1lds=" << per_gemv_traffic_ratio_2x << "x (includes x/struct_proj) | 2x speedup vs BF16 = "
              << wall_speedup_2x << "x\n";
    std::cout << "  STATUS: " << (all_pass ? "PASS" : "FAIL") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json, std::ios::trunc);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"silicon\": \"" << dev_count << "x AMD Instinct MI50 (gfx906, " << total_cus << " active CUs)\",\n"
           << "  \"compiler_fp_contract_flag\": \"-ffp-contract=off\",\n"
           << "  \"all_5_mi50_present\": " << (all_5_present ? "true" : "false") << ",\n"
           << "  \"devices\": " << dev_count << ",\n"
           << "  \"gcn_arch\": \"" << arch_name << "\",\n"
           << "  \"active_cus_total\": " << total_cus << ",\n"
           << "  \"lds_bytes_per_wg_8k\": " << sizeof(Gfx906StageGLds8kBlock) << ",\n"
           << "  \"lds_bytes_per_wg_2x_1lds\": 16384,\n"
           << "  \"occupancy_wgs_per_cu_4wg\": " << occ_4wg << ",\n"
           << "  \"occupancy_wgs_per_cu_8wg\": " << occ_8wg << ",\n"
           << "  \"occupancy_wgs_per_cu_coalesced\": " << occ_coal << ",\n"
           << "  \"occupancy_wgs_per_cu_2x_1lds\": " << occ_2x << ",\n"
           << "  \"concurrent_wgs_8wg_total\": " << (occ_8wg * total_cus) << ",\n"
           << "  \"concurrent_wave64_8wg_total\": " << (occ_8wg * total_cus * 4) << ",\n"
           << "  \"phase0_16x5120_diffs_4wg\": " << phase0_gpu_diffs << ",\n"
           << "  \"phase0_16x5120_diffs_coalesced\": " << phase0_gpu_coal_diffs << ",\n"
           << "  \"phase0_fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << phase0_digest << std::dec << "\",\n"
           << "  \"moe_rows\": " << kMoeRows << ",\n"
           << "  \"moe_cols\": " << kMoeCols << ",\n"
           << "  \"moe_2048x5120_bit_exact_diffs_4wg\": " << moe_4wg_diffs << ",\n"
           << "  \"moe_2048x5120_bit_exact_diffs_8wg\": " << moe_8wg_diffs << ",\n"
           << "  \"moe_2048x5120_bit_exact_diffs_coalesced\": " << moe_coal_diffs << ",\n"
           << "  \"moe_2048x5120_2x_1lds_max_abs_err\": " << std::scientific << moe_2x_max_err << std::fixed << ",\n"
           << "  \"moe_output_neg_zero_leaks\": " << moe_negzero_leaks << ",\n"
           << "  \"moe_stream_bpw\": " << m2048.stream_bpw << ",\n"
           << "  \"moe_live_f32_scale_coal_actual_bpw\": " << phys_coal_actual_bpw << ",\n"
           << "  \"moe_live_f32_scale_2x_actual_bpw\": " << phys_2x_actual_bpw << ",\n"
           << "  \"moe_projected_8b_scale_packed_bpw\": " << m2048.total_effective_bpw << ",\n"
           << "  \"moe_projected_8b_scale_coal_bpw\": " << m2048.coalesced_effective_bpw << ",\n"
           << "  \"moe_projected_8b_scale_2x_bpw\": " << m2048.interleaved2x_effective_bpw << ",\n"
           << "  \"e8_rans4_shell_norm_sq\": " << kE8R4ShellNormSq << ",\n"
           << "  \"e8_rans4_radial_div\": " << kE8R4RadialDiv << ",\n"
           << "  \"e8_rans4_moe_stream_bpw\": " << m2048_r4.stream_bpw << ",\n"
           << "  \"e8_rans4_moe_coalesced_effective_bpw\": " << m2048_r4.coalesced_effective_bpw << ",\n"
           << "  \"e8_rans4_moe_2048x5120_bit_exact_diffs_coalesced\": " << r4_coal_diffs << ",\n"
           << "  \"e8_rans4_moe_output_neg_zero_leaks\": " << r4_negzero_leaks << ",\n"
           << "  \"e8_rans4_rans_coalesced_us\": " << (sec_r4_coal * 1e6) << ",\n"
           << "  \"e8_rans4_rans_coalesced_phys_gbps\": " << r4_coal_phys_gbps << ",\n"
           << "  \"e8_rans4_rans_coalesced_eff_bf16_gbps\": " << r4_coal_eff_bf16_gbps << ",\n"
           << "  \"e8_rans4_mweights_per_s\": " << r4_mweights_per_s << ",\n"
           << "  \"bf16_baseline_us\": " << (sec_bf16 * 1e6) << ",\n"
           << "  \"bf16_baseline_gbps\": " << bf16_gbps << ",\n"
           << "  \"rans_4wg_us\": " << (sec_4wg * 1e6) << ",\n"
           << "  \"rans_4wg_phys_gbps\": " << rans_4wg_phys << ",\n"
           << "  \"rans_4wg_eff_bf16_gbps\": " << rans_4wg_eff_bf << ",\n"
           << "  \"rans_8wg_us\": " << (sec_8wg * 1e6) << ",\n"
           << "  \"rans_8wg_eff_bf16_gbps\": " << rans_8wg_eff_bf << ",\n"
           << "  \"rans_coalesced_us\": " << (sec_coal * 1e6) << ",\n"
           << "  \"rans_coalesced_phys_gbps\": " << coal_phys << ",\n"
           << "  \"rans_coalesced_eff_bf16_gbps\": " << coal_eff_bf << ",\n"
           << "  \"rans_coalesced_eff_fp32_gbps\": " << coal_eff_f32 << ",\n"
           << "  \"rans_2x_1lds_us\": " << (sec_2x * 1e6) << ",\n"
           << "  \"rans_2x_1lds_phys_gbps\": " << i2x_phys << ",\n"
           << "  \"rans_2x_1lds_eff_bf16_gbps\": " << i2x_eff_bf << ",\n"
           << "  \"rans_2x_1lds_eff_fp32_gbps\": " << i2x_eff_f32 << ",\n"
           << "  \"per_gemv_hbm2_traffic_ratio_coal_vs_bf16\": " << per_gemv_traffic_ratio_coal << ",\n"
           << "  \"per_gemv_hbm2_traffic_ratio_2x_vs_bf16\": " << per_gemv_traffic_ratio_2x << ",\n"
           << "  \"wall_speedup_2x_1lds_vs_bf16\": " << wall_speedup_2x << ",\n"
           << "  \"all_gates_passed\": " << (all_pass ? "true" : "false") << "\n"
           << "}\n";
    }
    return all_pass ? 0 : 1;
}
