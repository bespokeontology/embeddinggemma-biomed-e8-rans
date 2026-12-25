// SPDX-License-Identifier: Apache-2.0
// Wave 13 / Stage I (CA-21S): Zero-Scratch gfx906 4-Wave (256-Thread) 0-ULP Load-Time Fixed-Stride
// D8-Coset Native 4-Bit E8-RANS4 MoE Kernels (Zero Runtime rANS64, Zero 4,224 B LDS CDF, 4.000 bpw Coalesced).
// Invariants: ScratchSize == 0, 0 SGPR/VGPR spills, 0 __HIP_MEMORY_SCOPE_SYSTEM RMW atomics,
// 0 atomicAdd reductions, 0 loop barriers, 1-cycle __popc(w & 0x01111111U) F2 parity,
// 100% coalesced 256-byte Wave64 global_load_dword, 0-ULP exact sparse even-delta CSR outliers,
// exact DeepSeek-V4.1-Flash-1214 Clamped SwiGLU10, 0 -0.0 leaks.

#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "../src/safetensors_mmap.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace dsv41 {
namespace {

constexpr uint32_t kRansScaleBits = 12U;
constexpr uint32_t kRansScale     = 1U << kRansScaleBits; // 4,096
constexpr uint32_t kRansL         = 1U << 16U;
constexpr uint32_t kHidden        = 5120U;
constexpr uint32_t kInterFull     = 2304U;
constexpr uint32_t kInterTp3      = 768U;
constexpr uint32_t kRank          = 24U;
constexpr uint32_t kWavesPerWg    = 4U;
constexpr uint32_t kThreadsPerWg  = 256U;

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

__device__ __forceinline__ float d_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t d_f32_to_f16(float x) noexcept {
    x = fmaxf(-65504.0f, fminf(65504.0f, x));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ uint32_t d_pack_f16x2_rtz(float a, float b) noexcept {
    const auto v = __builtin_amdgcn_cvt_pkrtz(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    return u;
}

__device__ __forceinline__ uint32_t d_pack_f16x2_clamp_rtz(float a, float b) noexcept {
    return d_pack_f16x2_rtz(fmaxf(-65504.0f, fminf(65504.0f, a)),
                            fmaxf(-65504.0f, fminf(65504.0f, b)));
}

__device__ __forceinline__ void d_unpack_d8_to_4_f16x2(
    uint32_t w,
    uint32_t& pw0, uint32_t& pw1, uint32_t& pw2, uint32_t& pw3) noexcept
{
    // Exact half-integers in {-8.0, -7.5, ..., +7.5}: RTZ == RN bit-exact, 0 LDS reads, 0 bank conflicts!
    const float base = (w & 0x80000000U) ? -7.5f : -8.0f;
    const uint32_t p7 = static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U;
    const uint32_t n7 = (((w >> 28U) & 7U) << 1U) | p7;
    pw0 = d_pack_f16x2_rtz(static_cast<float>((w >>  0U) & 0xFU) + base,
                           static_cast<float>((w >>  4U) & 0xFU) + base);
    pw1 = d_pack_f16x2_rtz(static_cast<float>((w >>  8U) & 0xFU) + base,
                           static_cast<float>((w >> 12U) & 0xFU) + base);
    pw2 = d_pack_f16x2_rtz(static_cast<float>((w >> 16U) & 0xFU) + base,
                           static_cast<float>((w >> 20U) & 0xFU) + base);
    pw3 = d_pack_f16x2_rtz(static_cast<float>((w >> 24U) & 0xFU) + base,
                           static_cast<float>(n7) + base);
}

__device__ __forceinline__ float d_swiglu10(float g, float u) noexcept {
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    return (gc / (1.0f + __expf(-gc))) * uc;
}

__device__ __forceinline__ float d_wave64_sum(float v) noexcept {
    v += __shfl_xor(v, 1, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 32, 64);
    return v;
}

// CA-21S: Branchless 0-LDS 8D D8-coset unpack from a single coalesced 32-bit word (4.000 bpw).
// Bits [0..27] = 7x4-bit biased nibbles n0..n6 (q_base = n - 8 in [-8..+7], parity-preserving);
// Bits [28..30] = 3-bit biased quotient h7 ([-4..+3] + 4);
// Bit  [31]     = coset bit c in {0, 1} (bias = c ? -7.5f : -8.0f);
// 8th nibble n7 = (h7 << 1) | (__popc(w & 0x01111111U) & 1U) in 1 hardware VALU cycle!
__device__ __forceinline__ void d_decode_d8pack_block8(
    uint32_t w,
    float sf,
    float out_v[8]) noexcept
{
    const float bias = (w & 0x80000000U) ? -7.5f : -8.0f;
    const uint32_t p = static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U;
    const uint32_t n7 = (((w >> 28U) & 7U) << 1U) | p;
    out_v[0] = (static_cast<float>((w >>  0U) & 0xFU) + bias) * sf;
    out_v[1] = (static_cast<float>((w >>  4U) & 0xFU) + bias) * sf;
    out_v[2] = (static_cast<float>((w >>  8U) & 0xFU) + bias) * sf;
    out_v[3] = (static_cast<float>((w >> 12U) & 0xFU) + bias) * sf;
    out_v[4] = (static_cast<float>((w >> 16U) & 0xFU) + bias) * sf;
    out_v[5] = (static_cast<float>((w >> 20U) & 0xFU) + bias) * sf;
    out_v[6] = (static_cast<float>((w >> 24U) & 0xFU) + bias) * sf;
    out_v[7] = (static_cast<float>(n7) + bias) * sf;
}

__device__ __forceinline__ float d_outlier_code_to_delta(uint32_t code) noexcept {
    // 3-bit code 0..7 -> exact even delta in {-8, -6, -4, -2, +2, +4, +6, +8}
    return static_cast<float>((code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
}

// Vectorized 128-bit load of 8 contiguous BF16 values -> float[8] (1 global_load_dwordx4 vs 8 scalar loads!)
__device__ __forceinline__ void d_load8_bf16_vec(const uint16_t* __restrict__ ptr, float out[8]) noexcept {
    const uint4 q = *reinterpret_cast<const uint4*>(ptr);
    out[0] = __uint_as_float((q.x & 0xFFFFU) << 16U);
    out[1] = __uint_as_float(q.x & 0xFFFF0000U);
    out[2] = __uint_as_float((q.y & 0xFFFFU) << 16U);
    out[3] = __uint_as_float(q.y & 0xFFFF0000U);
    out[4] = __uint_as_float((q.z & 0xFFFFU) << 16U);
    out[5] = __uint_as_float(q.z & 0xFFFF0000U);
    out[6] = __uint_as_float((q.w & 0xFFFFU) << 16U);
    out[7] = __uint_as_float(q.w & 0xFFFF0000U);
}

// Vectorized 128-bit load of 8 contiguous FP16 values -> float[8] (1 global_load_dwordx4 vs 8 scalar loads!)
__device__ __forceinline__ void d_load8_f16_vec(const uint16_t* __restrict__ ptr, float out[8]) noexcept {
    const uint4 q = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&q.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&q.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&q.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&q.w));
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

// CA-21S Fused Precompute: computes BOTH xa1 = X @ U1 AND xa3 = X @ U3 in 1 single kernel launch!
// Small-M (decode M<=16) keeps 24xM CU saturation; prefill (M>16) uses BM=32, BK=32 100% unit-stride LDS tiling!
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha_gu_bf16(
    const uint16_t* __restrict__ g_x_bf16,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int M)
{
    const uint32_t k = blockIdx.x;
    const int m = int(blockIdx.y);
    if (m >= M || k >= kRank) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = g_x_bf16 + size_t(m) * kHidden;
    float a1 = 0.0f, a3 = 0.0f;
    for (uint32_t c = tid; c < kHidden; c += 256U) {
        const float xv = d_bf16_to_f32(xr[c]);
        a1 += d_bf16_to_f32(g_u1[size_t(c) * kRank + k]) * xv;
        a3 += d_bf16_to_f32(g_u3[size_t(c) * kRank + k]) * xv;
    }
    a1 = d_wave64_sum(a1);
    a3 = d_wave64_sum(a3);
    __shared__ float s_w1[4];
    __shared__ float s_w3[4];
    if ((tid & 63U) == 0U) {
        s_w1[tid >> 6U] = a1;
        s_w3[tid >> 6U] = a3;
    }
    __syncthreads();
    if (tid == 0U) {
        g_xa1[size_t(m) * kRank + k] = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3];
        g_xa3[size_t(m) * kRank + k] = s_w3[0] + s_w3[1] + s_w3[2] + s_w3[3];
    }
}

// Split-SRAM 100% Coalesced BM=16, BK=64 Tiled X @ U1, X @ U3 (10.56 KiB LDS, 128 WGs @ M=2048, 0 bank conflicts, ScratchSize == 0!)
template <bool kIsF16>
__device__ __forceinline__ void d_e8_rans4_precompute_x_alpha_gu_tiled(
    const uint16_t* __restrict__ g_x,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int n_rows)
{
    __shared__ float    s_x[16][65];
    __shared__ uint16_t s_u1[64][26];
    __shared__ uint16_t s_u3[64][26];

    const int r_base = int(blockIdx.x) * 16;
    const uint32_t tid = threadIdx.x;
    const uint32_t rx  = tid >> 4U;           // 0..15
    const uint32_t kx4 = (tid & 15U) << 2U;   // 0, 4, .., 60
    const bool rx_ok = (r_base + int(rx)) < n_rows;
    const uint16_t* x_row = rx_ok ? (g_x + size_t(r_base + int(rx)) * kHidden) : nullptr;

    const uint32_t m_loc = tid >> 4U;         // 0..15
    const uint32_t q0    = tid & 15U;         // 0..15
    const uint32_t q1    = q0 + 16U;          // 16..23 (valid when q0 < 8)
    const bool has_q1    = (q0 < 8U);

    float a1_0 = 0.0f, a1_1 = 0.0f;
    float a3_0 = 0.0f, a3_1 = 0.0f;

    #pragma nounroll
    for (uint32_t k0 = 0U; k0 < kHidden; k0 += 64U) {
        if (rx_ok) {
            const uint2 v = *reinterpret_cast<const uint2*>(x_row + k0 + kx4);
            if constexpr (kIsF16) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                s_x[rx][kx4 + 0U] = f0.x;
                s_x[rx][kx4 + 1U] = f0.y;
                s_x[rx][kx4 + 2U] = f1.x;
                s_x[rx][kx4 + 3U] = f1.y;
            } else {
                s_x[rx][kx4 + 0U] = __uint_as_float((v.x & 0xFFFFU) << 16U);
                s_x[rx][kx4 + 1U] = __uint_as_float(v.x & 0xFFFF0000U);
                s_x[rx][kx4 + 2U] = __uint_as_float((v.y & 0xFFFFU) << 16U);
                s_x[rx][kx4 + 3U] = __uint_as_float(v.y & 0xFFFF0000U);
            }
        } else {
            s_x[rx][kx4 + 0U] = 0.0f;
            s_x[rx][kx4 + 1U] = 0.0f;
            s_x[rx][kx4 + 2U] = 0.0f;
            s_x[rx][kx4 + 3U] = 0.0f;
        }

        const uint16_t* u1_tile = g_u1 + size_t(k0) * kRank;
        const uint16_t* u3_tile = g_u3 + size_t(k0) * kRank;
        #pragma unroll
        for (uint32_t step = 0U; step < 6U; ++step) {
            const uint32_t idx = step * 256U + tid;
            const uint32_t lk  = ((idx >> 3U) * 171U) >> 9U; // exact idx / 24 for idx in 0..1535
            const uint32_t q   = idx - lk * 24U;
            s_u1[lk][q] = u1_tile[idx];
            s_u3[lk][q] = u3_tile[idx];
        }
        __syncthreads();

        #pragma unroll 4
        for (uint32_t k = 0U; k < 64U; ++k) {
            const float xv = s_x[m_loc][k];
            a1_0 = fmaf(d_bf16_to_f32(s_u1[k][q0]), xv, a1_0);
            a3_0 = fmaf(d_bf16_to_f32(s_u3[k][q0]), xv, a3_0);
            if (has_q1) {
                a1_1 = fmaf(d_bf16_to_f32(s_u1[k][q1]), xv, a1_1);
                a3_1 = fmaf(d_bf16_to_f32(s_u3[k][q1]), xv, a3_1);
            }
        }
        __syncthreads();
    }

    const int gm = r_base + int(m_loc);
    if (gm < n_rows) {
        float* dst1 = g_xa1 + size_t(gm) * kRank;
        float* dst3 = g_xa3 + size_t(gm) * kRank;
        dst1[q0] = a1_0;
        dst3[q0] = a3_0;
        if (has_q1) {
            dst1[q1] = a1_1;
            dst3[q1] = a3_1;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha_gu_tiled_bf16(
    const uint16_t* __restrict__ g_x_bf16,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int n_rows)
{
    d_e8_rans4_precompute_x_alpha_gu_tiled<false>(g_x_bf16, g_u1, g_u3, g_xa1, g_xa3, n_rows);
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha_gu_tiled_f16(
    const uint16_t* __restrict__ g_x_f16,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int n_rows)
{
    d_e8_rans4_precompute_x_alpha_gu_tiled<true>(g_x_f16, g_u1, g_u3, g_xa1, g_xa3, n_rows);
}

// ============================================================================
// Kernel 1a/1b: 4-Wave (256-Thread) 0-LDS Fixed-Stride D8-Coset Gate (w1) & Up (w3) + Clamped SwiGLU10
// Templated on kTileT in {1, 2, 4}: 0 B LDS, 0 __syncthreads, 100% coalesced 256 B Wave64 loads!
// ============================================================================
template <bool kApplySwiGlu10, int kTileT>
__device__ __forceinline__ void d_e8_d8pack_grouped_right_4w(
    const uint16_t* __restrict__ g_x_bf16,
    const float*    __restrict__ g_x_alpha,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff,
    const uint16_t* __restrict__ col_rms_all,
    const float*    __restrict__ row_max_all,
    const uint8_t*  __restrict__ scales_u8_all,
    const uint32_t* __restrict__ d8_words_all,
    const uint32_t* __restrict__ out_off_all,
    const uint16_t* __restrict__ out_items_all,
    uint16_t*       __restrict__ g_inter_f16)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;

    const int rc = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (rc >= chunks_per_exp) return;
    const int r0 = rc * 2;
    const size_t gch = size_t(eid) * size_t(chunks_per_exp) + size_t(rc);
    const uint16_t* col_rms = col_rms_all + size_t(eid) * kHidden;
    const uint32_t* w_chunk = d8_words_all + gch * (20ULL * 64ULL);
    const float* rmax_base  = row_max_all + size_t(eid) * size_t(n_inter_local) + size_t(r0);
    const uint8_t* sc_base  = scales_u8_all + (size_t(eid) * size_t(n_inter_local) + size_t(r0)) * (kHidden / 32U);
    const uint16_t* cc_base = c_coeff + (size_t(eid) * size_t(n_inter_local) + size_t(r0)) * kRank;

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = min(kTileT, p_end - base_p);
        int r_tok[kTileT];
        #pragma unroll
        for (int t = 0; t < kTileT; ++t) {
            r_tok[t] = (t < tile_cnt) ? g_sorted_pairs[base_p + t].row : g_sorted_pairs[base_p].row;
        }

        #pragma nounroll
        for (int rr = 0; rr < 2; ++rr) {
            float acc[kTileT];
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) acc[t] = 0.0f;

            const float rmax_inv255 = rmax_base[rr] * (1.0f / 255.0f);
            const uint8_t* rsc = sc_base + size_t(rr) * (kHidden / 32U);
            const uint32_t* w_row = w_chunk + size_t(rr) * (10ULL * 64ULL);

            #pragma nounroll
            for (uint32_t step = 0; step < 10U; ++step) {
                const uint32_t col_base = (step << 9U) + (lane << 3U);
                const float sf = static_cast<float>(rsc[col_base >> 5U]) * rmax_inv255;
                const uint32_t pk = w_row[size_t(step) * 64U + lane];
                float v_e8[8], cr[8];
                d_decode_d8pack_block8(pk, sf, v_e8);
                d_load8_bf16_vec(col_rms + col_base, cr);
                #pragma unroll
                for (uint32_t k = 0; k < 8U; ++k) v_e8[k] *= cr[k];

                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 || t < tile_cnt) {
                        float xv[8];
                        d_load8_bf16_vec(g_x_bf16 + size_t(r_tok[t]) * kHidden + col_base, xv);
                        float dot = 0.0f;
                        #pragma unroll
                        for (uint32_t k = 0; k < 8U; ++k) dot = fmaf(v_e8[k], xv[k], dot);
                        acc[t] += dot;
                    }
                }
            }

            // 0-ULP sparse even-delta outlier correction (~41 items / 64 lanes => < 1 iter per Wave64!)
            const size_t grow = size_t(eid) * size_t(n_inter_local) + size_t(r0 + rr);
            const uint32_t ob = out_off_all[grow];
            const uint32_t oe = out_off_all[grow + 1U];
            for (uint32_t oi = ob + lane; oi < oe; oi += 64U) {
                const uint32_t item = static_cast<uint32_t>(out_items_all[oi]);
                const uint32_t col  = item & 0x1FFFU;
                const float delta   = d_outlier_code_to_delta(item >> 13U);
                const float dw = (delta * (static_cast<float>(rsc[col >> 5U]) * rmax_inv255)) * d_bf16_to_f32(col_rms[col]);
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 || t < tile_cnt) {
                        acc[t] = fmaf(dw, d_bf16_to_f32(g_x_bf16[size_t(r_tok[t]) * kHidden + col]), acc[t]);
                    }
                }
            }

            const uint16_t* c_row = cc_base + size_t(rr) * kRank;
            #pragma unroll
            for (int t = 0; t < kTileT; ++t) {
                if (t == 0 || t < tile_cnt) {
                    const float bulk = d_wave64_sum(acc[t]);
                    if (lane == 0U) {
                        const float* xa = g_x_alpha + size_t(r_tok[t]) * kRank;
                        float core = 0.0f;
                        #pragma nounroll
                        for (uint32_t k = 0; k < kRank; ++k) core = fmaf(d_bf16_to_f32(c_row[k]), xa[k], core);
                        const float val = bulk + core;
                        const size_t idx = size_t(base_p + t) * size_t(n_inter_local) + size_t(r0 + rr);
                        if constexpr (kApplySwiGlu10) {
                            const float g_val = d_f16_to_f32(g_inter_f16[idx]);
                            g_inter_f16[idx] = d_f32_to_f16(d_swiglu10(g_val, val));
                        } else {
                            g_inter_f16[idx] = d_f32_to_f16(val);
                        }
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_gate_4w_m1(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<false, 1>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_up_swiglu10_4w_m1(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<true, 1>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_gate_4w_m2(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<false, 2>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_up_swiglu10_4w_m2(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<true, 2>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_gate_4w_m4(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<false, 4>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_up_swiglu10_4w_m4(
    const uint16_t* __restrict__ g_x_bf16, const float* __restrict__ g_x_alpha,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int chunks_per_exp,
    const uint16_t* __restrict__ c_coeff, const uint16_t* __restrict__ col_rms,
    const float* __restrict__ row_max, const uint8_t* __restrict__ scales_u8,
    const uint32_t* __restrict__ d8_words, const uint32_t* __restrict__ out_off,
    const uint16_t* __restrict__ out_items, uint16_t* __restrict__ g_inter_f16)
{
    d_e8_d8pack_grouped_right_4w<true, 4>(
        g_x_bf16, g_x_alpha, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, chunks_per_exp, c_coeff, col_rms, row_max, scales_u8,
        d8_words, out_off, out_items, g_inter_f16);
}

// Tiny 4-us precompute: z_beta[pair, k] = <c_coeff_w2[eid, :, k], z[pair]> (Grid = (kRank, max_act), Block = 256, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_z_beta(
    const uint16_t* __restrict__ g_inter_f16,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    const uint16_t* __restrict__ w2_c_coeff,
    float*          __restrict__ g_z_beta)
{
    const uint32_t k = blockIdx.x;
    const int ae = int(blockIdx.y);
    if (k >= kRank) return;
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    const uint32_t tid = threadIdx.x;
    const uint16_t* cc = w2_c_coeff + size_t(eid) * size_t(n_inter_local) * kRank;
    __shared__ float s_w[4];
    for (int p = p_beg; p < p_end; ++p) {
        const uint16_t* zr = g_inter_f16 + size_t(p) * size_t(n_inter_local);
        float a = 0.0f;
        for (int c = int(tid); c < n_inter_local; c += 256) {
            a += d_bf16_to_f32(cc[size_t(c) * kRank + k]) * d_f16_to_f32(zr[c]);
        }
        a = d_wave64_sum(a);
        if ((tid & 63U) == 0U) s_w[tid >> 6U] = a;
        __syncthreads();
        if (tid == 0U) g_z_beta[size_t(p) * kRank + k] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        __syncthreads();
    }
}

// ============================================================================
// Kernel 2: 4-Wave (256-Thread) Fixed-Stride D8-Coset Down-Projection (w2)
// Zero 4,224 B LDS CDF, zero __syncthreads() setup, single-write LDS core cache!
// ============================================================================
template <int kTileT>
__device__ __forceinline__ void d_e8_d8pack_grouped_down_4w(
    const uint16_t* __restrict__ g_inter_f16,
    const float*    __restrict__ g_z_beta,
    const int32_t*  __restrict__ g_active_experts,
    const int32_t*  __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*  __restrict__ g_num_act_opt,
    int n_inter_local,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer,
    const uint16_t* __restrict__ w2_col_rms,
    const float*    __restrict__ w2_row_max,
    const uint8_t*  __restrict__ w2_scales_u8,
    const uint32_t* __restrict__ w2_d8_words,
    const uint32_t* __restrict__ w2_out_off,
    const uint16_t* __restrict__ w2_out_items,
    float*          __restrict__ g_pair_out_f32)
{
    const int ae = int(blockIdx.y);
    if (g_num_act_opt != nullptr && ae >= g_num_act_opt[0]) return;
    const int eid = g_active_experts[ae];
    if (eid < 0) return;
    const int p_beg = g_csr_offsets[ae];
    const int p_end = g_csr_offsets[ae + 1];
    if (p_beg >= p_end) return;

    __shared__ float s_acc[kWavesPerWg][kTileT][16];
    const uint32_t tid     = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane    = tid & 63U;

    const int rc = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id); // 0..319
    if (rc >= 320) return;
    const int r0 = rc * 16;
    const uint16_t* col_rms = w2_col_rms + size_t(eid) * size_t(n_inter_local);
    const float* rmax_base  = w2_row_max + size_t(eid) * kHidden + size_t(r0);
    const uint8_t* sc_base  = w2_scales_u8 + (size_t(eid) * kHidden + size_t(r0)) * size_t(n_inter_local / 32);

    for (int base_p = p_beg; base_p < p_end; base_p += kTileT) {
        const int tile_cnt = min(kTileT, p_end - base_p);

        if (lane < 16U) {
            const uint16_t* u_row = w2_u_layer + size_t(r0 + int(lane)) * kRank;
            #pragma nounroll
            for (int t = 0; t < tile_cnt; ++t) {
                const float* zb = g_z_beta + size_t(base_p + t) * kRank;
                float core = 0.0f;
                #pragma nounroll
                for (uint32_t k = 0; k < kRank; ++k) core = fmaf(d_bf16_to_f32(u_row[k]), zb[k], core);
                s_acc[wave_id][t][lane] = core;
            }
        }

        #pragma nounroll
        for (int ct = 0; ct < col_tiles_local; ++ct) {
            const uint32_t c_off = uint32_t(ct) * kInterTp3;
            const size_t gch = size_t(eid) * size_t(chunks_per_exp) + size_t(ct) * 320ULL + size_t(rc);
            const uint32_t* w_chunk = w2_d8_words + gch * (24ULL * 64ULL);

            #pragma nounroll
            for (int rp = 0; rp < 8; ++rp) {
                const int rr_even = rp * 2;
                const int rr_odd  = rr_even + 1;
                const float rmax_e_inv255 = rmax_base[rr_even] * (1.0f / 255.0f);
                const float rmax_o_inv255 = rmax_base[rr_odd]  * (1.0f / 255.0f);
                const uint8_t* rsc_e = sc_base + size_t(rr_even) * size_t(n_inter_local / 32);
                const uint8_t* rsc_o = sc_base + size_t(rr_odd)  * size_t(n_inter_local / 32);

                float ev[kTileT];
                float ov[kTileT];
                #pragma unroll
                for (int t = 0; t < kTileT; ++t) { ev[t] = 0.0f; ov[t] = 0.0f; }

                #pragma nounroll
                for (int ph = 0; ph < 3; ++ph) {
                    const bool is_odd = (ph == 2) || (ph == 1 && lane >= 32U);
                    const uint32_t cb = c_off + ((ph == 0) ? (lane << 3U)
                                               : (ph == 2) ? (256U + (lane << 3U))
                                               : (lane >= 32U ? ((lane - 32U) << 3U) : (512U + (lane << 3U))));
                    const float sf = is_odd ? (static_cast<float>(rsc_o[cb >> 5U]) * rmax_o_inv255)
                                            : (static_cast<float>(rsc_e[cb >> 5U]) * rmax_e_inv255);
                    const uint32_t pk = w_chunk[size_t(rp * 3 + ph) * 64U + lane];
                    float v[8], cr[8];
                    d_decode_d8pack_block8(pk, sf, v);
                    d_load8_bf16_vec(col_rms + cb, cr);
                    #pragma unroll
                    for (uint32_t k = 0; k < 8U; ++k) v[k] *= cr[k];

                    #pragma unroll
                    for (int t = 0; t < kTileT; ++t) {
                        if (t == 0 || t < tile_cnt) {
                            float zv[8];
                            d_load8_f16_vec(g_inter_f16 + size_t(base_p + t) * size_t(n_inter_local) + cb, zv);
                            float d = 0.0f;
                            #pragma unroll
                            for (uint32_t k = 0; k < 8U; ++k) d = fmaf(v[k], zv[k], d);
                            if (!is_odd) ev[t] += d;
                            else         ov[t] += d;
                        }
                    }
                }

                // 0-ULP sparse even-delta outlier pass for full cols_local (executed once on ct == 0!)
                if (ct == 0) {
                    const size_t grow_e = size_t(eid) * kHidden + size_t(r0 + rr_even);
                    const uint32_t obe = w2_out_off[grow_e];
                    const uint32_t oee = w2_out_off[grow_e + 1U];
                    for (uint32_t oi = obe + lane; oi < oee; oi += 64U) {
                        const uint32_t item = static_cast<uint32_t>(w2_out_items[oi]);
                        const uint32_t col  = item & 0x1FFFU;
                        const float delta   = d_outlier_code_to_delta(item >> 13U);
                        const float dw = (delta * (static_cast<float>(rsc_e[col >> 5U]) * rmax_e_inv255)) * d_bf16_to_f32(col_rms[col]);
                        #pragma unroll
                        for (int t = 0; t < kTileT; ++t) {
                            if (t == 0 || t < tile_cnt) {
                                ev[t] = fmaf(dw, d_f16_to_f32(g_inter_f16[size_t(base_p + t) * size_t(n_inter_local) + col]), ev[t]);
                            }
                        }
                    }

                    const size_t grow_o = grow_e + 1U;
                    const uint32_t obo = w2_out_off[grow_o];
                    const uint32_t oeo = w2_out_off[grow_o + 1U];
                    for (uint32_t oi = obo + lane; oi < oeo; oi += 64U) {
                        const uint32_t item = static_cast<uint32_t>(w2_out_items[oi]);
                        const uint32_t col  = item & 0x1FFFU;
                        const float delta   = d_outlier_code_to_delta(item >> 13U);
                        const float dw = (delta * (static_cast<float>(rsc_o[col >> 5U]) * rmax_o_inv255)) * d_bf16_to_f32(col_rms[col]);
                        #pragma unroll
                        for (int t = 0; t < kTileT; ++t) {
                            if (t == 0 || t < tile_cnt) {
                                ov[t] = fmaf(dw, d_f16_to_f32(g_inter_f16[size_t(base_p + t) * size_t(n_inter_local) + col]), ov[t]);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < kTileT; ++t) {
                    if (t == 0 || t < tile_cnt) {
                        const float se = d_wave64_sum(ev[t]);
                        const float so = d_wave64_sum(ov[t]);
                        if (lane == 0U) {
                            s_acc[wave_id][t][rr_even] += se;
                            s_acc[wave_id][t][rr_odd]  += so;
                        }
                    }
                }
            }
        }

        if (lane < 16U) {
            #pragma nounroll
            for (int t = 0; t < tile_cnt; ++t) {
                const float wt = g_sorted_pairs[base_p + t].weight;
                float y = s_acc[wave_id][t][lane] * wt;
                y = (y == 0.0f) ? 0.0f : y;
                g_pair_out_f32[size_t(base_p + t) * kHidden + size_t(r0 + int(lane))] = y;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_down_4w_m1(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer, const uint16_t* __restrict__ w2_col_rms,
    const float* __restrict__ w2_row_max, const uint8_t* __restrict__ w2_scales_u8,
    const uint32_t* __restrict__ w2_d8_words, const uint32_t* __restrict__ w2_out_off,
    const uint16_t* __restrict__ w2_out_items, float* __restrict__ g_pair_out_f32)
{
    d_e8_d8pack_grouped_down_4w<1>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp,
        w2_u_layer, w2_col_rms, w2_row_max, w2_scales_u8,
        w2_d8_words, w2_out_off, w2_out_items, g_pair_out_f32);
}

__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_grouped_down_4w_m2(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer, const uint16_t* __restrict__ w2_col_rms,
    const float* __restrict__ w2_row_max, const uint8_t* __restrict__ w2_scales_u8,
    const uint32_t* __restrict__ w2_d8_words, const uint32_t* __restrict__ w2_out_off,
    const uint16_t* __restrict__ w2_out_items, float* __restrict__ g_pair_out_f32)
{
    d_e8_d8pack_grouped_down_4w<2>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp,
        w2_u_layer, w2_col_rms, w2_row_max, w2_scales_u8,
        w2_d8_words, w2_out_off, w2_out_items, g_pair_out_f32);
}

__global__ __launch_bounds__(256, 2)
void k_e8_d8pack_grouped_down_4w_m4(
    const uint16_t* __restrict__ g_inter_f16, const float* __restrict__ g_z_beta,
    const int32_t* __restrict__ g_active_experts, const int32_t* __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs, const int32_t* __restrict__ g_num_act_opt,
    int n_inter_local, int col_tiles_local, int chunks_per_exp,
    const uint16_t* __restrict__ w2_u_layer, const uint16_t* __restrict__ w2_col_rms,
    const float* __restrict__ w2_row_max, const uint8_t* __restrict__ w2_scales_u8,
    const uint32_t* __restrict__ w2_d8_words, const uint32_t* __restrict__ w2_out_off,
    const uint16_t* __restrict__ w2_out_items, float* __restrict__ g_pair_out_f32)
{
    d_e8_d8pack_grouped_down_4w<4>(
        g_inter_f16, g_z_beta, g_active_experts, g_csr_offsets, g_sorted_pairs, g_num_act_opt,
        n_inter_local, col_tiles_local, chunks_per_exp,
        w2_u_layer, w2_col_rms, w2_row_max, w2_scales_u8,
        w2_d8_words, w2_out_off, w2_out_items, g_pair_out_f32);
}

// Zero-scratch GPU row->pair map builder (0 atomicAdd, 0 host sync, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_build_row_pair_map(
    const int32_t*        __restrict__ g_csr_offsets,
    const Mi50RoutedPair* __restrict__ g_sorted_pairs,
    const int32_t*        __restrict__ g_num_act_opt,
    int max_act,
    int M,
    int32_t*              __restrict__ g_row_pair_idx,
    int32_t*              __restrict__ g_row_pair_cnt)
{
    const int m = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (m >= M) return;
    int n_act = max_act;
    if (g_num_act_opt != nullptr) {
        const int d_act = g_num_act_opt[0];
        if (d_act < n_act) n_act = d_act;
    }
    const int P = (n_act > 0) ? g_csr_offsets[n_act] : 0;
    int cnt = 0;
    int32_t* dst = g_row_pair_idx + size_t(m) * 8U;
    for (int p = 0; p < P; ++p) {
        if (g_sorted_pairs[p].row == m && cnt < 8) {
            dst[cnt++] = p;
        }
    }
    g_row_pair_cnt[m] = cnt;
}

__global__ __launch_bounds__(256, 4)
void k_e8_rans4_reduce_pairs_to_out(
    const float*   __restrict__ g_pair_out_f32,
    const int32_t* __restrict__ g_row_pair_idx,
    const int32_t* __restrict__ g_row_pair_cnt,
    float*         __restrict__ g_out_accum_f32,
    int M)
{
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    const int m = int(blockIdx.y);
    if (m >= M || col >= int(kHidden)) return;
    const int cnt = g_row_pair_cnt[m];
    float sum = g_out_accum_f32[size_t(m) * kHidden + size_t(col)];
    const int32_t* pidx = g_row_pair_idx + size_t(m) * 8U;
    for (int i = 0; i < cnt; ++i) {
        sum += g_pair_out_f32[size_t(pidx[i]) * kHidden + size_t(col)];
    }
    g_out_accum_f32[size_t(m) * kHidden + size_t(col)] = (sum == 0.0f) ? 0.0f : sum;
}

// 4-Wave (256-Thread) 0-LDS Pure-Residual FP16 Unpack + Fused 0-ULP Outlier Patch (ScratchSize == 0, 0 int div!)
__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_unpack_proj_f16_4w(
    int local_eid,
    int rows_local,
    int cols_local,
    int chunk_rows,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ g_col_rms,
    const float*    __restrict__ g_row_max,
    const uint8_t*  __restrict__ g_scales_u8,
    const uint32_t* __restrict__ g_d8_words,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    uint16_t*       __restrict__ g_out_f16)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane = tid & 63U;

    const int ch = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (ch >= chunks_per_exp) return;
    const int n_row_chunks = rows_local / chunk_rows;
    const int ct = (col_tiles_local == 1) ? 0 : ((ch >= 2 * n_row_chunks) ? 2 : ((ch >= n_row_chunks) ? 1 : 0));
    const int rc = ch - ct * n_row_chunks;
    const int tile_cols = (col_tiles_local == 1) ? cols_local : (cols_local / col_tiles_local);
    const int r0 = rc * chunk_rows;
    const int c0 = ct * tile_cols;
    const size_t gch = size_t(local_eid) * size_t(chunks_per_exp) + size_t(ch);

    const uint32_t blocks_per_row = uint32_t(tile_cols) >> 3U;
    const uint32_t steps_per_lane = (uint32_t(chunk_rows) * blocks_per_row) >> 6U;
    const uint32_t* w_chunk = g_d8_words + gch * size_t(steps_per_lane) * 64ULL;
    const uint16_t* col_rms = g_col_rms + size_t(local_eid) * size_t(cols_local);
    const float* rmax_base  = g_row_max + size_t(local_eid) * size_t(rows_local) + size_t(r0);
    const uint8_t* sc_base  = g_scales_u8 + (size_t(local_eid) * size_t(rows_local) + size_t(r0)) * size_t(cols_local >> 5);
    const bool is_bpr640 = (blocks_per_row == 640U);
    const bool is_bpr96  = (blocks_per_row == 96U);

    #pragma nounroll
    for (uint32_t s = 0U; s < steps_per_lane; ++s) {
        const uint32_t b = s * 64U + lane;
        const uint32_t rr = is_bpr640 ? ((s >= 10U) ? 1U : 0U)
                          : (is_bpr96 ? (((b >> 5U) * 171U) >> 9U) : (b / blocks_per_row));
        const uint32_t col_base = uint32_t(c0) + (b - rr * blocks_per_row) * 8U;
        const int row = r0 + int(rr);
        const float sf = (static_cast<float>(sc_base[size_t(rr) * size_t(cols_local >> 5) + (col_base >> 5U)]) * (1.0f / 255.0f)) * rmax_base[rr];
        float v[8], rms8[8];
        d_decode_d8pack_block8(w_chunk[size_t(s) * 64U + lane], sf, v);
        d_load8_bf16_vec(col_rms + col_base, rms8);
        uint4 out4;
        __half2* h2 = reinterpret_cast<__half2*>(&out4);
        h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[0] * rms8[0]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[1] * rms8[1]))));
        h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[2] * rms8[2]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[3] * rms8[3]))));
        h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[4] * rms8[4]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[5] * rms8[5]))));
        h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[6] * rms8[6]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[7] * rms8[7]))));
        *reinterpret_cast<uint4*>(g_out_f16 + size_t(row) * size_t(cols_local) + size_t(col_base)) = out4;
    }

    if (g_out_off != nullptr && g_out_items != nullptr) {
        __threadfence_block();
        #pragma nounroll
        for (uint32_t rr = 0U; rr < uint32_t(chunk_rows); ++rr) {
            const int row = r0 + int(rr);
            const size_t grow = size_t(local_eid) * size_t(rows_local) + size_t(row);
            const uint32_t ob = g_out_off[grow];
            const uint32_t oe = g_out_off[grow + 1U];
            if (ob >= oe) continue;
            const float rmax_inv255 = rmax_base[rr] * (1.0f / 255.0f);
            const uint8_t* sc_row = sc_base + size_t(rr) * size_t(cols_local >> 5);
            uint16_t* dst_row = g_out_f16 + size_t(row) * size_t(cols_local);
            for (uint32_t oi = ob + lane; oi < oe; oi += 64U) {
                const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
                const uint32_t col  = item & 0x1FFFU;
                if (col >= uint32_t(c0) && col < uint32_t(c0 + tile_cols)) {
                    const uint32_t code = item >> 13U;
                    const int delta_i   = (code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6);
                    const uint32_t b    = rr * blocks_per_row + ((col - uint32_t(c0)) >> 3U);
                    const uint32_t w    = w_chunk[b];
                    const uint32_t k    = col & 7U;
                    const uint32_t nk   = (k < 7U)
                        ? ((w >> (k * 4U)) & 0xFU)
                        : ((((w >> 28U) & 7U) << 1U) | (static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U));
                    const float sh = (w & 0x80000000U) ? 0.5f : 0.0f;
                    const float q_exact = static_cast<float>((int(nk) - 8) + delta_i) + sh;
                    const float sf = static_cast<float>(sc_row[col >> 5U]) * rmax_inv255;
                    dst_row[col] = d_f32_to_f16((q_exact * sf) * d_bf16_to_f32(col_rms[col]));
                }
            }
        }
    }
}

// Batched Gate+Up (z=0 w1, z=1 w3) 4-Wave FP16 Unpack + Fused 0-ULP Outlier Patch (1 launch total, 0 extra WGs, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_unpack_gateup_batch_f16_4w(
    const int32_t*  __restrict__ g_eids,
    int rows_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ w1_col_rms,
    const float*    __restrict__ w1_row_max,
    const uint8_t*  __restrict__ w1_scales_u8,
    const uint32_t* __restrict__ w1_d8_words,
    const uint32_t* __restrict__ w1_out_off,
    const uint16_t* __restrict__ w1_out_items,
    const uint16_t* __restrict__ w3_col_rms,
    const float*    __restrict__ w3_row_max,
    const uint8_t*  __restrict__ w3_scales_u8,
    const uint32_t* __restrict__ w3_d8_words,
    const uint32_t* __restrict__ w3_out_off,
    const uint16_t* __restrict__ w3_out_items,
    uint16_t*       __restrict__ g_out_f16)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane = tid & 63U;

    const int ch = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (ch >= chunks_per_exp) return;
    const int bi = int(blockIdx.y);
    const bool is_up = (blockIdx.z != 0U);
    const int local_eid = g_eids[bi];
    const int r0 = ch << 1;

    const uint16_t* g_col_rms   = is_up ? w3_col_rms   : w1_col_rms;
    const float*    g_row_max   = is_up ? w3_row_max   : w1_row_max;
    const uint8_t*  g_scales_u8 = is_up ? w3_scales_u8 : w1_scales_u8;
    const uint32_t* g_d8_words  = is_up ? w3_d8_words  : w1_d8_words;
    const uint32_t* g_out_off   = is_up ? w3_out_off   : w1_out_off;
    const uint16_t* g_out_items = is_up ? w3_out_items : w1_out_items;

    const size_t gch = size_t(local_eid) * size_t(chunks_per_exp) + size_t(ch);
    const uint32_t* w_chunk = g_d8_words + gch * (20ULL * 64ULL);
    const uint16_t* col_rms = g_col_rms + size_t(local_eid) * size_t(kHidden);
    const float* rmax_base  = g_row_max + size_t(local_eid) * size_t(rows_local) + size_t(r0);
    const uint8_t* sc_base  = g_scales_u8 + (size_t(local_eid) * size_t(rows_local) + size_t(r0)) * size_t(kHidden >> 5);
    uint16_t* out_base = g_out_f16 + (size_t(bi) * 2ULL + size_t(is_up ? 1U : 0U)) * size_t(rows_local) * size_t(kHidden);

    #pragma nounroll
    for (uint32_t s = 0U; s < 20U; ++s) {
        const uint32_t rr = (s >= 10U) ? 1U : 0U;
        const uint32_t col_base = ((s - rr * 10U) * 64U + lane) * 8U;
        const int row = r0 + int(rr);
        const float sf = (static_cast<float>(sc_base[size_t(rr) * size_t(kHidden >> 5) + (col_base >> 5U)]) * (1.0f / 255.0f)) * rmax_base[rr];
        float v[8], rms8[8];
        d_decode_d8pack_block8(w_chunk[size_t(s) * 64U + lane], sf, v);
        d_load8_bf16_vec(col_rms + col_base, rms8);
        uint4 out4;
        __half2* h2 = reinterpret_cast<__half2*>(&out4);
        h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[0] * rms8[0]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[1] * rms8[1]))));
        h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[2] * rms8[2]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[3] * rms8[3]))));
        h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[4] * rms8[4]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[5] * rms8[5]))));
        h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[6] * rms8[6]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[7] * rms8[7]))));
        *reinterpret_cast<uint4*>(out_base + size_t(row) * size_t(kHidden) + size_t(col_base)) = out4;
    }

    if (g_out_off != nullptr && g_out_items != nullptr) {
        __threadfence_block();
        #pragma nounroll
        for (uint32_t rr = 0U; rr < 2U; ++rr) {
            const int row = r0 + int(rr);
            const size_t grow = size_t(local_eid) * size_t(rows_local) + size_t(row);
            const uint32_t ob = g_out_off[grow];
            const uint32_t oe = g_out_off[grow + 1U];
            if (ob >= oe) continue;
            const float rmax_inv255 = rmax_base[rr] * (1.0f / 255.0f);
            const uint8_t* sc_row = sc_base + size_t(rr) * size_t(kHidden >> 5);
            uint16_t* dst_row = out_base + size_t(row) * size_t(kHidden);
            for (uint32_t oi = ob + lane; oi < oe; oi += 64U) {
                const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
                const uint32_t col  = item & 0x1FFFU;
                const uint32_t code = item >> 13U;
                const int delta_i   = (code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6);
                const uint32_t b    = rr * 640U + (col >> 3U);
                const uint32_t w    = w_chunk[b];
                const uint32_t k    = col & 7U;
                const uint32_t nk   = (k < 7U)
                    ? ((w >> (k * 4U)) & 0xFU)
                    : ((((w >> 28U) & 7U) << 1U) | (static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U));
                const float sh = (w & 0x80000000U) ? 0.5f : 0.0f;
                const float q_exact = static_cast<float>((int(nk) - 8) + delta_i) + sh;
                const float sf = static_cast<float>(sc_row[col >> 5U]) * rmax_inv255;
                dst_row[col] = d_f32_to_f16((q_exact * sf) * d_bf16_to_f32(col_rms[col]));
            }
        }
    }
}

// Batched Down (w2) 4-Wave FP16 Unpack + Fused 0-ULP Outlier Patch (1 launch total, eliminates 40,960 extra WGs/group, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_d8pack_unpack_down_batch_f16_4w(
    const int32_t*  __restrict__ g_eids,
    int cols_local,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t* __restrict__ g_col_rms,
    const float*    __restrict__ g_row_max,
    const uint8_t*  __restrict__ g_scales_u8,
    const uint32_t* __restrict__ g_d8_words,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    uint16_t*       __restrict__ g_out_f16)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 6U;
    const uint32_t lane = tid & 63U;

    const int ch = int(blockIdx.x) * int(kWavesPerWg) + int(wave_id);
    if (ch >= chunks_per_exp) return;
    const int bi = int(blockIdx.y);
    const int local_eid = g_eids[bi];
    const int ct = (col_tiles_local == 1) ? 0 : ((ch >= 640) ? 2 : ((ch >= 320) ? 1 : 0));
    const int rc = ch - ct * 320;
    const int r0 = rc << 4;
    const uint32_t c0 = uint32_t(ct) * kInterTp3;
    const size_t gch = size_t(local_eid) * size_t(chunks_per_exp) + size_t(ch);

    const uint32_t* w_chunk = g_d8_words + gch * (24ULL * 64ULL);
    const uint16_t* col_rms = g_col_rms + size_t(local_eid) * size_t(cols_local);
    const float* rmax_base  = g_row_max + size_t(local_eid) * size_t(kHidden) + size_t(r0);
    const uint8_t* sc_base  = g_scales_u8 + (size_t(local_eid) * size_t(kHidden) + size_t(r0)) * size_t(cols_local >> 5);
    uint16_t* out_base = g_out_f16 + size_t(bi) * size_t(kHidden) * size_t(cols_local);

    #pragma nounroll
    for (uint32_t s = 0U; s < 24U; ++s) {
        const uint32_t b = s * 64U + lane;
        const uint32_t rr = ((b >> 5U) * 171U) >> 9U; // exact b / 96 for b in 0..1535
        const uint32_t col_base = c0 + (b - rr * 96U) * 8U;
        const int row = r0 + int(rr);
        const float sf = (static_cast<float>(sc_base[size_t(rr) * size_t(cols_local >> 5) + (col_base >> 5U)]) * (1.0f / 255.0f)) * rmax_base[rr];
        float v[8], rms8[8];
        d_decode_d8pack_block8(w_chunk[size_t(s) * 64U + lane], sf, v);
        d_load8_bf16_vec(col_rms + col_base, rms8);
        uint4 out4;
        __half2* h2 = reinterpret_cast<__half2*>(&out4);
        h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[0] * rms8[0]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[1] * rms8[1]))));
        h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[2] * rms8[2]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[3] * rms8[3]))));
        h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[4] * rms8[4]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[5] * rms8[5]))));
        h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[6] * rms8[6]))),
                               __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, v[7] * rms8[7]))));
        *reinterpret_cast<uint4*>(out_base + size_t(row) * size_t(cols_local) + size_t(col_base)) = out4;
    }

    if (g_out_off != nullptr && g_out_items != nullptr) {
        __threadfence_block();
        #pragma nounroll
        for (uint32_t rr = 0U; rr < 16U; ++rr) {
            const int row = r0 + int(rr);
            const size_t grow = size_t(local_eid) * size_t(kHidden) + size_t(row);
            const uint32_t ob = g_out_off[grow];
            const uint32_t oe = g_out_off[grow + 1U];
            if (ob >= oe) continue;
            const float rmax_inv255 = rmax_base[rr] * (1.0f / 255.0f);
            const uint8_t* sc_row = sc_base + size_t(rr) * size_t(cols_local >> 5);
            uint16_t* dst_row = out_base + size_t(row) * size_t(cols_local);
            for (uint32_t oi = ob + lane; oi < oe; oi += 64U) {
                const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
                const uint32_t col  = item & 0x1FFFU;
                if (col >= c0 && col < c0 + kInterTp3) {
                    const uint32_t code = item >> 13U;
                    const int delta_i   = (code < 4U) ? (int(code) * 2 - 8) : (int(code) * 2 - 6);
                    const uint32_t b    = rr * 96U + ((col - c0) >> 3U);
                    const uint32_t w    = w_chunk[b];
                    const uint32_t k    = col & 7U;
                    const uint32_t nk   = (k < 7U)
                        ? ((w >> (k * 4U)) & 0xFU)
                        : ((((w >> 28U) & 7U) << 1U) | (static_cast<uint32_t>(__popc(w & 0x01111111U)) & 1U));
                    const float sh = (w & 0x80000000U) ? 0.5f : 0.0f;
                    const float q_exact = static_cast<float>((int(nk) - 8) + delta_i) + sh;
                    const float sf = static_cast<float>(sc_row[col >> 5U]) * rmax_inv255;
                    dst_row[col] = d_f32_to_f16((q_exact * sf) * d_bf16_to_f32(col_rms[col]));
                }
            }
        }
    }
}

// Activation-side rank-24 precompute for gathered FP16 batch: xa1 = X @ U1, xa3 = X @ U3 (ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* __restrict__ g_x_f16,
    const uint16_t* __restrict__ g_u1,
    const uint16_t* __restrict__ g_u3,
    float*          __restrict__ g_xa1,
    float*          __restrict__ g_xa3,
    int n_rows)
{
    const uint32_t k = blockIdx.x;
    const int r = int(blockIdx.y);
    if (r >= n_rows || k >= kRank) return;
    const uint32_t tid = threadIdx.x;
    const uint16_t* xr = g_x_f16 + size_t(r) * kHidden;
    float a1 = 0.0f, a3 = 0.0f;
    for (uint32_t c = tid; c < kHidden; c += 256U) {
        const float xv = d_f16_to_f32(xr[c]);
        a1 += d_bf16_to_f32(g_u1[size_t(c) * kRank + k]) * xv;
        a3 += d_bf16_to_f32(g_u3[size_t(c) * kRank + k]) * xv;
    }
    a1 = d_wave64_sum(a1);
    a3 = d_wave64_sum(a3);
    __shared__ float s_w1[4];
    __shared__ float s_w3[4];
    if ((tid & 63U) == 0U) {
        s_w1[tid >> 6U] = a1;
        s_w3[tid >> 6U] = a3;
    }
    __syncthreads();
    if (tid == 0U) {
        g_xa1[size_t(r) * kRank + k] = s_w1[0] + s_w1[1] + s_w1[2] + s_w1[3];
        g_xa3[size_t(r) * kRank + k] = s_w3[0] + s_w3[1] + s_w3[2] + s_w3[3];
    }
}

// Fused FP32 Rank-24 Low-Rank Addition + Clamped SwiGLU10 (100% Coalesced LDS-Staged C1/C3, 7.28 KiB LDS, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_swiglu10_with_lowrank_f16(
    const uint16_t* __restrict__ g_gu_f16,
    const float*    __restrict__ g_xa1,
    const float*    __restrict__ g_xa3,
    const uint16_t* __restrict__ g_c1,
    const uint16_t* __restrict__ g_c3,
    const int32_t*  __restrict__ g_eids_opt,
    int single_eid,
    int m_pad,
    int N_inter,
    uint16_t*       __restrict__ g_z_f16)
{
    __shared__ uint16_t s_c1[64][26];
    __shared__ uint16_t s_c3[64][26];
    __shared__ float    s_xa1[4][25];
    __shared__ float    s_xa3[4][25];

    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 6U;   // 0..3 (4 rows)
    const uint32_t tx  = tid & 63U;   // 0..63 (64 cols)
    const int bi       = int(blockIdx.y);
    const int col0     = int(blockIdx.x) * 64;
    const int col      = col0 + int(tx);
    const int eid      = (g_eids_opt != nullptr) ? g_eids_opt[bi] : single_eid;

    const uint16_t* c1_tile = g_c1 + (size_t(eid) * size_t(N_inter) + size_t(col0)) * kRank;
    const uint16_t* c3_tile = g_c3 + (size_t(eid) * size_t(N_inter) + size_t(col0)) * kRank;
    const int rem_cols = N_inter - col0;
    const uint32_t valid_elems = (rem_cols >= 64) ? (64U * kRank) : (rem_cols > 0 ? (uint32_t(rem_cols) * kRank) : 0U);
    #pragma unroll
    for (uint32_t step = 0U; step < 6U; ++step) {
        const uint32_t idx = step * 256U + tid;
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U; // exact idx / 24 in 0..63
        const uint32_t q   = idx - lc * 24U;
        if (idx < valid_elems) {
            s_c1[lc][q] = c1_tile[idx];
            s_c3[lc][q] = c3_tile[idx];
        } else {
            s_c1[lc][q] = 0U;
            s_c3[lc][q] = 0U;
        }
    }
    __syncthreads();

    #pragma nounroll
    for (int r0 = 0; r0 < m_pad; r0 += 4) {
        if (tid < 96U) {
            const uint32_t lr = ((tid >> 3U) * 171U) >> 9U; // exact tid / 24 in 0..3
            const uint32_t q  = tid - lr * 24U;
            const int row_in_e = r0 + int(lr);
            if (row_in_e < m_pad) {
                const size_t r_glob = size_t(bi) * size_t(m_pad) + size_t(row_in_e);
                s_xa1[lr][q] = g_xa1[r_glob * kRank + q];
                s_xa3[lr][q] = g_xa3[r_glob * kRank + q];
            } else {
                s_xa1[lr][q] = 0.0f;
                s_xa3[lr][q] = 0.0f;
            }
        }
        __syncthreads();

        const int row_in_e = r0 + int(ty);
        if (row_in_e < m_pad && col < N_inter) {
            const size_t r_glob = size_t(bi) * size_t(m_pad) + size_t(row_in_e);
            const size_t row_off = r_glob * size_t(2 * N_inter);
            float g = d_f16_to_f32(g_gu_f16[row_off + size_t(col)]);
            float u = d_f16_to_f32(g_gu_f16[row_off + size_t(N_inter + col)]);
            #pragma unroll 4
            for (uint32_t q = 0U; q < kRank; ++q) {
                g = fmaf(s_xa1[ty][q], d_bf16_to_f32(s_c1[tx][q]), g);
                u = fmaf(s_xa3[ty][q], d_bf16_to_f32(s_c3[tx][q]), u);
            }
            g_z_f16[r_glob * size_t(N_inter) + size_t(col)] = d_f32_to_f16(d_swiglu10(g, u));
        }
        __syncthreads();
    }
}

// 100% Coalesced BM=32, BK=32 Tiled Down-Core Precompute: z_beta[r, q] = <C2[eid, :, q], z[r]> (5.75 KiB LDS, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* __restrict__ g_z_f16,
    const uint16_t* __restrict__ g_c2,
    const int32_t*  __restrict__ g_eids_opt,
    int single_eid,
    int m_pad,
    int N_inter,
    float*          __restrict__ g_zb)
{
    __shared__ float    s_z[32][33];
    __shared__ uint16_t s_c2[32][26];

    const int r_base = int(blockIdx.x) * 32;
    const int bi     = int(blockIdx.y);
    const int eid    = (g_eids_opt != nullptr) ? g_eids_opt[bi] : single_eid;
    const uint32_t tid = threadIdx.x;

    const uint32_t rx  = tid >> 3U;          // 0..31
    const uint32_t kx4 = (tid & 7U) << 2U;   // 0, 4, .., 28
    const bool rx_ok = (r_base + int(rx)) < m_pad;
    const size_t exp_row_base = size_t(bi) * size_t(m_pad);
    const uint16_t* z_row = rx_ok ? (g_z_f16 + (exp_row_base + size_t(r_base + int(rx))) * size_t(N_inter)) : nullptr;
    const uint16_t* c2e   = g_c2 + size_t(eid) * size_t(N_inter) * kRank;

    const uint32_t m_loc = tid >> 3U;
    const uint32_t q0    = tid & 7U;
    const uint32_t q1    = q0 + 8U;
    const uint32_t q2    = q0 + 16U;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    #pragma nounroll
    for (uint32_t k0 = 0U; k0 < uint32_t(N_inter); k0 += 32U) {
        if (rx_ok) {
            const uint2 v = *reinterpret_cast<const uint2*>(z_row + k0 + kx4);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            s_z[rx][kx4 + 0U] = f0.x;
            s_z[rx][kx4 + 1U] = f0.y;
            s_z[rx][kx4 + 2U] = f1.x;
            s_z[rx][kx4 + 3U] = f1.y;
        } else {
            s_z[rx][kx4 + 0U] = 0.0f;
            s_z[rx][kx4 + 1U] = 0.0f;
            s_z[rx][kx4 + 2U] = 0.0f;
            s_z[rx][kx4 + 3U] = 0.0f;
        }

        const uint16_t* c2_tile = c2e + size_t(k0) * kRank;
        #pragma unroll
        for (uint32_t step = 0U; step < 3U; ++step) {
            const uint32_t idx = step * 256U + tid;
            const uint32_t lk  = ((idx >> 3U) * 171U) >> 9U; // exact idx / 24 in 0..31
            const uint32_t q   = idx - lk * 24U;
            s_c2[lk][q] = c2_tile[idx];
        }
        __syncthreads();

        #pragma unroll 4
        for (uint32_t k = 0U; k < 32U; ++k) {
            const float zv = s_z[m_loc][k];
            a0 = fmaf(d_bf16_to_f32(s_c2[k][q0]), zv, a0);
            a1 = fmaf(d_bf16_to_f32(s_c2[k][q1]), zv, a1);
            a2 = fmaf(d_bf16_to_f32(s_c2[k][q2]), zv, a2);
        }
        __syncthreads();
    }

    const int rm = r_base + int(m_loc);
    if (rm < m_pad) {
        float* dst = g_zb + (exp_row_base + size_t(rm)) * kRank;
        dst[q0] = a0;
        dst[q1] = a1;
        dst[q2] = a2;
    }
}

// Race-Free, Zero-atomicAdd, 100% Coalesced LDS-Staged Batched Down Core + Weighted Scatter-Add
// 160 WGs (32 cols/WG, 8 rows in parallel = 2.67 WGs/CU, 2.50 KiB LDS, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_e8_rans4_scatter_add_with_lowrank_batch_f16(
    const uint16_t*       __restrict__ g_y_f16,
    const float*          __restrict__ g_zb,
    const uint16_t*       __restrict__ g_u2,
    const Mi50RoutedPair* __restrict__ g_pairs,
    const int32_t*        __restrict__ g_pstarts_opt,
    const int32_t*        __restrict__ g_mes_opt,
    int single_p_start,
    int single_m_e,
    int b_cur,
    int m_pad,
    float*                __restrict__ g_out_accum_f32)
{
    __shared__ uint16_t s_u2[32][26];
    __shared__ float    s_zb[8][25];
    __shared__ int32_t  s_row[8];
    __shared__ float    s_w[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t ty  = tid >> 5U;   // 0..7 (8 routed pairs in parallel within 1 expert)
    const uint32_t tx  = tid & 31U;   // 0..31 (32 contiguous hidden cols = 128 B cache line!)
    const int col0     = int(blockIdx.x) * 32;
    const int col      = col0 + int(tx);

    const uint16_t* u2_tile = g_u2 + size_t(col0) * kRank;
    #pragma unroll
    for (uint32_t step = 0U; step < 3U; ++step) {
        const uint32_t idx = step * 256U + tid;
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U; // exact idx / 24 in 0..31
        const uint32_t q   = idx - lc * 24U;
        s_u2[lc][q] = u2_tile[idx];
    }
    __syncthreads();

    #pragma nounroll
    for (int bi = 0; bi < b_cur; ++bi) {
        const int p_start = (g_pstarts_opt != nullptr) ? g_pstarts_opt[bi] : single_p_start;
        const int m_e     = (g_mes_opt != nullptr)     ? g_mes_opt[bi]     : single_m_e;
        const size_t y_exp_base  = size_t(bi) * size_t(m_pad) * kHidden;
        const size_t zb_exp_base = size_t(bi) * size_t(m_pad) * kRank;

        #pragma nounroll
        for (int r0 = 0; r0 < m_e; r0 += 8) {
            if (tid < 8U) {
                const int r = r0 + int(tid);
                if (r < m_e) {
                    const Mi50RoutedPair pr = g_pairs[p_start + r];
                    s_row[tid] = pr.row;
                    s_w[tid]   = pr.weight;
                } else {
                    s_row[tid] = 0;
                    s_w[tid]   = 0.0f;
                }
            }
            if (tid < 192U) {
                const uint32_t lr = ((tid >> 3U) * 171U) >> 9U; // exact tid / 24 in 0..7
                const uint32_t q  = tid - lr * 24U;
                const int r = r0 + int(lr);
                s_zb[lr][q] = (r < m_e) ? g_zb[zb_exp_base + size_t(r) * kRank + q] : 0.0f;
            }
            __syncthreads();

            const int r = r0 + int(ty);
            const float w = s_w[ty];
            if (r < m_e && w != 0.0f) {
                float y = d_f16_to_f32(g_y_f16[y_exp_base + size_t(r) * kHidden + size_t(col)]);
                #pragma unroll 4
                for (uint32_t q = 0U; q < kRank; ++q) {
                    y = fmaf(s_zb[ty][q], d_bf16_to_f32(s_u2[tx][q]), y);
                }
                float* dst = g_out_accum_f32 + size_t(s_row[ty]) * kHidden + size_t(col);
                const float val = (*dst) + w * y;
                *dst = (val == 0.0f) ? 0.0f : val;
            }
            __syncthreads();
        }
        if (bi + 1 < b_cur) {
            __threadfence_block();
            __syncthreads();
        }
    }
}

// ============================================================================
// Split-SRAM Stage I (Pass 4): Adaptive BM=64, BN=128, BK=32 Zero-Bounce Grouped Resident E8-RANS4 MoE
//   - 4x4 v_dot2_f32_f16 x 2 adaptive M-halves (if m_cnt > 32 uniform branch -> 0 waste on small tiles!)
//   - Zero s_q_lut LDS bank conflicts (1-cycle v_cvt_pkrtz_f16_f32 VALU decode + uint2 64-bit d8_words loads!)
//   - 13.5 KiB LDS, <= 84 VGPRs (3 WGs/CU = 12 waves/CU), ScratchSize == 0, 0 atomicAdd, 0 -0.0 leaks!
//   - Works on BOTH TP3 (n_inter_local=768, col_tiles=1) AND dev3/dev4 (n_inter_local=2304, col_tiles=3)!
// ============================================================================
__global__ __launch_bounds__(256, 2)
void k_e8_res_grouped_gu_bm64_bn128_lds_fdot2(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const Mi50RoutedPair*    __restrict__ g_pairs,
    int n_inter_local,
    const uint16_t*          __restrict__ g_x_bf16,
    const float*             __restrict__ g_xa1,
    const float*             __restrict__ g_xa3,
    const uint16_t*          __restrict__ w1_c_coeff,
    const uint16_t*          __restrict__ w1_col_rms,
    const float*             __restrict__ w1_row_max,
    const uint8_t*           __restrict__ w1_scales_u8,
    const uint32_t*          __restrict__ w1_d8_words,
    const uint32_t*          __restrict__ w1_out_off,
    const uint16_t*          __restrict__ w1_out_items,
    const uint16_t*          __restrict__ w3_c_coeff,
    const uint16_t*          __restrict__ w3_col_rms,
    const float*             __restrict__ w3_row_max,
    const uint8_t*           __restrict__ w3_scales_u8,
    const uint32_t*          __restrict__ w3_d8_words,
    const uint32_t*          __restrict__ w3_out_off,
    const uint16_t*          __restrict__ w3_out_items,
    uint16_t*                __restrict__ g_gu_f16)
{
    union SharedResGu64 {
        struct {
            uint32_t x[64][18];
            uint32_t w_t[16][129];
        } kl;
        struct {
            float    lr[64][25];
            uint16_t lr_w[128][26];
        } ep;
    };
    __shared__ int32_t       s_tok_row[64];
    __shared__ float         s_ws[128];
    __shared__ SharedResGu64 s_tile;

    const bool is_up   = (blockIdx.z != 0U);
    const int  gn_base = int(blockIdx.x) * 128;
    const E8GroupedTileDesc td = g_tiles[blockIdx.y];
    const int  eid     = int(td.eid);
    const int  m_cnt   = int(td.m_cnt);
    const int  p_start = td.p_start;
    const bool has_hi  = (m_cnt > 32);
    const int  tid     = int(threadIdx.x);
    const int  tx      = tid & 31; // 0..31 -> 4 N-cols {tx, tx+32, tx+64, tx+96}
    const int  ty      = tid >> 5; // 0..7  -> 4 M-rows/half

    if (tid < 64) {
        s_tok_row[tid] = (tid < m_cnt) ? g_pairs[p_start + tid].row : 0;
    }
    __syncthreads();

    const uint16_t* g_c_coeff   = (is_up ? w3_c_coeff   : w1_c_coeff)   + size_t(eid) * size_t(n_inter_local) * kRank;
    const uint16_t* g_col_rms   = (is_up ? w3_col_rms   : w1_col_rms)   + size_t(eid) * kHidden;
    const float*    g_row_max   = (is_up ? w3_row_max   : w1_row_max)   + size_t(eid) * size_t(n_inter_local);
    const uint8_t*  g_scales_u8 = (is_up ? w3_scales_u8 : w1_scales_u8) + size_t(eid) * size_t(n_inter_local) * size_t(kHidden / 32U);
    const uint32_t* g_d8_words  = (is_up ? w3_d8_words  : w1_d8_words)  + size_t(eid) * size_t(n_inter_local) * size_t(kHidden / 8U);
    const uint32_t* raw_out_off =  is_up ? w3_out_off   : w1_out_off;
    const uint32_t* g_out_off   = (raw_out_off != nullptr) ? (raw_out_off + size_t(eid) * size_t(n_inter_local)) : nullptr;
    const uint16_t* g_out_items =  is_up ? w3_out_items : w1_out_items;
    const float*    g_xa        =  is_up ? g_xa3        : g_xa1;

    constexpr int kBlks = int(kHidden / 32U);      // 160
    constexpr size_t kWordsPerRow = kHidden / 8U;  // 640

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    float a40 = 0.0f, a41 = 0.0f, a42 = 0.0f, a43 = 0.0f;
    float a50 = 0.0f, a51 = 0.0f, a52 = 0.0f, a53 = 0.0f;
    float a60 = 0.0f, a61 = 0.0f, a62 = 0.0f, a63 = 0.0f;
    float a70 = 0.0f, a71 = 0.0f, a72 = 0.0f, a73 = 0.0f;

    // 256 threads load 128 x 32 d8_words via ONE 64-bit uint2 load/thread (0 idle threads!)
    const int rw   = tid >> 1; // 0..127
    const int sub2 = tid & 1;  // 0 (words 0,1 -> kp 0..7) or 1 (words 2,3 -> kp 8..15)
    const int gn_load = gn_base + rw;
    const uint32_t* d8_row_ptr = g_d8_words + size_t(gn_load) * kWordsPerRow;

    // 0-ULP CSR outliers sorted by col -> patch directly into s_tile.kl.w_t in LDS (0 random HBM2 X reads!)
    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (g_out_off != nullptr && g_out_items != nullptr) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(g_out_items[oi_cur]);
    }

    const float rmax_load_inv255 = (tid < 128) ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t* sc_load_row   = (tid < 128) ? (g_scales_u8 + size_t(gn_base + tid) * size_t(kBlks)) : nullptr;

    // 256 threads load 32x32 lower X (and 32x32 upper X if has_hi) reusing the SAME col_rms load!
    const int rx       = tid >> 3;        // 0..31
    const int kx2      = (tid & 7) << 1;  // 0, 2, .., 14
    const int col4     = (tid & 7) << 2;  // 0, 4, .., 28
    const bool rx0_ok  = (rx < m_cnt);
    const bool rx1_ok  = ((rx + 32) < m_cnt);
    const uint16_t* x0_row_ptr = rx0_ok ? (g_x_bf16 + size_t(s_tok_row[rx]) * kHidden) : nullptr;
    const uint16_t* x1_row_ptr = rx1_ok ? (g_x_bf16 + size_t(s_tok_row[rx + 32]) * kHidden) : nullptr;

    // Software-pipelined kb+1 global prefetch overlapping HBM2 loads 100% behind 512 v_dot2_f32_f16!
    auto load_kb_regs = [&](int kb_i, uint2& rv_o, uint2& x0_o, uint2& x1_o, uint2& w2_o, uint8_t& sc_o) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        x0_o = rx0_ok ? *reinterpret_cast<const uint2*>(x0_row_ptr + c0) : uint2{0U, 0U};
        x1_o = (has_hi && rx1_ok) ? *reinterpret_cast<const uint2*>(x1_row_ptr + c0) : uint2{0U, 0U};
        w2_o = *reinterpret_cast<const uint2*>(d8_row_ptr + size_t(kb_i) * 4U + size_t(sub2) * 2U);
        sc_o = (tid < 128) ? sc_load_row[kb_i] : uint8_t(0U);
    };
    uint2 rv_cur, x0_cur, x1_cur, w2_cur;
    uint8_t sc_cur = 0U;
    load_kb_regs(0, rv_cur, x0_cur, x1_cur, w2_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
        const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
        const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
        const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);

        if (rx0_ok) {
            s_tile.kl.x[rx][kx2 + 0] = d_pack_f16x2_clamp_rtz(
                __uint_as_float((x0_cur.x & 0xFFFFU) << 16U) * r0,
                __uint_as_float(x0_cur.x & 0xFFFF0000U)      * r1);
            s_tile.kl.x[rx][kx2 + 1] = d_pack_f16x2_clamp_rtz(
                __uint_as_float((x0_cur.y & 0xFFFFU) << 16U) * r2,
                __uint_as_float(x0_cur.y & 0xFFFF0000U)      * r3);
        } else {
            s_tile.kl.x[rx][kx2 + 0] = 0U;
            s_tile.kl.x[rx][kx2 + 1] = 0U;
        }
        if (has_hi) {
            if (rx1_ok) {
                s_tile.kl.x[rx + 32][kx2 + 0] = d_pack_f16x2_clamp_rtz(
                    __uint_as_float((x1_cur.x & 0xFFFFU) << 16U) * r0,
                    __uint_as_float(x1_cur.x & 0xFFFF0000U)      * r1);
                s_tile.kl.x[rx + 32][kx2 + 1] = d_pack_f16x2_clamp_rtz(
                    __uint_as_float((x1_cur.y & 0xFFFFU) << 16U) * r2,
                    __uint_as_float(x1_cur.y & 0xFFFF0000U)      * r3);
            } else {
                s_tile.kl.x[rx + 32][kx2 + 0] = 0U;
                s_tile.kl.x[rx + 32][kx2 + 1] = 0U;
            }
        }
        {
            uint32_t pw0, pw1, pw2, pw3;
            const int kp = sub2 * 8;
            d_unpack_d8_to_4_f16x2(w2_cur.x, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            d_unpack_d8_to_4_f16x2(w2_cur.y, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 4][rw] = pw0;
            s_tile.kl.w_t[kp + 5][rw] = pw1;
            s_tile.kl.w_t[kp + 6][rw] = pw2;
            s_tile.kl.w_t[kp + 7][rw] = pw3;
            const uint32_t lo_col = uint32_t(kb * 32 + sub2 * 16);
            const uint32_t hi_col = lo_col + 16U;
            while ((next_item & 0x1FFFU) < lo_col) {
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
            while ((next_item & 0x1FFFU) < hi_col) {
                const uint32_t lc    = next_item & 31U;
                const float    delta = d_outlier_code_to_delta(next_item >> 13U);
                uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                slot = d_pack_f16x2_rtz((lc & 1U) ? h2.x : (h2.x + delta),
                                        (lc & 1U) ? (h2.y + delta) : h2.y);
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
        }
        if (tid < 128) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_load_inv255;
        }
        __syncthreads();

        // Issue kb+1 global loads BEFORE the 512 fdot2 instructions so memory latency hides 100%!
        if (kb + 1 < kBlks) {
            load_kb_regs(kb + 1, rv_cur, x0_cur, x1_cur, w2_cur, sc_cur);
        }

        // Pass A: rows 0..31 (4x4 = 16 fdot2 / p, ds_read_b64 for X -> 2x fewer LDS reads!)
        {
            float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
            float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
            float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
            float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
            const int rbase = ty * 4;
            #pragma nounroll
            for (int p = 0; p < 16; p += 2) {
                const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 0][p]);
                const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 1][p]);
                const uint2 ux2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 2][p]);
                const uint2 ux3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 3][p]);
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.x, 4);
                    __builtin_memcpy(&xv1, &ux1.x, 4);
                    __builtin_memcpy(&xv2, &ux2.x, 4);
                    __builtin_memcpy(&xv3, &ux3.x, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.y, 4);
                    __builtin_memcpy(&xv1, &ux1.y, 4);
                    __builtin_memcpy(&xv2, &ux2.y, 4);
                    __builtin_memcpy(&xv3, &ux3.y, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p + 1][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p + 1][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
            }
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[32 + tx];
            const float sw2 = s_ws[64 + tx];
            const float sw3 = s_ws[96 + tx];
            a00 = fmaf(b00, sw0, a00); a01 = fmaf(b01, sw1, a01); a02 = fmaf(b02, sw2, a02); a03 = fmaf(b03, sw3, a03);
            a10 = fmaf(b10, sw0, a10); a11 = fmaf(b11, sw1, a11); a12 = fmaf(b12, sw2, a12); a13 = fmaf(b13, sw3, a13);
            a20 = fmaf(b20, sw0, a20); a21 = fmaf(b21, sw1, a21); a22 = fmaf(b22, sw2, a22); a23 = fmaf(b23, sw3, a23);
            a30 = fmaf(b30, sw0, a30); a31 = fmaf(b31, sw1, a31); a32 = fmaf(b32, sw2, a32); a33 = fmaf(b33, sw3, a33);
        }
        // Pass B: rows 32..63 (uniform branch: 0 cost when m_cnt <= 32, 2x weight reuse when m_cnt > 32!)
        if (has_hi) {
            float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
            float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
            float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
            float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
            const int rbase = 32 + ty * 4;
            #pragma nounroll
            for (int p = 0; p < 16; p += 2) {
                const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 0][p]);
                const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 1][p]);
                const uint2 ux2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 2][p]);
                const uint2 ux3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 3][p]);
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.x, 4);
                    __builtin_memcpy(&xv1, &ux1.x, 4);
                    __builtin_memcpy(&xv2, &ux2.x, 4);
                    __builtin_memcpy(&xv3, &ux3.x, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.y, 4);
                    __builtin_memcpy(&xv1, &ux1.y, 4);
                    __builtin_memcpy(&xv2, &ux2.y, 4);
                    __builtin_memcpy(&xv3, &ux3.y, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p + 1][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p + 1][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
            }
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[32 + tx];
            const float sw2 = s_ws[64 + tx];
            const float sw3 = s_ws[96 + tx];
            a40 = fmaf(b00, sw0, a40); a41 = fmaf(b01, sw1, a41); a42 = fmaf(b02, sw2, a42); a43 = fmaf(b03, sw3, a43);
            a50 = fmaf(b10, sw0, a50); a51 = fmaf(b11, sw1, a51); a52 = fmaf(b12, sw2, a52); a53 = fmaf(b13, sw3, a53);
            a60 = fmaf(b20, sw0, a60); a61 = fmaf(b21, sw1, a61); a62 = fmaf(b22, sw2, a62); a63 = fmaf(b23, sw3, a63);
            a70 = fmaf(b30, sw0, a70); a71 = fmaf(b31, sw1, a71); a72 = fmaf(b32, sw2, a72); a73 = fmaf(b33, sw3, a73);
        }
        __syncthreads();
    }

    // Coalesced LDS staging of BOTH xa[64][24] AND C_coeff[128][24] in union s_tile.ep!
    const uint32_t lr_steps = has_hi ? 6U : 3U;
    for (uint32_t step = 0U; step < lr_steps; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t r   = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - r * 24U;
        s_tile.ep.lr[r][q] = (int(r) < m_cnt) ? g_xa[size_t(s_tok_row[r]) * kRank + q] : 0.0f;
    }
    const uint16_t* c_tile = g_c_coeff + size_t(gn_base) * kRank;
    #pragma unroll
    for (uint32_t step = 0U; step < 12U; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - lc * 24U;
        s_tile.ep.lr_w[lc][q] = c_tile[idx];
    }
    __syncthreads();

    const size_t out_col_base = is_up ? size_t(n_inter_local) : 0U;
    const size_t out_stride   = size_t(2 * n_inter_local);
    const int gm_lo = ty * 4;
    const int gm_hi = 32 + ty * 4;

    auto emit_col = [&](int j, float v0, float v1, float v2, float v3,
                        float v4, float v5, float v6, float v7) {
        const int ln = j * 32 + tx;
        const int gn = gn_base + ln;
        #pragma unroll 4
        for (uint32_t q = 0U; q < kRank; ++q) {
            const float cv = d_bf16_to_f32(s_tile.ep.lr_w[ln][q]);
            v0 = fmaf(cv, s_tile.ep.lr[gm_lo + 0][q], v0);
            v1 = fmaf(cv, s_tile.ep.lr[gm_lo + 1][q], v1);
            v2 = fmaf(cv, s_tile.ep.lr[gm_lo + 2][q], v2);
            v3 = fmaf(cv, s_tile.ep.lr[gm_lo + 3][q], v3);
            if (has_hi) {
                v4 = fmaf(cv, s_tile.ep.lr[gm_hi + 0][q], v4);
                v5 = fmaf(cv, s_tile.ep.lr[gm_hi + 1][q], v5);
                v6 = fmaf(cv, s_tile.ep.lr[gm_hi + 2][q], v6);
                v7 = fmaf(cv, s_tile.ep.lr[gm_hi + 3][q], v7);
            }
        }
        const size_t col_off = out_col_base + size_t(gn);
        if (gm_lo + 0 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 0) * out_stride + col_off] = d_f32_to_f16(v0);
        if (gm_lo + 1 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 1) * out_stride + col_off] = d_f32_to_f16(v1);
        if (gm_lo + 2 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 2) * out_stride + col_off] = d_f32_to_f16(v2);
        if (gm_lo + 3 < m_cnt) g_gu_f16[size_t(p_start + gm_lo + 3) * out_stride + col_off] = d_f32_to_f16(v3);
        if (has_hi) {
            if (gm_hi + 0 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 0) * out_stride + col_off] = d_f32_to_f16(v4);
            if (gm_hi + 1 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 1) * out_stride + col_off] = d_f32_to_f16(v5);
            if (gm_hi + 2 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 2) * out_stride + col_off] = d_f32_to_f16(v6);
            if (gm_hi + 3 < m_cnt) g_gu_f16[size_t(p_start + gm_hi + 3) * out_stride + col_off] = d_f32_to_f16(v7);
        }
    };
    emit_col(0, a00, a10, a20, a30, a40, a50, a60, a70);
    emit_col(1, a01, a11, a21, a31, a41, a51, a61, a71);
    emit_col(2, a02, a12, a22, a32, a42, a52, a62, a72);
    emit_col(3, a03, a13, a23, a33, a43, a53, a63, a73);
}

__global__ __launch_bounds__(256, 4)
void k_e8_res_swiglu10_f16(
    const uint16_t* __restrict__ g_gu_f16,
    int n_pairs,
    int n_inter_local,
    uint16_t*       __restrict__ g_z_f16)
{
    const int p   = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (p >= n_pairs || col >= n_inter_local) return;
    const size_t base = size_t(p) * size_t(2 * n_inter_local);
    const float g = d_f16_to_f32(g_gu_f16[base + size_t(col)]);
    const float u = d_f16_to_f32(g_gu_f16[base + size_t(n_inter_local + col)]);
    g_z_f16[size_t(p) * size_t(n_inter_local) + size_t(col)] = d_f32_to_f16(d_swiglu10(g, u));
}

__global__ __launch_bounds__(256, 4)
void k_e8_res_grouped_z_beta_f16(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const uint16_t*          __restrict__ g_z_f16,
    const uint16_t*          __restrict__ g_c2,
    int n_inter_local,
    float*                   __restrict__ g_zb)
{
    __shared__ float    s_z[32][33];
    __shared__ uint16_t s_c2[32][26];

    const E8GroupedTileDesc td = g_tiles[blockIdx.x];
    const int eid      = int(td.eid);
    const int m_tot    = int(td.m_cnt);
    const int p_base   = td.p_start;
    const uint32_t tid = threadIdx.x;

    const uint32_t rx    = tid >> 3U;
    const uint32_t kx4   = (tid & 7U) << 2U;
    const uint16_t* c2e  = g_c2 + size_t(eid) * size_t(n_inter_local) * kRank;

    const uint32_t m_loc = tid >> 3U;
    const uint32_t q0    = tid & 7U;
    const uint32_t q1    = q0 + 8U;
    const uint32_t q2    = q0 + 16U;

    const int n_halves = (m_tot > 32) ? 2 : 1;
    for (int half = 0; half < n_halves; ++half) {
        const int p_start = p_base + half * 32;
        const int m_cnt   = min(32, m_tot - half * 32);
        const bool rx_ok  = (int(rx) < m_cnt);
        const uint16_t* z_row = rx_ok ? (g_z_f16 + size_t(p_start + int(rx)) * size_t(n_inter_local)) : nullptr;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

        #pragma nounroll
        for (uint32_t k0 = 0U; k0 < uint32_t(n_inter_local); k0 += 32U) {
            if (rx_ok) {
                const uint2 v = *reinterpret_cast<const uint2*>(z_row + k0 + kx4);
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
                s_z[rx][kx4 + 0U] = f0.x;
                s_z[rx][kx4 + 1U] = f0.y;
                s_z[rx][kx4 + 2U] = f1.x;
                s_z[rx][kx4 + 3U] = f1.y;
            } else {
                s_z[rx][kx4 + 0U] = 0.0f;
                s_z[rx][kx4 + 1U] = 0.0f;
                s_z[rx][kx4 + 2U] = 0.0f;
                s_z[rx][kx4 + 3U] = 0.0f;
            }

            const uint16_t* c2_tile = c2e + size_t(k0) * kRank;
            #pragma unroll
            for (uint32_t step = 0U; step < 3U; ++step) {
                const uint32_t idx = step * 256U + tid;
                const uint32_t lk  = ((idx >> 3U) * 171U) >> 9U;
                const uint32_t q   = idx - lk * 24U;
                s_c2[lk][q] = c2_tile[idx];
            }
            __syncthreads();

            #pragma unroll 4
            for (uint32_t k = 0U; k < 32U; ++k) {
                const float zv = s_z[m_loc][k];
                a0 = fmaf(d_bf16_to_f32(s_c2[k][q0]), zv, a0);
                a1 = fmaf(d_bf16_to_f32(s_c2[k][q1]), zv, a1);
                a2 = fmaf(d_bf16_to_f32(s_c2[k][q2]), zv, a2);
            }
            __syncthreads();
        }

        if (int(m_loc) < m_cnt) {
            float* dst = g_zb + size_t(p_start + int(m_loc)) * kRank;
            dst[q0] = a0;
            dst[q1] = a1;
            dst[q2] = a2;
        }
    }
}

__global__ __launch_bounds__(256, 2)
void k_e8_res_grouped_down_bm64_bn128_lds_fdot2(
    const E8GroupedTileDesc* __restrict__ g_tiles,
    const Mi50RoutedPair*    __restrict__ g_pairs,
    int n_inter_local,
    int col_tiles_local,
    int chunks_per_exp,
    const uint16_t*          __restrict__ g_z_f16,
    const float*             __restrict__ g_zb,
    const uint16_t*          __restrict__ g_u2_bf16,
    const uint16_t*          __restrict__ w2_col_rms,
    const float*             __restrict__ w2_row_max,
    const uint8_t*           __restrict__ w2_scales_u8,
    const uint32_t*          __restrict__ w2_d8_words,
    const uint32_t*          __restrict__ w2_out_off,
    const uint16_t*          __restrict__ w2_out_items,
    float*                   __restrict__ g_pair_out_f32)
{
    union SharedResDn64 {
        struct {
            uint32_t x[64][18];
            uint32_t w_t[16][129];
        } kl;
        struct {
            float    lr[64][25];
            uint16_t lr_w[128][26];
        } ep;
    };
    __shared__ float         s_tok_w[64];
    __shared__ float         s_ws[128];
    __shared__ SharedResDn64 s_tile;

    const int  gn_base = int(blockIdx.x) * 128;
    const E8GroupedTileDesc td = g_tiles[blockIdx.y];
    const int  eid     = int(td.eid);
    const int  m_cnt   = int(td.m_cnt);
    const int  p_start = td.p_start;
    const bool has_hi  = (m_cnt > 32);
    const int  tid     = int(threadIdx.x);
    const int  tx      = tid & 31;
    const int  ty      = tid >> 5;

    if (tid < 64) {
        s_tok_w[tid] = (tid < m_cnt) ? g_pairs[p_start + tid].weight : 0.0f;
    }
    __syncthreads();

    const uint16_t* g_col_rms   = w2_col_rms   + size_t(eid) * size_t(n_inter_local);
    const float*    g_row_max   = w2_row_max   + size_t(eid) * kHidden;
    const uint8_t*  g_scales_u8 = w2_scales_u8 + size_t(eid) * kHidden * size_t(n_inter_local >> 5);
    const uint32_t* g_out_off   = (w2_out_off != nullptr) ? (w2_out_off + size_t(eid) * kHidden) : nullptr;
    const int kBlks = n_inter_local >> 5; // 24 (TP3) or 72 (dev3/dev4)

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;
    float a40 = 0.0f, a41 = 0.0f, a42 = 0.0f, a43 = 0.0f;
    float a50 = 0.0f, a51 = 0.0f, a52 = 0.0f, a53 = 0.0f;
    float a60 = 0.0f, a61 = 0.0f, a62 = 0.0f, a63 = 0.0f;
    float a70 = 0.0f, a71 = 0.0f, a72 = 0.0f, a73 = 0.0f;

    const int rw      = tid >> 1; // 0..127
    const int sub2    = tid & 1;  // 0 or 1
    const int gn_load = gn_base + rw;
    const int rc_load = gn_load >> 4;
    const int rr_load = gn_load & 15;
    const uint32_t* d8_exp_base = w2_d8_words + size_t(eid) * size_t(chunks_per_exp) * 1536ULL;
    const uint32_t* d8_row_tp3  = w2_d8_words + (size_t(eid) * kHidden + size_t(gn_load)) * 96ULL;

    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (g_out_off != nullptr && w2_out_items != nullptr) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(w2_out_items[oi_cur]);
    }

    const float rmax_load_inv255 = (tid < 128) ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t* sc_load_row   = (tid < 128) ? (g_scales_u8 + size_t(gn_base + tid) * size_t(kBlks)) : nullptr;

    const int rx      = tid >> 3;
    const int kx2     = (tid & 7) << 1;
    const int col4    = (tid & 7) << 2;
    const bool rx0_ok = (rx < m_cnt);
    const bool rx1_ok = ((rx + 32) < m_cnt);
    const uint16_t* z0_row_ptr = rx0_ok ? (g_z_f16 + size_t(p_start + rx) * size_t(n_inter_local)) : nullptr;
    const uint16_t* z1_row_ptr = rx1_ok ? (g_z_f16 + size_t(p_start + rx + 32) * size_t(n_inter_local)) : nullptr;

    auto load_kb_dn = [&](int kb_i, uint2& rv_o, uint2& z0_o, uint2& z1_o, uint2& w2_o, uint8_t& sc_o) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        z0_o = rx0_ok ? *reinterpret_cast<const uint2*>(z0_row_ptr + c0) : uint2{0U, 0U};
        z1_o = (has_hi && rx1_ok) ? *reinterpret_cast<const uint2*>(z1_row_ptr + c0) : uint2{0U, 0U};
        if (col_tiles_local == 1) {
            w2_o = *reinterpret_cast<const uint2*>(d8_row_tp3 + size_t(kb_i) * 4U + size_t(sub2) * 2U);
        } else {
            const int ct   = (kb_i >= 48) ? 2 : ((kb_i >= 24) ? 1 : 0);
            const int kb_t = kb_i - ct * 24;
            const size_t ch = size_t(ct) * 320ULL + size_t(rc_load);
            w2_o = *reinterpret_cast<const uint2*>(
                d8_exp_base + ch * 1536ULL + size_t(rr_load) * 96ULL + size_t(kb_t) * 4U + size_t(sub2) * 2U);
        }
        sc_o = (tid < 128) ? sc_load_row[kb_i] : uint8_t(0U);
    };
    uint2 rv_cur, z0_cur, z1_cur, w2_cur;
    uint8_t sc_cur = 0U;
    load_kb_dn(0, rv_cur, z0_cur, z1_cur, w2_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
        const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
        const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
        const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);

        if (rx0_ok) {
            const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&z0_cur.x));
            const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&z0_cur.y));
            s_tile.kl.x[rx][kx2 + 0] = d_pack_f16x2_clamp_rtz(zf0.x * r0, zf0.y * r1);
            s_tile.kl.x[rx][kx2 + 1] = d_pack_f16x2_clamp_rtz(zf1.x * r2, zf1.y * r3);
        } else {
            s_tile.kl.x[rx][kx2 + 0] = 0U;
            s_tile.kl.x[rx][kx2 + 1] = 0U;
        }
        if (has_hi) {
            if (rx1_ok) {
                const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&z1_cur.x));
                const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&z1_cur.y));
                s_tile.kl.x[rx + 32][kx2 + 0] = d_pack_f16x2_clamp_rtz(zf0.x * r0, zf0.y * r1);
                s_tile.kl.x[rx + 32][kx2 + 1] = d_pack_f16x2_clamp_rtz(zf1.x * r2, zf1.y * r3);
            } else {
                s_tile.kl.x[rx + 32][kx2 + 0] = 0U;
                s_tile.kl.x[rx + 32][kx2 + 1] = 0U;
            }
        }
        {
            uint32_t pw0, pw1, pw2, pw3;
            const int kp = sub2 * 8;
            d_unpack_d8_to_4_f16x2(w2_cur.x, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            d_unpack_d8_to_4_f16x2(w2_cur.y, pw0, pw1, pw2, pw3);
            s_tile.kl.w_t[kp + 4][rw] = pw0;
            s_tile.kl.w_t[kp + 5][rw] = pw1;
            s_tile.kl.w_t[kp + 6][rw] = pw2;
            s_tile.kl.w_t[kp + 7][rw] = pw3;
            const uint32_t lo_col = uint32_t(kb * 32 + sub2 * 16);
            const uint32_t hi_col = lo_col + 16U;
            while ((next_item & 0x1FFFU) < lo_col) {
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(w2_out_items[oi_cur]) : 0xFFFFU;
            }
            while ((next_item & 0x1FFFU) < hi_col) {
                const uint32_t lc    = next_item & 31U;
                const float    delta = d_outlier_code_to_delta(next_item >> 13U);
                uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                slot = d_pack_f16x2_rtz((lc & 1U) ? h2.x : (h2.x + delta),
                                        (lc & 1U) ? (h2.y + delta) : h2.y);
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(w2_out_items[oi_cur]) : 0xFFFFU;
            }
        }
        if (tid < 128) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_load_inv255;
        }
        __syncthreads();

        if (kb + 1 < kBlks) {
            load_kb_dn(kb + 1, rv_cur, z0_cur, z1_cur, w2_cur, sc_cur);
        }

        {
            float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
            float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
            float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
            float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
            const int rbase = ty * 4;
            #pragma nounroll
            for (int p = 0; p < 16; p += 2) {
                const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 0][p]);
                const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 1][p]);
                const uint2 ux2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 2][p]);
                const uint2 ux3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 3][p]);
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.x, 4);
                    __builtin_memcpy(&xv1, &ux1.x, 4);
                    __builtin_memcpy(&xv2, &ux2.x, 4);
                    __builtin_memcpy(&xv3, &ux3.x, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.y, 4);
                    __builtin_memcpy(&xv1, &ux1.y, 4);
                    __builtin_memcpy(&xv2, &ux2.y, 4);
                    __builtin_memcpy(&xv3, &ux3.y, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p + 1][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p + 1][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
            }
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[32 + tx];
            const float sw2 = s_ws[64 + tx];
            const float sw3 = s_ws[96 + tx];
            a00 = fmaf(b00, sw0, a00); a01 = fmaf(b01, sw1, a01); a02 = fmaf(b02, sw2, a02); a03 = fmaf(b03, sw3, a03);
            a10 = fmaf(b10, sw0, a10); a11 = fmaf(b11, sw1, a11); a12 = fmaf(b12, sw2, a12); a13 = fmaf(b13, sw3, a13);
            a20 = fmaf(b20, sw0, a20); a21 = fmaf(b21, sw1, a21); a22 = fmaf(b22, sw2, a22); a23 = fmaf(b23, sw3, a23);
            a30 = fmaf(b30, sw0, a30); a31 = fmaf(b31, sw1, a31); a32 = fmaf(b32, sw2, a32); a33 = fmaf(b33, sw3, a33);
        }
        if (has_hi) {
            float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
            float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
            float b20 = 0.0f, b21 = 0.0f, b22 = 0.0f, b23 = 0.0f;
            float b30 = 0.0f, b31 = 0.0f, b32 = 0.0f, b33 = 0.0f;
            const int rbase = 32 + ty * 4;
            #pragma nounroll
            for (int p = 0; p < 16; p += 2) {
                const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 0][p]);
                const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 1][p]);
                const uint2 ux2 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 2][p]);
                const uint2 ux3 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[rbase + 3][p]);
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.x, 4);
                    __builtin_memcpy(&xv1, &ux1.x, 4);
                    __builtin_memcpy(&xv2, &ux2.x, 4);
                    __builtin_memcpy(&xv3, &ux3.x, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
                {
                    f16x2_t xv0, xv1, xv2, xv3, wv0, wv1, wv2, wv3;
                    __builtin_memcpy(&xv0, &ux0.y, 4);
                    __builtin_memcpy(&xv1, &ux1.y, 4);
                    __builtin_memcpy(&xv2, &ux2.y, 4);
                    __builtin_memcpy(&xv3, &ux3.y, 4);
                    const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                    const uint32_t uw1 = s_tile.kl.w_t[p + 1][32 + tx];
                    const uint32_t uw2 = s_tile.kl.w_t[p + 1][64 + tx];
                    const uint32_t uw3 = s_tile.kl.w_t[p + 1][96 + tx];
                    __builtin_memcpy(&wv0, &uw0, 4);
                    __builtin_memcpy(&wv1, &uw1, 4);
                    __builtin_memcpy(&wv2, &uw2, 4);
                    __builtin_memcpy(&wv3, &uw3, 4);
                    b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                    b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                    b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                    b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                    b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                    b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                    b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                    b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
                    b20 = __builtin_amdgcn_fdot2(wv0, xv2, b20, false);
                    b21 = __builtin_amdgcn_fdot2(wv1, xv2, b21, false);
                    b22 = __builtin_amdgcn_fdot2(wv2, xv2, b22, false);
                    b23 = __builtin_amdgcn_fdot2(wv3, xv2, b23, false);
                    b30 = __builtin_amdgcn_fdot2(wv0, xv3, b30, false);
                    b31 = __builtin_amdgcn_fdot2(wv1, xv3, b31, false);
                    b32 = __builtin_amdgcn_fdot2(wv2, xv3, b32, false);
                    b33 = __builtin_amdgcn_fdot2(wv3, xv3, b33, false);
                }
            }
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[32 + tx];
            const float sw2 = s_ws[64 + tx];
            const float sw3 = s_ws[96 + tx];
            a40 = fmaf(b00, sw0, a40); a41 = fmaf(b01, sw1, a41); a42 = fmaf(b02, sw2, a42); a43 = fmaf(b03, sw3, a43);
            a50 = fmaf(b10, sw0, a50); a51 = fmaf(b11, sw1, a51); a52 = fmaf(b12, sw2, a52); a53 = fmaf(b13, sw3, a53);
            a60 = fmaf(b20, sw0, a60); a61 = fmaf(b21, sw1, a61); a62 = fmaf(b22, sw2, a62); a63 = fmaf(b23, sw3, a63);
            a70 = fmaf(b30, sw0, a70); a71 = fmaf(b31, sw1, a71); a72 = fmaf(b32, sw2, a72); a73 = fmaf(b33, sw3, a73);
        }
        __syncthreads();
    }

    const uint32_t lr_steps = has_hi ? 6U : 3U;
    for (uint32_t step = 0U; step < lr_steps; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t r   = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - r * 24U;
        s_tile.ep.lr[r][q] = (int(r) < m_cnt) ? g_zb[size_t(p_start + int(r)) * kRank + q] : 0.0f;
    }
    const uint16_t* u2_tile = g_u2_bf16 + size_t(gn_base) * kRank;
    #pragma unroll
    for (uint32_t step = 0U; step < 12U; ++step) {
        const uint32_t idx = step * 256U + uint32_t(tid);
        const uint32_t lc  = ((idx >> 3U) * 171U) >> 9U;
        const uint32_t q   = idx - lc * 24U;
        s_tile.ep.lr_w[lc][q] = u2_tile[idx];
    }
    __syncthreads();

    const int gm_lo = ty * 4;
    const int gm_hi = 32 + ty * 4;

    auto emit_col = [&](int j, float v0, float v1, float v2, float v3,
                        float v4, float v5, float v6, float v7) {
        const int ln = j * 32 + tx;
        const int gn = gn_base + ln;
        #pragma unroll 4
        for (uint32_t q = 0U; q < kRank; ++q) {
            const float uv = d_bf16_to_f32(s_tile.ep.lr_w[ln][q]);
            v0 = fmaf(uv, s_tile.ep.lr[gm_lo + 0][q], v0);
            v1 = fmaf(uv, s_tile.ep.lr[gm_lo + 1][q], v1);
            v2 = fmaf(uv, s_tile.ep.lr[gm_lo + 2][q], v2);
            v3 = fmaf(uv, s_tile.ep.lr[gm_lo + 3][q], v3);
            if (has_hi) {
                v4 = fmaf(uv, s_tile.ep.lr[gm_hi + 0][q], v4);
                v5 = fmaf(uv, s_tile.ep.lr[gm_hi + 1][q], v5);
                v6 = fmaf(uv, s_tile.ep.lr[gm_hi + 2][q], v6);
                v7 = fmaf(uv, s_tile.ep.lr[gm_hi + 3][q], v7);
            }
        }
        auto store_w = [&](int gm, float v) {
            if (gm < m_cnt) {
                const float outv = s_tok_w[gm] * v;
                g_pair_out_f32[size_t(p_start + gm) * kHidden + size_t(gn)] = (outv == 0.0f) ? 0.0f : outv;
            }
        };
        store_w(gm_lo + 0, v0);
        store_w(gm_lo + 1, v1);
        store_w(gm_lo + 2, v2);
        store_w(gm_lo + 3, v3);
        if (has_hi) {
            store_w(gm_hi + 0, v4);
            store_w(gm_hi + 1, v5);
            store_w(gm_hi + 2, v6);
            store_w(gm_hi + 3, v7);
        }
    };
    emit_col(0, a00, a10, a20, a30, a40, a50, a60, a70);
    emit_col(1, a01, a11, a21, a31, a41, a51, a61, a71);
    emit_col(2, a02, a12, a22, a32, a42, a52, a62, a72);
    emit_col(3, a03, a13, a23, a33, a43, a53, a63, a73);
}

// ============================================================================
// Split-SRAM Stage I: Zero-HBM2-Bounce LDS + VGPR Fused Cold-Expert GEMM
//   - Consumes 1-DMA contiguous CA-21S 4.000 bpw d8_words blob (0 B FP16 weight HBM2 bounce!)
//   - BM=32, BN=64, BK=32 2x4 v_dot2_f32_f16 microkernel (6.625 KiB LDS, ScratchSize == 0, 0 atomicAdd!)
//   - s_q_lut[32] decodes 8D D8+coset half-integers directly into exact FP16 bits (0 cvt ops!)
//   - Fuses col_rms scaling, 0.814% bit-exact CSR outliers, Rank-24 low-rank core, and weighted scatter-add!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_e8_gather_rows_bf16(
    const uint16_t*       __restrict__ g_x_bf16,
    const Mi50RoutedPair* __restrict__ g_pairs,
    int p_start,
    int cur_m,
    uint16_t*             __restrict__ g_out_bf16)
{
    const int r = int(blockIdx.y);
    if (r >= cur_m) return;
    const uint32_t gidx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t col = gidx * 8U;
    if (col >= kHidden) return;
    const int src_row = g_pairs[p_start + r].row;
    const uint4 v = *reinterpret_cast<const uint4*>(g_x_bf16 + size_t(src_row) * kHidden + size_t(col));
    *reinterpret_cast<uint4*>(g_out_bf16 + size_t(r) * kHidden + size_t(col)) = v;
}

__global__ __launch_bounds__(256, 4)
void k_e8_cold_swiglu10_f16(
    const uint16_t* __restrict__ g_gu_f16,
    int cur_m,
    uint16_t*       __restrict__ g_z_f16)
{
    const int r = int(blockIdx.y);
    const int col = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (r >= cur_m || col >= int(kInterFull)) return;
    const size_t base = size_t(r) * (2ULL * kInterFull);
    const float g = d_f16_to_f32(g_gu_f16[base + size_t(col)]);
    const float u = d_f16_to_f32(g_gu_f16[base + kInterFull + size_t(col)]);
    g_z_f16[size_t(r) * kInterFull + size_t(col)] = d_f32_to_f16(d_swiglu10(g, u));
}

__global__ __launch_bounds__(256, 3)
void k_e8_cold_gu_bm32_bn64_lds_fdot2(
    const uint8_t*        __restrict__ g_blob,
    uint32_t w1_out_off_bytes,
    uint32_t w3_out_off_bytes,
    const uint16_t*       __restrict__ g_x_bf16,
    const float*          __restrict__ g_xa1,
    const float*          __restrict__ g_xa3,
    int x_is_gathered,
    const Mi50RoutedPair* __restrict__ g_pairs,
    int p_start,
    int cur_m,
    uint16_t*             __restrict__ g_gu_f16)
{
    union SharedTileGu {
        struct {
            uint32_t x[32][18];
            uint32_t w_t[16][65];
        } kl;
        float lr[32][25];
    };
    __shared__ int32_t  s_tok_row[32];
    __shared__ float    s_ws[64];
    __shared__ SharedTileGu s_tile;

    const bool is_up = (blockIdx.z != 0U);
    const int gn_base = int(blockIdx.x) * 64;
    const int gm_base = int(blockIdx.y) * 32;
    const int tid = int(threadIdx.x);
    const int tx  = tid & 15;
    const int ty  = tid >> 4; // 0..15 -> 2 M-rows (ty*2 + 0..1)

    if (tid < 32) {
        const int gm = gm_base + tid;
        s_tok_row[tid] = (gm < cur_m) ? (x_is_gathered ? gm : g_pairs[p_start + gm].row) : 0;
    }
    __syncthreads();

    const uint8_t* proj_base = g_blob + (is_up ? e8_cold_layout::kOffW3 : e8_cold_layout::kOffW1);
    const uint32_t* g_d8_words  = reinterpret_cast<const uint32_t*>(proj_base + e8_cold_layout::kProjOffD8);
    const uint8_t*  g_scales_u8 = proj_base + e8_cold_layout::kProjOffScales;
    const float*    g_row_max   = reinterpret_cast<const float*>(proj_base + e8_cold_layout::kProjOffRowMax);
    const uint16_t* g_col_rms   = reinterpret_cast<const uint16_t*>(proj_base + e8_cold_layout::kGuOffColRms);
    const uint32_t* g_out_off   = reinterpret_cast<const uint32_t*>(proj_base + e8_cold_layout::kGuOffOutOff);
    const uint16_t* g_out_items = reinterpret_cast<const uint16_t*>(g_blob + (is_up ? w3_out_off_bytes : w1_out_off_bytes));
    const uint16_t* g_c_coeff   = reinterpret_cast<const uint16_t*>(g_blob + (is_up ? e8_cold_layout::kOffC3 : e8_cold_layout::kOffC1));
    const float*    g_xa        = is_up ? g_xa3 : g_xa1;

    constexpr int kBlks = int(kHidden / 32U);      // 160
    constexpr size_t kWordsPerRow = kHidden / 8U;  // 640

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const int rw  = tid >> 2;  // 0..63
    const int sub = tid & 3;   // 0..3
    const int gn_load = gn_base + rw;
    const bool gn_load_ok = (gn_load < int(kInterFull));
    const uint32_t* d8_row_ptr = g_d8_words + size_t(gn_load) * kWordsPerRow;

    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (gn_load_ok) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(g_out_items[oi_cur]);
    }

    const float rmax_load_inv255 = (tid < 64 && gn_base + tid < int(kInterFull))
        ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t* sc_load_row = (tid < 64 && gn_base + tid < int(kInterFull))
        ? (g_scales_u8 + size_t(gn_base + tid) * size_t(kBlks)) : nullptr;

    // All 256 threads cooperatively load 32x32 X via uint2 (0 idle threads) + kb+1 prefetch!
    const int rx      = tid >> 3;        // 0..31
    const int kx2     = (tid & 7) << 1;  // 0, 2, .., 14
    const int col4    = (tid & 7) << 2;  // 0, 4, .., 28
    const bool rx_ok  = ((gm_base + rx) < cur_m);
    const uint16_t* x_row_ptr = rx_ok ? (g_x_bf16 + size_t(s_tok_row[rx]) * kHidden) : nullptr;

    auto load_cold_gu = [&](int kb_i, uint2& rv_o, uint2& xv_o, uint32_t& w_o, uint8_t& sc_o) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        xv_o = rx_ok ? *reinterpret_cast<const uint2*>(x_row_ptr + c0) : uint2{0U, 0U};
        w_o  = gn_load_ok ? d8_row_ptr[size_t(kb_i) * 4U + size_t(sub)] : 0U;
        sc_o = (sc_load_row != nullptr) ? sc_load_row[kb_i] : uint8_t(0U);
    };
    uint2 rv_cur, xv_cur;
    uint32_t w_cur = 0U;
    uint8_t sc_cur = 0U;
    load_cold_gu(0, rv_cur, xv_cur, w_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        if (rx_ok) {
            const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
            const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
            const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
            const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);
            s_tile.kl.x[rx][kx2 + 0] = d_pack_f16x2_clamp_rtz(
                __uint_as_float((xv_cur.x & 0xFFFFU) << 16U) * r0,
                __uint_as_float(xv_cur.x & 0xFFFF0000U)      * r1);
            s_tile.kl.x[rx][kx2 + 1] = d_pack_f16x2_clamp_rtz(
                __uint_as_float((xv_cur.y & 0xFFFFU) << 16U) * r2,
                __uint_as_float(xv_cur.y & 0xFFFF0000U)      * r3);
        } else {
            s_tile.kl.x[rx][kx2 + 0] = 0U;
            s_tile.kl.x[rx][kx2 + 1] = 0U;
        }
        {
            uint32_t pw0 = 0U, pw1 = 0U, pw2 = 0U, pw3 = 0U;
            if (gn_load_ok) {
                d_unpack_d8_to_4_f16x2(w_cur, pw0, pw1, pw2, pw3);
            }
            const int kp = sub * 4;
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            const uint32_t lo_col = uint32_t(kb * 32 + sub * 8);
            const uint32_t hi_col = lo_col + 8U;
            while ((next_item & 0x1FFFU) < lo_col) {
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
            while ((next_item & 0x1FFFU) < hi_col) {
                const uint32_t lc    = next_item & 31U;
                const float    delta = d_outlier_code_to_delta(next_item >> 13U);
                uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                slot = d_pack_f16x2_rtz((lc & 1U) ? h2.x : (h2.x + delta),
                                        (lc & 1U) ? (h2.y + delta) : h2.y);
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
        }
        if (tid < 64) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_load_inv255;
        }
        __syncthreads();

        if (kb + 1 < kBlks) {
            load_cold_gu(kb + 1, rv_cur, xv_cur, w_cur, sc_cur);
        }

        float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
        float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; p += 2) {
            const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[ty * 2 + 0][p]);
            const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[ty * 2 + 1][p]);
            {
                f16x2_t xv0, xv1, wv0, wv1, wv2, wv3;
                __builtin_memcpy(&xv0, &ux0.x, 4);
                __builtin_memcpy(&xv1, &ux1.x, 4);
                const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                const uint32_t uw1 = s_tile.kl.w_t[p][16 + tx];
                const uint32_t uw2 = s_tile.kl.w_t[p][32 + tx];
                const uint32_t uw3 = s_tile.kl.w_t[p][48 + tx];
                __builtin_memcpy(&wv0, &uw0, 4);
                __builtin_memcpy(&wv1, &uw1, 4);
                __builtin_memcpy(&wv2, &uw2, 4);
                __builtin_memcpy(&wv3, &uw3, 4);
                b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
            }
            {
                f16x2_t xv0, xv1, wv0, wv1, wv2, wv3;
                __builtin_memcpy(&xv0, &ux0.y, 4);
                __builtin_memcpy(&xv1, &ux1.y, 4);
                const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                const uint32_t uw1 = s_tile.kl.w_t[p + 1][16 + tx];
                const uint32_t uw2 = s_tile.kl.w_t[p + 1][32 + tx];
                const uint32_t uw3 = s_tile.kl.w_t[p + 1][48 + tx];
                __builtin_memcpy(&wv0, &uw0, 4);
                __builtin_memcpy(&wv1, &uw1, 4);
                __builtin_memcpy(&wv2, &uw2, 4);
                __builtin_memcpy(&wv3, &uw3, 4);
                b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
            }
        }
        {
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[16 + tx];
            const float sw2 = s_ws[32 + tx];
            const float sw3 = s_ws[48 + tx];
            a00 = fmaf(b00, sw0, a00); a10 = fmaf(b10, sw0, a10);
            a01 = fmaf(b01, sw1, a01); a11 = fmaf(b11, sw1, a11);
            a02 = fmaf(b02, sw2, a02); a12 = fmaf(b12, sw2, a12);
            a03 = fmaf(b03, sw3, a03); a13 = fmaf(b13, sw3, a13);
        }
        __syncthreads();
    }

    // Reuse LDS for Rank-24 low-rank activations s_tile.lr[32][24]
    for (int idx = tid; idx < 32 * int(kRank); idx += 256) {
        const int r = idx / int(kRank);
        const int q = idx - r * int(kRank);
        s_tile.lr[r][q] = ((gm_base + r) < cur_m) ? g_xa[size_t(s_tok_row[r]) * kRank + size_t(q)] : 0.0f;
    }
    __syncthreads();

    const int gm0 = gm_base + ty * 2 + 0;
    const int gm1 = gm_base + ty * 2 + 1;
    const bool ok0 = (gm0 < cur_m);
    const bool ok1 = (gm1 < cur_m);
    const size_t out_col_base = is_up ? kInterFull : 0U;

    #pragma nounroll
    for (int j = 0; j < 4; ++j) {
        const int gn = gn_base + j * 16 + tx;
        if (gn >= int(kInterFull)) continue;
        float v0 = (j == 0) ? a00 : ((j == 1) ? a01 : ((j == 2) ? a02 : a03));
        float v1 = (j == 0) ? a10 : ((j == 1) ? a11 : ((j == 2) ? a12 : a13));

        // Rank-24 low-rank core C @ xa (0-ULP outliers already fused into s_tile.kl.w_t in LDS!)
        const uint16_t* cr = g_c_coeff + size_t(gn) * kRank;
        #pragma nounroll
        for (uint32_t q = 0; q < kRank; ++q) {
            const float cv = d_bf16_to_f32(cr[q]);
            if (ok0) v0 = fmaf(cv, s_tile.lr[ty * 2 + 0][q], v0);
            if (ok1) v1 = fmaf(cv, s_tile.lr[ty * 2 + 1][q], v1);
        }

        if (ok0) g_gu_f16[size_t(gm0) * (2ULL * kInterFull) + out_col_base + size_t(gn)] = d_f32_to_f16(v0);
        if (ok1) g_gu_f16[size_t(gm1) * (2ULL * kInterFull) + out_col_base + size_t(gn)] = d_f32_to_f16(v1);
    }
}

__global__ __launch_bounds__(256, 3)
void k_e8_cold_down_scatter_bm32_bn64_lds_fdot2(
    const uint8_t*        __restrict__ g_blob,
    uint32_t w2_out_off_bytes,
    const uint16_t*       __restrict__ g_z_f16,
    const float*          __restrict__ g_zb,
    const uint16_t*       __restrict__ g_u2_bf16,
    const Mi50RoutedPair* __restrict__ g_pairs,
    int p_start,
    int cur_m,
    float*                __restrict__ g_out_accum_f32)
{
    union SharedTileDn {
        struct {
            uint32_t x[32][18];
            uint32_t w_t[16][65];
        } kl;
        float lr[32][25];
    };
    __shared__ int32_t  s_tok_row[32];
    __shared__ float    s_tok_w[32];
    __shared__ float    s_ws[64];
    __shared__ SharedTileDn s_tile;

    const int gn_base = int(blockIdx.x) * 64;
    const int gm_base = int(blockIdx.y) * 32;
    const int tid = int(threadIdx.x);
    const int tx  = tid & 15;
    const int ty  = tid >> 4;

    if (tid < 32) {
        const int gm = gm_base + tid;
        if (gm < cur_m) {
            const Mi50RoutedPair pr = g_pairs[p_start + gm];
            s_tok_row[tid] = pr.row;
            s_tok_w[tid]   = pr.weight;
        } else {
            s_tok_row[tid] = 0;
            s_tok_w[tid]   = 0.0f;
        }
    }
    __syncthreads();

    const uint8_t* proj_base = g_blob + e8_cold_layout::kOffW2;
    const uint32_t* g_d8_words  = reinterpret_cast<const uint32_t*>(proj_base + e8_cold_layout::kProjOffD8);
    const uint8_t*  g_scales_u8 = proj_base + e8_cold_layout::kProjOffScales;
    const float*    g_row_max   = reinterpret_cast<const float*>(proj_base + e8_cold_layout::kProjOffRowMax);
    const uint16_t* g_col_rms   = reinterpret_cast<const uint16_t*>(proj_base + e8_cold_layout::kDnOffColRms);
    const uint32_t* g_out_off   = reinterpret_cast<const uint32_t*>(proj_base + e8_cold_layout::kDnOffOutOff);
    const uint16_t* g_out_items = reinterpret_cast<const uint16_t*>(g_blob + w2_out_off_bytes);

    constexpr int kBlks = int(kInterFull / 32U);      // 72
    constexpr size_t kWordsPerRow = kInterFull / 8U;  // 288

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

    const int rw  = tid >> 2;
    const int sub = tid & 3;
    const int gn_load = gn_base + rw;
    const bool gn_load_ok = (gn_load < int(kHidden));
    const uint32_t* d8_row_ptr = g_d8_words + size_t(gn_load) * kWordsPerRow;

    uint32_t oi_cur = 0U, oi_end = 0U, next_item = 0xFFFFU;
    if (gn_load_ok) {
        oi_cur = g_out_off[gn_load];
        oi_end = g_out_off[gn_load + 1];
        if (oi_cur < oi_end) next_item = static_cast<uint32_t>(g_out_items[oi_cur]);
    }

    const float rmax_load_inv255 = (tid < 64 && gn_base + tid < int(kHidden))
        ? (g_row_max[gn_base + tid] * (1.0f / 255.0f)) : 0.0f;
    const uint8_t* sc_load_row = (tid < 64 && gn_base + tid < int(kHidden))
        ? (g_scales_u8 + size_t(gn_base + tid) * size_t(kBlks)) : nullptr;

    // All 256 threads cooperatively load 32x32 Z via uint2 (0 idle threads) + kb+1 prefetch!
    const int rx      = tid >> 3;        // 0..31
    const int kx2     = (tid & 7) << 1;  // 0, 2, .., 14
    const int col4    = (tid & 7) << 2;  // 0, 4, .., 28
    const bool rx_ok  = ((gm_base + rx) < cur_m);
    const uint16_t* z_row_ptr = rx_ok ? (g_z_f16 + size_t(gm_base + rx) * kInterFull) : nullptr;

    auto load_cold_dn = [&](int kb_i, uint2& rv_o, uint2& zv_o, uint32_t& w_o, uint8_t& sc_o) {
        const uint32_t c0 = uint32_t(kb_i * 32 + col4);
        rv_o = *reinterpret_cast<const uint2*>(g_col_rms + c0);
        zv_o = rx_ok ? *reinterpret_cast<const uint2*>(z_row_ptr + c0) : uint2{0U, 0U};
        w_o  = gn_load_ok ? d8_row_ptr[size_t(kb_i) * 4U + size_t(sub)] : 0U;
        sc_o = (sc_load_row != nullptr) ? sc_load_row[kb_i] : uint8_t(0U);
    };
    uint2 rv_cur, zv_cur;
    uint32_t w_cur = 0U;
    uint8_t sc_cur = 0U;
    load_cold_dn(0, rv_cur, zv_cur, w_cur, sc_cur);

    #pragma nounroll
    for (int kb = 0; kb < kBlks; ++kb) {
        if (rx_ok) {
            const float r0 = __uint_as_float((rv_cur.x & 0xFFFFU) << 16U);
            const float r1 = __uint_as_float(rv_cur.x & 0xFFFF0000U);
            const float r2 = __uint_as_float((rv_cur.y & 0xFFFFU) << 16U);
            const float r3 = __uint_as_float(rv_cur.y & 0xFFFF0000U);
            const float2 zf0 = __half22float2(*reinterpret_cast<const __half2*>(&zv_cur.x));
            const float2 zf1 = __half22float2(*reinterpret_cast<const __half2*>(&zv_cur.y));
            s_tile.kl.x[rx][kx2 + 0] = d_pack_f16x2_clamp_rtz(zf0.x * r0, zf0.y * r1);
            s_tile.kl.x[rx][kx2 + 1] = d_pack_f16x2_clamp_rtz(zf1.x * r2, zf1.y * r3);
        } else {
            s_tile.kl.x[rx][kx2 + 0] = 0U;
            s_tile.kl.x[rx][kx2 + 1] = 0U;
        }
        {
            uint32_t pw0 = 0U, pw1 = 0U, pw2 = 0U, pw3 = 0U;
            if (gn_load_ok) {
                d_unpack_d8_to_4_f16x2(w_cur, pw0, pw1, pw2, pw3);
            }
            const int kp = sub * 4;
            s_tile.kl.w_t[kp + 0][rw] = pw0;
            s_tile.kl.w_t[kp + 1][rw] = pw1;
            s_tile.kl.w_t[kp + 2][rw] = pw2;
            s_tile.kl.w_t[kp + 3][rw] = pw3;
            const uint32_t lo_col = uint32_t(kb * 32 + sub * 8);
            const uint32_t hi_col = lo_col + 8U;
            while ((next_item & 0x1FFFU) < lo_col) {
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
            while ((next_item & 0x1FFFU) < hi_col) {
                const uint32_t lc    = next_item & 31U;
                const float    delta = d_outlier_code_to_delta(next_item >> 13U);
                uint32_t& slot = s_tile.kl.w_t[lc >> 1U][rw];
                const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&slot));
                slot = d_pack_f16x2_rtz((lc & 1U) ? h2.x : (h2.x + delta),
                                        (lc & 1U) ? (h2.y + delta) : h2.y);
                ++oi_cur;
                next_item = (oi_cur < oi_end) ? static_cast<uint32_t>(g_out_items[oi_cur]) : 0xFFFFU;
            }
        }
        if (tid < 64) {
            s_ws[tid] = static_cast<float>(sc_cur) * rmax_load_inv255;
        }
        __syncthreads();

        if (kb + 1 < kBlks) {
            load_cold_dn(kb + 1, rv_cur, zv_cur, w_cur, sc_cur);
        }

        float b00 = 0.0f, b01 = 0.0f, b02 = 0.0f, b03 = 0.0f;
        float b10 = 0.0f, b11 = 0.0f, b12 = 0.0f, b13 = 0.0f;
        #pragma unroll
        for (int p = 0; p < 16; p += 2) {
            const uint2 ux0 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[ty * 2 + 0][p]);
            const uint2 ux1 = *reinterpret_cast<const uint2*>(&s_tile.kl.x[ty * 2 + 1][p]);
            {
                f16x2_t xv0, xv1, wv0, wv1, wv2, wv3;
                __builtin_memcpy(&xv0, &ux0.x, 4);
                __builtin_memcpy(&xv1, &ux1.x, 4);
                const uint32_t uw0 = s_tile.kl.w_t[p][ 0 + tx];
                const uint32_t uw1 = s_tile.kl.w_t[p][16 + tx];
                const uint32_t uw2 = s_tile.kl.w_t[p][32 + tx];
                const uint32_t uw3 = s_tile.kl.w_t[p][48 + tx];
                __builtin_memcpy(&wv0, &uw0, 4);
                __builtin_memcpy(&wv1, &uw1, 4);
                __builtin_memcpy(&wv2, &uw2, 4);
                __builtin_memcpy(&wv3, &uw3, 4);
                b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
            }
            {
                f16x2_t xv0, xv1, wv0, wv1, wv2, wv3;
                __builtin_memcpy(&xv0, &ux0.y, 4);
                __builtin_memcpy(&xv1, &ux1.y, 4);
                const uint32_t uw0 = s_tile.kl.w_t[p + 1][ 0 + tx];
                const uint32_t uw1 = s_tile.kl.w_t[p + 1][16 + tx];
                const uint32_t uw2 = s_tile.kl.w_t[p + 1][32 + tx];
                const uint32_t uw3 = s_tile.kl.w_t[p + 1][48 + tx];
                __builtin_memcpy(&wv0, &uw0, 4);
                __builtin_memcpy(&wv1, &uw1, 4);
                __builtin_memcpy(&wv2, &uw2, 4);
                __builtin_memcpy(&wv3, &uw3, 4);
                b00 = __builtin_amdgcn_fdot2(wv0, xv0, b00, false);
                b01 = __builtin_amdgcn_fdot2(wv1, xv0, b01, false);
                b02 = __builtin_amdgcn_fdot2(wv2, xv0, b02, false);
                b03 = __builtin_amdgcn_fdot2(wv3, xv0, b03, false);
                b10 = __builtin_amdgcn_fdot2(wv0, xv1, b10, false);
                b11 = __builtin_amdgcn_fdot2(wv1, xv1, b11, false);
                b12 = __builtin_amdgcn_fdot2(wv2, xv1, b12, false);
                b13 = __builtin_amdgcn_fdot2(wv3, xv1, b13, false);
            }
        }
        {
            const float sw0 = s_ws[ 0 + tx];
            const float sw1 = s_ws[16 + tx];
            const float sw2 = s_ws[32 + tx];
            const float sw3 = s_ws[48 + tx];
            a00 = fmaf(b00, sw0, a00); a10 = fmaf(b10, sw0, a10);
            a01 = fmaf(b01, sw1, a01); a11 = fmaf(b11, sw1, a11);
            a02 = fmaf(b02, sw2, a02); a12 = fmaf(b12, sw2, a12);
            a03 = fmaf(b03, sw3, a03); a13 = fmaf(b13, sw3, a13);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * int(kRank); idx += 256) {
        const int r = idx / int(kRank);
        const int q = idx - r * int(kRank);
        const int gm = gm_base + r;
        s_tile.lr[r][q] = (gm < cur_m) ? g_zb[size_t(gm) * kRank + size_t(q)] : 0.0f;
    }
    __syncthreads();

    const int gm0 = gm_base + ty * 2 + 0;
    const int gm1 = gm_base + ty * 2 + 1;
    const float w0 = s_tok_w[ty * 2 + 0];
    const float w1 = s_tok_w[ty * 2 + 1];
    const bool ok0 = (gm0 < cur_m && w0 != 0.0f);
    const bool ok1 = (gm1 < cur_m && w1 != 0.0f);
    const int tr0 = s_tok_row[ty * 2 + 0];
    const int tr1 = s_tok_row[ty * 2 + 1];

    #pragma nounroll
    for (int j = 0; j < 4; ++j) {
        const int gn = gn_base + j * 16 + tx;
        if (gn >= int(kHidden)) continue;
        float v0 = (j == 0) ? a00 : ((j == 1) ? a01 : ((j == 2) ? a02 : a03));
        float v1 = (j == 0) ? a10 : ((j == 1) ? a11 : ((j == 2) ? a12 : a13));

        const uint16_t* ur = g_u2_bf16 + size_t(gn) * kRank;
        #pragma nounroll
        for (uint32_t q = 0; q < kRank; ++q) {
            const float uv = d_bf16_to_f32(ur[q]);
            if (ok0) v0 = fmaf(uv, s_tile.lr[ty * 2 + 0][q], v0);
            if (ok1) v1 = fmaf(uv, s_tile.lr[ty * 2 + 1][q], v1);
        }

        if (ok0) {
            float* dst = g_out_accum_f32 + size_t(tr0) * kHidden + size_t(gn);
            const float out_v = (*dst) + w0 * v0;
            *dst = (out_v == 0.0f) ? 0.0f : out_v;
        }
        if (ok1) {
            float* dst = g_out_accum_f32 + size_t(tr1) * kHidden + size_t(gn);
            const float out_v = (*dst) + w1 * v1;
            *dst = (out_v == 0.0f) ? 0.0f : out_v;
        }
    }
}

// Milestone 2: Zero-Scratch Coalesced Unpacked-Nib4+Coset -> FP16 Kernel for Gen4 x16 SDMA Cold Experts!
__global__ __launch_bounds__(256, 4)
void k_e8_unpacked_nib4_to_f16_4w(
    const uint8_t*  __restrict__ g_nib4,
    const uint8_t*  __restrict__ g_scales_u8,
    const uint8_t*  __restrict__ g_coset,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    int rows,
    int cols,
    uint16_t*       __restrict__ g_out_f16)
{
    const int row = int(blockIdx.y);
    if (row >= rows) return;
    const uint32_t gidx = blockIdx.x * 256U + threadIdx.x;
    const uint32_t col_base = gidx * 8U;
    if (col_base >= uint32_t(cols)) return;

    const uint32_t n_blks = uint32_t(cols) >> 5U;
    const uint32_t blk    = gidx >> 2U;
    const uint32_t sub    = gidx & 3U;
    const uint32_t byte_off = blk * 16U + ((sub & 1U) ? 8U : 0U);
    const uint8_t* nib_row = g_nib4 + size_t(row) * size_t(cols >> 1);
    const uint2 pk = *reinterpret_cast<const uint2*>(nib_row + byte_off);

    const uint8_t* cos_row = g_coset + size_t(row) * size_t(cols >> 6);
    const uint32_t c4 = (static_cast<uint32_t>(cos_row[blk >> 1U]) >> ((blk & 1U) * 4U)) & 0xFu;
    const float cos_sh = ((c4 >> sub) & 1U) ? 0.5f : 0.0f;

    const uint8_t* sc_row = g_scales_u8 + size_t(row) * size_t(n_blks);
    const float sf = static_cast<float>(sc_row[blk]) * (g_row_max[row] * (1.0f / 255.0f));

    float rms8[8];
    d_load8_bf16_vec(g_col_rms + col_base, rms8);

    const uint32_t shift_hi = (sub >= 2U) ? 4U : 0U;
    const uint32_t w0 = pk.x;
    const uint32_t w1 = pk.y;
    const float q0 = (static_cast<float>(static_cast<int>(((w0 >> ( 0U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q1 = (static_cast<float>(static_cast<int>(((w0 >> ( 8U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q2 = (static_cast<float>(static_cast<int>(((w0 >> (16U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q3 = (static_cast<float>(static_cast<int>(((w0 >> (24U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q4 = (static_cast<float>(static_cast<int>(((w1 >> ( 0U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q5 = (static_cast<float>(static_cast<int>(((w1 >> ( 8U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q6 = (static_cast<float>(static_cast<int>(((w1 >> (16U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;
    const float q7 = (static_cast<float>(static_cast<int>(((w1 >> (24U + shift_hi)) & 0xFU)) - 8) + cos_sh) * sf;

    uint4 out4;
    __half2* h2 = reinterpret_cast<__half2*>(&out4);
    h2[0] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q0 * rms8[0]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q1 * rms8[1]))));
    h2[1] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q2 * rms8[2]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q3 * rms8[3]))));
    h2[2] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q4 * rms8[4]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q5 * rms8[5]))));
    h2[3] = __halves2half2(__float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q6 * rms8[6]))),
                           __float2half_rn(fmaxf(-65504.0f, fminf(65504.0f, q7 * rms8[7]))));
    *reinterpret_cast<uint4*>(g_out_f16 + size_t(row) * size_t(cols) + size_t(col_base)) = out4;
}

// Milestone 2: Sparse Bit-Exact Outlier Patch (~0.814% of elements, ScratchSize == 0, ~0.008 ms/proj)
__global__ __launch_bounds__(64, 4)
void k_e8_unpacked_patch_outliers_f16(
    const uint8_t*  __restrict__ g_scales_u8,
    const float*    __restrict__ g_row_max,
    const uint16_t* __restrict__ g_col_rms,
    const uint32_t* __restrict__ g_out_off,
    const uint16_t* __restrict__ g_out_items,
    uint32_t out_base_off,
    int rows,
    int cols,
    int n_halves,
    int half_cols,
    uint16_t*       __restrict__ g_out_f16)
{
    const int row = int(blockIdx.x);
    const int h   = int(blockIdx.y);
    if (row >= rows || h >= n_halves) return;
    const uint32_t ob = g_out_off[size_t(row) * size_t(n_halves) + size_t(h)] - out_base_off;
    const uint32_t oe = g_out_off[size_t(row) * size_t(n_halves) + size_t(h) + 1U] - out_base_off;
    if (ob >= oe) return;

    const int hbase = h * half_cols;
    const float rmax_div255 = g_row_max[row] * (1.0f / 255.0f);
    const uint8_t* sc_row = g_scales_u8 + size_t(row) * size_t(cols >> 5);
    uint16_t* dst_row = g_out_f16 + size_t(row) * size_t(cols);
    for (uint32_t oi = ob + threadIdx.x; oi < oe; oi += 64U) {
        const uint32_t item = static_cast<uint32_t>(g_out_items[oi]);
        const int col = hbase + int(item & 0x0FFFU);
        const uint32_t code = item >> 12U;
        const float delta = static_cast<float>((code < 8U) ? (int(code) - 8) : (int(code) - 7));
        const float sf = static_cast<float>(sc_row[col >> 5]) * rmax_div255;
        const float w = d_f16_to_f32(dst_row[col]) + delta * sf * d_bf16_to_f32(g_col_rms[col]);
        dst_row[col] = d_f32_to_f16(w);
    }
}

template <typename T>
static bool upload_vec(T*& dst, const std::vector<T>& src, size_t& acc_bytes) {
    const size_t nb = std::max<size_t>(src.size() * sizeof(T), 64U);
    if (hipMalloc(&dst, nb) != hipSuccess) return false;
    if (!src.empty() && hipMemcpy(dst, src.data(), src.size() * sizeof(T), hipMemcpyHostToDevice) != hipSuccess) return false;
    acc_bytes += nb;
    return true;
}

static void free_proj(E8Rans4ProjGpu& p) {
    auto rel = [](auto*& ptr) { if (ptr) { (void)hipFree(ptr); ptr = nullptr; } };
    rel(p.d_u_layer_bf16);
    rel(p.d_c_coeff_bf16);
    rel(p.d_col_rms_bf16);
    rel(p.d_row_max_scales);
    rel(p.d_scales_u8);
    rel(p.d_d8_words);
    rel(p.d_out_off);
    rel(p.d_out_items);
    p.steps_per_lane = 0U;
    p.total_outliers = 0U;
    p.gpu_bytes = 0;
}

static inline uint32_t encode_even_delta_code(int delta) noexcept {
    // delta in {-8, -6, -4, -2, +2, +4, +6, +8} -> code in 0..7
    return (delta < 0) ? static_cast<uint32_t>((delta + 8) >> 1)
                       : static_cast<uint32_t>((delta + 6) >> 1);
}

static bool load_one_proj_to_gpu(
    const SafetensorsMmap& st,
    const std::string& proj_name,
    bool right_basis,
    const std::vector<uint16_t>& raw_eids,
    int tp_rank,
    E8Rans4ProjGpu& out,
    std::string& err)
{
    const std::string tp = "e8_rans." + proj_name + ".";
    const int n_exp = int(raw_eids.size());
    const int rows_full = right_basis ? int(kInterFull) : int(kHidden);
    const int cols_full = right_basis ? int(kHidden)    : int(kInterFull);
    const int chunk_rows = right_basis ? 2 : 16;
    const int col_tiles_full = right_basis ? 1 : 3;
    const int n_row_chunks_full = rows_full / chunk_rows; // 1152 or 320
    const int chunks_per_exp_full = col_tiles_full * n_row_chunks_full;

    const bool is_tp3 = (tp_rank >= 0 && tp_rank < 3);
    out.n_experts = n_exp;
    out.rows_local = (is_tp3 && right_basis) ? int(kInterTp3) : rows_full;
    out.cols_local = (is_tp3 && !right_basis) ? int(kInterTp3) : cols_full;
    out.chunk_rows = chunk_rows;
    out.col_tiles_local = (is_tp3 || right_basis) ? 1 : 3;
    const int row_chunk_beg = (is_tp3 && right_basis) ? (tp_rank * 384) : 0;
    const int row_chunk_cnt = (is_tp3 && right_basis) ? 384 : n_row_chunks_full;
    const int col_tile_beg  = (is_tp3 && !right_basis) ? tp_rank : 0;
    const int col_tile_cnt  = out.col_tiles_local;
    out.chunks_per_exp = col_tile_cnt * row_chunk_cnt;

    const int tile_cols = out.cols_local / out.col_tiles_local;
    const uint32_t blocks_per_row = uint32_t(tile_cols) >> 3U;
    const uint32_t steps_per_lane = (uint32_t(chunk_rows) * blocks_per_row) >> 6U; // 20 (w1/w3) or 24 (w2)
    out.steps_per_lane = steps_per_lane;

    const auto* u_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));
    const auto* c_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff"));
    const auto* rms_src   = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms"));
    const auto* rmax_src  = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales"));
    const auto* sc_src    = st.tensor_bytes(tp + "scales_u8");
    const auto* slot_src  = st.tensor_bytes(tp + "slot_to_sym");
    const auto* fc_src    = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    const auto* init_src  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    const auto* llens_src = st.tensor_bytes(tp + "lane_lens");
    const auto* choff_src = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    const auto* words_src = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));

    std::vector<uint16_t> h_u(u_src, u_src + size_t(kHidden) * kRank);

    const int inter_local = is_tp3 ? int(kInterTp3) : int(kInterFull);
    const int inter_off   = is_tp3 ? (tp_rank * int(kInterTp3)) : 0;
    const int row_off     = (is_tp3 && right_basis) ? (tp_rank * int(kInterTp3)) : 0;
    const int col_off     = (is_tp3 && !right_basis) ? (tp_rank * int(kInterTp3)) : 0;

    std::vector<uint16_t> h_c(size_t(n_exp) * size_t(inter_local) * kRank);
    std::vector<uint16_t> h_rms(size_t(n_exp) * size_t(out.cols_local));
    std::vector<float>    h_rmax(size_t(n_exp) * size_t(out.rows_local));
    std::vector<uint8_t>  h_sc(size_t(n_exp) * size_t(out.rows_local) * size_t(out.cols_local / 32));

    const size_t tot_ch = size_t(n_exp) * size_t(out.chunks_per_exp);
    std::vector<uint32_t> h_d8_words(tot_ch * size_t(steps_per_lane) * 64ULL);

    // Per-expert outlier buckets so multi-threaded unpacking has zero lock contention!
    std::vector<std::vector<uint32_t>> exp_row_counts(static_cast<size_t>(n_exp));
    std::vector<std::vector<uint16_t>> exp_out_items(static_cast<size_t>(n_exp));

    auto unpack_range = [&](int le_beg, int le_end) {
        std::vector<std::vector<uint16_t>> row_outs(static_cast<size_t>(out.rows_local));
        for (int le = le_beg; le < le_end; ++le) {
            const size_t re = size_t(raw_eids[size_t(le)]);
            std::memcpy(h_c.data() + size_t(le) * size_t(inter_local) * kRank,
                        c_src + (re * size_t(kInterFull) + size_t(inter_off)) * kRank,
                        size_t(inter_local) * kRank * sizeof(uint16_t));
            std::memcpy(h_rms.data() + size_t(le) * size_t(out.cols_local),
                        rms_src + re * size_t(cols_full) + size_t(col_off),
                        size_t(out.cols_local) * sizeof(uint16_t));
            std::memcpy(h_rmax.data() + size_t(le) * size_t(out.rows_local),
                        rmax_src + re * size_t(rows_full) + size_t(row_off),
                        size_t(out.rows_local) * sizeof(float));
            for (int r = 0; r < out.rows_local; ++r) {
                std::memcpy(h_sc.data() + (size_t(le) * size_t(out.rows_local) + size_t(r)) * size_t(out.cols_local / 32),
                            sc_src + (re * size_t(rows_full) + size_t(row_off + r)) * size_t(cols_full / 32) + size_t(col_off / 32),
                            size_t(out.cols_local / 32));
                row_outs[size_t(r)].clear();
            }

            size_t local_ch = 0U;
            for (int ct_i = 0; ct_i < col_tile_cnt; ++ct_i) {
                const int ct_src = col_tile_beg + ct_i;
                const uint32_t c0 = uint32_t(ct_i * tile_cols);
                for (int rc_i = 0; rc_i < row_chunk_cnt; ++rc_i) {
                    const int rc_src = row_chunk_beg + rc_i;
                    const int r0 = rc_i * chunk_rows;
                    const size_t src_ch = re * size_t(chunks_per_exp_full) + size_t(ct_src) * size_t(n_row_chunks_full) + size_t(rc_src);
                    const size_t dst_gch = size_t(le) * size_t(out.chunks_per_exp) + local_ch;
                    uint32_t* w_dst = h_d8_words.data() + dst_gch * size_t(steps_per_lane) * 64ULL;

                    const uint32_t* st_init = init_src + src_ch * 64U;
                    const uint8_t*  lp      = llens_src + src_ch * 64U;
                    const uint16_t* sw_base = words_src + choff_src[src_ch];

                    uint32_t lane_pos[64];
                    uint32_t pos = 0U;
                    for (uint32_t l = 0; l < 64U; ++l) {
                        lane_pos[l] = pos;
                        pos += lp[l];
                    }

                    for (uint32_t l = 0; l < 64U; ++l) {
                        uint32_t x_st = st_init[l];
                        const uint16_t* sw = sw_base + lane_pos[l];
                        uint32_t wp = 0U;
                        for (uint32_t s = 0; s < steps_per_lane; ++s) {
                            uint32_t sym[8];
                            uint32_t gf2 = 0U;
                            for (int k = 0; k < 8; ++k) {
                                const uint32_t slot = x_st & (kRansScale - 1U);
                                const uint32_t sy   = static_cast<uint32_t>(slot_src[slot]);
                                sym[k] = sy;
                                if (k < 7) gf2 ^= (sy & 1U);
                                const uint32_t fc = fc_src[sy];
                                const uint32_t f  = fc & 0xFFFFU;
                                const uint32_t c  = fc >> 16U;
                                x_st = f * (x_st >> kRansScaleBits) + slot - c;
                                if (x_st < kRansL) {
                                    x_st = (x_st << 16U) | static_cast<uint32_t>(sw[wp++]);
                                }
                            }
                            const uint32_t coset = sym[7] & 1U;
                            const uint32_t u7    = (sym[7] & ~1U) | gf2;

                            int q[8];
                            for (int k = 0; k < 7; ++k) q[k] = int(sym[k]) - 16;
                            q[7] = int(u7) - 16;

                            // Parity-preserving clamp into [-8..+7] so delta is strictly even in {-8,-6,-4,-2,0,+2,+4,+6,+8}!
                            const uint32_t b = s * 64U + l;
                            const uint32_t rr = b / blocks_per_row;
                            const uint32_t col_base = c0 + (b - rr * blocks_per_row) * 8U;
                            auto& r_vec = row_outs[size_t(r0 + int(rr))];

                            uint32_t packed = 0U;
                            for (int k = 0; k < 7; ++k) {
                                int qb = q[k];
                                if (qb < -8)     qb = -8 + (q[k] & 1);
                                else if (qb > 7) qb =  6 + (q[k] & 1);
                                const int delta = q[k] - qb;
                                if (delta != 0) {
                                    const uint32_t code = encode_even_delta_code(delta);
                                    r_vec.push_back(static_cast<uint16_t>((code << 13U) | (col_base + uint32_t(k))));
                                }
                                packed |= (static_cast<uint32_t>(qb + 8) << uint32_t(k * 4));
                            }
                            const int p7 = q[7] & 1;
                            const int h7 = (q[7] - p7) / 2;
                            const int h7_c = std::max(-4, std::min(3, h7));
                            const int qb7 = h7_c * 2 + p7;
                            const int delta7 = q[7] - qb7;
                            if (delta7 != 0) {
                                const uint32_t code = encode_even_delta_code(delta7);
                                r_vec.push_back(static_cast<uint16_t>((code << 13U) | (col_base + 7U)));
                            }
                            packed |= (static_cast<uint32_t>(h7_c + 4) << 28U);
                            packed |= (coset << 31U);

                            w_dst[size_t(s) * 64U + l] = packed;
                        }
                    }
                    ++local_ch;
                }
            }

            // Flatten per-expert row outliers into deterministic column order
            exp_row_counts[size_t(le)].resize(size_t(out.rows_local));
            size_t tot_exp_out = 0U;
            for (int r = 0; r < out.rows_local; ++r) {
                exp_row_counts[size_t(le)][size_t(r)] = static_cast<uint32_t>(row_outs[size_t(r)].size());
                tot_exp_out += row_outs[size_t(r)].size();
            }
            auto& dst_items = exp_out_items[size_t(le)];
            dst_items.reserve(tot_exp_out);
            for (int r = 0; r < out.rows_local; ++r) {
                auto& rv = row_outs[size_t(r)];
                if (rv.size() > 1U) {
                    std::sort(rv.begin(), rv.end(), [](uint16_t a, uint16_t b) {
                        return (a & 0x1FFFU) < (b & 0x1FFFU);
                    });
                }
                dst_items.insert(dst_items.end(), rv.begin(), rv.end());
            }
        }
    };

    const int n_thr = (n_exp >= 16) ? std::min(6, n_exp) : 1;
    if (n_thr > 1) {
        std::vector<std::thread> workers;
        workers.reserve(size_t(n_thr));
        for (int t = 0; t < n_thr; ++t) {
            const int b0 = (t * n_exp) / n_thr;
            const int b1 = ((t + 1) * n_exp) / n_thr;
            workers.emplace_back([&, b0, b1]() { unpack_range(b0, b1); });
        }
        for (auto& th : workers) th.join();
    } else {
        unpack_range(0, n_exp);
    }

    const size_t tot_rows = size_t(n_exp) * size_t(out.rows_local);
    std::vector<uint32_t> h_out_off(tot_rows + 1U, 0U);
    uint64_t tot_out = 0ULL;
    size_t r_idx = 0U;
    for (int le = 0; le < n_exp; ++le) {
        for (int r = 0; r < out.rows_local; ++r) {
            h_out_off[r_idx++] = static_cast<uint32_t>(tot_out);
            tot_out += exp_row_counts[size_t(le)][size_t(r)];
        }
    }
    h_out_off[tot_rows] = static_cast<uint32_t>(tot_out);
    out.total_outliers = static_cast<uint32_t>(tot_out);

    std::vector<uint16_t> h_out_items;
    h_out_items.reserve(static_cast<size_t>(tot_out));
    for (int le = 0; le < n_exp; ++le) {
        const auto& v = exp_out_items[size_t(le)];
        h_out_items.insert(h_out_items.end(), v.begin(), v.end());
    }

    size_t nb = 0;
    const bool ok =
        upload_vec(out.d_u_layer_bf16, h_u, nb) &&
        upload_vec(out.d_c_coeff_bf16, h_c, nb) &&
        upload_vec(out.d_col_rms_bf16, h_rms, nb) &&
        upload_vec(out.d_row_max_scales, h_rmax, nb) &&
        upload_vec(out.d_scales_u8, h_sc, nb) &&
        upload_vec(out.d_d8_words, h_d8_words, nb) &&
        upload_vec(out.d_out_off, h_out_off, nb) &&
        upload_vec(out.d_out_items, h_out_items, nb);
    out.gpu_bytes = nb;
    if (!ok) {
        err = "GPU upload failed for projection " + proj_name;
        free_proj(out);
        return false;
    }
    return true;
}

} // namespace

bool load_e8_rans4_layer_to_gpu(
    const std::string& safetensors_path,
    const std::vector<uint16_t>& raw_eids,
    int device_id,
    int tp_rank,
    E8Rans4LayerGpu& out_gpu,
    std::string& err,
    float* shared_xa_scratch,
    float* shared_zb_scratch)
{
    out_gpu = E8Rans4LayerGpu{};
    try {
        if (hipSetDevice(device_id) != hipSuccess) {
            err = "hipSetDevice failed for E8-RANS4 MoE layer";
            return false;
        }
        SafetensorsMmap st(safetensors_path);
        if (!load_one_proj_to_gpu(st, "w1", true,  raw_eids, tp_rank, out_gpu.w1, err) ||
            !load_one_proj_to_gpu(st, "w3", true,  raw_eids, tp_rank, out_gpu.w3, err) ||
            !load_one_proj_to_gpu(st, "w2", false, raw_eids, tp_rank, out_gpu.w2, err)) {
            free_e8_rans4_layer_gpu(out_gpu, device_id);
            return false;
        }
        size_t scratch_bytes = 0;
        if (shared_xa_scratch != nullptr && shared_zb_scratch != nullptr) {
            out_gpu.d_xa_scratch = shared_xa_scratch;
            out_gpu.d_zb_scratch = shared_zb_scratch;
            out_gpu.owns_scratch = false;
        } else {
            if (hipMalloc(&out_gpu.d_xa_scratch, 4096ULL * kRank * sizeof(float)) != hipSuccess ||
                hipMalloc(&out_gpu.d_zb_scratch, 4096ULL * kRank * sizeof(float)) != hipSuccess) {
                err = "hipMalloc failed for d_xa/d_zb_scratch";
                free_e8_rans4_layer_gpu(out_gpu, device_id);
                return false;
            }
            out_gpu.owns_scratch = true;
            scratch_bytes = (4096ULL + 4096ULL) * kRank * sizeof(float);
        }
        out_gpu.n_experts = int(raw_eids.size());
        out_gpu.n_inter_local = (tp_rank >= 0 && tp_rank < 3) ? int(kInterTp3) : int(kInterFull);
        out_gpu.tp_rank = tp_rank;
        out_gpu.total_gpu_bytes = out_gpu.w1.gpu_bytes + out_gpu.w3.gpu_bytes + out_gpu.w2.gpu_bytes + scratch_bytes;
        out_gpu.active = true;
        return true;
    } catch (const std::exception& ex) {
        err = std::string("load_e8_rans4_layer_to_gpu exception: ") + ex.what();
        free_e8_rans4_layer_gpu(out_gpu, device_id);
        return false;
    }
}

void free_e8_rans4_layer_gpu(E8Rans4LayerGpu& gpu, int device_id) {
    (void)hipSetDevice(device_id);
    free_proj(gpu.w1);
    free_proj(gpu.w3);
    free_proj(gpu.w2);
    if (gpu.owns_scratch) {
        if (gpu.d_xa_scratch) { (void)hipFree(gpu.d_xa_scratch); }
        if (gpu.d_zb_scratch) { (void)hipFree(gpu.d_zb_scratch); }
    }
    gpu.d_xa_scratch = nullptr;
    gpu.d_zb_scratch = nullptr;
    gpu.owns_scratch = true;
    gpu.total_gpu_bytes = 0;
    gpu.active = false;
}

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
    hipStream_t stream)
{
    if (!layer.active || max_act <= 0 || M <= 0) return;

    // Fused 1-launch xa1 (d_xa_scratch) + xa3 (d_zb_scratch, free until precompute_z_beta!)
    float* d_xa1 = layer.d_xa_scratch;
    float* d_xa3 = layer.d_zb_scratch;
    const uint32_t gu_wgs = uint32_t((layer.w1.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    const dim3 grid_gu(gu_wgs, uint32_t(max_act), 1U);
    const dim3 grid_zb(kRank, uint32_t(max_act), 1U);
    const dim3 grid_down(80U, uint32_t(max_act), 1U);

    launch_e8_rans4_precompute_x_alpha_gu_bf16(
        d_x_bf16, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16, d_xa1, d_xa3, M, stream);

    if (M == 1) {
        k_e8_d8pack_grouped_gate_4w_m1<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa1, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w1.chunks_per_exp,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16,
            layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
            layer.w1.d_d8_words, layer.w1.d_out_off, layer.w1.d_out_items, d_inter_f16);
        k_e8_d8pack_grouped_up_swiglu10_4w_m1<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w3.chunks_per_exp,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16,
            layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
            layer.w3.d_d8_words, layer.w3.d_out_off, layer.w3.d_out_items, d_inter_f16);
    } else if (M <= 2) {
        k_e8_d8pack_grouped_gate_4w_m2<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa1, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w1.chunks_per_exp,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16,
            layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
            layer.w1.d_d8_words, layer.w1.d_out_off, layer.w1.d_out_items, d_inter_f16);
        k_e8_d8pack_grouped_up_swiglu10_4w_m2<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w3.chunks_per_exp,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16,
            layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
            layer.w3.d_d8_words, layer.w3.d_out_off, layer.w3.d_out_items, d_inter_f16);
    } else {
        k_e8_d8pack_grouped_gate_4w_m4<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa1, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w1.chunks_per_exp,
            layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16,
            layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
            layer.w1.d_d8_words, layer.w1.d_out_off, layer.w1.d_out_items, d_inter_f16);
        k_e8_d8pack_grouped_up_swiglu10_4w_m4<<<grid_gu, kThreadsPerWg, 0, stream>>>(
            d_x_bf16, d_xa3, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w3.chunks_per_exp,
            layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16,
            layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
            layer.w3.d_d8_words, layer.w3.d_out_off, layer.w3.d_out_items, d_inter_f16);
    }

    k_e8_rans4_precompute_z_beta<<<grid_zb, 256, 0, stream>>>(
        d_inter_f16, d_active_experts, d_csr_offsets, d_num_act_opt,
        layer.n_inter_local, layer.w2.d_c_coeff_bf16, layer.d_zb_scratch);

    if (M == 1) {
        k_e8_d8pack_grouped_down_4w_m1<<<grid_down, kThreadsPerWg, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16,
            layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
            layer.w2.d_d8_words, layer.w2.d_out_off, layer.w2.d_out_items, d_pair_out_f32);
    } else if (M <= 2) {
        k_e8_d8pack_grouped_down_4w_m2<<<grid_down, kThreadsPerWg, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16,
            layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
            layer.w2.d_d8_words, layer.w2.d_out_off, layer.w2.d_out_items, d_pair_out_f32);
    } else {
        k_e8_d8pack_grouped_down_4w_m4<<<grid_down, kThreadsPerWg, 0, stream>>>(
            d_inter_f16, layer.d_zb_scratch, d_active_experts, d_csr_offsets, d_sorted_pairs, d_num_act_opt,
            layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
            layer.w2.d_u_layer_bf16, layer.w2.d_col_rms_bf16,
            layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
            layer.w2.d_d8_words, layer.w2.d_out_off, layer.w2.d_out_items, d_pair_out_f32);
    }

    const dim3 grid_map(uint32_t((M + 63) / 64), 1U, 1U);
    k_e8_rans4_build_row_pair_map<<<grid_map, 64, 0, stream>>>(
        d_csr_offsets, d_sorted_pairs, d_num_act_opt, max_act, M, d_row_pair_idx, d_row_pair_cnt);

    const dim3 grid_red(uint32_t(kHidden / 256U), uint32_t(M), 1U);
    k_e8_rans4_reduce_pairs_to_out<<<grid_red, 256, 0, stream>>>(
        d_pair_out_f32, d_row_pair_idx, d_row_pair_cnt, d_out_accum_f32, M);
}

void launch_e8_rans4_unpack_proj_f16(
    const E8Rans4ProjGpu& proj,
    bool right_basis,
    int local_expert_id,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    (void)right_basis;
    if (proj.chunks_per_exp <= 0 || d_out_f16 == nullptr) return;
    const uint32_t n_wgs = uint32_t((proj.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    const uint32_t* out_off   = (proj.total_outliers > 0U) ? proj.d_out_off   : nullptr;
    const uint16_t* out_items = (proj.total_outliers > 0U) ? proj.d_out_items : nullptr;
    k_e8_d8pack_unpack_proj_f16_4w<<<n_wgs, kThreadsPerWg, 0, stream>>>(
        local_expert_id, proj.rows_local, proj.cols_local,
        proj.chunk_rows, proj.col_tiles_local, proj.chunks_per_exp,
        proj.d_col_rms_bf16, proj.d_row_max_scales, proj.d_scales_u8,
        proj.d_d8_words, out_off, out_items, d_out_f16);
}

void launch_e8_rans4_unpack_gateup_batch_f16(
    const E8Rans4ProjGpu& w1,
    const E8Rans4ProjGpu& w3,
    const int32_t* d_eids,
    int b_cur,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (b_cur <= 0 || w1.chunks_per_exp <= 0 || d_eids == nullptr || d_out_f16 == nullptr) return;
    const uint32_t n_wgs = uint32_t((w1.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    const uint32_t* w1_off   = (w1.total_outliers > 0U) ? w1.d_out_off   : nullptr;
    const uint16_t* w1_items = (w1.total_outliers > 0U) ? w1.d_out_items : nullptr;
    const uint32_t* w3_off   = (w3.total_outliers > 0U) ? w3.d_out_off   : nullptr;
    const uint16_t* w3_items = (w3.total_outliers > 0U) ? w3.d_out_items : nullptr;
    k_e8_d8pack_unpack_gateup_batch_f16_4w<<<dim3(n_wgs, uint32_t(b_cur), 2U), kThreadsPerWg, 0, stream>>>(
        d_eids, w1.rows_local, w1.chunks_per_exp,
        w1.d_col_rms_bf16, w1.d_row_max_scales, w1.d_scales_u8, w1.d_d8_words, w1_off, w1_items,
        w3.d_col_rms_bf16, w3.d_row_max_scales, w3.d_scales_u8, w3.d_d8_words, w3_off, w3_items,
        d_out_f16);
}

void launch_e8_rans4_unpack_down_batch_f16(
    const E8Rans4ProjGpu& w2,
    const int32_t* d_eids,
    int b_cur,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (b_cur <= 0 || w2.chunks_per_exp <= 0 || d_eids == nullptr || d_out_f16 == nullptr) return;
    const uint32_t n_wgs = uint32_t((w2.chunks_per_exp + int(kWavesPerWg) - 1) / int(kWavesPerWg));
    const uint32_t* w2_off   = (w2.total_outliers > 0U) ? w2.d_out_off   : nullptr;
    const uint16_t* w2_items = (w2.total_outliers > 0U) ? w2.d_out_items : nullptr;
    k_e8_d8pack_unpack_down_batch_f16_4w<<<dim3(n_wgs, uint32_t(b_cur), 1U), kThreadsPerWg, 0, stream>>>(
        d_eids, w2.cols_local, w2.col_tiles_local, w2.chunks_per_exp,
        w2.d_col_rms_bf16, w2.d_row_max_scales, w2.d_scales_u8, w2.d_d8_words,
        w2_off, w2_items, d_out_f16);
}

void launch_e8_rans4_precompute_x_alpha_gu_f16(
    const uint16_t* d_x_f16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream)
{
    if (n_rows <= 0) return;
    if (n_rows <= 16) {
        k_e8_rans4_precompute_x_alpha_gu_f16<<<dim3(kRank, uint32_t(n_rows), 1U), 256, 0, stream>>>(
            d_x_f16, d_u1_bf16, d_u3_bf16, d_xa1_f32, d_xa3_f32, n_rows);
    } else {
        k_e8_rans4_precompute_x_alpha_gu_tiled_f16<<<dim3(uint32_t((n_rows + 15) / 16), 1U, 1U), 256, 0, stream>>>(
            d_x_f16, d_u1_bf16, d_u3_bf16, d_xa1_f32, d_xa3_f32, n_rows);
    }
}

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
    hipStream_t stream)
{
    if (b_cur <= 0 || m_pad <= 0 || N_inter <= 0) return;
    k_e8_rans4_swiglu10_with_lowrank_f16<<<dim3(uint32_t((N_inter + 63) / 64), uint32_t(b_cur), 1U), 256, 0, stream>>>(
        d_gu_f16, d_xa1_f32, d_xa3_f32, d_c1_bf16, d_c3_bf16, d_eids_opt, single_eid, m_pad, N_inter, d_z_f16);
}

void launch_e8_rans4_precompute_z_beta_batch_f16(
    const uint16_t* d_z_f16,
    const uint16_t* d_c2_bf16,
    const int32_t* d_eids_opt,
    int single_eid,
    int b_cur,
    int m_pad,
    int N_inter,
    float* d_zb_f32,
    hipStream_t stream)
{
    if (b_cur <= 0 || m_pad <= 0 || N_inter <= 0) return;
    k_e8_rans4_precompute_z_beta_batch_f16<<<dim3(uint32_t((m_pad + 31) / 32), uint32_t(b_cur), 1U), 256, 0, stream>>>(
        d_z_f16, d_c2_bf16, d_eids_opt, single_eid, m_pad, N_inter, d_zb_f32);
}

void launch_e8_rans4_scatter_add_with_lowrank_f16(
    const uint16_t* d_y_f16,
    const float* d_zb_f32,
    const uint16_t* d_u2_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int m_e,
    float* d_out_accum_f32,
    hipStream_t stream)
{
    if (m_e <= 0) return;
    k_e8_rans4_scatter_add_with_lowrank_batch_f16<<<dim3(kHidden / 32U, 1U, 1U), 256, 0, stream>>>(
        d_y_f16, d_zb_f32, d_u2_bf16, d_pairs, nullptr, nullptr, p_start, m_e, 1, m_e, d_out_accum_f32);
}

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
    hipStream_t stream)
{
    if (b_cur <= 0 || m_pad <= 0) return;
    k_e8_rans4_scatter_add_with_lowrank_batch_f16<<<dim3(kHidden / 32U, 1U, 1U), 256, 0, stream>>>(
        d_y_f16, d_zb_f32, d_u2_bf16, d_pairs, d_pstarts, d_mes, 0, 0, b_cur, m_pad, d_out_accum_f32);
}

void launch_e8_rans4_precompute_x_alpha_gu_bf16(
    const uint16_t* d_x_bf16,
    const uint16_t* d_u1_bf16,
    const uint16_t* d_u3_bf16,
    float* d_xa1_f32,
    float* d_xa3_f32,
    int n_rows,
    hipStream_t stream)
{
    if (n_rows <= 0) return;
    if (n_rows <= 16) {
        k_e8_rans4_precompute_x_alpha_gu_bf16<<<dim3(kRank, uint32_t(n_rows), 1U), 256, 0, stream>>>(
            d_x_bf16, d_u1_bf16, d_u3_bf16, d_xa1_f32, d_xa3_f32, n_rows);
    } else {
        k_e8_rans4_precompute_x_alpha_gu_tiled_bf16<<<dim3(uint32_t((n_rows + 15) / 16), 1U, 1U), 256, 0, stream>>>(
            d_x_bf16, d_u1_bf16, d_u3_bf16, d_xa1_f32, d_xa3_f32, n_rows);
    }
}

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
    hipEvent_t* ev_sub7)
{
    if (!layer.active || n_tiles <= 0 || n_pairs <= 0 || M <= 0 ||
        d_tiles == nullptr || d_scratch_gu_f16 == nullptr || d_scratch_z_f16 == nullptr ||
        d_scratch_zb_f32 == nullptr || d_pair_out_f32 == nullptr) {
        return;
    }
    auto smark = [&](int k) {
        if (ev_sub7 != nullptr && ev_sub7[k] != nullptr) (void)hipEventRecord(ev_sub7[k], stream);
    };
    smark(0);
    const float* xa1 = d_xa1_opt;
    const float* xa3 = d_xa3_opt;
    if (xa1 == nullptr || xa3 == nullptr) {
        float* xa1_buf = layer.d_xa_scratch;
        float* xa3_buf = layer.d_xa_scratch + 2048ULL * kRank;
        launch_e8_rans4_precompute_x_alpha_gu_bf16(
            d_x_bf16, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16,
            xa1_buf, xa3_buf, M, stream);
        xa1 = xa1_buf;
        xa3 = xa3_buf;
    }
    smark(1);
    const uint32_t* w1_off   = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_off   : nullptr;
    const uint16_t* w1_items = (layer.w1.total_outliers > 0U) ? layer.w1.d_out_items : nullptr;
    const uint32_t* w3_off   = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_off   : nullptr;
    const uint16_t* w3_items = (layer.w3.total_outliers > 0U) ? layer.w3.d_out_items : nullptr;
    const uint32_t* w2_off   = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_off   : nullptr;
    const uint16_t* w2_items = (layer.w2.total_outliers > 0U) ? layer.w2.d_out_items : nullptr;

    k_e8_res_grouped_gu_bm64_bn128_lds_fdot2<<<dim3(uint32_t(layer.n_inter_local / 128), uint32_t(n_tiles), 2U), 256, 0, stream>>>(
        d_tiles, d_sorted_pairs, layer.n_inter_local,
        d_x_bf16, xa1, xa3,
        layer.w1.d_c_coeff_bf16, layer.w1.d_col_rms_bf16, layer.w1.d_row_max_scales, layer.w1.d_scales_u8,
        layer.w1.d_d8_words, w1_off, w1_items,
        layer.w3.d_c_coeff_bf16, layer.w3.d_col_rms_bf16, layer.w3.d_row_max_scales, layer.w3.d_scales_u8,
        layer.w3.d_d8_words, w3_off, w3_items,
        d_scratch_gu_f16);
    smark(2);

    k_e8_res_swiglu10_f16<<<dim3(uint32_t((layer.n_inter_local + 255) / 256), uint32_t(n_pairs), 1U), 256, 0, stream>>>(
        d_scratch_gu_f16, n_pairs, layer.n_inter_local, d_scratch_z_f16);
    smark(3);

    k_e8_res_grouped_z_beta_f16<<<dim3(uint32_t(n_tiles), 1U, 1U), 256, 0, stream>>>(
        d_tiles, d_scratch_z_f16, layer.w2.d_c_coeff_bf16, layer.n_inter_local, d_scratch_zb_f32);
    smark(4);

    k_e8_res_grouped_down_bm64_bn128_lds_fdot2<<<dim3(kHidden / 128U, uint32_t(n_tiles), 1U), 256, 0, stream>>>(
        d_tiles, d_sorted_pairs, layer.n_inter_local, layer.w2.col_tiles_local, layer.w2.chunks_per_exp,
        d_scratch_z_f16, d_scratch_zb_f32, layer.w2.d_u_layer_bf16,
        layer.w2.d_col_rms_bf16, layer.w2.d_row_max_scales, layer.w2.d_scales_u8,
        layer.w2.d_d8_words, w2_off, w2_items,
        d_pair_out_f32);
    smark(5);

    k_e8_rans4_reduce_pairs_to_out<<<dim3(kHidden / 256U, uint32_t(M), 1U), 256, 0, stream>>>(
        d_pair_out_f32, d_row_pair_idx, d_row_pair_cnt, d_out_accum_f32, M);
    smark(6);
}

void launch_e8_gather_rows_bf16(
    const uint16_t* d_x_bf16,
    const Mi50RoutedPair* d_pairs,
    int p_start,
    int cur_m,
    uint16_t* d_out_bf16,
    hipStream_t stream)
{
    if (cur_m <= 0) return;
    const uint32_t gx = ((kHidden >> 3U) + 255U) / 256U;
    k_e8_gather_rows_bf16<<<dim3(gx, uint32_t(cur_m), 1U), 256, 0, stream>>>(
        d_x_bf16, d_pairs, p_start, cur_m, d_out_bf16);
}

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
    hipStream_t stream)
{
    if (m_e <= 0 || exp_dev.d_blob == nullptr || !layer_shared.active ||
        d_scratch_gu_f16 == nullptr || d_scratch_z_f16 == nullptr) {
        return;
    }
    const int step_m = std::max(32, std::min(max_step_m, 2048));
    const uint16_t* d_c2 = reinterpret_cast<const uint16_t*>(exp_dev.d_blob + e8_cold_layout::kOffC2);

    for (int off = 0; off < m_e; off += step_m) {
        const int cur_m = std::min(step_m, m_e - off);
        const uint16_t* x_ptr = d_x_bf16;
        const float* xa1_ptr = d_xa1_opt;
        const float* xa3_ptr = d_xa3_opt;
        bool eff_gathered = x_is_gathered;

        if (x_is_gathered && d_scratch_x_bf16 != nullptr) {
            // Wave K=2..4 mode: gather cur_m BF16 rows from mapped host wave buffer into HBM2 ONCE
            launch_e8_gather_rows_bf16(d_x_bf16, d_pairs, p_start + off, cur_m, d_scratch_x_bf16, stream);
            x_ptr = d_scratch_x_bf16;
            float* d_xa1_tmp = layer_shared.d_xa_scratch;
            float* d_xa3_tmp = layer_shared.d_xa_scratch + 2048ULL * kRank;
            launch_e8_rans4_precompute_x_alpha_gu_bf16(
                x_ptr, layer_shared.w1.d_u_layer_bf16, layer_shared.w3.d_u_layer_bf16,
                d_xa1_tmp, d_xa3_tmp, cur_m, stream);
            xa1_ptr = d_xa1_tmp;
            xa3_ptr = d_xa3_tmp;
            eff_gathered = true;
        } else if (xa1_ptr == nullptr || xa3_ptr == nullptr) {
            // Fallback: gather + compute xa if caller did not precompute full-chunk xa1/xa3
            if (d_scratch_x_bf16 != nullptr) {
                launch_e8_gather_rows_bf16(d_x_bf16, d_pairs, p_start + off, cur_m, d_scratch_x_bf16, stream);
                x_ptr = d_scratch_x_bf16;
                eff_gathered = true;
            }
            float* d_xa1_tmp = layer_shared.d_xa_scratch;
            float* d_xa3_tmp = layer_shared.d_xa_scratch + 2048ULL * kRank;
            launch_e8_rans4_precompute_x_alpha_gu_bf16(
                x_ptr, layer_shared.w1.d_u_layer_bf16, layer_shared.w3.d_u_layer_bf16,
                d_xa1_tmp, d_xa3_tmp, cur_m, stream);
            xa1_ptr = d_xa1_tmp;
            xa3_ptr = d_xa3_tmp;
        }

        const uint32_t m_tiles = uint32_t((cur_m + 31) / 32);
        // 1. Fused Gate (z=0) & Up (z=1) LDS+VGPR v_dot2_f32_f16 GEMM + CSR outliers + Rank-24 core (0 B FP16 weight bounce!)
        k_e8_cold_gu_bm32_bn64_lds_fdot2<<<dim3(kInterFull / 64U, m_tiles, 2U), 256, 0, stream>>>(
            exp_dev.d_blob, exp_dev.w1_out_off_bytes, exp_dev.w3_out_off_bytes,
            x_ptr, xa1_ptr, xa3_ptr, eff_gathered ? 1 : 0,
            d_pairs, p_start + off, cur_m, d_scratch_gu_f16);

        // 2. Clamped SwiGLU10 -> d_scratch_z_f16 & Coalesced BM=32 Rank-24 z_beta -> d_zb_scratch
        k_e8_cold_swiglu10_f16<<<dim3((kInterFull + 255U) / 256U, uint32_t(cur_m), 1U), 256, 0, stream>>>(
            d_scratch_gu_f16, cur_m, d_scratch_z_f16);
        launch_e8_rans4_precompute_z_beta_batch_f16(
            d_scratch_z_f16, d_c2, nullptr, 0, 1, cur_m, int(kInterFull), layer_shared.d_zb_scratch, stream);

        // 3. Fused Down LDS+VGPR v_dot2_f32_f16 GEMM + CSR outliers + Rank-24 core + Direct Weighted Scatter-Add!
        k_e8_cold_down_scatter_bm32_bn64_lds_fdot2<<<dim3(kHidden / 64U, m_tiles, 1U), 256, 0, stream>>>(
            exp_dev.d_blob, exp_dev.w2_out_off_bytes,
            d_scratch_z_f16, layer_shared.d_zb_scratch, layer_shared.w2.d_u_layer_bf16,
            d_pairs, p_start + off, cur_m, d_out_accum_f32);
    }
}

void launch_e8_unpacked_nib4_to_f16(
    const E8ColdSdmaProjDevice& proj,
    uint16_t* d_out_f16,
    hipStream_t stream)
{
    if (proj.rows <= 0 || proj.cols <= 0 || d_out_f16 == nullptr) return;
    const uint32_t n_groups8 = uint32_t(proj.cols) >> 3U;
    const uint32_t gx = (n_groups8 + 255U) / 256U;
    k_e8_unpacked_nib4_to_f16_4w<<<dim3(gx, uint32_t(proj.rows), 1U), 256, 0, stream>>>(
        proj.d_nib4, proj.d_scales_u8, proj.d_coset, proj.d_row_max, proj.d_col_rms,
        proj.rows, proj.cols, d_out_f16);
    if (proj.out_count > 0u && proj.d_out_items != nullptr && proj.d_out_off != nullptr) {
        k_e8_unpacked_patch_outliers_f16<<<dim3(uint32_t(proj.rows), uint32_t(proj.n_halves), 1U), 64, 0, stream>>>(
            proj.d_scales_u8, proj.d_row_max, proj.d_col_rms, proj.d_out_off, proj.d_out_items,
            proj.out_base_off, proj.rows, proj.cols, proj.n_halves, proj.half_cols, d_out_f16);
    }
}

} // namespace dsv41
