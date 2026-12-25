// Wave 9.3 Phase B: Zero-Scratch gfx906 Unpack, Gather, Fused SwiGLU10+WHT128, & Scatter Kernels
// Zero dynamic local arrays, ScratchSize == 0, 0 SGPR/VGPR spills, 0 trig, 0 system-scope RMW atomics.

#include "dsv41_wave9_3_prefill_kernels.hpp"
#include <hip/hip_fp16.h>

namespace dsv41 {
namespace {

__device__ __forceinline__ uint16_t d_w93_f32_to_f16_clamped(float x) noexcept {
    x = fmaxf(-65504.0f, fminf(65504.0f, x));
    return __half_as_ushort(__float2half_rn(x));
}

__device__ __forceinline__ float d_w93_f16_to_f32(uint16_t h) noexcept {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float d_w93_bf16_to_f32(uint16_t b) noexcept {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t d_w93_f32_to_bf16_rne(float v) noexcept {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

__device__ __forceinline__ float d_w93_ue8m0_to_f32(uint8_t b) noexcept {
    if (b == 255u) return 0.0f;
    const uint32_t bits = (b == 0u) ? 0x00400000u : (uint32_t(b) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t d_w93_fp8_e4m3_to_f16_bits(uint8_t b) noexcept {
    const uint32_t s = uint32_t(b & 0x80u) << 8;
    const uint32_t em = uint32_t(b & 0x7Fu);
    if (em == 0x7Fu) return uint16_t(s);
    const uint32_t e = em >> 3;
    const uint32_t m = em & 7u;
    const uint32_t norm_mag = ((e + 8u) << 10) | (m << 7);
    const uint32_t sub_mag = uint32_t((0x232221201E1C1800ULL >> (m * 8u)) & 0xFFULL) << 8;
    return uint16_t(s | ((e == 0u) ? sub_mag : norm_mag));
}

}  // namespace

// 1. Register-only FP8 E4M3 + UE8M0_32 -> FP16 unpack (0 LDS, 0 __syncthreads(), max occupancy!)
__global__ __launch_bounds__(256, 8)
void k_w93_unpack_fp8_to_f16(
    const uint8_t* __restrict__ fp8,
    const uint8_t* __restrict__ ue8m0,
    uint16_t* __restrict__ out_f16,
    int N, int K, int per_row_scale)
{
    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;       // 0..31 within 32-element UE8M0 block
    const int r_in = tid >> 5;       // 0..7
    const int row  = int(blockIdx.y) * 8 + r_in;
    const int kb   = int(blockIdx.x);
    const int col  = kb * 32 + lane;
    if (row >= N || col >= K) return;

    const int k_blks = K >> 5;
    const int s_row  = (per_row_scale != 0) ? row : (row >> 5);
    const float sc   = d_w93_ue8m0_to_f32(ue8m0[size_t(s_row) * size_t(k_blks) + size_t(kb)]);
    const uint8_t qb = fp8[size_t(row) * size_t(K) + size_t(col)];
    const float qf   = d_w93_f16_to_f32(d_w93_fp8_e4m3_to_f16_bits(qb));
    out_f16[size_t(row) * size_t(K) + size_t(col)] = d_w93_f32_to_f16_clamped(qf * sc);
}

// 2. BF16 -> FP16 clamped conversion
__global__ __launch_bounds__(256, 8)
void k_w93_bf16_to_f16(
    const uint16_t* __restrict__ in_bf16,
    uint16_t* __restrict__ out_f16,
    size_t n_elems)
{
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_elems) {
        out_f16[idx] = d_w93_f32_to_f16_clamped(d_w93_bf16_to_f32(in_bf16[idx]));
    }
}

// 3. FP32 -> BF16 RNE conversion
__global__ __launch_bounds__(256, 8)
void k_w93_f32_to_bf16_rne(
    const float* __restrict__ in_f32,
    uint16_t* __restrict__ out_bf16,
    size_t n_elems)
{
    const size_t idx = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    if (idx < n_elems) {
        out_bf16[idx] = d_w93_f32_to_bf16_rne(in_f32[idx]);
    }
}

// 6. Gather m_e token rows from d_x_rot_f16[M, 5120] -> contiguous d_gather_f16[m_e, 5120]
__global__ __launch_bounds__(256, 8)
void k_w93_gather_rows_f16(
    const uint16_t* __restrict__ x_rot_f16,
    const Mi50RoutedPair* __restrict__ pairs,
    int p_start,
    int m_e,
    uint16_t* __restrict__ gather_f16)
{
    const int r    = int(blockIdx.y);
    const int col4 = int(blockIdx.x) * 256 + int(threadIdx.x); // 0..639 uint4s (640 * 8 = 5120 FP16)
    if (col4 >= 640) return;
    uint4* dst = reinterpret_cast<uint4*>(gather_f16 + size_t(r) * 5120u);
    if (r >= m_e) {
        dst[col4] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int src_row = pairs[p_start + r].row;
    const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + size_t(src_row) * 5120u);
    dst[col4] = src[col4];
}

// 7. Fused Clamped-SwiGLU10 + WHT128(signs_i) -> FP16
__global__ __launch_bounds__(128, 8)
void k_w93_swiglu10_wht128_f32_to_f16(
    const float* __restrict__ gu_f32,
    const uint64_t* __restrict__ signs_i,
    uint16_t* __restrict__ zrot_f16,
    int N_inter)
{
    __shared__ float s_xwave[128];
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;
    const int wid    = tid >> 6;
    const int blk128 = int(blockIdx.x);
    const int r      = int(blockIdx.y);
    const int col    = blk128 * 128 + tid;

    const size_t row_off = size_t(r) * size_t(2 * N_inter);
    const float g = gu_f32[row_off + size_t(col)];
    const float u = gu_f32[row_off + size_t(N_inter + col)];
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    float v = (gc / (1.0f + __expf(-gc))) * uc;

    if (signs_i == nullptr) {
        zrot_f16[size_t(r) * size_t(N_inter) + size_t(col)] = d_w93_f32_to_f16_clamped(v);
        return;
    }

    const uint64_t sw = signs_i[col >> 6];
    if ((sw >> (col & 63)) & 1ULL) v = -v;

    #pragma unroll
    for (int len = 1; len <= 32; len <<= 1) {
        const float partner = __shfl_xor(v, len, 64);
        v = (lane & len) ? (partner - v) : (v + partner);
    }
    s_xwave[tid] = v;
    __syncthreads();

    const float a = s_xwave[lane];
    const float b = s_xwave[64 + lane];
    const float res = ((wid == 0) ? (a + b) : (a - b)) * 0.08838834764831844655f;
    zrot_f16[size_t(r) * size_t(N_inter) + size_t(col)] = d_w93_f32_to_f16_clamped(res);
}

// 8. Zero-Atomic Coalesced float4 Weighted Scatter-Add: d_y_f32[m_e, 5120] -> d_out_accum_f32[pr.row, 5120]
// Within a single expert bucket [p_start, p_start + m_e), every pr.row is distinct (top-k chooses distinct experts/token).
__global__ __launch_bounds__(256, 8)
void k_w93_scatter_add_weighted_f32(
    const float* __restrict__ y_f32,
    const Mi50RoutedPair* __restrict__ pairs,
    int p_start,
    float* __restrict__ out_accum_f32)
{
    const int r    = int(blockIdx.y);
    const int col4 = int(blockIdx.x) * 256 + int(threadIdx.x); // 0..1279 float4s (1280 * 4 = 5120)
    if (col4 >= 1280) return;
    const Mi50RoutedPair pr = pairs[p_start + r];
    const float w = pr.weight;
    if (w == 0.0f) return;
    const float4 yv = reinterpret_cast<const float4*>(y_f32 + size_t(r) * 5120u)[col4];
    float4* dst = reinterpret_cast<float4*>(out_accum_f32 + size_t(pr.row) * 5120u);
    float4 av = dst[col4];
    av.x += yv.x * w;
    av.y += yv.y * w;
    av.z += yv.z * w;
    av.w += yv.w * w;
    dst[col4] = av;
}

// ---- Host Launchers ----
void launch_w93_unpack_fp8_to_f16(
    const uint8_t* d_fp8, const uint8_t* d_ue8m0, uint16_t* d_out_f16,
    int N, int K, bool per_row_scale, hipStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    hipLaunchKernelGGL(k_w93_unpack_fp8_to_f16,
                       dim3(unsigned(K >> 5), unsigned((N + 7) >> 3)), dim3(256), 0, stream,
                       d_fp8, d_ue8m0, d_out_f16, N, K, per_row_scale ? 1 : 0);
}

void launch_w93_bf16_to_f16(
    const uint16_t* d_in_bf16, uint16_t* d_out_f16, size_t n_elems, hipStream_t stream)
{
    if (n_elems == 0) return;
    hipLaunchKernelGGL(k_w93_bf16_to_f16,
                       dim3(unsigned((n_elems + 255u) / 256u)), dim3(256), 0, stream,
                       d_in_bf16, d_out_f16, n_elems);
}

void launch_w93_f32_to_bf16_rne(
    const float* d_in_f32, uint16_t* d_out_bf16, size_t n_elems, hipStream_t stream)
{
    if (n_elems == 0) return;
    hipLaunchKernelGGL(k_w93_f32_to_bf16_rne,
                       dim3(unsigned((n_elems + 255u) / 256u)), dim3(256), 0, stream,
                       d_in_f32, d_out_bf16, n_elems);
}

void launch_w93_gather_rows_f16(
    const uint16_t* d_x_rot_f16, const Mi50RoutedPair* d_pairs,
    int p_start, int m_e, uint16_t* d_gather_f16, hipStream_t stream, int m_pad)
{
    if (m_e <= 0) return;
    const int grid_y = (m_pad > m_e) ? m_pad : m_e;
    hipLaunchKernelGGL(k_w93_gather_rows_f16,
                       dim3(3u, unsigned(grid_y)), dim3(256), 0, stream,
                       d_x_rot_f16, d_pairs, p_start, m_e, d_gather_f16);
}

void launch_w93_swiglu10_wht128_f32_to_f16(
    const float* d_gu_f32, const uint64_t* d_signs_i,
    uint16_t* d_zrot_f16, int m_e, int N_inter, hipStream_t stream)
{
    if (m_e <= 0 || N_inter <= 0 || (N_inter & 127) != 0) return;
    hipLaunchKernelGGL(k_w93_swiglu10_wht128_f32_to_f16,
                       dim3(unsigned(N_inter >> 7), unsigned(m_e)), dim3(128), 0, stream,
                       d_gu_f32, d_signs_i, d_zrot_f16, N_inter);
}

void launch_w93_scatter_add_weighted_f32(
    const float* d_y_f32, const Mi50RoutedPair* d_pairs,
    int p_start, int m_e, float* d_out_accum_f32, hipStream_t stream)
{
    if (m_e <= 0) return;
    hipLaunchKernelGGL(k_w93_scatter_add_weighted_f32,
                       dim3(5u, unsigned(m_e)), dim3(256), 0, stream,
                       d_y_f32, d_pairs, p_start, d_out_accum_f32);
}

// ============================================================================
// Wave 11 Wire & Epilogue Kernels: Zero-Scratch INT8/BF16 Wire & SwiGLU10
// ============================================================================

// Per-128-element (per-WHT128-block) symmetric INT8 + FP16 scale quantization (1 block of 128 elems = 32 threads,
// 8 blocks/CTA = 256 threads; 0 LDS, pure warp-shuffle reduction, cos >= 0.99997 with 40 FP16 scales/row!)
__global__ __launch_bounds__(256, 8)
void k_w94_quant_f16_to_int8_rowwise(
    const uint16_t* __restrict__ in_f16,
    int8_t*         __restrict__ out_i8,
    uint16_t*       __restrict__ out_scales_f16,
    int M, int K)
{
    const int k_blks = K >> 7;  // 40 for K=5120
    const int tid    = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int sub    = tid >> 5;  // 0..7 blocks per CTA
    const int gblk   = int(blockIdx.x) * 8 + sub;
    const int total_blks = M * k_blks;
    if (gblk >= total_blks) return;

    const int elem_off = gblk * 128 + lane32 * 4;
    const uint2 p = *reinterpret_cast<const uint2*>(in_f16 + size_t(elem_off));
    const float f0 = d_w93_f16_to_f32(uint16_t(p.x & 0xFFFFu));
    const float f1 = d_w93_f16_to_f32(uint16_t(p.x >> 16));
    const float f2 = d_w93_f16_to_f32(uint16_t(p.y & 0xFFFFu));
    const float f3 = d_w93_f16_to_f32(uint16_t(p.y >> 16));

    float bmax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        bmax = fmaxf(bmax, __shfl_xor(bmax, off, 32));
    }

    const float sc      = fmaxf(bmax * (1.0f / 127.0f), 1.0e-7f);
    const uint16_t sc16 = d_w93_f32_to_f16_clamped(sc);
    const float sc_eff  = fmaxf(d_w93_f16_to_f32(sc16), 1.0e-7f);
    const float inv_sc  = 1.0f / sc_eff;
    if (lane32 == 0) {
        out_scales_f16[gblk] = sc16;
    }

    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sc)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sc)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sc)));
    *reinterpret_cast<uint32_t*>(out_i8 + size_t(elem_off)) =
        (uint32_t(q0 & 0xFF) << 0)  |
        (uint32_t(q1 & 0xFF) << 8)  |
        (uint32_t(q2 & 0xFF) << 16) |
        (uint32_t(q3 & 0xFF) << 24);
}

// Per-128-element symmetric INT8 + FP16 scale -> FP16 dequantization (0 LDS, 0 sync, coalesced uint32 -> uint2!)
__global__ __launch_bounds__(256, 8)
void k_w94_dequant_int8_to_f16_rowwise(
    const int8_t*   __restrict__ in_i8,
    const uint16_t* __restrict__ in_scales_f16,
    uint16_t*       __restrict__ out_f16,
    int M, int K)
{
    const int k_blks = K >> 7;
    const int tid    = int(threadIdx.x);
    const int lane32 = tid & 31;
    const int sub    = tid >> 5;
    const int gblk   = int(blockIdx.x) * 8 + sub;
    if (gblk >= M * k_blks) return;

    const float sc = d_w93_f16_to_f32(in_scales_f16[gblk]);
    const int elem_off = gblk * 128 + lane32 * 4;
    const uint32_t pk = *reinterpret_cast<const uint32_t*>(in_i8 + size_t(elem_off));
    const float f0 = float(int8_t(pk & 0xFFu))         * sc;
    const float f1 = float(int8_t((pk >> 8) & 0xFFu))  * sc;
    const float f2 = float(int8_t((pk >> 16) & 0xFFu)) * sc;
    const float f3 = float(int8_t((pk >> 24) & 0xFFu)) * sc;
    uint2 out_v;
    out_v.x = uint32_t(d_w93_f32_to_f16_clamped(f0)) | (uint32_t(d_w93_f32_to_f16_clamped(f1)) << 16);
    out_v.y = uint32_t(d_w93_f32_to_f16_clamped(f2)) | (uint32_t(d_w93_f32_to_f16_clamped(f3)) << 16);
    *reinterpret_cast<uint2*>(out_f16 + size_t(elem_off)) = out_v;
}

// In-place add BF16 vector onto FP32 accumulator (coalesced uint2 -> float4 for 2x smaller dev3 output wire!)
__global__ __launch_bounds__(256, 8)
void k_w94_add_bf16_to_f32_inplace(
    float*          __restrict__ dst_f32,
    const uint16_t* __restrict__ src_bf16,
    size_t n_elems)
{
    const size_t idx4 = (size_t(blockIdx.x) * 256u + size_t(threadIdx.x)) * 4u;
    if (idx4 + 3u < n_elems) {
        const uint2 p = *reinterpret_cast<const uint2*>(src_bf16 + idx4);
        float4* d4 = reinterpret_cast<float4*>(dst_f32 + idx4);
        float4 v = *d4;
        v.x += d_w93_bf16_to_f32(uint16_t(p.x & 0xFFFFu));
        v.y += d_w93_bf16_to_f32(uint16_t(p.x >> 16));
        v.z += d_w93_bf16_to_f32(uint16_t(p.y & 0xFFFFu));
        v.w += d_w93_bf16_to_f32(uint16_t(p.y >> 16));
        *d4 = v;
    } else {
        for (size_t i = idx4; i < n_elems && i < idx4 + 4u; ++i) {
            dst_f32[i] += d_w93_bf16_to_f32(src_bf16[i]);
        }
    }
}

void launch_w94_quant_f16_to_int8_rowwise(
    const uint16_t* d_in_f16, int8_t* d_out_i8, uint16_t* d_out_scales_f16,
    int M, int K, hipStream_t stream)
{
    if (M <= 0 || K <= 0 || (K & 127) != 0) return;
    const int total_blks = M * (K >> 7);
    hipLaunchKernelGGL(k_w94_quant_f16_to_int8_rowwise,
                       dim3(unsigned((total_blks + 7) / 8)), dim3(256), 0, stream,
                       d_in_f16, d_out_i8, d_out_scales_f16, M, K);
}

void launch_w94_dequant_int8_to_f16_rowwise(
    const int8_t* d_in_i8, const uint16_t* d_in_scales_f16, uint16_t* d_out_f16,
    int M, int K, hipStream_t stream)
{
    if (M <= 0 || K <= 0 || (K & 127) != 0) return;
    const int total_blks = M * (K >> 7);
    hipLaunchKernelGGL(k_w94_dequant_int8_to_f16_rowwise,
                       dim3(unsigned((total_blks + 7) / 8)), dim3(256), 0, stream,
                       d_in_i8, d_in_scales_f16, d_out_f16, M, K);
}

void launch_w94_add_bf16_to_f32_inplace(
    float* d_dst_f32, const uint16_t* d_src_bf16, size_t n_elems, hipStream_t stream)
{
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3u) >> 2;
    hipLaunchKernelGGL(k_w94_add_bf16_to_f32_inplace,
                       dim3(unsigned((n4 + 255u) / 256u)), dim3(256), 0, stream,
                       d_dst_f32, d_src_bf16, n_elems);
}

// ---- Wave 9.4 Phase C.2: HHHS (FP16-out / FP32-compute) Zero-Scratch Kernels ----

__global__ __launch_bounds__(256, 8)
void k_w94_f16_to_bf16_rne(
    const uint16_t* __restrict__ in_f16,
    uint16_t*       __restrict__ out_bf16,
    size_t n_elems)
{
    const size_t idx4 = (size_t(blockIdx.x) * 256u + size_t(threadIdx.x)) * 4u;
    if (idx4 + 3u < n_elems) {
        const uint2 p = *reinterpret_cast<const uint2*>(in_f16 + idx4);
        uint2 o;
        const uint32_t b0 = uint32_t(d_w93_f32_to_bf16_rne(d_w93_f16_to_f32(uint16_t(p.x & 0xFFFFu))));
        const uint32_t b1 = uint32_t(d_w93_f32_to_bf16_rne(d_w93_f16_to_f32(uint16_t(p.x >> 16))));
        const uint32_t b2 = uint32_t(d_w93_f32_to_bf16_rne(d_w93_f16_to_f32(uint16_t(p.y & 0xFFFFu))));
        const uint32_t b3 = uint32_t(d_w93_f32_to_bf16_rne(d_w93_f16_to_f32(uint16_t(p.y >> 16))));
        o.x = b0 | (b1 << 16);
        o.y = b2 | (b3 << 16);
        *reinterpret_cast<uint2*>(out_bf16 + idx4) = o;
    } else {
        for (size_t i = idx4; i < n_elems && i < idx4 + 4u; ++i) {
            out_bf16[i] = d_w93_f32_to_bf16_rne(d_w93_f16_to_f32(in_f16[i]));
        }
    }
}

__global__ __launch_bounds__(128, 8)
void k_w94_swiglu10_wht128_f16_to_f16(
    const uint16_t* __restrict__ gu_f16,
    const uint64_t* __restrict__ signs_i,
    uint16_t*       __restrict__ zrot_f16,
    int N_inter)
{
    __shared__ float s_xwave[128];
    const int tid    = int(threadIdx.x);
    const int lane   = tid & 63;
    const int wid    = tid >> 6;
    const int blk128 = int(blockIdx.x);
    const int r      = int(blockIdx.y);
    const int col    = blk128 * 128 + tid;

    const size_t row_off = size_t(r) * size_t(2 * N_inter);
    const float g = d_w93_f16_to_f32(gu_f16[row_off + size_t(col)]);
    const float u = d_w93_f16_to_f32(gu_f16[row_off + size_t(N_inter + col)]);
    const float gc = fminf(g, 10.0f);
    const float uc = fmaxf(-10.0f, fminf(10.0f, u));
    float v = (gc / (1.0f + __expf(-gc))) * uc;

    if (signs_i == nullptr) {
        zrot_f16[size_t(r) * size_t(N_inter) + size_t(col)] = d_w93_f32_to_f16_clamped(v);
        return;
    }

    const uint64_t sw = signs_i[col >> 6];
    if ((sw >> (col & 63)) & 1ULL) v = -v;

    #pragma unroll
    for (int len = 1; len <= 32; len <<= 1) {
        const float partner = __shfl_xor(v, len, 64);
        v = (lane & len) ? (partner - v) : (v + partner);
    }
    s_xwave[tid] = v;
    __syncthreads();

    const float a = s_xwave[lane];
    const float b = s_xwave[64 + lane];
    const float res = ((wid == 0) ? (a + b) : (a - b)) * 0.08838834764831844655f;
    zrot_f16[size_t(r) * size_t(N_inter) + size_t(col)] = d_w93_f32_to_f16_clamped(res);
}

__global__ __launch_bounds__(256, 8)
void k_w94_scatter_add_weighted_f16(
    const uint16_t*       __restrict__ y_f16,
    const Mi50RoutedPair* __restrict__ pairs,
    int p_start,
    float*                __restrict__ out_accum_f32)
{
    const int r    = int(blockIdx.y);
    const int col4 = int(blockIdx.x) * 256 + int(threadIdx.x); // 0..1279 quads (1280 * 4 = 5120)
    if (col4 >= 1280) return;
    const Mi50RoutedPair pr = pairs[p_start + r];
    const float w = pr.weight;
    if (w == 0.0f) return;
    const uint2 yp = reinterpret_cast<const uint2*>(y_f16 + size_t(r) * 5120u)[col4];
    float4* dst = reinterpret_cast<float4*>(out_accum_f32 + size_t(pr.row) * 5120u);
    float4 av = dst[col4];
    av.x += d_w93_f16_to_f32(uint16_t(yp.x & 0xFFFFu)) * w;
    av.y += d_w93_f16_to_f32(uint16_t(yp.x >> 16))     * w;
    av.z += d_w93_f16_to_f32(uint16_t(yp.y & 0xFFFFu)) * w;
    av.w += d_w93_f16_to_f32(uint16_t(yp.y >> 16))     * w;
    dst[col4] = av;
}

__global__ __launch_bounds__(256, 8)
void k_w94_gather_padded_batch_f16(
    const uint16_t*       __restrict__ x_rot_f16,
    const Mi50RoutedPair* __restrict__ pairs,
    const int32_t*        __restrict__ d_pstarts,
    const int32_t*        __restrict__ d_mes,
    int m_pad,
    uint16_t*             __restrict__ gather_f16)
{
    const int bi   = int(blockIdx.z);
    const int r    = int(blockIdx.y);
    const int col4 = int(blockIdx.x) * 256 + int(threadIdx.x); // 0..639 uint4s (640 * 8 = 5120)
    if (col4 >= 640) return;
    uint4* dst = reinterpret_cast<uint4*>(gather_f16 + (size_t(bi) * size_t(m_pad) + size_t(r)) * 5120u);
    const int me = d_mes[bi];
    if (r >= me) {
        dst[col4] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    const int src_row = pairs[d_pstarts[bi] + r].row;
    const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + size_t(src_row) * 5120u);
    dst[col4] = src[col4];
}

__global__ __launch_bounds__(256, 8)
void k_w10_f16_to_f32(
    const uint16_t* __restrict__ in_f16,
    float* __restrict__ out_f32,
    size_t n_elems)
{
    const size_t i4 = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    const size_t base = i4 << 2;
    if (base + 4u <= n_elems) {
        const uint2 hv = reinterpret_cast<const uint2*>(in_f16)[i4];
        float4 fv;
        fv.x = d_w93_f16_to_f32(uint16_t(hv.x & 0xFFFFu));
        fv.y = d_w93_f16_to_f32(uint16_t(hv.x >> 16));
        fv.z = d_w93_f16_to_f32(uint16_t(hv.y & 0xFFFFu));
        fv.w = d_w93_f16_to_f32(uint16_t(hv.y >> 16));
        reinterpret_cast<float4*>(out_f32)[i4] = fv;
    } else if (base < n_elems) {
        for (size_t k = base; k < n_elems; ++k) {
            out_f32[k] = d_w93_f16_to_f32(in_f16[k]);
        }
    }
}

void launch_w94_f16_to_bf16_rne(
    const uint16_t* d_in_f16, uint16_t* d_out_bf16, size_t n_elems, hipStream_t stream)
{
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3u) >> 2;
    hipLaunchKernelGGL(k_w94_f16_to_bf16_rne,
                       dim3(unsigned((n4 + 255u) / 256u)), dim3(256), 0, stream,
                       d_in_f16, d_out_bf16, n_elems);
}

__global__ __launch_bounds__(256, 8)
void k_w10_add_3bf16_to_f32_and_bf16(
    const float*    __restrict__ base_f32,
    const uint16_t* __restrict__ add0_bf16,
    const uint16_t* __restrict__ add1_bf16,
    const uint16_t* __restrict__ add2_bf16,
    uint16_t*       __restrict__ out_bf16,
    size_t n_elems)
{
    const size_t i4 = size_t(blockIdx.x) * 256u + size_t(threadIdx.x);
    const size_t base = i4 << 2;
    if (base + 4u <= n_elems) {
        float4 v = reinterpret_cast<const float4*>(base_f32)[i4];
        const size_t w0 = i4 << 1;
        // System-scope relaxed loads (pure read-only global_load_dword glc, 0 RMW atomics)
        // bypass stale gfx906 L2 cache lines for host-written mapped /dev/shm & coherent offload buffers!
        if (add0_bf16 != nullptr) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(add0_bf16);
            const uint32_t px = __hip_atomic_load(&p32[w0 + 0u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint32_t py = __hip_atomic_load(&p32[w0 + 1u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            v.x += d_w93_bf16_to_f32(uint16_t(px & 0xFFFFu));
            v.y += d_w93_bf16_to_f32(uint16_t(px >> 16));
            v.z += d_w93_bf16_to_f32(uint16_t(py & 0xFFFFu));
            v.w += d_w93_bf16_to_f32(uint16_t(py >> 16));
        }
        if (add1_bf16 != nullptr) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(add1_bf16);
            const uint32_t px = __hip_atomic_load(&p32[w0 + 0u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint32_t py = __hip_atomic_load(&p32[w0 + 1u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            v.x += d_w93_bf16_to_f32(uint16_t(px & 0xFFFFu));
            v.y += d_w93_bf16_to_f32(uint16_t(px >> 16));
            v.z += d_w93_bf16_to_f32(uint16_t(py & 0xFFFFu));
            v.w += d_w93_bf16_to_f32(uint16_t(py >> 16));
        }
        if (add2_bf16 != nullptr) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(add2_bf16);
            const uint32_t px = __hip_atomic_load(&p32[w0 + 0u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            const uint32_t py = __hip_atomic_load(&p32[w0 + 1u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            v.x += d_w93_bf16_to_f32(uint16_t(px & 0xFFFFu));
            v.y += d_w93_bf16_to_f32(uint16_t(px >> 16));
            v.z += d_w93_bf16_to_f32(uint16_t(py & 0xFFFFu));
            v.w += d_w93_bf16_to_f32(uint16_t(py >> 16));
        }
        uint2 out;
        out.x = uint32_t(d_w93_f32_to_bf16_rne(v.x)) | (uint32_t(d_w93_f32_to_bf16_rne(v.y)) << 16);
        out.y = uint32_t(d_w93_f32_to_bf16_rne(v.z)) | (uint32_t(d_w93_f32_to_bf16_rne(v.w)) << 16);
        reinterpret_cast<uint2*>(out_bf16)[i4] = out;
    } else if (base < n_elems) {
        for (size_t k = base; k < n_elems; ++k) {
            float v = base_f32[k];
            if (add0_bf16 != nullptr) v += d_w93_bf16_to_f32(__hip_atomic_load(&add0_bf16[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
            if (add1_bf16 != nullptr) v += d_w93_bf16_to_f32(__hip_atomic_load(&add1_bf16[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
            if (add2_bf16 != nullptr) v += d_w93_bf16_to_f32(__hip_atomic_load(&add2_bf16[k], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM));
            out_bf16[k] = d_w93_f32_to_bf16_rne(v);
        }
    }
}

void launch_w10_f16_to_f32(
    const uint16_t* d_in_f16, float* d_out_f32, size_t n_elems, hipStream_t stream)
{
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3u) >> 2;
    hipLaunchKernelGGL(k_w10_f16_to_f32,
                       dim3(unsigned((n4 + 255u) / 256u)), dim3(256), 0, stream,
                       d_in_f16, d_out_f32, n_elems);
}

void launch_w10_add_3bf16_to_f32_and_bf16(
    const float* d_base_f32,
    const uint16_t* d_add0_bf16,
    const uint16_t* d_add1_bf16,
    const uint16_t* d_add2_bf16,
    uint16_t* d_out_bf16,
    size_t n_elems,
    hipStream_t stream)
{
    if (n_elems == 0) return;
    const size_t n4 = (n_elems + 3u) >> 2;
    hipLaunchKernelGGL(k_w10_add_3bf16_to_f32_and_bf16,
                       dim3(unsigned((n4 + 255u) / 256u)), dim3(256), 0, stream,
                       d_base_f32, d_add0_bf16, d_add1_bf16, d_add2_bf16, d_out_bf16, n_elems);
}

void launch_w94_swiglu10_wht128_f16_to_f16(
    const uint16_t* d_gu_f16, const uint64_t* d_signs_i,
    uint16_t* d_zrot_f16, int m_rows, int N_inter, hipStream_t stream)
{
    if (m_rows <= 0 || N_inter <= 0 || (N_inter & 127) != 0) return;
    hipLaunchKernelGGL(k_w94_swiglu10_wht128_f16_to_f16,
                       dim3(unsigned(N_inter >> 7), unsigned(m_rows)), dim3(128), 0, stream,
                       d_gu_f16, d_signs_i, d_zrot_f16, N_inter);
}

void launch_w94_scatter_add_weighted_f16(
    const uint16_t* d_y_f16, const Mi50RoutedPair* d_pairs,
    int p_start, int m_e, float* d_out_accum_f32, hipStream_t stream)
{
    if (m_e <= 0) return;
    hipLaunchKernelGGL(k_w94_scatter_add_weighted_f16,
                       dim3(5u, unsigned(m_e)), dim3(256), 0, stream,
                       d_y_f16, d_pairs, p_start, d_out_accum_f32);
}

void launch_w94_gather_padded_batch_f16(
    const uint16_t* d_x_rot_f16, const Mi50RoutedPair* d_pairs,
    const int32_t* d_pstarts, const int32_t* d_mes,
    int batch_b, int m_pad, uint16_t* d_gather_f16, hipStream_t stream)
{
    if (batch_b <= 0 || m_pad <= 0) return;
    hipLaunchKernelGGL(k_w94_gather_padded_batch_f16,
                       dim3(3u, unsigned(m_pad), unsigned(batch_b)), dim3(256), 0, stream,
                       d_x_rot_f16, d_pairs, d_pstarts, d_mes, m_pad, d_gather_f16);
}

namespace {

__device__ __forceinline__ float d_w11_fp4_e2m1_to_f32(uint8_t nib) noexcept {
    const uint32_t twice = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    const float v = float(twice) * 0.5f;
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ float d_w11_wave_max64(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v,  8, 64));
    v = fmaxf(v, __shfl_xor(v,  4, 64));
    v = fmaxf(v, __shfl_xor(v,  2, 64));
    v = fmaxf(v, __shfl_xor(v,  1, 64));
    return v;
}

__device__ __forceinline__ float d_w11_wave_sum64(float v) noexcept {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v,  8, 64);
    v += __shfl_xor(v,  4, 64);
    v += __shfl_xor(v,  2, 64);
    v += __shfl_xor(v,  1, 64);
    return v;
}

}  // namespace

// 16. Gather [nb, 256, 512] + coalesced transposed [nb, 512, 256] FP16 SWA KV tiles (OP_T PV, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_w11_gather_swa_kv_tiles_f16(
    const uint16_t* __restrict__ win_kv_ring,
    const uint16_t* __restrict__ cur_kv_bf16,
    uint16_t*       __restrict__ k_tiles_f16,
    uint16_t*       __restrict__ k_tiles_T_f16,
    int start_pos, int swa_floor, int M)
{
    __shared__ uint16_t s_tile[16][33];
    const int d0  = int(blockIdx.x) * 32;  // 0..15 -> 512 dims
    const int k0  = int(blockIdx.y) * 16;  // 0..15 -> 256 tokens
    const int b   = int(blockIdx.z);       // 0..nb-1
    const int tx  = int(threadIdx.x);      // 0..15
    const int ty  = int(threadIdx.y);      // 0..15

    const int m0        = b * 128;
    const int m1        = min(M - 1, m0 + 127);
    const int win_first = max(swa_floor, max(0, start_pos + m0 - 127));
    const int win_last  = start_pos + m1;
    const int n_kv      = max(0, win_last - win_first + 1);

    const int k = k0 + ty;
    uint16_t h0 = 0u, h1 = 0u;
    if (k < n_kv) {
        const int p = win_first + k;
        const uint16_t* src_row = (p < start_pos)
            ? (win_kv_ring + size_t(p & 127) * 512u)
            : (cur_kv_bf16 + size_t(p - start_pos) * 512u);
        const uint32_t b2 = reinterpret_cast<const uint32_t*>(src_row + d0)[tx];
        h0 = d_w93_f32_to_f16_clamped(d_w93_bf16_to_f32(uint16_t(b2 & 0xFFFFu)));
        h1 = d_w93_f32_to_f16_clamped(d_w93_bf16_to_f32(uint16_t(b2 >> 16)));
    }
    reinterpret_cast<uint32_t*>(
        k_tiles_f16 + (size_t(b) * 256u + size_t(k)) * 512u + size_t(d0))[tx] =
        uint32_t(h0) | (uint32_t(h1) << 16);
    s_tile[ty][2 * tx + 0] = h0;
    s_tile[ty][2 * tx + 1] = h1;
    __syncthreads();

    // Coalesced write of transposed [nb, 512, 256] along contiguous k0 + tx
    k_tiles_T_f16[(size_t(b) * 512u + size_t(d0 + ty)) * 256u + size_t(k0 + tx)]      = s_tile[tx][ty];
    k_tiles_T_f16[(size_t(b) * 512u + size_t(d0 + 16 + ty)) * 256u + size_t(k0 + tx)] = s_tile[tx][16 + ty];
}

// 17. Dequantize compressed FP4/E4M3 KV slots [0..T_comp-1] -> flat [T_comp, 512] + transposed [512, T_comp] FP16 (ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_w11_dequant_comp_kv_f16(
    const uint8_t* __restrict__ comp_fp4,
    const uint8_t* __restrict__ comp_e4m3,
    const uint8_t* __restrict__ ext_comp_fp4,
    const uint8_t* __restrict__ ext_comp_e4m3,
    int hot_comp_cap,
    int T_comp,
    uint16_t*      __restrict__ k_comp_f16,
    uint16_t*      __restrict__ k_comp_T_f16)
{
    const int kv_idx = int(blockIdx.x);
    const int tid    = int(threadIdx.x); // 0..255 -> byte tid (2 dims), scale group tid >> 3 (0..31)
    const bool is_ext = (kv_idx >= hot_comp_cap) && (ext_comp_fp4 != nullptr);
    const uint8_t* src_fp4  = is_ext ? ext_comp_fp4  : comp_fp4;
    const uint8_t* src_e4m3 = is_ext ? ext_comp_e4m3 : comp_e4m3;
    const size_t slot = is_ext ? size_t(kv_idx - hot_comp_cap) : size_t(kv_idx);

    const uint8_t sb = src_e4m3[slot * 32u + size_t(tid >> 3)];
    const float sc   = d_w93_f16_to_f32(d_w93_fp8_e4m3_to_f16_bits(sb));
    const uint8_t pb = src_fp4[slot * 256u + size_t(tid)];
    const uint16_t h0 = __half_as_ushort(__float2half_rn(d_w11_fp4_e2m1_to_f32(uint8_t(pb & 0xFu)) * sc));
    const uint16_t h1 = __half_as_ushort(__float2half_rn(d_w11_fp4_e2m1_to_f32(uint8_t(pb >> 4)) * sc));
    reinterpret_cast<uint32_t*>(k_comp_f16 + size_t(kv_idx) * 512u)[tid] = uint32_t(h0) | (uint32_t(h1) << 16);
    k_comp_T_f16[size_t(2 * tid + 0) * size_t(T_comp) + size_t(kv_idx)] = h0;
    k_comp_T_f16[size_t(2 * tid + 1) * size_t(T_comp) + size_t(kv_idx)] = h1;
}

// 18. Exact Causal SWA + attn_sink Softmax FP32 -> FP16 (4 waves/CTA, 0 LDS, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_w11_swa_softmax_f32_to_f16(
    const float* __restrict__ s_swa_f32,
    const float* __restrict__ attn_sink,
    uint16_t*    __restrict__ p_swa_f16,
    int start_pos, int swa_floor, int total_rows, int h_cnt)
{
    const int tid  = int(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int row  = int(blockIdx.x) * 4 + wid;
    if (row >= total_rows) return;

    const int m = row / h_cnt;
    const int h = row - m * h_cnt;
    const int m0 = (m & ~127);
    const int win_first   = max(swa_floor, max(0, start_pos + m0 - 127));
    const int q_pos       = start_pos + m;
    const int q_win_first = max(swa_floor, max(0, q_pos - 127));

    const float* s_row = s_swa_f32 + size_t(row) * 256u;
    float v[4];
    bool ok[4];
    float local_max = -1e30f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + j * 64;
        const int p = win_first + k;
        ok[j] = (p >= q_win_first && p <= q_pos);
        v[j]  = ok[j] ? s_row[k] : -1e30f;
        local_max = fmaxf(local_max, v[j]);
    }
    const float m_max = d_w11_wave_max64(local_max);
    const float sink  = attn_sink[h];
    const float m_tot = fmaxf(m_max, sink);

    float e[4];
    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        e[j] = ok[j] ? __expf(v[j] - m_tot) : 0.0f;
        local_sum += e[j];
    }
    const float denom = d_w11_wave_sum64(local_sum) + __expf(sink - m_tot);
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    uint16_t* p_row = p_swa_f16 + size_t(row) * 256u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + j * 64;
        p_row[k] = __half_as_ushort(__float2half_rn(e[j] * inv_d));
    }
}

// 19. Exact Causal SWA + Top-K Sparse CSA2 + attn_sink Softmax FP32 -> FP16 (4 waves/CTA, 0 LDS, ScratchSize == 0)
__global__ __launch_bounds__(256, 4)
void k_w11_swa_csa2_softmax_f32_to_f16(
    const float*   __restrict__ s_swa_f32,
    const float*   __restrict__ s_comp_f32,
    const int32_t* __restrict__ comp_idxs,
    const float*   __restrict__ attn_sink,
    uint16_t*      __restrict__ p_swa_f16,
    uint16_t*      __restrict__ p_comp_f16,
    int start_pos, int swa_floor, int q0, int total_rows, int h_cnt, int n_comp, int T_comp)
{
    const int tid  = int(threadIdx.x);
    const int wid  = tid >> 6;
    const int lane = tid & 63;
    const int row  = int(blockIdx.x) * 4 + wid;
    if (row >= total_rows) return;

    const int lm = row / h_cnt;
    const int h  = row - lm * h_cnt;
    const int m  = q0 + lm;
    const int m0 = (m & ~127);
    const int win_first   = max(swa_floor, max(0, start_pos + m0 - 127));
    const int q_pos       = start_pos + m;
    const int q_win_first = max(swa_floor, max(0, q_pos - 127));

    const float* s_swa_row  = s_swa_f32  + size_t(row) * 256u;
    const float* s_comp_row = s_comp_f32 + size_t(row) * size_t(T_comp);
    const int32_t* c_idx_row = comp_idxs + size_t(m) * size_t(n_comp);

    float sv[4];
    bool sok[4];
    float local_max = -1e30f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + j * 64;
        const int p = win_first + k;
        sok[j] = (p >= q_win_first && p <= q_pos);
        sv[j]  = sok[j] ? s_swa_row[k] : -1e30f;
        local_max = fmaxf(local_max, sv[j]);
    }
    for (int k = lane; k < n_comp; k += 64) {
        const int32_t cid = c_idx_row[k];
        if (cid >= 0 && cid < T_comp) {
            local_max = fmaxf(local_max, s_comp_row[cid]);
        }
    }
    const float m_max = d_w11_wave_max64(local_max);
    const float sink  = attn_sink[h];
    const float m_tot = fmaxf(m_max, sink);

    float se[4];
    float local_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        se[j] = sok[j] ? __expf(sv[j] - m_tot) : 0.0f;
        local_sum += se[j];
    }
    for (int k = lane; k < n_comp; k += 64) {
        const int32_t cid = c_idx_row[k];
        if (cid >= 0 && cid < T_comp) {
            local_sum += __expf(s_comp_row[cid] - m_tot);
        }
    }
    const float denom = d_w11_wave_sum64(local_sum) + __expf(sink - m_tot);
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    uint16_t* p_swa_row  = p_swa_f16  + size_t(row) * 256u;
    uint16_t* p_comp_row = p_comp_f16 + size_t(row) * size_t(T_comp);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = lane + j * 64;
        p_swa_row[k] = __half_as_ushort(__float2half_rn(se[j] * inv_d));
    }
    for (int k = lane; k < n_comp; k += 64) {
        const int32_t cid = c_idx_row[k];
        if (cid >= 0 && cid < T_comp) {
            const float pe = __expf(s_comp_row[cid] - m_tot) * inv_d;
            p_comp_row[cid] = __half_as_ushort(__float2half_rn(pe));
        }
    }
}

void launch_w11_gather_swa_kv_tiles_f16(
    const uint16_t* d_win_kv_ring, const uint16_t* d_cur_kv_bf16,
    uint16_t* d_k_tiles_f16, uint16_t* d_k_tiles_T_f16,
    int start_pos, int swa_floor, int M, hipStream_t stream)
{
    if (M <= 0) return;
    const unsigned nb = unsigned((M + 127) / 128);
    hipLaunchKernelGGL(k_w11_gather_swa_kv_tiles_f16,
                       dim3(16u, 16u, nb), dim3(16u, 16u), 0, stream,
                       d_win_kv_ring, d_cur_kv_bf16, d_k_tiles_f16, d_k_tiles_T_f16, start_pos, swa_floor, M);
}

void launch_w11_dequant_comp_kv_f16(
    const uint8_t* d_comp_fp4, const uint8_t* d_comp_e4m3,
    const uint8_t* d_ext_comp_fp4, const uint8_t* d_ext_comp_e4m3,
    int hot_comp_cap, int T_comp, uint16_t* d_k_comp_f16, uint16_t* d_k_comp_T_f16, hipStream_t stream)
{
    if (T_comp <= 0) return;
    hipLaunchKernelGGL(k_w11_dequant_comp_kv_f16,
                       dim3(unsigned(T_comp)), dim3(256), 0, stream,
                       d_comp_fp4, d_comp_e4m3, d_ext_comp_fp4, d_ext_comp_e4m3, hot_comp_cap, T_comp,
                       d_k_comp_f16, d_k_comp_T_f16);
}

void launch_w11_swa_softmax_f32_to_f16(
    const float* d_s_swa_f32, const float* d_attn_sink, uint16_t* d_p_swa_f16,
    int start_pos, int swa_floor, int M, int h_cnt, hipStream_t stream)
{
    const int total_rows = M * h_cnt;
    if (total_rows <= 0) return;
    hipLaunchKernelGGL(k_w11_swa_softmax_f32_to_f16,
                       dim3(unsigned((total_rows + 3) / 4)), dim3(256), 0, stream,
                       d_s_swa_f32, d_attn_sink, d_p_swa_f16, start_pos, swa_floor, total_rows, h_cnt);
}

void launch_w11_swa_csa2_softmax_f32_to_f16(
    const float* d_s_swa_f32, const float* d_s_comp_f32, const int32_t* d_comp_idxs,
    const float* d_attn_sink, uint16_t* d_p_swa_f16, uint16_t* d_p_comp_f16,
    int start_pos, int swa_floor, int q0, int cur_q, int h_cnt, int n_comp, int T_comp, hipStream_t stream)
{
    const int total_rows = cur_q * h_cnt;
    if (total_rows <= 0) return;
    hipLaunchKernelGGL(k_w11_swa_csa2_softmax_f32_to_f16,
                       dim3(unsigned((total_rows + 3) / 4)), dim3(256), 0, stream,
                       d_s_swa_f32, d_s_comp_f32, d_comp_idxs, d_attn_sink,
                       d_p_swa_f16, d_p_comp_f16, start_pos, swa_floor, q0, total_rows, h_cnt, n_comp, T_comp);
}

}  // namespace dsv41
