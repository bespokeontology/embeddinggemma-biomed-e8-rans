// SPDX-License-Identifier: Apache-2.0
// Persistent Lock-Free 26-Core Pinned EPYC 7542 AVX2+FMA+F16C DDR4 AnonHugePages Tier-3 Engine
// for DeepSeek-V4.1-Flash-1214 (100% Uniform WHT128-HLUT4, 4.125 bpw, H=5120, I=2304, SwiGLU10).
// Holds the coldest 4,720 / 15,744 tail experts (118/layer x 40 layers = 80.21 GiB) inside
// 2 MiB AnonHugePages and runs asynchronously behind 5x MI50 + 3x Blackhole P150A.

#include "dsv41_ddr4_avx2.hpp"
#include "../src/dsv41_e8_rans4_file.hpp"
#include "../src/dsv41_hlut4_file.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace dsv41 {

namespace {

inline int64_t now_ns() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void pin_thread_to_core(int core_id) noexcept {
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(core_id % 64, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)core_id;
#endif
}

inline float fast_f16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

double read_anon_hugepages_gib() {
    std::ifstream ifs("/proc/meminfo");
    std::string k, unit;
    uint64_t kb = 0;
    while (ifs >> k >> kb >> unit) {
        if (k == "AnonHugePages:") return double(kb) / 1048576.0;
    }
    return 0.0;
}

std::vector<int> build_default_core_map(int n_threads) {
    // Physical EPYC 7542 cores {3..23, 27..31} (26 full physical cores; leaves cores 0..2 strictly
    // exclusive to tt-metal's 3x Blackhole P150A FastDispatch CQ worker threads + OS/fe, core 24
    // to dev3, core 25 to p150_dsv41_worker main loop, and core 26 to dev4 -> 0% CFS collision!).
    static constexpr int kPreferredCores[32] = {
         3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 27, 28, 29, 30, 31, 35, 36, 37, 38, 39, 40
    };
    const int n = std::max(1, std::min(32, n_threads));
    std::vector<int> cores;
    cores.reserve(size_t(n));
    for (int i = 0; i < n; ++i) cores.push_back(kPreferredCores[i]);
    return cores;
}

inline bool pread_exact(int fd, uint8_t* dst, size_t nbytes, off_t file_off) noexcept {
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, dst + done, nbytes - done, file_off + off_t(done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        done += size_t(r);
    }
    return true;
}

inline void prefetch_hlut4_tile(const Hlut4Tile32x32* tile) noexcept {
#if defined(__AVX2__)
    const char* p = reinterpret_cast<const char*>(tile);
    _mm_prefetch(p +   0, _MM_HINT_T0);
    _mm_prefetch(p +  64, _MM_HINT_T0);
    _mm_prefetch(p + 128, _MM_HINT_T0);
    _mm_prefetch(p + 192, _MM_HINT_T0);
    _mm_prefetch(p + 256, _MM_HINT_T0);
    _mm_prefetch(p + 320, _MM_HINT_T0);
    _mm_prefetch(p + 384, _MM_HINT_T0);
    _mm_prefetch(p + 448, _MM_HINT_T0);
    _mm_prefetch(p + 512, _MM_HINT_T0);
#else
    (void)tile;
#endif
}

// Exact AVX2 8x8 FP32 in-register transpose storing 8 transposed rows into dst_base[k * dst_stride + 0..7].
#if defined(__AVX2__)
inline void transpose8x8_store_ps(
    __m256 r0, __m256 r1, __m256 r2, __m256 r3,
    __m256 r4, __m256 r5, __m256 r6, __m256 r7,
    float* dst_base, int dst_stride) noexcept
{
    const __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    const __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    const __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    const __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    const __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    const __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    const __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    const __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_store_ps(dst_base + 0 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_store_ps(dst_base + 1 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_store_ps(dst_base + 2 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_store_ps(dst_base + 3 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_store_ps(dst_base + 4 * dst_stride, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_store_ps(dst_base + 5 * dst_stride, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_store_ps(dst_base + 6 * dst_stride, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_store_ps(dst_base + 7 * dst_stride, _mm256_permute2f128_ps(s3, s7, 0x31));
}

// Decode one 528 B Hlut4Tile32x32 ONCE into L1D-resident transposed W_T[32][32] (4 KiB):
// w_t[k][r] = scales_f16[r >> 2] * lut_signed(q_nib4[r, k]) for k in [0..31], r in [0..31].
inline void dequant_hlut4_tile_transposed(
    const Hlut4Tile32x32& tile,
    __m256 v_lut,
    __m256i v_sh,
    __m256i v_m7,
    __m256i v_m8,
    float w_t[32][32]) noexcept
{
    auto dec_s = [&](uint32_t word, __m256 vsig) noexcept -> __m256 {
        const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
        const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
        const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
        return _mm256_mul_ps(_mm256_xor_ps(mag, _mm256_castsi256_ps(sgn)), vsig);
    };

    __m256 vsigs[8];
    for (int g = 0; g < 8; ++g) {
        vsigs[g] = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
    }

    for (int rb = 0; rb < 32; rb += 8) {
        const __m256 s_lo = vsigs[rb >> 2];
        const __m256 s_hi = vsigs[(rb >> 2) + 1];
        const uint32_t* q0 = tile.q_nib4 + (rb + 0) * 4;
        const uint32_t* q1 = tile.q_nib4 + (rb + 1) * 4;
        const uint32_t* q2 = tile.q_nib4 + (rb + 2) * 4;
        const uint32_t* q3 = tile.q_nib4 + (rb + 3) * 4;
        const uint32_t* q4 = tile.q_nib4 + (rb + 4) * 4;
        const uint32_t* q5 = tile.q_nib4 + (rb + 5) * 4;
        const uint32_t* q6 = tile.q_nib4 + (rb + 6) * 4;
        const uint32_t* q7 = tile.q_nib4 + (rb + 7) * 4;
        for (int cw = 0; cw < 4; ++cw) {
            transpose8x8_store_ps(
                dec_s(q0[cw], s_lo), dec_s(q1[cw], s_lo), dec_s(q2[cw], s_lo), dec_s(q3[cw], s_lo),
                dec_s(q4[cw], s_hi), dec_s(q5[cw], s_hi), dec_s(q6[cw], s_hi), dec_s(q7[cw], s_hi),
                &w_t[cw * 8][rb], 32);
        }
    }
}
#endif

// Zero-transpose, zero-inner-hsum256 AVX2+FMA+F16C microkernel for B in {2, 3, 4} (decode M=6 cold hits!):
// Decodes every 528 B Hlut4Tile32x32 ONCE into registers and accumulates directly into __m256 acc_v[NB][32]
// with pre-scaled x per 4-row scale group — eliminating 256 shuffles/tile + 4 KiB stack w_t + 160x hsum256!
template <int NB>
inline void avx2_hlut4_gemm_1ntile_small_b(
    const float* const* x_ptrs,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float (*y_out)[32]) noexcept
{
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    alignas(32) __m256 acc_v[NB][32];
    const __m256 vz = _mm256_setzero_ps();
    for (int b = 0; b < NB; ++b) {
        for (int r = 0; r < 32; ++r) acc_v[b][r] = vz;
    }

    auto dec_w = [&](uint32_t word) noexcept -> __m256 {
        const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
        const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
        const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
        return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
    };

    for (int kt_i = 0; kt_i < kt; ++kt_i) {
        if (kt_i + 2 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 2]);
        const Hlut4Tile32x32& tile = row_tiles[kt_i];
        const size_t xoff = size_t(kt_i) * 32u;

        __m256 vx[NB][4];
        for (int b = 0; b < NB; ++b) {
            const float* xb = x_ptrs[b] + xoff;
            vx[b][0] = _mm256_loadu_ps(xb +  0);
            vx[b][1] = _mm256_loadu_ps(xb +  8);
            vx[b][2] = _mm256_loadu_ps(xb + 16);
            vx[b][3] = _mm256_loadu_ps(xb + 24);
        }

        for (int g = 0; g < 8; ++g) {
            const __m256 vsig = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
            __m256 sx[NB][4];
            for (int b = 0; b < NB; ++b) {
                sx[b][0] = _mm256_mul_ps(vx[b][0], vsig);
                sx[b][1] = _mm256_mul_ps(vx[b][1], vsig);
                sx[b][2] = _mm256_mul_ps(vx[b][2], vsig);
                sx[b][3] = _mm256_mul_ps(vx[b][3], vsig);
            }
            const int r_base = g * 4;
            for (int dr = 0; dr < 4; ++dr) {
                const int r = r_base + dr;
                const uint32_t* q = tile.q_nib4 + r * 4;
                const __m256 w0 = dec_w(q[0]);
                const __m256 w1 = dec_w(q[1]);
                const __m256 w2 = dec_w(q[2]);
                const __m256 w3 = dec_w(q[3]);
                for (int b = 0; b < NB; ++b) {
                    __m256 a = acc_v[b][r];
                    a = _mm256_fmadd_ps(w0, sx[b][0], a);
                    a = _mm256_fmadd_ps(w1, sx[b][1], a);
                    a = _mm256_fmadd_ps(w2, sx[b][2], a);
                    a = _mm256_fmadd_ps(w3, sx[b][3], a);
                    acc_v[b][r] = a;
                }
            }
        }
    }

    auto hsum256 = [](__m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };
    for (int b = 0; b < NB; ++b) {
        for (int r = 0; r < 32; ++r) y_out[b][r] = hsum256(acc_v[b][r]);
    }
#else
    for (int b = 0; b < NB; ++b) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[b], row_tiles, levels8, 0, 1, kt, y_out[b]);
    }
#endif
}

// Zero-hsum256, single-weight-pass AVX2+FMA+F16C CSR microkernel for 1 N-tile (32 outputs)
// across BM in [1..64] tokens. Uses zero-transpose register path for B <= 4 (decode), and
// 4 KiB L1D W_T[32][32] 3-token x 32-output outer-product FMAs for B >= 5 (prefill)!
inline void avx2_hlut4_gemm_1ntile_csr(
    const float* const* x_ptrs,
    int B,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float (*y_out)[32]) noexcept
{
    if (B <= 0) return;
    if (B == 1) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[0], row_tiles, levels8, 0, 1, kt, y_out[0]);
        return;
    }
    if (B == 2) { avx2_hlut4_gemm_1ntile_small_b<2>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
    if (B == 3) { avx2_hlut4_gemm_1ntile_small_b<3>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
    if (B == 4) { avx2_hlut4_gemm_1ntile_small_b<4>(x_ptrs, row_tiles, levels8, kt, y_out); return; }
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    std::memset(y_out, 0, size_t(B) * 32u * sizeof(float));
    alignas(32) float w_t[32][32];

    for (int kt_i = 0; kt_i < kt; ++kt_i) {
        if (kt_i + 1 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 1]);
        dequant_hlut4_tile_transposed(row_tiles[kt_i], v_lut, v_sh, v_m7, v_m8, w_t);
        const size_t xoff = size_t(kt_i) * 32u;

        int b = 0;
        for (; b + 2 < B; b += 3) {
            const float* x0 = x_ptrs[b + 0] + xoff;
            const float* x1 = x_ptrs[b + 1] + xoff;
            const float* x2 = x_ptrs[b + 2] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b + 0][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b + 0][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b + 0][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b + 0][24]);
            __m256 a10 = _mm256_load_ps(&y_out[b + 1][ 0]);
            __m256 a11 = _mm256_load_ps(&y_out[b + 1][ 8]);
            __m256 a12 = _mm256_load_ps(&y_out[b + 1][16]);
            __m256 a13 = _mm256_load_ps(&y_out[b + 1][24]);
            __m256 a20 = _mm256_load_ps(&y_out[b + 2][ 0]);
            __m256 a21 = _mm256_load_ps(&y_out[b + 2][ 8]);
            __m256 a22 = _mm256_load_ps(&y_out[b + 2][16]);
            __m256 a23 = _mm256_load_ps(&y_out[b + 2][24]);

            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 w0 = _mm256_load_ps(wk +  0);
                const __m256 w1 = _mm256_load_ps(wk +  8);
                const __m256 w2 = _mm256_load_ps(wk + 16);
                const __m256 w3 = _mm256_load_ps(wk + 24);

                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, w0, a00);
                a01 = _mm256_fmadd_ps(vx0, w1, a01);
                a02 = _mm256_fmadd_ps(vx0, w2, a02);
                a03 = _mm256_fmadd_ps(vx0, w3, a03);

                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                a10 = _mm256_fmadd_ps(vx1, w0, a10);
                a11 = _mm256_fmadd_ps(vx1, w1, a11);
                a12 = _mm256_fmadd_ps(vx1, w2, a12);
                a13 = _mm256_fmadd_ps(vx1, w3, a13);

                const __m256 vx2 = _mm256_broadcast_ss(x2 + k);
                a20 = _mm256_fmadd_ps(vx2, w0, a20);
                a21 = _mm256_fmadd_ps(vx2, w1, a21);
                a22 = _mm256_fmadd_ps(vx2, w2, a22);
                a23 = _mm256_fmadd_ps(vx2, w3, a23);
            }

            _mm256_store_ps(&y_out[b + 0][ 0], a00);
            _mm256_store_ps(&y_out[b + 0][ 8], a01);
            _mm256_store_ps(&y_out[b + 0][16], a02);
            _mm256_store_ps(&y_out[b + 0][24], a03);
            _mm256_store_ps(&y_out[b + 1][ 0], a10);
            _mm256_store_ps(&y_out[b + 1][ 8], a11);
            _mm256_store_ps(&y_out[b + 1][16], a12);
            _mm256_store_ps(&y_out[b + 1][24], a13);
            _mm256_store_ps(&y_out[b + 2][ 0], a20);
            _mm256_store_ps(&y_out[b + 2][ 8], a21);
            _mm256_store_ps(&y_out[b + 2][16], a22);
            _mm256_store_ps(&y_out[b + 2][24], a23);
        }
        if (b + 1 < B) {
            const float* x0 = x_ptrs[b + 0] + xoff;
            const float* x1 = x_ptrs[b + 1] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b + 0][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b + 0][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b + 0][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b + 0][24]);
            __m256 a10 = _mm256_load_ps(&y_out[b + 1][ 0]);
            __m256 a11 = _mm256_load_ps(&y_out[b + 1][ 8]);
            __m256 a12 = _mm256_load_ps(&y_out[b + 1][16]);
            __m256 a13 = _mm256_load_ps(&y_out[b + 1][24]);
            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 w0 = _mm256_load_ps(wk +  0);
                const __m256 w1 = _mm256_load_ps(wk +  8);
                const __m256 w2 = _mm256_load_ps(wk + 16);
                const __m256 w3 = _mm256_load_ps(wk + 24);
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, w0, a00);
                a01 = _mm256_fmadd_ps(vx0, w1, a01);
                a02 = _mm256_fmadd_ps(vx0, w2, a02);
                a03 = _mm256_fmadd_ps(vx0, w3, a03);
                const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                a10 = _mm256_fmadd_ps(vx1, w0, a10);
                a11 = _mm256_fmadd_ps(vx1, w1, a11);
                a12 = _mm256_fmadd_ps(vx1, w2, a12);
                a13 = _mm256_fmadd_ps(vx1, w3, a13);
            }
            _mm256_store_ps(&y_out[b + 0][ 0], a00);
            _mm256_store_ps(&y_out[b + 0][ 8], a01);
            _mm256_store_ps(&y_out[b + 0][16], a02);
            _mm256_store_ps(&y_out[b + 0][24], a03);
            _mm256_store_ps(&y_out[b + 1][ 0], a10);
            _mm256_store_ps(&y_out[b + 1][ 8], a11);
            _mm256_store_ps(&y_out[b + 1][16], a12);
            _mm256_store_ps(&y_out[b + 1][24], a13);
            b += 2;
        }
        if (b < B) {
            const float* x0 = x_ptrs[b] + xoff;
            __m256 a00 = _mm256_load_ps(&y_out[b][ 0]);
            __m256 a01 = _mm256_load_ps(&y_out[b][ 8]);
            __m256 a02 = _mm256_load_ps(&y_out[b][16]);
            __m256 a03 = _mm256_load_ps(&y_out[b][24]);
            for (int k = 0; k < 32; ++k) {
                const float* wk = w_t[k];
                const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                a00 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  0), a00);
                a01 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  8), a01);
                a02 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 16), a02);
                a03 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 24), a03);
            }
            _mm256_store_ps(&y_out[b][ 0], a00);
            _mm256_store_ps(&y_out[b][ 8], a01);
            _mm256_store_ps(&y_out[b][16], a02);
            _mm256_store_ps(&y_out[b][24], a03);
        }
    }
#else
    for (int b = 0; b < B; ++b) {
        Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(x_ptrs[b], row_tiles, levels8, 0, 1, kt, y_out[b]);
    }
#endif
}

inline void avx2_hlut4_gemm_1ntile_batch4(
    const float* const x_ptrs[4],
    int B,
    const Hlut4Tile32x32* row_tiles,
    const float levels8[8],
    int kt,
    float y_out[4][32]) noexcept
{
    avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, row_tiles, levels8, kt, y_out);
}

bool load_one_layer_slab(
    const std::string& st_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    bool use_hugepages,
    void*& out_raw,
    size_t& out_raw_len,
    uint8_t*& out_arena,
    size_t& out_arena_bytes,
    std::vector<uint64_t>& out_signs_i)
{
    out_raw = nullptr;
    out_raw_len = 0;
    out_arena = nullptr;
    out_arena_bytes = 0;
    out_signs_i = make_wht_signs(Dsv41Ddr4ColdEngine::kInter, layer_wht_seed_i(layer_idx));

    const int cnt = int(cold_eids.size());
    if (cnt == 0) return true;

    // Parse safetensors header via SafetensorsMmap, grab exact data byte offsets, then close mmap
    // and read selected experts directly via pread + POSIX_FADV_DONTNEED into 2 MiB AnonHugePages!
    uint64_t data_base = 0;
    uint64_t off_w1 = 0, off_w3 = 0, off_w2 = 0;
    uint64_t exp_total = 0;
    {
        SafetensorsMmap st(st_path);
        const auto hl = inspect_hlut4_layer(st, layer_idx, false);
        exp_total = hl.num_experts;
        if (hl.signs_i_ptr != nullptr) {
            out_signs_i.assign(hl.signs_i_ptr, hl.signs_i_ptr + 36u);
        }
        data_base = hl.data_base;
        off_w1 = data_base + hl.off_w1;
        off_w3 = data_base + hl.off_w3;
        off_w2 = data_base + hl.off_w2;
    }

    for (uint16_t eid : cold_eids) {
        if (uint64_t(eid) >= exp_total) {
            std::fprintf(stderr, "[DDR4-AVX2] Layer %02d eid=%u >= total=%llu\n",
                         layer_idx, unsigned(eid), static_cast<unsigned long long>(exp_total));
            return false;
        }
    }

    constexpr size_t kHuge2M = 2ULL << 20;
    const size_t raw_bytes = size_t(cnt) * kDsv41Hlut4ExpertFullBytes;
    const size_t aligned_2m = (raw_bytes + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
    const size_t alloc_len = aligned_2m + kHuge2M;

    void* m = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        std::fprintf(stderr, "[DDR4-AVX2] mmap failed at layer %02d (%zu bytes)\n", layer_idx, alloc_len);
        return false;
    }
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(m);
    const uintptr_t ali_addr = (raw_addr + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
    uint8_t* dst = reinterpret_cast<uint8_t*>(ali_addr);
#ifdef MADV_HUGEPAGE
    if (use_hugepages) (void)::madvise(dst, aligned_2m, MADV_HUGEPAGE);
#else
    (void)use_hugepages;
#endif

    int fd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        ::munmap(m, alloc_len);
        return false;
    }

    constexpr size_t kProjBytes = kDsv41Hlut4TilesPerProjFull * sizeof(Hlut4Tile32x32);
    bool ok = true;
    for (int s = 0; s < cnt; ++s) {
        const uint64_t eid = uint64_t(cold_eids[size_t(s)]);
        uint8_t* slot_dst = dst + size_t(s) * kDsv41Hlut4ExpertFullBytes;
        const off_t o1 = off_t(off_w1 + eid * kProjBytes);
        const off_t o3 = off_t(off_w3 + eid * kProjBytes);
        const off_t o2 = off_t(off_w2 + eid * kProjBytes);
        if (!pread_exact(fd, slot_dst + 0ULL * kProjBytes, kProjBytes, o1) ||
            !pread_exact(fd, slot_dst + 1ULL * kProjBytes, kProjBytes, o3) ||
            !pread_exact(fd, slot_dst + 2ULL * kProjBytes, kProjBytes, o2)) {
            ok = false;
            break;
        }
    }
    // Evict 4 KiB page cache immediately so zero DDR4 is wasted duplicating AnonHugePages.
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);

    if (!ok) {
        ::munmap(m, alloc_len);
        return false;
    }
    (void)::mprotect(dst, aligned_2m, PROT_READ);
    out_raw = m;
    out_raw_len = alloc_len;
    out_arena = dst;
    out_arena_bytes = raw_bytes;
    return true;
}

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

#if defined(__AVX2__)
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline __m256 load8_bf16_avx2(const uint16_t* p) noexcept {
    const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16));
}
#endif

// Decode 1 lane-local 8D E8 lattice block from rANS64 into signed q in [-16..+15] + 1-bit coset
inline void decode_e8_block8_raw_q(
    uint32_t& x_state,
    const uint16_t*& word_ptr,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum,
    int8_t* out_q8,
    uint8_t& out_coset) noexcept
{
    uint8_t syms[8];
    uint32_t gf2 = 0u;
    for (int k = 0; k < 8; ++k) {
        const uint32_t slot = x_state & 4095u;
        const uint8_t sym = slot_to_sym[slot];
        syms[k] = sym;
        if (k < 7) gf2 ^= (uint32_t(sym) & 1u);
        const uint32_t fc = freq_cum[sym];
        const uint32_t f  = fc & 0xFFFFu;
        const uint32_t c  = fc >> 16u;
        x_state = f * (x_state >> 12u) + slot - c;
        if (x_state < 65536u) {
            x_state = (x_state << 16u) | uint32_t(*word_ptr++);
        }
    }
    out_coset = uint8_t(syms[7] & 1u);
    const uint32_t u7 = (uint32_t(syms[7]) & ~1u) | gf2;
    for (int k = 0; k < 7; ++k) out_q8[k] = int8_t(int(syms[k]) - 16);
    out_q8[7] = int8_t(int(u7) - 16);
}

inline size_t align64(size_t n) noexcept { return (n + 63ULL) & ~63ULL; }

struct E8ProjSrc {
    const uint16_t* u_src     = nullptr;
    const uint16_t* c_src     = nullptr;
    const uint16_t* rms_src   = nullptr;
    const float*    rmax_src  = nullptr;
    const uint8_t*  sc_src    = nullptr;
    const uint8_t*  slot_src  = nullptr;
    const uint32_t* fc_src    = nullptr;
    const uint32_t* init_src  = nullptr;
    const uint8_t*  llens_src = nullptr;
    const uint64_t* choff_src = nullptr;
    const uint16_t* words_src = nullptr;
    int rows_full = 0;
    int cols_full = 0;
    int chunk_rows = 2;
    int col_tiles = 1;
    int chunks_per_exp = 0;
};

static E8ProjSrc bind_e8_proj_src(const SafetensorsMmap& st, const std::string& proj_name, bool right_basis) {
    E8ProjSrc p{};
    const std::string tp = "e8_rans." + proj_name + ".";
    p.rows_full  = right_basis ? Dsv41Ddr4ColdEngine::kInter  : Dsv41Ddr4ColdEngine::kHidden;
    p.cols_full  = right_basis ? Dsv41Ddr4ColdEngine::kHidden : Dsv41Ddr4ColdEngine::kInter;
    p.chunk_rows = right_basis ? 2 : 16;
    p.col_tiles  = right_basis ? 1 : 3;
    p.chunks_per_exp = p.col_tiles * (p.rows_full / p.chunk_rows);
    p.u_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));
    p.c_src     = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff"));
    p.rms_src   = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms"));
    p.rmax_src  = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales"));
    p.sc_src    = st.tensor_bytes(tp + "scales_u8");
    p.slot_src  = st.tensor_bytes(tp + "slot_to_sym");
    p.fc_src    = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    p.init_src  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    p.llens_src = st.tensor_bytes(tp + "lane_lens");
    p.choff_src = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    p.words_src = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));
    return p;
}

static inline void pack_row_d8_words(
    const int8_t* q_row,
    const uint8_t* c8_row,
    int K,
    int local_row,
    uint32_t* dst_d8_words,
    uint32_t* dst_out_off,
    std::vector<uint16_t>& out_items)
{
    dst_out_off[local_row] = uint32_t(out_items.size());
    const int n_words = K >> 3;
    uint32_t* w_row = dst_d8_words + size_t(local_row) * size_t(n_words);
    for (int b = 0; b < n_words; ++b) {
        const int8_t* q = q_row + b * 8;
        const uint32_t coset = uint32_t(c8_row[b]) & 1u;
        uint32_t packed = 0u;
        for (int k = 0; k < 7; ++k) {
            const int qv = int(q[k]);
            int qb = qv;
            if (qb < -8)      qb = -8 + (qv & 1);
            else if (qb > 7)  qb =  6 + (qv & 1);
            const int delta = qv - qb;
            if (delta != 0) {
                const uint32_t code = (delta < 0) ? uint32_t((delta + 8) >> 1) : uint32_t((delta + 6) >> 1);
                out_items.push_back(uint16_t((code << 13u) | uint32_t(b * 8 + k)));
            }
            packed |= (uint32_t(qb + 8) << uint32_t(k * 4));
        }
        const int q7 = int(q[7]);
        const int p7 = q7 & 1;
        const int h7 = (q7 - p7) / 2;
        const int h7_c = std::max(-4, std::min(3, h7));
        const int qb7 = h7_c * 2 + p7;
        const int delta7 = q7 - qb7;
        if (delta7 != 0) {
            const uint32_t code = (delta7 < 0) ? uint32_t((delta7 + 8) >> 1) : uint32_t((delta7 + 6) >> 1);
            out_items.push_back(uint16_t((code << 13u) | uint32_t(b * 8 + 7)));
        }
        packed |= (uint32_t(h7_c + 4) << 28u);
        packed |= (coset << 31u);
        w_row[b] = packed;
    }
}

static void unpack_one_expert_proj_d8(
    const E8ProjSrc& src,
    size_t re,
    bool right_basis,
    uint8_t* dst_proj,
    uint16_t* dst_c_coeff,
    std::vector<uint16_t>& out_items)
{
    const size_t c_stride   = size_t(Dsv41Ddr4ColdEngine::kInter) * 24ULL;
    const size_t rms_stride = size_t(src.cols_full);
    const size_t rmax_stride= size_t(src.rows_full);
    const size_t sc_stride  = size_t(src.rows_full) * size_t(src.cols_full / 32);

    std::memcpy(dst_c_coeff, src.c_src + re * c_stride, c_stride * sizeof(uint16_t));
    auto* dst_d8   = reinterpret_cast<uint32_t*>(dst_proj + Dsv41Ddr4ColdEngine::kE8ProjOffD8);
    auto* dst_sc   = dst_proj + Dsv41Ddr4ColdEngine::kE8ProjOffScales;
    auto* dst_rmax = reinterpret_cast<float*>(dst_proj + Dsv41Ddr4ColdEngine::kE8ProjOffRowMax);
    auto* dst_rms  = reinterpret_cast<uint16_t*>(dst_proj + (right_basis ? Dsv41Ddr4ColdEngine::kE8GuOffColRms
                                                                         : Dsv41Ddr4ColdEngine::kE8DnOffColRms));
    auto* dst_ooff = reinterpret_cast<uint32_t*>(dst_proj + (right_basis ? Dsv41Ddr4ColdEngine::kE8GuOffOutOff
                                                                         : Dsv41Ddr4ColdEngine::kE8DnOffOutOff));
    std::memcpy(dst_sc,   src.sc_src   + re * sc_stride,   sc_stride);
    std::memcpy(dst_rmax, src.rmax_src + re * rmax_stride, rmax_stride * sizeof(float));
    std::memcpy(dst_rms,  src.rms_src  + re * rms_stride,  rms_stride * sizeof(uint16_t));

    out_items.clear();
    const int n_rc = src.rows_full / src.chunk_rows;
    uint32_t lane_off[64];

    if (right_basis) {
        int8_t  q_buf[2][Dsv41Ddr4ColdEngine::kHidden];
        uint8_t c_buf[2][Dsv41Ddr4ColdEngine::kHidden / 8];
        for (int rc = 0; rc < n_rc; ++rc) {
            const size_t gch = re * size_t(src.chunks_per_exp) + size_t(rc);
            const uint32_t* init_p   = src.init_src + gch * 64ULL;
            const uint8_t*  llen_p   = src.llens_src + gch * 64ULL;
            const uint16_t* ch_words = src.words_src + src.choff_src[gch];
            uint32_t cur_off = 0u;
            for (int l = 0; l < 64; ++l) {
                lane_off[l] = cur_off;
                cur_off += uint32_t(llen_p[l]);
            }
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                uint32_t x_st = init_p[lane];
                const uint16_t* wp = ch_words + lane_off[lane];
                for (int rr = 0; rr < 2; ++rr) {
                    for (uint32_t step = 0u; step < 10u; ++step) {
                        const uint32_t col_base = (step << 9u) + (lane << 3u);
                        decode_e8_block8_raw_q(x_st, wp, src.slot_src, src.fc_src,
                                               &q_buf[rr][col_base], c_buf[rr][col_base >> 3u]);
                    }
                }
            }
            for (int rr = 0; rr < 2; ++rr) {
                pack_row_d8_words(q_buf[rr], c_buf[rr], src.cols_full, rc * 2 + rr, dst_d8, dst_ooff, out_items);
            }
        }
    } else {
        int8_t  q_buf[16][Dsv41Ddr4ColdEngine::kInter];
        uint8_t c_buf[16][Dsv41Ddr4ColdEngine::kInter / 8];
        for (int rc = 0; rc < n_rc; ++rc) {
            for (int ct = 0; ct < 3; ++ct) {
                const uint32_t c_off = uint32_t(ct) * 768u;
                const size_t gch = re * size_t(src.chunks_per_exp) + size_t(ct) * size_t(n_rc) + size_t(rc);
                const uint32_t* init_p   = src.init_src + gch * 64ULL;
                const uint8_t*  llen_p   = src.llens_src + gch * 64ULL;
                const uint16_t* ch_words = src.words_src + src.choff_src[gch];
                uint32_t cur_off = 0u;
                for (int l = 0; l < 64; ++l) {
                    lane_off[l] = cur_off;
                    cur_off += uint32_t(llen_p[l]);
                }
                for (uint32_t lane = 0u; lane < 64u; ++lane) {
                    uint32_t x_st = init_p[lane];
                    const uint16_t* wp = ch_words + lane_off[lane];
                    for (int rp = 0; rp < 8; ++rp) {
                        const int rr_even = rp * 2;
                        const int rr_odd  = rr_even + 1;
                        for (int ph = 0; ph < 3; ++ph) {
                            const bool is_odd = (ph == 2) || (ph == 1 && lane >= 32u);
                            const uint32_t cb = c_off + ((ph == 0) ? (lane << 3u)
                                                       : (ph == 2) ? (256u + (lane << 3u))
                                                       : (lane >= 32u ? ((lane - 32u) << 3u) : (512u + (lane << 3u))));
                            const int rr = is_odd ? rr_odd : rr_even;
                            decode_e8_block8_raw_q(x_st, wp, src.slot_src, src.fc_src,
                                                   &q_buf[rr][cb], c_buf[rr][cb >> 3u]);
                        }
                    }
                }
            }
            for (int rr = 0; rr < 16; ++rr) {
                pack_row_d8_words(q_buf[rr], c_buf[rr], src.cols_full, rc * 16 + rr, dst_d8, dst_ooff, out_items);
            }
        }
    }
    dst_ooff[src.rows_full] = uint32_t(out_items.size());
}

template <typename LayerT>
static bool load_one_layer_e8_rans4_slab(
    const std::string& st_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    bool use_hugepages,
    void*& out_raw,
    size_t& out_raw_len,
    uint8_t*& out_arena,
    size_t& out_arena_bytes,
    LayerT& out_layer)
{
    out_raw = nullptr;
    out_raw_len = 0;
    out_arena = nullptr;
    out_arena_bytes = 0;
    out_layer = LayerT{};
    if (cold_eids.empty()) return true;

    try {
        SafetensorsMmap st(st_path);
        const auto s1 = bind_e8_proj_src(st, "w1", true);
        const auto s3 = bind_e8_proj_src(st, "w3", true);
        const auto s2 = bind_e8_proj_src(st, "w2", false);

        const size_t u_elems = size_t(Dsv41Ddr4ColdEngine::kHidden) * 24ULL;
        out_layer.u_w1_f32.resize(u_elems);
        out_layer.u_w3_f32.resize(u_elems);
        out_layer.u_w2_f32.resize(u_elems);
        for (size_t i = 0; i < u_elems; ++i) {
            out_layer.u_w1_f32[i] = bf16_to_f32_scalar(s1.u_src[i]);
            out_layer.u_w3_f32[i] = bf16_to_f32_scalar(s3.u_src[i]);
            out_layer.u_w2_f32[i] = bf16_to_f32_scalar(s2.u_src[i]);
        }

        const int cnt = int(cold_eids.size());
        constexpr size_t kHuge2M = 2ULL << 20;
        // Reserve generous per-expert contiguous slab capacity (~20.0 MiB/expert); unused tail is trimmed after pack!
        const size_t cap_bytes  = size_t(cnt) * Dsv41Ddr4ColdEngine::kE8MaxExpertBytes;
        const size_t aligned_2m = (cap_bytes + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
        const size_t alloc_len  = aligned_2m + kHuge2M;
        void* m = ::mmap(nullptr, alloc_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (m == MAP_FAILED) {
            std::fprintf(stderr, "[DDR4-E8-AVX2] mmap failed at layer %02d (%zu bytes)\n", layer_idx, alloc_len);
            return false;
        }
        const uintptr_t ali_addr = (reinterpret_cast<uintptr_t>(m) + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
        uint8_t* dst = reinterpret_cast<uint8_t*>(ali_addr);
#ifdef MADV_HUGEPAGE
        if (use_hugepages) (void)::madvise(dst, aligned_2m, MADV_HUGEPAGE);
#else
        (void)use_hugepages;
#endif
        out_layer.arena_base = dst;
        out_layer.experts.resize(size_t(cnt));
        std::vector<uint16_t> o1, o3, o2;
        o1.reserve(131072u);
        o3.reserve(131072u);
        o2.reserve(131072u);

        size_t cur_off = 0u;
        size_t tot_out_b = 0u;
        for (int s = 0; s < cnt; ++s) {
            if (cur_off + Dsv41Ddr4ColdEngine::kE8OffOutBase > aligned_2m) {
                ::munmap(m, alloc_len);
                std::fprintf(stderr, "[DDR4-E8-AVX2] Layer %02d arena capacity exceeded at slot %d\n", layer_idx, s);
                return false;
            }
            uint8_t* eb = dst + cur_off;
            const size_t re = size_t(cold_eids[size_t(s)]);
            unpack_one_expert_proj_d8(s1, re, true,  eb + Dsv41Ddr4ColdEngine::kE8OffW1,
                                      reinterpret_cast<uint16_t*>(eb + Dsv41Ddr4ColdEngine::kE8OffC1), o1);
            unpack_one_expert_proj_d8(s3, re, true,  eb + Dsv41Ddr4ColdEngine::kE8OffW3,
                                      reinterpret_cast<uint16_t*>(eb + Dsv41Ddr4ColdEngine::kE8OffC3), o3);
            unpack_one_expert_proj_d8(s2, re, false, eb + Dsv41Ddr4ColdEngine::kE8OffW2,
                                      reinterpret_cast<uint16_t*>(eb + Dsv41Ddr4ColdEngine::kE8OffC2), o2);

            const size_t o1_b = align64(o1.size() * sizeof(uint16_t));
            const size_t o3_b = align64(o3.size() * sizeof(uint16_t));
            const size_t o2_b = align64(o2.size() * sizeof(uint16_t));
            const size_t w1_off = Dsv41Ddr4ColdEngine::kE8OffOutBase;
            const size_t w3_off = w1_off + o1_b;
            const size_t w2_off = w3_off + o3_b;
            const size_t exp_tot = align64(w2_off + o2_b);
            if (cur_off + exp_tot > aligned_2m) {
                ::munmap(m, alloc_len);
                std::fprintf(stderr, "[DDR4-E8-AVX2] Layer %02d outlier tail overflow at slot %d\n", layer_idx, s);
                return false;
            }
            if (!o1.empty()) std::memcpy(eb + w1_off, o1.data(), o1.size() * sizeof(uint16_t));
            if (!o3.empty()) std::memcpy(eb + w3_off, o3.data(), o3.size() * sizeof(uint16_t));
            if (!o2.empty()) std::memcpy(eb + w2_off, o2.data(), o2.size() * sizeof(uint16_t));

            auto& meta = out_layer.experts[size_t(s)];
            meta.arena_off_bytes  = cur_off;
            meta.total_bytes      = exp_tot;
            meta.w1_out_off_bytes = uint32_t(w1_off);
            meta.w3_out_off_bytes = uint32_t(w3_off);
            meta.w2_out_off_bytes = uint32_t(w2_off);
            meta.w1_out_cnt       = uint32_t(o1.size());
            meta.w3_out_cnt       = uint32_t(o3.size());
            meta.w2_out_cnt       = uint32_t(o2.size());

            cur_off += exp_tot;
            tot_out_b += (o1.size() + o3.size() + o2.size()) * sizeof(uint16_t);
        }
        out_layer.total_outlier_bytes = tot_out_b;
        out_layer.loaded = true;
        st.close();
        int efd = ::open(st_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (efd >= 0) {
            (void)::posix_fadvise(efd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(efd);
        }
        const size_t used_2m = (cur_off + kHuge2M - 1ULL) & ~(kHuge2M - 1ULL);
        if (used_2m < aligned_2m) {
            (void)::madvise(dst + used_2m, aligned_2m - used_2m, MADV_DONTNEED);
        }
        (void)::mprotect(dst, used_2m, PROT_READ);
        out_raw = m;
        out_raw_len = alloc_len;
        out_arena = dst;
        out_arena_bytes = cur_off;
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[DDR4-E8-AVX2] Failed loading layer %02d (%s): %s\n",
                     layer_idx, st_path.c_str(), ex.what());
        return false;
    }
}

}  // namespace

Dsv41Ddr4ColdEngine::~Dsv41Ddr4ColdEngine() {
    shutdown();
}

void Dsv41Ddr4ColdEngine::avx2_hlut4_gemv_rows(
    const float* x_rot,
    const Hlut4Tile32x32* tiles,
    const float levels8[8],
    int n_tile_begin,
    int n_tile_end,
    int kt,
    float* y_out) noexcept
{
#if defined(__AVX2__)
    const __m256  v_lut = _mm256_loadu_ps(levels8);
    const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i v_m7  = _mm256_set1_epi32(7);
    const __m256i v_m8  = _mm256_set1_epi32(8);

    auto hsum256 = [](__m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
    };

    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        const Hlut4Tile32x32* row_tiles = tiles + size_t(nt) * size_t(kt);
        alignas(32) __m256 acc_v[32];
        const __m256 vz = _mm256_setzero_ps();
        for (int r = 0; r < 32; ++r) acc_v[r] = vz;

        auto dec_fma = [&](uint32_t word, __m256 vx, __m256 acc) noexcept -> __m256 {
            const __m256i nibs = _mm256_srlv_epi32(_mm256_set1_epi32(int(word)), v_sh);
            const __m256  mag  = _mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(nibs, v_m7));
            const __m256i sgn  = _mm256_slli_epi32(_mm256_and_si256(nibs, v_m8), 28);
            const __m256  w    = _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
            return _mm256_fmadd_ps(w, vx, acc);
        };

        for (int kt_i = 0; kt_i < kt; ++kt_i) {
            if (kt_i + 2 < kt) prefetch_hlut4_tile(&row_tiles[kt_i + 2]);
            const Hlut4Tile32x32& tile = row_tiles[kt_i];
            const float* xk = x_rot + size_t(kt_i) * 32u;
            const __m256 vx0 = _mm256_loadu_ps(xk +  0);
            const __m256 vx1 = _mm256_loadu_ps(xk +  8);
            const __m256 vx2 = _mm256_loadu_ps(xk + 16);
            const __m256 vx3 = _mm256_loadu_ps(xk + 24);

            for (int g = 0; g < 8; ++g) {
                const __m256 vsig = _mm256_set1_ps(fast_f16_to_f32(tile.scales_f16[g]));
                const __m256 sx0 = _mm256_mul_ps(vx0, vsig);
                const __m256 sx1 = _mm256_mul_ps(vx1, vsig);
                const __m256 sx2 = _mm256_mul_ps(vx2, vsig);
                const __m256 sx3 = _mm256_mul_ps(vx3, vsig);
                const int r_base = g * 4;
                const uint32_t* q0 = tile.q_nib4 + (r_base + 0) * 4;
                const uint32_t* q1 = tile.q_nib4 + (r_base + 1) * 4;
                const uint32_t* q2 = tile.q_nib4 + (r_base + 2) * 4;
                const uint32_t* q3 = tile.q_nib4 + (r_base + 3) * 4;

                __m256 a0 = acc_v[r_base + 0];
                __m256 a1 = acc_v[r_base + 1];
                __m256 a2 = acc_v[r_base + 2];
                __m256 a3 = acc_v[r_base + 3];

                a0 = dec_fma(q0[0], sx0, a0); a1 = dec_fma(q1[0], sx0, a1);
                a2 = dec_fma(q2[0], sx0, a2); a3 = dec_fma(q3[0], sx0, a3);
                a0 = dec_fma(q0[1], sx1, a0); a1 = dec_fma(q1[1], sx1, a1);
                a2 = dec_fma(q2[1], sx1, a2); a3 = dec_fma(q3[1], sx1, a3);
                a0 = dec_fma(q0[2], sx2, a0); a1 = dec_fma(q1[2], sx2, a1);
                a2 = dec_fma(q2[2], sx2, a2); a3 = dec_fma(q3[2], sx2, a3);
                a0 = dec_fma(q0[3], sx3, a0); a1 = dec_fma(q1[3], sx3, a1);
                a2 = dec_fma(q2[3], sx3, a2); a3 = dec_fma(q3[3], sx3, a3);

                acc_v[r_base + 0] = a0;
                acc_v[r_base + 1] = a1;
                acc_v[r_base + 2] = a2;
                acc_v[r_base + 3] = a3;
            }
        }
        float* dst = y_out + size_t(nt - n_tile_begin) * 32u;
        for (int r = 0; r < 32; ++r) dst[r] = hsum256(acc_v[r]);
    }
#else
    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        const Hlut4Tile32x32* row_tiles = tiles + size_t(nt) * size_t(kt);
        float acc_r[32]{};
        for (int kt_i = 0; kt_i < kt; ++kt_i) {
            const Hlut4Tile32x32& tile = row_tiles[kt_i];
            const float* xk = x_rot + size_t(kt_i) * 32u;
            for (int r = 0; r < 32; ++r) {
                const float sigma = fp16_to_f32(tile.scales_f16[r >> 2]);
                float sum = 0.0f;
                for (int c = 0; c < 32; ++c) {
                    const uint32_t nib = (tile.q_nib4[r * 4 + (c >> 3)] >> (4 * (c & 7))) & 0xFu;
                    const float w = levels8[nib & 7u];
                    sum += ((nib & 8u) ? -w : w) * xk[c];
                }
                acc_r[r] += sum * sigma;
            }
        }
        std::memcpy(y_out + size_t(nt - n_tile_begin) * 32u, acc_r, sizeof(acc_r));
    }
#endif
}

void Dsv41Ddr4ColdEngine::avx2_hlut4_gemm_b_rows(
    const float* const* x_ptrs,
    int B,
    const Hlut4Tile32x32* tiles,
    const float levels8[8],
    int n_tile_begin,
    int n_tile_end,
    int kt,
    float* const* y_ptrs) noexcept
{
    if (B <= 0) return;
    if (B == 1) {
        avx2_hlut4_gemv_rows(x_ptrs[0], tiles, levels8, n_tile_begin, n_tile_end, kt, y_ptrs[0]);
        return;
    }
    alignas(32) float y_tmp[64][32];
    for (int nt = n_tile_begin; nt < n_tile_end; ++nt) {
        for (int b0 = 0; b0 < B; b0 += 64) {
            const int cur = std::min(64, B - b0);
            avx2_hlut4_gemm_1ntile_csr(x_ptrs + b0, cur, tiles + size_t(nt) * size_t(kt), levels8, kt, y_tmp);
            for (int b = 0; b < cur; ++b) {
                std::memcpy(y_ptrs[b0 + b] + size_t(nt - n_tile_begin) * 32u, y_tmp[b], 32u * sizeof(float));
            }
        }
    }
}

bool Dsv41Ddr4ColdEngine::init(
    const std::string& experts_hlut4_dir,
    const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    const auto lv = hlut4_levels_f32();
    for (int i = 0; i < 8; ++i) levels8_[i] = lv[size_t(i)];

    const auto t0 = std::chrono::steady_clock::now();
    size_t total_experts = 0;
    for (int l = 0; l < kNumLayers; ++l) total_experts += cold_eids_per_layer[size_t(l)].size();
    if (total_experts == 0) {
        std::printf("[DDR4-AVX2] 0 cold experts assigned; engine inactive.\n");
        return true;
    }

    // Load all 40 layers in parallel (16 threads saturating Dual-NVMe without thrashing buddy allocator).
    bool ok = true;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(16) reduction(&&:ok)
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string path = resolve_hlut4_layer_path(experts_hlut4_dir, l, false);
        layer_cold_cnt_[size_t(l)] = int(cold_eids_per_layer[size_t(l)].size());
        if (!load_one_layer_slab(
                path, l, cold_eids_per_layer[size_t(l)], use_hugepages,
                layer_mmap_raw_[size_t(l)], layer_mmap_len_[size_t(l)],
                layer_arena_[size_t(l)], layer_arena_bytes_[size_t(l)],
                signs_i_[size_t(l)])) {
            ok = false;
        }
    }

    if (!ok) {
        shutdown();
        return false;
    }

    total_arena_bytes_ = 0;
    for (int l = 0; l < kNumLayers; ++l) total_arena_bytes_ += layer_arena_bytes_[size_t(l)];

    start_workers(num_threads);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double thp_gib = read_anon_hugepages_gib();
    std::printf("[DDR4-AVX2] Loaded %zu cold WHT128-HLUT4 experts (%.2f GiB in 2 MiB AnonHugePages [live=%.2f GiB]) "
                "across %d pinned EPYC cores in %.2fs (%.2f GB/s)\n",
                total_experts, double(total_arena_bytes_) / 1073741824.0, thp_gib,
                num_threads_, sec, (double(total_arena_bytes_) / 1e9) / std::max(1e-6, sec));
    std::fflush(stdout);
    return true;
}

bool Dsv41Ddr4ColdEngine::init_single_layer_test(
    const std::string& layer_safetensors_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    if (layer_idx < 0 || layer_idx >= kNumLayers) return false;
    const auto lv = hlut4_levels_f32();
    for (int i = 0; i < 8; ++i) levels8_[i] = lv[size_t(i)];

    layer_cold_cnt_[size_t(layer_idx)] = int(cold_eids.size());
    if (!load_one_layer_slab(
            layer_safetensors_path, layer_idx, cold_eids, use_hugepages,
            layer_mmap_raw_[size_t(layer_idx)], layer_mmap_len_[size_t(layer_idx)],
            layer_arena_[size_t(layer_idx)], layer_arena_bytes_[size_t(layer_idx)],
            signs_i_[size_t(layer_idx)])) {
        shutdown();
        return false;
    }
    total_arena_bytes_ = layer_arena_bytes_[size_t(layer_idx)];
    start_workers(num_threads);
    return true;
}

bool Dsv41Ddr4ColdEngine::init_e8_rans4(
    const std::string& experts_e8_rans4_dir,
    const std::array<std::vector<uint16_t>, kNumLayers>& cold_eids_per_layer,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    e8_rans4_mode_ = true;
    const auto t0 = std::chrono::steady_clock::now();
    size_t total_experts = 0;
    for (int l = 0; l < kNumLayers; ++l) total_experts += cold_eids_per_layer[size_t(l)].size();
    if (total_experts == 0) {
        std::printf("[DDR4-E8-AVX2] 0 cold experts assigned; engine inactive.\n");
        return true;
    }

    bool ok = true;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(32) reduction(&&:ok)
    for (int l = 0; l < kNumLayers; ++l) {
        const std::string path = resolve_e8_rans4_layer_path(experts_e8_rans4_dir, l, false);
        layer_cold_cnt_[size_t(l)] = int(cold_eids_per_layer[size_t(l)].size());
        if (!load_one_layer_e8_rans4_slab(
                path, l, cold_eids_per_layer[size_t(l)], use_hugepages,
                layer_mmap_raw_[size_t(l)], layer_mmap_len_[size_t(l)],
                layer_arena_[size_t(l)], layer_arena_bytes_[size_t(l)],
                e8_layers_[size_t(l)])) {
            ok = false;
        }
    }
    if (!ok) {
        shutdown();
        return false;
    }

    total_arena_bytes_ = 0;
    size_t outlier_bytes = 0;
    for (int l = 0; l < kNumLayers; ++l) {
        total_arena_bytes_ += layer_arena_bytes_[size_t(l)];
        outlier_bytes += e8_layers_[size_t(l)].total_outlier_bytes;
    }
    e8_x_alpha_w1_.assign(size_t(kMaxBatchM) * 24ULL, 0.0f);
    e8_x_alpha_w3_.assign(size_t(kMaxBatchM) * 24ULL, 0.0f);
    e8_z_beta_.assign(size_t(kMaxRoutes) * 24ULL, 0.0f);

    start_workers(num_threads);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double thp_gib = read_anon_hugepages_gib();
    std::printf("[DDR4-E8-AVX2] Unpacked %zu contiguous 1-DMA CA-21S d8_words E8-RANS4 experts (%.2f GiB AnonHugePages incl. %.2f GiB inline CSR outliers [liveTHP=%.2f GiB], 0 coset, 0 runtime rANS) "
                "across %d pinned EPYC cores in %.2fs (%.2f GB/s)\n",
                total_experts, double(total_arena_bytes_) / 1073741824.0,
                double(outlier_bytes) / 1073741824.0, thp_gib,
                num_threads_, sec, (double(total_arena_bytes_) / 1e9) / std::max(1e-6, sec));
    std::fflush(stdout);
    return true;
}

bool Dsv41Ddr4ColdEngine::init_e8_rans4_single_layer_test(
    const std::string& layer_safetensors_path,
    int layer_idx,
    const std::vector<uint16_t>& cold_eids,
    int num_threads,
    bool use_hugepages)
{
    shutdown();
    if (layer_idx < 0 || layer_idx >= kNumLayers) return false;
    e8_rans4_mode_ = true;
    layer_cold_cnt_[size_t(layer_idx)] = int(cold_eids.size());
    if (!load_one_layer_e8_rans4_slab(
            layer_safetensors_path, layer_idx, cold_eids, use_hugepages,
            layer_mmap_raw_[size_t(layer_idx)], layer_mmap_len_[size_t(layer_idx)],
            layer_arena_[size_t(layer_idx)], layer_arena_bytes_[size_t(layer_idx)],
            e8_layers_[size_t(layer_idx)])) {
        shutdown();
        return false;
    }
    total_arena_bytes_ = layer_arena_bytes_[size_t(layer_idx)];
    e8_x_alpha_w1_.assign(size_t(kMaxBatchM) * 24ULL, 0.0f);
    e8_x_alpha_w3_.assign(size_t(kMaxBatchM) * 24ULL, 0.0f);
    e8_z_beta_.assign(size_t(kMaxRoutes) * 24ULL, 0.0f);
    start_workers(num_threads);
    return true;
}

void Dsv41Ddr4ColdEngine::start_workers(int num_threads) {
    pinned_cores_ = build_default_core_map(num_threads);
    num_threads_ = int(pinned_cores_.size());

    job_groups_.resize(kMaxColdPerLayer);
    job_uniq_rows_.reserve(size_t(kMaxBatchM));
    job_row_seen_.assign(size_t(kMaxBatchM), 0u);
    x_conv_f32_.resize(size_t(kMaxBatchM) * size_t(kHidden), 0.0f);
    z_rot_buf_.resize(size_t(kMaxRoutes) * size_t(kInter), 0.0f);
    y_group_buf_.clear();  // unused; Phase 2 writes disjoint output tiles directly to job_y_out_!
    if (e8_rans4_mode_) {
        e8_z_blk_sum8_.assign(size_t(kMaxRoutes) * size_t(kInter / 8), 0.0f);
        e8_xt_w1_.assign(size_t(kMaxPrecompXtildeRows) * size_t(kHidden), 0.0f);
        e8_bs_w1_.assign(size_t(kMaxPrecompXtildeRows) * size_t(kHidden / 8), 0.0f);
        e8_xt_w3_.assign(size_t(kMaxPrecompXtildeRows) * size_t(kHidden), 0.0f);
        e8_bs_w3_.assign(size_t(kMaxPrecompXtildeRows) * size_t(kHidden / 8), 0.0f);
        e8_thr_xt_.assign(size_t(num_threads_) * size_t(kBmE8Prefill) * size_t(kHidden), 0.0f);
        e8_thr_bs_.assign(size_t(num_threads_) * size_t(kBmE8Prefill) * size_t(kHidden / 8), 0.0f);
        e8_p1_tasks_.reserve(size_t(kMaxColdPerLayer) * 16ULL);
    }

    stop_flag_.store(false, std::memory_order_release);
    job_epoch_.store(0, std::memory_order_release);
    phase0_done_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    active_ = true;

    threads_.reserve(size_t(num_threads_));
    for (int t = 0; t < num_threads_; ++t) {
        const int core_id = pinned_cores_[size_t(t)];
        threads_.emplace_back([this, t, core_id]() {
            pin_thread_to_core(core_id);
            worker_loop(t);
        });
    }
}

void Dsv41Ddr4ColdEngine::shutdown() {
    fast_src_ring_.store(nullptr, std::memory_order_release);
    fast_out_ring_ = nullptr;
    fast_ring_slots_ = 0;
    if (active_) {
        stop_flag_.store(true, std::memory_order_release);
        job_epoch_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& th : threads_) {
            if (th.joinable()) th.join();
        }
        threads_.clear();
        active_ = false;
    }
    for (int l = 0; l < kNumLayers; ++l) {
        if (layer_mmap_raw_[size_t(l)] != nullptr && layer_mmap_len_[size_t(l)] > 0) {
            ::munmap(layer_mmap_raw_[size_t(l)], layer_mmap_len_[size_t(l)]);
        }
        layer_mmap_raw_[size_t(l)] = nullptr;
        layer_mmap_len_[size_t(l)] = 0;
        layer_arena_[size_t(l)] = nullptr;
        layer_arena_bytes_[size_t(l)] = 0;
        layer_cold_cnt_[size_t(l)] = 0;
        signs_i_[size_t(l)].clear();
        e8_layers_[size_t(l)] = E8Rans4Ddr4Layer{};
    }
    e8_rans4_mode_ = false;
    total_arena_bytes_ = 0;
}

void Dsv41Ddr4ColdEngine::submit_async(
    int layer_idx,
    const float* x_rot_h_f32,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 0;
    job_x_rot_f32_ = x_rot_h_f32;
    job_x_rot_f16_ = nullptr;
    job_x_rot_i8_  = nullptr;
    job_x_scales_f16_ = nullptr;
    job_y_out_ = y_out_f32;
    job_y_out_bf16_ = nullptr;

    job_use_uniq_rows_ = false;
    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    if (M >= 64) {
        job_uniq_rows_.clear();
        std::memset(job_row_seen_.data(), 0, size_t(M));
    }
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        if (M >= 64 && job_row_seen_[size_t(row)] == 0u) {
            job_row_seen_[size_t(row)] = 1u;
            job_uniq_rows_.push_back(row);
        }
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    if (M >= 64 && !job_uniq_rows_.empty() && int(job_uniq_rows_.size()) < M) {
        job_use_uniq_rows_ = true;
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        if (job_y_out_bf16_ != nullptr) {
            std::memset(job_y_out_bf16_, 0, size_t(M) * size_t(kHidden) * sizeof(uint16_t));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

void Dsv41Ddr4ColdEngine::submit_async_f16(
    int layer_idx,
    const uint16_t* x_rot_h_f16,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 1;
    job_x_rot_f32_ = x_conv_f32_.data();
    job_x_rot_f16_ = x_rot_h_f16;
    job_x_rot_i8_  = nullptr;
    job_x_scales_f16_ = nullptr;
    job_y_out_ = y_out_f32;
    job_y_out_bf16_ = nullptr;

    job_use_uniq_rows_ = false;
    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    if (M >= 64) {
        job_uniq_rows_.clear();
        std::memset(job_row_seen_.data(), 0, size_t(M));
    }
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        if (M >= 64 && job_row_seen_[size_t(row)] == 0u) {
            job_row_seen_[size_t(row)] = 1u;
            job_uniq_rows_.push_back(row);
        }
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    if (M >= 64 && !job_uniq_rows_.empty() && int(job_uniq_rows_.size()) < M) {
        job_use_uniq_rows_ = true;
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        if (job_y_out_bf16_ != nullptr) {
            std::memset(job_y_out_bf16_, 0, size_t(M) * size_t(kHidden) * sizeof(uint16_t));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

void Dsv41Ddr4ColdEngine::submit_async_bf16(
    int layer_idx,
    const uint16_t* x_bf16,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32,
    uint16_t* y_out_bf16)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        if (y_out_bf16 != nullptr) {
            std::memset(y_out_bf16, 0, size_t(M) * size_t(kHidden) * sizeof(uint16_t));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 3; // raw BF16 -> FP32
    job_x_rot_f32_ = x_conv_f32_.data();
    job_x_rot_f16_ = x_bf16;
    job_x_rot_i8_  = nullptr;
    job_x_scales_f16_ = nullptr;
    job_y_out_ = y_out_f32;
    job_y_out_bf16_ = y_out_bf16;

    job_use_uniq_rows_ = false;
    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    if (M >= 64) {
        job_uniq_rows_.clear();
        std::memset(job_row_seen_.data(), 0, size_t(M));
    }
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        if (M >= 64 && job_row_seen_[size_t(row)] == 0u) {
            job_row_seen_[size_t(row)] = 1u;
            job_uniq_rows_.push_back(row);
        }
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    if (M >= 64 && !job_uniq_rows_.empty() && int(job_uniq_rows_.size()) < M) {
        job_use_uniq_rows_ = true;
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        if (job_y_out_bf16_ != nullptr) {
            std::memset(job_y_out_bf16_, 0, size_t(M) * size_t(kHidden) * sizeof(uint16_t));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

void Dsv41Ddr4ColdEngine::submit_async_int8_blk128(
    int layer_idx,
    const int8_t* x_rot_i8,
    const uint16_t* x_scales_f16,
    int M,
    const Dsv41Ddr4ColdRoute* routes,
    int n_routes,
    float* y_out_f32)
{
    job_num_groups_ = 0;
    if (!active_ || layer_idx < 0 || layer_idx >= kNumLayers || M <= 0 || M > kMaxBatchM) {
        return;
    }
    if (n_routes <= 0 || routes == nullptr || layer_cold_cnt_[size_t(layer_idx)] <= 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        return;
    }

    submit_t0_ns_ = now_ns();
    job_layer_ = layer_idx;
    job_M_ = M;
    job_input_mode_ = 2;
    job_x_rot_f32_ = x_conv_f32_.data();
    job_x_rot_f16_ = nullptr;
    job_x_rot_i8_  = x_rot_i8;
    job_x_scales_f16_ = x_scales_f16;
    job_y_out_ = y_out_f32;
    job_y_out_bf16_ = nullptr;

    job_use_uniq_rows_ = false;
    const int max_slot = layer_cold_cnt_[size_t(layer_idx)];
    const int capped_routes = std::min(n_routes, kMaxRoutes);
    int ng = 0;
    if (M >= 64) {
        job_uniq_rows_.clear();
        std::memset(job_row_seen_.data(), 0, size_t(M));
    }
    for (int i = 0; i < capped_routes; ++i) {
        const int slot = routes[i].local_slot;
        const int row  = routes[i].row;
        if (slot < 0 || slot >= max_slot || row < 0 || row >= M) continue;
        if (M >= 64 && job_row_seen_[size_t(row)] == 0u) {
            job_row_seen_[size_t(row)] = 1u;
            job_uniq_rows_.push_back(row);
        }
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
        }
        if (found < 0) {
            if (ng >= kMaxColdPerLayer) continue;
            found = ng++;
            job_groups_[size_t(found)].local_slot = slot;
            job_groups_[size_t(found)].count = 0;
        }
        auto& grp = job_groups_[size_t(found)];
        if (grp.count < kMaxBatchM) {
            grp.rows[grp.count] = row;
            grp.weights[grp.count] = routes[i].weight;
            ++grp.count;
        }
    }
    if (M >= 64 && !job_uniq_rows_.empty() && int(job_uniq_rows_.size()) < M) {
        job_use_uniq_rows_ = true;
    }
    job_num_groups_ = ng;
    if (ng == 0) {
        if (y_out_f32 != nullptr) {
            std::memset(y_out_f32, 0, size_t(M) * size_t(kHidden) * sizeof(float));
        }
        if (job_y_out_bf16_ != nullptr) {
            std::memset(job_y_out_bf16_, 0, size_t(M) * size_t(kHidden) * sizeof(uint16_t));
        }
        last_us_ = 0.0;
        return;
    }
    if (ng > 1) {
        std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                  [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                      return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                  });
    }
    int z_off = 0;
    for (int g = 0; g < ng; ++g) {
        job_groups_[size_t(g)].z_off = z_off;
        z_off += job_groups_[size_t(g)].count;
    }
    total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);

    phase0_done_.store(0, std::memory_order_release);
    phase1_cursor_.store(0, std::memory_order_release);
    phase1_done_.store(0, std::memory_order_release);
    phase2_cursor_.store(0, std::memory_order_release);
    phase2_done_.store(0, std::memory_order_release);
    job_epoch_.fetch_add(1, std::memory_order_acq_rel);
}

double Dsv41Ddr4ColdEngine::wait_done() {
    if (job_num_groups_ == 0) return 0.0;
    while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    const int64_t end_ns = now_ns();
    last_us_ = double(std::max<int64_t>(0, end_ns - submit_t0_ns_)) * 1e-3;
    return last_us_;
}

void Dsv41Ddr4ColdEngine::attach_fast_ring(
    const Hlut4OffloadSlot* src_ring,
    Dsv41Ddr4FastSlot* out_ring,
    int ring_slots,
    int exp_begin,
    int exp_end)
{
    fast_out_ring_ = out_ring;
    fast_ring_slots_ = ring_slots;
    fast_exp_begin_ = exp_begin;
    fast_exp_end_ = exp_end;
    fast_next_seq_ = 1u;
    fast_src_ring_.store(src_ring, std::memory_order_release);
}

void Dsv41Ddr4ColdEngine::detach_fast_ring() {
    fast_src_ring_.store(nullptr, std::memory_order_release);
    fast_out_ring_ = nullptr;
    fast_ring_slots_ = 0;
}

void Dsv41Ddr4ColdEngine::worker_loop(int tid) {
    uint64_t seen = 0;
    uint32_t idle_spins = 0;
    while (true) {
        uint64_t cur = job_epoch_.load(std::memory_order_acquire);
        while (cur == seen) {
            if (stop_flag_.load(std::memory_order_acquire)) return;
            if (tid == 0) {
                const Hlut4OffloadSlot* src_ring = fast_src_ring_.load(std::memory_order_acquire);
                if (src_ring != nullptr && fast_out_ring_ != nullptr && fast_ring_slots_ > 0) {
                    const uint32_t seq = fast_next_seq_;
                    const uint32_t rslot = (seq - 1u) & uint32_t(fast_ring_slots_ - 1);
                    const Hlut4OffloadSlot* s = &src_ring[rslot];
                    if (static_cast<int32_t>(__atomic_load_n(&s->ready_seq, __ATOMIC_ACQUIRE) - seq) >= 0) {
                        idle_spins = 0;
                        Dsv41Ddr4FastSlot* out_s = &fast_out_ring_[rslot];
                        const int bid = int(s->block_id);
                        const int M = int(s->rows);
                        const int top_k = int(s->top_k);
                        int ng = 0;
                        if (bid >= 0 && bid < kNumLayers && M > 0 && M <= kHlut4OffloadMaxRows &&
                            layer_cold_cnt_[size_t(bid)] > 0) {
                            const int max_slot = layer_cold_cnt_[size_t(bid)];
                            for (int r = 0; r < M; ++r) {
                                for (int k = 0; k < top_k; ++k) {
                                    const int32_t eid = s->topk_ids[r * top_k + k];
                                    const float w = s->topk_weights[r * top_k + k];
                                    if (eid < fast_exp_begin_ || eid >= fast_exp_end_ || w == 0.0f) continue;
                                    const int slot = eid - fast_exp_begin_;
                                    if (slot < 0 || slot >= max_slot) continue;
                                    int found = -1;
                                    for (int g = 0; g < ng; ++g) {
                                        if (job_groups_[size_t(g)].local_slot == slot) { found = g; break; }
                                    }
                                    if (found < 0) {
                                        if (ng >= kMaxColdPerLayer) continue;
                                        found = ng++;
                                        job_groups_[size_t(found)].local_slot = slot;
                                        job_groups_[size_t(found)].count = 0;
                                    }
                                    auto& grp = job_groups_[size_t(found)];
                                    if (grp.count < kMaxBatchM) {
                                        grp.rows[grp.count] = r;
                                        grp.weights[grp.count] = w;
                                        ++grp.count;
                                    }
                                }
                            }
                        }
                        fast_ring_dispatches_.fetch_add(1ULL, std::memory_order_relaxed);
                        if (ng == 0) {
                            __atomic_store_n(&out_s->has_output, 0u, __ATOMIC_RELAXED);
                            __atomic_store_n(&out_s->done_seq, seq, __ATOMIC_RELEASE);
                        } else {
                            fast_ring_hits_.fetch_add(1ULL, std::memory_order_relaxed);
                            job_layer_ = bid;
                            job_M_ = M;
                            job_input_mode_ = e8_rans4_mode_ ? 3 : 1;
                            job_x_rot_f32_ = x_conv_f32_.data();
                            job_x_rot_f16_ = s->x_rot_f16;
                            job_x_rot_i8_  = nullptr;
                            job_x_scales_f16_ = nullptr;
                            job_y_out_ = out_s->y_out_f32;
                            job_y_out_bf16_ = nullptr;
                            job_num_groups_ = ng;
                            job_use_uniq_rows_ = false;
                            if (ng > 1) {
                                std::sort(job_groups_.begin(), job_groups_.begin() + ng,
                                          [](const UniqueColdGroup& a, const UniqueColdGroup& b) {
                                              return (a.count != b.count) ? (a.count > b.count) : (a.local_slot < b.local_slot);
                                          });
                            }
                            int z_off = 0;
                            for (int g = 0; g < ng; ++g) {
                                job_groups_[size_t(g)].z_off = z_off;
                                z_off += job_groups_[size_t(g)].count;
                            }
                            total_evals_.fetch_add(uint64_t(ng), std::memory_order_relaxed);
                            phase0_done_.store(0, std::memory_order_release);
                            phase1_cursor_.store(0, std::memory_order_release);
                            phase1_done_.store(0, std::memory_order_release);
                            phase2_cursor_.store(0, std::memory_order_release);
                            phase2_done_.store(0, std::memory_order_release);
                            const uint64_t next_ep = job_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1ULL;
                            seen = next_ep;
                            execute_job_slice(0);
                            while (phase2_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
                                _mm_pause();
#endif
                            }
                            __atomic_store_n(&out_s->has_output, 1u, __ATOMIC_RELEASE);
                            __atomic_store_n(&out_s->done_seq, seq, __ATOMIC_RELEASE);
                        }
                        ++fast_next_seq_;
                        cur = job_epoch_.load(std::memory_order_acquire);
                        continue;
                    }
                }
            }
            if (idle_spins < 2000000u) {
                ++idle_spins;
#if defined(__AVX2__) || defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(25));
            }
            cur = job_epoch_.load(std::memory_order_acquire);
        }
        if (stop_flag_.load(std::memory_order_acquire)) return;
        idle_spins = 0;
        seen = cur;
        execute_job_slice(tid);
    }
}

void Dsv41Ddr4ColdEngine::execute_job_slice(int tid) {
    if (e8_rans4_mode_) {
        execute_job_slice_e8_rans4(tid);
        return;
    }
    // Phase 0: Parallel 26-core output zeroing + optional FP16/INT8->FP32 conversion (0 main-thread stall!)
    if (job_y_out_ != nullptr || job_y_out_bf16_ != nullptr) {
        const size_t total_out = size_t(job_M_) * size_t(kHidden);
        const size_t z_beg = (total_out * size_t(tid)) / size_t(num_threads_);
        const size_t z_end = (total_out * size_t(tid + 1)) / size_t(num_threads_);
        if (z_end > z_beg) {
            if (job_y_out_ != nullptr) {
                std::memset(job_y_out_ + z_beg, 0, (z_end - z_beg) * sizeof(float));
            }
            if (job_y_out_bf16_ != nullptr) {
                std::memset(job_y_out_bf16_ + z_beg, 0, (z_end - z_beg) * sizeof(uint16_t));
            }
        }
    }
    if (job_input_mode_ != 0) {
        if (job_input_mode_ == 1) {
            const size_t total_elems = size_t(job_M_) * size_t(kHidden);
            const size_t chunks8 = total_elems / 8u;
            const size_t c_beg = (chunks8 * size_t(tid)) / size_t(num_threads_);
            const size_t c_end = (chunks8 * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t c = c_beg; c < c_end; ++c) {
#if defined(__AVX2__) && defined(__F16C__)
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job_x_rot_f16_ + c * 8u));
                _mm256_storeu_ps(x_conv_f32_.data() + c * 8u, _mm256_cvtph_ps(h8));
#else
                for (size_t j = 0; j < 8u; ++j) {
                    x_conv_f32_[c * 8u + j] = fp16_to_f32(job_x_rot_f16_[c * 8u + j]);
                }
#endif
            }
        } else {
            // INT8 + per-128-element FP16 scale (kHidden / 128 = 40 blocks per row)
            constexpr size_t kBlksPerRow = size_t(kHidden / 128);
            const size_t total_blks = size_t(job_M_) * kBlksPerRow;
            const size_t b_beg = (total_blks * size_t(tid)) / size_t(num_threads_);
            const size_t b_end = (total_blks * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t b = b_beg; b < b_end; ++b) {
                const float sc = fast_f16_to_f32(job_x_scales_f16_[b]);
                const int8_t* src = job_x_rot_i8_ + b * 128u;
                float* dst = x_conv_f32_.data() + b * 128u;
#if defined(__AVX2__)
                const __m256 vsc = _mm256_set1_ps(sc);
                for (size_t k = 0; k < 128u; k += 8u) {
                    const __m128i i8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + k));
                    const __m256i i32_8 = _mm256_cvtepi8_epi32(i8_8);
                    const __m256 f8 = _mm256_mul_ps(_mm256_cvtepi32_ps(i32_8), vsc);
                    _mm256_storeu_ps(dst + k, f8);
                }
#else
                for (size_t k = 0; k < 128u; ++k) dst[k] = float(src[k]) * sc;
#endif
            }
        }
    }
    if (job_input_mode_ != 0 || job_y_out_ != nullptr) {
        phase0_done_.fetch_add(1, std::memory_order_acq_rel);
        while (phase0_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
            _mm_pause();
#endif
        }
    }

    const auto& signs_i = signs_i_[size_t(job_layer_)];

    // Phase 1: Single-weight-pass CSR WHT128-HLUT4 Gate + Up + Clamped SwiGLU10 with dynamic work stealing.
    // Streams each touched expert's W_gate & W_up ONCE across up to BM=64 rows in L1D-resident YMM accumulators!
    constexpr int kGuTiles = kInterTiles;   // 72 tiles (2304 / 32)
    constexpr int kGuKt    = kHiddenTiles;  // 160 tiles (5120 / 32)
    constexpr int kBm      = 64;
    const int total_gu_work = job_num_groups_ * kGuTiles;

    alignas(32) float gate_b[kBm][32];
    alignas(32) float up_b[kBm][32];
    const float* x_ptrs[kBm];
    const int gu_step = (total_gu_work <= 256) ? 1 : 4;
    while (true) {
        const int w0 = phase1_cursor_.fetch_add(gu_step, std::memory_order_relaxed);
        if (w0 >= total_gu_work) break;
        const int w1 = std::min(total_gu_work, w0 + gu_step);
        for (int w = w0; w < w1; ++w) {
            const int g  = w / kGuTiles;
            const int nt = w % kGuTiles;
            const auto& grp = job_groups_[size_t(g)];
            const auto ep = expert_ptrs(job_layer_, grp.local_slot);
            const Hlut4Tile32x32* gate_row = ep.w1 + size_t(nt) * size_t(kGuKt);
            const Hlut4Tile32x32* up_row   = ep.w3 + size_t(nt) * size_t(kGuKt);

            for (int c0 = 0; c0 < grp.count; c0 += kBm) {
                const int B = std::min(kBm, grp.count - c0);
                for (int b = 0; b < B; ++b) {
                    x_ptrs[b] = job_x_rot_f32_ + size_t(grp.rows[c0 + b]) * size_t(kHidden);
                }
                avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, gate_row, levels8_, kGuKt, gate_b);
                avx2_hlut4_gemm_1ntile_csr(x_ptrs, B, up_row,   levels8_, kGuKt, up_b);
                for (int b = 0; b < B; ++b) {
                    float* z_dst = z_rot_buf_.data() +
                                   size_t(grp.z_off + c0 + b) * size_t(kInter) +
                                   size_t(nt) * 32u;
                    for (int r = 0; r < 32; ++r) {
                        z_dst[r] = dsv41_swiglu_scalar(gate_b[b][r], up_b[b][r]);
                    }
                }
            }
        }
    }

    // Barrier 1a -> Parallel WHT128 rotation on intermediate z rows (18 blocks of 128 per row).
    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    constexpr int kWhtBlocksI = kInter / 128;  // 18 blocks
    const auto& last_grp = job_groups_[size_t(job_num_groups_ - 1)];
    const int total_z_rows = last_grp.z_off + last_grp.count;
    const int total_wht_blocks = total_z_rows * kWhtBlocksI;
    for (int bi = tid; bi < total_wht_blocks; bi += num_threads_) {
        const int zr  = bi / kWhtBlocksI;
        const int blk = bi % kWhtBlocksI;
        wht128_block(z_rot_buf_.data() + size_t(zr) * size_t(kInter) + size_t(blk) * 128u,
                     &signs_i[size_t(blk) * 2u]);
    }

    // Barrier 1b -> Phase 2: Disjoint-output-tile Down GEMM with dynamic work stealing (0 races, 1 pass/expert).
    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < 2 * num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    constexpr int kDnTiles = kHiddenTiles;  // 160 tiles (5120 / 32)
    constexpr int kDnKt    = kInterTiles;   // 72 tiles (2304 / 32)
    alignas(32) float dn_b[kBm][32];
    const float* z_ptrs[kBm];
    const int dn_step = (job_num_groups_ <= 8) ? 1 : 2;
    while (true) {
        const int nt0 = phase2_cursor_.fetch_add(dn_step, std::memory_order_relaxed);
        if (nt0 >= kDnTiles) break;
        const int nt1 = std::min(kDnTiles, nt0 + dn_step);
        for (int g = 0; g < job_num_groups_; ++g) {
            const auto& grp = job_groups_[size_t(g)];
            const auto ep = expert_ptrs(job_layer_, grp.local_slot);
            for (int nt = nt0; nt < nt1; ++nt) {
                const Hlut4Tile32x32* dn_row = ep.w2 + size_t(nt) * size_t(kDnKt);
                for (int c0 = 0; c0 < grp.count; c0 += kBm) {
                    const int B = std::min(kBm, grp.count - c0);
                    for (int b = 0; b < B; ++b) {
                        z_ptrs[b] = z_rot_buf_.data() + size_t(grp.z_off + c0 + b) * size_t(kInter);
                    }
                    avx2_hlut4_gemm_1ntile_csr(z_ptrs, B, dn_row, levels8_, kDnKt, dn_b);
                    for (int b = 0; b < B; ++b) {
                        const float wt = grp.weights[c0 + b];
                        float* dst = job_y_out_ + size_t(grp.rows[c0 + b]) * size_t(kHidden) + size_t(nt) * 32u;
                        for (int r = 0; r < 32; ++r) dst[r] += wt * dn_b[b][r];
                    }
                }
            }
        }
    }

    if (phase2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == num_threads_) {
        phase2_end_ns_.store(now_ns(), std::memory_order_release);
    }
}

void Dsv41Ddr4ColdEngine::execute_job_slice_e8_rans4(int tid) {
    // Phase 0: Parallel output zeroing + input BF16/FP16/INT8 -> FP32 conversion (ZERO WHT128!)
    if (job_y_out_ != nullptr || job_y_out_bf16_ != nullptr) {
        const size_t total_out = size_t(job_M_) * size_t(kHidden);
        const size_t z_beg = (total_out * size_t(tid)) / size_t(num_threads_);
        const size_t z_end = (total_out * size_t(tid + 1)) / size_t(num_threads_);
        if (z_end > z_beg) {
            if (job_y_out_ != nullptr) {
                std::memset(job_y_out_ + z_beg, 0, (z_end - z_beg) * sizeof(float));
            }
            if (job_y_out_bf16_ != nullptr) {
                std::memset(job_y_out_bf16_ + z_beg, 0, (z_end - z_beg) * sizeof(uint16_t));
            }
        }
    }
    if (job_input_mode_ != 0) {
        if (job_input_mode_ == 3) {
            if (job_use_uniq_rows_) {
                const int nu = int(job_uniq_rows_.size());
                for (int ui = tid; ui < nu; ui += num_threads_) {
                    const int m = job_uniq_rows_[size_t(ui)];
                    const uint16_t* src = job_x_rot_f16_ + size_t(m) * size_t(kHidden);
                    float* dst = x_conv_f32_.data() + size_t(m) * size_t(kHidden);
#if defined(__AVX2__)
                    for (size_t c = 0; c < size_t(kHidden); c += 8u) {
                        _mm256_storeu_ps(dst + c, load8_bf16_avx2(src + c));
                    }
#else
                    for (size_t c = 0; c < size_t(kHidden); ++c) dst[c] = bf16_to_f32_scalar(src[c]);
#endif
                }
            } else {
                const size_t total_elems = size_t(job_M_) * size_t(kHidden);
                const size_t chunks8 = total_elems / 8u;
                const size_t c_beg = (chunks8 * size_t(tid)) / size_t(num_threads_);
                const size_t c_end = (chunks8 * size_t(tid + 1)) / size_t(num_threads_);
                for (size_t c = c_beg; c < c_end; ++c) {
#if defined(__AVX2__)
                    _mm256_storeu_ps(x_conv_f32_.data() + c * 8u, load8_bf16_avx2(job_x_rot_f16_ + c * 8u));
#else
                    for (size_t j = 0; j < 8u; ++j) x_conv_f32_[c * 8u + j] = bf16_to_f32_scalar(job_x_rot_f16_[c * 8u + j]);
#endif
                }
            }
        } else if (job_input_mode_ == 1) {
            const size_t total_elems = size_t(job_M_) * size_t(kHidden);
            const size_t chunks8 = total_elems / 8u;
            const size_t c_beg = (chunks8 * size_t(tid)) / size_t(num_threads_);
            const size_t c_end = (chunks8 * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t c = c_beg; c < c_end; ++c) {
#if defined(__AVX2__) && defined(__F16C__)
                const __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(job_x_rot_f16_ + c * 8u));
                _mm256_storeu_ps(x_conv_f32_.data() + c * 8u, _mm256_cvtph_ps(h8));
#else
                for (size_t j = 0; j < 8u; ++j) x_conv_f32_[c * 8u + j] = fp16_to_f32(job_x_rot_f16_[c * 8u + j]);
#endif
            }
        } else {
            constexpr size_t kBlksPerRow = size_t(kHidden / 128);
            const size_t total_blks = size_t(job_M_) * kBlksPerRow;
            const size_t b_beg = (total_blks * size_t(tid)) / size_t(num_threads_);
            const size_t b_end = (total_blks * size_t(tid + 1)) / size_t(num_threads_);
            for (size_t b = b_beg; b < b_end; ++b) {
                const float sc = fast_f16_to_f32(job_x_scales_f16_[b]);
                const int8_t* src = job_x_rot_i8_ + b * 128u;
                float* dst = x_conv_f32_.data() + b * 128u;
#if defined(__AVX2__)
                const __m256 vsc = _mm256_set1_ps(sc);
                for (size_t k = 0; k < 128u; k += 8u) {
                    const __m128i i8_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + k));
                    const __m256 f8 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(i8_8)), vsc);
                    _mm256_storeu_ps(dst + k, f8);
                }
#else
                for (size_t k = 0; k < 128u; ++k) dst[k] = float(src[k]) * sc;
#endif
            }
        }
    }
    phase0_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase0_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    const auto& layer = e8_layers_[size_t(job_layer_)];
    const auto& last_grp = job_groups_[size_t(job_num_groups_ - 1)];
    const int total_z_rows = last_grp.z_off + last_grp.count;
    // Prefill (job_num_groups_ >= num_threads_) keeps per-thread my_xt 100% L2-resident (0 21 MiB DDR4 bounce!).
    const bool use_precomp_xt = (job_num_groups_ < num_threads_ && total_z_rows <= kMaxPrecompXtildeRows);

    // Helper: compute x_tilde[0..K) = x * col_rms ONCE for one token row (0 coset blk_sum8 needed in d8_words!)
    auto prep_one_x_tilde = [](
        const uint16_t* col_rms,
        const float* xb,
        int K,
        float* xt) noexcept
    {
#if defined(__AVX2__)
        for (int c = 0; c < K; c += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xb + c), load8_bf16_avx2(col_rms + c));
            _mm256_storeu_ps(xt + c, v);
        }
#else
        for (int c = 0; c < K; ++c) {
            xt[c] = xb[c] * bf16_to_f32_scalar(col_rms[c]);
        }
#endif
    };

    // Phase 0b: Vectorized 3-register AVX2 precompute x_alpha_w1/w3 (ONLY touched unique rows when prefill!)
    const int xa_iter_end = job_use_uniq_rows_ ? int(job_uniq_rows_.size()) : job_M_;
    for (int ui = tid; ui < xa_iter_end; ui += num_threads_) {
        const int m = job_use_uniq_rows_ ? job_uniq_rows_[size_t(ui)] : ui;
        const float* xr = job_x_rot_f32_ + size_t(m) * size_t(kHidden);
        const float* u1 = layer.u_w1_f32.data();
        const float* u3 = layer.u_w3_f32.data();
#if defined(__AVX2__)
        __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
        __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();
        for (int c = 0; c < kHidden; ++c) {
            const __m256 xv = _mm256_set1_ps(xr[c]);
            const float* p1 = u1 + size_t(c) * 24ULL;
            const float* p3 = u3 + size_t(c) * 24ULL;
            a10 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 +  0), xv, a10);
            a11 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 +  8), xv, a11);
            a12 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + 16), xv, a12);
            a30 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 +  0), xv, a30);
            a31 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 +  8), xv, a31);
            a32 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + 16), xv, a32);
        }
        _mm256_storeu_ps(e8_x_alpha_w1_.data() + size_t(m) * 24ULL +  0, a10);
        _mm256_storeu_ps(e8_x_alpha_w1_.data() + size_t(m) * 24ULL +  8, a11);
        _mm256_storeu_ps(e8_x_alpha_w1_.data() + size_t(m) * 24ULL + 16, a12);
        _mm256_storeu_ps(e8_x_alpha_w3_.data() + size_t(m) * 24ULL +  0, a30);
        _mm256_storeu_ps(e8_x_alpha_w3_.data() + size_t(m) * 24ULL +  8, a31);
        _mm256_storeu_ps(e8_x_alpha_w3_.data() + size_t(m) * 24ULL + 16, a32);
#else
        for (int k = 0; k < 24; ++k) {
            float a1 = 0.0f, a3 = 0.0f;
            for (int c = 0; c < kHidden; ++c) {
                const float xv = xr[c];
                a1 += u1[size_t(c) * 24ULL + size_t(k)] * xv;
                a3 += u3[size_t(c) * 24ULL + size_t(k)] * xv;
            }
            e8_x_alpha_w1_[size_t(m) * 24ULL + size_t(k)] = a1;
            e8_x_alpha_w3_[size_t(m) * 24ULL + size_t(k)] = a3;
        }
#endif
    }
    if (use_precomp_xt) {
        for (int zr = tid; zr < total_z_rows; zr += num_threads_) {
            int g_idx = 0;
            for (int g = 0; g < job_num_groups_; ++g) {
                if (zr >= job_groups_[size_t(g)].z_off && zr < job_groups_[size_t(g)].z_off + job_groups_[size_t(g)].count) {
                    g_idx = g;
                    break;
                }
            }
            const auto& grp = job_groups_[size_t(g_idx)];
            const int row = grp.rows[zr - grp.z_off];
            const float* xr = job_x_rot_f32_ + size_t(row) * size_t(kHidden);
            const uint8_t* eb = layer.expert_blob(grp.local_slot);
            const auto* rms1 = reinterpret_cast<const uint16_t*>(eb + kE8OffW1 + kE8GuOffColRms);
            const auto* rms3 = reinterpret_cast<const uint16_t*>(eb + kE8OffW3 + kE8GuOffColRms);
            prep_one_x_tilde(rms1, xr, kHidden, e8_xt_w1_.data() + size_t(zr) * size_t(kHidden));
            prep_one_x_tilde(rms3, xr, kHidden, e8_xt_w3_.data() + size_t(zr) * size_t(kHidden));
        }
    } else if (tid == 0) {
        e8_p1_tasks_.clear();
        for (int g = 0; g < job_num_groups_; ++g) {
            const int cnt = job_groups_[size_t(g)].count;
            for (int c0 = 0; c0 < cnt; c0 += kBmE8Prefill) {
                e8_p1_tasks_.push_back(E8PrefillTask{g, c0, std::min(kBmE8Prefill, cnt - c0)});
            }
        }
    }
    phase0_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase0_done_.load(std::memory_order_acquire) < 2 * num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    // Zero-rANS, 100% Bit-Exact Branchless CA-21S d8_words AVX2+FMA 32-Row-Tile GEMM:
    //   - B == 1..8  : Zero-transpose row-wise AVX2+FMA decode kernel (1 popcnt + srlv + branchless bias table!)
    //   - B == 9..64 : BM=64 Tile-Once Outer-Product Microkernel (4 KiB L1D w_t[32][32], 16 MiB CCD L3 friendly!)
    auto eval_unpacked_e8_tile32 = [](
        const E8Rans4Ddr4Layer& lyr,
        int proj_id,
        int local_slot,
        int r_beg,
        const float* const* xt_ptrs,
        const float* const* lowrank_ptrs,
        int B,
        float out_tile[][32]) noexcept
    {
        const bool right_basis = (proj_id != 2);
        const int K = right_basis ? kHidden : kInter;
        const int n_blks = K / 32;
        const size_t row_w_stride  = size_t(K / 8);
        const size_t row_sc_stride = size_t(n_blks);

        const auto& meta = lyr.experts[size_t(local_slot)];
        const uint8_t* eb = lyr.arena_base + meta.arena_off_bytes;
        const uint8_t* pbase = eb + ((proj_id == 0) ? kE8OffW1 : (proj_id == 1 ? kE8OffW3 : kE8OffW2));
        const auto* d8_base   = reinterpret_cast<const uint32_t*>(pbase + kE8ProjOffD8);
        const auto* sc_base   = pbase + kE8ProjOffScales;
        const auto* rmax_base = reinterpret_cast<const float*>(pbase + kE8ProjOffRowMax);
        const auto* ooff_base = reinterpret_cast<const uint32_t*>(pbase + (right_basis ? kE8GuOffOutOff : kE8DnOffOutOff));
        const auto* out_items = reinterpret_cast<const uint16_t*>(
            eb + ((proj_id == 0) ? meta.w1_out_off_bytes : (proj_id == 1 ? meta.w3_out_off_bytes : meta.w2_out_off_bytes)));
        const uint16_t* cc_base = right_basis
            ? (reinterpret_cast<const uint16_t*>(eb + ((proj_id == 0) ? kE8OffC1 : kE8OffC3)) + size_t(r_beg) * 24ULL)
            : nullptr;
        const float* u_base = right_basis
            ? nullptr
            : (lyr.u_w2_f32.data() + size_t(r_beg) * 24ULL);

#if defined(__AVX2__)
        const __m256i v_sh  = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        const __m256i v_m15 = _mm256_set1_epi32(0x0F);
        alignas(32) static constexpr float kBias2[2][8] = {
            {-8.0f, -8.0f, -8.0f, -8.0f, -8.0f, -8.0f, -8.0f, -8.0f},
            {-7.5f, -7.5f, -7.5f, -7.5f, -7.5f, -7.5f, -7.5f, -7.5f},
        };
        auto decode_d8_avx2 = [&](uint32_t w) noexcept -> __m256 {
            const uint32_t p7 = uint32_t(__builtin_popcount(w & 0x01111111u)) & 1u;
            const uint32_t n7 = (((w >> 28u) & 7u) << 1u) | p7;
            const uint32_t wf = (w & 0x0FFFFFFFu) | (n7 << 28u);
            const __m256i nibs = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(int(wf)), v_sh), v_m15);
            return _mm256_add_ps(_mm256_cvtepi32_ps(nibs), _mm256_load_ps(kBias2[w >> 31u]));
        };

        if (B >= 9) {
            std::memset(out_tile, 0, size_t(B) * 32u * sizeof(float));
            alignas(32) float w_t[32][32];

            const uint32_t* d8_rows[32];
            const uint8_t*  sc_rows[32];
            float rmax_div255[32];
            uint32_t out_cur[32];
            uint32_t out_end[32];
            float sf_row[32];
            for (int rr = 0; rr < 32; ++rr) {
                const size_t rloc = size_t(r_beg + rr);
                d8_rows[rr]     = d8_base + rloc * row_w_stride;
                sc_rows[rr]     = sc_base + rloc * row_sc_stride;
                rmax_div255[rr] = rmax_base[rloc] * (1.0f / 255.0f);
                out_cur[rr]     = ooff_base[rloc];
                out_end[rr]     = ooff_base[rloc + 1u];
            }

            for (int blk = 0; blk < n_blks; ++blk) {
                const int c_hi = (blk + 1) * 32;
                const size_t w_off = size_t(blk) * 4u;

                for (int rb = 0; rb < 32; rb += 8) {
                    __m256 q0[8], q1[8], q2[8], q3[8];
                    for (int dr = 0; dr < 8; ++dr) {
                        const int rr = rb + dr;
                        if (blk + 1 < n_blks && (rr & 3) == 0) {
                            _mm_prefetch(reinterpret_cast<const char*>(d8_rows[rr] + w_off + 4u), _MM_HINT_T0);
                        }
                        const uint32_t* wp = d8_rows[rr] + w_off;
                        const float sf = float(sc_rows[rr][blk]) * rmax_div255[rr];
                        sf_row[rr] = sf;
                        const __m256 vsf = _mm256_set1_ps(sf);
                        q0[dr] = _mm256_mul_ps(decode_d8_avx2(wp[0]), vsf);
                        q1[dr] = _mm256_mul_ps(decode_d8_avx2(wp[1]), vsf);
                        q2[dr] = _mm256_mul_ps(decode_d8_avx2(wp[2]), vsf);
                        q3[dr] = _mm256_mul_ps(decode_d8_avx2(wp[3]), vsf);
                    }
                    transpose8x8_store_ps(q0[0], q0[1], q0[2], q0[3], q0[4], q0[5], q0[6], q0[7], &w_t[ 0][rb], 32);
                    transpose8x8_store_ps(q1[0], q1[1], q1[2], q1[3], q1[4], q1[5], q1[6], q1[7], &w_t[ 8][rb], 32);
                    transpose8x8_store_ps(q2[0], q2[1], q2[2], q2[3], q2[4], q2[5], q2[6], q2[7], &w_t[16][rb], 32);
                    transpose8x8_store_ps(q3[0], q3[1], q3[2], q3[3], q3[4], q3[5], q3[6], q3[7], &w_t[24][rb], 32);
                }

                for (int rr = 0; rr < 32; ++rr) {
                    uint32_t cur = out_cur[rr];
                    const uint32_t end = out_end[rr];
                    if (cur < end) {
                        const float sf = sf_row[rr];
                        while (cur < end) {
                            const uint32_t item = out_items[cur];
                            const int col = int(item & 0x1FFFu);
                            if (col >= c_hi) break;
                            const uint32_t code = item >> 13u;
                            const float delta = float((code < 4u) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
                            w_t[col & 31][rr] += delta * sf;
                            ++cur;
                        }
                        out_cur[rr] = cur;
                    }
                }

                const size_t xoff = size_t(blk) * 32u;
                int b = 0;
                for (; b + 2 < B; b += 3) {
                    const float* x0 = xt_ptrs[b + 0] + xoff;
                    const float* x1 = xt_ptrs[b + 1] + xoff;
                    const float* x2 = xt_ptrs[b + 2] + xoff;
                    __m256 a00 = _mm256_load_ps(&out_tile[b + 0][ 0]);
                    __m256 a01 = _mm256_load_ps(&out_tile[b + 0][ 8]);
                    __m256 a02 = _mm256_load_ps(&out_tile[b + 0][16]);
                    __m256 a03 = _mm256_load_ps(&out_tile[b + 0][24]);
                    __m256 a10 = _mm256_load_ps(&out_tile[b + 1][ 0]);
                    __m256 a11 = _mm256_load_ps(&out_tile[b + 1][ 8]);
                    __m256 a12 = _mm256_load_ps(&out_tile[b + 1][16]);
                    __m256 a13 = _mm256_load_ps(&out_tile[b + 1][24]);
                    __m256 a20 = _mm256_load_ps(&out_tile[b + 2][ 0]);
                    __m256 a21 = _mm256_load_ps(&out_tile[b + 2][ 8]);
                    __m256 a22 = _mm256_load_ps(&out_tile[b + 2][16]);
                    __m256 a23 = _mm256_load_ps(&out_tile[b + 2][24]);

                    for (int k = 0; k < 32; ++k) {
                        const float* wk = w_t[k];
                        const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                        const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                        const __m256 vx2 = _mm256_broadcast_ss(x2 + k);
                        __m256 w = _mm256_load_ps(wk +  0);
                        a00 = _mm256_fmadd_ps(vx0, w, a00);
                        a10 = _mm256_fmadd_ps(vx1, w, a10);
                        a20 = _mm256_fmadd_ps(vx2, w, a20);
                        w = _mm256_load_ps(wk +  8);
                        a01 = _mm256_fmadd_ps(vx0, w, a01);
                        a11 = _mm256_fmadd_ps(vx1, w, a11);
                        a21 = _mm256_fmadd_ps(vx2, w, a21);
                        w = _mm256_load_ps(wk + 16);
                        a02 = _mm256_fmadd_ps(vx0, w, a02);
                        a12 = _mm256_fmadd_ps(vx1, w, a12);
                        a22 = _mm256_fmadd_ps(vx2, w, a22);
                        w = _mm256_load_ps(wk + 24);
                        a03 = _mm256_fmadd_ps(vx0, w, a03);
                        a13 = _mm256_fmadd_ps(vx1, w, a13);
                        a23 = _mm256_fmadd_ps(vx2, w, a23);
                    }

                    _mm256_store_ps(&out_tile[b + 0][ 0], a00);
                    _mm256_store_ps(&out_tile[b + 0][ 8], a01);
                    _mm256_store_ps(&out_tile[b + 0][16], a02);
                    _mm256_store_ps(&out_tile[b + 0][24], a03);
                    _mm256_store_ps(&out_tile[b + 1][ 0], a10);
                    _mm256_store_ps(&out_tile[b + 1][ 8], a11);
                    _mm256_store_ps(&out_tile[b + 1][16], a12);
                    _mm256_store_ps(&out_tile[b + 1][24], a13);
                    _mm256_store_ps(&out_tile[b + 2][ 0], a20);
                    _mm256_store_ps(&out_tile[b + 2][ 8], a21);
                    _mm256_store_ps(&out_tile[b + 2][16], a22);
                    _mm256_store_ps(&out_tile[b + 2][24], a23);
                }
                if (b + 1 < B) {
                    const float* x0 = xt_ptrs[b + 0] + xoff;
                    const float* x1 = xt_ptrs[b + 1] + xoff;
                    __m256 a00 = _mm256_load_ps(&out_tile[b + 0][ 0]);
                    __m256 a01 = _mm256_load_ps(&out_tile[b + 0][ 8]);
                    __m256 a02 = _mm256_load_ps(&out_tile[b + 0][16]);
                    __m256 a03 = _mm256_load_ps(&out_tile[b + 0][24]);
                    __m256 a10 = _mm256_load_ps(&out_tile[b + 1][ 0]);
                    __m256 a11 = _mm256_load_ps(&out_tile[b + 1][ 8]);
                    __m256 a12 = _mm256_load_ps(&out_tile[b + 1][16]);
                    __m256 a13 = _mm256_load_ps(&out_tile[b + 1][24]);
                    for (int k = 0; k < 32; ++k) {
                        const float* wk = w_t[k];
                        const __m256 w0 = _mm256_load_ps(wk +  0);
                        const __m256 w1 = _mm256_load_ps(wk +  8);
                        const __m256 w2 = _mm256_load_ps(wk + 16);
                        const __m256 w3 = _mm256_load_ps(wk + 24);
                        const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                        a00 = _mm256_fmadd_ps(vx0, w0, a00);
                        a01 = _mm256_fmadd_ps(vx0, w1, a01);
                        a02 = _mm256_fmadd_ps(vx0, w2, a02);
                        a03 = _mm256_fmadd_ps(vx0, w3, a03);
                        const __m256 vx1 = _mm256_broadcast_ss(x1 + k);
                        a10 = _mm256_fmadd_ps(vx1, w0, a10);
                        a11 = _mm256_fmadd_ps(vx1, w1, a11);
                        a12 = _mm256_fmadd_ps(vx1, w2, a12);
                        a13 = _mm256_fmadd_ps(vx1, w3, a13);
                    }
                    _mm256_store_ps(&out_tile[b + 0][ 0], a00);
                    _mm256_store_ps(&out_tile[b + 0][ 8], a01);
                    _mm256_store_ps(&out_tile[b + 0][16], a02);
                    _mm256_store_ps(&out_tile[b + 0][24], a03);
                    _mm256_store_ps(&out_tile[b + 1][ 0], a10);
                    _mm256_store_ps(&out_tile[b + 1][ 8], a11);
                    _mm256_store_ps(&out_tile[b + 1][16], a12);
                    _mm256_store_ps(&out_tile[b + 1][24], a13);
                    b += 2;
                }
                if (b < B) {
                    const float* x0 = xt_ptrs[b] + xoff;
                    __m256 a00 = _mm256_load_ps(&out_tile[b][ 0]);
                    __m256 a01 = _mm256_load_ps(&out_tile[b][ 8]);
                    __m256 a02 = _mm256_load_ps(&out_tile[b][16]);
                    __m256 a03 = _mm256_load_ps(&out_tile[b][24]);
                    for (int k = 0; k < 32; ++k) {
                        const float* wk = w_t[k];
                        const __m256 vx0 = _mm256_broadcast_ss(x0 + k);
                        a00 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  0), a00);
                        a01 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk +  8), a01);
                        a02 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 16), a02);
                        a03 = _mm256_fmadd_ps(vx0, _mm256_load_ps(wk + 24), a03);
                    }
                    _mm256_store_ps(&out_tile[b][ 0], a00);
                    _mm256_store_ps(&out_tile[b][ 8], a01);
                    _mm256_store_ps(&out_tile[b][16], a02);
                    _mm256_store_ps(&out_tile[b][24], a03);
                }
            }

            for (int rr = 0; rr < 32; ++rr) {
                __m256 r0, r1, r2;
                if (right_basis) {
                    const uint16_t* cr = cc_base + size_t(rr) * 24ULL;
                    r0 = load8_bf16_avx2(cr +  0);
                    r1 = load8_bf16_avx2(cr +  8);
                    r2 = load8_bf16_avx2(cr + 16);
                } else {
                    const float* ur = u_base + size_t(rr) * 24ULL;
                    r0 = _mm256_loadu_ps(ur +  0);
                    r1 = _mm256_loadu_ps(ur +  8);
                    r2 = _mm256_loadu_ps(ur + 16);
                }
                for (int b = 0; b < B; ++b) {
                    const float* lr = lowrank_ptrs[b];
                    __m256 ca = _mm256_mul_ps(r0, _mm256_loadu_ps(lr +  0));
                    ca = _mm256_fmadd_ps(r1, _mm256_loadu_ps(lr +  8), ca);
                    ca = _mm256_fmadd_ps(r2, _mm256_loadu_ps(lr + 16), ca);
                    out_tile[b][rr] += hsum256_ps(ca);
                }
            }
            return;
        }
#endif

        for (int rr = 0; rr < 32; ++rr) {
            const size_t rloc = size_t(r_beg + rr);
            const uint32_t* d8_row = d8_base + rloc * row_w_stride;
            const uint8_t*  sc_row = sc_base + rloc * row_sc_stride;
            const float rmax_div255 = rmax_base[rloc] * (1.0f / 255.0f);
            const uint32_t ob = ooff_base[rloc];
            const uint32_t oe = ooff_base[rloc + 1u];

#if defined(__AVX2__)
            if (rr + 1 < 32) {
                _mm_prefetch(reinterpret_cast<const char*>(d8_row + row_w_stride), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(d8_row + row_w_stride + 16), _MM_HINT_T0);
            }
            if (B == 1) {
                const float* xb0 = xt_ptrs[0];
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int blk = 0; blk < n_blks; ++blk) {
                    const uint32_t* wp = d8_row + size_t(blk) * 4u;
                    const __m256 w0 = decode_d8_avx2(wp[0]);
                    const __m256 w1 = decode_d8_avx2(wp[1]);
                    const __m256 w2 = decode_d8_avx2(wp[2]);
                    const __m256 w3 = decode_d8_avx2(wp[3]);
                    const __m256 vsf = _mm256_set1_ps(float(sc_row[blk]) * rmax_div255);
                    const float* xk = xb0 + size_t(blk) * 32u;
                    __m256 d0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xk +  0));
                    __m256 d1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xk +  8));
                    d0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk + 16), d0);
                    d1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), d1);
                    acc0 = _mm256_fmadd_ps(d0, vsf, acc0);
                    acc1 = _mm256_fmadd_ps(d1, vsf, acc1);
                }
                float scalar0 = 0.0f;
                for (uint32_t oi = ob; oi < oe; ++oi) {
                    const uint32_t item = out_items[oi];
                    const int col = int(item & 0x1FFFu);
                    const uint32_t code = item >> 13u;
                    const float delta = float((code < 4u) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
                    scalar0 += (delta * (float(sc_row[col >> 5]) * rmax_div255)) * xb0[col];
                }
                const float* lr0 = lowrank_ptrs[0];
                __m256 cacc;
                if (right_basis) {
                    const uint16_t* cr = cc_base + size_t(rr) * 24ULL;
                    cacc = _mm256_mul_ps(load8_bf16_avx2(cr +  0), _mm256_loadu_ps(lr0 +  0));
                    cacc = _mm256_fmadd_ps(load8_bf16_avx2(cr +  8), _mm256_loadu_ps(lr0 +  8), cacc);
                    cacc = _mm256_fmadd_ps(load8_bf16_avx2(cr + 16), _mm256_loadu_ps(lr0 + 16), cacc);
                } else {
                    const float* ur = u_base + size_t(rr) * 24ULL;
                    cacc = _mm256_mul_ps(_mm256_loadu_ps(ur +  0), _mm256_loadu_ps(lr0 +  0));
                    cacc = _mm256_fmadd_ps(_mm256_loadu_ps(ur +  8), _mm256_loadu_ps(lr0 +  8), cacc);
                    cacc = _mm256_fmadd_ps(_mm256_loadu_ps(ur + 16), _mm256_loadu_ps(lr0 + 16), cacc);
                }
                out_tile[0][rr] = hsum256_ps(_mm256_add_ps(acc0, acc1)) + scalar0 + hsum256_ps(cacc);
            } else {
                __m256 acc[8];
                float scalar[8];
                const __m256 vz = _mm256_setzero_ps();
                for (int b = 0; b < B; ++b) { acc[b] = vz; scalar[b] = 0.0f; }
                for (int blk = 0; blk < n_blks; ++blk) {
                    const uint32_t* wp = d8_row + size_t(blk) * 4u;
                    const __m256 w0 = decode_d8_avx2(wp[0]);
                    const __m256 w1 = decode_d8_avx2(wp[1]);
                    const __m256 w2 = decode_d8_avx2(wp[2]);
                    const __m256 w3 = decode_d8_avx2(wp[3]);
                    const __m256 vsf = _mm256_set1_ps(float(sc_row[blk]) * rmax_div255);
                    const size_t xoff = size_t(blk) * 32u;
                    for (int b = 0; b < B; ++b) {
                        const float* xk = xt_ptrs[b] + xoff;
                        __m256 d0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xk +  0));
                        __m256 d1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xk +  8));
                        d0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk + 16), d0);
                        d1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk + 24), d1);
                        acc[b] = _mm256_fmadd_ps(_mm256_add_ps(d0, d1), vsf, acc[b]);
                    }
                }
                for (uint32_t oi = ob; oi < oe; ++oi) {
                    const uint32_t item = out_items[oi];
                    const int col = int(item & 0x1FFFu);
                    const uint32_t code = item >> 13u;
                    const float delta = float((code < 4u) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
                    const float dw = delta * (float(sc_row[col >> 5]) * rmax_div255);
                    for (int b = 0; b < B; ++b) scalar[b] += dw * xt_ptrs[b][col];
                }
                if (right_basis) {
                    const uint16_t* cr = cc_base + size_t(rr) * 24ULL;
                    const __m256 r0 = load8_bf16_avx2(cr +  0);
                    const __m256 r1 = load8_bf16_avx2(cr +  8);
                    const __m256 r2 = load8_bf16_avx2(cr + 16);
                    for (int b = 0; b < B; ++b) {
                        const float* lr = lowrank_ptrs[b];
                        __m256 ca = _mm256_mul_ps(r0, _mm256_loadu_ps(lr +  0));
                        ca = _mm256_fmadd_ps(r1, _mm256_loadu_ps(lr +  8), ca);
                        ca = _mm256_fmadd_ps(r2, _mm256_loadu_ps(lr + 16), ca);
                        out_tile[b][rr] = hsum256_ps(acc[b]) + scalar[b] + hsum256_ps(ca);
                    }
                } else {
                    const float* ur = u_base + size_t(rr) * 24ULL;
                    const __m256 r0 = _mm256_loadu_ps(ur +  0);
                    const __m256 r1 = _mm256_loadu_ps(ur +  8);
                    const __m256 r2 = _mm256_loadu_ps(ur + 16);
                    for (int b = 0; b < B; ++b) {
                        const float* lr = lowrank_ptrs[b];
                        __m256 ca = _mm256_mul_ps(r0, _mm256_loadu_ps(lr +  0));
                        ca = _mm256_fmadd_ps(r1, _mm256_loadu_ps(lr +  8), ca);
                        ca = _mm256_fmadd_ps(r2, _mm256_loadu_ps(lr + 16), ca);
                        out_tile[b][rr] = hsum256_ps(acc[b]) + scalar[b] + hsum256_ps(ca);
                    }
                }
            }
#else
            float acc[kBmE8Prefill]{};
            for (int blk = 0; blk < n_blks; ++blk) {
                const float sf = float(sc_row[blk]) * rmax_div255;
                for (int sub = 0; sub < 4; ++sub) {
                    const uint32_t w = d8_row[size_t(blk) * 4u + size_t(sub)];
                    const float bias = (w & 0x80000000u) ? -7.5f : -8.0f;
                    const uint32_t p7 = uint32_t(__builtin_popcount(w & 0x01111111u)) & 1u;
                    const uint32_t n7 = (((w >> 28u) & 7u) << 1u) | p7;
                    float qv[8];
                    for (int k = 0; k < 7; ++k) qv[k] = (float((w >> (k * 4u)) & 0xFu) + bias) * sf;
                    qv[7] = (float(n7) + bias) * sf;
                    const size_t xoff = size_t(blk) * 32u + size_t(sub) * 8u;
                    for (int b = 0; b < B; ++b) {
                        const float* xk = xt_ptrs[b] + xoff;
                        float d = 0.0f;
                        for (int k = 0; k < 8; ++k) d += qv[k] * xk[k];
                        acc[b] += d;
                    }
                }
            }
            for (uint32_t oi = ob; oi < oe; ++oi) {
                const uint32_t item = out_items[oi];
                const int col = int(item & 0x1FFFu);
                const uint32_t code = item >> 13u;
                const float delta = float((code < 4u) ? (int(code) * 2 - 8) : (int(code) * 2 - 6));
                const float dw = delta * (float(sc_row[col >> 5]) * rmax_div255);
                for (int b = 0; b < B; ++b) acc[b] += dw * xt_ptrs[b][col];
            }
            for (int b = 0; b < B; ++b) {
                float core = 0.0f;
                for (int k = 0; k < 24; ++k) {
                    const float cval = right_basis ? bf16_to_f32_scalar(cc_base[size_t(rr) * 24ULL + size_t(k)])
                                                   : u_base[size_t(rr) * 24ULL + size_t(k)];
                    core += cval * lowrank_ptrs[b][k];
                }
                out_tile[b][rr] = acc[b] + core;
            }
#endif
        }
    };

    alignas(32) float g_out[kBmE8Prefill][32];
    alignas(32) float u_out[kBmE8Prefill][32];
    const float* xt1_ptrs[kBmE8Prefill];
    const float* xt3_ptrs[kBmE8Prefill];
    const float* xa1_ptrs[kBmE8Prefill];
    const float* xa3_ptrs[kBmE8Prefill];

    constexpr int kGuTiles = kInterTiles; // 72 tiles x 32 rows = 2304
    if (use_precomp_xt) {
        const int total_gu_work = job_num_groups_ * kGuTiles;
        const int gu_step = (total_gu_work <= 256) ? 1 : 4;
        while (true) {
            const int w0 = phase1_cursor_.fetch_add(gu_step, std::memory_order_relaxed);
            if (w0 >= total_gu_work) break;
            const int w1 = std::min(total_gu_work, w0 + gu_step);
            for (int w = w0; w < w1; ++w) {
                const int g  = w / kGuTiles;
                const int nt = w % kGuTiles;
                const int r0 = nt * 32;
                const auto& grp = job_groups_[size_t(g)];
                for (int c0 = 0; c0 < grp.count; c0 += kBmE8Prefill) {
                    const int B = std::min(kBmE8Prefill, grp.count - c0);
                    for (int b = 0; b < B; ++b) {
                        const int zr  = grp.z_off + c0 + b;
                        const int row = grp.rows[c0 + b];
                        xt1_ptrs[b] = e8_xt_w1_.data() + size_t(zr) * size_t(kHidden);
                        xt3_ptrs[b] = e8_xt_w3_.data() + size_t(zr) * size_t(kHidden);
                        xa1_ptrs[b] = e8_x_alpha_w1_.data() + size_t(row) * 24ULL;
                        xa3_ptrs[b] = e8_x_alpha_w3_.data() + size_t(row) * 24ULL;
                    }
                    eval_unpacked_e8_tile32(layer, 0, grp.local_slot, r0, xt1_ptrs, xa1_ptrs, B, g_out);
                    eval_unpacked_e8_tile32(layer, 1, grp.local_slot, r0, xt3_ptrs, xa3_ptrs, B, u_out);
                    for (int b = 0; b < B; ++b) {
                        float* z_dst = z_rot_buf_.data() + size_t(grp.z_off + c0 + b) * size_t(kInter) + size_t(r0);
                        for (int rr = 0; rr < 32; ++rr) {
                            z_dst[rr] = dsv41_swiglu_scalar(g_out[b][rr], u_out[b][rr]);
                        }
                    }
                }
            }
        }
    } else {
        float* my_xt = e8_thr_xt_.data() + size_t(tid) * size_t(kBmE8Prefill) * size_t(kHidden);
        const int n_tasks = int(e8_p1_tasks_.size());
        while (true) {
            const int ti = phase1_cursor_.fetch_add(1, std::memory_order_relaxed);
            if (ti >= n_tasks) break;
            const auto& tk = e8_p1_tasks_[size_t(ti)];
            const auto& grp = job_groups_[size_t(tk.g)];
            const int B = tk.B;
            const uint8_t* eb = layer.expert_blob(grp.local_slot);
            const auto* rms1 = reinterpret_cast<const uint16_t*>(eb + kE8OffW1 + kE8GuOffColRms);
            const auto* rms3 = reinterpret_cast<const uint16_t*>(eb + kE8OffW3 + kE8GuOffColRms);

            for (int b = 0; b < B; ++b) {
                const int row = grp.rows[tk.c0 + b];
                float* xt_b = my_xt + size_t(b) * size_t(kHidden);
                prep_one_x_tilde(rms1, job_x_rot_f32_ + size_t(row) * size_t(kHidden), kHidden, xt_b);
                xt1_ptrs[b] = xt_b;
                xa1_ptrs[b] = e8_x_alpha_w1_.data() + size_t(row) * 24ULL;
                xa3_ptrs[b] = e8_x_alpha_w3_.data() + size_t(row) * 24ULL;
            }
            for (int nt = 0; nt < kGuTiles; ++nt) {
                const int r0 = nt * 32;
                eval_unpacked_e8_tile32(layer, 0, grp.local_slot, r0, xt1_ptrs, xa1_ptrs, B, g_out);
                for (int b = 0; b < B; ++b) {
                    std::memcpy(z_rot_buf_.data() + size_t(grp.z_off + tk.c0 + b) * size_t(kInter) + size_t(r0),
                                g_out[b], 32u * sizeof(float));
                }
            }

            for (int b = 0; b < B; ++b) {
                const int row = grp.rows[tk.c0 + b];
                float* xt_b = my_xt + size_t(b) * size_t(kHidden);
                prep_one_x_tilde(rms3, job_x_rot_f32_ + size_t(row) * size_t(kHidden), kHidden, xt_b);
            }
            for (int nt = 0; nt < kGuTiles; ++nt) {
                const int r0 = nt * 32;
                eval_unpacked_e8_tile32(layer, 1, grp.local_slot, r0, xt1_ptrs, xa3_ptrs, B, u_out);
                for (int b = 0; b < B; ++b) {
                    float* z_dst = z_rot_buf_.data() + size_t(grp.z_off + tk.c0 + b) * size_t(kInter) + size_t(r0);
                    for (int rr = 0; rr < 32; ++rr) {
                        z_dst[rr] = dsv41_swiglu_scalar(z_dst[rr], u_out[b][rr]);
                    }
                }
            }
        }
    }

    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    // Phase 1b: Vectorized 3-register AVX2 precompute z_beta[zr, 24] AND fused in-place z_tilde
    for (int zr = tid; zr < total_z_rows; zr += num_threads_) {
        int slot = 0;
        for (int g = 0; g < job_num_groups_; ++g) {
            if (zr >= job_groups_[size_t(g)].z_off && zr < job_groups_[size_t(g)].z_off + job_groups_[size_t(g)].count) {
                slot = job_groups_[size_t(g)].local_slot;
                break;
            }
        }
        float* z_row = z_rot_buf_.data() + size_t(zr) * size_t(kInter);
        const uint8_t* eb = layer.expert_blob(slot);
        const auto* cc_base = reinterpret_cast<const uint16_t*>(eb + kE8OffC2);
        const auto* rms2    = reinterpret_cast<const uint16_t*>(eb + kE8OffW2 + kE8DnOffColRms);
        float* zb_dst = e8_z_beta_.data() + size_t(zr) * 24ULL;
#if defined(__AVX2__)
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps();
        for (int c = 0; c < kInter; ++c) {
            const __m256 zv = _mm256_set1_ps(z_row[c]);
            const uint16_t* cc = cc_base + size_t(c) * 24ULL;
            a0 = _mm256_fmadd_ps(load8_bf16_avx2(cc +  0), zv, a0);
            a1 = _mm256_fmadd_ps(load8_bf16_avx2(cc +  8), zv, a1);
            a2 = _mm256_fmadd_ps(load8_bf16_avx2(cc + 16), zv, a2);
        }
        _mm256_storeu_ps(zb_dst +  0, a0);
        _mm256_storeu_ps(zb_dst +  8, a1);
        _mm256_storeu_ps(zb_dst + 16, a2);
        for (int c = 0; c < kInter; c += 8) {
            _mm256_storeu_ps(z_row + c, _mm256_mul_ps(_mm256_loadu_ps(z_row + c), load8_bf16_avx2(rms2 + c)));
        }
#else
        for (int k = 0; k < 24; ++k) {
            float a = 0.0f;
            for (int c = 0; c < kInter; ++c) a += bf16_to_f32_scalar(cc_base[size_t(c) * 24ULL + size_t(k)]) * z_row[c];
            zb_dst[k] = a;
        }
        for (int c = 0; c < kInter; ++c) {
            z_row[c] *= bf16_to_f32_scalar(rms2[c]);
        }
#endif
    }

    phase1_done_.fetch_add(1, std::memory_order_acq_rel);
    while (phase1_done_.load(std::memory_order_acquire) < 2 * num_threads_) {
#if defined(__AVX2__) || defined(__x86_64__)
        _mm_pause();
#endif
    }

    // Phase 2: Disjoint 32-row-tile Down projection (160 tiles x 32 rows = 5120 -> ZERO write races!)
    constexpr int kDnTiles = kHiddenTiles; // 160
    const float* zt_ptrs[kBmE8Prefill];
    const float* zb_ptrs[kBmE8Prefill];
    const int dn_step = (job_num_groups_ <= 4) ? 1 : 2;

    while (true) {
        const int nt0 = phase2_cursor_.fetch_add(dn_step, std::memory_order_relaxed);
        if (nt0 >= kDnTiles) break;
        const int nt1 = std::min(kDnTiles, nt0 + dn_step);
        for (int g = 0; g < job_num_groups_; ++g) {
            const auto& grp = job_groups_[size_t(g)];
            const int slot = grp.local_slot;
            for (int c0 = 0; c0 < grp.count; c0 += kBmE8Prefill) {
                const int B = std::min(kBmE8Prefill, grp.count - c0);
                for (int b = 0; b < B; ++b) {
                    const int zr = grp.z_off + c0 + b;
                    zt_ptrs[b] = z_rot_buf_.data() + size_t(zr) * size_t(kInter);
                    zb_ptrs[b] = e8_z_beta_.data() + size_t(zr) * 24ULL;
                }
                for (int nt = nt0; nt < nt1; ++nt) {
                    const int r0 = nt * 32;
                    eval_unpacked_e8_tile32(layer, 2, slot, r0, zt_ptrs, zb_ptrs, B, g_out);
                    for (int b = 0; b < B; ++b) {
                        const float wt = grp.weights[c0 + b];
                        float* dst = job_y_out_ + size_t(grp.rows[c0 + b]) * size_t(kHidden) + size_t(r0);
                        for (int rr = 0; rr < 32; ++rr) {
                            const float val = dst[rr] + wt * g_out[b][rr];
                            dst[rr] = (val == 0.0f) ? 0.0f : val;
                        }
                    }
                }
            }
        }
        // Barrier-free disjoint-tile RNE FP32 -> BF16 mirror (columns [nt0*32, nt1*32) are 100% finalized!)
        if (job_y_out_bf16_ != nullptr && job_y_out_ != nullptr) {
            auto cvt_row_tiles = [&](int m) {
                const size_t row_base = size_t(m) * size_t(kHidden);
                for (int nt = nt0; nt < nt1; ++nt) {
                    const size_t off = row_base + size_t(nt) * 32u;
                    const float* src = job_y_out_ + off;
                    uint16_t* dst = job_y_out_bf16_ + off;
                    for (int rr = 0; rr < 32; ++rr) {
                        uint32_t bits = 0u;
                        std::memcpy(&bits, &src[rr], 4);
                        const uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
                        const uint16_t b16 = static_cast<uint16_t>(rounded >> 16);
                        dst[rr] = ((b16 & 0x7FFFu) == 0u) ? uint16_t(0u) : b16;
                    }
                }
            };
            if (job_use_uniq_rows_) {
                for (int32_t m : job_uniq_rows_) cvt_row_tiles(int(m));
            } else {
                for (int m = 0; m < job_M_; ++m) cvt_row_tiles(m);
            }
        }
    }

    if (phase2_done_.fetch_add(1, std::memory_order_acq_rel) + 1 == num_threads_) {
        phase2_end_ns_.store(now_ns(), std::memory_order_release);
    }
}

}  // namespace dsv41
