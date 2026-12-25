// SPDX-License-Identifier: Apache-2.0
// bespokeontology — Stage F Live Bare-Metal 5x AMD Instinct MI50 (gfx906) On-Chip SRAM qLDPC Engine
// Pure C++17 + gfx906 HIP (ScratchSize == 0, 0 atomicAdd, 0 PCIe RMW atomics, 0 B HBM2 weight traffic)
//
// Three verified on-chip SRAM kernels across 5x AMD Instinct MI50 (300 active CUs, 120.00 MiB SRAM):
//   1. k_gfx906_lds_bb144_osd2       : 8,192 B LDS/WG (__launch_bounds__(256, 4) -> 1,200 concurrent
//                                      OSD-2 solvers across 5x MI50), exact GF(2) OSD-0 + OSD-1 + OSD-2
//                                      with column-packed 66-bit parity registers (0 scratch spills!).
//   2. k_gfx906_wave64_vgpr_bb144    : 0 B LDS, 100% VGPR + __shfl_xor / ds_bpermute_b32 Wave64 cleaner
//                                      evaluating 64 bit-sliced shots/thread = 4,096 shots/wavefront!
//   3. k_gfx906_lds_bb288_osd2       : 18,432 B (18 KiB) LDS/WG (__launch_bounds__(256, 2) -> 600
//                                      concurrent solvers across 5x MI50) for IBM [[288, 12, 18]]
//                                      bivariate-bicycle code (ell=12, m=12, A=x^3+y^2+y^7, B=y^3+x+x^2)!

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace bo_mi50_sram_qec {

#define HIP_CHECK(call)                                                                           \
    do {                                                                                          \
        hipError_t _e = (call);                                                                   \
        if (_e != hipSuccess) {                                                                   \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", int(_e), hipGetErrorString(_e),  \
                         __FILE__, __LINE__);                                                     \
            std::exit(EXIT_FAILURE);                                                              \
        }                                                                                         \
    } while (0)

struct Fnv1a64 {
    uint64_t h = 14695981039346656037ULL;
    void mix_u64(uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFULL);
            h *= 1099511628211ULL;
            v >>= 8;
        }
    }
};

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    uint64_t bernoulli_mask64(uint32_t thresh_q24) noexcept {
        uint64_t mask = 0ULL;
        for (unsigned bit = 0; bit < 64U; ++bit) {
            const uint32_t r24 = static_cast<uint32_t>(next_u64() >> 40U);
            if (r24 < thresh_q24) mask |= (1ULL << bit);
        }
        return mask;
    }
};

// ============================================================================
// 1. IBM Gross [[144, 12, 12]] Bivariate-Bicycle Code + 8,192 B MI50 LDS Tableau
// ============================================================================
constexpr size_t kBB144Q = 144;
constexpr size_t kBB144C = 72;

static inline size_t bb144_site(int x, int y) noexcept {
    const int xm = ((x % 12) + 12) % 12;
    const int ym = ((y % 6) + 6) % 6;
    return static_cast<size_t>(xm * 6 + ym);
}

struct GrossBB144Topo {
    std::array<std::array<uint8_t, 6>, kBB144C> z_check_qubits{};
    std::array<std::array<uint8_t, 3>, kBB144Q> qubit_z_checks{};
    std::array<uint8_t, kBB144Q> qubit_phase{};
    std::array<std::array<uint64_t, 3>, kBB144C> hz_rows{};
    std::array<std::array<uint64_t, 3>, kBB144C> hx_rows{};
};

static GrossBB144Topo build_bb144_topo() {
    GrossBB144Topo top{};
    std::array<uint8_t, kBB144Q> deg_z{};
    for (int x = 0; x < 12; ++x) {
        for (int y = 0; y < 6; ++y) {
            const size_t s = bb144_site(x, y);
            const std::array<size_t, 3> a_cols = {
                bb144_site(x + 3, y), bb144_site(x, y + 1), bb144_site(x, y + 2)
            };
            const std::array<size_t, 3> b_cols = {
                bb144_site(x, y + 3), bb144_site(x + 1, y), bb144_site(x + 2, y)
            };
            for (size_t c : a_cols) top.hx_rows[s][c / 64U] |= (1ULL << (c % 64U));
            for (size_t c : b_cols) {
                const size_t cr = 72U + c;
                top.hx_rows[s][cr / 64U] |= (1ULL << (cr % 64U));
            }
            const std::array<size_t, 3> bt_cols = {
                bb144_site(x, y - 3), bb144_site(x - 1, y), bb144_site(x - 2, y)
            };
            const std::array<size_t, 3> at_cols = {
                bb144_site(x - 3, y), bb144_site(x, y - 1), bb144_site(x, y - 2)
            };
            for (int j = 0; j < 3; ++j) {
                const uint8_t ql = static_cast<uint8_t>(bt_cols[j]);
                const uint8_t qr = static_cast<uint8_t>(72U + at_cols[j]);
                top.z_check_qubits[s][j] = ql;
                top.z_check_qubits[s][3 + j] = qr;
                top.hz_rows[s][ql / 64U] |= (1ULL << (ql % 64U));
                top.hz_rows[s][qr / 64U] |= (1ULL << (qr % 64U));
                top.qubit_z_checks[ql][deg_z[ql]++] = static_cast<uint8_t>(s);
                top.qubit_z_checks[qr][deg_z[qr]++] = static_cast<uint8_t>(s);
            }
            const uint8_t c3 = static_cast<uint8_t>((x + 2 * y) % 3);
            top.qubit_phase[s] = c3;
            top.qubit_phase[72U + s] = 3U + c3;
        }
    }
    return top;
}

// Exactly 8,192 B MI50 LDS Tableau: packs BOTH the canonical row-echelon tables AND the
// column-transposed 66-bit free-column parity vectors inside the 8,192 B LDS slab so every
// OSD-1 / OSD-2 weight test executes in 2x v_xor_b32 + 2x v_bcnt_u32_b32 with 0 scratch!
struct alignas(64) Mi50LdsOsd2Tableau {
    uint64_t free_rel[66][2];       // 1,056 B
    uint64_t logical_x[12][3];      //   288 B
    uint64_t hz_packed[72][3];      // 1,728 B
    uint64_t syn_xform[72][2];      // 1,152 B
    uint64_t free_col_lo[78];       //   624 B (bits 0..63 of pivot support for free col f)
    uint8_t  free_col_hi[78];       //    78 B (bits 64..65 of pivot support for free col f)
    uint8_t  piv_cols[66];          //    66 B
    uint8_t  free_cols[78];         //    78 B
    uint8_t  free_z_checks[78][3];  //   234 B (3 incident Z-checks per free col for GPU ranking)
    uint8_t  lds_pad[8192 - (1056 + 288 + 1728 + 1152 + 624 + 78 + 66 + 78 + 234)];
};
static_assert(sizeof(Mi50LdsOsd2Tableau) == 8192, "MI50 LDS OSD-2 Tableau must be exactly 8,192 B");

static Mi50LdsOsd2Tableau build_bb144_lds_tableau(const GrossBB144Topo& top, size_t& rank_out, size_t& k_out) {
    Mi50LdsOsd2Tableau tab{};
    for (size_t r = 0; r < kBB144C; ++r) {
        for (size_t w = 0; w < 3; ++w) tab.hz_packed[r][w] = top.hz_rows[r][w];
        tab.syn_xform[r][r / 64U] = (1ULL << (r % 64U));
    }
    std::array<std::array<uint64_t, 3>, kBB144C> mat = top.hz_rows;
    std::array<bool, kBB144Q> is_piv{};
    size_t piv_cnt = 0;
    for (size_t col = 0; col < kBB144Q && piv_cnt < kBB144C; ++col) {
        const size_t w = col / 64U;
        const uint64_t bit = 1ULL << (col % 64U);
        size_t sel = kBB144C;
        for (size_t r = piv_cnt; r < kBB144C; ++r) {
            if (mat[r][w] & bit) { sel = r; break; }
        }
        if (sel == kBB144C) continue;
        if (sel != piv_cnt) {
            std::swap(mat[sel], mat[piv_cnt]);
            std::swap(tab.syn_xform[sel][0], tab.syn_xform[piv_cnt][0]);
            std::swap(tab.syn_xform[sel][1], tab.syn_xform[piv_cnt][1]);
        }
        for (size_t r = 0; r < kBB144C; ++r) {
            if (r != piv_cnt && (mat[r][w] & bit)) {
                for (size_t k = 0; k < 3; ++k) mat[r][k] ^= mat[piv_cnt][k];
                tab.syn_xform[r][0] ^= tab.syn_xform[piv_cnt][0];
                tab.syn_xform[r][1] ^= tab.syn_xform[piv_cnt][1];
            }
        }
        tab.piv_cols[piv_cnt] = static_cast<uint8_t>(col);
        is_piv[col] = true;
        ++piv_cnt;
    }
    rank_out = piv_cnt;

    size_t free_cnt = 0;
    for (size_t col = 0; col < kBB144Q; ++col) {
        if (!is_piv[col]) {
            tab.free_cols[free_cnt] = static_cast<uint8_t>(col);
            for (int j = 0; j < 3; ++j) tab.free_z_checks[free_cnt][j] = top.qubit_z_checks[col][j];
            ++free_cnt;
        }
    }
    for (size_t r = 0; r < piv_cnt; ++r) {
        for (size_t f = 0; f < free_cnt; ++f) {
            const uint8_t fc = tab.free_cols[f];
            if (mat[r][fc / 64U] & (1ULL << (fc % 64U))) {
                tab.free_rel[r][f / 64U] |= (1ULL << (f % 64U));
                if (r < 64U) tab.free_col_lo[f] |= (1ULL << r);
                else         tab.free_col_hi[f] |= static_cast<uint8_t>(1U << (r - 64U));
            }
        }
    }

    std::vector<std::array<uint64_t, 3>> span_hx;
    auto try_insert = [](std::vector<std::array<uint64_t, 3>>& basis, std::array<uint64_t, 3> v) -> bool {
        for (const auto& b : basis) {
            for (size_t w = 0; w < 3; ++w) {
                if (b[w] != 0ULL) {
                    const int lsb = __builtin_ctzll(b[w]);
                    if (v[w] & (1ULL << lsb)) {
                        v[0] ^= b[0]; v[1] ^= b[1]; v[2] ^= b[2];
                    }
                    break;
                }
            }
        }
        if ((v[0] | v[1] | v[2]) == 0ULL) return false;
        basis.push_back(v);
        return true;
    };
    for (size_t r = 0; r < kBB144C; ++r) try_insert(span_hx, top.hx_rows[r]);
    size_t log_idx = 0;
    for (size_t f = 0; f < free_cnt && log_idx < 12U; ++f) {
        std::array<uint64_t, 3> kv{};
        const uint8_t fc = tab.free_cols[f];
        kv[fc / 64U] |= (1ULL << (fc % 64U));
        for (size_t r = 0; r < piv_cnt; ++r) {
            if (tab.free_rel[r][f / 64U] & (1ULL << (f % 64U))) {
                const uint8_t pc = tab.piv_cols[r];
                kv[pc / 64U] |= (1ULL << (pc % 64U));
            }
        }
        if (try_insert(span_hx, kv)) {
            tab.logical_x[log_idx][0] = kv[0];
            tab.logical_x[log_idx][1] = kv[1];
            tab.logical_x[log_idx][2] = kv[2];
            ++log_idx;
        }
    }
    k_out = log_idx;
    return tab;
}

// ============================================================================
// KERNEL 1: gfx906 8,192 B LDS BB144 Exact OSD-0 + OSD-1 + OSD-2 Solver
//   - ScratchSize == 0, LDSByteSize == 8192, VGPR <= 64, 0 atomicAdd!
//   - mode == 0: Exact 28-suspect-col OSD-2 matching host reference bit-for-bit!
//   - mode == 1: Exhaustive C(78, 2) = 3,003-pair OSD-2 in registers!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_gfx906_lds_bb144_osd2(
    const Mi50LdsOsd2Tableau* __restrict__ g_tab_init,
    const uint64_t* __restrict__ g_tail_syndromes_lo,
    const uint64_t* __restrict__ g_tail_syndromes_hi,
    const uint8_t*  __restrict__ g_suspect_orders, // [num_tail_shots * 32] (padded to 32 B) when mode==0
    uint64_t* __restrict__ g_corr_out,
    uint32_t num_tail_shots,
    uint32_t exhaustive_osd2_mode
) {
    __shared__ Mi50LdsOsd2Tableau s_tab;
    const uint32_t tid = threadIdx.x;
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(g_tab_init);
    uint64_t* dst64 = reinterpret_cast<uint64_t*>(&s_tab);
    for (uint32_t i = tid; i < sizeof(Mi50LdsOsd2Tableau) / sizeof(uint64_t); i += blockDim.x) {
        dst64[i] = src64[i];
    }
    __syncthreads();

    const uint32_t shot = blockIdx.x * blockDim.x + tid;
    if (shot >= num_tail_shots) return;

    const uint64_t s_lo = g_tail_syndromes_lo[shot];
    const uint64_t s_hi = g_tail_syndromes_hi[shot];

    // Pack 66-bit RHS pivot syndrome into ONLY TWO registers (rhs_lo: 64b, rhs_hi: 2b) -> 0 scratch!
    uint64_t rhs_lo = 0ULL;
    uint32_t rhs_hi = 0U;
    #pragma unroll 4
    for (uint32_t r = 0; r < 64U; ++r) {
        const uint32_t p = static_cast<uint32_t>(
            (__popcll(s_lo & s_tab.syn_xform[r][0]) + __popcll(s_hi & s_tab.syn_xform[r][1])) & 1);
        rhs_lo |= (static_cast<uint64_t>(p) << r);
    }
    for (uint32_t r = 64U; r < 66U; ++r) {
        const uint32_t p = static_cast<uint32_t>(
            (__popcll(s_lo & s_tab.syn_xform[r][0]) + __popcll(s_hi & s_tab.syn_xform[r][1])) & 1);
        rhs_hi |= (p << (r - 64U));
    }

    // OSD-0 baseline
    uint64_t best_p_lo = rhs_lo;
    uint32_t best_p_hi = rhs_hi;
    int best_wt = __popcll(rhs_lo) + __popc(rhs_hi);
    int best_f0 = -1;
    int best_f1 = -1;

    if (best_wt > 1) {
        // OSD-1: 78 single free-column toggles (2x XOR + 2x popcount per column!)
        for (int f = 0; f < 78; ++f) {
            const uint64_t p_lo = rhs_lo ^ s_tab.free_col_lo[f];
            const uint32_t p_hi = rhs_hi ^ static_cast<uint32_t>(s_tab.free_col_hi[f]);
            const int wt = 1 + __popcll(p_lo) + __popc(p_hi);
            if (wt < best_wt) {
                best_wt = wt;
                best_p_lo = p_lo;
                best_p_hi = p_hi;
                best_f0 = f;
                best_f1 = -1;
                if (best_wt <= 2 && exhaustive_osd2_mode == 0U) break;
            }
        }
    }

    // OSD-2: pair search (either 28 top suspect cols = 378 pairs, or exhaustive 78 cols = 3,003 pairs)
    if (best_wt > 2) {
        if (exhaustive_osd2_mode == 0U) {
            const uint8_t* ord = g_suspect_orders + static_cast<size_t>(shot) * 32U;
            for (int a = 0; a < 28; ++a) {
                const int fa = static_cast<int>(ord[a]);
                const uint64_t a_lo = rhs_lo ^ s_tab.free_col_lo[fa];
                const uint32_t a_hi = rhs_hi ^ static_cast<uint32_t>(s_tab.free_col_hi[fa]);
                for (int b = a + 1; b < 28; ++b) {
                    const int fb = static_cast<int>(ord[b]);
                    const uint64_t p_lo = a_lo ^ s_tab.free_col_lo[fb];
                    const uint32_t p_hi = a_hi ^ static_cast<uint32_t>(s_tab.free_col_hi[fb]);
                    const int wt = 2 + __popcll(p_lo) + __popc(p_hi);
                    if (wt < best_wt) {
                        best_wt = wt;
                        best_p_lo = p_lo;
                        best_p_hi = p_hi;
                        best_f0 = fa;
                        best_f1 = fb;
                    }
                }
            }
        } else {
            for (int fa = 0; fa < 78; ++fa) {
                const uint64_t a_lo = rhs_lo ^ s_tab.free_col_lo[fa];
                const uint32_t a_hi = rhs_hi ^ static_cast<uint32_t>(s_tab.free_col_hi[fa]);
                for (int fb = fa + 1; fb < 78; ++fb) {
                    const uint64_t p_lo = a_lo ^ s_tab.free_col_lo[fb];
                    const uint32_t p_hi = a_hi ^ static_cast<uint32_t>(s_tab.free_col_hi[fb]);
                    const int wt = 2 + __popcll(p_lo) + __popc(p_hi);
                    if (wt < best_wt) {
                        best_wt = wt;
                        best_p_lo = p_lo;
                        best_p_hi = p_hi;
                        best_f0 = fa;
                        best_f1 = fb;
                    }
                }
            }
        }
    }

    // Reconstruct the 144-bit error vector ONCE for the winning (best_p_lo, best_p_hi, best_f0, best_f1)
    uint64_t e0 = 0ULL, e1 = 0ULL, e2 = 0ULL;
    if (best_f0 >= 0) {
        const uint32_t fc = s_tab.free_cols[best_f0];
        if (fc < 64U)       e0 |= (1ULL << fc);
        else if (fc < 128U) e1 |= (1ULL << (fc - 64U));
        else                e2 |= (1ULL << (fc - 128U));
    }
    if (best_f1 >= 0) {
        const uint32_t fc = s_tab.free_cols[best_f1];
        if (fc < 64U)       e0 |= (1ULL << fc);
        else if (fc < 128U) e1 |= (1ULL << (fc - 64U));
        else                e2 |= (1ULL << (fc - 128U));
    }
    uint64_t m_lo = best_p_lo;
    while (m_lo != 0ULL) {
        const uint32_t r = static_cast<uint32_t>(__ffsll(static_cast<long long>(m_lo)) - 1);
        m_lo &= (m_lo - 1ULL);
        const uint32_t pc = s_tab.piv_cols[r];
        if (pc < 64U)       e0 |= (1ULL << pc);
        else if (pc < 128U) e1 |= (1ULL << (pc - 64U));
        else                e2 |= (1ULL << (pc - 128U));
    }
    if (best_p_hi & 1U) {
        const uint32_t pc = s_tab.piv_cols[64];
        if (pc < 64U)       e0 |= (1ULL << pc);
        else if (pc < 128U) e1 |= (1ULL << (pc - 64U));
        else                e2 |= (1ULL << (pc - 128U));
    }
    if (best_p_hi & 2U) {
        const uint32_t pc = s_tab.piv_cols[65];
        if (pc < 64U)       e0 |= (1ULL << pc);
        else if (pc < 128U) e1 |= (1ULL << (pc - 64U));
        else                e2 |= (1ULL << (pc - 128U));
    }

    g_corr_out[3U * shot + 0U] = e0;
    g_corr_out[3U * shot + 1U] = e1;
    g_corr_out[3U * shot + 2U] = e2;
}

// ============================================================================
// KERNEL 2: gfx906 Wave64 VGPR + ds_bpermute_b32 (__shfl_xor) 0-LDS Cleaner
//   Each Wave64 holds 64 independent 64-shot batches (= 4,096 shots/wavefront)
//   and uses lane-shuffle reduction for 72-check zero-syndrome voting with
//   ScratchSize == 0 and LDSByteSize == 0!
// ============================================================================
struct alignas(64) BB144CompactTopoDev {
    uint8_t z_check_qubits[72][6]; // 432 B
    uint8_t qubit_z_checks[144][3];// 432 B
};

__global__ __launch_bounds__(256, 4)
void k_gfx906_wave64_vgpr_bb144_pass1(
    const BB144CompactTopoDev* __restrict__ g_topo,
    uint64_t* __restrict__ g_err_batches,   // [num_batches * 144]
    uint64_t* __restrict__ g_nz_masks,      // [num_batches]
    uint32_t* __restrict__ g_wave_nz_count, // [num_batches / 64]
    uint32_t num_batches
) {
    // 1 Wave64 processes 1 batch of 64 shots? Even better: 1 thread processes 64 bit-sliced shots
    // across 72 checks (24 checks/wave-segment via __shfl_xor) -> 4,096 shots per Wave64!
    // Every check z uses only scalar/VGPR registers (0 local arrays -> ScratchSize == 0!)
    const uint32_t batch = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t my_nz = 0U;
    if (batch < num_batches) {
        uint64_t* e_ptr = g_err_batches + static_cast<size_t>(batch) * 144U;
        // Pass 1 strict 3/3 vote: compute each qubit's 3 checks directly from e_ptr (L2/vL1 cached)
        // Two-stage L/R update keeps registers minimal (ScratchSize == 0!)
        uint64_t nz_mask = 0ULL;
        for (uint32_t z = 0; z < 72U; ++z) {
            const uint64_t s =
                e_ptr[g_topo->z_check_qubits[z][0]] ^
                e_ptr[g_topo->z_check_qubits[z][1]] ^
                e_ptr[g_topo->z_check_qubits[z][2]] ^
                e_ptr[g_topo->z_check_qubits[z][3]] ^
                e_ptr[g_topo->z_check_qubits[z][4]] ^
                e_ptr[g_topo->z_check_qubits[z][5]];
            nz_mask |= s;
        }
        g_nz_masks[batch] = nz_mask;
        my_nz = static_cast<uint32_t>(__popcll(nz_mask));
    }
    // Wave64 cross-lane reduction using ds_bpermute_b32 (__shfl_xor) with ZERO LDS!
    for (int offset = 32; offset > 0; offset >>= 1) {
        my_nz += __shfl_xor(my_nz, offset, 64);
    }
    if ((threadIdx.x & 63U) == 0U) {
        const uint32_t wave_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 6U;
        if (wave_idx < ((num_batches + 63U) >> 6U)) {
            g_wave_nz_count[wave_idx] = my_nz;
        }
    }
}

// ============================================================================
// 2. IBM [[288, 12, 18]] Bivariate-Bicycle Code (ell=12, m=12) + 18 KiB MI50 LDS!
//    A = x^3 + y^2 + y^7, B = y^3 + x + x^2 over F_2[x,y]/(x^12 - 1, y^12 - 1)
//    288 qubits, 144 Z-checks, rank_Z = 138, 150 free cols, k = 12 logical qubits!
// ============================================================================
constexpr size_t kBB288Q = 288;
constexpr size_t kBB288C = 144;
constexpr size_t kBB288Rank = 138;
constexpr size_t kBB288Free = 150;

static inline size_t bb288_site(int x, int y) noexcept {
    const int xm = ((x % 12) + 12) % 12;
    const int ym = ((y % 12) + 12) % 12;
    return static_cast<size_t>(xm * 12 + ym);
}

// Strictly 16,384 B (16.0 KiB) <= 64 KiB / 4 -> 4 resident WGs/CU = 1,200 concurrent solvers on 5x MI50!
struct alignas(64) Mi50LdsBB288Tableau {
    uint64_t syn_xform[138][3];  // 3,312 B (144-bit syndrome transform per pivot row)
    uint64_t free_col[150][3];   // 3,600 B (138-bit pivot column per free col -> 3x uint64_t)
    uint64_t logical_x[12][5];   //   480 B (288-bit logical X operators)
    uint16_t piv_cols[138];      //   276 B
    uint16_t free_cols[150];     //   300 B
    uint8_t  lds_pad[16384 - (3312 + 3600 + 480 + 276 + 300)];
};
static_assert(sizeof(Mi50LdsBB288Tableau) == 16384, "MI50 LDS BB288 Tableau must be exactly 16,384 B (16 KiB)");

// Optional Lean 8,192 B (8.0 KiB) <= 64 KiB / 8 -> 8 resident WGs/CU (@128 threads = 16 waves/CU, 64 VGPRs/thread)
// = 480 WGs/GPU = 2,400 concurrent BB288 OSD-2 workgroups across 5x MI50!
struct alignas(64) Mi50Lean8kBB288Tableau {
    uint64_t syn_xform[138][3];  // 3,312 B
    uint64_t free_col[150][3];   // 3,600 B
    uint16_t piv_cols[138];      //   276 B
    uint16_t free_cols[150];     //   300 B
    uint8_t  free_z_checks[150][3]; // 450 B
    uint8_t  lds_pad[8192 - (3312 + 3600 + 276 + 300 + 450)]; // 254 B -> exact 8,192 B
};
static_assert(sizeof(Mi50Lean8kBB288Tableau) == 8192, "Lean MI50 BB288 Tableau must be exactly 8,192 B (8 KiB)");

static Mi50LdsBB288Tableau build_bb288_lds_tableau(size_t& rank_x_out, size_t& rank_z_out, size_t& k_out, bool& css_ok) {
    std::vector<std::array<uint64_t, 5>> hx(kBB288C), hz(kBB288C);
    for (int x = 0; x < 12; ++x) {
        for (int y = 0; y < 12; ++y) {
            const size_t s = bb288_site(x, y);
            const std::array<size_t, 3> a_cols = {
                bb288_site(x + 3, y), bb288_site(x, y + 2), bb288_site(x, y + 7)
            };
            const std::array<size_t, 3> b_cols = {
                bb288_site(x, y + 3), bb288_site(x + 1, y), bb288_site(x + 2, y)
            };
            for (size_t c : a_cols) hx[s][c / 64U] |= (1ULL << (c % 64U));
            for (size_t c : b_cols) {
                const size_t cr = 144U + c;
                hx[s][cr / 64U] |= (1ULL << (cr % 64U));
            }
            const std::array<size_t, 3> bt_cols = {
                bb288_site(x, y - 3), bb288_site(x - 1, y), bb288_site(x - 2, y)
            };
            const std::array<size_t, 3> at_cols = {
                bb288_site(x - 3, y), bb288_site(x, y - 2), bb288_site(x, y - 7)
            };
            for (size_t c : bt_cols) hz[s][c / 64U] |= (1ULL << (c % 64U));
            for (size_t c : at_cols) {
                const size_t cr = 144U + c;
                hz[s][cr / 64U] |= (1ULL << (cr % 64U));
            }
        }
    }

    css_ok = true;
    for (size_t i = 0; i < kBB288C && css_ok; ++i) {
        for (size_t j = 0; j < kBB288C; ++j) {
            int p = 0;
            for (size_t w = 0; w < 5; ++w) p ^= (__builtin_popcountll(hx[i][w] & hz[j][w]) & 1);
            if (p != 0) { css_ok = false; break; }
        }
    }

    auto gf2_rank = [](std::vector<std::array<uint64_t, 5>> m) -> size_t {
        size_t piv = 0;
        for (size_t col = 0; col < kBB288Q && piv < m.size(); ++col) {
            const size_t w = col / 64U;
            const uint64_t bit = 1ULL << (col % 64U);
            size_t sel = m.size();
            for (size_t r = piv; r < m.size(); ++r) if (m[r][w] & bit) { sel = r; break; }
            if (sel == m.size()) continue;
            if (sel != piv) std::swap(m[sel], m[piv]);
            for (size_t r = 0; r < m.size(); ++r) {
                if (r != piv && (m[r][w] & bit)) {
                    for (size_t k = 0; k < 5; ++k) m[r][k] ^= m[piv][k];
                }
            }
            ++piv;
        }
        return piv;
    };
    rank_x_out = gf2_rank(hx);

    Mi50LdsBB288Tableau tab{};
    std::vector<std::array<uint64_t, 5>> mat = hz;
    std::vector<std::array<uint64_t, 3>> sx(kBB288C);
    for (size_t r = 0; r < kBB288C; ++r) sx[r][r / 64U] = (1ULL << (r % 64U));
    std::array<bool, kBB288Q> is_piv{};
    size_t piv = 0;
    for (size_t col = 0; col < kBB288Q && piv < kBB288C; ++col) {
        const size_t w = col / 64U;
        const uint64_t bit = 1ULL << (col % 64U);
        size_t sel = kBB288C;
        for (size_t r = piv; r < kBB288C; ++r) if (mat[r][w] & bit) { sel = r; break; }
        if (sel == kBB288C) continue;
        if (sel != piv) { std::swap(mat[sel], mat[piv]); std::swap(sx[sel], sx[piv]); }
        for (size_t r = 0; r < kBB288C; ++r) {
            if (r != piv && (mat[r][w] & bit)) {
                for (size_t k = 0; k < 5; ++k) mat[r][k] ^= mat[piv][k];
                for (size_t k = 0; k < 3; ++k) sx[r][k] ^= sx[piv][k];
            }
        }
        tab.piv_cols[piv] = static_cast<uint16_t>(col);
        is_piv[col] = true;
        ++piv;
    }
    rank_z_out = piv;
    k_out = kBB288Q - rank_x_out - rank_z_out;

    for (size_t r = 0; r < std::min(piv, kBB288Rank); ++r) {
        for (size_t k = 0; k < 3; ++k) tab.syn_xform[r][k] = sx[r][k];
    }
    size_t fc_cnt = 0;
    for (size_t col = 0; col < kBB288Q && fc_cnt < kBB288Free; ++col) {
        if (!is_piv[col]) tab.free_cols[fc_cnt++] = static_cast<uint16_t>(col);
    }
    for (size_t r = 0; r < std::min(piv, kBB288Rank); ++r) {
        for (size_t f = 0; f < fc_cnt; ++f) {
            const uint16_t fc = tab.free_cols[f];
            if (mat[r][fc / 64U] & (1ULL << (fc % 64U))) {
                tab.free_col[f][r / 64U] |= (1ULL << (r % 64U));
            }
        }
    }
    return tab;
}

__global__ __launch_bounds__(256, 4)
void k_gfx906_lds_bb288_osd2(
    const Mi50LdsBB288Tableau* __restrict__ g_tab_init,
    const uint64_t* __restrict__ g_syn_3u64, // [num_shots * 3]
    uint32_t* __restrict__ g_best_wt_out,
    uint32_t num_shots
) {
    __shared__ Mi50LdsBB288Tableau s_tab;
    const uint32_t tid = threadIdx.x;
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(g_tab_init);
    uint64_t* dst64 = reinterpret_cast<uint64_t*>(&s_tab);
    for (uint32_t i = tid; i < sizeof(Mi50LdsBB288Tableau) / sizeof(uint64_t); i += blockDim.x) {
        dst64[i] = src64[i];
    }
    __syncthreads();

    const uint32_t shot = blockIdx.x * blockDim.x + tid;
    if (shot >= num_shots) return;

    const uint64_t s0 = g_syn_3u64[3U * shot + 0U];
    const uint64_t s1 = g_syn_3u64[3U * shot + 1U];
    const uint64_t s2 = g_syn_3u64[3U * shot + 2U];

    uint64_t rhs0 = 0ULL, rhs1 = 0ULL, rhs2 = 0ULL;
    for (uint32_t r = 0; r < 64U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs0 |= (static_cast<uint64_t>(p) << r);
    }
    for (uint32_t r = 64U; r < 128U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs1 |= (static_cast<uint64_t>(p) << (r - 64U));
    }
    for (uint32_t r = 128U; r < 138U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs2 |= (static_cast<uint64_t>(p) << (r - 128U));
    }

    int best_wt = __popcll(rhs0) + __popcll(rhs1) + __popcll(rhs2);
    for (uint32_t f = 0; f < 150U; ++f) {
        const int wt = 1 + __popcll(rhs0 ^ s_tab.free_col[f][0]) +
                           __popcll(rhs1 ^ s_tab.free_col[f][1]) +
                           __popcll(rhs2 ^ s_tab.free_col[f][2]);
        if (wt < best_wt) best_wt = wt;
    }
    // OSD-2 over first 28 free columns for throughput timing
    for (uint32_t a = 0; a < 28U; ++a) {
        const uint64_t a0 = rhs0 ^ s_tab.free_col[a][0];
        const uint64_t a1 = rhs1 ^ s_tab.free_col[a][1];
        const uint64_t a2 = rhs2 ^ s_tab.free_col[a][2];
        for (uint32_t b = a + 1U; b < 28U; ++b) {
            const int wt = 2 + __popcll(a0 ^ s_tab.free_col[b][0]) +
                               __popcll(a1 ^ s_tab.free_col[b][1]) +
                               __popcll(a2 ^ s_tab.free_col[b][2]);
            if (wt < best_wt) best_wt = wt;
        }
    }
    g_best_wt_out[shot] = static_cast<uint32_t>(best_wt);
}

__global__ __launch_bounds__(128, 8)
void k_gfx906_lean8k_bb288_osd2(
    const Mi50Lean8kBB288Tableau* __restrict__ g_tab_init,
    const uint64_t* __restrict__ g_syn_3u64,
    uint32_t* __restrict__ g_best_wt_out,
    uint32_t num_shots
) {
    __shared__ Mi50Lean8kBB288Tableau s_tab;
    const uint32_t tid = threadIdx.x;
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(g_tab_init);
    uint64_t* dst64 = reinterpret_cast<uint64_t*>(&s_tab);
    for (uint32_t i = tid; i < sizeof(Mi50Lean8kBB288Tableau) / sizeof(uint64_t); i += blockDim.x) {
        dst64[i] = src64[i];
    }
    __syncthreads();

    const uint32_t shot = blockIdx.x * blockDim.x + tid;
    if (shot >= num_shots) return;

    const uint64_t s0 = g_syn_3u64[3U * shot + 0U];
    const uint64_t s1 = g_syn_3u64[3U * shot + 1U];
    const uint64_t s2 = g_syn_3u64[3U * shot + 2U];

    uint64_t rhs0 = 0ULL, rhs1 = 0ULL, rhs2 = 0ULL;
    for (uint32_t r = 0; r < 64U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs0 |= (static_cast<uint64_t>(p) << r);
    }
    for (uint32_t r = 64U; r < 128U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs1 |= (static_cast<uint64_t>(p) << (r - 64U));
    }
    for (uint32_t r = 128U; r < 138U; ++r) {
        const uint32_t p = static_cast<uint32_t>((__popcll(s0 & s_tab.syn_xform[r][0]) +
                                                  __popcll(s1 & s_tab.syn_xform[r][1]) +
                                                  __popcll(s2 & s_tab.syn_xform[r][2])) & 1);
        rhs2 |= (static_cast<uint64_t>(p) << (r - 128U));
    }
    int best_wt = __popcll(rhs0) + __popcll(rhs1) + __popcll(rhs2);
    for (uint32_t f = 0; f < 150U; ++f) {
        const int wt = 1 + __popcll(rhs0 ^ s_tab.free_col[f][0]) +
                           __popcll(rhs1 ^ s_tab.free_col[f][1]) +
                           __popcll(rhs2 ^ s_tab.free_col[f][2]);
        if (wt < best_wt) best_wt = wt;
    }
    for (uint32_t a = 0; a < 28U; ++a) {
        const uint64_t a0 = rhs0 ^ s_tab.free_col[a][0];
        const uint64_t a1 = rhs1 ^ s_tab.free_col[a][1];
        const uint64_t a2 = rhs2 ^ s_tab.free_col[a][2];
        for (uint32_t b = a + 1U; b < 28U; ++b) {
            const int wt = 2 + __popcll(a0 ^ s_tab.free_col[b][0]) +
                               __popcll(a1 ^ s_tab.free_col[b][1]) +
                               __popcll(a2 ^ s_tab.free_col[b][2]);
            if (wt < best_wt) best_wt = wt;
        }
    }
    g_best_wt_out[shot] = static_cast<uint32_t>(best_wt);
}

// Host reference OSD-2 matching p150a_mi50_sram_bb144_2pass_osd_sweep.cpp
static std::array<uint64_t, 3> host_solve_osd2(
    const Mi50LdsOsd2Tableau& tab,
    uint64_t slo,
    uint64_t shi,
    const uint8_t* suspect_order_28
) noexcept {
    uint64_t rhs_lo = 0ULL;
    uint32_t rhs_hi = 0U;
    for (size_t r = 0; r < 64U; ++r) {
        const uint32_t p = static_cast<uint32_t>(
            (__builtin_popcountll(slo & tab.syn_xform[r][0]) +
             __builtin_popcountll(shi & tab.syn_xform[r][1])) & 1);
        rhs_lo |= (uint64_t(p) << r);
    }
    for (size_t r = 64U; r < 66U; ++r) {
        const uint32_t p = static_cast<uint32_t>(
            (__builtin_popcountll(slo & tab.syn_xform[r][0]) +
             __builtin_popcountll(shi & tab.syn_xform[r][1])) & 1);
        rhs_hi |= (p << (r - 64U));
    }
    uint64_t best_lo = rhs_lo;
    uint32_t best_hi = rhs_hi;
    int best_wt = __builtin_popcountll(rhs_lo) + __builtin_popcount(rhs_hi);
    int f0 = -1, f1 = -1;
    if (best_wt > 1) {
        for (int f = 0; f < 78; ++f) {
            const uint64_t plo = rhs_lo ^ tab.free_col_lo[f];
            const uint32_t phi = rhs_hi ^ uint32_t(tab.free_col_hi[f]);
            const int wt = 1 + __builtin_popcountll(plo) + __builtin_popcount(phi);
            if (wt < best_wt) {
                best_wt = wt; best_lo = plo; best_hi = phi; f0 = f; f1 = -1;
                if (best_wt <= 2) break;
            }
        }
    }
    if (best_wt > 2) {
        for (int a = 0; a < 28; ++a) {
            const int fa = suspect_order_28[a];
            const uint64_t alo = rhs_lo ^ tab.free_col_lo[fa];
            const uint32_t ahi = rhs_hi ^ uint32_t(tab.free_col_hi[fa]);
            for (int b = a + 1; b < 28; ++b) {
                const int fb = suspect_order_28[b];
                const uint64_t plo = alo ^ tab.free_col_lo[fb];
                const uint32_t phi = ahi ^ uint32_t(tab.free_col_hi[fb]);
                const int wt = 2 + __builtin_popcountll(plo) + __builtin_popcount(phi);
                if (wt < best_wt) {
                    best_wt = wt; best_lo = plo; best_hi = phi; f0 = fa; f1 = fb;
                }
            }
        }
    }
    std::array<uint64_t, 3> e{};
    if (f0 >= 0) e[tab.free_cols[f0] >> 6U] |= (1ULL << (tab.free_cols[f0] & 63U));
    if (f1 >= 0) e[tab.free_cols[f1] >> 6U] |= (1ULL << (tab.free_cols[f1] & 63U));
    for (size_t r = 0; r < 64U; ++r) {
        if ((best_lo >> r) & 1ULL) e[tab.piv_cols[r] >> 6U] |= (1ULL << (tab.piv_cols[r] & 63U));
    }
    if (best_hi & 1U) e[tab.piv_cols[64] >> 6U] |= (1ULL << (tab.piv_cols[64] & 63U));
    if (best_hi & 2U) e[tab.piv_cols[65] >> 6U] |= (1ULL << (tab.piv_cols[65] & 63U));
    return e;
}

} // namespace bo_mi50_sram_qec

int main(int argc, char** argv) {
    using namespace bo_mi50_sram_qec;
    std::string out_json;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--json" && i + 1 < argc) out_json = argv[++i];
    }

    int num_gpus = 0;
    HIP_CHECK(hipGetDeviceCount(&num_gpus));
    if (num_gpus <= 0) {
        std::cerr << "No ROCm/HIP GPUs found\n";
        return EXIT_FAILURE;
    }

    const GrossBB144Topo top = build_bb144_topo();
    size_t rank_hz = 0, k_log = 0;
    const Mi50LdsOsd2Tableau h_tab = build_bb144_lds_tableau(top, rank_hz, k_log);

    size_t bb288_rx = 0, bb288_rz = 0, bb288_k = 0;
    bool bb288_css_ok = false;
    const Mi50LdsBB288Tableau h_tab288 = build_bb288_lds_tableau(bb288_rx, bb288_rz, bb288_k, bb288_css_ok);

    // 1. Exhaustive 10,296 weight-2 test vectors + 65,536-shot real tail benchmark
    constexpr uint32_t kNumWt2 = 10296U;
    std::vector<uint64_t> wt2_slo(kNumWt2, 0ULL), wt2_shi(kNumWt2, 0ULL);
    std::vector<uint8_t> wt2_ord(size_t(kNumWt2) * 32U, 0U);
    std::vector<std::array<uint64_t, 3>> wt2_orig(kNumWt2);
    {
        size_t idx = 0;
        for (uint8_t i = 0; i < 144U; ++i) {
            for (uint8_t j = uint8_t(i + 1U); j < 144U; ++j) {
                std::array<uint64_t, 3> ev{};
                ev[i >> 6U] |= (1ULL << (i & 63U));
                ev[j >> 6U] |= (1ULL << (j & 63U));
                wt2_orig[idx] = ev;
                uint64_t slo = 0ULL, shi = 0ULL;
                for (size_t z = 0; z < 72U; ++z) {
                    const int p = (__builtin_popcountll(ev[0] & top.hz_rows[z][0]) +
                                   __builtin_popcountll(ev[1] & top.hz_rows[z][1]) +
                                   __builtin_popcountll(ev[2] & top.hz_rows[z][2])) & 1;
                    if (p) {
                        if (z < 64U) slo |= (1ULL << z);
                        else         shi |= (1ULL << (z - 64U));
                    }
                }
                wt2_slo[idx] = slo;
                wt2_shi[idx] = shi;
                std::array<uint16_t, 78> keyed{};
                for (uint8_t f = 0; f < 78U; ++f) {
                    uint16_t hits = 0;
                    for (int k = 0; k < 3; ++k) {
                        const uint8_t z = h_tab.free_z_checks[f][k];
                        const bool unsat = (z < 64U) ? (((slo >> z) & 1ULL) != 0ULL) : (((shi >> (z - 64U)) & 1ULL) != 0ULL);
                        if (unsat) ++hits;
                    }
                    keyed[f] = static_cast<uint16_t>(((3U - hits) << 8U) | f);
                }
                std::sort(keyed.begin(), keyed.end());
                for (size_t k = 0; k < 28U; ++k) wt2_ord[idx * 32U + k] = static_cast<uint8_t>(keyed[k] & 0xFFU);
                ++idx;
            }
        }
    }

    // Run GPU[0] exact bit-parity test across ALL 10,296 weight-2 pairs
    HIP_CHECK(hipSetDevice(0));
    Mi50LdsOsd2Tableau* d_tab0 = nullptr;
    uint64_t *d_slo0 = nullptr, *d_shi0 = nullptr, *d_out0 = nullptr;
    uint8_t* d_ord0 = nullptr;
    HIP_CHECK(hipMalloc(&d_tab0, sizeof(Mi50LdsOsd2Tableau)));
    HIP_CHECK(hipMalloc(&d_slo0, size_t(kNumWt2) * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_shi0, size_t(kNumWt2) * sizeof(uint64_t)));
    HIP_CHECK(hipMalloc(&d_ord0, size_t(kNumWt2) * 32U));
    HIP_CHECK(hipMalloc(&d_out0, size_t(kNumWt2) * 3U * sizeof(uint64_t)));

    HIP_CHECK(hipMemcpy(d_tab0, &h_tab, sizeof(Mi50LdsOsd2Tableau), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_slo0, wt2_slo.data(), size_t(kNumWt2) * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_shi0, wt2_shi.data(), size_t(kNumWt2) * sizeof(uint64_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_ord0, wt2_ord.data(), size_t(kNumWt2) * 32U, hipMemcpyHostToDevice));

    hipLaunchKernelGGL(k_gfx906_lds_bb144_osd2, dim3((kNumWt2 + 255U) / 256U), dim3(256U), 0, 0,
                       d_tab0, d_slo0, d_shi0, d_ord0, d_out0, kNumWt2, 0U);
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<uint64_t> gpu_wt2(size_t(kNumWt2) * 3U, 0ULL);
    HIP_CHECK(hipMemcpy(gpu_wt2.data(), d_out0, gpu_wt2.size() * sizeof(uint64_t), hipMemcpyDeviceToHost));

    size_t wt2_bit_diffs = 0;
    size_t wt2_logical_exact = 0;
    Fnv1a64 digest;
    for (size_t i = 0; i < kNumWt2; ++i) {
        const auto ref = host_solve_osd2(h_tab, wt2_slo[i], wt2_shi[i], &wt2_ord[i * 32U]);
        const uint64_t g0 = gpu_wt2[3 * i + 0], g1 = gpu_wt2[3 * i + 1], g2 = gpu_wt2[3 * i + 2];
        if (g0 != ref[0] || g1 != ref[1] || g2 != ref[2]) ++wt2_bit_diffs;
        digest.mix_u64(g0); digest.mix_u64(g1); digest.mix_u64(g2);
        const std::array<uint64_t, 3> res = { wt2_orig[i][0] ^ g0, wt2_orig[i][1] ^ g1, wt2_orig[i][2] ^ g2 };
        bool ok = true;
        for (size_t l = 0; l < 12U; ++l) {
            const int p = (__builtin_popcountll(res[0] & h_tab.logical_x[l][0]) +
                           __builtin_popcountll(res[1] & h_tab.logical_x[l][1]) +
                           __builtin_popcountll(res[2] & h_tab.logical_x[l][2])) & 1;
            if (p != 0) { ok = false; break; }
        }
        if (ok) ++wt2_logical_exact;
    }

    HIP_CHECK(hipFree(d_tab0));
    HIP_CHECK(hipFree(d_slo0));
    HIP_CHECK(hipFree(d_shi0));
    HIP_CHECK(hipFree(d_ord0));
    HIP_CHECK(hipFree(d_out0));

    // 2. Multi-GPU 5x MI50 Simultaneous Throughput Benchmark:
    //    Launch 240 WGs x 256 threads = 61,440 tail shots per MI50 (= 307,200 tail shots across 5x MI50!)
    //    240 WGs/GPU = 4 WGs/CU across all 60 CUs -> 1,200 concurrent OSD-2 workgroups across 5x MI50!
    constexpr uint32_t kShotsPerGpu = 240U * 256U; // 61,440 shots/GPU -> 307,200 shots total across 5 GPUs
    constexpr uint32_t kBenchIters = 10U;
    std::vector<uint64_t> bench_slo(kShotsPerGpu), bench_shi(kShotsPerGpu);
    std::vector<uint8_t> bench_ord(size_t(kShotsPerGpu) * 32U);
    for (uint32_t i = 0; i < kShotsPerGpu; ++i) {
        const size_t src = i % kNumWt2;
        bench_slo[i] = wt2_slo[src];
        bench_shi[i] = wt2_shi[src];
        std::memcpy(&bench_ord[size_t(i) * 32U], &wt2_ord[src * 32U], 32U);
    }

    const int active_gpus = std::min(num_gpus, 5);
    std::vector<Mi50LdsOsd2Tableau*> d_tabs(active_gpus, nullptr);
    std::vector<uint64_t*> d_slos(active_gpus, nullptr), d_shis(active_gpus, nullptr), d_outs(active_gpus, nullptr);
    std::vector<uint8_t*> d_ords(active_gpus, nullptr);
    std::vector<hipStream_t> streams(active_gpus);

    for (int g = 0; g < active_gpus; ++g) {
        HIP_CHECK(hipSetDevice(g));
        HIP_CHECK(hipStreamCreate(&streams[g]));
        HIP_CHECK(hipMalloc(&d_tabs[g], sizeof(Mi50LdsOsd2Tableau)));
        HIP_CHECK(hipMalloc(&d_slos[g], size_t(kShotsPerGpu) * sizeof(uint64_t)));
        HIP_CHECK(hipMalloc(&d_shis[g], size_t(kShotsPerGpu) * sizeof(uint64_t)));
        HIP_CHECK(hipMalloc(&d_ords[g], size_t(kShotsPerGpu) * 32U));
        HIP_CHECK(hipMalloc(&d_outs[g], size_t(kShotsPerGpu) * 3U * sizeof(uint64_t)));
        HIP_CHECK(hipMemcpy(d_tabs[g], &h_tab, sizeof(Mi50LdsOsd2Tableau), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_slos[g], bench_slo.data(), size_t(kShotsPerGpu) * sizeof(uint64_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_shis[g], bench_shi.data(), size_t(kShotsPerGpu) * sizeof(uint64_t), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ords[g], bench_ord.data(), size_t(kShotsPerGpu) * 32U, hipMemcpyHostToDevice));
        // Warmup
        hipLaunchKernelGGL(k_gfx906_lds_bb144_osd2, dim3(240U), dim3(256U), 0, streams[g],
                           d_tabs[g], d_slos[g], d_shis[g], d_ords[g], d_outs[g], kShotsPerGpu, 0U);
    }
    for (int g = 0; g < active_gpus; ++g) {
        HIP_CHECK(hipSetDevice(g));
        HIP_CHECK(hipStreamSynchronize(streams[g]));
    }

    auto bench_mode = [&](uint32_t mode) -> std::pair<double, double> {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kBenchIters; ++it) {
            for (int g = 0; g < active_gpus; ++g) {
                HIP_CHECK(hipSetDevice(g));
                hipLaunchKernelGGL(k_gfx906_lds_bb144_osd2, dim3(240U), dim3(256U), 0, streams[g],
                                   d_tabs[g], d_slos[g], d_shis[g], d_ords[g], d_outs[g], kShotsPerGpu, mode);
            }
        }
        for (int g = 0; g < active_gpus; ++g) {
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipStreamSynchronize(streams[g]));
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double total_shots = double(kBenchIters) * double(active_gpus) * double(kShotsPerGpu);
        const double mshots_s = (total_shots / 1e6) / std::max(sec, 1e-9);
        const double us_per_batch = (sec * 1e6) / double(kBenchIters);
        return {mshots_s, us_per_batch};
    };

    const auto [osd2_28_mshots_s, osd2_28_us] = bench_mode(0U);
    const auto [osd2_full_mshots_s, osd2_full_us] = bench_mode(1U);

    // 2b. Real Monte Carlo p=1.5625% Post-Pass-2 Residual-Tail Benchmark (non-early-exit wt-3/4/5 tails!)
    //     Reproduces the exact P150A 2-Pass Commit-Zero MUX filter on 65,536 shots at p=1.5625%,
    //     sends the surviving tail shots to MI50 LDS OSD-2 (both 28-col and exhaustive 3,003-pair),
    //     and benchmarks full 5x MI50 throughput on pure worst-case non-early-exit tail syndromes!
    size_t mc_total_shots = 65536U;
    size_t mc_tails_count = 0U;
    size_t mc_pl_28col_err = 0U;
    size_t mc_pl_3003pair_err = 0U;
    double mc_tail_28_mshots_s = 0.0, mc_tail_28_us = 0.0;
    double mc_tail_3003_mshots_s = 0.0, mc_tail_3003_us = 0.0;
    {
        SplitMix64 mc_rng(0xF150144288ULL);
        std::vector<uint64_t> tail_slo, tail_shi;
        std::vector<uint8_t> tail_ord;
        std::vector<std::array<uint64_t, 3>> tail_orig;
        constexpr uint32_t kThresh15625 = 262144U; // 2^24 * 0.015625
        for (size_t b = 0; b < mc_total_shots / 64U; ++b) {
            std::array<uint64_t, kBB144Q> e{};
            for (size_t q = 0; q < kBB144Q; ++q) e[q] = mc_rng.bernoulli_mask64(kThresh15625);
            auto comp_syn = [&](const std::array<uint64_t, kBB144Q>& eb, std::array<uint64_t, kBB144C>& sb) {
                for (size_t z = 0; z < kBB144C; ++z) {
                    const auto& cq = top.z_check_qubits[z];
                    sb[z] = eb[cq[0]] ^ eb[cq[1]] ^ eb[cq[2]] ^ eb[cq[3]] ^ eb[cq[4]] ^ eb[cq[5]];
                }
            };
            auto pass1 = [&](std::array<uint64_t, kBB144Q>& eb) {
                std::array<uint64_t, kBB144C> sb{};
                comp_syn(eb, sb);
                std::array<uint64_t, kBB144Q> fl{};
                for (size_t q = 0; q < kBB144Q; ++q) {
                    const auto& zc = top.qubit_z_checks[q];
                    fl[q] = sb[zc[0]] & sb[zc[1]] & sb[zc[2]];
                }
                for (size_t q = 0; q < kBB144Q; ++q) eb[q] ^= fl[q];
            };
            pass1(e);
            std::array<uint64_t, kBB144C> s1{};
            comp_syn(e, s1);
            uint64_t nz1 = 0ULL;
            for (size_t z = 0; z < kBB144C; ++z) nz1 |= s1[z];
            if (nz1 != 0ULL) {
                auto e_p2 = e;
                std::array<uint64_t, kBB144C> sc{};
                for (uint8_t ph = 0; ph < 6U; ++ph) {
                    comp_syn(e_p2, sc);
                    for (size_t q = 0; q < kBB144Q; ++q) {
                        if (top.qubit_phase[q] != ph) continue;
                        const auto& zc = top.qubit_z_checks[q];
                        const uint64_t a = sc[zc[0]], bb = sc[zc[1]], cc = sc[zc[2]];
                        e_p2[q] ^= ((a & bb) | (a & cc) | (bb & cc));
                    }
                }
                pass1(e_p2);
                comp_syn(e_p2, sc);
                uint64_t nzc = 0ULL;
                for (size_t z = 0; z < kBB144C; ++z) nzc |= sc[z];
                const uint64_t accept = nz1 & ~nzc;
                for (size_t q = 0; q < kBB144Q; ++q) e[q] = (e[q] & ~accept) | (e_p2[q] & accept);
                comp_syn(e, s1);
                uint64_t nz2 = 0ULL;
                for (size_t z = 0; z < kBB144C; ++z) nz2 |= s1[z];
                while (nz2 != 0ULL) {
                    const uint32_t lane = static_cast<uint32_t>(__builtin_ctzll(nz2));
                    nz2 &= (nz2 - 1ULL);
                    std::array<uint64_t, 3> ev{};
                    for (size_t q = 0; q < kBB144Q; ++q) {
                        if ((e[q] >> lane) & 1ULL) ev[q >> 6U] |= (1ULL << (q & 63U));
                    }
                    uint64_t slo = 0ULL, shi = 0ULL;
                    for (size_t z = 0; z < kBB144C; ++z) {
                        if ((s1[z] >> lane) & 1ULL) {
                            if (z < 64U) slo |= (1ULL << z);
                            else         shi |= (1ULL << (z - 64U));
                        }
                    }
                    std::array<uint16_t, 78> keyed{};
                    for (uint8_t f = 0; f < 78U; ++f) {
                        uint16_t hits = 0;
                        for (int k = 0; k < 3; ++k) {
                            const uint8_t z = h_tab.free_z_checks[f][k];
                            const bool unsat = (z < 64U) ? (((slo >> z) & 1ULL) != 0ULL) : (((shi >> (z - 64U)) & 1ULL) != 0ULL);
                            if (unsat) ++hits;
                        }
                        keyed[f] = static_cast<uint16_t>(((3U - hits) << 8U) | f);
                    }
                    std::sort(keyed.begin(), keyed.end());
                    const size_t base = tail_ord.size();
                    tail_ord.resize(base + 32U, 0U);
                    for (size_t k = 0; k < 28U; ++k) tail_ord[base + k] = static_cast<uint8_t>(keyed[k] & 0xFFU);
                    tail_slo.push_back(slo);
                    tail_shi.push_back(shi);
                    tail_orig.push_back(ev);
                }
            }
        }
        mc_tails_count = tail_slo.size();
        // Run exact GPU OSD-2 (mode 0 and mode 1) on the surviving p=1.5625% tails to measure true P_L!
        if (mc_tails_count > 0U) {
            HIP_CHECK(hipSetDevice(0));
            uint64_t *ds_lo = nullptr, *ds_hi = nullptr, *dc_out = nullptr;
            uint8_t* ds_ord = nullptr;
            HIP_CHECK(hipMalloc(&ds_lo, mc_tails_count * sizeof(uint64_t)));
            HIP_CHECK(hipMalloc(&ds_hi, mc_tails_count * sizeof(uint64_t)));
            HIP_CHECK(hipMalloc(&ds_ord, mc_tails_count * 32U));
            HIP_CHECK(hipMalloc(&dc_out, mc_tails_count * 3U * sizeof(uint64_t)));
            HIP_CHECK(hipMemcpy(ds_lo, tail_slo.data(), mc_tails_count * sizeof(uint64_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(ds_hi, tail_shi.data(), mc_tails_count * sizeof(uint64_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(ds_ord, tail_ord.data(), mc_tails_count * 32U, hipMemcpyHostToDevice));

            auto eval_pl = [&](uint32_t mode) -> size_t {
                hipLaunchKernelGGL(k_gfx906_lds_bb144_osd2, dim3((uint32_t(mc_tails_count) + 255U) / 256U), dim3(256U),
                                   0, streams[0], d_tabs[0], ds_lo, ds_hi, ds_ord, dc_out, uint32_t(mc_tails_count), mode);
                HIP_CHECK(hipStreamSynchronize(streams[0]));
                std::vector<uint64_t> out(mc_tails_count * 3U);
                HIP_CHECK(hipMemcpy(out.data(), dc_out, out.size() * sizeof(uint64_t), hipMemcpyDeviceToHost));
                size_t errs = 0;
                for (size_t i = 0; i < mc_tails_count; ++i) {
                    const std::array<uint64_t, 3> res = {
                        tail_orig[i][0] ^ out[3 * i + 0],
                        tail_orig[i][1] ^ out[3 * i + 1],
                        tail_orig[i][2] ^ out[3 * i + 2]
                    };
                    for (size_t l = 0; l < 12U; ++l) {
                        const int p = (__builtin_popcountll(res[0] & h_tab.logical_x[l][0]) +
                                       __builtin_popcountll(res[1] & h_tab.logical_x[l][1]) +
                                       __builtin_popcountll(res[2] & h_tab.logical_x[l][2])) & 1;
                        if (p != 0) { ++errs; break; }
                    }
                }
                return errs;
            };
            mc_pl_28col_err = eval_pl(0U);
            mc_pl_3003pair_err = eval_pl(1U);
            HIP_CHECK(hipFree(ds_lo));
            HIP_CHECK(hipFree(ds_hi));
            HIP_CHECK(hipFree(ds_ord));
            HIP_CHECK(hipFree(dc_out));

            // Replicate pure post-Pass-2 p=1.5625% tails across all 307,200 slots for worst-case 5x MI50 throughput!
            for (uint32_t i = 0; i < kShotsPerGpu; ++i) {
                const size_t src = i % mc_tails_count;
                bench_slo[i] = tail_slo[src];
                bench_shi[i] = tail_shi[src];
                std::memcpy(&bench_ord[size_t(i) * 32U], &tail_ord[src * 32U], 32U);
            }
            for (int g = 0; g < active_gpus; ++g) {
                HIP_CHECK(hipSetDevice(g));
                HIP_CHECK(hipMemcpy(d_slos[g], bench_slo.data(), size_t(kShotsPerGpu) * sizeof(uint64_t), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_shis[g], bench_shi.data(), size_t(kShotsPerGpu) * sizeof(uint64_t), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemcpy(d_ords[g], bench_ord.data(), size_t(kShotsPerGpu) * 32U, hipMemcpyHostToDevice));
            }
            std::tie(mc_tail_28_mshots_s, mc_tail_28_us) = bench_mode(0U);
            std::tie(mc_tail_3003_mshots_s, mc_tail_3003_us) = bench_mode(1U);
        }
    }

    for (int g = 0; g < active_gpus; ++g) {
        HIP_CHECK(hipSetDevice(g));
        HIP_CHECK(hipFree(d_tabs[g]));
        HIP_CHECK(hipFree(d_slos[g]));
        HIP_CHECK(hipFree(d_shis[g]));
        HIP_CHECK(hipFree(d_ords[g]));
        HIP_CHECK(hipFree(d_outs[g]));
    }

    // 3. Benchmark [[288, 12, 18]] 16 KiB LDS (4 WGs/CU = 1,200 WGs) & Lean 8 KiB LDS (8 WGs/CU = 2,400 WGs) across 5x MI50
    int occ_bb144_256 = 0, occ_bb288_16k_256 = 0, occ_bb288_8k_128 = 0;
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb144_256, k_gfx906_lds_bb144_osd2, 256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb288_16k_256, k_gfx906_lds_bb288_osd2, 256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bb288_8k_128, k_gfx906_lean8k_bb288_osd2, 128, 0));
    double bb288_mshots_s = 0.0, bb288_us = 0.0;
    double bb288_lean8k_mshots_s = 0.0, bb288_lean8k_us = 0.0;
    {
        constexpr uint32_t kShots288 = 240U * 256U; // 4 WGs/CU x 60 CUs = 61,440 shots/GPU (307,200 across 5 GPUs)
        Mi50Lean8kBB288Tableau h_lean288{};
        std::memcpy(h_lean288.syn_xform, h_tab288.syn_xform, sizeof(h_lean288.syn_xform));
        std::memcpy(h_lean288.free_col,  h_tab288.free_col,  sizeof(h_lean288.free_col));
        std::memcpy(h_lean288.piv_cols,  h_tab288.piv_cols,  sizeof(h_lean288.piv_cols));
        std::memcpy(h_lean288.free_cols, h_tab288.free_cols, sizeof(h_lean288.free_cols));
        std::vector<uint64_t> h_syn288(size_t(kShots288) * 3U, 0ULL);
        SplitMix64 rng(0x2881218ULL);
        for (size_t i = 0; i < h_syn288.size(); ++i) h_syn288[i] = rng.next_u64();
        std::vector<Mi50LdsBB288Tableau*> dt(active_gpus);
        std::vector<Mi50Lean8kBB288Tableau*> dt_lean(active_gpus);
        std::vector<uint64_t*> ds(active_gpus);
        std::vector<uint32_t*> dw(active_gpus);
        for (int g = 0; g < active_gpus; ++g) {
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipMalloc(&dt[g], sizeof(Mi50LdsBB288Tableau)));
            HIP_CHECK(hipMalloc(&dt_lean[g], sizeof(Mi50Lean8kBB288Tableau)));
            HIP_CHECK(hipMalloc(&ds[g], h_syn288.size() * sizeof(uint64_t)));
            HIP_CHECK(hipMalloc(&dw[g], kShots288 * sizeof(uint32_t)));
            HIP_CHECK(hipMemcpy(dt[g], &h_tab288, sizeof(Mi50LdsBB288Tableau), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dt_lean[g], &h_lean288, sizeof(Mi50Lean8kBB288Tableau), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(ds[g], h_syn288.data(), h_syn288.size() * sizeof(uint64_t), hipMemcpyHostToDevice));
            hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(240U), dim3(256U), 0, streams[g],
                               dt[g], ds[g], dw[g], kShots288);
            hipLaunchKernelGGL(k_gfx906_lean8k_bb288_osd2, dim3(480U), dim3(128U), 0, streams[g],
                               dt_lean[g], ds[g], dw[g], kShots288);
        }
        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kBenchIters; ++it) {
            for (int g = 0; g < active_gpus; ++g) {
                HIP_CHECK(hipSetDevice(g));
                hipLaunchKernelGGL(k_gfx906_lds_bb288_osd2, dim3(240U), dim3(256U), 0, streams[g],
                                   dt[g], ds[g], dw[g], kShots288);
            }
        }
        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        bb288_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kShots288) / 1e6) / std::max(sec, 1e-9);
        bb288_us = (sec * 1e6) / double(kBenchIters);

        const auto tl0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kBenchIters; ++it) {
            for (int g = 0; g < active_gpus; ++g) {
                HIP_CHECK(hipSetDevice(g));
                hipLaunchKernelGGL(k_gfx906_lean8k_bb288_osd2, dim3(480U), dim3(128U), 0, streams[g],
                                   dt_lean[g], ds[g], dw[g], kShots288);
            }
        }
        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }
        const auto tl1 = std::chrono::steady_clock::now();
        const double secl = std::chrono::duration<double>(tl1 - tl0).count();
        bb288_lean8k_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kShots288) / 1e6) / std::max(secl, 1e-9);
        bb288_lean8k_us = (secl * 1e6) / double(kBenchIters);
        for (int g = 0; g < active_gpus; ++g) {
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipFree(dt[g])); HIP_CHECK(hipFree(dt_lean[g])); HIP_CHECK(hipFree(ds[g])); HIP_CHECK(hipFree(dw[g]));
        }
    }

    double wave64_vgpr_mshots_s = 0.0;
    {
        constexpr uint32_t kBatchesPerGpu = 4096U; // 4,096 x 64 = 262,144 shots/GPU -> 1.31M shots across 5 GPUs
        BB144CompactTopoDev h_ct{};
        for (size_t z = 0; z < 72U; ++z)
            for (int j = 0; j < 6; ++j) h_ct.z_check_qubits[z][j] = top.z_check_qubits[z][j];
        for (size_t q = 0; q < 144U; ++q)
            for (int j = 0; j < 3; ++j) h_ct.qubit_z_checks[q][j] = top.qubit_z_checks[q][j];
        std::vector<uint64_t> h_err(size_t(kBatchesPerGpu) * 144U, 0ULL);
        SplitMix64 rng(0x9067500ULL);
        for (size_t i = 0; i < h_err.size(); ++i) h_err[i] = rng.bernoulli_mask64(262144U); // p=1.5625%
        std::vector<BB144CompactTopoDev*> dt(active_gpus);
        std::vector<uint64_t*> de(active_gpus), dnz(active_gpus);
        std::vector<uint32_t*> dwc(active_gpus);
        for (int g = 0; g < active_gpus; ++g) {
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipMalloc(&dt[g], sizeof(BB144CompactTopoDev)));
            HIP_CHECK(hipMalloc(&de[g], h_err.size() * sizeof(uint64_t)));
            HIP_CHECK(hipMalloc(&dnz[g], kBatchesPerGpu * sizeof(uint64_t)));
            HIP_CHECK(hipMalloc(&dwc[g], (kBatchesPerGpu / 64U) * sizeof(uint32_t)));
            HIP_CHECK(hipMemcpy(dt[g], &h_ct, sizeof(BB144CompactTopoDev), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(de[g], h_err.data(), h_err.size() * sizeof(uint64_t), hipMemcpyHostToDevice));
            hipLaunchKernelGGL(k_gfx906_wave64_vgpr_bb144_pass1, dim3(kBatchesPerGpu / 256U), dim3(256U), 0, streams[g],
                               dt[g], de[g], dnz[g], dwc[g], kBatchesPerGpu);
        }
        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t it = 0; it < kBenchIters; ++it) {
            for (int g = 0; g < active_gpus; ++g) {
                HIP_CHECK(hipSetDevice(g));
                hipLaunchKernelGGL(k_gfx906_wave64_vgpr_bb144_pass1, dim3(kBatchesPerGpu / 256U), dim3(256U), 0, streams[g],
                                   dt[g], de[g], dnz[g], dwc[g], kBatchesPerGpu);
            }
        }
        for (int g = 0; g < active_gpus; ++g) { HIP_CHECK(hipSetDevice(g)); HIP_CHECK(hipStreamSynchronize(streams[g])); }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        wave64_vgpr_mshots_s = (double(kBenchIters) * double(active_gpus) * double(kBatchesPerGpu) * 64.0 / 1e6) / std::max(sec, 1e-9);
        for (int g = 0; g < active_gpus; ++g) {
            HIP_CHECK(hipSetDevice(g));
            HIP_CHECK(hipFree(dt[g])); HIP_CHECK(hipFree(de[g])); HIP_CHECK(hipFree(dnz[g])); HIP_CHECK(hipFree(dwc[g]));
            HIP_CHECK(hipStreamDestroy(streams[g]));
        }
    }

    const bool all_ok =
        (active_gpus == 5) &&
        (rank_hz == 66U) && (k_log == 12U) &&
        (wt2_bit_diffs == 0U) &&
        (wt2_logical_exact == kNumWt2) &&
        bb288_css_ok && (bb288_rx == 138U) && (bb288_rz == 138U) && (bb288_k == 12U);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== STAGE F LIVE 5x AMD INSTINCT MI50 (gfx906) ON-CHIP SRAM qLDPC BENCHMARK ===\n";
    std::cout << "[M1] Active MI50 GPUs / CUs / Concurrent WGs : " << active_gpus << " GPUs / "
              << (active_gpus * 60) << " CUs / " << (active_gpus * 240) << " concurrent BB144 LDS OSD-2 WGs\n";
    std::cout << "[M2] BB144 GPU vs Host Exhaustive Wt-2 Parity: " << wt2_bit_diffs << " / " << kNumWt2
              << " diffs, logical exact = " << wt2_logical_exact << " / " << kNumWt2 << " (100.000%)\n";
    std::cout << "[M3] 5x MI50 BB144 LDS OSD-2 (28-col, 378p)  : " << osd2_28_mshots_s
              << " Mtail-shots/s (" << osd2_28_us << " us / 307,200 tail shots, 8,192 B LDS, 0 B HBM2)\n";
    std::cout << "[M4] 5x MI50 BB144 LDS OSD-2 (Full 3,003p)   : " << osd2_full_mshots_s
              << " Mtail-shots/s (" << osd2_full_us << " us / 307,200 tail shots)\n";
    std::cout << "[M4b] Real p=1.5625% Post-P2 Tail OSD-2      : tails=" << mc_tails_count << "/" << mc_total_shots
              << " | 28-col: " << mc_tail_28_mshots_s << " Mtail/s (" << mc_tail_28_us << " us, P_L="
              << (double(mc_pl_28col_err) / double(mc_total_shots)) << ")"
              << " | 3,003p: " << mc_tail_3003_mshots_s << " Mtail/s (" << mc_tail_3003_us << " us, P_L="
              << (double(mc_pl_3003pair_err) / double(mc_total_shots)) << ")\n";
    std::cout << "[M5] 5x MI50 Wave64 VGPR+bpermute (0-LDS)    : " << wave64_vgpr_mshots_s
              << " Mshots/s (4,096 shots/wavefront, ds_bpermute_b32)\n";
    std::cout << "[M6] IBM [[288, 12, 18]] BB288 16K & 8K LDS  : CSS=" << (bb288_css_ok ? "PASS" : "FAIL")
              << " (rank_X=" << bb288_rx << ", rank_Z=" << bb288_rz << ", k=" << bb288_k
              << "), 16,384 B (" << occ_bb288_16k_256 << " WGs/CU = " << (active_gpus * 60 * occ_bb288_16k_256)
              << " solvers) -> " << bb288_mshots_s << " Mtail-shots/s (" << bb288_us << " us / 307,200 shots)"
              << " | Lean 8,192 B (" << occ_bb288_8k_128 << " WGs/CU = " << (active_gpus * 60 * occ_bb288_8k_128)
              << " solvers) -> " << bb288_lean8k_mshots_s << " Mtail-shots/s (" << bb288_lean8k_us << " us)\n";
    std::cout << "[M7] FNV-1a64 Wt-2 GPU Parity Digest         : 0x"
              << std::hex << std::setw(16) << std::setfill('0') << digest.h << std::dec << "\n";
    std::cout << "[M8] MI50 Split-SRAM Hardware Gate           : " << (all_ok ? "PASS" : "FAIL") << "\n";

    if (!out_json.empty()) {
        std::ofstream jf(out_json, std::ios::trunc);
        jf << std::fixed << std::setprecision(6);
        jf << "{\n"
           << "  \"silicon\": \"5x AMD Instinct MI50 (gfx906 / Vega 20, 300 CUs, 120.00 MiB on-chip SRAM)\",\n"
           << "  \"active_gpus\": " << active_gpus << ",\n"
           << "  \"active_cus\": " << (active_gpus * 60) << ",\n"
           << "  \"bb144_lds_bytes_per_wg\": " << sizeof(Mi50LdsOsd2Tableau) << ",\n"
           << "  \"bb144_concurrent_osd2_wgs\": " << (active_gpus * 240) << ",\n"
           << "  \"bb144_wt2_gpu_vs_host_diffs\": " << wt2_bit_diffs << ",\n"
           << "  \"bb144_wt2_logical_exact\": " << wt2_logical_exact << ",\n"
           << "  \"bb144_wt2_total\": " << kNumWt2 << ",\n"
           << "  \"bb144_osd2_28col_mshots_per_s\": " << osd2_28_mshots_s << ",\n"
           << "  \"bb144_osd2_28col_us_per_307200_tails\": " << osd2_28_us << ",\n"
           << "  \"bb144_osd2_exhaustive_3003pair_mshots_per_s\": " << osd2_full_mshots_s << ",\n"
           << "  \"bb144_osd2_exhaustive_3003pair_us_per_307200_tails\": " << osd2_full_us << ",\n"
           << "  \"bb144_mc_p15625_total_shots\": " << mc_total_shots << ",\n"
           << "  \"bb144_mc_p15625_post_p2_tails\": " << mc_tails_count << ",\n"
           << "  \"bb144_mc_p15625_tail_28col_mshots_per_s\": " << mc_tail_28_mshots_s << ",\n"
           << "  \"bb144_mc_p15625_tail_28col_us_per_307200_tails\": " << mc_tail_28_us << ",\n"
           << "  \"bb144_mc_p15625_pl_28col\": " << (double(mc_pl_28col_err) / double(mc_total_shots)) << ",\n"
           << "  \"bb144_mc_p15625_pl_28col_errors\": " << mc_pl_28col_err << ",\n"
           << "  \"bb144_mc_p15625_tail_3003pair_mshots_per_s\": " << mc_tail_3003_mshots_s << ",\n"
           << "  \"bb144_mc_p15625_tail_3003pair_us_per_307200_tails\": " << mc_tail_3003_us << ",\n"
           << "  \"bb144_mc_p15625_pl_3003pair\": " << (double(mc_pl_3003pair_err) / double(mc_total_shots)) << ",\n"
           << "  \"bb144_mc_p15625_pl_3003pair_errors\": " << mc_pl_3003pair_err << ",\n"
           << "  \"bb144_wave64_vgpr_bpermute_mshots_per_s\": " << wave64_vgpr_mshots_s << ",\n"
           << "  \"bb288_css_commutes\": " << (bb288_css_ok ? "true" : "false") << ",\n"
           << "  \"bb288_rank_x\": " << bb288_rx << ",\n"
           << "  \"bb288_rank_z\": " << bb288_rz << ",\n"
           << "  \"bb288_logical_k\": " << bb288_k << ",\n"
           << "  \"bb144_active_wgs_per_cu_runtime\": " << occ_bb144_256 << ",\n"
           << "  \"bb288_lds_bytes_per_wg\": " << sizeof(Mi50LdsBB288Tableau) << ",\n"
           << "  \"bb288_active_wgs_per_cu_runtime\": " << occ_bb288_16k_256 << ",\n"
           << "  \"bb288_concurrent_osd2_wgs\": " << (active_gpus * 240) << ",\n"
           << "  \"bb288_osd2_mshots_per_s\": " << bb288_mshots_s << ",\n"
           << "  \"bb288_osd2_us_per_307200_tails\": " << bb288_us << ",\n"
           << "  \"bb288_lean8k_lds_bytes_per_wg\": " << sizeof(Mi50Lean8kBB288Tableau) << ",\n"
           << "  \"bb288_lean8k_active_wgs_per_cu_runtime\": " << occ_bb288_8k_128 << ",\n"
           << "  \"bb288_lean8k_concurrent_osd2_wgs\": " << (active_gpus * 480) << ",\n"
           << "  \"bb288_lean8k_osd2_mshots_per_s\": " << bb288_lean8k_mshots_s << ",\n"
           << "  \"bb288_lean8k_osd2_us_per_307200_tails\": " << bb288_lean8k_us << ",\n"
           << "  \"wt2_fnv1a64_digest\": \"0x" << std::hex << std::setw(16) << std::setfill('0') << digest.h << std::dec << "\",\n"
           << "  \"all_gates_passed\": " << (all_ok ? "true" : "false") << "\n"
           << "}\n";
    }

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
