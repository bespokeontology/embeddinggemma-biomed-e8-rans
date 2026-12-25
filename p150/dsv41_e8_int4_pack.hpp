// SPDX-License-Identifier: Apache-2.0
// Pure C++20 Wave 12 / Stage H2 Milestone 3: 100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 + Inline Outliers + Rank-24 Packer
// Decodes v2_wave64_fast E8-RANS4 shards into self-contained 10,752 B superblocks (168 x 64 B NOC aligned):
//   [0..4095]     nib0 (ks in {0,1}, ns in {0..3}, u4 = clamp(q,-8,+7)+8)
//   [4096..8191]  nib1 (ks in {2,3}, ns in {0..3}, u4 = clamp(q,-8,+7)+8)
//   [8192..8447]  coset (4 K-tiles x 64 B: byte[ks*64 + (n>>1)], low nibble=even n, high nibble=odd n; bit g=coset[g*8..g*8+7])
//   [8448..9471]  sf_bf16 (4 K-tiles x 128 N-rows x uint16 BF16 pre-multiplied (scales_u8/255)*row_max)
//   [9472..9727]  col_rms_bf16 (4 K-tiles x 32 K-cols x uint16 BF16)
//   [9728..10751] outliers (uint32 count <= 255 + count x uint32 ((exact_bf16 << 16) | ((ks*4+ns)<<10) | tensix_tile_offset(rk, cn)))
// Plus separate tilized BF16 activation-side rank-24 matrices (U_layer [5120,32]/[32,5120] and C_tp [32,768]/[768,32])!
#pragma once

#include "dsv41_e8_bfp8_pack.hpp"
#include "dsv41_p150_l1.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {

struct E8Int4Scratch {
    std::vector<int8_t>  q_tp;      // [N_tp, K_tp] raw E8 q in [-16..+15]
    std::vector<uint8_t> c_tp;      // [N_tp, K_tp / 8] coset bit 0/1
    std::vector<float>   sf_tp;     // [N_tp, K_tp / 32] exact FP32 sf
    std::vector<uint16_t> col_rms;  // [K_tp] BF16
};

inline void decode_e8_block8_q_coset_p150(
    uint32_t& x_state,
    const uint16_t*& word_ptr,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum,
    int8_t out_q[8],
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
    const uint32_t coset = uint32_t(syms[7]) & 1u;
    const uint32_t u7 = (uint32_t(syms[7]) & ~1u) | gf2;
    out_coset = static_cast<uint8_t>(coset);
    for (int k = 0; k < 7; ++k) out_q[k] = static_cast<int8_t>(int(syms[k]) - 16);
    out_q[7] = static_cast<int8_t>(int(u7) - 16);
}

inline void decode_e8_residual_raw_tp(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    bool is_down,
    int tp,
    E8Int4Scratch& sc) noexcept
{
    const uint32_t N = is_down ? kE8P150Hidden : kE8P150Ishard;
    const uint32_t K = is_down ? kE8P150Ishard : kE8P150Hidden;
    sc.q_tp.resize(size_t(N) * size_t(K));
    sc.c_tp.resize(size_t(N) * size_t(K / 8u));
    sc.sf_tp.resize(size_t(N) * size_t(K / 32u));
    sc.col_rms.resize(size_t(K));

    if (!is_down) {
        const uint16_t* rms_src = v.col_rms_bf16 + size_t(raw_eid) * kE8P150Hidden;
        std::memcpy(sc.col_rms.data(), rms_src, size_t(kE8P150Hidden) * sizeof(uint16_t));

        constexpr uint32_t kChunksPerExp = kE8P150Inter / 2u;   // 1152
        constexpr uint32_t kChunksPerTp  = kE8P150Ishard / 2u;  // 384
        for (uint32_t rc_loc = 0u; rc_loc < kChunksPerTp; ++rc_loc) {
            const uint32_t rc = uint32_t(tp) * kChunksPerTp + rc_loc;
            const uint32_t r_loc = rc_loc * 2u;
            const uint32_t r_glb = rc * 2u;
            const size_t gch = size_t(raw_eid) * kChunksPerExp + rc;
            const float rmax0 = v.row_max_scales[size_t(raw_eid) * kE8P150Inter + r_glb + 0u];
            const float rmax1 = v.row_max_scales[size_t(raw_eid) * kE8P150Inter + r_glb + 1u];
            const uint8_t* rsc0 = v.scales_u8 + (size_t(raw_eid) * kE8P150Inter + r_glb + 0u) * (kE8P150Hidden / 32u);
            const uint8_t* rsc1 = v.scales_u8 + (size_t(raw_eid) * kE8P150Inter + r_glb + 1u) * (kE8P150Hidden / 32u);
            float* sf0 = sc.sf_tp.data() + size_t(r_loc + 0u) * (kE8P150Hidden / 32u);
            float* sf1 = sc.sf_tp.data() + size_t(r_loc + 1u) * (kE8P150Hidden / 32u);
            for (uint32_t b = 0u; b < kE8P150Hidden / 32u; ++b) {
                sf0[b] = (float(rsc0[b]) / 255.0f) * rmax0;
                sf1[b] = (float(rsc1[b]) / 255.0f) * rmax1;
            }

            const uint32_t* init_p = v.init_states + gch * 64ULL;
            const uint8_t*  llen_p = v.lane_lens   + gch * 64ULL;
            const uint16_t* ch_w   = v.words       + v.chunk_word_offsets[gch];
            int8_t*  q0 = sc.q_tp.data() + size_t(r_loc + 0u) * kE8P150Hidden;
            int8_t*  q1 = sc.q_tp.data() + size_t(r_loc + 1u) * kE8P150Hidden;
            uint8_t* c0 = sc.c_tp.data() + size_t(r_loc + 0u) * (kE8P150Hidden / 8u);
            uint8_t* c1 = sc.c_tp.data() + size_t(r_loc + 1u) * (kE8P150Hidden / 8u);

            uint32_t cur_off = 0u;
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                uint32_t x_st = init_p[lane];
                const uint16_t* wp = ch_w + cur_off;
                cur_off += uint32_t(llen_p[lane]);
                for (uint32_t step = 0u; step < 10u; ++step) {
                    const uint32_t cb = (step << 9u) + (lane << 3u);
                    decode_e8_block8_q_coset_p150(x_st, wp, v.slot_to_sym, v.freq_cum, q0 + cb, c0[cb >> 3u]);
                }
                for (uint32_t step = 0u; step < 10u; ++step) {
                    const uint32_t cb = (step << 9u) + (lane << 3u);
                    decode_e8_block8_q_coset_p150(x_st, wp, v.slot_to_sym, v.freq_cum, q1 + cb, c1[cb >> 3u]);
                }
            }
        }
    } else {
        const uint32_t c_off = uint32_t(tp) * kE8P150Ishard;
        const uint16_t* rms_src = v.col_rms_bf16 + size_t(raw_eid) * kE8P150Inter + c_off;
        std::memcpy(sc.col_rms.data(), rms_src, size_t(kE8P150Ishard) * sizeof(uint16_t));

        constexpr uint32_t kDnChunks = kE8P150Hidden / 16u;  // 320
        constexpr uint32_t kChunksPerExp = 3u * kDnChunks;   // 960
        for (uint32_t rc = 0u; rc < kDnChunks; ++rc) {
            const uint32_t r0 = rc * 16u;
            const size_t gch = size_t(raw_eid) * kChunksPerExp + size_t(tp) * kDnChunks + rc;
            const float* rmax_base = v.row_max_scales + size_t(raw_eid) * kE8P150Hidden + r0;
            const uint8_t* sc_base = v.scales_u8 + (size_t(raw_eid) * kE8P150Hidden + r0) * (kE8P150Inter / 32u);
            for (uint32_t rr = 0u; rr < 16u; ++rr) {
                const float rmax = rmax_base[rr];
                const uint8_t* rsc = sc_base + size_t(rr) * (kE8P150Inter / 32u) + (c_off >> 5u);
                float* sf_dst = sc.sf_tp.data() + size_t(r0 + rr) * (kE8P150Ishard / 32u);
                for (uint32_t b = 0u; b < kE8P150Ishard / 32u; ++b) {
                    sf_dst[b] = (float(rsc[b]) / 255.0f) * rmax;
                }
            }

            const uint32_t* init_p = v.init_states + gch * 64ULL;
            const uint8_t*  llen_p = v.lane_lens   + gch * 64ULL;
            const uint16_t* ch_w   = v.words       + v.chunk_word_offsets[gch];
            uint32_t cur_off = 0u;
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                uint32_t x_st = init_p[lane];
                const uint16_t* wp = ch_w + cur_off;
                cur_off += uint32_t(llen_p[lane]);
                for (int rp = 0; rp < 8; ++rp) {
                    const int rr_even = rp * 2;
                    const int rr_odd  = rr_even + 1;
                    for (int ph = 0; ph < 3; ++ph) {
                        const bool is_odd = (ph == 2) || (ph == 1 && lane >= 32u);
                        const uint32_t cb_loc = (ph == 0) ? (lane << 3u)
                                              : (ph == 2) ? (256u + (lane << 3u))
                                              : (lane >= 32u ? ((lane - 32u) << 3u) : (512u + (lane << 3u)));
                        const uint32_t r_glb = r0 + uint32_t(is_odd ? rr_odd : rr_even);
                        int8_t* qd  = sc.q_tp.data() + size_t(r_glb) * kE8P150Ishard + cb_loc;
                        uint8_t& cd = sc.c_tp[size_t(r_glb) * (kE8P150Ishard / 8u) + (cb_loc >> 3u)];
                        decode_e8_block8_q_coset_p150(x_st, wp, v.slot_to_sym, v.freq_cum, qd, cd);
                    }
                }
            }
        }
    }
}

// Packs one expert's E8-RANS4 residual into 3 TP cards x 240 superblocks x 10,752 B self-contained E8-Int4 pages!
inline void pack_e8_expert_tp3_int4(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    bool is_down,
    uint8_t* tp_dst[3],
    const std::array<std::array<uint16_t, 32>, 32>& t_lut,
    E8Int4Scratch& sc) noexcept
{
    const int nt4 = is_down ? 40 : 6;
    const int kt4 = is_down ? 6  : 40;
    const int K   = is_down ? int(kE8P150Ishard) : int(kE8P150Hidden);
    const int K8  = K / 8;
    const int K32 = K / 32;

    for (int tp = 0; tp < 3; ++tp) {
        decode_e8_residual_raw_tp(v, raw_eid, is_down, tp, sc);
        float col_rms_f32[kE8P150Hidden];
        for (int c = 0; c < K; ++c) col_rms_f32[c] = e8_bf16_to_f32(sc.col_rms[size_t(c)]);

        uint8_t* dst = tp_dst[tp];
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            const int n_base = nb4 * 128;
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                const int k_base = kb4 * 128;
                uint8_t* pg = dst + size_t(nb4 * kt4 + kb4) * kP150E8Int4PageBytes;

                uint32_t* w_nib0   = reinterpret_cast<uint32_t*>(pg + 0u);
                uint32_t* w_nib1   = reinterpret_cast<uint32_t*>(pg + 4096u);
                uint8_t*  cos_dst  = pg + 8192u;
                uint16_t* sf_dst   = reinterpret_cast<uint16_t*>(pg + 8448u);
                uint16_t* rms_dst  = reinterpret_cast<uint16_t*>(pg + 9472u);
                uint32_t* out_dst  = reinterpret_cast<uint32_t*>(pg + 9728u);

                // 1. Pack col_rms_bf16 [128]
                std::memcpy(rms_dst, sc.col_rms.data() + k_base, 128u * sizeof(uint16_t));

                // 2. Pack sf_bf16 [4 K-tiles x 128 N-rows] & pre-swizzled coset [2 halves x 4 g x 32 cn]
                // cos_dst[half*128 + g*32 + cn] = 8-bit bitmask (bit kl*4+ns = coset for (half*2+kl, ns, cn, g))
                for (int ks = 0; ks < 4; ++ks) {
                    const int k_blk32 = kb4 * 4 + ks;
                    uint16_t* sf_k = sf_dst + ks * 128;
                    for (int nl = 0; nl < 128; ++nl) {
                        const int n = n_base + nl;
                        sf_k[nl] = f32_to_bf16_rne(sc.sf_tp[size_t(n) * size_t(K32) + size_t(k_blk32)]);
                    }
                }
                for (int half = 0; half < 2; ++half) {
                    uint8_t* cos_h = cos_dst + half * 128;
                    for (int g = 0; g < 4; ++g) {
                        const int kb8_0 = (kb4 * 4 + half * 2 + 0) * 4 + g;
                        const int kb8_1 = (kb4 * 4 + half * 2 + 1) * 4 + g;
                        uint8_t* dst_g = cos_h + g * 32;
                        for (int cn = 0; cn < 32; ++cn) {
                            uint8_t mask = 0u;
                            for (int ns = 0; ns < 4; ++ns) {
                                const int n = n_base + ns * 32 + cn;
                                const uint8_t* cn_row = sc.c_tp.data() + size_t(n) * size_t(K8);
                                mask |= static_cast<uint8_t>((cn_row[kb8_0] & 1u) << ns);
                                mask |= static_cast<uint8_t>((cn_row[kb8_1] & 1u) << (4 + ns));
                            }
                            dst_g[cn] = mask;
                        }
                    }
                }

                // 3. Pack nib0, nib1 & collect sparse inline outliers (q < -8 || q > 7)
                uint32_t out_cnt = 0u;
                for (int rk = 0; rk < 32; ++rk) {
                    const auto& roff = t_lut[size_t(rk)];
                    for (int cn = 0; cn < 32; ++cn) {
                        const uint32_t tidx = roff[size_t(cn)];
                        uint32_t nib0 = 0u, nib1 = 0u;
                        for (int ks = 0; ks < 4; ++ks) {
                            const int kg = k_base + ks * 32 + rk;
                            const int k_blk32 = kb4 * 4 + ks;
                            const int k_blk8  = kg >> 3;
                            const float rms_k = col_rms_f32[kg];
                            for (int ns = 0; ns < 4; ++ns) {
                                const int ng = n_base + ns * 32 + cn;
                                const int q  = int(sc.q_tp[size_t(ng) * size_t(K) + size_t(kg)]);
                                int qc = q;
                                if (qc < -8 || qc > 7) {
                                    qc = (qc < -8) ? -8 : 7;
                                    if (out_cnt < kP150E8Int4MaxOutliersPerSb) {
                                        const uint8_t cb = sc.c_tp[size_t(ng) * size_t(K8) + size_t(k_blk8)];
                                        const float sf = sc.sf_tp[size_t(ng) * size_t(K32) + size_t(k_blk32)];
                                        const float w_exact = (float(q) + 0.5f * float(cb)) * sf * rms_k;
                                        const uint16_t bf = f32_to_bf16_rne(w_exact);
                                        const uint32_t tile_idx = uint32_t(ks * 4 + ns);
                                        const uint32_t pos14 = (tile_idx << 10u) | tidx;
                                        out_dst[1u + out_cnt++] = (uint32_t(bf) << 16u) | pos14;
                                    }
                                }
                                const uint32_t u4 = uint32_t(qc + 8) & 0xFu;
                                if (ks < 2) nib0 |= (u4 << (4u * uint32_t(ks * 4 + ns)));
                                else        nib1 |= (u4 << (4u * uint32_t((ks - 2) * 4 + ns)));
                            }
                        }
                        w_nib0[tidx] = nib0;
                        w_nib1[tidx] = nib1;
                    }
                }
                out_dst[0] = out_cnt;
                if (out_cnt < kP150E8Int4MaxOutliersPerSb) {
                    std::memset(out_dst + 1u + out_cnt, 0,
                                size_t(kP150E8Int4MaxOutliersPerSb - out_cnt) * sizeof(uint32_t));
                }
            }
        }
    }
}

// Packs U_layer for w1/w3 as [160 tiles] BFLOAT16 TILE representing [5120, 32] (cols 24..31 = 0)
// so x[32, 5120] @ U[5120, 32] = a[32, 32] directly in 160 matmul_block steps!
inline void pack_e8_u_layer_gu_tiles(
    const E8Rans4ProjView& v,
    const std::array<std::array<uint16_t, 32>, 32>& t_lut,
    uint16_t* dst_160_tiles) noexcept
{
    std::memset(dst_160_tiles, 0, 160ULL * 1024ULL * sizeof(uint16_t));
    for (uint32_t kt = 0u; kt < 160u; ++kt) {
        uint16_t* tile = dst_160_tiles + size_t(kt) * 1024u;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint16_t* src = v.u_layer_bf16 + size_t(kt * 32u + r) * kE8P150Rank;
            const auto& roff = t_lut[r];
            for (uint32_t c = 0u; c < kE8P150Rank; ++c) {
                tile[roff[c]] = src[c];
            }
        }
    }
}

// Packs U2^T for w2 as [160 tiles] BFLOAT16 TILE representing [32, 5120] (rows 24..31 = 0)
// so beta[32, 32] @ U2^T[32, 5120] = y_lr[32, 5120] directly in 1 matmul_block step per N-tile!
inline void pack_e8_u_layer_down_tiles(
    const E8Rans4ProjView& v,
    const std::array<std::array<uint16_t, 32>, 32>& t_lut,
    uint16_t* dst_160_tiles) noexcept
{
    std::memset(dst_160_tiles, 0, 160ULL * 1024ULL * sizeof(uint16_t));
    for (uint32_t nt = 0u; nt < 160u; ++nt) {
        uint16_t* tile = dst_160_tiles + size_t(nt) * 1024u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const uint16_t* src = v.u_layer_bf16 + size_t(nt * 32u + c) * kE8P150Rank;
            for (uint32_t r = 0u; r < kE8P150Rank; ++r) {
                tile[t_lut[r][c]] = src[r];
            }
        }
    }
}

// Packs C_tp^T for w1/w3 as [24 tiles] BFLOAT16 TILE representing [32, 768] (rows 24..31 = 0)
// so a[32, 32] @ C_tp^T[32, 768] = g_lr[32, 768] directly!
inline void pack_e8_c_gu_tp3_tiles(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    const std::array<std::array<uint16_t, 32>, 32>& t_lut,
    uint16_t* tp_dst[3]) noexcept
{
    for (int tp = 0; tp < 3; ++tp) {
        uint16_t* dst = tp_dst[tp];
        std::memset(dst, 0, 24ULL * 1024ULL * sizeof(uint16_t));
        const uint32_t row_off = uint32_t(tp) * kE8P150Ishard;
        const uint16_t* c_base = v.c_coeff_bf16 + (size_t(raw_eid) * kE8P150Inter + row_off) * kE8P150Rank;
        for (uint32_t nt = 0u; nt < 24u; ++nt) {
            uint16_t* tile = dst + size_t(nt) * 1024u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                const uint16_t* src = c_base + size_t(nt * 32u + c) * kE8P150Rank;
                for (uint32_t r = 0u; r < kE8P150Rank; ++r) {
                    tile[t_lut[r][c]] = src[r];
                }
            }
        }
    }
}

// Packs C2_tp for w2 as [24 tiles] BFLOAT16 TILE representing [768, 32] (cols 24..31 = 0)
// so z_tp[32, 768] @ C2_tp[768, 32] = beta[32, 32] directly!
inline void pack_e8_c_down_tp3_tiles(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    const std::array<std::array<uint16_t, 32>, 32>& t_lut,
    uint16_t* tp_dst[3]) noexcept
{
    for (int tp = 0; tp < 3; ++tp) {
        uint16_t* dst = tp_dst[tp];
        std::memset(dst, 0, 24ULL * 1024ULL * sizeof(uint16_t));
        const uint32_t col_off = uint32_t(tp) * kE8P150Ishard;
        const uint16_t* c_base = v.c_coeff_bf16 + (size_t(raw_eid) * kE8P150Inter + col_off) * kE8P150Rank;
        for (uint32_t kt = 0u; kt < 24u; ++kt) {
            uint16_t* tile = dst + size_t(kt) * 1024u;
            for (uint32_t r = 0u; r < 32u; ++r) {
                const uint16_t* src = c_base + size_t(kt * 32u + r) * kE8P150Rank;
                const auto& roff = t_lut[r];
                for (uint32_t c = 0u; c < kE8P150Rank; ++c) {
                    tile[roff[c]] = src[c];
                }
            }
        }
    }
}

}  // namespace dsv41
