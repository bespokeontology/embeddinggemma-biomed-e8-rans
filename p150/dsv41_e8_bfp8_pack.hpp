// SPDX-License-Identifier: Apache-2.0
// Pure C++20 Wave 12 / Stage H2 Native Zero-HLUT4 E8-RANS4 -> Blackhole BFLOAT8_B Hardware Tile Packer
// Decodes v2_wave64_fast E8-RANS4 shards (W = C*U^T + E8*scale*col_rms, ZERO WHT128, ZERO HLUT4)
// and packs 16-tile 17,408 B Bfp8_b superblocks (1,088 B/tile, bit-exact with TT-Metal pack_as_bfp8_tiles).
#pragma once

#include "../src/dsv41_hlut4_pack.hpp"
#include "../src/safetensors_mmap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

namespace dsv41 {

inline constexpr uint32_t kE8P150Hidden = 5120u;
inline constexpr uint32_t kE8P150Inter  = 2304u;
inline constexpr uint32_t kE8P150Ishard = 768u;
inline constexpr uint32_t kE8P150Rank   = 24u;
inline constexpr uint32_t kE8P150SbBfp8Bytes = 17408u;

inline float e8_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline void decode_e8_block8_p150(
    uint32_t& x_state,
    const uint16_t*& word_ptr,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum,
    float sf,
    float out_v[8]) noexcept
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
    const float sh = 0.5f * float(coset);
    for (int k = 0; k < 7; ++k) out_v[k] = (float(int(syms[k]) - 16) + sh) * sf;
    out_v[7] = (float(int(u7) - 16) + sh) * sf;
}

// Bit-exact match with TT-Metal blockfloat_common.cpp convert_u32_to_bfp<Bfp8_b, false>(..., is_exp_a=false)
inline uint8_t f32_u32_to_bfp8_b(uint32_t u, uint32_t shared_exp) noexcept {
    const uint32_t exp = (u >> 23u) & 0xFFu;
    if (exp == 0u) return 0u;
    const uint32_t sign = (u >> 31u) & 1u;
    uint32_t man = (1u << 23u) | (u & 0x7FFFFFu);
    if (shared_exp > exp) {
        const uint32_t diff = shared_exp - exp;
        if (diff >= 32u) return 0u;
        man >>= diff;
    }
    constexpr uint32_t kShift = 17u;
    constexpr uint32_t kRoundMask = (1u << kShift) - 1u;
    constexpr uint32_t kTie = 1u << (kShift - 1u);
    const uint32_t round_val = man & kRoundMask;
    man >>= kShift;
    const uint32_t guard = man & 1u;
    if (round_val > kTie || (round_val == kTie && guard == 1u)) {
        ++man;
    }
    if (man > 0x7Fu) man = 0x7Fu;
    if (man == 0u) return 0u;
    return static_cast<uint8_t>((sign << 7u) | man);
}

// Packs W[n_base..n_base+31, k_base..k_base+31] transposed as B[rk, cn] = W[n_base+cn, k_base+rk]
// into one 1,088 B Blackhole Bfp8_b tile ([64 B shared exp | 1024 B face-ordered mantissas]).
inline void pack_tile_bfp8_b_transposed(
    const float* W,
    int W_cols,
    int n_base,
    int k_base,
    uint8_t* dst_1088) noexcept
{
    uint8_t* exp_dst = dst_1088;
    uint8_t* man_dst = dst_1088 + 64u;
    int row_idx = 0;
    for (int tr = 0; tr < 2; ++tr) {
        for (int tc = 0; tc < 2; ++tc) {
            const int n_f = n_base + tc * 16;
            for (int i = 0; i < 16; ++i) {
                const int k_g = k_base + tr * 16 + i;
                uint32_t u16[16];
                uint32_t max_exp = 0u;
                for (int j = 0; j < 16; ++j) {
                    const float v = W[size_t(n_f + j) * size_t(W_cols) + size_t(k_g)];
                    uint32_t u = 0u;
                    std::memcpy(&u, &v, sizeof(u));
                    u16[j] = u;
                    const uint32_t e = (u >> 23u) & 0xFFu;
                    if (e > max_exp) max_exp = e;
                }
                exp_dst[row_idx] = static_cast<uint8_t>(max_exp);
                uint8_t* mrow = man_dst + size_t(row_idx) * 16u;
                for (int j = 0; j < 16; ++j) {
                    mrow[j] = f32_u32_to_bfp8_b(u16[j], max_exp);
                }
                ++row_idx;
            }
        }
    }
}

struct E8Rans4ProjView {
    const uint16_t* u_layer_bf16 = nullptr;
    const uint16_t* c_coeff_bf16 = nullptr;
    const uint16_t* col_rms_bf16 = nullptr;
    const float*    row_max_scales = nullptr;
    const uint8_t*  scales_u8 = nullptr;
    const uint8_t*  slot_to_sym = nullptr;
    const uint32_t* freq_cum = nullptr;
    const uint32_t* init_states = nullptr;
    const uint8_t*  lane_lens = nullptr;
    const uint64_t* chunk_word_offsets = nullptr;
    const uint16_t* words = nullptr;
    std::vector<float> u_layer_f32;  // [5120, 24] pre-decoded once per layer
    std::vector<float> u_layer_t_f32; // [24, 5120] transposed for fast AVX2 C @ U^T
};

inline E8Rans4ProjView open_e8_proj_view(const SafetensorsMmap& st, const std::string& proj_name) {
    E8Rans4ProjView v{};
    const std::string tp = "e8_rans." + proj_name + ".";
    v.u_layer_bf16       = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));
    v.c_coeff_bf16       = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff"));
    v.col_rms_bf16       = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms"));
    v.row_max_scales     = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales"));
    v.scales_u8          = st.tensor_bytes(tp + "scales_u8");
    v.slot_to_sym        = st.tensor_bytes(tp + "slot_to_sym");
    v.freq_cum           = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    v.init_states        = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    v.lane_lens          = st.tensor_bytes(tp + "lane_lens");
    v.chunk_word_offsets = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    v.words              = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));

    v.u_layer_f32.resize(size_t(kE8P150Hidden) * kE8P150Rank);
    v.u_layer_t_f32.resize(size_t(kE8P150Rank) * kE8P150Hidden);
    for (uint32_t r = 0; r < kE8P150Hidden; ++r) {
        for (uint32_t k = 0; k < kE8P150Rank; ++k) {
            const float fv = e8_bf16_to_f32(v.u_layer_bf16[size_t(r) * kE8P150Rank + k]);
            v.u_layer_f32[size_t(r) * kE8P150Rank + k] = fv;
            v.u_layer_t_f32[size_t(k) * kE8P150Hidden + r] = fv;
        }
    }
    return v;
}

// Reconstructs W_tp for one TP card (tp in {0,1,2}):
//   - right_basis=true  (w1/w3): W_tp has shape [768, 5120] (rows [tp*768 .. (tp+1)*768))
//   - right_basis=false (w2):    W_tp has shape [5120, 768] (cols [tp*768 .. (tp+1)*768))
inline void reconstruct_e8_expert_tp_f32(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    bool is_down,
    int tp,
    std::vector<float>& W_tp) noexcept
{
    W_tp.resize(size_t(kE8P150Ishard) * size_t(kE8P150Hidden));
    if (!is_down) {
        // w1/w3: [768, 5120] = C[raw_eid, tp*768..+768, 24] @ U^T[24, 5120] + E8 * scale * col_rms
        alignas(32) float col_rms[kE8P150Hidden];
        const uint16_t* rms_src = v.col_rms_bf16 + size_t(raw_eid) * kE8P150Hidden;
        for (uint32_t c = 0; c < kE8P150Hidden; ++c) col_rms[c] = e8_bf16_to_f32(rms_src[c]);

        const uint32_t row_off = uint32_t(tp) * kE8P150Ishard;
        const uint16_t* c_base = v.c_coeff_bf16 + (size_t(raw_eid) * kE8P150Inter + row_off) * kE8P150Rank;
        for (uint32_t r = 0; r < kE8P150Ishard; ++r) {
            float* dst = W_tp.data() + size_t(r) * kE8P150Hidden;
            std::memset(dst, 0, size_t(kE8P150Hidden) * sizeof(float));
            const uint16_t* cr = c_base + size_t(r) * kE8P150Rank;
            for (uint32_t k = 0; k < kE8P150Rank; ++k) {
                const float cv = e8_bf16_to_f32(cr[k]);
                if (cv == 0.0f) continue;
                const float* uk = v.u_layer_t_f32.data() + size_t(k) * kE8P150Hidden;
                const __m256 vcv = _mm256_set1_ps(cv);
                for (uint32_t c = 0; c < kE8P150Hidden; c += 8u) {
                    _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(vcv, _mm256_loadu_ps(uk + c), _mm256_loadu_ps(dst + c)));
                }
            }
        }

        constexpr uint32_t kChunksPerExp = kE8P150Inter / 2u;  // 1152
        constexpr uint32_t kChunksPerTp  = kE8P150Ishard / 2u; // 384
        for (uint32_t rc_loc = 0; rc_loc < kChunksPerTp; ++rc_loc) {
            const uint32_t rc = uint32_t(tp) * kChunksPerTp + rc_loc;
            const uint32_t r_loc = rc_loc * 2u;
            const uint32_t r_glb = rc * 2u;
            const size_t gch = size_t(raw_eid) * kChunksPerExp + rc;
            const float rmax0 = v.row_max_scales[size_t(raw_eid) * kE8P150Inter + r_glb + 0u];
            const float rmax1 = v.row_max_scales[size_t(raw_eid) * kE8P150Inter + r_glb + 1u];
            const uint8_t* rsc0 = v.scales_u8 + (size_t(raw_eid) * kE8P150Inter + r_glb + 0u) * (kE8P150Hidden / 32u);
            const uint8_t* rsc1 = v.scales_u8 + (size_t(raw_eid) * kE8P150Inter + r_glb + 1u) * (kE8P150Hidden / 32u);
            const uint32_t* init_p = v.init_states + gch * 64ULL;
            const uint8_t*  llen_p = v.lane_lens   + gch * 64ULL;
            const uint16_t* ch_w   = v.words       + v.chunk_word_offsets[gch];

            float* dst0 = W_tp.data() + size_t(r_loc + 0u) * kE8P150Hidden;
            float* dst1 = W_tp.data() + size_t(r_loc + 1u) * kE8P150Hidden;
            uint32_t cur_off = 0u;
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                uint32_t x_st = init_p[lane];
                const uint16_t* wp = ch_w + cur_off;
                cur_off += uint32_t(llen_p[lane]);
                for (uint32_t step = 0u; step < 10u; ++step) {
                    const uint32_t cb = (step << 9u) + (lane << 3u);
                    const float sf = (float(rsc0[cb >> 5u]) / 255.0f) * rmax0;
                    alignas(32) float ve[8];
                    decode_e8_block8_p150(x_st, wp, v.slot_to_sym, v.freq_cum, sf, ve);
                    const __m256 vw = _mm256_mul_ps(_mm256_load_ps(ve), _mm256_loadu_ps(col_rms + cb));
                    _mm256_storeu_ps(dst0 + cb, _mm256_add_ps(_mm256_loadu_ps(dst0 + cb), vw));
                }
                for (uint32_t step = 0u; step < 10u; ++step) {
                    const uint32_t cb = (step << 9u) + (lane << 3u);
                    const float sf = (float(rsc1[cb >> 5u]) / 255.0f) * rmax1;
                    alignas(32) float ve[8];
                    decode_e8_block8_p150(x_st, wp, v.slot_to_sym, v.freq_cum, sf, ve);
                    const __m256 vw = _mm256_mul_ps(_mm256_load_ps(ve), _mm256_loadu_ps(col_rms + cb));
                    _mm256_storeu_ps(dst1 + cb, _mm256_add_ps(_mm256_loadu_ps(dst1 + cb), vw));
                }
            }
        }
    } else {
        // w2: [5120, 768] = U[5120, 24] @ C_tp^T[24, 768] + E8 * scale * col_rms
        const uint32_t c_off = uint32_t(tp) * kE8P150Ishard;
        alignas(32) float col_rms_tp[kE8P150Ishard];
        const uint16_t* rms_src = v.col_rms_bf16 + size_t(raw_eid) * kE8P150Inter + c_off;
        for (uint32_t c = 0; c < kE8P150Ishard; ++c) col_rms_tp[c] = e8_bf16_to_f32(rms_src[c]);

        // Transpose C_tp[768, 24] -> C_tp_t[24, 768] for AVX2 row broadcast
        alignas(32) float c_tp_t[kE8P150Rank][kE8P150Ishard];
        const uint16_t* c_base = v.c_coeff_bf16 + (size_t(raw_eid) * kE8P150Inter + c_off) * kE8P150Rank;
        for (uint32_t c = 0; c < kE8P150Ishard; ++c) {
            for (uint32_t k = 0; k < kE8P150Rank; ++k) {
                c_tp_t[k][c] = e8_bf16_to_f32(c_base[size_t(c) * kE8P150Rank + k]);
            }
        }
        for (uint32_t r = 0; r < kE8P150Hidden; ++r) {
            float* dst = W_tp.data() + size_t(r) * kE8P150Ishard;
            std::memset(dst, 0, size_t(kE8P150Ishard) * sizeof(float));
            const float* ur = v.u_layer_f32.data() + size_t(r) * kE8P150Rank;
            for (uint32_t k = 0; k < kE8P150Rank; ++k) {
                const float uv = ur[k];
                if (uv == 0.0f) continue;
                const __m256 vuv = _mm256_set1_ps(uv);
                const float* ck = c_tp_t[k];
                for (uint32_t c = 0; c < kE8P150Ishard; c += 8u) {
                    _mm256_storeu_ps(dst + c, _mm256_fmadd_ps(vuv, _mm256_load_ps(ck + c), _mm256_loadu_ps(dst + c)));
                }
            }
        }

        constexpr uint32_t kDnChunks = kE8P150Hidden / 16u;  // 320
        constexpr uint32_t kChunksPerExp = 3u * kDnChunks;   // 960
        for (uint32_t rc = 0; rc < kDnChunks; ++rc) {
            const uint32_t r0 = rc * 16u;
            const size_t gch = size_t(raw_eid) * kChunksPerExp + size_t(tp) * kDnChunks + rc;
            const float* rmax_base = v.row_max_scales + size_t(raw_eid) * kE8P150Hidden + r0;
            const uint8_t* sc_base = v.scales_u8 + (size_t(raw_eid) * kE8P150Hidden + r0) * (kE8P150Inter / 32u);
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
                    const float rmax_e = rmax_base[rr_even];
                    const float rmax_o = rmax_base[rr_odd];
                    const uint8_t* rsc_e = sc_base + size_t(rr_even) * (kE8P150Inter / 32u);
                    const uint8_t* rsc_o = sc_base + size_t(rr_odd)  * (kE8P150Inter / 32u);
                    for (int ph = 0; ph < 3; ++ph) {
                        const bool is_odd = (ph == 2) || (ph == 1 && lane >= 32u);
                        const uint32_t cb_loc = (ph == 0) ? (lane << 3u)
                                              : (ph == 2) ? (256u + (lane << 3u))
                                              : (lane >= 32u ? ((lane - 32u) << 3u) : (512u + (lane << 3u)));
                        const uint32_t cb = c_off + cb_loc;
                        const float sf = is_odd ? ((float(rsc_o[cb >> 5u]) / 255.0f) * rmax_o)
                                                : ((float(rsc_e[cb >> 5u]) / 255.0f) * rmax_e);
                        alignas(32) float ve[8];
                        decode_e8_block8_p150(x_st, wp, v.slot_to_sym, v.freq_cum, sf, ve);
                        const int rr = is_odd ? rr_odd : rr_even;
                        float* dst = W_tp.data() + size_t(r0 + uint32_t(rr)) * kE8P150Ishard + cb_loc;
                        const __m256 vw = _mm256_mul_ps(_mm256_load_ps(ve), _mm256_loadu_ps(col_rms_tp + cb_loc));
                        _mm256_storeu_ps(dst, _mm256_add_ps(_mm256_loadu_ps(dst), vw));
                    }
                }
            }
        }
    }
}

// Packs one expert's E8-RANS4 projection into 3 TP cards x 240 superblocks x 17,408 B Bfp8_b
inline void pack_e8_expert_tp3_bfp8_b(
    const E8Rans4ProjView& v,
    uint32_t raw_eid,
    bool is_down,
    uint8_t* tp_dst[3],
    std::vector<float>& scratch_w_tp) noexcept
{
    const int nt4    = is_down ? 40 : 6;
    const int kt4    = is_down ? 6  : 40;
    const int W_cols = is_down ? int(kE8P150Ishard) : int(kE8P150Hidden);
    for (int tp = 0; tp < 3; ++tp) {
        reconstruct_e8_expert_tp_f32(v, raw_eid, is_down, tp, scratch_w_tp);
        uint8_t* dst = tp_dst[tp];
        for (int nb4 = 0; nb4 < nt4; ++nb4) {
            for (int kb4 = 0; kb4 < kt4; ++kb4) {
                uint8_t* pg = dst + size_t(nb4 * kt4 + kb4) * kE8P150SbBfp8Bytes;
                for (int ks = 0; ks < 4; ++ks) {
                    for (int ns = 0; ns < 4; ++ns) {
                        pack_tile_bfp8_b_transposed(
                            scratch_w_tp.data(), W_cols,
                            (nb4 * 4 + ns) * 32, (kb4 * 4 + ks) * 32,
                            pg + size_t(ks * 4 + ns) * 1088ULL);
                    }
                }
            }
        }
    }
}

// Exact FP64 CPU reference for one native E8-RANS4 expert (ZERO WHT128, ZERO HLUT4!)
inline void cpu_ref_e8_expert_f64(
    const E8Rans4ProjView& v1,
    const E8Rans4ProjView& v3,
    const E8Rans4ProjView& v2,
    uint32_t raw_eid,
    const float* x_raw,
    float weight,
    std::vector<double>& y_acc)
{
    std::vector<float> w_tp;
    std::vector<double> z_full(kE8P150Inter, 0.0);
    for (int tp = 0; tp < 3; ++tp) {
        reconstruct_e8_expert_tp_f32(v1, raw_eid, false, tp, w_tp);
        std::vector<double> g_tp(kE8P150Ishard, 0.0);
        for (uint32_t r = 0; r < kE8P150Ishard; ++r) {
            double s = 0.0;
            const float* wr = w_tp.data() + size_t(r) * kE8P150Hidden;
            for (uint32_t c = 0; c < kE8P150Hidden; ++c) s += double(wr[c]) * double(x_raw[c]);
            g_tp[r] = s;
        }
        reconstruct_e8_expert_tp_f32(v3, raw_eid, false, tp, w_tp);
        for (uint32_t r = 0; r < kE8P150Ishard; ++r) {
            double s = 0.0;
            const float* wr = w_tp.data() + size_t(r) * kE8P150Hidden;
            for (uint32_t c = 0; c < kE8P150Hidden; ++c) s += double(wr[c]) * double(x_raw[c]);
            z_full[size_t(tp) * kE8P150Ishard + r] = double(dsv41_swiglu_scalar(float(g_tp[r]), float(s)));
        }
    }
    for (int tp = 0; tp < 3; ++tp) {
        reconstruct_e8_expert_tp_f32(v2, raw_eid, true, tp, w_tp);
        const double* z_tp = z_full.data() + size_t(tp) * kE8P150Ishard;
        for (uint32_t r = 0; r < kE8P150Hidden; ++r) {
            double s = 0.0;
            const float* wr = w_tp.data() + size_t(r) * kE8P150Ishard;
            for (uint32_t c = 0; c < kE8P150Ishard; ++c) s += double(wr[c]) * z_tp[c];
            y_acc[r] += double(weight) * s;
        }
    }
}

}  // namespace dsv41
