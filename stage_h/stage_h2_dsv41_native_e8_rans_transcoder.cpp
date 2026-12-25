// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H2 Pure-C++17 Native Zero-HLUT4
// DeepSeek-V4.1-Flash-1214 (782B, 15,744 Routed Experts: 40L x 384 + 3 MTP x 128)
// Clean-Upstream MXFP4/UE8M0 -> Shared Rank-24 Dumitrescu + 8D Gosset E8 + 64-Lane rANS64
// Dual-Tier (E8-RANS4 & E8-RANS3) Streaming Transcoder + Disk Round-Trip & FP64 SwiGLU Verifier.
// Zero Python. Zero WHT128. Zero HLUT4. Zero double-quantization. Zero -0.0 sign leaks.

#include "safetensors_mmap.hpp"
#include "stage_h_e8_rans_codec.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kDsv41Hidden     = 5120;
constexpr int kDsv41Inter      = 2304;
constexpr int kDsv41SharedRank = 24;
constexpr int kGroupSize       = 32;

// Exact upstream MXFP4 (E2M1) + UE8M0 block-32 scale dequantizer (bit-exact match to dsv41_wave11_pack.cpp)
static void dequant_mxfp4_f32(
    const uint8_t* wb,
    const uint8_t* sb,
    int rows,
    int cols,
    std::vector<float>& out)
{
    static constexpr float kE2M1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    out.resize(size_t(rows) * size_t(cols));
    const int ng = cols / 32;
    const int row_wbytes = cols / 2;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* wrow = wb + size_t(r) * size_t(row_wbytes);
        const uint8_t* srow = sb + size_t(r) * size_t(ng);
        float* orow = out.data() + size_t(r) * size_t(cols);
        for (int g = 0; g < ng; ++g) {
            const uint8_t e8 = srow[g];
            float sc = 0.0f;
            if (e8 < 255U) {
                const uint32_t bits = (e8 == 0U) ? 0x00400000U : (uint32_t(e8) << 23U);
                std::memcpy(&sc, &bits, 4);
            }
            const uint8_t* wg = wrow + size_t(g) * 16U;
            float* og = orow + size_t(g) * 32U;
            for (int b = 0; b < 16; ++b) {
                const uint8_t byte = wg[b];
                og[2 * b + 0] = kE2M1[byte & 0x0FU] * sc;
                og[2 * b + 1] = kE2M1[byte >> 4U]   * sc;
            }
        }
    }
}

static void mgs_orthonormalize_cols(std::vector<float>& Q, int m, int r) {
    for (int k = 0; k < r; ++k) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j < k; ++j) {
                double dot = 0.0;
                for (int i = 0; i < m; ++i) {
                    dot += double(Q[size_t(i) * size_t(r) + size_t(j)]) *
                           double(Q[size_t(i) * size_t(r) + size_t(k)]);
                }
                const float df = float(dot);
                for (int i = 0; i < m; ++i) {
                    Q[size_t(i) * size_t(r) + size_t(k)] -= df * Q[size_t(i) * size_t(r) + size_t(j)];
                }
            }
        }
        double nrm = 0.0;
        for (int i = 0; i < m; ++i) {
            const double v = double(Q[size_t(i) * size_t(r) + size_t(k)]);
            nrm += v * v;
        }
        const float inv = (nrm > 1e-24) ? float(1.0 / std::sqrt(nrm)) : 0.0f;
        for (int i = 0; i < m; ++i) Q[size_t(i) * size_t(r) + size_t(k)] *= inv;
    }
}

// Compute shared Dumitrescu orthonormal basis [5120 x rank] across 16 stratified experts in a layer.
// right_basis == true  (w1/w3: [2304 x 5120]): right singular subspace V [5120 x rank] via sum_e W_e^T (W_e V)
// right_basis == false (w2:    [5120 x 2304]): left  singular subspace U [5120 x rank] via sum_e W_e (W_e^T U)
static void build_shared_dumitrescu_basis_5120(
    const dsv41::SafetensorsMmap& st,
    const std::string& pfx,
    const std::string& proj_name,
    int total_experts,
    bool right_basis,
    int rank,
    std::vector<uint16_t>& out_bf16,
    std::vector<float>& out_q_f32)
{
    const int kDim = kDsv41Hidden;
    const int kOther = kDsv41Inter;
    const int rows = right_basis ? kOther : kDim;
    const int cols = right_basis ? kDim : kOther;

    // 16 stratified sample experts
    std::vector<int> sample_ids;
    const int n_samples = std::min(16, total_experts);
    for (int s = 0; s < n_samples; ++s) {
        sample_ids.push_back((s * total_experts) / n_samples);
    }

    // Dequantize sample experts once in parallel (16 * 45 MB = 720 MB)
    std::vector<std::vector<float>> samples(sample_ids.size());
    #pragma omp parallel for schedule(static)
    for (int s = 0; s < n_samples; ++s) {
        const std::string ep = pfx + ".ffn.experts." + std::to_string(sample_ids[size_t(s)]) + "." + proj_name;
        dequant_mxfp4_f32(st.tensor_bytes(ep + ".weight"), st.tensor_bytes(ep + ".scale"), rows, cols, samples[size_t(s)]);
    }

    std::vector<float> Q(size_t(kDim) * size_t(rank), 0.0f);
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t(right_basis ? 1 : 2) << 32U) ^ uint64_t(total_experts);
    for (char ch : pfx + proj_name) rng = (rng ^ uint64_t(uint8_t(ch))) * 0x100000001b3ULL;
    auto next_f = [&]() -> float {
        rng ^= rng >> 12U; rng ^= rng << 25U; rng ^= rng >> 27U;
        const uint64_t v = rng * 0x2545F4914F6CDD1DULL;
        return float(double(v >> 11U) * (1.0 / 9007199254740992.0)) - 0.5f;
    };
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = next_f();
    mgs_orthonormalize_cols(Q, kDim, rank);

    // 3 power iterations across all 16 sampled experts
    for (int it = 0; it < 3; ++it) {
        std::vector<double> Z_acc(size_t(kDim) * size_t(rank), 0.0);
        #pragma omp parallel
        {
            std::vector<double> Z_loc(size_t(kDim) * size_t(rank), 0.0);
            std::vector<float> tmp(size_t(kOther) * size_t(rank), 0.0f);
            #pragma omp for schedule(static) nowait
            for (int s = 0; s < n_samples; ++s) {
                const float* W = samples[size_t(s)].data();
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                if (right_basis) {
                    // tmp [2304 x r] = W [2304 x 5120] * Q [5120 x r]
                    for (int r = 0; r < kOther; ++r) {
                        const float* wr = W + size_t(r) * size_t(kDim);
                        float* tr = tmp.data() + size_t(r) * size_t(rank);
                        for (int c = 0; c < kDim; ++c) {
                            const float wv = wr[c];
                            const float* qc = Q.data() + size_t(c) * size_t(rank);
                            for (int k = 0; k < rank; ++k) tr[k] += wv * qc[k];
                        }
                    }
                    // Z_loc [5120 x r] += W^T * tmp
                    for (int r = 0; r < kOther; ++r) {
                        const float* wr = W + size_t(r) * size_t(kDim);
                        const float* tr = tmp.data() + size_t(r) * size_t(rank);
                        for (int c = 0; c < kDim; ++c) {
                            const double wv = double(wr[c]);
                            double* zc = Z_loc.data() + size_t(c) * size_t(rank);
                            for (int k = 0; k < rank; ++k) zc[k] += wv * double(tr[k]);
                        }
                    }
                } else {
                    // w2: W [5120 x 2304], Q [5120 x r]
                    // tmp [2304 x r] = W^T * Q
                    for (int r = 0; r < kDim; ++r) {
                        const float* wr = W + size_t(r) * size_t(kOther);
                        const float* qr = Q.data() + size_t(r) * size_t(rank);
                        for (int c = 0; c < kOther; ++c) {
                            const float wv = wr[c];
                            float* tc = tmp.data() + size_t(c) * size_t(rank);
                            for (int k = 0; k < rank; ++k) tc[k] += wv * qr[k];
                        }
                    }
                    // Z_loc [5120 x r] += W * tmp
                    for (int r = 0; r < kDim; ++r) {
                        const float* wr = W + size_t(r) * size_t(kOther);
                        double* zr = Z_loc.data() + size_t(r) * size_t(rank);
                        for (int c = 0; c < kOther; ++c) {
                            const double wv = double(wr[c]);
                            const float* tc = tmp.data() + size_t(c) * size_t(rank);
                            for (int k = 0; k < rank; ++k) zr[k] += wv * double(tc[k]);
                        }
                    }
                }
            }
            #pragma omp critical
            {
                for (size_t i = 0; i < Z_acc.size(); ++i) Z_acc[i] += Z_loc[i];
            }
        }
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(Z_acc[i]);
        mgs_orthonormalize_cols(Q, kDim, rank);
    }

    out_bf16.resize(Q.size());
    out_q_f32.resize(Q.size());
    for (size_t i = 0; i < Q.size(); ++i) {
        out_bf16[i] = stage_h::f32_to_bf16_rne_canonical(Q[i]);
        out_q_f32[i] = stage_h::bf16_to_f32(out_bf16[i]);
    }
}

// Wave64-native lane-block rANS64 encoder:
// Every lane l in [0..63] encodes `steps_per_lane` contiguous 8D E8 blocks (8 symbols per step)
// so on gfx906 MI50 / Blackhole P150A / AVX2 each lane reconstructs its own 8D E8 block locally
// with ZERO cross-lane __shfl_xor and 100% coalesced 128-byte Wave64 refills!
static void encode_rans64_laneblock(
    const uint8_t* chunk_syms, // length = steps_per_lane * 64 * 8
    size_t steps_per_lane,
    const stage_h::RansTable4KiB& tbl,
    std::array<uint32_t, 64>& out_init_states,
    std::array<uint8_t, 64>& out_lane_lens,
    std::vector<uint16_t>& out_words)
{
    std::array<std::vector<uint16_t>, 64> lane_rev{};
    size_t total_w = 0;
    for (size_t lane = 0; lane < 64U; ++lane) {
        uint32_t x = stage_h::kRansL;
        auto& rev = lane_rev[lane];
        rev.reserve(steps_per_lane * 3U);
        for (size_t s = steps_per_lane; s-- > 0;) {
            const uint8_t* blk = chunk_syms + (s * 64U + lane) * 8U;
            for (int k = 7; k >= 0; --k) {
                const uint8_t sym = blk[k];
                const uint32_t fc = tbl.freq_cum_packed[sym];
                const uint32_t f  = fc & 0xFFFFU;
                const uint32_t c  = fc >> 16U;
                const uint32_t x_max = ((stage_h::kRansL >> stage_h::kRansScaleBits) << 16U) * f;
                while (x >= x_max) {
                    rev.push_back(uint16_t(x & 0xFFFFU));
                    x >>= 16U;
                }
                x = ((x / f) << stage_h::kRansScaleBits) + (x % f) + c;
            }
        }
        out_init_states[lane] = x;
        if (rev.size() > 255U) {
            throw std::runtime_error("rANS64 lane length overflowed uint8_t (>255 words)");
        }
        out_lane_lens[lane] = uint8_t(rev.size());
        total_w += rev.size();
    }
    out_words.resize(total_w);
    size_t pos = 0;
    for (size_t lane = 0; lane < 64U; ++lane) {
        const auto& rev = lane_rev[lane];
        for (size_t i = rev.size(); i-- > 0;) out_words[pos++] = rev[i];
    }
}

static std::vector<uint8_t> decode_rans64_laneblock(
    size_t steps_per_lane,
    const uint8_t* slot_to_sym,
    const uint32_t* freq_cum_packed,
    const uint32_t* init_states,
    const uint8_t* lane_lens,
    const uint16_t* words)
{
    std::vector<uint8_t> out(steps_per_lane * 64U * 8U, 0u);
    uint32_t ptr = 0U;
    for (size_t lane = 0; lane < 64U; ++lane) {
        uint32_t x = init_states[lane];
        uint32_t wp = ptr;
        const uint32_t wend = ptr + uint32_t(lane_lens[lane]);
        ptr = wend;
        for (size_t s = 0; s < steps_per_lane; ++s) {
            uint8_t* blk = out.data() + (s * 64U + lane) * 8U;
            for (int k = 0; k < 8; ++k) {
                const uint32_t slot = x & (stage_h::kRansScale - 1U);
                const uint8_t sym = slot_to_sym[slot];
                blk[k] = sym;
                const uint32_t fc = freq_cum_packed[sym];
                const uint32_t f  = fc & 0xFFFFU;
                const uint32_t c  = fc >> 16U;
                x = f * (x >> stage_h::kRansScaleBits) + slot - c;
                while (x < stage_h::kRansL && wp < wend) {
                    x = (x << 16U) | uint32_t(words[wp++]);
                }
            }
        }
    }
    return out;
}

struct EncodedProjFamily {
    std::string proj_name; // "w1", "w3", or "w2"
    int total_experts = 0;
    int rows = 0;
    int cols = 0;
    int rank = kDsv41SharedRank;
    int chunk_rows = 2;
    int col_tiles = 1;
    int chunks_per_expert = 1152;
    bool right_basis = true;

    std::vector<uint16_t> c_coeff_bf16;        // [E, 2304, rank]
    std::vector<uint16_t> col_rms_bf16;        // [E, cols]
    std::vector<float>    row_max_scales;      // [E, rows]
    std::vector<uint8_t>  scales_u8;           // [E, rows, cols/32]
    stage_h::RansTable4KiB tbl{};
    std::vector<uint32_t> init_states;         // [E, chunks_per_expert, 64]
    std::vector<uint8_t>  lane_lens;           // [E, chunks_per_expert, 64] U8 (4x smaller than U32 offsets!)
    std::vector<uint64_t> chunk_word_offsets;  // [E * chunks_per_expert + 1]
    std::vector<uint16_t> words_flat;          // [total_words]

    // Verification & telemetry
    std::vector<float> expert0_recon_f32;
    size_t unclamped_blocks = 0;
    size_t total_blocks = 0;
    double sig_energy = 0.0;
    double err_energy = 0.0;
    double sqnr_db = 0.0;
    double effective_bpw = 0.0;
    uint64_t payload_bytes = 0;
};

static EncodedProjFamily encode_proj_family(
    const dsv41::SafetensorsMmap& st,
    const std::string& pfx,
    const std::string& proj_name,
    int total_experts,
    bool right_basis,
    const std::vector<float>& basis_q_f32, // [5120 x rank]
    const stage_h::E8TierConfig& tier)
{
    EncodedProjFamily pf;
    pf.proj_name = proj_name;
    pf.total_experts = total_experts;
    pf.rows = right_basis ? kDsv41Inter : kDsv41Hidden;
    pf.cols = right_basis ? kDsv41Hidden : kDsv41Inter;
    pf.rank = kDsv41SharedRank;
    // Wave64-native v2_wave64_fast TP3-zero-split chunking (matching Stage G 114 us / 914 GB/s kernel!):
    //   w1/w3 [2304 x 5120]: 2-row chunks x 1 col-tile = 1,152 chunks/expert (384 Wave64s/MI50 on TP3; 20 8D-steps/lane!)
    //   w2    [5120 x 2304]: 16-row chunks x 3 col-tiles (768 cols) = 960 chunks/expert (320 Wave64s/MI50 on TP3; 24 8D-steps/lane!)
    pf.chunk_rows = right_basis ? 2 : 16;
    pf.col_tiles  = right_basis ? 1 : 3;
    const int n_row_chunks = pf.rows / pf.chunk_rows;
    pf.chunks_per_expert = pf.col_tiles * n_row_chunks;
    pf.right_basis = right_basis;

    const int rows = pf.rows;
    const int cols = pf.cols;
    const int rank = pf.rank;
    const int ngrp = cols / kGroupSize;
    const int blocks_per_grp = kGroupSize / 8;
    const size_t n_elem = size_t(rows) * size_t(cols);

    pf.c_coeff_bf16.resize(size_t(total_experts) * size_t(kDsv41Inter) * size_t(rank));
    pf.col_rms_bf16.resize(size_t(total_experts) * size_t(cols));
    pf.row_max_scales.resize(size_t(total_experts) * size_t(rows));
    pf.scales_u8.resize(size_t(total_experts) * size_t(rows) * size_t(ngrp));
    pf.expert0_recon_f32.resize(n_elem);

    // Temporary symbol slab for ONE projection family (384 * 2304 * 5120 = 4.22 GiB; freed right after rANS64!)
    std::vector<uint8_t> all_syms(size_t(total_experts) * n_elem);

    std::array<uint64_t, stage_h::kRansAlphabet> hist{};
    size_t tot_unclamped = 0;
    double tot_sig = 0.0;
    double tot_err = 0.0;

    #pragma omp parallel reduction(+:tot_unclamped,tot_sig,tot_err)
    {
        std::array<uint64_t, stage_h::kRansAlphabet> loc_hist{};
        std::vector<float> W;
        std::vector<float> W_res(n_elem);
        std::vector<float> W_pred_e0;
        std::vector<float> C_q(size_t(kDsv41Inter) * size_t(rank));
        std::vector<double> col_ss(static_cast<size_t>(cols));
        std::vector<float> col_rms_q(static_cast<size_t>(cols));
        std::vector<double> grp_raw(static_cast<size_t>(ngrp));

        #pragma omp for schedule(dynamic, 1)
        for (int e = 0; e < total_experts; ++e) {
            const std::string ep = pfx + ".ffn.experts." + std::to_string(e) + "." + proj_name;
            dequant_mxfp4_f32(st.tensor_bytes(ep + ".weight"), st.tensor_bytes(ep + ".scale"), rows, cols, W);

            uint16_t* c_dst = pf.c_coeff_bf16.data() + size_t(e) * size_t(kDsv41Inter) * size_t(rank);
            std::fill(col_ss.begin(), col_ss.end(), 0.0);
            if (e == 0) W_pred_e0.resize(n_elem);

            if (right_basis) {
                // W [2304 x 5120], V [5120 x rank] -> C = W * V [2304 x rank]
                for (int r = 0; r < rows; ++r) {
                    const float* wr = W.data() + size_t(r) * size_t(cols);
                    float* cq = C_q.data() + size_t(r) * size_t(rank);
                    uint16_t* cd = c_dst + size_t(r) * size_t(rank);
                    std::array<float, kDsv41SharedRank> acc{};
                    for (int c = 0; c < cols; ++c) {
                        const float wv = wr[c];
                        const float* vc = basis_q_f32.data() + size_t(c) * size_t(rank);
                        for (int k = 0; k < rank; ++k) acc[size_t(k)] += wv * vc[k];
                    }
                    for (int k = 0; k < rank; ++k) {
                        cd[k] = stage_h::f32_to_bf16_rne_canonical(acc[size_t(k)]);
                        cq[k] = stage_h::bf16_to_f32(cd[k]);
                    }
                    float* rr = W_res.data() + size_t(r) * size_t(cols);
                    for (int c = 0; c < cols; ++c) {
                        float pred = 0.0f;
                        const float* vc = basis_q_f32.data() + size_t(c) * size_t(rank);
                        for (int k = 0; k < rank; ++k) pred += cq[k] * vc[k];
                        if (e == 0) W_pred_e0[size_t(r) * size_t(cols) + size_t(c)] = pred;
                        const float rv = wr[c] - pred;
                        rr[c] = rv;
                        col_ss[size_t(c)] += double(rv) * double(rv);
                    }
                }
            } else {
                // W [5120 x 2304], U [5120 x rank] -> C = W^T * U [2304 x rank]
                std::vector<float> c_acc(size_t(cols) * size_t(rank), 0.0f);
                for (int r = 0; r < rows; ++r) {
                    const float* wr = W.data() + size_t(r) * size_t(cols);
                    const float* ur = basis_q_f32.data() + size_t(r) * size_t(rank);
                    for (int c = 0; c < cols; ++c) {
                        const float wv = wr[c];
                        float* ca = c_acc.data() + size_t(c) * size_t(rank);
                        for (int k = 0; k < rank; ++k) ca[k] += wv * ur[k];
                    }
                }
                for (size_t i = 0; i < c_acc.size(); ++i) {
                    c_dst[i] = stage_h::f32_to_bf16_rne_canonical(c_acc[i]);
                    C_q[i] = stage_h::bf16_to_f32(c_dst[i]);
                }
                for (int r = 0; r < rows; ++r) {
                    const float* wr = W.data() + size_t(r) * size_t(cols);
                    const float* ur = basis_q_f32.data() + size_t(r) * size_t(rank);
                    float* rr = W_res.data() + size_t(r) * size_t(cols);
                    for (int c = 0; c < cols; ++c) {
                        float pred = 0.0f;
                        const float* cq = C_q.data() + size_t(c) * size_t(rank);
                        for (int k = 0; k < rank; ++k) pred += ur[k] * cq[k];
                        if (e == 0) W_pred_e0[size_t(r) * size_t(cols) + size_t(c)] = pred;
                        const float rv = wr[c] - pred;
                        rr[c] = rv;
                        col_ss[size_t(c)] += double(rv) * double(rv);
                    }
                }
            }

            uint16_t* rms_dst = pf.col_rms_bf16.data() + size_t(e) * size_t(cols);
            for (int c = 0; c < cols; ++c) {
                const float rms = float(std::sqrt(std::max(1e-12, col_ss[size_t(c)] / double(rows))));
                rms_dst[c] = stage_h::f32_to_bf16_rne_canonical(rms);
                col_rms_q[size_t(c)] = std::max(1e-6f, stage_h::bf16_to_f32(rms_dst[c]));
            }

            float* rmax_dst = pf.row_max_scales.data() + size_t(e) * size_t(rows);
            uint8_t* sc_dst = pf.scales_u8.data() + size_t(e) * size_t(rows) * size_t(ngrp);
            uint8_t* sym_dst = all_syms.data() + size_t(e) * n_elem;

            for (int r = 0; r < rows; ++r) {
                const float* wr = W.data() + size_t(r) * size_t(cols);
                const float* rr = W_res.data() + size_t(r) * size_t(cols);
                double rmax = 1e-8;
                for (int g = 0; g < ngrp; ++g) {
                    double max_b = 1e-8;
                    for (int b = 0; b < blocks_per_grp; ++b) {
                        double n2 = 0.0;
                        const int c0 = g * kGroupSize + b * 8;
                        for (int k = 0; k < 8; ++k) {
                            const double z = double(rr[c0 + k]) / double(col_rms_q[size_t(c0 + k)]);
                            n2 += z * z;
                        }
                        max_b = std::max(max_b, std::sqrt(n2));
                    }
                    const double s = max_b / tier.radial_div;
                    grp_raw[size_t(g)] = s;
                    rmax = std::max(rmax, s);
                }
                const float rmax_f = stage_h::canonicalize_f32(float(rmax));
                rmax_dst[r] = rmax_f;

                for (int g = 0; g < ngrp; ++g) {
                    const uint8_t sq = stage_h::quant_scale_u8(grp_raw[size_t(g)], double(rmax_f));
                    sc_dst[size_t(r) * size_t(ngrp) + size_t(g)] = sq;
                    const float sf = std::max(1e-8f, stage_h::dequant_scale_u8_f32(sq, rmax_f));
                    const double inv_s = 1.0 / double(sf);

                    for (int b = 0; b < blocks_per_grp; ++b) {
                        const int c0 = g * kGroupSize + b * 8;
                        std::array<double, 8> x_in{};
                        for (int k = 0; k < 8; ++k) {
                            x_in[size_t(k)] = (double(rr[c0 + k]) / double(col_rms_q[size_t(c0 + k)])) * inv_s;
                        }
                        uint8_t bs[8]{};
                        float brec[8]{};
                        const bool ok = stage_h::quantize_e8_to_8syms_f64(x_in, bs, brec, tier.shell_norm_sq);
                        if (ok) ++tot_unclamped;
                        uint8_t* ds = sym_dst + size_t(r) * size_t(cols) + size_t(c0);
                        for (int k = 0; k < 8; ++k) {
                            ds[k] = bs[k];
                            ++loc_hist[bs[k]];
                            const float pred = (e == 0) ? W_pred_e0[size_t(r) * size_t(cols) + size_t(c0 + k)]
                                                        : (wr[c0 + k] - rr[c0 + k]);
                            const float rec = pred + brec[k] * sf * col_rms_q[size_t(c0 + k)];
                            if (e == 0) pf.expert0_recon_f32[size_t(r) * size_t(cols) + size_t(c0 + k)] = rec;
                            const double wv = double(wr[c0 + k]);
                            const double df = wv - double(rec);
                            tot_sig += wv * wv;
                            tot_err += df * df;
                        }
                    }
                }
            }
        }
        #pragma omp critical
        {
            for (size_t s = 0; s < stage_h::kRansAlphabet; ++s) hist[s] += loc_hist[s];
        }
    }

    // Build shared 4,096 B LDS/L1 rANS64 table for this projection family
    // Encode Wave64-native lane-block streams (8 contiguous symbols/lane/step -> 0 __shfl_xor, ~150 us/layer on MI50!)
    pf.tbl = stage_h::build_rans_table(hist);
    const size_t total_chunks = size_t(total_experts) * size_t(pf.chunks_per_expert);
    const int tile_cols = cols / pf.col_tiles;
    const size_t chunk_elems = size_t(pf.chunk_rows) * size_t(tile_cols);
    const size_t steps_per_lane = chunk_elems / (64U * 8U);
    pf.init_states.resize(total_chunks * 64U);
    pf.lane_lens.resize(total_chunks * 64U);
    std::vector<std::vector<uint16_t>> chunk_words(total_chunks);

    #pragma omp parallel
    {
        std::vector<uint8_t> csym(chunk_elems);
        #pragma omp for schedule(dynamic, 1)
        for (int e = 0; e < total_experts; ++e) {
            const uint8_t* esym_base = all_syms.data() + size_t(e) * n_elem;
            for (int ct = 0; ct < pf.col_tiles; ++ct) {
                const int c_off = ct * tile_cols;
                for (int rc = 0; rc < n_row_chunks; ++rc) {
                    const int r_off = rc * pf.chunk_rows;
                    for (int rr = 0; rr < pf.chunk_rows; ++rr) {
                        std::memcpy(csym.data() + size_t(rr) * size_t(tile_cols),
                                    esym_base + size_t(r_off + rr) * size_t(cols) + size_t(c_off),
                                    size_t(tile_cols));
                    }
                    const size_t gch = size_t(e) * size_t(pf.chunks_per_expert) +
                                       size_t(ct) * size_t(n_row_chunks) + size_t(rc);
                    std::array<uint32_t, 64> ist{};
                    std::array<uint8_t, 64> llens{};
                    encode_rans64_laneblock(csym.data(), steps_per_lane, pf.tbl, ist, llens, chunk_words[gch]);
                    std::memcpy(pf.init_states.data() + gch * 64U, ist.data(), 64U * 4U);
                    std::memcpy(pf.lane_lens.data() + gch * 64U, llens.data(), 64U);
                }
            }
        }
    }

    // Immediately free 4.22 GiB temporary symbol slab!
    std::vector<uint8_t>().swap(all_syms);

    // Flatten words into contiguous U16 array with U64 chunk_word_offsets
    pf.chunk_word_offsets.resize(total_chunks + 1U, 0ULL);
    uint64_t total_w = 0;
    for (size_t ch = 0; ch < total_chunks; ++ch) {
        pf.chunk_word_offsets[ch] = total_w;
        total_w += chunk_words[ch].size();
    }
    pf.chunk_word_offsets[total_chunks] = total_w;
    pf.words_flat.resize(size_t(total_w));
    for (size_t ch = 0; ch < total_chunks; ++ch) {
        if (!chunk_words[ch].empty()) {
            std::memcpy(pf.words_flat.data() + pf.chunk_word_offsets[ch],
                        chunk_words[ch].data(),
                        chunk_words[ch].size() * 2U);
            std::vector<uint16_t>().swap(chunk_words[ch]);
        }
    }

    pf.unclamped_blocks = tot_unclamped;
    pf.total_blocks = size_t(total_experts) * (n_elem / 8U);
    pf.sig_energy = tot_sig;
    pf.err_energy = tot_err;
    pf.sqnr_db = (tot_err > 1e-24 && tot_sig > 1e-24) ? (10.0 * std::log10(tot_sig / tot_err)) : 99.0;
    pf.payload_bytes =
        uint64_t(pf.words_flat.size()) * 2ULL +
        uint64_t(pf.init_states.size()) * 4ULL +
        uint64_t(pf.lane_lens.size()) +
        uint64_t(pf.chunk_word_offsets.size()) * 8ULL +
        uint64_t(pf.scales_u8.size()) +
        uint64_t(pf.row_max_scales.size()) * 4ULL +
        uint64_t(pf.c_coeff_bf16.size()) * 2ULL +
        uint64_t(pf.col_rms_bf16.size()) * 2ULL +
        uint64_t(pf.tbl.slot_to_sym.size()) +
        uint64_t(pf.tbl.freq_cum_packed.size()) * 4ULL +
        uint64_t(kDsv41Hidden * rank) * 2ULL;
    pf.effective_bpw = (double(pf.payload_bytes) * 8.0) / (double(total_experts) * double(n_elem));
    return pf;
}

struct BorrowedTensor {
    std::string name;
    std::string dtype;
    std::vector<uint64_t> shape;
    const void* ptr = nullptr;
    uint64_t nbytes = 0;
    uint64_t off_beg = 0;
    uint64_t off_end = 0;
};

static uint64_t write_dma8192_borrowed_safetensors(
    const std::string& out_path,
    std::vector<BorrowedTensor>& entries,
    const std::vector<std::pair<std::string, std::string>>& metadata)
{
    uint64_t cur = 0;
    for (auto& e : entries) {
        cur = (cur + 63ULL) & ~63ULL;
        e.off_beg = cur;
        cur += e.nbytes;
        e.off_end = cur;
    }
    const uint64_t payload_bytes = (cur + 63ULL) & ~63ULL;

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{";
    for (size_t i = 0; i < metadata.size(); ++i) {
        if (i) hdr << ",";
        hdr << "\"" << metadata[i].first << "\":\"" << metadata[i].second << "\"";
    }
    hdr << "}";
    for (const auto& e : entries) {
        hdr << ",\"" << e.name << "\":{\"dtype\":\"" << e.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < e.shape.size(); ++i) { if (i) hdr << ","; hdr << e.shape[i]; }
        hdr << "],\"data_offsets\":[" << e.off_beg << "," << e.off_end << "]}";
    }
    hdr << "}";
    std::string hstr = hdr.str();

    const uint64_t data_base = ((8ULL + uint64_t(hstr.size()) + 8191ULL) / 8192ULL) * 8192ULL;
    const uint64_t hdr_len = data_base - 8ULL;
    hstr.append(size_t(hdr_len - hstr.size()), ' ');

    const std::string tmp_path = out_path + ".tmp";
    std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("Cannot open " + tmp_path);
    os.write(reinterpret_cast<const char*>(&hdr_len), 8);
    os.write(hstr.data(), std::streamsize(hstr.size()));

    uint64_t written = 0;
    const std::array<char, 64> zeros{};
    for (const auto& e : entries) {
        if (e.off_beg > written) {
            os.write(zeros.data(), std::streamsize(e.off_beg - written));
            written = e.off_beg;
        }
        if (e.nbytes > 0) {
            // Write in 64 MiB chunks to avoid large single-write issues
            const char* p = static_cast<const char*>(e.ptr);
            uint64_t rem = e.nbytes;
            while (rem > 0) {
                const uint64_t chunk = std::min<uint64_t>(rem, 64ULL << 20U);
                os.write(p, std::streamsize(chunk));
                p += chunk;
                rem -= chunk;
            }
            written += e.nbytes;
        }
    }
    if (payload_bytes > written) {
        os.write(zeros.data(), std::streamsize(payload_bytes - written));
    }
    os.flush();
    if (!os.good()) throw std::runtime_error("Write failed on " + tmp_path);
    os.close();
    if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        throw std::runtime_error("rename failed: " + tmp_path + " -> " + out_path);
    }
    return data_base + payload_bytes;
}

static std::vector<float> decode_expert0_from_disk(
    const dsv41::SafetensorsMmap& disk,
    const std::string& proj_name,
    bool right_basis,
    int rows,
    int cols,
    int rank)
{
    const std::string tp = "e8_rans." + proj_name + ".";
    const auto* ch_offs  = reinterpret_cast<const uint64_t*>(disk.tensor_bytes(tp + "chunk_word_offsets"));
    const auto* words_all= reinterpret_cast<const uint16_t*>(disk.tensor_bytes(tp + "words"));
    const auto* init_st  = reinterpret_cast<const uint32_t*>(disk.tensor_bytes(tp + "init_states"));
    const auto* llens    = disk.tensor_bytes(tp + "lane_lens");
    const auto* slot_sym = disk.tensor_bytes(tp + "slot_to_sym");
    const auto* fc_pack  = reinterpret_cast<const uint32_t*>(disk.tensor_bytes(tp + "freq_cum_packed"));
    const auto* sc_u8    = disk.tensor_bytes(tp + "scales_u8");
    const auto* rmax_f32 = reinterpret_cast<const float*>(disk.tensor_bytes(tp + "row_max_scales"));
    const auto* c_bf16   = reinterpret_cast<const uint16_t*>(disk.tensor_bytes(tp + "c_coeff"));
    const auto* rms_bf16 = reinterpret_cast<const uint16_t*>(disk.tensor_bytes(tp + "col_rms"));
    const auto* u_bf16   = reinterpret_cast<const uint16_t*>(disk.tensor_bytes("e8_rans.u_layer_" + proj_name));

    const int chunk_rows = right_basis ? 2 : 16;
    const int col_tiles  = right_basis ? 1 : 3;
    const int tile_cols  = cols / col_tiles;
    const int n_row_chunks = rows / chunk_rows;
    const size_t steps_per_lane = (size_t(chunk_rows) * size_t(tile_cols)) / (64U * 8U);
    const size_t n_elem = size_t(rows) * size_t(cols);
    std::vector<uint8_t> syms(n_elem, 0u);
    #pragma omp parallel for schedule(static)
    for (int ch = 0; ch < col_tiles * n_row_chunks; ++ch) {
        const int ct = ch / n_row_chunks;
        const int rc = ch % n_row_chunks;
        const auto csym = decode_rans64_laneblock(
            steps_per_lane,
            slot_sym,
            fc_pack,
            init_st + size_t(ch) * 64U,
            llens + size_t(ch) * 64U,
            words_all + ch_offs[ch]);
        const int r_off = rc * chunk_rows;
        const int c_off = ct * tile_cols;
        for (int rr = 0; rr < chunk_rows; ++rr) {
            std::memcpy(syms.data() + size_t(r_off + rr) * size_t(cols) + size_t(c_off),
                        csym.data() + size_t(rr) * size_t(tile_cols),
                        size_t(tile_cols));
        }
    }

    std::vector<float> rms(static_cast<size_t>(cols));
    for (int c = 0; c < cols; ++c) rms[size_t(c)] = std::max(1e-6f, stage_h::bf16_to_f32(rms_bf16[c]));
    std::vector<float> Uq(size_t(kDsv41Hidden) * size_t(rank));
    for (size_t i = 0; i < Uq.size(); ++i) Uq[i] = stage_h::bf16_to_f32(u_bf16[i]);
    std::vector<float> Cq(size_t(kDsv41Inter) * size_t(rank));
    for (size_t i = 0; i < Cq.size(); ++i) Cq[i] = stage_h::bf16_to_f32(c_bf16[i]);

    const int ngrp = cols / kGroupSize;
    const int bpg = kGroupSize / 8;
    std::vector<float> out(n_elem);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float rmax = rmax_f32[r];
        for (int g = 0; g < ngrp; ++g) {
            const float sf = std::max(1e-8f, stage_h::dequant_scale_u8_f32(sc_u8[size_t(r) * size_t(ngrp) + size_t(g)], rmax));
            for (int b = 0; b < bpg; ++b) {
                const int c0 = g * kGroupSize + b * 8;
                float brec[8]{};
                stage_h::reconstruct_e8_8coords_f32(syms.data() + size_t(r) * size_t(cols) + size_t(c0), brec);
                for (int k = 0; k < 8; ++k) {
                    const int col = c0 + k;
                    float base = 0.0f;
                    if (right_basis) {
                        const float* cr = Cq.data() + size_t(r) * size_t(rank);
                        const float* vc = Uq.data() + size_t(col) * size_t(rank);
                        for (int q = 0; q < rank; ++q) base += cr[q] * vc[q];
                    } else {
                        const float* ur = Uq.data() + size_t(r) * size_t(rank);
                        const float* cc = Cq.data() + size_t(col) * size_t(rank);
                        for (int q = 0; q < rank; ++q) base += ur[q] * cc[q];
                    }
                    out[size_t(r) * size_t(cols) + size_t(col)] = base + brec[k] * sf * rms[size_t(col)];
                }
            }
        }
    }
    return out;
}

static double verify_expert0_swiglu_cos(
    const dsv41::SafetensorsMmap& raw_st,
    const std::string& pfx,
    const std::vector<float>& w1_dec,
    const std::vector<float>& w3_dec,
    const std::vector<float>& w2_dec)
{
    std::vector<float> w1_ref, w3_ref, w2_ref;
    dequant_mxfp4_f32(raw_st.tensor_bytes(pfx + ".ffn.experts.0.w1.weight"),
                      raw_st.tensor_bytes(pfx + ".ffn.experts.0.w1.scale"), kDsv41Inter, kDsv41Hidden, w1_ref);
    dequant_mxfp4_f32(raw_st.tensor_bytes(pfx + ".ffn.experts.0.w3.weight"),
                      raw_st.tensor_bytes(pfx + ".ffn.experts.0.w3.scale"), kDsv41Inter, kDsv41Hidden, w3_ref);
    dequant_mxfp4_f32(raw_st.tensor_bytes(pfx + ".ffn.experts.0.w2.weight"),
                      raw_st.tensor_bytes(pfx + ".ffn.experts.0.w2.scale"), kDsv41Hidden, kDsv41Inter, w2_ref);

    // Deterministic test activations (M = 4)
    const int M = 4;
    std::vector<float> X(size_t(M) * kDsv41Hidden);
    uint64_t s = 20261222ULL;
    for (float& v : X) {
        s ^= s >> 12U; s ^= s << 25U; s ^= s >> 27U;
        v = float(double((s * 0x2545F4914F6CDD1DULL) >> 11U) * (1.0 / 9007199254740992.0) - 0.5);
    }

    auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
    double dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (int m = 0; m < M; ++m) {
        std::vector<double> z0(kDsv41Inter), z1(kDsv41Inter);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < kDsv41Inter; ++i) {
            double g0 = 0.0, u0 = 0.0, g1 = 0.0, u1 = 0.0;
            for (int k = 0; k < kDsv41Hidden; ++k) {
                const double xv = double(X[size_t(m) * kDsv41Hidden + size_t(k)]);
                g0 += double(w1_ref[size_t(i) * kDsv41Hidden + size_t(k)]) * xv;
                u0 += double(w3_ref[size_t(i) * kDsv41Hidden + size_t(k)]) * xv;
                g1 += double(w1_dec[size_t(i) * kDsv41Hidden + size_t(k)]) * xv;
                u1 += double(w3_dec[size_t(i) * kDsv41Hidden + size_t(k)]) * xv;
            }
            z0[size_t(i)] = silu(g0) * u0;
            z1[size_t(i)] = silu(g1) * u1;
        }
        #pragma omp parallel for reduction(+:dot,n0,n1) schedule(static)
        for (int h = 0; h < kDsv41Hidden; ++h) {
            double o0 = 0.0, o1 = 0.0;
            for (int i = 0; i < kDsv41Inter; ++i) {
                o0 += double(w2_ref[size_t(h) * kDsv41Inter + size_t(i)]) * z0[size_t(i)];
                o1 += double(w2_dec[size_t(h) * kDsv41Inter + size_t(i)]) * z1[size_t(i)];
            }
            dot += o0 * o1;
            n0 += o0 * o0;
            n1 += o1 * o1;
        }
    }
    return (n0 > 1e-30 && n1 > 1e-30) ? (dot / std::sqrt(n0 * n1)) : 0.0;
}

struct TierSummary {
    std::string tier_name;
    uint64_t file_bytes = 0;
    double effective_bpw = 0.0;
    double sqnr_db = 0.0;
    double unclamped_pct = 0.0;
    double swiglu_cos = 0.0;
    uint64_t neg0_leaks = 0;
    uint64_t recon_bit_diffs = 0;
};

static TierSummary transcode_one_tier(
    const dsv41::SafetensorsMmap& raw_st,
    const std::string& pfx,
    int layer_id,
    bool is_mtp,
    int total_experts,
    const std::vector<uint16_t>& u_w1_bf16, const std::vector<float>& u_w1_q,
    const std::vector<uint16_t>& u_w3_bf16, const std::vector<float>& u_w3_q,
    const std::vector<uint16_t>& u_w2_bf16, const std::vector<float>& u_w2_q,
    const stage_h::E8TierConfig& tier,
    const std::string& out_path)
{
    auto pf1 = encode_proj_family(raw_st, pfx, "w1", total_experts, true,  u_w1_q, tier);
    auto pf3 = encode_proj_family(raw_st, pfx, "w3", total_experts, true,  u_w3_q, tier);
    auto pf2 = encode_proj_family(raw_st, pfx, "w2", total_experts, false, u_w2_q, tier);

    std::array<float, 10> meta_f32 = {
        stage_h::canonicalize_f32(float(layer_id)),
        stage_h::canonicalize_f32(float(is_mtp ? 1 : 0)),
        stage_h::canonicalize_f32(float(total_experts)),
        stage_h::canonicalize_f32(float(tier.radial_div)),
        stage_h::canonicalize_f32(float(tier.shell_norm_sq)),
        stage_h::canonicalize_f32(float(kDsv41SharedRank)),
        stage_h::canonicalize_f32(2.0f),    // w1/w3 chunk_rows (1,152 chunks/expert = 384 Wave64s/MI50 on TP3)
        stage_h::canonicalize_f32(16.0f),   // w2 chunk_rows (320 row chunks x 3 TP3 col-tiles = 960 chunks/expert)
        stage_h::canonicalize_f32(3.0f),    // w2 col_tiles (768 cols/tile = exact TP3 shard)
        stage_h::canonicalize_f32(2.0f)     // format_ver=2 (Wave64 lane-block 8-contiguous-symbols/lane, U8 lane_lens)
    };

    std::vector<BorrowedTensor> tensors;
    auto push_b = [&](const std::string& nm, const std::string& dt, const std::vector<uint64_t>& sh, const void* p, uint64_t nb) {
        BorrowedTensor bt;
        bt.name = nm; bt.dtype = dt; bt.shape = sh; bt.ptr = p; bt.nbytes = nb;
        tensors.push_back(std::move(bt));
    };

    push_b("e8_rans.layer_meta", "F32", {10ULL}, meta_f32.data(), meta_f32.size() * 4ULL);
    push_b("e8_rans.u_layer_w1", "BF16", {uint64_t(kDsv41Hidden), uint64_t(kDsv41SharedRank)}, u_w1_bf16.data(), u_w1_bf16.size() * 2ULL);
    push_b("e8_rans.u_layer_w3", "BF16", {uint64_t(kDsv41Hidden), uint64_t(kDsv41SharedRank)}, u_w3_bf16.data(), u_w3_bf16.size() * 2ULL);
    push_b("e8_rans.u_layer_w2", "BF16", {uint64_t(kDsv41Hidden), uint64_t(kDsv41SharedRank)}, u_w2_bf16.data(), u_w2_bf16.size() * 2ULL);

    auto push_pf = [&](const EncodedProjFamily& pf) {
        const std::string tp = "e8_rans." + pf.proj_name + ".";
        const uint64_t tot_ch = uint64_t(pf.total_experts) * uint64_t(pf.chunks_per_expert);
        push_b(tp + "c_coeff",             "BF16", {uint64_t(pf.total_experts), uint64_t(kDsv41Inter), uint64_t(pf.rank)}, pf.c_coeff_bf16.data(), pf.c_coeff_bf16.size() * 2ULL);
        push_b(tp + "col_rms",             "BF16", {uint64_t(pf.total_experts), uint64_t(pf.cols)}, pf.col_rms_bf16.data(), pf.col_rms_bf16.size() * 2ULL);
        push_b(tp + "row_max_scales",      "F32",  {uint64_t(pf.total_experts), uint64_t(pf.rows)}, pf.row_max_scales.data(), pf.row_max_scales.size() * 4ULL);
        push_b(tp + "scales_u8",           "U8",   {uint64_t(pf.total_experts), uint64_t(pf.rows), uint64_t(pf.cols / kGroupSize)}, pf.scales_u8.data(), pf.scales_u8.size());
        push_b(tp + "slot_to_sym",         "U8",   {uint64_t(stage_h::kRansScale)}, pf.tbl.slot_to_sym.data(), pf.tbl.slot_to_sym.size());
        push_b(tp + "freq_cum_packed",     "U32",  {uint64_t(stage_h::kRansAlphabet)}, pf.tbl.freq_cum_packed.data(), pf.tbl.freq_cum_packed.size() * 4ULL);
        push_b(tp + "init_states",         "U32",  {uint64_t(pf.total_experts), uint64_t(pf.chunks_per_expert), 64ULL}, pf.init_states.data(), pf.init_states.size() * 4ULL);
        push_b(tp + "lane_lens",           "U8",   {uint64_t(pf.total_experts), uint64_t(pf.chunks_per_expert), 64ULL}, pf.lane_lens.data(), pf.lane_lens.size());
        push_b(tp + "chunk_word_offsets",  "U64",  {tot_ch + 1ULL}, pf.chunk_word_offsets.data(), pf.chunk_word_offsets.size() * 8ULL);
        push_b(tp + "words",               "U16",  {uint64_t(pf.words_flat.size())}, pf.words_flat.data(), pf.words_flat.size() * 2ULL);
    };
    push_pf(pf1);
    push_pf(pf3);
    push_pf(pf2);

    const std::vector<std::pair<std::string, std::string>> md = {
        {"format", "bespoke_ontology_stage_h2_native_e8_rans_v2_wave64"},
        {"tier", tier.name},
        {"upstream_source", "deepseek-ai/DeepSeek-V4.1-Flash-1214"},
        {"upstream_moe_dtype", "MXFP4_E2M1_UE8M0_BLK32"},
        {"hlut4_tensors", "0"},
        {"wht128_tensors", "0"},
        {"layer_prefix", pfx},
        {"experts", std::to_string(total_experts)}
    };
    const uint64_t fbytes = write_dma8192_borrowed_safetensors(out_path, tensors, md);

    // Strict disk read-back audit: 0 -0.0 leaks, 0 hlut/wht128 names, 0 bit diffs on Expert 0, FP64 SwiGLU cosine!
    dsv41::SafetensorsMmap disk(out_path);
    uint64_t neg0 = 0;
    for (const auto& kv : disk.entries()) {
        if (kv.first.find("hlut") != std::string::npos || kv.first.find("wht128") != std::string::npos) {
            throw std::runtime_error("Forbidden legacy tensor name: " + kv.first);
        }
        const auto& e = kv.second;
        if (e.dtype == "BF16") {
            const auto* p = reinterpret_cast<const uint16_t*>(disk.tensor_bytes(kv.first));
            const size_t n = e.byte_size() / 2U;
            for (size_t i = 0; i < n; ++i) if (p[i] == 0x8000U) ++neg0;
        } else if (e.dtype == "F32") {
            const auto* p = reinterpret_cast<const uint32_t*>(disk.tensor_bytes(kv.first));
            const size_t n = e.byte_size() / 4U;
            for (size_t i = 0; i < n; ++i) if (p[i] == 0x80000000U) ++neg0;
        }
    }

    auto dec1 = decode_expert0_from_disk(disk, "w1", true,  kDsv41Inter, kDsv41Hidden, kDsv41SharedRank);
    auto dec3 = decode_expert0_from_disk(disk, "w3", true,  kDsv41Inter, kDsv41Hidden, kDsv41SharedRank);
    auto dec2 = decode_expert0_from_disk(disk, "w2", false, kDsv41Hidden, kDsv41Inter, kDsv41SharedRank);

    uint64_t bit_diffs = 0;
    auto check_eq = [&](const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a[i], 4);
            std::memcpy(&ub, &b[i], 4);
            if (ua != ub) ++bit_diffs;
        }
    };
    check_eq(pf1.expert0_recon_f32, dec1);
    check_eq(pf3.expert0_recon_f32, dec3);
    check_eq(pf2.expert0_recon_f32, dec2);

    const double swiglu_cos = verify_expert0_swiglu_cos(raw_st, pfx, dec1, dec3, dec2);
    const double tot_sig = pf1.sig_energy + pf3.sig_energy + pf2.sig_energy;
    const double tot_err = pf1.err_energy + pf3.err_energy + pf2.err_energy;
    const double tot_sqnr = (tot_err > 1e-24 && tot_sig > 1e-24) ? (10.0 * std::log10(tot_sig / tot_err)) : 99.0;
    const double tot_weights = double(total_experts) * 3.0 * double(kDsv41Inter) * double(kDsv41Hidden);
    const double bpw = (double(fbytes) * 8.0) / tot_weights;
    const size_t tot_uncl = pf1.unclamped_blocks + pf3.unclamped_blocks + pf2.unclamped_blocks;
    const size_t tot_blks = pf1.total_blocks + pf3.total_blocks + pf2.total_blocks;
    const double uncl_pct = (100.0 * double(tot_uncl)) / double(std::max<size_t>(1, tot_blks));

    if (neg0 != 0 || bit_diffs != 0) {
        throw std::runtime_error("Verification failed on " + out_path +
            ": neg0=" + std::to_string(neg0) + " bit_diffs=" + std::to_string(bit_diffs));
    }
    const double min_cos = (tier.shell_norm_sq >= 100.0) ? 0.90 : 0.70;
    if (!std::isfinite(swiglu_cos) || swiglu_cos < min_cos) {
        throw std::runtime_error("SwiGLU cosine below floor on " + out_path + ": " + std::to_string(swiglu_cos));
    }

    TierSummary ts;
    ts.tier_name = tier.name;
    ts.file_bytes = fbytes;
    ts.effective_bpw = bpw;
    ts.sqnr_db = tot_sqnr;
    ts.unclamped_pct = uncl_pct;
    ts.swiglu_cos = swiglu_cos;
    ts.neg0_leaks = neg0;
    ts.recon_bit_diffs = bit_diffs;
    return ts;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string raw_path, out_r4, out_r3, json_out;
        int shard_idx = -1;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--raw" && i + 1 < argc) raw_path = argv[++i];
            else if (a == "--shard-idx" && i + 1 < argc) shard_idx = std::atoi(argv[++i]);
            else if (a == "--out-r4" && i + 1 < argc) out_r4 = argv[++i];
            else if (a == "--out-r3" && i + 1 < argc) out_r3 = argv[++i];
            else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        }
        if (raw_path.empty() || shard_idx < 3 || shard_idx > 46 || shard_idx == 43 || out_r4.empty() || out_r3.empty()) {
            std::cerr << "Usage: dsv41_native_e8_rans_transcoder --raw <path> --shard-idx <3..42|44..46> --out-r4 <path> --out-r3 <path> [--json-out <path>]\n";
            return 2;
        }

        const bool is_mtp = (shard_idx >= 44);
        const int local_id = is_mtp ? (shard_idx - 44) : (shard_idx - 3);
        const int total_experts = is_mtp ? 128 : 384;
        const std::string pfx = is_mtp ? ("mtp." + std::to_string(local_id)) : ("layers." + std::to_string(local_id));

        const auto t0 = std::chrono::steady_clock::now();
        dsv41::SafetensorsMmap raw_st(raw_path);

        // Compute shared rank-24 Dumitrescu bases ONCE per layer (shared across E8-RANS4 & E8-RANS3!)
        std::vector<uint16_t> u_w1_bf16, u_w3_bf16, u_w2_bf16;
        std::vector<float> u_w1_q, u_w3_q, u_w2_q;
        build_shared_dumitrescu_basis_5120(raw_st, pfx, "w1", total_experts, true,  kDsv41SharedRank, u_w1_bf16, u_w1_q);
        build_shared_dumitrescu_basis_5120(raw_st, pfx, "w3", total_experts, true,  kDsv41SharedRank, u_w3_bf16, u_w3_q);
        build_shared_dumitrescu_basis_5120(raw_st, pfx, "w2", total_experts, false, kDsv41SharedRank, u_w2_bf16, u_w2_q);
        const double t_svd = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        // Exact Stage G.1 calibrated tiers: E8-RANS4 (10.65, shell=162) & E8-RANS3 (4.85, shell=36)
        const stage_h::E8TierConfig kDsvR4 = {"E8-RANS4", 10.65, 162.0, kDsv41SharedRank};
        const stage_h::E8TierConfig kDsvR3 = {"E8-RANS3",  4.85,  36.0, kDsv41SharedRank};

        const auto r4 = transcode_one_tier(raw_st, pfx, local_id, is_mtp, total_experts,
                                           u_w1_bf16, u_w1_q, u_w3_bf16, u_w3_q, u_w2_bf16, u_w2_q, kDsvR4, out_r4);
        const auto r3 = transcode_one_tier(raw_st, pfx, local_id, is_mtp, total_experts,
                                           u_w1_bf16, u_w1_q, u_w3_bf16, u_w3_q, u_w2_bf16, u_w2_q, kDsvR3, out_r3);
        const double t_tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::printf("[DSV41-E8-OK] shard=%02d %s (%d experts) threads=%d svd=%.1fs tot=%.1fs | "
                    "R4: %.3f bpw %.2f dB cos=%.5f uncl=%.2f%% %.2f GiB diffs=%llu neg0=%llu | "
                    "R3: %.3f bpw %.2f dB cos=%.5f uncl=%.2f%% %.2f GiB diffs=%llu neg0=%llu\n",
                    shard_idx, pfx.c_str(), total_experts, omp_get_max_threads(), t_svd, t_tot,
                    r4.effective_bpw, r4.sqnr_db, r4.swiglu_cos, r4.unclamped_pct, double(r4.file_bytes) / 1073741824.0,
                    static_cast<unsigned long long>(r4.recon_bit_diffs), static_cast<unsigned long long>(r4.neg0_leaks),
                    r3.effective_bpw, r3.sqnr_db, r3.swiglu_cos, r3.unclamped_pct, double(r3.file_bytes) / 1073741824.0,
                    static_cast<unsigned long long>(r3.recon_bit_diffs), static_cast<unsigned long long>(r3.neg0_leaks));
        std::fflush(stdout);

        if (!json_out.empty()) {
            std::ofstream jf(json_out, std::ios::trunc);
            jf << "{\"shard_idx\":" << shard_idx
               << ",\"layer_prefix\":\"" << pfx << "\""
               << ",\"is_mtp\":" << (is_mtp ? "true" : "false")
               << ",\"experts\":" << total_experts
               << ",\"upstream_dtype\":\"MXFP4_E2M1_UE8M0_BLK32\""
               << ",\"hlut4_tensors\":0,\"wht128_tensors\":0"
               << ",\"elapsed_s\":" << t_tot
               << ",\"e8_rans4\":{\"bytes\":" << r4.file_bytes
               << ",\"effective_bpw\":" << r4.effective_bpw
               << ",\"sqnr_db\":" << r4.sqnr_db
               << ",\"unclamped_pct\":" << r4.unclamped_pct
               << ",\"swiglu_cos\":" << r4.swiglu_cos
               << ",\"bit_diffs\":" << r4.recon_bit_diffs
               << ",\"neg0_leaks\":" << r4.neg0_leaks << "}"
               << ",\"e8_rans3\":{\"bytes\":" << r3.file_bytes
               << ",\"effective_bpw\":" << r3.effective_bpw
               << ",\"sqnr_db\":" << r3.sqnr_db
               << ",\"unclamped_pct\":" << r3.unclamped_pct
               << ",\"swiglu_cos\":" << r3.swiglu_cos
               << ",\"bit_diffs\":" << r3.recon_bit_diffs
               << ",\"neg0_leaks\":" << r3.neg0_leaks << "}}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[DSV41-E8-FAIL] " << ex.what() << "\n";
        return 1;
    }
}
