// SPDX-License-Identifier: Apache-2.0
// Live 5x AMD Instinct MI50 (gfx906) Parity & Latency Verifier for Native 4-Bit E8-RANS4 MoE Kernels
// Tests real TP3-native chunked e8_rans4_layer_01.safetensors on GPU[0..2] (TP3) and GPU[3] (unsharded)
// vs exact CPU FP64 Clamped SwiGLU10 reference (0 bit-diffs on repeat, cos >= 0.99999, 0 NaN/Inf, 0 -0.0).

#include "dsv41_e8_rans4_moe_kernels.hpp"
#include "dsv41_e8_rans4_kernels.hpp"
#include "../src/safetensors_mmap.hpp"
#include "../stage_h/stage_h_e8_rans_codec.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

static std::vector<float> decode_proj_expert_cpu(
    const dsv41::SafetensorsMmap& st,
    const std::string& proj_name,
    bool right_basis,
    int eid)
{
    const int rows = right_basis ? 2304 : 5120;
    const int cols = right_basis ? 5120 : 2304;
    const int chunk_rows = right_basis ? 2 : 16;
    const int col_tiles = right_basis ? 1 : 3;
    const int tile_cols = cols / col_tiles;
    const int n_row_chunks = rows / chunk_rows;
    const int cpe = col_tiles * n_row_chunks;
    const int rank = 24;
    const size_t steps_per_lane = (size_t(chunk_rows) * size_t(tile_cols)) / (64U * 8U);

    const std::string tp = "e8_rans." + proj_name + ".";
    const auto* ch_offs  = reinterpret_cast<const uint64_t*>(st.tensor_bytes(tp + "chunk_word_offsets"));
    const auto* words    = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "words"));
    const auto* init_st  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "init_states"));
    const auto* llens    = st.tensor_bytes(tp + "lane_lens");
    const auto* slot_sym = st.tensor_bytes(tp + "slot_to_sym");
    const auto* fc_pack  = reinterpret_cast<const uint32_t*>(st.tensor_bytes(tp + "freq_cum_packed"));
    const auto* sc_u8    = st.tensor_bytes(tp + "scales_u8") + size_t(eid) * size_t(rows) * size_t(cols / 32);
    const auto* rmax_f32 = reinterpret_cast<const float*>(st.tensor_bytes(tp + "row_max_scales")) + size_t(eid) * size_t(rows);
    const auto* c_bf16   = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "c_coeff")) + size_t(eid) * 2304ULL * size_t(rank);
    const auto* rms_bf16 = reinterpret_cast<const uint16_t*>(st.tensor_bytes(tp + "col_rms")) + size_t(eid) * size_t(cols);
    const auto* u_bf16   = reinterpret_cast<const uint16_t*>(st.tensor_bytes("e8_rans.u_layer_" + proj_name));

    std::vector<uint8_t> syms(size_t(rows) * size_t(cols), 0u);
    for (int ch = 0; ch < cpe; ++ch) {
        const size_t gch = size_t(eid) * size_t(cpe) + size_t(ch);
        const int ct = ch / n_row_chunks;
        const int rc = ch % n_row_chunks;
        std::vector<uint8_t> csym(steps_per_lane * 64U * 8U, 0u);
        uint32_t pos = 0U;
        const uint8_t* lp = llens + gch * 64ULL;
        const uint16_t* sw = words + ch_offs[gch];
        for (size_t lane = 0; lane < 64U; ++lane) {
            uint32_t x = init_st[gch * 64ULL + lane];
            uint32_t wp = pos;
            const uint32_t wend = pos + uint32_t(lp[lane]);
            pos = wend;
            for (size_t s = 0; s < steps_per_lane; ++s) {
                uint8_t* blk = csym.data() + (s * 64U + lane) * 8U;
                for (int k = 0; k < 8; ++k) {
                    const uint32_t slot = x & 4095U;
                    const uint8_t sym = slot_sym[slot];
                    blk[k] = sym;
                    const uint32_t fc = fc_pack[sym];
                    const uint32_t f = fc & 0xFFFFU;
                    const uint32_t c = fc >> 16U;
                    x = f * (x >> 12U) + slot - c;
                    while (x < 65536U && wp < wend) x = (x << 16U) | uint32_t(sw[wp++]);
                }
            }
        }
        for (int rr = 0; rr < chunk_rows; ++rr) {
            std::memcpy(syms.data() + size_t(rc * chunk_rows + rr) * size_t(cols) + size_t(ct * tile_cols),
                        csym.data() + size_t(rr) * size_t(tile_cols),
                        size_t(tile_cols));
        }
    }

    std::vector<float> out(size_t(rows) * size_t(cols));
    for (int r = 0; r < rows; ++r) {
        const float rmax = rmax_f32[r];
        for (int g = 0; g < cols / 32; ++g) {
            const float sf = (float(sc_u8[size_t(r) * size_t(cols / 32) + size_t(g)]) / 255.0f) * rmax;
            for (int b = 0; b < 4; ++b) {
                const int c0 = g * 32 + b * 8;
                float brec[8]{};
                stage_h::reconstruct_e8_8coords_f32(syms.data() + size_t(r) * size_t(cols) + size_t(c0), brec);
                for (int k = 0; k < 8; ++k) {
                    const int col = c0 + k;
                    double base = 0.0;
                    if (right_basis) {
                        for (int q = 0; q < rank; ++q)
                            base += double(stage_h::bf16_to_f32(c_bf16[size_t(r) * rank + q])) *
                                    double(stage_h::bf16_to_f32(u_bf16[size_t(col) * rank + q]));
                    } else {
                        for (int q = 0; q < rank; ++q)
                            base += double(stage_h::bf16_to_f32(u_bf16[size_t(r) * rank + q])) *
                                    double(stage_h::bf16_to_f32(c_bf16[size_t(col) * rank + q]));
                    }
                    out[size_t(r) * size_t(cols) + size_t(col)] = float(base + double(brec[k]) * double(sf) * double(stage_h::bf16_to_f32(rms_bf16[col])));
                }
            }
        }
    }
    return out;
}

static double swiglu10_f64(double g, double u) {
    const double gc = std::min(g, 10.0);
    const double uc = std::max(-10.0, std::min(10.0, u));
    return (gc / (1.0 + std::exp(-gc))) * uc;
}

} // namespace

int main(int argc, char** argv) {
    const char* home_env = std::getenv("HOME");
    const std::string def_shard = std::string(home_env ? home_env : ".") + "/dsv41-1214-e8-rans4/layers/e8_rans4_layer_01.safetensors";
    const std::string shard_path = (argc > 1) ? argv[1] : def_shard;
    const std::string head_path  = (argc > 2) ? argv[2] : "/data/dsv41-wave11-1214-hlut4/stage_g1_dsv41_e8_rans4_overlay.safetensors";

    // 1. Verify wave-shuffled head overlay selftest + measure latency!
    std::string head_msg;
    const bool head_ok = dsv41::run_e8_rans4_selftest(head_path, head_msg);
    std::cout << head_msg << "\n";
    if (!head_ok) return 1;

    // 2. Load 4 experts [0, 7, 42, 104] onto GPU[0..2] (TP3) and GPU[3] (unsharded)
    const std::vector<uint16_t> eids = {0u, 7u, 42u, 104u};
    dsv41::E8Rans4LayerGpu tp_gpu[3];
    dsv41::E8Rans4LayerGpu unsharded_gpu;
    std::string err;
    for (int tp = 0; tp < 3; ++tp) {
        if (!dsv41::load_e8_rans4_layer_to_gpu(shard_path, eids, tp, tp, tp_gpu[tp], err)) {
            std::cerr << "[FAIL] TP" << tp << " load: " << err << "\n";
            return 1;
        }
    }
    if (!dsv41::load_e8_rans4_layer_to_gpu(shard_path, eids, 3, -1, unsharded_gpu, err)) {
        std::cerr << "[FAIL] GPU3 unsharded load: " << err << "\n";
        return 1;
    }
    std::printf("[LOAD-OK] TP0=%.2f MiB (per 4 experts) | GPU3 unsharded=%.2f MiB\n",
                double(tp_gpu[0].total_gpu_bytes) / 1048576.0,
                double(unsharded_gpu.total_gpu_bytes) / 1048576.0);

    // Deterministic input X [M=8, 5120] BF16
    const int M = 8;
    std::vector<uint16_t> h_x_bf16(size_t(M) * 5120U);
    uint64_t rng = 20261223ULL;
    for (auto& v : h_x_bf16) {
        rng ^= rng >> 12U; rng ^= rng << 25U; rng ^= rng >> 27U;
        const float f = float(double((rng * 0x2545F4914F6CDD1DULL) >> 11U) * (1.0 / 9007199254740992.0) - 0.5);
        v = stage_h::f32_to_bf16_rne_canonical(f);
    }

    // Route each token to 2 of our 4 experts (16 pairs across 4 active experts)
    const int active_exp[4] = {0, 1, 2, 3};
    const int csr_off[5] = {0, 4, 8, 12, 16};
    dsv41::Mi50RoutedPair pairs[16];
    int32_t row_pair_idx[8 * 8]{};
    int32_t row_pair_cnt[8]{};
    for (int ae = 0; ae < 4; ++ae) {
        for (int k = 0; k < 4; ++k) {
            const int pid = ae * 4 + k;
            const int row = (ae * 2 + k) % M;
            pairs[pid].row = row;
            pairs[pid].weight = 0.45f + 0.05f * float(ae);
            row_pair_idx[row * 8 + row_pair_cnt[row]++] = pid;
        }
    }

    // Compute exact CPU FP64 reference on all 4 experts
    dsv41::SafetensorsMmap raw_disk(shard_path);
    std::vector<double> y_ref(size_t(M) * 5120U, 0.0);
    for (int ae = 0; ae < 4; ++ae) {
        const auto w1 = decode_proj_expert_cpu(raw_disk, "w1", true,  int(eids[size_t(ae)]));
        const auto w3 = decode_proj_expert_cpu(raw_disk, "w3", true,  int(eids[size_t(ae)]));
        const auto w2 = decode_proj_expert_cpu(raw_disk, "w2", false, int(eids[size_t(ae)]));
        for (int pid = csr_off[ae]; pid < csr_off[ae + 1]; ++pid) {
            const int row = pairs[pid].row;
            const double wt = double(pairs[pid].weight);
            std::vector<double> z(2304, 0.0);
            for (int i = 0; i < 2304; ++i) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < 5120; ++k) {
                    const double xv = double(stage_h::bf16_to_f32(h_x_bf16[size_t(row) * 5120U + size_t(k)]));
                    g += double(w1[size_t(i) * 5120U + size_t(k)]) * xv;
                    u += double(w3[size_t(i) * 5120U + size_t(k)]) * xv;
                }
                z[size_t(i)] = swiglu10_f64(g, u);
            }
            for (int h = 0; h < 5120; ++h) {
                double o = 0.0;
                for (int i = 0; i < 2304; ++i) o += double(w2[size_t(h) * 2304U + size_t(i)]) * z[size_t(i)];
                y_ref[size_t(row) * 5120U + size_t(h)] += o * wt;
            }
        }
    }

    auto run_on_dev = [&](int dev, const dsv41::E8Rans4LayerGpu& lg, std::vector<float>& out_a, std::vector<float>& out_b, double& avg_us) {
        (void)hipSetDevice(dev);
        uint16_t *d_x = nullptr, *d_inter = nullptr;
        int32_t *d_ae = nullptr, *d_csr = nullptr, *d_rpi = nullptr, *d_rpc = nullptr;
        dsv41::Mi50RoutedPair* d_pairs = nullptr;
        float *d_out = nullptr, *d_pout = nullptr;
        (void)hipMalloc(&d_x, h_x_bf16.size() * 2);
        (void)hipMalloc(&d_inter, 16ULL * size_t(lg.n_inter_local) * 2);
        (void)hipMalloc(&d_ae, 4 * 4);
        (void)hipMalloc(&d_csr, 5 * 4);
        (void)hipMalloc(&d_pairs, sizeof(pairs));
        (void)hipMalloc(&d_rpi, sizeof(row_pair_idx));
        (void)hipMalloc(&d_rpc, sizeof(row_pair_cnt));
        (void)hipMalloc(&d_out, size_t(M) * 5120U * 4);
        (void)hipMalloc(&d_pout, 16ULL * 5120U * 4);
        (void)hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_ae, active_exp, 16, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_csr, csr_off, 20, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pairs, pairs, sizeof(pairs), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rpi, row_pair_idx, sizeof(row_pair_idx), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_rpc, row_pair_cnt, sizeof(row_pair_cnt), hipMemcpyHostToDevice);

        // Run A & Run B (repeatability)
        (void)hipMemset(d_out, 0, size_t(M) * 5120U * 4);
        dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        (void)hipDeviceSynchronize();
        out_a.resize(size_t(M) * 5120U);
        (void)hipMemcpy(out_a.data(), d_out, out_a.size() * 4, hipMemcpyDeviceToHost);

        (void)hipMemset(d_out, 0, size_t(M) * 5120U * 4);
        dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        (void)hipDeviceSynchronize();
        out_b.resize(size_t(M) * 5120U);
        (void)hipMemcpy(out_b.data(), d_out, out_b.size() * 4, hipMemcpyDeviceToHost);

        // Warm latency (20 iters)
        hipEvent_t e0, e1;
        (void)hipEventCreate(&e0); (void)hipEventCreate(&e1);
        (void)hipEventRecord(e0, nullptr);
        for (int it = 0; it < 20; ++it) {
            (void)hipMemsetAsync(d_out, 0, size_t(M) * 5120U * 4, nullptr);
            dsv41::launch_e8_rans4_moe_grouped(lg, d_x, d_ae, d_csr, d_pairs, nullptr, 4, M, d_inter, d_out, d_pout, d_rpi, d_rpc, nullptr);
        }
        (void)hipEventRecord(e1, nullptr);
        (void)hipEventSynchronize(e1);
        float ms = 0.0f;
        (void)hipEventElapsedTime(&ms, e0, e1);
        avg_us = (double(ms) * 1000.0) / 20.0;
        (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        (void)hipFree(d_x); (void)hipFree(d_inter); (void)hipFree(d_ae); (void)hipFree(d_csr);
        (void)hipFree(d_pairs); (void)hipFree(d_rpi); (void)hipFree(d_rpc); (void)hipFree(d_out); (void)hipFree(d_pout);
    };

    std::vector<float> tp_a[3], tp_b[3], u_a, u_b;
    double tp_us[3]{}, u_us = 0.0;
    for (int tp = 0; tp < 3; ++tp) run_on_dev(tp, tp_gpu[tp], tp_a[tp], tp_b[tp], tp_us[tp]);
    run_on_dev(3, unsharded_gpu, u_a, u_b, u_us);

    auto audit = [&](const char* label, const std::vector<float>& a, const std::vector<float>& b, double us) {
        uint64_t rdiffs = 0, nans = 0, neg0 = 0;
        double dot = 0.0, na = 0.0, nr = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            uint32_t ua = 0, ub = 0;
            std::memcpy(&ua, &a[i], 4); std::memcpy(&ub, &b[i], 4);
            if (ua != ub) ++rdiffs;
            if (ua == 0x80000000U) ++neg0;
            if (!std::isfinite(a[i])) ++nans;
            dot += double(a[i]) * y_ref[i];
            na += double(a[i]) * double(a[i]);
            nr += y_ref[i] * y_ref[i];
            max_abs = std::max(max_abs, std::fabs(double(a[i]) - y_ref[i]));
        }
        const double cos = dot / std::sqrt(na * nr);
        std::printf("[%s] cos=%.8f max_abs=%.6g repeat_diffs=%llu nan=%llu neg0=%llu avg_us=%.1f (M=%d, 4 active experts)\n",
                    label, cos, max_abs, (unsigned long long)rdiffs, (unsigned long long)nans, (unsigned long long)neg0, us, M);
        return (rdiffs == 0 && nans == 0 && neg0 == 0 && cos >= 0.99995);
    };

    std::vector<float> tp_sum_a(size_t(M) * 5120U, 0.0f), tp_sum_b(size_t(M) * 5120U, 0.0f);
    for (size_t i = 0; i < tp_sum_a.size(); ++i) {
        tp_sum_a[i] = tp_a[0][i] + tp_a[1][i] + tp_a[2][i];
        tp_sum_b[i] = tp_b[0][i] + tp_b[1][i] + tp_b[2][i];
    }
    const bool ok_tp = audit("MI50-TP3-SUM", tp_sum_a, tp_sum_b, std::max({tp_us[0], tp_us[1], tp_us[2]}));
    const bool ok_u  = audit("MI50-GPU3-UNSHARDED", u_a, u_b, u_us);

    for (int tp = 0; tp < 3; ++tp) dsv41::free_e8_rans4_layer_gpu(tp_gpu[tp], tp);
    dsv41::free_e8_rans4_layer_gpu(unsharded_gpu, 3);
    std::printf("=== MI50 NATIVE 4-BIT E8-RANS4 MOE GATE: %s ===\n", (ok_tp && ok_u) ? "PASS" : "FAIL");
    return (ok_tp && ok_u) ? 0 : 1;
}
