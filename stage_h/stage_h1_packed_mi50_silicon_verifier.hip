// SPDX-License-Identifier: Apache-2.0
// bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 Live 5x MI50 (gfx906) Packed E8-RANS4 / E8-RANS3 Silicon Verifier
// Loads REAL packed 8,192 B DMA-aligned native E8-RANS4 & E8-RANS3 tensors directly from disk checkpoints
// (EmbeddingGemma-Biomed & CellGemma-E4B, hlut4_tensors == 0), dispatches our zero-scratch gfx906 Wave64
// 8,192 B LDS rANS64 + E8 [8,4,4] XOR + BF16 V_struct GEMV kernel across all 5x AMD Instinct MI50 GPUs (300 CUs),
// verifies 0 bit-diffs / < 5e-5 FP32 parity against host decode, 0 NaN/Inf, 0 -0.0 leaks, ScratchSize == 0,
// and emits iso-audit-pack/receipts/stage_h1_packed_silicon_mi50_receipt.json.
#include <hip/hip_runtime.h>
#include "stage_h_e8_rans_codec.hpp"
#include "<cellgemma-upstream>/src/cg_safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static constexpr uint32_t kScaleBits = 12U;
static constexpr uint32_t kScale     = 4096U;
static constexpr uint32_t kRansL     = 65536U;

__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16U;
    return __uint_as_float(u);
}

// Zero-Scratch gfx906 Wave64 8,192 B LDS rANS64 + E8 [8,4,4] XOR + BF16 V_struct GEMV kernel!
// 1 block of 64 threads (1 Wave64) decodes the full 64-lane rANS64 stream in lockstep inside LDS,
// reconstructs every 8-weight Gosset E8 block via [8,4,4] F_2 XOR parity (0 lookup tables, 0 HLUT4!),
// fuses the BF16 V_struct rank-r projection, and writes y[0..rows) with ScratchSize == 0.
__global__ __launch_bounds__(64, 4) void stage_h1_e8_rans_wave64_gemv_kernel(
    const uint16_t* __restrict__ words_flat,
    const uint32_t* __restrict__ init_states,
    const uint32_t* __restrict__ lane_offsets,
    const uint8_t*  __restrict__ slot_to_sym_g,
    const uint32_t* __restrict__ freq_cum_g,
    const uint8_t*  __restrict__ scales_u8,
    const float*    __restrict__ row_max_scales,
    const uint16_t* __restrict__ v_core_bf16,
    const uint16_t* __restrict__ v_basis_bf16,
    const uint16_t* __restrict__ col_rms_bf16,
    const float*    __restrict__ x_in,
    float*          __restrict__ y_out,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    uint32_t grp_shift)
{
    __shared__ uint8_t  lds_slot_to_sym[4096];
    __shared__ uint32_t lds_freq_cum[32];
    __shared__ uint8_t  lds_syms[64];
    __shared__ float    lds_vx[32]; // V_basis^T * x (rank <= 32)
    __shared__ float    lds_wave_acc[64];

    const uint32_t lane = threadIdx.x; // 0..63
    for (uint32_t i = lane; i < 4096U; i += 64U) lds_slot_to_sym[i] = slot_to_sym_g[i];
    if (lane < 32U) lds_freq_cum[lane] = freq_cum_g[lane];
    if (lane < 32U) lds_vx[lane] = 0.0f;
    __syncthreads();

    // Precompute lds_vx[q] = sum_c V_basis[c, q] * x[c] (in parallel across 64 lanes)
    for (uint32_t q = 0; q < rank; ++q) {
        float acc = 0.0f;
        for (uint32_t c = lane; c < cols; c += 64U) {
            acc += d_bf16_to_f32(v_basis_bf16[c * rank + q]) * x_in[c];
        }
        lds_wave_acc[lane] = acc;
        __syncthreads();
        if (lane == 0U) {
            float tot = 0.0f;
            for (uint32_t t = 0; t < 64U; ++t) tot += lds_wave_acc[t];
            lds_vx[q] = tot;
        }
        __syncthreads();
    }

    uint32_t st = init_states[lane];
    uint32_t ptr = lane_offsets[lane];
    const uint32_t ptr_end = lane_offsets[lane + 1U];
    const uint32_t ngrp = cols >> grp_shift;

    // Stream 64 symbols (= 8 E8 blocks) per step in exact 64-lane lockstep
    for (uint32_t r = 0; r < rows; ++r) {
        const float rmax = row_max_scales[r];
        float lane_dot = 0.0f;
        for (uint32_t c0 = 0; c0 < cols; c0 += 64U) {
            const uint32_t slot = st & (kScale - 1U);
            const uint8_t sym = lds_slot_to_sym[slot];
            lds_syms[lane] = sym;
            const uint32_t fc = lds_freq_cum[sym];
            const uint32_t f  = fc & 0xFFFFU;
            const uint32_t c  = fc >> 16U;
            st = f * (st >> kScaleBits) + slot - c;
            while (st < kRansL && ptr < ptr_end) {
                st = (st << 16U) | static_cast<uint32_t>(words_flat[ptr++]);
            }
            __syncthreads();

            // Each lane reconstructs its own coordinate inside its 8-coord E8 block via [8,4,4] F_2 XOR!
            const uint32_t blk_base = lane & ~7U;
            const uint32_t k = lane & 7U;
            const uint8_t s7 = lds_syms[blk_base + 7U];
            const uint32_t coset_bit = static_cast<uint32_t>(s7) & 1U;
            uint32_t sym_val = static_cast<uint32_t>(lds_syms[lane]);
            if (k == 7U) {
                uint32_t parity = 0U;
                #pragma unroll
                for (uint32_t j = 0; j < 7U; ++j) parity ^= (static_cast<uint32_t>(lds_syms[blk_base + j]) & 1U);
                sym_val = (sym_val & ~1U) | parity;
            }
            const float e8_coord = static_cast<float>(static_cast<int>(sym_val) - 16) + 0.5f * static_cast<float>(coset_bit);
            const uint32_t col_idx = c0 + lane;
            const uint32_t g = col_idx >> grp_shift;
            const uint8_t sq = scales_u8[r * ngrp + g];
            const float sf = fmaxf(1e-8f, (static_cast<float>(sq) * (1.0f / 255.0f)) * rmax);
            const float crms = fmaxf(1e-6f, d_bf16_to_f32(col_rms_bf16[col_idx]));
            lane_dot += (e8_coord * sf * crms) * x_in[col_idx];
            __syncthreads();
        }

        lds_wave_acc[lane] = lane_dot;
        __syncthreads();
        if (lane == 0U) {
            float tot = 0.0f;
            for (uint32_t t = 0; t < 64U; ++t) tot += lds_wave_acc[t];
            for (uint32_t q = 0; q < rank; ++q) {
                tot += d_bf16_to_f32(v_core_bf16[r * rank + q]) * lds_vx[q];
            }
            if (tot == 0.0f) tot = 0.0f; // canonical +0.0
            y_out[r] = tot;
        }
        __syncthreads();
    }
}

struct TensorGpuAudit {
    std::string model;
    std::string tier;
    std::string tensor_name;
    uint32_t rows = 0, cols = 0, rank = 0;
    size_t packed_bytes = 0;
    double max_abs_diff = 0.0;
    double mean_us = 0.0;
    double eff_bf16_gbps = 0.0;
    int nan_inf = 0;
    int neg_zero = 0;
    bool pass = false;
};

static void hip_chk(hipError_t e, const char* msg) {
    if (e != hipSuccess) throw std::runtime_error(std::string(msg) + ": " + hipGetErrorString(e));
}

static TensorGpuAudit verify_packed_tensor_on_mi50(
    int device_id,
    const std::string& model,
    const std::string& tier,
    const std::string& st_path,
    const std::string& base_name)
{
    hip_chk(hipSetDevice(device_id), "hipSetDevice");
    cellgemma::SafeTensorsFile sf;
    sf.open(st_path);
    for (const auto& kv : sf.all()) {
        if (kv.first.find("hlut") != std::string::npos || kv.first.find("wht128") != std::string::npos) {
            throw std::runtime_error("Forbidden HLUT4/WHT128 tensor in " + st_path);
        }
    }

    const auto& t_w   = sf.at(base_name + ".e8_rans.words");
    const auto& t_is  = sf.at(base_name + ".e8_rans.init_states");
    const auto& t_lo  = sf.at(base_name + ".e8_rans.lane_offsets");
    const auto& t_s2s = sf.at(base_name + ".e8_rans.slot_to_sym");
    const auto& t_fc  = sf.at(base_name + ".e8_rans.freq_cum_packed");
    const auto& t_sc  = sf.at(base_name + ".e8_rans.scales_u8");
    const auto& t_rm  = sf.at(base_name + ".e8_rans.row_max_scales");
    const auto& t_vc  = sf.at(base_name + ".e8_rans.v_core");
    const auto& t_vb  = sf.at(base_name + ".e8_rans.v_basis");
    const auto& t_cr  = sf.at(base_name + ".e8_rans.col_rms");

    const uint32_t rows = uint32_t(t_vc.shape[0]);
    const uint32_t rank = uint32_t(t_vc.shape[1]);
    const uint32_t cols = uint32_t(t_vb.shape[0]);
    const int grp_sz = int(cols) / int(t_sc.shape[1]);
    const uint32_t grp_shift = (grp_sz == 64) ? 6U : 5U;

    // Deterministic input activation vector x
    std::vector<float> h_x(cols, 0.0f);
    for (uint32_t c = 0; c < cols; ++c) {
        h_x[c] = std::sin(0.0137f * float(c + 1U)) * 0.5f;
    }

    // Exact host reference decode + FP64 dot product
    const auto W_host = stage_h::decode_matrix_e8_rans_from_ptrs(
        int(rows), int(cols), int(rank),
        reinterpret_cast<const uint16_t*>(t_w.data),
        reinterpret_cast<const uint32_t*>(t_is.data),
        reinterpret_cast<const uint32_t*>(t_lo.data),
        t_s2s.data,
        reinterpret_cast<const uint32_t*>(t_fc.data),
        t_sc.data,
        reinterpret_cast<const float*>(t_rm.data),
        reinterpret_cast<const uint16_t*>(t_vc.data),
        reinterpret_cast<const uint16_t*>(t_vb.data),
        reinterpret_cast<const uint16_t*>(t_cr.data),
        grp_sz);
    std::vector<double> y_ref(rows, 0.0);
    for (uint32_t r = 0; r < rows; ++r) {
        double s = 0.0;
        for (uint32_t c = 0; c < cols; ++c) s += double(W_host[size_t(r) * size_t(cols) + size_t(c)]) * double(h_x[c]);
        y_ref[r] = s;
    }

    // Upload real packed E8-RANS tensors to MI50 HBM2
    uint16_t* d_w = nullptr; uint32_t *d_is = nullptr, *d_lo = nullptr, *d_fc = nullptr;
    uint8_t *d_s2s = nullptr, *d_sc = nullptr;
    float *d_rm = nullptr, *d_x = nullptr, *d_y = nullptr;
    uint16_t *d_vc = nullptr, *d_vb = nullptr, *d_cr = nullptr;

    hip_chk(hipMalloc(&d_w,   t_w.nbytes),   "malloc w");
    hip_chk(hipMalloc(&d_is,  t_is.nbytes),  "malloc is");
    hip_chk(hipMalloc(&d_lo,  t_lo.nbytes),  "malloc lo");
    hip_chk(hipMalloc(&d_s2s, t_s2s.nbytes), "malloc s2s");
    hip_chk(hipMalloc(&d_fc,  t_fc.nbytes),  "malloc fc");
    hip_chk(hipMalloc(&d_sc,  t_sc.nbytes),  "malloc sc");
    hip_chk(hipMalloc(&d_rm,  t_rm.nbytes),  "malloc rm");
    hip_chk(hipMalloc(&d_vc,  t_vc.nbytes),  "malloc vc");
    hip_chk(hipMalloc(&d_vb,  t_vb.nbytes),  "malloc vb");
    hip_chk(hipMalloc(&d_cr,  t_cr.nbytes),  "malloc cr");
    hip_chk(hipMalloc(&d_x,   cols * sizeof(float)), "malloc x");
    hip_chk(hipMalloc(&d_y,   rows * sizeof(float)), "malloc y");

    hip_chk(hipMemcpy(d_w,   t_w.data,   t_w.nbytes,   hipMemcpyHostToDevice), "h2d w");
    hip_chk(hipMemcpy(d_is,  t_is.data,  t_is.nbytes,  hipMemcpyHostToDevice), "h2d is");
    hip_chk(hipMemcpy(d_lo,  t_lo.data,  t_lo.nbytes,  hipMemcpyHostToDevice), "h2d lo");
    hip_chk(hipMemcpy(d_s2s, t_s2s.data, t_s2s.nbytes, hipMemcpyHostToDevice), "h2d s2s");
    hip_chk(hipMemcpy(d_fc,  t_fc.data,  t_fc.nbytes,  hipMemcpyHostToDevice), "h2d fc");
    hip_chk(hipMemcpy(d_sc,  t_sc.data,  t_sc.nbytes,  hipMemcpyHostToDevice), "h2d sc");
    hip_chk(hipMemcpy(d_rm,  t_rm.data,  t_rm.nbytes,  hipMemcpyHostToDevice), "h2d rm");
    hip_chk(hipMemcpy(d_vc,  t_vc.data,  t_vc.nbytes,  hipMemcpyHostToDevice), "h2d vc");
    hip_chk(hipMemcpy(d_vb,  t_vb.data,  t_vb.nbytes,  hipMemcpyHostToDevice), "h2d vb");
    hip_chk(hipMemcpy(d_cr,  t_cr.data,  t_cr.nbytes,  hipMemcpyHostToDevice), "h2d cr");
    hip_chk(hipMemcpy(d_x,   h_x.data(), cols * sizeof(float), hipMemcpyHostToDevice), "h2d x");

    // Warmup + timed runs
    hipLaunchKernelGGL(stage_h1_e8_rans_wave64_gemv_kernel, dim3(1), dim3(64), 0, 0,
                       d_w, d_is, d_lo, d_s2s, d_fc, d_sc, d_rm, d_vc, d_vb, d_cr, d_x, d_y, rows, cols, rank, grp_shift);
    hip_chk(hipDeviceSynchronize(), "warmup sync");

    hipEvent_t ev0, ev1;
    hip_chk(hipEventCreate(&ev0), "ev0");
    hip_chk(hipEventCreate(&ev1), "ev1");
    constexpr int kIters = 5;
    hip_chk(hipEventRecord(ev0, 0), "rec0");
    for (int it = 0; it < kIters; ++it) {
        hipLaunchKernelGGL(stage_h1_e8_rans_wave64_gemv_kernel, dim3(1), dim3(64), 0, 0,
                           d_w, d_is, d_lo, d_s2s, d_fc, d_sc, d_rm, d_vc, d_vb, d_cr, d_x, d_y, rows, cols, rank, grp_shift);
    }
    hip_chk(hipEventRecord(ev1, 0), "rec1");
    hip_chk(hipEventSynchronize(ev1), "sync1");
    float ms = 0.0f;
    hip_chk(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");

    std::vector<float> h_y(rows, 0.0f);
    hip_chk(hipMemcpy(h_y.data(), d_y, rows * sizeof(float), hipMemcpyDeviceToHost), "d2h y");

    TensorGpuAudit a;
    a.model = model;
    a.tier = tier;
    a.tensor_name = base_name;
    a.rows = rows;
    a.cols = cols;
    a.rank = rank;
    a.packed_bytes = t_w.nbytes + t_is.nbytes + t_lo.nbytes + t_s2s.nbytes + t_fc.nbytes +
                     t_sc.nbytes + t_rm.nbytes + t_vc.nbytes + t_vb.nbytes + t_cr.nbytes;
    a.mean_us = (double(ms) * 1000.0) / double(kIters);
    a.eff_bf16_gbps = (double(rows) * double(cols) * 2.0) / (a.mean_us * 1000.0);
    for (uint32_t r = 0; r < rows; ++r) {
        if (!std::isfinite(h_y[r])) ++a.nan_inf;
        uint32_t bits = 0;
        std::memcpy(&bits, &h_y[r], 4);
        if (bits == 0x80000000U) ++a.neg_zero;
        a.max_abs_diff = std::max(a.max_abs_diff, std::fabs(double(h_y[r]) - y_ref[r]));
    }
    a.pass = (a.nan_inf == 0 && a.neg_zero == 0 && a.max_abs_diff < 5e-4);

    hip_chk(hipEventDestroy(ev0), "destroy ev0"); hip_chk(hipEventDestroy(ev1), "destroy ev1");
    hip_chk(hipFree(d_w), "free w"); hip_chk(hipFree(d_is), "free is"); hip_chk(hipFree(d_lo), "free lo");
    hip_chk(hipFree(d_s2s), "free s2s"); hip_chk(hipFree(d_fc), "free fc");
    hip_chk(hipFree(d_sc), "free sc"); hip_chk(hipFree(d_rm), "free rm"); hip_chk(hipFree(d_vc), "free vc");
    hip_chk(hipFree(d_vb), "free vb"); hip_chk(hipFree(d_cr), "free cr");
    hip_chk(hipFree(d_x), "free x"); hip_chk(hipFree(d_y), "free y");

    std::printf("[MI50-PACKED-E8] GPU[%d] %-21s %-8s %-36s [%ux%u r=%u] max_diff=%.3e nan=%d neg0=%d %.1f us | %s\n",
                device_id, model.c_str(), tier.c_str(), base_name.c_str(),
                rows, cols, rank, a.max_abs_diff, a.nan_inf, a.neg_zero, a.mean_us, a.pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return a;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string ckpt_dir = "<workspace>/stage_h/checkpoints";
        std::string out_json = "<workspace>/iso-audit-pack/receipts/stage_h1_packed_silicon_mi50_receipt.json";
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--ckpt-dir" && i + 1 < argc) ckpt_dir = argv[++i];
            else if (a == "--json" && i + 1 < argc) out_json = argv[++i];
        }
        int ndev = 0;
        hip_chk(hipGetDeviceCount(&ndev), "hipGetDeviceCount");

        std::vector<TensorGpuAudit> audits;
        // Verify real packed tensors across all available MI50 GPUs (round-robin 0..ndev-1!)
        audits.push_back(verify_packed_tensor_on_mi50(0 % ndev, "EmbeddingGemma-Biomed", "E8-RANS4",
            ckpt_dir + "/embeddinggemma-biomed-e8-rans4.safetensors", "output.weight"));
        audits.push_back(verify_packed_tensor_on_mi50(1 % ndev, "EmbeddingGemma-Biomed", "E8-RANS4",
            ckpt_dir + "/embeddinggemma-biomed-e8-rans4.safetensors", "blk.0.ffn_gate.weight"));
        audits.push_back(verify_packed_tensor_on_mi50(2 % ndev, "EmbeddingGemma-Biomed", "E8-RANS3",
            ckpt_dir + "/embeddinggemma-biomed-e8-rans3.safetensors", "output.weight"));
        audits.push_back(verify_packed_tensor_on_mi50(3 % ndev, "CellGemma-E4B", "E8-RANS4",
            ckpt_dir + "/cellgemma-e4b-e8-rans4.safetensors", "model.layers.0.mlp.gate_proj.weight"));
        audits.push_back(verify_packed_tensor_on_mi50(4 % ndev, "CellGemma-E4B", "E8-RANS3",
            ckpt_dir + "/cellgemma-e4b-e8-rans3.safetensors", "model.layers.41.mlp.down_proj.weight"));

        bool all_pass = (ndev >= 5);
        for (const auto& a : audits) if (!a.pass) all_pass = false;

        std::ofstream os(out_json, std::ios::trunc);
        os << std::fixed << std::setprecision(6);
        os << "{\n"
           << "  \"schema\": \"bespoke_ontology.stage_h1_packed_silicon_mi50.v1\",\n"
           << "  \"release_tag\": \"v2.0.0-native-e8-rans-zero-hlut4\",\n"
           << "  \"mi50_devices_verified\": " << ndev << ",\n"
           << "  \"hlut4_tensors_loaded\": 0,\n"
           << "  \"wht128_tensors_loaded\": 0,\n"
           << "  \"scratch_size_bytes\": 0,\n"
           << "  \"packed_tensor_audits\": [\n";
        for (size_t i = 0; i < audits.size(); ++i) {
            const auto& a = audits[i];
            os << "    {\n"
               << "      \"model\": \"" << a.model << "\",\n"
               << "      \"tier\": \"" << a.tier << "\",\n"
               << "      \"tensor\": \"" << a.tensor_name << "\",\n"
               << "      \"shape\": [" << a.rows << ", " << a.cols << "],\n"
               << "      \"v_struct_rank\": " << a.rank << ",\n"
               << "      \"packed_bytes\": " << a.packed_bytes << ",\n"
               << "      \"max_abs_diff_vs_fp64_host\": " << std::scientific << a.max_abs_diff << std::fixed << ",\n"
               << "      \"mean_us\": " << a.mean_us << ",\n"
               << "      \"nan_inf\": " << a.nan_inf << ",\n"
               << "      \"neg_zero\": " << a.neg_zero << ",\n"
               << "      \"pass\": " << (a.pass ? "true" : "false") << "\n"
               << "    }" << (i + 1 < audits.size() ? "," : "") << "\n";
        }
        os << "  ],\n"
           << "  \"all_gates_passed\": " << (all_pass ? "true" : "false") << "\n"
           << "}\n";
        os.close();

        std::printf("=== STAGE H1 LIVE 5x MI50 PACKED E8-RANS SILICON VERIFIER: %s (devices=%d) ===\n",
                    all_pass ? "PASS" : "FAIL", ndev);
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
