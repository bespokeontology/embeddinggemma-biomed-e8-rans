// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11: Fixed Pre-Allocated HBM2 Workspace & rocBLAS FP16->FP32 (v_dot2_f32_f16)
// Prefill GEMM Dispatcher for 5x AMD Instinct MI50 (gfx906 Vega 20) — 100% Uniform WHT128-HLUT4!
//   - Zero dynamic hipMalloc at runtime!
//   - Handles 100% of dense FP8 GEMMs (M >= 64, including wq_b & wo_b), grouped wo_a FP8 GEMMs,
//     dense BF16 GEMMs, and 100% WHT128-HLUT4 routed experts (TP3 [768,5120] B=8 HHHS and
//     unsharded dev3/dev4 [2304,5120] B=1 HHHS).
// 100% Pure C++17 / HIP / rocBLAS — Zero Python Anywhere.

#include "dsv41_wave9_3_prefill_kernels.hpp"
#include "dsv41_hlut4_kernels.hpp"
#include "dsv41_e8_rans4_moe_kernels.hpp"
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace dsv41 {

class RocblasPrefillEngine {
public:
    static constexpr int kHidden = 5120;
    static constexpr int kDefaultDenseThreshM  = 64;
    static constexpr int kDefaultExpertThreshM = 16;

    RocblasPrefillEngine() = default;
    ~RocblasPrefillEngine() { shutdown(); }

    RocblasPrefillEngine(const RocblasPrefillEngine&) = delete;
    RocblasPrefillEngine& operator=(const RocblasPrefillEngine&) = delete;

    struct ExpertBucketDesc {
        int eid;
        int p_start;
        int m_e;
    };

    // is_dev3 == true  : unsharded N_inter = 2304 (offload_max_b=1..4 -> 45..180 MiB w_f16)
    // is_dev3 == false : TP3 rank N_inter  =  768 (B=8 strided-batched HHHS -> 120 MiB w_f16)
    void init(int dev_id, hipStream_t stream, bool is_dev3, int max_bucket_m = 0, int offload_max_b = 1) {
        shutdown();
        dev_id_ = dev_id;
        is_dev3_ = is_dev3;
        offload_max_b_ = is_dev3 ? std::clamp(offload_max_b, 1, 4) : 8;
        max_bucket_m_ = (max_bucket_m > 0) ? max_bucket_m : 1024;
        n_inter_ = is_dev3 ? 2304 : 768;

        check_hip(hipSetDevice(dev_id_), "RocblasPrefillEngine hipSetDevice");
        check_rb(rocblas_create_handle(&handle_), "rocblas_create_handle");
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");
        check_rb(rocblas_set_pointer_mode(handle_, rocblas_pointer_mode_host), "rocblas_set_pointer_mode");
        check_rb(rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed), "rocblas_set_atomics_mode");

        // 16 MiB rocBLAS device workspace on both TP3 and dev3/dev4 (enables Tensile split-K!)
        ws_bytes_ = 16ULL << 20;
        check_hip(hipMalloc(&d_rb_ws_, ws_bytes_), "hipMalloc(d_rb_ws_)");
        check_rb(rocblas_set_workspace(handle_, d_rb_ws_, ws_bytes_), "rocblas_set_workspace");

        // Largest unpacked FP16 weight buffer:
        //   dev3/dev4 : offload_max_b_ x [4608, 5120] = 45..180 MiB (enables B=3/4 HHHS strided-batched on Switch#1/2!)
        //   TP3       : 8x [1536, 5120] = 120.0 MiB (enables B=8 HHHS strided-batched rocBLAS!)
        w_f16_elems_ = is_dev3 ? (size_t(offload_max_b_) * 4608ULL * 5120ULL) : (8ULL * 1536ULL * 5120ULL);
        x_f16_elems_ = is_dev3
            ? (size_t(max_bucket_m_) * size_t(kHidden))
            : std::max<size_t>(2048ULL * size_t(kHidden), size_t(max_bucket_m_) * size_t(kHidden));
        y_f32_elems_ = is_dev3
            ? (size_t(max_bucket_m_) * size_t(kHidden))
            : std::max<size_t>(512ULL * 12288ULL, size_t(max_bucket_m_) * size_t(kHidden));
        zrot_f16_elems_ = is_dev3
            ? (size_t(max_bucket_m_) * size_t(n_inter_))
            : std::max<size_t>(2048ULL * size_t(n_inter_), size_t(max_bucket_m_) * size_t(n_inter_));

        check_hip(hipMalloc(&d_w_f16_, w_f16_elems_ * sizeof(uint16_t)), "hipMalloc(d_w_f16_)");
        check_hip(hipMalloc(&d_x_f16_, x_f16_elems_ * sizeof(uint16_t)), "hipMalloc(d_x_f16_)");
        check_hip(hipMalloc(&d_y_f32_, y_f32_elems_ * sizeof(float)),    "hipMalloc(d_y_f32_)");
        check_hip(hipMalloc(&d_zrot_f16_, zrot_f16_elems_ * sizeof(uint16_t)), "hipMalloc(d_zrot_f16_)");
        check_hip(hipMalloc(&d_batch_eids_, 16u * 768u * sizeof(int32_t)), "hipMalloc(d_batch_eids_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_batch_eids_), 16u * 768u * sizeof(int32_t), hipHostMallocDefault),
                  "hipHostMalloc(h_batch_eids_)");
        check_hip(hipHostMalloc(reinterpret_cast<void**>(&h_res_meta_ring_),
                                kResMetaSlots * kResMetaSlotBytes, hipHostMallocDefault),
                  "hipHostMalloc(h_res_meta_ring_)");

        // Pre-warm ONLY the exact HHHS (FP16-out, FP32-compute) & HHSS Tensile shapes needed!
        {
            const float alpha = 1.0f, beta = 0.0f;
            uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
            auto warm_hhhs = [&](int n_out, int m_rows, int k_in) {
                (void)rocblas_gemm_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    n_out, m_rows, k_in, &alpha,
                    d_w_f16_, rocblas_datatype_f16_r, k_in,
                    d_x_f16_, rocblas_datatype_f16_r, k_in,
                    &beta,
                    d_y_f16, rocblas_datatype_f16_r, n_out,
                    d_y_f16, rocblas_datatype_f16_r, n_out,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            };
            auto warm_hhss = [&](int n_out, int m_rows, int k_in) {
                (void)rocblas_gemm_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    n_out, m_rows, k_in, &alpha,
                    d_w_f16_, rocblas_datatype_f16_r, k_in,
                    d_x_f16_, rocblas_datatype_f16_r, k_in,
                    &beta,
                    d_y_f32_, rocblas_datatype_f32_r, n_out,
                    d_y_f32_, rocblas_datatype_f32_r, n_out,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            };
            const int warm_ms[5] = {12, 24, 64, 128, 384};
            for (int wm : warm_ms) {
                if (is_dev3_) {
                    warm_hhhs(4608, wm, 5120);
                    warm_hhhs(5120, wm, 2304);
                    if (offload_max_b_ >= 2 && (wm == 64 || wm == 128)) {
                        for (int bb = 2; bb <= offload_max_b_; ++bb) {
                            (void)rocblas_gemm_strided_batched_ex(
                                handle_, rocblas_operation_transpose, rocblas_operation_none,
                                4608, wm, 5120, &alpha,
                                d_w_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(4608) * 5120,
                                d_x_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                                &beta,
                                d_y_f16, rocblas_datatype_f16_r, 4608, rocblas_stride(wm) * 4608,
                                d_y_f16, rocblas_datatype_f16_r, 4608, rocblas_stride(wm) * 4608,
                                bb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                            (void)rocblas_gemm_strided_batched_ex(
                                handle_, rocblas_operation_transpose, rocblas_operation_none,
                                5120, wm, 2304, &alpha,
                                d_w_f16_,    rocblas_datatype_f16_r, 2304, rocblas_stride(5120) * 2304,
                                d_zrot_f16_, rocblas_datatype_f16_r, 2304, rocblas_stride(wm) * 2304,
                                &beta,
                                d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                                d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                                bb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        }
                    }
                } else {
                    warm_hhhs(1536, wm, 5120);
                    warm_hhhs(5120, wm, 768);
                    warm_hhhs(4608, wm, 5120);
                    warm_hhhs(5120, wm, 2304);
                    warm_hhhs(384,  wm, 5120);
                    if (wm == 64 || wm == 128 || wm == 384) {
                        // Pre-warm HHSS (F32 out) Tensile code objects used by router / comp / wo_a / wo_b
                        // so zero lazy hipModuleLoadData fires while multi-GPU HostRingAllReduce is in flight!
                        warm_hhss(384,  wm, 5120);
                        warm_hhss(512,  wm, 5120);
                        warm_hhss(5120, wm, 3072);
                        warm_hhss(5120, wm, 2048);
                        warm_hhhs(1792, wm, 5120);
                        if (wm == 384) {
                            warm_hhhs(25600, 384, 2048);
                        }
                        warm_hhhs(5120, wm, 3072);
                        warm_hhhs(5120, wm, 2048);
                        (void)rocblas_gemm_strided_batched_ex(
                            handle_, rocblas_operation_transpose, rocblas_operation_none,
                            1024, wm, 4096, &alpha,
                            d_w_f16_, rocblas_datatype_f16_r, 4096, 1024LL * 4096LL,
                            d_x_f16_, rocblas_datatype_f16_r, 3 * 4096, 4096LL,
                            &beta,
                            d_y_f32_, rocblas_datatype_f32_r, 3 * 1024, 1024LL,
                            d_y_f32_, rocblas_datatype_f32_r, 3 * 1024, 1024LL,
                            3, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    }
                    if (wm == 64 || wm == 128) {
                        (void)rocblas_gemm_strided_batched_ex(
                            handle_, rocblas_operation_transpose, rocblas_operation_none,
                            1536, wm, 5120, &alpha,
                            d_w_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(1536) * 5120,
                            d_x_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            &beta,
                            d_y_f16, rocblas_datatype_f16_r, 1536, rocblas_stride(wm) * 1536,
                            d_y_f16, rocblas_datatype_f16_r, 1536, rocblas_stride(wm) * 1536,
                            8, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        if (wm == 128) {
                            // Pre-warm HHSS/HHHS exact SWA + CSA2 attention shapes (24h & 16h)
                            const int warm_hc[2] = {24, 16};
                            for (int hc : warm_hc) {
                                const int n_tile = 128 * hc;
                                (void)rocblas_gemm_strided_batched_ex(
                                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                                    256, n_tile, 512, &alpha,
                                    d_w_f16_, rocblas_datatype_f16_r, 512, rocblas_stride(256) * 512,
                                    d_x_f16_, rocblas_datatype_f16_r, 512, rocblas_stride(n_tile) * 512,
                                    &beta,
                                    d_y_f32_, rocblas_datatype_f32_r, 256, rocblas_stride(n_tile) * 256,
                                    d_y_f32_, rocblas_datatype_f32_r, 256, rocblas_stride(n_tile) * 256,
                                    2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                                (void)rocblas_gemm_strided_batched_ex(
                                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                                    512, n_tile, 256, &alpha,
                                    d_w_f16_, rocblas_datatype_f16_r, 256, rocblas_stride(512) * 256,
                                    d_x_f16_, rocblas_datatype_f16_r, 256, rocblas_stride(n_tile) * 256,
                                    &beta,
                                    d_y_f16, rocblas_datatype_f16_r, 512, rocblas_stride(n_tile) * 512,
                                    d_y_f16, rocblas_datatype_f16_r, 512, rocblas_stride(n_tile) * 512,
                                    2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                                (void)rocblas_gemm_ex(
                                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                                    1024, 2 * n_tile, 512, &alpha,
                                    d_zrot_f16_, rocblas_datatype_f16_r, 512,
                                    d_w_f16_,    rocblas_datatype_f16_r, 512,
                                    &beta,
                                    d_y_f32_, rocblas_datatype_f32_r, 1024,
                                    d_y_f32_, rocblas_datatype_f32_r, 1024,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                                (void)rocblas_gemm_ex(
                                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                                    512, 2 * n_tile, 1024, &alpha,
                                    d_zrot_f16_, rocblas_datatype_f16_r, 1024,
                                    d_w_f16_,    rocblas_datatype_f16_r, 1024,
                                    &alpha,
                                    d_y_f16, rocblas_datatype_f16_r, 512,
                                    d_y_f16, rocblas_datatype_f16_r, 512,
                                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                            }
                        }
                        (void)rocblas_gemm_strided_batched_ex(
                            handle_, rocblas_operation_transpose, rocblas_operation_none,
                            5120, wm, 768, &alpha,
                            d_w_f16_, rocblas_datatype_f16_r, 768, rocblas_stride(5120) * 768,
                            d_zrot_f16_, rocblas_datatype_f16_r, 768, rocblas_stride(wm) * 768,
                            &beta,
                            d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            8, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        (void)rocblas_gemm_strided_batched_ex(
                            handle_, rocblas_operation_transpose, rocblas_operation_none,
                            4608, wm, 5120, &alpha,
                            d_w_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(4608) * 5120,
                            d_x_f16_, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            &beta,
                            d_y_f16, rocblas_datatype_f16_r, 4608, rocblas_stride(wm) * 4608,
                            d_y_f16, rocblas_datatype_f16_r, 4608, rocblas_stride(wm) * 4608,
                            2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                        (void)rocblas_gemm_strided_batched_ex(
                            handle_, rocblas_operation_transpose, rocblas_operation_none,
                            5120, wm, 2304, &alpha,
                            d_w_f16_, rocblas_datatype_f16_r, 2304, rocblas_stride(5120) * 2304,
                            d_zrot_f16_, rocblas_datatype_f16_r, 2304, rocblas_stride(wm) * 2304,
                            &beta,
                            d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            d_y_f16, rocblas_datatype_f16_r, 5120, rocblas_stride(wm) * 5120,
                            2, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                    }
                }
            }
            if (!is_dev3_) {
                // Wave 10 Phase C.1: Pre-warm all dense M>=1024 HHHS shapes (wqkv, wq_b, wo_a, wo_b, sh_w13, sh_w2)
                warm_hhhs(12288, 1024, 1280);
                warm_hhhs(8192,  1024, 1280);
                warm_hhhs(1792,  1024, 5120);
                warm_hhhs(1536,  1024, 5120);
                warm_hhhs(5120,  1024, 768);
                warm_hhhs(5120,  1024, 2048);
                warm_hhhs(5120,  1024, 3072);
                for (int gc = 2; gc <= 3; ++gc) {
                    (void)rocblas_gemm_strided_batched_ex(
                        handle_, rocblas_operation_transpose, rocblas_operation_none,
                        1024, 512, 4096, &alpha,
                        d_w_f16_, rocblas_datatype_f16_r, 4096, 1024LL * 4096LL,
                        d_x_f16_, rocblas_datatype_f16_r, gc * 4096, 4096LL,
                        &beta,
                        d_y_f16, rocblas_datatype_f16_r, gc * 1024, 1024LL,
                        d_y_f16, rocblas_datatype_f16_r, gc * 1024, 1024LL,
                        gc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                }
            }
            launch_w93_bf16_to_f16(d_w_f16_, d_x_f16_, 256u, stream);
            launch_w93_f32_to_bf16_rne(d_y_f32_, d_x_f16_, 256u, stream);
            launch_w94_f16_to_bf16_rne(d_y_f16, d_x_f16_, 256u, stream);
            launch_w10_f16_to_f32(d_x_f16_, d_y_f32_, 256u, stream);
            launch_w93_unpack_fp8_to_f16(
                reinterpret_cast<const uint8_t*>(d_w_f16_),
                reinterpret_cast<const uint8_t*>(d_x_f16_),
                d_zrot_f16_, 32, 32, false, stream);
            launch_w94_swiglu10_wht128_f16_to_f16(
                d_y_f16, reinterpret_cast<const uint64_t*>(d_w_f16_), d_zrot_f16_, 1, 128, stream);
            check_hip(hipStreamSynchronize(stream), "prewarm RocblasPrefillEngine");
        }
        active_ = true;
    }

    void shutdown() {
        if (!active_ && handle_ == nullptr) return;
        (void)hipSetDevice(dev_id_);
        if (handle_ != nullptr)      { (void)rocblas_destroy_handle(handle_); handle_ = nullptr; }
        if (d_rb_ws_ != nullptr)     { (void)hipFree(d_rb_ws_);      d_rb_ws_ = nullptr; }
        if (d_w_f16_ != nullptr)     { (void)hipFree(d_w_f16_);      d_w_f16_ = nullptr; }
        if (d_x_f16_ != nullptr)     { (void)hipFree(d_x_f16_);      d_x_f16_ = nullptr; }
        if (d_y_f32_ != nullptr)     { (void)hipFree(d_y_f32_);      d_y_f32_ = nullptr; }
        if (d_zrot_f16_ != nullptr)  { (void)hipFree(d_zrot_f16_);   d_zrot_f16_ = nullptr; }
        if (d_batch_eids_ != nullptr){ (void)hipFree(d_batch_eids_); d_batch_eids_ = nullptr; }
        if (h_batch_eids_ != nullptr){ (void)hipHostFree(h_batch_eids_); h_batch_eids_ = nullptr; }
        if (h_res_meta_ring_ != nullptr){ (void)hipHostFree(h_res_meta_ring_); h_res_meta_ring_ = nullptr; }
        active_ = false;
    }

    static constexpr size_t kResMetaSlots        = 64u;
    static constexpr size_t kResMetaMaxTiles     = 2048u;
    static constexpr size_t kResMetaMaxM         = 2048u;
    static constexpr size_t kResMetaOffTiles     = 0u;
    static constexpr size_t kResMetaOffRowIdx    = kResMetaMaxTiles * sizeof(E8GroupedTileDesc);         // 16,384 B
    static constexpr size_t kResMetaOffRowCnt    = kResMetaOffRowIdx + kResMetaMaxM * 8u * sizeof(int32_t); // 81,920 B
    static constexpr size_t kResMetaSlotBytes    = kResMetaOffRowCnt + kResMetaMaxM * sizeof(int32_t);      // 90,112 B

    bool active() const noexcept { return active_; }
    int  offload_max_b() const noexcept { return offload_max_b_; }
    uint16_t* scratch_gu_f16() const noexcept { return reinterpret_cast<uint16_t*>(d_y_f32_); }
    uint16_t* scratch_z_f16() const noexcept { return d_zrot_f16_; }
    uint16_t* scratch_x_bf16() const noexcept { return d_x_f16_; }
    float*    scratch_res_pair_out_f32() const noexcept { return reinterpret_cast<float*>(d_w_f16_); }
    uint16_t* scratch_res_gu_f16()       const noexcept { return reinterpret_cast<uint16_t*>(d_y_f32_); }
    uint16_t* scratch_res_z_f16()        const noexcept { return d_x_f16_; }
    float*    scratch_res_zb_f32(int n_pairs, int n_inter) const noexcept {
        const size_t z_u16 = (size_t(n_pairs) * size_t(n_inter) + 31u) & ~size_t(31u);
        return reinterpret_cast<float*>(d_x_f16_ + z_u16);
    }
    uint8_t*  scratch_res_meta_dev()     const noexcept { return reinterpret_cast<uint8_t*>(d_zrot_f16_); }
    uint8_t*  next_res_meta_host_slot()        noexcept {
        return h_res_meta_ring_ + size_t((res_meta_slot_++) & (kResMetaSlots - 1u)) * kResMetaSlotBytes;
    }
    int scratch_res_max_pairs(int n_inter) const noexcept {
        if (!active_ || n_inter <= 0) return 0;
        const size_t p_out = (w_f16_elems_ * sizeof(uint16_t)) / (size_t(kHidden) * sizeof(float));
        const size_t p_gu  = (y_f32_elems_ * sizeof(float)) / (size_t(2 * n_inter) * sizeof(uint16_t));
        const size_t p_zzb = (x_f16_elems_ * sizeof(uint16_t) - 256u) / (size_t(n_inter) * sizeof(uint16_t) + 96u);
        return int(std::min<size_t>(p_out, std::min<size_t>(p_gu, p_zzb)));
    }
    int scratch_cold_max_step_m() const noexcept {
        if (!active_) return 0;
        const size_t m_gu = (y_f32_elems_ * 2u) / 4608u;
        const size_t m_z  = zrot_f16_elems_ / 2304u;
        const size_t m_x  = x_f16_elems_ / 5120u;
        return int(std::min<size_t>(2048u, std::min<size_t>(m_gu, std::min<size_t>(m_z, m_x))));
    }
    size_t total_allocated_bytes() const noexcept {
        return ws_bytes_ +
               (w_f16_elems_ + x_f16_elems_ + zrot_f16_elems_) * sizeof(uint16_t) +
               y_f32_elems_ * sizeof(float);
    }

    // Dense FP8 E4M3 + UE8M0_32 GEMM via Weight-Unpack-Once->FP16 + row-tiled rocblas_gemm_ex(FP16->FP32).
    // Caller must have hipSetDevice(dev_id_) active.
    bool run_fp8_gemm(
        const uint8_t* d_x_fp8, const uint8_t* d_x_scale,
        const uint8_t* d_w_fp8, const uint8_t* d_w_scale,
        uint16_t* d_out_bf16, float* d_out_f32,
        int M, int N, int K, bool write_f32, bool accumulate_f32, hipStream_t stream)
    {
        if (!active_ || M < kDefaultDenseThreshM || (K & 31) != 0) return false;
        if (size_t(N) * size_t(K) > w_f16_elems_) return false;

        const bool use_hhhs = (!write_f32) || (!accumulate_f32 && M >= 1024);
        int max_m = int(x_f16_elems_ / size_t(K));
        if (use_hhhs) {
            // HHHS writes FP16 into aliased d_y_f32_ (2x elements!) -> hits fast 20.5 TFLOPS Tensile assembly!
            max_m = std::min(max_m, int((y_f32_elems_ * 2u) / size_t(N)));
        }
        if (max_m <= 0) return false;

        // Unpack weight matrix ONCE regardless of M!
        launch_w93_unpack_fp8_to_f16(d_w_fp8, d_w_scale, d_w_f16_, N, K, false, stream);

        const float alpha = 1.0f;
        const float beta  = (write_f32 && accumulate_f32) ? 1.0f : 0.0f;
        const int k_blks  = K >> 5;
        uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");

        for (int m0 = 0; m0 < M; m0 += max_m) {
            const int cur_m = std::min(max_m, M - m0);
            launch_w93_unpack_fp8_to_f16(
                d_x_fp8 + size_t(m0) * size_t(K),
                d_x_scale + size_t(m0) * size_t(k_blks),
                d_x_f16_, cur_m, K, true, stream);
            if (!use_hhhs) {
                float* c_dst = d_out_f32 + size_t(m0) * size_t(N);
                check_rb(rocblas_gemm_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    N, cur_m, K, &alpha,
                    d_w_f16_, rocblas_datatype_f16_r, K,
                    d_x_f16_, rocblas_datatype_f16_r, K,
                    &beta,
                    c_dst, rocblas_datatype_f32_r, N,
                    c_dst, rocblas_datatype_f32_r, N,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                    "rocblas_gemm_ex(fp8_f32)");
            } else {
                check_rb(rocblas_gemm_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    N, cur_m, K, &alpha,
                    d_w_f16_, rocblas_datatype_f16_r, K,
                    d_x_f16_, rocblas_datatype_f16_r, K,
                    &beta,
                    d_y_f16, rocblas_datatype_f16_r, N,
                    d_y_f16, rocblas_datatype_f16_r, N,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                    "rocblas_gemm_ex(fp8_hhhs)");
                if (write_f32 && d_out_f32 != nullptr) {
                    launch_w10_f16_to_f32(d_y_f16, d_out_f32 + size_t(m0) * size_t(N),
                                          size_t(cur_m) * size_t(N), stream);
                } else if (d_out_bf16 != nullptr) {
                    launch_w94_f16_to_bf16_rne(d_y_f16, d_out_bf16 + size_t(m0) * size_t(N),
                                               size_t(cur_m) * size_t(N), stream);
                }
            }
        }
        return true;
    }

    // Grouped wo_a FP8 GEMM: g_cnt groups (each [M, 4096] * [1024, 4096]^T -> [M, 1024] interleaved into [M, g_cnt*1024])
    // Wave 10 Phase C.1: Upgraded to HHHS (FP16-out, FP32-compute -> 20.5 TFLOPS Tensile + 2x larger max_m!).
    bool run_fp8_grouped_wo_a(
        const uint8_t* d_o_fp8, const uint8_t* d_o_scale,
        const uint8_t* d_wo_a_fp8, const uint8_t* d_wo_a_scale,
        uint16_t* d_out_bf16, int M, int g_cnt, hipStream_t stream)
    {
        if (!active_ || M < kDefaultDenseThreshM || g_cnt <= 0 || g_cnt > 3) return false;
        const int K_tot = g_cnt * 4096;
        const int N_tot = g_cnt * 1024;
        if (size_t(N_tot) * 4096u > w_f16_elems_) return false;
        const int max_m = std::min(int(x_f16_elems_ / size_t(K_tot)),
                                   int((y_f32_elems_ * 2u) / size_t(N_tot)));
        if (max_m <= 0) return false;

        launch_w93_unpack_fp8_to_f16(d_wo_a_fp8, d_wo_a_scale, d_w_f16_, N_tot, 4096, false, stream);

        const float alpha = 1.0f, beta = 0.0f;
        const int k_blks = K_tot >> 5;
        uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");

        for (int m0 = 0; m0 < M; m0 += max_m) {
            const int cur_m = std::min(max_m, M - m0);
            launch_w93_unpack_fp8_to_f16(
                d_o_fp8 + size_t(m0) * size_t(K_tot),
                d_o_scale + size_t(m0) * size_t(k_blks),
                d_x_f16_, cur_m, K_tot, true, stream);
            check_rb(rocblas_gemm_strided_batched_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                1024, cur_m, 4096, &alpha,
                d_w_f16_, rocblas_datatype_f16_r, 4096, 1024LL * 4096LL,
                d_x_f16_, rocblas_datatype_f16_r, K_tot, 4096LL,
                &beta,
                d_y_f16, rocblas_datatype_f16_r, N_tot, 1024LL,
                d_y_f16, rocblas_datatype_f16_r, N_tot, 1024LL,
                g_cnt, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_strided_batched_ex(wo_a_hhhs)");
            launch_w94_f16_to_bf16_rne(d_y_f16, d_out_bf16 + size_t(m0) * size_t(N_tot),
                                       size_t(cur_m) * size_t(N_tot), stream);
        }
        return true;
    }

    // Dense BF16 GEMM via Weight-Unpack-Once BF16->FP16 + row-tiled rocblas_gemm_ex(FP16->FP32)
    bool run_bf16_gemm(
        const uint16_t* d_x_bf16, const uint16_t* d_w_bf16,
        uint16_t* d_out_bf16, float* d_out_f32,
        int M, int N, int K, bool write_f32, hipStream_t stream)
    {
        if (!active_ || M < kDefaultDenseThreshM || N < 64) return false;
        if (size_t(N) * size_t(K) > w_f16_elems_) return false;
        int max_m = int(x_f16_elems_ / size_t(K));
        if (!write_f32) {
            max_m = std::min(max_m, int(y_f32_elems_ / size_t(N)));
        }
        if (max_m <= 0) return false;

        launch_w93_bf16_to_f16(d_w_bf16, d_w_f16_, size_t(N) * size_t(K), stream);

        const float alpha = 1.0f, beta = 0.0f;
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");

        for (int m0 = 0; m0 < M; m0 += max_m) {
            const int cur_m = std::min(max_m, M - m0);
            launch_w93_bf16_to_f16(d_x_bf16 + size_t(m0) * size_t(K), d_x_f16_, size_t(cur_m) * size_t(K), stream);
            float* c_dst = write_f32 ? (d_out_f32 + size_t(m0) * size_t(N)) : d_y_f32_;
            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                N, cur_m, K, &alpha,
                d_w_f16_, rocblas_datatype_f16_r, K,
                d_x_f16_, rocblas_datatype_f16_r, K,
                &beta,
                c_dst, rocblas_datatype_f32_r, N,
                c_dst, rocblas_datatype_f32_r, N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(bf16)");
            if (!write_f32 && d_out_bf16 != nullptr) {
                launch_w93_f32_to_bf16_rne(d_y_f32_, d_out_bf16 + size_t(m0) * size_t(N),
                                           size_t(cur_m) * size_t(N), stream);
            }
        }
        return true;
    }

    // Routed WHT128-HLUT4 Expert Bucket (TP3 N_inter=768 & dev3/dev4 unsharded N_inter=2304) via HHHS
    void run_hlut4_expert_bucket(
        const uint16_t* d_x_rot_f16,
        const Mi50RoutedPair* d_sorted_pairs,
        int expert_id, int p_start, int m_e, int N_inter,
        const Hlut4Tile32x32* d_gate_tiles,
        const Hlut4Tile32x32* d_up_tiles,
        const Hlut4Tile32x32* d_down_tiles,
        const float* d_levels8,
        const uint64_t* d_signs_i,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (!active_ || m_e <= 0) return;
        const float alpha = 1.0f, beta = 0.0f;
        uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");

        launch_hlut4_unpack_gateup_f16(
            d_gate_tiles, d_up_tiles, d_levels8, expert_id, N_inter, kHidden, d_w_f16_, stream);

        const int step_m = std::max(16, std::min(max_bucket_m_, int(zrot_f16_elems_ / size_t(N_inter))));
        for (int off = 0; off < m_e; off += step_m) {
            const int cur_m = std::min(step_m, m_e - off);
            const int m_pad = (cur_m <= 16) ? 16 : std::min(step_m, (cur_m + 31) & ~31);
            launch_w93_gather_rows_f16(d_x_rot_f16, d_sorted_pairs, p_start + off, cur_m, d_x_f16_, stream, m_pad);
            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                2 * N_inter, m_pad, kHidden, &alpha,
                d_w_f16_, rocblas_datatype_f16_r, kHidden,
                d_x_f16_, rocblas_datatype_f16_r, kHidden,
                &beta,
                d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(hlut4_gu_hhhs)");
            launch_w94_swiglu10_wht128_f16_to_f16(d_y_f16, d_signs_i, d_zrot_f16_, m_pad, N_inter, stream);
            launch_hlut4_unpack_expert_f16(d_down_tiles, d_levels8, expert_id, kHidden, N_inter, d_w_f16_, stream);
            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                kHidden, m_pad, N_inter, &alpha,
                d_w_f16_,    rocblas_datatype_f16_r, N_inter,
                d_zrot_f16_, rocblas_datatype_f16_r, N_inter,
                &beta,
                d_y_f16, rocblas_datatype_f16_r, kHidden,
                d_y_f16, rocblas_datatype_f16_r, kHidden,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(hlut4_down_hhhs)");
            launch_w94_scatter_add_weighted_f16(d_y_f16, d_sorted_pairs, p_start + off, cur_m, d_out_accum_f32, stream);
            if (off + cur_m < m_e) {
                launch_hlut4_unpack_gateup_f16(
                    d_gate_tiles, d_up_tiles, d_levels8, expert_id, N_inter, kHidden, d_w_f16_, stream);
            }
        }
    }

    int max_hlut4_batch(int N_inter) const {
        const size_t gu_stride = size_t(2 * N_inter) * size_t(kHidden);
        return is_dev3_
            ? std::min(offload_max_b_, int(w_f16_elems_ / gu_stride))
            : std::min(8, int(w_f16_elems_ / gu_stride));
    }

    int max_hlut4_tot_rows(int N_inter) const {
        return int(std::min<size_t>(
            std::min<size_t>(x_f16_elems_ / size_t(kHidden),
                             (y_f32_elems_ * 2u) / size_t(kHidden)),
            zrot_f16_elems_ / size_t(N_inter)));
    }

    int32_t* prepare_hlut4_batch_meta(const ExpertBucketDesc* buckets, int n_buckets, hipStream_t stream) {
        const int cap_n = std::min(n_buckets, 256);
        const size_t slot_off = size_t((batch_meta_slot_++) & 15u) * 768u;
        int32_t* h_base    = h_batch_eids_ + slot_off;
        int32_t* h_eids    = h_base;
        int32_t* h_pstarts = h_base + 256;
        int32_t* h_mes     = h_base + 512;
        for (int i = 0; i < cap_n; ++i) {
            h_eids[i]    = buckets[i].eid;
            h_pstarts[i] = buckets[i].p_start;
            h_mes[i]     = buckets[i].m_e;
        }
        int32_t* d_base = d_batch_eids_ + slot_off;
        check_hip(hipMemcpyAsync(d_base, h_base, 768u * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream), "cp d_batch_meta(hlut4)");
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");
        return d_base;
    }

    void run_hlut4_batch_group(
        const uint16_t* d_x_rot_f16,
        const Mi50RoutedPair* d_sorted_pairs,
        const ExpertBucketDesc* buckets,
        int32_t* d_meta_base,
        int i, int b_cur, int m_pad, int N_inter,
        const Hlut4Tile32x32* d_gate_tiles,
        const Hlut4Tile32x32* d_up_tiles,
        const Hlut4Tile32x32* d_down_tiles,
        const float* d_levels8,
        const uint64_t* d_signs_i,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (b_cur == 1 || d_meta_base == nullptr) {
            run_hlut4_expert_bucket(
                d_x_rot_f16, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                d_gate_tiles, d_up_tiles, d_down_tiles, d_levels8, d_signs_i, d_out_accum_f32, stream);
            return;
        }
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream(hlut4_batch)");
        const size_t gu_stride = size_t(2 * N_inter) * size_t(kHidden);
        const size_t dn_stride = size_t(kHidden) * size_t(N_inter);
        int32_t* d_eids    = d_meta_base;
        int32_t* d_pstarts = d_meta_base + 256;
        int32_t* d_mes     = d_meta_base + 512;
        uint16_t* d_y_f16  = reinterpret_cast<uint16_t*>(d_y_f32_);
        const float alpha = 1.0f, beta = 0.0f;

        launch_hlut4_unpack_gateup_batch_f16(
            d_gate_tiles, d_up_tiles, d_levels8,
            d_eids + i, b_cur, N_inter, kHidden, d_w_f16_, stream);
        launch_w94_gather_padded_batch_f16(
            d_x_rot_f16, d_sorted_pairs, d_pstarts + i, d_mes + i, b_cur, m_pad, d_x_f16_, stream);
        check_rb(rocblas_gemm_strided_batched_ex(
            handle_, rocblas_operation_transpose, rocblas_operation_none,
            2 * N_inter, m_pad, kHidden, &alpha,
            d_w_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(gu_stride),
            d_x_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            &beta,
            d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
            d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
            b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
            "rocblas_gemm_strided_batched_ex(hlut4_gu_hhhs)");
        launch_w94_swiglu10_wht128_f16_to_f16(d_y_f16, d_signs_i, d_zrot_f16_, b_cur * m_pad, N_inter, stream);
        launch_hlut4_unpack_expert_batch_f16(
            d_down_tiles, d_levels8,
            d_eids + i, b_cur, kHidden, N_inter, d_w_f16_, stream);
        check_rb(rocblas_gemm_strided_batched_ex(
            handle_, rocblas_operation_transpose, rocblas_operation_none,
            kHidden, m_pad, N_inter, &alpha,
            d_w_f16_,    rocblas_datatype_f16_r, N_inter, rocblas_stride(dn_stride),
            d_zrot_f16_, rocblas_datatype_f16_r, N_inter, rocblas_stride(m_pad) * N_inter,
            &beta,
            d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
            "rocblas_gemm_strided_batched_ex(hlut4_dn_hhhs)");
        for (int bi = 0; bi < b_cur; ++bi) {
            launch_w94_scatter_add_weighted_f16(
                d_y_f16 + size_t(bi) * size_t(m_pad) * size_t(kHidden),
                d_sorted_pairs, buckets[i + bi].p_start, buckets[i + bi].m_e, d_out_accum_f32, stream);
        }
    }

    // Wave 12 Stage H2: Weight-Unpack-Once Native Zero-HLUT4 E8-RANS4 Expert Bucket & Strided-Batched HHHS Prefill
    // Reuses pre-allocated d_w_f16_ / d_x_f16_ / d_y_f32_ / d_zrot_f16_ (0 B extra HBM2, 0 WHT128, >30x less rANS decode!).
    void run_e8_rans4_expert_bucket(
        const uint16_t* d_x_f16_full,
        const Mi50RoutedPair* d_sorted_pairs,
        int expert_id, int p_start, int m_e, int N_inter,
        const E8Rans4LayerGpu& layer,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (!active_ || m_e <= 0 || !layer.active) return;
        const float alpha = 1.0f, beta = 0.0f;
        uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream");

        launch_e8_rans4_unpack_proj_f16(layer.w1, true, expert_id, d_w_f16_, stream);
        launch_e8_rans4_unpack_proj_f16(layer.w3, true, expert_id, d_w_f16_ + size_t(N_inter) * size_t(kHidden), stream);

        const int step_m = std::max(16, std::min(max_bucket_m_, int(zrot_f16_elems_ / size_t(N_inter))));
        for (int off = 0; off < m_e; off += step_m) {
            const int cur_m = std::min(step_m, m_e - off);
            const int m_pad = (cur_m <= 16) ? 16 : std::min(step_m, (cur_m + 31) & ~31);
            launch_w93_gather_rows_f16(d_x_f16_full, d_sorted_pairs, p_start + off, cur_m, d_x_f16_, stream, m_pad);
            launch_e8_rans4_precompute_x_alpha_gu_f16(
                d_x_f16_, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16,
                layer.d_xa_scratch, layer.d_zb_scratch, m_pad, stream);
            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                2 * N_inter, m_pad, kHidden, &alpha,
                d_w_f16_, rocblas_datatype_f16_r, kHidden,
                d_x_f16_, rocblas_datatype_f16_r, kHidden,
                &beta,
                d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(e8_gu_hhhs)");
            launch_e8_rans4_swiglu10_with_lowrank_f16(
                d_y_f16, layer.d_xa_scratch, layer.d_zb_scratch,
                layer.w1.d_c_coeff_bf16, layer.w3.d_c_coeff_bf16,
                nullptr, expert_id, 1, m_pad, N_inter, d_zrot_f16_, stream);
            launch_e8_rans4_precompute_z_beta_batch_f16(
                d_zrot_f16_, layer.w2.d_c_coeff_bf16, nullptr, expert_id, 1, m_pad, N_inter,
                layer.d_zb_scratch, stream);
            launch_e8_rans4_unpack_proj_f16(layer.w2, false, expert_id, d_w_f16_, stream);
            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                kHidden, m_pad, N_inter, &alpha,
                d_w_f16_,    rocblas_datatype_f16_r, N_inter,
                d_zrot_f16_, rocblas_datatype_f16_r, N_inter,
                &beta,
                d_y_f16, rocblas_datatype_f16_r, kHidden,
                d_y_f16, rocblas_datatype_f16_r, kHidden,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(e8_down_hhhs)");
            launch_e8_rans4_scatter_add_with_lowrank_f16(
                d_y_f16, layer.d_zb_scratch, layer.w2.d_u_layer_bf16,
                d_sorted_pairs, p_start + off, cur_m, d_out_accum_f32, stream);
            if (off + cur_m < m_e) {
                launch_e8_rans4_unpack_proj_f16(layer.w1, true, expert_id, d_w_f16_, stream);
                launch_e8_rans4_unpack_proj_f16(layer.w3, true, expert_id, d_w_f16_ + size_t(N_inter) * size_t(kHidden), stream);
            }
        }
    }

    struct E8BatchXray {
        static constexpr int kMaxG = 32;
        static constexpr int kMarks = 9; // 0..8 -> 8 segments: unp_gu gath xa rb_gu swiglu zb unp_dn rb_dn_scat
        bool initialized = false;
        bool active = false;
        int  n_groups = 0;
        int  sum_b_cur = 0;
        int  sum_padded_rows = 0;
        hipEvent_t ev[kMaxG][kMarks]{};

        void ensure_init(int dev_id) {
            if (initialized) return;
            check_hip(hipSetDevice(dev_id), "E8BatchXray hipSetDevice");
            for (int g = 0; g < kMaxG; ++g) {
                for (int k = 0; k < kMarks; ++k) {
                    check_hip(hipEventCreateWithFlags(&ev[g][k], hipEventDefault), "E8BatchXray hipEventCreate");
                }
            }
            initialized = true;
        }
        void destroy(int dev_id) {
            if (!initialized) return;
            (void)hipSetDevice(dev_id);
            for (int g = 0; g < kMaxG; ++g) {
                for (int k = 0; k < kMarks; ++k) {
                    if (ev[g][k] != nullptr) { (void)hipEventDestroy(ev[g][k]); ev[g][k] = nullptr; }
                }
            }
            initialized = false;
        }
        void begin_layer(int dev_id) {
            ensure_init(dev_id);
            active = true;
            n_groups = 0;
            sum_b_cur = 0;
            sum_padded_rows = 0;
        }
        void finish_and_print(int layer_id) {
            if (!active) return;
            active = false;
            double s[8]{0, 0, 0, 0, 0, 0, 0, 0};
            for (int g = 0; g < n_groups; ++g) {
                for (int k = 0; k < 8; ++k) {
                    float dt = 0.0f;
                    if (hipEventElapsedTime(&dt, ev[g][k], ev[g][k + 1]) == hipSuccess && dt > 0.0f) {
                        s[k] += double(dt);
                    }
                }
            }
            const double tot = s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]+s[7];
            std::printf(
                "[PREFILL-XRAY] RB_SUB L=%d groups=%d exps=%d pad_rows=%d tot=%.2f ms | unp_gu=%.2f gath_xa=%.2f rb_gu=%.2f swiglu=%.2f zb=%.2f unp_dn=%.2f rb_dn=%.2f scat=%.2f\n",
                layer_id, n_groups, sum_b_cur, sum_padded_rows, tot,
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
            std::fflush(stdout);
        }
    };

    void run_e8_rans4_batch_group(
        const uint16_t* d_x_f16_full,
        const Mi50RoutedPair* d_sorted_pairs,
        const ExpertBucketDesc* buckets,
        int32_t* d_meta_base,
        int i, int b_cur, int m_pad, int N_inter,
        const E8Rans4LayerGpu& layer,
        float* d_out_accum_f32,
        hipStream_t stream,
        E8BatchXray* xray = nullptr)
    {
        if (b_cur == 1 || d_meta_base == nullptr) {
            run_e8_rans4_expert_bucket(
                d_x_f16_full, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                layer, d_out_accum_f32, stream);
            return;
        }
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream(e8_batch)");
        const int xg = (xray != nullptr && xray->active && xray->n_groups < E8BatchXray::kMaxG)
            ? (xray->n_groups++) : -1;
        if (xg >= 0) {
            xray->sum_b_cur += b_cur;
            xray->sum_padded_rows += b_cur * m_pad;
        }
        auto xmark = [&](int k) {
            if (xg >= 0) (void)hipEventRecord(xray->ev[xg][k], stream);
        };
        const size_t gu_stride = size_t(2 * N_inter) * size_t(kHidden);
        const size_t dn_stride = size_t(kHidden) * size_t(N_inter);
        int32_t* d_eids    = d_meta_base;
        int32_t* d_pstarts = d_meta_base + 256;
        int32_t* d_mes     = d_meta_base + 512;
        uint16_t* d_y_f16  = reinterpret_cast<uint16_t*>(d_y_f32_);
        const float alpha = 1.0f, beta = 0.0f;

        xmark(0);
        launch_e8_rans4_unpack_gateup_batch_f16(layer.w1, layer.w3, d_eids + i, b_cur, d_w_f16_, stream);
        xmark(1);
        launch_w94_gather_padded_batch_f16(
            d_x_f16_full, d_sorted_pairs, d_pstarts + i, d_mes + i, b_cur, m_pad, d_x_f16_, stream);
        launch_e8_rans4_precompute_x_alpha_gu_f16(
            d_x_f16_, layer.w1.d_u_layer_bf16, layer.w3.d_u_layer_bf16,
            layer.d_xa_scratch, layer.d_zb_scratch, b_cur * m_pad, stream);
        xmark(2);
        check_rb(rocblas_gemm_strided_batched_ex(
            handle_, rocblas_operation_transpose, rocblas_operation_none,
            2 * N_inter, m_pad, kHidden, &alpha,
            d_w_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(gu_stride),
            d_x_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            &beta,
            d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
            d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
            b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
            "rocblas_gemm_strided_batched_ex(e8_gu_hhhs)");
        xmark(3);
        launch_e8_rans4_swiglu10_with_lowrank_f16(
            d_y_f16, layer.d_xa_scratch, layer.d_zb_scratch,
            layer.w1.d_c_coeff_bf16, layer.w3.d_c_coeff_bf16,
            d_eids + i, 0, b_cur, m_pad, N_inter, d_zrot_f16_, stream);
        xmark(4);
        launch_e8_rans4_precompute_z_beta_batch_f16(
            d_zrot_f16_, layer.w2.d_c_coeff_bf16, d_eids + i, 0, b_cur, m_pad, N_inter,
            layer.d_zb_scratch, stream);
        xmark(5);
        launch_e8_rans4_unpack_down_batch_f16(layer.w2, d_eids + i, b_cur, d_w_f16_, stream);
        xmark(6);
        check_rb(rocblas_gemm_strided_batched_ex(
            handle_, rocblas_operation_transpose, rocblas_operation_none,
            kHidden, m_pad, N_inter, &alpha,
            d_w_f16_,    rocblas_datatype_f16_r, N_inter, rocblas_stride(dn_stride),
            d_zrot_f16_, rocblas_datatype_f16_r, N_inter, rocblas_stride(m_pad) * N_inter,
            &beta,
            d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
            b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
            "rocblas_gemm_strided_batched_ex(e8_dn_hhhs)");
        xmark(7);
        launch_e8_rans4_scatter_add_with_lowrank_batch_f16(
            d_y_f16, layer.d_zb_scratch, layer.w2.d_u_layer_bf16,
            d_sorted_pairs, d_pstarts + i, d_mes + i, b_cur, m_pad, d_out_accum_f32, stream);
        xmark(8);
    }

    // Wave 12 Stage H2: Strided-Batched HHHS Native Zero-HLUT4 E8-RANS4 Expert Dispatch (dev3/dev4 & TP3)
    void run_e8_rans4_expert_buckets_batched(
        const uint16_t* d_x_f16_full,
        const Mi50RoutedPair* d_sorted_pairs,
        const ExpertBucketDesc* buckets,
        int n_buckets,
        int N_inter,
        const E8Rans4LayerGpu& layer,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (!active_ || n_buckets <= 0 || !layer.active) return;
        const int max_b = max_hlut4_batch(N_inter);
        if (max_b < 2) {
            for (int i = 0; i < n_buckets; ++i) {
                run_e8_rans4_expert_bucket(
                    d_x_f16_full, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                    layer, d_out_accum_f32, stream);
            }
            return;
        }

        const int cap_n = std::min(n_buckets, 256);
        int32_t* d_base = prepare_hlut4_batch_meta(buckets, n_buckets, stream);
        const int max_tot_rows = max_hlut4_tot_rows(N_inter);

        int i = 0;
        while (i < n_buckets) {
            if (i >= cap_n) {
                run_e8_rans4_expert_bucket(
                    d_x_f16_full, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                    layer, d_out_accum_f32, stream);
                ++i;
                continue;
            }
            int m_pad = (buckets[i].m_e <= 16) ? 16 : ((buckets[i].m_e + 15) & ~15);
            int b_cur = 1;
            while (b_cur < max_b && i + b_cur < cap_n) {
                const int bm = buckets[i + b_cur].m_e;
                const int bpad = (bm <= 16) ? 16 : ((bm + 15) & ~15);
                if (m_pad >= 128 && bpad * 2 < m_pad) break;
                const int cand_pad = std::max(m_pad, bpad);
                if ((b_cur + 1) * cand_pad > max_tot_rows) break;
                m_pad = cand_pad;
                ++b_cur;
            }
            run_e8_rans4_batch_group(
                d_x_f16_full, d_sorted_pairs, buckets, d_base, i, b_cur, m_pad, N_inter,
                layer, d_out_accum_f32, stream);
            i += b_cur;
        }
    }

    // Milestone 2: Gen4 x16 SDMA Cold-Expert Native E8-RANS4 Batched HHHS Prefill
    // Unpacks fixed-stride nib4+coset+outliers (<0.12 ms/expert) and reuses resident layer-global
    // d_u_layer_bf16 + d_xa_scratch/d_zb_scratch with streamed per-slot c_coeff_bf16!
    void run_e8_cold_sdma_buckets_batched(
        const uint16_t* d_x_f16_full,
        const Mi50RoutedPair* d_sorted_pairs,
        const ExpertBucketDesc* buckets,
        int n_buckets,
        int N_inter,
        const E8ColdSdmaProjDevice* w1_projs,
        const E8ColdSdmaProjDevice* w3_projs,
        const E8ColdSdmaProjDevice* w2_projs,
        const uint16_t* d_c1_bf16,
        const uint16_t* d_c3_bf16,
        const uint16_t* d_c2_bf16,
        const E8Rans4LayerGpu& layer_shared,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (!active_ || n_buckets <= 0 || !layer_shared.active) return;
        const int max_b = max_hlut4_batch(N_inter);
        const int max_tot_rows = max_hlut4_tot_rows(N_inter);
        const size_t gu_stride = size_t(2 * N_inter) * size_t(kHidden);
        const size_t dn_stride = size_t(kHidden) * size_t(N_inter);
        uint16_t* d_y_f16 = reinterpret_cast<uint16_t*>(d_y_f32_);
        const float alpha = 1.0f, beta = 0.0f;

        int32_t* d_base = (max_b >= 2) ? prepare_hlut4_batch_meta(buckets, n_buckets, stream) : nullptr;
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream(e8_cold)");

        int i = 0;
        while (i < n_buckets) {
            int m_pad = (buckets[i].m_e <= 16) ? 16 : ((buckets[i].m_e + 15) & ~15);
            int b_cur = 1;
            if (max_b >= 2 && d_base != nullptr) {
                while (b_cur < max_b && i + b_cur < n_buckets) {
                    const int bm = buckets[i + b_cur].m_e;
                    const int bpad = (bm <= 16) ? 16 : ((bm + 15) & ~15);
                    if (m_pad >= 128 && bpad * 2 < m_pad) break;
                    const int cand_pad = std::max(m_pad, bpad);
                    if ((b_cur + 1) * cand_pad > max_tot_rows) break;
                    m_pad = cand_pad;
                    ++b_cur;
                }
            }
            if (b_cur == 1) {
                const int eid = buckets[i].eid;
                const int p_start = buckets[i].p_start;
                const int m_e = buckets[i].m_e;
                launch_e8_unpacked_nib4_to_f16(w1_projs[eid], d_w_f16_, stream);
                launch_e8_unpacked_nib4_to_f16(w3_projs[eid], d_w_f16_ + size_t(N_inter) * size_t(kHidden), stream);
                const int step_m = std::max(16, std::min(max_bucket_m_, int(zrot_f16_elems_ / size_t(N_inter))));
                for (int off = 0; off < m_e; off += step_m) {
                    const int cur_m = std::min(step_m, m_e - off);
                    const int cur_pad = (cur_m <= 16) ? 16 : std::min(step_m, (cur_m + 31) & ~31);
                    launch_w93_gather_rows_f16(d_x_f16_full, d_sorted_pairs, p_start + off, cur_m, d_x_f16_, stream, cur_pad);
                    launch_e8_rans4_precompute_x_alpha_gu_f16(
                        d_x_f16_, layer_shared.w1.d_u_layer_bf16, layer_shared.w3.d_u_layer_bf16,
                        layer_shared.d_xa_scratch, layer_shared.d_zb_scratch, cur_pad, stream);
                    check_rb(rocblas_gemm_ex(
                        handle_, rocblas_operation_transpose, rocblas_operation_none,
                        2 * N_inter, cur_pad, kHidden, &alpha,
                        d_w_f16_, rocblas_datatype_f16_r, kHidden,
                        d_x_f16_, rocblas_datatype_f16_r, kHidden,
                        &beta,
                        d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                        d_y_f16, rocblas_datatype_f16_r, 2 * N_inter,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                        "rocblas_gemm_ex(e8_cold_gu)");
                    launch_e8_rans4_swiglu10_with_lowrank_f16(
                        d_y_f16, layer_shared.d_xa_scratch, layer_shared.d_zb_scratch,
                        d_c1_bf16, d_c3_bf16, nullptr, eid, 1, cur_pad, N_inter, d_zrot_f16_, stream);
                    launch_e8_rans4_precompute_z_beta_batch_f16(
                        d_zrot_f16_, d_c2_bf16, nullptr, eid, 1, cur_pad, N_inter,
                        layer_shared.d_zb_scratch, stream);
                    launch_e8_unpacked_nib4_to_f16(w2_projs[eid], d_w_f16_, stream);
                    check_rb(rocblas_gemm_ex(
                        handle_, rocblas_operation_transpose, rocblas_operation_none,
                        kHidden, cur_pad, N_inter, &alpha,
                        d_w_f16_,    rocblas_datatype_f16_r, N_inter,
                        d_zrot_f16_, rocblas_datatype_f16_r, N_inter,
                        &beta,
                        d_y_f16, rocblas_datatype_f16_r, kHidden,
                        d_y_f16, rocblas_datatype_f16_r, kHidden,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                        "rocblas_gemm_ex(e8_cold_dn)");
                    launch_e8_rans4_scatter_add_with_lowrank_f16(
                        d_y_f16, layer_shared.d_zb_scratch, layer_shared.w2.d_u_layer_bf16,
                        d_sorted_pairs, p_start + off, cur_m, d_out_accum_f32, stream);
                    if (off + cur_m < m_e) {
                        launch_e8_unpacked_nib4_to_f16(w1_projs[eid], d_w_f16_, stream);
                        launch_e8_unpacked_nib4_to_f16(w3_projs[eid], d_w_f16_ + size_t(N_inter) * size_t(kHidden), stream);
                    }
                }
            } else {
                int32_t* d_eids    = d_base;
                int32_t* d_pstarts = d_base + 256;
                int32_t* d_mes     = d_base + 512;
                for (int bi = 0; bi < b_cur; ++bi) {
                    uint16_t* w_dst = d_w_f16_ + size_t(bi) * gu_stride;
                    const int eid = buckets[i + bi].eid;
                    launch_e8_unpacked_nib4_to_f16(w1_projs[eid], w_dst, stream);
                    launch_e8_unpacked_nib4_to_f16(w3_projs[eid], w_dst + size_t(N_inter) * size_t(kHidden), stream);
                }
                launch_w94_gather_padded_batch_f16(
                    d_x_f16_full, d_sorted_pairs, d_pstarts + i, d_mes + i, b_cur, m_pad, d_x_f16_, stream);
                launch_e8_rans4_precompute_x_alpha_gu_f16(
                    d_x_f16_, layer_shared.w1.d_u_layer_bf16, layer_shared.w3.d_u_layer_bf16,
                    layer_shared.d_xa_scratch, layer_shared.d_zb_scratch, b_cur * m_pad, stream);
                check_rb(rocblas_gemm_strided_batched_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    2 * N_inter, m_pad, kHidden, &alpha,
                    d_w_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(gu_stride),
                    d_x_f16_, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
                    &beta,
                    d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
                    d_y_f16, rocblas_datatype_f16_r, 2 * N_inter, rocblas_stride(m_pad) * (2 * N_inter),
                    b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                    "rocblas_gemm_strided_batched_ex(e8_cold_gu)");
                launch_e8_rans4_swiglu10_with_lowrank_f16(
                    d_y_f16, layer_shared.d_xa_scratch, layer_shared.d_zb_scratch,
                    d_c1_bf16, d_c3_bf16, d_eids + i, 0, b_cur, m_pad, N_inter, d_zrot_f16_, stream);
                launch_e8_rans4_precompute_z_beta_batch_f16(
                    d_zrot_f16_, d_c2_bf16, d_eids + i, 0, b_cur, m_pad, N_inter,
                    layer_shared.d_zb_scratch, stream);
                for (int bi = 0; bi < b_cur; ++bi) {
                    uint16_t* w_dst = d_w_f16_ + size_t(bi) * dn_stride;
                    launch_e8_unpacked_nib4_to_f16(w2_projs[buckets[i + bi].eid], w_dst, stream);
                }
                check_rb(rocblas_gemm_strided_batched_ex(
                    handle_, rocblas_operation_transpose, rocblas_operation_none,
                    kHidden, m_pad, N_inter, &alpha,
                    d_w_f16_,    rocblas_datatype_f16_r, N_inter, rocblas_stride(dn_stride),
                    d_zrot_f16_, rocblas_datatype_f16_r, N_inter, rocblas_stride(m_pad) * N_inter,
                    &beta,
                    d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
                    d_y_f16, rocblas_datatype_f16_r, kHidden, rocblas_stride(m_pad) * kHidden,
                    b_cur, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                    "rocblas_gemm_strided_batched_ex(e8_cold_dn)");
                for (int bi = 0; bi < b_cur; ++bi) {
                    launch_e8_rans4_scatter_add_with_lowrank_f16(
                        d_y_f16 + size_t(bi) * size_t(m_pad) * size_t(kHidden),
                        layer_shared.d_zb_scratch + size_t(bi) * size_t(m_pad) * 24ULL,
                        layer_shared.w2.d_u_layer_bf16,
                        d_sorted_pairs, buckets[i + bi].p_start, buckets[i + bi].m_e, d_out_accum_f32, stream);
                }
            }
            i += b_cur;
        }
    }

    // Wave 11: B=8 Strided-Batched HHHS WHT128-HLUT4 Expert Dispatch (TP3 Ni=768, single-pass HHHS on dev3/dev4)
    void run_hlut4_expert_buckets_batched(
        const uint16_t* d_x_rot_f16,
        const Mi50RoutedPair* d_sorted_pairs,
        const ExpertBucketDesc* buckets,
        int n_buckets,
        int N_inter,
        const Hlut4Tile32x32* d_gate_tiles,
        const Hlut4Tile32x32* d_up_tiles,
        const Hlut4Tile32x32* d_down_tiles,
        const float* d_levels8,
        const uint64_t* d_signs_i,
        float* d_out_accum_f32,
        hipStream_t stream)
    {
        if (!active_ || n_buckets <= 0) return;
        const int max_b = max_hlut4_batch(N_inter);
        if (max_b < 2) {
            for (int i = 0; i < n_buckets; ++i) {
                run_hlut4_expert_bucket(
                    d_x_rot_f16, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                    d_gate_tiles, d_up_tiles, d_down_tiles, d_levels8, d_signs_i, d_out_accum_f32, stream);
            }
            return;
        }

        const int cap_n = std::min(n_buckets, 256);
        int32_t* d_base = prepare_hlut4_batch_meta(buckets, n_buckets, stream);
        const int max_tot_rows = max_hlut4_tot_rows(N_inter);

        int i = 0;
        while (i < n_buckets) {
            if (i >= cap_n) {
                run_hlut4_expert_bucket(
                    d_x_rot_f16, d_sorted_pairs, buckets[i].eid, buckets[i].p_start, buckets[i].m_e, N_inter,
                    d_gate_tiles, d_up_tiles, d_down_tiles, d_levels8, d_signs_i, d_out_accum_f32, stream);
                ++i;
                continue;
            }
            int m_pad = (buckets[i].m_e <= 16) ? 16 : ((buckets[i].m_e + 15) & ~15);
            int b_cur = 1;
            while (b_cur < max_b && i + b_cur < cap_n) {
                const int bm = buckets[i + b_cur].m_e;
                const int bpad = (bm <= 16) ? 16 : ((bm + 15) & ~15);
                if (m_pad >= 128 && bpad * 2 < m_pad) break;
                const int cand_pad = std::max(m_pad, bpad);
                if ((b_cur + 1) * cand_pad > max_tot_rows) break;
                m_pad = cand_pad;
                ++b_cur;
            }
            run_hlut4_batch_group(
                d_x_rot_f16, d_sorted_pairs, buckets, d_base, i, b_cur, m_pad, N_inter,
                d_gate_tiles, d_up_tiles, d_down_tiles, d_levels8, d_signs_i, d_out_accum_f32, stream);
            i += b_cur;
        }
    }

    // Wave 11 Stage C: Exact Causal SWA + Optional Top-K CSA2 Prefill via rocBLAS FP16/FP32 Tensor/fdot2 Path
    // Zero extra VRAM (strictly inside pre-allocated d_w_f16_ / d_y_f32_ / d_zrot_f16_), 100% deterministic.
    bool run_sparse_attn_prefill_hhhs(
        const uint16_t* d_q_bf16,
        const float* d_attn_sink,
        const uint16_t* d_win_kv_ring,
        const uint16_t* d_cur_kv_bf16,
        int start_pos,
        int swa_floor,
        const uint8_t* d_comp_fp4,
        const uint8_t* d_comp_e4m3,
        const int32_t* d_comp_idxs,
        int n_comp,
        int T_comp,
        const uint8_t* d_ext_comp_fp4,
        const uint8_t* d_ext_comp_e4m3,
        int hot_comp_cap,
        uint16_t* d_out_o_bf16,
        int M,
        int h_cnt,
        hipStream_t stream)
    {
        if (!active_ || is_dev3_ || M <= 0 || (M & 127) != 0 || M > 2048 || h_cnt <= 0 || h_cnt > 24) {
            return false;
        }
        const bool has_comp = (n_comp > 0 && d_comp_fp4 != nullptr && d_comp_e4m3 != nullptr && d_comp_idxs != nullptr);
        if (has_comp && (T_comp <= 0 || T_comp > 1024)) {
            return false;
        }
        const int nb = M >> 7;
        const int tile_rows = 128 * h_cnt;
        constexpr float kScale = 0.04419417382415922f;
        const float alpha_one = 1.0f;
        const float beta_zero = 0.0f;

        uint16_t* d_q_f16   = d_w_f16_;                         // [0 .. 48 MiB)
        uint16_t* d_k_swa   = d_w_f16_ + 25165824u;             // [48 .. 52 MiB)
        uint16_t* d_k_swa_T = d_w_f16_ + 52428800u;             // [100 .. 104 MiB) (zero overlap with [52..100 MiB)!)
        launch_w93_bf16_to_f16(d_q_bf16, d_q_f16, size_t(M) * size_t(h_cnt) * 512u, stream);
        launch_w11_gather_swa_kv_tiles_f16(d_win_kv_ring, d_cur_kv_bf16, d_k_swa, d_k_swa_T, start_pos, swa_floor, M, stream);
        check_rb(rocblas_set_stream(handle_, stream), "rocblas_set_stream(swa_attn)");

        if (!has_comp) {
            float* d_s_swa_f32 = reinterpret_cast<float*>(d_w_f16_ + 27262976u); // [52 .. 100 MiB)
            uint16_t* d_p_swa  = reinterpret_cast<uint16_t*>(d_y_f32_);          // [0 .. 24 MiB)
            uint16_t* d_o_f16  = d_w_f16_ + 27262976u;                           // [52 .. 100 MiB)

            check_rb(rocblas_gemm_strided_batched_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                256, tile_rows, 512, &kScale,
                d_k_swa, rocblas_datatype_f16_r, 512, rocblas_stride(256) * 512,
                d_q_f16, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                &beta_zero,
                d_s_swa_f32, rocblas_datatype_f32_r, 256, rocblas_stride(tile_rows) * 256,
                d_s_swa_f32, rocblas_datatype_f32_r, 256, rocblas_stride(tile_rows) * 256,
                nb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_strided_batched_ex(swa_qk)");

            launch_w11_swa_softmax_f32_to_f16(d_s_swa_f32, d_attn_sink, d_p_swa, start_pos, swa_floor, M, h_cnt, stream);

            check_rb(rocblas_gemm_strided_batched_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                512, tile_rows, 256, &alpha_one,
                d_k_swa_T, rocblas_datatype_f16_r, 256, rocblas_stride(512) * 256,
                d_p_swa,   rocblas_datatype_f16_r, 256, rocblas_stride(tile_rows) * 256,
                &beta_zero,
                d_o_f16, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                d_o_f16, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                nb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_strided_batched_ex(swa_pv)");

            launch_w94_f16_to_bf16_rne(d_o_f16, d_out_o_bf16, size_t(M) * size_t(h_cnt) * 512u, stream);
            return true;
        }

        // Exact SWA + Top-K Sparse CSA2 (T_comp <= 1024): dequant K_comp + K_comp_T into d_zrot_f16_ (<= 2.0 MiB of 3.0 MiB)
        uint16_t* d_k_comp   = d_zrot_f16_;
        uint16_t* d_k_comp_T = d_zrot_f16_ + 524288u;
        launch_w11_dequant_comp_kv_f16(
            d_comp_fp4, d_comp_e4m3, d_ext_comp_fp4, d_ext_comp_e4m3, hot_comp_cap, T_comp, d_k_comp, d_k_comp_T, stream);

        float* d_s_swa_f32  = reinterpret_cast<float*>(d_w_f16_ + 27262976u);    // [52 .. 58 MiB)
        float* d_s_comp_f32 = reinterpret_cast<float*>(d_w_f16_ + 30408704u);    // [58 .. 82 MiB)
        uint16_t* d_p_swa   = reinterpret_cast<uint16_t*>(d_y_f32_);             // [0 .. 3 MiB)
        uint16_t* d_p_comp  = reinterpret_cast<uint16_t*>(d_y_f32_) + 1572864u;  // [3 .. 15 MiB)
        uint16_t* d_o_f16   = reinterpret_cast<uint16_t*>(d_y_f32_) + 8388608u;  // [16 .. 22 MiB)

        for (int q0 = 0; q0 < M; q0 += 256) {
            const int cur_q = std::min(256, M - q0);
            const int cur_nb = cur_q >> 7;
            const int cur_rows = cur_q * h_cnt;
            const int b0 = q0 >> 7;
            uint16_t* q_sub   = d_q_f16   + size_t(q0) * size_t(h_cnt) * 512u;
            uint16_t* k_sub   = d_k_swa   + size_t(b0) * 256u * 512u;
            uint16_t* k_sub_T = d_k_swa_T + size_t(b0) * 512u * 256u;

            check_rb(rocblas_gemm_strided_batched_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                256, tile_rows, 512, &kScale,
                k_sub, rocblas_datatype_f16_r, 512, rocblas_stride(256) * 512,
                q_sub, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                &beta_zero,
                d_s_swa_f32, rocblas_datatype_f32_r, 256, rocblas_stride(tile_rows) * 256,
                d_s_swa_f32, rocblas_datatype_f32_r, 256, rocblas_stride(tile_rows) * 256,
                cur_nb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_strided_batched_ex(csa2_swa_qk)");

            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                T_comp, cur_rows, 512, &kScale,
                d_k_comp, rocblas_datatype_f16_r, 512,
                q_sub,    rocblas_datatype_f16_r, 512,
                &beta_zero,
                d_s_comp_f32, rocblas_datatype_f32_r, T_comp,
                d_s_comp_f32, rocblas_datatype_f32_r, T_comp,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(csa2_comp_qk)");

            check_hip(hipMemsetAsync(d_p_comp, 0, size_t(cur_rows) * size_t(T_comp) * sizeof(uint16_t), stream),
                      "hipMemsetAsync(d_p_comp)");

            launch_w11_swa_csa2_softmax_f32_to_f16(
                d_s_swa_f32, d_s_comp_f32, d_comp_idxs, d_attn_sink,
                d_p_swa, d_p_comp, start_pos, swa_floor, q0, cur_q, h_cnt, n_comp, T_comp, stream);

            check_rb(rocblas_gemm_strided_batched_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                512, tile_rows, 256, &alpha_one,
                k_sub_T, rocblas_datatype_f16_r, 256, rocblas_stride(512) * 256,
                d_p_swa, rocblas_datatype_f16_r, 256, rocblas_stride(tile_rows) * 256,
                &beta_zero,
                d_o_f16, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                d_o_f16, rocblas_datatype_f16_r, 512, rocblas_stride(tile_rows) * 512,
                cur_nb, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_strided_batched_ex(csa2_swa_pv)");

            check_rb(rocblas_gemm_ex(
                handle_, rocblas_operation_transpose, rocblas_operation_none,
                512, cur_rows, T_comp, &alpha_one,
                d_k_comp_T, rocblas_datatype_f16_r, T_comp,
                d_p_comp,   rocblas_datatype_f16_r, T_comp,
                &alpha_one,
                d_o_f16, rocblas_datatype_f16_r, 512,
                d_o_f16, rocblas_datatype_f16_r, 512,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0),
                "rocblas_gemm_ex(csa2_comp_pv)");

            launch_w94_f16_to_bf16_rne(
                d_o_f16, d_out_o_bf16 + size_t(q0) * size_t(h_cnt) * 512u,
                size_t(cur_rows) * 512u, stream);
        }
        return true;
    }

private:
    static void check_hip(hipError_t e, const char* w) {
        if (e != hipSuccess) throw std::runtime_error(std::string(w) + ": " + hipGetErrorString(e));
    }
    static void check_rb(rocblas_status s, const char* w) {
        if (s != rocblas_status_success) {
            throw std::runtime_error(std::string(w) + ": rocblas_status=" + std::to_string(int(s)));
        }
    }

    int dev_id_ = 0;
    bool is_dev3_ = false;
    int offload_max_b_ = 1;
    bool active_ = false;
    int max_bucket_m_ = 1024;
    int n_inter_ = 768;
    rocblas_handle handle_ = nullptr;
    void*     d_rb_ws_      = nullptr;
    uint16_t* d_w_f16_      = nullptr;
    uint16_t* d_x_f16_      = nullptr;
    float*    d_y_f32_      = nullptr;
    uint16_t* d_zrot_f16_   = nullptr;
    int32_t*  d_batch_eids_ = nullptr;
    int32_t*  h_batch_eids_ = nullptr;
    uint8_t*  h_res_meta_ring_ = nullptr;
    uint32_t  batch_meta_slot_ = 0u;
    uint32_t  res_meta_slot_ = 0u;
    size_t ws_bytes_ = 0;
    size_t w_f16_elems_ = 0;
    size_t x_f16_elems_ = 0;
    size_t y_f32_elems_ = 0;
    size_t zrot_f16_elems_ = 0;
};

}  // namespace dsv41
