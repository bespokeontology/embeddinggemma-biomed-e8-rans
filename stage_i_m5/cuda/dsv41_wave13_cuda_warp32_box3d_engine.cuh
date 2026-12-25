// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Wave 13 / Stage I Milestone 5 (CA-21E): Pure-C++17 / CUDA 13.0 (SM90/SM120/SM121a)
// 2x Warp32 E8-RANS{4,3} + Engram-E8-HiFi8 + B=4..8 Box3D CP2/CP4 + .kvblk v3 KDL EST Engine Header

#ifndef DSV41_WAVE13_CUDA_WARP32_BOX3D_ENGINE_CUH_
#define DSV41_WAVE13_CUDA_WARP32_BOX3D_ENGINE_CUH_

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#endif

#if defined(__CUDACC__)
#define DSV41_HD __host__ __device__ __forceinline__
#else
#define DSV41_HD inline
#endif

namespace bespoke::cuda_wave13 {

inline constexpr uint32_t kKvblkV3MagicU64Lo = 0x4C42564Bu; // "KVBL"
inline constexpr uint32_t kKvblkV3MagicU64Hi = 0x3330564Bu; // "KV03"
inline constexpr uint32_t kWarpSize32        = 32u;
inline constexpr uint32_t kWarpsPerWave64    = 2u;
inline constexpr uint32_t kWave64Lanes       = 64u;
inline constexpr uint32_t kBox3dPageTokens   = 256u;
inline constexpr uint32_t kMaxBatchSlots     = 8u;
inline constexpr uint32_t kRansLowerBound    = (1u << 23);

struct Box3dBatchLease {
    uint32_t slot_id;           // 0..7
    uint32_t seq_len;           // active context length <= 1,048,576
    uint32_t page_table_base;   // base index into 4,096 global 256-tok Box3D pages
    uint32_t kdl_est_epoch;     // Lüders Execution-State Tensor epoch
    float    taint_proj_norm;   // must equal 0.0f whenever exec_gate_open == 1
    uint8_t  exec_gate_open;    // P_exec * P_taint == 0 invariant
    uint8_t  rans_tier;         // 4 = E8-RANS4 (d4), 3 = E8-RANS3 (d3 = 0.5f * d4)
    uint16_t reserved_pad;
};

// Bijective mapping between CUDA 2x Warp32 (warp_id in {0,1}, lane_id in 0..31) and Wave64 lane 0..63.
DSV41_HD uint32_t warp32_to_wave64_lane(uint32_t warp_id, uint32_t lane_id) {
    return (warp_id << 5u) | (lane_id & 31u);
}

DSV41_HD void wave64_to_warp32_lane(uint32_t wave64_lane, uint32_t& warp_id, uint32_t& lane_id) {
    warp_id = (wave64_lane >> 5u) & 1u;
    lane_id = wave64_lane & 31u;
}

// Shared 32-symbol E8 lattice coset reconstruction: E8-RANS3 uses exact dyadic scale halving d3 = 0.5 * d4.
DSV41_HD float decode_e8_shared_coset_coord(int8_t half_int_coord, float d4_scale, bool is_rans3) {
    const float unit_scale = is_rans3 ? (0.5f * d4_scale) : d4_scale;
    const float val = static_cast<float>(half_int_coord) * (0.5f * unit_scale);
    return (val == 0.0f) ? 0.0f : val; // canonical +0.0f (0 neg-0 leaks)
}

// Exact bounded SwiGLU10 activation matching gfx906, P150A, and Trillium v6e MXU.
DSV41_HD float swiglu10_exact(float gate_x, float up_u) {
    const float g = (gate_x > 10.0f) ? 10.0f : gate_x;
    const float u = (up_u > 10.0f) ? 10.0f : ((up_u < -10.0f) ? -10.0f : up_u);
    const float sig = 1.0f / (1.0f + std::exp(-g));
    const float out = (g * sig) * u;
    return (out == 0.0f) ? 0.0f : out;
}

// Associative Context-Parallel (CP2 / CP4) online-softmax (O_r, m_r, l_r) LSE combine across ranks.
struct CpOnlineSoftmaxShard {
    float max_logit;
    float sum_exp;
    float weighted_out;
};

DSV41_HD CpOnlineSoftmaxShard combine_cp_shards(const CpOnlineSoftmaxShard& a, const CpOnlineSoftmaxShard& b) {
    if (a.sum_exp == 0.0f) return b;
    if (b.sum_exp == 0.0f) return a;
    const float m = (a.max_logit >= b.max_logit) ? a.max_logit : b.max_logit;
    const float wa = std::exp(a.max_logit - m);
    const float wb = std::exp(b.max_logit - m);
    const float l = a.sum_exp * wa + b.sum_exp * wb;
    const float o = (a.weighted_out * wa + b.weighted_out * wb);
    return {m, l, o};
}

// KDL Lüders non-commutative Execution-State Tensor (EST) fail-closed taint check.
DSV41_HD bool verify_kdl_est_orthogonality(const Box3dBatchLease& lease) {
    if (lease.exec_gate_open != 0u && lease.taint_proj_norm != 0.0f) {
        return false;
    }
    return (lease.slot_id < kMaxBatchSlots) && (lease.rans_tier == 3u || lease.rans_tier == 4u);
}

// DGX Spark (SM121a GB10 128 GB UMA) 64 MiB zero-double-allocation streaming helper.
inline bool pread_evict_spark_uma_chunk(int fd, void* dst, size_t nbytes, off_t offset) {
#if defined(__unix__)
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, out + done, nbytes - done, offset + static_cast<off_t>(done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
#if defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd, offset, static_cast<off_t>(nbytes), POSIX_FADV_DONTNEED);
#endif
    return true;
#else
    (void)fd; (void)dst; (void)nbytes; (void)offset;
    return false;
#endif
}

}  // namespace bespoke::cuda_wave13

#endif  // DSV41_WAVE13_CUDA_WARP32_BOX3D_ENGINE_CUH_
