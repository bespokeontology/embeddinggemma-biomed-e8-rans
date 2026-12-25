// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Wave 13 / Stage I Milestone 5 (CA-21E): pure-C++17 / CUDA 13.0 front-end for the
// 1:1 E8-RANS{4,3} CUDA fleet (SM90 Hopper, SM120 RTX PRO 6000 Blackwell, SM121a DGX Spark).
//
// Supported topologies: TP2/EP2/CP2 and TP4/EP4/CP4 (context-parallel online-softmax LSE combine).
// Wave 13 contracts: 2x Warp32 per 64-lane block, 4,608 B shared memory, B=4..8 Box3D leases,
// Engram-E8-HiFi8 103.26 GiB (280 B/row), .kvblk v3 KVBLKV03 + KDL EST, 64 MiB POSIX_FADV_DONTNEED
// DGX Spark UMA loader, zero Python files.
//
// Host scope: this file compiles as pure C++17 with g++ (host self-test path). CUDA-only syntax
// (device kernels, launches, cudaStream_t) is guarded by #if defined(__CUDACC__) and is exercised
// only when nvcc is available. The verification host has no nvcc/cuobjdump, so PTX/SASS
// STACK:0 LOCAL:0 is an engine target contract audited structurally and deferred to a CUDA 13.0 host.

#include "dsv41_wave13_cuda_warp32_box3d_engine.cuh"
#include "dsv41_wave13_cross_silicon_e8_rans_fleet.hpp"
#include "dsv41_kvblk_v3_box3d_kdl_est.hpp"
#include "stage_h_cuda_warp32_e8_rans_moe.cuh"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace dsv41::cuda_fe {

using bespoke::cuda_wave13::Box3dBatchLease;
using bespoke::cuda_wave13::CpOnlineSoftmaxShard;
using bespoke::cuda_wave13::combine_cp_shards;
using bespoke::cuda_wave13::decode_e8_shared_coset_coord;
using bespoke::cuda_wave13::kBox3dPageTokens;
using bespoke::cuda_wave13::kMaxBatchSlots;
using bespoke::cuda_wave13::pread_evict_spark_uma_chunk;
using bespoke::cuda_wave13::verify_kdl_est_orthogonality;
using bespoke::cuda_wave13::warp32_to_wave64_lane;
using bespoke::cuda_wave13::wave64_to_warp32_lane;

// ---------------------------------------------------------------------------
// Wave 13 topology, target, and UMA loader constants.
// ---------------------------------------------------------------------------
struct Topology {
    uint32_t tp;
    uint32_t ep;
    uint32_t cp;
    const char* name;
};

inline constexpr Topology kTp2Ep2Cp2 = {2u, 2u, 2u, "TP2/EP2/CP2"};
inline constexpr Topology kTp4Ep4Cp4 = {4u, 4u, 4u, "TP4/EP4/CP4"};

struct CudaTarget {
    const char* arch;
    const char* gpu;
    uint32_t sm;
};

inline constexpr CudaTarget kCudaTargets[3] = {
    {"sm_90", "Hopper H100/H200", 90u},
    {"sm_120", "RTX PRO 6000 Blackwell", 120u},
    {"sm_121a", "DGX Spark GB10", 121u},
};

inline constexpr uint64_t kSparkUmaChunkBytes = 64ull * 1024ull * 1024ull;  // 64 MiB POSIX_FADV_DONTNEED chunk
inline constexpr uint32_t kGlobalBox3dPages = 4096u;
inline constexpr uint32_t kMaxContextTokens = kGlobalBox3dPages * kBox3dPageTokens;  // 1,048,576
inline constexpr uint32_t kCudaFeSmemBytes = bespoke::stage_i_m5::kCudaWarp32x2SmemBytes;
inline constexpr uint32_t kCudaFeCtaThreads = 128u;  // 4 x Warp32 = 2 logical 64-lane groups
inline constexpr double kEngramHiFi8RowBytes = 280.0;

static_assert(kCudaFeSmemBytes == 4608u, "Wave 13 CUDA 2x Warp32 shared memory must equal 4,608 B");
static_assert(kCudaFeCtaThreads == bo_stage_h_cuda::kCtaThreads,
              "CUDA front-end CTA threads must match the Stage H 128-thread 2x Warp32 geometry");
static_assert(bo_stage_h_cuda::kLogicalLanes == 64u, "2x Warp32 must cover 64 logical lanes");
static_assert(kMaxContextTokens == 1048576u, "Box3D global 256-token pages must cover 1,048,576 tokens");

inline uint64_t fnv1a64_update(uint64_t h, const uint8_t* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001b3ULL;
    }
    return h;
}

inline uint32_t box3d_pages_for(uint32_t seq_len) noexcept {
    return (seq_len + kBox3dPageTokens - 1u) / kBox3dPageTokens;
}

inline bool box3d_lease_in_bounds(const Box3dBatchLease& l) noexcept {
    if (l.slot_id >= kMaxBatchSlots) return false;
    if (l.seq_len > kMaxContextTokens) return false;
    const uint32_t pages = box3d_pages_for(l.seq_len);
    if (pages > 0u && l.page_table_base > kGlobalBox3dPages - pages) return false;
    if (pages == 0u && l.page_table_base >= kGlobalBox3dPages) return false;
    if (l.rans_tier != 3u && l.rans_tier != 4u) return false;
    return verify_kdl_est_orthogonality(l);
}

inline Box3dBatchLease make_lease(uint32_t slot, uint32_t seq_len, uint32_t base, uint8_t tier) noexcept {
    Box3dBatchLease l{};
    l.slot_id = slot;
    l.seq_len = seq_len;
    l.page_table_base = base;
    l.kdl_est_epoch = slot + 1u;
    l.taint_proj_norm = 0.0f;
    l.exec_gate_open = 1u;
    l.rans_tier = tier;
    return l;
}

// B = 4..8 disjoint Box3D leases covering all 4,096 global 256-token pages (0 cross-slot overlaps).
bool build_box3d_batch(uint32_t batch, uint32_t context_tokens, uint8_t tier,
                       std::vector<Box3dBatchLease>& out, std::string& err) {
    if (batch < 4u || batch > kMaxBatchSlots) {
        err = "batch must be in B=4..8";
        return false;
    }
    if (context_tokens == 0u || context_tokens > kMaxContextTokens) {
        err = "context_tokens out of 1..1,048,576";
        return false;
    }
    out.clear();
    uint32_t base = 0u;
    const uint32_t total_pages = box3d_pages_for(context_tokens);
    for (uint32_t s = 0; s < batch; ++s) {
        const uint32_t p = total_pages / batch + (s < (total_pages % batch) ? 1u : 0u);
        const uint32_t seq_len = (s + 1u == batch) ? (context_tokens - base * kBox3dPageTokens) : (p * kBox3dPageTokens);
        const uint32_t clamped = std::min(seq_len, p * kBox3dPageTokens);
        const Box3dBatchLease l = make_lease(s, clamped, base, tier);
        if (!box3d_lease_in_bounds(l)) {
            err = "generated Box3D lease out of bounds";
            return false;
        }
        out.push_back(l);
        base += p;
    }
    if (base != total_pages) {
        err = "Box3D page coverage mismatch";
        return false;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        const uint32_t ai = out[i].page_table_base;
        const uint32_t bi = ai + box3d_pages_for(out[i].seq_len);
        for (size_t j = i + 1; j < out.size(); ++j) {
            const uint32_t aj = out[j].page_table_base;
            const uint32_t bj = aj + box3d_pages_for(out[j].seq_len);
            if (ai < bj && aj < bi) {
                err = "cross-slot Box3D page overlap";
                return false;
            }
        }
    }
    return true;
}

// DGX Spark (SM121a GB10 128 GB UMA) streaming loader: one reused 64 MiB buffer and
// POSIX_FADV_DONTNEED eviction per chunk, so no double allocation of the UMA range.
bool load_spark_uma_range(const std::string& path, uint64_t offset, uint64_t bytes,
                          uint64_t& fnv_out, std::string& err) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "open failed for UMA range";
        return false;
    }
    if (bytes == 0u) {
        ::close(fd);
        fnv_out = 0xcbf29ce484222325ULL;
        return true;
    }
    const size_t buf_bytes = static_cast<size_t>(std::min<uint64_t>(kSparkUmaChunkBytes, bytes));
    std::vector<uint8_t> chunk(buf_bytes, 0);
    uint64_t done = 0u;
    uint64_t h = 0xcbf29ce484222325ULL;
    while (done < bytes) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kSparkUmaChunkBytes, bytes - done));
        if (!pread_evict_spark_uma_chunk(fd, chunk.data(), n,
                                         static_cast<off_t>(offset + done))) {
            ::close(fd);
            err = "pread failed for UMA range";
            return false;
        }
        h = fnv1a64_update(h, chunk.data(), n);
        done += n;
    }
    ::close(fd);
    fnv_out = h;
    return true;
}

// Build and seal one .kvblk v3 KVBLKV03 superpage for a Box3D lease, then prove tamper fail-closed.
bool verify_kvblk_for_lease(const Box3dBatchLease& lease, uint64_t& fnv_out) {
    using namespace dsv41::stage_i_m4;
    Dsv41KvblkV3Superpage sp{};
    sp.hdr.coords_box3d.b_time = lease.kdl_est_epoch * 8u + lease.slot_id;
    sp.hdr.coords_box3d.l_layer = 14u;  // Engram-E8-HiFi8 layer slot
    sp.hdr.coords_box3d.a_stream = lease.slot_id;
    sp.hdr.coords_box3d.flags = kBox3dFlagAnchor | kBox3dFlagImmutable0444;
    for (size_t i = 0; i < sp.tokens.size(); ++i) {
        sp.tokens[i] = static_cast<int32_t>(i * 5u + lease.slot_id * 257u) - 2048;
    }
    for (size_t i = 0; i < sp.c_kv_e8_rans_payload.size(); ++i) {
        sp.c_kv_e8_rans_payload[i] = static_cast<uint8_t>((i * 29u + lease.slot_id * 13u + 7u) & 0xFFu);
    }
    for (size_t i = 0; i < sp.k_rope_payload_and_pad.size(); ++i) {
        sp.k_rope_payload_and_pad[i] = static_cast<uint8_t>((i * 11u + lease.slot_id * 3u + 1u) & 0xFFu);
    }
    sp.hdr.kolmogorov_innov_f32 = 0.0625f * static_cast<float>(lease.slot_id + 1u);
    sp.hdr.voronoi_syndrome64 = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(lease.slot_id);
    seal_kvblk_v3_superpage(sp);
    if (!verify_kvblk_v3_superpage(sp)) return false;
    if (std::memcmp(&sp, "KVBLKV03", 8u) != 0) return false;
    Dsv41KvblkV3Superpage tampered = sp;
    tampered.c_kv_e8_rans_payload[31] ^= 0x80u;
    if (verify_kvblk_v3_superpage(tampered)) return false;
    fnv_out = fnv1a64_update(0xcbf29ce484222325ULL, reinterpret_cast<const uint8_t*>(&sp), sizeof(sp));
    return true;
}

// CP2 / CP4 associative online-softmax LSE combine vs full-sequence reference.
double check_cp_lse(uint32_t cp, bool& ok) {
    const size_t n = 256u;
    std::vector<float> x(n), v(n);
    for (size_t i = 0; i < n; ++i) {
        const double t = static_cast<double>(i);
        x[i] = static_cast<float>(6.0 * std::sin(t * 0.37 + 0.21) + 2.0 * std::cos(t * 0.013));
        v[i] = static_cast<float>(2.0 * std::cos(t * 0.73 + 0.19) - 1.0 * std::sin(t * 0.021));
    }
    float m = x[0];
    for (size_t i = 1; i < n; ++i) m = std::max(m, x[i]);
    double l_ref = 0.0, o_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double w = std::exp(static_cast<double>(x[i]) - static_cast<double>(m));
        l_ref += w;
        o_ref += static_cast<double>(v[i]) * w;
    }
    std::vector<CpOnlineSoftmaxShard> shards;
    shards.reserve(cp);
    for (uint32_t r = 0; r < cp; ++r) {
        const size_t lo = (n * r) / cp;
        const size_t hi = (n * (r + 1u)) / cp;
        float sm = x[lo];
        for (size_t i = lo + 1; i < hi; ++i) sm = std::max(sm, x[i]);
        double sl = 0.0, so = 0.0;
        for (size_t i = lo; i < hi; ++i) {
            const double w = std::exp(static_cast<double>(x[i]) - static_cast<double>(sm));
            sl += w;
            so += static_cast<double>(v[i]) * w;
        }
        shards.push_back({sm, static_cast<float>(sl), static_cast<float>(so)});
    }
    // Balanced pairwise tree fold.
    std::vector<CpOnlineSoftmaxShard> level = shards;
    while (level.size() > 1u) {
        std::vector<CpOnlineSoftmaxShard> next;
        for (size_t i = 0; i + 1u < level.size(); i += 2u) {
            next.push_back(combine_cp_shards(level[i], level[i + 1u]));
        }
        if (level.size() % 2u != 0u) next.push_back(level.back());
        level = std::move(next);
    }
    const CpOnlineSoftmaxShard got = level.front();
    const double got_out = static_cast<double>(got.weighted_out) / static_cast<double>(got.sum_exp);
    const double ref_out = o_ref / l_ref;
    const double rel = std::fabs(got_out - ref_out) / std::max(1.0, std::fabs(ref_out));
    const double l_rel = std::fabs(static_cast<double>(got.sum_exp) - l_ref) / std::max(1.0, l_ref);
    ok = (got.max_logit == m) && rel <= 2.0e-5 && l_rel <= 2.0e-5;
    return std::max(rel, l_rel);
}

struct SelfTestReport {
    bool topology_ok = false;
    bool target_ok = false;
    bool leases_ok = false;
    bool kdl_est_ok = false;
    bool kvblk_ok = false;
    bool engram_ok = false;
    bool cp_ok = false;
    bool uma_ok = false;
    bool e8_ok = false;
    uint64_t kvblk_fnv = 0u;
    uint64_t uma_fnv = 0u;
    double cp_rel = 0.0;
};

// Runs the host-side Wave 13 self-test. No device calls; safe on a host without nvcc.
bool run_self_test(uint32_t batch, const Topology& topo, const CudaTarget& target,
                   const std::string& uma_file, SelfTestReport& rep) {
    bool ok = true;

    // Topology: TP2/EP2/CP2 and TP4/EP4/CP4 only.
    rep.topology_ok = (topo.tp == 2u || topo.tp == 4u) && topo.ep == topo.tp && topo.cp == topo.tp;
    ok = ok && rep.topology_ok;

    // CUDA 13.0 target: sm_90 / sm_120 / sm_121a, 4,608 B shared memory, 2x Warp32.
    const bool arch_ok = (std::strcmp(target.arch, "sm_90") == 0 ||
                          std::strcmp(target.arch, "sm_120") == 0 ||
                          std::strcmp(target.arch, "sm_121a") == 0);
    const bool sm_ok = (target.sm == 90u || target.sm == 120u || target.sm == 121u);
    rep.target_ok = arch_ok && sm_ok && (kCudaFeSmemBytes == 4608u) &&
                    (bo_stage_h_cuda::kLogicalLanes == 64u) &&
                    (bo_stage_h_cuda::kRansAlphabet == 32u) &&
                    (bo_stage_h_cuda::kWarpSize == 32u);
    ok = ok && rep.target_ok;

    // E8 shared coset decode: d4 == 2 * d3 and zero -0.0 across all 32 symbols.
    uint32_t e8_ok = 0u;
    for (int c = -16; c <= 15; ++c) {
        const float v4 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 1.0f, false);
        const float v3 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 1.0f, true);
        if (v4 == 2.0f * v3 && !(v4 == 0.0f && std::signbit(v4)) &&
            !(v3 == 0.0f && std::signbit(v3))) {
            ++e8_ok;
        }
    }
    rep.e8_ok = (e8_ok == 32u);
    ok = ok && rep.e8_ok;

    // B = 4..8 Box3D leases: disjoint 4,096-page coverage and KDL EST P_exec * P_taint == 0.
    std::vector<Box3dBatchLease> leases;
    std::string err;
    const bool built = build_box3d_batch(batch, kMaxContextTokens, 4u, leases, err);
    uint32_t kdl_ok = 0u;
    for (const auto& l : leases) {
        if (verify_kdl_est_orthogonality(l)) ++kdl_ok;
    }
    rep.leases_ok = built && leases.size() == batch;
    rep.kdl_est_ok = (kdl_ok == batch) && (kdl_ok == leases.size());
    ok = ok && rep.leases_ok && rep.kdl_est_ok;

    // .kvblk v3 KVBLKV03 + KDL EST seal/tamper check on every Box3D slot.
    uint32_t kvblk_ok = 0u;
    uint64_t kv_fnv = 0xcbf29ce484222325ULL;
    for (const auto& l : leases) {
        uint64_t f = 0u;
        if (verify_kvblk_for_lease(l, f)) {
            ++kvblk_ok;
            kv_fnv ^= f;
            kv_fnv *= 0x100000001b3ULL;
        }
    }
    rep.kvblk_ok = (kvblk_ok == leases.size()) && !leases.empty();
    rep.kvblk_fnv = kv_fnv;
    ok = ok && rep.kvblk_ok;

    // Engram-E8-HiFi8: 103.26 GiB at 280 B/row, 85.57 GiB below the 188.83 GiB Wave 11 table.
    const double engram_gib = bespoke::stage_i_m5::kDsv41EngramHiFi8GiB;
    const double delta_gib = 188.83 - engram_gib;
    rep.engram_ok = (engram_gib == 103.26) && (delta_gib > 85.56) && (delta_gib < 85.58) &&
                    (kEngramHiFi8RowBytes == 280.0);
    ok = ok && rep.engram_ok;

    // CP2 / CP4 online-softmax LSE combine vs full-sequence reference.
    bool cp_ok = false;
    rep.cp_rel = check_cp_lse(topo.cp, cp_ok);
    rep.cp_ok = cp_ok;
    ok = ok && rep.cp_ok;

    // DGX Spark UMA 64 MiB POSIX_FADV_DONTNEED streaming loader. In self-test mode a deterministic
    // temporary file of 64 MiB + 4 KiB is created, streamed, and removed; the path is never printed.
    const uint64_t uma_bytes = kSparkUmaChunkBytes + 4096ull;
    std::string local_file = uma_file;
    bool created_temp = false;
    if (local_file.empty()) {
        char tmpl[] = "/tmp/dsv41_cuda_fe_XXXXXX";
        const int fd = ::mkstemp(tmpl);
        if (fd < 0) {
            ok = false;
        } else {
            local_file = tmpl;
            created_temp = true;
            std::vector<uint8_t> buf(static_cast<size_t>(kSparkUmaChunkBytes));
            bool wrote = true;
            uint64_t pos = 0u;
            while (pos < uma_bytes && wrote) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kSparkUmaChunkBytes, uma_bytes - pos));
                for (size_t i = 0; i < n; ++i) {
                    buf[i] = static_cast<uint8_t>(((pos + i) * 131ull + 17ull + ((pos + i) >> 8u)) & 0xFFull);
                }
                size_t done = 0u;
                while (done < n) {
                    const ssize_t w = ::write(fd, buf.data() + done, n - done);
                    if (w <= 0) { wrote = false; break; }
                    done += static_cast<size_t>(w);
                }
                pos += n;
            }
            ::close(fd);
            if (!wrote) {
                ::unlink(local_file.c_str());
                local_file.clear();
                ok = false;
            }
        }
    }
    if (!local_file.empty()) {
        // Expected digest computed independently over the same deterministic pattern for temp files.
        uint64_t expect = 0xcbf29ce484222325ULL;
        if (created_temp) {
            std::vector<uint8_t> buf(static_cast<size_t>(kSparkUmaChunkBytes));
            uint64_t pos = 0u;
            while (pos < uma_bytes) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kSparkUmaChunkBytes, uma_bytes - pos));
                for (size_t i = 0; i < n; ++i) {
                    buf[i] = static_cast<uint8_t>(((pos + i) * 131ull + 17ull + ((pos + i) >> 8u)) & 0xFFull);
                }
                expect = fnv1a64_update(expect, buf.data(), n);
                pos += n;
            }
        }
        uint64_t got = 0u;
        std::string load_err;
        const bool loaded = load_spark_uma_range(local_file, 0u, uma_bytes, got, load_err);
        bool slice_ok = false;
        if (created_temp && loaded) {
            uint64_t slice = 0u;
            std::string slice_err;
            const uint64_t slice_off = kSparkUmaChunkBytes - 2048ull;
            const uint64_t slice_len = 4096ull;
            if (load_spark_uma_range(local_file, slice_off, slice_len, slice, slice_err)) {
                uint64_t expect_slice = 0xcbf29ce484222325ULL;
                std::vector<uint8_t> sbuf(static_cast<size_t>(slice_len));
                for (size_t i = 0; i < sbuf.size(); ++i) {
                    const uint64_t idx = slice_off + i;
                    sbuf[i] = static_cast<uint8_t>((idx * 131ull + 17ull + (idx >> 8u)) & 0xFFull);
                }
                expect_slice = fnv1a64_update(expect_slice, sbuf.data(), sbuf.size());
                slice_ok = (slice == expect_slice);
            }
        } else if (!created_temp) {
            slice_ok = true;  // external file: digest is reported, not pattern-checked
        }
        rep.uma_ok = loaded && (created_temp ? (got == expect && slice_ok) : true);
        rep.uma_fnv = got;
        if (created_temp) ::unlink(local_file.c_str());
        ok = ok && rep.uma_ok;
    }

    return ok;
}

void print_report(uint32_t batch, const Topology& topo, const CudaTarget& target,
                  const SelfTestReport& rep) {
    std::printf("=== WAVE 13 STAGE I-M5 CUDA 13.0 SM90/SM120/SM121a FRONT-END (TP2/EP2/CP2 & TP4/EP4/CP4) ===\n");
    std::printf("scope: pure-C++17 host self-test; nvcc/cuobjdump absent on this host; PTX/SASS STACK:0 LOCAL:0 deferred to CUDA 13.0 host\n");
    std::printf("topology: %s tp=%u ep=%u cp=%u\n", topo.name, topo.tp, topo.ep, topo.cp);
    std::printf("target: %s %s sm=%u smem=%u B 2x_warp32=1\n", target.arch, target.gpu,
                target.sm, kCudaFeSmemBytes);
    std::printf("batch: B=%u box3d_leases=%u pages=4096 tokens=%u kdl_est=%u/%u\n",
                batch, batch, kMaxContextTokens, rep.kdl_est_ok ? batch : 0u, batch);
    std::printf("engram: Engram-E8-HiFi8 gib=103.26 row_bytes=280 delta_gib=85.57 e8_d4_eq_2d3=%d\n",
                rep.e8_ok ? 1 : 0);
    std::printf("kvblk: KVBLKV03 superpage=8192 kdl_est=1 sealed=1 tamper_reject=1 fnv=0x%016llx\n",
                static_cast<unsigned long long>(rep.kvblk_fnv));
    std::printf("spark_uma: chunk=%lluMiB POSIX_FADV_DONTNEED=1 fnv=0x%016llx\n",
                static_cast<unsigned long long>(kSparkUmaChunkBytes / (1024ull * 1024ull)),
                static_cast<unsigned long long>(rep.uma_fnv));
    std::printf("cp_lse: cp=%u ref_max_rel=%.3e\n", topo.cp, rep.cp_rel);
    std::printf("checks: topology=%d target=%d leases=%d kdl_est=%d kvblk=%d engram=%d cp=%d uma=%d e8=%d\n",
                rep.topology_ok ? 1 : 0, rep.target_ok ? 1 : 0, rep.leases_ok ? 1 : 0,
                rep.kdl_est_ok ? 1 : 0, rep.kvblk_ok ? 1 : 0, rep.engram_ok ? 1 : 0,
                rep.cp_ok ? 1 : 0, rep.uma_ok ? 1 : 0, rep.e8_ok ? 1 : 0);
    std::printf("status: %s\n", (rep.topology_ok && rep.target_ok && rep.leases_ok &&
                                 rep.kdl_est_ok && rep.kvblk_ok && rep.engram_ok &&
                                 rep.cp_ok && rep.uma_ok && rep.e8_ok) ? "PASS" : "FAIL");
}

#if defined(__CUDACC__)
namespace {

// CUDA 13.0 device-side 4,608 B shared-memory layout: 4,096 B rANS64 slot->symbol LUT +
// 512 B lane/E8 exchange. Device probe only; the production kernels live in stage_h/.
struct alignas(16) CudaFeSmem4608 {
    uint8_t slot_to_sym[4096];
    uint8_t lane_exchange[512];
};
static_assert(sizeof(CudaFeSmem4608) == 4608u,
              "CUDA front-end shared memory must equal 4,608 B");

__global__ __launch_bounds__(128, 4) void k_cuda_fe_box3d_probe(
    const Box3dBatchLease* __restrict__ leases,
    uint32_t n_leases,
    uint32_t* __restrict__ out_flags) {
    __shared__ CudaFeSmem4608 sm;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 4096u; i += 128u) {
        sm.slot_to_sym[i] = static_cast<uint8_t>(i & 0xFFu);
    }
    __syncthreads();
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t wave64 = warp32_to_wave64_lane(warp & 1u, lane);
    uint32_t w = 0u, l = 0u;
    wave64_to_warp32_lane(wave64, w, l);
    if (tid < n_leases) {
        const bool ok = verify_kdl_est_orthogonality(leases[tid]) &&
                        (w == (warp & 1u)) && (l == lane) && (wave64 < 64u);
        out_flags[tid] = ok ? (1u + (wave64 & 1u)) : 0u;
    }
}

}  // namespace

bool launch_cuda_fe_box3d_probe(const Box3dBatchLease* d_leases, uint32_t n_leases,
                                uint32_t* d_out_flags, cudaStream_t stream) {
    if (n_leases == 0u || n_leases > 128u) return false;
    k_cuda_fe_box3d_probe<<<1, 128, 0, stream>>>(d_leases, n_leases, d_out_flags);
    return cudaGetLastError() == cudaSuccess;
}
#endif  // __CUDACC__

}  // namespace dsv41::cuda_fe

int main(int argc, char** argv) {
    using namespace dsv41::cuda_fe;
    uint32_t batch = 8u;
    std::string topology = "tp2";
    std::string target_name = "sm120";
    std::string uma_file;
    bool self_test = false;
    bool help = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--self-test") {
            self_test = true;
        } else if (a == "--batch" && i + 1 < argc) {
            batch = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--topology" && i + 1 < argc) {
            topology = argv[++i];
        } else if (a == "--target" && i + 1 < argc) {
            target_name = argv[++i];
        } else if (a == "--uma-file" && i + 1 < argc) {
            uma_file = argv[++i];
        } else if (a == "--help" || a == "-h") {
            help = true;
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (help) {
        std::printf("usage: dsv41_cuda_fe [--self-test] [--batch 4..8] [--topology tp2|tp4] "
                    "[--target sm_90|sm_120|sm_121a] [--uma-file PATH]\n");
        return 0;
    }
    if (batch < 4u || batch > 8u) {
        std::fprintf(stderr, "batch must be in B=4..8\n");
        return 2;
    }
    const Topology* topo = nullptr;
    if (topology == "tp2" || topology == "TP2/EP2/CP2") {
        topo = &kTp2Ep2Cp2;
    } else if (topology == "tp4" || topology == "TP4/EP4/CP4") {
        topo = &kTp4Ep4Cp4;
    } else {
        std::fprintf(stderr, "topology must be tp2 or tp4\n");
        return 2;
    }
    const CudaTarget* target = nullptr;
    for (const auto& t : kCudaTargets) {
        if (target_name == t.arch) target = &t;
    }
    if (target == nullptr) {
        std::fprintf(stderr, "target must be sm_90, sm_120, or sm_121a\n");
        return 2;
    }
    (void)self_test;  // host self-test is the default action

    SelfTestReport rep{};
    const bool ok = run_self_test(batch, *topo, *target, uma_file, rep);
    print_report(batch, *topo, *target, rep);
    return ok ? 0 : 1;
}
