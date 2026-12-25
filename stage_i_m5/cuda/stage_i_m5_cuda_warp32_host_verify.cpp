// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 bespoke ontology (the kitchen)
// Wave 13 / Stage I Milestone 5 (CA-21E): pure-C++17 host verification harness for the
// 2x Warp32 E8-RANS{4,3} + Engram-E8-HiFi8 + B=4..8 Box3D CP2/CP4 + .kvblk v3 KDL EST engine.
//
// Scope note: this harness is compiled and executed with the host C++17 toolchain only.
// nvcc/cuobjdump are not present on the verification host, so PTX/SASS STACK:0 LOCAL:0 is
// not measured here. It is an engine target contract audited structurally (see Makefile
// host-static-audit / audit-ptx) and deferred to a CUDA 13.0 SM90/SM120/SM121a host.
//
// Verified checks:
//   1. 2x Warp32 <-> Wave64 lane bijection over all 64 lanes (forward, inverse, permutation)
//   2. shared 32-symbol E8 coset decode with d4 == 2 * d3 and zero -0.0 leaks
//   3. bounded SwiGLU10 (clamp bounds, exact reference, zero canonicalization, monotonicity)
//   4. associative CP2 / CP4 online-softmax (O, m, l) LSE combine vs full-sequence reference
//   5. .kvblk v3 "KVBLKV03" magic, 8,192 B superpage, 104 B header, seal/tamper fail-closed
//   6. KDL EST orthogonality across B=8 slots (P_exec * P_taint == 0, fail-closed taint)
//   7. Box3D lease bounds (4,096 global 256-token pages, B=4..8 disjoint leases, 1,048,576 tokens)
//   8. kCudaWarp32x2SmemBytes == 4608 and Wave 13 contract constants
//   9. pread_evict_spark_uma_chunk 64 MiB DGX Spark UMA loader on a real temporary file

#include "dsv41_wave13_cuda_warp32_box3d_engine.cuh"
#include "include/dsv41_wave13_cross_silicon_e8_rans_fleet.hpp"
#include "include/dsv41_kvblk_v3_box3d_kdl_est.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>
#include <vector>

namespace {

using bespoke::cuda_wave13::Box3dBatchLease;
using bespoke::cuda_wave13::CpOnlineSoftmaxShard;
using bespoke::cuda_wave13::combine_cp_shards;
using bespoke::cuda_wave13::decode_e8_shared_coset_coord;
using bespoke::cuda_wave13::kBox3dPageTokens;
using bespoke::cuda_wave13::kKvblkV3MagicU64Hi;
using bespoke::cuda_wave13::kKvblkV3MagicU64Lo;
using bespoke::cuda_wave13::kMaxBatchSlots;
using bespoke::cuda_wave13::kRansLowerBound;
using bespoke::cuda_wave13::kWarpSize32;
using bespoke::cuda_wave13::kWarpsPerWave64;
using bespoke::cuda_wave13::kWave64Lanes;
using bespoke::cuda_wave13::pread_evict_spark_uma_chunk;
using bespoke::cuda_wave13::swiglu10_exact;
using bespoke::cuda_wave13::verify_kdl_est_orthogonality;
using bespoke::cuda_wave13::warp32_to_wave64_lane;
using bespoke::cuda_wave13::wave64_to_warp32_lane;

// ---------------------------------------------------------------------------
// Deterministic FNV-1a 64-bit parity digest over every verified result.
// ---------------------------------------------------------------------------
struct Digest {
    uint64_t h = 0xcbf29ce484222325ULL;

    void bytes(const void* p, size_t n) noexcept {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 0x100000001b3ULL;
        }
    }
    void u64(uint64_t v) noexcept { bytes(&v, sizeof(v)); }
    void f32(float v) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        bytes(&u, sizeof(u));
    }
    void str(const char* s) noexcept { bytes(s, std::strlen(s)); }
};

uint64_t fnv1a64_bytes(const void* data, size_t n) noexcept {
    Digest d;
    d.bytes(data, n);
    return d.h;
}

int g_failures = 0;
Digest g_digest;

void report(const char* name, bool ok, const char* detail) {
    g_digest.str(name);
    g_digest.u64(ok ? 1u : 0u);
    g_digest.str(detail);
    std::printf("[%s] %-34s %s\n", ok ? "PASS" : "FAIL", name, detail);
    if (!ok) ++g_failures;
}

bool f32_bits_equal(float a, float b) noexcept {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool is_canonical_zero(float v) noexcept {
    return v == 0.0f && !std::signbit(v);
}

// ---------------------------------------------------------------------------
// 1. 2x Warp32 <-> Wave64 lane bijection over all 64 lanes.
// ---------------------------------------------------------------------------
void check_lane_bijection() {
    bool seen[64] = {};
    uint32_t forward_ok = 0, inverse_ok = 0, perm_ok = 0;
    uint32_t max_seen = 0;
    for (uint32_t w = 0; w < kWarpsPerWave64; ++w) {
        for (uint32_t l = 0; l < kWarpSize32; ++l) {
            const uint32_t g = warp32_to_wave64_lane(w, l);
            if (g < kWave64Lanes && !seen[g]) {
                seen[g] = true;
                ++perm_ok;
            }
            if (g == ((w << 5u) | l)) ++forward_ok;
            uint32_t w2 = 99u, l2 = 99u;
            wave64_to_warp32_lane(g, w2, l2);
            if (w2 == w && l2 == l) ++inverse_ok;
            max_seen = std::max(max_seen, g);
        }
    }
    uint32_t inverse_over_all = 0;
    for (uint32_t g = 0; g < kWave64Lanes; ++g) {
        uint32_t w = 99u, l = 99u;
        wave64_to_warp32_lane(g, w, l);
        if (w < kWarpsPerWave64 && l < kWarpSize32 &&
            warp32_to_wave64_lane(w, l) == g) {
            ++inverse_over_all;
        }
    }
    // Low 5 bits are the lane id: lane_id 32..63 must alias to lane_id 0..31.
    const bool mask_ok = warp32_to_wave64_lane(0u, 32u) == 0u &&
                         warp32_to_wave64_lane(1u, 32u) == 32u &&
                         warp32_to_wave64_lane(0u, 63u) == 31u &&
                         warp32_to_wave64_lane(1u, 63u) == 63u;
    const bool ok = forward_ok == 64u && inverse_ok == 64u && perm_ok == 64u &&
                    inverse_over_all == 64u && max_seen == 63u && mask_ok &&
                    kWarpSize32 == 32u && kWarpsPerWave64 == 2u && kWave64Lanes == 64u;
    g_digest.u64(forward_ok);
    g_digest.u64(inverse_ok);
    g_digest.u64(perm_ok);
    g_digest.u64(inverse_over_all);
    char detail[160];
    std::snprintf(detail, sizeof(detail),
                  "lanes=64 forward=%u inverse=%u perm=%u roundtrip=%u max=%u",
                  forward_ok, inverse_ok, perm_ok, inverse_over_all, max_seen);
    report("lane_bijection_64", ok, detail);
}

// ---------------------------------------------------------------------------
// 2. Shared 32-symbol E8 coset decode: d4 == 2 * d3 and zero -0.0 leaks.
// ---------------------------------------------------------------------------
void check_e8_coset_decode() {
    uint32_t symbols = 0, d4_eq_2d3 = 0, neg0 = 0, exact = 0, zero_ok = 0;
    for (int c = -16; c <= 15; ++c) {
        const float v4 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 1.0f, false);
        const float v3 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 1.0f, true);
        const float expect4 = static_cast<float>(c) * 0.5f;
        const float expect3 = static_cast<float>(c) * 0.25f;
        ++symbols;
        if (f32_bits_equal(v4, expect4) && f32_bits_equal(v3, expect3)) ++exact;
        if (f32_bits_equal(v4, 2.0f * v3)) ++d4_eq_2d3;
        if ((v4 == 0.0f && std::signbit(v4)) || (v3 == 0.0f && std::signbit(v3))) ++neg0;
        if (c == 0 && is_canonical_zero(v4) && is_canonical_zero(v3)) ++zero_ok;
        g_digest.f32(v4);
        g_digest.f32(v3);
    }
    // Exact dyadic tier scaling: RANS3 at 2 * d4_scale equals RANS4 at d4_scale.
    uint32_t tier_scale_ok = 0;
    for (int c = -16; c <= 15; ++c) {
        const float a = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 1.0f, false);
        const float b = decode_e8_shared_coset_coord(static_cast<int8_t>(c), 2.0f, true);
        if (f32_bits_equal(a, b)) ++tier_scale_ok;
    }
    // Zero and negative-zero scales must canonicalize to +0.0 for every symbol.
    uint32_t zero_scale_ok = 0;
    const float scales[2] = {0.0f, -0.0f};
    for (float sc : scales) {
        for (int c = -16; c <= 15; ++c) {
            const float v4 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), sc, false);
            const float v3 = decode_e8_shared_coset_coord(static_cast<int8_t>(c), sc, true);
            if (is_canonical_zero(v4) && is_canonical_zero(v3)) ++zero_scale_ok;
        }
    }
    const bool ok = symbols == 32u && exact == 32u && d4_eq_2d3 == 32u && neg0 == 0u &&
                    zero_ok == 1u && tier_scale_ok == 32u && zero_scale_ok == 64u;
    g_digest.u64(symbols);
    g_digest.u64(d4_eq_2d3);
    g_digest.u64(neg0);
    g_digest.u64(tier_scale_ok);
    g_digest.u64(zero_scale_ok);
    char detail[200];
    std::snprintf(detail, sizeof(detail),
                  "symbols=%u exact=%u d4_eq_2d3=%u neg0=%u zero_scale=%u tier2x=%u",
                  symbols, exact, d4_eq_2d3, neg0, zero_scale_ok, tier_scale_ok);
    report("e8_coset_decode_32", ok, detail);
}

// ---------------------------------------------------------------------------
// 3. Bounded SwiGLU10.
// ---------------------------------------------------------------------------
void check_swiglu10() {
    const float gs[] = {-1.0e30f, -100.0f, -10.0f, -5.0f, -1.0f, -0.0f, 0.0f,
                        0.5f, 1.0f, 5.0f, 9.0f, 9.999f, 10.0f, 10.5f, 11.0f, 100.0f, 1.0e30f};
    const float us[] = {-1.0e30f, -100.0f, -11.0f, -10.0f, -5.0f, -1.0f, -0.0f, 0.0f,
                        0.5f, 1.0f, 5.0f, 10.0f, 11.0f, 100.0f, 1.0e30f};
    uint32_t finite = 0, bounded = 0, ref_ok = 0, neg0 = 0, total = 0;
    float max_abs = 0.0f;
    for (float g : gs) {
        for (float u : us) {
            const float out = swiglu10_exact(g, u);
            const float gc = (g > 10.0f) ? 10.0f : g;
            const float uc = (u > 10.0f) ? 10.0f : ((u < -10.0f) ? -10.0f : u);
            const double ref = (static_cast<double>(gc) /
                                (1.0 + std::exp(-static_cast<double>(gc)))) *
                               static_cast<double>(uc);
            ++total;
            if (std::isfinite(out)) ++finite;
            if (std::fabs(out) <= 100.0f) ++bounded;
            if (std::fabs(static_cast<double>(out) - ref) <=
                1.0e-6 * std::max(1.0, std::fabs(ref))) {
                ++ref_ok;
            }
            if (out == 0.0f && std::signbit(out)) ++neg0;
            max_abs = std::max(max_abs, std::fabs(out));
            g_digest.f32(out);
        }
    }
    // Exact clamp equalities.
    uint32_t clamp_ok = 0;
    const float clamp_u[] = {-10.0f, -1.0f, 1.0f, 10.0f};
    for (float u : clamp_u) {
        if (f32_bits_equal(swiglu10_exact(10.0f, u), swiglu10_exact(10.5f, u))) ++clamp_ok;
        if (f32_bits_equal(swiglu10_exact(10.0f, u), swiglu10_exact(100.0f, u))) ++clamp_ok;
        if (f32_bits_equal(swiglu10_exact(10.0f, u), swiglu10_exact(1.0e30f, u))) ++clamp_ok;
    }
    const float clamp_g[] = {-5.0f, 0.0f, 5.0f, 10.0f};
    for (float g : clamp_g) {
        if (f32_bits_equal(swiglu10_exact(g, 10.0f), swiglu10_exact(g, 10.5f))) ++clamp_ok;
        if (f32_bits_equal(swiglu10_exact(g, 10.0f), swiglu10_exact(g, 100.0f))) ++clamp_ok;
        if (f32_bits_equal(swiglu10_exact(g, -10.0f), swiglu10_exact(g, -10.5f))) ++clamp_ok;
        if (f32_bits_equal(swiglu10_exact(g, -10.0f), swiglu10_exact(g, -100.0f))) ++clamp_ok;
    }
    // Gate is upper-clamped only: g = 9 must differ from g = 10 for u = 1.
    const bool gate_not_flat = !f32_bits_equal(swiglu10_exact(9.0f, 1.0f), swiglu10_exact(10.0f, 1.0f));
    // Zero gate or zero up produces canonical +0.0 for every sign combination.
    uint32_t zero_ok = 0;
    const float zg[] = {-0.0f, 0.0f};
    const float zu[] = {-10.0f, -0.0f, 0.0f, 10.0f};
    for (float g : zg) {
        for (float u : zu) {
            if (is_canonical_zero(swiglu10_exact(g, u))) ++zero_ok;
        }
    }
    for (float g : {-1.0f, 5.0f, 10.0f}) {
        if (is_canonical_zero(swiglu10_exact(g, -0.0f))) ++zero_ok;
        if (is_canonical_zero(swiglu10_exact(g, 0.0f))) ++zero_ok;
    }
    // Monotonic non-decreasing in up for positive gate.
    uint32_t mono_ok = 0;
    const float mono_g[] = {1.0f, 5.0f, 10.0f};
    const float mono_u[] = {-10.0f, -5.0f, -1.0f, 0.0f, 1.0f, 5.0f, 10.0f};
    for (float g : mono_g) {
        float prev = swiglu10_exact(g, mono_u[0]);
        for (size_t i = 1; i < sizeof(mono_u) / sizeof(mono_u[0]); ++i) {
            const float cur = swiglu10_exact(g, mono_u[i]);
            if (cur >= prev) ++mono_ok;
            prev = cur;
        }
    }
    const bool ok = total == 255u && finite == total && bounded == total && ref_ok == total &&
                    neg0 == 0u && clamp_ok == 28u && gate_not_flat && zero_ok == 14u &&
                    mono_ok == 18u && max_abs <= 100.0f;
    g_digest.u64(total);
    g_digest.u64(ref_ok);
    g_digest.u64(clamp_ok);
    g_digest.f32(max_abs);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "cases=%u finite=%u bounded=%u ref=%u neg0=%u clamp=%u zero=%u mono=%u max_abs=%.6f",
                  total, finite, bounded, ref_ok, neg0, clamp_ok, zero_ok, mono_ok,
                  static_cast<double>(max_abs));
    report("swiglu10_bounded", ok, detail);
}

// ---------------------------------------------------------------------------
// 4. Associative CP2 / CP4 online-softmax (O, m, l) combine vs full-sequence reference.
// ---------------------------------------------------------------------------
CpOnlineSoftmaxShard make_shard(const std::vector<float>& x, const std::vector<float>& v,
                                size_t lo, size_t hi) {
    if (lo >= hi) return {0.0f, 0.0f, 0.0f};
    float m = x[lo];
    for (size_t i = lo + 1; i < hi; ++i) m = std::max(m, x[i]);
    double l = 0.0, o = 0.0;
    for (size_t i = lo; i < hi; ++i) {
        const double w = std::exp(static_cast<double>(x[i]) - static_cast<double>(m));
        l += w;
        o += static_cast<double>(v[i]) * w;
    }
    return {m, static_cast<float>(l), static_cast<float>(o)};
}

struct RefSoftmax {
    float m;
    double l;
    double o;
};

RefSoftmax full_reference(const std::vector<float>& x, const std::vector<float>& v) {
    float m = x[0];
    for (size_t i = 1; i < x.size(); ++i) m = std::max(m, x[i]);
    double l = 0.0, o = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double w = std::exp(static_cast<double>(x[i]) - static_cast<double>(m));
        l += w;
        o += static_cast<double>(v[i]) * w;
    }
    return {m, l, o};
}

bool shard_close(const CpOnlineSoftmaxShard& s, const RefSoftmax& r, double tol) {
    if (!f32_bits_equal(s.max_logit, r.m)) return false;
    const double l = static_cast<double>(s.sum_exp);
    const double o = static_cast<double>(s.weighted_out);
    if (std::fabs(l - r.l) > tol * std::max(1.0, r.l)) return false;
    if (r.l > 0.0) {
        const double got = o / l;
        const double ref = r.o / r.l;
        if (std::fabs(got - ref) > tol * std::max(1.0, std::fabs(ref))) return false;
    }
    return true;
}

bool lse_pair_close(const CpOnlineSoftmaxShard& a, const CpOnlineSoftmaxShard& b, double tol) {
    if (!f32_bits_equal(a.max_logit, b.max_logit)) return false;
    if (std::fabs(static_cast<double>(a.sum_exp) - static_cast<double>(b.sum_exp)) >
        tol * std::max(1.0, static_cast<double>(b.sum_exp))) {
        return false;
    }
    if (a.sum_exp > 0.0f && b.sum_exp > 0.0f) {
        const double oa = static_cast<double>(a.weighted_out) / static_cast<double>(a.sum_exp);
        const double ob = static_cast<double>(b.weighted_out) / static_cast<double>(b.sum_exp);
        if (std::fabs(oa - ob) > tol * std::max(1.0, std::fabs(ob))) return false;
    }
    return true;
}

void check_cp_lse_combine() {
    // Deterministic sequence generator; no host state or clock input.
    auto make_case = [](size_t n, double logit_amp, double logit_freq, double val_amp,
                        std::vector<float>& x, std::vector<float>& v) {
        x.resize(n);
        v.resize(n);
        for (size_t i = 0; i < n; ++i) {
            const double t = static_cast<double>(i);
            x[i] = static_cast<float>(logit_amp * std::sin(t * logit_freq + 0.37) +
                                      logit_amp * 0.35 * std::cos(t * 0.013 + 0.11));
            v[i] = static_cast<float>(val_amp * std::cos(t * 0.73 + 0.19) +
                                      val_amp * 0.5 * std::sin(t * 0.021));
        }
    };

    uint32_t cp2_ok = 0, cp4_ok = 0, assoc_ok = 0, comm_ok = 0, empty_ok = 0, cases = 0;
    double worst_rel = 0.0;
    const double tol = 2.0e-5;
    const size_t ns[] = {2u, 64u, 512u, 1024u};
    const double amps[] = {1.0, 8.0, 40.0};
    for (size_t n : ns) {
        for (double amp : amps) {
            std::vector<float> x, v;
            make_case(n, amp, 0.37, 2.5, x, v);
            const RefSoftmax ref = full_reference(x, v);
            ++cases;

            // CP2: two contiguous shards.
            const size_t h = n / 2;
            const CpOnlineSoftmaxShard a = make_shard(x, v, 0, h);
            const CpOnlineSoftmaxShard b = make_shard(x, v, h, n);
            const CpOnlineSoftmaxShard ab = combine_cp_shards(a, b);
            const CpOnlineSoftmaxShard ba = combine_cp_shards(b, a);
            if (shard_close(ab, ref, tol)) ++cp2_ok;
            if (lse_pair_close(ab, ba, 1.0e-6)) ++comm_ok;
            if (ref.l > 0.0) {
                const double got = static_cast<double>(ab.weighted_out) /
                                   static_cast<double>(ab.sum_exp);
                const double want = ref.o / ref.l;
                worst_rel = std::max(worst_rel,
                                     std::fabs(got - want) / std::max(1.0, std::fabs(want)));
            }
            g_digest.f32(ab.max_logit);
            g_digest.f32(ab.sum_exp);
            g_digest.f32(ab.weighted_out);

            // CP4: four contiguous shards, three parenthesizations.
            const size_t q1 = n / 4;
            const size_t q2 = n / 2;
            const size_t q3 = (3 * n) / 4;
            const CpOnlineSoftmaxShard s0 = make_shard(x, v, 0, q1);
            const CpOnlineSoftmaxShard s1 = make_shard(x, v, q1, q2);
            const CpOnlineSoftmaxShard s2 = make_shard(x, v, q2, q3);
            const CpOnlineSoftmaxShard s3 = make_shard(x, v, q3, n);
            const CpOnlineSoftmaxShard p_left =
                combine_cp_shards(combine_cp_shards(combine_cp_shards(s0, s1), s2), s3);
            const CpOnlineSoftmaxShard p_bal =
                combine_cp_shards(combine_cp_shards(s0, s1), combine_cp_shards(s2, s3));
            const CpOnlineSoftmaxShard p_right =
                combine_cp_shards(s0, combine_cp_shards(s1, combine_cp_shards(s2, s3)));
            if (shard_close(p_left, ref, tol)) ++cp4_ok;
            if (shard_close(p_bal, ref, tol)) ++cp4_ok;
            if (shard_close(p_right, ref, tol)) ++cp4_ok;
            if (lse_pair_close(p_left, p_bal, 1.0e-6) &&
                lse_pair_close(p_bal, p_right, 1.0e-6) &&
                lse_pair_close(p_left, p_right, 1.0e-6)) {
                ++assoc_ok;
            }
            g_digest.f32(p_left.max_logit);
            g_digest.f32(p_left.sum_exp);
            g_digest.f32(p_left.weighted_out);
            g_digest.f32(p_bal.sum_exp);
            g_digest.f32(p_right.sum_exp);
        }
    }
    // Extreme logits (large dynamic range, underflowing weights) must stay finite and match.
    {
        std::vector<float> x = {-1000.0f, -40.0f, -3.0f, 0.0f, 2.5f, 40.0f, 1000.0f, 999.5f};
        std::vector<float> v = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f, -6.0f, 7.0f, -8.0f};
        const RefSoftmax ref = full_reference(x, v);
        const size_t h = x.size() / 2;
        const CpOnlineSoftmaxShard ab =
            combine_cp_shards(make_shard(x, v, 0, h), make_shard(x, v, h, x.size()));
        ++cases;
        if (shard_close(ab, ref, tol)) ++cp2_ok;
        g_digest.f32(ab.max_logit);
        g_digest.f32(ab.sum_exp);
        g_digest.f32(ab.weighted_out);
    }
    // Empty-shard identities.
    {
        const CpOnlineSoftmaxShard empty{0.0f, 0.0f, 0.0f};
        const CpOnlineSoftmaxShard a{3.0f, 2.0f, 5.0f};
        const CpOnlineSoftmaxShard b{1.0f, 4.0f, 9.0f};
        const CpOnlineSoftmaxShard r1 = combine_cp_shards(empty, a);
        const CpOnlineSoftmaxShard r2 = combine_cp_shards(a, empty);
        const CpOnlineSoftmaxShard r3 = combine_cp_shards(empty, b);
        if (f32_bits_equal(r1.max_logit, a.max_logit) &&
            f32_bits_equal(r1.sum_exp, a.sum_exp) &&
            f32_bits_equal(r1.weighted_out, a.weighted_out) &&
            f32_bits_equal(r2.max_logit, a.max_logit) &&
            f32_bits_equal(r2.sum_exp, a.sum_exp) &&
            f32_bits_equal(r2.weighted_out, a.weighted_out) &&
            f32_bits_equal(r3.max_logit, b.max_logit) &&
            f32_bits_equal(r3.sum_exp, b.sum_exp) &&
            f32_bits_equal(r3.weighted_out, b.weighted_out)) {
            ++empty_ok;
        }
        g_digest.f32(r1.weighted_out);
        g_digest.f32(r3.weighted_out);
    }
    // Single-element shard combine equals the full reference exactly.
    {
        const std::vector<float> x = {-2.0f, 0.5f, 4.0f, -0.25f};
        const std::vector<float> v = {1.5f, -3.0f, 2.0f, 0.75f};
        const RefSoftmax ref = full_reference(x, v);
        CpOnlineSoftmaxShard acc = make_shard(x, v, 0, 1);
        for (size_t i = 1; i < x.size(); ++i) {
            acc = combine_cp_shards(acc, make_shard(x, v, i, i + 1));
        }
        ++cases;
        if (shard_close(acc, ref, tol)) ++cp2_ok;
        g_digest.f32(acc.sum_exp);
        g_digest.f32(acc.weighted_out);
    }
    const bool ok = cases == 14u && cp2_ok == 14u && cp4_ok == 36u && assoc_ok == 12u &&
                    comm_ok == 12u && empty_ok == 1u && worst_rel <= tol;
    g_digest.u64(cases);
    g_digest.u64(cp2_ok);
    g_digest.u64(cp4_ok);
    g_digest.u64(assoc_ok);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "cases=%u cp2_ref=%u cp4_ref=%u assoc=%u comm=%u empty=%u worst_rel=%.3e",
                  cases, cp2_ok, cp4_ok, assoc_ok, comm_ok, empty_ok, worst_rel);
    report("cp2_cp4_lse_combine", ok, detail);
}

// ---------------------------------------------------------------------------
// 5. .kvblk v3 "KVBLKV03" magic, 8,192 B superpage, 104 B header, seal/tamper.
// ---------------------------------------------------------------------------
void check_kvblk_v3_magic() {
    using namespace dsv41::stage_i_m4;
    // Engine-header magic constants: little-endian "KVBL" + "KV03" == "KVBLKV03".
    const uint64_t magic64 =
        (static_cast<uint64_t>(kKvblkV3MagicU64Hi) << 32u) |
        static_cast<uint64_t>(kKvblkV3MagicU64Lo);
    uint8_t magic_bytes[8] = {};
    std::memcpy(magic_bytes, &magic64, sizeof(magic_bytes));
    const bool engine_magic_ok = std::memcmp(magic_bytes, "KVBLKV03", 8u) == 0;

    Dsv41KvblkV3Superpage sp{};
    sp.hdr.coords_box3d.b_time = 42u;
    sp.hdr.coords_box3d.l_layer = 17u;
    sp.hdr.coords_box3d.a_stream = 3u;
    sp.hdr.coords_box3d.flags = kBox3dFlagAnchor | kBox3dFlagImmutable0444;
    for (size_t i = 0; i < sp.tokens.size(); ++i) {
        sp.tokens[i] = static_cast<int32_t>(i * 3u) - 100;
    }
    for (size_t i = 0; i < sp.c_kv_e8_rans_payload.size(); ++i) {
        sp.c_kv_e8_rans_payload[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    }
    for (size_t i = 0; i < sp.k_rope_payload_and_pad.size(); ++i) {
        sp.k_rope_payload_and_pad[i] = static_cast<uint8_t>((i * 11u + 3u) & 0xFFu);
    }
    sp.hdr.kolmogorov_innov_f32 = 0.125f;
    sp.hdr.voronoi_syndrome64 = 0x0123456789ABCDEFULL;

    seal_kvblk_v3_superpage(sp);
    const bool magic_field_ok = std::memcmp(sp.hdr.magic_version, "KVBLKV03", 8u) == 0;
    const bool magic_at_offset0 = std::memcmp(&sp, "KVBLKV03", 8u) == 0;
    const bool sealed_ok = verify_kvblk_v3_superpage(sp);
    const bool layout_ok = sizeof(Dsv41KvblkV3Superpage) == 8192u &&
                           sizeof(Dsv41KvblkV3Header) == 104u &&
                           sizeof(Box3DCoords) == 16u &&
                           kKvblkV3SuperpageBytes == 8192u &&
                           kKvblkV3BlockTokens == 64u &&
                           kKdlEstTotalL1Bytes == 15728640u &&
                           offsetof(Dsv41KvblkV3Superpage, hdr) == 0u;

    // Fail-closed tamper checks: payload byte, magic byte, NaN innovation norm.
    Dsv41KvblkV3Superpage tampered = sp;
    tampered.c_kv_e8_rans_payload[17] ^= 0x01u;
    const bool tamper_payload_rejected = !verify_kvblk_v3_superpage(tampered);
    tampered = sp;
    tampered.hdr.magic_version[7] = '4';
    const bool tamper_magic_rejected = !verify_kvblk_v3_superpage(tampered);
    tampered = sp;
    tampered.hdr.kolmogorov_innov_f32 = std::numeric_limits<float>::quiet_NaN();
    const bool nan_innov_rejected = !verify_kvblk_v3_superpage(tampered);

    const bool ok = engine_magic_ok && magic_field_ok && magic_at_offset0 && sealed_ok &&
                    layout_ok && tamper_payload_rejected && tamper_magic_rejected &&
                    nan_innov_rejected;
    g_digest.u64(magic64);
    g_digest.bytes(sp.hdr.qldpc_bb288_tag, sizeof(sp.hdr.qldpc_bb288_tag));
    g_digest.bytes(sp.hdr.mac256_words, sizeof(sp.hdr.mac256_words));
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "magic=KVBLKV03 engine=1 superpage=%zu hdr=%zu sealed=%d tamper=%d/%d/%d",
                  sizeof(Dsv41KvblkV3Superpage), sizeof(Dsv41KvblkV3Header),
                  sealed_ok ? 1 : 0, tamper_payload_rejected ? 1 : 0,
                  tamper_magic_rejected ? 1 : 0, nan_innov_rejected ? 1 : 0);
    report("kvblk_v3_magic", ok, detail);
}

// ---------------------------------------------------------------------------
// 6. KDL EST orthogonality across B=8 slots.
// ---------------------------------------------------------------------------
void check_kdl_est_orthogonality() {
    using namespace dsv41::stage_i_m4;
    uint32_t slots = 0, valid_ok = 0, taint_rejected = 0, gate_closed_ok = 0;
    uint32_t bad_tier_rejected = 0, bad_slot_rejected = 0, projector_zero = 0;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (uint32_t s = 0; s < kMaxBatchSlots; ++s) {
        ++slots;
        Box3dBatchLease lease{};
        lease.slot_id = s;
        lease.seq_len = 4096u + s * 256u;
        lease.page_table_base = s * 16u;
        lease.kdl_est_epoch = s + 1u;
        lease.taint_proj_norm = 0.0f;
        lease.exec_gate_open = 1u;
        lease.rans_tier = 4u;
        lease.reserved_pad = 0u;
        if (verify_kdl_est_orthogonality(lease)) ++valid_ok;
        lease.rans_tier = 3u;
        if (verify_kdl_est_orthogonality(lease)) ++valid_ok;

        // Exec gate open with non-zero taint projection: P_exec * P_taint != 0 must fail closed.
        lease.rans_tier = 4u;
        lease.taint_proj_norm = 1.0e-6f;
        if (!verify_kdl_est_orthogonality(lease)) ++taint_rejected;
        lease.taint_proj_norm = -1.0f;
        if (!verify_kdl_est_orthogonality(lease)) ++taint_rejected;
        lease.taint_proj_norm = nan;
        if (!verify_kdl_est_orthogonality(lease)) ++taint_rejected;

        // Exec gate closed: taint projection is inert (no execution path).
        lease.exec_gate_open = 0u;
        lease.taint_proj_norm = 1.0e-6f;
        if (verify_kdl_est_orthogonality(lease)) ++gate_closed_ok;
        lease.taint_proj_norm = nan;
        if (verify_kdl_est_orthogonality(lease)) ++gate_closed_ok;

        // Nonzero gate encoding (2) is still "open" and must enforce the taint invariant.
        lease.exec_gate_open = 2u;
        lease.taint_proj_norm = 0.0f;
        const bool gate2_clean = verify_kdl_est_orthogonality(lease);
        lease.taint_proj_norm = 1.0f;
        const bool gate2_tainted = verify_kdl_est_orthogonality(lease);
        if (gate2_clean && !gate2_tainted) ++valid_ok;

        // Invalid tiers must fail closed.
        lease.exec_gate_open = 1u;
        lease.taint_proj_norm = 0.0f;
        for (uint8_t tier : {uint8_t(0), uint8_t(2), uint8_t(5), uint8_t(255)}) {
            lease.rans_tier = tier;
            if (!verify_kdl_est_orthogonality(lease)) ++bad_tier_rejected;
        }
        // Out-of-range slots must fail closed.
        lease.rans_tier = 4u;
        for (uint32_t bad : {kMaxBatchSlots, kMaxBatchSlots + 1u, 0xFFFFFFFFu}) {
            lease.slot_id = bad;
            if (!verify_kdl_est_orthogonality(lease)) ++bad_slot_rejected;
        }

        // Projector orthogonality: P_exec * P_taint == 0 and P_taint * P_exec == 0 on 512-D vectors.
        std::vector<double> v(512), p_t(512), p_e(512), z1(512), z2(512);
        for (size_t i = 0; i < 512; ++i) {
            const double t = static_cast<double>(i) + 1.0;
            v[i] = std::sin(t * 0.017 + static_cast<double>(s) * 0.31) * 3.0 +
                   std::cos(t * 0.053 + 0.7) * 1.5;
        }
        apply_taint_projector_512(v.data(), p_t.data());
        apply_exec_router_projector_512(p_t.data(), z1.data());
        apply_exec_router_projector_512(v.data(), p_e.data());
        apply_taint_projector_512(p_e.data(), z2.data());
        double max_z = 0.0;
        for (size_t i = 0; i < 512; ++i) {
            max_z = std::max(max_z, std::fabs(z1[i]));
            max_z = std::max(max_z, std::fabs(z2[i]));
        }
        if (max_z == 0.0) ++projector_zero;
        g_digest.u64(static_cast<uint64_t>(s));
        g_digest.f32(static_cast<float>(max_z));
    }
    const bool ok = slots == 8u && valid_ok == 24u && taint_rejected == 24u &&
                    gate_closed_ok == 16u && bad_tier_rejected == 32u &&
                    bad_slot_rejected == 24u && projector_zero == 8u;
    g_digest.u64(valid_ok);
    g_digest.u64(taint_rejected);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "slots=%u valid=%u taint_rejected=%u gate_closed=%u bad_tier=%u bad_slot=%u P_execP_taint0=%u",
                  slots, valid_ok, taint_rejected, gate_closed_ok, bad_tier_rejected,
                  bad_slot_rejected, projector_zero);
    report("kdl_est_b8_orthogonality", ok, detail);
}

// ---------------------------------------------------------------------------
// 7. Box3D lease bounds (4,096 global 256-token pages, 1,048,576 tokens, B=4..8).
// ---------------------------------------------------------------------------
constexpr uint32_t kGlobalBox3dPages = 4096u;
constexpr uint32_t kMaxContextTokens = kGlobalBox3dPages * kBox3dPageTokens;

uint32_t box3d_pages_for(uint32_t seq_len) {
    return (seq_len + kBox3dPageTokens - 1u) / kBox3dPageTokens;
}

bool box3d_lease_in_bounds(const Box3dBatchLease& l) {
    if (l.slot_id >= kMaxBatchSlots) return false;
    if (l.seq_len > kMaxContextTokens) return false;
    const uint32_t pages = box3d_pages_for(l.seq_len);
    if (pages > 0u && l.page_table_base > kGlobalBox3dPages - pages) return false;
    if (pages == 0u && l.page_table_base >= kGlobalBox3dPages) return false;
    if (l.rans_tier != 3u && l.rans_tier != 4u) return false;
    return verify_kdl_est_orthogonality(l);
}

Box3dBatchLease make_lease(uint32_t slot, uint32_t seq_len, uint32_t base, uint8_t tier) {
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

void check_box3d_lease_bounds() {
    const bool constants_ok = kBox3dPageTokens == 256u && kMaxBatchSlots == 8u &&
                              kGlobalBox3dPages == 4096u && kMaxContextTokens == 1048576u;
    uint32_t valid_cases = 0, invalid_cases = 0;
    // Valid boundary leases.
    for (uint32_t s = 0; s < kMaxBatchSlots; ++s) {
        if (box3d_lease_in_bounds(make_lease(s, 1u, 0u, 4u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 255u, 0u, 3u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 256u, 0u, 4u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 257u, 0u, 3u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 4096u, 4080u, 4u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 1048576u, 0u, 4u))) ++valid_cases;
        if (box3d_lease_in_bounds(make_lease(s, 0u, 4095u, 4u))) ++valid_cases;
    }
    // Invalid boundary leases: slot, seq_len, page overflow, tier, taint.
    for (uint32_t s = 0; s < kMaxBatchSlots; ++s) {
        if (!box3d_lease_in_bounds(make_lease(8u + s, 256u, 0u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 1048577u, 0u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 1048576u, 1u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 512u, 4095u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 256u, 4096u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 0u, 4096u, 4u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 256u, 0u, 2u))) ++invalid_cases;
        if (!box3d_lease_in_bounds(make_lease(s, 256u, 0u, 5u))) ++invalid_cases;
        Box3dBatchLease tainted = make_lease(s, 256u, 0u, 4u);
        tainted.taint_proj_norm = 1.0e-6f;
        if (!box3d_lease_in_bounds(tainted)) ++invalid_cases;
    }
    // B = 4..8 disjoint leases covering all 4,096 pages with 0 cross-slot overlaps.
    uint32_t batch_ok = 0, overlap_free = 0, total_pages_ok = 0;
    for (uint32_t B = 4u; B <= 8u; ++B) {
        std::vector<Box3dBatchLease> leases;
        std::vector<uint32_t> pages;
        uint32_t base = 0u;
        bool all_valid = true;
        for (uint32_t s = 0; s < B; ++s) {
            const uint32_t p = kGlobalBox3dPages / B + (s < (kGlobalBox3dPages % B) ? 1u : 0u);
            const uint32_t seq_len = p * kBox3dPageTokens;
            Box3dBatchLease l = make_lease(s, seq_len, base, (s % 2u == 0u) ? 4u : 3u);
            if (!box3d_lease_in_bounds(l)) all_valid = false;
            leases.push_back(l);
            pages.push_back(p);
            base += p;
        }
        if (all_valid && base == kGlobalBox3dPages) ++batch_ok;
        // Pairwise interval disjointness.
        bool disjoint = true;
        for (size_t i = 0; i < leases.size(); ++i) {
            const uint32_t ai = leases[i].page_table_base;
            const uint32_t bi = ai + pages[i];
            for (size_t j = i + 1; j < leases.size(); ++j) {
                const uint32_t aj = leases[j].page_table_base;
                const uint32_t bj = aj + pages[j];
                if (ai < bj && aj < bi) disjoint = false;
            }
        }
        if (disjoint) ++overlap_free;
        uint32_t sum = 0u;
        for (uint32_t p : pages) sum += p;
        if (sum == kGlobalBox3dPages) ++total_pages_ok;
        g_digest.u64(B);
        g_digest.u64(base);
        g_digest.u64(sum);
    }
    const bool ok = constants_ok && valid_cases == 56u && invalid_cases == 72u &&
                    batch_ok == 5u && overlap_free == 5u && total_pages_ok == 5u;
    g_digest.u64(valid_cases);
    g_digest.u64(invalid_cases);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "pages=%u tokens=%u valid=%u invalid=%u B4..8=%u disjoint=%u cover4096=%u",
                  kGlobalBox3dPages, kMaxContextTokens, valid_cases, invalid_cases,
                  batch_ok, overlap_free, total_pages_ok);
    report("box3d_lease_bounds", ok, detail);
}

// ---------------------------------------------------------------------------
// 8. kCudaWarp32x2SmemBytes == 4608 and Wave 13 contract constants.
// ---------------------------------------------------------------------------
void check_wave13_contract() {
    using namespace bespoke::stage_i_m5;
    const bool smem_ok = kCudaWarp32x2SmemBytes == 4608u;
    const bool kv_ok = kKvblkV3SuperpageBytes == 8192u;
    const bool est_ok = kKdlEstP150aL1Bytes == 15728640u;
    const bool fips_ok = kFips205SealBytes == 29792u;
    const bool card_ok = kReadmeMinBytesGate == 48000u;
    const bool engram_ok = kDsv41EngramHiFi8GiB == 103.26 &&
                           (188.83 - kDsv41EngramHiFi8GiB) > 85.56 &&
                           (188.83 - kDsv41EngramHiFi8GiB) < 85.58;
    const bool bpw_ok = kDsv41E8Rans4EffectiveBpw == 4.204927 &&
                        kDsv41E8Rans3EffectiveBpw == 3.117710;
    const bool rans_ok = kRansLowerBound == (1u << 23);
    const bool ok = smem_ok && kv_ok && est_ok && fips_ok && card_ok && engram_ok &&
                    bpw_ok && rans_ok;
    g_digest.u64(kCudaWarp32x2SmemBytes);
    g_digest.u64(kFips205SealBytes);
    g_digest.u64(kReadmeMinBytesGate);
    g_digest.f32(static_cast<float>(kDsv41EngramHiFi8GiB));
    g_digest.f32(static_cast<float>(kDsv41E8Rans4EffectiveBpw));
    g_digest.f32(static_cast<float>(kDsv41E8Rans3EffectiveBpw));
    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "smem=%u kvblk=%u est=%u fips=%u card=%u engram=%.2fGiB bpw=%.6f/%.6f",
                  kCudaWarp32x2SmemBytes, kKvblkV3SuperpageBytes, kKdlEstP150aL1Bytes,
                  kFips205SealBytes, kReadmeMinBytesGate, kDsv41EngramHiFi8GiB,
                  kDsv41E8Rans4EffectiveBpw, kDsv41E8Rans3EffectiveBpw);
    report("wave13_contract_constants", ok, detail);
}

// ---------------------------------------------------------------------------
// 9. pread_evict_spark_uma_chunk helper on a real temporary file (64 MiB chunk).
// ---------------------------------------------------------------------------
bool write_all(int fd, const uint8_t* p, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

void check_spark_uma_pread() {
    const size_t kChunk = 64ull * 1024ull * 1024ull;  // 64 MiB DGX Spark UMA chunk
    char tmpl[] = "/tmp/cw32_uma_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    bool full_ok = false, offset_ok = false, zero_ok = false, eof_ok = false, short_ok = false;
    uint64_t digest = 0;
    if (fd >= 0) {
        std::vector<uint8_t> src(kChunk);
        for (size_t i = 0; i < kChunk; ++i) {
            src[i] = static_cast<uint8_t>((i * 131u + 17u + (i >> 8u)) & 0xFFu);
        }
        const bool wrote = write_all(fd, src.data(), kChunk);
        std::vector<uint8_t> dst(kChunk, 0);
        const bool read_full = wrote && pread_evict_spark_uma_chunk(fd, dst.data(), kChunk, 0);
        full_ok = read_full && (std::memcmp(src.data(), dst.data(), kChunk) == 0);
        digest = fnv1a64_bytes(dst.data(), dst.size());

        // Non-zero offset read of a smaller slice.
        std::vector<uint8_t> slice(65536, 0);
        const bool read_slice = wrote &&
                                pread_evict_spark_uma_chunk(fd, slice.data(), slice.size(),
                                                            static_cast<off_t>(4096));
        offset_ok = read_slice &&
                    (std::memcmp(src.data() + 4096, slice.data(), slice.size()) == 0);

        // Zero-length chunk is a no-op success.
        uint8_t dummy = 0xABu;
        zero_ok = pread_evict_spark_uma_chunk(fd, &dummy, 0, 0) && dummy == 0xABu;

        // Reading at or past EOF must return false (fail closed on short read).
        std::vector<uint8_t> tail(1024, 0);
        eof_ok = !pread_evict_spark_uma_chunk(fd, tail.data(), tail.size(),
                                              static_cast<off_t>(kChunk));
        short_ok = !pread_evict_spark_uma_chunk(fd, tail.data(), tail.size(),
                                                static_cast<off_t>(kChunk - 512));
        ::close(fd);
        ::unlink(tmpl);
    }
    const bool ok = fd >= 0 && full_ok && offset_ok && zero_ok && eof_ok && short_ok &&
                    digest != 0u;
    g_digest.u64(digest);
    g_digest.u64(kChunk);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "chunk=%zuMiB full=%d offset=%d zero=%d eof_reject=%d short_reject=%d fnv=0x%016llx",
                  kChunk / (1024u * 1024u), full_ok ? 1 : 0, offset_ok ? 1 : 0,
                  zero_ok ? 1 : 0, eof_ok ? 1 : 0, short_ok ? 1 : 0,
                  static_cast<unsigned long long>(digest));
    report("spark_uma_pread_64mib", ok, detail);
}

}  // namespace

int main() {
    std::printf("=== WAVE 13 STAGE I-M5 CUDA WARP32 2x E8-RANS{4,3} PURE-C++17 HOST VERIFICATION ===\n");
    std::printf("scope: host C++17 only; nvcc/cuobjdump absent on this host; PTX/SASS STACK:0 LOCAL:0 deferred to CUDA 13.0 host\n");

    check_lane_bijection();
    check_e8_coset_decode();
    check_swiglu10();
    check_cp_lse_combine();
    check_kvblk_v3_magic();
    check_kdl_est_orthogonality();
    check_box3d_lease_bounds();
    check_wave13_contract();
    check_spark_uma_pread();

    std::printf("FNV1A64_PARITY_DIGEST: 0x%016llx\n",
                static_cast<unsigned long long>(g_digest.h));
    std::printf("FAILURES: %d\n", g_failures);
    std::printf("STATUS: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
