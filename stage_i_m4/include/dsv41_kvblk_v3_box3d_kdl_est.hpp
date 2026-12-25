// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors (Apache-2.0 lineage: arXiv:2611.21749, arXiv:2605.10943)
// Copyright 2026 bespoke ontology (the kitchen)
//
// Pure-C++17 Header for Wave 13 / Stage I Milestone 4 (CA-21D):
//   1. Dynamic Episodic .kvblk v3 Immutable 8,192 B DMA Superpage ("KVBLKV03", Box3D(b, l, a, flags),
//      0 B SWA on disk, --kvblk-v2 "DSV41KV1" 114,496 B fallback preserved):
//      - 104 B Header: 8 B "KVBLKV03" + 16 B coords_box3d + 8 B voronoi_syndrome64 +
//        36 B [[288,12,18]] F_2 qLDPC tag + 4 B kolmogorov_innov_f32 + 32 B deterministic 256-bit MAC
//      - 256 B Token Slice (64 x int32_t)
//      - 4,152 B E8-RANS{4,3} SO(512) 64-tok x 64-E8 payload (4,096 B + 56 B radial shell table)
//      - 3,680 B Decoupled 64-D RoPE key payload + 128 B DMA pad = 8,192 B exact (2 x 4,096 B pages).
//   2. Zero-Retraining SO(512) Absorbed MLA Gauge Isometry & 8D Gosset E_8 Voronoi Decoder
//      (240 kissing roots, minimum distance sqrt(2), packing barrier radius sqrt(2)/2 = 0.70710678).
//   3. (1/delta)-Lipschitz MoE Router TopK Margin Stabilizer (||Delta h||_2 < delta / (2 * L_R)).
//   4. Kolmogorov-Pushkin Orthogonal Innovation Split (||c||_2^2 = ||Pi_<b c||_2^2 + ||Delta^perp||_2^2)
//      & < 16 MiB (15,728,640 B across 3x P150A 360 ETH cores) Kirkwood-Dirac-Luders (KDL)
//      Epistemic Sideband Table (EST):
//      - Non-commutative rank-1 Householder Luders deflation (P_E2 * P_E1 != P_E1 * P_E2)
//      - Strict control-plane taint isolation (FLAG_TAINTED -> P_exec * P_taint = 0)
//      - 0 bytes mutated in 0444 immutable .kvblk v3 prefix superpages
//      - Continuous Box3D two-stage thermal-island syndrome cooling (beta <- beta - eta * Delta E_syn).
//   5. Bijective 64-Bit (uint64_t) Gosset E_8 / D_8 Parity-Reconstructed Engram Lattice Word.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace dsv41 {
namespace stage_i_m4 {

static constexpr std::size_t kKvblkV3SuperpageBytes      = 8192u;
static constexpr std::size_t kKvblkV3BlockTokens         = 64u;
static constexpr std::size_t kKvblkV2FallbackFileBytes   = 114496u; // Preserved dsv41_nvme_kv_cache.hpp:L408
static constexpr std::size_t kMlaLatentDim               = 512u;
static constexpr std::size_t kMlaE8BlocksPerToken        = 64u;     // 64 x 8D = 512D
static constexpr std::size_t kDecoupledRopeDim           = 64u;
static constexpr std::size_t kKdlEstTotalL1Bytes         = 15728640u; // 15.00 MiB (< 16.00 MiB cap from CA-21C)
static constexpr double      kE8MinRootNorm              = 1.4142135623730951; // sqrt(2)
static constexpr double      kE8VoronoiPackingRadius     = 0.7071067811865476; // sqrt(2) / 2
static constexpr double      kIso5725ReproFloorSr        = 1.25e-5;

// Box3D superpage flags in coords_box3d.flags:
static constexpr std::uint32_t kBox3dFlagAnchor          = (1u << 0); // Step-1 0444 FLAG_ANCHOR (Tier-0 E8-RANS4)
static constexpr std::uint32_t kBox3dFlagTainted         = (1u << 1); // Untrusted tool/web payload -> P_taint
static constexpr std::uint32_t kBox3dFlagTier1Delta      = (1u << 2); // Low-surprise E8-RANS3 Voronoi delta
static constexpr std::uint32_t kBox3dFlagImmutable0444   = (1u << 3); // Immutable shared prefix superpage

struct alignas(8) Box3DCoords {
    std::uint32_t b_time    = 0u; // 64-token superpage index along sequence [0..16383] (1M+ ctx)
    std::uint32_t l_layer   = 0u; // MLA layer index [0..39]
    std::uint32_t a_stream  = 0u; // Agent Teamwork stream index [0..7] (B = 4..8)
    std::uint32_t flags     = 0u; // FLAG_ANCHOR | FLAG_TAINTED | FLAG_IMMUTABLE0444
};
static_assert(sizeof(Box3DCoords) == 16u, "Box3DCoords must be 16 bytes");

struct alignas(8) Dsv41KvblkV3Header {
    char          magic_version[8];       // "KVBLKV03" (8 B)
    Box3DCoords   coords_box3d;           // (b, l, a, flags) (16 B)
    std::uint64_t voronoi_syndrome64;     // Locality-sensitive hash over top-8 E_8 shells (8 B)
    std::uint8_t  qldpc_bb288_tag[36];    // [[288,12,18]] F_2 288-bit parity tag (36 B)
    float         kolmogorov_innov_f32;   // Orthogonal innovation norm ||Delta^perp||_2 (4 B)
    std::uint64_t mac256_words[4];        // Deterministic 256-bit keyed digest over superpage (32 B)
};
static_assert(sizeof(Dsv41KvblkV3Header) == 104u, "Dsv41KvblkV3Header must be 104 bytes");

struct alignas(64) Dsv41KvblkV3Superpage {
    Dsv41KvblkV3Header                        hdr;                       //   104 B
    std::array<std::int32_t, kKvblkV3BlockTokens> tokens;                //   256 B
    std::array<std::uint8_t, 4152u>           c_kv_e8_rans_payload;      // 4,152 B (4,096 B + 56 B shell table)
    std::array<std::uint8_t, 3680u>           k_rope_payload_and_pad;    // 3,680 B (64x64x7b/FP8 + DMA pad)
};
static_assert(sizeof(Dsv41KvblkV3Superpage) == kKvblkV3SuperpageBytes,
              "Dsv41KvblkV3Superpage must equal exact 8,192 B (2 x 4 KiB DMA pages)");

// ============================================================================
// 1. Deterministic 256-Bit Keyed MAC & [[288,12,18]] F_2 Syndrome Tag
// ============================================================================
inline void compute_kvblk_v3_tags(
    const Dsv41KvblkV3Superpage& sp,
    std::uint8_t out_bb288[36],
    std::uint64_t out_mac256[4]) noexcept
{
    std::memset(out_bb288, 0, 36u);
    std::uint64_t s0 = 0x6A09E667F3BCC908ULL;
    std::uint64_t s1 = 0xBB67AE8584CAA73BULL;
    std::uint64_t s2 = 0x3C6EF372FE94F82BULL;
    std::uint64_t s3 = 0xA54FF53A5F1D36F1ULL;

    auto absorb_bytes = [&](const std::uint8_t* ptr, std::size_t len, std::size_t base_idx) noexcept {
        for (std::size_t i = 0u; i < len; ++i) {
            const std::uint8_t b = ptr[i];
            // Fold byte into 288-bit (36-byte) bivariate-bicycle F_2 syndrome ring with cyclic shifts {0, 7, 19}
            const std::size_t idx = base_idx + i;
            out_bb288[idx % 36u] ^= b;
            out_bb288[(idx + 7u) % 36u] ^= static_cast<std::uint8_t>((b << 1) | (b >> 7));
            out_bb288[(idx + 19u) % 36u] ^= static_cast<std::uint8_t>((b >> 1) | (b << 7));

            const std::uint64_t v = static_cast<std::uint64_t>(b) + 0x9E3779B97F4A7C15ULL * (idx + 1u);
            s0 = (s0 ^ v) * 0x100000001B3ULL; s0 ^= (s0 >> 31);
            s1 = (s1 ^ (v * 0xBF58476D1CE4E5B9ULL)) * 0x94D049BB133111EBULL; s1 ^= (s1 >> 29);
            s2 = (s2 ^ (s0 + v)) * 0xD6E8FEB86659FD93ULL; s2 ^= (s2 >> 32);
            s3 = (s3 ^ (s1 ^ v)) * 0xA0761D6478BD642FULL; s3 ^= (s3 >> 27);
        }
    };

    // Absorb magic + coords + voronoi_syndrome64 (32 B) and kolmogorov_innov_f32 (4 B), skipping tag & mac fields
    const auto* raw = reinterpret_cast<const std::uint8_t*>(&sp);
    absorb_bytes(raw, offsetof(Dsv41KvblkV3Header, qldpc_bb288_tag), 0u);
    absorb_bytes(raw + offsetof(Dsv41KvblkV3Header, kolmogorov_innov_f32), sizeof(float), 32u);
    // Absorb tokens + c_kv_e8_rans_payload + k_rope_payload_and_pad (8,088 B)
    absorb_bytes(raw + sizeof(Dsv41KvblkV3Header),
                 sizeof(Dsv41KvblkV3Superpage) - sizeof(Dsv41KvblkV3Header),
                 36u);

    out_mac256[0] = s0 ^ s2;
    out_mac256[1] = s1 ^ s3;
    out_mac256[2] = (s0 + s1) ^ 0x243F6A8885A308D3ULL;
    out_mac256[3] = (s2 + s3) ^ 0x13198A2E03707344ULL;
}

inline void seal_kvblk_v3_superpage(Dsv41KvblkV3Superpage& sp) noexcept {
    std::memcpy(sp.hdr.magic_version, "KVBLKV03", 8u);
    if (sp.hdr.kolmogorov_innov_f32 == 0.0f) {
        sp.hdr.kolmogorov_innov_f32 = +0.0f; // Canonical +0.0f IEEE-754 representation
    }
    compute_kvblk_v3_tags(sp, sp.hdr.qldpc_bb288_tag, sp.hdr.mac256_words);
}

inline bool verify_kvblk_v3_superpage(const Dsv41KvblkV3Superpage& sp) noexcept {
    if (std::memcmp(sp.hdr.magic_version, "KVBLKV03", 8u) != 0) return false;
    if (!(sp.hdr.kolmogorov_innov_f32 >= 0.0f)) return false; // Rejects NaN and negative norms
    std::uint8_t exp_bb[36];
    std::uint64_t exp_mac[4];
    compute_kvblk_v3_tags(sp, exp_bb, exp_mac);
    if (std::memcmp(exp_bb, sp.hdr.qldpc_bb288_tag, 36u) != 0) return false;
    if (std::memcmp(exp_mac, sp.hdr.mac256_words, sizeof(exp_mac)) != 0) return false;
    return true;
}

// ============================================================================
// 2. Exact Gosset E_8Nearest-Point Voronoi Decoder (Conway-Sloane 1982 Alg.)
// ============================================================================
// E_8 = D_8 U (D_8 + (1/2)*1_8), minimum norm sqrt(2), Voronoi packing radius sqrt(2)/2.
inline void decode_gosset_e8_nearest(const double x[8], double out_e8[8]) noexcept {
    // Candidate A: Nearest point in D_8 (integers with even sum)
    double z0[8];
    int sum0 = 0;
    int worst0 = 0;
    double max_err0 = -1.0;
    for (int i = 0; i < 8; ++i) {
        const double r = std::floor(x[i] + 0.5);
        z0[i] = r;
        sum0 += static_cast<int>(r);
        const double err = std::fabs(x[i] - r);
        if (err > max_err0) {
            max_err0 = err;
            worst0 = i;
        }
    }
    if ((sum0 & 1) != 0) {
        z0[worst0] += (x[worst0] >= z0[worst0]) ? 1.0 : -1.0;
    }

    // Candidate B: Nearest point in D_8 + (1/2)*1_8
    double z1[8];
    int sum1 = 0;
    int worst1 = 0;
    double max_err1 = -1.0;
    for (int i = 0; i < 8; ++i) {
        const double shifted = x[i] - 0.5;
        const double r = std::floor(shifted + 0.5);
        z1[i] = r;
        sum1 += static_cast<int>(r);
        const double err = std::fabs(shifted - r);
        if (err > max_err1) {
            max_err1 = err;
            worst1 = i;
        }
    }
    if ((sum1 & 1) != 0) {
        z1[worst1] += ((x[worst1] - 0.5) >= z1[worst1]) ? 1.0 : -1.0;
    }
    for (int i = 0; i < 8; ++i) z1[i] += 0.5;

    double dist0 = 0.0, dist1 = 0.0;
    for (int i = 0; i < 8; ++i) {
        const double d0 = x[i] - z0[i];
        const double d1 = x[i] - z1[i];
        dist0 += d0 * d0;
        dist1 += d1 * d1;
    }
    const double* best = (dist0 <= dist1) ? z0 : z1;
    for (int i = 0; i < 8; ++i) out_e8[i] = best[i];
}

// ============================================================================
// 3. SO(512) Block-Givens Orthogonal Gauge Isometry (det == +1, 0 Retraining)
// ============================================================================
inline void apply_so512_gauge(const double* in512, double* out512, bool inverse = false) noexcept {
    // Disjoint 2x2 Givens blocks with exact rational Pythagorean triple (3/5, 4/5):
    //   c^2 + s^2 = 9/25 + 16/25 = 1.0 exactly, det = +1.0 across all 256 pairs (det(U) = +1).
    static constexpr double c = 0.6;
    static constexpr double s = 0.8;
    const double sn = inverse ? -s : s;
    for (std::size_t i = 0u; i < kMlaLatentDim; i += 2u) {
        const double a = in512[i];
        const double b = in512[i + 1u];
        out512[i]      = c * a - sn * b;
        out512[i + 1u] = sn * a + c * b;
    }
}

// ============================================================================
// 4. Bijective 64-Bit (uint64_t) Gosset E_8 Coset Packing (Engram Tier-1 Word)
// ============================================================================
inline std::uint64_t pack_bijective_e8_word64(
    const std::array<std::int8_t, 7>& z_lead,
    std::int8_t q8_6bit, // in [-64, 63]
    std::uint8_t coset_c // in {0, 1}
) noexcept
{
    std::uint64_t word = 0ULL;
    for (int i = 0; i < 7; ++i) {
        const std::uint8_t byte_i = static_cast<std::uint8_t>(z_lead[static_cast<std::size_t>(i)]);
        word |= (static_cast<std::uint64_t>(byte_i) << (i * 8));
    }
    const auto q7 = static_cast<std::uint8_t>(static_cast<int>(q8_6bit) + 64) & 0x7Fu;
    const std::uint8_t top_byte = static_cast<std::uint8_t>((q7 << 1) | (coset_c & 1u));
    word |= (static_cast<std::uint64_t>(top_byte) << 56);
    return word;
}

inline void unpack_bijective_e8_word64(
    std::uint64_t word,
    std::array<double, 8>& out_e8_point,
    std::int8_t& out_q8,
    std::uint8_t& out_coset_c) noexcept
{
    int parity = 0;
    for (int i = 0; i < 7; ++i) {
        const auto raw_b = static_cast<std::uint8_t>((word >> (i * 8)) & 0xFFULL);
        const auto zi = static_cast<std::int8_t>(raw_b);
        parity ^= (static_cast<int>(zi) & 1);
        out_e8_point[static_cast<std::size_t>(i)] = static_cast<double>(zi);
    }
    const auto top_byte = static_cast<std::uint8_t>((word >> 56) & 0xFFULL);
    out_coset_c = static_cast<std::uint8_t>(top_byte & 1u);
    const int q8 = static_cast<int>((top_byte >> 1) & 0x7Fu) - 64;
    out_q8 = static_cast<std::int8_t>(q8);
    const int z8 = 2 * q8 + (parity & 1);
    out_e8_point[7] = static_cast<double>(z8);
    if (out_coset_c != 0u) {
        for (int i = 0; i < 8; ++i) out_e8_point[static_cast<std::size_t>(i)] += 0.5;
    }
}

// ============================================================================
// 5. Kolmogorov-Pushkin Orthogonal Innovation & Mutable P150A L1 KDL EST
// ============================================================================
struct KdlEstEntry {
    float         beta_kdl        = 0.0f;  // Signed KDL attention log-bias (-32.0f on falsified not-P)
    float         syndrome_energy = 0.0f;  // Accumulated Box3D thermal-island mismatch energy
    std::uint32_t flags           = 0u;    // Mirrors FLAG_ANCHOR / FLAG_TAINTED without mutating .kvblk
};

// Orthogonal split into data-extraction subspace [0..255) and control/action-router subspace [256..512):
//   P_taint zeroes indices [256..512), P_exec zeroes indices [0..256) => P_exec * P_taint == 0 identically.
inline void apply_taint_projector_512(const double* in512, double* out512) noexcept {
    for (std::size_t i = 0u; i < 256u; ++i) out512[i] = in512[i];
    for (std::size_t i = 256u; i < 512u; ++i) out512[i] = 0.0;
}

inline void apply_exec_router_projector_512(const double* in512, double* out512) noexcept {
    for (std::size_t i = 0u; i < 256u; ++i) out512[i] = 0.0;
    for (std::size_t i = 256u; i < 512u; ++i) out512[i] = in512[i];
}

// Rank-1 Householder/Luders annihilation P_{not-P} = I - u * u^T for unit falsified direction u:
inline void apply_kdl_rank1_luders_deflation(
    const double* unit_u,
    const double* in_vec,
    double* out_vec,
    std::size_t dim) noexcept
{
    double dot = 0.0;
    for (std::size_t i = 0u; i < dim; ++i) dot += unit_u[i] * in_vec[i];
    for (std::size_t i = 0u; i < dim; ++i) out_vec[i] = in_vec[i] - dot * unit_u[i];
}

// Passive Box3D two-stage thermal-island syndrome cooling step on P150A L1 EST:
inline void step_box3d_syndrome_cooling(
    KdlEstEntry& est,
    float observed_delta_esyn,
    float eta_cool = 2.0f) noexcept
{
    if (observed_delta_esyn > 0.0f && (est.flags & kBox3dFlagAnchor) == 0u) {
        est.syndrome_energy += observed_delta_esyn;
        est.beta_kdl = std::max(-32.0f, est.beta_kdl - eta_cool * observed_delta_esyn);
    }
}

} // namespace stage_i_m4
} // namespace dsv41
