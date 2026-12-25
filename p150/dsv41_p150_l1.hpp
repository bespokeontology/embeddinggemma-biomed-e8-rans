// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wave 11: Exact Tensix L1 & GDDR6 Geometry Contract for 3x Tenstorrent Blackhole P150A
// Unified 1x3 FABRIC_1D_RING TP3 (I_shard = 768, 0.00% zero-padding, H = 5120, 100% WHT128-HLUT4).
// Per-shard bytes/card: 3 projs x 240 superblocks x 8,448 B = 6,082,560 B (5.80078125 MiB).
// Total GDDR6 per card: 40 layers x 130 experts x 6,082,560 B = 31,629,312,000 B (29.457 GiB, 2.54 GiB free).
// Tensix L1 residency: 11 hot shards/card (191.43 MiB) + slots <= 12 L1 partials (126.57 MiB) + 4.74 MiB ctrl/LUT
//                      = 322.74 MiB aggregate L1 (107.58 MiB/card); 12-shard ceiling = 340.14 MiB aggregate L1
//                      (113.38 MiB/card, 19,392 B bank0 headroom; zero allocator.cpp overflow).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// Wave 13 / Stage I-M4 (CA-21D): bind the Stage I-M3 (CA-21C) 15.00 MiB P150A L1 KDL EST reserve
// to the live pure-C++ KdlEstEntry table + Box3D thermal-island cleaner. No TT-Metalium headers are
// pulled in here, so this header stays usable by host-side unit tests and the TT-Metal worker alike.
#include "dsv41_kdl_est_sync.hpp"

namespace dsv41 {

inline constexpr uint32_t kP150L1CoreRawBytes           = 1'572'864u;
inline constexpr uint32_t kP150L1FirmwareGuardBytes     = 73'728u;
inline constexpr uint32_t kP150L1CoreUsableBytes        = 1'499'136u;
inline constexpr uint32_t kP150L1Fabric1DReserveBytes   = 37'888u;
inline constexpr uint32_t kP150L1SmallSizeBytes         = 2'048u;
inline constexpr uint32_t kP150L1Fabric1DBankBytes      = 1'459'200u;
inline constexpr uint32_t kP150L1CoresPerCard           = 110u;      // Blackhole P150A WORKER col dispatch: 11x10 = 110 Tensix cores/card (330 total)
inline constexpr uint32_t kP150L1CbGuardPerCore         = 286'720u;  // 280 KiB/core (covers num_sb <= 3 HLUT4 CBs + finish)
inline constexpr uint32_t kP150L1RuntimeOverheadBytes   = 32'768u;

inline constexpr uint32_t kP150Hlut4PageBytes           = 8'448u;
inline constexpr uint32_t kP150Hlut4PageWords           = kP150Hlut4PageBytes / 4u;  // 2,112 UINT32
inline constexpr uint32_t kP150Tp3InterShard            = 768u;
inline constexpr uint32_t kP150Tp3Nt4Gu                 = 6u;     // 768 / 128
inline constexpr uint32_t kP150Tp3Kt4Gu                 = 40u;    // 5120 / 128
inline constexpr uint32_t kP150Tp3SbPerProj             = kP150Tp3Nt4Gu * kP150Tp3Kt4Gu;  // 240 superblocks
inline constexpr uint64_t kP150HotShardBytes            = 3ULL * kP150Tp3SbPerProj * kP150Hlut4PageBytes; // 6,082,560 B
inline constexpr uint64_t kP150Gddr6ExpertBytesPerCard  = 40ULL * 130ULL * kP150HotShardBytes;            // 29.457 GiB
inline constexpr uint64_t kP150Gddr6CapBytesPerCard     = 31ULL * 1024ULL * 1024ULL * 1024ULL;

static_assert(kP150Tp3SbPerProj == 240u, "TP3 projection must be 240 superblocks (6x40)");
static_assert(kP150HotShardBytes == 6'082'560ULL, "TP3 HLUT4 shard/card must be 6,082,560 B (5.80078125 MiB)");
static_assert(kP150Gddr6ExpertBytesPerCard <= kP150Gddr6CapBytesPerCard,
              "40L x 130 HLUT4 TP3 experts (29.46 GiB/card) must fit 31 GiB P150A GDDR6");

inline constexpr uint32_t kP150MinHotShards             = 1u;
inline constexpr uint32_t kP150DecodeL1PartialsMaxSlots = 6u;   // 6-slot L1 decode partials (covers >99% decode, frees 139 KiB/core -> 11 hot shards!)
inline constexpr uint32_t kP150DefaultHotShards         = 12u;  // 208.83 MiB hot + L1 partials + ctrl
inline constexpr uint32_t kP150Wave84DefaultHotShards   = 12u;
inline constexpr uint32_t kP150MaxHotL1Shards           = 12u;

inline constexpr uint64_t p150_bank0_pages(uint64_t pages) noexcept {
    return (pages + uint64_t(kP150L1CoresPerCard) - 1ULL) / uint64_t(kP150L1CoresPerCard);
}

inline constexpr uint64_t p150_bank0_l1_bytes(uint32_t hot_shards) noexcept {
    const uint64_t hot_b0 = 3ULL * p150_bank0_pages(uint64_t(hot_shards) * kP150Tp3SbPerProj) * kP150Hlut4PageBytes;
    const uint64_t dec_partials_b0 =
        2ULL * p150_bank0_pages(18ULL * uint64_t(kP150DecodeL1PartialsMaxSlots) * 24ULL) * 4096ULL; // gate + up L1 partials (down aliases gate)
    const uint64_t ctrl_b0 =
        p150_bank0_pages(1ULL) * 1344ULL +       // slot_ids
        p150_bank0_pages(40ULL) * 512ULL +       // l1_slot_lut [1, 40, 256] U16
        2ULL * p150_bank0_pages(160ULL) * 2048ULL + // x_decode + optional x_decode_src [1, 1, 32, 5120] BF16
        p150_bank0_pages(64ULL) * 4096ULL +      // weights_decode64
        p150_bank0_pages(24ULL * 24ULL) * 2048ULL + // z_rot_bf16
        p150_bank0_pages(160ULL) * 4096ULL +     // combined_f32 [1, 1, 32, 5120] FP32
        2ULL * p150_bank0_pages(160ULL) * 2048ULL;  // combined_bf16 + finish_decode[0]
    return hot_b0 + dec_partials_b0 + ctrl_b0 + uint64_t(kP150L1CbGuardPerCore) + uint64_t(kP150L1RuntimeOverheadBytes);
}

inline constexpr bool p150_hot_shards_fit(uint32_t hot_shards) noexcept {
    return hot_shards >= kP150MinHotShards &&
           hot_shards <= kP150MaxHotL1Shards &&
           p150_bank0_l1_bytes(hot_shards) <= uint64_t(kP150L1Fabric1DBankBytes);
}

static_assert(p150_hot_shards_fit(kP150DefaultHotShards),
              "12 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must fit 1,459,200 B FABRIC_1D L1 bank");
static_assert(p150_hot_shards_fit(kP150MaxHotL1Shards),
              "12 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must fit 1,459,200 B FABRIC_1D L1 bank");
static_assert(not p150_hot_shards_fit(13u),
              "13 hot TP3 WHT128-HLUT4 shards/card + 40.50 MiB L1 decode partials must exceed 1,459,200 B L1 safety ceiling");

// Wave 12 / Stage H2 Milestone 3: 100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 + Inline Outliers + Rank-24 Geometry
// Self-contained 10,752 B/superblock page (168 x 64 B NOC aligned = 2,688 UINT32):
//   [0..8191]    8,192 B : 2 x 4096 B face-ordered uint32 nib4 tiles (u4 = clamp(q, -8, +7) + 8)
//   [8192..8447]   256 B : 4 K-tiles x 64 B coset bits (1 bit / 8-elem E8 block)
//   [8448..9471] 1,024 B : 4 K-tiles x 128 N-rows BF16 pre-multiplied sf = (scales_u8 / 255) * row_max
//   [9472..9727]   256 B : 128 K-cols BF16 col_rms
//   [9728..10751] 1,024 B : inline sparse outliers (uint32 count <= 255 + (exact_bf16 << 16 | pos14), max observed 187!)
// Per-shard bytes/card: 3 projs x 240 sb x 10,752 B = 7,741,440 B (7.3828125 MiB) + 0.141 MiB C_tp = 7.523 MiB.
// Total GDDR6/card: 40L x 102 experts = 29.97 GiB <= 31.00 GiB cap (with 256 MiB trace -> 1.38 GiB free headroom!).
// Tensix L1 residency: 8 hot shards/card (59.06 MiB/card = 177.19 MiB agg) + L1 partials (k_up+1=19, k_dn+1=3 -> 43.31 MiB/card)
//                      + ctrl + 256 KiB CB guard -> 1,353,024 B <= 1,459,200 B FABRIC_1D L1 bank!
inline constexpr uint32_t kP150E8Bfp8TileBytes          = 1'088u;
inline constexpr uint32_t kP150E8Bfp8PageBytes          = 16u * kP150E8Bfp8TileBytes;  // 17,408 B (legacy BFP8)
inline constexpr uint32_t kP150E8Bfp8PageWords          = kP150E8Bfp8PageBytes / 4u;
inline constexpr uint32_t kP150E8Int4PageBytes          = 10'752u;                     // 168 x 64 B (64B NOC aligned)
inline constexpr uint32_t kP150E8Int4PageWords          = kP150E8Int4PageBytes / 4u;   // 2,688 UINT32
inline constexpr uint32_t kP150E8Int4MaxOutliersPerSb   = 255u;                        // 1024 B / 4 - 1 (max real = 187)
inline constexpr uint32_t kP150E8L1CbGuardPerCore       = 311'296u;                    // 304 KiB/core (110-core WORKER dispatch: num_sb<=3 -> 301 KiB max CBs)
inline constexpr uint64_t kP150E8HotShardBytes          = 3ULL * kP150Tp3SbPerProj * kP150E8Int4PageBytes; // 7,741,440 B
inline constexpr uint32_t kP150E8DefaultExpertBase      = 129u;                        // TP3(101)+dev3(19)+dev4(9) = 129
inline constexpr uint32_t kP150E8DefaultNumExperts      = 100u;                        // Dual-mode: 100/L prefill (29.43 GiB GDDR6) + 72/L decode
inline constexpr uint64_t kP150E8Gddr6ExpertBytesPerCard = 40ULL * kP150E8DefaultNumExperts * kP150E8HotShardBytes;
inline constexpr uint32_t kP150E8DefaultHotShards       = 11u;                         // 81.21 MiB/card hot + partials/ctrl/CBs = 430.9 MiB agg L1 (93.8%) + 26.81 MiB free (>= 15 MiB KDL EST!)
inline constexpr uint32_t kP150E8MaxHotL1Shards         = 11u;

static_assert(kP150E8Int4PageBytes == 10'752u && (kP150E8Int4PageBytes % 64u) == 0u,
              "TP3 E8-Int4 superblock page must be 10,752 B (64B NOC aligned)");
static_assert(kP150E8Gddr6ExpertBytesPerCard <= kP150Gddr6CapBytesPerCard,
              "40L E8-Int4 TP3 experts must fit 31 GiB P150A GDDR6");

// Stage I-M4 KDL EST reserve (CA-21C) must bind exactly 15,728,640 B (< 16.00 MiB) and fit the
// free per-core L1 margin left by the 11 hot shards + 110-core L1 decode partials layout.
static_assert(stage_i_m4::kKdlEstBoundBytes == 15728640u,
              "P150A L1 KDL EST reserve must bind exact 15,728,640 B (15.00 MiB)");
static_assert(stage_i_m4::kKdlEstBoundBytes < (16u << 20),
              "P150A L1 KDL EST reserve must stay strictly below the 16.00 MiB mandate cap");
inline constexpr std::size_t p150_kdl_est_bound_bytes() noexcept { return stage_i_m4::kKdlEstBoundBytes; }
inline constexpr std::size_t p150_kdl_est_entry_count() noexcept { return stage_i_m4::kKdlEstEntryCount; }

inline constexpr uint64_t p150_e8_bank0_l1_bytes(uint32_t hot_shards) noexcept {
    const uint64_t hot_b0 = 3ULL * p150_bank0_pages(uint64_t(hot_shards) * kP150Tp3SbPerProj) * kP150E8Int4PageBytes;
    // 110-core WORKER dispatch (k_up=18 -> k_up_eff=19, k_dn=2 -> k_dn_eff=3, 6 L1 decode slots):
    // gate_partials_l1 aliases down_partials_l1: 20 x 6 x 24 = 2,880 tiles (27/core);
    // up_partials_l1: 19 x 6 x 24 = 2,736 tiles (25/core) -> 52 * 4096 = 212,992 B/core.
    const uint64_t dec_partials_b0 =
        (p150_bank0_pages(20ULL * uint64_t(kP150DecodeL1PartialsMaxSlots) * 24ULL) +
         p150_bank0_pages(19ULL * uint64_t(kP150DecodeL1PartialsMaxSlots) * 24ULL)) * 4096ULL;
    const uint64_t ctrl_b0 =
        p150_bank0_pages(1ULL) * 1344ULL +
        p150_bank0_pages(40ULL) * 512ULL +
        2ULL * p150_bank0_pages(160ULL) * 2048ULL +
        p150_bank0_pages(64ULL) * 4096ULL +
        p150_bank0_pages(24ULL * 24ULL) * 2048ULL +
        p150_bank0_pages(160ULL) * 4096ULL +
        2ULL * p150_bank0_pages(160ULL) * 2048ULL;
    return hot_b0 + dec_partials_b0 + ctrl_b0 + uint64_t(kP150E8L1CbGuardPerCore) + uint64_t(kP150L1RuntimeOverheadBytes);
}

inline constexpr bool p150_e8_hot_shards_fit(uint32_t hot_shards) noexcept {
    return hot_shards >= kP150MinHotShards &&
           hot_shards <= kP150E8MaxHotL1Shards &&
           p150_e8_bank0_l1_bytes(hot_shards) <= uint64_t(kP150L1Fabric1DBankBytes);
}

static_assert(p150_e8_hot_shards_fit(kP150E8DefaultHotShards),
              "11 hot TP3 E8-Int4 shards/card + 110-core 6-slot L1 decode partials must fit 1,459,200 B FABRIC_1D L1 bank");
static_assert(not p150_e8_hot_shards_fit(12u),
              "12 hot TP3 E8-Int4 shards/card must exceed 1,459,200 B L1 safety ceiling on 110-core WORKER dispatch");

inline void p150_l1_geometry_report(bool e8_rans4_mode = false) {
    if (e8_rans4_mode) {
        std::printf("[P150_DSV41_L1] 3x Blackhole P150A 1x3 FABRIC_1D_RING TP3 Native 4-Bit E8-Int4+Rank24 (H=5120, I_shard=768, 240 sb/proj, 10,752 B/sb, hlut4=0, wht128=0)\n");
        std::printf("[P150_DSV41_L1]   GDDR6/card: 40L x %u experts = %.2f GiB pages / 31.00 GiB cap\n",
                    kP150E8DefaultNumExperts,
                    double(kP150E8Gddr6ExpertBytesPerCard) / 1073741824.0);
        std::printf("[P150_DSV41_L1]   L1 default=%u shards/card (%.2f MiB/card, %.2f MiB agg, bank0=%llu / %u B)\n",
                    kP150E8DefaultHotShards,
                    double(uint64_t(kP150E8DefaultHotShards) * kP150E8HotShardBytes) / 1048576.0,
                    double(3ULL * uint64_t(kP150E8DefaultHotShards) * kP150E8HotShardBytes) / 1048576.0,
                    static_cast<unsigned long long>(p150_e8_bank0_l1_bytes(kP150E8DefaultHotShards)),
                    kP150L1Fabric1DBankBytes);
        return;
    }
    std::printf("[P150_DSV41_L1] 3x Blackhole P150A 1x3 FABRIC_1D_RING TP3 WHT128-HLUT4 (H=5120, I_shard=768, 240 sb/proj)\n");
    std::printf("[P150_DSV41_L1]   GDDR6/card: 40L x 130 experts = %.2f GiB / 31.00 GiB cap (%.2f GiB cap margin)\n",
                double(kP150Gddr6ExpertBytesPerCard) / 1073741824.0,
                double(kP150Gddr6CapBytesPerCard - kP150Gddr6ExpertBytesPerCard) / 1073741824.0);
    std::printf("[P150_DSV41_L1]   L1 default=%u shards/card (%.2f MiB/card, %.2f MiB agg, bank0=%llu / %u B)\n",
                kP150DefaultHotShards,
                double(uint64_t(kP150DefaultHotShards) * kP150HotShardBytes) / 1048576.0,
                double(3ULL * uint64_t(kP150DefaultHotShards) * kP150HotShardBytes) / 1048576.0,
                static_cast<unsigned long long>(p150_bank0_l1_bytes(kP150DefaultHotShards)),
                kP150L1Fabric1DBankBytes);
    std::printf("[P150_DSV41_L1]   L1 max    =%u shards/card (%.2f MiB/card, %.2f MiB agg, bank0=%llu / %u B)\n",
                kP150MaxHotL1Shards,
                double(uint64_t(kP150MaxHotL1Shards) * kP150HotShardBytes) / 1048576.0,
                double(3ULL * uint64_t(kP150MaxHotL1Shards) * kP150HotShardBytes) / 1048576.0,
                static_cast<unsigned long long>(p150_bank0_l1_bytes(kP150MaxHotL1Shards)),
                kP150L1Fabric1DBankBytes);
}

}  // namespace dsv41
