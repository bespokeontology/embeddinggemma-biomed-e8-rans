// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 The Passive Quantum Memory Authors (Apache-2.0 lineage: arXiv:2611.21749, arXiv:2605.10943)
//
// Pure-C++20 (also C++17-clean) KDL Epistemic Sideband Table (EST) sync module for Wave 13 / Stage I-M4:
//   - Binds the 15,728,640 B (15.00 MiB < 16.00 MiB) L1 reserve pre-carved in Stage I-M3 (CA-21C)
//     across 3x Blackhole P150A 360 ETH cores to a live KdlEstEntry table.
//   - Per-card layout: 436,906 x 12 B KdlEstEntry + 8 B K_3 ring header = 5,242,880 B (5.00 MiB/card).
//   - Enforces control-plane taint isolation: P_exec * P_taint == 0 (untrusted FLAG_TAINTED payload
//     can steer data extraction only; control/action-router bias is strictly zeroed).
//   - Enforces 0 B immutable 0444 .kvblk v3 prefix mutation: every sync consumes the superpage via
//     const reference and verifies a before/after byte snapshot (any mutation is counted and rejected).
//   - Drives the passive Box3D two-stage thermal-island cleaner via step_box3d_syndrome_cooling(...).
//
// This header has ZERO TT-Metalium / ttnn dependencies so it compiles and unit-tests with g++ -std=c++20.
// TT-Metalium-only wiring stays guarded in p150_dsv41_engine.cpp; the worker exposes --kdl-est-selftest.

#pragma once

#include "../stage_i_m4/include/dsv41_kvblk_v3_box3d_kdl_est.hpp"
#include "../stage_i_m3/include/dsv41_p150a_eth_dispatch_and_watchdog.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsv41 {
namespace stage_i_m4 {

// Per-card EST reserve layout (exact 5,242,880 B/card, 15,728,640 B total across 3x P150A):
//   436,906 entries x 12 B = 5,242,872 B + 8 B K_3 ring header (uint32 seq + uint32 epoch).
static constexpr std::size_t kKdlEstRingHeaderBytes = 8u;
static constexpr std::size_t kKdlEstEntriesPerCard =
    (stage_i_m3::kKdlEstLogicalPerCardBytes - kKdlEstRingHeaderBytes) / sizeof(KdlEstEntry);
static constexpr std::size_t kKdlEstEntryCount =
    kKdlEstEntriesPerCard * static_cast<std::size_t>(stage_i_m3::kP150aCardsActive);
static constexpr std::size_t kKdlEstBoundBytes =
    kKdlEstEntryCount * sizeof(KdlEstEntry) +
    static_cast<std::size_t>(stage_i_m3::kP150aCardsActive) * kKdlEstRingHeaderBytes;

static_assert(kKdlEstEntriesPerCard == 436906u, "EST per-card entry count must be 436,906");
static_assert(kKdlEstEntryCount == 1310718u, "EST total entry count must be 1,310,718");
static_assert(kKdlEstBoundBytes == kKdlEstTotalL1Bytes,
              "EST bound bytes must equal exact 15,728,640 B (CA-21C reserve)");
static_assert(kKdlEstBoundBytes == stage_i_m3::kKdlEstLogicalTotalBytes,
              "EST bound bytes must equal Stage I-M3 logical EST total");
static_assert(kKdlEstBoundBytes < (16u << 20),
              "EST bound bytes must stay strictly below the 16.00 MiB L1 mandate cap");

// Deterministic (b, l, a) -> table index fold (splitmix64 finalizer).
inline std::uint64_t kdl_est_splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// IEEE-754 FP32 -> binary16 (round-to-nearest-even) used to export live beta_kdl log-bias for the MI50 EST hook.
inline std::uint16_t kdl_est_f32_to_f16_bits(float x) noexcept {
    std::uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t mag = u & 0x7FFFFFFFu;
    if (mag >= 0x47800000u) return static_cast<std::uint16_t>(sign | 0x7C00u); // inf / overflow
    if (mag < 0x38800000u) {
        if (mag < 0x33000000u) return static_cast<std::uint16_t>(sign); // underflow to signed zero
        const std::uint32_t shift = 113u - ((mag >> 23) & 0xFFu);
        const std::uint32_t m = (mag & 0x007FFFFFu) | 0x00800000u;
        std::uint32_t hm = m >> shift;
        const std::uint32_t rem_mask = (1u << shift) - 1u;
        const std::uint32_t rem = m & rem_mask;
        const std::uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) ++hm;
        return static_cast<std::uint16_t>(sign | hm);
    }
    const std::uint32_t exp = ((mag >> 23) - 112u) << 10;
    const std::uint32_t mant = mag & 0x007FFFFFu;
    const std::uint32_t hmant = mant >> 13;
    const std::uint32_t rem = mant & 0x1FFFu;
    std::uint32_t out = exp | hmant;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) ++out;
    return static_cast<std::uint16_t>(sign | out);
}

struct EstSyncResult {
    std::size_t   entry_index          = 0u;
    float         beta_kdl             = 0.0f;
    float         syndrome_energy      = 0.0f;
    std::uint32_t flags                = 0u;
    bool          anchor               = false;
    bool          tainted              = false;
    bool          cooled               = false;
    std::size_t   prefix_bytes_mutated = 0u;
};

struct EstInvariantAudit {
    std::size_t reserve_bytes                = 0u;
    std::size_t bound_entries                = 0u;
    std::size_t immutable_prefix_bytes_mutated = 0u;
    double      taint_exec_dot_max           = 0.0;
    bool        reserve_exact_15mib          = false;
    bool        taint_exec_zero              = false;
    bool        immutable_prefix_untouched   = false;
    bool        all_pass                     = false;
};

// Live KDL EST table + sync + Box3D thermal-island cleaner. Heap-allocate (sizeof ~= 16.5 MiB).
class KdlEstSync {
public:
    KdlEstSync() noexcept { reset(); }

    void reset() noexcept {
        for (std::size_t i = 0u; i < kKdlEstEntryCount; ++i) {
            entries_[i] = KdlEstEntry{};
            entry_bound_[i] = 0u;
        }
        ring_seq_.fill(0u);
        ring_epoch_.fill(0u);
        bound_count_ = 0u;
        cooling_steps_ = 0u;
        immutable_prefix_bytes_mutated_ = 0u;
        taint_exec_dot_max_ = 0.0;
    }

    std::size_t l1_reserve_bytes() const noexcept { return kKdlEstBoundBytes; }
    static constexpr std::size_t entry_count() noexcept { return kKdlEstEntryCount; }
    static constexpr std::size_t entries_per_card() noexcept { return kKdlEstEntriesPerCard; }
    std::size_t bound_count() const noexcept { return bound_count_; }
    std::size_t cooling_steps() const noexcept { return cooling_steps_; }
    std::size_t immutable_prefix_bytes_mutated() const noexcept { return immutable_prefix_bytes_mutated_; }
    double taint_exec_dot_max() const noexcept { return taint_exec_dot_max_; }
    bool active() const noexcept { return bound_count_ > 0u; }

    static std::size_t entry_index(Box3DCoords c) noexcept {
        const std::uint64_t raw =
            ((static_cast<std::uint64_t>(c.b_time) % 16384ULL) * 40ULL +
             (static_cast<std::uint64_t>(c.l_layer) % 40ULL)) * 8ULL +
            (static_cast<std::uint64_t>(c.a_stream) & 7ULL);
        return static_cast<std::size_t>(
            kdl_est_splitmix64(raw) % static_cast<std::uint64_t>(kKdlEstEntryCount));
    }

    static int card_for_index(std::size_t idx) noexcept {
        return static_cast<int>(idx / kKdlEstEntriesPerCard);
    }

    const KdlEstEntry& entry_at(Box3DCoords c) const noexcept { return entries_[entry_index(c)]; }
    const KdlEstEntry& entry_at_index(std::size_t idx) const noexcept { return entries_[idx]; }

    // K_3 ring sync: advances the per-card ring sequence (the 8 B ring header) and returns the new seq.
    std::uint32_t k3_ring_sync(int card) noexcept {
        const std::size_t c = static_cast<std::size_t>(std::clamp(card, 0, stage_i_m3::kP150aCardsActive - 1));
        const std::uint32_t seq = ++ring_seq_[c];
        if ((seq & 0xFFFFu) == 0u) ++ring_epoch_[c];
        return seq;
    }
    std::uint32_t ring_seq(int card) const noexcept {
        return ring_seq_[static_cast<std::size_t>(std::clamp(card, 0, stage_i_m3::kP150aCardsActive - 1))];
    }

    // Bind a live EST entry from a read-only 0444 .kvblk v3 superpage (no prefix mutation).
    std::size_t bind_from_superpage(const Dsv41KvblkV3Superpage& sp, float initial_beta = 0.0f) noexcept {
        const std::size_t idx = entry_index(sp.hdr.coords_box3d);
        KdlEstEntry& e = entries_[idx];
        e.beta_kdl = initial_beta;
        e.syndrome_energy = 0.0f;
        e.flags = sp.hdr.coords_box3d.flags & (kBox3dFlagAnchor | kBox3dFlagTainted);
        if (entry_bound_[idx] == 0u) {
            entry_bound_[idx] = 1u;
            ++bound_count_;
        }
        (void)k3_ring_sync(card_for_index(idx));
        return idx;
    }

    // Sync EST from a live superpage (const read-only view), apply thermal-island cooling, and prove
    // that 0 bytes of the immutable prefix were mutated. Tainted superpages never steer control bias.
    EstSyncResult sync_from_superpage(const Dsv41KvblkV3Superpage& sp, float observed_delta_esyn) noexcept {
        Dsv41KvblkV3Superpage before{};
        std::memcpy(&before, &sp, sizeof(Dsv41KvblkV3Superpage));

        EstSyncResult r{};
        const std::size_t idx = entry_index(sp.hdr.coords_box3d);
        r.entry_index = idx;
        KdlEstEntry& e = entries_[idx];
        const std::uint32_t flags = sp.hdr.coords_box3d.flags;
        e.flags = flags & (kBox3dFlagAnchor | kBox3dFlagTainted);
        r.flags = e.flags;
        r.anchor = (e.flags & kBox3dFlagAnchor) != 0u;
        r.tainted = (e.flags & kBox3dFlagTainted) != 0u;
        if (entry_bound_[idx] == 0u) {
            entry_bound_[idx] = 1u;
            ++bound_count_;
        }

        const float beta_before = e.beta_kdl;
        if (r.tainted) {
            // Control-plane taint isolation: P_exec * P_taint == 0. Untrusted payload may contribute
            // to the data-extraction subspace only; control/action-router bias stays strictly 0.
            std::array<double, kMlaLatentDim> probe{}, data_plane{}, control_plane{};
            for (std::size_t i = 0u; i < kMlaLatentDim; ++i) {
                probe[i] = 1.0 + 0.01 * static_cast<double>(i);
            }
            apply_taint_projector_512(probe.data(), data_plane.data());
            apply_exec_router_projector_512(data_plane.data(), control_plane.data());
            double leak = 0.0;
            for (double v : control_plane) leak = std::max(leak, std::fabs(v));
            taint_exec_dot_max_ = std::max(taint_exec_dot_max_, leak);
            if (observed_delta_esyn > 0.0f) e.syndrome_energy += observed_delta_esyn;
            e.beta_kdl = 0.0f;
        } else {
            step_box3d_syndrome_cooling(e, observed_delta_esyn, 2.0f);
        }
        r.beta_kdl = e.beta_kdl;
        r.syndrome_energy = e.syndrome_energy;
        r.cooled = (e.beta_kdl != beta_before);
        (void)k3_ring_sync(card_for_index(idx));

        // 0 B immutable prefix mutation proof: the const superpage must be byte-identical after sync.
        if (std::memcmp(&before, &sp, sizeof(Dsv41KvblkV3Superpage)) != 0) {
            immutable_prefix_bytes_mutated_ += sizeof(Dsv41KvblkV3Superpage);
            r.prefix_bytes_mutated = sizeof(Dsv41KvblkV3Superpage);
        }
        return r;
    }

    // Project a 512-D latent through the taint/exec split for one EST entry.
    // Returns the control-plane leak norm (must be exactly 0.0 for FLAG_TAINTED entries).
    // Non-tainted entries pass through unchanged.
    double taint_project(const KdlEstEntry& e, const double* in512, double* out512) noexcept {
        if (in512 == nullptr || out512 == nullptr) return 0.0;
        if ((e.flags & kBox3dFlagTainted) == 0u) {
            for (std::size_t i = 0u; i < kMlaLatentDim; ++i) out512[i] = in512[i];
            return 0.0;
        }
        // Data-extraction subspace [0..256) survives; control/action subspace [256..512) is zeroed.
        apply_taint_projector_512(in512, out512);
        std::array<double, kMlaLatentDim> control_plane{};
        apply_exec_router_projector_512(out512, control_plane.data());
        double leak = 0.0;
        for (double v : control_plane) leak = std::max(leak, std::fabs(v));
        taint_exec_dot_max_ = std::max(taint_exec_dot_max_, leak);
        return leak;
    }

    // Background Box3D two-stage thermal-island cleaner over all bound EST entries.
    std::size_t cooling_step_all(float observed_delta_esyn, float eta_cool = 2.0f) noexcept {
        std::size_t cooled = 0u;
        for (std::size_t i = 0u; i < kKdlEstEntryCount; ++i) {
            if (entry_bound_[i] == 0u) continue;
            KdlEstEntry& e = entries_[i];
            if ((e.flags & kBox3dFlagTainted) != 0u) {
                if (observed_delta_esyn > 0.0f) e.syndrome_energy += observed_delta_esyn;
                e.beta_kdl = 0.0f;
                continue;
            }
            const float before = e.beta_kdl;
            step_box3d_syndrome_cooling(e, observed_delta_esyn, eta_cool);
            if (e.beta_kdl != before) ++cooled;
        }
        ++cooling_steps_;
        return cooled;
    }

    // Export live FP16 beta log-bias for page indices [0..n_pages) at (layer, stream) plus the
    // 32-bit FLAG_TAINTED mask consumed by the MI50 32-head page scorers (bit = page & 31).
    void export_beta_and_taint_f16(
        std::uint16_t* out_beta_f16,
        std::size_t n_pages,
        std::uint32_t layer,
        std::uint32_t stream,
        std::uint32_t& out_taint_mask) const noexcept
    {
        out_taint_mask = 0u;
        if (out_beta_f16 == nullptr) return;
        for (std::size_t p = 0u; p < n_pages; ++p) {
            const Box3DCoords c{static_cast<std::uint32_t>(p), layer, stream, 0u};
            const KdlEstEntry& e = entries_[entry_index(c)];
            out_beta_f16[p] = kdl_est_f32_to_f16_bits(e.beta_kdl);
            if ((e.flags & kBox3dFlagTainted) != 0u) {
                out_taint_mask |= (1u << (static_cast<std::uint32_t>(p) & 31u));
            }
        }
    }

    EstInvariantAudit audit_invariants() const noexcept {
        EstInvariantAudit a{};
        a.reserve_bytes = kKdlEstBoundBytes;
        a.bound_entries = bound_count_;
        a.immutable_prefix_bytes_mutated = immutable_prefix_bytes_mutated_;
        a.taint_exec_dot_max = taint_exec_dot_max_;
        a.reserve_exact_15mib = (kKdlEstBoundBytes == kKdlEstTotalL1Bytes) && (kKdlEstBoundBytes < (16u << 20));
        a.taint_exec_zero = (taint_exec_dot_max_ == 0.0);
        a.immutable_prefix_untouched = (immutable_prefix_bytes_mutated_ == 0u);
        a.all_pass = a.reserve_exact_15mib && a.taint_exec_zero && a.immutable_prefix_untouched;
        return a;
    }

private:
    std::array<KdlEstEntry, kKdlEstEntryCount> entries_{};
    std::array<std::uint8_t, kKdlEstEntryCount> entry_bound_{};
    std::array<std::uint32_t, static_cast<std::size_t>(stage_i_m3::kP150aCardsActive)> ring_seq_{};
    std::array<std::uint32_t, static_cast<std::size_t>(stage_i_m3::kP150aCardsActive)> ring_epoch_{};
    std::size_t bound_count_ = 0u;
    std::size_t cooling_steps_ = 0u;
    std::size_t immutable_prefix_bytes_mutated_ = 0u;
    double taint_exec_dot_max_ = 0.0;
};

} // namespace stage_i_m4
} // namespace dsv41
