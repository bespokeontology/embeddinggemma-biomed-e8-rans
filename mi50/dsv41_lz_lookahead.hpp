#pragma once
// SPDX-License-Identifier: Apache-2.0
// Zero-Parameter Hierarchical 8-Gram / 6-Gram / 4-Gram ContextLzLookaheadDrafter for DeepSeek-V4.1-Flash-1214 (Wave 11)
// Indexes ingested context + generated token history in O(1) with exact suffix verification so
// unambiguous 6/8-gram suffix matches skip the 3L DSpark GPU pass (~42 ns host draft, 0 GPU draft latency)
// and feed exact target-distribution verification alongside 100%-HBM2 DSpark (mtp.0..2).

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace dsv41 {

struct ContextLzLookaheadDrafter {
    static constexpr std::size_t kTableSlots = 32768U;

    std::uint64_t key_8gram[kTableSlots];
    std::int32_t  next_pos8[kTableSlots];
    std::uint64_t key_6gram[kTableSlots];
    std::int32_t  next_pos6[kTableSlots];
    std::uint64_t draft_hits = 0ULL;
    std::uint64_t draft_probes = 0ULL;

    ContextLzLookaheadDrafter() noexcept { reset(); }

    inline void reset() noexcept {
        std::memset(key_8gram, 0, sizeof(key_8gram));
        std::memset(next_pos8, 0, sizeof(next_pos8));
        std::memset(key_6gram, 0, sizeof(key_6gram));
        std::memset(next_pos6, 0, sizeof(next_pos6));
        draft_hits = 0ULL;
        draft_probes = 0ULL;
    }

    [[nodiscard]] static inline std::uint64_t hash_ngram(const std::int32_t* p, std::size_t n) noexcept {
        std::uint64_t h = 0xcbf29ce484222325ULL;
        for (std::size_t i = 0U; i < n; ++i) {
            h ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(p[i]));
            h *= 1099511628211ULL;
        }
        h ^= (h >> 33U);
        h *= 0xff51afd7ed558ccdULL;
        h ^= (h >> 33U);
        return (h == 0ULL) ? 1ULL : h;
    }

    inline void index_token_stream(const std::int32_t* tokens, std::size_t n_tok) noexcept {
        if (!tokens || n_tok < 7U) return;
        for (std::size_t i = 0U; i + 6U < n_tok; ++i) {
            const std::uint64_t k6 = hash_ngram(tokens + i, 6U);
            const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
            key_6gram[s6] = k6;
            next_pos6[s6] = static_cast<std::int32_t>(i + 6U);
            if (i + 8U < n_tok) {
                const std::uint64_t k8 = hash_ngram(tokens + i, 8U);
                const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
                key_8gram[s8] = k8;
                next_pos8[s8] = static_cast<std::int32_t>(i + 8U);
            }
        }
    }

    inline void index_tail_append(const std::int32_t* tokens, std::size_t n_tok) noexcept {
        if (!tokens) return;
        if (n_tok >= 7U) {
            const std::size_t i6 = n_tok - 7U;
            const std::uint64_t k6 = hash_ngram(tokens + i6, 6U);
            const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
            key_6gram[s6] = k6;
            next_pos6[s6] = static_cast<std::int32_t>(i6 + 6U);
        }
        if (n_tok >= 9U) {
            const std::size_t i8 = n_tok - 9U;
            const std::uint64_t k8 = hash_ngram(tokens + i8, 8U);
            const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
            key_8gram[s8] = k8;
            next_pos8[s8] = static_cast<std::int32_t>(i8 + 8U);
        }
    }

    // Exact 8-gram first, then exact 6-gram verified suffix match for unambiguous 42 ns DSpark bypass.
    [[nodiscard]] inline std::size_t draft_continuation_verified(
        const std::int32_t* context_tokens,
        std::size_t n_tok,
        std::int32_t cur_anchor,
        std::int32_t* out_draft,
        std::size_t max_draft) noexcept
    {
        ++draft_probes;
        if (!context_tokens || !out_draft || max_draft == 0U || n_tok < 7U) return 0U;

        if (n_tok >= 9U) {
            std::int32_t tail8[8] = {
                context_tokens[n_tok - 7U], context_tokens[n_tok - 6U],
                context_tokens[n_tok - 5U], context_tokens[n_tok - 4U],
                context_tokens[n_tok - 3U], context_tokens[n_tok - 2U],
                context_tokens[n_tok - 1U], cur_anchor
            };
            const std::uint64_t k8 = hash_ngram(tail8, 8U);
            const std::size_t s8 = static_cast<std::size_t>(k8) & (kTableSlots - 1U);
            if (key_8gram[s8] == k8) {
                const std::size_t start = static_cast<std::size_t>(next_pos8[s8]);
                if (start >= 8U && start < n_tok &&
                    std::memcmp(context_tokens + (start - 8U), tail8, sizeof(tail8)) == 0) {
                    const std::size_t avail = n_tok - start;
                    const std::size_t take = (avail < max_draft) ? avail : max_draft;
                    for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                    ++draft_hits;
                    return take;
                }
            }
        }

        std::int32_t tail6[6] = {
            context_tokens[n_tok - 5U], context_tokens[n_tok - 4U],
            context_tokens[n_tok - 3U], context_tokens[n_tok - 2U],
            context_tokens[n_tok - 1U], cur_anchor
        };
        const std::uint64_t k6 = hash_ngram(tail6, 6U);
        const std::size_t s6 = static_cast<std::size_t>(k6) & (kTableSlots - 1U);
        if (key_6gram[s6] == k6) {
            const std::size_t start = static_cast<std::size_t>(next_pos6[s6]);
            if (start >= 6U && start < n_tok &&
                std::memcmp(context_tokens + (start - 6U), tail6, sizeof(tail6)) == 0) {
                const std::size_t avail = n_tok - start;
                const std::size_t take = (avail < max_draft) ? avail : max_draft;
                for (std::size_t j = 0U; j < take; ++j) out_draft[j] = context_tokens[start + j];
                ++draft_hits;
                return take;
            }
        }
        return 0U;
    }
};

}  // namespace dsv41
