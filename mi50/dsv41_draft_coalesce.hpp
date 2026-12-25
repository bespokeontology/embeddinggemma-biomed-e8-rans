// SPDX-License-Identifier: Apache-2.0
#ifndef DSV41_DRAFT_COALESCE_HPP_INCLUDED
#define DSV41_DRAFT_COALESCE_HPP_INCLUDED

// Kolmogorov (1974, MATH-DELTA-1..2) Token-0-Exact / Draft-Branch Hot-Set Coalescer
// for 384-Expert Top-6 Routing (DeepSeek-V4.1-Flash-1214).
// Keeps Token 0 (and Token 1) 100% bit-exact (0.000000 nats target verification drift under
// rejection sampling), while coalescing sub-threshold cold tail hits on draft branches (m >= 2)
// with exact row-sum renormalization.

#include <cstdint>

namespace dsv41 {

inline void coalesce_dsv41_draft_tail_top6(
    uint32_t M,
    int32_t top_idx[][6],
    float top_w[][6],
    uint32_t resident_cutoff, // 136 (MI50 HBM2) or 266 (MI50 + P150A silicon)
    float w_thresh) noexcept
{
    if (M <= 2U || w_thresh <= 0.0f) return;
    uint64_t hot_bits[6]{0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    for (uint32_t m = 0U; m < M; ++m) {
        for (uint32_t k = 0U; k < 6U; ++k) {
            const int32_t e = top_idx[m][k];
            if (e >= 0 && uint32_t(e) < resident_cutoff) {
                hot_bits[uint32_t(e) >> 6U] |= (1ULL << (uint32_t(e) & 63U));
            }
        }
    }
    for (uint32_t m = 2U; m < M; ++m) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        uint32_t dropped = 0U;
        for (uint32_t k = 0U; k < 6U; ++k) {
            const int32_t e = top_idx[m][k];
            const float w = top_w[m][k];
            orig_sum += w;
            const bool is_hot = (e >= 0 && uint32_t(e) < 384U) &&
                                ((hot_bits[uint32_t(e) >> 6U] & (1ULL << (uint32_t(e) & 63U))) > 0ULL);
            if ((is_hot == false) && e >= 0 && uint32_t(e) >= resident_cutoff && w < w_thresh && kept_sum > 0.0f) {
                top_idx[m][k] = -1;
                top_w[m][k] = 0.0f;
                ++dropped;
            } else {
                kept_sum += w;
            }
        }
        if (dropped > 0U && kept_sum > 1.0e-12f) {
            const float scale = orig_sum / kept_sum;
            for (uint32_t k = 0U; k < 6U; ++k) {
                if (top_idx[m][k] >= 0) top_w[m][k] *= scale;
            }
        }
    }
}

}  // namespace dsv41

#endif  // DSV41_DRAFT_COALESCE_HPP_INCLUDED
