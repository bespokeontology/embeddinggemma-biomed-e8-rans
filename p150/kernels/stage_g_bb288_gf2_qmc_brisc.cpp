// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Tensix BRISC Bank-0 L1 (16,384 B <= 19,392 B DSV41 Margin, 0 B Local Array Stack)
// [[288, 12, 18]] F_2 Digital-Net Gray-Code (1-XOR/Sample) QMC Generator Across 330 Harvested Cores
//   - Generator matrix C[12][16] (768 B) + state xb[12] (48 B) live strictly inside CB1 L1 (0 B BRISC stack!).
//   - Emits both exact scrambled 12D uint32_t digital-net points AND deterministic Q38.26 int64_t per-core moment.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kCbGenState = 1u;
constexpr uint32_t kCbOutPts   = 7u;
constexpr uint32_t kStepPages  = 2u; // 2 * 512 B = 1,024 B
constexpr uint64_t kCanary     = 0xC0DEC0FFEE150A77ULL;
} // namespace

void kernel_main() {
    const uint32_t gen_addr       = get_arg_val<uint32_t>(0);
    const uint32_t out_pts_addr   = get_arg_val<uint32_t>(1); // per-core page: 64 * 12 * 4 B = 3,072 B
    const uint32_t out_sum_addr   = get_arg_val<uint32_t>(2); // per-core page: 64 B (sum_q38 + canary_ok)
    const uint32_t core_local_id  = get_arg_val<uint32_t>(3); // 0..109 on this die
    const uint32_t pts_per_core   = get_arg_val<uint32_t>(4); // 64 (or benchmark reps)
    const uint32_t bench_reps     = get_arg_val<uint32_t>(5); // >= 1

    constexpr auto gen_args = TensorAccessorArgs<0>();
    constexpr auto pts_args = TensorAccessorArgs<gen_args.next_compile_time_args_offset(),
                                                 gen_args.next_common_runtime_args_offset()>();
    constexpr auto sum_args = TensorAccessorArgs<pts_args.next_compile_time_args_offset(),
                                                 pts_args.next_common_runtime_args_offset()>();

    const auto gen_acc = TensorAccessor(gen_args, gen_addr,     1024u);
    const auto pts_acc = TensorAccessor(pts_args, out_pts_addr, 3072u);
    const auto sum_acc = TensorAccessor(sum_args, out_sum_addr, 64u);

    // Load 768 B C[12][16] + die_id scalar into CB1 (1,024 B 2-page slot)
    cb_reserve_back(kCbGenState, kStepPages);
    const uint32_t cb1_addr = get_write_ptr(kCbGenState);
    volatile uint64_t* c1 = reinterpret_cast<volatile uint64_t*>(cb1_addr);
    c1[127u] = kCanary;

    noc_async_read(gen_acc.get_noc_addr(0u, 0u), cb1_addr, 800u); // 768 B C[12][16] + 4 B die_id at word 192
    noc_async_read_barrier();

    uint32_t* l1_u32  = reinterpret_cast<uint32_t*>(cb1_addr);
    const uint32_t* C = l1_u32;        // [0..191] = 768 B
    const uint32_t die_id = l1_u32[192u];
    uint32_t* xb      = l1_u32 + 196u; // [196..207] = 48 B in L1 (0 B BRISC stack!)

    // P1-12: Single unambiguous die_id * 110u + core_local_id (no double-count arg!)
    const uint32_t core_gid = die_id * 110u + core_local_id;
    const uint32_t scr = 0x5A3C96E1u ^ (core_gid * 0x9E3779B9u);

    int64_t last_sum_q38 = 0;
    int64_t last_rn_tail_q26 = 0;

    for (uint32_t rep = 0u; rep < bench_reps; ++rep) {
        for (uint32_t s = 0u; s < 12u; ++s) xb[s] = 0u;
        int64_t sum_q38 = 0;
        int64_t rn_tail_q26 = 0;

        // Stream 16 points at a time (16 * 12 * 4 = 768 B <= 1,016 B CB7 slot) with boundary canary
        for (uint32_t chunk = 0u; chunk < pts_per_core; chunk += 16u) {
            cb_reserve_back(kCbOutPts, kStepPages);
            const uint32_t cb7_addr = get_write_ptr(kCbOutPts);
            volatile uint64_t* c7 = reinterpret_cast<volatile uint64_t*>(cb7_addr);
            c7[127u] = kCanary;
            uint32_t* out_u32 = reinterpret_cast<uint32_t*>(cb7_addr);

            const uint32_t lim = (chunk + 16u <= pts_per_core) ? 16u : (pts_per_core - chunk);
            for (uint32_t i = 0u; i < lim; ++i) {
                const uint32_t n = chunk + i;
                if (n > 0u) {
                    const uint32_t ctz = static_cast<uint32_t>(__builtin_ctz(n));
                    for (uint32_t s = 0u; s < 12u; ++s) {
                        xb[s] ^= C[s * 16u + ctz];
                    }
                }
                uint32_t u0_s = 0u, u4_s = 0u;
                for (uint32_t s = 0u; s < 12u; ++s) {
                    const uint32_t us = xb[s] ^ (scr + s * 0x27D4EB2Fu);
                    out_u32[i * 12u + s] = us;
                    if (s == 0u) {
                        u0_s = us;
                        sum_q38 += static_cast<int64_t>(us >> 6u);
                    } else if (s == 4u) {
                        u4_s = us;
                    }
                }
                // P0-4: On-silicon BRISC Q38.26 fixed-point Radon-Nikodym tail excess moment (0 B stack, 0 libm!):
                // Power-law RN density w(u) = 3*(1-u)^2 on top tail (u0 >= 0.75) times Pareto-hill excess proxy.
                const uint32_t u0_q16 = u0_s >> 16u;
                if (u0_q16 >= 49152u) {
                    const uint32_t z0_q16 = 65536u - u0_q16; // in [1..16384]
                    const uint64_t w_q16  = (3ULL * static_cast<uint64_t>(z0_q16) * static_cast<uint64_t>(z0_q16)) >> 16u;
                    const uint64_t mod_q8 = 256ULL + static_cast<uint64_t>(u4_s >> 24u);
                    const uint64_t loss_q10 = ((65536ULL << 10u) / static_cast<uint64_t>(z0_q16)) - 4096ULL;
                    rn_tail_q26 += static_cast<int64_t>((w_q16 * loss_q10 * mod_q8) >> 8u);
                }
            }

            if (rep + 1u == bench_reps && chunk < 64u) {
                noc_async_write(cb7_addr, pts_acc.get_noc_addr(core_local_id, chunk * 48u), lim * 48u);
                noc_async_write_barrier();
            }

            cb_push_back(kCbOutPts, kStepPages);
            cb_wait_front(kCbOutPts, kStepPages);
            cb_pop_front(kCbOutPts, kStepPages);
        }
        last_sum_q38 = sum_q38;
        last_rn_tail_q26 = rn_tail_q26;
    }

    // Write 64 B summary (sum_q38 + canary_ok + hw_rn_tail_q26 + core_gid)
    cb_reserve_back(kCbOutPts, kStepPages);
    const uint32_t cb7_addr = get_write_ptr(kCbOutPts);
    int64_t* out_i64 = reinterpret_cast<int64_t*>(cb7_addr);
    out_i64[0] = last_sum_q38;
    out_i64[1] = (c1[127u] == kCanary) ? 1LL : 0LL;
    out_i64[2] = last_rn_tail_q26;
    out_i64[3] = static_cast<int64_t>(core_gid);
    noc_async_write(cb7_addr, sum_acc.get_noc_addr(core_local_id, 0u), 64u);
    noc_async_write_barrier();

    cb_push_back(kCbOutPts, kStepPages);
    cb_wait_front(kCbOutPts, kStepPages);
    cb_pop_front(kCbOutPts, kStepPages);

    cb_push_back(kCbGenState, kStepPages);
    cb_wait_front(kCbGenState, kStepPages);
    cb_pop_front(kCbGenState, kStepPages);
}
