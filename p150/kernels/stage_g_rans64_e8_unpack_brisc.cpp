// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Tensix BRISC Bank-0 L1 (16,384 B <= 19,392 B DSV41 Margin, 0 B Local Array Stack)
// 64-Lane rANS + E8 [8,4,4] F_2 Parity Tile Unpacker
// Strict Power-of-2 CB Discipline:
//   - CB0..CB7 each have 4 pages * 512 B = 2,048 B -> 8 * 2,048 B = 16,384 B/core total L1.
//   - Pinned LUTs in CB1 (slot_to_sym[0..2047]), CB2 (slot_to_sym[2048..4095]), CB3 (meta: fc[32], init[64], ofs[64]).
//   - Streaming CB0 (word_in), CB4, CB5, CB6 (out_lo[256] + canary), CB7 (out_hi[256] + canary) use uniform
//     2-page (1,024 B) steps on 4-page rings -> wr_ptr/rd_ptr strictly in {0, 2} ONLY.
//   - Zero local BRISC array stack: all 7 x 5-bit u_k values live in a single uint64_t scalar register.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kCbStreamIn = 0u;
constexpr uint32_t kCbLutLo    = 1u;
constexpr uint32_t kCbLutHi    = 2u;
constexpr uint32_t kCbMeta     = 3u;
constexpr uint32_t kCbWorkA    = 4u;
constexpr uint32_t kCbWorkB    = 5u;
constexpr uint32_t kCbOutLo    = 6u;
constexpr uint32_t kCbOutHi    = 7u;
constexpr uint32_t kStepPages  = 2u;     // 2 * 512 B = 1,024 B slot
constexpr uint32_t kPinPages   = 4u;     // 4 * 512 B = 2,048 B pinned LUT slot
constexpr uint32_t kPageIO     = 1024u;
constexpr uint64_t kCanary     = 0xC0DEC0FFEE150A77ULL;
} // namespace

void kernel_main() {
    const uint32_t in_addr     = get_arg_val<uint32_t>(0);
    const uint32_t lut_addr    = get_arg_val<uint32_t>(1); // 6,144 B packed: 2048 lo + 2048 hi + 2048 meta
    const uint32_t out_addr    = get_arg_val<uint32_t>(2);
    const uint32_t batch_start = get_arg_val<uint32_t>(3);
    const uint32_t batch_cnt   = get_arg_val<uint32_t>(4);

    constexpr auto in_args  = TensorAccessorArgs<0>();
    constexpr auto lut_args = TensorAccessorArgs<in_args.next_compile_time_args_offset(),
                                                 in_args.next_common_runtime_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<lut_args.next_compile_time_args_offset(),
                                                 lut_args.next_common_runtime_args_offset()>();

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  kPageIO);
    const auto lut_acc = TensorAccessor(lut_args, lut_addr, 2048u);
    const auto out_acc = TensorAccessor(out_args, out_addr, 1040u); // 512 * uint16_t (1024 B) + 16 B canary/status

    // Pin CB1 (2048 B lut_lo), CB2 (2048 B lut_hi), CB3 (2048 B meta: fc[32] + init_st[64] + lane_ofs[64] + canary)
    cb_reserve_back(kCbLutLo, kPinPages);
    cb_reserve_back(kCbLutHi, kPinPages);
    cb_reserve_back(kCbMeta,  kPinPages);
    const uint32_t lut_lo_addr = get_write_ptr(kCbLutLo);
    const uint32_t lut_hi_addr = get_write_ptr(kCbLutHi);
    const uint32_t meta_addr   = get_write_ptr(kCbMeta);

    noc_async_read(lut_acc.get_noc_addr(0u, 0u), lut_lo_addr, 2048u);
    noc_async_read(lut_acc.get_noc_addr(1u, 0u), lut_hi_addr, 2048u);
    noc_async_read(lut_acc.get_noc_addr(2u, 0u), meta_addr,   2048u);
    noc_async_read_barrier();

    volatile uint64_t* c_meta = reinterpret_cast<volatile uint64_t*>(meta_addr);
    c_meta[255u] = kCanary;

    cb_push_back(kCbLutLo, kPinPages); cb_wait_front(kCbLutLo, kPinPages);
    cb_push_back(kCbLutHi, kPinPages); cb_wait_front(kCbLutHi, kPinPages);
    cb_push_back(kCbMeta,  kPinPages); cb_wait_front(kCbMeta,  kPinPages);

    const uint8_t*  lut_lo   = reinterpret_cast<const uint8_t*>(get_read_ptr(kCbLutLo));
    const uint8_t*  lut_hi   = reinterpret_cast<const uint8_t*>(get_read_ptr(kCbLutHi));
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(get_read_ptr(kCbMeta));
    const uint32_t* fc_table = meta_u32;        // [0..31]
    const uint32_t* init_st  = meta_u32 + 32u;  // [32..95]
    const uint32_t* lane_ofs = meta_u32 + 96u;  // [96..159]
    // P1-10: Capture exact CB1 & CB2 terminal-qword sentinels so ALL 8 CB boundaries (CB0..CB7) are audited per batch!
    const uint64_t lut_lo_tail_ref = reinterpret_cast<const uint64_t*>(lut_lo)[255u];
    const uint64_t lut_hi_tail_ref = reinterpret_cast<const uint64_t*>(lut_hi)[255u];

    constexpr uint32_t kCanaryU64Idx = 127u; // byte 1,016 inside 1,024 B 2-page CB slot

    for (uint32_t b = 0u; b < batch_cnt; ++b) {
        const uint32_t page_idx = batch_start + b;

        cb_reserve_back(kCbStreamIn, kStepPages);
        cb_reserve_back(kCbWorkA,    kStepPages);
        cb_reserve_back(kCbWorkB,    kStepPages);
        cb_reserve_back(kCbOutLo,    kStepPages);
        cb_reserve_back(kCbOutHi,    kStepPages);

        const uint32_t cb0_addr = get_write_ptr(kCbStreamIn);
        const uint32_t cb4_addr = get_write_ptr(kCbWorkA);
        const uint32_t cb5_addr = get_write_ptr(kCbWorkB);
        const uint32_t cb6_addr = get_write_ptr(kCbOutLo);
        const uint32_t cb7_addr = get_write_ptr(kCbOutHi);

        volatile uint64_t* c0 = reinterpret_cast<volatile uint64_t*>(cb0_addr);
        volatile uint64_t* c4 = reinterpret_cast<volatile uint64_t*>(cb4_addr);
        volatile uint64_t* c5 = reinterpret_cast<volatile uint64_t*>(cb5_addr);
        volatile uint64_t* c6 = reinterpret_cast<volatile uint64_t*>(cb6_addr);
        volatile uint64_t* c7 = reinterpret_cast<volatile uint64_t*>(cb7_addr);
        c0[kCanaryU64Idx] = kCanary;
        c4[kCanaryU64Idx] = kCanary;
        c5[kCanaryU64Idx] = kCanary;
        c6[kCanaryU64Idx] = kCanary;
        c7[kCanaryU64Idx] = kCanary;

        // Read <= 1,008 B word stream into CB0 (strictly preserving byte 1,016 canary!)
        noc_async_read(in_acc.get_noc_addr(page_idx, 0u), cb0_addr, 1008u);
        noc_async_read_barrier();

        const uint16_t* word_in = reinterpret_cast<const uint16_t*>(cb0_addr);
        uint16_t* out_lo        = reinterpret_cast<uint16_t*>(cb6_addr); // lanes 0..31 -> 256 * 2 B = 512 B
        uint16_t* out_hi        = reinterpret_cast<uint16_t*>(cb7_addr); // lanes 32..63 -> 256 * 2 B = 512 B

        for (uint32_t lane = 0u; lane < 64u; ++lane) {
            uint32_t x = init_st[lane];
            uint32_t w_idx = lane_ofs[lane];
            uint32_t gf2_xor = 0u;
            uint64_t u_first7 = 0ULL;

            for (uint32_t k = 0u; k < 7u; ++k) {
                const uint32_t slot = x & 4095u;
                const uint8_t sym   = (slot < 2048u) ? lut_lo[slot] : lut_hi[slot - 2048u];
                const uint32_t fc   = fc_table[sym];
                x = (fc & 0xFFFFu) * (x >> 12u) + slot - (fc >> 16u);
                if (x < 65536u) x = (x << 16u) | static_cast<uint32_t>(word_in[w_idx++]);
                gf2_xor ^= (static_cast<uint32_t>(sym) & 1u);
                u_first7 |= (static_cast<uint64_t>(sym) & 31ULL) << (k * 5u);
            }
            const uint32_t slot7 = x & 4095u;
            const uint8_t sym7   = (slot7 < 2048u) ? lut_lo[slot7] : lut_hi[slot7 - 2048u];
            const uint32_t fc7   = fc_table[sym7];
            x = (fc7 & 0xFFFFu) * (x >> 12u) + slot7 - (fc7 >> 16u);
            if (x < 65536u) x = (x << 16u) | static_cast<uint32_t>(word_in[w_idx++]);

            const uint32_t coset_bit = static_cast<uint32_t>(sym7) & 1u;
            const uint32_t u7        = (static_cast<uint32_t>(sym7) & ~1u) | gf2_xor;

            // P1-9: Emit 8-bit signed E8 half-integer coordinates (2*d_k + coset_bit in low byte; scale sideband separate)
            uint16_t* dst = (lane < 32u) ? (out_lo + lane * 8u) : (out_hi + (lane - 32u) * 8u);
            for (uint32_t k = 0u; k < 7u; ++k) {
                const int dk = static_cast<int>((u_first7 >> (k * 5u)) & 31ULL) - 16;
                const int twice = dk * 2 + static_cast<int>(coset_bit);
                dst[k] = static_cast<uint16_t>(twice & 0xFF);
            }
            const int d7 = static_cast<int>(u7) - 16;
            const int twice7 = d7 * 2 + static_cast<int>(coset_bit);
            dst[7u] = static_cast<uint16_t>(twice7 & 0xFF);
        }

        // P1-10: Verify ALL 8 CB tail sentinels (CB0, CB1, CB2, CB3/meta, CB4, CB5, CB6, CB7 -> 7/7 inter-CB boundaries!)
        const uint64_t lut_lo_tail_now = reinterpret_cast<const volatile uint64_t*>(lut_lo)[255u];
        const uint64_t lut_hi_tail_now = reinterpret_cast<const volatile uint64_t*>(lut_hi)[255u];
        const uint64_t canary_ok =
            ((c0[kCanaryU64Idx] == kCanary) &&
             (lut_lo_tail_now   == lut_lo_tail_ref) &&
             (lut_hi_tail_now   == lut_hi_tail_ref) &&
             (c_meta[255u]      == kCanary) &&
             (c4[kCanaryU64Idx] == kCanary) &&
             (c5[kCanaryU64Idx] == kCanary) &&
             (c6[kCanaryU64Idx] == kCanary) &&
             (c7[kCanaryU64Idx] == kCanary)) ? 1ULL : 0ULL;
        uint64_t* out_hi_u64 = reinterpret_cast<uint64_t*>(cb7_addr);
        out_hi_u64[64u] = canary_ok;
        out_hi_u64[65u] = kCanary;

        noc_async_write(cb6_addr, out_acc.get_noc_addr(page_idx, 0u),   512u);
        noc_async_write(cb7_addr, out_acc.get_noc_addr(page_idx, 512u), 528u);
        noc_async_write_barrier();

        cb_push_back(kCbStreamIn, kStepPages); cb_wait_front(kCbStreamIn, kStepPages); cb_pop_front(kCbStreamIn, kStepPages);
        cb_push_back(kCbWorkA,    kStepPages); cb_wait_front(kCbWorkA,    kStepPages); cb_pop_front(kCbWorkA,    kStepPages);
        cb_push_back(kCbWorkB,    kStepPages); cb_wait_front(kCbWorkB,    kStepPages); cb_pop_front(kCbWorkB,    kStepPages);
        cb_push_back(kCbOutLo,    kStepPages); cb_wait_front(kCbOutLo,    kStepPages); cb_pop_front(kCbOutLo,    kStepPages);
        cb_push_back(kCbOutHi,    kStepPages); cb_wait_front(kCbOutHi,    kStepPages); cb_pop_front(kCbOutHi,    kStepPages);
    }

    cb_pop_front(kCbLutLo, kPinPages);
    cb_pop_front(kCbLutHi, kPinPages);
    cb_pop_front(kCbMeta,  kPinPages);
}
