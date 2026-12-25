// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: 100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 Weight Feeder & Partial Writer (RISCV_0 / NOC_1)
// Streams self-contained 10,752 B/superblock pages (8,192 B nib4 + 256 B coset + 1,024 B sf_bf16 + 256 B col_rms_bf16 + 1,024 B inline outliers):
//   CB 4: 2 x 4096 B nib4 tiles/sb
//   CB 5: 2 x 4096 B expanded FP32 sf tiles/sb (per-N-column exact E8 scales)
//   CB 3: 2 x 4096 B expanded UInt32 coset bitmask tiles/sb (exact 8-elem K-block coset bits)
//   CB 2: 4 x 4096 B expanded FP32 col_rms tiles/sb (broadcast across N columns)
//   CB 7: 1 x 1024 B inline sparse outliers/sb (patched by UNPACK directly into CB 1 BF16 tiles!)

#include "api/dataflow/dataflow_api.h"

static inline __attribute__((always_inline)) void expand_e8_sf_tile(
    const volatile uint32_t* sf_bf16_u32,
    uint64_t* dst_u64)
{
    for (uint32_t kl = 0u; kl < 2u; ++kl) {
        const uint32_t f_even_base = kl * 256u;
        const uint32_t f_odd_base  = kl * 256u + 128u;
        for (uint32_t nt_sub = 0u; nt_sub < 4u; ++nt_sub) {
            const volatile uint32_t* src_lo = sf_bf16_u32 + kl * 64u + nt_sub * 16u;
            const volatile uint32_t* src_hi = src_lo + 8u;
            uint64_t* f0 = dst_u64 + f_even_base + nt_sub * 32u;
            uint64_t* f1 = dst_u64 + f_odd_base  + nt_sub * 32u;
            #pragma GCC unroll 8
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint32_t w = src_lo[c];
                const uint64_t pair = (uint64_t(w & 0xFFFFu) << 16u) | (uint64_t(w & 0xFFFF0000u) << 32u);
                f0[ 0u + c] = pair;
                f0[ 8u + c] = pair;
                f0[16u + c] = pair;
                f0[24u + c] = pair;
            }
            #pragma GCC unroll 8
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint32_t w = src_hi[c];
                const uint64_t pair = (uint64_t(w & 0xFFFFu) << 16u) | (uint64_t(w & 0xFFFF0000u) << 32u);
                f1[ 0u + c] = pair;
                f1[ 8u + c] = pair;
                f1[16u + c] = pair;
                f1[24u + c] = pair;
            }
        }
    }
}

static inline __attribute__((always_inline)) void expand_e8_col_rms_tile(
    const volatile uint16_t* rms32,
    uint64_t* dst_u64)
{
    // Face 0 (rows 0..15, cols 0..15) and Face 1 (rows 0..15, cols 16..31)
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t f32 = uint32_t(rms32[r]) << 16u;
        const uint64_t pair = uint64_t(f32) | (uint64_t(f32) << 32u);
        uint64_t* f0 = dst_u64 + r * 8u;
        uint64_t* f1 = dst_u64 + 128u + r * 8u;
        #pragma GCC unroll 8
        for (uint32_t c = 0u; c < 8u; ++c) {
            f0[c] = pair;
            f1[c] = pair;
        }
    }
    // Face 2 (rows 16..31, cols 0..15) and Face 3 (rows 16..31, cols 16..31)
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t f32 = uint32_t(rms32[16u + r]) << 16u;
        const uint64_t pair = uint64_t(f32) | (uint64_t(f32) << 32u);
        uint64_t* f2 = dst_u64 + 256u + r * 8u;
        uint64_t* f3 = dst_u64 + 384u + r * 8u;
        #pragma GCC unroll 8
        for (uint32_t c = 0u; c < 8u; ++c) {
            f2[c] = pair;
            f3[c] = pair;
        }
    }
}

static inline __attribute__((always_inline)) void expand_e8_coset_tile(
    const volatile uint32_t* cos_half_u32, // 128 B pre-swizzled [4 g][32 cn]
    uint64_t* dst_u64)
{
    for (uint32_t g = 0u; g < 4u; ++g) {
        const volatile uint32_t* g_src = cos_half_u32 + g * 8u;
        const uint32_t face_lo = (g >= 2u) ? 2u : 0u;
        const uint32_t face_hi = face_lo + 1u;
        const uint32_t row0    = (g & 1u) * 8u;
        uint64_t row_p[8];
        #pragma GCC unroll 4
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t w4 = g_src[q];
            row_p[q * 2u + 0u] = uint64_t(w4 & 0xFFu) | (uint64_t((w4 >> 8u) & 0xFFu) << 32u);
            row_p[q * 2u + 1u] = uint64_t((w4 >> 16u) & 0xFFu) | (uint64_t(w4 >> 24u) << 32u);
        }
        uint64_t* f_lo = dst_u64 + face_lo * 128u + row0 * 8u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint64_t* d = f_lo + r * 8u;
            #pragma GCC unroll 8
            for (uint32_t k = 0u; k < 8u; ++k) d[k] = row_p[k];
        }
        #pragma GCC unroll 4
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t w4 = g_src[4u + q];
            row_p[q * 2u + 0u] = uint64_t(w4 & 0xFFu) | (uint64_t((w4 >> 8u) & 0xFFu) << 32u);
            row_p[q * 2u + 1u] = uint64_t((w4 >> 16u) & 0xFFu) | (uint64_t(w4 >> 24u) << 32u);
        }
        uint64_t* f_hi = dst_u64 + face_hi * 128u + row0 * 8u;
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint64_t* d = f_hi + r * 8u;
            #pragma GCC unroll 8
            for (uint32_t k = 0u; k < 8u; ++k) d[k] = row_p[k];
        }
    }
}

void kernel_main() {
    constexpr uint32_t kPageBytes  = 10752u;
    constexpr uint32_t kSbPerProj  = get_compile_time_arg_val(0);  // 240 (TP3)

    const uint32_t slot_ids_addr   = get_arg_val<uint32_t>(0);
    const uint32_t partials0_addr  = get_arg_val<uint32_t>(1);
    const uint32_t slot_start      = get_arg_val<uint32_t>(2);
    const uint32_t proj_idx        = get_arg_val<uint32_t>(3);  // 3=fused gate+up, 2=down
    const uint32_t nb4             = get_arg_val<uint32_t>(4);
    const uint32_t kt4_total       = get_arg_val<uint32_t>(5);
    const uint32_t kb4_start       = get_arg_val<uint32_t>(6);
    const uint32_t num_sb          = get_arg_val<uint32_t>(7);
    const uint32_t ks              = get_arg_val<uint32_t>(8);
    const uint32_t nt_total        = get_arg_val<uint32_t>(9);
    const uint32_t m_tiles_ws      = get_arg_val<uint32_t>(10);
    const uint32_t slot_ids_bytes  = get_arg_val<uint32_t>(11); // 1344
    const uint32_t batch_cnt       = get_arg_val<uint32_t>(12);
    const uint32_t partials1_addr  = get_arg_val<uint32_t>(13);

    constexpr auto p_args = TensorAccessorArgs<1>();
    constexpr auto i_args = TensorAccessorArgs<p_args.next_compile_time_args_offset(), p_args.next_common_runtime_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<i_args.next_compile_time_args_offset(), i_args.next_common_runtime_args_offset()>();
    constexpr auto h_args = TensorAccessorArgs<o_args.next_compile_time_args_offset(), o_args.next_common_runtime_args_offset()>();
    constexpr auto l_args = TensorAccessorArgs<h_args.next_compile_time_args_offset(), h_args.next_common_runtime_args_offset()>();

    const bool fused_gu      = (proj_idx == 3u);
    const uint32_t num_projs = fused_gu ? 2u : 1u;
    const uint32_t base_proj = fused_gu ? 0u : proj_idx;

    const auto ids_acc  = TensorAccessor(i_args, slot_ids_addr, slot_ids_bytes);
    const auto out_acc0 = TensorAccessor(o_args, partials0_addr, 4096);
    const auto out_acc1 = TensorAccessor(o_args, partials1_addr, 4096);

    cb_reserve_back(6, 1);
    const uint32_t scratch_ptr = get_write_ptr(6);
    noc_async_read(ids_acc.get_noc_addr(0, 0), scratch_ptr, slot_ids_bytes);
    noc_async_read_barrier();
    cb_push_back(6, 1);

    uint16_t local_eids[256];
    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(scratch_ptr);
    bool any_valid = false;
    for (uint32_t b = 0u; b < batch_cnt; ++b) {
        const uint16_t e = slot_u16[slot_start + b];
        local_eids[b] = e;
        if (e < 0xFFFEu) any_valid = true;
    }
    if (!any_valid) return;

    const volatile uint32_t* ldesc = reinterpret_cast<const volatile uint32_t*>(scratch_ptr + (slot_ids_bytes - 64u));
    const uint32_t lut_addr  = ldesc[8];
    const uint32_t layer_idx = ldesc[9];

    const auto pages_acc0 = TensorAccessor(p_args, ldesc[base_proj], kPageBytes);
    const auto pages_acc1 = TensorAccessor(p_args, ldesc[fused_gu ? 1u : base_proj], kPageBytes);
    const auto hot_acc0   = TensorAccessor(h_args, ldesc[5u + base_proj], kPageBytes);
    const auto hot_acc1   = TensorAccessor(h_args, ldesc[5u + (fused_gu ? 1u : base_proj)], kPageBytes);
    const auto lut_acc    = TensorAccessor(l_args, lut_addr, 512);

    const uint32_t lut_l1  = scratch_ptr + 1408u;
    const uint32_t meta_l1 = scratch_ptr + 1920u; // 3 x 1536 B = 4608 B ([coset 256 | sf 1024 | col_rms 256])
    noc_async_read(lut_acc.get_noc_addr(layer_idx, 0), lut_l1, 512u);
    noc_async_read_barrier();
    const volatile uint16_t* hot_lut = reinterpret_cast<const volatile uint16_t*>(lut_l1);

    const uint32_t local_sb_off  = nb4 * kt4_total + kb4_start;
    const uint32_t col_tile_base = nb4 * 4u;

    auto drain_out_step = [&](uint32_t b_done, uint32_t p_done) __attribute__((always_inline)) {
        cb_wait_front(16, 4);
        const uint32_t rd_l1 = get_read_ptr(16);
        const uint32_t out_tile_base = (ks * m_tiles_ws + b_done) * nt_total + col_tile_base;
        if (p_done == 0u) {
            for (uint32_t n = 0u; n < 4u; ++n) {
                noc_async_write(rd_l1 + n * 4096u, out_acc0.get_noc_addr(out_tile_base + n, 0), 4096u);
            }
        } else {
            for (uint32_t n = 0u; n < 4u; ++n) {
                noc_async_write(rd_l1 + n * 4096u, out_acc1.get_noc_addr(out_tile_base + n, 0), 4096u);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 4);
    };

    uint32_t prev_b = 0u, prev_p = 0u;
    bool has_prev = false;

    uint32_t b0 = 0u;
    while (b0 < batch_cnt) {
        const uint32_t expert_slot = local_eids[b0];
        if (expert_slot >= 0xFFFEu) { ++b0; continue; }
        uint32_t run_len = 1u;
        while (b0 + run_len < batch_cnt && local_eids[b0 + run_len] == expert_slot) ++run_len;

        const uint16_t hs = hot_lut[expert_slot];
        const int32_t hot_slot = (hs != 0xFFFFu) ? static_cast<int32_t>(hs) : -1;
        const uint32_t dram_pid_base = expert_slot * kSbPerProj + local_sb_off;
        const uint32_t hot_pid_base  = (hot_slot >= 0) ? (uint32_t(hot_slot) * kSbPerProj + local_sb_off) : 0u;

        for (uint32_t p = 0u; p < num_projs; ++p) {
            cb_reserve_back(4, 2u * num_sb);
            cb_reserve_back(7, num_sb);
            const uint32_t cb4_wr = get_write_ptr(4);
            const uint32_t cb7_wr = get_write_ptr(7);

            for (uint32_t sb = 0u; sb < num_sb; ++sb) {
                const uint32_t dram_pid = dram_pid_base + sb;
                const uint32_t hot_pid  = hot_pid_base + sb;
                auto read_slice = [&](uint32_t off, uint32_t dst_l1, uint32_t nbytes) __attribute__((always_inline)) {
                    if (p == 0u) {
                        if (hot_slot >= 0) noc_async_read(hot_acc0.get_noc_addr(hot_pid, off), dst_l1, nbytes);
                        else               noc_async_read(pages_acc0.get_noc_addr(dram_pid, off), dst_l1, nbytes);
                    } else {
                        if (hot_slot >= 0) noc_async_read(hot_acc1.get_noc_addr(hot_pid, off), dst_l1, nbytes);
                        else               noc_async_read(pages_acc1.get_noc_addr(dram_pid, off), dst_l1, nbytes);
                    }
                };
                read_slice(0u,    cb4_wr + sb * 8192u,   8192u); // nib0 + nib1
                read_slice(8192u, meta_l1 + sb * 1536u,  1536u); // coset(256) + sf(1024) + col_rms(256)
                read_slice(9728u, cb7_wr + sb * 1024u,   1024u); // inline outliers directly into CB 7!
            }
            noc_async_read_barrier();
            cb_push_back(7, num_sb);

            for (uint32_t sb = 0u; sb < num_sb; ++sb) {
                const uint32_t m_base = meta_l1 + sb * 1536u;
                const volatile uint32_t* cos_src = reinterpret_cast<const volatile uint32_t*>(m_base + 0u);
                const volatile uint32_t* sf_src  = reinterpret_cast<const volatile uint32_t*>(m_base + 256u);
                const volatile uint16_t* rms_src = reinterpret_cast<const volatile uint16_t*>(m_base + 1280u);

                cb_reserve_back(2, 4);
                cb_reserve_back(3, 2);
                cb_reserve_back(5, 2);
                const uint32_t cb2_wr = get_write_ptr(2);
                const uint32_t cb3_wr = get_write_ptr(3);
                const uint32_t cb5_wr = get_write_ptr(5);

                for (uint32_t k = 0u; k < 4u; ++k) {
                    expand_e8_col_rms_tile(rms_src + k * 32u, reinterpret_cast<uint64_t*>(cb2_wr + k * 4096u));
                }
                expand_e8_coset_tile(cos_src + 0u,  reinterpret_cast<uint64_t*>(cb3_wr + 0u));
                expand_e8_coset_tile(cos_src + 32u, reinterpret_cast<uint64_t*>(cb3_wr + 4096u));
                expand_e8_sf_tile(sf_src + 0u,   reinterpret_cast<uint64_t*>(cb5_wr + 0u));
                expand_e8_sf_tile(sf_src + 128u, reinterpret_cast<uint64_t*>(cb5_wr + 4096u));

                cb_push_back(2, 4);
                cb_push_back(3, 2);
                cb_push_back(4, 2);
                cb_push_back(5, 2);
            }

            for (uint32_t r = 0u; r < run_len; ++r) {
                if (has_prev) drain_out_step(prev_b, prev_p);
                prev_b = b0 + r;
                prev_p = p;
                has_prev = true;
            }
        }
        b0 += run_len;
    }

    if (has_prev) drain_out_step(prev_b, prev_p);
    noc_async_write_barrier();
}
