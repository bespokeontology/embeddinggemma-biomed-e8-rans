// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Native Zero-HLUT4 E8-RANS4 -> BFLOAT8_B Hardware Weight Feeder & Partial Writer (RISCV_0 / NOC_1)
// 17,408 B/superblock = 16 contiguous 1,088 B Bfp8_b tiles streamed directly into CB 1 (ZERO SFPLUTFP32, ZERO WHT128, ZERO HLUT4).

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t kPageBytes  = 17408u;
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

    const uint32_t lut_l1 = scratch_ptr + 1408u;
    noc_async_read(lut_acc.get_noc_addr(layer_idx, 0), lut_l1, 512u);
    noc_async_read_barrier();
    const volatile uint16_t* hot_lut = reinterpret_cast<const volatile uint16_t*>(lut_l1);

    const uint32_t local_sb_off  = nb4 * kt4_total + kb4_start;
    const uint32_t col_tile_base = nb4 * 4u;
    const uint32_t total_w_tiles = num_sb * 16u;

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
            cb_reserve_back(1, total_w_tiles);
            const uint32_t cb1_wr = get_write_ptr(1);
            for (uint32_t sb = 0u; sb < num_sb; ++sb) {
                const uint32_t dst_l1 = cb1_wr + sb * kPageBytes;
                if (p == 0u) {
                    if (hot_slot >= 0) noc_async_read(hot_acc0.get_noc_addr(hot_pid_base + sb, 0u), dst_l1, kPageBytes);
                    else               noc_async_read(pages_acc0.get_noc_addr(dram_pid_base + sb, 0u), dst_l1, kPageBytes);
                } else {
                    if (hot_slot >= 0) noc_async_read(hot_acc1.get_noc_addr(hot_pid_base + sb, 0u), dst_l1, kPageBytes);
                    else               noc_async_read(pages_acc1.get_noc_addr(dram_pid_base + sb, 0u), dst_l1, kPageBytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(1, total_w_tiles);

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
