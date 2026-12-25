// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Native Zero-HLUT4 E8-RANS4 -> BFLOAT8_B Hardware Tensix FPU Matmul Compute Kernel
// Direct Float16_b (CB 0) x Bfp8_b (CB 1) -> Float32 (CB 16) HiFi2+FP32acc matmul_block.
// ZERO SFPLUTFP32 dequant, ZERO format reconfig, ZERO WHT128, ZERO HLUT4.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    const uint32_t num_sb        = get_arg_val<uint32_t>(0);
    const uint32_t batch_cnt     = get_arg_val<uint32_t>(1);
    const uint32_t num_projs     = get_arg_val<uint32_t>(2);
    const uint32_t keep_act      = get_arg_val<uint32_t>(3);
    const uint32_t slot_start    = get_arg_val<uint32_t>(4);
    const uint32_t kt_core       = num_sb * 4u;
    const uint32_t total_w_tiles = num_sb * 16u;

    cb_wait_front(6, 1);
    const uint32_t scratch_addr = get_tile_address(6, 0);
    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(scratch_addr);
    uint16_t local_eids[256];
    bool any_valid = false;
    for (uint32_t b = 0u; b < batch_cnt; ++b) {
        const uint16_t e = slot_u16[slot_start + b];
        local_eids[b] = e;
        if (e < 0xFFFEu) any_valid = true;
    }
    if (!any_valid) return;

    // One-time HW config: matmul maps in0 (CB 0 Float16_b) -> SrcB, in1 (CB 1 Bfp8_b) -> SrcA, out (CB 16 Float32)
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);

    if (keep_act != 0u) cb_wait_front(0, kt_core);

    auto matmul_one_strip = [&]() __attribute__((always_inline)) {
        tile_regs_acquire();
        for (uint32_t inner_dim_idx = 0u; inner_dim_idx < kt_core; ++inner_dim_idx) {
            matmul_block(0, 1, inner_dim_idx, inner_dim_idx * 4u, 0, 0, 4, 1, kt_core);
        }
        tile_regs_commit();
        cb_reserve_back(16, 4);
        tile_regs_wait();
        pack_block(0, 16, 4);
        tile_regs_release();
        cb_push_back(16, 4);
    };

    auto matmul_two_strips = [&]() __attribute__((always_inline)) {
        tile_regs_acquire();
        for (uint32_t inner_dim_idx = 0u; inner_dim_idx < kt_core; ++inner_dim_idx) {
            matmul_block(0, 1, inner_dim_idx, inner_dim_idx * 4u, 0, 0, 4, 2, kt_core);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(16, 4);
        pack_block(0, 16, 4);
        cb_push_back(16, 4);
        cb_reserve_back(16, 4);
        pack_block(4, 16, 4);
        cb_push_back(16, 4);
        tile_regs_release();
    };

    const bool can_rt2 = (keep_act == 0u && num_projs == 2u);
    uint32_t cur_rt = 0u;
    uint32_t cb0_half = 0u;
    uint32_t b0 = 0u;
    while (b0 < batch_cnt) {
        const uint32_t expert_slot = local_eids[b0];
        if (expert_slot >= 0xFFFEu) { ++b0; continue; }
        uint32_t run_len = 1u;
        while (b0 + run_len < batch_cnt && local_eids[b0 + run_len] == expert_slot) ++run_len;

        const bool hold_2 = (can_rt2 && run_len == 2u && cb0_half == 0u);
        if (keep_act == 0u && run_len == 1u) cb_wait_front(0, kt_core);
        else if (hold_2)                     cb_wait_front(0, 2u * kt_core);

        for (uint32_t p = 0u; p < num_projs; ++p) {
            cb_wait_front(1, total_w_tiles);

            if (keep_act != 0u || run_len == 1u) {
                if (cur_rt != 1u) { matmul_block_init(0, 1, 0, 4, 1, kt_core); cur_rt = 1u; }
                for (uint32_t r = 0u; r < run_len; ++r) matmul_one_strip();
            } else if (hold_2) {
                if (cur_rt != 2u) { matmul_block_init(0, 1, 0, 4, 2, kt_core); cur_rt = 2u; }
                matmul_two_strips();
            } else if (can_rt2) {
                uint32_t r = 0u;
                while (r < run_len) {
                    if (cb0_half == 0u && r + 2u <= run_len) {
                        if (cur_rt != 2u) { matmul_block_init(0, 1, 0, 4, 2, kt_core); cur_rt = 2u; }
                        cb_wait_front(0, 2u * kt_core);
                        matmul_two_strips();
                        cb_pop_front(0, 2u * kt_core);
                        r += 2u;
                    } else {
                        if (cur_rt != 1u) { matmul_block_init(0, 1, 0, 4, 1, kt_core); cur_rt = 1u; }
                        cb_wait_front(0, kt_core);
                        matmul_one_strip();
                        cb_pop_front(0, kt_core);
                        cb0_half ^= 1u;
                        r += 1u;
                    }
                }
            } else {
                if (cur_rt != 1u) { matmul_block_init(0, 1, 0, 4, 1, kt_core); cur_rt = 1u; }
                for (uint32_t r = 0u; r < run_len; ++r) {
                    cb_wait_front(0, kt_core);
                    matmul_one_strip();
                    cb_pop_front(0, kt_core);
                }
            }
            cb_pop_front(1, total_w_tiles);
        }

        if (keep_act == 0u && run_len == 1u) {
            cb_pop_front(0, kt_core);
            if (can_rt2) cb0_half ^= 1u;
        } else if (hold_2) {
            cb_pop_front(0, 2u * kt_core);
        }
        b0 += run_len;
    }

    if (keep_act != 0u) cb_pop_front(0, kt_core);
}
