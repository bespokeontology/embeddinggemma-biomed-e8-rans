// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Gate+Up Compute Kernel
// Computes a = x[32,5120] @ U[5120,32] -> CB 2 (1 BF16 tile), then a @ C_tp^T[32,768] -> CB 16 (24 FP32 tiles) for w1 & w3!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"

void kernel_main() {
    const uint32_t slot_idx = get_arg_val<uint32_t>(0);

    cb_wait_front(6, 1);
    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(get_tile_address(6, 0));
    if (slot_u16[slot_idx] >= 0xFFFEu) return;

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);

    for (uint32_t p = 0u; p < 2u; ++p) {
        // Step 1: a = x @ U (160 K-tiles -> 1 BF16 tile in CB 2)
        if (p > 0u) pack_reconfig_data_format(16, 2);
        matmul_block_init(0, 1, 0, 1, 1, 4);
        tile_regs_acquire();
        for (uint32_t ch = 0u; ch < 40u; ++ch) {
            cb_wait_front(0, 4);
            cb_wait_front(1, 4);
            for (uint32_t k = 0u; k < 4u; ++k) {
                matmul_block(0, 1, k, k, 0, 0, 1, 1, 4);
            }
            cb_pop_front(0, 4);
            cb_pop_front(1, 4);
        }
        tile_regs_commit();
        cb_reserve_back(2, 1);
        tile_regs_wait();
        pack_tile(0, 2);
        tile_regs_release();
        cb_push_back(2, 1);

        // Step 2: lr_out = a @ C_tp^T (1 K-tile x 24 N-tiles -> 24 FP32 tiles in CB 16)
        cb_wait_front(2, 1);
        pack_reconfig_data_format(2, 16);
        matmul_block_init(2, 3, 0, 4, 1, 1);
        for (uint32_t nc = 0u; nc < 6u; ++nc) {
            cb_wait_front(3, 4);
            tile_regs_acquire();
            matmul_block(2, 3, 0, 0, 0, 0, 4, 1, 1);
            tile_regs_commit();
            cb_reserve_back(16, 4);
            tile_regs_wait();
            pack_block(0, 16, 4);
            tile_regs_release();
            cb_push_back(16, 4);
            cb_pop_front(3, 4);
        }
        cb_pop_front(2, 1);
    }
}
