// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Down Compute Kernel
// Computes beta = z_tp[32,768] @ C2_tp[768,32] -> CB 2 (1 BF16 tile), then beta @ U2^T[32,5120] -> CB 16 (160 FP32 tiles)!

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

    // Step 1: beta = z_tp @ C2_tp (24 K-tiles -> 1 BF16 tile in CB 2)
    matmul_block_init(0, 1, 0, 1, 1, 4);
    tile_regs_acquire();
    for (uint32_t ch = 0u; ch < 6u; ++ch) {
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

    // Step 2: lr_down = beta @ U2^T (1 K-tile x 160 N-tiles -> 160 FP32 tiles in CB 16)
    cb_wait_front(2, 1);
    pack_reconfig_data_format(2, 16);
    matmul_block_init(2, 3, 0, 4, 1, 1);
    for (uint32_t nc = 0u; nc < 40u; ++nc) {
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
