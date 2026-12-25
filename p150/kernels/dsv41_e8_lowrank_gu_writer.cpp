// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Gate+Up Writer (RISCV_0 / NOC_1)
// Drains 24 FP32 tiles for w1 into gate_partials[ks_lr] and 24 FP32 tiles for w3 into up_partials[ks_lr].

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t partials0_addr = get_arg_val<uint32_t>(0);
    const uint32_t partials1_addr = get_arg_val<uint32_t>(1);
    const uint32_t slot_idx       = get_arg_val<uint32_t>(2);
    const uint32_t b_local        = get_arg_val<uint32_t>(3);
    const uint32_t ks_lr          = get_arg_val<uint32_t>(4);  // k_splits_up (18)
    const uint32_t m_tiles_p      = get_arg_val<uint32_t>(5);

    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto out_acc0 = TensorAccessor(o_args, partials0_addr, 4096);
    const auto out_acc1 = TensorAccessor(o_args, partials1_addr, 4096);

    cb_wait_front(6, 1);
    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(get_read_ptr(6));
    if (slot_u16[slot_idx] >= 0xFFFEu) return;

    const uint32_t out_tile_base = (ks_lr * m_tiles_p + b_local) * 24u;
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t nc = 0u; nc < 6u; ++nc) {
            cb_wait_front(16, 4);
            const uint32_t rd_l1 = get_read_ptr(16);
            if (p == 0u) {
                for (uint32_t n = 0u; n < 4u; ++n) {
                    noc_async_write(rd_l1 + n * 4096u, out_acc0.get_noc_addr(out_tile_base + nc * 4u + n, 0), 4096u);
                }
            } else {
                for (uint32_t n = 0u; n < 4u; ++n) {
                    noc_async_write(rd_l1 + n * 4096u, out_acc1.get_noc_addr(out_tile_base + nc * 4u + n, 0), 4096u);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(16, 4);
        }
    }
    noc_async_write_barrier();
}
