// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Down Writer (RISCV_0 / NOC_1)
// Drains 160 FP32 tiles for w2 low-rank term into down_partials[ks_lr].

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t partials_addr = get_arg_val<uint32_t>(0);
    const uint32_t slot_idx      = get_arg_val<uint32_t>(1);
    const uint32_t b_local       = get_arg_val<uint32_t>(2);
    const uint32_t ks_lr         = get_arg_val<uint32_t>(3);  // k_splits_down (2)
    const uint32_t m_tiles_p     = get_arg_val<uint32_t>(4);

    constexpr auto o_args = TensorAccessorArgs<0>();
    const auto out_acc = TensorAccessor(o_args, partials_addr, 4096);

    cb_wait_front(6, 1);
    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(get_read_ptr(6));
    if (slot_u16[slot_idx] >= 0xFFFEu) return;

    const uint32_t out_tile_base = (ks_lr * m_tiles_p + b_local) * 160u;
    for (uint32_t nc = 0u; nc < 40u; ++nc) {
        cb_wait_front(16, 4);
        const uint32_t rd_l1 = get_read_ptr(16);
        for (uint32_t n = 0u; n < 4u; ++n) {
            noc_async_write(rd_l1 + n * 4096u, out_acc.get_noc_addr(out_tile_base + nc * 4u + n, 0), 4096u);
        }
        noc_async_writes_flushed();
        cb_pop_front(16, 4);
    }
    noc_async_write_barrier();
}
