// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Down Reader (RISCV_1 / NOC_0)
// Streams z_tp[b, 768] (24 BF16 tiles) + C2_tp[eid, 768, 32] (24 BF16 tiles) -> CB 0 / CB 1,
// then streams U2^T[32, 5120] (160 BF16 tiles) -> CB 3 for exact activation-side C2 @ U2^T!

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t z_addr         = get_arg_val<uint32_t>(0);
    const uint32_t slot_ids_addr  = get_arg_val<uint32_t>(1);
    const uint32_t slot_ids_bytes = get_arg_val<uint32_t>(2);
    const uint32_t slot_idx       = get_arg_val<uint32_t>(3);
    const uint32_t b_local        = get_arg_val<uint32_t>(4);

    constexpr auto z_args   = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<z_args.next_compile_time_args_offset(), z_args.next_common_runtime_args_offset()>();
    constexpr auto u_args   = TensorAccessorArgs<ids_args.next_compile_time_args_offset(), ids_args.next_common_runtime_args_offset()>();
    constexpr auto c_args   = TensorAccessorArgs<u_args.next_compile_time_args_offset(),   u_args.next_common_runtime_args_offset()>();

    const auto z_acc   = TensorAccessor(z_args, z_addr, 2048);
    const auto ids_acc = TensorAccessor(ids_args, slot_ids_addr, slot_ids_bytes);

    cb_reserve_back(6, 1);
    const uint32_t scratch_ptr = get_write_ptr(6);
    noc_async_read(ids_acc.get_noc_addr(0, 0), scratch_ptr, slot_ids_bytes);
    noc_async_read_barrier();
    cb_push_back(6, 1);

    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(scratch_ptr);
    const uint32_t eid = slot_u16[slot_idx];
    if (eid >= 0xFFFEu) return;

    // Layer descriptor words [12]=u_layer_down, [13]=c_down_tp (set in write_layer_desc_to_slot_ids!)
    const volatile uint32_t* ldesc = reinterpret_cast<const volatile uint32_t*>(scratch_ptr + (slot_ids_bytes - 64u));
    const auto u_acc = TensorAccessor(u_args, ldesc[12], 2048);
    const auto c_acc = TensorAccessor(c_args, ldesc[13], 2048);

    const uint32_t z_base = b_local * 24u;
    const uint32_t c_base = eid * 24u;
    for (uint32_t k0 = 0u; k0 < 24u; k0 += 4u) {
        cb_reserve_back(0, 4);
        cb_reserve_back(1, 4);
        const uint32_t z_wr = get_write_ptr(0);
        const uint32_t c_wr = get_write_ptr(1);
        for (uint32_t k = 0u; k < 4u; ++k) {
            noc_async_read(z_acc.get_noc_addr(z_base + k0 + k, 0), z_wr + k * 2048u, 2048u);
            noc_async_read(c_acc.get_noc_addr(c_base + k0 + k, 0), c_wr + k * 2048u, 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(0, 4);
        cb_push_back(1, 4);
    }

    for (uint32_t n0 = 0u; n0 < 160u; n0 += 4u) {
        cb_reserve_back(3, 4);
        const uint32_t u_wr = get_write_ptr(3);
        for (uint32_t n = 0u; n < 4u; ++n) {
            noc_async_read(u_acc.get_noc_addr(n0 + n, 0), u_wr + n * 2048u, 2048u);
        }
        noc_async_read_barrier();
        cb_push_back(3, 4);
    }
}
