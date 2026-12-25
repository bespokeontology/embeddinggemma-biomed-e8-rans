// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: Activation-Side Rank-24 Gate+Up Reader (RISCV_1 / NOC_0)
// Streams x[b, 5120] (160 BF16 tiles) + U_layer_{w1,w3}[5120, 32] (160 BF16 tiles) -> CB 0 / CB 1,
// then streams C_{w1,w3}_tp^T[eid, 32, 768] (24 BF16 tiles) -> CB 3 for exact activation-side C @ U^T!

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t act_addr        = get_arg_val<uint32_t>(0);
    const uint32_t slot_ids_addr   = get_arg_val<uint32_t>(1);
    const uint32_t slot_ids_bytes  = get_arg_val<uint32_t>(2);
    const uint32_t slot_idx        = get_arg_val<uint32_t>(3); // slot_start + b
    const uint32_t b_local         = get_arg_val<uint32_t>(4);
    const uint32_t act_slot_stride = get_arg_val<uint32_t>(5); // 0 for decode, 160 for compact prefill

    constexpr auto act_args = TensorAccessorArgs<0>();
    constexpr auto ids_args = TensorAccessorArgs<act_args.next_compile_time_args_offset(), act_args.next_common_runtime_args_offset()>();
    constexpr auto u_args   = TensorAccessorArgs<ids_args.next_compile_time_args_offset(), ids_args.next_common_runtime_args_offset()>();
    constexpr auto c_args   = TensorAccessorArgs<u_args.next_compile_time_args_offset(),   u_args.next_common_runtime_args_offset()>();

    const auto act_acc = TensorAccessor(act_args, act_addr, 2048);
    const auto ids_acc = TensorAccessor(ids_args, slot_ids_addr, slot_ids_bytes);

    cb_reserve_back(6, 1);
    const uint32_t scratch_ptr = get_write_ptr(6);
    noc_async_read(ids_acc.get_noc_addr(0, 0), scratch_ptr, slot_ids_bytes);
    noc_async_read_barrier();
    cb_push_back(6, 1);

    const volatile uint16_t* slot_u16 = reinterpret_cast<const volatile uint16_t*>(scratch_ptr);
    const uint32_t eid = slot_u16[slot_idx];
    if (eid >= 0xFFFEu) return;

    // Layer descriptor words [10]=u_layer_gu, [11]=c_gu_tp (set in write_layer_desc_to_slot_ids!)
    const volatile uint32_t* ldesc = reinterpret_cast<const volatile uint32_t*>(scratch_ptr + (slot_ids_bytes - 64u));
    const auto u_acc = TensorAccessor(u_args, ldesc[10], 2048);
    const auto c_acc = TensorAccessor(c_args, ldesc[11], 2048);

    const uint32_t act_base = b_local * act_slot_stride;
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t u_base = p * 160u;
        for (uint32_t k0 = 0u; k0 < 160u; k0 += 4u) {
            cb_reserve_back(0, 4);
            cb_reserve_back(1, 4);
            const uint32_t a_wr = get_write_ptr(0);
            const uint32_t u_wr = get_write_ptr(1);
            for (uint32_t k = 0u; k < 4u; ++k) {
                noc_async_read(act_acc.get_noc_addr(act_base + k0 + k, 0), a_wr + k * 2048u, 2048u);
                noc_async_read(u_acc.get_noc_addr(u_base   + k0 + k, 0), u_wr + k * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(0, 4);
            cb_push_back(1, 4);
        }

        const uint32_t c_base = (eid * 2u + p) * 24u;
        for (uint32_t n0 = 0u; n0 < 24u; n0 += 4u) {
            cb_reserve_back(3, 4);
            const uint32_t c_wr = get_write_ptr(3);
            for (uint32_t n = 0u; n < 4u; ++n) {
                noc_async_read(c_acc.get_noc_addr(c_base + n0 + n, 0), c_wr + n * 2048u, 2048u);
            }
            noc_async_read_barrier();
            cb_push_back(3, 4);
        }
    }
}
