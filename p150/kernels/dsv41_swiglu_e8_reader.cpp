// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Native Zero-WHT128 Clamped SwiGLU(10.0) Partial Reader (RISCV_1 / NOC_0)
// Streams k_splits FP32 gate + up partial tiles into CB 0 / CB 1 (ZERO WHT128 Q_i load).

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t gate_addr     = get_arg_val<uint32_t>(0);
    const uint32_t up_addr       = get_arg_val<uint32_t>(1);
    const uint32_t nb4           = get_arg_val<uint32_t>(2);  // 0..5
    const uint32_t k_splits      = get_arg_val<uint32_t>(3);  // 18
    const uint32_t m_tiles_total = get_arg_val<uint32_t>(4);
    const uint32_t m_start       = get_arg_val<uint32_t>(5);
    const uint32_t m_cnt         = get_arg_val<uint32_t>(6);

    constexpr auto g_args = TensorAccessorArgs<0>();
    constexpr auto u_args = TensorAccessorArgs<g_args.next_compile_time_args_offset(), g_args.next_common_runtime_args_offset()>();

    const auto gate_acc = TensorAccessor(g_args, gate_addr, 4096);
    const auto up_acc   = TensorAccessor(u_args, up_addr, 4096);

    constexpr uint32_t nt_total = 24u;  // TP3: I_shard = 768 = 24 tiles (0.00% zero-padding)
    const uint32_t ks_stride = m_tiles_total * nt_total;
    for (uint32_t dm = 0; dm < m_cnt; ++dm) {
        const uint32_t m_base = (m_start + dm) * nt_total + nb4 * 4u;
        for (uint32_t nt_sub = 0; nt_sub < 4u; ++nt_sub) {
            cb_reserve_back(0, k_splits);
            cb_reserve_back(1, k_splits);
            const uint32_t g_wr = get_write_ptr(0);
            const uint32_t u_wr = get_write_ptr(1);
            uint32_t tile_id = m_base + nt_sub;
            for (uint32_t ks = 0; ks < k_splits; ++ks) {
                noc_async_read_tile(tile_id, gate_acc, g_wr + ks * 4096u);
                noc_async_read_tile(tile_id, up_acc,   u_wr + ks * 4096u);
                tile_id += ks_stride;
            }
            noc_async_read_barrier();
            cb_push_back(0, k_splits);
            cb_push_back(1, k_splits);
        }
    }
}
