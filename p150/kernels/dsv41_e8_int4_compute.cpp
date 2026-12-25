// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Wave 12 Milestone 3: 100% Native Zero-HLUT4 Zero-WHT128 4-Bit E8-Int4 SFPU Dequant + Outlier Patch + Matmul Compute Kernel
// Zero SFPLUTFP32, zero WHT128, zero HLUT4!
// Exact 6-instruction E8 SFPU formula: v = (float((u4 << 1) | coset) * 0.5f - 8.0f) * sf * col_rms -> Float16_b CB 1,
// followed by UNPACK exact BF16 inline outlier patch from CB 7 (~134 entries/sb) -> HiFi3+FP32acc matmul_block(0, 1).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"

#ifdef TRISC_MATH
#include "sfpi.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

template <int KT_LOCAL, int NT_SUB>
sfpi_inline sfpi::vFloat decode_e8_int4(const sfpi::vUInt& w, const sfpi::vUInt& cw) {
    constexpr int sh = 4 * (KT_LOCAL * 4 + NT_SUB);
    constexpr int sh_l = 28 - sh;
    constexpr int c_sh = KT_LOCAL * 4 + NT_SUB;
    constexpr int c_sh_l = 31 - c_sh;

    const sfpi::vUInt u4   = (sh_l > 0) ? ((w << sh_l) >> 28) : (w >> 28);
    const sfpi::vUInt cbit = (c_sh_l > 0) ? ((cw << c_sh_l) >> 31) : (cw >> 31);
    const sfpi::vUInt twice = (u4 << 1) | cbit;
    sfpi::vFloat v = sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(twice), sfpi::RoundMode::Nearest);
    return v * 0.5f - 8.0f;
}

template <int KT_LOCAL, int NT_SUB>
__attribute__((noinline)) void unpack_e8_int4_1nt() {
    constexpr int sc_base = (KT_LOCAL == 0) ? 224 : 240;

    #pragma GCC unroll 2
    for (int col_face = 0; col_face < 2; ++col_face) {
        #pragma GCC unroll 2
        for (int odd = 0; odd < 2; ++odd) {
            const int sc_idx   = sc_base + col_face * 8 + NT_SUB * 2 + odd;
            const int face_top = col_face * 8 + odd;
            const int face_bot = 16 + col_face * 8 + odd;

            #pragma GCC unroll 4
            for (int r_grp = 0; r_grp < 4; ++r_grp) {
                const int row_off = face_top + 2 * r_grp;
                const sfpi::vInt cw_i = sfpi::dst_reg[160 + row_off].mode<sfpi::DataLayout::I32>();
                const sfpi::vInt w_i  = sfpi::dst_reg[192 + row_off].mode<sfpi::DataLayout::I32>();
                sfpi::vFloat v = decode_e8_int4<KT_LOCAL, NT_SUB>(sfpi::as<sfpi::vUInt>(w_i), sfpi::as<sfpi::vUInt>(cw_i));
                v = v * sfpi::vFloat(sfpi::dst_reg[sc_idx]);
                v = v * sfpi::vFloat(sfpi::dst_reg[128 + row_off]);
                sfpi::dst_reg[NT_SUB * 32 + row_off] = v;
            }
            #pragma GCC unroll 4
            for (int r_grp = 0; r_grp < 4; ++r_grp) {
                const int row_off = face_bot + 2 * r_grp;
                const sfpi::vInt cw_i = sfpi::dst_reg[160 + row_off].mode<sfpi::DataLayout::I32>();
                const sfpi::vInt w_i  = sfpi::dst_reg[192 + row_off].mode<sfpi::DataLayout::I32>();
                sfpi::vFloat v = decode_e8_int4<KT_LOCAL, NT_SUB>(sfpi::as<sfpi::vUInt>(w_i), sfpi::as<sfpi::vUInt>(cw_i));
                v = v * sfpi::vFloat(sfpi::dst_reg[sc_idx]);
                v = v * sfpi::vFloat(sfpi::dst_reg[128 + row_off]);
                sfpi::dst_reg[NT_SUB * 32 + row_off] = v;
            }
        }
    }
}

}  // namespace ckernel::sfpu
#endif

#define CALL_E8_INT4_4NT(KL) \
    MATH((::ckernel::sfpu::unpack_e8_int4_1nt<KL, 0>())); \
    MATH((::ckernel::sfpu::unpack_e8_int4_1nt<KL, 1>())); \
    MATH((::ckernel::sfpu::unpack_e8_int4_1nt<KL, 2>())); \
    MATH((::ckernel::sfpu::unpack_e8_int4_1nt<KL, 3>()))

inline void pack_4nt_to_cb1(uint32_t base_tile) {
    tile_regs_wait();
    pack_tile<true>(0, 1, base_tile + 0u);
    pack_tile<true>(1, 1, base_tile + 1u);
    pack_tile<true>(2, 1, base_tile + 2u);
    pack_tile<true>(3, 1, base_tile + 3u);
    tile_regs_release();
}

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

    compute_kernel_hw_startup(4, 4, 1);
    reconfig_data_format_srca(4);
    copy_init(4);
    MATH((SFPU_BINARY_INIT(unused)));
    bool need_sfpu_reconfig = false;

    if (keep_act != 0u) cb_wait_front(0, kt_core);

    auto unpack_weights_to_cb1 = [&]() __attribute__((always_inline)) {
        if (need_sfpu_reconfig) {
            reconfig_full_operand(4, 4);
            pack_reconfig_data_format(1);
            reconfig_data_format_srca(4);
            copy_init(4);
            MATH((SFPU_BINARY_INIT(unused)));
        }
        cb_reserve_back(1, total_w_tiles);
        for (uint32_t sb = 0u; sb < num_sb; ++sb) {
            const uint32_t sb_base = sb * 16u;
            cb_wait_front(2, 4);
            cb_wait_front(3, 2);
            cb_wait_front(4, 2);
            cb_wait_front(5, 2);
            for (uint32_t half = 0u; half < 2u; ++half) {
                tile_regs_acquire();
                copy_tile(2, half * 2u + 0u, 4);
                copy_tile(3, half, 5);
                copy_tile(4, half, 6);
                copy_tile(5, half, 7);
                MATH((_llk_math_eltwise_sfpu_start_(0)));
                CALL_E8_INT4_4NT(0);
                MATH((_llk_math_eltwise_sfpu_done_()));
                tile_regs_commit();
                pack_4nt_to_cb1(sb_base + (half * 2u + 0u) * 4u);

                tile_regs_acquire();
                copy_tile(2, half * 2u + 1u, 4);
                copy_tile(3, half, 5);
                copy_tile(4, half, 6);
                copy_tile(5, half, 7);
                MATH((_llk_math_eltwise_sfpu_start_(0)));
                CALL_E8_INT4_4NT(1);
                MATH((_llk_math_eltwise_sfpu_done_()));
                tile_regs_commit();
                pack_4nt_to_cb1(sb_base + (half * 2u + 1u) * 4u);
            }
            cb_pop_front(2, 4);
            cb_pop_front(3, 2);
            cb_pop_front(4, 2);
            cb_pop_front(5, 2);
        }
        cb_push_back(1, total_w_tiles);
        cb_wait_front(1, total_w_tiles);

        // Apply exact BF16 sparse outliers (~134/sb) on UNPACK thread AFTER PACK completes & BEFORE matmul_block!
        cb_wait_front(7, num_sb);
        const uint32_t cb1_base = get_tile_address(1, 0);
        const uint32_t cb7_base = get_tile_address(7, 0);
        UNPACK(({
            volatile uint16_t* cb1_u16 = reinterpret_cast<volatile uint16_t*>(cb1_base);
            for (uint32_t sb = 0u; sb < num_sb; ++sb) {
                const volatile uint32_t* out_u32 = reinterpret_cast<const volatile uint32_t*>(cb7_base + sb * 1024u);
                const uint32_t n_out = out_u32[0];
                volatile uint16_t* sb_u16 = cb1_u16 + sb * 16384u;
                for (uint32_t i = 0u; i < n_out; ++i) {
                    const uint32_t e = out_u32[1u + i];
                    sb_u16[e & 0x3FFFu] = static_cast<uint16_t>(e >> 16u);
                }
                if (n_out > 0u) {
                    (void)sb_u16[out_u32[n_out] & 0x3FFFu];
                }
            }
            asm volatile("" ::: "memory");
        }));
        cb_pop_front(7, num_sb);
    };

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
            unpack_weights_to_cb1();
            reconfig_full_operand<SrcOrder::Reverse>(0, 1);
            pack_reconfig_data_format(1, 16);
            need_sfpu_reconfig = true;

            if (keep_act != 0u || run_len == 1u) {
                matmul_block_init(0, 1, 0, 4, 1, kt_core);
                for (uint32_t r = 0u; r < run_len; ++r) matmul_one_strip();
            } else if (hold_2) {
                matmul_block_init(0, 1, 0, 4, 2, kt_core);
                matmul_two_strips();
            } else if (can_rt2) {
                uint32_t cur_rt = 0u, r = 0u;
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
                matmul_block_init(0, 1, 0, 4, 1, kt_core);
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
