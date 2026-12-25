// SPDX-License-Identifier: Apache-2.0
// Blackhole P150A Tensix BRISC On-Die L1 SRAM 64-Shot Bit-Sliced [[144, 12, 12]] BB qLDPC Cleaner
// Strict Power-of-2 CB & Zero-Local-Stack Discipline:
//   - CB0..CB7 all have depth = 4 pages (power-of-2 modulo wrap) and EVERY reserve/push/wait/pop
//     uses uniform step = 2 pages so wr_ptr / rd_ptr strictly alternate {0, 2} (0 odd-slot wraps).
//   - Zero local BRISC array stack (0 B stack arrays: q_buf[144] and e_p2[144] eliminated; all 72-qword
//     halves operate directly in-place inside L1 CB0..CB7 with 7/7 boundary canaries verified).
//   - Supports BOTH:
//       * Compact DSV41 Co-Resident Mode: page_bytes = 512 B -> 8 CBs * 4 * 512 B = 16,384 B/core
//         (5.156 MiB across 330 harvested cores = 11x10 x 3 dies <= 19,392 B free bank-0 margin).
//       * Full 4-Tile Biomed Mode       : page_bytes = 2,048 B -> 8 CBs * 4 * 2,048 B = 65,536 B/core
//         (20.625 MiB across 330 harvested cores <= 46.160 MiB free L1 alongside EmbeddingGemma-Biomed).
//   - Supports mode=0 (3-Stage L->R F_2^3 2-vs-1 Majority matching tt_metal_p150a_tp3_bb144_kernels)
//     and mode=1 (2-Pass Zero-Syndrome Commit-or-Rollback MUX matching p150a_mi50_sram_bb144_2pass_osd_sweep).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kCbInQubits   = 0u;
constexpr uint32_t kCbAdjLut     = 1u;
constexpr uint32_t kCbHaloRx     = 2u;
constexpr uint32_t kCbHaloTx     = 3u;
constexpr uint32_t kCbSynWork    = 4u;
constexpr uint32_t kCbFlipMask   = 5u;
constexpr uint32_t kCbHplAccum   = 6u;
constexpr uint32_t kCbOutWitness = 7u;
constexpr uint32_t kStepPages    = 2u; // Strict uniform 2-page step on 4-page power-of-2 CBs
constexpr uint32_t kPageBytesIO  = 2048u;
constexpr uint64_t kCanaryMagic  = 0xCAFEBABEC0FFEE55ULL;

struct Bb144LutPacked {
    uint8_t hz_nbr[72][6];   // 432 B
    uint8_t q_to_z[144][3];  // 432 B
    uint8_t q_phase[144];    // 144 B
    uint8_t pad[16];         // total = 1,024 B (fits in 2 compact 512 B pages or 1 full tile)
};

static inline uint64_t q_half_at(const uint64_t* qL, const uint64_t* qR, uint8_t idx) {
    return (idx < 72u) ? qL[idx] : qR[idx - 72u];
}

static inline void compute_syn_72_split(
    const Bb144LutPacked* lut,
    const uint64_t* qL,
    const uint64_t* qR,
    uint64_t* syn_arr)
{
    for (uint32_t c = 0u; c < 72u; ++c) {
        const uint8_t* nb = lut->hz_nbr[c];
        syn_arr[c] = q_half_at(qL, qR, nb[0]) ^ q_half_at(qL, qR, nb[1])
                   ^ q_half_at(qL, qR, nb[2]) ^ q_half_at(qL, qR, nb[3])
                   ^ q_half_at(qL, qR, nb[4]) ^ q_half_at(qL, qR, nb[5]);
    }
}

static inline uint64_t nz_mask_72(const uint64_t* syn_arr) {
    uint64_t any = 0ULL;
    for (uint32_t c = 0u; c < 72u; ++c) any |= syn_arr[c];
    return any;
}
} // namespace

void kernel_main() {
    const uint32_t in_addr     = get_arg_val<uint32_t>(0);
    const uint32_t lut_addr    = get_arg_val<uint32_t>(1);
    const uint32_t out_addr    = get_arg_val<uint32_t>(2);
    const uint32_t batch_start = get_arg_val<uint32_t>(3);
    const uint32_t batch_cnt   = get_arg_val<uint32_t>(4);
    const uint32_t mode        = get_arg_val<uint32_t>(5); // 0 = 3-stage L->R F2^3, 1 = 2-pass commit-zero MUX
    const uint32_t compact_cb  = get_arg_val<uint32_t>(6); // 0 = 2048 B/page (64 KiB/core), 1 = 512 B/page (16 KiB/core)

    constexpr auto in_args  = TensorAccessorArgs<0>();
    constexpr auto lut_args = TensorAccessorArgs<in_args.next_compile_time_args_offset(),
                                                 in_args.next_common_runtime_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<lut_args.next_compile_time_args_offset(),
                                                 lut_args.next_common_runtime_args_offset()>();

    const auto in_acc  = TensorAccessor(in_args,  in_addr,  kPageBytesIO);
    const auto lut_acc = TensorAccessor(lut_args, lut_addr, 1024u);
    const auto out_acc = TensorAccessor(out_args, out_addr, kPageBytesIO);

    // 1. Load static 1,024 B [[144, 12, 12]] topology LUT into CB1 (2 pages = 1,024 B compact / 4,096 B full)
    cb_reserve_back(kCbAdjLut, kStepPages);
    const uint32_t lut_l1 = get_write_ptr(kCbAdjLut);
    noc_async_read(lut_acc.get_noc_addr(0u, 0u), lut_l1, 1024u);
    noc_async_read_barrier();
    cb_push_back(kCbAdjLut, kStepPages);
    cb_wait_front(kCbAdjLut, kStepPages);
    const Bb144LutPacked* lut = reinterpret_cast<const Bb144LutPacked*>(get_read_ptr(kCbAdjLut));

    const uint32_t cb_slot_bytes  = (compact_cb != 0u) ? 1024u : 4096u;
    const uint32_t canary_u64_idx = (cb_slot_bytes / 8u) - 1u;

    for (uint32_t b = 0u; b < batch_cnt; ++b) {
        const uint32_t page_idx = batch_start + b;

        // Uniform 2-page reserve across CB0, CB2, CB3, CB4, CB5, CB6, CB7 (wr_ptr in {0, 2} ONLY)
        cb_reserve_back(kCbInQubits,   kStepPages);
        cb_reserve_back(kCbHaloRx,     kStepPages);
        cb_reserve_back(kCbHaloTx,     kStepPages);
        cb_reserve_back(kCbSynWork,    kStepPages);
        cb_reserve_back(kCbFlipMask,   kStepPages);
        cb_reserve_back(kCbHplAccum,   kStepPages);
        cb_reserve_back(kCbOutWitness, kStepPages);

        const uint32_t cb0_addr = get_write_ptr(kCbInQubits);
        const uint32_t cb2_addr = get_write_ptr(kCbHaloRx);
        const uint32_t cb3_addr = get_write_ptr(kCbHaloTx);
        const uint32_t cb4_addr = get_write_ptr(kCbSynWork);
        const uint32_t cb5_addr = get_write_ptr(kCbFlipMask);
        const uint32_t cb6_addr = get_write_ptr(kCbHplAccum);
        const uint32_t cb7_addr = get_write_ptr(kCbOutWitness);

        // Plant L1 CB boundary canaries at the end of ALL 7 working 2-page slots (CB0, CB2..CB7)
        volatile uint64_t* c0 = reinterpret_cast<volatile uint64_t*>(cb0_addr);
        volatile uint64_t* c2 = reinterpret_cast<volatile uint64_t*>(cb2_addr);
        volatile uint64_t* c3 = reinterpret_cast<volatile uint64_t*>(cb3_addr);
        volatile uint64_t* c4 = reinterpret_cast<volatile uint64_t*>(cb4_addr);
        volatile uint64_t* c5 = reinterpret_cast<volatile uint64_t*>(cb5_addr);
        volatile uint64_t* c6 = reinterpret_cast<volatile uint64_t*>(cb6_addr);
        volatile uint64_t* c7 = reinterpret_cast<volatile uint64_t*>(cb7_addr);
        c0[canary_u64_idx] = kCanaryMagic;
        c2[canary_u64_idx] = kCanaryMagic;
        c3[canary_u64_idx] = kCanaryMagic;
        c4[canary_u64_idx] = kCanaryMagic;
        c5[canary_u64_idx] = kCanaryMagic;
        c6[canary_u64_idx] = kCanaryMagic;
        c7[canary_u64_idx] = kCanaryMagic;

        // Read 144 x uint64_t (1,152 B) directly into L1 CB halves with ZERO local BRISC stack array:
        //   - Compact mode (1,024 B/slot): qL = CB0[0..71] (576 B), qR = CB2[0..71] (576 B).
        //   - Full mode    (4,096 B/slot): qL = CB0[0..71], qR = CB0[72..143] (1,152 B <= 4,088 B).
        uint64_t* qL = reinterpret_cast<uint64_t*>(cb0_addr);
        uint64_t* qR = (compact_cb != 0u) ? reinterpret_cast<uint64_t*>(cb2_addr) : (qL + 72u);
        if (compact_cb != 0u) {
            noc_async_read(in_acc.get_noc_addr(page_idx, 0u),   cb0_addr, 576u);
            noc_async_read(in_acc.get_noc_addr(page_idx, 576u), cb2_addr, 576u);
            noc_async_read_barrier();
        } else {
            noc_async_read(in_acc.get_noc_addr(page_idx, 0u), cb0_addr, 1152u);
            noc_async_read_barrier();
        }

        uint64_t* tx_l1   = reinterpret_cast<uint64_t*>(cb3_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* syn_l1  = reinterpret_cast<uint64_t*>(cb4_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* flip_l1 = reinterpret_cast<uint64_t*>(cb5_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t* hpl_l1  = reinterpret_cast<uint64_t*>(cb6_addr); // 72 * 8 = 576 B <= 1,016 B
        uint64_t nz_final = 0ULL;

        if (mode == 0u) {
            // Mode 0: 3-Stage L->R F_2^3 2-vs-1 Majority Cleaner in-place on (qL, qR)
            compute_syn_72_split(lut, qL, qR, syn_l1);
            for (uint32_t stage = 0u; stage < 3u; ++stage) {
                const bool strict_3 = (stage == 0u);
                for (uint32_t q = 0u; q < 72u; ++q) {
                    const uint64_t s0 = syn_l1[lut->q_to_z[q][0]];
                    const uint64_t s1 = syn_l1[lut->q_to_z[q][1]];
                    const uint64_t s2 = syn_l1[lut->q_to_z[q][2]];
                    flip_l1[q] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                }
                for (uint32_t q = 0u; q < 72u; ++q) {
                    const uint64_t f = flip_l1[q];
                    if (f != 0ULL) {
                        qL[q] ^= f;
                        syn_l1[lut->q_to_z[q][0]] ^= f;
                        syn_l1[lut->q_to_z[q][1]] ^= f;
                        syn_l1[lut->q_to_z[q][2]] ^= f;
                    }
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint32_t q = 72u + idx;
                    const uint64_t s0 = syn_l1[lut->q_to_z[q][0]];
                    const uint64_t s1 = syn_l1[lut->q_to_z[q][1]];
                    const uint64_t s2 = syn_l1[lut->q_to_z[q][2]];
                    flip_l1[idx] = strict_3 ? (s0 & s1 & s2) : ((s0 & s1) | (s0 & s2) | (s1 & s2));
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint64_t f = flip_l1[idx];
                    if (f != 0ULL) {
                        const uint32_t q = 72u + idx;
                        qR[idx] ^= f;
                        syn_l1[lut->q_to_z[q][0]] ^= f;
                        syn_l1[lut->q_to_z[q][1]] ^= f;
                        syn_l1[lut->q_to_z[q][2]] ^= f;
                    }
                }
            }
            nz_final = nz_mask_72(syn_l1);
        } else {
            // Mode 1: Pass-1 Strict 3/3 + Pass-2 6-Phase Zero-Syndrome Commit-or-Rollback MUX (0 B stack)
            compute_syn_72_split(lut, qL, qR, syn_l1);
            for (uint32_t q = 0u; q < 72u; ++q) {
                flip_l1[q] = syn_l1[lut->q_to_z[q][0]] & syn_l1[lut->q_to_z[q][1]] & syn_l1[lut->q_to_z[q][2]];
                tx_l1[q]   = syn_l1[lut->q_to_z[72u + q][0]] & syn_l1[lut->q_to_z[72u + q][1]] & syn_l1[lut->q_to_z[72u + q][2]];
            }
            for (uint32_t q = 0u; q < 72u; ++q) {
                qL[q] ^= flip_l1[q];
                qR[q] ^= tx_l1[q];
            }
            compute_syn_72_split(lut, qL, qR, syn_l1);
            const uint64_t nz1 = nz_mask_72(syn_l1);
            nz_final = nz1;
            if (nz1 != 0ULL) {
                // Stage Pass-2 candidate (eL, eR) inside CB7[0..71] (576 B) and CB5[0..71] (576 B)
                uint64_t* eL = reinterpret_cast<uint64_t*>(cb7_addr);
                uint64_t* eR = flip_l1;
                for (uint32_t i = 0u; i < 72u; ++i) {
                    eL[i] = qL[i];
                    eR[i] = qR[i];
                }
                for (uint32_t phase = 0u; phase < 6u; ++phase) {
                    compute_syn_72_split(lut, eL, eR, hpl_l1);
                    for (uint32_t q = 0u; q < 72u; ++q) {
                        if (lut->q_phase[q] != phase) continue;
                        const uint64_t s0 = hpl_l1[lut->q_to_z[q][0]];
                        const uint64_t s1 = hpl_l1[lut->q_to_z[q][1]];
                        const uint64_t s2 = hpl_l1[lut->q_to_z[q][2]];
                        eL[q] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                    for (uint32_t idx = 0u; idx < 72u; ++idx) {
                        const uint32_t q = 72u + idx;
                        if (lut->q_phase[q] != phase) continue;
                        const uint64_t s0 = hpl_l1[lut->q_to_z[q][0]];
                        const uint64_t s1 = hpl_l1[lut->q_to_z[q][1]];
                        const uint64_t s2 = hpl_l1[lut->q_to_z[q][2]];
                        eR[idx] ^= ((s0 & s1) | (s0 & s2) | (s1 & s2));
                    }
                }
                // Final strict 3/3 cleanup on (eL, eR) using CB3 (tx_l1) as 576 B scratch
                compute_syn_72_split(lut, eL, eR, hpl_l1);
                for (uint32_t q = 0u; q < 72u; ++q) {
                    tx_l1[q] = hpl_l1[lut->q_to_z[q][0]] & hpl_l1[lut->q_to_z[q][1]] & hpl_l1[lut->q_to_z[q][2]];
                }
                for (uint32_t q = 0u; q < 72u; ++q) eL[q] ^= tx_l1[q];
                for (uint32_t idx = 0u; idx < 72u; ++idx) {
                    const uint32_t q = 72u + idx;
                    tx_l1[idx] = hpl_l1[lut->q_to_z[q][0]] & hpl_l1[lut->q_to_z[q][1]] & hpl_l1[lut->q_to_z[q][2]];
                }
                for (uint32_t idx = 0u; idx < 72u; ++idx) eR[idx] ^= tx_l1[idx];

                compute_syn_72_split(lut, eL, eR, hpl_l1);
                const uint64_t nz_cand   = nz_mask_72(hpl_l1);
                const uint64_t accept_p2 = nz1 & ~nz_cand; // 1-cycle Commit-or-Rollback MUX
                for (uint32_t i = 0u; i < 72u; ++i) {
                    qL[i] = (qL[i] & ~accept_p2) | (eL[i] & accept_p2);
                    qR[i] = (qR[i] & ~accept_p2) | (eR[i] & accept_p2);
                }
                nz_final = nz1 & nz_cand;
            }
        }

        // Stage output in CB7/CB6 and verify ALL 7 working CB boundary canaries AFTER output staging
        if (compact_cb != 0u) {
            uint64_t* outL = reinterpret_cast<uint64_t*>(cb7_addr);
            uint64_t* outR = reinterpret_cast<uint64_t*>(cb6_addr);
            for (uint32_t i = 0u; i < 72u; ++i) {
                outL[i] = qL[i];
                outR[i] = qR[i];
            }
            outR[72u] = nz_final;
            const uint64_t canary_ok =
                ((c0[canary_u64_idx] == kCanaryMagic) &&
                 (c2[canary_u64_idx] == kCanaryMagic) &&
                 (c3[canary_u64_idx] == kCanaryMagic) &&
                 (c4[canary_u64_idx] == kCanaryMagic) &&
                 (c5[canary_u64_idx] == kCanaryMagic) &&
                 (c6[canary_u64_idx] == kCanaryMagic) &&
                 (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
            outR[73u] = canary_ok;
            noc_async_write(cb7_addr, out_acc.get_noc_addr(page_idx, 0u),   576u);
            noc_async_write(cb6_addr, out_acc.get_noc_addr(page_idx, 576u), 592u); // 74 * 8 = 592 B <= 1,016 B
            noc_async_write_barrier();
        } else {
            uint64_t* outAll = reinterpret_cast<uint64_t*>(cb7_addr);
            for (uint32_t i = 0u; i < 72u; ++i) {
                outAll[i]       = qL[i];
                outAll[72u + i] = qR[i];
            }
            outAll[144u] = nz_final;
            const uint64_t canary_ok =
                ((c0[canary_u64_idx] == kCanaryMagic) &&
                 (c2[canary_u64_idx] == kCanaryMagic) &&
                 (c3[canary_u64_idx] == kCanaryMagic) &&
                 (c4[canary_u64_idx] == kCanaryMagic) &&
                 (c5[canary_u64_idx] == kCanaryMagic) &&
                 (c6[canary_u64_idx] == kCanaryMagic) &&
                 (c7[canary_u64_idx] == kCanaryMagic)) ? 1ULL : 0ULL;
            outAll[145u] = canary_ok;
            noc_async_write(cb7_addr, out_acc.get_noc_addr(page_idx, 0u), 1168u); // 146 * 8 = 1,168 B <= 4,088 B
            noc_async_write_barrier();
        }

        // Uniform 2-page push/wait/pop across ALL 7 working CBs -> exact modulo-4 wrap {0, 2}
        cb_push_back(kCbInQubits,   kStepPages); cb_wait_front(kCbInQubits,   kStepPages); cb_pop_front(kCbInQubits,   kStepPages);
        cb_push_back(kCbHaloRx,     kStepPages); cb_wait_front(kCbHaloRx,     kStepPages); cb_pop_front(kCbHaloRx,     kStepPages);
        cb_push_back(kCbHaloTx,     kStepPages); cb_wait_front(kCbHaloTx,     kStepPages); cb_pop_front(kCbHaloTx,     kStepPages);
        cb_push_back(kCbSynWork,    kStepPages); cb_wait_front(kCbSynWork,    kStepPages); cb_pop_front(kCbSynWork,    kStepPages);
        cb_push_back(kCbFlipMask,   kStepPages); cb_wait_front(kCbFlipMask,   kStepPages); cb_pop_front(kCbFlipMask,   kStepPages);
        cb_push_back(kCbHplAccum,   kStepPages); cb_wait_front(kCbHplAccum,   kStepPages); cb_pop_front(kCbHplAccum,   kStepPages);
        cb_push_back(kCbOutWitness, kStepPages); cb_wait_front(kCbOutWitness, kStepPages); cb_pop_front(kCbOutWitness, kStepPages);
    }

    cb_pop_front(kCbAdjLut, kStepPages);
}
