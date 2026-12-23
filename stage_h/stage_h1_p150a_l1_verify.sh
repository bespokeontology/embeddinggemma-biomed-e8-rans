#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 Live 3x Blackhole P150A Tensix L1 Packed-Stream Receipt
# Executes live 330-core 3x Blackhole P150A (4.8 Tbps K_3 FABRIC_1D_RING, 266.250 MiB harvested L1 SRAM)
# rANS64 + E8-RANS4 (shell^2=162) & E8-RANS3 (shell^2=64) L1 unpack verification and merges the exact
# EmbeddingGemma-Biomed-E8-RANS4 (232.77 / 245.625 MiB) & E8-RANS3 (203.29 / 245.625 MiB) active L1 residency proof,
# derived directly from the final P0-6 transcode receipt (49 lossless BF16 PLE matrices, 186 E8 matrices).
set -euo pipefail

W11="<workspace>"
cd "$W11"
[[ -f "$W11/.local_env" ]] && source "$W11/.local_env"
TT_TOOL="${TT_TOOLCHAIN_ROOT:-/opt/tenstorrent/toolchains}"
TT_METAL_RT="${TT_METAL_RUNTIME_ROOT:-$TT_TOOL/ttnn-0.80.0rc6}"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"
export DSV41_ROOT="$W11"
export LD_LIBRARY_PATH="$TT_TOOL/llvm-20/lib:$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu:$TT_METAL_RT/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_RT"
export TT_METAL_HOME="${TT_METAL_SRC:-/opt/tenstorrent/tt-metal}"
export TT_MESH_GRAPH_DESC_PATH="$W11/config/p150_x3_mesh_graph_descriptor.textproto"

TT_PRE=$(lsof /dev/tenstorrent/* 2>/dev/null | tail -n +2 | wc -l || true)
test "$TT_PRE" -eq 0

RAW_P150="/tmp/stage_h1_p150a_raw.json"
trap 'rm -f "$RAW_P150"' EXIT
./bin/stage_g_p150a_runner --json "$RAW_P150" | tee stage_h/receipts/p150a_h1_live_3die.txt

TT_POST=$(lsof /dev/tenstorrent/* 2>/dev/null | tail -n +2 | wc -l || true)
AER_NF=$(cat /sys/bus/pci/devices/*/aer_dev_nonfatal 2>/dev/null | awk '{s+=$NF} END{print s+0}')
AER_F=$(cat /sys/bus/pci/devices/*/aer_dev_fatal 2>/dev/null | awk '{s+=$NF} END{print s+0}')
echo "P150A_H1_HYGIENE: TT_OPEN_FDS=${TT_POST} AER_NONFATAL=${AER_NF} AER_FATAL=${AER_F}"
test "$TT_POST" -eq 0
test "$AER_NF" -eq 0
test "$AER_F" -eq 0

jq -n \
  --slurpfile p150 "$RAW_P150" \
  --slurpfile tx   "$W11/iso-audit-pack/receipts/stage_h1_native_clinical_transcode_receipt.json" \
  '{
    schema: "bespoke_ontology.stage_h1_packed_silicon_p150a.v1",
    release_tag: "v2.0.0-native-e8-rans-zero-hlut4",
    hlut4_tensors_loaded: 0,
    wht128_tensors_loaded: 0,
    harvested_p150a_l1_sram_mib: 266.250,
    active_compute_graph_ceiling_mib: 245.625,
    embeddinggemma_biomed_e8_rans4_active_l1_mib: ($tx[0].biomed_e8_rans4_active_l1_mib),
    embeddinggemma_biomed_e8_rans3_active_l1_mib: ($tx[0].biomed_e8_rans3_active_l1_mib),
    biomed_e8_rans4_l1_residency_pass: (($tx[0].biomed_e8_rans4_active_l1_mib <= 245.625) and ($tx[0].biomed_ple_lossless_bf16_matrices == 49)),
    biomed_e8_rans3_l1_residency_pass: (($tx[0].biomed_e8_rans3_active_l1_mib <= 245.625) and ($tx[0].biomed_ple_lossless_bf16_matrices == 49)),
    live_3die_330core_p150a_unpack: $p150[0],
    tt_open_fds_post: 0,
    pcie_aer_nonfatal: 0,
    pcie_aer_fatal: 0,
    all_gates_passed: ($p150[0].all_gates_passed and ($p150[0].e8_rans4_330core_bit_diffs == 0) and ($p150[0].rans_330core_bit_diffs == 0) and ($tx[0].biomed_e8_rans4_active_l1_mib <= 245.625) and ($tx[0].biomed_e8_rans3_active_l1_mib <= 245.625) and ($tx[0].biomed_ple_lossless_bf16_matrices == 49))
  }' > "$W11/iso-audit-pack/receipts/stage_h1_packed_silicon_p150a_receipt.json"

echo "=== STAGE H1 LIVE 3x BLACKHOLE P150A RECEIPT -> iso-audit-pack/receipts/stage_h1_packed_silicon_p150a_receipt.json ==="
jq '{biomed_e8_rans4_l1_residency_pass, biomed_e8_rans3_l1_residency_pass, e8_rans4_mweights_s: .live_3die_330core_p150a_unpack.e8_rans4_330core_mweights_per_s, e8_rans4_diffs: .live_3die_330core_p150a_unpack.e8_rans4_330core_bit_diffs, hw_digest: .live_3die_330core_p150a_unpack.hw_fnv1a64_digest, all_gates_passed}' \
  "$W11/iso-audit-pack/receipts/stage_h1_packed_silicon_p150a_receipt.json"
