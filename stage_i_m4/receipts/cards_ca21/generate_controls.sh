# Deterministic tampered-control receipt generator for CA-21D-STAGE-I-M4-KVBLK-V3-KDL-LEAN4.
# Zero Python. Emits exactly 12 fail-closed negative controls under controls/.
# Run with: bash stage_i_m4/receipts/cards_ca21/generate_controls.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC="iso-audit-pack/receipts/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json"
OUT="stage_i_m4/receipts/cards_ca21/controls"
mkdir -p "$OUT"

emit() {
  # $1 = output file name, $2 = sed expression applied to the pristine receipt
  sed "$2" "$SRC" > "$OUT/$1"
}

# 01: wrong receipt_id
emit 01_wrong_receipt_id.json \
  's/"receipt_id": "stage_i_m4_kvblk_v3_box3d_kdl_lean4_v2_1_0"/"receipt_id": "stage_i_m4_wrong_receipt_id_v9_9_9"/'
# 02: wrong release_tag
emit 02_wrong_release_tag.json \
  's/"release_tag": "v2.1.0-stage-i-passive-3d-kvblk-v3-e8-kdl"/"release_tag": "v0.0.0-wrong-release-tag"/'
# 03: wrong superpage bytes (8192 -> 4096)
emit 03_wrong_superpage_bytes.json \
  's/"kvblk_v3_superpage_bytes": 8192/"kvblk_v3_superpage_bytes": 4096/'
# 04: nonzero SWA files on disk (0 -> 1)
emit 04_swa_nonzero.json \
  's/"swa_files_on_disk": 0/"swa_files_on_disk": 1/'
# 05: --kvblk-v2 fallback not preserved
emit 05_v2_fallback_false.json \
  's/"kvblk_v2_fallback_preserved": true/"kvblk_v2_fallback_preserved": false/'
# 06: wrong KDL EST L1 byte total (15728640 -> 15728641)
emit 06_kdl_l1_wrong.json \
  's/"kdl_est_total_l1_bytes": 15728640/"kdl_est_total_l1_bytes": 15728641/'
# 07: nonzero P_exec*P_taint dot (0.0 -> 1e-9)
emit 07_taint_dot_nonzero.json \
  's/"kdl_taint_exec_dot_max": 0.000000/"kdl_taint_exec_dot_max": 1.000000e-09/'
# 08: immutable prefix bytes mutated (0 -> 1)
emit 08_immutable_prefix_mutated.json \
  's/"immutable_prefix_bytes_mutated": 0/"immutable_prefix_bytes_mutated": 1/'
# 09: short Lean 4 theorem count (6 -> 5)
emit 09_theorems_short.json \
  's/"lean4_theorems_proved": 6/"lean4_theorems_proved": 5/'
# 10: nonzero Lean 4 sorry count (0 -> 1)
emit 10_sorry_nonzero.json \
  's/"lean4_sorry_count": 0/"lean4_sorry_count": 1/'
# 11: independent nanoda replay not passed
emit 11_nanoda_false.json \
  's/"nanoda_independent_replay_pass": true/"nanoda_independent_replay_pass": false/'
# 12: all_pass=false
emit 12_all_pass_false.json \
  's/"all_pass": true/"all_pass": false/'
