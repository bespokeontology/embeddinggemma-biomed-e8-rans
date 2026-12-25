# Negative-control and CLI fail-closed runner for CA-21D-STAGE-I-M4-KVBLK-V3-KDL-LEAN4.
# Zero Python. Defaults to the tracked production binary; set VERIFIER_BIN to test an
# alternate build (for example the O3 or ASan/UBSan build under /dev/shm). Set RUN_SUFFIX
# to keep separate matrix/log files per build.
# Run with: VERIFIER_BIN=/dev/shm/ca_verifier_m4/ca_verifier_m4_o3 bash stage_i_m4/receipts/cards_ca21/run_controls.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
cd "$REPO"
REL="stage_i_m4/receipts/cards_ca21"
FLAG="--stage-i-m4-receipt"
GATE_TAG="CA-STAGE-I-M4-GATE"
FAIL_TAG="CA-STAGE-I-M4-FAIL"
GATE_ID="CA-21D-STAGE-I-M4-KVBLK-V3-KDL-LEAN4"
REAL="iso-audit-pack/receipts/stage_i_m4_kvblk_v3_kdl_lean4_receipt.json"

expected_check() {
  case "$1" in
    01_wrong_receipt_id) echo "receipt_id_eq_stage_i_m4_kvblk_v3_box3d_kdl_lean4_v2_1_0" ;;
    02_wrong_release_tag) echo "release_tag_eq_v2_1_0_stage_i_passive_3d_kvblk_v3_e8_kdl" ;;
    03_wrong_superpage_bytes) echo "kvblk_v3_superpage_bytes_eq_8192" ;;
    04_swa_nonzero) echo "swa_files_on_disk_eq_0" ;;
    05_v2_fallback_false) echo "kvblk_v2_fallback_preserved_eq_true" ;;
    06_kdl_l1_wrong) echo "kdl_est_total_l1_bytes_eq_15728640" ;;
    07_taint_dot_nonzero) echo "kdl_taint_exec_dot_max_eq_0_0" ;;
    08_immutable_prefix_mutated) echo "immutable_prefix_bytes_mutated_eq_0" ;;
    09_theorems_short) echo "lean4_theorems_proved_eq_6" ;;
    10_sorry_nonzero) echo "lean4_sorry_count_eq_0" ;;
    11_nanoda_false) echo "nanoda_independent_replay_pass_eq_true" ;;
    12_all_pass_false) echo "all_pass_eq_true" ;;
    *) echo "unknown_control" ;;
  esac
}

BIN="${VERIFIER_BIN:-bin/california_statutory_verifier}"
SUFFIX="${RUN_SUFFIX:-}"
DOC="iso-audit-pack/CALIFORNIA_STATUTORY_CONFORMITY.md"
ISO="iso-audit-pack/receipts/iso_technical_evidence_receipt.json"
CONTROLS="$REL/controls"
MATRIX="$REL/controls_matrix${SUFFIX}.tsv"
LOG="$REL/controls_run${SUFFIX}.log"
TMP="$(mktemp -d /dev/shm/ca_controls_m4_XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

: > "$MATRIX"
: > "$LOG"
printf 'control\tflag\texit\tgate_status\tgate_id_fail\texpected_check\tobserved_expected_check\tstderr_bytes\tjson_overall_pass\tresult\n' >> "$MATRIX"

pass=0
total=0
for control in "$CONTROLS"/*.json; do
  name="$(basename "$control" .json)"
  expected="$(expected_check "$name")"
  total=$((total + 1))
  out="$TMP/$name.stdout.txt"
  err="$TMP/$name.stderr.txt"
  js="$TMP/$name.json"
  printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$control" "$js" >> "$LOG"
  "$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$control" --json "$js" > "$out" 2> "$err"
  rc=$?
  gate_line="$(grep -F "[$GATE_TAG]" "$out" | tail -1)"
  gate_status="none"
  case "$gate_line" in
    *"status=FAIL"*) gate_status="FAIL" ;;
    *"status=PASS"*) gate_status="PASS" ;;
  esac
  gate_id_fail="no"
  if grep -F "[FAIL] $GATE_ID" "$out" > /dev/null; then
    gate_id_fail="yes"
  fi
  exp_ok="no"
  if grep -F "[$FAIL_TAG] $expected:" "$err" > /dev/null; then
    exp_ok="yes"
  fi
  err_bytes="$(wc -c < "$err")"
  json_overall="none"
  if grep -F '"overall_pass": false' "$js" > /dev/null 2>&1; then
    json_overall="false"
  elif grep -F '"overall_pass": true' "$js" > /dev/null 2>&1; then
    json_overall="true"
  fi
  result="FAIL"
  if [ "$rc" -eq 1 ] && [ "$gate_status" = "FAIL" ] && [ "$gate_id_fail" = "yes" ] && [ "$exp_ok" = "yes" ] && [ "$json_overall" = "false" ]; then
    result="PASS"
    pass=$((pass + 1))
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$FLAG" "$rc" "$gate_status" "$gate_id_fail" "$expected" "$exp_ok" "$err_bytes" "$json_overall" "$result" >> "$MATRIX"
  printf 'RESULT control=%s exit=%s gate=%s gate_id_fail=%s expected=%s observed=%s stderr_bytes=%s json_overall=%s result=%s\n' "$name" "$rc" "$gate_status" "$gate_id_fail" "$expected" "$exp_ok" "$err_bytes" "$json_overall" "$result" >> "$LOG"
  printf '  gate: %s\n' "$gate_line" >> "$LOG"
  sed 's/^/  stderr: /' "$err" >> "$LOG"
done

# Valid real receipt must PASS with exit 0 and overall_pass=true.
printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$REAL" "$TMP/real.json" >> "$LOG"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$REAL" --json "$TMP/real.json" > "$TMP/real.stdout.txt" 2> "$TMP/real.stderr.txt"
real_rc=$?
real_gate="$(grep -F "[$GATE_TAG]" "$TMP/real.stdout.txt" | tail -1)"
real_ok="no"
if [ "$real_rc" -eq 0 ] && grep -F '"overall_pass": true' "$TMP/real.json" > /dev/null 2>&1 && grep -F '"stage_i_m4_gate_passed": true' "$TMP/real.json" > /dev/null 2>&1; then
  case "$real_gate" in
    *"status=PASS"*) real_ok="yes" ;;
  esac
fi
printf 'RESULT valid_real_receipt exit=%s gate=%s result=%s\n' "$real_rc" "$real_gate" "$real_ok" >> "$LOG"
printf '  real_gate: %s\n' "$real_gate" >> "$LOG"
sed 's/^/  real_stderr: /' "$TMP/real.stderr.txt" >> "$LOG"

# Missing path argument must exit 2 with a CA-STATUTORY-FAIL diagnostic.
"$BIN" --doc "$DOC" "$FLAG" > "$TMP/missing.stdout.txt" 2> "$TMP/missing.stderr.txt"
missing_rc=$?
missing_ok="no"
if [ "$missing_rc" -eq 2 ] && grep -F "[CA-STATUTORY-FAIL] $FLAG requires a receipt path argument" "$TMP/missing.stderr.txt" > /dev/null; then
  missing_ok="yes"
fi
printf 'RESULT missing_path_arg exit=%s result=%s\n' "$missing_rc" "$missing_ok" >> "$LOG"
sed 's/^/  missing_stderr: /' "$TMP/missing.stderr.txt" >> "$LOG"

# Nonexistent receipt path must fail closed with exit 1 and a receipt_readable failure.
printf 'CMD: %s --doc %s --iso-receipt %s %s %s --json %s\n' "$BIN" "$DOC" "$ISO" "$FLAG" "$TMP/does_not_exist_receipt.json" "$TMP/nonexist.json" >> "$LOG"
"$BIN" --doc "$DOC" --iso-receipt "$ISO" "$FLAG" "$TMP/does_not_exist_receipt.json" --json "$TMP/nonexist.json" > "$TMP/nonexist.stdout.txt" 2> "$TMP/nonexist.stderr.txt"
nonexist_rc=$?
nonexist_gate="$(grep -F "[$GATE_TAG]" "$TMP/nonexist.stdout.txt" | tail -1)"
nonexist_ok="no"
if [ "$nonexist_rc" -eq 1 ] && grep -F "[$FAIL_TAG] receipt_readable:" "$TMP/nonexist.stderr.txt" > /dev/null && grep -F '"overall_pass": false' "$TMP/nonexist.json" > /dev/null 2>&1; then
  nonexist_ok="yes"
fi
printf 'RESULT nonexistent_path exit=%s gate=%s result=%s\n' "$nonexist_rc" "$nonexist_gate" "$nonexist_ok" >> "$LOG"
sed 's/^/  nonexist_stderr: /' "$TMP/nonexist.stderr.txt" >> "$LOG"

printf 'SUMMARY stage=stage_i_m4 bin=%s controls=%d/%d valid_real_receipt=%s missing_path_arg_exit2=%s nonexistent_path_exit1=%s\n' "$BIN" "$pass" "$total" "$real_ok" "$missing_ok" "$nonexist_ok" | tee -a "$LOG"
if [ "$pass" -ne "$total" ]; then
  exit 1
fi
case "$real_ok" in yes) ;; *) exit 1 ;; esac
case "$missing_ok" in yes) ;; *) exit 1 ;; esac
case "$nonexist_ok" in yes) ;; *) exit 1 ;; esac
exit 0
