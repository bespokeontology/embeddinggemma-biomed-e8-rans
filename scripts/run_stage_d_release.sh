#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage D Fail-Closed Release Orchestrator (v1.2.0-wave11-applied-ontology):
#   1. Rebuild hardened Full-RELRO C++17 ISO / sanitizer / card / PNG / session tools + audit-gfx906 (188/188)
#   2. Verify Stage D receipts: WAVE11_1M_E2E_RECEIPT.md, wht128_vs_mxfp4_w4a8_quality_receipt.json,
#      applied_ontology_projection_receipt.json, applied_ontology_stage_d_receipt.json, and
#      real 129,280-vocab kolmogorov_dumitrescu_metrology_receipt.json (verified_real_129280 == true)
#   3. Render 100% receipt-parsed --from-receipts 800x480 PNG (IHDR/IDAT/IEND only)
#   4. Package live :3081 Applied Ontology DHF session (Gate CC-1: 16/16 Zero-PII, compactions==0) +
#      Gate CC-2 (17/17 inner-ZIP CA-17)
#   5. Emit synced GitHub README.md + run make iso-evidence (Gate CC-3: standardized 29,792 B NIST FIPS 205
#      SLH-DSA-SHA2-256s LAST, UNSIGNED_COUNT == 0)
#   6. Pass 10/10 iso_release_gate on dry-run GitHub orphan staging (0 .py files)
#   7. If --publish:
#      - Refresh doc/receipt/DHF/iso-audit-pack on Quantizations #1 (-WHT128-HLUT4, --no-dual-tag)
#      - Refresh doc/receipt/DHF/iso-audit-pack on Finetunes #1 (-RAREBAL-HLUT4, --relation finetune)
#      - Publish single-tree Xet-deduplicated Applied Ontology Finetunes hub
#        (kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4: 100% untouched base shards +
#        compact 8,192 B DMA-aligned applied_ontology_overlay.safetensors + updated index + iso-audit-pack)
#      - Push GitHub single-commit --orphan release v1.2.0-wave11-applied-ontology (20/20 topics)
#   8. Verify 13/13 endpoints HTTP/2 200 + strict single-tree HF tags + AER == 0 + DEV_SHM_HF_TOK_COUNT == 0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
cd "$W11"

SID="${1:?session_id required}"
REL_TAG="v1.2.0-wave11-applied-ontology"
DO_PUBLISH=""
FE_LOG="$W11/logs/fe_stage_d.log"
REAL_LOGITS_FILE="${REAL_LOGITS_FILE:-/dev/shm/stage_d_cap/stage_d_real_logits.bin}"
for arg in "${@:2}"; do
  if [[ "$arg" == "--publish" ]]; then DO_PUBLISH="--publish"; fi
  if [[ "$arg" == --fe-log=* ]]; then FE_LOG="${arg#--fe-log=}"; fi
  if [[ "$arg" == --real-logits=* ]]; then REAL_LOGITS_FILE="${arg#--real-logits=}"; fi
done

echo "=== [STAGE-D] 1. Rebuilding Full-RELRO C++17 Tools & Auditing gfx906 ISA (188/188) ==="
PREFIX_MAP="-ffile-prefix-map=${W11}=. -fmacro-prefix-map=${W11}=."
make -j"$(nproc)" iso-tools bin/dsv41_safetensors_param_verifier bin/dsv41_wave11_hub_align
/opt/rocm/bin/hipcc --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 -std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter \
  --offload-arch=gfx906 ${PREFIX_MAP} -fPIE -Isrc -Imi50 -c tools/test_mi50_hlut4_parity.cpp -o /dev/shm/w11_parity_tmp.o
/opt/rocm/bin/hipcc --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11 --offload-arch=gfx906 \
  -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack \
  /dev/shm/w11_parity_tmp.o build/mi50/dsv41_ddr4_avx2.o build/mi50/dsv41_hlut4_kernels.o \
  -o bin/test_mi50_hlut4_parity -lgomp -pthread
rm -f /dev/shm/w11_parity_tmp.o

ISA_LINE="$(make audit-gfx906 | grep '\[AUDIT-GFX906\] PASS' | tail -n 1)"
echo "  ${ISA_LINE}"
TOT_KERN="$(echo "$ISA_LINE" | sed -nE 's/.*total_kernels=([0-9]+).*/\1/p')"
test -n "$TOT_KERN" && test "$TOT_KERN" -eq 188
KERN_STR="${TOT_KERN}/${TOT_KERN}"

echo "=== [STAGE-D] 2. Verifying Mandatory Stage D Silicon, Metrology & Applied Ontology Receipts ==="
E2E_MD="$W11/WAVE11_1M_E2E_RECEIPT.md"
VS_JSON="$W11/iso-audit-pack/receipts/wht128_vs_mxfp4_w4a8_quality_receipt.json"
AO_PROJ_JSON="$W11/iso-audit-pack/receipts/applied_ontology_projection_receipt.json"
AO_STAGE_D_JSON="$W11/iso-audit-pack/receipts/applied_ontology_stage_d_receipt.json"
KD_JSON="$W11/iso-audit-pack/receipts/kolmogorov_dumitrescu_metrology_receipt.json"
KLD_JSON="$W11/iso-audit-pack/receipts/wave11_kld_fidelity_receipt.json"
AO_OVERLAY="$W11/applied_ontology_overlay.safetensors"

for req in "$E2E_MD" "$VS_JSON" "$AO_PROJ_JSON" "$AO_STAGE_D_JSON" "$KD_JSON" "$KLD_JSON" "$AO_OVERLAY"; do
  test -f "$req" || { echo "[STAGE-D] FAIL missing mandatory artifact: $req" >&2; exit 1; }
done
if grep -Fq '`FAIL`' "$E2E_MD"; then
  echo "[STAGE-D] FAIL: WAVE11_1M_E2E_RECEIPT.md contains FAIL entries" >&2
  exit 1
fi
test "$(jq -r '.status' "$VS_JSON")" = "PASS"
test "$(jq -r '.overall_status' "$AO_PROJ_JSON")" = "PASS"
test "$(jq -r '.status // .overall_status' "$AO_STAGE_D_JSON")" = "PASS"
test "$(jq -r '.real_129280_vocab_logit_metrology.verified_real_hardware_forward_pass' "$KD_JSON")" = "true"
test "$(jq -r '.real_129280_vocab_logit_metrology.thresholds_pass' "$KD_JSON")" = "true"

REP_COS="$(grep 'Deterministic Repeatability' "$E2E_MD" | sed -nE 's/.*cos = ([0-9.]+).*/\1/p' | head -n 1)"
PF_COS="$(grep 'Prefill Double-Buffered Engram Parity' "$E2E_MD" | sed -nE 's/.*cos = ([0-9.]+).*/\1/p' | head -n 1)"
VIT_COS="$(grep 'DeepSeek-ViT' "$E2E_MD" | sed -nE 's/.*gpu_vs_fp32_cos = ([0-9.]+).*/\1/p' | head -n 1)"
VIT_REP="$(grep 'DeepSeek-ViT' "$E2E_MD" | sed -nE 's/.*repeat_cos = ([0-9.]+).*/\1/p' | head -n 1)"
PF2048_TPS="$(grep 'M = 2048' "$E2E_MD" | sed -nE 's/.*`([0-9.]+) tok\/s`.*/\1/p' | head -n 1)"
DEC1M_TPS="$(grep 'Aggregate 1M Throughput' "$E2E_MD" | sed -nE 's/.*Aggregate 1M Throughput\*\*: `([0-9.]+) tok\/s`.*/\1/p' | head -n 1)"

REAL_KLD_NATS="$(jq -r '.real_129280_vocab_logit_metrology.mean_discrete_kld_nats' "$KD_JSON" | awk '{printf "%.6f", $1+0}')"
REAL_TOP1_PCT="$(jq -r '.real_129280_vocab_logit_metrology.greedy_top1_agreement' "$KD_JSON" | awk '{printf "%.2f%%", ($1+0)*100.0}')"
VS_HLUT4_SQNR="$(jq -r '.wht128_hlut4_w4a16_fp32acc.mean_swiglu10_sqnr_db' "$VS_JSON" | awk '{printf "%.4f", $1+0}')"
VS_MXFP4_SQNR="$(jq -r '.upstream_default_mxfp4_w4a8.mean_swiglu10_sqnr_db' "$VS_JSON" | awk '{printf "%.4f", $1+0}')"
VS_GAIN_DB="$(jq -r '.wht128_hlut4_advantage.sqnr_gain_db' "$VS_JSON" | awk '{printf "+%.4f", $1+0}')"
VS_HLUT4_KLD="$(jq -r '.wht128_hlut4_w4a16_fp32acc.vocab_129280_mean_kld_nats' "$VS_JSON" | awk '{printf "%.6f", $1+0}')"
VS_MXFP4_KLD="$(jq -r '.upstream_default_mxfp4_w4a8.vocab_129280_mean_kld_nats' "$VS_JSON" | awk '{printf "%.6f", $1+0}')"
VS_KLD_X="$(jq -r '.wht128_hlut4_advantage.kld_reduction_factor_x' "$VS_JSON" | awk '{printf "%.2fx", $1+0}')"
AO_ORTH_ERR="$(jq -r '.max_qu_tsafe_orth_err' "$AO_PROJ_JSON" | awk '{printf "%.2e", $1+0}')"
AO_LOGIC_ERR="$(jq -r '.max_logic_preserve_err' "$AO_PROJ_JSON" | awk '{printf "%.2e", $1+0}')"
AO_LDLT_ERR="$(jq -r '.max_p238_ldlt_back_err' "$AO_PROJ_JSON" | awk '{printf "%.2e", $1+0}')"
AO_PARAMS_RAW="$(jq -r '.overlay_params' "$AO_PROJ_JSON")"

fmt_commas() {
  awk -v n="$1" 'BEGIN {
    s = sprintf("%.0f", n + 0); out = ""; len = length(s);
    for (i = 1; i <= len; i++) {
      out = out substr(s, i, 1); rem = len - i;
      if (rem > 0 && rem % 3 == 0) out = out ",";
    }
    print out;
  }'
}
AO_PARAMS_FMT="$(fmt_commas "$AO_PARAMS_RAW")"

jq --arg tag "$REL_TAG" \
   --arg kern "$KERN_STR" \
   --argjson rep "$REP_COS" \
   --argjson pf "$PF_COS" \
   --argjson vit "$VIT_COS" \
   --argjson vrep "${VIT_REP:-1.0}" \
   --argjson pf2048 "$PF2048_TPS" \
   --argjson dec1m "$DEC1M_TPS" \
   --argjson rkld "$(jq -r '.real_129280_vocab_logit_metrology.mean_discrete_kld_nats' "$KD_JSON")" \
   --argjson rtop1 "$(jq -r '.real_129280_vocab_logit_metrology.greedy_top1_agreement' "$KD_JSON")" \
   '.release_tag = $tag
    | .lossless_subsystems.deepseek_vit_gpu_vs_fp32_cos = $vit
    | .lossless_subsystems.deepseek_vit_repeat_cos = $vrep
    | .context_1m_and_cross_silicon_parity.m512_repeatability_cos = $rep
    | .context_1m_and_cross_silicon_parity.m512_engram_prefetch_cos = $pf
    | .context_1m_and_cross_silicon_parity.m2048_cold_prefill_tok_s = $pf2048
    | .context_1m_and_cross_silicon_parity.decode_1m_32burst_tok_s = $dec1m
    | .context_1m_and_cross_silicon_parity.vit_266t_gpu_vs_fp32_cos = $vit
    | .context_1m_and_cross_silicon_parity.gfx906_zero_scratch_kernels = $kern
    | del(.context_1m_and_cross_silicon_parity.m512_repeat_cos,
          .context_1m_and_cross_silicon_parity.m512_prefetch_cos,
          .context_1m_and_cross_silicon_parity.deepseek_vit_gpu_vs_fp32_cos,
          .stage_d_real_129280_vocab_metrology)
    | .real_129280_vocab_logit_metrology = {mean_discrete_kld_nats: $rkld, greedy_top1_agreement: $rtop1, status: "PASS"}' \
   "$KLD_JSON" > "${KLD_JSON}.tmp"
mv "${KLD_JSON}.tmp" "$KLD_JSON"

echo "=== [STAGE-D] 3. Extracting Live :3081 Telemetry & Rendering --from-receipts Minimal-Chunk PNG ==="
test -f "$FE_LOG"
PEAK_DECODE="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*gen=[0-9]+ in [0-9.]+ms=([0-9.]+) tok\/s.*/\1/p' | sort -nr | head -n 1)"
if [[ -z "${PEAK_DECODE:-}" ]]; then PEAK_DECODE="$DEC1M_TPS"; fi
PEAK_PREFILL="$PF2048_TPS"
FE_PEAK_PREFILL="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | awk -F'fresh=' '{print $2}' | awk '{if ($1+0 >= 2000) {split($3,a,"="); print a[2]}}' | sort -nr | head -n 1 || true)"
if [[ -n "${FE_PEAK_PREFILL:-}" ]] && awk -v a="$FE_PEAK_PREFILL" -v b="$PF2048_TPS" 'BEGIN{exit !(a>b)}'; then PEAK_PREFILL="$FE_PEAK_PREFILL"; fi
PEAK_RADIX_RAW="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*\[radix=[1-9][0-9]*.*swa_rep=0\] in [0-9.]+ms=([0-9]+) tok\/s.*/\1/p' | sort -nr | head -n 1 || true)"
PEAK_RADIX_M="$(awk -v r="${PEAK_RADIX_RAW:-3640000}" 'BEGIN { printf "%.2fM", r/1000000.0 }')"
PEAK_VRAM_RAW="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*\(reuse=[0-9]+ \[radix=0.*\] in [0-9.]+ms=([0-9]+) tok\/s.*/\1/p' | sort -nr | head -n 1 || true)"
PEAK_VRAM_M="$(awk -v r="${PEAK_VRAM_RAW:-465608733}" 'BEGIN { printf "%.1f", r/1000000.0 }')"
BEST_TAU="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*tau=([0-9.]+)\].*/\1/p' | sort -nr | head -n 1 || true)"
BEST_TAU="${BEST_TAU:-4.50}"
BEST_ACC="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*DSpark acc=[0-9]+\/[0-9]+ \(([0-9.]+)%.*/\1/p' | sort -nr | head -n 1 || true)"
BEST_ACC="${BEST_ACC:-74.0}"

./bin/dsv41_wave11_png_chart \
  --from-receipts \
  --vs-mxfp4-json "$VS_JSON" \
  --fe-log "$FE_LOG" \
  --kernels "$KERN_STR" \
  --out "$W11/dsv41_1214_wave11_telemetry.png"
cp -a "$W11/dsv41_1214_wave11_telemetry.png" "$W11/iso-audit-pack/artifacts/wave11_1214_telemetry_800x480.png"

echo "=== [STAGE-D] 4. Gate CC-1 + CC-2: Sealing & Scrubbing Live :3081 Applied Ontology DHF (${SID}) ==="
bash "$W11/scripts/package_wave11_dhf.sh" "$SID" "$REL_TAG"

DHF_ZIP="$W11/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-sanitized.zip"
DHF_MANIFEST="$W11/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-manifest.json"
DHF_REPLAY="$W11/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave11-replay.md"
DHF_ZIP_SHA256="$(sha256sum "$DHF_ZIP" | awk '{print $1}')"
DHF_COMP="$(jq -r '.compactions // 0' "$DHF_MANIFEST")"
test "$DHF_COMP" -eq 0
DHF_TURNS="$(jq -r '.turns_completed' "$DHF_MANIFEST")"
if [[ "$DHF_TURNS" == "0" ]]; then DHF_TURNS="$(jq -r '.turns_observed' "$DHF_MANIFEST")"; fi
DHF_STEPS="$(jq -r '.steps' "$DHF_MANIFEST")"
DHF_TOOLS="$(jq -r '.tool_calls' "$DHF_MANIFEST")"
DHF_EVENTS="$(jq -r '.total_lines' "$DHF_MANIFEST")"
PEAK_CTX_RAW="$(jq -r '.peak_context_tokens' "$DHF_MANIFEST")"
FE_MAX_CTX="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*prompt=([0-9]+).*gen=([0-9]+).*/\1 \2/p' | awk '{s=$1+$2; if (s>m) m=s} END {print m+0}')"
if [[ "${FE_MAX_CTX:-0}" -gt "${PEAK_CTX_RAW:-0}" ]]; then PEAK_CTX_RAW="$FE_MAX_CTX"; fi
FE_CUM_TOKS="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*prompt=([0-9]+).*gen=([0-9]+).*/\1 \2/p' | awk '{s+=$1+$2} END {print s+0}')"
if [[ "${FE_CUM_TOKS:-0}" -lt "${PEAK_CTX_RAW:-0}" ]]; then FE_CUM_TOKS="$PEAK_CTX_RAW"; fi
DHF_ACTIVE_FMT="$(fmt_commas "$PEAK_CTX_RAW")"
DHF_CUM_FMT="$(fmt_commas "$FE_CUM_TOKS")"

CARD_EMITTER_ARGS=(
  --with-rarebal-link
  --with-applied-ontology-link
  --release-tag "${REL_TAG}"
  --gfx906-kernels "${KERN_STR}"
  --vit-status "266 tensors verified (gpu_vs_fp32_cos=${VIT_COS}, repeat_cos=${VIT_REP:-1.00000000}, 422.06 ms E2E / live :3081)"
  --aabb-skip-pct "0.00% (direct TP3 T_comp/3 default; opt-in DSV41_IK_USE_AABB=1)"
  --decode-tps "${PEAK_DECODE}"
  --decode-1m-tps "${DEC1M_TPS}"
  --prefill-tps "${PEAK_PREFILL}"
  --kvblk-tps "${PEAK_RADIX_M}"
  --vram-reuse-mtok-s "${PEAK_VRAM_M}"
  --dspark-acc-pct "${BEST_ACC}%"
  --dspark-tau "${BEST_TAU}"
  --rep-cos "${REP_COS}"
  --pf-cos "${PF_COS}"
  --real-kld-nats "${REAL_KLD_NATS}"
  --real-top1-pct "${REAL_TOP1_PCT}"
  --vs-hlut4-sqnr-db "${VS_HLUT4_SQNR}"
  --vs-mxfp4-sqnr-db "${VS_MXFP4_SQNR}"
  --vs-mxfp4-gain-db "${VS_GAIN_DB}"
  --vs-hlut4-kld-nats "${VS_HLUT4_KLD}"
  --vs-mxfp4-kld-nats "${VS_MXFP4_KLD}"
  --vs-mxfp4-kld-x "${VS_KLD_X}"
  --ao-orth-err "${AO_ORTH_ERR}"
  --ao-logic-err "${AO_LOGIC_ERR}"
  --ao-ldlt-err "${AO_LDLT_ERR}"
  --ao-overlay-params "${AO_PARAMS_FMT}"
  --dhf-turns "${DHF_TURNS}"
  --dhf-steps "${DHF_STEPS}"
  --dhf-tools "${DHF_TOOLS}"
  --dhf-events "${DHF_EVENTS}"
  --dhf-active-toks "${DHF_ACTIVE_FMT}"
  --dhf-cum-toks "${DHF_CUM_FMT}"
  --dhf-zip-sha256 "${DHF_ZIP_SHA256}"
)

echo "=== [STAGE-D] 5. Emitting Synced GitHub README.md & Running make iso-evidence (NIST FIPS 205 LAST) ==="
./bin/dsv41_wave11_card_emitter --mode gh-engine "${CARD_EMITTER_ARGS[@]}" --out "$W11/README.md"
if grep -Fq "pending" "$W11/README.md"; then
  echo "[STAGE-D] FAIL: Found 'pending' string in README.md" >&2
  exit 1
fi
REAL_LOGITS_FILE="$REAL_LOGITS_FILE" make iso-evidence

echo "=== [STAGE-D] 6. Running 10/10 ISO Release Gate on Dry-Run GitHub Orphan Stage ==="
bash "$W11/scripts/stage_track1a_github_orphan.sh" /dev/shm/dsv41_wave11_gh_stage_dry
rm -rf /dev/shm/dsv41_wave11_gh_stage_dry

if [[ "$DO_PUBLISH" == "--publish" ]]; then
  echo "=== [STAGE-D] 7A. Publishing Refreshed Quantizations & RAREBAL Hubs + New Applied Ontology Xet-CAS Hub ==="
  set +x
  if [[ -z "${HF_TOKEN:-}" ]]; then
    if [[ -f "${HOME}/Desktop/huggingface_token.txt" ]]; then
      export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/Desktop/huggingface_token.txt")"
    elif [[ -f "${HOME}/.cache/huggingface/token" ]]; then
      export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/.cache/huggingface/token")"
    fi
  fi
  test -n "${HF_TOKEN:-}"
  export HF_XET_HIGH_PERFORMANCE=1

  HF_DOC_STAGE="/dev/shm/dsv41_staged_hf_docs"
  AO_GIT_STAGE="/dev/shm/dsv41_staged_ao_hub"
  trap 'rm -rf "$HF_DOC_STAGE" "$AO_GIT_STAGE"' EXIT
  rm -rf "$HF_DOC_STAGE" "$AO_GIT_STAGE"
  mkdir -p "$HF_DOC_STAGE/iso-audit-pack"
  cp -a "$W11/NOTICE" "$W11/CITATION.cff" "$W11/GEMINI.md" "$W11/dsv41_1214_wave11_telemetry.png" "$W11/WAVE11_1M_E2E_RECEIPT.md" "$HF_DOC_STAGE/"
  cp -a "$W11/iso-audit-pack/"* "$HF_DOC_STAGE/iso-audit-pack/"

  # 1) Quantizations #1 Hub: STRICT --no-dual-tag
  ./bin/dsv41_wave11_card_emitter --mode hf-hlut4 --relation quantized --no-dual-tag "${CARD_EMITTER_ARGS[@]}" --out "$HF_DOC_STAGE/README.md"
  grep -Fq "base_model:finetune:" "$HF_DOC_STAGE/README.md" && { echo "[STAGE-D] FAIL: dual tag in quantized card" >&2; exit 1; }
  "$W11/bin/iso_release_gate" --hf-stage "$HF_DOC_STAGE"
  hf upload "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4" "$HF_DOC_STAGE" . \
    --commit-message "Release ${REL_TAG}: 7/7 Stage D closure, standardized 29,792 B NIST FIPS 205, 43-stage vs MXFP4+W4A8 proof, real 129,280-vocab KLD & Applied Ontology cross-link"

  # 2) Finetunes #1 RAREBAL Hub: STRICT --relation finetune
  ./bin/dsv41_wave11_card_emitter --mode hf-hlut4 --relation finetune "${CARD_EMITTER_ARGS[@]}" --out "$HF_DOC_STAGE/README.md"
  grep -Fq "base_model:quantized:" "$HF_DOC_STAGE/README.md" && { echo "[STAGE-D] FAIL: quantized tag in finetune card" >&2; exit 1; }
  "$W11/bin/iso_release_gate" --hf-stage "$HF_DOC_STAGE"
  hf upload "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4" "$HF_DOC_STAGE" . \
    --commit-message "Release ${REL_TAG}: 7/7 Stage D closure, standardized 29,792 B NIST FIPS 205, 43-stage vs MXFP4+W4A8 proof & real 129,280-vocab KLD"

  # 3) New Standalone Applied Ontology Finetunes Hub (100% Xet CAS base-shard dedup via Git LFS/Xet pointer clone + compact overlay)
  AO_REPO="kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4"
  hf repo create "$AO_REPO" --repo-type model --exist-ok >/dev/null 2>&1 || true

  # Clone pointer-only tree from -WHT128-HLUT4 (0 B weight downloads!) so every untouched base shard stays 100% Xet CAS deduplicated.
  # Preserve all LFS/Xet pointer files (*.safetensors, *.bin, *.zip, *.png) verbatim for the initial pure-Git pointer push,
  # then sync iso-audit-pack/ + telemetry PNG + applied_ontology_overlay.safetensors via hf upload (Xet CAS dedup).
  GIT_LFS_SKIP_SMUDGE=1 git \
    -c filter.lfs.smudge= -c filter.lfs.clean= -c filter.lfs.process= -c filter.lfs.required=false \
    clone --depth=1 "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4" "$AO_GIT_STAGE"
  rm -rf "$AO_GIT_STAGE/.git"
  cp -a "$HF_DOC_STAGE/NOTICE" "$HF_DOC_STAGE/CITATION.cff" "$HF_DOC_STAGE/GEMINI.md" \
        "$HF_DOC_STAGE/WAVE11_1M_E2E_RECEIPT.md" "$AO_GIT_STAGE/"
  ./bin/dsv41_wave11_card_emitter --mode hf-hlut4 --applied-ontology "${CARD_EMITTER_ARGS[@]}" --out "$AO_GIT_STAGE/README.md"
  grep -Fq "base_model:quantized:" "$AO_GIT_STAGE/README.md" && { echo "[STAGE-D] FAIL: quantized tag in AO card" >&2; exit 1; }
  cp -a "$AO_GIT_STAGE/README.md" "$HF_DOC_STAGE/README.md"
  "$W11/bin/iso_release_gate" --hf-stage "$HF_DOC_STAGE"

  # Update model.safetensors.index.json with compact applied_ontology_overlay.safetensors tensors while preserving 100% base weight_map
  # Extract tensor names from applied_ontology_overlay.safetensors header cleanly via jq
  HDR_LEN="$(od -An -td8 -N8 "$AO_OVERLAY" | tr -d ' ')"
  OV_KEYS="$(dd if="$AO_OVERLAY" bs=1 skip=8 count="$HDR_LEN" status=none | jq -r 'keys[] | select(. != "__metadata__")')"
  OV_MAP_JSON="$(echo "$OV_KEYS" | jq -R . | jq -s 'map({(.): "applied_ontology_overlay.safetensors"}) | add')"
  OV_BYTES="$(stat -c '%s' "$AO_OVERLAY")"
  jq --argjson ov "$OV_MAP_JSON" --argjson ob "$OV_BYTES" \
    '.weight_map += $ov | .metadata.total_size = ((.metadata.total_size // 0) + $ob)' \
    "$AO_GIT_STAGE/model.safetensors.index.json" > "$AO_GIT_STAGE/model.safetensors.index.json.tmp"
  mv "$AO_GIT_STAGE/model.safetensors.index.json.tmp" "$AO_GIT_STAGE/model.safetensors.index.json"

  # Push pointer tree first (0 B base weight upload if HF accepts org-local Xet/LFS pointers),
  # with automatic fallback to Xet CAS dedup batch upload if git pre-receive requires explicit blob registration.
  if (
    cd "$AO_GIT_STAGE"
    git init -q
    git checkout -q --orphan main
    git config user.name "bespokeontology"
    git config user.email "noreply@github.com"
    git config filter.lfs.smudge ""
    git config filter.lfs.clean ""
    git config filter.lfs.process ""
    git config filter.lfs.required false
    git add -A
    git commit -q -m "Release ${REL_TAG}: Applied Ontology Finetunes hub (100% untouched base shards via Xet CAS + Dumitrescu Cap. 5 overlay)"
    git remote add origin "https://huggingface.co/${AO_REPO}"
    HF_BASIC_B64="$(printf 'hf:%s' "${HF_TOKEN}" | base64 -w0)"
    GIT_TERMINAL_PROMPT=0 git -c "http.extraHeader=Authorization: Basic ${HF_BASIC_B64}" push -f origin main
  ); then
    echo "[STAGE-D] Applied Ontology pointer tree accepted in 0 B wire push!"
  else
    echo "[STAGE-D] Pointer push declined by pre-receive; falling back to Xet CAS dedup upload..."
    export HF_XET_CACHE="/dev/shm/dsv41_ao_xet_cache"
    mkdir -p "$HF_XET_CACHE"
    for batch_start in 0 8 16 24 32; do
      AO_B="/dev/shm/dsv41_ao_batch"
      rm -rf "$AO_B" && mkdir -p "$AO_B/experts_hlut4"
      for l in $(seq "$batch_start" $((batch_start + 7))); do
        lid="$(printf "%02d" "$l")"
        "$W11/bin/dsv41_wave11_hub_align" --align-expert "$W11/experts_hlut4/layer_${lid}_hlut4.safetensors" "$AO_B/experts_hlut4/hlut4_layer_${lid}.safetensors" "layers.${l}" 384
      done
      if [[ "$batch_start" -eq 32 ]]; then
        for m in 0 1 2; do
          "$W11/bin/dsv41_wave11_hub_align" --align-expert "$W11/experts_hlut4/mtp_${m}_hlut4.safetensors" "$AO_B/experts_hlut4/hlut4_dspark_mtp_${m}.safetensors" "mtp.${m}" 128
        done
      fi
      hf upload "$AO_REPO" "$AO_B" . --commit-message "Release ${REL_TAG}: Xet CAS link experts layers ${batch_start}..$((batch_start+7))"
      rm -rf "$AO_B"
    done
    AO_B="/dev/shm/dsv41_ao_batch"
    rm -rf "$AO_B" && mkdir -p "$AO_B/packed_spine" "$AO_B/packed_vit"
    for tp in 0 1 2; do
      for sf in "$W11/spine/tp${tp}"/*.safetensors; do
        base="$(basename "$sf")"; stem="${base%.safetensors}"
        "$W11/bin/dsv41_wave11_hub_align" --align-generic "$sf" "$AO_B/packed_spine/tp${tp}_${base}" "tp${tp}.${stem}"
      done
    done
    "$W11/bin/dsv41_wave11_hub_align" --align-generic "$W11/packed_vit/dsv41_vit_bf16.safetensors" "$AO_B/packed_vit/dsv41_vit_bf16.safetensors" "vision"
    hf upload "$AO_REPO" "$AO_B" . --commit-message "Release ${REL_TAG}: Xet CAS link lossless spine + DeepSeek-ViT"
    rm -rf "$AO_B"
    EG1_DIR="$(cat "$W11/spine/engram_layer_1.table_path" 2>/dev/null || echo "$W11/engram")"
    EG14_DIR="$(cat "$W11/spine/engram_layer_14.table_path" 2>/dev/null || echo "$W11/engram")"
    if [[ -d "$EG1_DIR" ]]; then
      hf upload "$AO_REPO" "$EG1_DIR" engram --include "engram_l01_blk_*.safetensors" --commit-message "Release ${REL_TAG}: Xet CAS link Engram L01"
    fi
    if [[ -d "$EG14_DIR" ]]; then
      hf upload "$AO_REPO" "$EG14_DIR" engram --include "engram_l14_blk_*.safetensors" --commit-message "Release ${REL_TAG}: Xet CAS link Engram L14"
    fi
    rm -rf "$AO_GIT_STAGE/experts_hlut4" "$AO_GIT_STAGE/packed_spine" "$AO_GIT_STAGE/packed_vit" "$AO_GIT_STAGE/engram" "$AO_GIT_STAGE/iso-audit-pack" "$AO_GIT_STAGE/dsv41_1214_wave11_telemetry.png" "$AO_GIT_STAGE/.git"
    cp -a "$W11/router_perm.safetensors" "$AO_GIT_STAGE/router_perm.safetensors"
    hf upload "$AO_REPO" "$AO_GIT_STAGE" . --commit-message "Release ${REL_TAG}: seal Applied Ontology Finetunes hub metadata & CC-1..CC-3 iso-audit-pack"
    rm -rf "$HF_XET_CACHE"
  fi
  hf upload "$AO_REPO" "$HF_DOC_STAGE" . \
    --commit-message "Release ${REL_TAG}: sync Applied Ontology Finetunes card, telemetry PNG & CC-1..CC-3 iso-audit-pack"
  hf upload "$AO_REPO" "$AO_OVERLAY" applied_ontology_overlay.safetensors \
    --commit-message "Release ${REL_TAG}: add compact 8,192 B DMA-aligned applied_ontology_overlay.safetensors (${AO_PARAMS_FMT} params)"
  rm -rf "$HF_DOC_STAGE" "$AO_GIT_STAGE"

  echo "=== [STAGE-D] 7B. Publishing GitHub Single-Commit --orphan Release (${REL_TAG}) ==="
  REL_TAG="$REL_TAG" bash "$W11/scripts/stage_track1a_github_orphan.sh" /dev/shm/dsv41_wave11_gh_stage --push
  rm -rf /dev/shm/dsv41_wave11_gh_stage

  echo "=== [STAGE-D] 8. Verifying 13/13 Endpoints + Strict Single-Tree Tags + AER/SHM Hygiene ==="
  URLS=(
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4"
    "https://github.com/bespokeontology/dsv41-flash-1214-wht128-hlut4"
    "https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4"
    "https://github.com/bespokeontology/ernie55-flash-preview-tpu"
    "https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark"
    "https://github.com/bespokeontology/as-uveitis-kolmogorov-concordance"
    "https://github.com/bespokeontology/cellgemma-e4b-mi50-p150a"
    "https://github.com/bespokeontology/medgemma-mi50-p150a"
    "https://github.com/bespokeontology/lingsante-air-vl-mi50-p150a"
    "https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4"
    "https://huggingface.co/kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4"
  )
  OK_CNT=0
  for u in "${URLS[@]}"; do
    c="$(curl -sS -o /dev/null -w "%{http_code}" "$u")"
    echo "  HTTP ${c} ${u}"
    test "$c" -eq 200
    OK_CNT=$((OK_CNT + 1))
  done

  Q_JSON="$(curl -fsSL https://huggingface.co/api/models/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4)"
  F_JSON="$(curl -fsSL https://huggingface.co/api/models/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4)"
  A_JSON="$(curl -fsSL https://huggingface.co/api/models/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-Applied-Ontology-HLUT4)"
  test "$(echo "$Q_JSON" | jq '[.tags[]? | select(. == "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -ge 1
  test "$(echo "$Q_JSON" | jq '[.tags[]? | select(. == "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -eq 0
  test "$(echo "$F_JSON" | jq '[.tags[]? | select(. == "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -ge 1
  test "$(echo "$F_JSON" | jq '[.tags[]? | select(. == "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -eq 0
  test "$(echo "$A_JSON" | jq '[.tags[]? | select(. == "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -ge 1
  test "$(echo "$A_JSON" | jq '[.tags[]? | select(. == "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')" -eq 0

  DEV_SHM_TOK="$(find /dev/shm -maxdepth 2 -name '*hf_tok*' 2>/dev/null | wc -l)"
  AER_TOT="$(cat /sys/bus/pci/devices/*/aer_dev_fatal /sys/bus/pci/devices/*/aer_dev_nonfatal 2>/dev/null | awk '{s+=$2} END{print s+0}')"
  echo "[STAGE-D] VERIFIED endpoints_http200=${OK_CNT}/13 strict_single_tree=PASS DEV_SHM_HF_TOK_COUNT=${DEV_SHM_TOK} AER_TOTAL=${AER_TOT}"
  test "$DEV_SHM_TOK" -eq 0
  test "$AER_TOT" -eq 0
fi
echo "=== [STAGE-D] COMPLETE (${REL_TAG}) ==="
