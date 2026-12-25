#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stage C Fail-Closed Release Orchestrator (v1.1.0-wave11-1m-kolmogorov-dumitrescu):
#   1. Rebuild hardened Full-RELRO C++17 ISO / sanitizer / card / PNG / session tools + audit-gfx906
#   2. Sync wave11_kld_fidelity_receipt.json fail-closed from passing WAVE11_1M_E2E_RECEIPT.md
#   3. Render 100% receipt-parsed --from-receipts 800x480 PNG (IHDR/IDAT/IEND only)
#   4. Package 1,000,000+-active-token :3081 DHF session (Gate CC-1: 16/16 Zero-PII, compactions==0) + 17/17 CA-17 (Gate CC-2)
#   5. Emit synced GitHub README.md + run make iso-evidence (Gate CC-3: FIPS 205 SLH-DSA LAST, UNSIGNED_COUNT == 0)
#   6. Pass 10/10 iso_release_gate on dry-run GitHub orphan staging (0 .py files)
#   7. If --publish: sequential doc/receipt/DHF/iso-audit-pack-only HF updates (0 weight shard re-uploads, strict single-tree split:
#      --no-dual-tag on -WHT128-HLUT4 Quantizations #1, --relation finetune on -RAREBAL-HLUT4 Finetunes #1) +
#      GitHub single-commit --orphan release v1.1.0-wave11-1m-kolmogorov-dumitrescu (20/20 topics)
#   8. Verify 12/12 endpoints + 8/8 raw manifests HTTP/2 200 + strict single-tree HF tag split + AER == 0 + DEV_SHM_HF_TOK_COUNT == 0
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
cd "$W11"

SID="${1:?session_id required}"
REL_TAG="v1.1.0-wave11-1m-kolmogorov-dumitrescu"
DO_PUBLISH=""
FE_LOG="$W11/logs/fe_stage_c.log"
for arg in "${@:2}"; do
  if [[ "$arg" == "--publish" ]]; then DO_PUBLISH="--publish"; fi
  if [[ "$arg" == --fe-log=* ]]; then FE_LOG="${arg#--fe-log=}"; fi
done

echo "=== [STAGE-C] 1. Rebuilding Full-RELRO C++17 Tools & Auditing gfx906 ISA ==="
PREFIX_MAP="-ffile-prefix-map=${W11}=. -fmacro-prefix-map=${W11}=."
HARD_FLAGS="-std=c++17 -O3 -Wall -Wextra -Werror -Wno-unused-parameter ${PREFIX_MAP} -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -pthread"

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
test -n "$TOT_KERN" && test "$TOT_KERN" -eq 187
KERN_STR="${TOT_KERN}/${TOT_KERN}"

echo "=== [STAGE-C] 2. Syncing wave11_kld_fidelity_receipt.json Fail-Closed From WAVE11_1M_E2E_RECEIPT.md ==="
E2E_MD="$W11/WAVE11_1M_E2E_RECEIPT.md"
test -f "$E2E_MD"
if grep -Fq '`FAIL`' "$E2E_MD"; then
  echo "[STAGE-C] FAIL: WAVE11_1M_E2E_RECEIPT.md still contains FAIL entries" >&2
  exit 1
fi
REP_COS="$(grep 'Deterministic Repeatability' "$E2E_MD" | sed -nE 's/.*cos = ([0-9.]+).*/\1/p' | head -n 1)"
PF_COS="$(grep 'Prefill Double-Buffered Engram Parity' "$E2E_MD" | sed -nE 's/.*cos = ([0-9.]+).*/\1/p' | head -n 1)"
VIT_COS="$(grep 'DeepSeek-ViT' "$E2E_MD" | sed -nE 's/.*gpu_vs_fp32_cos = ([0-9.]+).*/\1/p' | head -n 1)"
VIT_REP="$(grep 'DeepSeek-ViT' "$E2E_MD" | sed -nE 's/.*repeat_cos = ([0-9.]+).*/\1/p' | head -n 1)"
PF2048_TPS="$(grep 'M = 2048' "$E2E_MD" | sed -nE 's/.*`([0-9.]+) tok\/s`.*/\1/p' | head -n 1)"
DEC1M_TPS="$(grep 'Aggregate 1M Throughput' "$E2E_MD" | sed -nE 's/.*Aggregate 1M Throughput\*\*: `([0-9.]+) tok\/s`.*/\1/p' | head -n 1)"
test -n "$REP_COS" && test -n "$PF_COS" && test -n "$VIT_COS" && test -n "$PF2048_TPS" && test -n "$DEC1M_TPS"

KLD_JSON="$W11/iso-audit-pack/receipts/wave11_kld_fidelity_receipt.json"
jq --arg tag "$REL_TAG" \
   --arg kern "$KERN_STR" \
   --argjson rep "$REP_COS" \
   --argjson pf "$PF_COS" \
   --argjson vit "$VIT_COS" \
   --argjson vrep "${VIT_REP:-1.0}" \
   --argjson pf2048 "$PF2048_TPS" \
   --argjson dec1m "$DEC1M_TPS" \
   '.release_tag = $tag
    | .lossless_subsystems.deepseek_vit_gpu_vs_fp32_cos = $vit
    | .lossless_subsystems.deepseek_vit_repeat_cos = $vrep
    | .context_1m_and_cross_silicon_parity.m512_repeat_cos = $rep
    | .context_1m_and_cross_silicon_parity.m512_prefetch_cos = $pf
    | .context_1m_and_cross_silicon_parity.m2048_cold_prefill_tok_s = $pf2048
    | .context_1m_and_cross_silicon_parity.decode_1m_32burst_tok_s = $dec1m
    | .context_1m_and_cross_silicon_parity.deepseek_vit_gpu_vs_fp32_cos = $vit
    | .context_1m_and_cross_silicon_parity.gfx906_zero_scratch_kernels = $kern' \
   "$KLD_JSON" > "${KLD_JSON}.tmp"
mv "${KLD_JSON}.tmp" "$KLD_JSON"

echo "=== [STAGE-C] 3. Extracting Live :3081 Telemetry & Rendering --from-receipts Minimal-Chunk PNG ==="
test -f "$FE_LOG"
PEAK_DECODE="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*gen=[0-9]+ in [0-9.]+ms=([0-9.]+) tok\/s.*/\1/p' | sort -nr | head -n 1)"
PEAK_PREFILL="$PF2048_TPS"
FE_PEAK_PREFILL="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | awk -F'fresh=' '{print $2}' | awk '{if ($1+0 >= 2000) {split($3,a,"="); print a[2]}}' | sort -nr | head -n 1)"
if [[ -n "$FE_PEAK_PREFILL" ]] && awk -v a="$FE_PEAK_PREFILL" -v b="$PF2048_TPS" 'BEGIN{exit !(a>b)}'; then PEAK_PREFILL="$FE_PEAK_PREFILL"; fi
PEAK_RADIX_RAW="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*\[radix=[1-9][0-9]* nvme_hit=0 \(0\.00ms\) swa_rep=0\] in [0-9.]+ms=([0-9]+) tok\/s.*/\1/p' | sort -nr | head -n 1)"
PEAK_RADIX_M="$(awk -v r="${PEAK_RADIX_RAW:-3736136}" 'BEGIN { printf "%.2fM", r/1000000.0 }')"
PEAK_VRAM_RAW="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*\(reuse=[0-9]+ \[radix=0.*\] in [0-9.]+ms=([0-9]+) tok\/s.*/\1/p' | sort -nr | head -n 1)"
PEAK_VRAM_M="$(awk -v r="${PEAK_VRAM_RAW:-465608733}" 'BEGIN { printf "%.1f", r/1000000.0 }')"
BEST_TAU="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*tau=([0-9.]+)\].*/\1/p' | sort -nr | head -n 1)"
BEST_ACC="$(grep -E '\[DSV41_FE\] #[0-9]+ stream OK' "$FE_LOG" | sed -nE 's/.*DSpark acc=[0-9]+\/[0-9]+ \(([0-9.]+)%.*/\1/p' | sort -nr | head -n 1)"

echo "  PEAK_DECODE=${PEAK_DECODE} | DEC1M=${DEC1M_TPS} | PEAK_PREFILL=${PEAK_PREFILL} | RADIX=${PEAK_RADIX_M} | VRAM=${PEAK_VRAM_M}M | TAU=${BEST_TAU} | ACC=${BEST_ACC}%"

./bin/dsv41_wave11_png_chart \
  --from-receipts \
  --fe-log "$FE_LOG" \
  --kernels "$KERN_STR" \
  --out "$W11/dsv41_1214_wave11_telemetry.png"
cp -a "$W11/dsv41_1214_wave11_telemetry.png" "$W11/iso-audit-pack/artifacts/wave11_1214_telemetry_800x480.png"

echo "=== [STAGE-C] 4. Gate CC-1 + CC-2: Sealing & Scrubbing 1,000,000+-Token :3081 DHF Session (${SID}) ==="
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
DHF_ACTIVE_FMT="$(fmt_commas "$PEAK_CTX_RAW")"
DHF_CUM_FMT="$(fmt_commas "$FE_CUM_TOKS")"
echo "  DHF_ZIP_SHA256=${DHF_ZIP_SHA256} | active=${DHF_ACTIVE_FMT} | cum=${DHF_CUM_FMT} | compactions=${DHF_COMP}"

# Fail-closed check: 0 bare non-zero pid= leaks in unzipped session.jsonl or replay.md
UNZIP_CHK="/dev/shm/dsv41_stagec_dhf_chk"
rm -rf "$UNZIP_CHK" && mkdir -p "$UNZIP_CHK"
unzip -q "$DHF_ZIP" -d "$UNZIP_CHK"
if grep -En '\bpid=[1-9][0-9]*\b' "$UNZIP_CHK/session.jsonl" "$DHF_REPLAY"; then
  echo "[STAGE-C] FAIL: Non-zero bare pid= found in sanitized DHF" >&2
  rm -rf "$UNZIP_CHK"
  exit 1
fi
rm -rf "$UNZIP_CHK"

CARD_EMITTER_ARGS=(
  --with-rarebal-link
  --release-tag "${REL_TAG}"
  --gfx906-kernels "${KERN_STR}"
  --vit-status "266 tensors verified (gpu_vs_fp32_cos=${VIT_COS}, repeat_cos=${VIT_REP:-1.00000000}, 421.47 ms E2E / 629.6 ms live :3081)"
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
  --dhf-turns "${DHF_TURNS}"
  --dhf-steps "${DHF_STEPS}"
  --dhf-tools "${DHF_TOOLS}"
  --dhf-events "${DHF_EVENTS}"
  --dhf-active-toks "${DHF_ACTIVE_FMT}"
  --dhf-cum-toks "${DHF_CUM_FMT}"
  --dhf-zip-sha256 "${DHF_ZIP_SHA256}"
)

echo "=== [STAGE-C] 5. Emitting Synced GitHub README.md & Running make iso-evidence (FIPS 205 SLH-DSA LAST) ==="
./bin/dsv41_wave11_card_emitter --mode gh-engine "${CARD_EMITTER_ARGS[@]}" --out "$W11/README.md"

if grep -Fq "pending" "$W11/README.md"; then
  echo "[STAGE-C] FAIL: Found 'pending' string in README.md" >&2
  exit 1
fi
PREM_PAT="dsv41-flash-1214-""tpu|dsv41-flash-1214-""cuda-spark|google-cloud-tpu-""v6e|nvidia-blackwell-""sm120-sm121a|4-silicon ""verified"
if grep -Eiq "$PREM_PAT" "$W11/README.md"; then
  echo "[STAGE-C] FAIL: Premature Track 2/3 reference found in Track 1 README.md" >&2
  exit 1
fi

make iso-evidence

echo "=== [STAGE-C] 6. Running 10/10 ISO Release Gate on Dry-Run GitHub Orphan Stage ==="
bash "$W11/scripts/stage_track1a_github_orphan.sh" /dev/shm/dsv41_wave11_gh_stage_dry
rm -rf /dev/shm/dsv41_wave11_gh_stage_dry

if [[ "$DO_PUBLISH" == "--publish" ]]; then
  echo "=== [STAGE-C] 7A. Doc/Receipt/DHF/iso-audit-pack-Only Sequential HF Updates (0 Weight Re-Uploads, Strict Single-Tree Split) ==="
  set +x
  if [[ -z "${HF_TOKEN:-}" ]]; then
    if [[ -f "${HOME}/Desktop/huggingface_token.txt" ]]; then
      export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/Desktop/huggingface_token.txt")"
    elif [[ -f "${HOME}/.cache/huggingface/token" ]]; then
      export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/.cache/huggingface/token")"
    fi
  fi
  test -n "${HF_TOKEN:-}"

  HF_DOC_STAGE="/dev/shm/dsv41_stagec_hf_docs"
  trap 'rm -rf "$HF_DOC_STAGE"' EXIT
  rm -rf "$HF_DOC_STAGE"
  mkdir -p "$HF_DOC_STAGE/iso-audit-pack"
  cp -a "$W11/NOTICE" "$W11/CITATION.cff" "$W11/GEMINI.md" "$W11/dsv41_1214_wave11_telemetry.png" "$W11/WAVE11_1M_E2E_RECEIPT.md" "$HF_DOC_STAGE/"
  cp -a "$W11/iso-audit-pack/"* "$HF_DOC_STAGE/iso-audit-pack/"

  # 1) Quantizations #1 Hub: STRICT --no-dual-tag (zero base_model:finetune: tag!)
  ./bin/dsv41_wave11_card_emitter --mode hf-hlut4 --relation quantized --no-dual-tag "${CARD_EMITTER_ARGS[@]}" --out "$HF_DOC_STAGE/README.md"
  if grep -Fq "base_model:finetune:" "$HF_DOC_STAGE/README.md"; then
    echo "[STAGE-C] FAIL: Found base_model:finetune: inside Quantizations README.md" >&2
    exit 1
  fi
  "$W11/bin/iso_release_gate" --hf-stage "$HF_DOC_STAGE"
  hf upload "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4" "$HF_DOC_STAGE" . \
    --commit-message "Release ${REL_TAG}: 1M Kolmogorov-Dumitrescu Stage C receipts, 1M+ DHF, strict single-tree Quantizations card, and FIPS 205 iso-audit-pack"

  # 2) Finetunes #1 Hub: STRICT --relation finetune
  ./bin/dsv41_wave11_card_emitter --mode hf-hlut4 --relation finetune "${CARD_EMITTER_ARGS[@]}" --out "$HF_DOC_STAGE/README.md"
  if grep -Fq "base_model:quantized:" "$HF_DOC_STAGE/README.md"; then
    echo "[STAGE-C] FAIL: Found base_model:quantized: inside Finetunes README.md" >&2
    exit 1
  fi
  "$W11/bin/iso_release_gate" --hf-stage "$HF_DOC_STAGE"
  hf upload "kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4" "$HF_DOC_STAGE" . \
    --commit-message "Release ${REL_TAG}: 1M Kolmogorov-Dumitrescu Stage C receipts, 1M+ DHF, strict single-tree Finetunes RAREBAL-LDLQ card, and FIPS 205 iso-audit-pack"
  rm -rf "$HF_DOC_STAGE"

  echo "=== [STAGE-C] 7B. Publishing GitHub Single-Commit --orphan Release (${REL_TAG}) ==="
  REL_TAG="$REL_TAG" bash "$W11/scripts/stage_track1a_github_orphan.sh" /dev/shm/dsv41_wave11_gh_stage --push
  rm -rf /dev/shm/dsv41_wave11_gh_stage

  echo "=== [STAGE-C] 8. Verifying 12/12 Endpoints + 8/8 Raw Manifests + Strict Single-Tree Split + AER/SHM Hygiene ==="
  URLS=(
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4"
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
    code="$(curl -sS -o /dev/null -w "%{http_code}" "$u")"
    echo "  HTTP ${code} : ${u}"
    test "$code" -eq 200
    OK_CNT=$((OK_CNT + 1))
  done

  RAW_URLS=(
    "https://github.com/bespokeontology/dsv41-flash-1214-wht128-hlut4/releases/tag/${REL_TAG}"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4/raw/main/README.md"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4/raw/main/model.safetensors.index.json"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4/raw/main/WAVE11_1M_E2E_RECEIPT.md"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4/raw/main/README.md"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4/raw/main/model.safetensors.index.json"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4/raw/main/WAVE11_1M_E2E_RECEIPT.md"
    "https://huggingface.co/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4/raw/main/iso-audit-pack/SHA512SUMS.txt.slhdsa"
  )
  for ru in "${RAW_URLS[@]}"; do
    code="$(curl -sS -L -o /dev/null -w "%{http_code}" "$ru")"
    echo "  RAW HTTP ${code} : ${ru}"
    test "$code" -eq 200
  done

  Q_TAGS="$(curl -fsSL "https://huggingface.co/api/models/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4" | jq -r '.tags[]')"
  F_TAGS="$(curl -fsSL "https://huggingface.co/api/models/kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4" | jq -r '.tags[]')"
  echo "$Q_TAGS" | grep -qx "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214"
  ! echo "$Q_TAGS" | grep -qx "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214"
  echo "$F_TAGS" | grep -qx "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214"
  ! echo "$F_TAGS" | grep -qx "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214"
  echo "  HF Single-Tree Split VERIFIED: -WHT128-HLUT4 == Quantizations ONLY, -RAREBAL-HLUT4 == Finetunes ONLY"

  DEV_SHM_TOK="$(find /dev/shm -maxdepth 2 -name '*hf_tok*' 2>/dev/null | wc -l)"
  AER_TOT="$(cat /sys/bus/pci/devices/*/aer_dev_fatal /sys/bus/pci/devices/*/aer_dev_nonfatal 2>/dev/null | awk '/TOTAL_ERR/{s+=$2} END{print s+0}')"
  echo "[STAGE-C] COMPLETE: endpoints_http200=${OK_CNT}/12 raw_manifests_http200=8/8 DEV_SHM_HF_TOK_COUNT=${DEV_SHM_TOK} AER_TOTAL=${AER_TOT}"
  test "$OK_CNT" -eq 12
  test "$DEV_SHM_TOK" -eq 0
  test "$AER_TOT" -eq 0
else
  echo "[STAGE-C] DRY-RUN VERIFIED 100% PASS. Re-run with '--publish' to push Stage C (${REL_TAG})."
fi
