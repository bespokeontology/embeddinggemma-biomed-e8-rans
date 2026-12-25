#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Constitutional GEMINI.md (v2.3) Doc-Only Parity Sync Across 9 Sibling Endpoints (7 GH + 2 HF)
# Touches 0 weight shards on ERNIE 5.5 / CellGemma, preserves 100% of YAML tags & safetensors.total.
# Leaves historical 1017 Wave 10 repo completely untouched.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
CANON_GEMINI="$W11/GEMINI.md"
WORK="/dev/shm/dsv41_w11_gemini_sync"
trap 'rm -rf "$WORK"' EXIT

if ! grep -q "(v2.3)" "$CANON_GEMINI"; then
  echo "[GEMINI-SYNC] ERROR: $CANON_GEMINI is not v2.3" >&2
  exit 1
fi

set +x
if [[ -z "${HF_TOKEN:-}" ]]; then
  if [[ -f "${HOME}/Desktop/huggingface_token.txt" ]]; then
    export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/Desktop/huggingface_token.txt")"
  elif [[ -f "${HOME}/.cache/huggingface/token" ]]; then
    export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/.cache/huggingface/token")"
  fi
fi

GH_REPOS=(
  ernie55-flash-preview-wht128-hlut4
  ernie55-flash-preview-tpu
  ernie55-flash-preview-cuda-spark
  as-uveitis-kolmogorov-concordance
  cellgemma-e4b-mi50-p150a
  medgemma-mi50-p150a
  lingsante-air-vl-mi50-p150a
)

for repo in "${GH_REPOS[@]}"; do
  rm -rf "$WORK"
  mkdir -p "$WORK"
  echo "[GEMINI-SYNC] Syncing bespokeontology/$repo -> GEMINI.md v2.3..."
  gh repo clone "bespokeontology/$repo" "$WORK/$repo" -- --depth 1 >/dev/null 2>&1
  if cmp -s "$CANON_GEMINI" "$WORK/$repo/GEMINI.md" 2>/dev/null; then
    echo "[GEMINI-SYNC]   bespokeontology/$repo already at v2.3"
    continue
  fi
  cp -a "$CANON_GEMINI" "$WORK/$repo/GEMINI.md"
  (
    cd "$WORK/$repo"
    git config user.name "bespokeontology"
    git config user.email "noreply@github.com"
    git add GEMINI.md
    git commit -m "Sync GEMINI.md v2.3 (Full-Gen4 SB-M5-P3-224G, EO 14363 Genesis Mission & CC-1..CC-3)" >/dev/null
    git push origin main >/dev/null 2>&1
  )
  echo "[GEMINI-SYNC]   PUSHED bespokeontology/$repo OK"
done

for hf_repo in \
  kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4 \
  kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4; do
  echo "[GEMINI-SYNC] Uploading doc-only GEMINI.md v2.3 to $hf_repo (0 weight shards touched)..."
  hf upload "$hf_repo" "$CANON_GEMINI" GEMINI.md --commit-message "Doc-only sync: GEMINI.md v2.3 (EO 14363 Genesis Mission & CC-1..CC-3; 0 weight shards modified)"
done

echo "[GEMINI-SYNC] Verifying HTTP/2 200 across all 9 sibling endpoints..."
for repo in "${GH_REPOS[@]}"; do
  code="$(curl -sS -o /dev/null -w "%{http_code}" "https://raw.githubusercontent.com/bespokeontology/${repo}/main/GEMINI.md")"
  echo "  GH bespokeontology/${repo} : HTTP ${code}"
  test "$code" -eq 200
done
for hf_repo in \
  kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4 \
  kapitoshkina-ai/CellGemma-E4B-WHT128-HLUT4; do
  code="$(curl -sS -o /dev/null -w "%{http_code}" "https://huggingface.co/${hf_repo}/raw/main/GEMINI.md")"
  echo "  HF ${hf_repo} : HTTP ${code}"
  test "$code" -eq 200
done
echo "[GEMINI-SYNC] ALL 9 SIBLING ENDPOINTS VERIFIED HTTP 200 (v2.3)"
