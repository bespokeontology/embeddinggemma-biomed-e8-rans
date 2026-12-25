#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H Phase H1 6-Endpoint Live HTTP/2 200 Verifier
set -euo pipefail

RELEASE_TAG="v2.0.0-native-e8-rans-zero-hlut4"
set +x
GITHUB_TOKEN="${GITHUB_TOKEN:-$(gh auth token 2>/dev/null || true)}"
HF_TOKEN="${HF_TOKEN:-}"
if [ -z "$HF_TOKEN" ]; then
  if [ -f "$HOME/.cache/huggingface/token" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token")"
  elif [ -f "$HOME/Desktop/huggingface_token.txt" ]; then
    HF_TOKEN="$(tr -d '[:space:]' < "$HOME/Desktop/huggingface_token.txt")"
  fi
fi

PASS=0
TOTAL=6

for repo in embeddinggemma-biomed-e8-rans cellgemma-e4b-e8-rans; do
  code="$(curl -fsSL -o /dev/null -w '%{http_code}' "https://github.com/bespokeontology/${repo}")"
  meta="$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}")"
  tcnt="$(echo "$meta" | jq '.topics | length')"
  parents="$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/commits/main" | jq '.parents | length')"
  rel_draft="$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/bespokeontology/${repo}/releases/tags/${RELEASE_TAG}" | jq -r '.draft')"
  slh_sz="$(curl -fsSL "https://raw.githubusercontent.com/bespokeontology/${repo}/main/SHA512SUMS.txt.slhdsa" | wc -c | tr -d ' ')"
  soa_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://raw.githubusercontent.com/bespokeontology/${repo}/main/iso-audit-pack/SOA_ISO27001_42001_IEC62304.md")"
  pdf_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://raw.githubusercontent.com/bespokeontology/${repo}/main/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf")"
  sbom_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://raw.githubusercontent.com/bespokeontology/${repo}/main/iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json")"
  lean_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://raw.githubusercontent.com/bespokeontology/${repo}/main/formal/Challenge.lean")"
  dhf_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://github.com/bespokeontology/${repo}/releases/download/${RELEASE_TAG}/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip")"
  echo "[GH] bespokeontology/${repo} HTTP=${code} topics=${tcnt}/20 parents=${parents} draft=${rel_draft} slhdsa=${slh_sz}B soa=${soa_code} pdf=${pdf_code} sbom=${sbom_code} lean=${lean_code} dhf_HTTP=${dhf_code}"
  test "$code" = "200"
  test "$tcnt" = "20"
  test "$parents" = "0"
  test "$rel_draft" = "false"
  test "$slh_sz" = "29792"
  test "$soa_code" = "200"
  test "$pdf_code" = "200"
  test "$sbom_code" = "200"
  test "$lean_code" = "200"
  test "$dhf_code" = "200"
  PASS=$((PASS + 1))
done

declare -A CKPT_MAP=(
  ["EmbeddingGemma-Biomed-E8-RANS4"]="embeddinggemma-biomed-e8-rans4.safetensors"
  ["EmbeddingGemma-Biomed-E8-RANS3"]="embeddinggemma-biomed-e8-rans3.safetensors"
  ["CellGemma-E4B-E8-RANS4"]="cellgemma-e4b-e8-rans4.safetensors"
  ["CellGemma-E4B-E8-RANS3"]="cellgemma-e4b-e8-rans3.safetensors"
)

for hub in EmbeddingGemma-Biomed-E8-RANS4 EmbeddingGemma-Biomed-E8-RANS3 CellGemma-E4B-E8-RANS4 CellGemma-E4B-E8-RANS3; do
  ckpt="${CKPT_MAP[$hub]}"
  code="$(curl -fsSL -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}")"
  ckpt_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/${ckpt}")"
  slh_sz="$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/SHA512SUMS.txt.slhdsa" | wc -c | tr -d ' ')"
  soa_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/iso-audit-pack/SOA_ISO27001_42001_IEC62304.md")"
  pdf_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/iso-audit-pack/artifacts/iso_conformance_dossier_4page.pdf")"
  sbom_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/iso-audit-pack/receipts/cyclonedx_1_5_minimal_soup.json")"
  lean_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/formal/Challenge.lean")"
  dhf_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/iso-audit-pack/dhf/dsh-session-dsv41-1214-wave12-stage-h1-sanitized.zip")"
  part_cnt="$(curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" \
    "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main?recursive=true" \
    | jq '[.[] | select(.path | test("\\.part"))] | length')"
  readme_head="$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/README.md" | awk 'NR<=45')"
  has_rel="$(echo "$readme_head" | grep -c 'base_model_relation: quantized' || true)"
  has_dup="$(echo "$readme_head" | grep -c 'base_model:quantized:' || true)"
  if [[ "$hub" == EmbeddingGemma-* ]]; then
    lic_ok="$(echo "$readme_head" | grep -c 'health-ai-developer-foundations' || true)"
  else
    lic_ok="$(echo "$readme_head" | grep -c 'license: apache-2.0' || true)"
  fi
  echo "[HF] kapitoshkina-ai/${hub} HTTP=${code} ckpt_HTTP=${ckpt_code} slhdsa=${slh_sz}B soa=${soa_code} pdf=${pdf_code} sbom=${sbom_code} lean=${lean_code} dhf_HTTP=${dhf_code} part=${part_cnt} lic_ok=${lic_ok} no_dual_tag_ok=$((has_rel > 0 && has_dup == 0))"
  test "$code" = "200"
  test "$ckpt_code" = "200"
  test "$slh_sz" = "29792"
  test "$soa_code" = "200"
  test "$pdf_code" = "200"
  test "$sbom_code" = "200"
  test "$lean_code" = "200"
  test "$dhf_code" = "200"
  test "$part_cnt" = "0"
  test "$lic_ok" -ge 1
  test "$has_rel" -ge 1
  test "$has_dup" -eq 0
  PASS=$((PASS + 1))
done

shm_tok_cnt="$(find /dev/shm -maxdepth 2 \( -iname '*hf*tok*' -o -iname '*huggingface*tok*' \) 2>/dev/null | wc -l | tr -d ' ')"
test "$shm_tok_cnt" = "0"
echo "=== STAGE H1 VERIFICATION COMPLETE: ${PASS}/${TOTAL} LIVE HTTP/2 200 (0 .part*, 29,792 B FIPS 205, DEV_SHM_HF_TOK=0) ==="
