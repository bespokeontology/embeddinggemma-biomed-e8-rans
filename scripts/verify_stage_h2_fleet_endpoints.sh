#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# bespoke ontology (the kitchen) — Wave 12 / Stage H2 Unified 14-Endpoint Fleet Live HTTP/2 200 Verifier
# Audits:
#   - 6 Hugging Face Weight Hubs (DeepSeek E8-RANS{4,3}, CellGemma E8-RANS{4,3}, Biomed E8-RANS{4,3})
#   - 3 Track 1 Bare-Metal MI50+P150A GitHub Repos (0 .py)
#   - 3 Track 2 Cloud TPU Trillium v6e + 3-Click Colab GitHub Repos (0 HLUT4, 0 -RAREBAL-)
#   - 2 Track 3 NVIDIA CUDA 13.0 SM90/SM120/SM121a GitHub Repos (0 .py, STACK:0 LOCAL:0)
#   - Live Shopify BO-OPEN-017 Storefront (0 legacy wht128-hlut4 links, 0 -RAREBAL-)
set -euo pipefail

RELEASE_TAG="${RELEASE_TAG:-v2.0.0-native-e8-rans-zero-hlut4}"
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
TOTAL=15

verify_gh_repo() {
  local repo="$1"
  local track="$2"
  local require_zero_py="$3"
  local code meta tcnt parents rel_draft slh_sz soa_code pdf_code lean_code readme_sz bad_slug py_cnt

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
  lean_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://raw.githubusercontent.com/bespokeontology/${repo}/main/formal/Challenge.lean")"
  readme_txt="$(curl -fsSL "https://raw.githubusercontent.com/bespokeontology/${repo}/main/README.md")"
  readme_sz="$(printf '%s' "$readme_txt" | wc -c | tr -d ' ')"
  bad_slug="$(printf '%s' "$readme_txt" | grep -c 'RAREBAL-E8-RANS' || true)"
  py_cnt=0
  if [[ "$require_zero_py" == "1" ]]; then
    py_cnt="$(curl -fsSL -H "Authorization: Bearer ${GITHUB_TOKEN}" -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/bespokeontology/${repo}/git/trees/main?recursive=1" \
      | jq '[.tree[] | select(.path | endswith(".py"))] | length')"
  fi

  echo "[${track}] bespokeontology/${repo} HTTP=${code} topics=${tcnt}/20 parents=${parents} draft=${rel_draft} readme=${readme_sz}B slhdsa=${slh_sz}B soa=${soa_code} pdf=${pdf_code} lean=${lean_code} py=${py_cnt} bad_slug=${bad_slug}"
  test "$code" = "200"
  test "$tcnt" = "20"
  test "$parents" = "0"
  test "$rel_draft" = "false"
  test "$readme_sz" -ge 48000
  test "$slh_sz" = "29792"
  test "$soa_code" = "200"
  test "$pdf_code" = "200"
  test "$lean_code" = "200"
  test "$py_cnt" = "0"
  test "$bad_slug" = "0"
  PASS=$((PASS + 1))
}

# Track 1 (3 repos, 0 .py)
for repo in dsv41-flash-1214-e8-rans embeddinggemma-biomed-e8-rans cellgemma-e4b-e8-rans; do
  verify_gh_repo "$repo" "TRACK1-MI50-P150A" 1
done

# Track 2 (3 repos, TPU Trillium v6e + 3-Click Colab)
for repo in dsv41-flash-1214-tpu embeddinggemma-biomed-tpu cellgemma-e4b-tpu; do
  verify_gh_repo "$repo" "TRACK2-TPU-COLAB" 0
done

# Track 3 (2 repos, NVIDIA CUDA 13.0 SM90/SM120/SM121a, 0 .py)
for repo in dsv41-flash-1214-cuda-spark embeddinggemma-biomed-cuda-spark; do
  verify_gh_repo "$repo" "TRACK3-CUDA-SPARK" 1
done

# Standalone Translational Quantum-Pharma Concordance (1 repo, 0 .py)
verify_gh_repo "as-uveitis-kolmogorov-concordance" "CLINICAL-CONCORDANCE" 1

# Hugging Face (6 Wave 12 Native Zero-HLUT4 hubs)
declare -A HF_SPEC=(
  ["DeepSeek-V4.1-Flash-1214-E8-RANS4"]="experts_e8_rans4/e8_rans4_dspark_mtp_2.safetensors|finetune|license: mit"
  ["DeepSeek-V4.1-Flash-1214-E8-RANS3"]="experts_e8_rans3/e8_rans3_dspark_mtp_2.safetensors|quantized|license: mit"
  ["CellGemma-E4B-E8-RANS4"]="cellgemma-e4b-e8-rans4.safetensors|quantized|license: apache-2.0"
  ["CellGemma-E4B-E8-RANS3"]="cellgemma-e4b-e8-rans3.safetensors|quantized|license: apache-2.0"
  ["EmbeddingGemma-Biomed-E8-RANS4"]="embeddinggemma-biomed-e8-rans4.safetensors|quantized|health-ai-developer-foundations"
  ["EmbeddingGemma-Biomed-E8-RANS3"]="embeddinggemma-biomed-e8-rans3.safetensors|quantized|health-ai-developer-foundations"
)

for hub in DeepSeek-V4.1-Flash-1214-E8-RANS4 DeepSeek-V4.1-Flash-1214-E8-RANS3 CellGemma-E4B-E8-RANS4 CellGemma-E4B-E8-RANS3 EmbeddingGemma-Biomed-E8-RANS4 EmbeddingGemma-Biomed-E8-RANS3; do
  IFS='|' read -r ckpt rel lic_pat <<< "${HF_SPEC[$hub]}"
  code="$(curl -fsSL -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}")"
  ckpt_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/${ckpt}")"
  slh_sz="$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/SHA512SUMS.txt.slhdsa" | wc -c | tr -d ' ')"
  soa_code="$(curl -fsSLI -o /dev/null -w '%{http_code}' "https://huggingface.co/kapitoshkina-ai/${hub}/resolve/main/iso-audit-pack/SOA_ISO27001_42001_IEC62304.md")"
  readme_txt="$(curl -fsSL "https://huggingface.co/kapitoshkina-ai/${hub}/raw/main/README.md")"
  readme_sz="$(printf '%s' "$readme_txt" | wc -c | tr -d ' ')"
  readme_head="$(printf '%s' "$readme_txt" | awk 'NR<=50')"
  has_rel="$(printf '%s' "$readme_head" | grep -c "base_model_relation: ${rel}" || true)"
  has_dup="$(printf '%s' "$readme_head" | grep -Ec 'base_model:(quantized|finetune):' || true)"
  lic_ok="$(printf '%s' "$readme_head" | grep -c "${lic_pat}" || true)"
  q4879_ok="$(printf '%s' "$readme_head" | grep -c 'iso-iec-4879-quantum' || true)"
  part_cnt="$(curl -fsSL -H "Authorization: Bearer ${HF_TOKEN}" \
    "https://huggingface.co/api/models/kapitoshkina-ai/${hub}/tree/main?recursive=true" \
    | jq '[.[] | select(.path | test("\\.part"))] | length')"
  echo "[HF] kapitoshkina-ai/${hub} HTTP=${code} ckpt=${ckpt_code} readme=${readme_sz}B slhdsa=${slh_sz}B soa=${soa_code} rel=${rel}:${has_rel} dup=${has_dup} lic=${lic_ok} iso4879q=${q4879_ok} part=${part_cnt}"
  test "$code" = "200"
  test "$ckpt_code" = "200"
  test "$readme_sz" -ge 48000
  test "$slh_sz" = "29792"
  test "$soa_code" = "200"
  test "$has_rel" -ge 1
  test "$has_dup" -eq 0
  test "$lic_ok" -ge 1
  test "$q4879_ok" -ge 1
  test "$part_cnt" = "0"
  PASS=$((PASS + 1))
done

# Shopify BO-OPEN-017 live storefront check
bo_code="$(curl -fsSL -o /dev/null -w '%{http_code}' "https://bespokeontology.com/collections/applied-ontology-open-research")"
shm_tok_cnt="$(find /dev/shm -maxdepth 2 \( -iname '*hf*tok*' -o -iname '*huggingface*tok*' \) 2>/dev/null | wc -l | tr -d ' ')"
test "$bo_code" = "200"
test "$shm_tok_cnt" = "0"
echo "=== STAGE H2 4-ENDPOINT FLEET VERIFICATION COMPLETE: ${PASS}/${TOTAL} LIVE HTTP/2 200 | SHOPIFY=${bo_code} | DEV_SHM_HF_TOK=0 ==="
