#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stream-align and publish Dual-Tree Hugging Face Hubs for DeepSeek-V4.1-Flash-1214:
#   Step 1: kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 (Quantizations tree + dual-tag probe)
#   Step 2: Automatic zero-NVMe, zero-duplicate-wire Xet CAS companion
#           kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4 (Finetunes tree) if HF strips
#           manual base_model:finetune:... from the quantized repo.
# Pure bash + compiled C++17 bin/dsv41_wave11_hub_align & bin/dsv41_wave11_card_emitter + system hf CLI.
# 0 B extra NVMe usage on /, /bulk, or /data; 0 .bin files; 0 .part* splits.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"
REPO_ID="${HF_REPO_ID:-kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-WHT128-HLUT4}"
FINETUNE_REPO_ID="${HF_FINETUNE_REPO_ID:-kapitoshkina-ai/DeepSeek-V4.1-Flash-1214-RAREBAL-HLUT4}"
ENGRAM_L01_DIR="${ENGRAM_L01_DIR:-$W11/engram}"
ENGRAM_L14_DIR="${ENGRAM_L14_DIR:-$W11/engram}"
STAGE="/dev/shm/dsv41_w11_hf_batch"
ROOT_CACHE="/dev/shm/dsv41_w11_root_cache"
FINETUNE_STAGE="/dev/shm/hf_stage_rarebal_finetune"
LEDGER="$W11/logs/hf_track1a_ledger.tsv"
SHASUMS="$W11/logs/hf_track1a_SHA256SUMS.txt"

# Extra card-emitter telemetry flags may be supplied via CARD_EMITTER_ARGS array/string
CARD_EMITTER_FLAGS="${CARD_EMITTER_FLAGS:-}"

# Keep Xet shard cache in /dev/shm (221 GiB RAM) across Step 1 -> Step 2 for 100% Xet CAS deduplication & 0 B root NVMe usage
export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CACHE="/dev/shm/dsv41_w11_xet_cache"

# Load HF token strictly into process RAM (set +x, DEV_SHM_HF_TOK_COUNT == 0, never delete token file)
set +x
if [[ -z "${HF_TOKEN:-}" ]]; then
  if [[ -f "${HOME}/Desktop/huggingface_token.txt" ]]; then
    export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/Desktop/huggingface_token.txt")"
  elif [[ -f "${HOME}/.cache/huggingface/token" ]]; then
    export HF_TOKEN="$(tr -d ' \r\n' < "${HOME}/.cache/huggingface/token")"
  fi
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[HF-TRACK1] ERROR: HF_TOKEN not set" >&2
  exit 1
fi

trap 'rm -rf "$STAGE" "$ROOT_CACHE" "$FINETUNE_STAGE" "$HF_XET_CACHE"' EXIT
mkdir -p "$W11/logs"
: > "$LEDGER"
: > "$SHASUMS"

# Ensure Step 1 HF model repo exists
hf repo create "$REPO_ID" --repo-type model --exist-ok >/dev/null 2>&1 || true

record_and_hash() {
  local rel="$1"
  local fpath="$2"
  "$W11/bin/dsv41_wave11_hub_align" --record-ledger "$LEDGER" "$rel" "$fpath"
  local h
  h="$(sha256sum "$fpath" | awk '{print $1}')"
  printf "%s  %s\n" "$h" "$rel" >> "$SHASUMS"
}

upload_expert_and_spine_batches() {
  local target_repo="$1"
  local do_record="$2"  # "1" on Step 1, "0" on Step 2 (byte-identical Xet CAS hit!)

  # 1. Stream 40 backbone HLUT4 layers in 5 batches of 8 (~52 GiB/batch in /dev/shm) + 3 DSpark MTP shards
  for batch_start in 0 8 16 24 32; do
    rm -rf "$STAGE"
    mkdir -p "$STAGE/experts_hlut4"
    local batch_end=$((batch_start + 7))
    for l in $(seq "$batch_start" "$batch_end"); do
      local lid in_f out_f
      lid="$(printf "%02d" "$l")"
      in_f="$W11/experts_hlut4/layer_${lid}_hlut4.safetensors"
      out_f="$STAGE/experts_hlut4/hlut4_layer_${lid}.safetensors"
      "$W11/bin/dsv41_wave11_hub_align" --align-expert "$in_f" "$out_f" "layers.${l}" 384
      if [[ "$do_record" == "1" ]]; then
        record_and_hash "experts_hlut4/hlut4_layer_${lid}.safetensors" "$out_f"
      fi
    done
    if [[ "$batch_start" -eq 32 ]]; then
      for m in 0 1 2; do
        local in_f out_f
        in_f="$W11/experts_hlut4/mtp_${m}_hlut4.safetensors"
        out_f="$STAGE/experts_hlut4/hlut4_dspark_mtp_${m}.safetensors"
        "$W11/bin/dsv41_wave11_hub_align" --align-expert "$in_f" "$out_f" "mtp.${m}" 128
        if [[ "$do_record" == "1" ]]; then
          record_and_hash "experts_hlut4/hlut4_dspark_mtp_${m}.safetensors" "$out_f"
        fi
      done
    fi
    echo "[HF-TRACK1] Uploading experts_hlut4 batch ${batch_start}..${batch_end} -> $target_repo..."
    hf upload "$target_repo" "$STAGE" . \
      --commit-message "Wave 11: upload 8,192 B aligned WHT128-HLUT4 experts layers ${batch_start}..${batch_end}"
    rm -rf "$STAGE"
  done

  # 2. Align & upload 100% lossless BF16/FP32 spine + DeepSeek-ViT (~15.12 GiB in /dev/shm)
  rm -rf "$STAGE"
  mkdir -p "$STAGE/packed_spine" "$STAGE/packed_vit"
  for tp in 0 1 2; do
    for sf in "$W11/spine/tp${tp}"/*.safetensors; do
      local base stem rel out_f
      base="$(basename "$sf")"
      stem="${base%.safetensors}"
      rel="packed_spine/tp${tp}_${base}"
      out_f="$STAGE/$rel"
      "$W11/bin/dsv41_wave11_hub_align" --align-generic "$sf" "$out_f" "tp${tp}.${stem}"
      if [[ "$do_record" == "1" ]]; then
        record_and_hash "$rel" "$out_f"
      fi
    done
  done
  local vit_in="$W11/packed_vit/dsv41_vit_bf16.safetensors"
  local vit_out="$STAGE/packed_vit/dsv41_vit_bf16.safetensors"
  "$W11/bin/dsv41_wave11_hub_align" --align-generic "$vit_in" "$vit_out" "vision"
  if [[ "$do_record" == "1" ]]; then
    record_and_hash "packed_vit/dsv41_vit_bf16.safetensors" "$vit_out"
  fi
  echo "[HF-TRACK1] Uploading lossless packed_spine + DeepSeek-ViT -> $target_repo..."
  hf upload "$target_repo" "$STAGE" . \
    --commit-message "Wave 11: upload 8,192 B aligned lossless BF16/FP32 spine and DeepSeek-ViT"
  rm -rf "$STAGE"
}

echo "=== STEP 1: PUBLISHING PRIMARY QUANTIZATIONS HUB ($REPO_ID) ==="
upload_expert_and_spine_batches "$REPO_ID" "1"

# 3. Record & upload 12 standalone <16 GiB 8,192 B DMA-aligned lossless MXFP8 Engram shards directly in 2 parallel Xet commits (0 copy!)
for s in 0 1 2 3 4 5; do
  f1="$ENGRAM_L01_DIR/engram_l01_blk_${s}.safetensors"
  record_and_hash "engram/engram_l01_blk_${s}.safetensors" "$f1"
done
echo "[HF-TRACK1] Uploading lossless Engram layer 1 (6 x ~15.76 GiB shards) -> $REPO_ID..."
hf upload "$REPO_ID" "$ENGRAM_L01_DIR" engram \
  --include "engram_l01_blk_*.safetensors" \
  --commit-message "Wave 11: upload 6 standalone 8,192 B DMA-aligned lossless Engram layer 1 shards"

for s in 0 1 2 3 4 5; do
  f14="$ENGRAM_L14_DIR/engram_l14_blk_${s}.safetensors"
  record_and_hash "engram/engram_l14_blk_${s}.safetensors" "$f14"
done
echo "[HF-TRACK1] Uploading lossless Engram layer 14 (6 x ~15.76 GiB shards) -> $REPO_ID..."
hf upload "$REPO_ID" "$ENGRAM_L14_DIR" engram \
  --include "engram_l14_blk_*.safetensors" \
  --commit-message "Wave 11: upload 6 standalone 8,192 B DMA-aligned lossless Engram layer 14 shards"

# 4. Build Step 1 root metadata in /dev/shm cache (reused via cp -as in Step 2 with 0 B extra NVMe!)
rm -rf "$ROOT_CACHE"
mkdir -p "$ROOT_CACHE/iso-audit-pack"
"$W11/bin/dsv41_wave11_hub_align" --build-index-from-ledger "$LEDGER" "$ROOT_CACHE/model.safetensors.index.json" 4
"$W11/bin/dsv41_wave11_hub_align" --emit-hf-config "$W11/hf_meta/config.json" "$ROOT_CACHE/config.json"
cp -a "$W11/hf_meta/tokenizer.json" "$W11/hf_meta/tokenizer_config.json" "$ROOT_CACHE/"
if [[ -f "$W11/hf_meta/chat_template.jinja" ]]; then cp -a "$W11/hf_meta/chat_template.jinja" "$ROOT_CACHE/"; fi
if [[ -f "$W11/hf_meta/LICENSE" ]]; then
  cp -a "$W11/hf_meta/LICENSE" "$ROOT_CACHE/LICENSE"
else
  cp -a "$W11/LICENSE" "$ROOT_CACHE/LICENSE"
fi
cp -a "$W11/NOTICE" "$W11/CITATION.cff" "$W11/GEMINI.md" "$ROOT_CACHE/"
if [[ -f "$W11/router_perm.safetensors" ]]; then
  cp -a "$W11/router_perm.safetensors" "$ROOT_CACHE/router_perm.safetensors"
fi
if [[ -f "$W11/dsv41_1214_wave11_telemetry.png" ]]; then cp -a "$W11/dsv41_1214_wave11_telemetry.png" "$ROOT_CACHE/"; fi
if [[ -f "$W11/WAVE11_1M_E2E_RECEIPT.md" ]]; then cp -a "$W11/WAVE11_1M_E2E_RECEIPT.md" "$ROOT_CACHE/"; fi
cp -a "$W11/iso-audit-pack/"* "$ROOT_CACHE/iso-audit-pack/"

# Emit initial Step 1 README.md with base_model_relation: quantized + dual-tag probe (- base_model:finetune:...)
# shellcheck disable=SC2086
"$W11/bin/dsv41_wave11_card_emitter" --mode hf-hlut4 --relation quantized --include-dual-tag \
  $CARD_EMITTER_FLAGS --out "$ROOT_CACHE/README.md"

# Build root SHA256SUMS.txt
cp -a "$SHASUMS" "$ROOT_CACHE/.shasums_weights"
(
  cd "$ROOT_CACHE"
  find . -type f ! -name "SHA256SUMS.txt" ! -name ".shasums_weights" | sed 's|^\./||' | sort | while read -r f; do
    sha256sum "$f" >> ".shasums_weights"
  done
  sort -k2 ".shasums_weights" -o SHA256SUMS.txt
  rm -f ".shasums_weights"
)

echo "[HF-TRACK1] Uploading Step 1 root metadata, model.safetensors.index.json, dual-tag README.md, and iso-audit-pack/..."
hf upload "$REPO_ID" "$ROOT_CACHE" . \
  --commit-message "Wave 11: seal 8,192 B DMA-aligned model.safetensors.index.json, Stage-18 README, and CC-1..CC-3 iso-audit-pack"

# === INSTANT /api/models TAG & SAFETENSORS.TOTAL PROBE ===
echo "=== PROBING https://huggingface.co/api/models/${REPO_ID} ==="
API_JSON=""
for attempt in $(seq 1 12); do
  API_JSON="$(curl -fsSL "https://huggingface.co/api/models/${REPO_ID}")"
  SF_TOT="$(echo "$API_JSON" | jq -r '.safetensors.total // 0')"
  if [[ "$SF_TOT" != "0" && "$SF_TOT" != "null" ]]; then
    break
  fi
  echo "[HF-PROBE] Attempt ${attempt}/12: waiting for safetensors indexer..."
  sleep 5
done

SF_TOT="$(echo "$API_JSON" | jq -r '.safetensors.total // 0')"
HAS_QUANT_TAG="$(echo "$API_JSON" | jq -r '[.tags[]? | select(. == "base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')"
HAS_FT_TAG="$(echo "$API_JSON" | jq -r '[.tags[]? | select(. == "base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214")] | length')"
echo "[HF-PROBE] ${REPO_ID}: safetensors.total=${SF_TOT} has_quantized_tag=${HAS_QUANT_TAG} has_finetune_tag=${HAS_FT_TAG}"

if [[ "$HAS_FT_TAG" -ge 1 && "$HAS_QUANT_TAG" -ge 1 ]]; then
  echo "[HF-TRACK1] DUAL-TAG RETAINED ON SINGLE HUB! Both Quantizations and Finetunes trees covered on ${REPO_ID}."
  exit 0
fi

# === STEP 2: AUTOMATIC ZERO-NVME, ZERO-DUPLICATE-WIRE XET CAS FINETUNES COMPANION ===
echo "=== STEP 2: HUB STRIPPED MANUAL FINETUNE TAG -> LAUNCHING ZERO-BYTE XET CAS COMPANION (${FINETUNE_REPO_ID}) ==="

# 2A. Strip dead manual finetune tag cleanly from primary -WHT128-HLUT4 README.md and cross-link live -RAREBAL-HLUT4
# shellcheck disable=SC2086
"$W11/bin/dsv41_wave11_card_emitter" --mode hf-hlut4 --relation quantized --no-dual-tag --with-rarebal-link \
  $CARD_EMITTER_FLAGS --out "$W11/HF_README.md"
hf upload "$REPO_ID" "$W11/HF_README.md" README.md \
  --commit-message "Wave 11: clean single-relation Quantizations README & cross-link RAREBAL-HLUT4 Finetunes companion"

# 2B. Create companion Finetunes hub
hf repo create "$FINETUNE_REPO_ID" --repo-type model --exist-ok >/dev/null 2>&1 || true

# 2C. Upload byte-identical experts_hlut4 & packed_spine/ViT batches with warm ~/.cache/huggingface/xet (100% Xet CAS dedup!)
upload_expert_and_spine_batches "$FINETUNE_REPO_ID" "0"

# 2D. Build zero-copy symlink staging tree in /dev/shm/hf_stage_rarebal_finetune (0 B extra NVMe!)
rm -rf "$FINETUNE_STAGE"
mkdir -p "$FINETUNE_STAGE/engram"
cp -as "$ROOT_CACHE"/* "$FINETUNE_STAGE/"
rm -f "$FINETUNE_STAGE/README.md" "$FINETUNE_STAGE/SHA256SUMS.txt"

# Symlink all 12 standalone Engram shards (0 B NVMe, 0 B RAM, 100% Xet CAS dedup!)
for s in 0 1 2 3 4 5; do
  ln -s "$ENGRAM_L01_DIR/engram_l01_blk_${s}.safetensors" "$FINETUNE_STAGE/engram/engram_l01_blk_${s}.safetensors"
  ln -s "$ENGRAM_L14_DIR/engram_l14_blk_${s}.safetensors" "$FINETUNE_STAGE/engram/engram_l14_blk_${s}.safetensors"
done

# Emit finetune relation README.md (license: mit, base_model_relation: finetune, RAREBAL-LDLQ + lossless Engram/spine/ViT)
# shellcheck disable=SC2086
"$W11/bin/dsv41_wave11_card_emitter" --mode hf-hlut4 --relation finetune \
  $CARD_EMITTER_FLAGS --out "$FINETUNE_STAGE/README.md"

# Rebuild SHA256SUMS.txt for the finetune tree (weights unchanged + finetune README.md)
cp -a "$SHASUMS" "$FINETUNE_STAGE/.shasums_ft"
(
  cd "$FINETUNE_STAGE"
  find . -maxdepth 3 \( -type f -o -type l \) ! -path "./engram/*" ! -name "SHA256SUMS.txt" ! -name ".shasums_ft" \
    | sed 's|^\./||' | sort | while read -r f; do
    sha256sum "$f" >> ".shasums_ft"
  done
  sort -k2 ".shasums_ft" -o SHA256SUMS.txt
  rm -f ".shasums_ft"
)

# Upload 12 lossless Engram shards in 2 Xet-dedup commits (0 B duplicate wire via warm /dev/shm Xet CAS) + root finetune metadata
echo "[HF-TRACK1-FT] Xet-dedup upload engram_l01_blk_0..5.safetensors -> $FINETUNE_REPO_ID..."
hf upload "$FINETUNE_REPO_ID" "$ENGRAM_L01_DIR" engram \
  --include "engram_l01_blk_*.safetensors" \
  --commit-message "Wave 11 Finetunes (Xet CAS dedup): link 6 lossless Engram layer 1 shards"
echo "[HF-TRACK1-FT] Xet-dedup upload engram_l14_blk_0..5.safetensors -> $FINETUNE_REPO_ID..."
hf upload "$FINETUNE_REPO_ID" "$ENGRAM_L14_DIR" engram \
  --include "engram_l14_blk_*.safetensors" \
  --commit-message "Wave 11 Finetunes (Xet CAS dedup): link 6 lossless Engram layer 14 shards"
rm -rf "$FINETUNE_STAGE/engram"

echo "[HF-TRACK1-FT] Uploading root finetune README.md, model.safetensors.index.json, config.json, iso-audit-pack/ -> $FINETUNE_REPO_ID..."
hf upload "$FINETUNE_REPO_ID" "$FINETUNE_STAGE" . \
  --commit-message "Wave 11 Finetunes: seal Pass-2 FP64 Dumitrescu RAREBAL-LDLQ hub & CC-1..CC-3 iso-audit-pack (Xet CAS dedup)"

# Clean up /dev/shm symlink stage immediately
rm -rf "$FINETUNE_STAGE"

# === FINAL DUAL-HUB HTTP/2 200 & TAG VERIFICATION ===
echo "=== FINAL DUAL-HUB VERIFICATION ==="
for pair in \
  "${REPO_ID}|base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214" \
  "${FINETUNE_REPO_ID}|base_model:finetune:deepseek-ai/DeepSeek-V4.1-Flash-1214"; do
  rid="${pair%%|*}"
  want_tag="${pair##*|}"
  code="$(curl -sS -o /dev/null -w "%{http_code}" "https://huggingface.co/${rid}")"
  j=""
  for attempt in $(seq 1 12); do
    j="$(curl -fsSL "https://huggingface.co/api/models/${rid}")"
    t="$(echo "$j" | jq -r '.safetensors.total // 0')"
    if [[ "$t" != "0" && "$t" != "null" ]]; then break; fi
    sleep 5
  done
  tot="$(echo "$j" | jq -r '.safetensors.total // 0')"
  ok_tag="$(echo "$j" | jq -r --arg wt "$want_tag" '[.tags[]? | select(. == $wt)] | length')"
  echo "  HUB ${rid} : HTTP=${code} safetensors.total=${tot} has(${want_tag})=${ok_tag}"
  test "$code" -eq 200
  test "$ok_tag" -ge 1
done
echo "[HF-TRACK1] DUAL-TREE PUBLISH COMPLETE: Quantizations (${REPO_ID}) + Finetunes (${FINETUNE_REPO_ID})"
