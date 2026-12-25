#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 11 Stage G.1 DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4 Frontend Server Launcher (:8042)
# 5x MI50 (HIP_VISIBLE_DEVICES=1,2,3,0,4) + 3x Blackhole P150A + 26-core EPYC 7542 DDR4 AVX2
# Live E8-RANS4 output-head overlay: zero-scratch gfx906 Wave64 8,192 B LDS rANS64 + E8 GEMV.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"

export HIP_VISIBLE_DEVICES=1,2,3,0,4
export DSV41_ROOT="$W11"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export GPU_MAX_HW_QUEUES=8

PERM_ARGS=()
if [[ -f "$W11/router_perm.safetensors" ]]; then
  PERM_ARGS=(--router-perm "$W11/router_perm.safetensors")
fi

E8R4_OVERLAY="${DSV41_E8_RANS4_OVERLAY:-$W11/stage_g1_dsv41_e8_rans4_overlay.safetensors}"
if [[ ! -f "$E8R4_OVERLAY" ]]; then
  echo "[START-G1-FE] ERROR: missing E8-RANS4 overlay: $E8R4_OVERLAY" >&2
  exit 1
fi

exec taskset -c 3-24,26-31,35-56,58-63 "$W11/bin/dsv41_fe" \
  --host 127.0.0.1 \
  --port 8042 \
  --model-dir "$W11" \
  --experts-hlut4-dir "$W11/experts_hlut4" \
  --p150-shm /dsv41_p150_ipc \
  --model-id DeepSeek-V4.1-Flash-1214-RAREBAL-E8-RANS4 \
  --e8-rans4-overlay "$E8R4_OVERLAY" \
  --max-kv 1048576 \
  --prefill-chunk 2048 \
  --ced-prefill-mode compact140 \
  --draft-cold-coalesce-thresh 0.030 \
  --nvme-kv-cache-dir /bulk/dsv41-1214-hlut4/kv_cache \
  --nvme-kv-cache-gb 4 \
  --tp3-experts 105 \
  --dev3-experts 21 \
  --dev4-experts 10 \
  --p150-experts 130 \
  --ddr4-experts 118 \
  --ddr4-threads 26 \
  "${PERM_ARGS[@]}" \
  "$@"
