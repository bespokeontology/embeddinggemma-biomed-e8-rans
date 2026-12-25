#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 11 DeepSeek-V4.1-Flash-1214 100% WHT128-HLUT4 Frontend Server Launcher (:8042)
# 5x MI50 (HIP_VISIBLE_DEVICES=1,2,3,0,4) + 3x Blackhole P150A + 26-core EPYC 7542 DDR4 AVX2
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

exec taskset -c 3-24,26-31,35-56,58-63 "$W11/bin/dsv41_fe" \
  --host 127.0.0.1 \
  --port 8042 \
  --model-dir "$W11" \
  --experts-hlut4-dir "$W11/experts_hlut4" \
  --p150-shm /dsv41_p150_ipc \
  --model-id DeepSeek-V4.1-Flash-1214-WHT128-HLUT4 \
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
