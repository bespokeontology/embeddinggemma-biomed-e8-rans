#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 13 Stage I 3x Blackhole P150A (1x3 FABRIC_1D_RING TP3, 360-core ETH dispatch, 100/L Native 4-Bit E8-Int4+Rank24, 10 hot L1 shards, hlut4=0, wht128=0) Worker Launcher
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W11="$(cd "$HERE/.." && pwd)"

if [[ -f "$W11/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$W11/.local_env"
fi

TT_TOOL="${TT_TOOLCHAIN_ROOT:-/opt/tenstorrent/toolchains}"
TT_METAL_RT="${TT_METAL_RUNTIME_ROOT:-$TT_TOOL/ttnn-0.80.0rc6}"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"
E8_DIR="${DSV41_EXPERTS_E8_RANS4_DIR:-${HOME}/dsv41-1214-e8-rans4/layers}"

export DSV41_ROOT="$W11"
export LD_LIBRARY_PATH="$TT_TOOL/llvm-20/lib:$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu:$TT_METAL_RT/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
export TT_METAL_RUNTIME_ROOT="$TT_METAL_RT"
export TT_METAL_HOME="${TT_METAL_SRC:-/opt/tenstorrent/tt-metal}"
export TT_MESH_GRAPH_DESC_PATH="$W11/config/p150_x3_mesh_graph_descriptor.textproto"
export OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=0
export DSV41_P150_X_BCAST="${DSV41_P150_X_BCAST:-1}"

# Verify zero open FDs on /dev/tenstorrent/{0,1,2} before launch (NEVER tt-smi -r!)
OPEN_TT="$(fuser /dev/tenstorrent/0 /dev/tenstorrent/1 /dev/tenstorrent/2 2>/dev/null || true)"
if [[ -n "$OPEN_TT" ]]; then
  echo "[START-P150-H2] ERROR: /dev/tenstorrent still held by PIDs: $OPEN_TT" >&2
  exit 1
fi

PERM_ARGS=()
if [[ -f "$W11/router_perm.safetensors" ]]; then
  PERM_ARGS=(--router-perm "$W11/router_perm.safetensors")
fi

exec taskset -c 0-2,25 "$W11/bin/p150_dsv41_worker" \
  --experts-e8-rans4-dir "$E8_DIR" \
  --kernels-dir "$W11/p150/kernels" \
  --shm /dsv41_p150_ipc \
  --p150-expert-base 129 \
  --p150-experts 100 \
  --hot-shards 11 \
  --p150-x16-relay \
  --fabric-ring \
  "${PERM_ARGS[@]}" \
  "$@"
