#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Wave 11 Stage E 3x Blackhole P150A (1x3 FABRIC_1D_RING TP3, 130/L WHT128-HLUT4, HiFi2+FP32acc, SwiGLU10) Worker Launcher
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
  echo "[START-P150-W11] ERROR: /dev/tenstorrent still held by PIDs: $OPEN_TT" >&2
  exit 1
fi

PERM_ARGS=()
if [[ -f "$W11/router_perm.safetensors" ]]; then
  PERM_ARGS=(--router-perm "$W11/router_perm.safetensors")
fi

# Isolate p150_dsv41_worker + all tt-metal FastDispatch/UMD threads strictly onto zero-contention
# physical cores {0, 1, 2, 25} and their SMT siblings {32, 33, 34, 57} (0% physical OR SMT-sibling
# overlap with DDR4 AVX2 {3..23, 27..31} [SMT {35..55, 59..63}], dev3 {24/56}, or dev4 {26/58}).
exec taskset -c 0-2,25,32-34,57 "$W11/bin/p150_dsv41_worker" \
  --experts-dir "$W11/experts_hlut4" \
  --kernels-dir "$W11/p150/kernels" \
  --shm /dsv41_p150_ipc \
  --hot-shards 12 \
  --p150-x16-relay \
  --fabric-ring \
  "${PERM_ARGS[@]}" \
  "$@"
