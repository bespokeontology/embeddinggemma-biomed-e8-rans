#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
# Pure C++20 TT-Metalium Build Script for 3x Tenstorrent Blackhole P150A (1x3 FABRIC_1D_RING TP3, 100% WHT128-HLUT4)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
if [[ -f "$ROOT/.local_env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.local_env"
fi

TT_TOOL="${TT_TOOLCHAIN_ROOT:-./toolchains}"
TT_METAL_RT="$TT_TOOL/ttnn-0.80.0rc6"
TT_METAL_SRC="${TT_METAL_SRC:-./third_party/tt-metal}"
TT_DEPS="${TT_DEPS:-./third_party/deps}"
LLVM_BIN="$TT_TOOL/llvm-20/bin"
LLVM_LIB="$TT_TOOL/llvm-20/lib"
LLVM_DEPS_LIB="$TT_TOOL/llvm-deps/usr/lib/x86_64-linux-gnu"
HWLOC_LIB="${HWLOC_LIB:-/usr/lib/x86_64-linux-gnu}"

export LD_LIBRARY_PATH="$LLVM_LIB:$LLVM_DEPS_LIB:$TT_METAL_RT/build/lib:$TT_TOOL/ttnn.libs:$HWLOC_LIB:${LD_LIBRARY_PATH:-}"
mkdir -p "$ROOT/bin" "$ROOT/build/p150"

CXXFLAGS=(
  -std=c++20 -O3 -Wall -Wextra -Werror -Wno-unused-parameter
  -ffile-prefix-map="$ROOT=." -fmacro-prefix-map="$ROOT=."
  -ffile-prefix-map="$TT_METAL_SRC=tt-metal" -fmacro-prefix-map="$TT_METAL_SRC=tt-metal"
  -ffile-prefix-map="$TT_DEPS=deps" -fmacro-prefix-map="$TT_DEPS=deps"
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11
  -isystem /usr/include/c++/11 -isystem /usr/include/x86_64-linux-gnu/c++/11
  -mavx2 -mf16c -mfma -fopenmp=libgomp -fPIE -DNTEST -DFMT_HEADER_ONLY -DSPDLOG_FMT_EXTERNAL
  -I"$ROOT/src" -I"$ROOT/p150"
  -isystem "$TT_METAL_SRC"
  -isystem "$TT_METAL_SRC/ttnn/api"
  -isystem "$TT_METAL_SRC/ttnn/cpp"
  -isystem "$TT_METAL_SRC/tt_metal/api"
  -isystem "$TT_METAL_SRC/tt_metal"
  -isystem "$TT_METAL_SRC/tt_metal/hostdevcommon/api"
  -isystem "$TT_METAL_SRC/tt_stl"
  -isystem "$TT_METAL_SRC/tt_metal/third_party/umd/device/api"
  -isystem "$TT_METAL_SRC/tt_metal/third_party/tracy/public"
  -isystem "$TT_DEPS/fmt-11.1.4/include"
  -isystem "$TT_DEPS/reflect-1.2.6"
  -isystem "$TT_DEPS/enchantum-8ca5b0eb7e7ebe0252e5bc6915083f1dd1b8294e/enchantum/include"
  -isystem "$TT_DEPS/json-3.11.3/include"
  -isystem "$TT_DEPS/tt-logger-1.1.8/include"
  -isystem "$TT_DEPS/spdlog-1.15.2/include"
)

LDFLAGS=(
  --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11
  -L"$TT_METAL_RT/build/lib"
  -L"$TT_TOOL/ttnn.libs"
  -L"$HWLOC_LIB"
  -l:_ttnncpp.so -ltt_metal -ltt_stl -l:libhwloc.so.15 -fopenmp=libgomp -pthread -lrt
  -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1
)

echo "[P150-DSV41-BUILD] Compiling p150_dsv41_worker with clang++-20 + TT-Metalium (1x3 FABRIC_1D_RING TP3 WHT128-HLUT4 + SwiGLU10)..."
"$LLVM_BIN/clang++" "${CXXFLAGS[@]}" -c "$HERE/p150_dsv41_engine.cpp" -o "$ROOT/build/p150/p150_dsv41_engine.o"
"$LLVM_BIN/clang++" "${CXXFLAGS[@]}" -c "$HERE/p150_dsv41_worker.cpp" -o "$ROOT/build/p150/p150_dsv41_worker.o"
"$LLVM_BIN/clang++" "$ROOT/build/p150/p150_dsv41_engine.o" "$ROOT/build/p150/p150_dsv41_worker.o" \
  -o "$ROOT/bin/p150_dsv41_worker.new" "${LDFLAGS[@]}"
mv -f "$ROOT/bin/p150_dsv41_worker.new" "$ROOT/bin/p150_dsv41_worker"
echo "[P150-DSV41-BUILD] Built $ROOT/bin/p150_dsv41_worker OK"
