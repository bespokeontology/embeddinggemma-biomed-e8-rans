# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 bespoke ontology (the kitchen)
# Wave 13 / Stage I-M5 (CA-21E): Track 3 NVIDIA CUDA 13.0 (SM90 / SM120 / SM121a)
# 2x Warp32 E8-RANS{4,3} + Engram-E8-HiFi8 + B=4..8 Box3D + .kvblk v3 KVBLKV03 KDL EST
# Zero Python files. Zero weight binaries. Engine target contract: 4,608 B SMEM, STACK:0 LOCAL:0.
#
# Host scope note: this verification host has no nvcc/cuobjdump. Targets `host`, `asan`, and
# `host-static-audit` perform pure-C++17 -O3 == ASan/UBSan host verification and honest
# structural static checks. Targets `cuda-sm90`, `cuda-sm120`, `cuda-sm121a`, and `audit-ptx`
# fail closed when nvcc is absent; PTX/SASS STACK:0 LOCAL:0 is deferred to a CUDA 13.0 host.

SHELL        := /usr/bin/env bash
CXX          ?= g++
NVCC         ?= $(shell command -v nvcc 2>/dev/null)
CUDA_ARCH    ?= sm_120
PREFIX_MAP   := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
HOST_FLAGS   := -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-parameter -pedantic $(PREFIX_MAP) -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Istage_h -Icuda -Icuda/include
ASAN_FLAGS   := -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -Wall -Wextra -Werror -Wno-unused-parameter -pedantic $(PREFIX_MAP) -fPIE -pie -Istage_h -Icuda -Icuda/include
NVCC_FLAGS   := -std=c++17 -O3 -lineinfo --ptxas-options=-v -Xcompiler "$(PREFIX_MAP) -fPIE -Wall -Wextra" -Istage_h -Icuda -Icuda/include
NVCC_ABSENT_MSG := [FAIL] nvcc not found on this host: CUDA 13.0 SM90/SM120/SM121a PTX/SASS audit is deferred to a CUDA 13.0 host; run 'make host-static-audit' for the honest pure-C++17 host scope

.PHONY: all host asan cuda cuda-sm90 cuda-sm120 cuda-sm121a audit-ptx host-static-audit clean

all: host

host:
	@mkdir -p bin
	$(CXX) $(HOST_FLAGS) cuda/stage_i_m5_cuda_warp32_host_verify.cpp -o bin/stage_i_m5_cuda_warp32_host_verify
	@(ulimit -s 8192; ./bin/stage_i_m5_cuda_warp32_host_verify > bin/o3_host_verify.stdout 2> bin/o3_host_verify.stderr)
	@if [ -s bin/o3_host_verify.stderr ]; then cat bin/o3_host_verify.stderr; echo "[FAIL] host harness stderr non-empty"; exit 1; fi
	@test -s bin/o3_host_verify.stdout || { echo "[FAIL] host harness stdout empty"; exit 1; }
	@cat bin/o3_host_verify.stdout
	$(CXX) -x c++ $(HOST_FLAGS) stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o bin/stage_h_cuda_warp32_e8_rans_moe
	@(ulimit -s 8192; ./bin/stage_h_cuda_warp32_e8_rans_moe)
	$(CXX) $(HOST_FLAGS) src/dsv41_cuda_fe.cpp -o bin/dsv41_cuda_fe
	@(ulimit -s 8192; ./bin/dsv41_cuda_fe --self-test --batch 8 --topology tp4 --target sm_121a)

asan:
	@mkdir -p bin
	$(CXX) $(ASAN_FLAGS) cuda/stage_i_m5_cuda_warp32_host_verify.cpp -o bin/stage_i_m5_cuda_warp32_host_verify_asan
	$(CXX) $(ASAN_FLAGS) src/dsv41_cuda_fe.cpp -o bin/dsv41_cuda_fe_asan
	@(ulimit -s 8192; ./bin/stage_i_m5_cuda_warp32_host_verify_asan > bin/asan_host_verify.stdout 2> bin/asan_host_verify.stderr)
	@if [ -s bin/asan_host_verify.stderr ]; then cat bin/asan_host_verify.stderr; echo "[FAIL] ASan/UBSan harness stderr non-empty"; exit 1; fi
	@test -s bin/asan_host_verify.stdout || { echo "[FAIL] ASan/UBSan harness stdout empty"; exit 1; }
	@(ulimit -s 8192; ./bin/dsv41_cuda_fe_asan --self-test --batch 8 --topology tp4 --target sm_121a > bin/asan_fe.stdout 2> bin/asan_fe.stderr)
	@if [ -s bin/asan_fe.stderr ]; then cat bin/asan_fe.stderr; echo "[FAIL] ASan/UBSan FE stderr non-empty"; exit 1; fi
	@test -s bin/asan_fe.stdout || { echo "[FAIL] ASan/UBSan FE stdout empty"; exit 1; }
	@if [ -f bin/o3_host_verify.stdout ]; then cmp -s bin/o3_host_verify.stdout bin/asan_host_verify.stdout || { echo "[FAIL] -O3 and ASan/UBSan host harness stdout differ"; exit 1; }; echo "[PASS] -O3 == ASan/UBSan host harness stdout byte-identical"; fi
	@echo "[PASS] ASan/UBSan: 0 stderr, host harness and CUDA front-end clean"

cuda:
	@test -n "$(NVCC)" || { echo "$(NVCC_ABSENT_MSG)"; exit 1; }
	@mkdir -p bin build
	$(NVCC) $(NVCC_FLAGS) -arch=$(CUDA_ARCH) -c stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o build/stage_h_$(CUDA_ARCH).o
	$(NVCC) $(NVCC_FLAGS) -x cu -arch=$(CUDA_ARCH) src/dsv41_cuda_fe.cpp -o bin/dsv41_cuda_fe_$(CUDA_ARCH)
	@(ulimit -s 8192; ./bin/dsv41_cuda_fe_$(CUDA_ARCH) --self-test --batch 8 --topology tp4 --target $(CUDA_ARCH))

cuda-sm90:
	@$(MAKE) CUDA_ARCH=sm_90 cuda

cuda-sm120:
	@$(MAKE) CUDA_ARCH=sm_120 cuda

cuda-sm121a:
	@$(MAKE) CUDA_ARCH=sm_121a cuda

audit-ptx:
	@py=$$(find . -type f -name '*.py' | wc -l | tr -d ' '); test "$$py" -eq 0 || { echo "[FAIL] audit-ptx: found $$py .py files"; exit 1; }
	@test -n "$(NVCC)" || { echo "$(NVCC_ABSENT_MSG)"; exit 1; }
	@mkdir -p build
	@for arch in sm_90 sm_120 sm_121a; do \
		echo "[audit-ptx] $$arch"; \
		$(NVCC) $(NVCC_FLAGS) -arch=$$arch -c stage_h/stage_h_cuda_warp32_e8_rans_moe.cu -o build/stage_h_$$arch.o 2> build/ptxas_$$arch.log || { cat build/ptxas_$$arch.log; exit 1; }; \
		cat build/ptxas_$$arch.log; \
		grep -q "0 bytes stack frame" build/ptxas_$$arch.log || { echo "[FAIL] audit-ptx $$arch: missing 0 bytes stack frame"; exit 1; }; \
		grep -q "0 bytes spill stores" build/ptxas_$$arch.log || { echo "[FAIL] audit-ptx $$arch: missing 0 bytes spill stores"; exit 1; }; \
		grep -q "0 bytes spill loads" build/ptxas_$$arch.log || { echo "[FAIL] audit-ptx $$arch: missing 0 bytes spill loads"; exit 1; }; \
	done
	@echo "[PASS] audit-ptx: 0 .py files; ptxas 0 bytes stack frame and 0 bytes spill across sm_90 sm_120 sm_121a"

host-static-audit:
	@mkdir -p bin
	@echo "[host-static-audit] pure-C++17 host scope only; nvcc/cuobjdump not required and not claimed"
	$(CXX) $(HOST_FLAGS) cuda/stage_i_m5_cuda_warp32_host_verify.cpp -o bin/stage_i_m5_cuda_warp32_host_verify
	@(ulimit -s 8192; ./bin/stage_i_m5_cuda_warp32_host_verify > bin/o3_host_verify.stdout 2> bin/o3_host_verify.stderr)
	@if [ -s bin/o3_host_verify.stderr ]; then cat bin/o3_host_verify.stderr; echo "[FAIL] host harness stderr non-empty"; exit 1; fi
	@cat bin/o3_host_verify.stdout
	$(CXX) $(HOST_FLAGS) src/dsv41_cuda_fe.cpp -o bin/dsv41_cuda_fe
	@(ulimit -s 8192; ./bin/dsv41_cuda_fe --self-test --batch 8 --topology tp4 --target sm_121a)
	@echo "[host-static-audit] structural token audit (source grep; not a PTX/SASS measurement):"
	@for tok in '__global__' '__shared__' '__syncthreads' 'atomicAdd' '4608' 'sm_90' 'sm_120' 'sm_121a'; do \
		n=$$(grep -R -F -- "$$tok" cuda stage_h src | wc -l | tr -d ' '); \
		echo "  token $$tok: $$n source hits"; \
		test "$$n" -gt 0 || { echo "[FAIL] missing structural token $$tok"; exit 1; }; \
	done
	@py=$$(find . -type f -name '*.py' | wc -l | tr -d ' '); test "$$py" -eq 0 || { echo "[FAIL] .py count=$$py"; exit 1; }
	@echo "[host-static-audit] PASS: 0 .py files; 4,608 B 2x Warp32 engine and CUDA 13.0 SM90/SM120/SM121a targets structurally present; no PTX/SASS STACK:0 LOCAL:0 claim made on this host"

clean:
	rm -rf bin build
