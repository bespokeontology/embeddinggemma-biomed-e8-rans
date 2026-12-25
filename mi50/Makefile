# SPDX-License-Identifier: Apache-2.0
# Pure-C++17 / HIP (gfx906) Makefile for DeepSeek-V4.1-Flash-1214 Wave 11 (100% WHT128-HLUT4):
#   5x AMD Instinct MI50 (128 GiB HBM2) + 3x Blackhole P150A (96 GiB GDDR6) + 26-core AVX2 DDR4
HERE        := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT        := $(abspath $(HERE)/..)
ROCM_PATH   ?= /opt/rocm
HIPCC       ?= $(ROCM_PATH)/bin/hipcc
GCC_DIR     ?= /usr/lib/gcc/x86_64-linux-gnu/11
CXX         ?= g++

BUILD_DIR   ?= $(ROOT)/build/mi50
BIN_DIR     ?= $(ROOT)/bin

PREFIX_MAP  := -ffile-prefix-map=$(ROOT)=. -fmacro-prefix-map=$(ROOT)=.
CXXFLAGS    := -O3 -std=c++17 -march=znver2 -mavx2 -mfma -mf16c -fopenmp -pthread -fPIE \
               $(PREFIX_MAP) -Wall -Wextra -Werror -Wno-unused-parameter \
               -D__HIP_PLATFORM_AMD__ -I$(ROCM_PATH)/include -I$(HERE) -I$(ROOT)/src -I$(ROOT)/p150
HIPFLAGS    := --gcc-install-dir=$(GCC_DIR) -O3 -std=c++17 --offload-arch=gfx906 -fno-gpu-rdc -fPIE \
               $(PREFIX_MAP) -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument
LDFLAGS     := -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -Wl,--build-id=sha1 \
               -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lamdhip64 -lrocblas -lpcre2-8 -licuuc -licui18n -fopenmp -pthread -lrt -ldl

LIB_OBJS := \
	$(BUILD_DIR)/dsv41_tokenizer_dsml.o \
	$(BUILD_DIR)/dsv41_engram_cpu.o \
	$(BUILD_DIR)/dsv41_ddr4_avx2.o \
	$(BUILD_DIR)/dsv41_mi50_kernels.o \
	$(BUILD_DIR)/dsv41_hlut4_kernels.o \
	$(BUILD_DIR)/dsv41_e8_rans4_kernels.o \
	$(BUILD_DIR)/dsv41_e8_rans4_moe_kernels.o \
	$(BUILD_DIR)/dsv41_wave9_3_prefill_kernels.o \
	$(BUILD_DIR)/dsv41_vit.o \
	$(BUILD_DIR)/dsv41_runtime.o

OBJS := $(LIB_OBJS) $(BUILD_DIR)/dsv41_fe.o

all: $(BIN_DIR)/dsv41_fe $(BIN_DIR)/verify_wave11_1m_e2e

$(BUILD_DIR) $(BIN_DIR):
	mkdir -p $@

$(BUILD_DIR)/dsv41_tokenizer_dsml.o: $(HERE)/dsv41_tokenizer_dsml.cpp $(HERE)/dsv41_tokenizer_dsml.hpp $(HERE)/dsv41_vit.hpp $(HERE)/dsv41_json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dsv41_engram_cpu.o: $(HERE)/dsv41_engram_cpu.cpp $(HERE)/dsv41_engram_cpu.hpp $(ROOT)/src/safetensors_mmap.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dsv41_ddr4_avx2.o: $(HERE)/dsv41_ddr4_avx2.cpp $(HERE)/dsv41_ddr4_avx2.hpp $(ROOT)/src/dsv41_hlut4_pack.hpp $(ROOT)/src/safetensors_mmap.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dsv41_mi50_kernels.o: $(HERE)/dsv41_mi50_kernels.hip $(HERE)/dsv41_mi50_kernels.hpp $(ROOT)/src/dsv41_hlut4_pack.hpp | $(BUILD_DIR)
	$(HIPCC) $(HIPFLAGS) -I$(ROOT)/src -c $< -o $@

$(BUILD_DIR)/dsv41_hlut4_kernels.o: $(HERE)/dsv41_hlut4_kernels.hip $(HERE)/dsv41_hlut4_kernels.hpp $(ROOT)/src/dsv41_hlut4_pack.hpp $(HERE)/dsv41_mi50_kernels.hpp | $(BUILD_DIR)
	$(HIPCC) $(HIPFLAGS) -I$(ROOT)/src -c $< -o $@

$(BUILD_DIR)/dsv41_e8_rans4_kernels.o: $(HERE)/dsv41_e8_rans4_kernels.hip $(HERE)/dsv41_e8_rans4_kernels.hpp $(ROOT)/src/safetensors_mmap.hpp | $(BUILD_DIR)
	$(HIPCC) $(HIPFLAGS) -I$(ROOT)/src -c $< -o $@

$(BUILD_DIR)/dsv41_e8_rans4_moe_kernels.o: $(HERE)/dsv41_e8_rans4_moe_kernels.hip $(HERE)/dsv41_e8_rans4_moe_kernels.hpp $(HERE)/dsv41_mi50_kernels.hpp $(ROOT)/src/safetensors_mmap.hpp | $(BUILD_DIR)
	$(HIPCC) $(HIPFLAGS) -I$(ROOT)/src -c $< -o $@

$(BUILD_DIR)/dsv41_wave9_3_prefill_kernels.o: $(HERE)/dsv41_wave9_3_prefill_kernels.hip $(HERE)/dsv41_wave9_3_prefill_kernels.hpp $(HERE)/dsv41_mi50_kernels.hpp | $(BUILD_DIR)
	$(HIPCC) $(HIPFLAGS) -I$(ROOT)/src -c $< -o $@

$(BUILD_DIR)/dsv41_vit.o: $(HERE)/dsv41_vit.cpp $(HERE)/dsv41_vit.hpp $(HERE)/dsv41_mi50_kernels.hpp $(ROOT)/src/safetensors_mmap.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dsv41_runtime.o: $(HERE)/dsv41_runtime.cpp $(HERE)/dsv41_runtime.hpp $(ROOT)/src/dsv41_router_perm.hpp $(HERE)/dsv41_draft_coalesce.hpp $(HERE)/dsv41_vit.hpp $(HERE)/dsv41_nvme_kv_cache.hpp $(HERE)/dsv41_kolmogorov_tree_verifier.hpp $(HERE)/dsv41_lz_lookahead.hpp $(HERE)/dsv41_tree_spec.hpp $(HERE)/dsv41_think_loop_guard.hpp $(ROOT)/src/dsv41_rarebal.hpp $(HERE)/dsv41_mi50_kernels.hpp $(HERE)/dsv41_hlut4_kernels.hpp $(HERE)/dsv41_e8_rans4_kernels.hpp $(HERE)/dsv41_e8_rans4_moe_kernels.hpp $(HERE)/dsv41_hlut4_offload_ipc.hpp $(HERE)/dsv41_ddr4_avx2.hpp $(HERE)/dsv41_wave9_3_prefill_kernels.hpp $(HERE)/dsv41_wave9_3_rocblas.hpp $(ROOT)/src/dsv41_hlut4_pack.hpp $(ROOT)/src/dsv41_e8_rans4_file.hpp $(HERE)/dsv41_engram_cpu.hpp $(HERE)/dsv41_tokenizer_dsml.hpp $(ROOT)/p150/dsv41_p150_shm.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/dsv41_fe.o: $(HERE)/dsv41_fe.cpp $(ROOT)/src/dsv41_kd_canonical_ingest.hpp $(ROOT)/src/dsv41_kd_canonical_file_ingest.hpp $(HERE)/dsv41_anthropic_messages.hpp $(HERE)/dsv41_runtime.hpp $(HERE)/dsv41_e8_rans4_kernels.hpp $(HERE)/dsv41_vit.hpp $(HERE)/dsv41_think_loop_guard.hpp $(HERE)/dsv41_live_progress.hpp $(HERE)/dsv41_tokenizer_dsml.hpp $(HERE)/dsv41_json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/dsv41_fe: $(OBJS) | $(BIN_DIR)
	$(HIPCC) --gcc-install-dir=$(GCC_DIR) -O3 -std=c++17 --offload-arch=gfx906 $(OBJS) $(LDFLAGS) -o $@.new && mv -f $@.new $@

$(BUILD_DIR)/verify_wave11_1m_e2e.o: $(ROOT)/tools/verify_wave11_1m_e2e.cpp $(HERE)/dsv41_runtime.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR)/verify_wave11_1m_e2e: $(LIB_OBJS) $(BUILD_DIR)/verify_wave11_1m_e2e.o | $(BIN_DIR)
	$(HIPCC) --gcc-install-dir=$(GCC_DIR) -O3 -std=c++17 --offload-arch=gfx906 $(LIB_OBJS) $(BUILD_DIR)/verify_wave11_1m_e2e.o $(LDFLAGS) -o $@.new && mv -f $@.new $@

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)/dsv41_fe

.PHONY: all clean
