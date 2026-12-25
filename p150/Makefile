# SPDX-License-Identifier: Apache-2.0
# Pure C++20 TT-Metal Makefile for 3x Tenstorrent Blackhole P150A Worker (1x3 FABRIC_1D TP3, 100% WHT128-HLUT4)
HERE          := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
ROOT          := $(abspath $(HERE)/..)
OUT           ?= $(ROOT)/bin
OBJ           ?= $(ROOT)/build/p150
TT_METAL_HOME ?= /opt/tt-metal
CXX           ?= clang++

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Wno-unused-parameter -mavx2 -mf16c -mfma -fPIE -DNTEST -DFMT_HEADER_ONLY -DSPDLOG_FMT_EXTERNAL
CXXFLAGS += -ffile-prefix-map=$(ROOT)=. -fmacro-prefix-map=$(ROOT)=.
CXXFLAGS += -isystem $(TT_METAL_HOME)/include -isystem $(TT_METAL_HOME)/include/ttnn -I$(ROOT)/src

ifdef TT_EXTRA_CXXFLAGS
CXXFLAGS += $(TT_EXTRA_CXXFLAGS)
endif

LDFLAGS := -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
LDLIBS  := -L$(TT_METAL_HOME)/lib -Wl,-rpath,$(TT_METAL_HOME)/lib
LDLIBS  += -Wl,--no-undefined -l:_ttnncpp.so -ltt_metal -ltt_stl -pthread -lrt

ifdef TT_EXTRA_LDLIBS
LDLIBS += $(TT_EXTRA_LDLIBS)
endif

all: $(OUT)/p150_dsv41_worker

$(OBJ) $(OUT):
	mkdir -p $@

$(OBJ)/p150_dsv41_engine.o: $(HERE)/p150_dsv41_engine.cpp $(HERE)/p150_dsv41_engine.hpp $(HERE)/dsv41_p150_l1.hpp $(HERE)/dsv41_p150_shm.hpp $(ROOT)/src/dsv41_hlut4_pack.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ)/p150_dsv41_worker.o: $(HERE)/p150_dsv41_worker.cpp $(HERE)/p150_dsv41_engine.hpp $(HERE)/dsv41_p150_l1.hpp $(HERE)/dsv41_p150_shm.hpp | $(OBJ)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT)/p150_dsv41_worker: $(OBJ)/p150_dsv41_engine.o $(OBJ)/p150_dsv41_worker.o | $(OUT)
	$(CXX) $(LDFLAGS) -o $@.new $^ $(LDLIBS) && mv -f $@.new $@

clean:
	rm -rf $(OBJ) $(OUT)/p150_dsv41_worker

.PHONY: all clean
