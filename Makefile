# glimmer_fast — Muse-Glimmer-1.5-30B dense IQ engine for RTX 4090 (sm_89)
#
# Targets:
#   make sm89    build the sm_89 CUDA binary (glimmer_fast_iq) with -Xptxas=-v
#   make spills  build and fail if ptxas reports ANY spill stores/loads
#   make test    host-only C++ unit tests (GGUF parser, RoPE, SAM, schedule)
#   make bench   delegate to tools/run_4090.sh (requires 1x RTX 4090 host)
#   make clean

NVCC       ?= nvcc
CXX        ?= c++
PYTHON     ?= python3

BIN        := glimmer_fast_iq
BUILD_DIR  := build
PTXAS_LOG  := $(BUILD_DIR)/ptxas.log

# sm_89 (Ada / RTX 4090) only for Phase 1. --use_fast_math is safe: all
# tolerance-sensitive paths (RMSNorm, RoPE sin/cos) use explicit FP32/FP64.
NVCC_FLAGS ?= -O3 -std=c++17 --use_fast_math -arch=sm_89 \
              -Xcompiler -O3 -Xcompiler -Wall -Xcompiler -Wno-unused-function \
              -lineinfo
NVCC_PTXAS  ?= -Xptxas=-v
LIBS        ?= -lcublas

HOST_CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -I csrc
HOST_TEST     := $(BUILD_DIR)/test_glimmer_host

.PHONY: all sm89 spills test bench clean help

all: sm89

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

sm89: csrc/engine_glimmer.cu csrc/*.cuh csrc/*.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $(NVCC_PTXAS) csrc/engine_glimmer.cu $(LIBS) -o $(BIN) 2> $(PTXAS_LOG).tmp
	@cat $(PTXAS_LOG).tmp
	@mv $(PTXAS_LOG).tmp $(PTXAS_LOG)

# Strict 0-spill gate: parses ptxas -v output and exits nonzero on any spill.
spills: csrc/engine_glimmer.cu csrc/*.cuh csrc/*.hpp | $(BUILD_DIR)
	@$(NVCC) $(NVCC_FLAGS) $(NVCC_PTXAS) csrc/engine_glimmer.cu $(LIBS) -o $(BIN) 2> $(PTXAS_LOG); \
	rc=$$?; cat $(PTXAS_LOG); \
	if [ $$rc -ne 0 ]; then exit $$rc; fi; \
	$(PYTHON) scripts/check_spills.py $(PTXAS_LOG)

test: | $(BUILD_DIR)
	$(CXX) $(HOST_CXXFLAGS) tests/test_glimmer_host.cpp -o $(HOST_TEST)
	$(HOST_TEST)

bench:
	./tools/run_4090.sh

clean:
	rm -rf $(BUILD_DIR) $(BIN)

help:
	@sed -n '1,12p' Makefile
