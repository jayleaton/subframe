CC ?= cc
NVCC ?= nvcc
BACKEND ?= cpu
CUDA_ARCH ?= native
CUDA_PATH ?= /usr/local/cuda

CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fPIC
INCLUDES := -I../../include -I../../primitives/common -I../../primitives/cuda -Isrc

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
else
LIB_EXT := so
SHARED_FLAGS := -shared
endif

TARGET := libqwen35b_cuda.$(LIB_EXT)

COMMON_C_SRCS := \
	src/qwen35b_core.c \
	src/qwen35b_config.c \
	src/qwen35b_safetensors.c \
	../../primitives/cuda/sf_cuda_loader.c

COMMON_OBJS := \
	build/qwen35b_core.o \
	build/qwen35b_config.o \
	build/qwen35b_safetensors.o \
	build/sf_cuda_loader.o

ifeq ($(BACKEND),cuda)
BACKEND_DEFS := -DQWEN35B_BACKEND_CUDA=1
BACKEND_OBJ := build/qwen35b_cuda.o
NVCC_FLAGS := -std=c++17 -O3 -arch=$(CUDA_ARCH) --compiler-options "-fPIC -Wall -Wextra -Werror" $(INCLUDES) $(BACKEND_DEFS)
LDFLAGS := -L$(CUDA_PATH)/lib64 -lcudart -lcublas -lstdc++ -ldl -lm -lpthread
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DQWEN35B_BACKEND_CPU=1
BACKEND_OBJ := build/qwen35b_cpu_smoke.o
LDFLAGS := -ldl -lm
else
$(error Unsupported BACKEND=$(BACKEND). Use BACKEND=cpu or BACKEND=cuda)
endif

.PHONY: all clean check-abi test

all: $(TARGET)

build:
	@mkdir -p build

build/qwen35b_core.o: src/qwen35b_core.c src/qwen35b_types.h src/qwen35b_safetensors.h ../../include/subframe_core.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/qwen35b_config.o: src/qwen35b_config.c src/qwen35b_types.h src/qwen35b_safetensors.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/qwen35b_safetensors.o: src/qwen35b_safetensors.c src/qwen35b_types.h src/qwen35b_safetensors.h ../../primitives/common/sf_mmap_weights.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/sf_cuda_loader.o: ../../primitives/cuda/sf_cuda_loader.c ../../primitives/cuda/sf_cuda_loader.h ../../primitives/cuda/sf_cuda_caps.h | build
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

build/qwen35b_cpu_smoke.o: src/qwen35b_cpu_smoke.c src/qwen35b_types.h ../../primitives/common/sf_arena.h ../../primitives/cuda/sf_cuda_graph_cache.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/qwen35b_cuda.o: src/qwen35b_cuda.cu src/qwen35b_types.h src/qwen35b_safetensors.h src/qwen35b_cuda_state.cuh src/qwen35b_cuda_forward.cuh src/qwen35b_kernels_math.cuh src/qwen35b_kernels_attn.cuh src/qwen35b_kernels_moe.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(TARGET): $(COMMON_OBJS) $(BACKEND_OBJ)
	$(CC) $(SHARED_FLAGS) -o $@ $(COMMON_OBJS) $(BACKEND_OBJ) $(LDFLAGS)

check-abi: $(TARGET)
	subframe check-abi --manifest subframe.toml --core $(TARGET)

build/test_loader_and_smoke: tests/test_loader_and_smoke.c $(COMMON_OBJS) build/qwen35b_cpu_smoke.o
	$(CC) $(CFLAGS) -DQWEN35B_BACKEND_CPU=1 $(INCLUDES) -o $@ $< $(COMMON_OBJS) build/qwen35b_cpu_smoke.o -ldl -lm

test: build/test_loader_and_smoke
	./build/test_loader_and_smoke

clean:
	rm -rf build libqwen35b_cuda.so libqwen35b_cuda.dylib
