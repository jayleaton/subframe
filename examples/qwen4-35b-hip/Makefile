CC ?= cc
HIPCC ?= hipcc
BACKEND ?= cpu
HIP_ARCH ?= gfx1201

CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fPIC
INCLUDES := -I../../include -I../../primitives/common -I../../primitives/hip -Isrc

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
else
LIB_EXT := so
SHARED_FLAGS := -shared
endif

TARGET := libqwen4_35b_hip.$(LIB_EXT)

COMMON_OBJS := \
	build/q4_core.o \
	build/q4_config.o \
	build/q4_safetensors.o \
	build/q4_ple_io.o

ifeq ($(BACKEND),hip)
BACKEND_DEFS := -DQ4_BACKEND_HIP=1
BACKEND_OBJ := build/q4_hip_backend.o build/q4_w10_hc.o build/q4_w10_hc_f16.o build/q4_w10_moe.o build/q4_w10_w4a8.o build/q4_w10_ptw1.o build/q4_w10_head2b.o build/q4_w10_qsa.o build/q4_w10_dense.o build/q4_w10_gdn_wy.o
HIPFLAGS := -std=c++17 -O3 --offload-arch=$(HIP_ARCH) -fPIC -Wall -Wextra $(INCLUDES) -Isrc/w10 $(BACKEND_DEFS)
LDFLAGS := -lamdhip64 -lstdc++ -ldl -lm -lpthread
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DQ4_BACKEND_CPU=1
BACKEND_OBJ := build/q4_cpu_smoke.o
LDFLAGS := -ldl -lm -lpthread
else
$(error Unsupported BACKEND=$(BACKEND). Use BACKEND=cpu or BACKEND=hip)
endif

.PHONY: all clean check-abi test

all: $(TARGET)

build:
	@mkdir -p build

build/q4_core.o: src/q4_core.c src/q4_types.h src/q4_safetensors.h ../../include/subframe_core.h ../../primitives/common/sf_comm_topo.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_config.o: src/q4_config.c src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_safetensors.o: src/q4_safetensors.c src/q4_safetensors.h src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_ple_io.o: src/q4_ple_io.c src/q4_safetensors.h src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_cpu_smoke.o: src/q4_cpu_smoke.c src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

HIP_HDRS := $(wildcard src/*.h src/*.hpp src/w10/*.hpp src/w10/exl3/*.hpp src/w10/flashnext/*.hpp src/w10/recurrence/*.hpp)

build/q4_hip_backend.o: src/q4_hip_backend.hip $(HIP_HDRS) | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_w10_%.o: src/w10/q4_w10_%.hip $(HIP_HDRS) | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

$(TARGET): $(COMMON_OBJS) $(BACKEND_OBJ)
ifeq ($(BACKEND),hip)
	$(HIPCC) $(SHARED_FLAGS) -o $@ $(COMMON_OBJS) $(BACKEND_OBJ) $(LDFLAGS)
else
	$(CC) $(SHARED_FLAGS) -o $@ $(COMMON_OBJS) $(BACKEND_OBJ) $(LDFLAGS)
endif

check-abi: $(TARGET)
	subframe check-abi --manifest subframe.toml --core $(TARGET)

build/test_core_smoke: tests/test_core_smoke.c $(COMMON_OBJS) build/q4_cpu_smoke.o
	$(CC) $(CFLAGS) -DQ4_BACKEND_CPU=1 $(INCLUDES) -o $@ $< $(COMMON_OBJS) build/q4_cpu_smoke.o -ldl -lm -lpthread

test: build/test_core_smoke
	./build/test_core_smoke

clean:
	rm -rf build libqwen4_35b_hip.so libqwen4_35b_hip.dylib
