ZIG ?= zig
BACKEND ?= cpu
SM ?= 121
NVCC ?= nvcc
OPTIMIZE ?= ReleaseFast

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
else
LIB_EXT := so
endif

TARGET := libmuse_glimmer_30b_cuda.$(LIB_EXT)
ZIG_OUT_LIB := zig-out/lib/$(TARGET)

ifneq ($(filter $(BACKEND),cpu cuda),$(BACKEND))
$(error Unsupported BACKEND=$(BACKEND). Supported backends: cpu, cuda)
endif

.PHONY: all test check-abi clean

all: $(TARGET)

$(TARGET): build.zig $(wildcard src/*.zig src/*/*.zig kernels/cuda/*.cu kernels/cuda/*.cuh)
	$(ZIG) build -Dbackend=$(BACKEND) -Dsm=$(SM) -Dnvcc=$(NVCC) -Doptimize=$(OPTIMIZE)
	cp $(ZIG_OUT_LIB) $(TARGET)

test:
	$(ZIG) build test -Dbackend=$(BACKEND)

check-abi: $(TARGET)
	subframe check-abi --manifest subframe.toml --core $(TARGET)

clean:
	rm -rf zig-out .zig-cache libmuse_glimmer_30b_cuda.so libmuse_glimmer_30b_cuda.dylib
