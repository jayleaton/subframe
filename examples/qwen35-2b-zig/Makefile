ZIG ?= zig
BACKEND ?= cpu
OPTIMIZE ?= ReleaseFast

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
else
LIB_EXT := so
endif

TARGET := libqwen35_2b_zig.$(LIB_EXT)
ZIG_OUT_LIB := zig-out/lib/$(TARGET)

ifneq ($(BACKEND),cpu)
$(error Unsupported BACKEND=$(BACKEND). qwen35-2b-zig currently supports BACKEND=cpu)
endif

.PHONY: all test check-abi clean

all: $(TARGET)

$(TARGET): build.zig $(wildcard src/*.zig) ../../include/subframe_core.h
	$(ZIG) build -Doptimize=$(OPTIMIZE)
	cp $(ZIG_OUT_LIB) $(TARGET)

test:
	$(ZIG) build test

check-abi: $(TARGET)
	subframe check-abi --manifest subframe.toml --core $(TARGET)

clean:
	rm -rf zig-out .zig-cache libqwen35_2b_zig.so libqwen35_2b_zig.dylib
