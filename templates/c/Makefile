CC ?= cc
NVCC ?= nvcc
SUBFRAME ?= subframe
BACKEND ?= {{BACKEND}}
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -Wpadded -fPIC
INCLUDES := -Iinclude

ifeq ($(BACKEND),cuda)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_CUDA=1
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_CPU=1
else
$(error Unsupported BACKEND=$(BACKEND) for C template. Use BACKEND=cpu or BACKEND=cuda)
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
LDLIBS ?=
else
LIB_EXT := so
SHARED_FLAGS := -shared
LDLIBS ?= -lm
endif

TARGET := lib{{LIB_NAME}}.$(LIB_EXT)

.PHONY: all clean check-abi

all: $(TARGET)

$(TARGET): src/core.c include/subframe_core.h
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.c $(LDLIBS)

check-abi: $(TARGET)
	$(SUBFRAME) check-abi --manifest subframe.toml

clean:
	rm -f lib{{LIB_NAME}}.so lib{{LIB_NAME}}.dylib
