CXX ?= c++
BACKEND ?= {{BACKEND}}
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -Wpedantic -Wpadded -fPIC
INCLUDES := -Iinclude

ifeq ($(BACKEND),cuda)
BACKEND_DEFS := -DLMF_TEMPLATE_BACKEND_CUDA=1
else ifeq ($(BACKEND),hip)
BACKEND_DEFS := -DLMF_TEMPLATE_BACKEND_HIP=1
else ifeq ($(BACKEND),metal)
BACKEND_DEFS := -DLMF_TEMPLATE_BACKEND_METAL=1
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DLMF_TEMPLATE_BACKEND_CPU=1
else
$(error Unsupported BACKEND=$(BACKEND) for C++ template. Use cpu, cuda, hip, or metal)
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
else
LIB_EXT := so
SHARED_FLAGS := -shared
endif

TARGET := lib{{LIB_NAME}}.$(LIB_EXT)

.PHONY: all clean check-abi

all: $(TARGET)

$(TARGET): src/core.cpp include/lmframe_core.h
	$(CXX) $(CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp

check-abi: $(TARGET)
	lmf check-abi --manifest lmframe.toml

clean:
	rm -f lib{{LIB_NAME}}.so lib{{LIB_NAME}}.dylib
