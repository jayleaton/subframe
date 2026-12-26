CXX ?= c++
NVCC ?= nvcc
HIPCC ?= hipcc
SUBFRAME ?= subframe
BACKEND ?= {{BACKEND}}
CUDA_ARCH ?= sm_89
HIP_ARCH ?= gfx1201
CUDA_REAL ?= 0
HIP_REAL ?= 0
METAL_REAL ?= 0

CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror -Wpedantic -Wpadded -fPIC
INCLUDES := -Iinclude
CUDA_SOURCES := $(wildcard src/*.cu)
HIP_SOURCES := $(wildcard src/*.hip)
METAL_SOURCES := $(wildcard src/*.mm)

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

ifeq ($(BACKEND),cuda)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_CUDA=1
else ifeq ($(BACKEND),hip)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_HIP=1
else ifeq ($(BACKEND),metal)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_METAL=1
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DSF_TEMPLATE_BACKEND_CPU=1
else
$(error Unsupported BACKEND=$(BACKEND) for C++ template. Use cpu, cuda, hip, or metal)
endif

.PHONY: all clean check-abi

all: $(TARGET)

# Real GPU build modes:
#   - CUDA:  set CUDA_REAL=1, add src/*.cu, or pass CXX=nvcc (wraps host flags in -Xcompiler)
#   - HIP:   set HIP_REAL=1 or add src/*.hip (invokes hipcc -x hip --offload-arch=$(HIP_ARCH))
#   - Metal: set METAL_REAL=1 or add src/*.mm (invokes -ObjC++ -fobjc-arc -framework Metal -framework Foundation)
# Default CPU-only starter build compiles src/core.cpp with $(CXX) so CI works without GPU SDKs.
ifeq ($(BACKEND),cuda)
ifneq ($(strip $(CUDA_SOURCES))$(filter 1,$(CUDA_REAL))$(findstring nvcc,$(CXX)),)
NVCC_FLAGS ?= -std=c++17 -O3 -arch=$(CUDA_ARCH) -Xcompiler "-fPIC -Wall -Wextra -Werror"
$(TARGET): src/core.cpp $(CUDA_SOURCES) include/subframe_core.h
	$(NVCC) $(NVCC_FLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(CUDA_SOURCES) $(LDLIBS)
else
$(TARGET): src/core.cpp include/subframe_core.h
	$(CXX) $(CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(LDLIBS)
endif
else ifeq ($(BACKEND),hip)
ifneq ($(strip $(HIP_SOURCES))$(filter 1,$(HIP_REAL))$(findstring hipcc,$(CXX)),)
HIP_FLAGS ?= -x hip -std=c++17 -O3 --offload-arch=$(HIP_ARCH) -Wall -Wextra -Werror -fPIC
$(TARGET): src/core.cpp $(HIP_SOURCES) include/subframe_core.h
	$(HIPCC) $(HIP_FLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(HIP_SOURCES) $(LDLIBS)
else
$(TARGET): src/core.cpp include/subframe_core.h
	$(CXX) $(CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(LDLIBS)
endif
else ifeq ($(BACKEND),metal)
ifneq ($(strip $(METAL_SOURCES))$(filter 1,$(METAL_REAL)),)
METAL_CXXFLAGS ?= -ObjC++ -fobjc-arc -std=c++17 -O2 -Wall -Wextra -Werror -fPIC
METAL_FRAMEWORKS ?= -framework Metal -framework Foundation
$(TARGET): src/core.cpp $(METAL_SOURCES) include/subframe_core.h
	$(CXX) $(METAL_CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(METAL_SOURCES) $(METAL_FRAMEWORKS) $(LDLIBS)
else
$(TARGET): src/core.cpp include/subframe_core.h
	$(CXX) $(CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(LDLIBS)
endif
else
$(TARGET): src/core.cpp include/subframe_core.h
	$(CXX) $(CXXFLAGS) $(BACKEND_DEFS) $(INCLUDES) $(SHARED_FLAGS) -o $@ src/core.cpp $(LDLIBS)
endif

check-abi: $(TARGET)
	$(SUBFRAME) check-abi --manifest subframe.toml

clean:
	rm -f lib{{LIB_NAME}}.so lib{{LIB_NAME}}.dylib src/*.o
