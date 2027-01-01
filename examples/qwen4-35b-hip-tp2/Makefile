CC ?= cc
HIPCC ?= hipcc
BACKEND ?= cpu
HIP_ARCH ?= gfx1201

CFLAGS := -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -fPIC
TP2_DEFS := -DQ4_ENABLE_TP2=1
INCLUDES := -I../../include -I../../primitives/common -I../../primitives/hip -Isrc -I../qwen4-35b-hip/src

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
LIB_EXT := dylib
SHARED_FLAGS := -dynamiclib
else
LIB_EXT := so
SHARED_FLAGS := -shared
endif

TARGET := libqwen4_35b_hip_tp2.$(LIB_EXT)

COMMON_OBJS := \
	build/q4_core.o \
	build/q4_config.o \
	build/q4_safetensors.o \
	build/q4_ple_io.o

ifeq ($(BACKEND),hip)
BACKEND_DEFS := -DQ4_BACKEND_HIP=1 $(TP2_DEFS)
BACKEND_OBJ := \
	build/q4_hip_backend_tp2.o \
	build/q4_tp2_w10_hc.o \
	build/q4_tp2_w10_hc_iu8.o \
	build/q4_tp2_w10_gdn_hc.o \
	build/q4_tp2_w10_hc_sp.o \
	build/q4_tp2_w10_moe.o \
	build/q4_tp2_w10_w4a8.o \
	build/q4_tp2_w10_w4a8_sk.o \
	build/q4_w10_ptw1.o \
	build/q4_w10_head2b.o \
	build/q4_tp2_w10_df_head2b.o \
	build/q4_tp2_w10_topk.o \
	build/q4_tp2_w10_qsa.o \
	build/q4_tp2_w10_dense.o \
	build/q4_tp2_w10_gdn_wy.o
HIPFLAGS := -std=c++17 -O3 --offload-arch=$(HIP_ARCH) -fPIC -Wall -Wextra $(INCLUDES) -I../qwen4-35b-hip/src/w10 $(BACKEND_DEFS)
LDFLAGS := -lamdhip64 -lstdc++ -ldl -lm -lpthread
else ifeq ($(BACKEND),cpu)
BACKEND_DEFS := -DQ4_BACKEND_CPU=1 $(TP2_DEFS)
BACKEND_OBJ := build/q4_cpu_smoke.o
LDFLAGS := -ldl -lm -lpthread
else
$(error Unsupported BACKEND=$(BACKEND). Use BACKEND=cpu or BACKEND=hip)
endif

.PHONY: all clean check-abi test

all: $(TARGET)

build:
	@mkdir -p build

build/q4_core.o: src/q4_tp2_core_wrap.c ../qwen4-35b-hip/src/q4_core.c ../qwen4-35b-hip/src/q4_types.h ../qwen4-35b-hip/src/q4_safetensors.h ../../include/subframe_core.h ../../include/subframe_ext.h ../../primitives/common/sf_comm_topo.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_config.o: ../qwen4-35b-hip/src/q4_config.c ../qwen4-35b-hip/src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_safetensors.o: ../qwen4-35b-hip/src/q4_safetensors.c ../qwen4-35b-hip/src/q4_safetensors.h ../qwen4-35b-hip/src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_ple_io.o: src/q4_tp2_ple_io.c ../qwen4-35b-hip/src/q4_safetensors.h ../qwen4-35b-hip/src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_cpu_smoke.o: ../qwen4-35b-hip/src/q4_cpu_smoke.c ../qwen4-35b-hip/src/q4_types.h | build
	$(CC) $(CFLAGS) $(BACKEND_DEFS) $(INCLUDES) -c $< -o $@

build/q4_hip_backend_tp2.o: src/q4_tp2_backend.hip src/q4_tp2_fast_load.hpp src/q4_tp2_hc_load.hpp src/q4_tp2_shard_prefetch.hpp src/q4_tp2_forward.hpp src/q4_tp2_p4_state.hpp src/q4_tp2_p4_helpers.hpp src/q4_tp2_gdn_hc_api.hpp src/q4_tp2_gdn_fused.hpp src/q4_tp2_dflash_run.hpp src/q4_tp2_df_fused.hpp src/q4_tp2_df_a4_fused.hpp src/q4_tp2_affine4.hpp src/q4_tp2_df_bigram.hpp src/q4_tp2_df_stage.hpp src/q4_tp2_affine4_prefill.hpp src/q4_tp2_affine4_fused.hpp src/q4_tp2_sp.hpp src/q4_tp2_w128_i8.hpp src/q4_tp2_w128_m64_fp16.hpp src/q4_tp2_w128_iu8_pq.hpp src/q4_tp2_w128_prefill.hpp src/q4_tp2_w128_prefill_rs.hpp src/q4_tp2_p6_pf_w128.hpp src/q4_tp2_p6_pf_w128_rs.hpp src/q4_tp2_comm.hpp src/q4_tp2_shard.hpp ../../primitives/common/sf_comm_topo.h ../../primitives/hip/sf_hip_comm.h ../qwen4-35b-hip/src/q4_hip_backend.hip ../qwen4-35b-hip/src/q4_slot_meta.h ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_w10_setup.hpp ../qwen4-35b-hip/src/q4_hip_common.hpp ../qwen4-35b-hip/src/q4_hip_math.hpp ../qwen4-35b-hip/src/q4_hip_dense.hpp ../qwen4-35b-hip/src/q4_hip_exl3.hpp ../qwen4-35b-hip/src/q4_hip_tiled_i8.hpp ../qwen4-35b-hip/src/q4_hip_attn.hpp ../qwen4-35b-hip/src/q4_hip_qsa_idx.hpp ../qwen4-35b-hip/src/q4_hip_moe_router.hpp ../qwen4-35b-hip/src/q4_hip_moe_prefill.hpp ../qwen4-35b-hip/src/q4_hip_moe.hpp ../qwen4-35b-hip/src/q4_hip_dflash.hpp ../qwen4-35b-hip/src/q4_hip_loader.hpp ../qwen4-35b-hip/src/q4_hip_fused_hc.hpp ../qwen4-35b-hip/src/q4_hip_hc_wmma.hpp ../qwen4-35b-hip/src/q4_hip_batch_attn.hpp ../qwen4-35b-hip/src/q4_hip_fused_exl3.hpp ../qwen4-35b-hip/src/q4_hip_dflash_run.hpp | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_moe.o: src/q4_tp2_w10_moe.hip src/q4_tp2_moe_router.hpp src/q4_tp2_moe_verify.hpp src/q4_tp2_moe_verify_bodies.hpp src/q4_tp2_moe_fused.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_hc_iu8.o: src/q4_tp2_w10_hc_iu8.hip src/q4_tp2_hc_util.hpp src/q4_tp2_hc_router.hpp src/q4_tp2_hc_w128.hpp src/q4_tp2_hc_body.hpp src/q4_tp2_moe_verify.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_gdn_hc.o: src/q4_tp2_w10_gdn_hc.hip src/q4_tp2_gdn_hc_api.hpp src/q4_tp2_hc_util.hpp src/q4_tp2_hc_router.hpp src/q4_tp2_hc_w128.hpp src/q4_tp2_hc_body.hpp src/q4_tp2_moe_verify.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_hc_sp.o: src/q4_tp2_w10_hc_sp.hip src/q4_tp2_hc_planar.hpp src/q4_tp2_ple_sp.hpp src/q4_tp2_prefill_hc_pipe.hpp src/q4_tp2_prefill_router.hpp src/q4_tp2_prefill_moe_sp.hpp src/q4_tp2_p5_pf_moe.hpp src/q4_tp2_p6_pf_moe_route.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_gdn_wy.o: src/q4_tp2_w10_gdn_wy.hip src/q4_tp2_gdn_wy_dv32.hpp src/q4_tp2_p6_pf_gdn.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_qsa.o: src/q4_tp2_w10_qsa.hip src/q4_tp2_qsa_prep_fused.hpp src/q4_tp2_qsa_vreg1_fused.hpp src/q4_tp2_p6_pf_qsa_aux.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_df_head2b.o: src/q4_tp2_w10_df_head2b.hip src/q4_tp2_df_r1hi.hpp src/q4_tp2_df_head2b_topk.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_topk.o: src/q4_tp2_w10_topk.hip src/q4_tp2_head_screen.hpp ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_tp2_w10_%.o: src/q4_tp2_w10_%.hip ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

build/q4_w10_%.o: ../qwen4-35b-hip/src/w10/q4_w10_%.hip ../qwen4-35b-hip/src/q4_w10_api.hpp ../qwen4-35b-hip/src/q4_slot_meta.h | build
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

$(TARGET): $(COMMON_OBJS) $(BACKEND_OBJ)
ifeq ($(BACKEND),hip)
	$(HIPCC) $(SHARED_FLAGS) -o $@ $(COMMON_OBJS) $(BACKEND_OBJ) $(LDFLAGS)
else
	$(CC) $(SHARED_FLAGS) -o $@ $(COMMON_OBJS) $(BACKEND_OBJ) $(LDFLAGS)
endif

check-abi: $(TARGET)
	subframe check-abi --manifest subframe.toml --core $(TARGET)

build/test_tp2_smoke: tests/test_tp2_smoke.c $(COMMON_OBJS) build/q4_cpu_smoke.o
	$(CC) $(CFLAGS) -DQ4_BACKEND_CPU=1 $(TP2_DEFS) $(INCLUDES) -o $@ $< $(COMMON_OBJS) build/q4_cpu_smoke.o -ldl -lm -lpthread

test: build/test_tp2_smoke
	./build/test_tp2_smoke

clean:
	rm -rf build libqwen4_35b_hip_tp2.so libqwen4_35b_hip_tp2.dylib
