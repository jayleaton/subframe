/*
 * test_backends.c — C11 host unit tests for primitives/{cuda,hip,metal}/.
 */
#include "lmf_cuda_caps.h"
#include "lmf_cuda_comm.h"
#include "lmf_cuda_graph_cache.h"
#include "lmf_cuda_loader.h"
#include "lmf_cuda_pdl.h"
#include "lmf_hip_caps.h"
#include "lmf_hip_frame_graphs.h"
#include "lmf_hip_wmma_repack.h"
#include "lmf_metal_caps.h"
#include "lmf_metal_cb.h"
#include "lmf_metal_residency.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_tests_run = 0;

#define LMF_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

/* ---- Mock callbacks for CUDA / HIP Graph Caches ---- */
typedef struct MockGraphCtx {
    uint32_t next_id;
    uint32_t instantiated;
    uint32_t launched;
    uint32_t destroyed;
    uintptr_t last_destroyed;
    uintptr_t last_launched;
} MockGraphCtx;

static LmfStatus mock_cuda_inst(const LmfCudaGraphKey *key, void *stream, void **out_exec, void *ctx) {
    (void)key;
    (void)stream;
    MockGraphCtx *m = (MockGraphCtx *)ctx;
    m->next_id += 1u;
    m->instantiated += 1u;
    *out_exec = (void *)(uintptr_t)(0x1000u + m->next_id);
    return LMF_OK;
}

static LmfStatus mock_cuda_launch(void *exec, void *stream, void *ctx) {
    (void)stream;
    MockGraphCtx *m = (MockGraphCtx *)ctx;
    m->launched += 1u;
    m->last_launched = (uintptr_t)exec;
    return LMF_OK;
}

static void mock_cuda_destroy(void *exec, void *ctx) {
    MockGraphCtx *m = (MockGraphCtx *)ctx;
    m->destroyed += 1u;
    m->last_destroyed = (uintptr_t)exec;
}

static LmfStatus mock_hip_capture(const LmfHipGraphKey *key, void *stream, void **out_exec, void *ctx) {
    (void)key;
    (void)stream;
    MockGraphCtx *m = (MockGraphCtx *)ctx;
    m->next_id += 1u;
    m->instantiated += 1u;
    *out_exec = (void *)(uintptr_t)(0x2000u + m->next_id);
    return LMF_OK;
}

/* ---- Mock callbacks for Metal Residency & CB Ring ---- */
typedef struct MockResCtx {
    uint32_t pin_calls;
    uint32_t unpin_calls;
} MockResCtx;

static LmfStatus mock_pin(void *handle, uint64_t bytes, void *ctx) {
    (void)handle;
    (void)bytes;
    MockResCtx *r = (MockResCtx *)ctx;
    r->pin_calls += 1u;
    return LMF_OK;
}

static void mock_unpin(void *handle, uint64_t bytes, void *ctx) {
    (void)handle;
    (void)bytes;
    MockResCtx *r = (MockResCtx *)ctx;
    r->unpin_calls += 1u;
}

typedef struct MockCbCtx {
    uint32_t begins;
    uint32_t commits;
    uint32_t waits;
    uint32_t last_waited_slot;
    uint32_t fail_next_commit;
} MockCbCtx;

static LmfStatus mock_cb_begin(uint32_t slot_idx, void **out_cb, void *ctx) {
    MockCbCtx *c = (MockCbCtx *)ctx;
    c->begins += 1u;
    *out_cb = (void *)(uintptr_t)(0x3000u + slot_idx);
    return LMF_OK;
}

static LmfStatus mock_cb_commit(uint32_t slot_idx, void *cb, void *ctx) {
    (void)slot_idx;
    (void)cb;
    MockCbCtx *c = (MockCbCtx *)ctx;
    if (c->fail_next_commit != 0u) {
        c->fail_next_commit = 0u;
        return LMF_ERR_BACKEND;
    }
    c->commits += 1u;
    return LMF_OK;
}

static LmfStatus mock_cb_wait(uint32_t slot_idx, void *cb, void *ctx) {
    (void)cb;
    MockCbCtx *c = (MockCbCtx *)ctx;
    c->waits += 1u;
    c->last_waited_slot = slot_idx;
    return LMF_OK;
}

static void test_cuda_caps(void) {
    LmfIsaCaps isa;

    /* sm_80: BF16 + cp.async, no FP8/FP4/PDL/WGMMA/TCGEN05/TMA */
    LMF_ASSERT(lmf_cuda_fill_isa_caps(8u, 0u, 0u, &isa) == LMF_OK);
    LMF_ASSERT(isa.backend_kind == LMF_BACKEND_CUDA && isa.arch_id == 80u && isa.wave_size == 32u);
    LMF_ASSERT(isa.arch_variant == 0u);
    LMF_ASSERT((isa.feature_flags & (LMF_ISA_FEAT_FP16_MMA | LMF_ISA_FEAT_BF16_MMA | LMF_ISA_FEAT_ASYNC_COPY)) != 0u);
    LMF_ASSERT((isa.feature_flags & (LMF_ISA_FEAT_FP8_MMA | LMF_ISA_FEAT_FP4_MMA | LMF_ISA_FEAT_PDL
                                    | LMF_ISA_FEAT_WGMMA | LMF_ISA_FEAT_TCGEN05)) == 0u);
    LMF_ASSERT(!lmf_cuda_has_tma(&isa));

    /* sm_89: adds FP8_MMA, still no PDL/TMA/FP4/TCGEN05 */
    LMF_ASSERT(lmf_cuda_fill_isa_caps(8u, 9u, 0u, &isa) == LMF_OK);
    LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP8_MMA) != 0u);
    LMF_ASSERT((isa.feature_flags & (LMF_ISA_FEAT_FP4_MMA | LMF_ISA_FEAT_PDL | LMF_ISA_FEAT_TCGEN05)) == 0u);
    LMF_ASSERT(!lmf_cuda_has_tma(&isa));

    /* sm_90a: adds WGMMA, PDL, TMA; no FP4 or TCGEN05 */
    LMF_ASSERT(lmf_cuda_fill_isa_caps(9u, 0u, 1u, &isa) == LMF_OK);
    LMF_ASSERT(isa.arch_id == 90u && isa.arch_variant == 1u);
    LMF_ASSERT(lmf_cuda_has_wgmma(&isa) && lmf_cuda_has_pdl(&isa) && lmf_cuda_has_tma(&isa));
    LMF_ASSERT(!lmf_cuda_has_tcgen05(&isa));
    LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP4_MMA) == 0u);

    /* sm_100 & sm_103: strictly set TCGEN05 + FP4_MMA + MXFP8 + PDL + TMA, no WGMMA */
    const uint32_t dc_sms[2] = {100u, 103u};
    for (size_t i = 0u; i < 2u; ++i) {
        LMF_ASSERT(lmf_cuda_fill_isa_caps_from_sm(dc_sms[i], 1u, &isa) == LMF_OK);
        LMF_ASSERT(lmf_cuda_has_tcgen05(&isa));
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP4_MMA) != 0u);
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_MXFP8) != 0u);
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP8_MMA) != 0u);
        LMF_ASSERT(lmf_cuda_has_pdl(&isa) && lmf_cuda_has_tma(&isa));
        LMF_ASSERT(!lmf_cuda_has_wgmma(&isa));
    }

    /* sm_120 & sm_121: FP4_MMA + MXFP8 + PDL + TMA, strictly NO TCGEN05 and NO WGMMA */
    const uint32_t ws_sms[2] = {120u, 121u};
    for (size_t i = 0u; i < 2u; ++i) {
        LMF_ASSERT(lmf_cuda_fill_isa_caps_from_sm(ws_sms[i], 1u, &isa) == LMF_OK);
        LMF_ASSERT(isa.arch_variant == 1u);
        LMF_ASSERT(!lmf_cuda_has_tcgen05(&isa));
        LMF_ASSERT(!lmf_cuda_has_wgmma(&isa));
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP4_MMA) != 0u);
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_MXFP8) != 0u);
        LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP8_MMA) != 0u);
        LMF_ASSERT(lmf_cuda_has_pdl(&isa) && lmf_cuda_has_tma(&isa));
    }

    LmfCudaRawDeviceProps props;
    memset(&props, 0, sizeof(props));
    props.device_index = 0u;
    props.sm_major = 12u;
    props.sm_minor = 1u;
    props.arch_variant = 1u;
    props.sm_count = 48u;
    props.unified_memory = 1u;
    props.graphs_supported = 1u;
    props.vram_bytes = 128ull * 1024ull * 1024ull * 1024ull;
    props.l2_bytes = 24ull * 1024ull * 1024ull;
    props.device_name = "generic-sm121-unified";

    LmfDeviceCaps dev;
    LMF_ASSERT(lmf_cuda_fill_device_caps(&props, &dev) == LMF_OK);
    LMF_ASSERT(dev.sm_or_cu_count == 48u);
    LMF_ASSERT((dev.runtime_flags & LMF_DEV_FLAG_UNIFIED_MEMORY) != 0u);
    LMF_ASSERT((dev.runtime_flags & LMF_DEV_FLAG_GRAPHS_SUPPORTED) != 0u);
    LMF_ASSERT(strcmp(dev.device_name, "generic-sm121-unified") == 0);

    g_tests_run += 1;
}

static void test_cuda_loader_pdl_comm_and_graphs(void) {
    /* Loader graceful error when library is missing. */
    LmfCudaDriver drv;
    char err[128];
    LMF_ASSERT(lmf_cuda_loader_open_path("/nonexistent/libcuda.so.1", &drv, err, sizeof(err))
              == LMF_ERR_UNSUPPORTED);
    LMF_ASSERT(drv.loaded == 0u);
    LMF_ASSERT(err[0] != '\0');

    LmfIsaCaps probe_isa;
    LmfDeviceCaps probe_dev;
    LMF_ASSERT(lmf_cuda_loader_probe_device(&drv, 0u, &probe_isa, &probe_dev, err, sizeof(err))
              == LMF_ERR_INVALID_ARG);

    /* Calling default open on a CPU-only host must not crash. */
    LmfStatus open_st = lmf_cuda_loader_open(&drv, err, sizeof(err));
    LMF_ASSERT(open_st == LMF_OK || open_st == LMF_ERR_UNSUPPORTED || open_st == LMF_ERR_BACKEND);
    lmf_cuda_loader_close(&drv);

    /* PDL macros are safe no-ops on host; launch descriptor respects ISA PDL bit. */
    LMF_CUDA_PDL_WAIT();
    LMF_CUDA_PDL_LAUNCH_DEPENDENTS();
    LmfIsaCaps isa89;
    LmfIsaCaps isa121;
    LMF_ASSERT(lmf_cuda_fill_isa_caps(8u, 9u, 0u, &isa89) == LMF_OK);
    LMF_ASSERT(lmf_cuda_fill_isa_caps(12u, 1u, 1u, &isa121) == LMF_OK);

    LmfCudaPdlLaunchDesc ldesc;
    LMF_ASSERT(lmf_cuda_pdl_init_launch(&ldesc, &isa89, 1u, 48u, 1u, 1u, 256u, 1u, 1u, 0u, NULL) == LMF_OK);
    LMF_ASSERT(ldesc.pdl_enabled == 0u);
    LMF_ASSERT(lmf_cuda_pdl_init_launch(&ldesc, &isa121, 1u, 48u, 1u, 1u, 256u, 1u, 1u, 0u, NULL) == LMF_OK);
    LMF_ASSERT(ldesc.pdl_enabled == 1u);
    LMF_ASSERT(sizeof(LmfCudaPdlLaunchAttr) == 72u);
    LMF_ASSERT(LMF_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION == 6u);
    LMF_ASSERT(ldesc.attr.attr_id == 6u);
    LMF_ASSERT(ldesc.attr.value_words[0] == 1u);
    for (size_t w = 1u; w < 8u; ++w) {
        LMF_ASSERT(ldesc.attr.value_words[w] == 0u);
    }
    LMF_ASSERT(lmf_cuda_pdl_init_launch(&ldesc, &isa121, 0u, 48u, 1u, 1u, 256u, 1u, 1u, 0u, NULL) == LMF_OK);
    LMF_ASSERT(ldesc.pdl_enabled == 0u);

    /* Graph cache hit, LRU eviction, and destroy cleanup. */
    MockGraphCtx gctx;
    memset(&gctx, 0, sizeof(gctx));
    LmfCudaGraphOps ops = {mock_cuda_inst, mock_cuda_launch, mock_cuda_destroy, &gctx};
    LmfCudaGraphCache cache;
    LMF_ASSERT(lmf_cuda_graph_cache_init(&cache, 3u, &ops) == LMF_OK);

    LmfCudaGraphKey k0 = {LMF_STEP_DECODE, 1u, 64u, 0u};
    LmfCudaGraphKey k1 = {LMF_STEP_DECODE, 2u, 64u, 0u};
    LmfCudaGraphKey k2 = {LMF_STEP_DECODE, 4u, 64u, 0u};
    LmfCudaGraphKey k3 = {LMF_STEP_VERIFY_REPLAY, 8u, 64u, 0u};

    LMF_ASSERT(lmf_cuda_graph_cache_launch(&cache, &k0, NULL) == LMF_OK); /* id 0x1001 */
    LMF_ASSERT(lmf_cuda_graph_cache_launch(&cache, &k1, NULL) == LMF_OK); /* id 0x1002 */
    LMF_ASSERT(lmf_cuda_graph_cache_launch(&cache, &k2, NULL) == LMF_OK); /* id 0x1003 */
    LMF_ASSERT(cache.misses == 3u && cache.hits == 0u && cache.evictions == 0u);

    /* Touch k0 so k1 becomes the LRU victim. */
    LMF_ASSERT(lmf_cuda_graph_cache_launch(&cache, &k0, NULL) == LMF_OK);
    LMF_ASSERT(cache.hits == 1u && gctx.last_launched == 0x1001u);

    /* Inserting k3 must evict k1 (0x1002), NOT k0. */
    LMF_ASSERT(lmf_cuda_graph_cache_launch(&cache, &k3, NULL) == LMF_OK);
    LMF_ASSERT(cache.evictions == 1u && gctx.destroyed == 1u && gctx.last_destroyed == 0x1002u);
    LMF_ASSERT(lmf_cuda_graph_cache_lookup(&cache, &k0) != NULL);
    LMF_ASSERT(lmf_cuda_graph_cache_lookup(&cache, &k1) == NULL);

    lmf_cuda_graph_cache_destroy(&cache);
    LMF_ASSERT(gctx.destroyed == gctx.instantiated);

    /* Multi-GPU P2P barrier and 4-rank ring-allreduce schedule. */
    LmfCudaPeerSlotsDesc peers;
    LMF_ASSERT(lmf_cuda_peer_slots_init(&peers, 4u, 1u, LMF_COMM_PCIE_P2P, 4096u) == LMF_OK);

    uint32_t flags[4] = {0u, 0u, 0u, 0u};
    uint32_t *ptrs[4] = {&flags[0], &flags[1], &flags[2], &flags[3]};
    LmfCudaP2pBarrier bar;
    LMF_ASSERT(lmf_cuda_p2p_barrier_init(&bar, 4u, 0u, ptrs) == LMF_OK);
    uint32_t ep = lmf_cuda_p2p_barrier_arrive(&bar);
    LMF_ASSERT(ep == 1u && !lmf_cuda_p2p_barrier_all_reached(&bar, ep));
    flags[1] = 1u;
    flags[2] = 1u;
    flags[3] = 1u;
    LMF_ASSERT(lmf_cuda_p2p_barrier_all_reached(&bar, ep));

    /* Wrap-around across UINT32_MAX -> 0u must compare correctly. */
    bar.epoch = UINT32_MAX;
    flags[0] = UINT32_MAX;
    flags[1] = UINT32_MAX;
    flags[2] = UINT32_MAX;
    flags[3] = UINT32_MAX;
    uint32_t wrapped_ep = lmf_cuda_p2p_barrier_arrive(&bar);
    LMF_ASSERT(wrapped_ep == 0u && !lmf_cuda_p2p_barrier_all_reached(&bar, wrapped_ep));
    flags[1] = 0u;
    flags[2] = 0u;
    flags[3] = 0u;
    LMF_ASSERT(lmf_cuda_p2p_barrier_all_reached(&bar, wrapped_ep));

    LmfCudaRingDesc ring;
    LMF_ASSERT(lmf_cuda_ring_init(&ring, 4u, 2u) == LMF_OK);
    LMF_ASSERT(ring.prev_rank == 1u && ring.next_rank == 3u && ring.total_steps == 6u);
    uint64_t chunk_sum = 0u;
    for (uint32_t c = 0u; c < 4u; ++c) {
        uint64_t off = 0u;
        uint64_t len = 0u;
        lmf_cuda_ring_chunk_bounds(1003u, 4u, c, &off, &len);
        chunk_sum += len;
    }
    LMF_ASSERT(chunk_sum == 1003u);

    LmfCudaRingStepPlan plan;
    LMF_ASSERT(lmf_cuda_ring_step_plan(&ring, 0u, 1003u, &plan) == LMF_OK);
    LMF_ASSERT(plan.is_allgather == 0u && plan.send_chunk == 2u && plan.recv_chunk == 1u);
    LMF_ASSERT(lmf_cuda_ring_step_plan(&ring, 3u, 1003u, &plan) == LMF_OK);
    LMF_ASSERT(plan.is_allgather == 1u && plan.send_chunk == 3u && plan.recv_chunk == 2u);

    LmfCudaRoceRailDesc roce;
    memset(&roce, 0, sizeof(roce));
    roce.num_rails = 4u;
    roce.stripe_bytes = 65536u;
    LMF_ASSERT(lmf_cuda_roce_select_rail(&roce, 0u) == 0u);
    LMF_ASSERT(lmf_cuda_roce_select_rail(&roce, 65536u * 5u) == 1u);

    g_tests_run += 1;
}

static void test_hip_primitives(void) {
    uint32_t arch = 0u;
    LMF_ASSERT(lmf_hip_parse_gfx_arch("gfx942", &arch) == LMF_OK && arch == 942u);
    LMF_ASSERT(lmf_hip_parse_gfx_arch("gfx1100", &arch) == LMF_OK && arch == 1100u);
    LMF_ASSERT(lmf_hip_parse_gfx_arch("gfx1151:sramecc-:xnack+", &arch) == LMF_OK && arch == 1151u);
    LMF_ASSERT(lmf_hip_parse_gfx_arch("gfx1201", &arch) == LMF_OK && arch == 1201u);
    LMF_ASSERT(lmf_hip_parse_gfx_arch("sm_121", &arch) == LMF_ERR_INVALID_ARG);

    LmfIsaCaps isa;
    LMF_ASSERT(lmf_hip_fill_isa_caps(942u, &isa) == LMF_OK);
    LMF_ASSERT(isa.wave_size == 64u && (isa.feature_flags & LMF_ISA_FEAT_FP8_MMA) != 0u);
    LMF_ASSERT((isa.feature_flags & (LMF_ISA_FEAT_WMMA11 | LMF_ISA_FEAT_WMMA12)) == 0u);

    LMF_ASSERT(lmf_hip_fill_isa_caps(1151u, &isa) == LMF_OK);
    LMF_ASSERT(isa.wave_size == 32u && (isa.feature_flags & LMF_ISA_FEAT_WMMA11) != 0u);
    LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_WMMA12) == 0u);

    LMF_ASSERT(lmf_hip_fill_isa_caps(1201u, &isa) == LMF_OK);
    LMF_ASSERT(isa.wave_size == 32u && (isa.feature_flags & LMF_ISA_FEAT_WMMA12) != 0u);
    LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_FP8_MMA) != 0u);
    LMF_ASSERT((isa.feature_flags & LMF_ISA_FEAT_WMMA11) == 0u);

    /* UMA carveout budgeting on APU vs discrete GPU. */
    LmfHipRawDeviceProps apu;
    memset(&apu, 0, sizeof(apu));
    apu.gfx_arch_id = 1151u;
    apu.cu_count = 40u;
    apu.is_uma = 1u;
    apu.vram_bytes = 64ull * 1024ull * 1024ull * 1024ull;
    apu.uma_carveout_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    apu.device_name = "generic-gfx1151-uma";

    LmfDeviceCaps dev;
    LMF_ASSERT(lmf_hip_fill_device_caps(&apu, &dev) == LMF_OK);
    LMF_ASSERT((dev.runtime_flags & LMF_DEV_FLAG_UNIFIED_MEMORY) != 0u);
    LMF_ASSERT(dev.uma_carveout_bytes == 8ull * 1024ull * 1024ull * 1024ull);
    LMF_ASSERT(lmf_hip_effective_vram_budget(&dev) == 8ull * 1024ull * 1024ull * 1024ull);

    /* HIP FrameGraphs cache hit/evict/destroy. */
    MockGraphCtx gctx;
    memset(&gctx, 0, sizeof(gctx));
    LmfHipGraphOps hops = {mock_hip_capture, mock_cuda_launch, mock_cuda_destroy, &gctx};
    LmfHipFrameGraphCache hcache;
    LMF_ASSERT(lmf_hip_frame_graphs_init(&hcache, 2u, &hops) == LMF_OK);

    LmfHipGraphKey hk0 = {LMF_STEP_DECODE, 1u, 128u, 0u};
    LmfHipGraphKey hk1 = {LMF_STEP_DECODE, 4u, 128u, 0u};
    LmfHipGraphKey hk2 = {LMF_STEP_PREFILL, 16u, 128u, 0u};
    LMF_ASSERT(lmf_hip_frame_graphs_launch(&hcache, &hk0, NULL) == LMF_OK);
    LMF_ASSERT(lmf_hip_frame_graphs_launch(&hcache, &hk1, NULL) == LMF_OK);
    LMF_ASSERT(lmf_hip_frame_graphs_launch(&hcache, &hk0, NULL) == LMF_OK);
    LMF_ASSERT(lmf_hip_frame_graphs_launch(&hcache, &hk2, NULL) == LMF_OK);
    LMF_ASSERT(hcache.hits == 1u && hcache.evictions == 1u && gctx.last_destroyed == 0x2002u);
    lmf_hip_frame_graphs_destroy(&hcache);
    LMF_ASSERT(gctx.destroyed == gctx.instantiated);

    /* Wave32 WMMA 16x16 repack round-trip (u16 and u8). */
    enum { R16 = 32, C16 = 48, N16 = R16 * C16 };
    uint16_t src16[N16];
    uint16_t packed16[N16];
    uint16_t roundtrip16[N16];
    for (uint32_t i = 0u; i < N16; ++i) {
        src16[i] = (uint16_t)(i + 1u);
    }
    LMF_ASSERT(lmf_hip_wmma_repack_u16_tile16(src16, packed16, R16, C16) == LMF_OK);
    LMF_ASSERT(memcmp(src16, packed16, sizeof(src16)) != 0);
    /* Lane 0 elem 1 holds (row=1, col=0) of tile (0,0). */
    LMF_ASSERT(packed16[1] == src16[1u * C16 + 0u]);
    /* Lane 16 elem 0 holds (row=8, col=0) of tile (0,0). */
    LMF_ASSERT(packed16[16u * 8u] == src16[8u * C16 + 0u]);
    LMF_ASSERT(lmf_hip_wmma_unpack_u16_tile16(packed16, roundtrip16, R16, C16) == LMF_OK);
    LMF_ASSERT(memcmp(src16, roundtrip16, sizeof(src16)) == 0);

    uint8_t src8[N16];
    uint8_t packed8[N16];
    uint8_t roundtrip8[N16];
    for (uint32_t i = 0u; i < N16; ++i) {
        src8[i] = (uint8_t)((i * 19u + 3u) & 0xFFu);
    }
    LMF_ASSERT(lmf_hip_wmma_repack_u8_tile16(src8, packed8, R16, C16) == LMF_OK);
    LMF_ASSERT(lmf_hip_wmma_unpack_u8_tile16(packed8, roundtrip8, R16, C16) == LMF_OK);
    LMF_ASSERT(memcmp(src8, roundtrip8, sizeof(src8)) == 0);

    /* Reject unaligned dims and aliased pointers. */
    LMF_ASSERT(lmf_hip_wmma_repack_u16_tile16(src16, packed16, 18u, 32u) == LMF_ERR_INVALID_ARG);
    LMF_ASSERT(lmf_hip_wmma_repack_u16_tile16(src16, src16, R16, C16) == LMF_ERR_INVALID_ARG);

    g_tests_run += 1;
}

static void test_metal_primitives(void) {
    LmfIsaCaps isa7;
    LmfIsaCaps isa8;
    LmfIsaCaps isa9;
    LmfIsaCaps isa10;
    LMF_ASSERT(lmf_metal_fill_isa_caps(LMF_METAL_FAMILY_APPLE7, 0u, &isa7) == LMF_OK);
    LMF_ASSERT(lmf_metal_fill_isa_caps(LMF_METAL_FAMILY_APPLE8, 0u, &isa8) == LMF_OK);
    LMF_ASSERT(lmf_metal_fill_isa_caps(LMF_METAL_FAMILY_APPLE9, 0u, &isa9) == LMF_OK);
    LMF_ASSERT(lmf_metal_fill_isa_caps(LMF_METAL_FAMILY_APPLE10, 0u, &isa10) == LMF_OK);

    LMF_ASSERT(isa7.arch_id == 13u && (isa7.feature_flags & LMF_ISA_FEAT_BF16_MMA) == 0u);
    LMF_ASSERT(isa8.arch_id == 14u && (isa8.feature_flags & LMF_ISA_FEAT_BF16_MMA) != 0u);
    LMF_ASSERT(isa9.arch_id == 16u && (isa9.feature_flags & LMF_ISA_FEAT_METAL_TENSOR_UNIT) == 0u);
    LMF_ASSERT(isa10.arch_id == 17u && (isa10.feature_flags & LMF_ISA_FEAT_METAL_TENSOR_UNIT) != 0u);
    LMF_ASSERT(isa10.wave_size == 32u && isa10.backend_kind == LMF_BACKEND_METAL);

    /* Unified-memory working-set budget math. */
    const uint64_t gib = 1024ull * 1024ull * 1024ull;
    LMF_ASSERT(lmf_metal_working_set_budget_bytes(12ull * gib, 16ull * gib, 0u) == 12ull * gib);
    LMF_ASSERT(lmf_metal_working_set_budget_bytes(15ull * gib, 16ull * gib, 0u) == 14ull * gib);
    LMF_ASSERT(lmf_metal_working_set_budget_bytes(120ull * gib, 128ull * gib, 0u) == 112ull * gib);

    LmfMetalRawDeviceProps mprops;
    memset(&mprops, 0, sizeof(mprops));
    mprops.apple_family = LMF_METAL_FAMILY_APPLE10;
    mprops.gpu_core_count = 40u;
    mprops.os_major = 26u;
    mprops.ane_available = 1u;
    mprops.tensor_layout_verified = 0u;
    mprops.recommended_max_working_set = 96ull * gib;
    mprops.total_system_ram_bytes = 128ull * gib;
    mprops.device_name = "generic-apple10-gpu";

    LmfDeviceCaps mdev;
    LMF_ASSERT(lmf_metal_fill_device_caps(&mprops, &mdev) == LMF_OK);
    LMF_ASSERT(mdev.vram_bytes == 96ull * gib);
    LMF_ASSERT((mdev.runtime_flags & LMF_DEV_FLAG_UNIFIED_MEMORY) != 0u);
    LMF_ASSERT((mdev.runtime_flags & LMF_DEV_FLAG_METAL4_QUEUES) != 0u);
    LMF_ASSERT((mdev.runtime_flags & LMF_DEV_FLAG_ANE_AVAILABLE) != 0u);
    /* Tensor unit gated until runtime layout verification passes. */
    LMF_ASSERT(!lmf_metal_can_use_tensor_unit(&isa10, &mdev));
    mprops.tensor_layout_verified = 1u;
    LMF_ASSERT(lmf_metal_fill_device_caps(&mprops, &mdev) == LMF_OK);
    LMF_ASSERT(lmf_metal_can_use_tensor_unit(&isa10, &mdev));
    LMF_ASSERT(!lmf_metal_can_use_tensor_unit(&isa9, &mdev));

    /* Metal residency set budget enforcement and idempotency. */
    MockResCtx rctx = {0u, 0u};
    LmfMetalResidencyOps rops = {mock_pin, mock_unpin, &rctx};
    LmfMetalResidencySet rset;
    LMF_ASSERT(lmf_metal_residency_init(&rset, 1024u, 8u, &rops) == LMF_OK);

    void *b1 = (void *)(uintptr_t)0xA001u;
    void *b2 = (void *)(uintptr_t)0xA002u;
    void *b3 = (void *)(uintptr_t)0xA003u;
    LMF_ASSERT(lmf_metal_residency_pin(&rset, b1, 600u) == LMF_OK);
    LMF_ASSERT(lmf_metal_residency_pin(&rset, b1, 600u) == LMF_OK); /* idempotent */
    LMF_ASSERT(rctx.pin_calls == 1u && rset.wired_bytes == 600u);
    LMF_ASSERT(lmf_metal_residency_pin(&rset, b2, 500u) == LMF_ERR_OUT_OF_MEMORY);
    LMF_ASSERT(rctx.pin_calls == 1u);
    LMF_ASSERT(lmf_metal_residency_pin(&rset, b2, 400u) == LMF_OK);
    LMF_ASSERT(lmf_metal_residency_remaining_bytes(&rset) == 24u);
    LMF_ASSERT(lmf_metal_residency_unpin(&rset, b1) == LMF_OK);
    LMF_ASSERT(lmf_metal_residency_pin(&rset, b3, 500u) == LMF_OK);
    LMF_ASSERT(lmf_metal_residency_contains(&rset, b3) && !lmf_metal_residency_contains(&rset, b1));
    lmf_metal_residency_unpin_all(&rset);
    LMF_ASSERT(rset.count == 0u && rset.wired_bytes == 0u && rctx.unpin_calls == 3u);

    /* Triple-buffered command-buffer ring state machine. */
    MockCbCtx cctx;
    memset(&cctx, 0, sizeof(cctx));
    LmfMetalCbOps cops = {mock_cb_begin, mock_cb_commit, mock_cb_wait, &cctx};
    LmfMetalCbRing ring;
    LMF_ASSERT(lmf_metal_cb_ring_init(&ring, 3u, &cops) == LMF_OK);

    for (uint32_t i = 0u; i < 3u; ++i) {
        uint32_t slot = 99u;
        void *cb = NULL;
        LMF_ASSERT(lmf_metal_cb_try_acquire(&ring, &slot, &cb) == LMF_OK);
        LMF_ASSERT(slot == i && cb != NULL);
        /* Cannot drain or acquire a second CB while encoding is active. */
        LMF_ASSERT(lmf_metal_cb_drain(&ring) == LMF_ERR_INVALID_ARG);
        LMF_ASSERT(lmf_metal_cb_commit(&ring, slot) == LMF_OK);
    }
    LMF_ASSERT(ring.inflight_count == 3u);

    /* Non-blocking acquire fails when all 3 inflight slots are busy. */
    uint32_t s = 99u;
    void *cb = NULL;
    LMF_ASSERT(lmf_metal_cb_try_acquire(&ring, &s, &cb) == LMF_ERR_NO_FREE_SLOTS);

    /* Blocking acquire waits on oldest slot (0) and reuses it. */
    LMF_ASSERT(lmf_metal_cb_acquire(&ring, &s, &cb) == LMF_OK);
    LMF_ASSERT(s == 0u && cctx.waits == 1u && cctx.last_waited_slot == 0u);
    LMF_ASSERT(lmf_metal_cb_commit(&ring, s) == LMF_OK);

    /* Completion handler enforces FIFO (oldest is slot 1). */
    LMF_ASSERT(lmf_metal_cb_mark_completed(&ring, 2u) == LMF_ERR_INVALID_ARG);
    LMF_ASSERT(lmf_metal_cb_mark_completed(&ring, 1u) == LMF_OK);
    LMF_ASSERT(ring.inflight_count == 2u);

    /* Drain waits on remaining 2 slots. */
    LMF_ASSERT(lmf_metal_cb_drain(&ring) == LMF_OK);
    LMF_ASSERT(ring.inflight_count == 0u && ring.total_submitted == 4u && ring.total_completed == 4u);

    /* Failed commit_cb must clear encoding_active so the ring does not wedge. */
    LMF_ASSERT(lmf_metal_cb_try_acquire(&ring, &s, &cb) == LMF_OK);
    cctx.fail_next_commit = 1u;
    LMF_ASSERT(lmf_metal_cb_commit(&ring, s) == LMF_ERR_BACKEND);
    LMF_ASSERT(ring.encoding_active == 0u && ring.inflight_count == 0u);
    LMF_ASSERT(lmf_metal_cb_try_acquire(&ring, &s, &cb) == LMF_OK);
    LMF_ASSERT(lmf_metal_cb_abort(&ring, s) == LMF_OK);
    LMF_ASSERT(ring.encoding_active == 0u && ring.inflight_count == 0u);
    LMF_ASSERT(lmf_metal_cb_try_acquire(&ring, &s, &cb) == LMF_OK);
    LMF_ASSERT(lmf_metal_cb_commit(&ring, s) == LMF_OK);
    LMF_ASSERT(lmf_metal_cb_drain(&ring) == LMF_OK);

    g_tests_run += 1;
}

int main(void) {
    test_cuda_caps();
    test_cuda_loader_pdl_comm_and_graphs();
    test_hip_primitives();
    test_metal_primitives();
    printf("test_backends: PASS (%d test groups)\n", g_tests_run);
    return 0;
}
