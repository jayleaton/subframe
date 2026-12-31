/*
 * test_cxx17.cpp — Strict C++17 compilation and runtime interop test for all
 * headers across primitives/{common,cuda,hip,metal}/ and sf_cuda_loader.c.
 */
#include "subframe_ext.h"
#include "sf_arena.h"
#include "sf_comm_topo.h"
#include "sf_cuda_caps.h"
#include "sf_cuda_comm.h"
#include "sf_cuda_graph_cache.h"
#include "sf_cuda_loader.h"
#include "sf_cuda_pdl.h"
#include "sf_hip_caps.h"
#include "sf_hip_comm.h"
#include "sf_hip_frame_graphs.h"
#include "sf_hip_wmma_repack.h"
#include "sf_ipc_exchange.h"
#include "sf_mbucket_table.h"
#include "sf_metal_caps.h"
#include "sf_metal_cb.h"
#include "sf_metal_residency.h"
#include "sf_mmap_weights.h"
#include "sf_phase_timer.h"
#include "sf_pinned_ring.h"
#include "test_tp_pp_comm.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define SF_ASSERT(cond)                                                          \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

int main() {
    /* Arena + M-bucket smoke */
    alignas(256) uint8_t buf[1024];
    SfArena arena{};
    SF_ASSERT(sf_arena_init(&arena, buf, sizeof(buf)) == SF_OK);
    void *p = sf_arena_alloc(&arena, 128u);
    SF_ASSERT(p != nullptr && (reinterpret_cast<uintptr_t>(p) % 256u) == 0u);

    SfMBucketTable mb{};
    sf_mbucket_init(&mb);
    SF_ASSERT(sf_mbucket_bind(&mb, 1u, 11u, nullptr, nullptr, nullptr) == SF_OK);
    SF_ASSERT(sf_mbucket_bind(&mb, 8u, 88u, nullptr, nullptr, nullptr) == SF_OK);
    SF_ASSERT(sf_mbucket_lookup_ceil(&mb, 5u)->m_value == 8u);

    /* CUDA caps + loader C/C++ linkage check */
    SfIsaCaps sm100{};
    SfIsaCaps sm121{};
    SF_ASSERT(sf_cuda_fill_isa_caps_from_sm(100u, 1u, &sm100) == SF_OK);
    SF_ASSERT(sf_cuda_fill_isa_caps_from_sm(121u, 1u, &sm121) == SF_OK);
    SF_ASSERT(sf_cuda_has_tcgen05(&sm100));
    SF_ASSERT(!sf_cuda_has_tcgen05(&sm121));

    SfCudaDriver drv{};
    char err[64]{};
    SF_ASSERT(sf_cuda_loader_open_path("/nonexistent/libcuda.so.1", &drv, err, sizeof(err))
              == SF_ERR_UNSUPPORTED);

    /* HIP & Metal caps */
    SfIsaCaps hip1201{};
    SfIsaCaps apple10{};
    SF_ASSERT(sf_hip_fill_isa_caps(1201u, &hip1201) == SF_OK);
    SF_ASSERT((hip1201.feature_flags & SF_ISA_FEAT_WMMA12) != 0u);
    SF_ASSERT(sf_metal_fill_isa_caps(SF_METAL_FAMILY_APPLE10, 0u, &apple10) == SF_OK);
    SF_ASSERT((apple10.feature_flags & SF_ISA_FEAT_METAL_TENSOR_UNIT) != 0u);

    /* PDL no-op on host C++17 */
    SF_CUDA_PDL_WAIT();
    SF_CUDA_PDL_LAUNCH_DEPENDENTS();

    /* System-scope HIP P2P fence & release/acquire signal helpers */
    volatile uint32_t sig32 = 0u;
    volatile uint64_t sig64 = 0u;
    sf_hip_p2p_fence_system();
    SF_ASSERT(!sf_hip_p2p_signal_reached_u32(&sig32, 1u));
    sf_hip_p2p_signal_release_u32(&sig32, 7u);
    SF_ASSERT(sf_hip_p2p_signal_acquire_u32(&sig32) == 7u);
    SF_ASSERT(sf_hip_p2p_signal_reached_u32(&sig32, 7u));
    SF_ASSERT(!sf_hip_p2p_signal_reached_u32(&sig32, 8u));
    sf_hip_p2p_signal_release_u64(&sig64, 0x1122334455667788ull);
    SF_ASSERT(sf_hip_p2p_signal_acquire_u64(&sig64) == 0x1122334455667788ull);

    /* HIP FrameGraphs: 256 inline capacity + caller-supplied 300-entry external storage */
    struct CxxGraphCtx {
        uint32_t captures;
        uint32_t launches;
        uint32_t destroys;
    } gctx{0u, 0u, 0u};
    SfHipGraphOps gops{};
    gops.capture = [](const SfHipGraphKey *, void *, void **out_exec, void *ctx) -> SfStatus {
        auto *c = static_cast<CxxGraphCtx *>(ctx);
        c->captures += 1u;
        *out_exec = reinterpret_cast<void *>(static_cast<uintptr_t>(c->captures));
        return SF_OK;
    };
    gops.launch = [](void *, void *, void *ctx) -> SfStatus {
        static_cast<CxxGraphCtx *>(ctx)->launches += 1u;
        return SF_OK;
    };
    gops.destroy = [](void *, void *ctx) {
        static_cast<CxxGraphCtx *>(ctx)->destroys += 1u;
    };
    gops.user_ctx = &gctx;

    SfHipFrameGraphCache inline_cache{};
    SF_ASSERT(SF_HIP_FRAME_GRAPH_MAX_CAP == 256u);
    SF_ASSERT(sf_hip_frame_graphs_init(&inline_cache, 256u, &gops) == SF_OK);
    for (uint32_t i = 0u; i < 256u; ++i) {
        SfHipGraphKey k{SF_STEP_DECODE, i, 128u, 0u};
        SF_ASSERT(sf_hip_frame_graphs_launch(&inline_cache, &k, nullptr) == SF_OK);
    }
    SF_ASSERT(inline_cache.count == 256u && inline_cache.evictions == 0u && gctx.captures == 256u);
    SfHipGraphKey hit_key{SF_STEP_DECODE, 200u, 128u, 0u};
    SF_ASSERT(sf_hip_frame_graphs_launch(&inline_cache, &hit_key, nullptr) == SF_OK);
    SF_ASSERT(inline_cache.hits == 1u && gctx.captures == 256u);
    sf_hip_frame_graphs_destroy(&inline_cache);
    SF_ASSERT(gctx.destroys == 256u);

    /* Relocating an inline cache via memcpy/move must not retain a self-referential pointer. */
    SfHipFrameGraphCache src_cache{};
    SF_ASSERT(sf_hip_frame_graphs_init(&src_cache, 8u, &gops) == SF_OK);
    SF_ASSERT(src_cache.slot_storage == nullptr);
    SfHipGraphKey reloc_k0{SF_STEP_DECODE, 1u, 64u, 0u};
    SfHipGraphKey reloc_k1{SF_STEP_DECODE, 2u, 64u, 0u};
    SF_ASSERT(sf_hip_frame_graphs_launch(&src_cache, &reloc_k0, nullptr) == SF_OK);
    SF_ASSERT(sf_hip_frame_graphs_launch(&src_cache, &reloc_k1, nullptr) == SF_OK);

    SfHipFrameGraphCache dst_cache{};
    std::memcpy(&dst_cache, &src_cache, sizeof(dst_cache));
    std::memset(&src_cache, 0xDD, sizeof(src_cache));
    SF_ASSERT(sf_hip_frame_graphs_lookup(&dst_cache, &reloc_k0) != nullptr);
    SF_ASSERT(sf_hip_frame_graphs_lookup(&dst_cache, &reloc_k1) != nullptr);
    SfHipGraphKey reloc_k2{SF_STEP_DECODE, 4u, 64u, 0u};
    SF_ASSERT(sf_hip_frame_graphs_launch(&dst_cache, &reloc_k2, nullptr) == SF_OK);
    SF_ASSERT(dst_cache.count == 3u && dst_cache.hits == 2u);
    uint32_t destroys_before_reloc = gctx.destroys;
    sf_hip_frame_graphs_destroy(&dst_cache);
    SF_ASSERT(gctx.destroys == destroys_before_reloc + 3u);

    SfHipGraphSlot ext_slots[300];
    SfHipFrameGraphCache ext_cache{};
    SF_ASSERT(sf_hip_frame_graphs_init_with_storage(&ext_cache, ext_slots, 300u, &gops) == SF_OK);
    for (uint32_t i = 0u; i < 301u; ++i) {
        SfHipGraphKey k{SF_STEP_VERIFY_REPLAY, i, 256u, 1u};
        SF_ASSERT(sf_hip_frame_graphs_launch(&ext_cache, &k, nullptr) == SF_OK);
    }
    SF_ASSERT(ext_cache.count == 300u && ext_cache.evictions == 1u);
    sf_hip_frame_graphs_destroy(&ext_cache);

    /* IPC exchange single-rank fast path under C++17 */
    uint8_t ipc_in[8] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    uint8_t ipc_out[8]{};
    SF_ASSERT(sf_ipc_allgather_blobs(1u, 0u, 0u, "cxx_single", ipc_in, sizeof(ipc_in), ipc_out, 50u) == SF_OK);
    SF_ASSERT(std::memcmp(ipc_in, ipc_out, sizeof(ipc_in)) == 0);

    /* Full C++17 TP/PP topology, HIP comm, and CUDA PP stage ring test suite */
    int tp_pp_groups = 0;
    run_tp_pp_comm_tests(&tp_pp_groups);
    SF_ASSERT(tp_pp_groups == 5);

    std::printf("test_cxx17: PASS (all headers compiled and verified under C++17)\n");
    return 0;
}
