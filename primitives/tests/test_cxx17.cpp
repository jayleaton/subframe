/*
 * test_cxx17.cpp — Strict C++17 compilation and runtime interop test for all
 * headers across primitives/{common,cuda,hip,metal}/ and sf_cuda_loader.c.
 */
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

    /* Full C++17 TP/PP topology, HIP comm, and CUDA PP stage ring test suite */
    int tp_pp_groups = 0;
    run_tp_pp_comm_tests(&tp_pp_groups);
    SF_ASSERT(tp_pp_groups == 5);

    std::printf("test_cxx17: PASS (all headers compiled and verified under C++17)\n");
    return 0;
}
