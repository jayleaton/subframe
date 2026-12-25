/*
 * test_cxx17.cpp — Strict C++17 compilation and runtime interop test for all
 * headers across primitives/{common,cuda,hip,metal}/ and lmf_cuda_loader.c.
 */
#include "lmf_arena.h"
#include "lmf_cuda_caps.h"
#include "lmf_cuda_comm.h"
#include "lmf_cuda_graph_cache.h"
#include "lmf_cuda_loader.h"
#include "lmf_cuda_pdl.h"
#include "lmf_hip_caps.h"
#include "lmf_hip_frame_graphs.h"
#include "lmf_hip_wmma_repack.h"
#include "lmf_mbucket_table.h"
#include "lmf_metal_caps.h"
#include "lmf_metal_cb.h"
#include "lmf_metal_residency.h"
#include "lmf_mmap_weights.h"
#include "lmf_phase_timer.h"
#include "lmf_pinned_ring.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define LMF_ASSERT(cond)                                                          \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

int main() {
    /* Arena + M-bucket smoke */
    alignas(256) uint8_t buf[1024];
    LmfArena arena{};
    LMF_ASSERT(lmf_arena_init(&arena, buf, sizeof(buf)) == LMF_OK);
    void *p = lmf_arena_alloc(&arena, 128u);
    LMF_ASSERT(p != nullptr && (reinterpret_cast<uintptr_t>(p) % 256u) == 0u);

    LmfMBucketTable mb{};
    lmf_mbucket_init(&mb);
    LMF_ASSERT(lmf_mbucket_bind(&mb, 1u, 11u, nullptr, nullptr, nullptr) == LMF_OK);
    LMF_ASSERT(lmf_mbucket_bind(&mb, 8u, 88u, nullptr, nullptr, nullptr) == LMF_OK);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&mb, 5u)->m_value == 8u);

    /* CUDA caps + loader C/C++ linkage check */
    LmfIsaCaps sm100{};
    LmfIsaCaps sm121{};
    LMF_ASSERT(lmf_cuda_fill_isa_caps_from_sm(100u, 1u, &sm100) == LMF_OK);
    LMF_ASSERT(lmf_cuda_fill_isa_caps_from_sm(121u, 1u, &sm121) == LMF_OK);
    LMF_ASSERT(lmf_cuda_has_tcgen05(&sm100));
    LMF_ASSERT(!lmf_cuda_has_tcgen05(&sm121));

    LmfCudaDriver drv{};
    char err[64]{};
    LMF_ASSERT(lmf_cuda_loader_open_path("/nonexistent/libcuda.so.1", &drv, err, sizeof(err))
              == LMF_ERR_UNSUPPORTED);

    /* HIP & Metal caps */
    LmfIsaCaps hip1201{};
    LmfIsaCaps apple10{};
    LMF_ASSERT(lmf_hip_fill_isa_caps(1201u, &hip1201) == LMF_OK);
    LMF_ASSERT((hip1201.feature_flags & LMF_ISA_FEAT_WMMA12) != 0u);
    LMF_ASSERT(lmf_metal_fill_isa_caps(LMF_METAL_FAMILY_APPLE10, 0u, &apple10) == LMF_OK);
    LMF_ASSERT((apple10.feature_flags & LMF_ISA_FEAT_METAL_TENSOR_UNIT) != 0u);

    /* PDL no-op on host C++17 */
    LMF_CUDA_PDL_WAIT();
    LMF_CUDA_PDL_LAUNCH_DEPENDENTS();

    std::printf("test_cxx17: PASS (all headers compiled and verified under C++17)\n");
    return 0;
}
