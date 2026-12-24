/*
 * test_cxx17.cpp — Strict C++17 compilation and runtime interop test for all
 * headers across primitives/{common,cuda,hip,metal}/ and rk_cuda_loader.c.
 */
#include "rk_arena.h"
#include "rk_cuda_caps.h"
#include "rk_cuda_comm.h"
#include "rk_cuda_graph_cache.h"
#include "rk_cuda_loader.h"
#include "rk_cuda_pdl.h"
#include "rk_hip_caps.h"
#include "rk_hip_frame_graphs.h"
#include "rk_hip_wmma_repack.h"
#include "rk_mbucket_table.h"
#include "rk_metal_caps.h"
#include "rk_metal_cb.h"
#include "rk_metal_residency.h"
#include "rk_mmap_weights.h"
#include "rk_phase_timer.h"
#include "rk_pinned_ring.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define RK_ASSERT(cond)                                                          \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

int main() {
    /* Arena + M-bucket smoke */
    alignas(256) uint8_t buf[1024];
    RkArena arena{};
    RK_ASSERT(rk_arena_init(&arena, buf, sizeof(buf)) == RK_OK);
    void *p = rk_arena_alloc(&arena, 128u);
    RK_ASSERT(p != nullptr && (reinterpret_cast<uintptr_t>(p) % 256u) == 0u);

    RkMBucketTable mb{};
    rk_mbucket_init(&mb);
    RK_ASSERT(rk_mbucket_bind(&mb, 1u, 11u, nullptr, nullptr, nullptr) == RK_OK);
    RK_ASSERT(rk_mbucket_bind(&mb, 8u, 88u, nullptr, nullptr, nullptr) == RK_OK);
    RK_ASSERT(rk_mbucket_lookup_ceil(&mb, 5u)->m_value == 8u);

    /* CUDA caps + loader C/C++ linkage check */
    RkIsaCaps sm100{};
    RkIsaCaps sm121{};
    RK_ASSERT(rk_cuda_fill_isa_caps_from_sm(100u, 1u, &sm100) == RK_OK);
    RK_ASSERT(rk_cuda_fill_isa_caps_from_sm(121u, 1u, &sm121) == RK_OK);
    RK_ASSERT(rk_cuda_has_tcgen05(&sm100));
    RK_ASSERT(!rk_cuda_has_tcgen05(&sm121));

    RkCudaDriver drv{};
    char err[64]{};
    RK_ASSERT(rk_cuda_loader_open_path("/nonexistent/libcuda.so.1", &drv, err, sizeof(err))
              == RK_ERR_UNSUPPORTED);

    /* HIP & Metal caps */
    RkIsaCaps hip1201{};
    RkIsaCaps apple10{};
    RK_ASSERT(rk_hip_fill_isa_caps(1201u, &hip1201) == RK_OK);
    RK_ASSERT((hip1201.feature_flags & RK_ISA_FEAT_WMMA12) != 0u);
    RK_ASSERT(rk_metal_fill_isa_caps(RK_METAL_FAMILY_APPLE10, 0u, &apple10) == RK_OK);
    RK_ASSERT((apple10.feature_flags & RK_ISA_FEAT_METAL_TENSOR_UNIT) != 0u);

    /* PDL no-op on host C++17 */
    RK_CUDA_PDL_WAIT();
    RK_CUDA_PDL_LAUNCH_DEPENDENTS();

    std::printf("test_cxx17: PASS (all headers compiled and verified under C++17)\n");
    return 0;
}
