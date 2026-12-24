/*
 * rk_cuda_pdl.h — Strictly opt-in CUDA Programmatic Dependent Launch (PDL) helpers.
 *
 * Properties:
 *   - Device-side inline PTX macros guarded strictly by __CUDA_ARCH__ >= 900.
 *   - Safe zero-cost no-op on older GPU architectures and host C11 / C++17 compiles.
 *   - Host-side launch attribute descriptor for cuLaunchKernelEx without <cuda.h>.
 */
#ifndef RK_CUDA_PDL_H
#define RK_CUDA_PDL_H

#include "recipe_core.h"

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA Driver CUlaunchAttributeID for programmatic stream serialization. */
#define RK_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION 5u

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define RK_CUDA_PDL_WAIT() \
    do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define RK_CUDA_PDL_LAUNCH_DEPENDENTS() \
    do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define RK_CUDA_PDL_WAIT()              do { } while (0)
#define RK_CUDA_PDL_LAUNCH_DEPENDENTS() do { } while (0)
#endif

typedef struct RkCudaPdlLaunchAttr {
    uint32_t attr_id;
    uint32_t _pad0;
    uint64_t value_u64;
} RkCudaPdlLaunchAttr;

typedef struct RkCudaPdlLaunchDesc {
    uint32_t            grid_x;
    uint32_t            grid_y;
    uint32_t            grid_z;
    uint32_t            block_x;
    uint32_t            block_y;
    uint32_t            block_z;
    uint32_t            shared_mem_bytes;
    uint32_t            pdl_enabled;
    void               *stream;
    RkCudaPdlLaunchAttr attr;
} RkCudaPdlLaunchDesc;

RK_STATIC_ASSERT(sizeof(RkCudaPdlLaunchAttr) == 16u, "RkCudaPdlLaunchAttr size");

static inline int rk_cuda_pdl_should_enable(const RkIsaCaps *isa, uint32_t allow_pdl) {
    if (isa == NULL || allow_pdl == 0u) {
        return 0;
    }
    return (isa->backend_kind == RK_BACKEND_CUDA)
        && ((isa->feature_flags & RK_ISA_FEAT_PDL) != 0u);
}

static inline RkStatus rk_cuda_pdl_init_launch(
    RkCudaPdlLaunchDesc *out_desc,
    const RkIsaCaps *isa,
    uint32_t allow_pdl,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t block_x,
    uint32_t block_y,
    uint32_t block_z,
    uint32_t shared_mem_bytes,
    void *stream
) {
    if (out_desc == NULL || grid_x == 0u || block_x == 0u) {
        return RK_ERR_INVALID_ARG;
    }
    memset(out_desc, 0, sizeof(*out_desc));
    out_desc->grid_x = grid_x;
    out_desc->grid_y = (grid_y == 0u) ? 1u : grid_y;
    out_desc->grid_z = (grid_z == 0u) ? 1u : grid_z;
    out_desc->block_x = block_x;
    out_desc->block_y = (block_y == 0u) ? 1u : block_y;
    out_desc->block_z = (block_z == 0u) ? 1u : block_z;
    out_desc->shared_mem_bytes = shared_mem_bytes;
    out_desc->stream = stream;

    if (rk_cuda_pdl_should_enable(isa, allow_pdl)) {
        out_desc->pdl_enabled = 1u;
        out_desc->attr.attr_id = RK_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION;
        out_desc->attr.value_u64 = 1u;
    }
    return RK_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* RK_CUDA_PDL_H */
