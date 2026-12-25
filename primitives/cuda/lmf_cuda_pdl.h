/*
 * lmf_cuda_pdl.h — Strictly opt-in CUDA Programmatic Dependent Launch (PDL) helpers.
 *
 * Properties:
 *   - Device-side inline PTX macros guarded strictly by __CUDA_ARCH__ >= 900.
 *   - Safe zero-cost no-op on older GPU architectures and host C11 / C++17 compiles.
 *   - Host-side launch attribute descriptor for cuLaunchKernelEx without <cuda.h>.
 */
#ifndef LMF_CUDA_PDL_H
#define LMF_CUDA_PDL_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CUDA Driver CUlaunchAttributeID for programmatic stream serialization. */
#define LMF_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION 6u

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define LMF_CUDA_PDL_WAIT() \
    do { asm volatile("griddepcontrol.wait;" ::: "memory"); } while (0)
#define LMF_CUDA_PDL_LAUNCH_DEPENDENTS() \
    do { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define LMF_CUDA_PDL_WAIT()              do { } while (0)
#define LMF_CUDA_PDL_LAUNCH_DEPENDENTS() do { } while (0)
#endif

/* Exact 72-byte layout compatible with CUDA Driver CUlaunchAttribute. */
typedef struct LmfCudaPdlLaunchAttr {
    uint32_t attr_id;
    uint32_t _pad0;
    uint64_t value_words[8];
} LmfCudaPdlLaunchAttr;

typedef struct LmfCudaPdlLaunchDesc {
    uint32_t            grid_x;
    uint32_t            grid_y;
    uint32_t            grid_z;
    uint32_t            block_x;
    uint32_t            block_y;
    uint32_t            block_z;
    uint32_t            shared_mem_bytes;
    uint32_t            pdl_enabled;
    void               *stream;
    LmfCudaPdlLaunchAttr attr;
} LmfCudaPdlLaunchDesc;

LMF_STATIC_ASSERT(sizeof(LmfCudaPdlLaunchAttr) == 72u, "LmfCudaPdlLaunchAttr size");
LMF_STATIC_ASSERT(offsetof(LmfCudaPdlLaunchAttr, value_words) == 8u, "LmfCudaPdlLaunchAttr value_words offset");

static inline int lmf_cuda_pdl_should_enable(const LmfIsaCaps *isa, uint32_t allow_pdl) {
    if (isa == NULL || allow_pdl == 0u) {
        return 0;
    }
    return (isa->backend_kind == LMF_BACKEND_CUDA)
        && ((isa->feature_flags & LMF_ISA_FEAT_PDL) != 0u);
}

static inline LmfStatus lmf_cuda_pdl_init_launch(
    LmfCudaPdlLaunchDesc *out_desc,
    const LmfIsaCaps *isa,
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
        return LMF_ERR_INVALID_ARG;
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

    if (lmf_cuda_pdl_should_enable(isa, allow_pdl)) {
        uint32_t allow_flag = 1u;
        out_desc->pdl_enabled = 1u;
        out_desc->attr.attr_id = LMF_CU_LAUNCH_ATTR_PROGRAMMATIC_STREAM_SERIALIZATION;
        memset(out_desc->attr.value_words, 0, sizeof(out_desc->attr.value_words));
        memcpy(&out_desc->attr.value_words[0], &allow_flag, sizeof(allow_flag));
    }
    return LMF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_CUDA_PDL_H */
