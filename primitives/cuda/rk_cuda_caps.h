/*
 * rk_cuda_caps.h — Strictly opt-in CUDA ISA & device capability mapper.
 *
 * Properties:
 *   - Pure C11 / C++17 with zero CUDA SDK header dependencies; 100% CPU-testable.
 *   - Distinguishes ISA facts (RkIsaCaps) from runtime SKU/probed facts (RkDeviceCaps).
 *   - Enforces exact architectural boundaries:
 *       * RK_ISA_FEAT_TCGEN05 strictly for sm_100 / sm_103 (NEVER sm_120 / sm_121).
 *       * RK_ISA_FEAT_WGMMA strictly for sm_90.
 *       * RK_ISA_FEAT_FP4_MMA / RK_ISA_FEAT_MXFP8 for sm_100 / sm_103 / sm_120 / sm_121.
 *       * RK_ISA_FEAT_FP8_MMA for sm_89+ and RK_ISA_FEAT_PDL / TMA for sm_90+.
 */
#ifndef RK_CUDA_CAPS_H
#define RK_CUDA_CAPS_H

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RkCudaRawDeviceProps {
    uint32_t    device_index;
    uint32_t    sm_major;
    uint32_t    sm_minor;
    uint32_t    arch_variant;       /* 1 = 'a'-suffix accelerated target (e.g. sm_90a/sm_121a) */
    uint32_t    sm_count;
    uint32_t    os_major;
    uint32_t    os_minor;
    uint32_t    unified_memory;     /* non-zero for integrated / unified-memory SKUs */
    uint32_t    p2p_same_host;      /* non-zero if P2P access verified across local peers */
    uint32_t    graphs_supported;   /* non-zero if driver supports CUDA Graphs */
    uint32_t    nvme_direct;        /* non-zero if direct storage path is available */
    uint32_t    _pad0;
    uint64_t    vram_bytes;
    uint64_t    uma_carveout_bytes;
    uint64_t    l2_bytes;
    uint64_t    mem_bw_gbps_x10;
    const char *device_name;        /* optional NUL-terminated label (logs only, never branch) */
} RkCudaRawDeviceProps;

static inline uint32_t rk_cuda_sm_from_major_minor(uint32_t sm_major, uint32_t sm_minor) {
    return sm_major * 10u + sm_minor;
}

static inline RkStatus rk_cuda_fill_isa_caps_from_sm(
    uint32_t sm_version,
    uint32_t arch_variant,
    RkIsaCaps *out_isa
) {
    if (out_isa == NULL || sm_version < 70u) {
        return RK_ERR_INVALID_ARG;
    }

    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(RkIsaCaps);
    out_isa->abi_version = RK_ABI_VERSION;
    out_isa->backend_kind = RK_BACKEND_CUDA;
    out_isa->arch_id = sm_version;
    out_isa->arch_variant = (arch_variant != 0u) ? 1u : 0u;
    out_isa->wave_size = 32u;

    uint64_t feats = 0u;
    if (sm_version >= 70u) {
        feats |= RK_ISA_FEAT_FP16_MMA;
    }
    if (sm_version >= 75u) {
        feats |= RK_ISA_FEAT_INT8_WMMA;
    }
    if (sm_version >= 80u) {
        feats |= RK_ISA_FEAT_BF16_MMA | RK_ISA_FEAT_ASYNC_COPY;
    }
    if (sm_version >= 89u) {
        feats |= RK_ISA_FEAT_FP8_MMA;
    }
    if (sm_version >= 90u) {
        feats |= RK_ISA_FEAT_PDL;
    }
    if (sm_version == 90u) {
        feats |= RK_ISA_FEAT_WGMMA;
    }
    /*
     * Datacenter sm_100 / sm_103 expose tcgen05 + FP4/MXFP8.
     * Workstation/embedded sm_120 / sm_121 expose FP4/MXFP8 via warp MMA
     * and explicitly do NOT expose tcgen05.
     */
    if (sm_version == 100u || sm_version == 103u) {
        feats |= RK_ISA_FEAT_TCGEN05 | RK_ISA_FEAT_FP4_MMA | RK_ISA_FEAT_MXFP8;
    } else if (sm_version == 120u || sm_version == 121u) {
        feats |= RK_ISA_FEAT_FP4_MMA | RK_ISA_FEAT_MXFP8;
    }

    out_isa->feature_flags = feats;
    return RK_OK;
}

static inline RkStatus rk_cuda_fill_isa_caps(
    uint32_t sm_major,
    uint32_t sm_minor,
    uint32_t arch_variant,
    RkIsaCaps *out_isa
) {
    if (sm_minor >= 10u) {
        return RK_ERR_INVALID_ARG;
    }
    return rk_cuda_fill_isa_caps_from_sm(
        rk_cuda_sm_from_major_minor(sm_major, sm_minor),
        arch_variant,
        out_isa
    );
}

static inline RkStatus rk_cuda_fill_device_caps(
    const RkCudaRawDeviceProps *props,
    RkDeviceCaps *out_dev
) {
    if (props == NULL || out_dev == NULL) {
        return RK_ERR_INVALID_ARG;
    }

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(RkDeviceCaps);
    out_dev->abi_version = RK_ABI_VERSION;
    out_dev->device_index = props->device_index;
    out_dev->sm_or_cu_count = props->sm_count;
    out_dev->os_major = props->os_major;
    out_dev->os_minor = props->os_minor;
    out_dev->vram_bytes = props->vram_bytes;
    out_dev->uma_carveout_bytes = props->uma_carveout_bytes;
    out_dev->l2_bytes = props->l2_bytes;
    out_dev->mem_bw_gbps_x10 = props->mem_bw_gbps_x10;

    uint64_t rflags = 0u;
    if (props->unified_memory != 0u) {
        rflags |= RK_DEV_FLAG_UNIFIED_MEMORY;
    }
    if (props->p2p_same_host != 0u) {
        rflags |= RK_DEV_FLAG_P2P_SAME_HOST;
    }
    if (props->graphs_supported != 0u) {
        rflags |= RK_DEV_FLAG_GRAPHS_SUPPORTED;
    }
    if (props->nvme_direct != 0u) {
        rflags |= RK_DEV_FLAG_NVME_DIRECT;
    }
    out_dev->runtime_flags = rflags;

    if (props->device_name != NULL) {
        size_t len = strlen(props->device_name);
        if (len >= sizeof(out_dev->device_name)) {
            len = sizeof(out_dev->device_name) - 1u;
        }
        memcpy(out_dev->device_name, props->device_name, len);
        out_dev->device_name[len] = '\0';
    }
    return RK_OK;
}

/* TMA requires sm_90+ with async-copy capability (sm_80/sm_89 only have cp.async). */
static inline int rk_cuda_has_tma(const RkIsaCaps *isa) {
    if (isa == NULL || isa->backend_kind != RK_BACKEND_CUDA) {
        return 0;
    }
    return (isa->arch_id >= 90u) && ((isa->feature_flags & RK_ISA_FEAT_ASYNC_COPY) != 0u);
}

static inline int rk_cuda_has_tcgen05(const RkIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == RK_BACKEND_CUDA
            && (isa->feature_flags & RK_ISA_FEAT_TCGEN05) != 0u);
}

static inline int rk_cuda_has_wgmma(const RkIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == RK_BACKEND_CUDA
            && (isa->feature_flags & RK_ISA_FEAT_WGMMA) != 0u);
}

static inline int rk_cuda_has_pdl(const RkIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == RK_BACKEND_CUDA
            && (isa->feature_flags & RK_ISA_FEAT_PDL) != 0u);
}

#ifdef __cplusplus
}
#endif

#endif /* RK_CUDA_CAPS_H */
