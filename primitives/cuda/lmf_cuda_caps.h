/*
 * lmf_cuda_caps.h — Strictly opt-in CUDA ISA & device capability mapper.
 *
 * Properties:
 *   - Pure C11 / C++17 with zero CUDA SDK header dependencies; 100% CPU-testable.
 *   - Distinguishes ISA facts (LmfIsaCaps) from runtime SKU/probed facts (LmfDeviceCaps).
 *   - Enforces exact architectural boundaries:
 *       * LMF_ISA_FEAT_TCGEN05 strictly for sm_100 / sm_103 (NEVER sm_120 / sm_121).
 *       * LMF_ISA_FEAT_WGMMA strictly for sm_90.
 *       * LMF_ISA_FEAT_FP4_MMA / LMF_ISA_FEAT_MXFP8 for sm_100 / sm_103 / sm_120 / sm_121.
 *       * LMF_ISA_FEAT_FP8_MMA for sm_89+ and LMF_ISA_FEAT_PDL / TMA for sm_90+.
 */
#ifndef LMF_CUDA_CAPS_H
#define LMF_CUDA_CAPS_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmfCudaRawDeviceProps {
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
} LmfCudaRawDeviceProps;

static inline uint32_t lmf_cuda_sm_from_major_minor(uint32_t sm_major, uint32_t sm_minor) {
    return sm_major * 10u + sm_minor;
}

static inline LmfStatus lmf_cuda_fill_isa_caps_from_sm(
    uint32_t sm_version,
    uint32_t arch_variant,
    LmfIsaCaps *out_isa
) {
    if (out_isa == NULL || sm_version < 70u) {
        return LMF_ERR_INVALID_ARG;
    }

    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(LmfIsaCaps);
    out_isa->abi_version = LMF_ABI_VERSION;
    out_isa->backend_kind = LMF_BACKEND_CUDA;
    out_isa->arch_id = sm_version;
    out_isa->arch_variant = (arch_variant != 0u) ? 1u : 0u;
    out_isa->wave_size = 32u;

    uint64_t feats = 0u;
    if (sm_version >= 70u) {
        feats |= LMF_ISA_FEAT_FP16_MMA;
    }
    if (sm_version >= 75u) {
        feats |= LMF_ISA_FEAT_INT8_WMMA;
    }
    if (sm_version >= 80u) {
        feats |= LMF_ISA_FEAT_BF16_MMA | LMF_ISA_FEAT_ASYNC_COPY;
    }
    if (sm_version >= 89u) {
        feats |= LMF_ISA_FEAT_FP8_MMA;
    }
    if (sm_version >= 90u) {
        feats |= LMF_ISA_FEAT_PDL;
    }
    if (sm_version == 90u) {
        feats |= LMF_ISA_FEAT_WGMMA;
    }
    /*
     * Datacenter sm_100 / sm_103 expose tcgen05 + FP4/MXFP8.
     * Workstation/embedded sm_120 / sm_121 expose FP4/MXFP8 via warp MMA
     * and explicitly do NOT expose tcgen05.
     */
    if (sm_version == 100u || sm_version == 103u) {
        feats |= LMF_ISA_FEAT_TCGEN05 | LMF_ISA_FEAT_FP4_MMA | LMF_ISA_FEAT_MXFP8;
    } else if (sm_version == 120u || sm_version == 121u) {
        feats |= LMF_ISA_FEAT_FP4_MMA | LMF_ISA_FEAT_MXFP8;
    }

    out_isa->feature_flags = feats;
    return LMF_OK;
}

static inline LmfStatus lmf_cuda_fill_isa_caps(
    uint32_t sm_major,
    uint32_t sm_minor,
    uint32_t arch_variant,
    LmfIsaCaps *out_isa
) {
    if (sm_minor >= 10u) {
        return LMF_ERR_INVALID_ARG;
    }
    return lmf_cuda_fill_isa_caps_from_sm(
        lmf_cuda_sm_from_major_minor(sm_major, sm_minor),
        arch_variant,
        out_isa
    );
}

static inline LmfStatus lmf_cuda_fill_device_caps(
    const LmfCudaRawDeviceProps *props,
    LmfDeviceCaps *out_dev
) {
    if (props == NULL || out_dev == NULL) {
        return LMF_ERR_INVALID_ARG;
    }

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(LmfDeviceCaps);
    out_dev->abi_version = LMF_ABI_VERSION;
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
        rflags |= LMF_DEV_FLAG_UNIFIED_MEMORY;
    }
    if (props->p2p_same_host != 0u) {
        rflags |= LMF_DEV_FLAG_P2P_SAME_HOST;
    }
    if (props->graphs_supported != 0u) {
        rflags |= LMF_DEV_FLAG_GRAPHS_SUPPORTED;
    }
    if (props->nvme_direct != 0u) {
        rflags |= LMF_DEV_FLAG_NVME_DIRECT;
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
    return LMF_OK;
}

/* TMA requires sm_90+ with async-copy capability (sm_80/sm_89 only have cp.async). */
static inline int lmf_cuda_has_tma(const LmfIsaCaps *isa) {
    if (isa == NULL || isa->backend_kind != LMF_BACKEND_CUDA) {
        return 0;
    }
    return (isa->arch_id >= 90u) && ((isa->feature_flags & LMF_ISA_FEAT_ASYNC_COPY) != 0u);
}

static inline int lmf_cuda_has_tcgen05(const LmfIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == LMF_BACKEND_CUDA
            && (isa->feature_flags & LMF_ISA_FEAT_TCGEN05) != 0u);
}

static inline int lmf_cuda_has_wgmma(const LmfIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == LMF_BACKEND_CUDA
            && (isa->feature_flags & LMF_ISA_FEAT_WGMMA) != 0u);
}

static inline int lmf_cuda_has_pdl(const LmfIsaCaps *isa) {
    return (isa != NULL && isa->backend_kind == LMF_BACKEND_CUDA
            && (isa->feature_flags & LMF_ISA_FEAT_PDL) != 0u);
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_CUDA_CAPS_H */
