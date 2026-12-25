/*
 * lmf_hip_caps.h — Strictly opt-in HIP / ROCm ISA & device capability mapper.
 *
 * Properties:
 *   - Pure C11 / C++17 with zero ROCm/HIP header dependencies; 100% CPU-testable.
 *   - Accurately maps gfx942 (CDNA3, wave64), gfx1100/gfx1103/gfx1151 (RDNA3/3.5,
 *     wave32 + WMMA11), and gfx1200/gfx1201 (RDNA4, wave32 + WMMA12 + FP8).
 *   - Tracks explicit uma_carveout_bytes so UMA/APU SKUs never exceed carveout.
 */
#ifndef LMF_HIP_CAPS_H
#define LMF_HIP_CAPS_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmfHipRawDeviceProps {
    uint32_t    device_index;
    uint32_t    gfx_arch_id;        /* e.g. 942, 1100, 1103, 1151, 1200, 1201 */
    uint32_t    cu_count;
    uint32_t    os_major;
    uint32_t    os_minor;
    uint32_t    is_uma;             /* non-zero for integrated / APU UMA devices */
    uint32_t    p2p_same_host;      /* non-zero if peer access verified on host */
    uint32_t    graphs_supported;   /* non-zero if HIP graphs supported */
    uint64_t    vram_bytes;
    uint64_t    uma_carveout_bytes; /* BIOS/driver UMA carveout (0 for discrete VRAM) */
    uint64_t    l2_bytes;
    uint64_t    mem_bw_gbps_x10;
    const char *device_name;        /* optional NUL-terminated label (logs only) */
} LmfHipRawDeviceProps;

/*
 * Parse a gcnArchName string such as "gfx1201", "gfx942", or
 * "gfx1151:sramecc+:xnack-" into its decimal arch_id.
 */
static inline LmfStatus lmf_hip_parse_gfx_arch(const char *arch_name, uint32_t *out_arch_id) {
    if (arch_name == NULL || out_arch_id == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (arch_name[0] != 'g' || arch_name[1] != 'f' || arch_name[2] != 'x') {
        return LMF_ERR_INVALID_ARG;
    }
    const char *p = arch_name + 3;
    if (*p < '0' || *p > '9') {
        return LMF_ERR_INVALID_ARG;
    }
    uint32_t val = 0u;
    while (*p >= '0' && *p <= '9') {
        uint32_t digit = (uint32_t)(*p - '0');
        if (val > (UINT32_MAX - digit) / 10u) {
            return LMF_ERR_INVALID_ARG;
        }
        val = val * 10u + digit;
        ++p;
    }
    if (*p != '\0' && *p != ':') {
        return LMF_ERR_INVALID_ARG;
    }
    *out_arch_id = val;
    return LMF_OK;
}

static inline LmfStatus lmf_hip_fill_isa_caps(uint32_t gfx_arch_id, LmfIsaCaps *out_isa) {
    if (out_isa == NULL) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t wave_size = 0u;
    uint64_t feats = 0u;

    if (gfx_arch_id == 942u) {
        /* CDNA3: wave64 MFMA with FP16/BF16/FP8/INT8 and async copy. */
        wave_size = 64u;
        feats = LMF_ISA_FEAT_FP16_MMA
            | LMF_ISA_FEAT_BF16_MMA
            | LMF_ISA_FEAT_FP8_MMA
            | LMF_ISA_FEAT_INT8_WMMA
            | LMF_ISA_FEAT_ASYNC_COPY;
    } else if (gfx_arch_id >= 1100u && gfx_arch_id < 1200u) {
        /* RDNA3 / RDNA3.5 (gfx1100, gfx1103, gfx1151): wave32 WMMA11. */
        wave_size = 32u;
        feats = LMF_ISA_FEAT_FP16_MMA
            | LMF_ISA_FEAT_BF16_MMA
            | LMF_ISA_FEAT_INT8_WMMA
            | LMF_ISA_FEAT_WMMA11;
    } else if (gfx_arch_id >= 1200u && gfx_arch_id < 1300u) {
        /* RDNA4 (gfx1200, gfx1201): wave32 WMMA12 + FP8 MMA. */
        wave_size = 32u;
        feats = LMF_ISA_FEAT_FP16_MMA
            | LMF_ISA_FEAT_BF16_MMA
            | LMF_ISA_FEAT_FP8_MMA
            | LMF_ISA_FEAT_INT8_WMMA
            | LMF_ISA_FEAT_WMMA12;
    } else {
        return LMF_ERR_INVALID_ARG;
    }

    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(LmfIsaCaps);
    out_isa->abi_version = LMF_ABI_VERSION;
    out_isa->backend_kind = LMF_BACKEND_HIP;
    out_isa->arch_id = gfx_arch_id;
    out_isa->arch_variant = 0u;
    out_isa->wave_size = wave_size;
    out_isa->feature_flags = feats;
    return LMF_OK;
}

static inline LmfStatus lmf_hip_fill_device_caps(
    const LmfHipRawDeviceProps *props,
    LmfDeviceCaps *out_dev
) {
    if (props == NULL || out_dev == NULL) {
        return LMF_ERR_INVALID_ARG;
    }

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(LmfDeviceCaps);
    out_dev->abi_version = LMF_ABI_VERSION;
    out_dev->device_index = props->device_index;
    out_dev->sm_or_cu_count = props->cu_count;
    out_dev->os_major = props->os_major;
    out_dev->os_minor = props->os_minor;
    out_dev->vram_bytes = props->vram_bytes;
    out_dev->uma_carveout_bytes = props->uma_carveout_bytes;
    out_dev->l2_bytes = props->l2_bytes;
    out_dev->mem_bw_gbps_x10 = props->mem_bw_gbps_x10;

    uint64_t rflags = 0u;
    if (props->is_uma != 0u || props->uma_carveout_bytes > 0u) {
        rflags |= LMF_DEV_FLAG_UNIFIED_MEMORY;
    }
    if (props->p2p_same_host != 0u) {
        rflags |= LMF_DEV_FLAG_P2P_SAME_HOST;
    }
    if (props->graphs_supported != 0u) {
        rflags |= LMF_DEV_FLAG_GRAPHS_SUPPORTED;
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

/*
 * Return effective GPU memory budget in bytes, capping UMA SKUs by their
 * probed uma_carveout_bytes when present.
 */
static inline uint64_t lmf_hip_effective_vram_budget(const LmfDeviceCaps *dev) {
    if (dev == NULL) {
        return 0u;
    }
    if ((dev->runtime_flags & LMF_DEV_FLAG_UNIFIED_MEMORY) != 0u && dev->uma_carveout_bytes > 0u) {
        if (dev->vram_bytes == 0u || dev->uma_carveout_bytes < dev->vram_bytes) {
            return dev->uma_carveout_bytes;
        }
    }
    return dev->vram_bytes;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_HIP_CAPS_H */
