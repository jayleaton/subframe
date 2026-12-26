/*
 * sf_metal_caps.h — Strictly opt-in Apple Silicon Metal ISA & device capability mapper.
 *
 * Properties:
 *   - Pure C11 / C++17 core logic testable on Linux/macOS CPU with zero ObjC/SDK deps.
 *   - Maps apple7 (g13), apple8 (g14), apple9 (g15/g16), and apple10 (g17+) to
 *     SfIsaCaps / SfDeviceCaps.
 *   - Computes safe unified-memory working-set budgets to prevent macOS page-out stalls.
 *   - Gates tensor-unit fast paths on BOTH SF_ISA_FEAT_METAL_TENSOR_UNIT and runtime
 *     SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED.
 */
#ifndef SF_METAL_CAPS_H
#define SF_METAL_CAPS_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_METAL_MIN_OS_RESERVE_BYTES (2ull * 1024ull * 1024ull * 1024ull) /* 2 GiB */

enum SfMetalGpuFamily {
    SF_METAL_FAMILY_APPLE7  = 7u,
    SF_METAL_FAMILY_APPLE8  = 8u,
    SF_METAL_FAMILY_APPLE9  = 9u,
    SF_METAL_FAMILY_APPLE10 = 10u
};

typedef struct SfMetalRawDeviceProps {
    uint32_t    device_index;
    uint32_t    apple_family;                 /* enum SfMetalGpuFamily */
    uint32_t    gpu_gen_override;             /* 0 = infer from family (e.g. 15/16/17) */
    uint32_t    gpu_core_count;
    uint32_t    os_major;                     /* e.g. macOS 15 or 26 */
    uint32_t    os_minor;
    uint32_t    metal4_queues;                /* non-zero if Metal 4 command queues available */
    uint32_t    ane_available;                /* non-zero if neural engine available */
    uint32_t    tensor_layout_verified;       /* non-zero ONLY after load-time probe passes */
    uint32_t    _pad0;
    uint64_t    recommended_max_working_set;  /* MTLDevice.recommendedMaxWorkingSetSize */
    uint64_t    total_system_ram_bytes;       /* physical unified RAM */
    uint64_t    os_reserve_bytes;             /* 0 = default reserve policy */
    uint64_t    slc_bytes;                    /* system-level cache size if known */
    uint64_t    mem_bw_gbps_x10;
    const char *device_name;                  /* optional NUL-terminated label (logs only) */
} SfMetalRawDeviceProps;

static inline SfStatus sf_metal_fill_isa_caps(
    uint32_t apple_family,
    uint32_t gpu_gen_override,
    SfIsaCaps *out_isa
) {
    if (out_isa == NULL) {
        return SF_ERR_INVALID_ARG;
    }

    uint32_t default_gen = 0u;
    uint64_t feats = 0u;

    switch (apple_family) {
        case SF_METAL_FAMILY_APPLE7:
            default_gen = 13u;
            feats = SF_ISA_FEAT_FP16_MMA | SF_ISA_FEAT_INT8_WMMA;
            break;
        case SF_METAL_FAMILY_APPLE8:
            default_gen = 14u;
            feats = SF_ISA_FEAT_FP16_MMA | SF_ISA_FEAT_BF16_MMA | SF_ISA_FEAT_INT8_WMMA;
            break;
        case SF_METAL_FAMILY_APPLE9:
            default_gen = 16u;
            feats = SF_ISA_FEAT_FP16_MMA
                | SF_ISA_FEAT_BF16_MMA
                | SF_ISA_FEAT_INT8_WMMA
                | SF_ISA_FEAT_ASYNC_COPY;
            break;
        case SF_METAL_FAMILY_APPLE10:
            default_gen = 17u;
            feats = SF_ISA_FEAT_FP16_MMA
                | SF_ISA_FEAT_BF16_MMA
                | SF_ISA_FEAT_FP8_MMA
                | SF_ISA_FEAT_INT8_WMMA
                | SF_ISA_FEAT_ASYNC_COPY
                | SF_ISA_FEAT_METAL_TENSOR_UNIT;
            break;
        default:
            return SF_ERR_INVALID_ARG;
    }

    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps);
    out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = SF_BACKEND_METAL;
    out_isa->arch_id = (gpu_gen_override != 0u) ? gpu_gen_override : default_gen;
    out_isa->arch_variant = 0u;
    out_isa->wave_size = 32u;
    out_isa->feature_flags = feats;
    return SF_OK;
}

/*
 * Compute safe unified-memory working-set budget in bytes:
 *   - Keeps at least `os_reserve_bytes` (or default max(2 GiB, 12.5% of RAM)) for macOS.
 *   - Never exceeds `recommended_max_working_set` when reported (> 0).
 */
static inline uint64_t sf_metal_working_set_budget_bytes(
    uint64_t recommended_max_working_set,
    uint64_t total_system_ram_bytes,
    uint64_t os_reserve_bytes
) {
    uint64_t reserve = os_reserve_bytes;
    if (reserve == 0u && total_system_ram_bytes > 0u) {
        uint64_t eighth = total_system_ram_bytes >> 3u;
        reserve = (eighth > SF_METAL_MIN_OS_RESERVE_BYTES)
            ? eighth
            : SF_METAL_MIN_OS_RESERVE_BYTES;
    }

    uint64_t ram_cap = 0u;
    if (total_system_ram_bytes > reserve) {
        ram_cap = total_system_ram_bytes - reserve;
    }

    if (recommended_max_working_set == 0u) {
        return ram_cap;
    }
    if (total_system_ram_bytes == 0u) {
        return recommended_max_working_set;
    }
    return (recommended_max_working_set < ram_cap) ? recommended_max_working_set : ram_cap;
}

static inline SfStatus sf_metal_fill_device_caps(
    const SfMetalRawDeviceProps *props,
    SfDeviceCaps *out_dev
) {
    if (props == NULL || out_dev == NULL) {
        return SF_ERR_INVALID_ARG;
    }

    uint64_t budget = sf_metal_working_set_budget_bytes(
        props->recommended_max_working_set,
        props->total_system_ram_bytes,
        props->os_reserve_bytes
    );

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps);
    out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = props->device_index;
    out_dev->sm_or_cu_count = props->gpu_core_count;
    out_dev->os_major = props->os_major;
    out_dev->os_minor = props->os_minor;
    out_dev->vram_bytes = budget;
    out_dev->uma_carveout_bytes = props->recommended_max_working_set;
    out_dev->l2_bytes = props->slc_bytes;
    out_dev->mem_bw_gbps_x10 = props->mem_bw_gbps_x10;

    uint64_t rflags = SF_DEV_FLAG_UNIFIED_MEMORY;
    if (props->metal4_queues != 0u || props->os_major >= 26u) {
        rflags |= SF_DEV_FLAG_METAL4_QUEUES | SF_DEV_FLAG_GRAPHS_SUPPORTED;
    } else if (props->os_major >= 15u) {
        rflags |= SF_DEV_FLAG_GRAPHS_SUPPORTED;
    }
    if (props->ane_available != 0u) {
        rflags |= SF_DEV_FLAG_ANE_AVAILABLE;
    }
    if (props->tensor_layout_verified != 0u) {
        rflags |= SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED;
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
    return SF_OK;
}

static inline int sf_metal_can_use_tensor_unit(
    const SfIsaCaps *isa,
    const SfDeviceCaps *dev
) {
    if (isa == NULL || dev == NULL || isa->backend_kind != SF_BACKEND_METAL) {
        return 0;
    }
    return ((isa->feature_flags & SF_ISA_FEAT_METAL_TENSOR_UNIT) != 0u)
        && ((dev->runtime_flags & SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED) != 0u);
}

#if defined(__APPLE__) && defined(__OBJC__)
SfStatus sf_metal_probe_default_device(
    uint32_t tensor_layout_verified,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* SF_METAL_CAPS_H */
