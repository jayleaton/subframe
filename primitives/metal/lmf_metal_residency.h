/*
 * lmf_metal_residency.h — Strictly opt-in fixed-capacity Metal residency-set tracker
 * and wired-buffer pinning helper.
 *
 * Properties:
 *   - Zero heap allocations; tracks up to LMF_METAL_RESIDENCY_MAX_BUFFERS handles.
 *   - Enforces a unified-memory budget ceiling to avoid macOS page-out stalls.
 *   - Backend-injected pin/unpin callbacks (100% CPU unit-testable).
 */
#ifndef LMF_METAL_RESIDENCY_H
#define LMF_METAL_RESIDENCY_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_METAL_RESIDENCY_MAX_BUFFERS 128u

typedef LmfStatus (*LmfMetalPinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);
typedef void     (*LmfMetalUnpinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);

typedef struct LmfMetalResidencyOps {
    LmfMetalPinFn   pin;
    LmfMetalUnpinFn unpin;
    void          *user_ctx;
} LmfMetalResidencyOps;

typedef struct LmfMetalResidencyEntry {
    void    *handle;
    uint64_t bytes;
    uint32_t active;
    uint32_t _pad0;
} LmfMetalResidencyEntry;

typedef struct LmfMetalResidencySet {
    LmfMetalResidencyOps   ops;
    uint64_t              budget_bytes;
    uint64_t              wired_bytes;
    uint32_t              capacity;
    uint32_t              count;
    LmfMetalResidencyEntry entries[LMF_METAL_RESIDENCY_MAX_BUFFERS];
} LmfMetalResidencySet;

static inline LmfStatus lmf_metal_residency_init(
    LmfMetalResidencySet *set,
    uint64_t budget_bytes,
    uint32_t capacity,
    const LmfMetalResidencyOps *opt_ops
) {
    if (set == NULL || budget_bytes == 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    uint32_t cap = (capacity == 0u) ? LMF_METAL_RESIDENCY_MAX_BUFFERS : capacity;
    if (cap > LMF_METAL_RESIDENCY_MAX_BUFFERS) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(set, 0, sizeof(*set));
    set->budget_bytes = budget_bytes;
    set->capacity = cap;
    if (opt_ops != NULL) {
        set->ops = *opt_ops;
    }
    return LMF_OK;
}

static inline int lmf_metal_residency_contains(const LmfMetalResidencySet *set, const void *handle) {
    if (set == NULL || handle == NULL) {
        return 0;
    }
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u && set->entries[i].handle == handle) {
            return 1;
        }
    }
    return 0;
}

static inline LmfStatus lmf_metal_residency_pin(
    LmfMetalResidencySet *set,
    void *buffer_handle,
    uint64_t bytes
) {
    if (set == NULL || buffer_handle == NULL || bytes == 0u) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t free_idx = set->capacity;
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u) {
            if (set->entries[i].handle == buffer_handle) {
                /* Already pinned: idempotent success if size matches. */
                return (set->entries[i].bytes == bytes) ? LMF_OK : LMF_ERR_INVALID_ARG;
            }
        } else if (free_idx == set->capacity) {
            free_idx = i;
        }
    }

    if (free_idx == set->capacity) {
        return LMF_ERR_NO_FREE_SLOTS;
    }
    if (bytes > set->budget_bytes - set->wired_bytes) {
        return LMF_ERR_OUT_OF_MEMORY;
    }

    if (set->ops.pin != NULL) {
        LmfStatus st = set->ops.pin(buffer_handle, bytes, set->ops.user_ctx);
        if (st != LMF_OK) {
            return st;
        }
    }

    set->entries[free_idx].handle = buffer_handle;
    set->entries[free_idx].bytes = bytes;
    set->entries[free_idx].active = 1u;
    set->entries[free_idx]._pad0 = 0u;
    set->wired_bytes += bytes;
    set->count += 1u;
    return LMF_OK;
}

static inline LmfStatus lmf_metal_residency_unpin(
    LmfMetalResidencySet *set,
    void *buffer_handle
) {
    if (set == NULL || buffer_handle == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u && set->entries[i].handle == buffer_handle) {
            uint64_t bytes = set->entries[i].bytes;
            if (set->ops.unpin != NULL) {
                set->ops.unpin(buffer_handle, bytes, set->ops.user_ctx);
            }
            set->wired_bytes -= bytes;
            set->count -= 1u;
            memset(&set->entries[i], 0, sizeof(set->entries[i]));
            return LMF_OK;
        }
    }
    return LMF_ERR_INVALID_SLOT;
}

static inline void lmf_metal_residency_unpin_all(LmfMetalResidencySet *set) {
    if (set == NULL) {
        return;
    }
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u) {
            if (set->ops.unpin != NULL) {
                set->ops.unpin(set->entries[i].handle, set->entries[i].bytes, set->ops.user_ctx);
            }
            memset(&set->entries[i], 0, sizeof(set->entries[i]));
        }
    }
    set->wired_bytes = 0u;
    set->count = 0u;
}

static inline uint64_t lmf_metal_residency_remaining_bytes(const LmfMetalResidencySet *set) {
    if (set == NULL || set->wired_bytes > set->budget_bytes) {
        return 0u;
    }
    return set->budget_bytes - set->wired_bytes;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_METAL_RESIDENCY_H */
