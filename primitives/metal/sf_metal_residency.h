/*
 * sf_metal_residency.h — Strictly opt-in fixed-capacity Metal residency-set tracker
 * and wired-buffer pinning helper.
 *
 * Properties:
 *   - Zero heap allocations; tracks up to SF_METAL_RESIDENCY_MAX_BUFFERS handles.
 *   - Enforces a unified-memory budget ceiling to avoid macOS page-out stalls.
 *   - Backend-injected pin/unpin callbacks (100% CPU unit-testable).
 */
#ifndef SF_METAL_RESIDENCY_H
#define SF_METAL_RESIDENCY_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_METAL_RESIDENCY_MAX_BUFFERS 128u

typedef SfStatus (*SfMetalPinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);
typedef void     (*SfMetalUnpinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);

typedef struct SfMetalResidencyOps {
    SfMetalPinFn   pin;
    SfMetalUnpinFn unpin;
    void          *user_ctx;
} SfMetalResidencyOps;

typedef struct SfMetalResidencyEntry {
    void    *handle;
    uint64_t bytes;
    uint32_t active;
    uint32_t _pad0;
} SfMetalResidencyEntry;

typedef struct SfMetalResidencySet {
    SfMetalResidencyOps   ops;
    uint64_t              budget_bytes;
    uint64_t              wired_bytes;
    uint32_t              capacity;
    uint32_t              count;
    SfMetalResidencyEntry entries[SF_METAL_RESIDENCY_MAX_BUFFERS];
} SfMetalResidencySet;

static inline SfStatus sf_metal_residency_init(
    SfMetalResidencySet *set,
    uint64_t budget_bytes,
    uint32_t capacity,
    const SfMetalResidencyOps *opt_ops
) {
    if (set == NULL || budget_bytes == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t cap = (capacity == 0u) ? SF_METAL_RESIDENCY_MAX_BUFFERS : capacity;
    if (cap > SF_METAL_RESIDENCY_MAX_BUFFERS) {
        return SF_ERR_INVALID_ARG;
    }
    memset(set, 0, sizeof(*set));
    set->budget_bytes = budget_bytes;
    set->capacity = cap;
    if (opt_ops != NULL) {
        set->ops = *opt_ops;
    }
    return SF_OK;
}

static inline int sf_metal_residency_contains(const SfMetalResidencySet *set, const void *handle) {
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

static inline SfStatus sf_metal_residency_pin(
    SfMetalResidencySet *set,
    void *buffer_handle,
    uint64_t bytes
) {
    if (set == NULL || buffer_handle == NULL || bytes == 0u) {
        return SF_ERR_INVALID_ARG;
    }

    uint32_t free_idx = set->capacity;
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u) {
            if (set->entries[i].handle == buffer_handle) {
                /* Already pinned: idempotent success if size matches. */
                return (set->entries[i].bytes == bytes) ? SF_OK : SF_ERR_INVALID_ARG;
            }
        } else if (free_idx == set->capacity) {
            free_idx = i;
        }
    }

    if (free_idx == set->capacity) {
        return SF_ERR_NO_FREE_SLOTS;
    }
    if (bytes > set->budget_bytes - set->wired_bytes) {
        return SF_ERR_OUT_OF_MEMORY;
    }

    if (set->ops.pin != NULL) {
        SfStatus st = set->ops.pin(buffer_handle, bytes, set->ops.user_ctx);
        if (st != SF_OK) {
            return st;
        }
    }

    set->entries[free_idx].handle = buffer_handle;
    set->entries[free_idx].bytes = bytes;
    set->entries[free_idx].active = 1u;
    set->entries[free_idx]._pad0 = 0u;
    set->wired_bytes += bytes;
    set->count += 1u;
    return SF_OK;
}

static inline SfStatus sf_metal_residency_unpin(
    SfMetalResidencySet *set,
    void *buffer_handle
) {
    if (set == NULL || buffer_handle == NULL) {
        return SF_ERR_INVALID_ARG;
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
            return SF_OK;
        }
    }
    return SF_ERR_INVALID_SLOT;
}

static inline void sf_metal_residency_unpin_all(SfMetalResidencySet *set) {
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

static inline uint64_t sf_metal_residency_remaining_bytes(const SfMetalResidencySet *set) {
    if (set == NULL || set->wired_bytes > set->budget_bytes) {
        return 0u;
    }
    return set->budget_bytes - set->wired_bytes;
}

#ifdef __cplusplus
}
#endif

#endif /* SF_METAL_RESIDENCY_H */
