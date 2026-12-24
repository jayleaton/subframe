/*
 * rk_metal_residency.h — Strictly opt-in fixed-capacity Metal residency-set tracker
 * and wired-buffer pinning helper.
 *
 * Properties:
 *   - Zero heap allocations; tracks up to RK_METAL_RESIDENCY_MAX_BUFFERS handles.
 *   - Enforces a unified-memory budget ceiling to avoid macOS page-out stalls.
 *   - Backend-injected pin/unpin callbacks (100% CPU unit-testable).
 */
#ifndef RK_METAL_RESIDENCY_H
#define RK_METAL_RESIDENCY_H

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RK_METAL_RESIDENCY_MAX_BUFFERS 128u

typedef RkStatus (*RkMetalPinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);
typedef void     (*RkMetalUnpinFn)(void *buffer_handle, uint64_t bytes, void *user_ctx);

typedef struct RkMetalResidencyOps {
    RkMetalPinFn   pin;
    RkMetalUnpinFn unpin;
    void          *user_ctx;
} RkMetalResidencyOps;

typedef struct RkMetalResidencyEntry {
    void    *handle;
    uint64_t bytes;
    uint32_t active;
    uint32_t _pad0;
} RkMetalResidencyEntry;

typedef struct RkMetalResidencySet {
    RkMetalResidencyOps   ops;
    uint64_t              budget_bytes;
    uint64_t              wired_bytes;
    uint32_t              capacity;
    uint32_t              count;
    RkMetalResidencyEntry entries[RK_METAL_RESIDENCY_MAX_BUFFERS];
} RkMetalResidencySet;

static inline RkStatus rk_metal_residency_init(
    RkMetalResidencySet *set,
    uint64_t budget_bytes,
    uint32_t capacity,
    const RkMetalResidencyOps *opt_ops
) {
    if (set == NULL || budget_bytes == 0u) {
        return RK_ERR_INVALID_ARG;
    }
    uint32_t cap = (capacity == 0u) ? RK_METAL_RESIDENCY_MAX_BUFFERS : capacity;
    if (cap > RK_METAL_RESIDENCY_MAX_BUFFERS) {
        return RK_ERR_INVALID_ARG;
    }
    memset(set, 0, sizeof(*set));
    set->budget_bytes = budget_bytes;
    set->capacity = cap;
    if (opt_ops != NULL) {
        set->ops = *opt_ops;
    }
    return RK_OK;
}

static inline int rk_metal_residency_contains(const RkMetalResidencySet *set, const void *handle) {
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

static inline RkStatus rk_metal_residency_pin(
    RkMetalResidencySet *set,
    void *buffer_handle,
    uint64_t bytes
) {
    if (set == NULL || buffer_handle == NULL || bytes == 0u) {
        return RK_ERR_INVALID_ARG;
    }

    uint32_t free_idx = set->capacity;
    for (uint32_t i = 0u; i < set->capacity; ++i) {
        if (set->entries[i].active != 0u) {
            if (set->entries[i].handle == buffer_handle) {
                /* Already pinned: idempotent success if size matches. */
                return (set->entries[i].bytes == bytes) ? RK_OK : RK_ERR_INVALID_ARG;
            }
        } else if (free_idx == set->capacity) {
            free_idx = i;
        }
    }

    if (free_idx == set->capacity) {
        return RK_ERR_NO_FREE_SLOTS;
    }
    if (bytes > set->budget_bytes - set->wired_bytes) {
        return RK_ERR_OUT_OF_MEMORY;
    }

    if (set->ops.pin != NULL) {
        RkStatus st = set->ops.pin(buffer_handle, bytes, set->ops.user_ctx);
        if (st != RK_OK) {
            return st;
        }
    }

    set->entries[free_idx].handle = buffer_handle;
    set->entries[free_idx].bytes = bytes;
    set->entries[free_idx].active = 1u;
    set->entries[free_idx]._pad0 = 0u;
    set->wired_bytes += bytes;
    set->count += 1u;
    return RK_OK;
}

static inline RkStatus rk_metal_residency_unpin(
    RkMetalResidencySet *set,
    void *buffer_handle
) {
    if (set == NULL || buffer_handle == NULL) {
        return RK_ERR_INVALID_ARG;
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
            return RK_OK;
        }
    }
    return RK_ERR_INVALID_SLOT;
}

static inline void rk_metal_residency_unpin_all(RkMetalResidencySet *set) {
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

static inline uint64_t rk_metal_residency_remaining_bytes(const RkMetalResidencySet *set) {
    if (set == NULL || set->wired_bytes > set->budget_bytes) {
        return 0u;
    }
    return set->budget_bytes - set->wired_bytes;
}

#ifdef __cplusplus
}
#endif

#endif /* RK_METAL_RESIDENCY_H */
