/*
 * sf_hip_frame_graphs.h — Strictly opt-in HIP FrameGraphs / graph capture cache.
 *
 * Properties:
 *   - Fixed-capacity LRU table keyed by (step_kind, m_bucket, kv_bucket, flags).
 *   - Zero heap allocations on lookup, capture-insert, hit, or eviction.
 *   - Backend-injected capture/launch/destroy callbacks (100% CPU unit-testable).
 */
#ifndef SF_HIP_FRAME_GRAPHS_H
#define SF_HIP_FRAME_GRAPHS_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_HIP_FRAME_GRAPH_MAX_CAP 256u

typedef struct SfHipGraphKey {
    uint32_t step_kind;
    uint32_t m_bucket;
    uint32_t kv_bucket;
    uint32_t flags;
} SfHipGraphKey;

SF_STATIC_ASSERT(sizeof(SfHipGraphKey) == 16u, "SfHipGraphKey size");

typedef SfStatus (*SfHipGraphCaptureFn)(
    const SfHipGraphKey *key,
    void *stream,
    void **out_exec,
    void *user_ctx
);
typedef SfStatus (*SfHipGraphLaunchFn)(
    void *exec,
    void *stream,
    void *user_ctx
);
typedef void (*SfHipGraphDestroyFn)(
    void *exec,
    void *user_ctx
);

typedef struct SfHipGraphOps {
    SfHipGraphCaptureFn capture;
    SfHipGraphLaunchFn  launch;
    SfHipGraphDestroyFn destroy;
    void               *user_ctx;
} SfHipGraphOps;

typedef struct SfHipGraphSlot {
    SfHipGraphKey key;
    void         *exec;
    uint64_t      last_used_tick;
    uint32_t      occupied;
    uint32_t      _pad0;
} SfHipGraphSlot;

typedef struct SfHipFrameGraphCache {
    SfHipGraphOps   ops;
    uint32_t        capacity;
    uint32_t        count;
    uint64_t        clock_tick;
    uint64_t        hits;
    uint64_t        misses;
    uint64_t        evictions;
    SfHipGraphSlot *slot_storage; /* NULL => inline `slots`; non-NULL => caller-supplied backing array */
    SfHipGraphSlot  slots[SF_HIP_FRAME_GRAPH_MAX_CAP];
} SfHipFrameGraphCache;

static inline SfHipGraphSlot *sf_hip_frame_graphs_slots_(SfHipFrameGraphCache *cache) {
    return (cache->slot_storage != NULL) ? cache->slot_storage : cache->slots;
}

static inline int sf_hip_graph_key_eq(const SfHipGraphKey *a, const SfHipGraphKey *b) {
    return a->step_kind == b->step_kind
        && a->m_bucket == b->m_bucket
        && a->kv_bucket == b->kv_bucket
        && a->flags == b->flags;
}

static inline SfStatus sf_hip_frame_graphs_init(
    SfHipFrameGraphCache *cache,
    uint32_t capacity,
    const SfHipGraphOps *ops
) {
    if (cache == NULL || ops == NULL || ops->capture == NULL || ops->launch == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (capacity == 0u || capacity > SF_HIP_FRAME_GRAPH_MAX_CAP) {
        return SF_ERR_INVALID_ARG;
    }
    memset(cache, 0, sizeof(*cache));
    cache->ops = *ops;
    cache->capacity = capacity;
    /* Keep slot_storage NULL so inline caches remain trivially relocatable on copy/move. */
    return SF_OK;
}

/*
 * Initialize with caller-supplied backing storage of arbitrary `capacity` (>= 1),
 * enabling >SF_HIP_FRAME_GRAPH_MAX_CAP entries with zero internal heap allocations.
 * `external_slots` must outlive the cache (or until sf_hip_frame_graphs_destroy()).
 */
static inline SfStatus sf_hip_frame_graphs_init_with_storage(
    SfHipFrameGraphCache *cache,
    SfHipGraphSlot *external_slots,
    uint32_t capacity,
    const SfHipGraphOps *ops
) {
    if (cache == NULL || external_slots == NULL || capacity == 0u
        || ops == NULL || ops->capture == NULL || ops->launch == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    memset(cache, 0, sizeof(*cache));
    memset(external_slots, 0, (size_t)capacity * sizeof(SfHipGraphSlot));
    cache->ops = *ops;
    cache->capacity = capacity;
    cache->slot_storage = external_slots;
    return SF_OK;
}

static inline void sf_hip_frame_graphs_clear(SfHipFrameGraphCache *cache) {
    if (cache == NULL) {
        return;
    }
    SfHipGraphSlot *slots = sf_hip_frame_graphs_slots_(cache);
    uint32_t limit = (cache->count <= cache->capacity) ? cache->count : cache->capacity;
    for (uint32_t i = 0u; i < limit; ++i) {
        if (slots[i].occupied != 0u) {
            if (cache->ops.destroy != NULL) {
                cache->ops.destroy(slots[i].exec, cache->ops.user_ctx);
            }
            memset(&slots[i], 0, sizeof(slots[i]));
        }
    }
    cache->count = 0u;
}

static inline void sf_hip_frame_graphs_destroy(SfHipFrameGraphCache *cache) {
    if (cache == NULL) {
        return;
    }
    sf_hip_frame_graphs_clear(cache);
    memset(cache, 0, sizeof(*cache));
}

static inline void *sf_hip_frame_graphs_lookup(
    SfHipFrameGraphCache *cache,
    const SfHipGraphKey *key
) {
    if (cache == NULL || key == NULL) {
        return NULL;
    }
    SfHipGraphSlot *slots = sf_hip_frame_graphs_slots_(cache);
    uint32_t limit = (cache->count <= cache->capacity) ? cache->count : cache->capacity;
    for (uint32_t i = 0u; i < limit; ++i) {
        if (slots[i].occupied != 0u && sf_hip_graph_key_eq(&slots[i].key, key)) {
            cache->clock_tick += 1u;
            slots[i].last_used_tick = cache->clock_tick;
            cache->hits += 1u;
            return slots[i].exec;
        }
    }
    return NULL;
}

static inline SfStatus sf_hip_frame_graphs_get_or_capture(
    SfHipFrameGraphCache *cache,
    const SfHipGraphKey *key,
    void *stream,
    void **out_exec
) {
    if (cache == NULL || key == NULL || out_exec == NULL || cache->ops.capture == NULL
        || cache->capacity == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    *out_exec = NULL;

    void *existing = sf_hip_frame_graphs_lookup(cache, key);
    if (existing != NULL) {
        *out_exec = existing;
        return SF_OK;
    }

    cache->misses += 1u;
    void *new_exec = NULL;
    SfStatus st = cache->ops.capture(key, stream, &new_exec, cache->ops.user_ctx);
    if (st != SF_OK) {
        return st;
    }

    SfHipGraphSlot *slots = sf_hip_frame_graphs_slots_(cache);
    uint32_t target = cache->capacity;
    if (cache->count < cache->capacity && slots[cache->count].occupied == 0u) {
        target = cache->count;
    } else {
        for (uint32_t i = 0u; i < cache->capacity; ++i) {
            if (slots[i].occupied == 0u) {
                target = i;
                break;
            }
        }
    }

    if (target == cache->capacity) {
        uint32_t victim = 0u;
        uint64_t oldest = slots[0].last_used_tick;
        for (uint32_t i = 1u; i < cache->capacity; ++i) {
            if (slots[i].last_used_tick < oldest) {
                oldest = slots[i].last_used_tick;
                victim = i;
            }
        }
        if (cache->ops.destroy != NULL) {
            cache->ops.destroy(slots[victim].exec, cache->ops.user_ctx);
        }
        cache->evictions += 1u;
        target = victim;
    } else {
        cache->count += 1u;
    }

    cache->clock_tick += 1u;
    slots[target].key = *key;
    slots[target].exec = new_exec;
    slots[target].last_used_tick = cache->clock_tick;
    slots[target].occupied = 1u;
    slots[target]._pad0 = 0u;

    *out_exec = new_exec;
    return SF_OK;
}

static inline SfStatus sf_hip_frame_graphs_launch(
    SfHipFrameGraphCache *cache,
    const SfHipGraphKey *key,
    void *stream
) {
    void *exec = NULL;
    SfStatus st = sf_hip_frame_graphs_get_or_capture(cache, key, stream, &exec);
    if (st != SF_OK) {
        return st;
    }
    return cache->ops.launch(exec, stream, cache->ops.user_ctx);
}

#ifdef __cplusplus
}
#endif

#endif /* SF_HIP_FRAME_GRAPHS_H */
