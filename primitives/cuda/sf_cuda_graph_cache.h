/*
 * sf_cuda_graph_cache.h — Strictly opt-in shape-keyed CUDA Graph executive cache.
 *
 * Properties:
 *   - Fixed-capacity LRU table keyed by (step_kind, m_bucket, kv_bucket, flags).
 *   - Zero heap allocations on lookup, hit, miss, or LRU eviction.
 *   - Backend-injected instantiate/launch/destroy callbacks (100% CPU unit-testable).
 */
#ifndef SF_CUDA_GRAPH_CACHE_H
#define SF_CUDA_GRAPH_CACHE_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_CUDA_GRAPH_CACHE_MAX_CAP 64u

typedef struct SfCudaGraphKey {
    uint32_t step_kind;
    uint32_t m_bucket;
    uint32_t kv_bucket;
    uint32_t flags;
} SfCudaGraphKey;

SF_STATIC_ASSERT(sizeof(SfCudaGraphKey) == 16u, "SfCudaGraphKey size");

typedef SfStatus (*SfCudaGraphInstantiateFn)(
    const SfCudaGraphKey *key,
    void *stream,
    void **out_exec,
    void *user_ctx
);
typedef SfStatus (*SfCudaGraphLaunchFn)(
    void *exec,
    void *stream,
    void *user_ctx
);
typedef void (*SfCudaGraphDestroyFn)(
    void *exec,
    void *user_ctx
);

typedef struct SfCudaGraphOps {
    SfCudaGraphInstantiateFn instantiate;
    SfCudaGraphLaunchFn      launch;
    SfCudaGraphDestroyFn     destroy;
    void                    *user_ctx;
} SfCudaGraphOps;

typedef struct SfCudaGraphSlot {
    SfCudaGraphKey key;
    void          *exec;
    uint64_t       last_used_tick;
    uint32_t       occupied;
    uint32_t       _pad0;
} SfCudaGraphSlot;

typedef struct SfCudaGraphCache {
    SfCudaGraphOps  ops;
    uint32_t        capacity;
    uint32_t        count;
    uint64_t        clock_tick;
    uint64_t        hits;
    uint64_t        misses;
    uint64_t        evictions;
    SfCudaGraphSlot slots[SF_CUDA_GRAPH_CACHE_MAX_CAP];
} SfCudaGraphCache;

static inline int sf_cuda_graph_key_eq(const SfCudaGraphKey *a, const SfCudaGraphKey *b) {
    return a->step_kind == b->step_kind
        && a->m_bucket == b->m_bucket
        && a->kv_bucket == b->kv_bucket
        && a->flags == b->flags;
}

static inline SfStatus sf_cuda_graph_cache_init(
    SfCudaGraphCache *cache,
    uint32_t capacity,
    const SfCudaGraphOps *ops
) {
    if (cache == NULL || ops == NULL || ops->instantiate == NULL || ops->launch == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (capacity == 0u || capacity > SF_CUDA_GRAPH_CACHE_MAX_CAP) {
        return SF_ERR_INVALID_ARG;
    }
    memset(cache, 0, sizeof(*cache));
    cache->ops = *ops;
    cache->capacity = capacity;
    return SF_OK;
}

static inline void sf_cuda_graph_cache_clear(SfCudaGraphCache *cache) {
    if (cache == NULL) {
        return;
    }
    for (uint32_t i = 0u; i < cache->capacity; ++i) {
        if (cache->slots[i].occupied != 0u) {
            if (cache->ops.destroy != NULL) {
                cache->ops.destroy(cache->slots[i].exec, cache->ops.user_ctx);
            }
            memset(&cache->slots[i], 0, sizeof(cache->slots[i]));
        }
    }
    cache->count = 0u;
}

static inline void sf_cuda_graph_cache_destroy(SfCudaGraphCache *cache) {
    if (cache == NULL) {
        return;
    }
    sf_cuda_graph_cache_clear(cache);
    memset(cache, 0, sizeof(*cache));
}

static inline void *sf_cuda_graph_cache_lookup(
    SfCudaGraphCache *cache,
    const SfCudaGraphKey *key
) {
    if (cache == NULL || key == NULL) {
        return NULL;
    }
    for (uint32_t i = 0u; i < cache->capacity; ++i) {
        if (cache->slots[i].occupied != 0u && sf_cuda_graph_key_eq(&cache->slots[i].key, key)) {
            cache->clock_tick += 1u;
            cache->slots[i].last_used_tick = cache->clock_tick;
            cache->hits += 1u;
            return cache->slots[i].exec;
        }
    }
    return NULL;
}

static inline SfStatus sf_cuda_graph_cache_get_or_instantiate(
    SfCudaGraphCache *cache,
    const SfCudaGraphKey *key,
    void *stream,
    void **out_exec
) {
    if (cache == NULL || key == NULL || out_exec == NULL || cache->ops.instantiate == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    *out_exec = NULL;

    void *existing = sf_cuda_graph_cache_lookup(cache, key);
    if (existing != NULL) {
        *out_exec = existing;
        return SF_OK;
    }

    cache->misses += 1u;
    void *new_exec = NULL;
    SfStatus st = cache->ops.instantiate(key, stream, &new_exec, cache->ops.user_ctx);
    if (st != SF_OK) {
        return st;
    }

    uint32_t target = cache->capacity;
    for (uint32_t i = 0u; i < cache->capacity; ++i) {
        if (cache->slots[i].occupied == 0u) {
            target = i;
            break;
        }
    }

    if (target == cache->capacity) {
        uint32_t victim = 0u;
        uint64_t oldest = cache->slots[0].last_used_tick;
        for (uint32_t i = 1u; i < cache->capacity; ++i) {
            if (cache->slots[i].last_used_tick < oldest) {
                oldest = cache->slots[i].last_used_tick;
                victim = i;
            }
        }
        if (cache->ops.destroy != NULL) {
            cache->ops.destroy(cache->slots[victim].exec, cache->ops.user_ctx);
        }
        cache->evictions += 1u;
        target = victim;
    } else {
        cache->count += 1u;
    }

    cache->clock_tick += 1u;
    cache->slots[target].key = *key;
    cache->slots[target].exec = new_exec;
    cache->slots[target].last_used_tick = cache->clock_tick;
    cache->slots[target].occupied = 1u;
    cache->slots[target]._pad0 = 0u;

    *out_exec = new_exec;
    return SF_OK;
}

static inline SfStatus sf_cuda_graph_cache_launch(
    SfCudaGraphCache *cache,
    const SfCudaGraphKey *key,
    void *stream
) {
    void *exec = NULL;
    SfStatus st = sf_cuda_graph_cache_get_or_instantiate(cache, key, stream, &exec);
    if (st != SF_OK) {
        return st;
    }
    return cache->ops.launch(exec, stream, cache->ops.user_ctx);
}

#ifdef __cplusplus
}
#endif

#endif /* SF_CUDA_GRAPH_CACHE_H */
