/*
 * lmf_cuda_graph_cache.h — Strictly opt-in shape-keyed CUDA Graph executive cache.
 *
 * Properties:
 *   - Fixed-capacity LRU table keyed by (step_kind, m_bucket, kv_bucket, flags).
 *   - Zero heap allocations on lookup, hit, miss, or LRU eviction.
 *   - Backend-injected instantiate/launch/destroy callbacks (100% CPU unit-testable).
 */
#ifndef LMF_CUDA_GRAPH_CACHE_H
#define LMF_CUDA_GRAPH_CACHE_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_CUDA_GRAPH_CACHE_MAX_CAP 64u

typedef struct LmfCudaGraphKey {
    uint32_t step_kind;
    uint32_t m_bucket;
    uint32_t kv_bucket;
    uint32_t flags;
} LmfCudaGraphKey;

LMF_STATIC_ASSERT(sizeof(LmfCudaGraphKey) == 16u, "LmfCudaGraphKey size");

typedef LmfStatus (*LmfCudaGraphInstantiateFn)(
    const LmfCudaGraphKey *key,
    void *stream,
    void **out_exec,
    void *user_ctx
);
typedef LmfStatus (*LmfCudaGraphLaunchFn)(
    void *exec,
    void *stream,
    void *user_ctx
);
typedef void (*LmfCudaGraphDestroyFn)(
    void *exec,
    void *user_ctx
);

typedef struct LmfCudaGraphOps {
    LmfCudaGraphInstantiateFn instantiate;
    LmfCudaGraphLaunchFn      launch;
    LmfCudaGraphDestroyFn     destroy;
    void                    *user_ctx;
} LmfCudaGraphOps;

typedef struct LmfCudaGraphSlot {
    LmfCudaGraphKey key;
    void          *exec;
    uint64_t       last_used_tick;
    uint32_t       occupied;
    uint32_t       _pad0;
} LmfCudaGraphSlot;

typedef struct LmfCudaGraphCache {
    LmfCudaGraphOps  ops;
    uint32_t        capacity;
    uint32_t        count;
    uint64_t        clock_tick;
    uint64_t        hits;
    uint64_t        misses;
    uint64_t        evictions;
    LmfCudaGraphSlot slots[LMF_CUDA_GRAPH_CACHE_MAX_CAP];
} LmfCudaGraphCache;

static inline int lmf_cuda_graph_key_eq(const LmfCudaGraphKey *a, const LmfCudaGraphKey *b) {
    return a->step_kind == b->step_kind
        && a->m_bucket == b->m_bucket
        && a->kv_bucket == b->kv_bucket
        && a->flags == b->flags;
}

static inline LmfStatus lmf_cuda_graph_cache_init(
    LmfCudaGraphCache *cache,
    uint32_t capacity,
    const LmfCudaGraphOps *ops
) {
    if (cache == NULL || ops == NULL || ops->instantiate == NULL || ops->launch == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (capacity == 0u || capacity > LMF_CUDA_GRAPH_CACHE_MAX_CAP) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(cache, 0, sizeof(*cache));
    cache->ops = *ops;
    cache->capacity = capacity;
    return LMF_OK;
}

static inline void lmf_cuda_graph_cache_clear(LmfCudaGraphCache *cache) {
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

static inline void lmf_cuda_graph_cache_destroy(LmfCudaGraphCache *cache) {
    if (cache == NULL) {
        return;
    }
    lmf_cuda_graph_cache_clear(cache);
    memset(cache, 0, sizeof(*cache));
}

static inline void *lmf_cuda_graph_cache_lookup(
    LmfCudaGraphCache *cache,
    const LmfCudaGraphKey *key
) {
    if (cache == NULL || key == NULL) {
        return NULL;
    }
    for (uint32_t i = 0u; i < cache->capacity; ++i) {
        if (cache->slots[i].occupied != 0u && lmf_cuda_graph_key_eq(&cache->slots[i].key, key)) {
            cache->clock_tick += 1u;
            cache->slots[i].last_used_tick = cache->clock_tick;
            cache->hits += 1u;
            return cache->slots[i].exec;
        }
    }
    return NULL;
}

static inline LmfStatus lmf_cuda_graph_cache_get_or_instantiate(
    LmfCudaGraphCache *cache,
    const LmfCudaGraphKey *key,
    void *stream,
    void **out_exec
) {
    if (cache == NULL || key == NULL || out_exec == NULL || cache->ops.instantiate == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    *out_exec = NULL;

    void *existing = lmf_cuda_graph_cache_lookup(cache, key);
    if (existing != NULL) {
        *out_exec = existing;
        return LMF_OK;
    }

    cache->misses += 1u;
    void *new_exec = NULL;
    LmfStatus st = cache->ops.instantiate(key, stream, &new_exec, cache->ops.user_ctx);
    if (st != LMF_OK) {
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
    return LMF_OK;
}

static inline LmfStatus lmf_cuda_graph_cache_launch(
    LmfCudaGraphCache *cache,
    const LmfCudaGraphKey *key,
    void *stream
) {
    void *exec = NULL;
    LmfStatus st = lmf_cuda_graph_cache_get_or_instantiate(cache, key, stream, &exec);
    if (st != LMF_OK) {
        return st;
    }
    return cache->ops.launch(exec, stream, cache->ops.user_ctx);
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_CUDA_GRAPH_CACHE_H */
