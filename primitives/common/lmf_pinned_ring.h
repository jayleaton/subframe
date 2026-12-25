/*
 * lmf_pinned_ring.h — Strictly opt-in lock-free SPSC pinned-memory staging ring
 * and contiguous bounce-slot helper for H2D / D2H transfers.
 *
 * Properties:
 *   - Header-only C11 / C++17, zero mandatory hot-path heap allocations.
 *   - Custom allocator hooks (e.g. cudaMallocHost / hipHostMalloc / aligned_alloc).
 *   - Contiguous wrap-around framing so every DMA transfer sees a flat pointer.
 *   - Acquire/release atomic head/tail for lock-free single-producer / single-consumer.
 */
#ifndef LMF_PINNED_RING_H
#define LMF_PINNED_RING_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if !defined(__GNUC__) && !defined(__clang__)
#if !defined(__cplusplus) && defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) \
    && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#define LMF_PINNED_USE_C11_ATOMICS 1
#else
#error "lmf_pinned_ring.h requires compiler atomic builtins or C11 <stdatomic.h>"
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_PINNED_RING_DEFAULT_CAP   (1024u * 1024u) /* 1 MiB */
#define LMF_PINNED_RING_DEFAULT_ALIGN 64u
#define LMF_PINNED_SLOT_FLAG_SKIP     (1u << 0)

typedef void *(*LmfPinnedAllocFn)(size_t bytes, size_t alignment, void *user_ctx);
typedef void  (*LmfPinnedFreeFn)(void *ptr, size_t bytes, void *user_ctx);

typedef struct LmfPinnedAllocator {
    LmfPinnedAllocFn alloc_fn;
    LmfPinnedFreeFn  free_fn;
    void           *user_ctx;
} LmfPinnedAllocator;

typedef struct LmfPinnedSlotHeader {
    uint32_t payload_bytes;
    uint32_t flags;
} LmfPinnedSlotHeader;

typedef struct LmfPinnedSlice {
    void    *ptr;
    uint64_t next_pos;
    uint32_t payload_bytes;
    uint32_t flags;
    uint32_t wrapped;
    uint32_t _pad0;
} LmfPinnedSlice;

typedef struct LmfPinnedRing {
    uint8_t          *base;
    size_t            capacity;
    size_t            mask;
    size_t            alignment;
    uint64_t          head;
    uint64_t          tail;
    LmfPinnedAllocator alloc;
} LmfPinnedRing;

LMF_STATIC_ASSERT(sizeof(LmfPinnedSlotHeader) == 8u, "LmfPinnedSlotHeader size");

static inline int lmf_pinned_is_pow2(size_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static inline size_t lmf_pinned_align_up(size_t v, size_t align) {
    return (v + (align - 1u)) & ~(align - 1u);
}

static inline uint64_t lmf_pinned_load_acq(const uint64_t *p) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif defined(LMF_PINNED_USE_C11_ATOMICS)
    return atomic_load_explicit((const _Atomic uint64_t *)p, memory_order_acquire);
#endif
}

static inline uint64_t lmf_pinned_load_rlx(const uint64_t *p) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#elif defined(LMF_PINNED_USE_C11_ATOMICS)
    return atomic_load_explicit((const _Atomic uint64_t *)p, memory_order_relaxed);
#endif
}

static inline void lmf_pinned_store_rel(uint64_t *p, uint64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#elif defined(LMF_PINNED_USE_C11_ATOMICS)
    atomic_store_explicit((_Atomic uint64_t *)p, v, memory_order_release);
#endif
}

static inline void *lmf_pinned_default_alloc(size_t bytes, size_t alignment, void *user_ctx) {
    (void)user_ctx;
    if (!lmf_pinned_is_pow2(alignment) || alignment < sizeof(void *)) {
        alignment = sizeof(void *);
    }
    size_t padded = lmf_pinned_align_up(bytes, alignment);
    if (padded < bytes) {
        return NULL;
    }
    return aligned_alloc(alignment, padded);
}

static inline void lmf_pinned_default_free(void *ptr, size_t bytes, void *user_ctx) {
    (void)bytes;
    (void)user_ctx;
    free(ptr);
}

static inline LmfStatus lmf_pinned_ring_init(
    LmfPinnedRing *ring,
    size_t capacity,
    size_t alignment,
    const LmfPinnedAllocator *opt_alloc
) {
    if (ring == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));

    size_t cap = (capacity == 0u) ? (size_t)LMF_PINNED_RING_DEFAULT_CAP : capacity;
    size_t align = (alignment == 0u) ? (size_t)LMF_PINNED_RING_DEFAULT_ALIGN : alignment;
    if (!lmf_pinned_is_pow2(cap) || !lmf_pinned_is_pow2(align)) {
        return LMF_ERR_INVALID_ARG;
    }
    if ((uint64_t)cap > (uint64_t)UINT32_MAX) {
        return LMF_ERR_INVALID_ARG;
    }
    if (align < sizeof(LmfPinnedSlotHeader) || cap < align * 2u) {
        return LMF_ERR_INVALID_ARG;
    }

    if (opt_alloc != NULL && opt_alloc->alloc_fn != NULL && opt_alloc->free_fn != NULL) {
        ring->alloc = *opt_alloc;
    } else if (opt_alloc != NULL && (opt_alloc->alloc_fn != NULL || opt_alloc->free_fn != NULL)) {
        return LMF_ERR_INVALID_ARG;
    } else {
        ring->alloc.alloc_fn = lmf_pinned_default_alloc;
        ring->alloc.free_fn = lmf_pinned_default_free;
        ring->alloc.user_ctx = NULL;
    }

    void *mem = ring->alloc.alloc_fn(cap, align, ring->alloc.user_ctx);
    if (mem == NULL) {
        return LMF_ERR_OUT_OF_MEMORY;
    }

    ring->base = (uint8_t *)mem;
    ring->capacity = cap;
    ring->mask = cap - 1u;
    ring->alignment = align;
    ring->head = 0u;
    ring->tail = 0u;
    return LMF_OK;
}

static inline void lmf_pinned_ring_destroy(LmfPinnedRing *ring) {
    if (ring == NULL) {
        return;
    }
    if (ring->base != NULL && ring->alloc.free_fn != NULL) {
        ring->alloc.free_fn(ring->base, ring->capacity, ring->alloc.user_ctx);
    }
    memset(ring, 0, sizeof(*ring));
}

static inline void lmf_pinned_ring_reset(LmfPinnedRing *ring) {
    if (ring == NULL) {
        return;
    }
    lmf_pinned_store_rel(&ring->head, 0u);
    lmf_pinned_store_rel(&ring->tail, 0u);
}

static inline size_t lmf_pinned_ring_used(const LmfPinnedRing *ring) {
    if (ring == NULL) {
        return 0u;
    }
    uint64_t t = lmf_pinned_load_acq(&ring->tail);
    uint64_t h = lmf_pinned_load_acq(&ring->head);
    size_t used = (h >= t) ? (size_t)(h - t) : 0u;
    return (used > ring->capacity) ? ring->capacity : used;
}

static inline size_t lmf_pinned_ring_free(const LmfPinnedRing *ring) {
    if (ring == NULL) {
        return 0u;
    }
    return ring->capacity - lmf_pinned_ring_used(ring);
}

/*
 * Producer: reserve a contiguous bounce slot of `payload_bytes`.
 * Caller writes payload into `out_slice->ptr` and then calls lmf_pinned_ring_commit().
 */
static inline LmfStatus lmf_pinned_ring_reserve(
    LmfPinnedRing *ring,
    uint32_t payload_bytes,
    LmfPinnedSlice *out_slice
) {
    if (ring == NULL || ring->base == NULL || out_slice == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    size_t raw_bytes = sizeof(LmfPinnedSlotHeader) + (size_t)payload_bytes;
    if (raw_bytes < (size_t)payload_bytes) {
        return LMF_ERR_INVALID_ARG;
    }
    size_t rec_bytes = lmf_pinned_align_up(raw_bytes, ring->alignment);
    if (rec_bytes < raw_bytes || rec_bytes > ring->capacity) {
        return LMF_ERR_INVALID_ARG;
    }

    uint64_t head = lmf_pinned_load_rlx(&ring->head);
    uint64_t tail = lmf_pinned_load_acq(&ring->tail);
    size_t used = (size_t)(head - tail);
    size_t avail = ring->capacity - used;

    size_t phys = (size_t)(head & (uint64_t)ring->mask);
    size_t to_end = ring->capacity - phys;
    size_t skip_bytes = 0u;
    uint32_t wrapped = 0u;
    size_t write_off = phys;

    if (rec_bytes > to_end) {
        skip_bytes = to_end;
        wrapped = 1u;
        write_off = 0u;
    }

    size_t total_need = skip_bytes + rec_bytes;
    if (total_need > avail) {
        return LMF_ERR_NO_FREE_SLOTS;
    }

    if (wrapped != 0u) {
        LmfPinnedSlotHeader skip_hdr;
        skip_hdr.payload_bytes = (uint32_t)(skip_bytes - sizeof(LmfPinnedSlotHeader));
        skip_hdr.flags = LMF_PINNED_SLOT_FLAG_SKIP;
        memcpy(ring->base + phys, &skip_hdr, sizeof(skip_hdr));
    }

    LmfPinnedSlotHeader data_hdr;
    data_hdr.payload_bytes = payload_bytes;
    data_hdr.flags = 0u;
    memcpy(ring->base + write_off, &data_hdr, sizeof(data_hdr));

    out_slice->ptr = ring->base + write_off + sizeof(LmfPinnedSlotHeader);
    out_slice->next_pos = head + (uint64_t)total_need;
    out_slice->payload_bytes = payload_bytes;
    out_slice->flags = 0u;
    out_slice->wrapped = wrapped;
    out_slice->_pad0 = 0u;
    return LMF_OK;
}

/* Producer: publish a previously reserved slice to the consumer. */
static inline LmfStatus lmf_pinned_ring_commit(LmfPinnedRing *ring, const LmfPinnedSlice *slice) {
    if (ring == NULL || slice == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    lmf_pinned_store_rel(&ring->head, slice->next_pos);
    return LMF_OK;
}

/*
 * Consumer: inspect the oldest committed contiguous bounce slot.
 * Returns LMF_ERR_NO_FREE_SLOTS if empty (nothing ready to consume).
 */
static inline LmfStatus lmf_pinned_ring_peek(LmfPinnedRing *ring, LmfPinnedSlice *out_slice) {
    if (ring == NULL || ring->base == NULL || out_slice == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    uint64_t tail = lmf_pinned_load_rlx(&ring->tail);
    uint64_t head = lmf_pinned_load_acq(&ring->head);
    if (tail == head) {
        return LMF_ERR_NO_FREE_SLOTS;
    }

    size_t phys = (size_t)(tail & (uint64_t)ring->mask);
    LmfPinnedSlotHeader hdr;
    memcpy(&hdr, ring->base + phys, sizeof(hdr));

    uint32_t wrapped = 0u;
    if ((hdr.flags & LMF_PINNED_SLOT_FLAG_SKIP) != 0u) {
        size_t skip_bytes = sizeof(LmfPinnedSlotHeader) + (size_t)hdr.payload_bytes;
        tail += (uint64_t)skip_bytes;
        if (tail == head) {
            lmf_pinned_store_rel(&ring->tail, tail);
            return LMF_ERR_NO_FREE_SLOTS;
        }
        phys = (size_t)(tail & (uint64_t)ring->mask);
        memcpy(&hdr, ring->base + phys, sizeof(hdr));
        wrapped = 1u;
    }

    size_t rec_bytes = lmf_pinned_align_up(sizeof(LmfPinnedSlotHeader) + (size_t)hdr.payload_bytes, ring->alignment);
    out_slice->ptr = ring->base + phys + sizeof(LmfPinnedSlotHeader);
    out_slice->next_pos = tail + (uint64_t)rec_bytes;
    out_slice->payload_bytes = hdr.payload_bytes;
    out_slice->flags = hdr.flags;
    out_slice->wrapped = wrapped;
    out_slice->_pad0 = 0u;
    return LMF_OK;
}

/* Consumer: release the slice returned by lmf_pinned_ring_peek(). */
static inline LmfStatus lmf_pinned_ring_consume(LmfPinnedRing *ring, const LmfPinnedSlice *slice) {
    if (ring == NULL || slice == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    lmf_pinned_store_rel(&ring->tail, slice->next_pos);
    return LMF_OK;
}

/* Convenience producer helper: copy `src` into a reserved bounce slot and commit. */
static inline LmfStatus lmf_pinned_ring_push(
    LmfPinnedRing *ring,
    const void *src,
    uint32_t payload_bytes,
    void **opt_staged_ptr
) {
    if (src == NULL && payload_bytes > 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    LmfPinnedSlice slice;
    LmfStatus st = lmf_pinned_ring_reserve(ring, payload_bytes, &slice);
    if (st != LMF_OK) {
        return st;
    }
    if (payload_bytes > 0u) {
        memcpy(slice.ptr, src, (size_t)payload_bytes);
    }
    if (opt_staged_ptr != NULL) {
        *opt_staged_ptr = slice.ptr;
    }
    return lmf_pinned_ring_commit(ring, &slice);
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_PINNED_RING_H */
