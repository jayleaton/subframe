/*
 * lmf_arena.h — Strictly opt-in zero-allocation steady-state bump/scratch arena.
 *
 * Properties:
 *   - Deterministic power-of-two alignment (64 / 128 / 256 bytes or custom).
 *   - Checkpoint / rewind (mark / rewind) and full reset with high-water telemetry.
 *   - Integer-overflow and capacity-overflow safe; failed allocations never mutate state.
 *   - Works uniformly for host pointers and opaque GPU device addresses.
 */
#ifndef LMF_ARENA_H
#define LMF_ARENA_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_ARENA_ALIGN_64      64u
#define LMF_ARENA_ALIGN_128     128u
#define LMF_ARENA_ALIGN_256     256u
#define LMF_ARENA_DEFAULT_ALIGN LMF_ARENA_ALIGN_256

typedef struct LmfArena {
    uintptr_t base_addr;
    size_t    capacity;
    size_t    offset;
    size_t    high_water;
    uint64_t  alloc_count;
    uint64_t  overflow_count;
} LmfArena;

typedef struct LmfArenaMark {
    size_t offset;
} LmfArenaMark;

static inline int lmf_arena_is_pow2(size_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static inline LmfStatus lmf_arena_init_addr(LmfArena *arena, uintptr_t base_addr, size_t capacity) {
    if (arena == NULL || capacity == 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(arena, 0, sizeof(*arena));
    arena->base_addr = base_addr;
    arena->capacity = capacity;
    return LMF_OK;
}

static inline LmfStatus lmf_arena_init(LmfArena *arena, void *base, size_t capacity) {
    if (base == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    return lmf_arena_init_addr(arena, (uintptr_t)base, capacity);
}

/*
 * Reserve `size` bytes aligned to `align` (power of two; 0 uses LMF_ARENA_DEFAULT_ALIGN).
 * Alignment is guaranteed on the absolute address (base_addr + offset).
 */
static inline LmfStatus lmf_arena_alloc_offset(
    LmfArena *arena,
    size_t size,
    size_t align,
    size_t *opt_offset,
    uintptr_t *opt_addr
) {
    if (arena == NULL || arena->capacity == 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    size_t req_align = (align == 0u) ? (size_t)LMF_ARENA_DEFAULT_ALIGN : align;
    if (!lmf_arena_is_pow2(req_align)) {
        return LMF_ERR_INVALID_ARG;
    }

    uintptr_t cur_addr = arena->base_addr + (uintptr_t)arena->offset;
    if (cur_addr < arena->base_addr) {
        arena->overflow_count += 1u;
        return LMF_ERR_OUT_OF_MEMORY;
    }

    uintptr_t mask = (uintptr_t)(req_align - 1u);
    uintptr_t rem = cur_addr & mask;
    size_t pad = (rem == 0u) ? 0u : (size_t)(req_align - (size_t)rem);

    if (pad > arena->capacity - arena->offset) {
        arena->overflow_count += 1u;
        return LMF_ERR_OUT_OF_MEMORY;
    }
    size_t aligned_off = arena->offset + pad;
    if (size > arena->capacity - aligned_off) {
        arena->overflow_count += 1u;
        return LMF_ERR_OUT_OF_MEMORY;
    }

    size_t next_off = aligned_off + size;
    arena->offset = next_off;
    arena->alloc_count += 1u;
    if (next_off > arena->high_water) {
        arena->high_water = next_off;
    }
    if (opt_offset != NULL) {
        *opt_offset = aligned_off;
    }
    if (opt_addr != NULL) {
        *opt_addr = arena->base_addr + (uintptr_t)aligned_off;
    }
    return LMF_OK;
}

static inline LmfStatus lmf_arena_alloc_aligned(
    LmfArena *arena,
    size_t size,
    size_t align,
    void **out_ptr
) {
    if (out_ptr == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    uintptr_t addr = 0u;
    LmfStatus st = lmf_arena_alloc_offset(arena, size, align, NULL, &addr);
    if (st != LMF_OK) {
        *out_ptr = NULL;
        return st;
    }
    *out_ptr = (void *)addr;
    return LMF_OK;
}

static inline void *lmf_arena_alloc(LmfArena *arena, size_t size) {
    void *ptr = NULL;
    if (lmf_arena_alloc_aligned(arena, size, LMF_ARENA_DEFAULT_ALIGN, &ptr) != LMF_OK) {
        return NULL;
    }
    return ptr;
}

static inline LmfArenaMark lmf_arena_mark(const LmfArena *arena) {
    LmfArenaMark mark;
    mark.offset = (arena != NULL) ? arena->offset : 0u;
    return mark;
}

static inline LmfStatus lmf_arena_rewind(LmfArena *arena, LmfArenaMark mark) {
    if (arena == NULL || mark.offset > arena->offset) {
        return LMF_ERR_INVALID_ARG;
    }
    arena->offset = mark.offset;
    return LMF_OK;
}

static inline void lmf_arena_reset(LmfArena *arena) {
    if (arena == NULL) {
        return;
    }
    arena->offset = 0u;
}

static inline void lmf_arena_reset_stats(LmfArena *arena) {
    if (arena == NULL) {
        return;
    }
    arena->high_water = arena->offset;
    arena->alloc_count = 0u;
    arena->overflow_count = 0u;
}

static inline size_t lmf_arena_used(const LmfArena *arena) {
    return (arena != NULL) ? arena->offset : 0u;
}

static inline size_t lmf_arena_remaining(const LmfArena *arena) {
    return (arena != NULL && arena->offset <= arena->capacity)
        ? (arena->capacity - arena->offset)
        : 0u;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_ARENA_H */
