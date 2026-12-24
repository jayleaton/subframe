/*
 * rk_arena.h — Strictly opt-in zero-allocation steady-state bump/scratch arena.
 *
 * Properties:
 *   - Deterministic power-of-two alignment (64 / 128 / 256 bytes or custom).
 *   - Checkpoint / rewind (mark / rewind) and full reset with high-water telemetry.
 *   - Integer-overflow and capacity-overflow safe; failed allocations never mutate state.
 *   - Works uniformly for host pointers and opaque GPU device addresses.
 */
#ifndef RK_ARENA_H
#define RK_ARENA_H

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RK_ARENA_ALIGN_64      64u
#define RK_ARENA_ALIGN_128     128u
#define RK_ARENA_ALIGN_256     256u
#define RK_ARENA_DEFAULT_ALIGN RK_ARENA_ALIGN_256

typedef struct RkArena {
    uintptr_t base_addr;
    size_t    capacity;
    size_t    offset;
    size_t    high_water;
    uint64_t  alloc_count;
    uint64_t  overflow_count;
} RkArena;

typedef struct RkArenaMark {
    size_t offset;
} RkArenaMark;

static inline int rk_arena_is_pow2(size_t v) {
    return (v != 0u) && ((v & (v - 1u)) == 0u);
}

static inline RkStatus rk_arena_init_addr(RkArena *arena, uintptr_t base_addr, size_t capacity) {
    if (arena == NULL || capacity == 0u) {
        return RK_ERR_INVALID_ARG;
    }
    memset(arena, 0, sizeof(*arena));
    arena->base_addr = base_addr;
    arena->capacity = capacity;
    return RK_OK;
}

static inline RkStatus rk_arena_init(RkArena *arena, void *base, size_t capacity) {
    if (base == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    return rk_arena_init_addr(arena, (uintptr_t)base, capacity);
}

/*
 * Reserve `size` bytes aligned to `align` (power of two; 0 uses RK_ARENA_DEFAULT_ALIGN).
 * Alignment is guaranteed on the absolute address (base_addr + offset).
 */
static inline RkStatus rk_arena_alloc_offset(
    RkArena *arena,
    size_t size,
    size_t align,
    size_t *opt_offset,
    uintptr_t *opt_addr
) {
    if (arena == NULL || arena->capacity == 0u) {
        return RK_ERR_INVALID_ARG;
    }
    size_t req_align = (align == 0u) ? (size_t)RK_ARENA_DEFAULT_ALIGN : align;
    if (!rk_arena_is_pow2(req_align)) {
        return RK_ERR_INVALID_ARG;
    }

    uintptr_t cur_addr = arena->base_addr + (uintptr_t)arena->offset;
    if (cur_addr < arena->base_addr) {
        arena->overflow_count += 1u;
        return RK_ERR_OUT_OF_MEMORY;
    }

    uintptr_t mask = (uintptr_t)(req_align - 1u);
    uintptr_t rem = cur_addr & mask;
    size_t pad = (rem == 0u) ? 0u : (size_t)(req_align - (size_t)rem);

    if (pad > arena->capacity - arena->offset) {
        arena->overflow_count += 1u;
        return RK_ERR_OUT_OF_MEMORY;
    }
    size_t aligned_off = arena->offset + pad;
    if (size > arena->capacity - aligned_off) {
        arena->overflow_count += 1u;
        return RK_ERR_OUT_OF_MEMORY;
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
    return RK_OK;
}

static inline RkStatus rk_arena_alloc_aligned(
    RkArena *arena,
    size_t size,
    size_t align,
    void **out_ptr
) {
    if (out_ptr == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    uintptr_t addr = 0u;
    RkStatus st = rk_arena_alloc_offset(arena, size, align, NULL, &addr);
    if (st != RK_OK) {
        *out_ptr = NULL;
        return st;
    }
    *out_ptr = (void *)addr;
    return RK_OK;
}

static inline void *rk_arena_alloc(RkArena *arena, size_t size) {
    void *ptr = NULL;
    if (rk_arena_alloc_aligned(arena, size, RK_ARENA_DEFAULT_ALIGN, &ptr) != RK_OK) {
        return NULL;
    }
    return ptr;
}

static inline RkArenaMark rk_arena_mark(const RkArena *arena) {
    RkArenaMark mark;
    mark.offset = (arena != NULL) ? arena->offset : 0u;
    return mark;
}

static inline RkStatus rk_arena_rewind(RkArena *arena, RkArenaMark mark) {
    if (arena == NULL || mark.offset > arena->offset) {
        return RK_ERR_INVALID_ARG;
    }
    arena->offset = mark.offset;
    return RK_OK;
}

static inline void rk_arena_reset(RkArena *arena) {
    if (arena == NULL) {
        return;
    }
    arena->offset = 0u;
}

static inline void rk_arena_reset_stats(RkArena *arena) {
    if (arena == NULL) {
        return;
    }
    arena->high_water = arena->offset;
    arena->alloc_count = 0u;
    arena->overflow_count = 0u;
}

static inline size_t rk_arena_used(const RkArena *arena) {
    return (arena != NULL) ? arena->offset : 0u;
}

static inline size_t rk_arena_remaining(const RkArena *arena) {
    return (arena != NULL && arena->offset <= arena->capacity)
        ? (arena->capacity - arena->offset)
        : 0u;
}

#ifdef __cplusplus
}
#endif

#endif /* RK_ARENA_H */
