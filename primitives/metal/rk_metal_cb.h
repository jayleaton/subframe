/*
 * rk_metal_cb.h — Strictly opt-in Metal single-CB-per-round triple-buffered
 * command-buffer ring and inflight semaphore state machine.
 *
 * Properties:
 *   - Fixed-capacity ring (default 3 inflight slots, max RK_METAL_CB_MAX_INFLIGHT).
 *   - Zero heap allocations; strict FIFO slot lifecycle:
 *       FREE -> ENCODING -> COMMITTED -> FREE.
 *   - Backend-injected begin/commit/wait callbacks (100% CPU unit-testable).
 */
#ifndef RK_METAL_CB_H
#define RK_METAL_CB_H

#include "recipe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RK_METAL_CB_DEFAULT_INFLIGHT 3u
#define RK_METAL_CB_MAX_INFLIGHT     8u

enum RkMetalCbState {
    RK_METAL_CB_FREE      = 0u,
    RK_METAL_CB_ENCODING  = 1u,
    RK_METAL_CB_COMMITTED = 2u
};

typedef RkStatus (*RkMetalCbBeginFn)(uint32_t slot_idx, void **out_cb, void *user_ctx);
typedef RkStatus (*RkMetalCbCommitFn)(uint32_t slot_idx, void *cb, void *user_ctx);
typedef RkStatus (*RkMetalCbWaitFn)(uint32_t slot_idx, void *cb, void *user_ctx);

typedef struct RkMetalCbOps {
    RkMetalCbBeginFn  begin_cb;
    RkMetalCbCommitFn commit_cb;
    RkMetalCbWaitFn   wait_cb;
    void             *user_ctx;
} RkMetalCbOps;

typedef struct RkMetalCbSlot {
    void    *cb_handle;
    uint64_t submission_id;
    uint32_t state;         /* enum RkMetalCbState */
    uint32_t _pad0;
} RkMetalCbSlot;

typedef struct RkMetalCbRing {
    RkMetalCbOps  ops;
    uint32_t      max_inflight;
    uint32_t      inflight_count;
    uint32_t      head_slot;        /* next slot to acquire */
    uint32_t      tail_slot;        /* oldest committed slot */
    uint32_t      encoding_active;  /* 1 while a slot is currently encoding */
    uint32_t      _pad0;
    uint64_t      total_submitted;
    uint64_t      total_completed;
    uint64_t      total_waits;
    RkMetalCbSlot slots[RK_METAL_CB_MAX_INFLIGHT];
} RkMetalCbRing;

static inline RkStatus rk_metal_cb_ring_init(
    RkMetalCbRing *ring,
    uint32_t max_inflight,
    const RkMetalCbOps *ops
) {
    if (ring == NULL || ops == NULL || ops->begin_cb == NULL
        || ops->commit_cb == NULL || ops->wait_cb == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    uint32_t cap = (max_inflight == 0u) ? RK_METAL_CB_DEFAULT_INFLIGHT : max_inflight;
    if (cap > RK_METAL_CB_MAX_INFLIGHT) {
        return RK_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->ops = *ops;
    ring->max_inflight = cap;
    return RK_OK;
}

static inline RkStatus rk_metal_cb_wait_oldest(RkMetalCbRing *ring) {
    if (ring == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->inflight_count == 0u) {
        return RK_OK;
    }
    uint32_t idx = ring->tail_slot;
    if (ring->slots[idx].state != RK_METAL_CB_COMMITTED) {
        return RK_ERR_INTERNAL;
    }
    RkStatus st = ring->ops.wait_cb(idx, ring->slots[idx].cb_handle, ring->ops.user_ctx);
    if (st != RK_OK) {
        return st;
    }
    ring->slots[idx].cb_handle = NULL;
    ring->slots[idx].state = RK_METAL_CB_FREE;
    ring->tail_slot = (idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    ring->total_waits += 1u;
    return RK_OK;
}

/* Completion-handler hook: mark oldest committed slot finished without blocking. */
static inline RkStatus rk_metal_cb_mark_completed(RkMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return RK_ERR_INVALID_SLOT;
    }
    if (ring->inflight_count == 0u || slot_idx != ring->tail_slot
        || ring->slots[slot_idx].state != RK_METAL_CB_COMMITTED) {
        return RK_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = RK_METAL_CB_FREE;
    ring->tail_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    return RK_OK;
}

/* Non-blocking acquire: returns RK_ERR_NO_FREE_SLOTS when all inflight slots are busy. */
static inline RkStatus rk_metal_cb_try_acquire(
    RkMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        return RK_ERR_NO_FREE_SLOTS;
    }

    uint32_t idx = ring->head_slot;
    if (ring->slots[idx].state != RK_METAL_CB_FREE) {
        return RK_ERR_NO_FREE_SLOTS;
    }

    void *cb = NULL;
    RkStatus st = ring->ops.begin_cb(idx, &cb, ring->ops.user_ctx);
    if (st != RK_OK) {
        return st;
    }

    ring->slots[idx].cb_handle = cb;
    ring->slots[idx].state = RK_METAL_CB_ENCODING;
    ring->encoding_active = 1u;
    *out_slot_idx = idx;
    *out_cb = cb;
    return RK_OK;
}

/* Blocking acquire: waits on the oldest committed slot if the ring is full. */
static inline RkStatus rk_metal_cb_acquire(
    RkMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        RkStatus wst = rk_metal_cb_wait_oldest(ring);
        if (wst != RK_OK) {
            return wst;
        }
    }
    return rk_metal_cb_try_acquire(ring, out_slot_idx, out_cb);
}

/* Abort an active encoding slot without submitting so the ring never wedges. */
static inline RkStatus rk_metal_cb_abort(RkMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return RK_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != RK_METAL_CB_ENCODING) {
        return RK_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = RK_METAL_CB_FREE;
    ring->encoding_active = 0u;
    return RK_OK;
}

static inline RkStatus rk_metal_cb_commit(RkMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return RK_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != RK_METAL_CB_ENCODING) {
        return RK_ERR_INVALID_ARG;
    }

    RkStatus st = ring->ops.commit_cb(slot_idx, ring->slots[slot_idx].cb_handle, ring->ops.user_ctx);
    if (st != RK_OK) {
        ring->slots[slot_idx].cb_handle = NULL;
        ring->slots[slot_idx].state = RK_METAL_CB_FREE;
        ring->encoding_active = 0u;
        return st;
    }

    ring->total_submitted += 1u;
    ring->slots[slot_idx].submission_id = ring->total_submitted;
    ring->slots[slot_idx].state = RK_METAL_CB_COMMITTED;
    ring->encoding_active = 0u;
    ring->head_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count += 1u;
    return RK_OK;
}

static inline RkStatus rk_metal_cb_drain(RkMetalCbRing *ring) {
    if (ring == NULL) {
        return RK_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return RK_ERR_INVALID_ARG;
    }
    while (ring->inflight_count > 0u) {
        RkStatus st = rk_metal_cb_wait_oldest(ring);
        if (st != RK_OK) {
            return st;
        }
    }
    return RK_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* RK_METAL_CB_H */
