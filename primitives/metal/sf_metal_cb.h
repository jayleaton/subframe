/*
 * sf_metal_cb.h — Strictly opt-in Metal single-CB-per-round triple-buffered
 * command-buffer ring and inflight semaphore state machine.
 *
 * Properties:
 *   - Fixed-capacity ring (default 3 inflight slots, max SF_METAL_CB_MAX_INFLIGHT).
 *   - Zero heap allocations; strict FIFO slot lifecycle:
 *       FREE -> ENCODING -> COMMITTED -> FREE.
 *   - Backend-injected begin/commit/wait callbacks (100% CPU unit-testable).
 */
#ifndef SF_METAL_CB_H
#define SF_METAL_CB_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_METAL_CB_DEFAULT_INFLIGHT 3u
#define SF_METAL_CB_MAX_INFLIGHT     8u

enum SfMetalCbState {
    SF_METAL_CB_FREE      = 0u,
    SF_METAL_CB_ENCODING  = 1u,
    SF_METAL_CB_COMMITTED = 2u
};

typedef SfStatus (*SfMetalCbBeginFn)(uint32_t slot_idx, void **out_cb, void *user_ctx);
typedef SfStatus (*SfMetalCbCommitFn)(uint32_t slot_idx, void *cb, void *user_ctx);
typedef SfStatus (*SfMetalCbWaitFn)(uint32_t slot_idx, void *cb, void *user_ctx);

typedef struct SfMetalCbOps {
    SfMetalCbBeginFn  begin_cb;
    SfMetalCbCommitFn commit_cb;
    SfMetalCbWaitFn   wait_cb;
    void             *user_ctx;
} SfMetalCbOps;

typedef struct SfMetalCbSlot {
    void    *cb_handle;
    uint64_t submission_id;
    uint32_t state;         /* enum SfMetalCbState */
    uint32_t _pad0;
} SfMetalCbSlot;

typedef struct SfMetalCbRing {
    SfMetalCbOps  ops;
    uint32_t      max_inflight;
    uint32_t      inflight_count;
    uint32_t      head_slot;        /* next slot to acquire */
    uint32_t      tail_slot;        /* oldest committed slot */
    uint32_t      encoding_active;  /* 1 while a slot is currently encoding */
    uint32_t      _pad0;
    uint64_t      total_submitted;
    uint64_t      total_completed;
    uint64_t      total_waits;
    SfMetalCbSlot slots[SF_METAL_CB_MAX_INFLIGHT];
} SfMetalCbRing;

static inline SfStatus sf_metal_cb_ring_init(
    SfMetalCbRing *ring,
    uint32_t max_inflight,
    const SfMetalCbOps *ops
) {
    if (ring == NULL || ops == NULL || ops->begin_cb == NULL
        || ops->commit_cb == NULL || ops->wait_cb == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t cap = (max_inflight == 0u) ? SF_METAL_CB_DEFAULT_INFLIGHT : max_inflight;
    if (cap > SF_METAL_CB_MAX_INFLIGHT) {
        return SF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->ops = *ops;
    ring->max_inflight = cap;
    return SF_OK;
}

static inline SfStatus sf_metal_cb_wait_oldest(SfMetalCbRing *ring) {
    if (ring == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count == 0u) {
        return SF_OK;
    }
    uint32_t idx = ring->tail_slot;
    if (ring->slots[idx].state != SF_METAL_CB_COMMITTED) {
        return SF_ERR_INTERNAL;
    }
    SfStatus st = ring->ops.wait_cb(idx, ring->slots[idx].cb_handle, ring->ops.user_ctx);
    if (st != SF_OK) {
        return st;
    }
    ring->slots[idx].cb_handle = NULL;
    ring->slots[idx].state = SF_METAL_CB_FREE;
    ring->tail_slot = (idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    ring->total_waits += 1u;
    return SF_OK;
}

/* Completion-handler hook: mark oldest committed slot finished without blocking. */
static inline SfStatus sf_metal_cb_mark_completed(SfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return SF_ERR_INVALID_SLOT;
    }
    if (ring->inflight_count == 0u || slot_idx != ring->tail_slot
        || ring->slots[slot_idx].state != SF_METAL_CB_COMMITTED) {
        return SF_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = SF_METAL_CB_FREE;
    ring->tail_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    return SF_OK;
}

/* Non-blocking acquire: returns SF_ERR_NO_FREE_SLOTS when all inflight slots are busy. */
static inline SfStatus sf_metal_cb_try_acquire(
    SfMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        return SF_ERR_NO_FREE_SLOTS;
    }

    uint32_t idx = ring->head_slot;
    if (ring->slots[idx].state != SF_METAL_CB_FREE) {
        return SF_ERR_NO_FREE_SLOTS;
    }

    void *cb = NULL;
    SfStatus st = ring->ops.begin_cb(idx, &cb, ring->ops.user_ctx);
    if (st != SF_OK) {
        return st;
    }

    ring->slots[idx].cb_handle = cb;
    ring->slots[idx].state = SF_METAL_CB_ENCODING;
    ring->encoding_active = 1u;
    *out_slot_idx = idx;
    *out_cb = cb;
    return SF_OK;
}

/* Blocking acquire: waits on the oldest committed slot if the ring is full. */
static inline SfStatus sf_metal_cb_acquire(
    SfMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        SfStatus wst = sf_metal_cb_wait_oldest(ring);
        if (wst != SF_OK) {
            return wst;
        }
    }
    return sf_metal_cb_try_acquire(ring, out_slot_idx, out_cb);
}

/* Abort an active encoding slot without submitting so the ring never wedges. */
static inline SfStatus sf_metal_cb_abort(SfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return SF_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != SF_METAL_CB_ENCODING) {
        return SF_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = SF_METAL_CB_FREE;
    ring->encoding_active = 0u;
    return SF_OK;
}

static inline SfStatus sf_metal_cb_commit(SfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return SF_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != SF_METAL_CB_ENCODING) {
        return SF_ERR_INVALID_ARG;
    }

    SfStatus st = ring->ops.commit_cb(slot_idx, ring->slots[slot_idx].cb_handle, ring->ops.user_ctx);
    if (st != SF_OK) {
        ring->slots[slot_idx].cb_handle = NULL;
        ring->slots[slot_idx].state = SF_METAL_CB_FREE;
        ring->encoding_active = 0u;
        return st;
    }

    ring->total_submitted += 1u;
    ring->slots[slot_idx].submission_id = ring->total_submitted;
    ring->slots[slot_idx].state = SF_METAL_CB_COMMITTED;
    ring->encoding_active = 0u;
    ring->head_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count += 1u;
    return SF_OK;
}

static inline SfStatus sf_metal_cb_drain(SfMetalCbRing *ring) {
    if (ring == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return SF_ERR_INVALID_ARG;
    }
    while (ring->inflight_count > 0u) {
        SfStatus st = sf_metal_cb_wait_oldest(ring);
        if (st != SF_OK) {
            return st;
        }
    }
    return SF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* SF_METAL_CB_H */
