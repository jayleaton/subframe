/*
 * lmf_metal_cb.h — Strictly opt-in Metal single-CB-per-round triple-buffered
 * command-buffer ring and inflight semaphore state machine.
 *
 * Properties:
 *   - Fixed-capacity ring (default 3 inflight slots, max LMF_METAL_CB_MAX_INFLIGHT).
 *   - Zero heap allocations; strict FIFO slot lifecycle:
 *       FREE -> ENCODING -> COMMITTED -> FREE.
 *   - Backend-injected begin/commit/wait callbacks (100% CPU unit-testable).
 */
#ifndef LMF_METAL_CB_H
#define LMF_METAL_CB_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_METAL_CB_DEFAULT_INFLIGHT 3u
#define LMF_METAL_CB_MAX_INFLIGHT     8u

enum LmfMetalCbState {
    LMF_METAL_CB_FREE      = 0u,
    LMF_METAL_CB_ENCODING  = 1u,
    LMF_METAL_CB_COMMITTED = 2u
};

typedef LmfStatus (*LmfMetalCbBeginFn)(uint32_t slot_idx, void **out_cb, void *user_ctx);
typedef LmfStatus (*LmfMetalCbCommitFn)(uint32_t slot_idx, void *cb, void *user_ctx);
typedef LmfStatus (*LmfMetalCbWaitFn)(uint32_t slot_idx, void *cb, void *user_ctx);

typedef struct LmfMetalCbOps {
    LmfMetalCbBeginFn  begin_cb;
    LmfMetalCbCommitFn commit_cb;
    LmfMetalCbWaitFn   wait_cb;
    void             *user_ctx;
} LmfMetalCbOps;

typedef struct LmfMetalCbSlot {
    void    *cb_handle;
    uint64_t submission_id;
    uint32_t state;         /* enum LmfMetalCbState */
    uint32_t _pad0;
} LmfMetalCbSlot;

typedef struct LmfMetalCbRing {
    LmfMetalCbOps  ops;
    uint32_t      max_inflight;
    uint32_t      inflight_count;
    uint32_t      head_slot;        /* next slot to acquire */
    uint32_t      tail_slot;        /* oldest committed slot */
    uint32_t      encoding_active;  /* 1 while a slot is currently encoding */
    uint32_t      _pad0;
    uint64_t      total_submitted;
    uint64_t      total_completed;
    uint64_t      total_waits;
    LmfMetalCbSlot slots[LMF_METAL_CB_MAX_INFLIGHT];
} LmfMetalCbRing;

static inline LmfStatus lmf_metal_cb_ring_init(
    LmfMetalCbRing *ring,
    uint32_t max_inflight,
    const LmfMetalCbOps *ops
) {
    if (ring == NULL || ops == NULL || ops->begin_cb == NULL
        || ops->commit_cb == NULL || ops->wait_cb == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    uint32_t cap = (max_inflight == 0u) ? LMF_METAL_CB_DEFAULT_INFLIGHT : max_inflight;
    if (cap > LMF_METAL_CB_MAX_INFLIGHT) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->ops = *ops;
    ring->max_inflight = cap;
    return LMF_OK;
}

static inline LmfStatus lmf_metal_cb_wait_oldest(LmfMetalCbRing *ring) {
    if (ring == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count == 0u) {
        return LMF_OK;
    }
    uint32_t idx = ring->tail_slot;
    if (ring->slots[idx].state != LMF_METAL_CB_COMMITTED) {
        return LMF_ERR_INTERNAL;
    }
    LmfStatus st = ring->ops.wait_cb(idx, ring->slots[idx].cb_handle, ring->ops.user_ctx);
    if (st != LMF_OK) {
        return st;
    }
    ring->slots[idx].cb_handle = NULL;
    ring->slots[idx].state = LMF_METAL_CB_FREE;
    ring->tail_slot = (idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    ring->total_waits += 1u;
    return LMF_OK;
}

/* Completion-handler hook: mark oldest committed slot finished without blocking. */
static inline LmfStatus lmf_metal_cb_mark_completed(LmfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return LMF_ERR_INVALID_SLOT;
    }
    if (ring->inflight_count == 0u || slot_idx != ring->tail_slot
        || ring->slots[slot_idx].state != LMF_METAL_CB_COMMITTED) {
        return LMF_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = LMF_METAL_CB_FREE;
    ring->tail_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count -= 1u;
    ring->total_completed += 1u;
    return LMF_OK;
}

/* Non-blocking acquire: returns LMF_ERR_NO_FREE_SLOTS when all inflight slots are busy. */
static inline LmfStatus lmf_metal_cb_try_acquire(
    LmfMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        return LMF_ERR_NO_FREE_SLOTS;
    }

    uint32_t idx = ring->head_slot;
    if (ring->slots[idx].state != LMF_METAL_CB_FREE) {
        return LMF_ERR_NO_FREE_SLOTS;
    }

    void *cb = NULL;
    LmfStatus st = ring->ops.begin_cb(idx, &cb, ring->ops.user_ctx);
    if (st != LMF_OK) {
        return st;
    }

    ring->slots[idx].cb_handle = cb;
    ring->slots[idx].state = LMF_METAL_CB_ENCODING;
    ring->encoding_active = 1u;
    *out_slot_idx = idx;
    *out_cb = cb;
    return LMF_OK;
}

/* Blocking acquire: waits on the oldest committed slot if the ring is full. */
static inline LmfStatus lmf_metal_cb_acquire(
    LmfMetalCbRing *ring,
    uint32_t *out_slot_idx,
    void **out_cb
) {
    if (ring == NULL || out_slot_idx == NULL || out_cb == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->inflight_count >= ring->max_inflight) {
        LmfStatus wst = lmf_metal_cb_wait_oldest(ring);
        if (wst != LMF_OK) {
            return wst;
        }
    }
    return lmf_metal_cb_try_acquire(ring, out_slot_idx, out_cb);
}

/* Abort an active encoding slot without submitting so the ring never wedges. */
static inline LmfStatus lmf_metal_cb_abort(LmfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return LMF_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != LMF_METAL_CB_ENCODING) {
        return LMF_ERR_INVALID_ARG;
    }
    ring->slots[slot_idx].cb_handle = NULL;
    ring->slots[slot_idx].state = LMF_METAL_CB_FREE;
    ring->encoding_active = 0u;
    return LMF_OK;
}

static inline LmfStatus lmf_metal_cb_commit(LmfMetalCbRing *ring, uint32_t slot_idx) {
    if (ring == NULL || slot_idx >= ring->max_inflight) {
        return LMF_ERR_INVALID_SLOT;
    }
    if (ring->encoding_active == 0u || slot_idx != ring->head_slot
        || ring->slots[slot_idx].state != LMF_METAL_CB_ENCODING) {
        return LMF_ERR_INVALID_ARG;
    }

    LmfStatus st = ring->ops.commit_cb(slot_idx, ring->slots[slot_idx].cb_handle, ring->ops.user_ctx);
    if (st != LMF_OK) {
        ring->slots[slot_idx].cb_handle = NULL;
        ring->slots[slot_idx].state = LMF_METAL_CB_FREE;
        ring->encoding_active = 0u;
        return st;
    }

    ring->total_submitted += 1u;
    ring->slots[slot_idx].submission_id = ring->total_submitted;
    ring->slots[slot_idx].state = LMF_METAL_CB_COMMITTED;
    ring->encoding_active = 0u;
    ring->head_slot = (slot_idx + 1u) % ring->max_inflight;
    ring->inflight_count += 1u;
    return LMF_OK;
}

static inline LmfStatus lmf_metal_cb_drain(LmfMetalCbRing *ring) {
    if (ring == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (ring->encoding_active != 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    while (ring->inflight_count > 0u) {
        LmfStatus st = lmf_metal_cb_wait_oldest(ring);
        if (st != LMF_OK) {
            return st;
        }
    }
    return LMF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_METAL_CB_H */
