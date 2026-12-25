/*
 * lmf_cuda_comm.h — Strictly opt-in multi-GPU P2P barrier, PeerSlots, OwnerSlots,
 * ring-allreduce schedule, and multi-rail RoCE descriptor helpers.
 *
 * Properties:
 *   - Header-only C11 / C++17, zero NCCL or CUDA SDK compile-time dependency.
 *   - Static-dispatch data descriptors; never forces specialized exchanges through
 *     a single virtual Transport.gather() vtable.
 */
#ifndef LMF_CUDA_COMM_H
#define LMF_CUDA_COMM_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_CUDA_COMM_MAX_RANKS 8u
#define LMF_CUDA_COMM_MAX_RAILS 8u

/* Direct IPC / P2P peer buffer table (PeerSlots pattern). */
typedef struct LmfCudaPeerSlotsDesc {
    uint32_t world_size;
    uint32_t local_rank;
    uint32_t transport;      /* enum LmfCommTransport */
    uint32_t _pad0;
    uint64_t slot_stride_bytes;
    uint64_t peer_ptrs[LMF_CUDA_COMM_MAX_RANKS];
    uint64_t signal_ptrs[LMF_CUDA_COMM_MAX_RANKS];
} LmfCudaPeerSlotsDesc;

/* Asymmetric owner-swap shard descriptor (OwnerSlots pattern). */
typedef struct LmfCudaOwnerSlotsDesc {
    uint32_t owner_rank;
    uint32_t world_size;
    uint32_t shard_offsets[LMF_CUDA_COMM_MAX_RANKS];
    uint32_t shard_counts[LMF_CUDA_COMM_MAX_RANKS];
    uint64_t staging_ptr;
} LmfCudaOwnerSlotsDesc;

/* Lightweight P2P epoch barrier descriptor over peer-mapped uint32_t counters. */
typedef struct LmfCudaP2pBarrier {
    uint32_t  world_size;
    uint32_t  local_rank;
    uint32_t  epoch;
    uint32_t  _pad0;
    uint32_t *peer_flags[LMF_CUDA_COMM_MAX_RANKS];
} LmfCudaP2pBarrier;

/* Ring-allreduce schedule descriptor (scatter-reduce + allgather). */
typedef struct LmfCudaRingDesc {
    uint32_t world_size;
    uint32_t rank;
    uint32_t prev_rank;
    uint32_t next_rank;
    uint32_t total_steps;    /* 2 * (world_size - 1) */
    uint32_t _pad0;
} LmfCudaRingDesc;

typedef struct LmfCudaRingStepPlan {
    uint32_t step_index;
    uint32_t is_allgather;   /* 0 = scatter-reduce, 1 = allgather */
    uint32_t send_chunk;
    uint32_t recv_chunk;
    uint64_t send_offset_bytes;
    uint64_t send_len_bytes;
    uint64_t recv_offset_bytes;
    uint64_t recv_len_bytes;
} LmfCudaRingStepPlan;

/* Multi-rail RoCE descriptor for LMF_COMM_ROCE / LMF_COMM_ROCE_MULTI / LMF_COMM_ROCE_RELAY. */
typedef struct LmfCudaRoceRailDesc {
    uint32_t num_rails;
    uint32_t transport;
    uint32_t stripe_bytes;
    uint32_t _pad0;
    uint32_t rail_qpn[LMF_CUDA_COMM_MAX_RAILS];
} LmfCudaRoceRailDesc;

static inline LmfStatus lmf_cuda_peer_slots_init(
    LmfCudaPeerSlotsDesc *desc,
    uint32_t world_size,
    uint32_t local_rank,
    uint32_t transport,
    uint64_t slot_stride_bytes
) {
    if (desc == NULL || world_size == 0u || world_size > LMF_CUDA_COMM_MAX_RANKS
        || local_rank >= world_size || slot_stride_bytes == 0u) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(desc, 0, sizeof(*desc));
    desc->world_size = world_size;
    desc->local_rank = local_rank;
    desc->transport = transport;
    desc->slot_stride_bytes = slot_stride_bytes;
    return LMF_OK;
}

static inline LmfStatus lmf_cuda_p2p_barrier_init(
    LmfCudaP2pBarrier *bar,
    uint32_t world_size,
    uint32_t local_rank,
    uint32_t *const *peer_flags
) {
    if (bar == NULL || peer_flags == NULL || world_size == 0u
        || world_size > LMF_CUDA_COMM_MAX_RANKS || local_rank >= world_size) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(bar, 0, sizeof(*bar));
    bar->world_size = world_size;
    bar->local_rank = local_rank;
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (peer_flags[r] == NULL) {
            return LMF_ERR_INVALID_ARG;
        }
        bar->peer_flags[r] = peer_flags[r];
    }
    return LMF_OK;
}

/* Signal local arrival at the next epoch; returns the new target epoch. */
static inline uint32_t lmf_cuda_p2p_barrier_arrive(LmfCudaP2pBarrier *bar) {
    bar->epoch += 1u;
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(bar->peer_flags[bar->local_rank], bar->epoch, __ATOMIC_RELEASE);
#else
    *bar->peer_flags[bar->local_rank] = bar->epoch;
#endif
    return bar->epoch;
}

/* Non-blocking check whether all peers have reached `target_epoch`. */
static inline int lmf_cuda_p2p_barrier_all_reached(const LmfCudaP2pBarrier *bar, uint32_t target_epoch) {
    if (bar == NULL) {
        return 0;
    }
    for (uint32_t r = 0u; r < bar->world_size; ++r) {
#if defined(__GNUC__) || defined(__clang__)
        uint32_t v = __atomic_load_n(bar->peer_flags[r], __ATOMIC_ACQUIRE);
#else
        uint32_t v = *bar->peer_flags[r];
#endif
        if ((int32_t)(v - target_epoch) < 0) {
            return 0;
        }
    }
    return 1;
}

static inline LmfStatus lmf_cuda_ring_init(
    LmfCudaRingDesc *ring,
    uint32_t world_size,
    uint32_t rank
) {
    if (ring == NULL || world_size == 0u || rank >= world_size) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->world_size = world_size;
    ring->rank = rank;
    ring->prev_rank = (rank + world_size - 1u) % world_size;
    ring->next_rank = (rank + 1u) % world_size;
    ring->total_steps = (world_size > 1u) ? (2u * (world_size - 1u)) : 0u;
    return LMF_OK;
}

static inline void lmf_cuda_ring_chunk_bounds(
    uint64_t total_bytes,
    uint32_t world_size,
    uint32_t chunk_id,
    uint64_t *out_offset,
    uint64_t *out_len
) {
    uint64_t base = total_bytes / (uint64_t)world_size;
    uint64_t rem = total_bytes % (uint64_t)world_size;
    uint64_t cid = (uint64_t)chunk_id;
    *out_offset = cid * base + ((cid < rem) ? cid : rem);
    *out_len = base + ((cid < rem) ? 1u : 0u);
}

/* Compute exact send/recv chunk indices and byte ranges for ring step `step_index`. */
static inline LmfStatus lmf_cuda_ring_step_plan(
    const LmfCudaRingDesc *ring,
    uint32_t step_index,
    uint64_t total_bytes,
    LmfCudaRingStepPlan *out_plan
) {
    if (ring == NULL || out_plan == NULL || step_index >= ring->total_steps) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    uint32_t w = ring->world_size;
    uint32_t half = w - 1u;
    out_plan->step_index = step_index;

    if (step_index < half) {
        out_plan->is_allgather = 0u;
        out_plan->send_chunk = (ring->rank + w - (step_index % w)) % w;
        out_plan->recv_chunk = (ring->rank + w - ((step_index + 1u) % w)) % w;
    } else {
        uint32_t ag = step_index - half;
        out_plan->is_allgather = 1u;
        out_plan->send_chunk = (ring->rank + 1u + w - (ag % w)) % w;
        out_plan->recv_chunk = (ring->rank + w - (ag % w)) % w;
    }

    lmf_cuda_ring_chunk_bounds(
        total_bytes, w, out_plan->send_chunk,
        &out_plan->send_offset_bytes, &out_plan->send_len_bytes
    );
    lmf_cuda_ring_chunk_bounds(
        total_bytes, w, out_plan->recv_chunk,
        &out_plan->recv_offset_bytes, &out_plan->recv_len_bytes
    );
    return LMF_OK;
}

static inline uint32_t lmf_cuda_roce_select_rail(const LmfCudaRoceRailDesc *desc, uint64_t byte_offset) {
    if (desc == NULL || desc->num_rails == 0u || desc->stripe_bytes == 0u) {
        return 0u;
    }
    return (uint32_t)((byte_offset / (uint64_t)desc->stripe_bytes) % (uint64_t)desc->num_rails);
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_CUDA_COMM_H */
