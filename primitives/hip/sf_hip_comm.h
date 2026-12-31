/*
 * sf_hip_comm.h — Strictly opt-in AMD ROCm / HIP multi-GPU P2P barrier,
 * PeerSlots, OwnerSlots, ring-allreduce schedule, and double-buffered PP
 * microbatch activation handoff descriptors.
 *
 * Properties:
 *   - Header-only C11 / C++17, zero RCCL or ROCm/HIP SDK compile-time dependency.
 *   - Mirrors primitives/cuda/sf_cuda_comm.h for PCIe P2P (e.g. 2x-8x RDNA4)
 *     and CDNA xGMI multi-GPU cores without virtual collective dispatch.
 */
#ifndef SF_HIP_COMM_H
#define SF_HIP_COMM_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_HIP_COMM_MAX_RANKS 8u
#define SF_HIP_PP_MAX_SLOTS   8u
#define SF_HIP_PP_NO_PEER     UINT32_MAX

/* Direct IPC / P2P peer buffer table (PeerSlots pattern). */
typedef struct SfHipPeerSlotsDesc {
    uint32_t world_size;
    uint32_t local_rank;
    uint32_t transport;      /* enum SfCommTransport */
    uint32_t _pad0;
    uint64_t slot_stride_bytes;
    uint64_t peer_ptrs[SF_HIP_COMM_MAX_RANKS];
    uint64_t signal_ptrs[SF_HIP_COMM_MAX_RANKS];
} SfHipPeerSlotsDesc;

/* Asymmetric owner-swap shard descriptor (OwnerSlots pattern). */
typedef struct SfHipOwnerSlotsDesc {
    uint32_t owner_rank;
    uint32_t world_size;
    uint32_t shard_offsets[SF_HIP_COMM_MAX_RANKS];
    uint32_t shard_counts[SF_HIP_COMM_MAX_RANKS];
    uint64_t staging_ptr;
} SfHipOwnerSlotsDesc;

/* Lightweight P2P epoch barrier descriptor over peer-mapped uint32_t counters. */
typedef struct SfHipP2pBarrier {
    uint32_t  world_size;
    uint32_t  local_rank;
    uint32_t  epoch;
    uint32_t  _pad0;
    uint32_t *peer_flags[SF_HIP_COMM_MAX_RANKS];
} SfHipP2pBarrier;

/* Ring-allreduce schedule descriptor (scatter-reduce + allgather). */
typedef struct SfHipRingDesc {
    uint32_t world_size;
    uint32_t rank;
    uint32_t prev_rank;
    uint32_t next_rank;
    uint32_t total_steps;    /* 2 * (world_size - 1) */
    uint32_t _pad0;
} SfHipRingDesc;

typedef struct SfHipRingStepPlan {
    uint32_t step_index;
    uint32_t is_allgather;   /* 0 = scatter-reduce, 1 = allgather */
    uint32_t send_chunk;
    uint32_t recv_chunk;
    uint64_t send_offset_bytes;
    uint64_t send_len_bytes;
    uint64_t recv_offset_bytes;
    uint64_t recv_len_bytes;
} SfHipRingStepPlan;

/*
 * Double-buffered (or N-buffered, 1..SF_HIP_PP_MAX_SLOTS) pipeline-parallel
 * stage activation-handoff descriptor between `prev_rank` and `next_rank`.
 */
typedef struct SfHipPpStageRingDesc {
    uint32_t pp_size;
    uint32_t pp_rank;
    uint32_t prev_rank;      /* SF_HIP_PP_NO_PEER when pp_rank == 0 */
    uint32_t next_rank;      /* SF_HIP_PP_NO_PEER when pp_rank + 1 == pp_size */
    uint32_t transport;      /* enum SfCommTransport */
    uint32_t num_slots;      /* 1..SF_HIP_PP_MAX_SLOTS (typically 2 for double-buffering) */
    uint64_t slot_bytes;     /* activation staging capacity per slot in bytes */
    uint64_t next_recv_seq;
    uint64_t next_send_seq;
    uint64_t recv_slot_ptrs[SF_HIP_PP_MAX_SLOTS];
    uint64_t send_slot_ptrs[SF_HIP_PP_MAX_SLOTS];
    uint64_t recv_signal_ptrs[SF_HIP_PP_MAX_SLOTS];
    uint64_t send_signal_ptrs[SF_HIP_PP_MAX_SLOTS];
} SfHipPpStageRingDesc;

static inline SfStatus sf_hip_peer_slots_init(
    SfHipPeerSlotsDesc *desc,
    uint32_t world_size,
    uint32_t local_rank,
    uint32_t transport,
    uint64_t slot_stride_bytes
) {
    if (desc == NULL || world_size == 0u || world_size > SF_HIP_COMM_MAX_RANKS
        || local_rank >= world_size || slot_stride_bytes == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    memset(desc, 0, sizeof(*desc));
    desc->world_size = world_size;
    desc->local_rank = local_rank;
    desc->transport = transport;
    desc->slot_stride_bytes = slot_stride_bytes;
    return SF_OK;
}

static inline SfStatus sf_hip_peer_slots_set_peer(
    SfHipPeerSlotsDesc *desc,
    uint32_t peer_rank,
    uint64_t peer_ptr,
    uint64_t signal_ptr
) {
    if (desc == NULL || peer_rank >= desc->world_size || desc->world_size > SF_HIP_COMM_MAX_RANKS) {
        return SF_ERR_INVALID_ARG;
    }
    desc->peer_ptrs[peer_rank] = peer_ptr;
    desc->signal_ptrs[peer_rank] = signal_ptr;
    return SF_OK;
}

static inline SfStatus sf_hip_owner_slots_init(
    SfHipOwnerSlotsDesc *desc,
    uint32_t world_size,
    uint32_t owner_rank,
    uint64_t staging_ptr
) {
    if (desc == NULL || world_size == 0u || world_size > SF_HIP_COMM_MAX_RANKS
        || owner_rank >= world_size) {
        return SF_ERR_INVALID_ARG;
    }
    memset(desc, 0, sizeof(*desc));
    desc->owner_rank = owner_rank;
    desc->world_size = world_size;
    desc->staging_ptr = staging_ptr;
    return SF_OK;
}

static inline SfStatus sf_hip_p2p_barrier_init(
    SfHipP2pBarrier *bar,
    uint32_t world_size,
    uint32_t local_rank,
    uint32_t *const *peer_flags
) {
    if (bar == NULL || peer_flags == NULL || world_size == 0u
        || world_size > SF_HIP_COMM_MAX_RANKS || local_rank >= world_size) {
        return SF_ERR_INVALID_ARG;
    }
    memset(bar, 0, sizeof(*bar));
    bar->world_size = world_size;
    bar->local_rank = local_rank;
    for (uint32_t r = 0u; r < world_size; ++r) {
        if (peer_flags[r] == NULL) {
            return SF_ERR_INVALID_ARG;
        }
        bar->peer_flags[r] = peer_flags[r];
    }
    return SF_OK;
}

/*
 * Strictly opt-in system-scope P2P fence & release/acquire signal primitives.
 *
 * On HIP device compilation (__HIP_DEVICE_COMPILE__), these map to system-scope
 * visibility (__threadfence_system + __HIP_MEMORY_SCOPE_SYSTEM atomics) so P2P
 * stores over PCIe or xGMI are globally ordered before peers observe the signal.
 * On CPU host builds (zero ROCm SDK dependency), they map to C11/GCC atomics.
 */
#if defined(__HIPCC__)
#define SF_HIP_HOST_DEVICE __host__ __device__
#else
#define SF_HIP_HOST_DEVICE
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define SF_HIP_P2P_FENCE_SYSTEM() __threadfence_system()
#define SF_HIP_P2P_STORE_RELEASE_U32(ptr, val) \
    __hip_atomic_store((ptr), (val), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)
#define SF_HIP_P2P_LOAD_ACQUIRE_U32(ptr) \
    __hip_atomic_load((ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
#define SF_HIP_P2P_STORE_RELEASE_U64(ptr, val) \
    __hip_atomic_store((ptr), (val), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM)
#define SF_HIP_P2P_LOAD_ACQUIRE_U64(ptr) \
    __hip_atomic_load((ptr), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)
#elif defined(__GNUC__) || defined(__clang__)
#define SF_HIP_P2P_FENCE_SYSTEM() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#define SF_HIP_P2P_STORE_RELEASE_U32(ptr, val) \
    __atomic_store_n((ptr), (uint32_t)(val), __ATOMIC_RELEASE)
#define SF_HIP_P2P_LOAD_ACQUIRE_U32(ptr) \
    __atomic_load_n((ptr), __ATOMIC_ACQUIRE)
#define SF_HIP_P2P_STORE_RELEASE_U64(ptr, val) \
    __atomic_store_n((ptr), (uint64_t)(val), __ATOMIC_RELEASE)
#define SF_HIP_P2P_LOAD_ACQUIRE_U64(ptr) \
    __atomic_load_n((ptr), __ATOMIC_ACQUIRE)
#else
#define SF_HIP_P2P_FENCE_SYSTEM() ((void)0)
#define SF_HIP_P2P_STORE_RELEASE_U32(ptr, val) (*(ptr) = (uint32_t)(val))
#define SF_HIP_P2P_LOAD_ACQUIRE_U32(ptr) (*(ptr))
#define SF_HIP_P2P_STORE_RELEASE_U64(ptr, val) (*(ptr) = (uint64_t)(val))
#define SF_HIP_P2P_LOAD_ACQUIRE_U64(ptr) (*(ptr))
#endif

SF_HIP_HOST_DEVICE static inline void sf_hip_p2p_fence_system(void) {
    SF_HIP_P2P_FENCE_SYSTEM();
}

SF_HIP_HOST_DEVICE static inline void sf_hip_p2p_signal_release_u32(
    volatile uint32_t *flag,
    uint32_t value
) {
    SF_HIP_P2P_FENCE_SYSTEM();
    SF_HIP_P2P_STORE_RELEASE_U32(flag, value);
}

SF_HIP_HOST_DEVICE static inline uint32_t sf_hip_p2p_signal_acquire_u32(
    const volatile uint32_t *flag
) {
    return SF_HIP_P2P_LOAD_ACQUIRE_U32(flag);
}

SF_HIP_HOST_DEVICE static inline void sf_hip_p2p_signal_release_u64(
    volatile uint64_t *flag,
    uint64_t value
) {
    SF_HIP_P2P_FENCE_SYSTEM();
    SF_HIP_P2P_STORE_RELEASE_U64(flag, value);
}

SF_HIP_HOST_DEVICE static inline uint64_t sf_hip_p2p_signal_acquire_u64(
    const volatile uint64_t *flag
) {
    return SF_HIP_P2P_LOAD_ACQUIRE_U64(flag);
}

SF_HIP_HOST_DEVICE static inline int sf_hip_p2p_signal_reached_u32(
    const volatile uint32_t *flag,
    uint32_t target_epoch
) {
    if (flag == NULL) {
        return 0;
    }
    uint32_t v = sf_hip_p2p_signal_acquire_u32(flag);
    return ((int32_t)(v - target_epoch) >= 0) ? 1 : 0;
}

/* Signal local arrival at the next epoch; returns the new target epoch. */
SF_HIP_HOST_DEVICE static inline uint32_t sf_hip_p2p_barrier_arrive(SfHipP2pBarrier *bar) {
    bar->epoch += 1u;
    sf_hip_p2p_signal_release_u32(bar->peer_flags[bar->local_rank], bar->epoch);
    return bar->epoch;
}

/* Non-blocking check whether all peers have reached `target_epoch`. */
SF_HIP_HOST_DEVICE static inline int sf_hip_p2p_barrier_all_reached(
    const SfHipP2pBarrier *bar,
    uint32_t target_epoch
) {
    if (bar == NULL) {
        return 0;
    }
    for (uint32_t r = 0u; r < bar->world_size; ++r) {
        if (!sf_hip_p2p_signal_reached_u32(bar->peer_flags[r], target_epoch)) {
            return 0;
        }
    }
    return 1;
}

static inline SfStatus sf_hip_ring_init(
    SfHipRingDesc *ring,
    uint32_t world_size,
    uint32_t rank
) {
    if (ring == NULL || world_size == 0u || world_size > SF_HIP_COMM_MAX_RANKS
        || rank >= world_size) {
        return SF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->world_size = world_size;
    ring->rank = rank;
    ring->prev_rank = (rank + world_size - 1u) % world_size;
    ring->next_rank = (rank + 1u) % world_size;
    ring->total_steps = (world_size > 1u) ? (2u * (world_size - 1u)) : 0u;
    return SF_OK;
}

static inline void sf_hip_ring_chunk_bounds(
    uint64_t total_bytes,
    uint32_t world_size,
    uint32_t chunk_id,
    uint64_t *out_offset,
    uint64_t *out_len
) {
    if (world_size == 0u || chunk_id >= world_size) {
        if (out_offset != NULL) {
            *out_offset = 0u;
        }
        if (out_len != NULL) {
            *out_len = 0u;
        }
        return;
    }
    uint64_t base = total_bytes / (uint64_t)world_size;
    uint64_t rem = total_bytes % (uint64_t)world_size;
    uint64_t cid = (uint64_t)chunk_id;
    if (out_offset != NULL) {
        *out_offset = cid * base + ((cid < rem) ? cid : rem);
    }
    if (out_len != NULL) {
        *out_len = base + ((cid < rem) ? 1u : 0u);
    }
}

/* Compute exact send/recv chunk indices and byte ranges for ring step `step_index`. */
static inline SfStatus sf_hip_ring_step_plan(
    const SfHipRingDesc *ring,
    uint32_t step_index,
    uint64_t total_bytes,
    SfHipRingStepPlan *out_plan
) {
    if (ring == NULL || out_plan == NULL || ring->world_size == 0u
        || ring->rank >= ring->world_size || step_index >= ring->total_steps) {
        return SF_ERR_INVALID_ARG;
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

    sf_hip_ring_chunk_bounds(
        total_bytes, w, out_plan->send_chunk,
        &out_plan->send_offset_bytes, &out_plan->send_len_bytes
    );
    sf_hip_ring_chunk_bounds(
        total_bytes, w, out_plan->recv_chunk,
        &out_plan->recv_offset_bytes, &out_plan->recv_len_bytes
    );
    return SF_OK;
}

static inline SfStatus sf_hip_pp_stage_ring_init(
    SfHipPpStageRingDesc *desc,
    uint32_t pp_size,
    uint32_t pp_rank,
    uint32_t prev_rank,
    uint32_t next_rank,
    uint32_t transport,
    uint32_t num_slots,
    uint64_t slot_bytes
) {
    if (desc == NULL || pp_size == 0u || pp_rank >= pp_size
        || num_slots == 0u || num_slots > SF_HIP_PP_MAX_SLOTS || slot_bytes == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    if (pp_rank == 0u && prev_rank != SF_HIP_PP_NO_PEER) {
        return SF_ERR_INVALID_ARG;
    }
    if (pp_rank > 0u && prev_rank == SF_HIP_PP_NO_PEER) {
        return SF_ERR_INVALID_ARG;
    }
    if ((pp_rank + 1u) == pp_size && next_rank != SF_HIP_PP_NO_PEER) {
        return SF_ERR_INVALID_ARG;
    }
    if ((pp_rank + 1u) < pp_size && next_rank == SF_HIP_PP_NO_PEER) {
        return SF_ERR_INVALID_ARG;
    }
    memset(desc, 0, sizeof(*desc));
    desc->pp_size = pp_size;
    desc->pp_rank = pp_rank;
    desc->prev_rank = prev_rank;
    desc->next_rank = next_rank;
    desc->transport = transport;
    desc->num_slots = num_slots;
    desc->slot_bytes = slot_bytes;
    return SF_OK;
}

static inline int sf_hip_pp_stage_has_prev(const SfHipPpStageRingDesc *desc) {
    return (desc != NULL && desc->prev_rank != SF_HIP_PP_NO_PEER) ? 1 : 0;
}

static inline int sf_hip_pp_stage_has_next(const SfHipPpStageRingDesc *desc) {
    return (desc != NULL && desc->next_rank != SF_HIP_PP_NO_PEER) ? 1 : 0;
}

static inline uint32_t sf_hip_pp_stage_slot_index(
    const SfHipPpStageRingDesc *desc,
    uint64_t microbatch_seq
) {
    if (desc == NULL || desc->num_slots == 0u) {
        return 0u;
    }
    return (uint32_t)(microbatch_seq % (uint64_t)desc->num_slots);
}

static inline SfStatus sf_hip_pp_stage_acquire_recv(
    SfHipPpStageRingDesc *desc,
    uint64_t payload_bytes,
    uint32_t *out_slot,
    uint64_t *out_buf_ptr,
    uint64_t *out_sig_ptr,
    uint64_t *out_seq
) {
    if (desc == NULL || payload_bytes == 0u || desc->num_slots == 0u
        || desc->num_slots > SF_HIP_PP_MAX_SLOTS) {
        return SF_ERR_INVALID_ARG;
    }
    if (!sf_hip_pp_stage_has_prev(desc)) {
        return SF_ERR_UNSUPPORTED;
    }
    if (payload_bytes > desc->slot_bytes) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    uint64_t seq = desc->next_recv_seq;
    uint32_t slot = sf_hip_pp_stage_slot_index(desc, seq);
    desc->next_recv_seq = seq + 1u;
    if (out_slot != NULL) {
        *out_slot = slot;
    }
    if (out_buf_ptr != NULL) {
        *out_buf_ptr = desc->recv_slot_ptrs[slot];
    }
    if (out_sig_ptr != NULL) {
        *out_sig_ptr = desc->recv_signal_ptrs[slot];
    }
    if (out_seq != NULL) {
        *out_seq = seq;
    }
    return SF_OK;
}

static inline SfStatus sf_hip_pp_stage_acquire_send(
    SfHipPpStageRingDesc *desc,
    uint64_t payload_bytes,
    uint32_t *out_slot,
    uint64_t *out_buf_ptr,
    uint64_t *out_sig_ptr,
    uint64_t *out_seq
) {
    if (desc == NULL || payload_bytes == 0u || desc->num_slots == 0u
        || desc->num_slots > SF_HIP_PP_MAX_SLOTS) {
        return SF_ERR_INVALID_ARG;
    }
    if (!sf_hip_pp_stage_has_next(desc)) {
        return SF_ERR_UNSUPPORTED;
    }
    if (payload_bytes > desc->slot_bytes) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    uint64_t seq = desc->next_send_seq;
    uint32_t slot = sf_hip_pp_stage_slot_index(desc, seq);
    desc->next_send_seq = seq + 1u;
    if (out_slot != NULL) {
        *out_slot = slot;
    }
    if (out_buf_ptr != NULL) {
        *out_buf_ptr = desc->send_slot_ptrs[slot];
    }
    if (out_sig_ptr != NULL) {
        *out_sig_ptr = desc->send_signal_ptrs[slot];
    }
    if (out_seq != NULL) {
        *out_seq = seq;
    }
    return SF_OK;
}

static inline void sf_hip_pp_stage_reset_seq(SfHipPpStageRingDesc *desc) {
    if (desc != NULL) {
        desc->next_recv_seq = 0u;
        desc->next_send_seq = 0u;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* SF_HIP_COMM_H */
