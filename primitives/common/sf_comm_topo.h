/*
 * sf_comm_topo.h — Strictly opt-in multi-rank TP/PP/EP topology math,
 * KV head-group sharding, balanced PP layer partitioning, and backend-agnostic
 * collective schedule helpers (ring, halving-doubling, direct-P2P).
 *
 * Properties:
 *   - Header-only C11 / C++17, zero external dependencies beyond subframe_core.h.
 *   - Canonical rank-grid layout: TP innermost (fastest-varying), EP middle,
 *     PP outermost (slowest-varying):
 *       global_rank = (pp_rank * ep_size + ep_rank) * tp_size + tp_rank
 *   - Supports TP/PP/EP grids up to SF_COMM_MAX_RANKS (16 ranks, covering
 *     TP2..TP8, PP2..PP8, TP2xPP2, TP4xPP2, TP2xPP4, TP8xPP2, etc.).
 *   - Zero heap allocations and zero hidden environment variables.
 */
#ifndef SF_COMM_TOPO_H
#define SF_COMM_TOPO_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_COMM_MAX_RANKS    16u
#define SF_COMM_INVALID_RANK UINT32_MAX

/* Backend-agnostic collective algorithm hint returned by sf_comm_select_schedule(). */
enum SfCommScheduleKind {
    SF_COMM_SCHED_NONE             = 0u,
    SF_COMM_SCHED_DIRECT_P2P       = 1u,
    SF_COMM_SCHED_HALVING_DOUBLING = 2u,
    SF_COMM_SCHED_RING             = 3u
};

/* Decomposed 3D parallelism coordinates for a single global rank. */
typedef struct SfTopoCoords {
    uint32_t tp_rank;
    uint32_t pp_rank;
    uint32_t ep_rank;
    uint32_t global_rank;
} SfTopoCoords;

/* Resolved contiguous KV head-group slice owned by a TP rank. */
typedef struct SfTopoKvShard {
    uint32_t mode;        /* enum SfKvGroupMode */
    uint32_t head_start;  /* inclusive first global KV head/group owned by this rank */
    uint32_t head_count;  /* number of contiguous KV heads/groups owned */
    uint32_t total_heads; /* total global KV heads/groups */
} SfTopoKvShard;

/* Balanced contiguous physical layer range [layer_start, layer_end) for a PP stage. */
typedef struct SfTopoLayerRange {
    uint32_t layer_start;  /* inclusive first physical layer */
    uint32_t layer_count;  /* number of physical layers on this stage */
    uint32_t layer_end;    /* exclusive end layer (layer_start + layer_count) */
    uint32_t total_layers; /* total physical layers in the model */
} SfTopoLayerRange;

/* Backend-agnostic ring-allreduce descriptor (scatter-reduce + allgather). */
typedef struct SfCommRingDesc {
    uint32_t group_size;
    uint32_t local_rank;
    uint32_t prev_rank;   /* rank within group (0..group_size-1) */
    uint32_t next_rank;   /* rank within group (0..group_size-1) */
    uint32_t total_steps; /* 2 * (group_size - 1) */
    uint32_t _pad0;
} SfCommRingDesc;

typedef struct SfCommRingStepPlan {
    uint32_t step_index;
    uint32_t is_allgather; /* 0 = scatter-reduce, 1 = allgather */
    uint32_t send_chunk;
    uint32_t recv_chunk;
    uint64_t send_offset_bytes;
    uint64_t send_len_bytes;
    uint64_t recv_offset_bytes;
    uint64_t recv_len_bytes;
} SfCommRingStepPlan;

/* Power-of-two recursive halving RS + recursive doubling AG (2 * log2(group_size) steps). */
typedef struct SfCommHdDesc {
    uint32_t group_size;
    uint32_t local_rank;
    uint32_t log2_size;
    uint32_t total_steps; /* 2 * log2_size */
} SfCommHdDesc;

typedef struct SfCommHdStepPlan {
    uint32_t step_index;
    uint32_t is_allgather;     /* 0 = recursive halving RS, 1 = recursive doubling AG */
    uint32_t peer_rank;        /* partner rank within group (local_rank ^ distance) */
    uint32_t send_chunk_start; /* first chunk index sent */
    uint32_t send_chunk_count; /* contiguous chunk count sent */
    uint32_t recv_chunk_start; /* first chunk index received */
    uint32_t recv_chunk_count; /* contiguous chunk count received */
    uint32_t _pad0;
    uint64_t send_offset_bytes;
    uint64_t send_len_bytes;
    uint64_t recv_offset_bytes;
    uint64_t recv_len_bytes;
} SfCommHdStepPlan;

/* Direct-P2P peer mesh plan (1-shot all-to-all or 2-shot owned-chunk RS+AG). */
typedef struct SfCommDirectP2pPlan {
    uint32_t group_size;
    uint32_t local_rank;
    uint32_t peer_count;                     /* group_size - 1 */
    uint32_t _pad0;
    uint32_t peer_ranks[SF_COMM_MAX_RANKS];  /* remote ranks ordered cyclically from local_rank + 1 */
    uint64_t own_chunk_offset;               /* owned chunk byte offset for 2-shot P2P */
    uint64_t own_chunk_len;                  /* owned chunk byte length for 2-shot P2P */
} SfCommDirectP2pPlan;

/* ------------------------------------------------------------------------- */
/* Rank-Grid Coordinate Helpers                                              */
/* ------------------------------------------------------------------------- */

static inline int sf_topo_is_roce_transport(uint32_t comm_transport) {
    return comm_transport == SF_COMM_ROCE
        || comm_transport == SF_COMM_ROCE_MULTI
        || comm_transport == SF_COMM_ROCE_RELAY;
}

static inline SfStatus sf_topo_global_rank(
    uint32_t tp_size, uint32_t pp_size, uint32_t ep_size,
    uint32_t tp_rank, uint32_t pp_rank, uint32_t ep_rank,
    uint32_t *out_global_rank
) {
    if (out_global_rank == NULL || tp_size == 0u || pp_size == 0u || ep_size == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    uint64_t world = (uint64_t)tp_size * (uint64_t)pp_size;
    if (world > (uint64_t)SF_COMM_MAX_RANKS) {
        return SF_ERR_INVALID_ARG;
    }
    world *= (uint64_t)ep_size;
    if (world == 0u || world > (uint64_t)SF_COMM_MAX_RANKS
        || tp_rank >= tp_size || pp_rank >= pp_size || ep_rank >= ep_size) {
        return SF_ERR_INVALID_ARG;
    }
    *out_global_rank = (pp_rank * ep_size + ep_rank) * tp_size + tp_rank;
    return SF_OK;
}

static inline SfStatus sf_topo_decompose_rank(
    uint32_t tp_size, uint32_t pp_size, uint32_t ep_size,
    uint32_t global_rank, SfTopoCoords *out_coords
) {
    if (out_coords == NULL || tp_size == 0u || pp_size == 0u || ep_size == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    uint64_t tp_ep = (uint64_t)tp_size * (uint64_t)ep_size;
    if (tp_ep > (uint64_t)SF_COMM_MAX_RANKS) {
        return SF_ERR_INVALID_ARG;
    }
    uint64_t world = tp_ep * (uint64_t)pp_size;
    if (world == 0u || world > (uint64_t)SF_COMM_MAX_RANKS || (uint64_t)global_rank >= world) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_coords, 0, sizeof(*out_coords));
    out_coords->tp_rank = global_rank % tp_size;
    out_coords->ep_rank = (global_rank / tp_size) % ep_size;
    out_coords->pp_rank = global_rank / (uint32_t)tp_ep;
    out_coords->global_rank = global_rank;
    return SF_OK;
}

/* Validate SfTopologyConfig: ABI header, rank grid, transport/rendezvous, and KV mode. */
static inline SfStatus sf_topo_validate(const SfTopologyConfig *topo) {
    if (topo == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (topo->struct_size < (uint32_t)sizeof(SfTopologyConfig)
        || (topo->abi_version >> 16u) != SF_ABI_VERSION_MAJOR) {
        return SF_ERR_ABI_MISMATCH;
    }
    if (topo->tp_size == 0u || topo->pp_size == 0u || topo->ep_size == 0u || topo->world_size == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    uint64_t tp_ep = (uint64_t)topo->tp_size * (uint64_t)topo->ep_size;
    if (tp_ep > (uint64_t)SF_COMM_MAX_RANKS) {
        return SF_ERR_INVALID_ARG;
    }
    uint64_t product = tp_ep * (uint64_t)topo->pp_size;
    if (product != (uint64_t)topo->world_size || topo->world_size > SF_COMM_MAX_RANKS) {
        return SF_ERR_INVALID_ARG;
    }
    if (topo->tp_rank >= topo->tp_size || topo->pp_rank >= topo->pp_size
        || topo->ep_rank >= topo->ep_size || topo->global_rank >= topo->world_size) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t expected_global = (topo->pp_rank * topo->ep_size + topo->ep_rank) * topo->tp_size + topo->tp_rank;
    if (topo->global_rank != expected_global || topo->comm_transport > SF_COMM_ROCE_RELAY) {
        return SF_ERR_INVALID_ARG;
    }
    if (topo->world_size > 1u && topo->comm_transport == SF_COMM_NONE) {
        return SF_ERR_INVALID_ARG;
    }
    if (sf_topo_is_roce_transport(topo->comm_transport)
        && (topo->rendezvous_addr == NULL || topo->rendezvous_addr[0] == '\0'
            || topo->rendezvous_port == 0u)) {
        return SF_ERR_INVALID_ARG;
    }
    if (topo->kv_group_mode > SF_KV_GROUP_UNEVEN_SPLIT
        || (topo->kv_group_mode == SF_KV_GROUP_UNEVEN_SPLIT && topo->kv_group_count == 0u)) {
        return SF_ERR_INVALID_ARG;
    }
    return SF_OK;
}

/* Convenience initializer building a canonical SfTopologyConfig for `global_rank`. */
static inline SfStatus sf_topo_init_config(
    SfTopologyConfig *out_topo,
    uint32_t tp_size, uint32_t pp_size, uint32_t ep_size,
    uint32_t global_rank, uint32_t comm_transport, uint32_t kv_group_mode
) {
    if (out_topo == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    SfTopoCoords coords;
    SfStatus st = sf_topo_decompose_rank(tp_size, pp_size, ep_size, global_rank, &coords);
    if (st != SF_OK) {
        return st;
    }
    memset(out_topo, 0, sizeof(*out_topo));
    out_topo->struct_size = (uint32_t)sizeof(SfTopologyConfig);
    out_topo->abi_version = SF_ABI_VERSION;
    out_topo->tp_size = tp_size;
    out_topo->pp_size = pp_size;
    out_topo->ep_size = ep_size;
    out_topo->tp_rank = coords.tp_rank;
    out_topo->pp_rank = coords.pp_rank;
    out_topo->ep_rank = coords.ep_rank;
    out_topo->world_size = tp_size * pp_size * ep_size;
    out_topo->global_rank = coords.global_rank;
    out_topo->comm_transport = comm_transport;
    out_topo->kv_group_mode = kv_group_mode;
    return SF_OK;
}

/* Populate `out_peers[0..tp_size-1]` with global ranks in this rank's TP group. */
static inline SfStatus sf_topo_tp_group_peers(
    const SfTopologyConfig *topo, uint32_t *out_peers, uint32_t peers_cap, uint32_t *out_count
) {
    SfStatus st = sf_topo_validate(topo);
    if (st != SF_OK) {
        return st;
    }
    if (out_peers == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (peers_cap < topo->tp_size) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    uint32_t base = (topo->pp_rank * topo->ep_size + topo->ep_rank) * topo->tp_size;
    for (uint32_t t = 0u; t < topo->tp_size; ++t) {
        out_peers[t] = base + t;
    }
    if (out_count != NULL) {
        *out_count = topo->tp_size;
    }
    return SF_OK;
}

static inline int sf_topo_is_first_pp_stage(const SfTopologyConfig *topo) {
    return (sf_topo_validate(topo) == SF_OK && topo->pp_rank == 0u) ? 1 : 0;
}

static inline int sf_topo_is_last_pp_stage(const SfTopologyConfig *topo) {
    return (sf_topo_validate(topo) == SF_OK && (topo->pp_rank + 1u) == topo->pp_size) ? 1 : 0;
}

/* Return upstream PP peer's global rank (same tp_rank, ep_rank), or SF_COMM_INVALID_RANK. */
static inline uint32_t sf_topo_pp_prev_rank(const SfTopologyConfig *topo) {
    if (sf_topo_validate(topo) != SF_OK || topo->pp_rank == 0u) {
        return SF_COMM_INVALID_RANK;
    }
    return ((topo->pp_rank - 1u) * topo->ep_size + topo->ep_rank) * topo->tp_size + topo->tp_rank;
}

/* Return downstream PP peer's global rank (same tp_rank, ep_rank), or SF_COMM_INVALID_RANK. */
static inline uint32_t sf_topo_pp_next_rank(const SfTopologyConfig *topo) {
    if (sf_topo_validate(topo) != SF_OK || (topo->pp_rank + 1u) >= topo->pp_size) {
        return SF_COMM_INVALID_RANK;
    }
    return ((topo->pp_rank + 1u) * topo->ep_size + topo->ep_rank) * topo->tp_size + topo->tp_rank;
}

/* ------------------------------------------------------------------------- */
/* KV Head-Group Sharding & PP Physical Layer Partitioning                   */
/* ------------------------------------------------------------------------- */

/* Balanced contiguous uneven split when total_kv_heads >= tp_size; else use REPLICATED. */
static inline SfStatus sf_topo_kv_uneven_split_default(
    uint32_t tp_size, uint32_t tp_rank, uint32_t total_kv_heads,
    uint32_t *out_start, uint32_t *out_count
) {
    if (out_start == NULL || out_count == NULL || tp_size == 0u
        || tp_rank >= tp_size || total_kv_heads < tp_size) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t base = total_kv_heads / tp_size;
    uint32_t rem = total_kv_heads % tp_size;
    *out_start = tp_rank * base + ((tp_rank < rem) ? tp_rank : rem);
    *out_count = base + ((tp_rank < rem) ? 1u : 0u);
    return SF_OK;
}

/* Resolve exact KV head-group ownership for this rank across all SfKvGroupMode variants. */
static inline SfStatus sf_topo_kv_shard(
    const SfTopologyConfig *topo, uint32_t total_kv_heads, SfTopoKvShard *out_shard
) {
    SfStatus st = sf_topo_validate(topo);
    if (st != SF_OK) {
        return st;
    }
    if (out_shard == NULL || total_kv_heads == 0u) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_shard, 0, sizeof(*out_shard));
    out_shard->mode = topo->kv_group_mode;
    out_shard->total_heads = total_kv_heads;

    if (topo->kv_group_mode == SF_KV_GROUP_EVEN_SHARD) {
        if ((total_kv_heads % topo->tp_size) != 0u) {
            return SF_ERR_INVALID_ARG;
        }
        uint32_t per_rank = total_kv_heads / topo->tp_size;
        out_shard->head_start = topo->tp_rank * per_rank;
        out_shard->head_count = per_rank;
        return SF_OK;
    }
    if (topo->kv_group_mode == SF_KV_GROUP_REPLICATED) {
        out_shard->head_start = 0u;
        out_shard->head_count = total_kv_heads;
        return SF_OK;
    }
    /* SF_KV_GROUP_UNEVEN_SPLIT */
    if (topo->kv_group_start >= total_kv_heads
        || topo->kv_group_count > (total_kv_heads - topo->kv_group_start)) {
        return SF_ERR_INVALID_ARG;
    }
    out_shard->head_start = topo->kv_group_start;
    out_shard->head_count = topo->kv_group_count;
    return SF_OK;
}

/* Balanced contiguous physical layer range across pp_size stages (+1 remainder to early stages). */
static inline SfStatus sf_topo_pp_layer_range(
    uint32_t total_layers, uint32_t pp_size, uint32_t pp_rank, SfTopoLayerRange *out_range
) {
    if (out_range == NULL || total_layers == 0u || pp_size == 0u
        || pp_rank >= pp_size || total_layers < pp_size) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t base = total_layers / pp_size;
    uint32_t rem = total_layers % pp_size;
    uint32_t start = pp_rank * base + ((pp_rank < rem) ? pp_rank : rem);
    uint32_t count = base + ((pp_rank < rem) ? 1u : 0u);
    out_range->layer_start = start;
    out_range->layer_count = count;
    out_range->layer_end = start + count;
    out_range->total_layers = total_layers;
    return SF_OK;
}

/* ------------------------------------------------------------------------- */
/* Backend-Agnostic Collective Schedules (Ring, Halving-Doubling, Direct-P2P)*/
/* ------------------------------------------------------------------------- */

static inline void sf_comm_ring_chunk_bounds(
    uint64_t total_bytes, uint32_t group_size, uint32_t chunk_id,
    uint64_t *out_offset, uint64_t *out_len
) {
    if (group_size == 0u || chunk_id >= group_size) {
        if (out_offset != NULL) {
            *out_offset = 0u;
        }
        if (out_len != NULL) {
            *out_len = 0u;
        }
        return;
    }
    uint64_t base = total_bytes / (uint64_t)group_size;
    uint64_t rem = total_bytes % (uint64_t)group_size;
    uint64_t cid = (uint64_t)chunk_id;
    if (out_offset != NULL) {
        *out_offset = cid * base + ((cid < rem) ? cid : rem);
    }
    if (out_len != NULL) {
        *out_len = base + ((cid < rem) ? 1u : 0u);
    }
}

static inline void sf_comm_chunk_span_bytes(
    uint64_t total_bytes, uint32_t group_size, uint32_t chunk_start, uint32_t chunk_count,
    uint64_t *out_offset, uint64_t *out_len
) {
    if (group_size == 0u || chunk_count == 0u || chunk_start >= group_size
        || chunk_count > (group_size - chunk_start)) {
        if (out_offset != NULL) {
            *out_offset = 0u;
        }
        if (out_len != NULL) {
            *out_len = 0u;
        }
        return;
    }
    uint64_t start_off = 0u;
    sf_comm_ring_chunk_bounds(total_bytes, group_size, chunk_start, &start_off, NULL);
    uint32_t end_chunk = chunk_start + chunk_count;
    uint64_t end_off = total_bytes;
    if (end_chunk < group_size) {
        sf_comm_ring_chunk_bounds(total_bytes, group_size, end_chunk, &end_off, NULL);
    }
    if (out_offset != NULL) {
        *out_offset = start_off;
    }
    if (out_len != NULL) {
        *out_len = end_off - start_off;
    }
}

static inline SfStatus sf_comm_ring_init(
    SfCommRingDesc *ring, uint32_t group_size, uint32_t local_rank
) {
    if (ring == NULL || group_size == 0u || group_size > SF_COMM_MAX_RANKS
        || local_rank >= group_size) {
        return SF_ERR_INVALID_ARG;
    }
    memset(ring, 0, sizeof(*ring));
    ring->group_size = group_size;
    ring->local_rank = local_rank;
    ring->prev_rank = (local_rank + group_size - 1u) % group_size;
    ring->next_rank = (local_rank + 1u) % group_size;
    ring->total_steps = (group_size > 1u) ? (2u * (group_size - 1u)) : 0u;
    return SF_OK;
}

static inline SfStatus sf_comm_ring_step_plan(
    const SfCommRingDesc *ring, uint32_t step_index, uint64_t total_bytes,
    SfCommRingStepPlan *out_plan
) {
    if (ring == NULL || out_plan == NULL || ring->group_size == 0u
        || ring->local_rank >= ring->group_size || step_index >= ring->total_steps) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    uint32_t w = ring->group_size;
    uint32_t half = w - 1u;
    out_plan->step_index = step_index;

    if (step_index < half) {
        out_plan->is_allgather = 0u;
        out_plan->send_chunk = (ring->local_rank + w - (step_index % w)) % w;
        out_plan->recv_chunk = (ring->local_rank + w - ((step_index + 1u) % w)) % w;
    } else {
        uint32_t ag = step_index - half;
        out_plan->is_allgather = 1u;
        out_plan->send_chunk = (ring->local_rank + 1u + w - (ag % w)) % w;
        out_plan->recv_chunk = (ring->local_rank + w - (ag % w)) % w;
    }
    sf_comm_ring_chunk_bounds(total_bytes, w, out_plan->send_chunk,
                              &out_plan->send_offset_bytes, &out_plan->send_len_bytes);
    sf_comm_ring_chunk_bounds(total_bytes, w, out_plan->recv_chunk,
                              &out_plan->recv_offset_bytes, &out_plan->recv_len_bytes);
    return SF_OK;
}

/* Initialize a power-of-two halving-doubling schedule (1, 2, 4, 8, or 16 ranks). */
static inline SfStatus sf_comm_hd_init(
    SfCommHdDesc *desc, uint32_t group_size, uint32_t local_rank
) {
    if (desc == NULL || group_size == 0u || group_size > SF_COMM_MAX_RANKS
        || (group_size & (group_size - 1u)) != 0u || local_rank >= group_size) {
        return SF_ERR_INVALID_ARG;
    }
    uint32_t log2_sz = 0u;
    for (uint32_t tmp = group_size; tmp > 1u; tmp >>= 1u) {
        log2_sz += 1u;
    }
    memset(desc, 0, sizeof(*desc));
    desc->group_size = group_size;
    desc->local_rank = local_rank;
    desc->log2_size = log2_sz;
    desc->total_steps = 2u * log2_sz;
    return SF_OK;
}

/* Compute exact partner rank and chunk ranges for halving-doubling step `step_index`. */
static inline SfStatus sf_comm_hd_step_plan(
    const SfCommHdDesc *desc, uint32_t step_index, uint64_t total_bytes,
    SfCommHdStepPlan *out_plan
) {
    if (desc == NULL || out_plan == NULL || step_index >= desc->total_steps) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    uint32_t w = desc->group_size;
    uint32_t r = desc->local_rank;
    uint32_t k = desc->log2_size;
    out_plan->step_index = step_index;

    if (step_index < k) {
        uint32_t mask = w >> (step_index + 1u);
        uint32_t block = w >> step_index;
        uint32_t block_start = r & ~(block - 1u);
        out_plan->is_allgather = 0u;
        out_plan->peer_rank = r ^ mask;
        out_plan->send_chunk_count = mask;
        out_plan->recv_chunk_count = mask;
        if ((r & mask) == 0u) {
            out_plan->recv_chunk_start = block_start;
            out_plan->send_chunk_start = block_start + mask;
        } else {
            out_plan->send_chunk_start = block_start;
            out_plan->recv_chunk_start = block_start + mask;
        }
    } else {
        uint32_t d = step_index - k;
        uint32_t mask = 1u << d;
        uint32_t peer = r ^ mask;
        out_plan->is_allgather = 1u;
        out_plan->peer_rank = peer;
        out_plan->send_chunk_count = mask;
        out_plan->recv_chunk_count = mask;
        out_plan->send_chunk_start = r & ~(mask - 1u);
        out_plan->recv_chunk_start = peer & ~(mask - 1u);
    }
    sf_comm_chunk_span_bytes(total_bytes, w, out_plan->send_chunk_start, out_plan->send_chunk_count,
                             &out_plan->send_offset_bytes, &out_plan->send_len_bytes);
    sf_comm_chunk_span_bytes(total_bytes, w, out_plan->recv_chunk_start, out_plan->recv_chunk_count,
                             &out_plan->recv_offset_bytes, &out_plan->recv_len_bytes);
    return SF_OK;
}

/* Build a direct-P2P peer mesh plan (remote peers in cyclic order + owned 2-shot chunk). */
static inline SfStatus sf_comm_direct_p2p_plan(
    uint32_t group_size, uint32_t local_rank, uint64_t total_bytes,
    SfCommDirectP2pPlan *out_plan
) {
    if (out_plan == NULL || group_size == 0u || group_size > SF_COMM_MAX_RANKS
        || local_rank >= group_size) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->group_size = group_size;
    out_plan->local_rank = local_rank;
    out_plan->peer_count = group_size - 1u;
    for (uint32_t i = 0u; i < out_plan->peer_count; ++i) {
        out_plan->peer_ranks[i] = (local_rank + 1u + i) % group_size;
    }
    sf_comm_ring_chunk_bounds(total_bytes, group_size, local_rank,
                              &out_plan->own_chunk_offset, &out_plan->own_chunk_len);
    return SF_OK;
}

/* Advisory collective schedule selector (pure function, zero env vars). */
static inline uint32_t sf_comm_select_schedule(
    uint32_t group_size, uint64_t payload_bytes, uint32_t comm_transport
) {
    if (group_size <= 1u || comm_transport == SF_COMM_NONE) {
        return SF_COMM_SCHED_NONE;
    }
    int is_p2p = (comm_transport == SF_COMM_PCIE_P2P
                  || comm_transport == SF_COMM_NVLINK
                  || comm_transport == SF_COMM_IPC);
    if (is_p2p && payload_bytes <= (256ull * 1024ull)) {
        return SF_COMM_SCHED_DIRECT_P2P;
    }
    if ((group_size & (group_size - 1u)) == 0u && payload_bytes <= (2ull * 1024ull * 1024ull)) {
        return SF_COMM_SCHED_HALVING_DOUBLING;
    }
    return SF_COMM_SCHED_RING;
}

#ifdef __cplusplus
}
#endif

#endif /* SF_COMM_TOPO_H */
