/*
 * test_tp_pp_comm.h — Shared C11 / C++17 host unit tests for:
 *   - primitives/common/sf_comm_topo.h
 *   - primitives/hip/sf_hip_comm.h
 *   - primitives/cuda/sf_cuda_comm.h (SfCudaPpStageRingDesc)
 */
#ifndef SF_TEST_TP_PP_COMM_H
#define SF_TEST_TP_PP_COMM_H

#include "sf_comm_topo.h"
#include "sf_cuda_comm.h"
#include "sf_hip_comm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef SF_TP_PP_ASSERT
#define SF_TP_PP_ASSERT(cond)                                               \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)
#endif

static void sf_test_verify_grid(uint32_t tp, uint32_t pp, uint32_t ep, uint32_t transport) {
    uint32_t world = tp * pp * ep;
    for (uint32_t g = 0u; g < world; ++g) {
        SfTopoCoords c;
        SF_TP_PP_ASSERT(sf_topo_decompose_rank(tp, pp, ep, g, &c) == SF_OK);
        SF_TP_PP_ASSERT(c.global_rank == g);
        SF_TP_PP_ASSERT(c.tp_rank < tp && c.pp_rank < pp && c.ep_rank < ep);

        uint32_t recomposed = UINT32_MAX;
        SF_TP_PP_ASSERT(sf_topo_global_rank(tp, pp, ep, c.tp_rank, c.pp_rank, c.ep_rank, &recomposed)
                        == SF_OK);
        SF_TP_PP_ASSERT(recomposed == g);

        SfTopologyConfig cfg;
        SF_TP_PP_ASSERT(sf_topo_init_config(&cfg, tp, pp, ep, g, transport, SF_KV_GROUP_EVEN_SHARD)
                        == SF_OK);
        if (sf_topo_is_roce_transport(transport)) {
            cfg.rendezvous_addr = "198.51.100.10";
            cfg.rendezvous_port = 29500u;
        }
        SF_TP_PP_ASSERT(sf_topo_validate(&cfg) == SF_OK);

        /* TP group peers must have size tp, contain g at index tp_rank, and share pp/ep. */
        uint32_t peers[SF_COMM_MAX_RANKS];
        uint32_t count = 0u;
        SF_TP_PP_ASSERT(sf_topo_tp_group_peers(&cfg, peers, SF_COMM_MAX_RANKS, &count) == SF_OK);
        SF_TP_PP_ASSERT(count == tp);
        SF_TP_PP_ASSERT(peers[c.tp_rank] == g);
        for (uint32_t t = 0u; t < tp; ++t) {
            SfTopoCoords pc;
            SF_TP_PP_ASSERT(sf_topo_decompose_rank(tp, pp, ep, peers[t], &pc) == SF_OK);
            SF_TP_PP_ASSERT(pc.tp_rank == t && pc.pp_rank == c.pp_rank && pc.ep_rank == c.ep_rank);
        }

        /* PP prev/next stage boundaries and rank linkage. */
        SF_TP_PP_ASSERT(sf_topo_is_first_pp_stage(&cfg) == (c.pp_rank == 0u ? 1 : 0));
        SF_TP_PP_ASSERT(sf_topo_is_last_pp_stage(&cfg) == ((c.pp_rank + 1u) == pp ? 1 : 0));

        uint32_t prev = sf_topo_pp_prev_rank(&cfg);
        uint32_t next = sf_topo_pp_next_rank(&cfg);
        if (c.pp_rank == 0u) {
            SF_TP_PP_ASSERT(prev == SF_COMM_INVALID_RANK);
        } else {
            SfTopoCoords prev_c;
            SF_TP_PP_ASSERT(sf_topo_decompose_rank(tp, pp, ep, prev, &prev_c) == SF_OK);
            SF_TP_PP_ASSERT(prev_c.pp_rank == c.pp_rank - 1u
                            && prev_c.tp_rank == c.tp_rank
                            && prev_c.ep_rank == c.ep_rank);
        }
        if (c.pp_rank + 1u == pp) {
            SF_TP_PP_ASSERT(next == SF_COMM_INVALID_RANK);
        } else {
            SfTopoCoords next_c;
            SF_TP_PP_ASSERT(sf_topo_decompose_rank(tp, pp, ep, next, &next_c) == SF_OK);
            SF_TP_PP_ASSERT(next_c.pp_rank == c.pp_rank + 1u
                            && next_c.tp_rank == c.tp_rank
                            && next_c.ep_rank == c.ep_rank);
        }
    }
}

static void sf_test_comm_topo_grids_and_validation(void) {
    /* Pure TP (TP2, TP4, TP8), pure PP (PP2, PP4, PP8), and hybrid grids. */
    sf_test_verify_grid(2u, 1u, 1u, SF_COMM_ROCE);
    sf_test_verify_grid(4u, 1u, 1u, SF_COMM_PCIE_P2P);
    sf_test_verify_grid(8u, 1u, 1u, SF_COMM_NVLINK);
    sf_test_verify_grid(1u, 2u, 1u, SF_COMM_PCIE_P2P);
    sf_test_verify_grid(1u, 4u, 1u, SF_COMM_PCIE_P2P);
    sf_test_verify_grid(1u, 8u, 1u, SF_COMM_ROCE);
    sf_test_verify_grid(2u, 2u, 1u, SF_COMM_PCIE_P2P);
    sf_test_verify_grid(4u, 2u, 1u, SF_COMM_PCIE_P2P);
    sf_test_verify_grid(2u, 4u, 1u, SF_COMM_ROCE_MULTI);
    sf_test_verify_grid(2u, 2u, 2u, SF_COMM_NVLINK);
    sf_test_verify_grid(8u, 2u, 1u, SF_COMM_NVLINK);

    /* Explicit negative validation cases. */
    SfTopologyConfig bad;
    SF_TP_PP_ASSERT(sf_topo_init_config(&bad, 2u, 2u, 1u, 3u, SF_COMM_PCIE_P2P, SF_KV_GROUP_EVEN_SHARD)
                    == SF_OK);
    SF_TP_PP_ASSERT(sf_topo_validate(&bad) == SF_OK);

    /* Short peer buffer fails with SF_ERR_BUFFER_TOO_SMALL. */
    uint32_t small_peers[1];
    SF_TP_PP_ASSERT(sf_topo_tp_group_peers(&bad, small_peers, 1u, NULL) == SF_ERR_BUFFER_TOO_SMALL);

    /* Bad ABI header. */
    SfTopologyConfig abi_bad = bad;
    abi_bad.struct_size = 4u;
    SF_TP_PP_ASSERT(sf_topo_validate(&abi_bad) == SF_ERR_ABI_MISMATCH);

    /* World size > 1 with SF_COMM_NONE rejected. */
    SfTopologyConfig no_comm = bad;
    no_comm.comm_transport = SF_COMM_NONE;
    SF_TP_PP_ASSERT(sf_topo_validate(&no_comm) == SF_ERR_INVALID_ARG);

    /* RoCE without rendezvous addr/port rejected. */
    SfTopologyConfig bad_roce = bad;
    bad_roce.comm_transport = SF_COMM_ROCE;
    SF_TP_PP_ASSERT(sf_topo_validate(&bad_roce) == SF_ERR_INVALID_ARG);
    bad_roce.rendezvous_addr = "198.51.100.10";
    SF_TP_PP_ASSERT(sf_topo_validate(&bad_roce) == SF_ERR_INVALID_ARG);
    bad_roce.rendezvous_port = 29500u;
    SF_TP_PP_ASSERT(sf_topo_validate(&bad_roce) == SF_OK);

    /* Inconsistent global_rank vs (tp_rank, pp_rank, ep_rank) rejected. */
    SfTopologyConfig bad_rank = bad;
    bad_rank.global_rank = 1u;
    SF_TP_PP_ASSERT(sf_topo_validate(&bad_rank) == SF_ERR_INVALID_ARG);

    /* Exceeding SF_COMM_MAX_RANKS rejected. */
    uint32_t out_g = 0u;
    SF_TP_PP_ASSERT(sf_topo_global_rank(8u, 4u, 1u, 0u, 0u, 0u, &out_g) == SF_ERR_INVALID_ARG);
}

static void sf_test_kv_sharding_and_pp_layers(void) {
    /* EVEN_SHARD: 8 KV heads across TP4 -> 2 each. */
    for (uint32_t r = 0u; r < 4u; ++r) {
        SfTopologyConfig cfg;
        SF_TP_PP_ASSERT(sf_topo_init_config(&cfg, 4u, 1u, 1u, r, SF_COMM_PCIE_P2P, SF_KV_GROUP_EVEN_SHARD)
                        == SF_OK);
        SfTopoKvShard sh;
        SF_TP_PP_ASSERT(sf_topo_kv_shard(&cfg, 8u, &sh) == SF_OK);
        SF_TP_PP_ASSERT(sh.head_start == r * 2u && sh.head_count == 2u && sh.total_heads == 8u);
        /* Non-divisible 6 KV heads must fail in EVEN_SHARD mode. */
        SF_TP_PP_ASSERT(sf_topo_kv_shard(&cfg, 6u, &sh) == SF_ERR_INVALID_ARG);
    }

    /* REPLICATED: 4 KV heads across TP8 -> every rank holds all 4 heads. */
    for (uint32_t r = 0u; r < 8u; ++r) {
        SfTopologyConfig cfg;
        SF_TP_PP_ASSERT(sf_topo_init_config(&cfg, 8u, 1u, 1u, r, SF_COMM_NVLINK, SF_KV_GROUP_REPLICATED)
                        == SF_OK);
        SfTopoKvShard sh;
        SF_TP_PP_ASSERT(sf_topo_kv_shard(&cfg, 4u, &sh) == SF_OK);
        SF_TP_PP_ASSERT(sh.head_start == 0u && sh.head_count == 4u);
    }

    /* UNEVEN_SPLIT: 6 KV heads across TP4 -> [0,2), [2,4), [4,5), [5,6). */
    const uint32_t exp_start[4] = {0u, 2u, 4u, 5u};
    const uint32_t exp_count[4] = {2u, 2u, 1u, 1u};
    for (uint32_t r = 0u; r < 4u; ++r) {
        uint32_t st = 0u;
        uint32_t ct = 0u;
        SF_TP_PP_ASSERT(sf_topo_kv_uneven_split_default(4u, r, 6u, &st, &ct) == SF_OK);
        SF_TP_PP_ASSERT(st == exp_start[r] && ct == exp_count[r]);

        SfTopologyConfig cfg;
        SF_TP_PP_ASSERT(sf_topo_init_config(&cfg, 4u, 1u, 1u, r, SF_COMM_PCIE_P2P, SF_KV_GROUP_UNEVEN_SPLIT)
                        == SF_OK);
        cfg.kv_group_start = st;
        cfg.kv_group_count = ct;
        SfTopoKvShard sh;
        SF_TP_PP_ASSERT(sf_topo_kv_shard(&cfg, 6u, &sh) == SF_OK);
        SF_TP_PP_ASSERT(sh.head_start == exp_start[r] && sh.head_count == exp_count[r]);

        /* Out-of-bounds uneven split rejected. */
        cfg.kv_group_count = 6u;
        if (r > 0u) {
            SF_TP_PP_ASSERT(sf_topo_kv_shard(&cfg, 6u, &sh) == SF_ERR_INVALID_ARG);
        }
    }
    /* Fewer KV heads than TP ranks rejected for default uneven split. */
    uint32_t dummy_s = 0u;
    uint32_t dummy_c = 0u;
    SF_TP_PP_ASSERT(sf_topo_kv_uneven_split_default(8u, 0u, 4u, &dummy_s, &dummy_c) == SF_ERR_INVALID_ARG);

    /* Balanced PP layer splits across PP2, PP4, PP8 (even + remainder cases). */
    const uint32_t cases[][2] = {
        {32u, 2u},
        {36u, 4u},
        {30u, 4u},
        {64u, 8u},
        {61u, 8u}
    };
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        uint32_t total = cases[i][0];
        uint32_t pp = cases[i][1];
        uint32_t cursor = 0u;
        uint32_t min_cnt = UINT32_MAX;
        uint32_t max_cnt = 0u;
        for (uint32_t s = 0u; s < pp; ++s) {
            SfTopoLayerRange lr;
            SF_TP_PP_ASSERT(sf_topo_pp_layer_range(total, pp, s, &lr) == SF_OK);
            SF_TP_PP_ASSERT(lr.layer_start == cursor);
            SF_TP_PP_ASSERT(lr.layer_end == lr.layer_start + lr.layer_count);
            SF_TP_PP_ASSERT(lr.total_layers == total);
            SF_TP_PP_ASSERT(lr.layer_count >= 1u);
            if (lr.layer_count < min_cnt) {
                min_cnt = lr.layer_count;
            }
            if (lr.layer_count > max_cnt) {
                max_cnt = lr.layer_count;
            }
            cursor = lr.layer_end;
        }
        SF_TP_PP_ASSERT(cursor == total);
        SF_TP_PP_ASSERT((max_cnt - min_cnt) <= 1u);
    }

    /* Fewer layers than PP stages rejected. */
    SfTopoLayerRange bad_lr;
    SF_TP_PP_ASSERT(sf_topo_pp_layer_range(4u, 8u, 0u, &bad_lr) == SF_ERR_INVALID_ARG);
}

static void sf_test_simulate_ring_and_hd_schedules(void) {
    const uint32_t sizes[3] = {2u, 4u, 8u};
    enum { N_ELEMS = 19 };

    for (size_t si = 0u; si < 3u; ++si) {
        uint32_t w = sizes[si];
        uint32_t expected[N_ELEMS];
        uint32_t ring_buf[8][N_ELEMS];
        uint32_t hd_buf[8][N_ELEMS];
        memset(expected, 0, sizeof(expected));

        for (uint32_t r = 0u; r < w; ++r) {
            for (uint32_t e = 0u; e < N_ELEMS; ++e) {
                uint32_t val = (r + 1u) * 100u + e;
                ring_buf[r][e] = val;
                hd_buf[r][e] = val;
                expected[e] += val;
            }
        }

        /* Simulate full ring-allreduce using sf_comm_ring_step_plan(). */
        SfCommRingDesc rings[8];
        for (uint32_t r = 0u; r < w; ++r) {
            SF_TP_PP_ASSERT(sf_comm_ring_init(&rings[r], w, r) == SF_OK);
        }
        for (uint32_t step = 0u; step < rings[0].total_steps; ++step) {
            uint32_t next_buf[8][N_ELEMS];
            memcpy(next_buf, ring_buf, sizeof(next_buf));
            for (uint32_t r = 0u; r < w; ++r) {
                SfCommRingStepPlan p;
                SF_TP_PP_ASSERT(sf_comm_ring_step_plan(&rings[r], step, N_ELEMS, &p) == SF_OK);
                uint32_t src = rings[r].prev_rank;
                for (uint64_t k = 0u; k < p.recv_len_bytes; ++k) {
                    uint64_t idx = p.recv_offset_bytes + k;
                    if (p.is_allgather == 0u) {
                        next_buf[r][idx] = ring_buf[r][idx] + ring_buf[src][idx];
                    } else {
                        next_buf[r][idx] = ring_buf[src][idx];
                    }
                }
            }
            memcpy(ring_buf, next_buf, sizeof(ring_buf));
        }
        for (uint32_t r = 0u; r < w; ++r) {
            SF_TP_PP_ASSERT(memcmp(ring_buf[r], expected, sizeof(expected)) == 0);
        }

        /* Simulate full halving-doubling allreduce using sf_comm_hd_step_plan(). */
        SfCommHdDesc hds[8];
        for (uint32_t r = 0u; r < w; ++r) {
            SF_TP_PP_ASSERT(sf_comm_hd_init(&hds[r], w, r) == SF_OK);
        }
        for (uint32_t step = 0u; step < hds[0].total_steps; ++step) {
            uint32_t next_buf[8][N_ELEMS];
            memcpy(next_buf, hd_buf, sizeof(next_buf));
            for (uint32_t r = 0u; r < w; ++r) {
                SfCommHdStepPlan p;
                SF_TP_PP_ASSERT(sf_comm_hd_step_plan(&hds[r], step, N_ELEMS, &p) == SF_OK);
                uint32_t peer = p.peer_rank;
                SfCommHdStepPlan peer_p;
                SF_TP_PP_ASSERT(sf_comm_hd_step_plan(&hds[peer], step, N_ELEMS, &peer_p) == SF_OK);
                /* Symmetry check: peer sends exactly what r receives. */
                SF_TP_PP_ASSERT(peer_p.peer_rank == r);
                SF_TP_PP_ASSERT(peer_p.send_offset_bytes == p.recv_offset_bytes);
                SF_TP_PP_ASSERT(peer_p.send_len_bytes == p.recv_len_bytes);
                for (uint64_t k = 0u; k < p.recv_len_bytes; ++k) {
                    uint64_t idx = p.recv_offset_bytes + k;
                    if (p.is_allgather == 0u) {
                        next_buf[r][idx] = hd_buf[r][idx] + hd_buf[peer][idx];
                    } else {
                        next_buf[r][idx] = hd_buf[peer][idx];
                    }
                }
            }
            memcpy(hd_buf, next_buf, sizeof(hd_buf));
        }
        for (uint32_t r = 0u; r < w; ++r) {
            SF_TP_PP_ASSERT(memcmp(hd_buf[r], expected, sizeof(expected)) == 0);
        }

        /* Direct-P2P plan covers all peers and partitions total_bytes cleanly. */
        uint64_t own_sum = 0u;
        for (uint32_t r = 0u; r < w; ++r) {
            SfCommDirectP2pPlan dp;
            SF_TP_PP_ASSERT(sf_comm_direct_p2p_plan(w, r, 4099u, &dp) == SF_OK);
            SF_TP_PP_ASSERT(dp.peer_count == w - 1u);
            for (uint32_t i = 0u; i < dp.peer_count; ++i) {
                SF_TP_PP_ASSERT(dp.peer_ranks[i] != r && dp.peer_ranks[i] < w);
            }
            own_sum += dp.own_chunk_len;
        }
        SF_TP_PP_ASSERT(own_sum == 4099u);
    }

    /* Non-power-of-two halving-doubling rejected. */
    SfCommHdDesc bad_hd;
    SF_TP_PP_ASSERT(sf_comm_hd_init(&bad_hd, 3u, 0u) == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_comm_hd_init(&bad_hd, 6u, 0u) == SF_ERR_INVALID_ARG);

    /* Advisory selector smoke check. */
    SF_TP_PP_ASSERT(sf_comm_select_schedule(1u, 1024u, SF_COMM_NONE) == SF_COMM_SCHED_NONE);
    SF_TP_PP_ASSERT(sf_comm_select_schedule(2u, 16384u, SF_COMM_PCIE_P2P) == SF_COMM_SCHED_DIRECT_P2P);
    SF_TP_PP_ASSERT(sf_comm_select_schedule(4u, 1048576u, SF_COMM_ROCE) == SF_COMM_SCHED_HALVING_DOUBLING);
    SF_TP_PP_ASSERT(sf_comm_select_schedule(8u, 16777216u, SF_COMM_NVLINK) == SF_COMM_SCHED_RING);
    SF_TP_PP_ASSERT(sf_comm_select_schedule(3u, 1048576u, SF_COMM_PCIE_P2P) == SF_COMM_SCHED_RING);
}

static void sf_test_hip_comm_and_cuda_pp_stage(void) {
    /* HIP PeerSlots (8 ranks) & OwnerSlots. */
    SfHipPeerSlotsDesc hpeers;
    SF_TP_PP_ASSERT(sf_hip_peer_slots_init(&hpeers, 8u, 3u, SF_COMM_PCIE_P2P, 8192u) == SF_OK);
    for (uint32_t r = 0u; r < 8u; ++r) {
        SF_TP_PP_ASSERT(sf_hip_peer_slots_set_peer(&hpeers, r, 0x10000ull + r * 0x1000ull,
                                                   0x20000ull + r * 64ull) == SF_OK);
    }
    SF_TP_PP_ASSERT(sf_hip_peer_slots_init(&hpeers, 9u, 0u, SF_COMM_PCIE_P2P, 8192u) == SF_ERR_INVALID_ARG);

    SfHipOwnerSlotsDesc hown;
    SF_TP_PP_ASSERT(sf_hip_owner_slots_init(&hown, 4u, 2u, 0x90000ull) == SF_OK);
    SF_TP_PP_ASSERT(hown.owner_rank == 2u && hown.staging_ptr == 0x90000ull);

    /* HIP P2P epoch barrier across 8 ranks + UINT32_MAX -> 0 wrap-around. */
    uint32_t hflags[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    uint32_t *hptrs[8];
    for (uint32_t r = 0u; r < 8u; ++r) {
        hptrs[r] = &hflags[r];
    }
    SfHipP2pBarrier hbar;
    SF_TP_PP_ASSERT(sf_hip_p2p_barrier_init(&hbar, 8u, 0u, hptrs) == SF_OK);
    uint32_t ep = sf_hip_p2p_barrier_arrive(&hbar);
    SF_TP_PP_ASSERT(ep == 1u && !sf_hip_p2p_barrier_all_reached(&hbar, ep));
    for (uint32_t r = 1u; r < 8u; ++r) {
        hflags[r] = 1u;
    }
    SF_TP_PP_ASSERT(sf_hip_p2p_barrier_all_reached(&hbar, ep));

    hbar.epoch = UINT32_MAX;
    for (uint32_t r = 0u; r < 8u; ++r) {
        hflags[r] = UINT32_MAX;
    }
    uint32_t wrap_ep = sf_hip_p2p_barrier_arrive(&hbar);
    SF_TP_PP_ASSERT(wrap_ep == 0u && !sf_hip_p2p_barrier_all_reached(&hbar, wrap_ep));
    for (uint32_t r = 1u; r < 8u; ++r) {
        hflags[r] = 0u;
    }
    SF_TP_PP_ASSERT(sf_hip_p2p_barrier_all_reached(&hbar, wrap_ep));

    /* HIP Ring across TP2, TP4, TP8. */
    const uint32_t ring_ws[3] = {2u, 4u, 8u};
    for (size_t i = 0u; i < 3u; ++i) {
        uint32_t w = ring_ws[i];
        SfHipRingDesc hr;
        SF_TP_PP_ASSERT(sf_hip_ring_init(&hr, w, w - 1u) == SF_OK);
        SF_TP_PP_ASSERT(hr.total_steps == 2u * (w - 1u) && hr.next_rank == 0u);
        uint64_t sum = 0u;
        for (uint32_t c = 0u; c < w; ++c) {
            uint64_t off = 0u;
            uint64_t len = 0u;
            sf_hip_ring_chunk_bounds(2051u, w, c, &off, &len);
            sum += len;
        }
        SF_TP_PP_ASSERT(sum == 2051u);
        SfHipRingStepPlan hp;
        SF_TP_PP_ASSERT(sf_hip_ring_step_plan(&hr, 0u, 2051u, &hp) == SF_OK);
        SF_TP_PP_ASSERT(hp.is_allgather == 0u);
        SF_TP_PP_ASSERT(sf_hip_ring_step_plan(&hr, w - 1u, 2051u, &hp) == SF_OK);
        SF_TP_PP_ASSERT(hp.is_allgather == 1u);
    }

    /* HIP & CUDA double-buffered PP stage rings across TP2xPP4 (8 ranks). */
    for (uint32_t g = 0u; g < 8u; ++g) {
        SfTopologyConfig cfg;
        SF_TP_PP_ASSERT(sf_topo_init_config(&cfg, 2u, 4u, 1u, g, SF_COMM_PCIE_P2P, SF_KV_GROUP_EVEN_SHARD)
                        == SF_OK);
        uint32_t prev = sf_topo_pp_prev_rank(&cfg);
        uint32_t next = sf_topo_pp_next_rank(&cfg);

        SfHipPpStageRingDesc hpp;
        SfCudaPpStageRingDesc cpp;
        SF_TP_PP_ASSERT(sf_hip_pp_stage_ring_init(&hpp, cfg.pp_size, cfg.pp_rank, prev, next,
                                                  cfg.comm_transport, 2u, 65536u) == SF_OK);
        SF_TP_PP_ASSERT(sf_cuda_pp_stage_ring_init(&cpp, cfg.pp_size, cfg.pp_rank, prev, next,
                                                   cfg.comm_transport, 2u, 65536u) == SF_OK);

        for (uint32_t s = 0u; s < 2u; ++s) {
            hpp.recv_slot_ptrs[s] = 0xA00000ull + s * 65536ull;
            hpp.send_slot_ptrs[s] = 0xB00000ull + s * 65536ull;
            hpp.recv_signal_ptrs[s] = 0xC00000ull + s * 64ull;
            hpp.send_signal_ptrs[s] = 0xD00000ull + s * 64ull;

            cpp.recv_slot_ptrs[s] = 0xA00000ull + s * 65536ull;
            cpp.send_slot_ptrs[s] = 0xB00000ull + s * 65536ull;
            cpp.recv_signal_ptrs[s] = 0xC00000ull + s * 64ull;
            cpp.send_signal_ptrs[s] = 0xD00000ull + s * 64ull;
        }

        uint32_t slot = 99u;
        uint64_t buf = 0u;
        uint64_t sig = 0u;
        uint64_t seq = 99u;

        if (cfg.pp_rank == 0u) {
            SF_TP_PP_ASSERT(!sf_hip_pp_stage_has_prev(&hpp) && !sf_cuda_pp_stage_has_prev(&cpp));
            SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_recv(&hpp, 4096u, &slot, &buf, &sig, &seq)
                            == SF_ERR_UNSUPPORTED);
            SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_recv(&cpp, 4096u, &slot, &buf, &sig, &seq)
                            == SF_ERR_UNSUPPORTED);
        } else {
            for (uint64_t mb = 0u; mb < 5u; ++mb) {
                SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_recv(&hpp, 4096u, &slot, &buf, &sig, &seq) == SF_OK);
                SF_TP_PP_ASSERT(slot == (uint32_t)(mb & 1u) && seq == mb
                                && buf == hpp.recv_slot_ptrs[slot] && sig == hpp.recv_signal_ptrs[slot]);
                SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_recv(&cpp, 4096u, &slot, &buf, &sig, &seq) == SF_OK);
                SF_TP_PP_ASSERT(slot == (uint32_t)(mb & 1u) && seq == mb
                                && buf == cpp.recv_slot_ptrs[slot] && sig == cpp.recv_signal_ptrs[slot]);
            }
            SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_recv(&hpp, 65537u, &slot, &buf, &sig, &seq)
                            == SF_ERR_BUFFER_TOO_SMALL);
            SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_recv(&cpp, 65537u, &slot, &buf, &sig, &seq)
                            == SF_ERR_BUFFER_TOO_SMALL);
        }

        if (cfg.pp_rank + 1u == cfg.pp_size) {
            SF_TP_PP_ASSERT(!sf_hip_pp_stage_has_next(&hpp) && !sf_cuda_pp_stage_has_next(&cpp));
            SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_send(&hpp, 4096u, &slot, &buf, &sig, &seq)
                            == SF_ERR_UNSUPPORTED);
            SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_send(&cpp, 4096u, &slot, &buf, &sig, &seq)
                            == SF_ERR_UNSUPPORTED);
        } else {
            for (uint64_t mb = 0u; mb < 5u; ++mb) {
                SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_send(&hpp, 4096u, &slot, &buf, &sig, &seq) == SF_OK);
                SF_TP_PP_ASSERT(slot == (uint32_t)(mb & 1u) && seq == mb
                                && buf == hpp.send_slot_ptrs[slot] && sig == hpp.send_signal_ptrs[slot]);
                SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_send(&cpp, 4096u, &slot, &buf, &sig, &seq) == SF_OK);
                SF_TP_PP_ASSERT(slot == (uint32_t)(mb & 1u) && seq == mb
                                && buf == cpp.send_slot_ptrs[slot] && sig == cpp.send_signal_ptrs[slot]);
            }
            SF_TP_PP_ASSERT(sf_hip_pp_stage_acquire_send(&hpp, 65537u, &slot, &buf, &sig, &seq)
                            == SF_ERR_BUFFER_TOO_SMALL);
            SF_TP_PP_ASSERT(sf_cuda_pp_stage_acquire_send(&cpp, 65537u, &slot, &buf, &sig, &seq)
                            == SF_ERR_BUFFER_TOO_SMALL);
        }

        sf_hip_pp_stage_reset_seq(&hpp);
        sf_cuda_pp_stage_reset_seq(&cpp);
        SF_TP_PP_ASSERT(hpp.next_recv_seq == 0u && hpp.next_send_seq == 0u);
        SF_TP_PP_ASSERT(cpp.next_recv_seq == 0u && cpp.next_send_seq == 0u);
    }

    /* Reject malformed PP boundary peers. */
    SfHipPpStageRingDesc bad_hpp;
    SfCudaPpStageRingDesc bad_cpp;
    SF_TP_PP_ASSERT(sf_hip_pp_stage_ring_init(&bad_hpp, 2u, 0u, 0u, 1u, SF_COMM_PCIE_P2P, 2u, 4096u)
                    == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_cuda_pp_stage_ring_init(&bad_cpp, 2u, 1u, 0u, 2u, SF_COMM_PCIE_P2P, 2u, 4096u)
                    == SF_ERR_INVALID_ARG);
}

static void sf_test_ring_edge_guards_and_topo_size(void) {
    /* 1. sf_topo_validate accepts larger compatible same-major struct_size and rejects short/bad major. */
    SfTopologyConfig topo;
    SF_TP_PP_ASSERT(sf_topo_init_config(&topo, 2u, 1u, 1u, 0u, SF_COMM_PCIE_P2P, SF_KV_GROUP_EVEN_SHARD)
                    == SF_OK);
    topo.struct_size = (uint32_t)sizeof(SfTopologyConfig) + 16u;
    topo.abi_version = (SF_ABI_VERSION_MAJOR << 16u) | 1u;
    SF_TP_PP_ASSERT(sf_topo_validate(&topo) == SF_OK);
    topo.struct_size = (uint32_t)sizeof(SfTopologyConfig) - 4u;
    SF_TP_PP_ASSERT(sf_topo_validate(&topo) == SF_ERR_ABI_MISMATCH);
    topo.struct_size = (uint32_t)sizeof(SfTopologyConfig);
    topo.abi_version = 2u << 16u;
    SF_TP_PP_ASSERT(sf_topo_validate(&topo) == SF_ERR_ABI_MISMATCH);

    /* 2. Zero group_size, chunk_id >= group_size, and NULL outputs across common/CUDA/HIP rings. */
    uint64_t off = 999u, len = 999u;
    sf_comm_ring_chunk_bounds(1024u, 0u, 0u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);
    off = 999u; len = 999u;
    sf_cuda_ring_chunk_bounds(1024u, 0u, 0u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);
    off = 999u; len = 999u;
    sf_hip_ring_chunk_bounds(1024u, 0u, 0u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);

    off = 999u; len = 999u;
    sf_comm_ring_chunk_bounds(1024u, 4u, 4u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);
    off = 999u; len = 999u;
    sf_cuda_ring_chunk_bounds(1024u, 4u, 4u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);
    off = 999u; len = 999u;
    sf_hip_ring_chunk_bounds(1024u, 4u, 4u, &off, &len);
    SF_TP_PP_ASSERT(off == 0u && len == 0u);

    /* NULL out pointers must be safe on both invalid and valid calls. */
    sf_comm_ring_chunk_bounds(1024u, 0u, 0u, NULL, NULL);
    sf_cuda_ring_chunk_bounds(1024u, 0u, 0u, NULL, NULL);
    sf_hip_ring_chunk_bounds(1024u, 0u, 0u, NULL, NULL);
    uint64_t o_c = 0u, o_cu = 0u, o_h = 0u, l_c = 0u, l_cu = 0u, l_h = 0u;
    sf_comm_ring_chunk_bounds(19u, 4u, 2u, &o_c, NULL);
    sf_cuda_ring_chunk_bounds(19u, 4u, 2u, &o_cu, NULL);
    sf_hip_ring_chunk_bounds(19u, 4u, 2u, &o_h, NULL);
    SF_TP_PP_ASSERT(o_c == 10u && o_cu == 10u && o_h == 10u);
    sf_comm_ring_chunk_bounds(19u, 4u, 2u, NULL, &l_c);
    sf_cuda_ring_chunk_bounds(19u, 4u, 2u, NULL, &l_cu);
    sf_hip_ring_chunk_bounds(19u, 4u, 2u, NULL, &l_h);
    SF_TP_PP_ASSERT(l_c == 5u && l_cu == 5u && l_h == 5u);

    /* 3. Ring init bounds (incl. CUDA MAX_RANKS) and malformed step-plan guard. */
    SfCommRingDesc cr;
    SfCudaRingDesc cur;
    SfHipRingDesc hr;
    SF_TP_PP_ASSERT(sf_comm_ring_init(&cr, SF_COMM_MAX_RANKS + 1u, 0u) == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_cuda_ring_init(&cur, SF_CUDA_COMM_MAX_RANKS + 1u, 0u) == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_hip_ring_init(&hr, SF_HIP_COMM_MAX_RANKS + 1u, 0u) == SF_ERR_INVALID_ARG);

    memset(&cr, 0, sizeof(cr)); cr.total_steps = 2u;
    memset(&cur, 0, sizeof(cur)); cur.total_steps = 2u;
    memset(&hr, 0, sizeof(hr)); hr.total_steps = 2u;
    SfCommRingStepPlan cp;
    SfCudaRingStepPlan cup;
    SfHipRingStepPlan hp;
    SF_TP_PP_ASSERT(sf_comm_ring_step_plan(&cr, 0u, 256u, &cp) == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_cuda_ring_step_plan(&cur, 0u, 256u, &cup) == SF_ERR_INVALID_ARG);
    SF_TP_PP_ASSERT(sf_hip_ring_step_plan(&hr, 0u, 256u, &hp) == SF_ERR_INVALID_ARG);
}

static void run_tp_pp_comm_tests(int *tests_run) {
    sf_test_comm_topo_grids_and_validation();
    sf_test_kv_sharding_and_pp_layers();
    sf_test_simulate_ring_and_hd_schedules();
    sf_test_hip_comm_and_cuda_pp_stage();
    sf_test_ring_edge_guards_and_topo_size();
    if (tests_run != NULL) {
        *tests_run += 5;
    }
}

#endif /* SF_TEST_TP_PP_COMM_H */
