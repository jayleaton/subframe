/*
 * test_tp2_smoke.c — CPU smoke, SfTopologyConfig validation, and TP=2 rank test
 * for examples/qwen4-35b-hip-tp2.
 */
#include "q4_types.h"
#include "sf_comm_topo.h"
#include "sf_hip_comm.h"
#include "subframe_core.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void run_rank_smoke(uint32_t tp_rank) {
    const SfCoreVtableV1 *vt = sf_core_export_v1();
    assert(vt != NULL);

    SfTopologyConfig topo;
    memset(&topo, 0, sizeof(topo));
    topo.struct_size = (uint32_t)sizeof(topo);
    topo.abi_version = SF_ABI_VERSION;
    topo.tp_size = 2u;
    topo.tp_rank = tp_rank;
    topo.pp_size = 1u;
    topo.pp_rank = 0u;
    topo.ep_size = 1u;
    topo.ep_rank = 0u;
    topo.world_size = 2u;
    topo.global_rank = tp_rank;
    topo.comm_transport = SF_COMM_PCIE_P2P;
    topo.kv_group_mode = SF_KV_GROUP_EVEN_SHARD;
    topo.kv_group_start = tp_rank;
    topo.kv_group_count = 1u;
    topo.rendezvous_port = 29501u;
    topo.rendezvous_addr = "127.0.0.1";

    SfCoreCreateParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.struct_size = (uint32_t)sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.device_index = tp_rank;
    cp.max_batch_slots = 16u;
    cp.max_seq_len = 2048u;
    cp.topology = &topo;

    SfCore *core = NULL;
    assert(vt->core_create(&cp, &core) == SF_OK);
    assert(core != NULL);

    SfWeightLoadParams lp;
    memset(&lp, 0, sizeof(lp));
    lp.struct_size = (uint32_t)sizeof(lp);
    lp.abi_version = SF_ABI_VERSION;
    lp.model_dir = "mock/weights";
    assert(vt->core_load_weights(core, &lp) == SF_OK);

    SfModelDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = (uint32_t)sizeof(desc);
    assert(vt->core_describe(core, &desc) == SF_OK);
    assert(desc.max_batch_slots == 16u);

    /* Verify v1.x extensions: warmup, core_limits, and sampled_draft */
    assert(sf_core_query_extension_v1(NULL) == NULL);
    assert(sf_core_query_extension_v1("subframe.nonexistent.v1") == NULL);
    assert(sf_core_query_extension_v1(SF_EXT_SAMPLED_DRAFT_V1) != NULL);

    const SfWarmupExtV1 *wext = (const SfWarmupExtV1 *)sf_core_query_extension_v1(SF_EXT_WARMUP_V1);
    assert(wext != NULL && wext->core_warmup != NULL);
    SfWarmupParamsV1 wp;
    memset(&wp, 0, sizeof(wp));
    wp.struct_size = (uint32_t)sizeof(wp);
    wp.abi_version = SF_ABI_VERSION;
    wp.max_batch_slots = 16u;
    wp.max_seq_len = 2048u;
    wp.max_draft_width = 7u;
    assert(wext->core_warmup(core, NULL, &wp) == SF_OK);

    SfSlotStats wstats;
    memset(&wstats, 0, sizeof(wstats));
    wstats.struct_size = (uint32_t)sizeof(wstats);
    wstats.abi_version = SF_ABI_VERSION;
    assert(vt->slot_stats(core, &wstats) == SF_OK);
    assert(wstats.active_slots == 0u);

    const SfCoreLimitsExtV1 *lext = (const SfCoreLimitsExtV1 *)sf_core_query_extension_v1(SF_EXT_CORE_LIMITS_V1);
    assert(lext != NULL && lext->core_query_limits != NULL);
    SfCoreLimitsV1 lim;
    memset(&lim, 0, sizeof(lim));
    lim.struct_size = 4u;
    lim.abi_version = SF_ABI_VERSION;
    assert(lext->core_query_limits(core, &lim) == SF_ERR_INVALID_ARG);
    lim.struct_size = (uint32_t)sizeof(lim);
    lim.abi_version = 0u;
    assert(lext->core_query_limits(core, &lim) == SF_ERR_ABI_MISMATCH);
    lim.abi_version = SF_ABI_VERSION;
    assert(lext->core_query_limits(core, &lim) == SF_OK);
    assert(lim.max_verify_tokens == 64u);
    assert(lim.max_logit_rows == 64u);
    assert(lim.max_prefill_tokens == 0u);
    assert(lim.flags == 0u);

    char caps[512];
    size_t clen = 0u;
    assert(vt->core_capabilities_json(core, caps, sizeof(caps), &clen) == SF_OK);
    assert(strstr(caps, "\"tp_size\":2") != NULL);

    uint32_t slots[16];
    uint32_t pos_arr[16], rc_arr[16], tok_arr[16], out_toks[16];
    for (uint32_t i = 0u; i < 16u; ++i) {
        assert(vt->slot_alloc(core, &slots[i]) == SF_OK);
        pos_arr[i] = 0u; rc_arr[i] = 1u; tok_arr[i] = 11u + i; out_toks[i] = 0u;
    }
    SfStepInput in;
    SfStepOutput out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.struct_size = (uint32_t)sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_DECODE;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 16u;
    in.total_tokens = 16u;
    in.slot_ids = slots;
    in.pos_offsets = pos_arr;
    in.row_counts = rc_arr;
    in.token_ids = tok_arr;
    out.struct_size = (uint32_t)sizeof(out);
    out.abi_version = SF_ABI_VERSION;
    out.out_tokens = out_toks;
    out.out_tokens_cap = 16u;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);

    /* Verify 16-slot verify_replay + commit_batch path */
    uint32_t acc[16];
    for (uint32_t i = 0u; i < 16u; ++i) { pos_arr[i] = 1u; acc[i] = 1u; }
    in.mode = SF_STEP_VERIFY_REPLAY;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);
    assert(vt->slot_commit_batch(core, slots, acc, 16u) == SF_OK);

    for (uint32_t i = 0u; i < 16u; ++i) {
        assert(vt->slot_free(core, slots[i]) == SF_OK);
    }
    vt->core_destroy(core);
}

static void run_tp1_slot_cap_smoke(void) {
    const SfCoreVtableV1 *vt = sf_core_export_v1();
    SfCoreCreateParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.struct_size = (uint32_t)sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.max_batch_slots = 16u;
    cp.max_seq_len = 2048u;

    SfCore *core = NULL;
    assert(vt->core_create(&cp, &core) == SF_OK);
    SfWeightLoadParams lp;
    memset(&lp, 0, sizeof(lp));
    lp.struct_size = (uint32_t)sizeof(lp);
    lp.abi_version = SF_ABI_VERSION;
    lp.model_dir = "mock/weights";
    assert(vt->core_load_weights(core, &lp) == SF_OK);

    SfModelDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.struct_size = (uint32_t)sizeof(desc);
    assert(vt->core_describe(core, &desc) == SF_OK);
    assert(desc.max_batch_slots == 8u);

    uint32_t slots[8], extra = 0u;
    uint32_t pos_arr[8], rc_arr[8], tok_arr[8], out_toks[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        assert(vt->slot_alloc(core, &slots[i]) == SF_OK);
        pos_arr[i] = 0u; rc_arr[i] = 1u; tok_arr[i] = 21u + i; out_toks[i] = 0u;
    }
    assert(vt->slot_alloc(core, &extra) == SF_ERR_NO_FREE_SLOTS);
    SfStepInput in;
    SfStepOutput out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.struct_size = (uint32_t)sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_DECODE;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 8u;
    in.total_tokens = 8u;
    in.slot_ids = slots;
    in.pos_offsets = pos_arr;
    in.row_counts = rc_arr;
    in.token_ids = tok_arr;
    out.struct_size = (uint32_t)sizeof(out);
    out.abi_version = SF_ABI_VERSION;
    out.out_tokens = out_toks;
    out.out_tokens_cap = 8u;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);
    for (uint32_t i = 0u; i < 8u; ++i) assert(vt->slot_free(core, slots[i]) == SF_OK);
    vt->core_destroy(core);
}

int main(void) {
    /* Verify sf_comm_topo.h + sf_hip_comm.h integration */
    assert(sf_comm_select_schedule(2u, 16384u, SF_COMM_PCIE_P2P) == SF_COMM_SCHED_DIRECT_P2P);
    assert(sf_comm_select_schedule(2u, 1048576u, SF_COMM_PCIE_P2P) == SF_COMM_SCHED_HALVING_DOUBLING);
    assert(sf_comm_select_schedule(2u, 4194304u, SF_COMM_PCIE_P2P) == SF_COMM_SCHED_RING);

    SfHipPeerSlotsDesc peer;
    assert(sf_hip_peer_slots_init(&peer, 2u, 0u, SF_COMM_PCIE_P2P, 65536u) == SF_OK);
    assert(sf_hip_peer_slots_set_peer(&peer, 1u, 0x1000u, 0x2000u) == SF_OK);
    assert(peer.peer_ptrs[1] == 0x1000u);

    /* Both Rank 0 and Rank 1 create and step cleanly */
    run_rank_smoke(0u);
    run_rank_smoke(1u);
    run_tp1_slot_cap_smoke();

    /* Reject unsupported tp_size = 3 */
    const SfCoreVtableV1 *vt = sf_core_export_v1();
    SfTopologyConfig bad;
    memset(&bad, 0, sizeof(bad));
    bad.struct_size = (uint32_t)sizeof(bad);
    bad.abi_version = SF_ABI_VERSION;
    bad.tp_size = 3u;
    bad.pp_size = 1u;
    bad.ep_size = 1u;
    bad.world_size = 3u;
    bad.comm_transport = SF_COMM_PCIE_P2P;
    bad.kv_group_mode = SF_KV_GROUP_REPLICATED;
    bad.kv_group_count = 2u;
    SfCoreCreateParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.struct_size = (uint32_t)sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.topology = &bad;
    SfCore *core = NULL;
    assert(vt->core_create(&cp, &core) == SF_ERR_UNSUPPORTED);
    assert(core == NULL);

    printf("qwen4-35b-hip-tp2 CPU smoke test PASS\n");
    return 0;
}
