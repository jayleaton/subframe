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
    cp.max_batch_slots = 4u;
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

    char caps[512];
    size_t clen = 0u;
    assert(vt->core_capabilities_json(core, caps, sizeof(caps), &clen) == SF_OK);
    assert(strstr(caps, "\"tp_size\":2") != NULL);

    uint32_t s0 = 0u;
    assert(vt->slot_alloc(core, &s0) == SF_OK);
    uint32_t toks[2] = { 11u, 22u };
    uint32_t pos = 0u, rc = 2u, out_tok = 0u;
    SfStepInput in;
    SfStepOutput out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.struct_size = (uint32_t)sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_PREFILL;
    in.flags = SF_STEP_FLAG_DETERMINISTIC;
    in.num_slots = 1u;
    in.total_tokens = 2u;
    in.slot_ids = &s0;
    in.pos_offsets = &pos;
    in.row_counts = &rc;
    in.token_ids = toks;
    out.struct_size = (uint32_t)sizeof(out);
    out.abi_version = SF_ABI_VERSION;
    out.out_tokens = &out_tok;
    out.out_tokens_cap = 1u;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);
    assert(vt->slot_free(core, s0) == SF_OK);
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
