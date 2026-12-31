/*
 * test_core_smoke.c — CPU smoke & ABI contract test for examples/qwen4-35b-hip.
 */
#include "q4_types.h"
#include "subframe_core.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

static void test_ple_hashing(void) {
    Q4Config cfg;
    q4_config_init_defaults(&cfg);
    assert(cfg.ple.layer_id == 1u);
    assert(cfg.ple.table_sizes[0] == 10000019LL);
    assert(cfg.ple.total_rows > 160000000ull);

    int64_t hist[Q4_NGRAM_CTX] = { cfg.ple.eos_token_id, cfg.ple.eos_token_id };
    int64_t next_hist[Q4_NGRAM_CTX] = { 0, 0 };
    uint32_t toks[2] = { 42u, 1337u };
    uint32_t ids1[2u * Q4_NGRAM_HEADS];
    uint32_t ids2[2u * Q4_NGRAM_HEADS];
    q4_ple_hash_ids(&cfg.ple, hist, toks, 2u, ids1, next_hist);
    q4_ple_hash_ids(&cfg.ple, hist, toks, 2u, ids2, NULL);
    assert(memcmp(ids1, ids2, sizeof(ids1)) == 0);
    assert(next_hist[0] == 42LL && next_hist[1] == 1337LL);
    for (uint32_t i = 0u; i < 2u * Q4_NGRAM_HEADS; ++i) {
        assert((uint64_t)ids1[i] < cfg.ple.total_rows);
    }
}

int main(void) {
    test_ple_hashing();

    const SfCoreVtableV1 *vt = sf_core_export_v1();
    assert(vt != NULL);
    assert(vt->abi_version == SF_ABI_VERSION);

    SfIsaCaps isa;
    SfDeviceCaps dev;
    memset(&isa, 0, sizeof(isa));
    memset(&dev, 0, sizeof(dev));
    isa.struct_size = (uint32_t)sizeof(isa);
    isa.abi_version = SF_ABI_VERSION;
    dev.struct_size = (uint32_t)sizeof(dev);
    dev.abi_version = SF_ABI_VERSION;
    /* Verify ABI output-struct short struct_size rejection on probe_caps */
    SfIsaCaps short_isa;
    memset(&short_isa, 0, sizeof(short_isa));
    short_isa.struct_size = 4u;
    assert(vt->probe_caps(0u, &short_isa, &dev) == SF_ERR_INVALID_ARG);
    assert(vt->probe_caps(0u, &isa, &dev) == SF_OK);
    assert(isa.abi_version == SF_ABI_VERSION && dev.abi_version == SF_ABI_VERSION);

    SfCoreCreateParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.struct_size = (uint32_t)sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.max_batch_slots = 4u;
    cp.max_seq_len = 2048u;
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
    desc.abi_version = SF_ABI_VERSION;
    assert(vt->core_describe(core, &desc) == SF_OK);
    assert(desc.physical_layers == 40u);
    assert(desc.vocab_size == 248320u);
    assert((desc.core_cap_flags & SF_CORE_CAP_EXT_DRAFTER) != 0u);
    assert((desc.core_cap_flags & SF_CORE_CAP_LOGITS_TOPK) != 0u);

    uint32_t s0 = 0u, s1 = 0u;
    assert(vt->slot_alloc(core, &s0) == SF_OK);

    /* Prefill + top-K + LSE */
    uint32_t p_toks[4] = { 10u, 20u, 30u, 40u };
    uint32_t pos0 = 0u, rc4 = 4u, out_tok = 0u;
    uint32_t top_ids[8];
    float top_logits[8], lse = 0.0f;
    SfStepInput in;
    SfStepOutput out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.struct_size = (uint32_t)sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = SF_STEP_PREFILL;
    in.flags = SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK;
    in.num_slots = 1u;
    in.total_tokens = 4u;
    in.slot_ids = &s0;
    in.pos_offsets = &pos0;
    in.row_counts = &rc4;
    in.token_ids = p_toks;
    in.top_k = 8u;
    out.struct_size = (uint32_t)sizeof(out);
    out.abi_version = SF_ABI_VERSION;
    out.out_tokens = &out_tok;
    out.out_tokens_cap = 1u;
    out.out_top_ids = top_ids;
    out.out_top_logits = top_logits;
    out.out_row_lse = &lse;
    out.out_topk_rows_cap = 1u;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);

    /* COW clone + verify/commit/rollback + DFlash2 external drafter hooks */
    assert(vt->slot_clone_cow(core, s0, 4u, &s1) == SF_OK);
    SfSlotStats stats;
    memset(&stats, 0, sizeof(stats));
    stats.struct_size = 4u;
    assert(vt->slot_stats(core, &stats) == SF_ERR_INVALID_ARG);
    stats.struct_size = (uint32_t)sizeof(stats);
    stats.abi_version = SF_ABI_VERSION;
    assert(vt->slot_stats(core, &stats) == SF_OK);
    assert(stats.active_slots == 2u);

    SfDraftLoadParams dlp;
    SfDrafterDesc ddesc;
    SfDrafter *dr = NULL;
    memset(&dlp, 0, sizeof(dlp));
    dlp.struct_size = (uint32_t)sizeof(dlp);
    dlp.abi_version = SF_ABI_VERSION;
    dlp.drafter_dir = "nonexistent-drafter-dir";
    dlp.max_draft_width = 7u;
    memset(&ddesc, 0, sizeof(ddesc));
    ddesc.struct_size = 4u;
    assert(vt->draft_load(core, &dlp, &dr, &ddesc) == SF_ERR_INVALID_ARG);
    ddesc.struct_size = (uint32_t)sizeof(ddesc);
    ddesc.abi_version = SF_ABI_VERSION;
    assert(vt->draft_load(core, &dlp, &dr, &ddesc) == SF_OK);
    assert(ddesc.max_draft_width == 7u);
    uint32_t acc = 4u;
    assert(vt->draft_absorb(core, dr, &s0, &acc, 1u) == SF_OK);

    uint32_t anchor = out_tok, dpos = 4u, tw = 5u, ow = 0u, dtoks[8];
    SfDraftProposeInput dpi;
    SfDraftProposeOutput dpo;
    memset(&dpi, 0, sizeof(dpi));
    memset(&dpo, 0, sizeof(dpo));
    dpi.struct_size = (uint32_t)sizeof(dpi);
    dpi.abi_version = SF_ABI_VERSION;
    dpi.num_slots = 1u;
    dpi.slot_ids = &s0;
    dpi.anchor_tokens = &anchor;
    dpi.pos_offsets = &dpos;
    dpi.target_widths = &tw;
    dpo.struct_size = (uint32_t)sizeof(dpo);
    dpo.abi_version = SF_ABI_VERSION;
    dpo.out_widths = &ow;
    dpo.out_draft_tokens = dtoks;
    dpo.out_tokens_cap = 8u;
    assert(vt->draft_propose(core, dr, &dpi, &dpo) == SF_OK);
    assert(ow == 5u);

    assert(vt->slot_snapshot(core, s0) == SF_OK);
    assert(vt->slot_rollback(core, s0) == SF_OK);
    vt->draft_destroy(core, dr);
    assert(vt->slot_free(core, s1) == SF_OK);
    assert(vt->slot_free(core, s0) == SF_OK);
    vt->core_destroy(core);

    /* Verify PP=2 stage topology acceptance (stages 0 & 1) */
    for (uint32_t ppr = 0u; ppr < 2u; ++ppr) {
        SfTopologyConfig topo;
        memset(&topo, 0, sizeof(topo));
        topo.struct_size = (uint32_t)sizeof(topo);
        topo.abi_version = SF_ABI_VERSION;
        topo.tp_size = 1u; topo.pp_size = 2u; topo.ep_size = 1u;
        topo.pp_rank = ppr; topo.world_size = 2u; topo.global_rank = ppr;
        topo.comm_transport = SF_COMM_PCIE_P2P;
        SfCoreCreateParams pcp = cp;
        pcp.topology = &topo;
        SfCore *pcore = NULL;
        assert(vt->core_create(&pcp, &pcore) == SF_OK);
        assert(vt->core_load_weights(pcore, &lp) == SF_OK);
        char cbuf[512]; size_t clen = 0u;
        assert(vt->core_capabilities_json(pcore, cbuf, sizeof(cbuf), &clen) == SF_OK);
        assert(strstr(cbuf, "\"pp_size\":2") != NULL);
        vt->core_destroy(pcore);
    }

    printf("qwen4-35b-hip CPU smoke test PASS\n");
    return 0;
}
