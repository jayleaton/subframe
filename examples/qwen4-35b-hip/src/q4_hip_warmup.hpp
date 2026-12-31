/*
 * q4_hip_warmup.hpp — Post-load warmup extension (`subframe.warmup.v1`) for Q4Backend.
 * Pre-allocates slot state buffers and captures canonical HIP graphs for target verify/decode
 * and optional DFlash2 drafting before the server reports Ready, leaving active_slots == 0.
 */
#ifndef Q4_HIP_WARMUP_HPP
#define Q4_HIP_WARMUP_HPP

extern "C" SfStatus q4_backend_warmup(
    Q4Backend *be, Q4DrafterBe *opt_dr, const SfWarmupParamsV1 *params,
    char *err, size_t err_cap
) {
    if (be == nullptr || params == nullptr) return SF_ERR_INVALID_ARG;
    if (!be->has_real_weights) return SF_OK;

    uint32_t n_warm = (params->max_batch_slots > 0u && params->max_batch_slots < be->max_slots)
        ? params->max_batch_slots : be->max_slots;
    if (n_warm > 8u) n_warm = 8u;
    if (n_warm == 0u) return SF_OK;

    uint32_t sids[8] = {0};
    uint32_t n_alloc = 0u;
    SfStatus s = SF_OK;
    for (uint32_t i = 0u; i < n_warm; ++i) {
        s = q4_backend_slot_alloc(be, &sids[i], err, err_cap);
        if (s != SF_OK) goto cleanup;
        n_alloc = i + 1u;
    }

    {
        uint32_t toks[64], pos[8], rcs[8], out_toks[64], out_tids[64u * 64u];
        float out_tvals[64u * 64u], out_lse[64];
        for (uint32_t i = 0u; i < 64u; ++i) toks[i] = 100u + (i & 7u);
        for (uint32_t i = 0u; i < 8u; ++i) pos[i] = 1u;

        const int has_dr = (opt_dr != nullptr && opt_dr->active);
        const uint32_t max_w = has_dr
            ? ((opt_dr->cfg.block_size > 1u) ? (opt_dr->cfg.block_size - 1u) : 7u) : 0u;
        const uint32_t v_rows = has_dr ? (max_w + 1u) : 1u;
        const uint32_t mode = has_dr ? SF_STEP_VERIFY_REPLAY : SF_STEP_DECODE;

        auto warm_step = [&](uint32_t nb, uint32_t top_k, uint8_t cap_only) -> SfStatus {
            for (uint32_t b = 0u; b < nb; ++b) rcs[b] = v_rows;
            SfStepInput in{};
            in.struct_size = (uint32_t)sizeof(in);
            in.abi_version = SF_ABI_VERSION;
            in.mode = mode;
            in.flags = (top_k > 0u) ? SF_STEP_FLAG_RETURN_TOPK : 0u;
            in.num_slots = nb;
            in.total_tokens = nb * v_rows;
            in.slot_ids = sids;
            in.pos_offsets = pos;
            in.row_counts = rcs;
            in.token_ids = toks;
            in.top_k = top_k;

            SfStepOutput out{};
            out.struct_size = (uint32_t)sizeof(out);
            out.abi_version = SF_ABI_VERSION;
            out.out_tokens = out_toks;
            out.out_tokens_cap = 64u;
            if (top_k > 0u) {
                out.out_top_ids = out_tids;
                out.out_top_logits = out_tvals;
                out.out_row_lse = out_lse;
                out.out_topk_rows_cap = 64u;
            }
            be->warmup_capture_only = cap_only;
            SfStatus st = q4_backend_step(be, &in, &out, nullptr, err, err_cap);
            be->warmup_capture_only = 0u;
            if (st == SF_OK && !cap_only && mode == SF_STEP_VERIFY_REPLAY) {
                uint32_t zeros[8] = {0};
                (void)q4_backend_slot_commit_batch(be, sids, zeros, nb);
            }
            return st;
        };

        /* Execute c=1 greedy once to warm GPU shader/driver state, then capture+instantiate-only
         * across all c=1..n_warm greedy + sampled shapes (0 wasted GPU launches, 0 mid-flight stalls). */
        for (uint32_t nb = 1u; nb <= n_alloc; ++nb) {
            if (nb * v_rows > 64u) continue;
            const uint8_t co0 = (nb == 1u) ? 0u : 1u;
            if ((s = warm_step(nb, 0u, co0)) != SF_OK) goto cleanup;
            if ((s = warm_step(nb, 64u, 1u)) != SF_OK) goto cleanup;
        }

        if (has_dr && max_w > 0u) {
            uint32_t anchors[8], widths[8], draft_toks[64], out_w[8];
            float confs[64];
            for (uint32_t b = 0u; b < 8u; ++b) { anchors[b] = 100u; widths[b] = max_w; }
            for (uint32_t nb = 1u; nb <= n_alloc; ++nb) {
                if (nb * max_w > 64u) continue;
                SfDraftProposeInput din{};
                din.struct_size = (uint32_t)sizeof(din);
                din.abi_version = SF_ABI_VERSION;
                din.num_slots = nb;
                din.slot_ids = sids;
                din.anchor_tokens = anchors;
                din.pos_offsets = pos;
                din.target_widths = widths;
                SfDraftProposeOutput dout{};
                dout.struct_size = (uint32_t)sizeof(dout);
                dout.abi_version = SF_ABI_VERSION;
                dout.out_draft_tokens = draft_toks;
                dout.out_confidences = confs;
                dout.out_widths = out_w;
                dout.out_tokens_cap = 64u;
                be->warmup_capture_only = (nb == 1u) ? 0u : 1u;
                s = q4_backend_draft_propose(be, opt_dr, &din, &dout, err, err_cap);
                be->warmup_capture_only = 0u;
                if (s != SF_OK) goto cleanup;
            }
        }
    }

cleanup:
    be->warmup_capture_only = 0u;
    for (uint32_t i = 0u; i < n_alloc; ++i) {
        if (opt_dr != nullptr) (void)q4_backend_draft_reset_slot(be, opt_dr, sids[i]);
        (void)q4_backend_slot_free(be, sids[i]);
    }
    (void)hipStreamSynchronize(be->stream);
    return s;
}

#endif /* Q4_HIP_WARMUP_HPP */
