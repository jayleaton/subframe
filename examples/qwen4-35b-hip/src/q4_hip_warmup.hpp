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
#ifdef Q4_ENABLE_TP2
    /* TP=2 prewarms its own Q4Tp2GraphCache via q4_tp2_prewarm_graphs; avoid
     * running the TP=1 q4_hip_backend_step_orig warmup across TP ranks. */
    (void)opt_dr; (void)err; (void)err_cap;
    return SF_OK;
#else
    if (be->comm.enabled != 0u) return SF_OK;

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

        /* Derive target warmup shape symmetrically across PP stages without
         * depending on opt_dr->active (which is 0 on non-terminal PP stages). */
        const int use_verify = (opt_dr != nullptr);
        const int dr_active = (opt_dr != nullptr && opt_dr->active != 0u);
        uint32_t max_w = 0u;
        if (use_verify) {
            max_w = (opt_dr->cfg.block_size > 1u) ? (opt_dr->cfg.block_size - 1u) : 7u;
            if (params->max_draft_width > 0u && params->max_draft_width < max_w) {
                max_w = params->max_draft_width;
            }
        }
        const uint32_t v_rows = use_verify ? (max_w + 1u) : 1u;
        const uint32_t mode = use_verify ? SF_STEP_VERIFY_REPLAY : SF_STEP_DECODE;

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
            be->warmup_defer_instantiate = cap_only;
            SfStatus st = q4_backend_step(be, &in, &out, nullptr, err, err_cap);
            be->warmup_capture_only = 0u;
            be->warmup_defer_instantiate = 0u;
            if (st == SF_OK && !cap_only && mode == SF_STEP_VERIFY_REPLAY) {
                uint32_t zeros[8] = {0};
                (void)q4_backend_slot_commit_batch(be, sids, zeros, nb);
            }
            return st;
        };

        /* Execute c=1 greedy once to warm GPU shader/driver state, then capture all remaining
         * c=1..n_warm greedy + sampled + drafter graphs and instantiate them in parallel! */
        for (uint32_t nb = 1u; nb <= n_alloc; ++nb) {
            if (nb * v_rows > 64u) continue;
            const uint8_t co0 = (nb == 1u) ? 0u : 1u;
            if ((s = warm_step(nb, 0u, co0)) != SF_OK) goto cleanup;
            if ((s = warm_step(nb, 64u, 1u)) != SF_OK) goto cleanup;
        }

        if (dr_active && max_w > 0u) {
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
                const uint8_t co = (nb == 1u) ? 0u : 1u;
                be->warmup_capture_only = co;
                be->warmup_defer_instantiate = co;
                s = q4_backend_draft_propose(be, opt_dr, &din, &dout, err, err_cap);
                be->warmup_capture_only = 0u;
                be->warmup_defer_instantiate = 0u;
                if (s != SF_OK) goto cleanup;
            }
        }

        struct GraphInstJob { hipGraph_t g; hipGraphExec_t *dst; };
        std::vector<GraphInstJob> jobs;
        jobs.reserve(64u);
        for (uint32_t i = 0u; i < Q4_GRAPH_CACHE_CAP; ++i) {
            if (be->graphs[i].key.valid) {
                if (be->graphs[i].graph != nullptr && be->graphs[i].exec == nullptr)
                    jobs.push_back({ be->graphs[i].graph, &be->graphs[i].exec });
                if (be->graphs[i].graph_b != nullptr && be->graphs[i].exec_b == nullptr)
                    jobs.push_back({ be->graphs[i].graph_b, &be->graphs[i].exec_b });
            }
        }
        if (opt_dr != nullptr) {
            for (uint32_t i = 0u; i < Q4_DF_GRAPH_CAP; ++i) {
                if (opt_dr->graphs[i].key.valid && opt_dr->graphs[i].graph != nullptr && opt_dr->graphs[i].exec == nullptr)
                    jobs.push_back({ opt_dr->graphs[i].graph, &opt_dr->graphs[i].exec });
            }
        }
        if (!jobs.empty()) {
            std::atomic<size_t> next_j{ 0u };
            std::atomic<int> first_err{ (int)hipSuccess };
            unsigned hw = std::thread::hardware_concurrency();
            uint32_t nt = (hw > 0u) ? ((hw < 8u) ? hw : 8u) : 4u;
            if (jobs.size() < nt) nt = (uint32_t)jobs.size();
            const int dev = (int)be->device_index;
            auto worker = [&]() {
                (void)hipSetDevice(dev);
                for (;;) {
                    const size_t idx = next_j.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= jobs.size()) break;
                    hipError_t e = hipGraphInstantiate(jobs[idx].dst, jobs[idx].g, nullptr, nullptr, 0);
                    if (e != hipSuccess) {
                        int exp = (int)hipSuccess;
                        (void)first_err.compare_exchange_strong(exp, (int)e, std::memory_order_relaxed);
                    }
                }
            };
            std::vector<std::thread> ths;
            ths.reserve(nt > 1u ? nt - 1u : 0u);
            for (uint32_t t = 1u; t < nt; ++t) ths.emplace_back(worker);
            worker();
            for (auto &th : ths) if (th.joinable()) th.join();
            const hipError_t fe = (hipError_t)first_err.load(std::memory_order_relaxed);
            if (fe != hipSuccess) {
                snprintf(err, err_cap, "HIP error %d (%s) in parallel hipGraphInstantiate", (int)fe, hipGetErrorString(fe));
                s = SF_ERR_BACKEND;
                goto cleanup;
            }
        }
    }

cleanup:
    be->warmup_capture_only = 0u;
    be->warmup_defer_instantiate = 0u;
    if (s != SF_OK) {
        q4_hip_clear_graphs(be);
        if (opt_dr != nullptr) q4_df_clear_graphs(opt_dr);
    }
    for (uint32_t i = 0u; i < n_alloc; ++i) {
        if (opt_dr != nullptr) (void)q4_backend_draft_reset_slot(be, opt_dr, sids[i]);
        (void)q4_backend_slot_free(be, sids[i]);
    }
    (void)hipStreamSynchronize(be->stream);
    return s;
#endif /* Q4_ENABLE_TP2 */
}

#endif /* Q4_HIP_WARMUP_HPP */
