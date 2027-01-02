/*
 * q4_tp2_forward.hpp — TP=2 40-layer hybrid GDN + Indexed Sparse QSA + PLE + MoE forward pass:
 *   - M=1: 1-launch fused BF16 P2P AllReduce + W10 WMMA HC (`q4_tp2_hc_ar_norm_gates_mix_m1`)
 *   - M=2..64: fused BF16 P2P AllReduce + HC norm/inject + W10 WMMA HC + 3-launch verify MoE
 *   - Prefill (M>=256 even): post-PLE Sequence-Parallel row-sharded HC (half_M RS+norm + half_M HC + AG)
 */
#ifndef Q4_TP2_FORWARD_HPP
#define Q4_TP2_FORWARD_HPP

#include "q4_slot_meta.h"
#include "q4_hip_dflash.hpp"
static_assert(sizeof(Q4SlotExecMeta::qsa_k) / sizeof(uint16_t *) == 16u, "Q4SlotExecMeta must be 16-slot");
static_assert(sizeof(Q4SlotCommitMeta::gdn_ssm) / sizeof(float *) == 16u, "Q4SlotCommitMeta must be 16-slot");
static_assert(sizeof(Q4DfProposeArgs::kv_lens) / sizeof(uint32_t) == 16u, "Q4DfProposeArgs must be 16-slot");
static_assert(sizeof(Q4DfAbsorbArgs::tap_ring) / sizeof(uint16_t *) == 16u, "Q4DfAbsorbArgs must be 16-slot");
#include "q4_hip_fused_exl3.hpp"
#include "q4_tp2_dflash_run.hpp"
#include "q4_hip_fused_hc.hpp"
#include "q4_hip_hc_wmma.hpp"
#include "q4_hip_batch_attn.hpp"
#include "q4_hip_qsa_prefill.hpp"
#include "q4_tp2_gdn_fused.hpp"
#include "q4_tp2_sp.hpp"
#include "q4_tp2_p4_helpers.hpp"

static constexpr uint32_t Q4_TP2_PREFILL_CHUNK = 8192u;

static void q4_tp2_launch_hc_step_out(
    Q4Backend *be, const Q4DevHc &hc, const uint16_t *branch,
    uint16_t **h_cur, uint16_t **h_alt, uint16_t **inj_cur, uint16_t **inj_alt,
    uint16_t *mixed_out, uint32_t M, int skip_norm_inject, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    if (hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        if (M == 1u && !skip_norm_inject) {
            uint16_t *h_out = (branch != nullptr) ? *h_alt : *h_cur;
            q4_w10_hc_norm_gates_mix_m1(*h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, h_out, be->d_x_norm,
                hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, mixed_out, be->w10.hc_work, be->cfg.rms_norm_eps, stream);
            if (branch != nullptr) { uint16_t *t = *h_cur; *h_cur = *h_alt; *h_alt = t; }
            if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
            return;
        }
        if (!skip_norm_inject)
            q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
                *h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, be->d_x_norm,
                hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
        q4_w10_hc_gates_mix_wmma(be->d_x_norm, &hc.w10, be->d_hc_act, inj_out, mixed_out, be->w10.hc_work, M, stream);
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        return;
    }
    const uint16_t *prev_inj = (branch != nullptr) ? *inj_cur : nullptr;
    if (!skip_norm_inject)
        q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
            *h_cur, branch, prev_inj, be->d_x_norm, hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
    q4_project<1>(be->d_x_norm, hc.down, be->d_hc_down, be->d_xh, M, stream);
    if (hc.has_inject) q4_project<1>(be->d_x_norm, hc.inject, be->d_hc_inj_f32, be->d_xh, M, stream);
    const uint32_t gw = be->cfg.hc_lowrank + (hc.has_inject ? be->cfg.hc_count : 0u);
    q4_hc_gates_kernel<<<(M * gw + 255u) / 256u, 256u, 0, stream>>>(
        be->d_hc_down, hc.has_inject ? be->d_hc_inj_f32 : nullptr,
        be->d_hc_act, hc.has_inject ? *inj_cur : nullptr, M, be->cfg.hc_lowrank, be->cfg.hc_count);
    q4_project<1>(be->d_hc_act, hc.up, be->d_hc_up, be->d_xh, M, stream);
    q4_hc_mix_kernel<<<(M * D + 255u) / 256u, 256u, 0, stream>>>(
        be->d_hc_up, be->d_x_norm, mixed_out, M, be->cfg.hc_count, D);
}

static inline int q4_tp2_ar_and_hc(
    Q4Backend *be, const Q4DevHc &hc, int has_pending_ar, int rs_already_pushed, int has_pending_branch,
    uint16_t **h_cur, uint16_t **h_alt, uint16_t **inj_cur, uint16_t **inj_alt,
    uint16_t **mixed_out, uint32_t *sp_mixed_slot,
    uint32_t M, int sp_active, int sp_planar, uint32_t half_M, uint32_t r0_sp, int do_ag,
    Q4EventProf &ep, hipStream_t stream, const uint32_t *d_actual_M = nullptr,
    uint16_t *const *tap_rings = nullptr, const uint32_t *tap_pos = nullptr, uint32_t tap_slot = 0u,
    int8_t *mixed_q = nullptr, float *mixed_sc = nullptr
) {
    const uint32_t D = be->cfg.hidden_size;
    const bool w10_ok = (hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u);
    *mixed_out = be->d_mixed;
#ifdef Q4_ENABLE_TP2
    if (sp_active && sp_planar && w10_ok) {
        if (has_pending_ar && !rs_already_pushed) {
            const size_t n = (size_t)half_M * D;
            const size_t slot_u16 = be->comm.slot_bytes / sizeof(uint16_t);
            uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
            if (blocks > 32u) blocks = 32u;
            q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
                be->d_branch_f32 + (size_t)(1u - be->comm.rank) * n, (uint16_t *)be->comm.peer_recv,
                be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                slot_u16, n);
        }
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        uint16_t *lm = be->d_mixed, *pm = nullptr;
        if (do_ag) {
            *sp_mixed_slot ^= 1u;
            const size_t off = (size_t)(*sp_mixed_slot) * be->comm.mixed_slot_u16;
            lm = be->comm.local_mixed + off; pm = be->comm.peer_mixed + off; *mixed_out = lm;
        }
        q4_tp2_sp_hc_planar_step(
            be->d_branch_f32 + (size_t)r0_sp * D, (const uint16_t *)be->comm.local_recv,
            be->d_x_norm, be->d_hc_down, hc.hc_norm, &hc.w10, *inj_cur, inj_out,
            reinterpret_cast<int8_t *>(be->d_hc_act), be->d_hc_inj_f32,
            lm + (size_t)r0_sp * D, do_ag ? (pm + (size_t)r0_sp * D) : nullptr, be->comm.ag_tmp,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), half_M, be->cfg.rms_norm_eps,
            has_pending_ar, stream);
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        ep.mark(Q4_PH_HC, stream); return 0;
    }
    if (sp_active) {
        const size_t sp_iu8_need = (((size_t)half_M * 8192u + 255u) & ~size_t(255u)) + (size_t)half_M * 256u;
        if (w10_ok && half_M >= 128u && be->comm.local_mixed != nullptr && be->comm.peer_mixed != nullptr
            && ((size_t)(half_M * 2u) * D) <= be->comm.mixed_slot_u16
            && be->w10.arena != nullptr && be->w10.arena_bytes >= sp_iu8_need) {
            uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
            uint16_t *lm = be->d_mixed, *pm = nullptr;
            if (do_ag) {
                *sp_mixed_slot ^= 1u;
                const size_t off = (size_t)(*sp_mixed_slot) * be->comm.mixed_slot_u16;
                lm = be->comm.local_mixed + off; pm = be->comm.peer_mixed + off; *mixed_out = lm;
            }
            q4_tp2_sp_hc_fused(&be->comm, be->d_branch_f32, &hc.w10, hc.hc_norm, *h_cur, *inj_cur, inj_out,
                be->d_x_norm, be->d_hc_act, lm, pm, half_M, D, be->cfg.rms_norm_eps,
                has_pending_ar, rs_already_pushed, do_ag, &be->w10, stream);
            if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
            ep.mark(Q4_PH_HC, stream); return 0;
        }
        int skip = 0;
        if (has_pending_ar) {
            q4_tp2_rs_hc_norm_inject_bf16(&be->comm, be->d_branch_f32, *h_cur, *inj_cur, be->d_x_norm,
                hc.hc_norm, half_M, D, be->cfg.rms_norm_eps, rs_already_pushed, stream);
            skip = 1; ep.mark(Q4_PH_TP2_AR, stream);
        }
        q4_tp2_launch_hc_step_out(be, hc, nullptr, h_cur, h_alt, inj_cur, inj_alt,
            be->d_mixed + (size_t)r0_sp * D, half_M, skip, stream);
        ep.mark(Q4_PH_HC, stream);
        if (do_ag) { q4_tp2_allgather_bf16(&be->comm, be->d_mixed, half_M, D, stream); ep.mark(Q4_PH_TP2_AR, stream); }
        return 0;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M == 1u) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        q4_tp2_hc_ar_norm_gates_mix_m1(*h_cur, be->d_branch_f32, *inj_cur, *h_alt, be->d_x_norm,
            hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps,
            (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), stream);
        { uint16_t *t = *h_cur; *h_cur = *h_alt; *h_alt = t; }
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        ep.mark(Q4_PH_HC, stream); return 0;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M >= 2u && M <= 64u && be->comm.hc_x_q != nullptr) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(*h_cur, be->d_branch_f32, *inj_cur, be->d_x_norm,
            be->comm.hc_x_q, be->comm.hc_x_sc, hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed,
            be->w10.hc_work, be->cfg.rms_norm_eps, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), M, rs_already_pushed, d_actual_M,
            tap_rings, tap_pos, tap_slot, (M <= 16u) ? mixed_q : nullptr, (M <= 16u) ? mixed_sc : nullptr, stream);
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        ep.mark(Q4_PH_HC, stream); return ((tap_rings != nullptr) ? 1 : 0) | ((M <= 16u && mixed_q != nullptr) ? 2 : 0);
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M > 64u && ((size_t)M * D * sizeof(uint16_t)) <= be->comm.slot_bytes) {
        q4_tp2_ar_hc_norm_inject_bf16(&be->comm, be->d_branch_f32, *h_cur, *inj_cur, be->d_x_norm,
            hc.hc_norm, M, D, be->cfg.rms_norm_eps, stream);
        ep.mark(Q4_PH_TP2_AR, stream);
        q4_tp2_launch_hc_step_out(be, hc, nullptr, h_cur, h_alt, inj_cur, inj_alt, be->d_mixed, M, 1, stream);
        ep.mark(Q4_PH_HC, stream); return 0;
    }
#else
    (void)rs_already_pushed; (void)sp_mixed_slot; (void)d_actual_M; (void)tap_rings; (void)tap_pos; (void)tap_slot;
    (void)sp_active; (void)sp_planar; (void)half_M; (void)r0_sp; (void)do_ag; (void)w10_ok; (void)mixed_q; (void)mixed_sc;
#endif
    int pending_b = has_pending_branch;
    if (has_pending_ar) {
        q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, D, stream);
        pending_b = 1; ep.mark(Q4_PH_TP2_AR, stream);
    }
    q4_tp2_launch_hc_step_out(be, hc, pending_b ? be->d_branch_bf16 : nullptr,
        h_cur, h_alt, inj_cur, inj_alt, be->d_mixed, M, 0, stream);
    ep.mark(Q4_PH_HC, stream); return 0;
}

static void q4_launch_forward_chunk(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *pos_offsets,
    const uint32_t *row_counts, uint32_t num_slots, uint32_t M,
    int is_verify, int is_sparse, int want_logits, int all_row_logits,
    uint32_t top_k, uint64_t *ph_ns, hipStream_t stream
) {
    Q4EventProf ep;
    ep.begin(ph_ns != nullptr, stream);
    const uint32_t D = be->cfg.hidden_size;
    const int is_tp2 = (be->comm.enabled != 0u);
    const bool use_meta = (M <= 64u && num_slots <= 16u);
    const bool collapse_ns = (use_meta && is_verify && num_slots >= 2u);
    const uint32_t meta_ns = collapse_ns ? ((M < 16u) ? M : 16u) : num_slots;
    const uint32_t half_M = (M + 1u) >> 1u;
    const bool sp_eligible = (is_tp2 && !use_meta && M >= 256u && (half_M * 2u) <= Q4_TP2_PREFILL_CHUNK
                              && D == 2048u && be->cfg.hc_count == 4u
                              && ((size_t)half_M * D * sizeof(uint16_t)) <= (be->comm.slot_bytes - (1024u * 1024u)));
#ifdef Q4_ENABLE_TP2
    const uint32_t r0_sp = be->comm.rank * half_M;
    const Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    const bool use_in64 = (use_meta && is_tp2 && D == 2048u && p4 != nullptr && p4->d_in64 != nullptr);
    const uint32_t *d_tok_p = use_in64 ? p4->d_in64->tokens : be->d_token_ids;
    const uint32_t *d_pos_p = use_in64 ? p4->d_in64->pos : be->d_pos;
    uint16_t *const *d_rng_p = use_in64 ? p4->d_in64->rings : be->d_slot_rings;
    const Q4SlotExecMeta *d_meta_p = use_in64 ? &p4->d_in64->slot_meta : be->d_slot_meta;
    uint16_t *d_ple_p = use_in64 ? p4->d_in64->ple_emb : be->d_ple_emb;
    const uint32_t *d_act_m = (use_in64 && is_verify) ? &p4->d_in64->actual_M : nullptr;
#else
    const uint32_t r0_sp = 0u; const bool use_in64 = false;
    const uint32_t *d_tok_p = be->d_token_ids, *d_pos_p = be->d_pos, *d_act_m = nullptr;
    uint16_t *const *d_rng_p = be->d_slot_rings;
    const Q4SlotExecMeta *d_meta_p = be->d_slot_meta;
    uint16_t *d_ple_p = be->d_ple_emb;
#endif

#ifdef Q4_ENABLE_TP2
    if (is_verify && use_in64 && meta_ns > 0u)
        q4_tp2_slot_snapshot_in64_k<<<dim3(be->local_gdn_layers + 6u, meta_ns), 256u, 0, stream>>>(
            (be->topo.tp_rank == 0u) ? p4->d_in64_map : nullptr, p4->d_in64,
            be->local_gdn_layers, (3u * be->gdn_conv_ch) >> 3u, (9u * 8192u) >> 3u);
#endif
    /* 1. Token Embedding -> [M, 4, D] BF16 */
    if (be->embed_kind == Q4_PROJ_INT8_W32) q4_embed_int8_w32_kernel<<<M, 256u, 0, stream>>>((const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales, d_tok_p, be->d_h, M, be->cfg.hc_count, D);
    else q4_embed_bf16_kernel<<<M, 256u, 0, stream>>>((const uint16_t *)be->embed_w, d_tok_p, be->d_h, M, be->cfg.hc_count, D);

    uint16_t *h_cur = be->d_h, *h_alt = be->d_h_alt;
    uint16_t *inj_cur = be->d_hc_inj, *inj_alt = be->d_hc_inj + (size_t)M * 4u;
    uint16_t *mixed_cur = be->d_mixed;
    uint32_t sp_mixed_slot = 0u;
    int have_pending_branch = 0, have_pending_tp2_ar = 0, have_rs_pushed = 0, sp_active = 0, sp_planar = 0;
    auto activate_sp = [&]() {
        sp_active = 1;
        h_cur += (size_t)r0_sp * 4u * D; h_alt += (size_t)r0_sp * 4u * D;
        inj_cur += (size_t)r0_sp * 4u; inj_alt += (size_t)r0_sp * 4u;
#ifdef Q4_ENABLE_TP2
        if (half_M >= 128u && half_M <= 4096u && be->comm.local_mixed != nullptr
            && be->comm.peer_mixed != nullptr && be->comm.ag_tmp != nullptr
            && ((size_t)(half_M * 2u) * D) <= be->comm.mixed_slot_u16
            && be->layers[0].ahc.w10.dn_q != nullptr && be->final_hc.w10.dn_q != nullptr) {
            sp_planar = 1;
            q4_tp2_sp_hc_planar_init(h_cur, be->d_x_norm, be->d_hc_down, half_M, be->cfg.rms_norm_eps, stream);
        }
#endif
    };
    if (sp_eligible && (M & 1u)) {
        (void)hipMemsetAsync(be->d_h + (size_t)M * 4u * D, 0, (size_t)4u * D * 2u, stream);
        (void)hipMemsetAsync(be->d_hc_inj + (size_t)M * 4u, 0, 8u, stream);
        (void)hipMemsetAsync(be->d_branch_f32 + (size_t)M * D, 0, (size_t)D * 4u, stream);
    }
#ifdef Q4_ENABLE_TP2
    const bool sp_early_ple = (sp_eligible && q4_tp2_can_sp_early_ple(be, num_slots, M));
#else
    const bool sp_early_ple = false;
#endif
    if (sp_eligible && (!be->ple.enabled || sp_early_ple)) activate_sp();
    ep.mark(Q4_PH_EMBED_PLE, stream);

    /* 2. All 40 Hybrid Layers */
    for (uint32_t li = 0u; li < be->cfg.num_layers; ++li) {
        const Q4DevLayer &L = be->layers[li];

        if (be->ple.enabled && li == be->ple.layer_id) {
#ifdef Q4_ENABLE_TP2
            if (sp_active && sp_planar && sp_early_ple) {
                q4_tp2_run_sp_ple_layer(be, slot_ids[0], half_M, r0_sp, (int)(M & 1u), have_pending_tp2_ar, have_rs_pushed, inj_cur, stream);
                have_pending_tp2_ar = 0; have_rs_pushed = 0; have_pending_branch = 0;
            } else
#endif
            {
                q4_tp2_run_fallback_ple_layer(be, L.ahc, slot_ids, row_counts, num_slots, M, meta_ns,
                    is_tp2, use_meta ? 1 : 0, is_verify, &have_pending_branch, h_cur, inj_cur, d_ple_p, d_meta_p, stream);
                if (sp_eligible && !sp_active) activate_sp();
            }
            ep.mark(Q4_PH_EMBED_PLE, stream);
        }

        /* 2a. Attention Hyper-Connection (+ fused DFlash2 tap + optional fused W128 attn input projections) */
        const uint32_t tap_id = be->tap_layer_map[li];
#ifdef Q4_ENABLE_TP2
        const bool pq_w128 = (is_tp2 && !sp_active && M >= 2u && M <= 16u && p4 != nullptr && p4->w128_xq != nullptr && p4->w128_xsc != nullptr);
        int8_t *pq_xq = pq_w128 ? p4->w128_xq : nullptr; float *pq_xsc = pq_w128 ? p4->w128_xsc : nullptr;
        const bool did_ahc_w128 = (!sp_active && q4_tp2_try_fused_ahc_w128(be, L, M, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
            h_cur, &inj_cur, &inj_alt, &mixed_cur, d_act_m, (tap_id > 0u) ? d_rng_p : nullptr, d_pos_p, (tap_id > 0u) ? (tap_id - 1u) : 0u, pq_xq, pq_xsc, stream));
#else
        const bool pq_w128 = false, did_ahc_w128 = false; int8_t *pq_xq = nullptr; float *pq_xsc = nullptr;
#endif
        const int ahc_flags = did_ahc_w128 ? 3 : q4_tp2_ar_and_hc(be, L.ahc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
            &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot, M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream,
            d_act_m, (tap_id > 0u) ? d_rng_p : nullptr, d_pos_p, (tap_id > 0u) ? (tap_id - 1u) : 0u, pq_xq, pq_xsc);
        have_pending_tp2_ar = 0; have_rs_pushed = 0; have_pending_branch = 1;
        if (tap_id > 0u && (ahc_flags & 1) == 0) {
            const uint32_t tap_off = (num_slots == 1u && M > Q4_TAP_RING_ROWS) ? (M - Q4_TAP_RING_ROWS) : 0u;
            q4_capture_tap_kernel<<<M - tap_off, 256u, 0, stream>>>(mixed_cur + (size_t)tap_off * D, d_rng_p + tap_off, d_pos_p + tap_off, M - tap_off, D, tap_id - 1u, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS);
        }

        /* 2b. Attention (GDN or QSA) */
        int have_attn_rs = 0;
        const int8_t *fused_out_xq = nullptr; const float *fused_out_xsc = nullptr; const Q4DevProj *fused_out_op = nullptr;
        Q4Tp2GdnPhaseArgs gdn_phase{}; bool did_gdn_fuse = false;
        auto try_fuse_out = [&](const Q4DevProj &op, int8_t *xq, float *xsc) -> bool {
#ifdef Q4_ENABLE_TP2
            if (!sp_active && xq != nullptr && xsc != nullptr && op.kind == Q4_TP2_PROJ_INT8_W128 && op.K == 2048u && op.N == 2048u && q4_tp2_can_fused_mhc_moe(be, L, li, M)) {
                fused_out_xq = xq; fused_out_xsc = xsc; fused_out_op = &op; return true;
            }
#else
            (void)op; (void)xq; (void)xsc;
#endif
            return false;
        };
        if (!L.is_full_attn) {
            const bool use_wy_w10 = (!use_meta && !is_verify && be->w10.arena != nullptr);
            const bool use_gdn_fused = (use_meta && (is_verify || M <= 8u || M == num_slots)
                && be->comm.gdn_qk_flags != nullptr && be->comm.gdn_part_ss != nullptr
                && (L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16)
                && L.gdn.in_b.kind == L.gdn.in_a.kind);
            const bool ab_async = (use_wy_w10 && be->w10.aux_stream != nullptr && M >= 128u && (D & 127u) == 0u
                && L.gdn.in_a.N <= 32u && L.gdn.in_a.N == L.gdn.in_b.N
                && L.gdn.in_a.kind == Q4_PROJ_F16 && L.gdn.in_b.kind == Q4_PROJ_F16);
            if (ab_async) {
                (void)hipEventRecord(be->w10.wy_ready[0], stream);
                (void)hipStreamWaitEvent(be->w10.aux_stream, be->w10.wy_ready[0], 0);
                q4_tp2_dense_f16_pair_wmma(mixed_cur, (const uint16_t *)L.gdn.in_a.w,
                    (const uint16_t *)L.gdn.in_b.w, be->d_a, be->d_b, M, D, L.gdn.in_a.N, be->w10.aux_stream);
                (void)hipEventRecord(be->w10.wy_free[0], be->w10.aux_stream);
            }
            if (!did_ahc_w128) {
                const Q4DevProj *gdn_ps[2] = { &L.gdn.in_qkv, &L.gdn.in_z };
                void *gdn_os[2] = { be->d_qkv, be->d_z };
                if (!((ahc_flags & 2) != 0 && q4_tp2_w128_dispatch_pq<0>(pq_xq, pq_xsc, gdn_ps, gdn_os, 2u, M, stream, nullptr, d_act_m))
                    && !q4_tp2_try_dense_exl3<0>(mixed_cur, gdn_ps, gdn_os, 2u, M, &be->w10, stream, d_act_m))
                    q4_project_exl3_multi<0>(mixed_cur, gdn_ps, gdn_os, 2u, be->d_xh, M, stream);
            }
            if (use_wy_w10) {
                if (ab_async) (void)hipStreamWaitEvent(stream, be->w10.wy_free[0], 0);
                else if (M >= 128u && (D & 127u) == 0u && L.gdn.in_a.N <= 32u && L.gdn.in_a.N == L.gdn.in_b.N && L.gdn.in_a.kind == Q4_PROJ_F16 && L.gdn.in_b.kind == Q4_PROJ_F16)
                    q4_tp2_dense_f16_pair_wmma(mixed_cur, (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w, be->d_a, be->d_b, M, D, L.gdn.in_a.N, stream);
                else { q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream); q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream); }
            } else if (!use_gdn_fused) {
                if ((L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16) && L.gdn.in_b.kind == L.gdn.in_a.kind) {
                    const uint16_t *wa = (const uint16_t *)L.gdn.in_a.w, *wb = (const uint16_t *)L.gdn.in_b.w;
                    dim3 gab(be->gdn_v_heads, (M + 7u) / 8u);
                    if (L.gdn.in_a.kind == Q4_PROJ_F16) q4_gdn_ab_gate_beta_kernel<8, 1><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<8, 0><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else {
                    q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream); q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                    q4_gdn_gate_beta_kernel<<<(M * be->gdn_v_heads + 255u) / 256u, 256u, 0, stream>>>(be->d_a, be->d_b, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, be->gdn_v_heads);
                }
            }
            ep.mark(Q4_PH_GDN_PROJ, stream);
            const size_t ssm_l = (size_t)L.type_index * be->gdn_v_heads * 128u * 128u;
            const size_t conv_l = (size_t)L.type_index * 3u * be->gdn_conv_ch;
            const size_t qkv_rep_step = (size_t)(be->gdn_kw + be->gdn_vw + 2u * be->gdn_v_heads);
            int8_t *gdn_pre_xq = nullptr; float *gdn_pre_xsc = nullptr;
            if (use_wy_w10) {
#ifdef Q4_ENABLE_TP2
                if (is_tp2 && sp_active && sp_planar && M >= 256u && ((M + 1u) & ~1u) <= Q4_TP2_PREFILL_CHUNK
                    && L.gdn.out_proj.kind == Q4_TP2_PROJ_INT8_W128 && be->gdn_v_heads == 16u && be->gdn_k_heads == 8u) {
                    gdn_pre_xq = reinterpret_cast<int8_t *>(be->d_attn_out);
                    gdn_pre_xsc = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(be->d_attn_out)
                        + (((size_t)((M + 1u) & ~1u) * be->gdn_vw + 255u) & ~size_t(255u)));
                }
#endif
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
#ifdef Q4_ENABLE_TP2
                    q4_tp2_w10_gdn_wy_prefill_q(be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l,
                        be->d_a + (size_t)ro * be->gdn_v_heads, be->d_b + (size_t)ro * be->gdn_v_heads, L.gdn.a_log,
                        L.gdn.dt_bias, sl->gdn_ssm + ssm_l, L.gdn.norm_w, be->d_z + (size_t)ro * be->gdn_vw,
                        be->d_attn_out + (size_t)ro * be->gdn_vw,
                        gdn_pre_xq ? (gdn_pre_xq + (size_t)ro * be->gdn_vw) : nullptr,
                        gdn_pre_xsc ? (gdn_pre_xsc + ro) : nullptr,
                        rc, be->gdn_k_heads, be->gdn_v_heads,
                        be->cfg.gdn_gate_silu ? 0 : 1, be->cfg.rms_norm_eps, &be->w10, stream);
#else
                    q4_w10_gdn_wy_prefill(be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l,
                        be->d_a + (size_t)ro * be->gdn_v_heads, be->d_b + (size_t)ro * be->gdn_v_heads, L.gdn.a_log,
                        L.gdn.dt_bias, sl->gdn_ssm + ssm_l, L.gdn.norm_w, be->d_z + (size_t)ro * be->gdn_vw,
                        be->d_attn_out + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads,
                        be->cfg.gdn_gate_silu ? 0 : 1, be->cfg.rms_norm_eps, &be->w10, stream);
#endif
                    ro += rc;
                }
            } else if (use_gdn_fused) {
                if (pq_w128 && L.gdn.out_proj.kind == Q4_TP2_PROJ_INT8_W128 && L.gdn.out_proj.K == 2048u && be->gdn_v_heads == 16u) { gdn_pre_xq = pq_xq; gdn_pre_xsc = pq_xsc; }
                const size_t qkv_rep_l = (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step;
#ifdef Q4_ENABLE_TP2
                if (is_tp2 && !sp_active && is_verify && meta_ns == 1u && M >= 2u && M <= 8u
                    && be->gdn_v_heads == 16u && be->gdn_k_heads == 8u && D == 2048u
                    && L.gdn.in_a.kind == Q4_PROJ_F16 && gdn_pre_xq != nullptr
                    && try_fuse_out(L.gdn.out_proj, gdn_pre_xq, gdn_pre_xsc)) {
                    gdn_phase = Q4Tp2GdnPhaseArgs{
                        be->d_qkv, L.gdn.conv_w, mixed_cur, (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w,
                        L.gdn.a_log, L.gdn.dt_bias, d_meta_p, conv_l, ssm_l, qkv_rep_l, Q4_MAX_VERIFY_ROWS,
                        be->d_gdn_y, be->comm.gdn_qk_flags, L.gdn.norm_w, be->d_z, be->d_attn_out, be->comm.gdn_part_ss,
                        gdn_pre_xq, gdn_pre_xsc, &be->w10.exl3_flags[16344u], be->cfg.rms_norm_eps, be->cfg.gdn_gate_silu
                    };
                    did_gdn_fuse = true;
                } else
#endif
                q4_tp2_launch_gdn_fused_meta(be->d_qkv, L.gdn.conv_w, mixed_cur, (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w, (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0, L.gdn.a_log, L.gdn.dt_bias, d_meta_p, conv_l, ssm_l, qkv_rep_l, Q4_MAX_VERIFY_ROWS, be->d_gdn_y, be->comm.gdn_qk_flags, meta_ns, D, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps, L.gdn.norm_w, be->d_z, be->d_attn_out, be->comm.gdn_part_ss, be->cfg.gdn_gate_silu, is_verify, stream, gdn_pre_xq, gdn_pre_xsc);
            } else if (use_meta) {
                dim3 cg(2u * be->gdn_k_heads + be->gdn_v_heads, meta_ns), rg(16u, be->gdn_v_heads, meta_ns);
                if (is_verify) {
                    q4_gdn_conv_qknorm_meta_kernel<1><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, d_meta_p, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_meta_verify_kernel<<<rg, 128u, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, d_meta_p, ssm_l, (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                } else {
                    q4_gdn_conv_qknorm_meta_kernel<0><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, d_meta_p, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_meta_decode_kernel<<<rg, 128u, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, d_meta_p, ssm_l, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                }
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
                    q4_gdn_conv_qknorm_kernel<<<2u * be->gdn_k_heads + be->gdn_v_heads, 128u, 0, stream>>>(be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l, nullptr, be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw, be->d_v_f32 + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_kernel<<<dim3(32u, be->gdn_v_heads), 128u, 0, stream>>>(be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw, be->d_v_f32 + (size_t)ro * be->gdn_vw, be->d_gate_f32 + (size_t)ro * be->gdn_v_heads, be->d_beta_f32 + (size_t)ro * be->gdn_v_heads, sl->gdn_ssm + ssm_l, nullptr, be->d_gdn_y + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads);
                    ro += rc;
                }
            }
            if (!use_wy_w10 && !use_gdn_fused) {
#ifdef Q4_ENABLE_TP2
                q4_tp2_gdn_gnorm_out(be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out, M * be->gdn_v_heads, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps, stream);
#else
                q4_gdn_gnorm_out_kernel<<<(M * be->gdn_v_heads + 7u) / 8u, 256u, 0, stream>>>(be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out, M * be->gdn_v_heads, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps);
#endif
            }
            ep.mark(Q4_PH_GDN_RECUR, stream);
            if (!did_gdn_fuse && !try_fuse_out(L.gdn.out_proj, gdn_pre_xq, gdn_pre_xsc))
                have_attn_rs = q4_tp2_launch_attn_out(be, &L.gdn.out_proj, L.mhc, M, is_tp2, sp_active, sp_planar, gdn_pre_xq, gdn_pre_xsc, stream, d_act_m);
            ep.mark(Q4_PH_GDN_PROJ, stream);
        } else {
            uint16_t *qsa_v_buf = be->d_z + (size_t)M * be->qsa_kv_heads * 256u;
            if (!did_ahc_w128) {
                const Q4DevProj *qps[4] = { &L.qsa.q_proj, &L.qsa.k_proj, &L.qsa.v_proj, &L.qsa.idx_qkv };
                void *qos[4] = { be->d_qkv, be->d_z, qsa_v_buf, be->d_idx_qkv };
                if (!((ahc_flags & 2) != 0 && q4_tp2_w128_dispatch_pq<0>(pq_xq, pq_xsc, qps, qos, 4u, M, stream, nullptr, d_act_m))
                    && !q4_tp2_try_dense_exl3<0>(mixed_cur, qps, qos, 4u, M, &be->w10, stream, d_act_m)) {
                    for (uint32_t qi = 0u; qi < 4u; ++qi) q4_project<0>(mixed_cur, *qps[qi], qos[qi], be->d_xh, M, stream);
                }
            }
            ep.mark(Q4_PH_QSA_PROJ, stream);

            const size_t kv_l = (size_t)L.type_index * be->qsa_kv_heads * be->max_seq_len * 256u;
            const size_t idx_rl = (size_t)L.type_index * Q4_IDX_RAW_RING * 128u;
            const size_t idx_pl = (size_t)L.type_index * ((be->max_seq_len + 3u) / 4u) * 128u;
            const float attn_scale = 0.0625f;
            int8_t *qsa_pre_xq = nullptr; float *qsa_pre_xsc = nullptr;
            if (use_meta) {
                if (pq_w128 && be->qsa_kv_heads == 1u && be->qsa_q_heads == 8u && L.qsa.o_proj.kind == Q4_TP2_PROJ_INT8_W128 && L.qsa.o_proj.K == 2048u) { qsa_pre_xq = pq_xq; qsa_pre_xsc = pq_xsc; }
                q4_tp2_w10_qsa_prep_and_decode_meta(be->d_qkv, be->d_z, qsa_v_buf, be->d_idx_qkv, L.qsa.q_norm, L.qsa.k_norm, L.qsa.iq_norm, L.qsa.ik_norm, d_pos_p, be->d_q_f32, is_sparse ? be->d_idx_q_f32 : nullptr, d_meta_p, kv_l, idx_rl, idx_pl, be->d_attn_out, M, be->qsa_q_heads, be->qsa_kv_heads, be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, is_sparse, attn_scale, be->cfg.rope_theta, be->cfg.rms_norm_eps, &be->w10, qsa_pre_xq, qsa_pre_xsc, stream);
            } else {
                for (uint32_t b = 0u, ro = 0u; b < num_slots; ro += row_counts[b++]) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
                    q4_tp2_w10_qsa_prefill_v2(be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u, be->d_z + (size_t)ro * be->qsa_kv_heads * 256u,
                        qsa_v_buf + (size_t)ro * be->qsa_kv_heads * 256u, be->d_idx_qkv + (size_t)ro * 640u, L.qsa.q_norm, L.qsa.k_norm, L.qsa.iq_norm, L.qsa.ik_norm,
                        sl->qsa_k + kv_l, sl->qsa_v + kv_l, sl->qsa_idx_raw + idx_rl, sl->qsa_idx_pooled + idx_pl, be->d_pos + ro,
                        be->d_attn_out + (size_t)ro * be->qsa_q_heads * 256u, rc, pos_offsets[b], be->qsa_q_heads, be->qsa_kv_heads,
                        be->cfg.indexer_n_heads, be->max_seq_len, is_sparse, attn_scale, be->cfg.rope_theta, be->cfg.rms_norm_eps, &be->w10, stream);
                }
            }
            ep.mark(Q4_PH_QSA_ATTN, stream);
            if (!try_fuse_out(L.qsa.o_proj, qsa_pre_xq, qsa_pre_xsc))
                have_attn_rs = q4_tp2_launch_attn_out(be, &L.qsa.o_proj, L.mhc, M, is_tp2, sp_active, sp_planar, qsa_pre_xq, qsa_pre_xsc, stream, d_act_m);
            ep.mark(Q4_PH_QSA_PROJ, stream);
        }

        /* 2c. MoE Hyper-Connection + MoE */
        bool did_fused_mhc_moe = false;
#ifdef Q4_ENABLE_TP2
        if (!sp_active) did_fused_mhc_moe = q4_tp2_try_fused_mhc_moe_verify(be, L, li, M, want_logits, have_attn_rs, h_cur, &inj_cur, &inj_alt, &mixed_cur, &have_rs_pushed, d_act_m, fused_out_xq, fused_out_xsc, fused_out_op, did_gdn_fuse ? &gdn_phase : nullptr, stream);
#endif
        if (!did_fused_mhc_moe) {
            q4_tp2_ar_and_hc(be, L.mhc, is_tp2, have_attn_rs, !is_tp2, &h_cur, &h_alt, &inj_cur, &inj_alt,
                &mixed_cur, &sp_mixed_slot, M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream, d_act_m);
#ifdef Q4_ENABLE_TP2
            if (M >= 2u && M <= 64u && is_tp2 && L.moe.w10.ready && be->w10.arena != nullptr
                && q4_tp2_moe_verify_ok(L.moe.w10, be->sh_inter_local) && be->cfg.num_experts == 256u
                && L.moe.router257.w != nullptr && L.moe.router257.kind == Q4_PROJ_F16 && (D & 127u) == 0u) {
                const bool next_is_ple = (be->ple.enabled && (li + 1u) == be->ple.layer_id);
                const bool next_hc_ok = (li + 1u < be->cfg.num_layers) ? (be->layers[li + 1u].ahc.w10.dn_q != nullptr) : (want_logits && be->has_lm_head && be->final_hc.w10.dn_q != nullptr);
                const bool fp2p = (!next_is_ple && next_hc_ok && be->comm.hc_x_q != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u);
                q4_tp2_w10_moe_router_verify((const uint16_t *)L.moe.router257.w, be->d_router_logits, mixed_cur, &L.moe.w10, be->d_branch_f32, 1, M, D, be->cfg.num_experts, 8u, &be->w10,
                    fp2p ? (uint16_t *)be->comm.peer_recv : nullptr, fp2p ? be->comm.peer_flag : nullptr, fp2p ? be->comm.dev_epoch : nullptr, fp2p ? be->comm.dev_block_done : nullptr, fp2p ? (be->comm.slot_bytes / sizeof(uint16_t)) : 0u, d_act_m, stream);
                have_rs_pushed = fp2p ? 1 : 0;
            } else
#endif
            q4_tp2_launch_moe_layer(L.moe, be->moe_pb, &be->w10, mixed_cur, be->d_router_logits, be->d_top_ids, be->d_top_w, be->d_moe_mid_xh, be->d_xh, be->d_sh_g, be->d_sh_u, be->d_sh_gate, be->d_sh_out, be->d_moe_down_tmp, is_tp2 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16, M, D, be->sh_inter_local, be->cfg.num_experts, is_tp2, sp_active, &be->comm, q4_tp2_get_sh_w128(&be->comm, li), &have_rs_pushed, stream);
        }
        ep.mark(Q4_PH_MOE_EXP, stream);
        if (is_tp2) {
            if (be->ple.enabled && (li + 1u) == be->ple.layer_id && !(sp_active && sp_planar && sp_early_ple)) {
                q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, D, stream);
                have_pending_branch = 1; have_pending_tp2_ar = 0; have_rs_pushed = 0;
                ep.mark(Q4_PH_TP2_AR, stream);
            } else { have_pending_tp2_ar = 1; have_pending_branch = 0; }
        }
    }

    /* 3. Final HC Mixer + lm_head (skip completely on intermediate prefill chunks!) */
    if (!want_logits || !be->has_lm_head) { ep.finish(ph_ns); return; }
    int did_1row_final = 0;
#ifdef Q4_ENABLE_TP2
    if (sp_active && num_slots == 1u && !is_verify && !all_row_logits && M > 1u
        && have_pending_tp2_ar && have_rs_pushed
        && be->final_hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr) {
        if (be->comm.rank == 1u) {
            const uint32_t lr = (M - 1u) - half_M;
            uint16_t *x1 = sp_planar ? be->d_h : be->d_x_norm;
            if (sp_planar) {
                q4_tp2_sp_hc_planar_1row_final(
                    be->d_branch_f32 + (size_t)(M - 1u) * D, (const uint16_t *)be->comm.local_recv,
                    be->comm.dev_epoch, be->comm.slot_bytes / sizeof(uint16_t), lr, half_M,
                    be->d_x_norm, inj_cur, be->final_hc.hc_norm, x1, be->comm.rank, be->cfg.rms_norm_eps, stream);
            } else {
                q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(4u, 1u), 256u, 0, stream>>>(
                    be->d_branch_f32 + (size_t)(M - 1u) * D, (const uint16_t *)be->comm.local_recv,
                    be->comm.dev_epoch, 0u, be->comm.slot_bytes / sizeof(uint16_t), (size_t)lr * D,
                    h_cur + (size_t)lr * 4u * D, inj_cur + (size_t)lr * 4u, x1, nullptr, nullptr,
                    be->final_hc.hc_norm, be->comm.rank, D, be->cfg.rms_norm_eps);
            }
            q4_w10_hc_gates_mix_wmma(x1, &be->final_hc.w10, be->d_hc_act, nullptr,
                be->d_logit_in, be->w10.hc_work, 1u, stream);
        }
        q4_tp2_bcast_bf16(&be->comm, be->d_logit_in, be->d_logit_in, D, stream, 1u);
        ep.mark(Q4_PH_HC, stream);
        did_1row_final = 1;
    }
#endif
    if (!did_1row_final)
        q4_tp2_ar_and_hc(be, be->final_hc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
            &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot, M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream, d_act_m);
    uint32_t logit_rows = 0u;
    const uint16_t *lm_in = did_1row_final ? be->d_logit_in : mixed_cur;
    if (did_1row_final) logit_rows = 1u;
    else if (is_verify || all_row_logits) logit_rows = M;
    else {
        logit_rows = num_slots;
        if (M == num_slots) lm_in = mixed_cur;
        else if (use_meta) { q4_logit_gather_last_meta_kernel<<<num_slots, 256u, 0, stream>>>(mixed_cur, be->d_logit_in, d_meta_p, D); lm_in = be->d_logit_in; }
        else {
            for (uint32_t b = 0u, ro = 0u; b < num_slots; ro += row_counts[b++])
                (void)hipMemcpyAsync(be->d_logit_in + (size_t)b * D, mixed_cur + (size_t)(ro + row_counts[b] - 1u) * D, (size_t)D * 2u, hipMemcpyDeviceToDevice, stream);
            lm_in = be->d_logit_in;
        }
    }
#ifdef Q4_ENABLE_TP2
    const bool use_out64 = (use_in64 && p4->d_out64 != nullptr && logit_rows <= 64u && top_k <= 64u);
    const bool unify_m16 = (use_out64 && logit_rows > 16u);
    const uint32_t *d_tk_p = (use_in64 && (top_k > 0u || unify_m16) && top_k <= 64u) ? &p4->d_in64->req_top_k : nullptr;
    uint32_t *d_otok_p = use_out64 ? p4->d_out64->out_tokens : be->d_out_tokens, *d_oids_p = use_out64 ? p4->d_out64->out_top_ids : be->d_out_top_ids;
    float *d_olse_p = use_out64 ? p4->d_out64->out_lse : be->d_out_lse, *d_ovals_p = use_out64 ? p4->d_out64->out_top_vals : be->d_out_top_vals;
    Q4Tp2StepOut64 *d_omap = (use_out64 && p4->d_out64_map != nullptr) ? p4->d_out64_map : nullptr;
#else
    const bool unify_m16 = false; const uint32_t *d_tk_p = nullptr;
    uint32_t *d_otok_p = be->d_out_tokens; float *d_olse_p = be->d_out_lse;
    uint32_t *d_oids_p = be->d_out_top_ids; float *d_ovals_p = be->d_out_top_vals;
    struct { uint32_t *out_tokens, *out_top_ids; float *out_lse, *out_top_vals; } *d_omap = nullptr;
#endif
    const Q4W10HeadTp2Peer tp2_h = is_tp2 ? Q4W10HeadTp2Peer{
        (float *)be->comm.peer_recv, (const float *)be->comm.local_recv,
        be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.slot_bytes / sizeof(float)
    } : Q4W10HeadTp2Peer{};
    const bool used_hs = (!all_row_logits && be->head_screen.ready && top_k == 0u && logit_rows <= 16u
        && q4_tp2_head_screen_step_devk(&be->head_screen, lm_in, be->d_logits, d_otok_p, be->d_out_max,
            nullptr, nullptr, nullptr, logit_rows, 0u, nullptr, be->vocab_start, is_tp2 ? &tp2_h : nullptr, stream) != 0);
    if (!used_hs) {
        const bool i4_screen = (top_k == 0u && logit_rows <= 16u && be->lm_head_i4_ref != nullptr
            && be->lm_head_i4_ref->kind == Q4_PROJ_INT4_W32_TILED && be->lm_head.kind == Q4_PROJ_INT8_W32_TILED);
        const Q4DevProj *lmp = i4_screen ? be->lm_head_i4_ref : &be->lm_head;
        const uint32_t scr_k = i4_screen ? 32u : top_k;
        void *lmo = be->d_logits;
        if (!q4_tp2_try_dense_exl3<1>(lm_in, &lmp, &lmo, 1u, logit_rows, &be->w10, stream))
            q4_project_exl3_multi<1>(lm_in, &lmp, &lmo, 1u, be->d_xh, logit_rows, stream);
        const bool pass_tk = (top_k > 0u || unify_m16);
        q4_tp2_fast_logits_topk_devk(be->d_logits, be->d_part_max, be->d_part_idx, pass_tk ? be->d_part_sum : nullptr,
            d_otok_p, be->d_out_max, pass_tk ? d_olse_p : nullptr,
            (scr_k > 0u || unify_m16) ? d_oids_p : nullptr, (scr_k > 0u || unify_m16) ? d_ovals_p : nullptr,
            logit_rows, be->vocab_local, be->vocab_start, scr_k, (i4_screen ? nullptr : d_tk_p), &be->w10, stream);
        if (i4_screen)
            q4_lm_head_rescore_i8_kernel<<<logit_rows, 256u, 0, stream>>>(
                lm_in, (const uint64_t *)be->lm_head.w, (const uint16_t *)be->lm_head.suh,
                d_oids_p, d_otok_p, be->d_out_max, D, be->vocab_start, scr_k);
    }
    if (is_tp2)
        q4_tp2_merge_logits(&be->comm, d_otok_p, be->d_out_max, (top_k > 0u || unify_m16) ? d_olse_p : nullptr,
            (top_k > 0u || unify_m16) ? d_oids_p : nullptr, (top_k > 0u || unify_m16) ? d_ovals_p : nullptr,
            logit_rows, top_k, stream, d_tk_p, 0u,
            d_omap ? d_omap->out_tokens : nullptr, d_omap ? d_omap->out_lse : nullptr,
            d_omap ? d_omap->out_top_ids : nullptr, d_omap ? d_omap->out_top_vals : nullptr);
    ep.mark(Q4_PH_LM_HEAD, stream);
    ep.finish(ph_ns);
}

#endif /* Q4_TP2_FORWARD_HPP */
