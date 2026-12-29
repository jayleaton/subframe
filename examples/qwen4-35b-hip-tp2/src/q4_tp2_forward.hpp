/*
 * q4_tp2_forward.hpp — TP=2 40-layer hybrid GDN + Indexed Sparse QSA + PLE + MoE forward pass:
 *   - M=1: 1-launch fused BF16 P2P AllReduce + W10 WMMA HC (`q4_tp2_hc_ar_norm_gates_mix_m1`)
 *   - M=2..64: fused BF16 P2P AllReduce + HC norm/inject + W10 WMMA HC + 3-launch verify MoE
 *   - Prefill (M>=256 even): post-PLE Sequence-Parallel row-sharded HC (half_M RS+norm + half_M HC + AG)
 */
#ifndef Q4_TP2_FORWARD_HPP
#define Q4_TP2_FORWARD_HPP

#include "q4_hip_fused_exl3.hpp"
#include "q4_tp2_dflash_run.hpp"
#include "q4_hip_fused_hc.hpp"
#include "q4_hip_hc_wmma.hpp"
#include "q4_hip_batch_attn.hpp"
#include "q4_hip_qsa_prefill.hpp"
#include "q4_tp2_sp.hpp"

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

static inline void q4_tp2_ar_and_hc(
    Q4Backend *be, const Q4DevHc &hc, int has_pending_ar, int rs_already_pushed, int has_pending_branch,
    uint16_t **h_cur, uint16_t **h_alt, uint16_t **inj_cur, uint16_t **inj_alt,
    uint16_t **mixed_out, uint32_t *sp_mixed_slot,
    uint32_t M, int sp_active, uint32_t half_M, uint32_t r0_sp, int do_ag,
    Q4EventProf &ep, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const bool w10_ok = (hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr
                         && be->cfg.hc_count == 4u && D == 2048u);
    *mixed_out = be->d_mixed;
#ifdef Q4_ENABLE_TP2
    if (sp_active) {
        if (w10_ok && half_M >= 128u && be->comm.local_mixed != nullptr && be->comm.peer_mixed != nullptr
            && ((size_t)(half_M * 2u) * D) <= be->comm.mixed_slot_u16) {
            uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
            uint16_t *lm = be->d_mixed;
            uint16_t *pm = nullptr;
            if (do_ag) {
                *sp_mixed_slot ^= 1u;
                const size_t off = (size_t)(*sp_mixed_slot) * be->comm.mixed_slot_u16;
                lm = be->comm.local_mixed + off;
                pm = be->comm.peer_mixed + off;
                *mixed_out = lm;
            }
            q4_tp2_sp_hc_fused(&be->comm, be->d_branch_f32, &hc.w10, hc.hc_norm, *h_cur, *inj_cur, inj_out,
                be->d_x_norm, be->d_hc_act, lm, pm, half_M, D, be->cfg.rms_norm_eps,
                has_pending_ar, rs_already_pushed, do_ag, stream);
            if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
            ep.mark(Q4_PH_HC, stream);
            return;
        }
        int skip = 0;
        if (has_pending_ar) {
            q4_tp2_rs_hc_norm_inject_bf16(&be->comm, be->d_branch_f32, *h_cur, *inj_cur, be->d_x_norm,
                hc.hc_norm, half_M, D, be->cfg.rms_norm_eps, rs_already_pushed, stream);
            skip = 1;
            ep.mark(Q4_PH_TP2_AR, stream);
        }
        q4_tp2_launch_hc_step_out(be, hc, nullptr, h_cur, h_alt, inj_cur, inj_alt,
            be->d_mixed + (size_t)r0_sp * D, half_M, skip, stream);
        ep.mark(Q4_PH_HC, stream);
        if (do_ag) { q4_tp2_allgather_bf16(&be->comm, be->d_mixed, half_M, D, stream); ep.mark(Q4_PH_TP2_AR, stream); }
        return;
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
        ep.mark(Q4_PH_HC, stream);
        return;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M >= 2u && M <= 64u) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        if (M <= 16u) {
            q4_tp2_hc_ar_norm_gates_mix_m16(*h_cur, be->d_branch_f32, *inj_cur, *h_cur, be->d_x_norm,
                hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps,
                (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
                be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), M, stream);
        } else {
            q4_tp2_hc_ar_norm_gates_mix_m64(*h_cur, be->d_branch_f32, *inj_cur, *h_cur, be->d_x_norm,
                hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps,
                (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
                be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), M, stream);
        }
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        ep.mark(Q4_PH_HC, stream);
        return;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M > 64u && ((size_t)M * D * sizeof(uint16_t)) <= be->comm.slot_bytes) {
        q4_tp2_ar_hc_norm_inject_bf16(&be->comm, be->d_branch_f32, *h_cur, *inj_cur, be->d_x_norm,
            hc.hc_norm, M, D, be->cfg.rms_norm_eps, stream);
        ep.mark(Q4_PH_TP2_AR, stream);
        q4_tp2_launch_hc_step_out(be, hc, nullptr, h_cur, h_alt, inj_cur, inj_alt, be->d_mixed, M, 1, stream);
        ep.mark(Q4_PH_HC, stream);
        return;
    }
#else
    (void)rs_already_pushed; (void)sp_mixed_slot;
    (void)sp_active; (void)half_M; (void)r0_sp; (void)do_ag; (void)w10_ok;
#endif
    int pending_b = has_pending_branch;
    if (has_pending_ar) {
        q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, D, stream);
        pending_b = 1;
        ep.mark(Q4_PH_TP2_AR, stream);
    }
    q4_tp2_launch_hc_step_out(be, hc, pending_b ? be->d_branch_bf16 : nullptr,
        h_cur, h_alt, inj_cur, inj_alt, be->d_mixed, M, 0, stream);
    ep.mark(Q4_PH_HC, stream);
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
    const bool use_meta = (M <= 64u && num_slots <= 8u);
    const uint32_t half_M = (M + 1u) >> 1u;
    const bool sp_eligible = (is_tp2 && !use_meta && M >= 256u
                              && (half_M * 2u) <= Q4_PREFILL_CHUNK
                              && D == 2048u && be->cfg.hc_count == 4u
                              && ((size_t)half_M * D * sizeof(uint16_t)) <= (be->comm.slot_bytes - (1024u * 1024u)));
#ifdef Q4_ENABLE_TP2
    const uint32_t r0_sp = be->comm.rank * half_M;
#else
    const uint32_t r0_sp = 0u;
#endif

    /* 1. Token Embedding -> [M, 4, D] BF16 */
    if (be->embed_kind == Q4_PROJ_INT8_W32)
        q4_embed_int8_w32_kernel<<<M, 256u, 0, stream>>>(
            (const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales,
            be->d_token_ids, be->d_h, M, be->cfg.hc_count, D);
    else
        q4_embed_bf16_kernel<<<M, 256u, 0, stream>>>(
            (const uint16_t *)be->embed_w, be->d_token_ids, be->d_h, M, be->cfg.hc_count, D);

    uint16_t *h_cur = be->d_h;
    uint16_t *h_alt = be->d_h_alt;
    uint16_t *inj_cur = be->d_hc_inj;
    uint16_t *inj_alt = be->d_hc_inj + (size_t)M * 4u;
    uint16_t *mixed_cur = be->d_mixed;
    uint32_t sp_mixed_slot = 0u;
    int have_pending_branch = 0;
    int have_pending_tp2_ar = 0;
    int have_rs_pushed = 0;
    int sp_active = 0;
    if (sp_eligible && (M & 1u)) {
        (void)hipMemsetAsync(be->d_h + (size_t)M * 4u * D, 0, (size_t)4u * D * 2u, stream);
        (void)hipMemsetAsync(be->d_hc_inj + (size_t)M * 4u, 0, 8u, stream);
        (void)hipMemsetAsync(be->d_branch_f32 + (size_t)M * D, 0, (size_t)D * 4u, stream);
    }
    if (sp_eligible && !be->ple.enabled) {
        sp_active = 1;
        h_cur += (size_t)r0_sp * 4u * D;
        h_alt += (size_t)r0_sp * 4u * D;
        inj_cur += (size_t)r0_sp * 4u;
        inj_alt += (size_t)r0_sp * 4u;
    }
    ep.mark(Q4_PH_EMBED_PLE, stream);

    /* 2. All 40 Hybrid Layers */
    for (uint32_t li = 0u; li < be->cfg.num_layers; ++li) {
        const Q4DevLayer &L = be->layers[li];

        if (be->ple.enabled && li == be->ple.layer_id) {
            if (have_pending_branch) {
                q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
                    h_cur, be->d_branch_bf16, inj_cur, be->d_x_norm,
                    L.ahc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
                have_pending_branch = 0;
            }
#ifdef Q4_ENABLE_TP2
            if (is_tp2 && M > 64u)
                q4_tp2_bcast_bf16_large(be->d_ple_emb, be->d_ple_emb,
                    (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
                    be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                    be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), (size_t)M * D, stream);
#endif
            q4_project<0>(be->d_ple_emb, be->ple.kv_proj, be->d_ple_kv, be->d_xh, M, stream);
            q4_ple_gate_kernel<<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
                be->d_ple_kv, h_cur, be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm,
                be->d_ple_gated, be->d_ple_normed, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
            const uint32_t wide = be->cfg.hc_count * D;
            if (use_meta) {
                dim3 pg(wide / 256u, num_slots);
                if (is_verify)
                    q4_ple_conv_meta_kernel<1><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w,
                        be->d_ple_gated, h_cur, be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
                else
                    q4_ple_conv_meta_kernel<0><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w,
                        be->d_ple_gated, h_cur, be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    (void)hipMemcpyAsync(be->d_ple_conv_in, sl->ple_tail, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    (void)hipMemcpyAsync(be->d_ple_conv_in + (size_t)9u * wide, be->d_ple_normed + (size_t)ro * wide,
                                         (size_t)rc * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    q4_ple_conv_kernel<<<(uint32_t)(((size_t)rc * wide + 255u) / 256u), 256u, 0, stream>>>(
                        be->d_ple_conv_in, be->ple.conv_w, be->d_ple_gated + (size_t)ro * wide,
                        h_cur + (size_t)ro * wide, rc, wide, 4u, 3u);
                    (void)hipMemcpyAsync(sl->ple_tail, be->d_ple_conv_in + (size_t)rc * wide,
                                         (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    ro += rc;
                }
            }
            if (sp_eligible && !sp_active) {
                sp_active = 1;
                h_cur += (size_t)r0_sp * 4u * D; h_alt += (size_t)r0_sp * 4u * D;
                inj_cur += (size_t)r0_sp * 4u; inj_alt += (size_t)r0_sp * 4u;
            }
            ep.mark(Q4_PH_EMBED_PLE, stream);
        }

        /* 2a. Attention Hyper-Connection */
        q4_tp2_ar_and_hc(be, L.ahc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
            &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot, M, sp_active, half_M, r0_sp, 1, ep, stream);
        have_pending_tp2_ar = 0; have_rs_pushed = 0; have_pending_branch = 1;

        if (be->tap_layer_map[li] > 0u)
            q4_capture_tap_kernel<<<M, 256u, 0, stream>>>(
                mixed_cur, be->d_slot_rings, be->d_pos, M, D,
                be->tap_layer_map[li] - 1u, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS);

        /* 2b. Attention (GDN or QSA) */
        if (!L.is_full_attn) {
            const Q4DevProj *gdn_ps[2] = { &L.gdn.in_qkv, &L.gdn.in_z };
            void *gdn_os[2] = { be->d_qkv, be->d_z };
            if (!q4_tp2_try_dense_exl3<0>(mixed_cur, gdn_ps, gdn_os, 2u, M, &be->w10, stream))
                q4_project_exl3_multi<0>(mixed_cur, gdn_ps, gdn_os, 2u, be->d_xh, M, stream);
            const bool use_wy_w10 = (!use_meta && !is_verify && be->w10.arena != nullptr);
            if (use_wy_w10) {
                if (M >= 128u && (D & 127u) == 0u
                    && L.gdn.in_a.kind == Q4_PROJ_F16 && L.gdn.in_b.kind == Q4_PROJ_F16) {
                    q4_tp2_dense_f16_wmma(mixed_cur, (const uint16_t *)L.gdn.in_a.w, be->d_a, 0, M, D, L.gdn.in_a.N, stream);
                    q4_tp2_dense_f16_wmma(mixed_cur, (const uint16_t *)L.gdn.in_b.w, be->d_b, 0, M, D, L.gdn.in_b.N, stream);
                } else {
                    q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                    q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                }
            } else if ((L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16) && L.gdn.in_b.kind == L.gdn.in_a.kind) {
                const int is_f16 = (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0;
                const uint16_t *wa = (const uint16_t *)L.gdn.in_a.w, *wb = (const uint16_t *)L.gdn.in_b.w;
                if (M == 1u) {
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<1, 1><<<dim3(be->gdn_v_heads, 1u), 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<1, 0><<<dim3(be->gdn_v_heads, 1u), 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else if (M <= 8u && be->gdn_v_heads <= 16u) {
                    dim3 gab(be->gdn_v_heads, (M + 1u) / 2u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<2, 1><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<2, 0><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else if (M <= 4u || (M <= 32u && be->gdn_v_heads <= 16u)) {
                    dim3 gab(be->gdn_v_heads, (M + 3u) / 4u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<4, 1><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<4, 0><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else {
                    dim3 gab(be->gdn_v_heads, (M + 7u) / 8u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<8, 1><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<8, 0><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                }
            } else {
                q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                q4_gdn_gate_beta_kernel<<<(M * be->gdn_v_heads + 255u) / 256u, 256u, 0, stream>>>(
                    be->d_a, be->d_b, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, be->gdn_v_heads);
            }
            ep.mark(Q4_PH_GDN_PROJ, stream);
            const size_t ssm_l = (size_t)L.type_index * be->gdn_v_heads * 128u * 128u;
            const size_t conv_l = (size_t)L.type_index * 3u * be->gdn_conv_ch;
            const size_t qkv_rep_step = (size_t)(be->gdn_kw + be->gdn_vw + 2u * be->gdn_v_heads);
            if (use_wy_w10) {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    q4_w10_gdn_wy_prefill(be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l,
                        be->d_a + (size_t)ro * be->gdn_v_heads, be->d_b + (size_t)ro * be->gdn_v_heads, L.gdn.a_log,
                        L.gdn.dt_bias, sl->gdn_ssm + ssm_l, L.gdn.norm_w, be->d_z + (size_t)ro * be->gdn_vw,
                        be->d_attn_out + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads,
                        be->cfg.gdn_gate_silu ? 0 : 1, be->cfg.rms_norm_eps, &be->w10, stream);
                    ro += rc;
                }
            } else if (use_meta) {
                dim3 cg(2u * be->gdn_k_heads + be->gdn_v_heads, num_slots);
                if (is_verify)
                    q4_gdn_conv_qknorm_meta_kernel<1><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta,
                        conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32,
                        be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                else
                    q4_gdn_conv_qknorm_meta_kernel<0><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta,
                        conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32,
                        be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                dim3 rg(16u, be->gdn_v_heads, num_slots);
                if (is_verify)
                    q4_gdn_recur_meta_verify_kernel<<<rg, 128u, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32,
                        be->d_gate_f32, be->d_beta_f32, be->d_slot_meta, ssm_l,
                        (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                else
                    q4_gdn_recur_meta_decode_kernel<<<rg, 128u, 0, stream>>>(
                        be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32,
                        be->d_slot_meta, ssm_l, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    const uint32_t n_ch_blk = 2u * be->gdn_k_heads + be->gdn_v_heads;
                    q4_gdn_conv_qknorm_kernel<<<n_ch_blk, 128u, 0, stream>>>(
                        be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l, nullptr,
                        be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw,
                        be->d_v_f32 + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_kernel<<<dim3(32u, be->gdn_v_heads), 128u, 0, stream>>>(
                        be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw,
                        be->d_v_f32 + (size_t)ro * be->gdn_vw, be->d_gate_f32 + (size_t)ro * be->gdn_v_heads,
                        be->d_beta_f32 + (size_t)ro * be->gdn_v_heads, sl->gdn_ssm + ssm_l, nullptr,
                        be->d_gdn_y + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads);
                    ro += rc;
                }
            }
            if (!use_wy_w10) {
#ifdef Q4_ENABLE_TP2
                q4_tp2_gdn_gnorm_out(be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out,
                    M * be->gdn_v_heads, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps, stream);
#else
                q4_gdn_gnorm_out_kernel<<<(M * be->gdn_v_heads + 7u) / 8u, 256u, 0, stream>>>(
                    be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out,
                    M * be->gdn_v_heads, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps);
#endif
            }
            ep.mark(Q4_PH_GDN_RECUR, stream);
            const Q4DevProj *op = &L.gdn.out_proj;
            if (is_tp2) {
                void *oo = be->d_branch_f32;
                if (!q4_tp2_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
                    q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
            } else {
                void *oo = be->d_branch_bf16;
                if (!q4_tp2_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
            }
            ep.mark(Q4_PH_GDN_PROJ, stream);
        } else {
            if (L.qsa.q_proj.k_bits == L.qsa.k_proj.k_bits
                && L.qsa.q_proj.k_bits == L.qsa.v_proj.k_bits
                && L.qsa.q_proj.k_bits == L.qsa.idx_qkv.k_bits) {
                const Q4DevProj *qps[4] = { &L.qsa.q_proj, &L.qsa.k_proj, &L.qsa.v_proj, &L.qsa.idx_qkv };
                void *qos[4] = { be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv };
                if (!q4_tp2_try_dense_exl3<0>(mixed_cur, qps, qos, 4u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(mixed_cur, qps, qos, 4u, be->d_xh, M, stream);
            } else {
                const Q4DevProj *qp1[2] = { &L.qsa.q_proj, &L.qsa.idx_qkv };
                void *qo1[2] = { be->d_qkv, be->d_idx_qkv };
                const Q4DevProj *qp2[2] = { &L.qsa.k_proj, &L.qsa.v_proj };
                void *qo2[2] = { be->d_z, be->d_attn_out };
                if (!q4_tp2_try_dense_exl3<0>(mixed_cur, qp1, qo1, 2u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(mixed_cur, qp1, qo1, 2u, be->d_xh, M, stream);
                if (!q4_tp2_try_dense_exl3<0>(mixed_cur, qp2, qo2, 2u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(mixed_cur, qp2, qo2, 2u, be->d_xh, M, stream);
            }
            ep.mark(Q4_PH_QSA_PROJ, stream);

            const size_t kv_l = (size_t)L.type_index * be->qsa_kv_heads * be->max_seq_len * 256u;
            const size_t idx_rl = (size_t)L.type_index * Q4_PREFILL_CHUNK * 128u;
            const size_t idx_pl = (size_t)L.type_index * ((be->max_seq_len + 3u) / 4u) * 128u;
            const float attn_scale = 0.0625f;
            if (use_meta) {
                dim3 pg(be->qsa_q_heads + 2u * be->qsa_kv_heads + 1u, M);
                if (M == num_slots)
                    q4_qsa_prep_meta_kernel<1><<<pg, 256u, 0, stream>>>(
                        be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos, be->d_q_f32,
                        be->d_slot_meta, kv_l, idx_rl, idx_pl, be->qsa_q_heads, be->qsa_kv_heads,
                        be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                else {
                    q4_qsa_prep_meta_kernel<0><<<pg, 256u, 0, stream>>>(
                        be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos, be->d_q_f32,
                        be->d_slot_meta, kv_l, idx_rl, idx_pl, be->qsa_q_heads, be->qsa_kv_heads,
                        be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                    q4_qsa_idx_pool_meta_kernel<<<M, 128u, 0, stream>>>(
                        be->d_slot_meta, idx_rl, idx_pl, L.qsa.ik_norm, be->d_pos,
                        be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                }
                if (is_sparse) {
                    q4_qsa_idx_q_kernel<<<M * be->cfg.indexer_n_heads, 128u, 0, stream>>>(
                        be->d_idx_qkv, L.qsa.iq_norm, be->d_pos, be->d_idx_q_f32, M,
                        be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                }
                q4_w10_qsa_decode_meta(
                    be->d_q_f32, be->d_qkv, is_sparse ? be->d_idx_q_f32 : nullptr,
                    be->d_slot_meta, kv_l, idx_pl, be->d_pos, be->d_attn_out,
                    M, be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len,
                    is_sparse, attn_scale, &be->w10, stream);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    dim3 pgrid(be->qsa_q_heads + 2u * be->qsa_kv_heads + 1u, rc);
                    q4_qsa_prep_fused_kernel<<<pgrid, 256u, 0, stream>>>(
                        be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u, be->d_z + (size_t)ro * be->qsa_kv_heads * 256u,
                        be->d_attn_out + (size_t)ro * be->qsa_kv_heads * 256u, be->d_idx_qkv + (size_t)ro * 640u,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos + ro,
                        be->d_q_f32 + (size_t)ro * be->qsa_q_heads * 256u, sl->qsa_k + kv_l, sl->qsa_v + kv_l,
                        sl->qsa_idx_raw + idx_rl, sl->qsa_idx_pooled + idx_pl, rc, be->qsa_q_heads, be->qsa_kv_heads,
                        be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta,
                        be->cfg.rms_norm_eps, (rc == 1u) ? 1u : 0u);
                    if (rc > 1u) {
                        q4_qsa_idx_pool_only_kernel<<<rc, 128u, 0, stream>>>(
                            sl->qsa_idx_raw + idx_rl, L.qsa.ik_norm, be->d_pos + ro, sl->qsa_idx_pooled + idx_pl,
                            rc, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                    }
                    if (is_sparse) {
                        q4_qsa_idx_q_kernel<<<rc * be->cfg.indexer_n_heads, 128u, 0, stream>>>(
                            be->d_idx_qkv + (size_t)ro * 640u, L.qsa.iq_norm, be->d_pos + ro,
                            be->d_idx_q_f32 + (size_t)ro * 512u, rc, be->cfg.indexer_n_heads,
                            be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                    }
                    q4_w10_qsa_prefill(
                        be->d_q_f32 + (size_t)ro * be->qsa_q_heads * 256u,
                        be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u,
                        is_sparse ? (be->d_idx_q_f32 + (size_t)ro * 512u) : nullptr,
                        sl->qsa_k + kv_l, sl->qsa_v + kv_l, sl->qsa_idx_pooled + idx_pl,
                        be->d_pos + ro, be->d_attn_out + (size_t)ro * be->qsa_q_heads * 256u,
                        rc, pos_offsets[b], be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len,
                        is_sparse, attn_scale, &be->w10, stream);
                    ro += rc;
                }
            }
            ep.mark(Q4_PH_QSA_ATTN, stream);
            const Q4DevProj *op = &L.qsa.o_proj;
            if (is_tp2) {
                void *oo = be->d_branch_f32;
                if (!q4_tp2_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
                    q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
            } else {
                void *oo = be->d_branch_bf16;
                if (!q4_tp2_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
            }
            ep.mark(Q4_PH_QSA_PROJ, stream);
        }

        /* 2c. MoE Hyper-Connection + MoE */
        q4_tp2_ar_and_hc(be, L.mhc, is_tp2, 0, !is_tp2, &h_cur, &h_alt, &inj_cur, &inj_alt,
            &mixed_cur, &sp_mixed_slot, M, sp_active, half_M, r0_sp, 1, ep, stream);
        q4_tp2_launch_moe_layer(L.moe, be->moe_pb, &be->w10, mixed_cur, be->d_router_logits,
            be->d_top_ids, be->d_top_w, be->d_moe_mid_xh, be->d_xh, be->d_sh_g, be->d_sh_u, be->d_sh_gate,
            be->d_sh_out, be->d_moe_down_tmp, is_tp2 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16,
            M, D, be->sh_inter_local, be->cfg.num_experts, is_tp2, sp_active, &be->comm, &have_rs_pushed, stream);
        ep.mark(Q4_PH_MOE_EXP, stream);
        if (is_tp2) {
            if (be->ple.enabled && (li + 1u) == be->ple.layer_id) {
                q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, D, stream);
                have_pending_branch = 1; have_pending_tp2_ar = 0; have_rs_pushed = 0;
                ep.mark(Q4_PH_TP2_AR, stream);
            } else { have_pending_tp2_ar = 1; have_pending_branch = 0; }
        }
    }

    /* 3. Final HC Mixer + lm_head */
    const int need_final_ag = (want_logits && be->has_lm_head) ? 1 : 0;
    q4_tp2_ar_and_hc(be, be->final_hc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
                     &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot,
                     M, sp_active, half_M, r0_sp, need_final_ag, ep, stream);
    if (!want_logits || !be->has_lm_head) { ep.finish(ph_ns); return; }

    uint32_t logit_rows = 0u;
    const uint16_t *lm_in = mixed_cur;
    if (is_verify || all_row_logits) {
        logit_rows = M;
    } else {
        logit_rows = num_slots;
        if (M == num_slots) { lm_in = mixed_cur; }
        else if (use_meta) {
            q4_logit_gather_last_meta_kernel<<<num_slots, 256u, 0, stream>>>(mixed_cur, be->d_logit_in, be->d_slot_meta, D);
            lm_in = be->d_logit_in;
        } else {
            uint32_t ro = 0u;
            for (uint32_t b = 0u; b < num_slots; ++b) {
                (void)hipMemcpyAsync(be->d_logit_in + (size_t)b * D, mixed_cur + (size_t)(ro + row_counts[b] - 1u) * D,
                                     (size_t)D * 2u, hipMemcpyDeviceToDevice, stream);
                ro += row_counts[b];
            }
            lm_in = be->d_logit_in;
        }
    }
    const bool used_h2b = (top_k == 0u && logit_rows <= 8u && be->lm_head.kind == Q4_PROJ_EXL3
        && q4_tp2_head2b_exact_greedy(&be->comm.target_head2b, be->lm_head.w, be->lm_head.svh,
            be->lm_head.k_bits * 2u, lm_in, logit_rows, be->vocab_start,
            be->d_out_tokens, be->d_out_max, &be->w10, stream));
    if (!used_h2b) {
        const bool i4_screen = (top_k == 0u && logit_rows <= 16u && be->lm_head_i4_ref != nullptr
            && be->lm_head_i4_ref->kind == Q4_PROJ_INT4_W32_TILED && be->lm_head.kind == Q4_PROJ_INT8_W32_TILED);
        const Q4DevProj *lmp = i4_screen ? be->lm_head_i4_ref : &be->lm_head;
        const uint32_t scr_k = i4_screen ? 32u : top_k;
        void *lmo = be->d_logits;
        if (!q4_tp2_try_dense_exl3<1>(lm_in, &lmp, &lmo, 1u, logit_rows, &be->w10, stream))
            q4_project_exl3_multi<1>(lm_in, &lmp, &lmo, 1u, be->d_xh, logit_rows, stream);
        q4_tp2_fast_logits_topk(be->d_logits, be->d_part_max, be->d_part_idx, (top_k > 0u) ? be->d_part_sum : nullptr,
            be->d_out_tokens, be->d_out_max, (top_k > 0u) ? be->d_out_lse : nullptr,
            (scr_k > 0u) ? be->d_out_top_ids : nullptr, (scr_k > 0u) ? be->d_out_top_vals : nullptr,
            logit_rows, be->vocab_local, be->vocab_start, scr_k, &be->w10, stream);
        if (i4_screen)
            q4_lm_head_rescore_i8_kernel<<<logit_rows, 256u, 0, stream>>>(
                lm_in, (const uint64_t *)be->lm_head.w, (const uint16_t *)be->lm_head.suh,
                be->d_out_top_ids, be->d_out_tokens, be->d_out_max, D, be->vocab_start, scr_k);
    }
    if (is_tp2)
        q4_tp2_merge_logits(&be->comm, be->d_out_tokens, be->d_out_max, (top_k > 0u) ? be->d_out_lse : nullptr,
            (top_k > 0u) ? be->d_out_top_ids : nullptr, (top_k > 0u) ? be->d_out_top_vals : nullptr,
            logit_rows, top_k, stream);
    ep.mark(Q4_PH_LM_HEAD, stream);
    ep.finish(ph_ns);
}

#ifdef Q4_ENABLE_TP2
extern "C" void q4_tp2_drop_weight_cache(const Q4StIndex *idx, const char *model_dir);
static inline SfStatus q4_tp2_post_alloc_scratch(
    Q4Backend *be, const char *model_dir, char *err, size_t err_cap
) {
    SfStatus s = q4_hip_alloc_scratch(be, err, err_cap);
    if (s != SF_OK) return s;
    if (be->has_real_weights && be->has_lm_head && be->lm_head.kind == Q4_PROJ_EXL3)
        (void)q4_w10_head2b_build(be->lm_head.w, be->lm_head.suh, be->lm_head.svh,
            be->lm_head.k_bits * 2u, be->lm_head.K, be->lm_head.N,
            be->max_logit_rows, &be->comm.target_head2b, &be->weight_vram_bytes, be->stream);
    if (be->has_real_weights && be->st_ref != nullptr && be->topo.tp_rank == 0u)
        q4_tp2_drop_weight_cache(be->st_ref, model_dir);
    return SF_OK;
}
static inline void q4_tp2_gather_ple_if_needed(const Q4Backend *be, uint32_t chunk_M,
    const Q4StIndex *idx, const uint32_t *row_ids, uint32_t total_heads, uint16_t *dst_bf16) {
    if (be->comm.enabled && be->topo.tp_rank != 0u && chunk_M > 64u) return;
    q4_st_gather_ple_bf16(idx, row_ids, total_heads, dst_bf16);
}
#define q4_st_gather_ple_bf16(idx_, ids_, nh_, dst_) \
    q4_tp2_gather_ple_if_needed(be, M, (idx_), (ids_), (nh_), (dst_))
#define q4_hip_alloc_scratch(be_, err_, cap_) q4_tp2_post_alloc_scratch((be_), model_dir, (err_), (cap_))
#endif

#endif /* Q4_TP2_FORWARD_HPP */
