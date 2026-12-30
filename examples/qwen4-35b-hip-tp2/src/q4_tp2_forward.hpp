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
#include "q4_tp2_gdn_fused.hpp"
#include "q4_tp2_sp.hpp"

#ifdef Q4_ENABLE_TP2
extern void q4_tp2_moe_router257_f16(const uint16_t *x_bf16, const uint16_t *w_f16, float *y_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream);
extern void q4_tp2_w10_moe_decode_verify_p2p(const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl, void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k, Q4W10Scratch *sc, uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch, uint32_t *p2p_block_done, size_t p2p_slot_u16, hipStream_t stream);
extern void q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, hipStream_t stream);
#endif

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

static inline void q4_tp2_ar_and_hc(
    Q4Backend *be, const Q4DevHc &hc, int has_pending_ar, int rs_already_pushed, int has_pending_branch,
    uint16_t **h_cur, uint16_t **h_alt, uint16_t **inj_cur, uint16_t **inj_alt,
    uint16_t **mixed_out, uint32_t *sp_mixed_slot,
    uint32_t M, int sp_active, int sp_planar, uint32_t half_M, uint32_t r0_sp, int do_ag,
    Q4EventProf &ep, hipStream_t stream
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
        ep.mark(Q4_PH_HC, stream);
        return;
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
            ep.mark(Q4_PH_HC, stream); return;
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
        ep.mark(Q4_PH_HC, stream); return;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M >= 2u && M <= 64u && be->comm.hc_x_q != nullptr) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(*h_cur, be->d_branch_f32, *inj_cur, be->d_x_norm,
            be->comm.hc_x_q, be->comm.hc_x_sc, hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed,
            be->w10.hc_work, be->cfg.rms_norm_eps, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), M, rs_already_pushed, stream);
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        ep.mark(Q4_PH_HC, stream); return;
    }
    if (has_pending_ar && be->comm.enabled && w10_ok && M > 64u && ((size_t)M * D * sizeof(uint16_t)) <= be->comm.slot_bytes) {
        q4_tp2_ar_hc_norm_inject_bf16(&be->comm, be->d_branch_f32, *h_cur, *inj_cur, be->d_x_norm,
            hc.hc_norm, M, D, be->cfg.rms_norm_eps, stream);
        ep.mark(Q4_PH_TP2_AR, stream);
        q4_tp2_launch_hc_step_out(be, hc, nullptr, h_cur, h_alt, inj_cur, inj_alt, be->d_mixed, M, 1, stream);
        ep.mark(Q4_PH_HC, stream); return;
    }
#else
    (void)rs_already_pushed; (void)sp_mixed_slot;
    (void)sp_active; (void)sp_planar; (void)half_M; (void)r0_sp; (void)do_ag; (void)w10_ok;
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

static inline int q4_tp2_launch_attn_out(
    Q4Backend *be, const Q4DevProj *op, const Q4DevHc &next_hc, uint32_t M, int is_tp2, int sp_active, hipStream_t stream
) {
    (void)sp_active;
    void *oo = is_tp2 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16;
    if (is_tp2) {
#ifdef Q4_ENABLE_TP2
        if (M >= 2u && M <= 64u && op->kind == Q4_TP2_PROJ_INT8_W128 && be->comm.hc_x_q != nullptr
            && next_hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr
            && be->cfg.hc_count == 4u && be->cfg.hidden_size == 2048u) {
            const Q4Tp2W128P2p p2p{ (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.slot_bytes / sizeof(uint16_t) };
            if (q4_tp2_w128_dispatch<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream, &p2p)) return 1;
        }
#else
        (void)next_hc;
#endif
        if (!q4_tp2_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
            q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    } else if (!q4_tp2_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream)) {
        q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    }
    return 0;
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
    const bool collapse_ns = (use_meta && is_verify && num_slots >= 3u);
    const uint32_t meta_ns = collapse_ns ? ((M < 8u) ? M : 8u) : num_slots;
    const uint32_t half_M = (M + 1u) >> 1u;
    const bool sp_eligible = (is_tp2 && !use_meta && M >= 256u && (half_M * 2u) <= Q4_TP2_PREFILL_CHUNK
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
    if (sp_eligible && !be->ple.enabled) activate_sp();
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
                dim3 pg(wide / 256u, meta_ns);
                if (is_verify) q4_ple_conv_meta_kernel<1><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur, be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
                else q4_ple_conv_meta_kernel<0><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur, be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
                    (void)hipMemcpyAsync(be->d_ple_conv_in, sl->ple_tail, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    (void)hipMemcpyAsync(be->d_ple_conv_in + (size_t)9u * wide, be->d_ple_normed + (size_t)ro * wide, (size_t)rc * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    q4_ple_conv_kernel<<<(uint32_t)(((size_t)rc * wide + 255u) / 256u), 256u, 0, stream>>>(
                        be->d_ple_conv_in, be->ple.conv_w, be->d_ple_gated + (size_t)ro * wide, h_cur + (size_t)ro * wide, rc, wide, 4u, 3u);
                    (void)hipMemcpyAsync(sl->ple_tail, be->d_ple_conv_in + (size_t)rc * wide, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
                    ro += rc;
                }
            }
            if (sp_eligible && !sp_active) activate_sp();
            ep.mark(Q4_PH_EMBED_PLE, stream);
        }

        /* 2a. Attention Hyper-Connection */
        q4_tp2_ar_and_hc(be, L.ahc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
            &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot, M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream);
        have_pending_tp2_ar = 0; have_rs_pushed = 0; have_pending_branch = 1;

        if (be->tap_layer_map[li] > 0u) {
            const uint32_t tap_off = (num_slots == 1u && M > Q4_TAP_RING_ROWS) ? (M - Q4_TAP_RING_ROWS) : 0u;
            const uint32_t tap_m = M - tap_off;
            q4_capture_tap_kernel<<<tap_m, 256u, 0, stream>>>(
                mixed_cur + (size_t)tap_off * D, be->d_slot_rings + tap_off, be->d_pos + tap_off, tap_m, D,
                be->tap_layer_map[li] - 1u, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS);
        }

        /* 2b. Attention (GDN or QSA) */
        int have_attn_rs = 0;
        if (!L.is_full_attn) {
            const Q4DevProj *gdn_ps[2] = { &L.gdn.in_qkv, &L.gdn.in_z };
            void *gdn_os[2] = { be->d_qkv, be->d_z };
            if (!q4_tp2_try_dense_exl3<0>(mixed_cur, gdn_ps, gdn_os, 2u, M, &be->w10, stream))
                q4_project_exl3_multi<0>(mixed_cur, gdn_ps, gdn_os, 2u, be->d_xh, M, stream);
            const bool use_wy_w10 = (!use_meta && !is_verify && be->w10.arena != nullptr);
            const bool use_gdn_fused = (use_meta && (is_verify || M <= 8u)
                && be->comm.gdn_qk_flags != nullptr && be->comm.gdn_part_ss != nullptr
                && (L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16)
                && L.gdn.in_b.kind == L.gdn.in_a.kind);
            if (use_wy_w10) {
                if (M >= 128u && (D & 127u) == 0u && L.gdn.in_a.N <= 32u && L.gdn.in_a.N == L.gdn.in_b.N
                    && L.gdn.in_a.kind == Q4_PROJ_F16 && L.gdn.in_b.kind == Q4_PROJ_F16) {
                    q4_tp2_dense_f16_pair_wmma(mixed_cur, (const uint16_t *)L.gdn.in_a.w,
                        (const uint16_t *)L.gdn.in_b.w, be->d_a, be->d_b, M, D, L.gdn.in_a.N, stream);
                } else {
                    q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                    q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                }
            } else if (!use_gdn_fused) {
                if ((L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16) && L.gdn.in_b.kind == L.gdn.in_a.kind) {
                    const int is_f16 = (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0;
                    const uint16_t *wa = (const uint16_t *)L.gdn.in_a.w, *wb = (const uint16_t *)L.gdn.in_b.w;
                    dim3 gab(be->gdn_v_heads, (M + 7u) / 8u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<8, 1><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<8, 0><<<gab, 256u, 0, stream>>>(mixed_cur, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else {
                    q4_project<0>(mixed_cur, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                    q4_project<0>(mixed_cur, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                    q4_gdn_gate_beta_kernel<<<(M * be->gdn_v_heads + 255u) / 256u, 256u, 0, stream>>>(
                        be->d_a, be->d_b, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, be->gdn_v_heads);
                }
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
                    q4_tp2_w10_gdn_wy_prefill(be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l,
                        be->d_a + (size_t)ro * be->gdn_v_heads, be->d_b + (size_t)ro * be->gdn_v_heads, L.gdn.a_log,
                        L.gdn.dt_bias, sl->gdn_ssm + ssm_l, L.gdn.norm_w, be->d_z + (size_t)ro * be->gdn_vw,
                        be->d_attn_out + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads,
                        be->cfg.gdn_gate_silu ? 0 : 1, be->cfg.rms_norm_eps, &be->w10, stream,
                        be->comm.aux_stream, be->comm.wy_ready, be->comm.wy_free);
                    ro += rc;
                }
            } else if (use_gdn_fused) {
                q4_tp2_launch_gdn_fused_meta(
                    be->d_qkv, L.gdn.conv_w, mixed_cur,
                    (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w,
                    (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0, L.gdn.a_log, L.gdn.dt_bias,
                    be->d_slot_meta, conv_l, ssm_l,
                    (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step, Q4_MAX_VERIFY_ROWS,
                    be->d_gdn_y, be->comm.gdn_qk_flags, meta_ns, D, be->gdn_k_heads, be->gdn_v_heads,
                    be->cfg.rms_norm_eps, L.gdn.norm_w, be->d_z, be->d_attn_out, be->comm.gdn_part_ss,
                    be->cfg.gdn_gate_silu, is_verify, stream);
            } else if (use_meta) {
                dim3 cg(2u * be->gdn_k_heads + be->gdn_v_heads, meta_ns), rg(16u, be->gdn_v_heads, meta_ns);
                if (is_verify) {
                    q4_gdn_conv_qknorm_meta_kernel<1><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_meta_verify_kernel<<<rg, 128u, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, be->d_slot_meta, ssm_l, (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                } else {
                    q4_gdn_conv_qknorm_meta_kernel<0><<<cg, 128u, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_meta_decode_kernel<<<rg, 128u, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, be->d_slot_meta, ssm_l, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                }
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
                    q4_gdn_conv_qknorm_kernel<<<2u * be->gdn_k_heads + be->gdn_v_heads, 128u, 0, stream>>>(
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
            if (!use_wy_w10 && !use_gdn_fused) {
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
            have_attn_rs = q4_tp2_launch_attn_out(be, &L.gdn.out_proj, L.mhc, M, is_tp2, sp_active, stream);
            ep.mark(Q4_PH_GDN_PROJ, stream);
        } else {
            const Q4DevProj *qps[4] = { &L.qsa.q_proj, &L.qsa.k_proj, &L.qsa.v_proj, &L.qsa.idx_qkv };
            void *qos[4] = { be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv };
            if (!q4_tp2_try_dense_exl3<0>(mixed_cur, qps, qos, 4u, M, &be->w10, stream)) {
                for (uint32_t qi = 0u; qi < 4u; ++qi)
                    q4_project<0>(mixed_cur, *qps[qi], qos[qi], be->d_xh, M, stream);
            }
            ep.mark(Q4_PH_QSA_PROJ, stream);

            const size_t kv_l = (size_t)L.type_index * be->qsa_kv_heads * be->max_seq_len * 256u;
            const size_t idx_rl = (size_t)L.type_index * Q4_IDX_RAW_RING * 128u;
            const size_t idx_pl = (size_t)L.type_index * ((be->max_seq_len + 3u) / 4u) * 128u;
            const float attn_scale = 0.0625f;
            if (use_meta) {
                dim3 pg(be->qsa_q_heads + 2u * be->qsa_kv_heads + 1u, M);
                if (M == num_slots && !collapse_ns)
                    q4_qsa_prep_meta_kernel<1><<<pg, 256u, 0, stream>>>(be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos, be->d_q_f32, be->d_slot_meta,
                        kv_l, idx_rl, idx_pl, be->qsa_q_heads, be->qsa_kv_heads, be->cfg.indexer_n_heads,
                        be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                else {
                    q4_qsa_prep_meta_kernel<0><<<pg, 256u, 0, stream>>>(be->d_qkv, be->d_z, be->d_attn_out, be->d_idx_qkv,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos, be->d_q_f32, be->d_slot_meta,
                        kv_l, idx_rl, idx_pl, be->qsa_q_heads, be->qsa_kv_heads, be->cfg.indexer_n_heads,
                        be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                    q4_qsa_idx_pool_meta_kernel<<<M, 128u, 0, stream>>>(be->d_slot_meta, idx_rl, idx_pl, L.qsa.ik_norm,
                        be->d_pos, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                }
                if (is_sparse)
                    q4_qsa_idx_q_kernel<<<M * be->cfg.indexer_n_heads, 128u, 0, stream>>>(be->d_idx_qkv, L.qsa.iq_norm,
                        be->d_pos, be->d_idx_q_f32, M, be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                q4_w10_qsa_decode_meta(be->d_q_f32, be->d_qkv, is_sparse ? be->d_idx_q_f32 : nullptr, be->d_slot_meta,
                    kv_l, idx_pl, be->d_pos, be->d_attn_out, M, be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len,
                    is_sparse, attn_scale, &be->w10, stream);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
                    q4_tp2_w10_qsa_prefill_v2(
                        be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u, be->d_z + (size_t)ro * be->qsa_kv_heads * 256u,
                        be->d_attn_out + (size_t)ro * be->qsa_kv_heads * 256u, be->d_idx_qkv + (size_t)ro * 640u,
                        L.qsa.q_norm, L.qsa.k_norm, L.qsa.iq_norm, L.qsa.ik_norm,
                        sl->qsa_k + kv_l, sl->qsa_v + kv_l, sl->qsa_idx_raw + idx_rl, sl->qsa_idx_pooled + idx_pl,
                        be->d_pos + ro, be->d_attn_out + (size_t)ro * be->qsa_q_heads * 256u, rc, pos_offsets[b],
                        be->qsa_q_heads, be->qsa_kv_heads, be->cfg.indexer_n_heads, be->max_seq_len, is_sparse,
                        attn_scale, be->cfg.rope_theta, be->cfg.rms_norm_eps, &be->w10, stream);
                    ro += rc;
                }
            }
            ep.mark(Q4_PH_QSA_ATTN, stream);
            have_attn_rs = q4_tp2_launch_attn_out(be, &L.qsa.o_proj, L.mhc, M, is_tp2, sp_active, stream);
            ep.mark(Q4_PH_QSA_PROJ, stream);
        }

        /* 2c. MoE Hyper-Connection + MoE */
        q4_tp2_ar_and_hc(be, L.mhc, is_tp2, have_attn_rs, !is_tp2, &h_cur, &h_alt, &inj_cur, &inj_alt,
            &mixed_cur, &sp_mixed_slot, M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream);
#ifdef Q4_ENABLE_TP2
        if (M >= 2u && M <= 64u && is_tp2 && L.moe.w10.ready && be->w10.arena != nullptr
            && q4_tp2_moe_verify_ok(L.moe.w10, be->sh_inter_local) && be->cfg.num_experts == 256u
            && L.moe.router257.w != nullptr && L.moe.router257.kind == Q4_PROJ_F16 && (D & 127u) == 0u) {
            const bool next_is_ple = (be->ple.enabled && (li + 1u) == be->ple.layer_id);
            const bool next_hc_ok = (li + 1u < be->cfg.num_layers) ? (be->layers[li + 1u].ahc.w10.dn_q != nullptr) : (want_logits && be->has_lm_head && be->final_hc.w10.dn_q != nullptr);
            const bool fuse_p2p = (!next_is_ple && next_hc_ok && be->comm.hc_x_q != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u);
            q4_tp2_moe_router257_f16(mixed_cur, (const uint16_t *)L.moe.router257.w, be->d_router_logits, M, D, L.moe.router257.N, stream);
            if (fuse_p2p) {
                q4_tp2_w10_moe_decode_verify_p2p(be->d_router_logits, mixed_cur, &L.moe.w10, be->d_branch_f32, 1, M, D, be->cfg.num_experts, 8u, &be->w10, (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.slot_bytes / sizeof(uint16_t), stream);
                have_rs_pushed = 1;
            } else {
                q4_w10_moe_decode_verify(be->d_router_logits, mixed_cur, &L.moe.w10, be->d_branch_f32, 1, M, D, be->cfg.num_experts, 8u, &be->w10, stream);
                have_rs_pushed = 0;
            }
        } else
#endif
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
    if (!did_1row_final) {
        q4_tp2_ar_and_hc(be, be->final_hc, have_pending_tp2_ar, have_rs_pushed, have_pending_branch,
                         &h_cur, &h_alt, &inj_cur, &inj_alt, &mixed_cur, &sp_mixed_slot,
                         M, sp_active, sp_planar, half_M, r0_sp, 1, ep, stream);
    }

    uint32_t logit_rows = 0u;
    const uint16_t *lm_in = did_1row_final ? be->d_logit_in : mixed_cur;
    if (did_1row_final) { logit_rows = 1u; }
    else if (is_verify || all_row_logits) { logit_rows = M; }
    else {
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
    const Q4W10HeadTp2Peer tp2_h = is_tp2 ? Q4W10HeadTp2Peer{
        (float *)be->comm.peer_recv, (const float *)be->comm.local_recv,
        be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.slot_bytes / sizeof(float)
    } : Q4W10HeadTp2Peer{};
    const bool used_hs = (!all_row_logits && be->head_screen.ready && top_k == 0u && logit_rows <= 16u
        && q4_w10_head_screen_step(&be->head_screen, lm_in, be->d_logits, be->d_out_tokens, be->d_out_max,
            nullptr, nullptr, nullptr, logit_rows, 0u, be->vocab_start, is_tp2 ? &tp2_h : nullptr, stream) != 0);
    if (!used_hs) {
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

#endif /* Q4_TP2_FORWARD_HPP */
