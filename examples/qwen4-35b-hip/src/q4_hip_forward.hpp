/*
 * q4_hip_forward.hpp — 40-layer hybrid GDN + Indexed Sparse QSA + PLE + MoE forward
 * pass for Qwen4-35B-A3B (TP=1 and TP=2 with single-graph fused HIP P2P AllReduce).
 */
#ifndef Q4_HIP_FORWARD_HPP
#define Q4_HIP_FORWARD_HPP

#include "q4_hip_fused_exl3.hpp"
#include "q4_hip_dflash_run.hpp"
#include "q4_hip_fused_hc.hpp"
#include "q4_hip_hc_wmma.hpp"
#include "q4_hip_batch_attn.hpp"
#include "q4_hip_gdn_fused.hpp"
#include "q4_hip_qsa_prefill.hpp"
#include "q4_hip_prefill_planar.hpp"

static int q4_launch_hc_step(Q4Backend *be, const Q4DevHc &hc, const uint16_t *branch,
    uint16_t **h_cur, uint16_t **h_alt, uint16_t **inj_cur, uint16_t **inj_alt,
    uint32_t M, int skip_norm_inject, int fuse_tp2_peer, hipStream_t stream,
    const float *part_sq = nullptr, void *mixed_xh = nullptr, int tap_slot = -1) {
    (void)mixed_xh;
    const uint32_t D = be->cfg.hidden_size;
    if (hc.w10.dn_f16 != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        int ret_flags = 0;
        if (!skip_norm_inject && M == 1u) {
            uint16_t *h_out = (branch != nullptr) ? *h_alt : *h_cur;
            q4_w10_hc_norm_gates_mix_f16_m1(*h_cur, branch, branch ? *inj_cur : nullptr, h_out, be->d_x_norm,
                hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps, stream);
            if (branch != nullptr) { uint16_t *t = *h_cur; *h_cur = *h_alt; *h_alt = t; }
        } else if (!skip_norm_inject && M <= 64u) {
            ret_flags = q4_w10_hc_norm_gates_mix_f16_ext(*h_cur, branch, branch ? *inj_cur : nullptr, be->d_x_norm,
                be->d_xh, hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, M, be->cfg.rms_norm_eps,
                (tap_slot >= 0) ? be->d_slot_rings : nullptr, be->d_pos, tap_slot, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS, stream);
        } else {
            uint16_t *xn = (M > 128u && be->w10.arena != nullptr) ? (uint16_t *)be->w10.arena : be->d_x_norm;
            if (!skip_norm_inject) q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256, 0, stream>>>(*h_cur, branch, branch ? *inj_cur : nullptr, xn, hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
            q4_w10_hc_gates_mix_f16_wmma(xn, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, M, stream);
        }
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        return ret_flags;
    }
    if (hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr && be->cfg.hc_count == 4u && D == 2048u) {
        uint16_t *inj_out = hc.has_inject ? *inj_alt : nullptr;
        if (!skip_norm_inject && M == 1u) {
            uint16_t *h_out = (branch != nullptr) ? *h_alt : *h_cur;
            q4_w10_hc_norm_gates_mix_m1(*h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, h_out, be->d_x_norm,
                hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps, stream);
            if (branch != nullptr) { uint16_t *t = *h_cur; *h_cur = *h_alt; *h_alt = t; }
            if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
            return 0;
        }
        if (M >= 96u && !skip_norm_inject && be->w10.arena != nullptr) {
            const Q4W10HcTp2Peer *peer_p = nullptr;
#ifdef Q4_ENABLE_TP2
            Q4W10HcTp2Peer peer{};
            if (fuse_tp2_peer && be->comm.enabled) {
                const size_t sc_off = (fuse_tp2_peer == 2) ? (((size_t)M * D + 255u) & ~size_t(255u)) : 0u;
                peer = { be->comm.local_recv, be->comm.dev_epoch, be->comm.slot_bytes, sc_off, be->comm.rank };
                peer_p = &peer;
            }
#else
            (void)fuse_tp2_peer;
#endif
            q4_w10_hc_prefill_fused(*h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, hc.hc_norm, &hc.w10,
                be->d_hc_act, inj_out, be->d_mixed, (float *)be->w10.arena, M, be->cfg.rms_norm_eps, peer_p, part_sq, stream);
            if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
            return 0;
        }
        int ret_flags = 0;
        if (!skip_norm_inject && M <= 64u) {
            int8_t *xq = (int8_t *)be->d_xh;
            ret_flags = q4_w10_hc_norm_gates_mix_iu8_ext(*h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, be->d_x_norm,
                xq, (float *)(xq + (size_t)M * 8192u), hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work,
                M, be->cfg.rms_norm_eps, (tap_slot >= 0) ? be->d_slot_rings : nullptr, be->d_pos, tap_slot, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS, stream);
        } else {
            if (!skip_norm_inject) q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256, 0, stream>>>(*h_cur, branch, (branch != nullptr) ? *inj_cur : nullptr, be->d_x_norm, hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
            q4_w10_hc_gates_mix_wmma(be->d_x_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, be->w10.hc_work, M, stream);
        }
        if (hc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
        return ret_flags;
    }
    const uint16_t *prev_inj = (branch != nullptr) ? *inj_cur : nullptr;
    const bool i8_hc = (hc.down.kind == Q4_PROJ_INT8_W32_TILED && hc.up.kind == Q4_PROJ_INT8_W32_TILED
        && hc.up.K == 256u && be->cfg.hc_count == 4u && (!hc.has_inject || hc.inject.kind == Q4_PROJ_F16 || hc.inject.kind == Q4_PROJ_BF16));
    if (!skip_norm_inject) {
        dim3 ngrid(be->cfg.hc_count, M);
        if (i8_hc) q4_hc_norm_inject_kernel<1><<<ngrid, 256, 0, stream>>>(*h_cur, branch, prev_inj, be->d_x_norm, hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
        else       q4_hc_norm_inject_kernel<0><<<ngrid, 256, 0, stream>>>(*h_cur, branch, prev_inj, be->d_x_norm, hc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
    }
    if (i8_hc) {
        const uint32_t gx = be->cfg.hc_lowrank >> 4u;
        const uint16_t *inj_w = hc.has_inject ? (const uint16_t *)hc.inject.w : nullptr;
        uint16_t *inj_out = hc.has_inject ? *inj_cur : nullptr;
        const bool inj_f16 = (hc.has_inject && hc.inject.kind == Q4_PROJ_F16);
        if (M >= 128u) {
            const uint32_t m64 = (M + 63u) >> 6u;
            if ((be->cfg.hc_lowrank & 127u) == 0u) {
                if (inj_f16) q4_hc_down_prefill_lds_kernel<1><<<dim3(be->cfg.hc_lowrank >> 7u, m64), 256, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_act, inj_out, M, hc.down.K, be->cfg.hc_lowrank);
                else         q4_hc_down_prefill_lds_kernel<0><<<dim3(be->cfg.hc_lowrank >> 7u, m64), 256, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_act, inj_out, M, hc.down.K, be->cfg.hc_lowrank);
            } else if (inj_f16) {
                q4_hc_down_prefill_kernel<1><<<dim3(gx, m64), 128, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_act, inj_out, M, hc.down.K, be->cfg.hc_lowrank);
            } else {
                q4_hc_down_prefill_kernel<0><<<dim3(gx, m64), 128, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_act, inj_out, M, hc.down.K, be->cfg.hc_lowrank);
            }
            q4_hc_up_mix_prefill_kernel<<<dim3(D / 128u, m64), 256, 0, stream>>>(be->d_hc_act, (const uint64_t *)hc.up.w, (const uint16_t *)hc.up.suh, be->d_x_norm, be->d_mixed, M, D);
            return 0;
        }
        const uint32_t m_tiles = (M + 15u) >> 4u;
        float *part_inj = hc.has_inject ? be->d_hc_inj_f32 : nullptr;
        if (inj_f16) q4_hc_down_wmma_m16_kernel<1><<<dim3(gx, Q4_HC_DOWN_SK, m_tiles), 128, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_up, part_inj, M, hc.down.K, be->cfg.hc_lowrank);
        else         q4_hc_down_wmma_m16_kernel<0><<<dim3(gx, Q4_HC_DOWN_SK, m_tiles), 128, 0, stream>>>(be->d_x_norm, (const uint64_t *)hc.down.w, (const uint16_t *)hc.down.suh, inj_w, be->d_hc_up, part_inj, M, hc.down.K, be->cfg.hc_lowrank);
        q4_hc_up_mix_wmma_kernel<1><<<dim3(D / 16u, m_tiles), 256, 0, stream>>>(be->d_hc_up, part_inj, nullptr, inj_out, (const uint64_t *)hc.up.w, (const uint16_t *)hc.up.suh, be->d_x_norm, be->d_mixed, M, D);
        return 0;
    }
    q4_project<1>(be->d_x_norm, hc.down, be->d_hc_down, be->d_xh, M, stream);
    if (hc.has_inject) q4_project<1>(be->d_x_norm, hc.inject, be->d_hc_inj_f32, be->d_xh, M, stream);
    const uint32_t gw = be->cfg.hc_lowrank + (hc.has_inject ? be->cfg.hc_count : 0u);
    q4_hc_gates_kernel<<<(M * gw + 255u) / 256u, 256, 0, stream>>>(be->d_hc_down, hc.has_inject ? be->d_hc_inj_f32 : nullptr, be->d_hc_act, hc.has_inject ? be->d_hc_inj : nullptr, M, be->cfg.hc_lowrank, be->cfg.hc_count);
    if (hc.up.kind == Q4_PROJ_INT8_W32_TILED && hc.up.K == 256u && be->cfg.hc_count == 4u) {
        q4_hc_up_mix_wmma_kernel<0><<<dim3(D / 16u, (M + 15u) / 16u), 256, 0, stream>>>(nullptr, nullptr, be->d_hc_act, nullptr, (const uint64_t *)hc.up.w, (const uint16_t *)hc.up.suh, be->d_x_norm, be->d_mixed, M, D);
        return 0;
    }
    q4_project<1>(be->d_hc_act, hc.up, be->d_hc_up, be->d_xh, M, stream);
    q4_hc_mix_kernel<<<(M * D + 255u) / 256u, 256, 0, stream>>>(be->d_hc_up, be->d_x_norm, be->d_mixed, M, be->cfg.hc_count, D);
    return 0;
}

static inline void q4_launch_hc_planar(Q4Backend *be, const Q4DevHc &hc, const void *h_cur,
    void *inj_out, uint32_t rows, uint32_t h_rs, uint32_t h_ss, hipStream_t stream, uint32_t row_start = 0u) {
    if (hc.w10.dn_f16 != nullptr) q4_w10_hc_gates_mix_f16_planar(h_cur, be->d_part_sq, be->d_hc_rinv, hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, rows, h_rs, h_ss, be->cfg.rms_norm_eps, stream, row_start);
    else q4_w10_hc_gates_mix_planar(h_cur, be->d_part_sq, be->d_hc_rinv, hc.hc_norm, &hc.w10, be->d_hc_act, inj_out, be->d_mixed, rows, h_rs, h_ss, be->cfg.rms_norm_eps, stream, row_start);
}

static inline void q4_launch_attn_out(
    Q4Backend *be, const Q4DevProj *op, uint16_t *h_cur, const uint16_t *inj_cur,
    uint32_t M, bool use_planar, uint32_t h_rs, uint32_t h_ss, int tp2_f32, hipStream_t stream, int pre_quant = 0
) {
    if (use_planar) {
        if (op->kind == Q4_PROJ_EXL3) {
#ifdef Q4_ENABLE_TP2
            (void)q4_w10_w4a8_dense_hc(be->d_attn_out, op->w, op->suh, op->svh, h_cur, inj_cur, be->d_part_sq, op->k_bits * 2u, M, op->K, op->N, h_rs, h_ss, &be->w10, stream);
#else
            (void)q4_w10_mm_pr_prefill_hc(be->d_attn_out, op->w, op->suh, op->svh, h_cur, inj_cur, be->d_part_sq, op->k_bits * 2u, M, op->K, op->N, h_rs, h_ss, &be->w10, stream);
#endif
            return;
        }
        if (op->kind == Q4_PROJ_INT8_W128_TILED && q4_project_tiled_i8_w128_hc(be->d_attn_out, op, h_cur, inj_cur, be->d_part_sq, M, h_rs, h_ss, &be->w10, stream)) return;
    }
    void *oo = tp2_f32 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16;
    if (tp2_f32) {
        if (!q4_w10_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
            q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp, pre_quant);
    } else if (!q4_w10_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream)) {
        q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp, pre_quant);
    }
}

static inline void q4_launch_tp2_ar_or_fuse(
    Q4Backend *be, const Q4DevHc &next_hc, uint16_t *h_cur, const uint16_t *inj_cur,
    uint32_t M, int *out_fused_norm, int *out_fuse_peer, hipStream_t stream
) {
    *out_fused_norm = 0;
    *out_fuse_peer = 0;
#ifdef Q4_ENABLE_TP2
    const uint32_t D = be->cfg.hidden_size;
    if (be->comm.enabled && M >= 2u && M <= 64u && D == 2048u && be->cfg.hc_count == 4u
        && next_hc.w10.dn_q != nullptr) {
        q4_tp2_ar_hc_norm_inject_kernel<0><<<M, 256, 0, stream>>>(
            be->d_branch_f32, (float *)be->comm.peer_recv, (const float *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch,
            h_cur, inj_cur, be->d_x_norm, next_hc.hc_norm,
            be->comm.rank, be->comm.slot_bytes / sizeof(float), M, D, be->cfg.rms_norm_eps);
        *out_fused_norm = 1;
        return;
    }
    if (be->comm.enabled && M > 64u) {
        if (M >= 96u && D == 2048u && be->cfg.hc_count == 4u && next_hc.w10.dn_q != nullptr && be->w10.arena != nullptr) {
            (void)q4_tp2_push_sync_i8(&be->comm, be->d_branch_bf16, M, D, stream);
            *out_fuse_peer = 2;
        } else {
            q4_tp2_allreduce_bf16_inplace(&be->comm, be->d_branch_bf16, M, D, stream);
        }
        return;
    }
#else
    (void)next_hc; (void)h_cur; (void)inj_cur;
#endif
    q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, be->cfg.hidden_size, stream);
}

static void q4_launch_forward_chunk(
    Q4Backend *be, const uint32_t *slot_ids, const uint32_t *pos_offsets, const uint32_t *row_counts,
    uint32_t num_slots, uint32_t M, int is_verify, int is_sparse, int want_logits, int all_row_logits,
    uint32_t top_k, uint64_t *ph_ns, Q4GraphEntry *cap_ent, hipStream_t stream
) {
    Q4EventProf ep;
    ep.begin(ph_ns != nullptr, stream);
    const uint32_t D = be->cfg.hidden_size;
    const int is_tp2 = (be->comm.enabled != 0u), tp2_f32 = (is_tp2 && M <= 64u) ? 1 : 0;
    const bool use_meta = (M <= 64u && num_slots <= 8u && (is_verify || M == num_slots));
    const bool use_planar = (!use_meta && !is_tp2 && !is_verify && M > 64u
        && (M >= 128u || be->layers[be->layer_start].ahc.w10.dn_f16 != nullptr || be->layers[be->layer_start].gdn.out_proj.kind == Q4_PROJ_INT8_W128_TILED)
        && be->cfg.hc_count == 4u && D == 2048u && be->w10.arena != nullptr
        && (be->layers[be->layer_start].ahc.w10.dn_f16 != nullptr || be->layers[be->layer_start].ahc.w10.dn_q != nullptr)
        && be->layers[be->layer_start].moe.w10.ready != 0u);
    const uint32_t h_rs = Q4_H_ROW_STRIDE;
    const uint32_t h_ss = M * h_rs + Q4_H_STREAM_PAD;

    /* 1. Token Embedding (Stage 0) OR PP=2 Stage 1 P2P Activation Receive */
    uint16_t *h_cur = be->d_h, *h_alt = be->d_h_alt, *inj_cur = be->d_hc_inj, *inj_alt = be->d_hc_inj + (size_t)M * 4u;
    int have_pending_branch = 0, have_pending_tp2_ar = 0, have_fused_norm = 0;
    if (be->pp2.enabled && be->topo.pp_rank > 0u) {
        if (use_planar) q4_pp2_recv_planar(&be->pp2, h_cur, be->d_part_sq, M, D, h_rs, h_ss, stream);
        else { q4_pp2_recv_decode(&be->pp2, h_cur, be->d_branch_bf16, inj_cur, M, D, stream); have_pending_branch = 1; }
    } else {
        q4_launch_embed_step(be, M, use_planar, h_rs, h_ss, stream);
    }
    ep.mark(Q4_PH_EMBED_PLE, stream);

    /* 2. Stage-Local Hybrid Layers */
    for (uint32_t li = be->layer_start; li < be->layer_end; ++li) {
        const Q4DevLayer &L = be->layers[li];

        /* PLE runs at start of layer `ple.layer_id` after folding previous layer's MoE branch */
        if (be->ple.enabled && li == be->ple.layer_id) {
            if (use_planar) {
                q4_launch_ple_planar(be, h_cur, be->d_part_sq, slot_ids, row_counts, num_slots, M, h_rs, h_ss, stream);
            } else {
                if (have_pending_branch) {
                    dim3 ng(be->cfg.hc_count, M);
                    uint16_t *xn_tmp = (M > 128u && be->w10.arena != nullptr) ? (uint16_t *)be->w10.arena : be->d_x_norm;
                    q4_hc_norm_inject_kernel<0><<<ng, 256, 0, stream>>>(
                        h_cur, be->d_branch_bf16, inj_cur, xn_tmp, L.ahc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
                    have_pending_branch = 0;
                }
                if (cap_ent != nullptr) {
                    (void)hipStreamEndCapture(stream, &cap_ent->graph);
                    (void)hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
                }
                q4_launch_ple_legacy(be, h_cur, slot_ids, row_counts, num_slots, M, use_meta, is_verify, stream);
            }
            ep.mark(Q4_PH_EMBED_PLE, stream);
        }

        /* 2a. Attention Hyper-Connection */
        int ahc_flags = 0;
        const int tap_slot = (be->tap_layer_map[li] > 0u) ? ((int)be->tap_layer_map[li] - 1) : -1;
        if (use_planar) {
            q4_launch_hc_planar(be, L.ahc, h_cur, inj_cur, M, h_rs, h_ss, stream);
        } else {
            int skip_norm = have_fused_norm, fuse_peer = 0;
            have_fused_norm = 0;
            if (have_pending_tp2_ar) {
                q4_launch_tp2_ar_or_fuse(be, L.ahc, h_cur, inj_cur, M, &skip_norm, &fuse_peer, stream);
                have_pending_tp2_ar = 0;
                if (!skip_norm) have_pending_branch = 1;
                ep.mark(Q4_PH_TP2_AR, stream);
            }
            const bool ahc_want_q = (!L.is_full_attn ? (L.gdn.in_qkv.kind == Q4_PROJ_INT8_W32_TILED) : (L.qsa.q_proj.kind == Q4_PROJ_INT8_W32_TILED));
            ahc_flags = q4_launch_hc_step(be, L.ahc, have_pending_branch ? be->d_branch_bf16 : nullptr,
                &h_cur, &h_alt, &inj_cur, &inj_alt, M, skip_norm, fuse_peer, stream, nullptr, ahc_want_q ? (void *)be->d_xh : nullptr, tap_slot);
            have_pending_branch = 1;
        }
        const int ahc_preq = ahc_flags & 1;
        ep.mark(Q4_PH_HC, stream);

        if (tap_slot >= 0 && !(ahc_flags & 2)) {
            q4_capture_tap_kernel<<<M, 256, 0, stream>>>(
                be->d_mixed, be->d_slot_rings, be->d_pos, M, D, (uint32_t)tap_slot, Q4_DFLASH_TAPS, Q4_TAP_RING_ROWS);
        }

        /* 2b. Attention (GDN or QSA) */
        if (!L.is_full_attn) {
            const Q4DevProj *gdn_ps[2] = { &L.gdn.in_qkv, &L.gdn.in_z };
            void *gdn_os[2] = { be->d_qkv, be->d_z };
            if (!q4_w10_try_dense_exl3<0>(be->d_mixed, gdn_ps, gdn_os, 2u, M, &be->w10, stream))
                q4_project_exl3_multi<0>(be->d_mixed, gdn_ps, gdn_os, 2u, be->d_xh, M, stream, nullptr, ahc_preq);
            const bool use_wy_w10 = (!use_meta && !is_verify && be->w10.arena != nullptr);
            const bool use_fused_gdn = (use_meta && be->w10.exl3_flags != nullptr
                && (L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16)
                && L.gdn.in_b.kind == L.gdn.in_a.kind
                && (is_verify || M == num_slots || M <= 8u));
            if (use_wy_w10) {
                if (M >= 32u && (L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16)
                    && L.gdn.in_b.kind == L.gdn.in_a.kind && L.gdn.in_a.N == L.gdn.in_b.N
                    && L.gdn.in_a.N <= 32u && (D & 15u) == 0u) {
                    dim3 gp(1u, (M + 31u) / 32u);
                    if (L.gdn.in_a.kind == Q4_PROJ_F16) q4_dense_wmma_pair_kernel<1><<<gp, 256u, 0, stream>>>(be->d_mixed, (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w, be->d_a, be->d_b, M, D, L.gdn.in_a.N);
                    else q4_dense_wmma_pair_kernel<0><<<gp, 256u, 0, stream>>>(be->d_mixed, (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w, be->d_a, be->d_b, M, D, L.gdn.in_a.N);
                } else {
                    q4_project<0>(be->d_mixed, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                    q4_project<0>(be->d_mixed, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                }
            } else if (!use_fused_gdn && (L.gdn.in_a.kind == Q4_PROJ_F16 || L.gdn.in_a.kind == Q4_PROJ_BF16) && L.gdn.in_b.kind == L.gdn.in_a.kind) {
                const int is_f16 = (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0;
                const uint16_t *wa = (const uint16_t *)L.gdn.in_a.w, *wb = (const uint16_t *)L.gdn.in_b.w;
                if (M == 1u) {
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<1, 1><<<dim3(be->gdn_v_heads, 1u), 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<1, 0><<<dim3(be->gdn_v_heads, 1u), 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else if (M <= 8u) {
                    dim3 gab(be->gdn_v_heads, (M + 3u) / 4u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<4, 1><<<gab, 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<4, 0><<<gab, 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                } else {
                    dim3 gab(be->gdn_v_heads, (M + 7u) / 8u);
                    if (is_f16) q4_gdn_ab_gate_beta_kernel<8, 1><<<gab, 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                    else q4_gdn_ab_gate_beta_kernel<8, 0><<<gab, 256, 0, stream>>>(be->d_mixed, wa, wb, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, D, be->gdn_v_heads);
                }
            } else if (!use_fused_gdn) {
                q4_project<0>(be->d_mixed, L.gdn.in_a, be->d_a, be->d_xh, M, stream);
                q4_project<0>(be->d_mixed, L.gdn.in_b, be->d_b, be->d_xh, M, stream);
                q4_gdn_gate_beta_kernel<<<(M * be->gdn_v_heads + 255u) / 256u, 256, 0, stream>>>(
                    be->d_a, be->d_b, L.gdn.a_log, L.gdn.dt_bias, be->d_gate_f32, be->d_beta_f32, M, be->gdn_v_heads);
            }
            ep.mark(Q4_PH_GDN_PROJ, stream);
            const size_t ssm_l = (size_t)L.type_index * be->gdn_v_heads * 128u * 128u;
            const size_t conv_l = (size_t)L.type_index * 3u * be->gdn_conv_ch;
            const size_t qkv_rep_step = (size_t)(be->gdn_kw + be->gdn_vw + 2u * be->gdn_v_heads);
            int gdn_preq = 0;
            if (use_wy_w10) {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    q4_w10_gdn_wy_prefill(
                        be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l,
                        be->d_a + (size_t)ro * be->gdn_v_heads, be->d_b + (size_t)ro * be->gdn_v_heads,
                        L.gdn.a_log, L.gdn.dt_bias, sl->gdn_ssm + ssm_l, L.gdn.norm_w,
                        be->d_z + (size_t)ro * be->gdn_vw, be->d_attn_out + (size_t)ro * be->gdn_vw,
                        rc, be->gdn_k_heads, be->gdn_v_heads, be->cfg.gdn_gate_silu ? 0 : 1,
                        be->cfg.rms_norm_eps, &be->w10, stream);
                    ro += rc;
                }
            } else if (use_fused_gdn) {
                q4_launch_gdn_fused_meta(be->d_qkv, L.gdn.conv_w, be->d_mixed,
                    (const uint16_t *)L.gdn.in_a.w, (const uint16_t *)L.gdn.in_b.w, (L.gdn.in_a.kind == Q4_PROJ_F16) ? 1 : 0,
                    L.gdn.a_log, L.gdn.dt_bias, be->d_slot_meta, conv_l, ssm_l, (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step,
                    Q4_MAX_VERIFY_ROWS, be->d_gdn_y, be->w10.exl3_flags, num_slots, D, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps,
                    L.gdn.norm_w, be->d_z, be->d_attn_out, be->d_k_f32, be->cfg.gdn_gate_silu, is_verify, stream);
            } else if (use_meta) {
                dim3 cg(2u * be->gdn_k_heads + be->gdn_v_heads, num_slots);
                if (is_verify) q4_gdn_conv_qknorm_meta_kernel<1><<<cg, 128, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                else q4_gdn_conv_qknorm_meta_kernel<0><<<cg, 128, 0, stream>>>(be->d_qkv, L.gdn.conv_w, be->d_slot_meta, conv_l, Q4_MAX_VERIFY_ROWS, be->d_q_f32, be->d_k_f32, be->d_v_f32, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                dim3 rg(16u, be->gdn_v_heads, num_slots);
                if (is_verify) q4_gdn_recur_meta_verify_kernel<<<rg, 128, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, be->d_slot_meta, ssm_l, (size_t)L.type_index * Q4_MAX_VERIFY_ROWS * qkv_rep_step, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
                else q4_gdn_recur_meta_decode_kernel<<<rg, 128, 0, stream>>>(be->d_q_f32, be->d_k_f32, be->d_v_f32, be->d_gate_f32, be->d_beta_f32, be->d_slot_meta, ssm_l, be->d_gdn_y, be->gdn_k_heads, be->gdn_v_heads);
            } else {
                uint32_t ro = 0u;
                for (uint32_t b = 0u; b < num_slots; ++b) {
                    Q4HipSlot *sl = &be->slots[slot_ids[b]];
                    uint32_t rc = row_counts[b];
                    const uint32_t n_ch_blk = 2u * be->gdn_k_heads + be->gdn_v_heads;
                    q4_gdn_conv_qknorm_kernel<<<n_ch_blk, 128, 0, stream>>>(
                        be->d_qkv + (size_t)ro * be->gdn_conv_ch, L.gdn.conv_w, sl->gdn_conv + conv_l, nullptr,
                        be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw,
                        be->d_v_f32 + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads, be->cfg.rms_norm_eps);
                    q4_gdn_recur_kernel<<<dim3(32u, be->gdn_v_heads), 128, 0, stream>>>(
                        be->d_q_f32 + (size_t)ro * be->gdn_kw, be->d_k_f32 + (size_t)ro * be->gdn_kw,
                        be->d_v_f32 + (size_t)ro * be->gdn_vw, be->d_gate_f32 + (size_t)ro * be->gdn_v_heads,
                        be->d_beta_f32 + (size_t)ro * be->gdn_v_heads, sl->gdn_ssm + ssm_l, nullptr,
                        be->d_gdn_y + (size_t)ro * be->gdn_vw, rc, be->gdn_k_heads, be->gdn_v_heads);
                    ro += rc;
                }
            }
            if (!use_wy_w10 && !use_fused_gdn) {
                const uint32_t th = M * be->gdn_v_heads;
                if (M > 16u && M <= 64u && L.gdn.out_proj.kind == Q4_PROJ_INT8_W32_TILED) {
                    int8_t *oq = (int8_t *)be->d_xh;
                    float *osc = (float *)(oq + (((size_t)M * be->gdn_vw + 255u) & ~size_t(255u)));
                    q4_gdn_gnorm_out_kernel<1><<<th, 32, 0, stream>>>(be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out, oq, osc, th, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps);
                    gdn_preq = 1;
                } else {
                    q4_gdn_gnorm_out_kernel<8><<<(th + 7u) / 8u, 256, 0, stream>>>(be->d_gdn_y, L.gdn.norm_w, be->d_z, be->d_attn_out, nullptr, nullptr, th, be->cfg.gdn_gate_silu, be->cfg.rms_norm_eps);
                }
            }
            ep.mark(Q4_PH_GDN_RECUR, stream);
            q4_launch_attn_out(be, &L.gdn.out_proj, h_cur, inj_cur, M, use_planar, h_rs, h_ss, tp2_f32, stream, gdn_preq);
            ep.mark(Q4_PH_GDN_PROJ, stream);
        } else {
            /* QSA Full / Indexed Sparse Attention (keep V in upper d_z so multi-slot prefill attn_out never clobbers V!) */
            const size_t qsa_k_elems = ((size_t)M * be->qsa_kv_heads * 256u + 127u) & ~size_t(127u);
            uint16_t *const qsa_v_buf = be->d_z + qsa_k_elems;
            if (L.qsa.q_proj.kind == L.qsa.k_proj.kind && L.qsa.q_proj.kind == L.qsa.v_proj.kind
                && L.qsa.q_proj.kind == L.qsa.idx_qkv.kind && L.qsa.q_proj.k_bits == L.qsa.k_proj.k_bits
                && L.qsa.q_proj.k_bits == L.qsa.v_proj.k_bits && L.qsa.q_proj.k_bits == L.qsa.idx_qkv.k_bits) {
                const Q4DevProj *qps[4] = { &L.qsa.q_proj, &L.qsa.k_proj, &L.qsa.v_proj, &L.qsa.idx_qkv };
                void *qos[4] = { be->d_qkv, be->d_z, qsa_v_buf, be->d_idx_qkv };
                if (!q4_w10_try_dense_exl3<0>(be->d_mixed, qps, qos, 4u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(be->d_mixed, qps, qos, 4u, be->d_xh, M, stream, nullptr, ahc_preq);
            } else {
                const Q4DevProj *qp1[2] = { &L.qsa.q_proj, &L.qsa.idx_qkv };
                void *qo1[2] = { be->d_qkv, be->d_idx_qkv };
                const Q4DevProj *qp2[2] = { &L.qsa.k_proj, &L.qsa.v_proj };
                void *qo2[2] = { be->d_z, qsa_v_buf };
                if (!q4_w10_try_dense_exl3<0>(be->d_mixed, qp1, qo1, 2u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(be->d_mixed, qp1, qo1, 2u, be->d_xh, M, stream, nullptr, ahc_preq);
                if (!q4_w10_try_dense_exl3<0>(be->d_mixed, qp2, qo2, 2u, M, &be->w10, stream))
                    q4_project_exl3_multi<0>(be->d_mixed, qp2, qo2, 2u, be->d_xh, M, stream);
            }
            ep.mark(Q4_PH_QSA_PROJ, stream);

            const size_t kv_l = (size_t)L.type_index * be->qsa_kv_heads * be->max_seq_len * 256u;
            const size_t idx_rl = (size_t)L.type_index * Q4_IDX_RAW_RING * 128u;
            const size_t idx_pl = (size_t)L.type_index * ((be->max_seq_len + 3u) / 4u) * 128u;
            const float attn_scale = 0.0625f;
            int qsa_preq = 0;
            if (use_meta) {
                dim3 pg(be->qsa_q_heads + 2u * be->qsa_kv_heads + 1u, M);
                const int prep_inline = (!is_tp2 && be->w10.arena != nullptr) ? 1 : 0;
                q4_qsa_prep_meta_kernel<1><<<pg, 256, 0, stream>>>(
                    be->d_qkv, be->d_z, qsa_v_buf, be->d_idx_qkv,
                    L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos, be->d_q_f32,
                    be->d_slot_meta, kv_l, idx_rl, idx_pl, be->qsa_q_heads, be->qsa_kv_heads,
                    be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, be->cfg.rope_theta, be->cfg.rms_norm_eps,
                    prep_inline ? (int *)be->w10.arena : nullptr, is_sparse);
                if (is_sparse) {
                    q4_qsa_idx_q_kernel<<<M * be->cfg.indexer_n_heads, 128, 0, stream>>>(
                        be->d_idx_qkv, L.qsa.iq_norm, be->d_pos, be->d_idx_q_f32, M,
                        be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
                }
                if (!is_tp2) {
                    q4_w10_qsa_decode_meta_v2(be->d_q_f32, be->d_qkv, is_sparse ? be->d_idx_q_f32 : nullptr, be->d_slot_meta,
                        kv_l, idx_pl, be->d_pos, be->d_attn_out, M, be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len, is_sparse,
                        attn_scale, &be->w10, stream, prep_inline);
                } else {
                    q4_w10_qsa_decode_meta(be->d_q_f32, be->d_qkv, is_sparse ? be->d_idx_q_f32 : nullptr, be->d_slot_meta,
                        kv_l, idx_pl, be->d_pos, be->d_attn_out, M, be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len, is_sparse, attn_scale, &be->w10, stream);
                }
            } else {
                q4_launch_qsa_prefill_slots(be, L, qsa_v_buf, slot_ids, pos_offsets, row_counts, num_slots,
                                            kv_l, idx_rl, idx_pl, is_sparse, attn_scale, stream);
            }
            ep.mark(Q4_PH_QSA_ATTN, stream);
            q4_launch_attn_out(be, &L.qsa.o_proj, h_cur, inj_cur, M, use_planar, h_rs, h_ss, tp2_f32, stream, qsa_preq);
            ep.mark(Q4_PH_QSA_PROJ, stream);
        }

        /* 2c. MoE Hyper-Connection + MoE */
        if (use_planar) {
            q4_launch_hc_planar(be, L.mhc, h_cur, inj_cur, M, h_rs, h_ss, stream);
            ep.mark(Q4_PH_HC, stream);
            q4_launch_moe_layer(L.moe, be->moe_pb, &be->w10, be->d_mixed, be->d_router_logits, be->d_top_ids, be->d_top_w,
                be->d_moe_mid_xh, be->d_xh, be->d_sh_g, be->d_sh_u, be->d_sh_gate, be->d_sh_out, be->d_moe_down_tmp, nullptr,
                M, D, be->sh_inter_local, be->cfg.num_experts, 0, stream, h_cur, inj_cur, be->d_part_sq, h_rs, h_ss);
            ep.mark(Q4_PH_MOE_EXP, stream);
        } else {
            int mhc_skip = 0, mhc_peer = 0;
            if (is_tp2) {
                q4_launch_tp2_ar_or_fuse(be, L.mhc, h_cur, inj_cur, M, &mhc_skip, &mhc_peer, stream);
                ep.mark(Q4_PH_TP2_AR, stream);
            }
            q4_launch_hc_step(be, L.mhc, be->d_branch_bf16, &h_cur, &h_alt, &inj_cur, &inj_alt,
                              M, mhc_skip, mhc_peer, stream);
            ep.mark(Q4_PH_HC, stream);
            const Q4DevHc *next_hc = (li + 1u < be->layer_end) ? &be->layers[li + 1u].ahc : &be->final_hc;
            const bool can_fuse_tp1_hc = (!is_tp2 && !L.moe.w10.ready && M <= 64u && be->cfg.hc_count == 4u
                && (li + 1u < be->layer_end || be->has_lm_head)
                && !(be->ple.enabled && (li + 1u) == be->ple.layer_id)
                && next_hc->down.kind == Q4_PROJ_INT8_W32_TILED && next_hc->up.kind == Q4_PROJ_INT8_W32_TILED
                && next_hc->up.K == 256u
                && (!next_hc->has_inject || next_hc->inject.kind == Q4_PROJ_F16 || next_hc->inject.kind == Q4_PROJ_BF16));
            q4_launch_moe_layer(L.moe, be->moe_pb, &be->w10, be->d_mixed, be->d_router_logits, be->d_top_ids, be->d_top_w,
                be->d_moe_mid_xh, be->d_xh, be->d_sh_g, be->d_sh_u, be->d_sh_gate, be->d_sh_out, be->d_moe_down_tmp,
                can_fuse_tp1_hc ? nullptr : (tp2_f32 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16),
                M, D, be->sh_inter_local, be->cfg.num_experts, tp2_f32, stream);
            if (can_fuse_tp1_hc) {
                q4_moe_reduce_hc_norm_inject_kernel<<<dim3(4u, M), 256, 0, stream>>>(
                    be->d_moe_down_tmp, be->d_top_ids, be->d_sh_out, be->d_sh_gate,
                    h_cur, inj_cur, be->d_x_norm, next_hc->hc_norm, D, L.moe.expert_start, L.moe.expert_count, be->cfg.rms_norm_eps);
                have_fused_norm = 1; have_pending_branch = 0;
            }
            ep.mark(Q4_PH_MOE_EXP, stream);
            if (is_tp2) {
                if (be->ple.enabled && (li + 1u) == be->ple.layer_id) {
                    (void)tp2_f32;
                    q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32, be->d_branch_bf16, M, D, stream);
                    have_pending_branch = 1; have_pending_tp2_ar = 0;
                    ep.mark(Q4_PH_TP2_AR, stream);
                } else { have_pending_tp2_ar = 1; have_pending_branch = 0; }
            }
        }
    }

    /* 2d. PP=2 Stage 0 -> Stage 1 P2P Activation Handoff */
    if (be->pp2.enabled && !be->has_lm_head) {
        if (use_planar) q4_pp2_send_planar(&be->pp2, h_cur, be->d_part_sq, M, D, h_rs, h_ss, stream);
        else q4_pp2_send_decode(&be->pp2, h_cur, be->d_branch_bf16, inj_cur, M, D, stream);
    }

    /* 3. Final HC Mixer (skipped on NO_LOGITS; 1-row fast path on single-slot prefill!) + lm_head */
    if (!want_logits || !be->has_lm_head) { ep.finish(ph_ns); return; }
    const bool planar_last_only = (use_planar && !is_verify && !all_row_logits && num_slots == 1u);
    const bool last_row_only = (!use_planar && !is_verify && !all_row_logits && num_slots == 1u && M > 1u && !have_fused_norm);
    if (use_planar) {
        q4_launch_hc_planar(be, be->final_hc, h_cur, nullptr, planar_last_only ? 1u : M, h_rs, h_ss, stream, planar_last_only ? (M - 1u) : 0u);
    } else if (last_row_only) {
        const size_t lr = (size_t)(M - 1u);
        uint16_t *hl = h_cur + lr * 4u * D, *hal = h_alt;
        uint16_t *il = inj_cur + lr * 4u, *ial = inj_alt;
        uint16_t *bl = be->d_branch_bf16 + lr * D;
        if (have_pending_tp2_ar) {
            q4_tp2_allreduce_f32_to_bf16(&be->comm, be->d_branch_f32 + lr * D, bl, 1u, D, stream);
            ep.mark(Q4_PH_TP2_AR, stream);
        }
        q4_launch_hc_step(be, be->final_hc, bl, &hl, &hal, &il, &ial, 1u, 0, 0, stream);
    } else {
        int fhc_skip = have_fused_norm, fhc_peer = 0;
        if (have_pending_tp2_ar) {
            q4_launch_tp2_ar_or_fuse(be, be->final_hc, h_cur, inj_cur, M, &fhc_skip, &fhc_peer, stream);
            ep.mark(Q4_PH_TP2_AR, stream);
        }
        q4_launch_hc_step(be, be->final_hc, be->d_branch_bf16, &h_cur, &h_alt, &inj_cur, &inj_alt, M, fhc_skip, fhc_peer, stream);
    }
    ep.mark(Q4_PH_HC, stream);

    uint32_t logit_rows = 0u;
    const uint16_t *lm_in = be->d_mixed;
    if (is_verify || all_row_logits) {
        logit_rows = M;
    } else {
        logit_rows = num_slots;
        if (planar_last_only) {
            lm_in = be->d_mixed + (size_t)(M - 1u) * D;
        } else if (M == num_slots || last_row_only) {
            lm_in = be->d_mixed;
        } else if (use_meta) {
            q4_logit_gather_last_meta_kernel<<<num_slots, 256, 0, stream>>>(be->d_mixed, be->d_logit_in, be->d_slot_meta, D);
            lm_in = be->d_logit_in;
        } else {
            uint32_t ro = 0u;
            for (uint32_t b = 0u; b < num_slots; ++b) {
                uint32_t last_r = ro + row_counts[b] - 1u;
                (void)hipMemcpyAsync(be->d_logit_in + (size_t)b * D, be->d_mixed + (size_t)last_r * D,
                                     (size_t)D * 2u, hipMemcpyDeviceToDevice, stream);
                ro += row_counts[b];
            }
            lm_in = be->d_logit_in;
        }
    }
    if (!all_row_logits && be->head_screen.ready
        && ((top_k == 0u && logit_rows <= 4u) || (top_k > 0u && top_k <= 32u && logit_rows == 1u))) {
        const Q4W10HeadTp2Peer *tp2_hp = nullptr;
#ifdef Q4_ENABLE_TP2
        Q4W10HeadTp2Peer tp2_h{};
        if (is_tp2) {
            tp2_h = { (float *)be->comm.peer_recv, (const float *)be->comm.local_recv,
                      be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.slot_bytes / sizeof(float) };
            tp2_hp = &tp2_h;
        }
#endif
        (void)q4_w10_head_screen_step(
            &be->head_screen, lm_in, be->d_logits, be->d_out_tokens, be->d_out_max,
            (top_k > 0u) ? be->d_out_lse : nullptr, (top_k > 0u) ? be->d_out_top_ids : nullptr,
            (top_k > 0u) ? be->d_out_top_vals : nullptr, logit_rows, top_k, be->vocab_start, tp2_hp, stream);
    } else {
        float *pr_bmax = nullptr;
        uint32_t *pr_bidx = nullptr;
        double *pr_bsum = nullptr;
        if (be->lm_head.kind == Q4_PROJ_EXL3 && logit_rows <= 64u && top_k <= 64u
            && q4_w10_mm_pr_logits(
                lm_in, be->lm_head.w, be->lm_head.suh, be->lm_head.svh,
                be->d_logits, &pr_bmax, &pr_bidx, &pr_bsum, (top_k > 0u) ? 1 : 0, (top_k == 0u) ? 1 : 0,
                be->lm_head.k_bits * 2u, logit_rows, D, be->vocab_local, &be->w10, stream)) {
            q4_logits_pruned_reduce_kernel<<<logit_rows, 256, 0, stream>>>(
                (top_k > 0u) ? be->d_logits : nullptr, pr_bmax, pr_bidx, pr_bsum,
                be->d_out_tokens, be->d_out_max, (top_k > 0u) ? be->d_out_lse : nullptr,
                (top_k > 0u) ? be->d_out_top_ids : nullptr, (top_k > 0u) ? be->d_out_top_vals : nullptr,
                be->vocab_local, be->vocab_local >> 7u, be->vocab_start, top_k);
        } else {
            const bool i4_screen = (top_k == 0u && logit_rows <= 16u && be->lm_head_i4_ref != nullptr
                && be->lm_head_i4_ref->kind == Q4_PROJ_INT4_W32_TILED && be->lm_head.kind == Q4_PROJ_INT8_W32_TILED);
            const Q4DevProj *lmp = i4_screen ? be->lm_head_i4_ref : &be->lm_head;
            const uint32_t scr_k = i4_screen ? 32u : top_k;
            void *lmo = be->d_logits;
            if (!q4_w10_try_dense_exl3<1>(lm_in, &lmp, &lmo, 1u, logit_rows, &be->w10, stream))
                q4_project_exl3_multi<1>(lm_in, &lmp, &lmo, 1u, be->d_xh, logit_rows, stream);
            q4_logits_stage1_kernel<<<dim3(Q4_LOGIT_SPLITS, logit_rows), 256, 0, stream>>>(
                be->d_logits, be->d_part_max, be->d_part_idx, (top_k > 0u) ? be->d_part_sum : nullptr,
                (scr_k > 0u) ? be->d_part_top_ids : nullptr, (scr_k > 0u) ? be->d_part_top_vals : nullptr,
                be->vocab_local, be->vocab_start, scr_k);
            q4_logits_stage2_kernel<<<logit_rows, 256, 0, stream>>>(
                be->d_part_max, be->d_part_idx, (top_k > 0u) ? be->d_part_sum : nullptr,
                (scr_k > 0u) ? be->d_part_top_ids : nullptr, (scr_k > 0u) ? be->d_part_top_vals : nullptr,
                be->d_out_tokens, be->d_out_max, (top_k > 0u) ? be->d_out_lse : nullptr,
                (scr_k > 0u) ? be->d_out_top_ids : nullptr, (scr_k > 0u) ? be->d_out_top_vals : nullptr, scr_k);
            if (i4_screen) q4_lm_head_rescore_i8_kernel<<<logit_rows, 256, 0, stream>>>(
                lm_in, (const uint64_t *)be->lm_head.w, (const uint16_t *)be->lm_head.suh,
                be->d_out_top_ids, be->d_out_tokens, be->d_out_max, D, be->vocab_start, scr_k);
        }
    }
    if (is_tp2) q4_tp2_merge_logits(&be->comm, be->d_out_tokens, be->d_out_max, (top_k > 0u) ? be->d_out_lse : nullptr,
        (top_k > 0u) ? be->d_out_top_ids : nullptr, (top_k > 0u) ? be->d_out_top_vals : nullptr, logit_rows, top_k, stream);
    ep.mark(Q4_PH_LM_HEAD, stream);
    ep.finish(ph_ns);
}

#endif /* Q4_HIP_FORWARD_HPP */
