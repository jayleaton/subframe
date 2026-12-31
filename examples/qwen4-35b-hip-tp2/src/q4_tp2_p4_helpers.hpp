/*
 * q4_tp2_p4_helpers.hpp — Pass-4 TP=2 prefill helper declarations & early SP PLE orchestration.
 * Included by q4_tp2_forward.hpp.
 */
#ifndef Q4_TP2_P4_HELPERS_HPP
#define Q4_TP2_P4_HELPERS_HPP

#include "q4_tp2_p4_state.hpp"

#ifdef Q4_ENABLE_TP2
static inline Q4Tp2P4State *q4_tp2_get_p4(const Q4Tp2Comm *comm) {
    return (comm != nullptr) ? static_cast<Q4Tp2P4State *>(comm->p4_state) : nullptr;
}

static inline const void *const *q4_tp2_get_sh_w128(const Q4Tp2Comm *comm, uint32_t li) {
    if (comm == nullptr || comm->p4_state == nullptr || li >= 64u) return nullptr;
    const Q4Tp2P4State *st = static_cast<const Q4Tp2P4State *>(comm->p4_state);
    return (li < st->num_layers && st->sh_w128[li][0] != nullptr) ? st->sh_w128[li] : nullptr;
}

static inline SfStatus q4_tp2_clone_exl3_to_w128(
    const Q4DevProj *src, const void **out_w, const void **out_sc,
    float **d_wtmp_cache, size_t *d_wtmp_cap, size_t *total_bytes,
    hipStream_t stream, char *err, size_t err_cap
) {
    *out_w = nullptr; *out_sc = nullptr;
    if (src == nullptr || src->kind != Q4_PROJ_EXL3 || src->k_bits != 8u
        || (src->N & 127u) != 0u || (src->K & 127u) != 0u) return SF_OK;
    const uint32_t nkb = src->K >> 7u;
    const uint32_t chunk_n = (src->N < 4096u) ? src->N : 4096u;
    const size_t need = (size_t)chunk_n * src->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) {
            Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
            (void)hipFree(*d_wtmp_cache);
        }
        Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
        *d_wtmp_cap = need;
    }
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)src->N * src->K;
    const size_t s_bytes = (size_t)src->N * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    for (uint32_t n_base = 0u; n_base < src->N; n_base += chunk_n) {
        const uint32_t cur_n = ((src->N - n_base) < chunk_n) ? (src->N - n_base) : chunk_n;
        q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            (const uint32_t *)src->w, (const uint16_t *)src->suh, *d_wtmp_cache, n_base, src->N, src->K
        );
        q4_tp2_fwht_n_inplace_k<<<dim3(cur_n >> 7u, src->K >> 5u), 128, 0, stream>>>(
            *d_wtmp_cache, (const uint16_t *)src->svh, n_base, src->K
        );
        q4_tp2_row_amax_f32_to_f16_k<<<cur_n, 256, 0, stream>>>(
            *d_wtmp_cache, (uint16_t *)ns, n_base, src->K
        );
        q4_tp2_pack_f32_to_w128_k<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, src->K
        );
    }
    if (total_bytes != nullptr) *total_bytes += w_bytes + s_bytes;
    *out_w = nw; *out_sc = ns;
    return SF_OK;
}

extern void q4_tp2_w10_gdn_wy_prefill_q(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    int8_t *out_xq, float *out_xsc,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream
);

extern void q4_tp2_sp_ple_inject_gate_conv(
    const float *local_my_half, const uint16_t *local_recv_base, uint16_t *peer_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, uint32_t half_M, int do_inject,
    const uint16_t *inj_in, const uint16_t *ple_kv,
    const float *key_norm, const float *query_norm, const float *conv_norm, const float *conv_w,
    uint16_t *ple_gated, uint16_t *ple_normed, uint16_t *ple_tail,
    uint16_t *h_planar, float *rinv, float eps, hipStream_t stream
);

static inline bool q4_tp2_can_sp_early_ple(const Q4Backend *be, uint32_t num_slots, uint32_t M) {
    if (!be->comm.enabled || !be->ple.enabled || num_slots != 1u) return false;
    if (M < 256u || (M & 1u) != 0u || M > 8192u) return false;
    if (be->cfg.hidden_size != 2048u || be->cfg.hc_count != 4u) return false;
    const uint32_t half_M = M >> 1u;
    if (half_M < 128u || half_M > 4096u) return false;
    if (((size_t)half_M * 2048u * sizeof(uint16_t)) > (be->comm.slot_bytes - (1024u * 1024u))) return false;
    if (be->comm.local_mixed == nullptr || be->comm.peer_mixed == nullptr || be->comm.ag_tmp == nullptr) return false;
    if (((size_t)M * 2048u) > be->comm.mixed_slot_u16) return false;
    if (be->layers[0].ahc.w10.dn_q == nullptr || be->final_hc.w10.dn_q == nullptr) return false;
    return true;
}

static inline void q4_tp2_run_sp_ple_layer(
    Q4Backend *be, uint32_t slot_id, uint32_t half_M, uint32_t r0_sp,
    int has_pending_ar, int rs_already_pushed, const uint16_t *inj_cur, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const size_t slot_u16 = be->comm.slot_bytes / sizeof(uint16_t);
    if (has_pending_ar && !rs_already_pushed) {
        const size_t n = (size_t)half_M * D;
        uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
        if (blocks > 32u) blocks = 32u;
        q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
            be->d_branch_f32 + (size_t)(1u - be->comm.rank) * n, (uint16_t *)be->comm.peer_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
            slot_u16, n
        );
    }
    const Q4DevProj *kvp = &be->ple.kv_proj;
    void *kvo = be->d_ple_kv;
    if (!q4_tp2_try_dense_exl3<0>(be->d_ple_emb, &kvp, &kvo, 1u, half_M, &be->w10, stream))
        q4_project<0>(be->d_ple_emb, be->ple.kv_proj, be->d_ple_kv, be->d_xh, half_M, stream);
    q4_tp2_sp_ple_inject_gate_conv(
        be->d_branch_f32 + (size_t)r0_sp * D, (const uint16_t *)be->comm.local_recv,
        (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch,
        be->comm.rank, slot_u16, half_M, has_pending_ar, inj_cur, be->d_ple_kv,
        be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm, be->ple.conv_w,
        be->d_ple_gated, be->d_ple_normed, be->slots[slot_id].ple_tail,
        be->d_x_norm, be->d_hc_down, be->cfg.rms_norm_eps, stream
    );
}
#else
static inline const void *const *q4_tp2_get_sh_w128(const Q4Tp2Comm *, uint32_t) { return nullptr; }
#endif

static inline int q4_tp2_launch_attn_out(
    Q4Backend *be, const Q4DevProj *op, const Q4DevHc &next_hc, uint32_t M,
    int is_tp2, int sp_active, int sp_planar, const int8_t *pre_xq, const float *pre_xsc, hipStream_t stream
) {
    void *oo = is_tp2 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16;
    if (is_tp2) {
#ifdef Q4_ENABLE_TP2
        if (sp_active && sp_planar && M >= 256u && (M & 1u) == 0u && op->kind == Q4_TP2_PROJ_INT8_W128) {
            const Q4Tp2W128PrefillRs rs{
                (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.local_flag,
                be->comm.dev_epoch, be->comm.dev_block_done, be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t)
            };
            if (q4_tp2_w128_prefill_rs_dispatch(be->d_attn_out, pre_xq, pre_xsc, op, be->d_branch_f32, rs, M, &be->w10, stream))
                return 1;
        }
        if (M >= 2u && M <= 64u && op->kind == Q4_TP2_PROJ_INT8_W128 && be->comm.hc_x_q != nullptr
            && next_hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr
            && be->cfg.hc_count == 4u && be->cfg.hidden_size == 2048u) {
            const Q4Tp2W128P2p p2p{ (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.slot_bytes / sizeof(uint16_t) };
            if (q4_tp2_w128_dispatch<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream, &p2p)) return 1;
        }
#else
        (void)next_hc; (void)sp_active; (void)sp_planar; (void)pre_xq; (void)pre_xsc;
#endif
        if (!q4_tp2_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream))
            q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    } else if (!q4_tp2_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream)) {
        q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    }
    return 0;
}

static inline void q4_tp2_run_fallback_ple_layer(
    Q4Backend *be, const Q4DevHc &ahc, const uint32_t *slot_ids, const uint32_t *row_counts,
    uint32_t num_slots, uint32_t M, uint32_t meta_ns, int is_tp2, int use_meta, int is_verify,
    int *have_pending_branch, uint16_t *h_cur, const uint16_t *inj_cur,
    uint16_t *ple_emb_ptr, const Q4SlotExecMeta *slot_meta_ptr, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    if (*have_pending_branch) {
        q4_hc_norm_inject_kernel<0><<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
            h_cur, be->d_branch_bf16, inj_cur, be->d_x_norm,
            ahc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
        *have_pending_branch = 0;
    }
#ifdef Q4_ENABLE_TP2
    if (is_tp2 && M > 64u)
        q4_tp2_bcast_bf16_large(ple_emb_ptr, ple_emb_ptr,
            (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
            be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), (size_t)M * D, stream);
#else
    (void)is_tp2;
#endif
    const Q4DevProj *kvp = &be->ple.kv_proj; void *kvo = be->d_ple_kv;
    if (!q4_tp2_try_dense_exl3<0>(ple_emb_ptr, &kvp, &kvo, 1u, M, &be->w10, stream))
        q4_project<0>(ple_emb_ptr, be->ple.kv_proj, be->d_ple_kv, be->d_xh, M, stream);
    q4_ple_gate_kernel<<<dim3(be->cfg.hc_count, M), 256u, 0, stream>>>(
        be->d_ple_kv, h_cur, be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm,
        be->d_ple_gated, be->d_ple_normed, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
    const uint32_t wide = be->cfg.hc_count * D;
    if (use_meta) {
        dim3 pg(wide / 256u, meta_ns);
        if (is_verify) q4_ple_conv_meta_kernel<1><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur, slot_meta_ptr, wide, Q4_MAX_VERIFY_ROWS);
        else q4_ple_conv_meta_kernel<0><<<pg, 256u, 0, stream>>>(be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur, slot_meta_ptr, wide, Q4_MAX_VERIFY_ROWS);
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
}

#endif /* Q4_TP2_P4_HELPERS_HPP */
