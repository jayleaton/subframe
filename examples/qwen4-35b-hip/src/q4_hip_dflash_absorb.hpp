/*
 * q4_hip_dflash_absorb.hpp — Slot lifecycle and batched/graphed tap-absorption for DFlash2.
 */
#ifndef Q4_HIP_DFLASH_ABSORB_HPP
#define Q4_HIP_DFLASH_ABSORB_HPP

#include "q4_hip_loader.hpp"

static SfStatus q4_df_ensure_slot(Q4DrafterBe *dr, uint32_t sid, char *err, size_t err_cap) {
    Q4DfSlotState *st = &dr->slots[sid];
    if (st->k_cache != nullptr) return SF_OK;
    size_t kv_bytes = (size_t)dr->cfg.num_layers * 2u * dr->cfg.sliding_window * 128u * 2u;
    Q4_HIP_CK(hipMalloc((void **)&st->k_cache, kv_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&st->v_cache, kv_bytes), err, err_cap);
    st->kv_len = 0u;
    st->sl_out_bits = 0u;
    st->sl_total = 0u;
    st->sl_widened = 0u;
    return SF_OK;
}

extern "C" void q4_backend_draft_destroy(Q4Backend *be, Q4DrafterBe *dr) {
    if (dr == nullptr) return;
    if (be != nullptr && be->lm_head_i4_ref == &dr->lm_head_i4) be->lm_head_i4_ref = nullptr;
    q4_df_clear_graphs(dr);
    q4_free_proj(&dr->lm_head_i4);
    q4_free_proj(&dr->fc);
    q4_free_proj(&dr->sel_proj);
    if (dr->hidden_norm) (void)hipFree(dr->hidden_norm);
    if (dr->final_norm) (void)hipFree(dr->final_norm);
    uint32_t nl = (dr->cfg.num_layers < Q4_DFLASH_MAX_LAYERS) ? dr->cfg.num_layers : Q4_DFLASH_MAX_LAYERS;
    for (uint32_t i = 0u; i < nl; ++i) {
        Q4DfDevLayer *L = &dr->layers[i];
        if (L->in_norm) (void)hipFree(L->in_norm);
        if (L->post_norm) (void)hipFree(L->post_norm);
        if (L->q_norm) (void)hipFree(L->q_norm);
        if (L->k_norm) (void)hipFree(L->k_norm);
        if (L->attn_base_k) (void)hipFree(L->attn_base_k);
        if (L->mlp_base_k) (void)hipFree(L->mlp_base_k);
        q4_free_proj(&L->attn_kp); q4_free_proj(&L->mlp_kp);
        q4_free_proj(&L->q_proj); q4_free_proj(&L->k_proj);
        q4_free_proj(&L->v_proj); q4_free_proj(&L->o_proj);
        q4_free_proj(&L->gate_proj); q4_free_proj(&L->up_proj); q4_free_proj(&L->down_proj);
    }
    for (uint32_t s = 0u; s < Q4_MAX_SLOTS; ++s) {
        if (dr->slots[s].k_cache) (void)hipFree(dr->slots[s].k_cache);
        if (dr->slots[s].v_cache) (void)hipFree(dr->slots[s].v_cache);
    }
    auto df = [](void *p) { if (p) (void)hipFree(p); };
    auto hf = [](void *p) { if (p) (void)hipHostFree(p); };
    df(dr->d_pred_cb); df(dr->d_succ_cb);
    df(dr->d_scratch_slab); hf(dr->h_scratch_slab);
    free(dr);
}

extern "C" SfStatus q4_backend_draft_reset_slot(Q4Backend *be, Q4DrafterBe *dr, uint32_t slot_id) {
    if (slot_id >= be->max_slots) return SF_ERR_INVALID_SLOT;
    dr->slots[slot_id].kv_len = 0u;
    dr->slots[slot_id].sl_out_bits = 0u;
    dr->slots[slot_id].sl_total = 0u;
    dr->slots[slot_id].sl_widened = 0u;
    return SF_OK;
}

extern "C" SfStatus q4_backend_draft_clone_slot(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t src_slot, uint32_t dst_slot, uint32_t prefix_tokens
) {
    if (src_slot >= be->max_slots || dst_slot >= be->max_slots) return SF_ERR_INVALID_SLOT;
    if (!dr->active || dr->slots[src_slot].k_cache == nullptr) return SF_OK;
    char err[64];
    SfStatus s = q4_df_ensure_slot(dr, dst_slot, err, sizeof(err));
    if (s != SF_OK) return s;
    size_t kv_bytes = (size_t)dr->cfg.num_layers * 2u * dr->cfg.sliding_window * 128u * 2u;
    (void)hipMemcpyAsync(dr->slots[dst_slot].k_cache, dr->slots[src_slot].k_cache, kv_bytes, hipMemcpyDeviceToDevice, be->stream);
    (void)hipMemcpyAsync(dr->slots[dst_slot].v_cache, dr->slots[src_slot].v_cache, kv_bytes, hipMemcpyDeviceToDevice, be->stream);
    dr->slots[dst_slot].kv_len = (prefix_tokens < dr->slots[src_slot].kv_len) ? prefix_tokens : dr->slots[src_slot].kv_len;
    dr->slots[dst_slot].sl_out_bits = dr->slots[src_slot].sl_out_bits;
    dr->slots[dst_slot].sl_total = dr->slots[src_slot].sl_total;
    dr->slots[dst_slot].sl_widened = dr->slots[src_slot].sl_widened;
    return SF_OK;
}

__global__ void __launch_bounds__(256) q4_df_gather_taps_val_kernel(
    const uint16_t *__restrict__ tap_ring,
    uint16_t       *__restrict__ ctx_out,
    uint32_t       *__restrict__ pos_out,
    uint32_t        kv_start,
    uint32_t        want,
    uint32_t        ring_rows,
    uint32_t        row_u16
) {
    const uint32_t r = blockIdx.y;
    if (r >= want) return;
    const uint32_t gp = kv_start + r;
    const uint32_t rp = gp % ring_rows;
    if (blockIdx.x == 0u && threadIdx.x == 0u) pos_out[r] = gp;
    const uint32_t row_u4 = row_u16 >> 3u;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < row_u4) {
        reinterpret_cast<uint4 *>(ctx_out + (size_t)r * row_u16)[idx] =
            reinterpret_cast<const uint4 *>(tap_ring + (size_t)rp * row_u16)[idx];
    }
}

static void q4_df_launch_absorb_body(
    Q4DrafterBe *dr, Q4HipSlot *ts, Q4DfSlotState *ds, uint32_t kv_start, uint32_t want, hipStream_t stream
) {
    const uint32_t D = dr->cfg.hidden_size;
    const uint32_t win = dr->cfg.sliding_window;
    const uint32_t row_u16 = Q4_DFLASH_TAPS * D;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    dim3 g_taps(((row_u16 >> 3u) + 255u) / 256u, want);
    q4_df_gather_taps_val_kernel<<<g_taps, 256, 0, stream>>>(
        ts->tap_ring, dr->d_ctx_in, dr->d_pos, kv_start, want, Q4_TAP_RING_ROWS, row_u16
    );
    q4_project<0>(dr->d_ctx_in, dr->fc, dr->d_ctx_h, nullptr, want, stream);
    q4_df_rmsnorm_kernel<<<want, 256, 0, stream>>>(dr->d_ctx_h, dr->hidden_norm, dr->d_ctx_h, want, D, dr->cfg.rms_norm_eps);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ) {
        const uint32_t n_pair = (l + 1u < dr->cfg.num_layers) ? 2u : 1u;
        const size_t kv_stride = (size_t)want * 256u;
        if (n_pair == 2u) {
            const Q4DevProj *kvp[4] = {
                &dr->layers[l].k_proj, &dr->layers[l].v_proj,
                &dr->layers[l + 1u].k_proj, &dr->layers[l + 1u].v_proj
            };
            void *kvo[4] = { dr->d_k, dr->d_v, dr->d_k + kv_stride, dr->d_v + kv_stride };
            q4_project_exl3_multi<0>(dr->d_ctx_h, kvp, kvo, 4u, nullptr, want, stream);
        } else {
            const Q4DevProj *kvp[2] = { &dr->layers[l].k_proj, &dr->layers[l].v_proj };
            void *kvo[2] = { dr->d_k, dr->d_v };
            q4_project_exl3_multi<0>(dr->d_ctx_h, kvp, kvo, 2u, nullptr, want, stream);
        }
        const uint32_t kb = (want * 2u + 7u) / 8u;
        const uint32_t vb = (want * 256u + 255u) / 256u;
        for (uint32_t j = 0u; j < n_pair; ++j) {
            const uint32_t lj = l + j;
            q4_df_qk_rope_kernel<<<kb, 256, 0, stream>>>(
                dr->d_k + j * kv_stride, dr->layers[lj].k_norm, dr->d_pos, nullptr,
                ds->k_cache + (size_t)lj * layer_kv_elems, want, 2u, win, dr->cfg.rope_theta, dr->cfg.rms_norm_eps
            );
            q4_df_kv_write_v_kernel<<<vb, 256, 0, stream>>>(
                dr->d_v + j * kv_stride, dr->d_pos, ds->v_cache + (size_t)lj * layer_kv_elems, want, 2u, win
            );
        }
        l += n_pair;
    }
}

static void q4_df_launch_absorb_batch_body(
    Q4DrafterBe *dr, uint32_t total_want, hipStream_t stream
) {
    const uint32_t D = dr->cfg.hidden_size;
    const uint32_t win = dr->cfg.sliding_window;
    const uint32_t row_u16 = Q4_DFLASH_TAPS * D;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    dim3 g_taps(((row_u16 >> 3u) + 255u) / 256u, total_want);
    q4_df_gather_taps_batch_kernel<<<g_taps, 256, 0, stream>>>(
        dr->d_abs_args, dr->d_ctx_in, dr->d_pos, Q4_TAP_RING_ROWS, row_u16
    );
    q4_project<0>(dr->d_ctx_in, dr->fc, dr->d_ctx_h, nullptr, total_want, stream);
    q4_df_rmsnorm_kernel<<<total_want, 256, 0, stream>>>(dr->d_ctx_h, dr->hidden_norm, dr->d_ctx_h, total_want, D, dr->cfg.rms_norm_eps);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ) {
        const uint32_t n_pair = (l + 1u < dr->cfg.num_layers) ? 2u : 1u;
        const size_t kv_stride = (size_t)total_want * 256u;
        if (n_pair == 2u) {
            const Q4DevProj *kvp[4] = {
                &dr->layers[l].k_proj, &dr->layers[l].v_proj,
                &dr->layers[l + 1u].k_proj, &dr->layers[l + 1u].v_proj
            };
            void *kvo[4] = { dr->d_k, dr->d_v, dr->d_k + kv_stride, dr->d_v + kv_stride };
            q4_project_exl3_multi<0>(dr->d_ctx_h, kvp, kvo, 4u, nullptr, total_want, stream);
        } else {
            const Q4DevProj *kvp[2] = { &dr->layers[l].k_proj, &dr->layers[l].v_proj };
            void *kvo[2] = { dr->d_k, dr->d_v };
            q4_project_exl3_multi<0>(dr->d_ctx_h, kvp, kvo, 2u, nullptr, total_want, stream);
        }
        const uint32_t kb = (total_want * 2u + 7u) / 8u;
        const uint32_t vb = (total_want * 256u + 255u) / 256u;
        for (uint32_t j = 0u; j < n_pair; ++j) {
            const uint32_t lj = l + j;
            q4_df_qk_rope_batch_kernel<<<kb, 256, 0, stream>>>(
                dr->d_k + j * kv_stride, dr->layers[lj].k_norm, dr->d_pos, dr->d_abs_args,
                (size_t)lj * layer_kv_elems, total_want, 2u, win, dr->cfg.rope_theta, dr->cfg.rms_norm_eps
            );
            q4_df_kv_write_v_batch_kernel<<<vb, 256, 0, stream>>>(
                dr->d_v + j * kv_stride, dr->d_pos, dr->d_abs_args, (size_t)lj * layer_kv_elems, total_want, 2u, win
            );
        }
        l += n_pair;
    }
}

extern "C" SfStatus q4_backend_draft_absorb(
    Q4Backend *be, Q4DrafterBe *dr, const uint32_t *slot_ids,
    const uint32_t *accepted_counts, uint32_t num_slots, char *err, size_t err_cap
) {
    if (!dr->active || num_slots == 0u) return SF_OK;
    (void)accepted_counts;

    const bool defer_nonfinal = (dr->cfg.sliding_window <= Q4_TAP_RING_ROWS);
    uint32_t total_want = 0u, n_active = 0u;
    int can_batch = (num_slots <= 8u);
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (defer_nonfinal && be->slots[sid].prefill_no_logits != 0u) continue;
        SfStatus s = q4_df_ensure_slot(dr, sid, err, err_cap);
        if (s != SF_OK) return s;
        uint32_t tlen = be->slots[sid].seq_len;
        if (tlen > dr->slots[sid].kv_len) {
            uint32_t w = tlen - dr->slots[sid].kv_len;
            if (w > Q4_TAP_RING_ROWS) w = Q4_TAP_RING_ROWS;
            total_want += w;
            ++n_active;
        }
    }
    if (total_want == 0u) return SF_OK;

    if (can_batch && total_want <= 64u) {
        Q4DfAbsorbArgs *aa = dr->h_abs_args;
        aa->num_slots = n_active;
        aa->total_want = total_want;
        uint32_t ro = 0u, bi = 0u;
        for (uint32_t i = 0u; i < num_slots; ++i) {
            uint32_t sid = slot_ids[i];
            Q4HipSlot *ts = &be->slots[sid];
            Q4DfSlotState *ds = &dr->slots[sid];
            if ((defer_nonfinal && ts->prefill_no_logits != 0u) || ts->seq_len <= ds->kv_len) continue;
            uint32_t w = ts->seq_len - ds->kv_len;
            aa->row_off[bi] = ro;
            aa->row_cnt[bi] = w;
            aa->kv_start[bi] = ds->kv_len;
            aa->tap_ring[bi] = ts->tap_ring;
            aa->k_cache[bi] = ds->k_cache;
            aa->v_cache[bi] = ds->v_cache;
            for (uint32_t r = 0u; r < w; ++r) aa->slot_of_row[ro + r] = (uint8_t)bi;
            ds->kv_len = ts->seq_len;
            ro += w;
            ++bi;
        }
        Q4_HIP_CK(hipMemcpyAsync(dr->d_abs_args, aa, sizeof(Q4DfAbsorbArgs), hipMemcpyHostToDevice, be->stream), err, err_cap);
        Q4DfAbsorbGraphEntry *ent = &dr->absorb_graphs[total_want - 1u];
        if (ent->key.valid) {
            Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
        } else {
            Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
            q4_df_launch_absorb_batch_body(dr, total_want, be->stream);
            Q4_HIP_CK(hipStreamEndCapture(be->stream, &ent->graph), err, err_cap);
            Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
            ent->key.total_want = total_want;
            ent->key.valid = 1u;
            Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
        }
        return SF_OK;
    }

    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        Q4HipSlot *ts = &be->slots[sid];
        Q4DfSlotState *ds = &dr->slots[sid];
        if (defer_nonfinal && ts->prefill_no_logits != 0u) continue;
        uint32_t target_len = ts->seq_len;
        if (target_len <= ds->kv_len) continue;
        uint32_t want = target_len - ds->kv_len;
        if (want > Q4_TAP_RING_ROWS) { ds->kv_len = target_len - Q4_TAP_RING_ROWS; want = Q4_TAP_RING_ROWS; }
        q4_df_launch_absorb_body(dr, ts, ds, ds->kv_len, want, be->stream);
        ds->kv_len = target_len;
    }
    return SF_OK;
}

#endif /* Q4_HIP_DFLASH_ABSORB_HPP */
