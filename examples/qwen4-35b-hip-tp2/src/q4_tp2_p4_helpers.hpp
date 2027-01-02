/*
 * q4_tp2_p4_helpers.hpp — Pass-4 TP=2 prefill helper declarations & early SP PLE orchestration.
 * Included by q4_tp2_forward.hpp.
 */
#ifndef Q4_TP2_P4_HELPERS_HPP
#define Q4_TP2_P4_HELPERS_HPP

#include "q4_tp2_p4_state.hpp"
#include "q4_tp2_gdn_hc_api.hpp"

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
        q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>((const uint32_t *)src->w, (const uint16_t *)src->suh, *d_wtmp_cache, n_base, src->N, src->K);
        q4_tp2_fwht_n_inplace_k<<<dim3(cur_n >> 7u, src->K >> 5u), 128, 0, stream>>>(*d_wtmp_cache, (const uint16_t *)src->svh, n_base, src->K);
        q4_tp2_row_amax_f32_to_f16_k<<<cur_n, 256, 0, stream>>>(*d_wtmp_cache, (uint16_t *)ns, n_base, src->K);
        q4_tp2_pack_f32_to_w128_k<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(*d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, src->K);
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
    uint32_t rank, size_t slot_u16, uint32_t half_M, int is_odd, int do_inject,
    const uint16_t *inj_in, const uint16_t *ple_kv,
    const float *key_norm, const float *query_norm, const float *conv_norm, const float *conv_w,
    uint16_t *ple_gated, uint16_t *ple_normed, uint16_t *ple_tail,
    uint16_t *h_planar, float *rinv, float eps, hipStream_t stream
);

static inline bool q4_tp2_can_sp_early_ple(const Q4Backend *be, uint32_t num_slots, uint32_t M) {
    if (!be->comm.enabled || !be->ple.enabled || num_slots != 1u) return false;
    const uint32_t m_ev = (M + 1u) & ~1u, half_M = m_ev >> 1u;
    if (M < 256u || m_ev > 8192u || half_M < 128u || half_M > 4096u) return false;
    if (be->cfg.hidden_size != 2048u || be->cfg.hc_count != 4u) return false;
    if (((size_t)half_M * 2048u * sizeof(uint16_t)) > (be->comm.slot_bytes - (1024u * 1024u))) return false;
    if (!be->comm.local_mixed || !be->comm.peer_mixed || !be->comm.ag_tmp || ((size_t)m_ev * 2048u) > be->comm.mixed_slot_u16) return false;
    return be->layers[0].ahc.w10.dn_q != nullptr && be->final_hc.w10.dn_q != nullptr;
}

static inline void q4_tp2_run_sp_ple_layer(
    Q4Backend *be, uint32_t slot_id, uint32_t half_M, uint32_t r0_sp, int is_odd,
    int has_pending_ar, int rs_already_pushed, const uint16_t *inj_cur, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const size_t slot_u16 = be->comm.slot_bytes / sizeof(uint16_t);
    if (has_pending_ar && !rs_already_pushed) {
        const size_t n = (size_t)half_M * D;
        uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u); if (blocks > 32u) blocks = 32u;
        q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(be->d_branch_f32 + (size_t)(1u - be->comm.rank) * n, (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done, slot_u16, n);
    }
    const Q4DevProj *kvp = &be->ple.kv_proj; void *kvo = be->d_ple_kv;
    if (!q4_tp2_try_dense_exl3<0>(be->d_ple_emb, &kvp, &kvo, 1u, half_M, &be->w10, stream))
        q4_project<0>(be->d_ple_emb, be->ple.kv_proj, be->d_ple_kv, be->d_xh, half_M, stream);
    q4_tp2_sp_ple_inject_gate_conv(be->d_branch_f32 + (size_t)r0_sp * D, (const uint16_t *)be->comm.local_recv, (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.rank, slot_u16, half_M, is_odd, has_pending_ar, inj_cur, be->d_ple_kv, be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm, be->ple.conv_w, be->d_ple_gated, be->d_ple_normed, be->slots[slot_id].ple_tail, be->d_x_norm, be->d_hc_down, be->cfg.rms_norm_eps, stream);
}
#else
static inline const void *const *q4_tp2_get_sh_w128(const Q4Tp2Comm *, uint32_t) { return nullptr; }
template <int OUT_F32>
static inline int q4_tp2_w128_dispatch_pq(
    const int8_t *, const float *, const Q4DevProj *const *, void *const *,
    uint32_t, uint32_t, hipStream_t, const void * = nullptr, const uint32_t * = nullptr
) { return 0; }
#endif

static inline int q4_tp2_launch_attn_out(
    Q4Backend *be, const Q4DevProj *op, const Q4DevHc &next_hc, uint32_t M,
    int is_tp2, int sp_active, int sp_planar, int8_t *pre_xq, float *pre_xsc, hipStream_t stream,
    const uint32_t *d_actual_M = nullptr
) {
    void *oo = is_tp2 ? (void *)be->d_branch_f32 : (void *)be->d_branch_bf16;
    if (is_tp2) {
#ifdef Q4_ENABLE_TP2
        const uint32_t m_ev = (M + 1u) & ~1u;
        if (sp_active && sp_planar && M >= 256u && m_ev <= be->scratch_cap && op->kind == Q4_TP2_PROJ_INT8_W128) {
            if ((M & 1u) != 0u) {
                if (pre_xq != nullptr && pre_xsc != nullptr) {
                    (void)hipMemsetAsync(pre_xq + (size_t)M * op->K, 0, op->K, stream);
                    (void)hipMemsetAsync(pre_xsc + M, 0, sizeof(float), stream);
                } else {
                    (void)hipMemsetAsync(be->d_attn_out + (size_t)M * op->K, 0, (size_t)op->K * sizeof(uint16_t), stream);
                }
            }
            const Q4Tp2W128PrefillRs rs{
                (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.local_flag,
                be->comm.dev_epoch, be->comm.dev_block_done, be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t)
            };
            if (q4_tp2_w128_prefill_rs_dispatch(be->d_attn_out, pre_xq, pre_xsc, op, be->d_branch_f32, rs, m_ev, &be->w10, stream))
                return 1;
        }
        if (M >= 2u && M <= 64u && op->kind == Q4_TP2_PROJ_INT8_W128 && be->comm.hc_x_q != nullptr
            && next_hc.w10.dn_q != nullptr && be->w10.hc_work != nullptr
            && be->cfg.hc_count == 4u && be->cfg.hidden_size == 2048u) {
            const Q4Tp2W128P2p p2p{ (uint16_t *)be->comm.peer_recv, be->comm.peer_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.slot_bytes / sizeof(uint16_t) };
            if (M <= 16u && pre_xq != nullptr && pre_xsc != nullptr && op->K == 2048u
                && q4_tp2_w128_dispatch_pq<1>(pre_xq, pre_xsc, &op, &oo, 1u, M, stream, &p2p, d_actual_M)) return 1;
            if (q4_tp2_w128_dispatch<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream, &p2p, d_actual_M)) return 1;
        }
#else
        (void)next_hc; (void)sp_active; (void)sp_planar; (void)pre_xq; (void)pre_xsc;
#endif
        if (!q4_tp2_try_dense_exl3<1>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream, d_actual_M))
            q4_project_exl3_multi<1>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    } else if (!q4_tp2_try_dense_exl3<0>(be->d_attn_out, &op, &oo, 1u, M, &be->w10, stream, d_actual_M)) {
        q4_project_exl3_multi<0>(be->d_attn_out, &op, &oo, 1u, be->d_xh, M, stream, be->d_moe_down_tmp);
    }
    return 0;
}

#ifdef Q4_ENABLE_TP2
/* Fused multi-WG PLE ready-wait + PCIe-parallel P2P broadcast (M<=64; 16/32 WGs -> 4.8-13us!). */
__global__ void __launch_bounds__(256) q4_tp2_ple_bcast_k(
    const uint16_t *__restrict__ hbm_src, const uint16_t *__restrict__ mapped_src,
    uint16_t *__restrict__ dst_bf16,
    const uint32_t *__restrict__ d_ple_ready, const uint32_t *__restrict__ d_ple_target,
    uint16_t *__restrict__ peer_recv_base, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    uint32_t rank, size_t slot_u16, size_t n_u16
) {
    __shared__ uint32_t s_ep;
    __shared__ uint32_t s_tgt;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch + 44u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        s_tgt = (rank == 0u && d_ple_target != nullptr) ? *d_ple_target : 0u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const uint32_t tgt = s_tgt;
    const size_t off = (size_t)(ep & 1u) * slot_u16 + (slot_u16 - 524288u);
    const size_t n8 = n_u16 >> 3u;
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;

    if (rank == 0u) {
        if (tgt != 0u && d_ple_ready != nullptr) {
            if (threadIdx.x == 0u) {
                if (blockIdx.x == 0u) {
                    while (__atomic_load_n(d_ple_ready, __ATOMIC_ACQUIRE) < tgt) __builtin_amdgcn_s_sleep(1);
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    __scoped_atomic_store_n(dev_epoch + 45u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                } else {
                    while (__scoped_atomic_load_n(dev_epoch + 45u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
                        __builtin_amdgcn_s_sleep(1);
                }
            }
            __syncthreads();
        }
        if (mapped_src != nullptr) __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint16_t *src16 = (mapped_src != nullptr) ? mapped_src : hbm_src;
        const uint4 *__restrict__ l_src = reinterpret_cast<const uint4 *>(src16);
        uint4 *__restrict__ p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
        uint4 *__restrict__ l_dst = (dst_bf16 != nullptr && dst_bf16 != src16) ? reinterpret_cast<uint4 *>(dst_bf16) : nullptr;
        for (size_t i = tid; i < n8; i += stride) {
            const uint4 v = l_src[i];
            p_dst[i] = v;
            if (l_dst != nullptr) l_dst[i] = v;
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0u) {
            if (__scoped_atomic_fetch_add(dev_block_done + 6u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == gridDim.x - 1u) {
                __scoped_atomic_store_n(dev_block_done + 6u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(dev_epoch + 44u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                __atomic_store_n(peer_flag + 112u, ep, __ATOMIC_RELEASE);
            }
        }
    } else {
        if (threadIdx.x == 0u) {
            if (blockIdx.x == 0u) {
                while (__atomic_load_n(local_flag + 112u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                __scoped_atomic_store_n(dev_epoch + 45u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(dev_epoch + 45u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep)
                    __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        const uint4 *__restrict__ l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
        uint4 *__restrict__ l_dst = reinterpret_cast<uint4 *>(dst_bf16);
        for (size_t i = tid; i < n8; i += stride) l_dst[i] = l_rcv[i];
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0u) {
            if (__scoped_atomic_fetch_add(dev_block_done + 6u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == gridDim.x - 1u) {
                __scoped_atomic_store_n(dev_block_done + 6u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(dev_epoch + 44u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
}

/* In-graph batched snapshot of gdn_conv + ple_tail + optional Rank-0 mapped in64 header copy. */
__global__ void __launch_bounds__(256) q4_tp2_slot_snapshot_in64_k(
    const Q4Tp2StepIn64 *__restrict__ in64_map, Q4Tp2StepIn64 *__restrict__ in64_dst,
    uint32_t local_gdn_layers, uint32_t conv_le_u4, uint32_t ple_tail_u4
) {
    const Q4Tp2StepIn64 *in64 = (in64_map != nullptr) ? in64_map : in64_dst;
    if (in64_map != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        const uint32_t hdr_u32 = (uint32_t)(offsetof(Q4Tp2StepIn64, ple_emb) >> 2u);
        const uint32_t *ms = reinterpret_cast<const uint32_t *>(in64_map);
        uint32_t *md = reinterpret_cast<uint32_t *>(in64_dst);
        for (uint32_t i = threadIdx.x; i < hdr_u32; i += 256u) md[i] = ms[i];
    }
    const uint32_t b = blockIdx.y;
    if (b >= in64->slot_meta.num_slots || ((in64->snap_mask >> b) & 1u) == 0u) return;
    const uint32_t bx = blockIdx.x;
    if (bx < local_gdn_layers) {
        const uint16_t *src_b = in64->slot_meta.gdn_conv[b];
        uint16_t *dst_b = in64->gdn_conv_snap[b];
        if (src_b == nullptr || dst_b == nullptr) return;
        const size_t loff = (size_t)bx * conv_le_u4;
        const uint4 *src = reinterpret_cast<const uint4 *>(src_b) + loff;
        uint4 *dst = reinterpret_cast<uint4 *>(dst_b) + loff;
        for (uint32_t i = threadIdx.x; i < conv_le_u4; i += 256u) dst[i] = src[i];
    } else {
        const uint16_t *src_b = in64->slot_meta.ple_tail[b];
        uint16_t *dst_b = in64->ple_tail_snap[b];
        if (src_b == nullptr || dst_b == nullptr) return;
        const uint32_t s = bx - local_gdn_layers;
        const uint32_t chunk = (ple_tail_u4 + 5u) / 6u;
        const uint32_t beg = s * chunk;
        const uint32_t end = (beg + chunk < ple_tail_u4) ? (beg + chunk) : ple_tail_u4;
        const uint4 *src = reinterpret_cast<const uint4 *>(src_b);
        uint4 *dst = reinterpret_cast<uint4 *>(dst_b);
        for (uint32_t i = beg + threadIdx.x; i < end; i += 256u) dst[i] = src[i];
    }
}

/* Direct GPU BF16/F16 -> Q4_PROJ_INT8_W32_TILED (group-32 scales preserve PLE outlier accuracy). */
__global__ void __launch_bounds__(128) q4_tp2_pack_half_to_tiled_i8_k(
    const uint16_t *__restrict__ w_half, uint64_t *__restrict__ dst_w,
    uint16_t *__restrict__ dst_sc, uint32_t K, int is_f16
) {
    const uint32_t nt = blockIdx.x, kb = blockIdx.y, ng = K >> 5u;
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t lane16 = lane & 15u, khalf = lane >> 4u;
    const uint32_t kg = kb * 4u + wave, row = nt * 16u + lane16;
    const size_t tg = (size_t)nt * ng + kg;
    const uint16_t *rp = w_half + (size_t)row * K + (size_t)kg * 32u + (size_t)khalf * 8u;
    float v0[8], v1[8], amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v0[i] = is_f16 ? q4_f16_to_f32(rp[i]) : q4_bf16_to_f32(rp[i]);
        v1[i] = is_f16 ? q4_f16_to_f32(rp[16 + i]) : q4_bf16_to_f32(rp[16 + i]);
        amax = fmaxf(amax, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    const _Float16 hs = (amax > 0.0f) ? (_Float16)(amax / 127.0f) : (_Float16)1.0f;
    const float sc_f = (float)hs;
    const float inv = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (khalf == 0u) dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);
    const uint32_t a0 = q4_tp2_pack_i8x4(v0[0], v0[1], v0[2], v0[3], inv);
    const uint32_t a1 = q4_tp2_pack_i8x4(v0[4], v0[5], v0[6], v0[7], inv);
    const uint32_t b0 = q4_tp2_pack_i8x4(v1[0], v1[1], v1[2], v1[3], inv);
    const uint32_t b1 = q4_tp2_pack_i8x4(v1[4], v1[5], v1[6], v1[7], inv);
    dst_w[(tg * 2u + 0u) * 32u + lane] = (uint64_t)a0 | ((uint64_t)a1 << 32u);
    dst_w[(tg * 2u + 1u) * 32u + lane] = (uint64_t)b0 | ((uint64_t)b1 << 32u);
}

static SfStatus q4_tp2_convert_half_to_tiled_i8(
    Q4DevProj *p, size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    if (p == nullptr || (p->kind != Q4_PROJ_BF16 && p->kind != Q4_PROJ_F16)
        || (p->N & 15u) != 0u || (p->K & 127u) != 0u) return SF_OK;
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)p->N * p->K;
    const size_t s_bytes = (size_t)p->N * (p->K >> 5u) * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    const int is_f16 = (p->kind == Q4_PROJ_F16) ? 1 : 0;
    q4_tp2_pack_half_to_tiled_i8_k<<<dim3(p->N >> 4u, p->K >> 7u), 128, 0, stream>>>(
        (const uint16_t *)p->w, (uint64_t *)nw, (uint16_t *)ns, p->K, is_f16);
    Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
    const size_t old_bytes = w_bytes * 2u;
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    (void)hipFree(p->w);
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_PROJ_INT8_W32_TILED;
    return SF_OK;
}

extern "C" int q4_tp2_df_build_r1_hi(
    const Q4W10HeadScreen *h, Q4Tp2DfR1Hi *out,
    void *peer_recv, const void *local_recv, uint32_t *peer_flag, const uint32_t *local_flag,
    size_t slot_bytes, uint32_t rank, size_t *vram_bytes, hipStream_t stream);

static SfStatus q4_tp2_init_w128_and_p4(Q4Backend *be, char *err, size_t err_cap) {
    SfStatus s = SF_OK;
    float *d_wtmp = nullptr;
    size_t d_wtmp_cap = 0u;
    void *old_ptrs[48];
    int n_old = 0;
    auto flush_old = [&]() -> SfStatus {
        if (n_old == 0) return SF_OK;
        Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
        for (int k = 0; k < n_old; ++k) if (old_ptrs[k] != nullptr) (void)hipFree(old_ptrs[k]);
        n_old = 0;
        return SF_OK;
    };
    for (uint32_t i = 0u; i < be->cfg.num_layers && s == SF_OK; ++i) {
        Q4DevLayer *L = &be->layers[i];
        Q4DevProj *ps[5]; int np = 0;
        if (!L->is_full_attn) { ps[np++] = &L->gdn.in_qkv; ps[np++] = &L->gdn.in_z; ps[np++] = &L->gdn.out_proj; }
        else { ps[np++] = &L->qsa.q_proj; ps[np++] = &L->qsa.k_proj; ps[np++] = &L->qsa.v_proj; ps[np++] = &L->qsa.o_proj; ps[np++] = &L->qsa.idx_qkv; }
        for (int j = 0; j < np && s == SF_OK; ++j) {
            if (n_old > 42) s = flush_old();
            if (s == SF_OK)
                s = q4_tp2_convert_proj_to_w128(ps[j], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes,
                    be->stream, err, err_cap, old_ptrs, &n_old);
        }
    }
    if (s == SF_OK) s = flush_old();
    if (s == SF_OK && be->ple.enabled
        && (be->ple.kv_proj.kind == Q4_PROJ_BF16 || be->ple.kv_proj.kind == Q4_PROJ_F16)) {
        s = q4_tp2_convert_half_to_tiled_i8(&be->ple.kv_proj, &be->weight_vram_bytes, be->stream, err, err_cap);
    }
    if (s == SF_OK && be->comm.enabled && be->cfg.num_layers <= 64u) {
        Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
        if (p4 == nullptr) {
            p4 = (Q4Tp2P4State *)calloc(1u, sizeof(Q4Tp2P4State));
            if (p4 != nullptr) {
                p4->num_layers = be->cfg.num_layers;
                be->comm.p4_state = p4;
                be->comm.p4_cleanup = q4_tp2_p4_state_destroy;
            }
        }
        if (p4 != nullptr) {
            auto p4_ck = [&](hipError_t e) {
                if (s == SF_OK && e != hipSuccess) {
                    if (err != nullptr && err_cap > 0u)
                        snprintf(err, err_cap, "HIP error %d (%s) at %s:%d", (int)e, hipGetErrorString(e), __FILE__, __LINE__);
                    s = SF_ERR_BACKEND;
                }
            };
            const unsigned int map_fl = (be->comm.rank == 0u) ? (hipHostMallocMapped | hipHostMallocCoherent) : 0u;
            p4->r0_abs_idle = 1u;
            p4_ck(hipMalloc((void **)&p4->d_in64, sizeof(Q4Tp2StepIn64)));
            if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_in64, sizeof(Q4Tp2StepIn64), map_fl));
            if (s == SF_OK) {
                memset(p4->h_in64, 0, offsetof(Q4Tp2StepIn64, ple_emb));
                if (be->comm.rank == 0u && hipHostGetDevicePointer((void **)&p4->d_in64_map, p4->h_in64, 0) != hipSuccess) p4->d_in64_map = nullptr;
            }
            if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->d_out64, sizeof(Q4Tp2StepOut64)));
            if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_out64, sizeof(Q4Tp2StepOut64), map_fl));
            if (s == SF_OK && be->comm.rank == 0u && hipHostGetDevicePointer((void **)&p4->d_out64_map, p4->h_out64, 0) != hipSuccess) p4->d_out64_map = nullptr;
            if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->d_df_out, sizeof(Q4Tp2DfOut64)));
            if (s == SF_OK) p4_ck(hipHostMalloc((void **)&p4->h_df_out, sizeof(Q4Tp2DfOut64), map_fl));
            if (s == SF_OK && be->comm.rank == 0u && hipHostGetDevicePointer((void **)&p4->d_df_out_map, p4->h_df_out, 0) != hipSuccess) p4->d_df_out_map = nullptr;
            if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->w128_xq, (size_t)16u * 2048u));
            if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->w128_xsc, (size_t)64u * 16u * sizeof(float)));
            if (s == SF_OK) p4_ck(hipMalloc((void **)&p4->d_router_part, (size_t)64u * 16u * 260u * sizeof(float)));
            if (s == SF_OK) p4_ck(hipMemsetAsync(p4->w128_xq, 0, (size_t)16u * 2048u, be->stream));
            if (s == SF_OK) p4_ck(hipMemsetAsync(p4->w128_xsc, 0, (size_t)64u * 16u * sizeof(float), be->stream));
            if (s == SF_OK) p4_ck(hipMemsetAsync(p4->d_router_part, 0, (size_t)64u * 16u * 260u * sizeof(float), be->stream));
            if (s == SF_OK) p4_ck(hipMemsetAsync(p4->d_in64, 0, sizeof(Q4Tp2StepIn64), be->stream));
            if (s == SF_OK && be->comm.rank == 0u) {
                if (hipHostMalloc((void **)&p4->h_ple_ready, 64u, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess) {
                    *p4->h_ple_ready = 0u;
                    if (hipHostGetDevicePointer((void **)&p4->d_ple_ready, p4->h_ple_ready, 0) != hipSuccess) p4->d_ple_ready = nullptr;
                }
                if (hipHostMalloc((void **)&p4->h_ple_mapped, (size_t)64u * 2048u * 2u, hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess) {
                    memset(p4->h_ple_mapped, 0, (size_t)64u * 2048u * 2u);
                    if (hipHostGetDevicePointer((void **)&p4->d_ple_mapped, p4->h_ple_mapped, 0) != hipSuccess) p4->d_ple_mapped = nullptr;
                }
            }
            if (s == SF_OK && be->comm.rank != 0u) {
                (void)hipHostMalloc(&p4->h_in64_r1_ring, 4u * offsetof(Q4Tp2StepIn64, ple_emb), 0);
                (void)hipHostMalloc(&p4->h_cm_r1_ring, 4u * sizeof(Q4SlotCommitMeta), 0);
            }
            for (uint32_t i = 0u; i < be->cfg.num_layers && s == SF_OK; ++i) {
                const Q4DevMoe &m = be->layers[i].moe;
                if (p4->router_w_packed[i] == nullptr && m.router257.w != nullptr && m.router257.kind == Q4_PROJ_F16 && m.router257.N == 257u && m.router257.K == 2048u) {
                    const size_t rb = (size_t)257u * 2048u * sizeof(uint16_t);
                    p4_ck(hipMalloc((void **)&p4->router_w_packed[i], rb));
                    if (s == SF_OK) { q4_tp2_pack_router_w_k<<<dim3(64u, 16u), 32u, 0, be->stream>>>((const uint16_t *)m.router257.w, p4->router_w_packed[i]); be->weight_vram_bytes += rb; }
                }
                if (p4->sh_w128[i][0] != nullptr) continue;
                if (m.sh_gate_proj.kind == Q4_PROJ_EXL3 && m.sh_gate_proj.k_bits == 8u && m.sh_up_proj.kind == Q4_PROJ_EXL3 && m.sh_up_proj.k_bits == 8u && m.sh_down_proj.kind == Q4_PROJ_EXL3 && m.sh_down_proj.k_bits == 8u) {
                    s = q4_tp2_clone_exl3_to_w128(&m.sh_gate_proj, &p4->sh_w128[i][0], &p4->sh_w128[i][1], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                    if (s == SF_OK) s = q4_tp2_clone_exl3_to_w128(&m.sh_up_proj, &p4->sh_w128[i][2], &p4->sh_w128[i][3], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                    if (s == SF_OK) s = q4_tp2_clone_exl3_to_w128(&m.sh_down_proj, &p4->sh_w128[i][4], &p4->sh_w128[i][5], &d_wtmp, &d_wtmp_cap, &be->weight_vram_bytes, be->stream, err, err_cap);
                }
            }
            if (s == SF_OK && be->head_screen.ready && be->head_screen.N == 124160u && be->head_screen.K == 2048u && be->head_screen.halves == 16u)
                (void)q4_tp2_df_build_r1_hi(&be->head_screen, &p4->df_r1_hi, be->comm.peer_recv, be->comm.local_recv, be->comm.peer_flag, be->comm.local_flag, be->comm.slot_bytes, be->comm.rank, &be->weight_vram_bytes, be->stream);
        }
    }
    if (d_wtmp != nullptr) {
        if (s == SF_OK) Q4_HIP_CK(hipStreamSynchronize(be->stream), err, err_cap);
        (void)hipFree(d_wtmp);
    }
    return s;
}
#endif

extern void q4_tp2_hc_ar_w128_pushed(void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, int no_ar, const uint32_t *d_actual_M, uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot, int8_t *mixed_q, float *mixed_sc, const void *const *pw, const uint16_t *const *psc, uint16_t *const *py, const uint32_t *pN, uint32_t pcount, uint32_t *ahc_done, hipStream_t stream);

static inline bool q4_tp2_try_fused_ahc_w128(
    Q4Backend *be, const Q4DevLayer &L, uint32_t M, int has_pending_ar, int rs_already_pushed, int have_pending_branch,
    uint16_t *h_cur, uint16_t **inj_cur, uint16_t **inj_alt, uint16_t **mixed_out,
    const uint32_t *d_act_m, uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot,
    int8_t *pq_xq, float *pq_xsc, hipStream_t stream
) {
    const int no_ar = (!has_pending_ar && !have_pending_branch && tap_rings == nullptr) ? 1 : 0;
    if ((!has_pending_ar && !no_ar) || !be->comm.enabled || M < 2u || M > 16u || pq_xq == nullptr || pq_xsc == nullptr
        || L.ahc.w10.dn_q == nullptr || be->w10.hc_work == nullptr || be->w10.exl3_flags == nullptr
        || be->comm.hc_x_q == nullptr || be->cfg.hc_count != 4u || be->cfg.hidden_size != 2048u) return false;
    const Q4DevProj *ps[4]; uint16_t *ys[4]; uint32_t cnt = 0u;
    if (!L.is_full_attn) { ps[0] = &L.gdn.in_qkv; ys[0] = be->d_qkv; ps[1] = &L.gdn.in_z; ys[1] = be->d_z; cnt = 2u; }
    else { ps[0] = &L.qsa.q_proj; ys[0] = be->d_qkv; ps[1] = &L.qsa.k_proj; ys[1] = be->d_z; ps[2] = &L.qsa.v_proj; ys[2] = be->d_z + (size_t)M * be->qsa_kv_heads * 256u; ps[3] = &L.qsa.idx_qkv; ys[3] = be->d_idx_qkv; cnt = 4u; }
    const void *pw[4]; const uint16_t *psc[4]; uint32_t pN[4];
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (ps[i]->kind != Q4_TP2_PROJ_INT8_W128 || ps[i]->K != 2048u || (ps[i]->N & 31u) != 0u) return false;
        pw[i] = ps[i]->w; psc[i] = (const uint16_t *)ps[i]->suh; pN[i] = ps[i]->N;
    }
    q4_tp2_hc_ar_w128_pushed(h_cur, be->d_branch_f32, *inj_cur, be->d_x_norm, be->comm.hc_x_q, be->comm.hc_x_sc,
        L.ahc.hc_norm, &L.ahc.w10, be->d_hc_act, L.ahc.has_inject ? *inj_alt : nullptr, be->d_mixed, be->w10.hc_work,
        be->cfg.rms_norm_eps, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
        be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
        be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), M, rs_already_pushed, no_ar, d_act_m,
        tap_rings, tap_pos, tap_slot, pq_xq, pq_xsc, pw, psc, ys, pN, cnt, &be->w10.exl3_flags[16348u], stream);
    if (L.ahc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
    *mixed_out = be->d_mixed;
    return true;
}

extern void q4_tp2_hc_ar_norm_gates_mix_iu8_router(void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, const uint32_t *d_actual_M, const uint16_t *w_router_packed, float *router_part, float *router_y_out, Q4W10Scratch *sc, const int8_t *out_x_q, const float *out_x_sc, const void *out_w, const uint16_t *out_sc, hipStream_t stream);
extern void q4_tp2_w10_moe_verify_routed(const void *x_bf16, const Q4W10MoeTable *tbl, void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k, Q4W10Scratch *sc, uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch, uint32_t *p2p_block_done, size_t p2p_slot_u16, const uint32_t *d_actual_M, hipStream_t stream);

static inline bool q4_tp2_can_fused_mhc_moe(const Q4Backend *be, const Q4DevLayer &L, uint32_t li, uint32_t M) {
    const Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    return (M >= 2u && M <= 16u && be->comm.enabled && L.moe.w10.ready && be->w10.arena != nullptr
        && p4 != nullptr && p4->d_router_part != nullptr && p4->router_w_packed[li] != nullptr
        && q4_tp2_moe_verify_ok(L.moe.w10, be->sh_inter_local) && be->cfg.num_experts == 256u
        && L.mhc.w10.dn_q != nullptr && be->w10.hc_work != nullptr && be->w10.exl3_flags != nullptr
        && be->comm.hc_x_q != nullptr && be->cfg.hc_count == 4u && be->cfg.hidden_size == 2048u);
}

static inline bool q4_tp2_try_fused_mhc_moe_verify(
    Q4Backend *be, const Q4DevLayer &L, uint32_t li, uint32_t M, int want_logits, int have_attn_rs,
    uint16_t *h_cur, uint16_t **inj_cur, uint16_t **inj_alt, uint16_t **mixed_out, int *have_rs_pushed,
    const uint32_t *d_act_m, const int8_t *out_xq, const float *out_xsc, const Q4DevProj *out_op,
    const Q4Tp2GdnPhaseArgs *gdn_phase, hipStream_t stream
) {
    if (!q4_tp2_can_fused_mhc_moe(be, L, li, M)) return false;
    const Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
    const size_t su16 = be->comm.slot_bytes / sizeof(uint16_t);
    if (gdn_phase != nullptr && M <= 8u && out_op != nullptr) {
        q4_tp2_hc_gdn_out_router_m8(gdn_phase, h_cur, be->d_branch_f32, *inj_cur, be->d_x_norm,
            be->comm.hc_x_q, be->comm.hc_x_sc, L.mhc.hc_norm, &L.mhc.w10, be->d_hc_act, L.mhc.has_inject ? *inj_alt : nullptr,
            be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.rank, su16, M, d_act_m,
            p4->router_w_packed[li], p4->d_router_part, be->d_router_logits, &be->w10, out_op->w, (const uint16_t *)out_op->suh, stream);
    } else {
        q4_tp2_hc_ar_norm_gates_mix_iu8_router(h_cur, be->d_branch_f32, *inj_cur, be->d_x_norm,
            be->comm.hc_x_q, be->comm.hc_x_sc, L.mhc.hc_norm, &L.mhc.w10, be->d_hc_act, L.mhc.has_inject ? *inj_alt : nullptr,
            be->d_mixed, be->w10.hc_work, be->cfg.rms_norm_eps, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
            be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done, be->comm.rank, su16, M, have_attn_rs, d_act_m,
            p4->router_w_packed[li], p4->d_router_part, be->d_router_logits, &be->w10, out_xq, out_xsc, out_op ? out_op->w : nullptr, out_op ? (const uint16_t *)out_op->suh : nullptr, stream);
    }
    if (L.mhc.has_inject) { uint16_t *t = *inj_cur; *inj_cur = *inj_alt; *inj_alt = t; }
    *mixed_out = be->d_mixed;
    const bool next_is_ple = (be->ple.enabled && (li + 1u) == be->ple.layer_id);
    const bool next_hc_ok = (li + 1u < be->cfg.num_layers) ? (be->layers[li + 1u].ahc.w10.dn_q != nullptr)
        : (want_logits && be->has_lm_head && be->final_hc.w10.dn_q != nullptr);
    const bool fuse_p2p = (!next_is_ple && next_hc_ok);
    q4_tp2_w10_moe_verify_routed(
        be->d_mixed, &L.moe.w10, be->d_branch_f32, 1, M, be->cfg.hidden_size, be->cfg.num_experts, 8u, &be->w10,
        fuse_p2p ? (uint16_t *)be->comm.peer_recv : nullptr, fuse_p2p ? be->comm.peer_flag : nullptr,
        fuse_p2p ? be->comm.dev_epoch : nullptr, fuse_p2p ? be->comm.dev_block_done : nullptr,
        fuse_p2p ? (be->comm.slot_bytes / sizeof(uint16_t)) : 0u, d_act_m, stream);
    *have_rs_pushed = fuse_p2p ? 1 : 0;
    return true;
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
            h_cur, be->d_branch_bf16, inj_cur, be->d_x_norm, ahc.hc_norm, be->cfg.hc_count, D, be->cfg.rms_norm_eps);
        *have_pending_branch = 0;
    }
#ifdef Q4_ENABLE_TP2
    if (is_tp2) {
        if (M > 64u)
            q4_tp2_bcast_bf16_large(ple_emb_ptr, ple_emb_ptr, (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
                be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), (size_t)M * D, stream);
        else {
            const Q4Tp2P4State *p4 = q4_tp2_get_p4(&be->comm);
            const bool r0_map = (be->comm.rank == 0u && p4 && p4->d_ple_ready && p4->d_in64 && p4->d_ple_mapped && ple_emb_ptr == p4->d_in64->ple_emb);
            q4_tp2_ple_bcast_k<<<(M <= 8u) ? 16u : 32u, 256u, 0, stream>>>(
                ple_emb_ptr, r0_map ? p4->d_ple_mapped : nullptr, ple_emb_ptr,
                r0_map ? p4->d_ple_ready : nullptr, r0_map ? &p4->d_in64->ple_epoch : nullptr,
                (uint16_t *)be->comm.peer_recv, (const uint16_t *)be->comm.local_recv,
                be->comm.peer_flag, be->comm.local_flag, be->comm.dev_epoch, be->comm.dev_block_done,
                be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), (size_t)M * D);
        }
    }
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
        for (uint32_t b = 0u, ro = 0u; b < num_slots; ro += row_counts[b++]) {
            Q4HipSlot *sl = &be->slots[slot_ids[b]]; uint32_t rc = row_counts[b];
            (void)hipMemcpyAsync(be->d_ple_conv_in, sl->ple_tail, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(be->d_ple_conv_in + (size_t)9u * wide, be->d_ple_normed + (size_t)ro * wide, (size_t)rc * wide * 2u, hipMemcpyDeviceToDevice, stream);
            q4_ple_conv_kernel<<<(uint32_t)(((size_t)rc * wide + 255u) / 256u), 256u, 0, stream>>>(be->d_ple_conv_in, be->ple.conv_w, be->d_ple_gated + (size_t)ro * wide, h_cur + (size_t)ro * wide, rc, wide, 4u, 3u);
            (void)hipMemcpyAsync(sl->ple_tail, be->d_ple_conv_in + (size_t)rc * wide, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
        }
    }
}

extern void q4_tp2_w10_qsa_prep_and_decode_meta(const void *q_in, const void *k_in, const void *v_in, const void *idx_qkv, const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm, const uint32_t *pos, float *q_f32, float *idx_q_f32, const void *slot_meta_ptr, size_t kv_l, size_t idx_rl, size_t idx_pl, void *out_bf16, uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t idx_heads, uint32_t rotary, uint32_t max_seq, int is_sparse, float scale, float theta, float eps, Q4W10Scratch *sc, int8_t *attn_xq, float *attn_xsc, hipStream_t stream);
#ifdef Q4_ENABLE_TP2
extern void q4_tp2_w10_moe_router_verify(const uint16_t *w_router_f16, float *router_out_f32, const void *x_bf16, const Q4W10MoeTable *tbl, void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k, Q4W10Scratch *sc, uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch, uint32_t *p2p_block_done, size_t p2p_slot_u16, const uint32_t *d_actual_M, hipStream_t stream);
extern void q4_tp2_hc_ar_norm_gates_mix_iu8_pushed(void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out, int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, int already_pushed, const uint32_t *d_actual_M, uint16_t *const *tap_rings, const uint32_t *tap_pos, uint32_t tap_slot, int8_t *mixed_q, float *mixed_sc, hipStream_t stream);
extern void q4_tp2_fast_logits_topk_devk(const float *logits, float *part_max, uint32_t *part_idx, double *part_sum, uint32_t *out_tok, float *out_max, float *out_lse, uint32_t *out_ids, float *out_vals, uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k, const uint32_t *d_top_k, Q4W10Scratch *sc, hipStream_t stream);
extern int q4_tp2_head_screen_step_devk(const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch, uint32_t *out_tokens, float *out_max, float *out_lse, uint32_t *out_top_ids, float *out_top_vals, uint32_t rows, uint32_t top_k, const uint32_t *d_top_k, uint32_t vocab_start, const Q4W10HeadTp2Peer *tp2, hipStream_t stream);
#endif

#endif /* Q4_TP2_P4_HELPERS_HPP */
