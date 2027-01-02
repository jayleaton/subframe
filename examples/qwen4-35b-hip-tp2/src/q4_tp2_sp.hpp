/*
 * q4_tp2_sp.hpp — TP=2 FP16-wire Fused Multi-Row AR+HC (M=2..64) and Single-Stream
 * Zero-Copy Sequence-Parallel Prefill RS+HC+AG over coherent finegrained HIP P2P IPC.
 */
#ifndef Q4_TP2_SP_HPP
#define Q4_TP2_SP_HPP

#include "q4_tp2_comm.hpp"
#include "q4_tp2_w128_i8.hpp"

#ifdef Q4_ENABLE_TP2

void q4_tp2_sp_bind_aux(const Q4W10Scratch *sc);
void q4_tp2_sp_hc_planar_init(const uint16_t *h_interleaved, uint16_t *h_planar, float *rinv,
    uint32_t half_M, float eps, hipStream_t stream);
void q4_tp2_sp_hc_planar_1row_final(const float *local_last_f32, const uint16_t *local_recv_base,
    const uint32_t *dev_epoch, size_t slot_u16, uint32_t lr, uint32_t half_M, const uint16_t *h_planar,
    const uint16_t *inj_sp, const float *scale, uint16_t *x_out, uint32_t rank, float eps, hipStream_t stream);
void q4_tp2_sp_hc_planar_step(const float *local_my_half, const uint16_t *local_recv_base,
    uint16_t *h_planar, float *rinv, const float *hc_norm, const Q4W10HcWeights *w,
    const uint16_t *inj_in, void *inj_out, int8_t *act_q, float *act_sc,
    uint16_t *local_mixed, uint16_t *peer_mixed, uint8_t *ag_tmp,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t half_M, float eps, int do_inject, hipStream_t stream);
void q4_tp2_bcast_bf16_large(const uint16_t *src_bf16, uint16_t *dst_bf16,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, size_t n_u16, hipStream_t stream);
void q4_tp2_hc_gates_mix_ag_prefill(const void *x_norm, const int8_t *x_q, const float *x_sc,
    const Q4W10HcWeights *w, void *act, void *inj_out, uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rows, hipStream_t stream);
void q4_tp2_hc_ar_norm_gates_mix_m1(const void *h_in, const float *local_branch_f32, const void *inj_in,
    void *h_out, void *x_out, const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out,
    void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t rank, size_t slot_u16, hipStream_t stream);
void q4_tp2_hc_ar_norm_gates_mix_iu8(void *h_inout, const float *local_branch_f32, const void *inj_in,
    void *x_out, int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps, uint16_t *peer_recv_base,
    const uint16_t *local_recv_base, uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t *dev_block_done, uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream);
void q4_tp2_w10_gdn_wy_prefill(const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads, int sigmoid_gate, float eps,
    Q4W10Scratch *sc, hipStream_t stream, hipStream_t aux_stream, hipEvent_t wy_ready[2], hipEvent_t wy_free[2]);
void q4_tp2_w10_qsa_prefill_v2(const void *qg_bf16, const void *k_raw_bf16, const void *v_raw_bf16,
    const void *idx_qkv_bf16, const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm,
    void *k_cache_bf16, void *v_cache_bf16, void *idx_raw_cache_bf16, void *idx_pool_cache_bf16,
    const uint32_t *pos, void *out_bf16, uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads,
    uint32_t idx_heads, uint32_t max_seq, int is_sparse, float scale, float theta, float eps,
    Q4W10Scratch *sc, hipStream_t stream);
void q4_tp2_fast_logits_topk(const float *logits, float *part_max, uint32_t *part_idx, double *part_sum,
    uint32_t *out_tok, float *out_max, float *out_lse, uint32_t *out_ids, float *out_vals,
    uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k, Q4W10Scratch *sc, hipStream_t stream);
int q4_tp2_head2b_topk16(const Q4W10HeadScreen *hs, const void *x_bf16, uint32_t rows, uint32_t vocab_start,
    uint32_t top_k, float *d_out_max, uint32_t *d_out_top_ids, float *d_out_top_vals, Q4W10Scratch *sc, hipStream_t stream);
int q4_tp2_w4a8_dense_m64_sk(const void *x_bf16, int count, const void *const *t_ptrs, const void *const *suh_ptrs,
    const void *const *svh_ptrs, void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K, Q4W10Scratch *sc, hipStream_t stream);
void q4_tp2_dense_f16_wmma(const uint16_t *x_bf16, const uint16_t *w_f16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream);
void q4_tp2_gdn_gnorm_out(const float *y_f32, const float *norm_w, const uint16_t *z_bf16, uint16_t *out_bf16,
    uint32_t total_heads, uint32_t use_silu, float eps, hipStream_t stream);
void q4_tp2_moe_router_f16_wmma(const void *x_bf16, const void *router257_f16, uint32_t *top_ids, float *top_w,
    float *sh_raw, uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride, hipStream_t stream);
int q4_tp2_moe_prefill_sp_rs_i8g16(
    const void *x_bf16, const void *router257_f16, uint32_t *top_ids, float *top_w, float *sh_gate,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes, uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves, const void *const *sh_w128,
    float *local_out_f32, uint16_t *peer_recv_base, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_u16,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts, Q4W10Scratch *sc, hipStream_t stream);

/* TP=2 dense dispatch: W128 INT8 + EXL3 (mm16/mm_pr M<=64, Split-K W4A8 M=65..255, W4A8 M>255). */
template <int OUT_F32>
static inline int q4_tp2_try_dense_exl3_same(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *outs,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    const uint32_t K = ps[0]->K, kb = ps[0]->k_bits;
    if ((K & 127u) != 0u) return 0;
    const void *t_ptrs[4], *suh_ptrs[4], *svh_ptrs[4];
    void *y_ptrs[4]; uint32_t ns[4]; int y_f32[4];
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->K != K || ps[i]->k_bits != kb || (ps[i]->N & 127u) != 0u) return 0;
        t_ptrs[i] = ps[i]->w; suh_ptrs[i] = ps[i]->suh; svh_ptrs[i] = ps[i]->svh;
        y_ptrs[i] = outs[i]; ns[i] = ps[i]->N; y_f32[i] = OUT_F32;
    }
    if (M <= 64u)
        return q4_w10_mm16_dense(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                 y_ptrs, ns, OUT_F32, kb * 2u, M, K, sc, stream);
    if (M <= 255u && q4_tp2_w4a8_dense_m64_sk(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                              y_ptrs, ns, y_f32, kb * 2u, M, K, sc, stream))
        return 1;
    return q4_w10_w4a8_dense_group(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                   y_ptrs, ns, y_f32, kb * 2u, M, K, sc, stream);
}

template <int OUT_F32>
static inline int q4_tp2_try_dense_exl3(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *outs,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream,
    const uint32_t *d_actual_M = nullptr
) {
    if (M == 0u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    if (M >= 256u) q4_tp2_sp_bind_aux(sc);
    const Q4DevProj *wp[4], *ep[4];
    void *wo[4], *eo[4];
    uint32_t nw = 0u, ne = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->kind == Q4_TP2_PROJ_INT8_W128) { wp[nw] = ps[i]; wo[nw++] = outs[i]; }
        else if (ps[i]->kind == Q4_PROJ_EXL3) { ep[ne] = ps[i]; eo[ne++] = outs[i]; }
        else return 0;
    }
    if (nw > 0u && !q4_tp2_w128_dispatch<OUT_F32>(x_bf16, wp, wo, nw, M, sc, stream, nullptr, d_actual_M)) return 0;
    if (ne == 0u) return 1;
    uint32_t done_mask = 0u;
    for (uint32_t i = 0u; i < ne; ++i) {
        if (done_mask & (1u << i)) continue;
        const Q4DevProj *gp[4]; void *go[4]; uint32_t ng = 0u;
        for (uint32_t j = i; j < ne; ++j) {
            if (!(done_mask & (1u << j)) && ep[j]->k_bits == ep[i]->k_bits && ep[j]->K == ep[i]->K) {
                gp[ng] = ep[j]; go[ng++] = eo[j]; done_mask |= (1u << j);
            }
        }
        if (!q4_tp2_try_dense_exl3_same<OUT_F32>(x_bf16, gp, go, ng, M, sc, stream)) return 0;
    }
    return 1;
}

static __device__ __forceinline__ uint32_t q4_tp2_sp_pack4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__global__ void __launch_bounds__(256) q4_tp2_push_sync_f16_kernel(
    const float *__restrict__ local_in, uint16_t *__restrict__ peer_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    size_t slot_u16, size_t n_elems
);

static inline bool q4_tp2_moe_verify_pair_ok(uint32_t kr, uint32_t ks) {
    return (kr == 8u && (ks == 16u || ks == 12u || ks == 8u)) || (kr == 10u && (ks == 16u || ks == 12u));
}
static inline bool q4_tp2_moe_verify_ok(const Q4W10MoeTable &w10, uint32_t inter) {
    return inter == 256u && q4_tp2_moe_verify_pair_ok(w10.gu_halves, w10.sh_gu_halves) && q4_tp2_moe_verify_pair_ok(w10.dn_halves, w10.sh_dn_halves);
}

/* TP=2 MoE dispatch: fast LDS F16 router257 (M<=64), TP1-parity router + INT8-g16 RS (M>64). */
static inline void q4_tp2_launch_moe_layer(
    const Q4DevMoe &moe, const Q4MoePrefillBufs &pb, Q4W10Scratch *w10,
    const uint16_t *x_bf16, float *router_logits, uint32_t *top_ids, float *top_w,
    _Float16 *mid_xh, _Float16 *xh_scratch, uint16_t *sh_g_bf16, uint16_t *sh_u_bf16,
    float *sh_gate_f32, float *sh_out_f32, float *down_tmp_f32, void *y_out,
    uint32_t M, uint32_t D, uint32_t inter, uint32_t num_experts,
    int is_tp2, int sp_active, const Q4Tp2Comm *comm, const void *const *sh_w128, int *out_rs_pushed, hipStream_t stream
) {
    if (out_rs_pushed != nullptr) *out_rs_pushed = 0;
    if (moe.w10.ready && w10 != nullptr && w10->arena != nullptr && y_out != nullptr
        && (inter & 255u) == 0u && num_experts == 256u && moe.router257.w != nullptr) {
        if (M == 1u || (M <= 64u && q4_tp2_moe_verify_ok(moe.w10, inter))) {
            if (moe.router257.kind == Q4_PROJ_F16 && M >= 2u && (D & 127u) == 0u) {
                q4_tp2_dense_f16_wmma(
                    x_bf16, (const uint16_t *)moe.router257.w, router_logits, 1,
                    M, D, moe.router257.N, stream
                );
            } else {
                q4_project<1>(x_bf16, moe.router257, router_logits, xh_scratch, M, stream);
            }
            if (M == 1u) {
                q4_w10_moe_decode_m1(router_logits, x_bf16, &moe.w10, y_out, is_tp2, D, num_experts, 8u, w10, stream);
            } else {
                q4_w10_moe_decode_verify(router_logits, x_bf16, &moe.w10, y_out, is_tp2, M, D, num_experts, 8u, w10, stream);
            }
            return;
        }
        const int sp_fused_router = (sp_active && is_tp2 && comm != nullptr && comm->enabled
                                     && moe.router257.kind == Q4_PROJ_F16 && (D & 31u) == 0u && M >= 128u) ? 1 : 0;
        if (!sp_fused_router) {
            if (moe.router257.kind == Q4_PROJ_F16 && (D & 31u) == 0u) {
                q4_tp2_moe_router_f16_wmma(x_bf16, moe.router257.w, top_ids, top_w, sh_gate_f32, M, D, num_experts, 8u, 8u, stream);
            } else if (moe.router257.kind == Q4_PROJ_BF16 || moe.router257.kind == Q4_PROJ_F16) {
                q4_w10_moe_router_prefill(x_bf16, moe.router257.w, (moe.router257.kind == Q4_PROJ_F16) ? 1 : 0,
                                          top_ids, top_w, sh_gate_f32, M, D, num_experts, 8u, 8u, stream);
            } else {
                q4_project<1>(x_bf16, moe.router257, router_logits, xh_scratch, M, stream);
                q4_router_topk8_kernel<2><<<M, 32, 0, stream>>>(router_logits, top_ids, top_w, M, num_experts, sh_gate_f32);
            }
        }
        if (sp_active && is_tp2 && comm != nullptr && comm->enabled) {
            const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
            if (q4_tp2_moe_prefill_sp_rs_i8g16(
                    x_bf16, sp_fused_router ? moe.router257.w : nullptr, top_ids, top_w, sh_gate_f32,
                    moe.exp_gate_trellis, moe.exp_gate_suh, moe.exp_gate_svh,
                    moe.exp_up_trellis, moe.exp_up_suh, moe.exp_up_svh,
                    moe.exp_dn_trellis, moe.exp_dn_suh, moe.exp_dn_svh,
                    moe.gu_trellis_stride, moe.dn_trellis_stride, moe.w10.gu_halves, moe.w10.dn_halves,
                    moe.sh_gate_proj.w, moe.sh_gate_proj.suh, moe.sh_gate_proj.svh,
                    moe.sh_up_proj.w, moe.sh_up_proj.suh, moe.sh_up_proj.svh,
                    moe.sh_down_proj.w, moe.sh_down_proj.suh, moe.sh_down_proj.svh,
                    moe.w10.sh_gu_halves, moe.w10.sh_dn_halves, sh_w128,
                    static_cast<float *>(y_out), (uint16_t *)comm->peer_recv,
                    comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done,
                    comm->rank, slot_u16, M, D, inter, num_experts, w10, stream)) {
                if (out_rs_pushed != nullptr) *out_rs_pushed = 1;
                return;
            }
            if (sp_fused_router)
                q4_tp2_moe_router_f16_wmma(x_bf16, moe.router257.w, top_ids, top_w, sh_gate_f32, M, D, num_experts, 8u, 8u, stream);
        }
        q4_w10_w4a8_moe_prefill(
            x_bf16, top_ids, top_w, sh_gate_f32, 8u,
            moe.exp_gate_trellis, moe.exp_gate_suh, moe.exp_gate_svh,
            moe.exp_up_trellis, moe.exp_up_suh, moe.exp_up_svh,
            moe.exp_dn_trellis, moe.exp_dn_suh, moe.exp_dn_svh,
            moe.gu_trellis_stride, moe.dn_trellis_stride, moe.w10.gu_halves, moe.w10.dn_halves,
            moe.sh_gate_proj.w, moe.sh_gate_proj.suh, moe.sh_gate_proj.svh,
            moe.sh_up_proj.w, moe.sh_up_proj.suh, moe.sh_up_proj.svh,
            moe.sh_down_proj.w, moe.sh_down_proj.suh, moe.sh_down_proj.svh,
            moe.w10.sh_gu_halves, moe.w10.sh_dn_halves,
            y_out, is_tp2, nullptr, nullptr, nullptr, 0u, 0u,
            M, D, inter, num_experts, w10, stream
        );
        if (sp_active && is_tp2 && comm != nullptr && comm->enabled) {
            const uint32_t half_M = (M + 1u) >> 1u;
            const size_t n = (size_t)half_M * (size_t)D;
            const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
            const size_t peer_off = (size_t)(1u - comm->rank) * n;
            uint32_t blocks = (uint32_t)(((n >> 4u) + 255u) / 256u);
            if (blocks > 32u) blocks = 32u;
            if (blocks == 0u) blocks = 1u;
            q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
                static_cast<const float *>(y_out) + peer_off, (uint16_t *)comm->peer_recv,
                comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done, slot_u16, n
            );
            if (out_rs_pushed != nullptr) *out_rs_pushed = 1;
        }
        return;
    }
    q4_launch_moe_layer(
        moe, pb, w10, x_bf16, router_logits, top_ids, top_w, mid_xh, xh_scratch,
        sh_g_bf16, sh_u_bf16, sh_gate_f32, sh_out_f32, down_tmp_f32, y_out,
        M, D, inter, num_experts, is_tp2, stream
    );
}

/* INT8-g16 BF16-scale P2P push+sync + fused reduce/inject/RMSNorm/INT8-quant kernels. */

__global__ void __launch_bounds__(256) q4_tp2_push_sync_f16_kernel(
    const float *__restrict__ local_in, uint16_t *__restrict__ peer_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    size_t slot_u16, size_t n_elems
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    __syncthreads();
    const uint32_t ep = s_ep;
    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + slot_u16);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    const size_t n16 = n_elems >> 4u, tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    for (size_t i = tid; i < n16; i += stride) {
        typedef float f32x4_nt __attribute__((ext_vector_type(4)));
        const f32x4_nt *sp = reinterpret_cast<const f32x4_nt *>(src + 4u * i);
        const f32x4_nt a = __builtin_nontemporal_load(sp + 0u), b = __builtin_nontemporal_load(sp + 1u);
        const f32x4_nt c = __builtin_nontemporal_load(sp + 2u), d = __builtin_nontemporal_load(sp + 3u);
        float am = fmaxf(fmaxf(fabsf(a[0]), fabsf(a[1])), fmaxf(fabsf(a[2]), fabsf(a[3])));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(b[0]), fabsf(b[1])), fmaxf(fabsf(b[2]), fabsf(b[3]))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(c[0]), fabsf(c[1])), fmaxf(fabsf(c[2]), fabsf(c[3]))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(d[0]), fabsf(d[1])), fmaxf(fabsf(d[2]), fabsf(d[3]))));
        const uint16_t sc_b = q4_f32_to_bf16(am * (1.0f / 127.0f) * 1.004f);
        const float sc_q = q4_bf16_to_f32(sc_b);
        const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
        dst_q[i] = make_uint4(
            q4_tp2_sp_pack4(a[0], a[1], a[2], a[3], inv), q4_tp2_sp_pack4(b[0], b[1], b[2], b[3], inv),
            q4_tp2_sp_pack4(c[0], c[1], c[2], c[3], inv), q4_tp2_sp_pack4(d[0], d[1], d[2], d[3], inv));
        const uint32_t s32 = (uint32_t)sc_b;
        const uint32_t p = s32 | (__shfl_down(s32, 1, 32) << 16u);
        const uint32_t p2 = __shfl_down(p, 2, 32);
        const uint32_t p3 = __shfl_down(p, 4, 32);
        const uint32_t p4 = __shfl_down(p2, 4, 32);
        if ((lane & 7u) == 0u) dst_sc[i >> 3u] = make_uint4(p, p2, p3, p4);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ void __launch_bounds__(256) q4_tp2_rs_hc_norm_inject_ch_kernel(
    const float *__restrict__ local_my_half, const uint16_t *__restrict__ local_recv_base,
    const uint32_t *__restrict__ dev_epoch, uint32_t ep_idx, size_t slot_u16, size_t slot_base_u16,
    uint16_t *__restrict__ h_sp, const uint16_t *__restrict__ inj_sp,
    uint16_t *__restrict__ x_out, int8_t *__restrict__ x_q, float *__restrict__ x_sc,
    const float *__restrict__ scale, uint32_t rank, uint32_t D, float eps
) {
    __shared__ float s_smem[8];
    const uint32_t streams_per_wg = 4u / gridDim.x, s0 = blockIdx.x * streams_per_wg, r = blockIdx.y;
    const uint32_t tid = threadIdx.x, d0 = tid * 8u;
    const bool do_inject = (local_my_half != nullptr);
    float br[8];
    if (do_inject) {
        const uint32_t ep = dev_epoch[ep_idx];
        const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_my_half + (size_t)r * D);
        const float4 la = l_src[tid * 2u], lb = l_src[tid * 2u + 1u];
        const float lv[8] = { la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w };
        const uint8_t *slot_u8 = reinterpret_cast<const uint8_t *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
        const uint16_t *sc_u16 = reinterpret_cast<const uint16_t *>(slot_u8 + slot_u16);
        const size_t elem_off = slot_base_u16 + (size_t)r * D + d0;
        const float sc_p = q4_bf16_to_f32(sc_u16[elem_off >> 4u]);
        const uint2 q2 = *reinterpret_cast<const uint2 *>(slot_u8 + elem_off);
        const int8_t *qb = reinterpret_cast<const int8_t *>(&q2);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float pv = (float)qb[j] * sc_p;
            br[j] = q4_round_bf16((rank == 0u) ? (lv[j] + pv) : (pv + lv[j]));
        }
    }

    for (uint32_t k = 0u; k < streams_per_wg; ++k) {
        const uint32_t s = s0 + k;
        const size_t s_base = (size_t)s * D;
        const size_t base = (size_t)(r * 4u + s) * D;
        const float inj = do_inject ? q4_bf16_to_f32(inj_sp[r * 4u + s]) : 0.0f;
        const uint4 rh = *reinterpret_cast<const uint4 *>(h_sp + base + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        const float4 sc0 = *reinterpret_cast<const float4 *>(scale + s_base + d0);
        const float4 sc1 = *reinterpret_cast<const float4 *>(scale + s_base + d0 + 4u);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };

        float vals[8];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float hv = q4_bf16_to_f32(hp[j]);
            const float v = do_inject ? q4_round_bf16(hv + q4_round_bf16(br[j] * inj)) : hv;
            vals[j] = v;
            sum = fmaf(v, v, sum);
        }
        sum = q4_wave_sum(sum);
        if ((tid & 31u) == 0u) s_smem[tid >> 5u] = sum;
        __syncthreads();
        const float tot = s_smem[0] + s_smem[1] + s_smem[2] + s_smem[3]
                        + s_smem[4] + s_smem[5] + s_smem[6] + s_smem[7];
        const float rinv = rsqrtf(tot / (float)D + eps);
        uint16_t ho[8], xo[8];
        float yf[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ho[j] = q4_f32_to_bf16(vals[j]);
            const float yv = q4_round_bf16((vals[j] * rinv) * sc[j]);
            yf[j] = yv;
            xo[j] = q4_f32_to_bf16(yv);
        }
        if (do_inject) *reinterpret_cast<uint4 *>(h_sp + base + d0) = *reinterpret_cast<const uint4 *>(ho);
        *reinterpret_cast<uint4 *>(x_out + base + d0) = *reinterpret_cast<const uint4 *>(xo);
        if (x_q != nullptr) {
            float amax = fmaxf(fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3]))),
                               fmaxf(fmaxf(fabsf(yf[4]), fabsf(yf[5])), fmaxf(fabsf(yf[6]), fabsf(yf[7]))));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if ((tid & 15u) == 0u) x_sc[(size_t)r * 64u + (size_t)s * 16u + (tid >> 4u)] = amax * (1.0f / 127.0f);
            *reinterpret_cast<uint2 *>(x_q + base + d0) = make_uint2(
                q4_tp2_sp_pack4(yf[0], yf[1], yf[2], yf[3], inv),
                q4_tp2_sp_pack4(yf[4], yf[5], yf[6], yf[7], inv)
            );
        }
        if (k + 1u < streams_per_wg) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) q4_tp2_push_sync_u16_kernel(
    const uint16_t *__restrict__ local_src, uint16_t *__restrict__ peer_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    size_t slot_u16, size_t n_elems
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    __syncthreads();
    const uint32_t ep = s_ep;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(local_src);
    const size_t n8 = n_elems >> 3u, tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ void __launch_bounds__(256) q4_tp2_copy_u16_ch_kernel(
    const uint16_t *__restrict__ local_recv_base, uint16_t *__restrict__ local_dst,
    const uint32_t *__restrict__ dev_epoch, size_t slot_u16, size_t n_elems
) {
    const uint32_t ep = dev_epoch[0];
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(local_dst);
    const size_t n8 = n_elems >> 3u, tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) dst[i] = src[i];
}

static inline void q4_tp2_ar_hc_norm_inject_bf16(
    const Q4Tp2Comm *comm, const float *local_in, uint16_t *h, const uint16_t *inject,
    uint16_t *x_out, const float *scale, uint32_t M, uint32_t D, float eps, hipStream_t stream
) {
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    const size_t n = (size_t)M * (size_t)D;
    uint32_t blocks = (uint32_t)(((n >> 4u) + 255u) / 256u);
    const uint32_t max_blk = (M <= 64u) ? 16u : 32u;
    if (blocks > max_blk) blocks = max_blk;
    if (blocks == 0u) blocks = 1u;
    q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
        local_in, (uint16_t *)comm->peer_recv, comm->peer_flag, comm->local_flag,
        comm->dev_epoch, comm->dev_block_done, slot_u16, n
    );
    const uint32_t gx = (M >= 64u) ? 1u : ((M >= 32u) ? 2u : 4u);
    q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(gx, M), 256u, 0, stream>>>(
        local_in, (const uint16_t *)comm->local_recv, comm->dev_epoch, 0u, slot_u16, 0u,
        h, inject, x_out, nullptr, nullptr, scale, comm->rank, D, eps
    );
}

static inline void q4_tp2_rs_hc_norm_inject_bf16(
    const Q4Tp2Comm *comm, const float *local_full_f32, uint16_t *h_sp, const uint16_t *inj_sp,
    uint16_t *x_out, const float *scale, uint32_t half_M, uint32_t D, float eps,
    int rs_already_pushed, hipStream_t stream, int8_t *x_q = nullptr, float *x_sc = nullptr
) {
    const size_t n = (size_t)half_M * (size_t)D;
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    const size_t my_off = (size_t)comm->rank * n;
    const size_t peer_off = (size_t)(1u - comm->rank) * n;
    if (!rs_already_pushed) {
        uint32_t blocks = (uint32_t)(((n >> 4u) + 255u) / 256u);
        const uint32_t max_blk = (half_M <= 128u) ? 32u : 64u;
        if (blocks > max_blk) blocks = max_blk;
        if (blocks == 0u) blocks = 1u;
        q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
            local_full_f32 + peer_off, (uint16_t *)comm->peer_recv, comm->peer_flag,
            comm->local_flag, comm->dev_epoch, comm->dev_block_done, slot_u16, n
        );
    }
    const uint32_t gx = (half_M >= 64u) ? 1u : ((half_M >= 32u) ? 2u : 4u);
    q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(gx, half_M), 256u, 0, stream>>>(
        local_full_f32 + my_off, (const uint16_t *)comm->local_recv, comm->dev_epoch, 0u, slot_u16, 0u,
        h_sp, inj_sp, x_out, x_q, x_sc, scale, comm->rank, D, eps
    );
}

static inline void q4_tp2_allgather_bf16(
    const Q4Tp2Comm *comm, uint16_t *buf_bf16, uint32_t half_M, uint32_t D, hipStream_t stream
) {
    const size_t n = (size_t)half_M * (size_t)D;
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    const size_t my_off = (size_t)comm->rank * n;
    const size_t peer_off = (size_t)(1u - comm->rank) * n;
    uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
    const uint32_t max_blk = (half_M <= 128u) ? 32u : 64u;
    if (blocks > max_blk) blocks = max_blk;
    q4_tp2_push_sync_u16_kernel<<<blocks, 256u, 0, stream>>>(
        buf_bf16 + my_off, (uint16_t *)comm->peer_recv, comm->peer_flag, comm->local_flag,
        comm->dev_epoch, comm->dev_block_done, slot_u16, n
    );
    q4_tp2_copy_u16_ch_kernel<<<blocks, 256u, 0, stream>>>(
        (const uint16_t *)comm->local_recv, buf_bf16 + peer_off, comm->dev_epoch, slot_u16, n
    );
}

/*
 * Single-stream zero-copy Sequence-Parallel Prefill HC:
 *   - 3 launches on MoE->AHC (RS already fused into MoE combine!), 4 launches on Attn->MHC
 *   - Zero hipEvents, zero extra AG copy, L2-cached HC weights, dual-write local+peer mixed!
 */
static inline void q4_tp2_sp_hc_fused(
    const Q4Tp2Comm *comm, const float *local_full_f32, const Q4W10HcWeights *w,
    const float *hc_norm, uint16_t *h_sp, uint16_t *inj_in, uint16_t *inj_out,
    uint16_t *x_norm, uint16_t *hc_act, uint16_t *local_mixed_dst, uint16_t *peer_mixed_dst,
    uint32_t half_M, uint32_t D, float eps, int has_pending_ar, int rs_already_pushed,
    int do_ag, Q4W10Scratch *sc, hipStream_t stream
) {
    const size_t my_r0 = (size_t)comm->rank * half_M;
    const size_t q_bytes = ((size_t)half_M * 8192u + 255u) & ~size_t(255u);
    int8_t *x_q = reinterpret_cast<int8_t *>(sc->arena);
    float *x_sc = reinterpret_cast<float *>(sc->arena + q_bytes);
    if (has_pending_ar) {
        q4_tp2_rs_hc_norm_inject_bf16(
            comm, local_full_f32, h_sp, inj_in, x_norm, hc_norm,
            half_M, D, eps, rs_already_pushed, stream, x_q, x_sc
        );
    } else {
        const uint32_t gx = (half_M >= 64u) ? 1u : ((half_M >= 32u) ? 2u : 4u);
        q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(gx, half_M), 256u, 0, stream>>>(
            nullptr, nullptr, nullptr, 0u, 0u, 0u, h_sp, nullptr,
            x_norm, x_q, x_sc, hc_norm, comm->rank, D, eps
        );
    }
    q4_tp2_hc_gates_mix_ag_prefill(
        x_norm, x_q, x_sc, w, hc_act, inj_out,
        local_mixed_dst + my_r0 * D,
        do_ag ? (peer_mixed_dst + my_r0 * D) : nullptr,
        comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done,
        half_M, stream
    );
}

#endif /* Q4_ENABLE_TP2 */

#endif /* Q4_TP2_SP_HPP */
