/*
 * q4_tp2_sp.hpp — TP=2 FP16-wire Fused Multi-Row AR+HC (M=2..64) and Single-Stream
 * Zero-Copy Sequence-Parallel Prefill RS+HC+AG over coherent finegrained HIP P2P IPC.
 */
#ifndef Q4_TP2_SP_HPP
#define Q4_TP2_SP_HPP

#include "q4_tp2_comm.hpp"

#ifdef Q4_ENABLE_TP2

void q4_tp2_bcast_bf16_large(
    const uint16_t *src_bf16, uint16_t *dst_bf16,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, size_t n_u16, hipStream_t stream
);

void q4_tp2_hc_gates_mix_ag_prefill(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out,
    uint16_t *local_mixed, uint16_t *peer_mixed,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rows, hipStream_t stream
);

void q4_tp2_hc_ar_norm_gates_mix_m1(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, hipStream_t stream
);

void q4_tp2_hc_ar_norm_gates_mix_m16(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
);

void q4_tp2_hc_ar_norm_gates_mix_m64(
    const void *h_in, const float *local_branch_f32, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, hipStream_t stream
);

int q4_tp2_head2b_exact_greedy(
    const Q4W10Head2b *h2b, const void *trellis, const void *svh, uint32_t halves,
    const void *x_bf16, uint32_t rows, uint32_t vocab_start,
    uint32_t *d_out_tokens, float *d_out_max, Q4W10Scratch *sc, hipStream_t stream
);

void q4_tp2_fast_logits_topk(
    const float *logits, float *part_max, uint32_t *part_idx, double *part_sum,
    uint32_t *out_tok, float *out_max, float *out_lse,
    uint32_t *out_ids, float *out_vals,
    uint32_t rows, uint32_t vocab_local, uint32_t vocab_offset, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
);

int q4_tp2_head2b_topk16(
    const Q4W10Head2b *h2b, const void *x_bf16, uint32_t rows, uint32_t vocab_start,
    uint32_t top_k, float *d_out_max, uint32_t *d_out_top_ids, float *d_out_top_vals,
    Q4W10Scratch *sc, hipStream_t stream
);

int q4_tp2_w4a8_dense_m64_sk(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
);

void q4_tp2_dense_f16_wmma(
    const uint16_t *x_bf16, const uint16_t *w_f16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
);

void q4_tp2_gdn_gnorm_out(
    const float *y_f32, const float *norm_w, const uint16_t *z_bf16, uint16_t *out_bf16,
    uint32_t total_heads, uint32_t use_silu, float eps, hipStream_t stream
);

int q4_tp2_w10_w4a8_moe_prefill_sp_rs(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    float *local_out_f32, uint16_t *peer_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream
);

/* TP=2 dense EXL3 dispatch: mm16 (M<=16), Split-K BM=32/64 W4A8 (M=17..64), ptw1/W4A8 (M>64). */
template <int OUT_F32>
static inline int q4_tp2_try_dense_exl3(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *outs,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = ps[0]->K, kb = ps[0]->k_bits;
    if (ps[0]->kind != Q4_PROJ_EXL3 || (K & 127u) != 0u) return 0;
    const void *t_ptrs[4], *suh_ptrs[4], *svh_ptrs[4];
    void *y_ptrs[4];
    uint32_t ns[4];
    int y_f32[4];
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->kind != Q4_PROJ_EXL3 || ps[i]->K != K || ps[i]->k_bits != kb || (ps[i]->N & 127u) != 0u)
            return 0;
        t_ptrs[i] = ps[i]->w; suh_ptrs[i] = ps[i]->suh; svh_ptrs[i] = ps[i]->svh;
        y_ptrs[i] = outs[i]; ns[i] = ps[i]->N; y_f32[i] = OUT_F32;
    }
    if (M <= 16u) {
        return q4_w10_mm16_dense(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                 y_ptrs, ns, OUT_F32, kb * 2u, M, K, sc, stream);
    }
    if (M <= 255u) {
        if (q4_tp2_w4a8_dense_m64_sk(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                     y_ptrs, ns, y_f32, kb * 2u, M, K, sc, stream))
            return 1;
    }
    return q4_w10_w4a8_dense_group(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                   y_ptrs, ns, y_f32, kb * 2u, M, K, sc, stream);
}

/* TP=2 MoE dispatch: fast LDS F16 router257, 3-launch verify up to M=64, fused SP-RS prefill! */
static inline void q4_tp2_launch_moe_layer(
    const Q4DevMoe &moe, const Q4MoePrefillBufs &pb, Q4W10Scratch *w10,
    const uint16_t *x_bf16, float *router_logits, uint32_t *top_ids, float *top_w,
    _Float16 *mid_xh, _Float16 *xh_scratch, uint16_t *sh_g_bf16, uint16_t *sh_u_bf16,
    float *sh_gate_f32, float *sh_out_f32, float *down_tmp_f32, void *y_out,
    uint32_t M, uint32_t D, uint32_t inter, uint32_t num_experts,
    int is_tp2, int sp_active, const Q4Tp2Comm *comm, int *out_rs_pushed, hipStream_t stream
) {
    if (out_rs_pushed != nullptr) *out_rs_pushed = 0;
    if (moe.w10.ready && w10 != nullptr && w10->arena != nullptr && y_out != nullptr
        && (inter & 255u) == 0u && num_experts == 256u && moe.router257.w != nullptr) {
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
            return;
        }
        if (M <= 64u) {
            q4_w10_moe_decode_verify(router_logits, x_bf16, &moe.w10, y_out, is_tp2, M, D, num_experts, 8u, w10, stream);
            return;
        }
        q4_router_topk8_kernel<2><<<M, 32, 0, stream>>>(
            router_logits, top_ids, top_w, M, num_experts, sh_gate_f32
        );
        if (sp_active && is_tp2 && comm != nullptr && comm->enabled && (D % 1024u) == 0u) {
            const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
            if (q4_tp2_w10_w4a8_moe_prefill_sp_rs(
                    x_bf16, top_ids, top_w, sh_gate_f32,
                    moe.exp_gate_trellis, moe.exp_gate_suh, moe.exp_gate_svh,
                    moe.exp_up_trellis, moe.exp_up_suh, moe.exp_up_svh,
                    moe.exp_dn_trellis, moe.exp_dn_suh, moe.exp_dn_svh,
                    moe.gu_trellis_stride, moe.dn_trellis_stride, moe.w10.gu_halves, moe.w10.dn_halves,
                    moe.sh_gate_proj.w, moe.sh_gate_proj.suh, moe.sh_gate_proj.svh,
                    moe.sh_up_proj.w, moe.sh_up_proj.suh, moe.sh_up_proj.svh,
                    moe.sh_down_proj.w, moe.sh_down_proj.suh, moe.sh_down_proj.svh,
                    moe.w10.sh_gu_halves, moe.w10.sh_dn_halves,
                    static_cast<float *>(y_out), (uint16_t *)comm->peer_recv,
                    comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done,
                    comm->rank, slot_u16, M, D, inter, num_experts, w10, stream)) {
                if (out_rs_pushed != nullptr) *out_rs_pushed = 1;
                return;
            }
        }
        q4_w10_w4a8_moe_prefill(
            x_bf16, top_ids, top_w, sh_gate_f32,
            moe.exp_gate_trellis, moe.exp_gate_suh, moe.exp_gate_svh,
            moe.exp_up_trellis, moe.exp_up_suh, moe.exp_up_svh,
            moe.exp_dn_trellis, moe.exp_dn_suh, moe.exp_dn_svh,
            moe.gu_trellis_stride, moe.dn_trellis_stride, moe.w10.gu_halves, moe.w10.dn_halves,
            moe.sh_gate_proj.w, moe.sh_gate_proj.suh, moe.sh_gate_proj.svh,
            moe.sh_up_proj.w, moe.sh_up_proj.suh, moe.sh_up_proj.svh,
            moe.sh_down_proj.w, moe.sh_down_proj.suh, moe.sh_down_proj.svh,
            moe.w10.sh_gu_halves, moe.w10.sh_dn_halves,
            y_out, is_tp2, M, D, inter, num_experts, w10, stream
        );
        return;
    }
    q4_launch_moe_layer(
        moe, pb, w10, x_bf16, router_logits, top_ids, top_w, mid_xh, xh_scratch,
        sh_g_bf16, sh_u_bf16, sh_gate_f32, sh_out_f32, down_tmp_f32, y_out,
        M, D, inter, num_experts, is_tp2, stream
    );
}

/* Single-launch broadcast-flag FP16-wire fused P2P AR + HC norm/inject for M=2..128 (<=128 WGs). */
__global__ void __launch_bounds__(256, 2) q4_tp2_ar_hc_fused_small_kernel(
    const float    *__restrict__ local_in,
    uint16_t       *__restrict__ peer_recv_base,
    const uint16_t *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t       *__restrict__ dev_block_done,
    uint16_t       *__restrict__ h_sp,
    const uint16_t *__restrict__ inj_sp,
    uint16_t       *__restrict__ x_out,
    const float    *__restrict__ scale,
    uint32_t        rank,
    size_t          slot_u16,
    uint32_t        M,
    uint32_t        D,
    float           eps
) {
    __shared__ uint32_t s_ep;
    __shared__ float    s_smem[8];
    const uint32_t streams_per_wg = 4u / gridDim.x;
    const uint32_t s0 = blockIdx.x * streams_per_wg;
    const uint32_t r = blockIdx.y; /* 0..M-1 */
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = tid * 8u;

    if (tid == 0u) s_ep = __scoped_atomic_load_n(dev_epoch + 34u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_in + (size_t)r * D);
    const uint4 lf_u4 = q4_pack_f32x8_to_f16_u4(l_src[tid * 2u], l_src[tid * 2u + 1u]);
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16 + (slot_u16 - 262144u);

    int is_leader = 0;
    if (blockIdx.x == 0u) {
        reinterpret_cast<uint4 *>(peer_recv_base + off + (size_t)r * D)[tid] = lf_u4;
        __threadfence_system();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t prev = __scoped_atomic_fetch_add(dev_block_done, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == M - 1u) {
                __scoped_atomic_store_n(dev_block_done, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(peer_flag + 32u, ep, __ATOMIC_RELEASE);
                is_leader = 1;
            }
        }
    }

    /* Overlap first stream's h_sp, inj_sp, and scale HBM fetches with PCIe RTT! */
    const size_t s_base0 = (size_t)s0 * D;
    const size_t base0 = (size_t)(r * 4u + s0) * D;
    const float inj0 = q4_bf16_to_f32(inj_sp[r * 4u + s0]);
    const uint4 rh0 = *reinterpret_cast<const uint4 *>(h_sp + base0 + d0);
    const float4 sc0_a = *reinterpret_cast<const float4 *>(scale + s_base0 + d0);
    const float4 sc0_b = *reinterpret_cast<const float4 *>(scale + s_base0 + d0 + 4u);

    if (tid == 0u) {
        if (is_leader) {
            while (__atomic_load_n(local_flag + 32u, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
            __scoped_atomic_store_n(dev_epoch + 35u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(dev_epoch + 35u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < ep) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
    }
    __syncthreads();

    float lv[8], pv[8], br[8];
    q4_unpack_f16_u4(lf_u4, lv);
    q4_unpack_f16_u4(reinterpret_cast<const uint4 *>(local_recv_base + off + (size_t)r * D)[tid], pv);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j)
        br[j] = q4_round_bf16((rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));

    for (uint32_t k = 0u; k < streams_per_wg; ++k) {
        const uint32_t s = s0 + k;
        const size_t s_base = (size_t)s * D;
        const size_t base = (size_t)(r * 4u + s) * D;
        const float inj = (k == 0u) ? inj0 : q4_bf16_to_f32(inj_sp[r * 4u + s]);
        const uint4 rh = (k == 0u) ? rh0 : *reinterpret_cast<const uint4 *>(h_sp + base + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        const float4 sc0 = (k == 0u) ? sc0_a : *reinterpret_cast<const float4 *>(scale + s_base + d0);
        const float4 sc1 = (k == 0u) ? sc0_b : *reinterpret_cast<const float4 *>(scale + s_base + d0 + 4u);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };

        float vals[8];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float v = q4_round_bf16(q4_bf16_to_f32(hp[j]) + q4_round_bf16(br[j] * inj));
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
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ho[j] = q4_f32_to_bf16(vals[j]);
            xo[j] = q4_f32_to_bf16((vals[j] * rinv) * sc[j]);
        }
        *reinterpret_cast<uint4 *>(h_sp + base + d0) = *reinterpret_cast<const uint4 *>(ho);
        *reinterpret_cast<uint4 *>(x_out + base + d0) = *reinterpret_cast<const uint4 *>(xo);
        if (k + 1u < streams_per_wg) __syncthreads();
    }

    __syncthreads();
    if (tid == 0u) {
        const uint32_t done = __scoped_atomic_fetch_add(dev_block_done + 1u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (done == gridDim.x * M - 1u) {
            __scoped_atomic_store_n(dev_block_done + 1u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch + 34u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
}

/* Single-launch 32-WG FP16-wire P2P push + last-WG release/acquire barrier (channel 0). */
__global__ void __launch_bounds__(256) q4_tp2_push_sync_f16_kernel(
    const float *__restrict__ local_in,
    uint16_t    *__restrict__ peer_recv_base,
    uint32_t    *__restrict__ peer_flag,
    uint32_t    *__restrict__ local_flag,
    uint32_t    *__restrict__ dev_epoch,
    uint32_t    *__restrict__ dev_block_done,
    size_t       slot_u16,
    size_t       n_elems
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    const size_t n8 = n_elems >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) {
        dst[i] = q4_pack_f32x8_to_f16_u4(src[2u * i], src[2u * i + 1u]);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ void __launch_bounds__(256) q4_tp2_rs_hc_norm_inject_ch_kernel(
    const float    *__restrict__ local_my_half,
    const uint16_t *__restrict__ local_recv_base,
    const uint32_t *__restrict__ dev_epoch,
    uint32_t        ep_idx,
    size_t          slot_u16,
    size_t          slot_base_u16,
    uint16_t       *__restrict__ h_sp,
    const uint16_t *__restrict__ inj_sp,
    uint16_t       *__restrict__ x_out,
    const float    *__restrict__ scale,
    uint32_t        rank,
    uint32_t        D,
    float           eps
) {
    __shared__ float s_smem[8];
    const uint32_t ep = dev_epoch[ep_idx];
    const size_t off = (size_t)(ep & 1u) * slot_u16 + slot_base_u16;
    const uint32_t streams_per_wg = 4u / gridDim.x;
    const uint32_t s0 = blockIdx.x * streams_per_wg;
    const uint32_t r = blockIdx.y; /* 0..rows-1 */
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = tid * 8u;

    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_my_half + (size_t)r * D);
    float lv[8], pv[8], br[8];
    q4_unpack_f16_u4(q4_pack_f32x8_to_f16_u4(l_src[tid * 2u], l_src[tid * 2u + 1u]), lv);
    q4_unpack_f16_u4(reinterpret_cast<const uint4 *>(local_recv_base + off + (size_t)r * D)[tid], pv);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j)
        br[j] = q4_round_bf16((rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));

    for (uint32_t k = 0u; k < streams_per_wg; ++k) {
        const uint32_t s = s0 + k;
        const size_t s_base = (size_t)s * D;
        const size_t base = (size_t)(r * 4u + s) * D;
        const float inj = q4_bf16_to_f32(inj_sp[r * 4u + s]);
        const uint4 rh = *reinterpret_cast<const uint4 *>(h_sp + base + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        const float4 sc0 = *reinterpret_cast<const float4 *>(scale + s_base + d0);
        const float4 sc1 = *reinterpret_cast<const float4 *>(scale + s_base + d0 + 4u);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };

        float vals[8];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float v = q4_round_bf16(q4_bf16_to_f32(hp[j]) + q4_round_bf16(br[j] * inj));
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
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ho[j] = q4_f32_to_bf16(vals[j]);
            xo[j] = q4_f32_to_bf16((vals[j] * rinv) * sc[j]);
        }
        *reinterpret_cast<uint4 *>(h_sp + base + d0) = *reinterpret_cast<const uint4 *>(ho);
        *reinterpret_cast<uint4 *>(x_out + base + d0) = *reinterpret_cast<const uint4 *>(xo);
        if (k + 1u < streams_per_wg) __syncthreads();
    }
}

__global__ void __launch_bounds__(256) q4_tp2_push_sync_u16_kernel(
    const uint16_t *__restrict__ local_src,
    uint16_t       *__restrict__ peer_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t       *__restrict__ dev_block_done,
    size_t          slot_u16,
    size_t          n_elems
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(local_src);
    const size_t n8 = n_elems >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
}

__global__ void __launch_bounds__(256) q4_tp2_copy_u16_ch_kernel(
    const uint16_t *__restrict__ local_recv_base,
    uint16_t       *__restrict__ local_dst,
    const uint32_t *__restrict__ dev_epoch,
    size_t          slot_u16,
    size_t          n_elems
) {
    const uint32_t ep = dev_epoch[0];
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(local_dst);
    const size_t n8 = n_elems >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) dst[i] = src[i];
}

static inline void q4_tp2_ar_hc_norm_inject_bf16(
    const Q4Tp2Comm *comm, const float *local_in, uint16_t *h, const uint16_t *inject,
    uint16_t *x_out, const float *scale, uint32_t M, uint32_t D, float eps, hipStream_t stream
) {
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    if (M >= 2u && M <= 16u && slot_u16 >= 262144u) {
        q4_tp2_ar_hc_fused_small_kernel<<<dim3(4u, M), 256u, 0, stream>>>(
            local_in, (uint16_t *)comm->peer_recv, (const uint16_t *)comm->local_recv,
            comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done,
            h, inject, x_out, scale, comm->rank, slot_u16, M, D, eps
        );
        return;
    }
    const size_t n = (size_t)M * (size_t)D;
    uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
    const uint32_t max_blk = (M <= 64u) ? 16u : 32u;
    if (blocks > max_blk) blocks = max_blk;
    q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
        local_in, (uint16_t *)comm->peer_recv, comm->peer_flag, comm->local_flag,
        comm->dev_epoch, comm->dev_block_done, slot_u16, n
    );
    const uint32_t gx = (M >= 64u) ? 1u : ((M >= 32u) ? 2u : 4u);
    q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(gx, M), 256u, 0, stream>>>(
        local_in, (const uint16_t *)comm->local_recv, comm->dev_epoch, 0u, slot_u16, 0u,
        h, inject, x_out, scale, comm->rank, D, eps
    );
}

static inline void q4_tp2_rs_hc_norm_inject_bf16(
    const Q4Tp2Comm *comm, const float *local_full_f32, uint16_t *h_sp, const uint16_t *inj_sp,
    uint16_t *x_out, const float *scale, uint32_t half_M, uint32_t D, float eps,
    int rs_already_pushed, hipStream_t stream
) {
    const size_t n = (size_t)half_M * (size_t)D;
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    const size_t my_off = (size_t)comm->rank * n;
    const size_t peer_off = (size_t)(1u - comm->rank) * n;
    if (!rs_already_pushed) {
        uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
        if (blocks > 32u) blocks = 32u;
        q4_tp2_push_sync_f16_kernel<<<blocks, 256u, 0, stream>>>(
            local_full_f32 + peer_off, (uint16_t *)comm->peer_recv, comm->peer_flag,
            comm->local_flag, comm->dev_epoch, comm->dev_block_done, slot_u16, n
        );
    }
    const uint32_t gx = (half_M >= 64u) ? 1u : ((half_M >= 32u) ? 2u : 4u);
    q4_tp2_rs_hc_norm_inject_ch_kernel<<<dim3(gx, half_M), 256u, 0, stream>>>(
        local_full_f32 + my_off, (const uint16_t *)comm->local_recv, comm->dev_epoch, 0u, slot_u16, 0u,
        h_sp, inj_sp, x_out, scale, comm->rank, D, eps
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
    if (blocks > 32u) blocks = 32u;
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
    int do_ag, hipStream_t stream
) {
    const size_t my_r0 = (size_t)comm->rank * half_M;
    if (has_pending_ar) {
        q4_tp2_rs_hc_norm_inject_bf16(
            comm, local_full_f32, h_sp, inj_in, x_norm, hc_norm,
            half_M, D, eps, rs_already_pushed, stream
        );
    } else {
        q4_hc_norm_inject_kernel<0><<<dim3(4u, half_M), 256u, 0, stream>>>(
            h_sp, nullptr, nullptr, x_norm, hc_norm, 4u, D, eps
        );
    }
    q4_tp2_hc_gates_mix_ag_prefill(
        x_norm, w, hc_act, inj_out,
        local_mixed_dst + my_r0 * D,
        do_ag ? (peer_mixed_dst + my_r0 * D) : nullptr,
        comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->dev_block_done,
        half_M, stream
    );
}

#endif /* Q4_ENABLE_TP2 */

#endif /* Q4_TP2_SP_HPP */
