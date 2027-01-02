/*
 * q4_tp2_ple_sp.hpp — Sequence-Parallel Planar-H PLE Gate + 9-Row Bidirectional Halo Swap
 * + Zero-Copy Causal Dilated Conv with In-Place Planar H & rinv Refresh.
 * Included by q4_tp2_w10_hc_sp.hip after q4_tp2_hc_planar.hpp.
 */
#ifndef Q4_TP2_PLE_SP_HPP
#define Q4_TP2_PLE_SP_HPP

namespace {

static __device__ __forceinline__ float q4_ple_sp_block_sum(float v, float *smem) {
    v = q4_hcp_wave_sum(v);
    if ((threadIdx.x & 31u) == 0u) smem[threadIdx.x >> 5u] = v;
    __syncthreads();
    const float tot = (smem[0] + smem[1] + smem[2] + smem[3])
                    + (smem[4] + smem[5] + smem[6] + smem[7]);
    __syncthreads();
    return tot;
}

/* Vectorized Planar-H PLE Gate on half_M rows (reuses precomputed rinv[r, s]!). */
__global__ void __launch_bounds__(256) q4_tp2_ple_gate_planar_k(
    const uint16_t *__restrict__ kv,          /* [half_M, 5 * 2048] BF16 */
    const uint16_t *__restrict__ h_planar,    /* [4, half_M, 2176] BF16 */
    const float    *__restrict__ rinv,        /* [half_M, 4] F32 */
    const float    *__restrict__ key_scale,   /* [4 * 2048] F32 */
    const float    *__restrict__ query_scale, /* [4 * 2048] F32 */
    const float    *__restrict__ conv_scale,  /* [4 * 2048] F32 */
    uint16_t       *__restrict__ gated,       /* [half_M, 4 * 2048] BF16 */
    uint16_t       *__restrict__ normed,      /* [half_M, 4 * 2048] BF16 */
    long long                    h_ss,
    float                        eps
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float smem[8];
    const uint32_t s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, d0 = tid * 8u;
    const size_t wide = 8192u;
    const size_t krow = (size_t)r * 10240u;
    const size_t s_off = (size_t)s * 2048u + d0;

    const uint4 rk_u = *reinterpret_cast<const uint4 *>(kv + krow + s_off);
    const uint4 rq_u = *reinterpret_cast<const uint4 *>(
        h_planar + (size_t)s * (size_t)h_ss + (size_t)r * Q4_TP2_HCP_RS + d0);
    const uint4 rv_u = *reinterpret_cast<const uint4 *>(kv + krow + wide + d0);
    const uint16_t *kp = reinterpret_cast<const uint16_t *>(&rk_u);
    const uint16_t *qp = reinterpret_cast<const uint16_t *>(&rq_u);
    const uint16_t *vp = reinterpret_cast<const uint16_t *>(&rv_u);

    float k[8], q[8], v[8], sk = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        k[j] = bf16_to_float(kp[j]);
        q[j] = bf16_to_float(qp[j]);
        v[j] = bf16_to_float(vp[j]);
        sk = fmaf(k[j], k[j], sk);
    }
    const float rk = rsqrtf(q4_ple_sp_block_sum(sk, smem) * (1.0f / 2048.0f) + eps);
    const float rq = rinv[(size_t)r * 4u + s];

    const float4 ks0 = *reinterpret_cast<const float4 *>(key_scale + s_off);
    const float4 ks1 = *reinterpret_cast<const float4 *>(key_scale + s_off + 4u);
    const float4 qs0 = *reinterpret_cast<const float4 *>(query_scale + s_off);
    const float4 qs1 = *reinterpret_cast<const float4 *>(query_scale + s_off + 4u);
    const float ks[8] = { ks0.x, ks0.y, ks0.z, ks0.w, ks1.x, ks1.y, ks1.z, ks1.w };
    const float qs[8] = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };

    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float kn = (k[j] * rk) * ks[j];
        const float qn = (q[j] * rq) * qs[j];
        dot = fmaf(kn, qn, dot);
    }
    dot = q4_ple_sp_block_sum(dot, smem);
    const float g1 = dot / sqrtf(2048.0f);
    const float root = sqrtf(fmaxf(fabsf(g1), 1e-6f));
    const float g2 = (g1 < 0.0f) ? -root : ((g1 > 0.0f) ? root : 0.0f);
    const float gate = 1.0f / (1.0f + expf(-g2));

    float sc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = gate * v[j];
        sc = fmaf(v[j], v[j], sc);
    }
    const float rc = rsqrtf(q4_ple_sp_block_sum(sc, smem) * (1.0f / 2048.0f) + eps);
    const float4 cs0 = *reinterpret_cast<const float4 *>(conv_scale + s_off);
    const float4 cs1 = *reinterpret_cast<const float4 *>(conv_scale + s_off + 4u);
    const float cs[8] = { cs0.x, cs0.y, cs0.z, cs0.w, cs1.x, cs1.y, cs1.z, cs1.w };

    uint16_t go[8], no[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        go[j] = float_to_bf16(v[j]);
        no[j] = float_to_bf16((v[j] * rc) * cs[j]);
    }
    const size_t at = (size_t)r * wide + s_off;
    *reinterpret_cast<uint4 *>(gated + at) = *reinterpret_cast<const uint4 *>(go);
    *reinterpret_cast<uint4 *>(normed + at) = *reinterpret_cast<const uint4 *>(no);
#else
    (void)kv; (void)h_planar; (void)rinv; (void)key_scale; (void)query_scale;
    (void)conv_scale; (void)gated; (void)normed; (void)h_ss; (void)eps; __builtin_trap();
#endif
}

/* Single-block bidirectional 9-row (144 KiB) PLE halo swap over P2P peer_recv. */
__global__ void __launch_bounds__(256) q4_tp2_ple_halo_swap_k(
    const uint16_t *__restrict__ src_last9,
    uint16_t       *__restrict__ peer_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    size_t                       slot_u16
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
        __scoped_atomic_store_n(dev_epoch, s_ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(src_last9);
    constexpr size_t n8 = (9u * 8192u) >> 3u;
    for (size_t i = threadIdx.x; i < n8; i += 256u) dst[i] = src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
    }
}

/* Zero-copy causal dilated PLE conv -> in-place planar H + refreshed rinv[half_M, 4]. */
__global__ void __launch_bounds__(256) q4_tp2_ple_conv_planar_rinv_k(
    const uint16_t *__restrict__ tail_rank0,      /* sl->ple_tail [9, 8192] */
    const uint16_t *__restrict__ local_recv_base, /* Rank 1 reads Rank 0's last 9 rows */
    const uint32_t *__restrict__ dev_epoch,
    size_t                       slot_u16,
    uint32_t                     rank,
    const uint16_t *__restrict__ normed,          /* [half_M, 8192] BF16 */
    const float    *__restrict__ conv_w,          /* [8192, 4] F32 */
    const uint16_t *__restrict__ gated,           /* [half_M, 8192] BF16 */
    uint16_t       *__restrict__ h_planar,        /* [4, half_M, 2176] BF16 (in-place) */
    float          *__restrict__ rinv,            /* [half_M, 4] F32 */
    long long                    h_ss,
    float                        eps
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float smem[8];
    const uint32_t s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, d0 = tid * 8u;
    const size_t wide = 8192u, s_off = (size_t)s * 2048u + d0;
    const uint16_t *tail_p = (rank == 0u)
        ? tail_rank0
        : (local_recv_base + (size_t)(dev_epoch[0] & 1u) * slot_u16);

    typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));
    u32x4_nt c_u[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int sr = (int)r - 9 + t * 3;
        const uint16_t *src = (sr < 0)
            ? (tail_p + (size_t)(sr + 9) * wide + s_off)
            : (normed + (size_t)sr * wide + s_off);
        c_u[t] = (sr < 0 && rank != 0u)
            ? __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt *>(src))
            : *reinterpret_cast<const u32x4_nt *>(src);
    }
    const uint4 g_u = *reinterpret_cast<const uint4 *>(gated + (size_t)r * wide + s_off);
    uint16_t *hp_row = h_planar + (size_t)s * (size_t)h_ss + (size_t)r * Q4_TP2_HCP_RS + d0;
    const uint4 h_u = *reinterpret_cast<const uint4 *>(hp_row);
    const uint16_t *gp = reinterpret_cast<const uint16_t *>(&g_u);
    const uint16_t *hp = reinterpret_cast<const uint16_t *>(&h_u);
    const float4 *cwp = reinterpret_cast<const float4 *>(conv_w) + s_off;

    uint16_t ho[8];
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float4 w = cwp[j];
        const float c0 = bf16_to_float(reinterpret_cast<const uint16_t *>(&c_u[0])[j]);
        const float c1 = bf16_to_float(reinterpret_cast<const uint16_t *>(&c_u[1])[j]);
        const float c2 = bf16_to_float(reinterpret_cast<const uint16_t *>(&c_u[2])[j]);
        const float c3 = bf16_to_float(reinterpret_cast<const uint16_t *>(&c_u[3])[j]);
        const float acc = fmaf(c3, w.w, fmaf(c2, w.z, fmaf(c1, w.y, c0 * w.x)));
        const float silu_v = acc / (1.0f + expf(-acc));
        const float res = bf16_to_float(gp[j]) + silu_v;
        const float h_new = bf16_to_float(hp[j]) + res;
        ho[j] = float_to_bf16(h_new);
        sum = fmaf(h_new, h_new, sum);
    }
    *reinterpret_cast<uint4 *>(hp_row) = *reinterpret_cast<const uint4 *>(ho);
    sum = q4_hcp_wave_sum(sum);
    if ((tid & 31u) == 0u) smem[tid >> 5u] = sum;
    __syncthreads();
    if (tid == 0u) {
        const float tot = (smem[0] + smem[1] + smem[2] + smem[3])
                        + (smem[4] + smem[5] + smem[6] + smem[7]);
        rinv[(size_t)r * 4u + s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
#else
    (void)tail_rank0; (void)local_recv_base; (void)dev_epoch; (void)slot_u16; (void)rank;
    (void)normed; (void)conv_w; (void)gated; (void)h_planar; (void)rinv; (void)h_ss; (void)eps;
    __builtin_trap();
#endif
}

/* Rank 0 copies Rank 1's last 9 rows from local_recv into sl->ple_tail (144 KiB). */
__global__ void __launch_bounds__(256) q4_tp2_ple_copy_tail_from_recv_k(
    const uint16_t *__restrict__ local_recv_base,
    uint16_t       *__restrict__ ple_tail,
    const uint32_t *__restrict__ dev_epoch,
    size_t                       slot_u16
) {
    const uint32_t ep = dev_epoch[0];
    typedef uint32_t u32x4_nt __attribute__((ext_vector_type(4)));
    const u32x4_nt *__restrict__ src = reinterpret_cast<const u32x4_nt *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    u32x4_nt *__restrict__ dst = reinterpret_cast<u32x4_nt *>(ple_tail);
    constexpr size_t n8 = (9u * 8192u) >> 3u;
    const size_t tid = (size_t)blockIdx.x * 256u + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * 256u;
    for (size_t i = tid; i < n8; i += stride) dst[i] = __builtin_nontemporal_load(src + i);
}

} /* anonymous namespace */

void q4_tp2_sp_ple_inject_gate_conv(
    const float *local_my_half, const uint16_t *local_recv_base, uint16_t *peer_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch,
    uint32_t rank, size_t slot_u16, uint32_t half_M, int is_odd, int do_inject,
    const uint16_t *inj_in, const uint16_t *ple_kv,
    const float *key_norm, const float *query_norm, const float *conv_norm, const float *conv_w,
    uint16_t *ple_gated, uint16_t *ple_normed, uint16_t *ple_tail,
    uint16_t *h_planar, float *rinv, float eps, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    const uint32_t tail_off = (rank == 1u && is_odd != 0) ? (half_M - 10u) : (half_M - 9u);
    if (do_inject) {
        q4_tp2_p13_rs_inject_planar_rinv_k<true><<<dim3(1u, half_M, 1u), 256u, 0, stream>>>(
            local_my_half, local_recv_base, dev_epoch, slot_u16,
            h_planar, inj_in, rinv, rank, 0u, half_M, h_ss, eps);
    }
    q4_tp2_ple_gate_planar_k<<<dim3(4u, half_M, 1u), 256u, 0, stream>>>(
        ple_kv, h_planar, rinv, key_norm, query_norm, conv_norm,
        ple_gated, ple_normed, h_ss, eps);
    q4_tp2_ple_halo_swap_k<<<1u, 256u, 0, stream>>>(
        ple_normed + (size_t)tail_off * 8192u, peer_recv_base,
        peer_flag, local_flag, dev_epoch, slot_u16);
    q4_tp2_ple_conv_planar_rinv_k<<<dim3(4u, half_M, 1u), 256u, 0, stream>>>(
        ple_tail, local_recv_base, dev_epoch, slot_u16, rank,
        ple_normed, conv_w, ple_gated, h_planar, rinv, h_ss, eps);
    if (rank == 1u) {
        (void)hipMemcpyAsync(
            ple_tail, ple_normed + (size_t)tail_off * 8192u,
            (size_t)9u * 8192u * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream);
    } else {
        q4_tp2_ple_copy_tail_from_recv_k<<<9u, 256u, 0, stream>>>(
            local_recv_base, ple_tail, dev_epoch, slot_u16);
    }
}

#endif /* Q4_TP2_PLE_SP_HPP */
