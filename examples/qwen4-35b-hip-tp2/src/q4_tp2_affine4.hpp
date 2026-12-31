/*
 * q4_tp2_affine4.hpp — TP=2 affine-4b-g32 DFlash2 weights, coalesced WMMA kernels (M=1..64 + prefill),
 * fused Q+K RMSNorm+RoPE, fused dyn_conv+residual+next-RMSNorm, and affine-4b-aware draft_absorb.
 */
#ifndef Q4_TP2_AFFINE4_HPP
#define Q4_TP2_AFFINE4_HPP

#include "q4_hip_loader.hpp"

static constexpr uint32_t Q4_TP2_PROJ_AFFINE4 = 99u;

/* GPU BF16 [N, K] -> coalesced WMMA-tiled affine-4bit (g32, fp16 scale + fp16 bias). */
__global__ void __launch_bounds__(128)
q4_tp2_quant_bf16_to_a4_k(
    const uint16_t *__restrict__ src, uint32_t *__restrict__ w_out,
    uint32_t *__restrict__ sc_out, uint32_t nt_cnt, uint32_t ng, uint32_t K
) {
    const uint32_t idx = blockIdx.x * 128u + threadIdx.x;
    if (idx >= nt_cnt * ng * 16u) return;
    const uint32_t lane16 = idx & 15u, tg = idx >> 4u;
    const uint32_t nt = tg / ng, kg = tg - nt * ng;
    const uint16_t *sr = src + (size_t)(nt * 16u + lane16) * K + (size_t)kg * 32u;
    float vals[32], vmin = 1e30f, vmax = -1e30f;
#pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        const float fv = __uint_as_float((uint32_t)sr[j] << 16u);
        vals[j] = fv;
        vmin = fminf(vmin, fv);
        vmax = fmaxf(vmax, fv);
    }
    const __half h_bi = __float2half(vmin);
    const float bi_f = __half2float(h_bi);
    const __half h_sc = __float2half((vmax > bi_f) ? ((vmax - bi_f) / 15.0f) : 0.0f);
    const float sc_f = __half2float(h_sc), inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    sc_out[(size_t)tg * 16u + lane16] = (uint32_t)__half_as_ushort(h_sc) | ((uint32_t)__half_as_ushort(h_bi) << 16u);
    uint8_t q[32];
#pragma unroll
    for (uint32_t j = 0u; j < 32u; ++j) {
        int qi = __float2int_rn((vals[j] - bi_f) * inv);
        q[j] = (uint8_t)((qi < 0) ? 0 : ((qi > 15) ? 15 : qi));
    }
#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
#pragma unroll
        for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
            const uint8_t *qp = q + sub * 16u + khalf * 8u;
            uint32_t p = 0u;
#pragma unroll
            for (uint32_t b = 0u; b < 4u; ++b)
                p |= ((uint32_t)qp[b] | ((uint32_t)qp[b + 4u] << 4u)) << (b * 8u);
            w_out[((size_t)tg * 2u + sub) * 32u + khalf * 16u + lane16] = p;
        }
    }
}

static SfStatus q4_tp2_df_upload_affine4(
    const Q4StIndex *st, const char *name, Q4DevProj *out_p,
    uint16_t **d_tmp, size_t *d_tmp_cap, hipStream_t stream,
    size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16) {
        snprintf(err, err_cap, "DFlash2 missing/invalid BF16 tensor: %s", name);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N = (uint32_t)tv.shape[0], K = (uint32_t)tv.shape[1];
    if ((N & 15u) != 0u || (K & 31u) != 0u) return q4_df_upload_int8(st, name, out_p, total_bytes, err, err_cap);
    const uint32_t nt_cnt = N >> 4u, ng = K >> 5u;
    const size_t src_bytes = (size_t)N * K * 2u;
    if (*d_tmp_cap < src_bytes) {
        if (*d_tmp != nullptr) { (void)hipStreamSynchronize(stream); (void)hipFree(*d_tmp); *d_tmp = nullptr; }
        Q4_HIP_CK(hipMalloc((void **)d_tmp, src_bytes), err, err_cap);
        *d_tmp_cap = src_bytes;
    }
    const size_t w_bytes = (size_t)nt_cnt * ng * 64u * 4u, sc_bytes = (size_t)nt_cnt * ng * 16u * 4u;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sc_bytes), err, err_cap);
    Q4_HIP_CK(hipMemcpyAsync(*d_tmp, tv.data, src_bytes, hipMemcpyHostToDevice, stream), err, err_cap);
    const uint32_t total_t = nt_cnt * ng * 16u;
    q4_tp2_quant_bf16_to_a4_k<<<(total_t + 127u) / 128u, 128u, 0, stream>>>(
        *d_tmp, (uint32_t *)dw, (uint32_t *)ds, nt_cnt, ng, K);
    out_p->kind = Q4_TP2_PROJ_AFFINE4; out_p->K = K; out_p->N = N;
    out_p->w = dw; out_p->suh = ds;
    *total_bytes += w_bytes + sc_bytes;
    return SF_OK;
}

static __device__ __forceinline__ q4_dense_f16x8 q4_tp2_dequant_a4x8(uint32_t raw, uint32_t sc_bi) {
    const uint32_t u_lo = raw & 0x0F0F0F0Fu;
    const uint32_t u_hi = (raw >> 4u) & 0x0F0F0F0Fu;
    const _Float16 sc = __builtin_bit_cast(_Float16, (uint16_t)(sc_bi & 0xFFFFu));
    const _Float16 bi = __builtin_bit_cast(_Float16, (uint16_t)(sc_bi >> 16u));
    const q4_dense_f16x2 off = { (_Float16)-1024.0f, (_Float16)-1024.0f };
    const q4_dense_f16x2 sc2 = { sc, sc }, bi2 = { bi, bi };
    const q4_dense_f16x2 h01 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04010400u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h23 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04030402u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h45 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04010400u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h67 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04030402u)) + off) * sc2 + bi2;
    uint4 pack = { __builtin_bit_cast(uint32_t, h01), __builtin_bit_cast(uint32_t, h23),
                   __builtin_bit_cast(uint32_t, h45), __builtin_bit_cast(uint32_t, h67) };
    return __builtin_bit_cast(q4_dense_f16x8, pack);
}

#include "q4_tp2_affine4_prefill.hpp"

/* Multi-output coalesced GFX12 FP16 WMMA for AFFINE-4b-g32 (M = 1..16, NW_K = 4 or 8). */
template <int OUT_F32, int NW_K, int M_CAP>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_multi_m16_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const bool m_valid = ((uint32_t)lane16 < M) && (lane16 < M_CAP);
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    const uint32_t *sc_base = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;
    const uint32_t *w_base = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
    q4_f32x8 acc = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };

    if ((uint32_t)wave < ng) {
        uint32_t sc_cur = __builtin_nontemporal_load(sc_base + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + lane);
        uint32_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            uint32_t sc_nxt = sc_cur, r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kgn < ng) {
                sc_nxt = __builtin_nontemporal_load(sc_base + (size_t)kgn * 16u + (uint32_t)lane16);
                const uint32_t *wtn = w_base + (size_t)kgn * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane);
                r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r0_cur, sc_cur), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r1_cur, sc_cur), acc);
            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }

    __shared__ float s_red[NW_K][M_CAP][16];
    const int r0 = khalf * 8;
    if (r0 < M_CAP) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (r0 + e < M_CAP) s_red[wave][r0 + e][lane16] = acc[e];
        }
    }
    __syncthreads();
    if (wave == 0 && r0 < (int)M) {
        const uint32_t col = (nt << 4u) + (uint32_t)lane16;
        void *y_out = args.y[pi];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float tot = s_red[0][r][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][lane16];
                const size_t idx = (size_t)r * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Multi-output coalesced GFX12 FP16 WMMA for AFFINE-4b-g32 (M > 16, 32 rows/block.y). */
template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_a4_multi_m32_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x, m0 = blockIdx.y * 32u;
    if (g_nt >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    const uint32_t *sc_base = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;
    const uint32_t *w_base = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
    const bool m0_ok = (m0 + (uint32_t)lane16) < M;
    const bool m1_ok = (m0 + 16u + (uint32_t)lane16) < M;
    q4_f32x8 acc0 = {}, acc1 = {};

    if ((uint32_t)wave < ng) {
        uint32_t sc_cur = __builtin_nontemporal_load(sc_base + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + lane);
        uint32_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kgn = kg + (uint32_t)NW_K;
            uint32_t sc_nxt = sc_cur, r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kgn < ng) {
                sc_nxt = __builtin_nontemporal_load(sc_base + (size_t)kgn * 16u + (uint32_t)lane16);
                const uint32_t *wtn = w_base + (size_t)kgn * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane);
                r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            const q4_dense_f16x8 b0 = q4_tp2_dequant_a4x8(r0_cur, sc_cur);
            const q4_dense_f16x8 b1 = q4_tp2_dequant_a4x8(r1_cur, sc_cur);
            const uint32_t k_grp = (kg << 5u) + (uint32_t)(khalf * 8);
            if (m0_ok) {
                const uint16_t *xp = x_bf16 + (size_t)(m0 + (uint32_t)lane16) * K + k_grp;
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q4_load_bf16x8_as_f16x8(xp), b0, acc0);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q4_load_bf16x8_as_f16x8(xp + 16u), b1, acc0);
            }
            if (m1_ok) {
                const uint16_t *xp = x_bf16 + (size_t)(m0 + 16u + (uint32_t)lane16) * K + k_grp;
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q4_load_bf16x8_as_f16x8(xp), b0, acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q4_load_bf16x8_as_f16x8(xp + 16u), b1, acc1);
            }
            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }

    __shared__ float s_red[NW_K][32][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s_red[wave][r0 + e][lane16] = acc0[e];
        s_red[wave][16 + r0 + e][lane16] = acc1[e];
    }
    __syncthreads();
    if (wave < 2) {
        const uint32_t col = (nt << 4u) + (uint32_t)lane16;
        const uint32_t r_base = (uint32_t)(wave * 16 + r0);
        void *y_out = args.y[pi];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t rl = r_base + (uint32_t)e;
            const uint32_t rg = m0 + rl;
            if (rg < M) {
                float tot = s_red[0][rl][lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_red[w][rl][lane16];
                const size_t idx = (size_t)rg * N + col;
                if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

template <int OUT_F32>
static inline void q4_tp2_df_project_multi(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, hipStream_t stream
) {
    if (M == 0u || count == 0u) return;
    if (ps[0]->kind != Q4_TP2_PROJ_AFFINE4) {
        q4_project_exl3_multi<OUT_F32>(x_bf16, ps, ys, count, nullptr, M, stream);
        return;
    }
    Q4TiledI8MultiArgs args{};
    args.count = count;
    uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        args.w[i] = ps[i]->w; args.sc[i] = (const uint16_t *)ps[i]->suh;
        args.y[i] = ys[i]; args.N[i] = ps[i]->N; args.nt_off[i] = tot_nt;
        tot_nt += (ps[i]->N >> 4u);
    }
    args.nt_off[count] = tot_nt;
    const uint32_t K = ps[0]->K;
    const bool use_8w = (tot_nt <= 128u && (K >> 5u) >= 32u);
    if (M > 32u) {
        bool all_n64 = true;
        for (uint32_t i = 0u; i < count && all_n64; ++i) if ((args.N[i] & 63u) != 0u) all_n64 = false;
        if (all_n64) {
            q4_tp2_a4_multi_m64_k<OUT_F32><<<dim3(tot_nt >> 2u, (M + 63u) >> 6u), 256, 0, stream>>>(x_bf16, args, M, K);
            return;
        }
    }
    if (M <= 8u) {
        if (use_8w) q4_tp2_a4_multi_m16_k<OUT_F32, 8, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m16_k<OUT_F32, 4, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
    } else if (M <= 16u) {
        if (use_8w) q4_tp2_a4_multi_m16_k<OUT_F32, 8, 16><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m16_k<OUT_F32, 4, 16><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K);
    } else {
        dim3 g(tot_nt, (M + 31u) >> 5u);
        if (use_8w) q4_tp2_a4_multi_m32_k<OUT_F32, 8><<<g, 256, 0, stream>>>(x_bf16, args, M, K);
        else        q4_tp2_a4_multi_m32_k<OUT_F32, 4><<<g, 128, 0, stream>>>(x_bf16, args, M, K);
    }
}

/* Fused branch-1 dyn_conv + residual update + next RMSNorm (1 launch instead of 2; D=2048). */
__global__ void __launch_bounds__(256) q4_tp2_df_dyn_conv_rms_k(
    const uint16_t *__restrict__ x, const uint16_t *__restrict__ dyn, const uint16_t *__restrict__ base_k,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ out_xn,
    uint32_t D, uint32_t group_size, uint32_t block_rows, float eps, uint32_t drop_anchor
) {
    __shared__ float smem[8];
    const uint32_t t = blockIdx.x, c0 = threadIdx.x * 8u;
    const uint32_t groups = D / group_size, g = c0 / group_size;
    const uint16_t *dr = dyn + (size_t)t * 4u * groups;
    const float d0 = q4_bf16_to_f32(dr[(size_t)2u * groups + g]);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(base_k + (size_t)2u * D + c0);
    const uint4 rx0 = *reinterpret_cast<const uint4 *>(x + (size_t)t * D + c0);
    const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t * D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
    const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);
    const uint32_t local_r = t % block_rows;
    if (local_r >= 1u) {
        const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
        const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + (size_t)3u * D + c0);
        const uint4 rx1 = *reinterpret_cast<const uint4 *>(x + (size_t)(t - 1u) * D + c0);
        const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
        const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
    }
    uint16_t yh[8];
    float vf[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
        yh[j] = b; vf[j] = q4_bf16_to_f32(b); ss = fmaf(vf[j], vf[j], ss);
    }
    *reinterpret_cast<uint4 *>(h_inout + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yh);
    if (drop_anchor && local_r == 0u) return;
    const float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
    const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
    uint16_t yo[8] = {
        q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
        q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
        q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
        q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
    };
    const uint32_t out_r = drop_anchor ? ((t / block_rows) * (block_rows - 1u) + (local_r - 1u)) : t;
    *reinterpret_cast<uint4 *>(out_xn + (size_t)out_r * D + c0) = *reinterpret_cast<const uint4 *>(yo);
}

/* Joint Q (16 heads) + K (2 heads) RMSNorm + RoPE (0 LDS, 0 barriers, exp2f + sincosf). */
__global__ void __launch_bounds__(256) q4_tp2_df_qk_rope_joint_k(
    const uint16_t *__restrict__ q_src, const uint16_t *__restrict__ k_src,
    const float *__restrict__ q_norm, const float *__restrict__ k_norm,
    const uint32_t *__restrict__ pos, float *__restrict__ q_out, float *__restrict__ k_out,
    uint32_t rows, float neg_log2_theta, float eps
) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t g = blockIdx.x * 8u + wave, nq = rows * 16u;
    if (g >= rows * 18u) return;
    const bool is_k = (g >= nq);
    const uint32_t idx = is_k ? (g - nq) : g;
    const uint32_t r = is_k ? (idx >> 1u) : (idx >> 4u);
    const uint16_t *sp = (is_k ? k_src : q_src) + (size_t)idx * 128u;
    const float *nw = is_k ? k_norm : q_norm;
    float *dp = (is_k ? k_out : q_out) + (size_t)idx * 128u;
    const uint32_t d0 = lane, d1 = lane + 64u, d2 = lane + 32u, d3 = lane + 96u;
    const float v0 = q4_bf16_to_f32(sp[d0]), v1 = q4_bf16_to_f32(sp[d1]);
    const float v2 = q4_bf16_to_f32(sp[d2]), v3 = q4_bf16_to_f32(sp[d3]);
    const float inv = rsqrtf(q4_wave_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)))) * (1.0f / 128.0f) + eps);
    const float n0 = q4_round_bf16(v0 * inv * nw[d0]), n1 = q4_round_bf16(v1 * inv * nw[d1]);
    const float n2 = q4_round_bf16(v2 * inv * nw[d2]), n3 = q4_round_bf16(v3 * inv * nw[d3]);
    const float fp = (float)pos[r];
    float s0, c0, s1, c1;
    sincosf(fp * exp2f(neg_log2_theta * ((float)lane * (1.0f / 64.0f))), &s0, &c0);
    sincosf(fp * exp2f(neg_log2_theta * ((float)(lane + 32u) * (1.0f / 64.0f))), &s1, &c1);
    dp[d0] = fmaf(n0, c0, -n1 * s0); dp[d1] = fmaf(n0, s0, n1 * c0);
    dp[d2] = fmaf(n2, c1, -n3 * s1); dp[d3] = fmaf(n2, s1, n3 * c1);
}

/* TP2-local slot lifecycle & affine-4b-aware draft_absorb (replaces q4_hip_dflash_absorb.hpp). */
static SfStatus q4_df_ensure_slot(Q4DrafterBe *dr, uint32_t sid, char *err, size_t err_cap) {
    Q4DfSlotState *st = &dr->slots[sid];
    if (st->k_cache != nullptr) return SF_OK;
    size_t kv_bytes = (size_t)dr->cfg.num_layers * 2u * dr->cfg.sliding_window * 128u * 2u;
    Q4_HIP_CK(hipMalloc((void **)&st->k_cache, kv_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&st->v_cache, kv_bytes), err, err_cap);
    st->kv_len = 0u;
    return SF_OK;
}

extern "C" void q4_backend_draft_destroy(Q4Backend *be, Q4DrafterBe *dr) {
    if (dr == nullptr) return;
    if (be != nullptr && be->lm_head_i4_ref == &dr->lm_head_i4) be->lm_head_i4_ref = nullptr;
    if (be != nullptr && be->comm.df_abs_graphs_64 != nullptr) {
        Q4DfAbsorbGraphEntry *tbl = static_cast<Q4DfAbsorbGraphEntry *>(be->comm.df_abs_graphs_64);
        for (uint32_t i = 0u; i < 64u; ++i) {
            if (tbl[i].exec != nullptr) (void)hipGraphExecDestroy(tbl[i].exec);
            if (tbl[i].graph != nullptr) (void)hipGraphDestroy(tbl[i].graph);
        }
        free(tbl);
        be->comm.df_abs_graphs_64 = nullptr;
    }
    q4_df_clear_graphs(dr);
    q4_free_proj(&dr->lm_head_i4); q4_free_proj(&dr->fc); q4_free_proj(&dr->sel_proj);
    uint32_t nl = (dr->cfg.num_layers < Q4_DFLASH_MAX_LAYERS) ? dr->cfg.num_layers : Q4_DFLASH_MAX_LAYERS;
    auto df = [](void *p) { if (p) (void)hipFree(p); };
    auto hf = [](void *p) { if (p) (void)hipHostFree(p); };
    for (uint32_t i = 0u; i < nl; ++i) {
        Q4DfDevLayer *L = &dr->layers[i];
        df(L->in_norm); df(L->post_norm); df(L->q_norm); df(L->k_norm); df(L->attn_base_k); df(L->mlp_base_k);
        q4_free_proj(&L->attn_kp); q4_free_proj(&L->mlp_kp);
        q4_free_proj(&L->q_proj); q4_free_proj(&L->k_proj); q4_free_proj(&L->v_proj); q4_free_proj(&L->o_proj);
        q4_free_proj(&L->gate_proj); q4_free_proj(&L->up_proj); q4_free_proj(&L->down_proj);
    }
    for (uint32_t s = 0u; s < Q4_MAX_SLOTS; ++s) { df(dr->slots[s].k_cache); df(dr->slots[s].v_cache); }
    df(dr->hidden_norm); df(dr->final_norm); df(dr->d_pred_cb); df(dr->d_succ_cb);
    hf(dr->h_prop_args); df(dr->d_prop_args); hf(dr->h_abs_args); df(dr->d_abs_args);
    hf(dr->h_absorb_start); df(dr->d_absorb_start);
    df(dr->d_pos); df(dr->d_ctx_in); df(dr->d_ctx_h); df(dr->d_h); df(dr->d_xn);
    df(dr->d_conv_out); df(dr->d_dyn); df(dr->d_q); df(dr->d_k); df(dr->d_v);
    df(dr->d_qf); df(dr->d_kf); df(dr->d_attn); df(dr->d_g); df(dr->d_u); df(dr->d_sel);
    df(dr->d_draft_out); df(dr->d_conf_out); hf(dr->h_draft_out); hf(dr->h_conf_out);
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

static void q4_tp2_df_launch_absorb(
    Q4DrafterBe *dr, Q4HipSlot *ts, Q4DfSlotState *ds, uint32_t kv_start, uint32_t want, hipStream_t stream
) {
    const uint32_t D = dr->cfg.hidden_size, win = dr->cfg.sliding_window;
    const uint32_t row_u16 = Q4_DFLASH_TAPS * D;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    q4_tp2_df_gather_taps_imm_k<<<dim3(((row_u16 >> 3u) + 255u) / 256u, want), 256, 0, stream>>>(
        ts->tap_ring, dr->d_ctx_in, dr->d_pos, kv_start, want, Q4_TAP_RING_ROWS, row_u16);
    const Q4DevProj *fcp = &dr->fc; void *fco = dr->d_ctx_h;
    q4_tp2_df_project_multi<0>(dr->d_ctx_in, &fcp, &fco, 1u, want, stream);
    q4_df_rmsnorm_kernel<<<want, 256, 0, stream>>>(dr->d_ctx_h, dr->hidden_norm, dr->d_ctx_h, want, D, dr->cfg.rms_norm_eps);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ++l) {
        const Q4DevProj *kvp[2] = { &dr->layers[l].k_proj, &dr->layers[l].v_proj };
        void *kvo[2] = { dr->d_k, dr->d_v };
        q4_tp2_df_project_multi<0>(dr->d_ctx_h, kvp, kvo, 2u, want, stream);
        q4_df_qk_rope_kernel<<<(want * 2u + 7u) / 8u, 256, 0, stream>>>(
            dr->d_k, dr->layers[l].k_norm, dr->d_pos, nullptr,
            ds->k_cache + (size_t)l * layer_kv_elems, want, 2u, win, dr->cfg.rope_theta, dr->cfg.rms_norm_eps);
        q4_df_kv_write_v_kernel<<<(want * 256u + 255u) / 256u, 256, 0, stream>>>(
            dr->d_v, dr->d_pos, ds->v_cache + (size_t)l * layer_kv_elems, want, 2u, win);
    }
}

static void q4_tp2_df_launch_absorb_batch(Q4DrafterBe *dr, uint32_t total_want, hipStream_t stream) {
    const uint32_t D = dr->cfg.hidden_size, win = dr->cfg.sliding_window;
    const uint32_t row_u16 = Q4_DFLASH_TAPS * D;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    q4_df_gather_taps_batch_kernel<<<dim3(((row_u16 >> 3u) + 255u) / 256u, total_want), 256, 0, stream>>>(
        dr->d_abs_args, dr->d_ctx_in, dr->d_pos, Q4_TAP_RING_ROWS, row_u16);
    const Q4DevProj *fcp = &dr->fc; void *fco = dr->d_ctx_h;
    q4_tp2_df_project_multi<0>(dr->d_ctx_in, &fcp, &fco, 1u, total_want, stream);
    q4_df_rmsnorm_kernel<<<total_want, 256, 0, stream>>>(dr->d_ctx_h, dr->hidden_norm, dr->d_ctx_h, total_want, D, dr->cfg.rms_norm_eps);
    const size_t kv_stride = (size_t)total_want * 256u;
    const float neg_log2_theta = -log2f(dr->cfg.rope_theta);
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ) {
        const uint32_t n_pair = (l + 1u < dr->cfg.num_layers) ? 2u : 1u;
        if (n_pair == 2u) {
            const Q4DevProj *kvp[4] = {
                &dr->layers[l].k_proj, &dr->layers[l].v_proj,
                &dr->layers[l + 1u].k_proj, &dr->layers[l + 1u].v_proj
            };
            void *kvo[4] = { dr->d_k, dr->d_v, dr->d_k + kv_stride, dr->d_v + kv_stride };
            q4_tp2_df_project_multi<0>(dr->d_ctx_h, kvp, kvo, 4u, total_want, stream);
            q4_tp2_df_kv_rope_write_pair_batch_k<2><<<(total_want * 4u + 7u) / 8u, 256, 0, stream>>>(
                dr->d_k, dr->d_v, dr->layers[l].k_norm,
                dr->d_k + kv_stride, dr->d_v + kv_stride, dr->layers[l + 1u].k_norm,
                dr->d_pos, dr->d_abs_args, (size_t)l, layer_kv_elems, total_want, win, neg_log2_theta, dr->cfg.rms_norm_eps);
        } else {
            const Q4DevProj *kvp[2] = { &dr->layers[l].k_proj, &dr->layers[l].v_proj };
            void *kvo[2] = { dr->d_k, dr->d_v };
            q4_tp2_df_project_multi<0>(dr->d_ctx_h, kvp, kvo, 2u, total_want, stream);
            q4_tp2_df_kv_rope_write_pair_batch_k<1><<<(total_want * 2u + 7u) / 8u, 256, 0, stream>>>(
                dr->d_k, dr->d_v, dr->layers[l].k_norm, nullptr, nullptr, nullptr,
                dr->d_pos, dr->d_abs_args, (size_t)l, layer_kv_elems, total_want, win, neg_log2_theta, dr->cfg.rms_norm_eps);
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
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || !be->slots[sid].in_use) return SF_ERR_INVALID_SLOT;
        if (defer_nonfinal && be->slots[sid].prefill_no_logits != 0u) continue;
        SfStatus s = q4_df_ensure_slot(dr, sid, err, err_cap);
        if (s != SF_OK) return s;
        if (be->slots[sid].seq_len > dr->slots[sid].kv_len) {
            uint32_t w = be->slots[sid].seq_len - dr->slots[sid].kv_len;
            if (w > Q4_TAP_RING_ROWS) w = Q4_TAP_RING_ROWS;
            total_want += w; ++n_active;
        }
    }
    if (total_want == 0u) return SF_OK;
    if (num_slots <= 8u && total_want <= 64u) {
        Q4DfAbsorbArgs *aa = dr->h_abs_args;
#ifdef Q4_ENABLE_TP2
        Q4Tp2P4State *p4a = static_cast<Q4Tp2P4State *>(be->comm.p4_state);
        if (be->comm.enabled && p4a != nullptr) {
            if (p4a->h_abs_r1_ring == nullptr) (void)hipHostMalloc(&p4a->h_abs_r1_ring, 4u * sizeof(Q4DfAbsorbArgs), 0);
            if (p4a->h_abs_r1_ring != nullptr) aa = static_cast<Q4DfAbsorbArgs *>(p4a->h_abs_r1_ring) + (p4a->r1_abs_idx++ & 3u);
        }
#endif
        aa->num_slots = n_active; aa->total_want = total_want;
        uint32_t ro = 0u, bi = 0u;
        for (uint32_t i = 0u; i < num_slots; ++i) {
            uint32_t sid = slot_ids[i];
            Q4HipSlot *ts = &be->slots[sid]; Q4DfSlotState *ds = &dr->slots[sid];
            if ((defer_nonfinal && ts->prefill_no_logits != 0u) || ts->seq_len <= ds->kv_len) continue;
            uint32_t w = ts->seq_len - ds->kv_len;
            aa->row_off[bi] = ro; aa->row_cnt[bi] = w; aa->kv_start[bi] = ds->kv_len;
            aa->tap_ring[bi] = ts->tap_ring; aa->k_cache[bi] = ds->k_cache; aa->v_cache[bi] = ds->v_cache;
            for (uint32_t r = 0u; r < w; ++r) aa->slot_of_row[ro + r] = (uint8_t)bi;
            ds->kv_len = ts->seq_len; ro += w; ++bi;
        }
        Q4_HIP_CK(hipMemcpyAsync(dr->d_abs_args, aa, sizeof(Q4DfAbsorbArgs), hipMemcpyHostToDevice, be->stream), err, err_cap);
        const uint32_t tw_cap = (total_want <= 8u) ? total_want
            : ((total_want <= 16u) ? 16u : ((total_want <= 24u) ? 24u
            : ((total_want <= 32u) ? 32u : ((total_want <= 48u) ? 48u : 64u))));
        Q4DfAbsorbGraphKey key{}; key.total_want = tw_cap; key.valid = 1u;
        if (be->comm.df_abs_graphs_64 == nullptr) {
            be->comm.df_abs_graphs_64 = calloc(64u, sizeof(Q4DfAbsorbGraphEntry));
            if (be->comm.df_abs_graphs_64 == nullptr) return SF_ERR_OUT_OF_MEMORY;
        }
        Q4DfAbsorbGraphEntry *ent = &static_cast<Q4DfAbsorbGraphEntry *>(be->comm.df_abs_graphs_64)[tw_cap - 1u];
        if (ent->key.valid) {
            Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
        } else {
            Q4_HIP_CK(hipStreamBeginCapture(be->stream, hipStreamCaptureModeThreadLocal), err, err_cap);
            q4_tp2_df_launch_absorb_batch(dr, tw_cap, be->stream);
            Q4_HIP_CK(hipStreamEndCapture(be->stream, &ent->graph), err, err_cap);
            Q4_HIP_CK(hipGraphInstantiate(&ent->exec, ent->graph, nullptr, nullptr, 0), err, err_cap);
            ent->key = key;
            Q4_HIP_CK(hipGraphLaunch(ent->exec, be->stream), err, err_cap);
        }
        return SF_OK;
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        Q4HipSlot *ts = &be->slots[sid]; Q4DfSlotState *ds = &dr->slots[sid];
        uint32_t target_len = ts->seq_len;
        if ((defer_nonfinal && ts->prefill_no_logits != 0u) || target_len <= ds->kv_len) continue;
        uint32_t want = target_len - ds->kv_len;
        if (want > Q4_TAP_RING_ROWS) { ds->kv_len = target_len - Q4_TAP_RING_ROWS; want = Q4_TAP_RING_ROWS; }
        q4_tp2_df_launch_absorb(dr, ts, ds, ds->kv_len, want, be->stream);
        ds->kv_len = target_len;
    }
    return SF_OK;
}

#endif /* Q4_TP2_AFFINE4_HPP */
