/*
 * q4_hip_gdn_wy.hpp — Pass 18 Exact Chunkwise WY Parallel WMMA GDN Prefill (CHUNK = 32).
 *
 * Replaces O(M) serial wave reductions with exact CHUNK=32 WY parallelization on RDNA4:
 *   1. q4_gdn_wy_prep_kernel: 100% parallel across all (chunk, v_head) pairs. Computes
 *      exact product decays D[i,j]/G[i] (zero log/exp NaN risk), M=(I+A)^{-1}, W, U,
 *      K_end, Q_G, and causal L_QK using FP16 WMMA.
 *   2. q4_gdn_wy_state_wmma_kernel: parallel across 8 dv-tiles x v_heads, keeps FP32
 *      state S[128,128] in registers across chunks and updates via FP16 WMMA.
 */
#ifndef Q4_HIP_GDN_WY_HPP
#define Q4_HIP_GDN_WY_HPP

#include "q4_hip_common.hpp"

struct Q4GdnWyBufs {
    _Float16 *w;    /* [nc, v_heads, 32, 128] */
    _Float16 *u;    /* [nc, v_heads, 32, 128] */
    _Float16 *k;    /* [nc, v_heads, 32, 128] */
    _Float16 *q;    /* [nc, v_heads, 32, 128] */
    _Float16 *l;    /* [nc, v_heads, 32, 32]  */
    float    *g;    /* [nc, v_heads]          */
};

static inline SfStatus q4_gdn_wy_alloc(
    Q4GdnWyBufs *wy, uint32_t max_rows, uint32_t v_heads, char *err, size_t err_cap
) {
    const size_t nc = ((size_t)max_rows + 31u) >> 5u;
    const size_t mat = nc * v_heads * 32u * 128u * sizeof(_Float16);
    const size_t lsz = nc * v_heads * 32u * 32u * sizeof(_Float16);
    const size_t gsz = nc * v_heads * sizeof(float);
    Q4_HIP_CK(hipMalloc((void **)&wy->w, mat), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&wy->u, mat), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&wy->k, mat), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&wy->q, mat), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&wy->l, lsz), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&wy->g, gsz), err, err_cap);
    return SF_OK;
}

static inline void q4_gdn_wy_free(Q4GdnWyBufs *wy) {
    if (wy->w) (void)hipFree(wy->w);
    if (wy->u) (void)hipFree(wy->u);
    if (wy->k) (void)hipFree(wy->k);
    if (wy->q) (void)hipFree(wy->q);
    if (wy->l) (void)hipFree(wy->l);
    if (wy->g) (void)hipFree(wy->g);
    memset(wy, 0, sizeof(*wy));
}

__global__ void __launch_bounds__(128) q4_gdn_wy_prep_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ gate,
    const float *__restrict__ beta,
    _Float16    *__restrict__ wy_w,
    _Float16    *__restrict__ wy_u,
    _Float16    *__restrict__ wy_k,
    _Float16    *__restrict__ wy_q,
    _Float16    *__restrict__ wy_l,
    float       *__restrict__ wy_g,
    uint32_t     rows,
    uint32_t     k_heads,
    uint32_t     v_heads
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    const uint32_t c = blockIdx.x;
    const uint32_t vh = blockIdx.y;
    const uint32_t kh = vh / (v_heads / k_heads);
    const uint32_t t0 = c * 32u;
    const uint32_t T = (rows - t0 < 32u) ? (rows - t0) : 32u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const size_t ch_off = (size_t)c * v_heads + vh;

    __shared__ _Float16 s_k[32][128];
    __shared__ _Float16 s_qv[32][128];
    __shared__ float    s_D[32][32];
    __shared__ float    s_A[32][32];
    __shared__ _Float16 s_M[32][32];
    __shared__ float    s_g[32], s_b[32], s_G[32];

    if (threadIdx.x < 32u) {
        const uint32_t i = threadIdx.x;
        s_g[i] = (i < T) ? gate[(size_t)(t0 + i) * v_heads + vh] : 1.0f;
        s_b[i] = (i < T) ? beta[(size_t)(t0 + i) * v_heads + vh] : 0.0f;
    }
    for (uint32_t r = (uint32_t)wave; r < 32u; r += 4u) {
        if (r < T) {
            const float *kp = k + ((size_t)(t0 + r) * k_heads + kh) * 128u;
            const float *qp = q + ((size_t)(t0 + r) * k_heads + kh) * 128u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t d = (uint32_t)(lane * 4 + j);
                s_k[r][d]  = (_Float16)kp[d];
                s_qv[r][d] = (_Float16)qp[d];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t d = (uint32_t)(lane * 4 + j);
                s_k[r][d]  = (_Float16)0.0f;
                s_qv[r][d] = (_Float16)0.0f;
            }
        }
    }
    q4_lds_barrier();

    if (wave == 0 && lane == 0) {
        float gacc = 1.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            gacc *= s_g[i];
            s_G[i] = gacc;
        }
        wy_g[ch_off] = s_G[T - 1u];
    }
    if (wave == 1) {
        const uint32_t j = (uint32_t)lane;
        float prod = 1.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            if (i < j) s_D[i][j] = 0.0f;
            else if (i == j) { s_D[i][j] = 1.0f; prod = 1.0f; }
            else { prod *= s_g[i]; s_D[i][j] = prod; }
        }
    }
    q4_lds_barrier();

    /* Emit Q_G and K_end while s_k and s_qv hold raw K and Q */
    _Float16 *dst_q = wy_q + ch_off * 32u * 128u;
    _Float16 *dst_k = wy_k + ch_off * 32u * 128u;
    for (uint32_t r = (uint32_t)wave; r < 32u; r += 4u) {
        const float gr = (r < T) ? s_G[r] : 0.0f;
        const float dr = (r < T) ? s_D[T - 1u][r] : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t d = (uint32_t)(lane * 4 + j);
            dst_q[r * 128u + d] = (_Float16)((float)s_qv[r][d] * gr);
            dst_k[r * 128u + d] = (_Float16)((float)s_k[r][d] * dr);
        }
    }

    /* 4 waves compute 2x2 16x16 tiles of KK = K*K^T (-> A) and QK = Q*K^T (-> L_QK) */
    const uint32_t ti = (uint32_t)(wave >> 1) * 16u;
    const uint32_t tj = (uint32_t)(wave & 1) * 16u;
    f32x8 acc_kk = {0,0,0,0,0,0,0,0};
    f32x8 acc_qk = {0,0,0,0,0,0,0,0};
    for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
        const uint32_t ko = dk + (uint32_t)(khalf * 8);
        const f16x8 ki = *reinterpret_cast<const f16x8 *>(s_k[ti + (uint32_t)lane16] + ko);
        const f16x8 kj = *reinterpret_cast<const f16x8 *>(s_k[tj + (uint32_t)lane16] + ko);
        const f16x8 qi = *reinterpret_cast<const f16x8 *>(s_qv[ti + (uint32_t)lane16] + ko);
        acc_kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ki, kj, acc_kk);
        acc_qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qi, kj, acc_qk);
    }
    _Float16 *dst_l = wy_l + ch_off * 32u * 32u;
    const uint32_t col = tj + (uint32_t)lane16;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t row = ti + (uint32_t)(khalf * 8 + e);
        s_A[row][col] = (col < row && row < T) ? (s_b[row] * s_D[row][col] * acc_kk[e]) : 0.0f;
        const float lv = (col <= row && row < T) ? (s_D[row][col] * acc_qk[e]) : 0.0f;
        dst_l[row * 32u + col] = (_Float16)lv;
    }
    q4_lds_barrier();

    /* Wave 0 inverts unit lower-triangular (I + A) into s_D (free!) -> s_M FP16.
     * Waves 1..3 simultaneously load V_beta into s_qv and scale s_k -> K_{beta*G}. */
    if (wave == 0) {
        const uint32_t j = (uint32_t)lane;
        for (uint32_t i = 0u; i < 32u; ++i) s_D[i][j] = (i == j) ? 1.0f : 0.0f;
        for (uint32_t i = 1u; i < T; ++i) {
            if (j < i) {
                float sum = 0.0f;
                for (uint32_t m = j; m < i; ++m) sum = fmaf(s_A[i][m], s_D[m][j], sum);
                s_D[i][j] = -sum;
            }
        }
        for (uint32_t i = 0u; i < 32u; ++i) s_M[i][j] = (_Float16)s_D[i][j];
    } else {
        for (uint32_t r = (uint32_t)(wave - 1); r < 32u; r += 3u) {
            const float bg = (r < T) ? (s_b[r] * s_G[r]) : 0.0f;
            const float br = (r < T) ? s_b[r] : 0.0f;
            const float *vp = (r < T) ? (v + ((size_t)(t0 + r) * v_heads + vh) * 128u) : nullptr;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t d = (uint32_t)(lane * 4 + j);
                s_k[r][d]  = (_Float16)((float)s_k[r][d] * bg);
                s_qv[r][d] = (vp != nullptr) ? (_Float16)(vp[d] * br) : (_Float16)0.0f;
            }
        }
    }
    q4_lds_barrier();

    /* Compute W = M * K_{beta*G} and U = M * V_beta ([32,32] x [32,128]) via FP16 WMMA */
    _Float16 *dst_w = wy_w + ch_off * 32u * 128u;
    _Float16 *dst_u = wy_u + ch_off * 32u * 128u;
    for (uint32_t d_blk = (uint32_t)wave * 32u; d_blk < (uint32_t)(wave + 1) * 32u; d_blk += 16u) {
        const uint32_t d_col = d_blk + (uint32_t)lane16;
        f32x8 w0 = {0,0,0,0,0,0,0,0}, w1 = {0,0,0,0,0,0,0,0};
        f32x8 u0 = {0,0,0,0,0,0,0,0}, u1 = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (uint32_t k0 = 0u; k0 < 32u; k0 += 16u) {
            const uint32_t ko = k0 + (uint32_t)(khalf * 8);
            const f16x8 m0 = *reinterpret_cast<const f16x8 *>(s_M[lane16] + ko);
            const f16x8 m1 = *reinterpret_cast<const f16x8 *>(s_M[16 + lane16] + ko);
            f16x8 bk, bv;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bk[j] = s_k[ko + (uint32_t)j][d_col];
                bv[j] = s_qv[ko + (uint32_t)j][d_col];
            }
            w0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(m0, bk, w0);
            w1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(m1, bk, w1);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(m0, bv, u0);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(m1, bv, u1);
        }
        const uint32_t r0 = (uint32_t)(khalf * 8);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            dst_w[(r0 + (uint32_t)e) * 128u + d_col] = (_Float16)w0[e];
            dst_w[(16u + r0 + (uint32_t)e) * 128u + d_col] = (_Float16)w1[e];
            dst_u[(r0 + (uint32_t)e) * 128u + d_col] = (_Float16)u0[e];
            dst_u[(16u + r0 + (uint32_t)e) * 128u + d_col] = (_Float16)u1[e];
        }
    }
#else
    (void)q; (void)k; (void)v; (void)gate; (void)beta;
    (void)wy_w; (void)wy_u; (void)wy_k; (void)wy_q; (void)wy_l; (void)wy_g;
    (void)rows; (void)k_heads; (void)v_heads;
#endif
}

__global__ void __launch_bounds__(128) q4_gdn_wy_state_wmma_kernel(
    const _Float16 *__restrict__ wy_w,
    const _Float16 *__restrict__ wy_u,
    const _Float16 *__restrict__ wy_k,
    const _Float16 *__restrict__ wy_q,
    const _Float16 *__restrict__ wy_l,
    const float    *__restrict__ wy_g,
    float          *__restrict__ state,  /* [v_heads, 128, 128] F32 */
    float          *__restrict__ y_out,  /* [rows, v_heads, 128] F32 */
    uint32_t        rows,
    uint32_t        v_heads
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8 = float __attribute__((ext_vector_type(8)));
    const uint32_t dv0 = blockIdx.x * 16u; /* 0..7 -> 16 rows of dv */
    const uint32_t vh = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nc = (rows + 31u) >> 5u;

    __shared__ _Float16 s_S[16][128];   /* 4 KB */
    __shared__ _Float16 s_Del[32][16];  /* 1 KB */
    __shared__ _Float16 s_L[32][32];    /* 2 KB */

    float *s_base = state + (size_t)vh * 128u * 128u;
    f32x8 S0, S1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const size_t ro = (size_t)(dv0 + (uint32_t)(khalf * 8 + e)) * 128u;
        S0[e] = s_base[ro + (uint32_t)(wave * 32 + lane16)];
        S1[e] = s_base[ro + (uint32_t)(wave * 32 + 16 + lane16)];
    }

    for (uint32_t c = 0u; c < nc; ++c) {
        const uint32_t t0 = c * 32u;
        const uint32_t T = (rows - t0 < 32u) ? (rows - t0) : 32u;
        const size_t ch_off = (size_t)c * v_heads + vh;
        const _Float16 *Wp = wy_w + ch_off * 32u * 128u;
        const _Float16 *Up = wy_u + ch_off * 32u * 128u;
        const _Float16 *Kp = wy_k + ch_off * 32u * 128u;
        const _Float16 *Qp = wy_q + ch_off * 32u * 128u;
        const _Float16 *Lp = wy_l + ch_off * 32u * 32u;

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_S[khalf * 8 + e][wave * 32 + lane16] = (_Float16)S0[e];
            s_S[khalf * 8 + e][wave * 32 + 16 + lane16] = (_Float16)S1[e];
        }
        *reinterpret_cast<uint4 *>(&s_L[threadIdx.x >> 2u][(threadIdx.x & 3u) * 8u]) =
            *reinterpret_cast<const uint4 *>(Lp + (size_t)threadIdx.x * 8u);
        q4_lds_barrier();

        /* Waves 0,1: Delta = U - W * S^T; Waves 2,3: Y_inter = Q_G * S^T */
        const uint32_t t_half = (uint32_t)(wave & 1) * 16u;
        const _Float16 *Ap = (wave < 2) ? (Wp + t_half * 128u) : (Qp + t_half * 128u);
        f32x8 acc = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (uint32_t dk = 0u; dk < 128u; dk += 16u) {
            const uint32_t ko = dk + (uint32_t)(khalf * 8);
            const f16x8 av = *reinterpret_cast<const f16x8 *>(Ap + (size_t)lane16 * 128u + ko);
            const f16x8 bv = *reinterpret_cast<const f16x8 *>(s_S[lane16] + ko);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
        }
        if (wave < 2) {
            const _Float16 *Uh = Up + t_half * 128u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(khalf * 8 + e);
                const uint32_t ti = t_half + lr;
                float dv = (ti < T) ? ((float)Uh[lr * 128u + dv0 + (uint32_t)lane16] - acc[e]) : 0.0f;
                s_Del[ti][lane16] = (_Float16)dv;
            }
        }
        q4_lds_barrier();

        /* Waves 2,3 finish Y = Y_inter + L_QK * Delta and write y_out */
        if (wave == 2) {
            const f16x8 lv = *reinterpret_cast<const f16x8 *>(s_L[lane16] + khalf * 8);
            f16x8 dv_v;
#pragma unroll
            for (int j = 0; j < 8; ++j) dv_v[j] = s_Del[khalf * 8 + j][lane16];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(lv, dv_v, acc);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t ti = (uint32_t)(khalf * 8 + e);
                if (ti < T) y_out[((size_t)(t0 + ti) * v_heads + vh) * 128u + dv0 + (uint32_t)lane16] = acc[e];
            }
        } else if (wave == 3) {
#pragma unroll
            for (uint32_t tk = 0u; tk < 32u; tk += 16u) {
                const f16x8 lv = *reinterpret_cast<const f16x8 *>(s_L[16 + lane16] + tk + (uint32_t)(khalf * 8));
                f16x8 dv_v;
#pragma unroll
                for (int j = 0; j < 8; ++j) dv_v[j] = s_Del[tk + (uint32_t)(khalf * 8 + j)][lane16];
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(lv, dv_v, acc);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t ti = 16u + (uint32_t)(khalf * 8 + e);
                if (ti < T) y_out[((size_t)(t0 + ti) * v_heads + vh) * 128u + dv0 + (uint32_t)lane16] = acc[e];
            }
        }

        /* All 4 waves update FP32 state S = G_end * S + Delta^T * K_end */
        const float ge = wy_g[ch_off];
        S0 *= ge;
        S1 *= ge;
        const uint32_t dk0 = (uint32_t)(wave * 32 + lane16);
        const uint32_t dk1 = dk0 + 16u;
#pragma unroll
        for (uint32_t tk = 0u; tk < 32u; tk += 16u) {
            const uint32_t ko = tk + (uint32_t)(khalf * 8);
            f16x8 av, bv0, bv1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                av[j]  = s_Del[ko + (uint32_t)j][lane16];
                bv0[j] = Kp[(ko + (uint32_t)j) * 128u + dk0];
                bv1[j] = Kp[(ko + (uint32_t)j) * 128u + dk1];
            }
            S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv0, S0);
            S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv1, S1);
        }
        q4_lds_barrier();
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const size_t ro = (size_t)(dv0 + (uint32_t)(khalf * 8 + e)) * 128u;
        s_base[ro + (uint32_t)(wave * 32 + lane16)] = S0[e];
        s_base[ro + (uint32_t)(wave * 32 + 16 + lane16)] = S1[e];
    }
#else
    (void)wy_w; (void)wy_u; (void)wy_k; (void)wy_q; (void)wy_l; (void)wy_g;
    (void)state; (void)y_out; (void)rows; (void)v_heads;
#endif
}

static inline void q4_launch_gdn_wy_prefill(
    const Q4GdnWyBufs &wy,
    const float *q, const float *k, const float *v,
    const float *gate, const float *beta,
    float *state, float *y_out,
    uint32_t rows, uint32_t k_heads, uint32_t v_heads, hipStream_t stream
) {
    const uint32_t nc = (rows + 31u) >> 5u;
    q4_gdn_wy_prep_kernel<<<dim3(nc, v_heads), 128, 0, stream>>>(
        q, k, v, gate, beta, wy.w, wy.u, wy.k, wy.q, wy.l, wy.g,
        rows, k_heads, v_heads
    );
    q4_gdn_wy_state_wmma_kernel<<<dim3(8u, v_heads), 128, 0, stream>>>(
        wy.w, wy.u, wy.k, wy.q, wy.l, wy.g, state, y_out, rows, v_heads
    );
}

/* Parallel GDN causal conv1d + SiLU + Q/K RMSNorm for prefill (rc >= 32). */
__global__ void __launch_bounds__(128) q4_gdn_conv_qknorm_prefill_kernel(
    const uint16_t *__restrict__ qkv_in,
    const float    *__restrict__ conv_w,
    const uint16_t *__restrict__ conv_state,
    float          *__restrict__ q_out,
    float          *__restrict__ k_out,
    float          *__restrict__ v_out,
    uint32_t        rows,
    uint32_t        k_heads,
    uint32_t        v_heads,
    float           eps
) {
    __shared__ float smem[4];
    const uint32_t blk = blockIdx.x;
    const uint32_t r0 = blockIdx.y * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const uint32_t ch = 2u * kw + vw;
    const uint32_t c = blk * 128u + tid;
    if (c >= ch || r0 >= rows) return;

    const float w0 = conv_w[(size_t)c * 4u + 0u], w1 = conv_w[(size_t)c * 4u + 1u];
    const float w2 = conv_w[(size_t)c * 4u + 2u], w3 = conv_w[(size_t)c * 4u + 3u];
    auto tap_at = [&](int idx) -> float {
        return (idx < 0) ? q4_bf16_to_f32(conv_state[(size_t)(3 + idx) * ch + c])
                         : q4_bf16_to_f32(qkv_in[(size_t)idx * ch + c]);
    };
    float s0 = tap_at((int)r0 - 3);
    float s1 = tap_at((int)r0 - 2);
    float s2 = tap_at((int)r0 - 1);
    const float inv_dk = rsqrtf(128.0f);
    const uint32_t r_end = (r0 + 16u < rows) ? (r0 + 16u) : rows;

    for (uint32_t r = r0; r < r_end; ++r) {
        const float x = q4_bf16_to_f32(qkv_in[(size_t)r * ch + c]);
        const float y = q4_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        if (blk < 2u * k_heads) {
            float ws = q4_wave_sum(y * y);
            if ((tid & 31u) == 0u) smem[tid >> 5u] = ws;
            q4_lds_barrier();
            float ss = smem[0] + smem[1] + smem[2] + smem[3];
            float inv = rsqrtf(ss + eps);
            if (blk < k_heads) q_out[(size_t)r * kw + c] = y * inv * inv_dk;
            else k_out[(size_t)r * kw + (c - kw)] = y * inv;
            q4_lds_barrier();
        } else {
            v_out[(size_t)r * vw + (c - 2u * kw)] = y;
        }
        s0 = s1; s1 = s2; s2 = x;
    }
}

__global__ void __launch_bounds__(128) q4_gdn_conv_state_update_kernel(
    const uint16_t *__restrict__ qkv_in,
    uint16_t       *__restrict__ conv_state,
    uint32_t        rows,
    uint32_t        ch
) {
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= ch || rows < 3u) return;
    conv_state[0u * ch + c] = qkv_in[(size_t)(rows - 3u) * ch + c];
    conv_state[1u * ch + c] = qkv_in[(size_t)(rows - 2u) * ch + c];
    conv_state[2u * ch + c] = qkv_in[(size_t)(rows - 1u) * ch + c];
}

/* Pass 23 1x-HBM-Read BM=32 FP16 WMMA GDN in_a + in_b + gate/beta prefill (M >= 64, v_heads = 16|32). */
template <int IS_F16>
__global__ void __launch_bounds__(128, 4) q4_gdn_ab_gate_beta_prefill_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ wb,
    const float    *__restrict__ a_log,
    const float    *__restrict__ dt_bias,
    float          *__restrict__ gate_out,
    float          *__restrict__ beta_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        v_heads
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t m0 = blockIdx.x * 32u;
    if (m0 >= M) return;
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 1, mat = wave & 1; /* 2 M-tiles x (wa, wb) */
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t n_tiles = v_heads >> 4u; /* 1 (TP=2) or 2 (TP=1) */
    const uint16_t *wmat = (mat == 0) ? wa : wb;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][32][32]; /* 4 KB */
    __shared__ float s_a[32][32];                                     /* 4 KB */

    const uint32_t lr = tid >> 2u;       /* 0..31 */
    const uint32_t lc8 = tid & 3u;       /* 0..3 -> 32 elems */
    const bool lv = (m0 + lr < M);
    const uint16_t *lxp = lv ? (x_bf16 + (size_t)(m0 + lr) * K + (lc8 << 3u)) : nullptr;

    q4_dense_f16x8 rx = lv ? q4_load_bf16x8_as_f16x8(lxp) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
    *reinterpret_cast<q4_dense_f16x8 *>(s_x[0][lr] + (lc8 << 3u)) = rx;
    q4_lds_barrier();

    q4_f32x8 acc[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    const uint32_t r_off = (uint32_t)(wm * 16 + lane16);
    const uint32_t n32 = K >> 5u;

    for (uint32_t s = 0u; s < n32; ++s) {
        const uint32_t cur = s & 1u;
        if (s + 1u < n32) {
            rx = lv ? q4_load_bf16x8_as_f16x8(lxp + ((size_t)(s + 1u) << 5u)) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
        }
        const q4_dense_f16x8 a0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off] + (uint32_t)(khalf * 8));
        const q4_dense_f16x8 a1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][r_off] + 16u + (uint32_t)(khalf * 8));
        const size_t ko = ((size_t)s << 5u) + (uint32_t)(khalf * 8);
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            if (nt < n_tiles) {
                const uint16_t *wp = wmat + (size_t)(nt * 16u + (uint32_t)lane16) * K + ko;
                q4_dense_f16x8 b0, b1;
                if constexpr (IS_F16) {
                    b0 = *reinterpret_cast<const q4_dense_f16x8 *>(wp);
                    b1 = *reinterpret_cast<const q4_dense_f16x8 *>(wp + 16u);
                } else {
                    b0 = q4_load_bf16x8_as_f16x8(wp);
                    b1 = q4_load_bf16x8_as_f16x8(wp + 16u);
                }
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[nt]);
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[nt]);
            }
        }
        if (s + 1u < n32) {
            *reinterpret_cast<q4_dense_f16x8 *>(s_x[cur ^ 1u][lr] + (lc8 << 3u)) = rx;
            q4_lds_barrier();
        }
    }

    const uint32_t r_base = (uint32_t)(wm * 16 + khalf * 8);
    if (mat == 0) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            if (nt < n_tiles) {
                const uint32_t h = nt * 16u + (uint32_t)lane16;
#pragma unroll
                for (int e = 0; e < 8; ++e) s_a[r_base + (uint32_t)e][h] = acc[nt][e];
            }
        }
    }
    q4_lds_barrier();
    if (mat == 1) {
#pragma unroll
        for (uint32_t nt = 0u; nt < 2u; ++nt) {
            if (nt < n_tiles) {
                const uint32_t h = nt * 16u + (uint32_t)lane16;
                const float al = expf(a_log[h]);
                const float dtb = dt_bias[h];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t gr = m0 + r_base + (uint32_t)e;
                    if (gr < M) {
                        const size_t at = (size_t)gr * v_heads + h;
                        beta_out[at] = q4_sigmoid(acc[nt][e]);
                        const float xa = s_a[r_base + (uint32_t)e][h] + dtb;
                        const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
                        gate_out[at] = expf(-al * sp);
                    }
                }
            }
        }
    }
#else
    (void)x_bf16; (void)wa; (void)wb; (void)a_log; (void)dt_bias;
    (void)gate_out; (void)beta_out; (void)M; (void)K; (void)v_heads;
#endif
}

#endif /* Q4_HIP_GDN_WY_HPP */