/*
 * q4_hip_tiled_i8_w128.hpp — 128-bit Coalesced (`uint4`), Per-128-K Scaled Kernels
 * for 8-bit EXL3 Dense Projections (GDN/QSA/PLE) on RDNA4 (gfx1201):
 *   - Layout of Q4_PROJ_INT8_W128_TILED (N % 16 == 0, K % 128 == 0):
 *       w:   uint4[N/16, K/32, 32(lane)]       (16B/lane = 512B global_load_b128/wave!)
 *       suh: uint16_t[N/16, K/128, 16(lane16)] (FP16 scale per 128-K -> 4x smaller HBM!)
 *   - M = 1..32: zero-prequant FP16 WMMA with 128-bit ping-pong weight loads & L1-cached scales.
 *   - M = 33..64: 2-M-wave LDS weight-sharing native iu8 WMMA (1 barrier / 128-K, 1x HBM read!).
 */
#ifndef Q4_HIP_TILED_I8_W128_HPP
#define Q4_HIP_TILED_I8_W128_HPP

typedef uint32_t q4_w128_u32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ uint4 q4_nt_load_u4(const uint4 *p) {
    const q4_w128_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const q4_w128_u32x4 *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

/* ========================================================================= */
/* 1. Load-Time Converter: EXL3 k_bits=8 -> Q4_PROJ_INT8_W128_TILED          */
/* ========================================================================= */

__global__ void __launch_bounds__(128) q4_fwht_n_inplace_kernel(
    float          *__restrict__ w_tmp,
    const uint16_t *__restrict__ svh,
    uint32_t        n_base,
    uint32_t        K
) {
    const uint32_t n_loc0 = blockIdx.x * 128u;
    const uint32_t n_glob0 = n_base + n_loc0;
    const uint32_t k0 = blockIdx.y * 32u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    __shared__ float s_blk[32][128];

    for (uint32_t r = (uint32_t)wave; r < 128u; r += 4u)
        s_blk[lane][r] = w_tmp[(size_t)(n_loc0 + r) * K + k0 + (uint32_t)lane];
    __syncthreads();

    for (uint32_t kc = (uint32_t)wave; kc < 32u; kc += 4u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_blk[kc][lane * 4 + j];
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t idx = (uint32_t)(lane * 4 + j);
            s_blk[kc][idx] = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[n_glob0 + idx]);
        }
    }
    __syncthreads();

    for (uint32_t r = (uint32_t)wave; r < 128u; r += 4u)
        w_tmp[(size_t)(n_loc0 + r) * K + k0 + (uint32_t)lane] = s_blk[lane][r];
}

__global__ void __launch_bounds__(128) q4_pack_f32_to_tiled_i8_w128_kernel(
    const float *__restrict__ w_tmp,
    uint4       *__restrict__ dst_w,
    uint16_t    *__restrict__ dst_sc,
    uint32_t     n_base,
    uint32_t     K
) {
    const uint32_t nt_loc = blockIdx.x;
    const uint32_t nt_glob = (n_base >> 4u) + nt_loc;
    const uint32_t kb = blockIdx.y;
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t lane16 = (uint32_t)(lane & 15);
    const uint32_t khalf = (uint32_t)(lane >> 4);
    const uint32_t kg = kb * 4u + (uint32_t)wave;
    const float *rp = w_tmp + (size_t)(nt_loc * 16u + lane16) * K + (size_t)kg * 32u + (size_t)khalf * 8u;

    float v0[8], v1[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v0[i] = rp[i];
        v1[i] = rp[16 + i];
        amax = fmaxf(amax, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    __shared__ float s_am[4][16];
    if (khalf == 0u) s_am[wave][lane16] = amax;
    __syncthreads();
    amax = fmaxf(fmaxf(s_am[0][lane16], s_am[1][lane16]), fmaxf(s_am[2][lane16], s_am[3][lane16]));

    const _Float16 hs = (amax > 0.0f) ? (_Float16)(amax / 127.0f) : (_Float16)1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / (float)hs) : 0.0f;
    if (wave == 0 && khalf == 0u) dst_sc[((size_t)nt_glob * nkb + kb) * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);

    auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    };
    const uint4 u4 = make_uint4(
        pack4(v0[0], v0[1], v0[2], v0[3]), pack4(v0[4], v0[5], v0[6], v0[7]),
        pack4(v1[0], v1[1], v1[2], v1[3]), pack4(v1[4], v1[5], v1[6], v1[7])
    );
    dst_w[((size_t)nt_glob * ng + kg) * 32u + (uint32_t)lane] = u4;
}

static inline SfStatus q4_convert_proj_to_tiled_i8_w128(
    Q4DevProj *p, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    if (p->kind != Q4_PROJ_EXL3 || p->k_bits != 8u || (p->N & 127u) != 0u || (p->K & 127u) != 0u)
        return q4_convert_proj_to_tiled_i8(p, d_wtmp_cache, d_wtmp_cap, total_bytes, stream, err, err_cap);
    const uint32_t nkb = p->K >> 7u;
    const uint32_t chunk_n = (p->N < 4096u) ? p->N : 4096u;
    const size_t need = (size_t)chunk_n * p->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) (void)hipFree(*d_wtmp_cache);
        Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
        *d_wtmp_cap = need;
    }
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)p->N * p->K;
    const size_t s_bytes = (size_t)p->N * nkb * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    for (uint32_t n_base = 0u; n_base < p->N; n_base += chunk_n) {
        const uint32_t cur_n = ((p->N - n_base) < chunk_n) ? (p->N - n_base) : chunk_n;
        q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            (const uint32_t *)p->w, (const uint16_t *)p->suh, *d_wtmp_cache, n_base, p->N, p->K
        );
        q4_fwht_n_inplace_kernel<<<dim3(cur_n >> 7u, p->K >> 5u), 128, 0, stream>>>(
            *d_wtmp_cache, (const uint16_t *)p->svh, n_base, p->K
        );
        q4_pack_f32_to_tiled_i8_w128_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (uint16_t *)ns, n_base, p->K
        );
    }
    Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
    const size_t old_bytes = w_bytes + (size_t)p->K * 2u + (size_t)p->N * 2u;
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    (void)hipFree(p->w); (void)hipFree(p->suh); (void)hipFree(p->svh);
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_PROJ_INT8_W128_TILED;
    return SF_OK;
}

/* ========================================================================= */
/* 2. Pre-Quantize BF16 x[M, K] -> uint4 x_q + float x_sc (used for M=33..64)*/
/* ========================================================================= */

__global__ void __launch_bounds__(32) q4_quant_x_i8_w128_kernel(
    const uint16_t *__restrict__ x_bf16,
    uint2          *__restrict__ x_q_u2,
    float          *__restrict__ x_sc,
    uint32_t        K,
    uint32_t        nkb
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t hw = lane >> 4u;
    const uint32_t l16 = lane & 15u;
    const uint32_t kb = blockIdx.x * 2u + hw;
    const uint32_t r = blockIdx.y;
    if (kb >= nkb) return;

    const uint32_t g = l16 >> 2u;
    const uint32_t sub = (l16 >> 1u) & 1u;
    const uint32_t khalf = l16 & 1u;
    const size_t base = (size_t)r * K + (size_t)kb * 128u + (size_t)l16 * 8u;
    const uint4 u = *reinterpret_cast<const uint4 *>(x_bf16 + base);
    float f[8];
    f[0] = __uint_as_float(u.x << 16u); f[1] = __uint_as_float(u.x & 0xFFFF0000u);
    f[2] = __uint_as_float(u.y << 16u); f[3] = __uint_as_float(u.y & 0xFFFF0000u);
    f[4] = __uint_as_float(u.z << 16u); f[5] = __uint_as_float(u.z & 0xFFFF0000u);
    f[6] = __uint_as_float(u.w << 16u); f[7] = __uint_as_float(u.w & 0xFFFF0000u);

    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (l16 == 0u) x_sc[(size_t)r * nkb + kb] = amax * (1.0f / 127.0f);

    const uint32_t ng = nkb << 2u;
    const uint2 qv = make_uint2(
        q4_iu8_pack_i8x4(f[0], f[1], f[2], f[3], inv),
        q4_iu8_pack_i8x4(f[4], f[5], f[6], f[7], inv)
    );
    x_q_u2[((((size_t)r * ng + kb * 4u + g) * 2u + khalf) * 2u) + sub] = qv;
}

/* ========================================================================= */
/* 3. Zero-Prequant 128-bit Coalesced FP16 WMMA Kernels (M = 1..32)          */
/* ========================================================================= */

template <int OUT_F32, int NW_K, int MT, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_w128_fp16_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int M1 = (M_MODE == 1);
    constexpr int M8 = (M_MODE == 8);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * (uint32_t)(MT * 16);
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    bool mv[MT];
    q4_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mv[mt] = M1 ? (lane16 == 0) : (M8 ? (lane16 < (int)M && lane16 < 8) : (m0 + (uint32_t)(mt * 16 + lane16) < M));
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint16_t *sc_base = args.sc[pi] + ((size_t)nt * nkb) * 16u;
    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 wc = q4_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        _Float16 hs = __builtin_bit_cast(_Float16, sc_base[(size_t)(k_start >> 2u) * 16u + (uint32_t)lane16]);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 wn = wc;
            _Float16 hs_n = hs;
            if (kg_n < ng) {
                wn = q4_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
                hs_n = __builtin_bit_cast(_Float16, sc_base[(size_t)(kg_n >> 2u) * 16u + (uint32_t)lane16]);
            }
            const uint64_t r0 = (uint64_t)wc.x | ((uint64_t)wc.y << 32u);
            const uint64_t r1 = (uint64_t)wc.z | ((uint64_t)wc.w << 32u);
            const q4_dense_f16x8 bv0 = q4_dequant_i8x8_to_f16x8(r0, hs);
            const q4_dense_f16x8 bv1 = q4_dequant_i8x8_to_f16x8(r1, hs);
            const uint32_t k_grp = kg << 5u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
                if (mv[mt]) {
                    const uint16_t *xp = x_bf16 + (size_t)(m0 + (uint32_t)(mt * 16 + lane16)) * K + k_grp + (uint32_t)(khalf * 8);
                    av0 = q4_load_bf16x8_as_f16x8(xp);
                    av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
                }
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, bv0, acc[mt]);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, bv1, acc[mt]);
            }
            wc = wn; hs = hs_n;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    void *y_out = args.y[pi];
    if constexpr (M1) {
        __shared__ float s_red1[NW_K][16];
        if (khalf == 0) s_red1[wave][lane16] = acc[0][0];
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            float tot = s_red1[0][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane16];
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col] = tot;
            else static_cast<uint16_t *>(y_out)[col] = q4_f32_to_bf16(tot);
        }
        return;
    }
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][16];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncthreads();
        if (!M8 || khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[mt][e];
        }
        __syncthreads();
        if (wave == 0 && (!M8 || khalf == 0)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e);
                const uint32_t r = m0 + (uint32_t)(mt * 16) + lr;
                if (r < M) {
                    float tot = s_red[0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][lr][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Ping-pong 2-Column (32 cols/WG) 128-bit Coalesced FP16 WMMA for wide M = 1..16 (zero prequant!). */
template <int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_w128_fp16_nt2_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int M1 = (M_MODE == 1);
    constexpr int M8 = (M_MODE == 8);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t nkb = K >> 7u;
    const uint32_t ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    const bool m_valid = M1 ? (lane16 == 0) : (M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M));
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint16_t *sc0 = args.sc[pi] + ((size_t)nt0 * nkb) * 16u;
    const uint16_t *sc1 = sc0 + (size_t)nkb * 16u;
    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1 = w0 + (size_t)ng * 32u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 ua = q4_nt_load_u4(w0 + (size_t)k_start * 32u + lane);
        _Float16 h0 = __builtin_bit_cast(_Float16, sc0[(size_t)(k_start >> 2u) * 16u + (uint32_t)lane16]);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint4 ub = q4_nt_load_u4(w1 + (size_t)kg * 32u + lane);
            const _Float16 h1 = __builtin_bit_cast(_Float16, sc1[(size_t)(kg >> 2u) * 16u + (uint32_t)lane16]);

            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av0, q4_dequant_i8x8_to_f16x8((uint64_t)ua.x | ((uint64_t)ua.y << 32u), h0), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av1, q4_dequant_i8x8_to_f16x8((uint64_t)ua.z | ((uint64_t)ua.w << 32u), h0), acc0);

            const uint32_t kg_n = kg + k_step;
            uint4 ua_n = ua;
            _Float16 h0_n = h0;
            if (kg_n < ng) {
                ua_n = q4_nt_load_u4(w0 + (size_t)kg_n * 32u + lane);
                h0_n = __builtin_bit_cast(_Float16, sc0[(size_t)(kg_n >> 2u) * 16u + (uint32_t)lane16]);
            }
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av0, q4_dequant_i8x8_to_f16x8((uint64_t)ub.x | ((uint64_t)ub.y << 32u), h1), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av1, q4_dequant_i8x8_to_f16x8((uint64_t)ub.z | ((uint64_t)ub.w << 32u), h1), acc1);
            ua = ua_n; h0 = h0_n;
        }
    }

    const uint32_t col0 = (nt0 << 4u);
    void *y_out = args.y[pi];
    if constexpr (M1) {
        __shared__ float s_red1[NW_K][32];
        if (khalf == 0) { s_red1[wave][lane16] = acc0[0]; s_red1[wave][16 + lane16] = acc1[0]; }
        __syncthreads();
        if (wave == 0) {
            float tot = s_red1[0][lane];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane];
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col0 + (uint32_t)lane] = tot;
            else static_cast<uint16_t *>(y_out)[col0 + (uint32_t)lane] = q4_f32_to_bf16(tot);
        }
        return;
    }

    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][M8 ? 8 : 16][32];
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][r0 + e][lane16] = acc0[e];
            s_red[wave][r0 + e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();
    if constexpr (M8) {
        if (wave == 0) {
            const uint32_t col = col0 + (uint32_t)lane;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((uint32_t)e < M) {
                    float tot = s_red[0][e][lane];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][e][lane];
                    const size_t idx = (size_t)e * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    } else if (wave < 2) {
        const uint32_t col = col0 + (uint32_t)(wave * 16 + lane16);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = (uint32_t)(r0 + e);
            if (r < M) {
                float tot = s_red[0][r][wave * 16 + lane16];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][wave * 16 + lane16];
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

#include "q4_hip_tiled_i8_w128_large.hpp"

#endif /* Q4_HIP_TILED_I8_W128_HPP */
