/*
 * q4_hip_tiled_i8_w128.hpp — 128-bit Coalesced (`uint4`), Per-Channel Scaled Kernels
 * for 8-bit EXL3 Dense Projections (GDN/QSA/PLE) on RDNA4 (gfx1201):
 *   - Layout of Q4_PROJ_INT8_W128_TILED (N % 128 == 0, K % 128 == 0):
 *       w:   uint4[N/16, K/32, 32(lane)] (16B/lane = 512B global_load_b128/wave!)
 *       suh: uint16_t[N]                 (FP16 per-channel scale -> loaded once per tile!)
 *   - M = 1..32: zero-prequant FP16 WMMA with 128-bit ping-pong weight loads.
 *   - M = 33..64: 2-M-wave LDS weight-sharing pure-int32 iu8 WMMA (1x HBM read!).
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

__global__ void __launch_bounds__(256) q4_row_amax_f32_to_f16_kernel(
    const float *__restrict__ w_tmp,
    uint16_t    *__restrict__ dst_sc,
    uint32_t     n_base,
    uint32_t     K
) {
    const uint32_t r = blockIdx.x;
    const float *rp = w_tmp + (size_t)r * K;
    float amax = 0.0f;
    for (uint32_t k = threadIdx.x; k < K; k += 256u) {
        amax = fmaxf(amax, fabsf(rp[k]));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    __shared__ float sm[8];
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = amax;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const _Float16 hs = (m > 0.0f) ? (_Float16)(m / 127.0f) : (_Float16)1.0f;
        dst_sc[n_base + r] = __builtin_bit_cast(uint16_t, hs);
    }
}

__global__ void __launch_bounds__(128) q4_pack_f32_to_tiled_i8_w128_kernel(
    const float    *__restrict__ w_tmp,
    uint4          *__restrict__ dst_w,
    const uint16_t *__restrict__ dst_sc,
    uint32_t        n_base,
    uint32_t        K
) {
    const uint32_t nt_loc = blockIdx.x;
    const uint32_t nt_glob = (n_base >> 4u) + nt_loc;
    const uint32_t kb = blockIdx.y;
    const uint32_t ng = K >> 5u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t lane16 = (uint32_t)(lane & 15);
    const uint32_t khalf = (uint32_t)(lane >> 4);
    const uint32_t kg = kb * 4u + (uint32_t)wave;
    const float *rp = w_tmp + (size_t)(nt_loc * 16u + lane16) * K + (size_t)kg * 32u + (size_t)khalf * 8u;

    const _Float16 hs = __builtin_bit_cast(_Float16, dst_sc[nt_glob * 16u + lane16]);
    const float sc_f = (float)hs;
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

    float v0[8], v1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v0[i] = rp[i];
        v1[i] = rp[16 + i];
    }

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
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap,
    std::vector<void *> *defer_free = nullptr
) {
    if (p->kind != Q4_PROJ_EXL3 || p->k_bits != 8u || (p->N & 127u) != 0u || (p->K & 127u) != 0u)
        return q4_convert_proj_to_tiled_i8(p, d_wtmp_cache, d_wtmp_cap, total_bytes, stream, err, err_cap);
    const uint32_t nkb = p->K >> 7u;
    const uint32_t chunk_n = (p->N < 4096u) ? p->N : 4096u;
    const size_t need = (size_t)chunk_n * p->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) {
            if (defer_free != nullptr) defer_free->push_back(*d_wtmp_cache);
            else (void)hipFree(*d_wtmp_cache);
        }
        Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
        *d_wtmp_cap = need;
    }
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)p->N * p->K;
    const size_t s_bytes = (size_t)p->N * 2u;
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
        q4_row_amax_f32_to_f16_kernel<<<cur_n, 256, 0, stream>>>(
            *d_wtmp_cache, (uint16_t *)ns, n_base, p->K
        );
        q4_pack_f32_to_tiled_i8_w128_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, p->K
        );
    }
    const size_t old_bytes = w_bytes + (size_t)p->K * 2u + (size_t)p->N * 2u;
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    if (defer_free != nullptr) {
        if (p->w) defer_free->push_back(p->w);
        if (p->suh) defer_free->push_back(p->suh);
        if (p->svh) defer_free->push_back(p->svh);
    } else {
        Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
        (void)hipFree(p->w); (void)hipFree(p->suh); (void)hipFree(p->svh);
    }
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_PROJ_INT8_W128_TILED;
    return SF_OK;
}

/* ========================================================================= */
/* 2. Pre-Quantize BF16 x[M, K] -> Coalesced uint4[ng, M_tiles, 32] (M<=64)  */
/* ========================================================================= */

__global__ void __launch_bounds__(256) q4_quant_x_i8_w128_kernel(
    const uint16_t *__restrict__ x_bf16,
    uint2          *__restrict__ x_q_u2,
    float          *__restrict__ x_sc,
    uint32_t        M,
    uint32_t        K
) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    const uint32_t n8 = K >> 3u, m_tiles = (M + 15u) >> 4u;
    const uint32_t mt = r >> 4u, r16 = r & 15u;
    auto dst_idx = [&](uint32_t i) -> size_t {
        const uint32_t kg = i >> 2u, sub = (i >> 1u) & 1u, khalf = i & 1u;
        return ((((size_t)kg * m_tiles + mt) * 32u + (khalf * 16u + r16)) * 2u) + sub;
    };
    if (r >= M) {
        if (tid == 0u) x_sc[r] = 0.0f;
        for (uint32_t i = tid; i < n8; i += 256u) x_q_u2[dst_idx(i)] = make_uint2(0u, 0u);
        return;
    }
    const uint16_t *row = x_bf16 + (size_t)r * K;
    const bool cached = (n8 <= 512u);
    uint4 c0{}, c1{};

    auto u4_amax = [](uint4 u, float a) -> float {
        a = fmaxf(a, fmaxf(fabsf(__uint_as_float(u.x << 16u)), fabsf(__uint_as_float(u.x & 0xFFFF0000u))));
        a = fmaxf(a, fmaxf(fabsf(__uint_as_float(u.y << 16u)), fabsf(__uint_as_float(u.y & 0xFFFF0000u))));
        a = fmaxf(a, fmaxf(fabsf(__uint_as_float(u.z << 16u)), fabsf(__uint_as_float(u.z & 0xFFFF0000u))));
        return fmaxf(a, fmaxf(fabsf(__uint_as_float(u.w << 16u)), fabsf(__uint_as_float(u.w & 0xFFFF0000u))));
    };
    float amax = 0.0f;
    if (cached) {
        if (tid < n8) { c0 = *reinterpret_cast<const uint4 *>(row + (size_t)tid * 8u); amax = u4_amax(c0, amax); }
        if (tid + 256u < n8) { c1 = *reinterpret_cast<const uint4 *>(row + (size_t)(tid + 256u) * 8u); amax = u4_amax(c1, amax); }
    } else {
        for (uint32_t i = tid; i < n8; i += 256u) amax = u4_amax(*reinterpret_cast<const uint4 *>(row + (size_t)i * 8u), amax);
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
        x_sc[r] = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = (sm[0] > 1e-12f) ? (127.0f / sm[0]) : 0.0f;

    auto emit = [&](uint32_t i, uint4 u) {
        const uint2 qv = make_uint2(
            q4_iu8_pack_i8x4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                             __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u), inv),
            q4_iu8_pack_i8x4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                             __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u), inv)
        );
        x_q_u2[dst_idx(i)] = qv;
    };
    if (cached) {
        if (tid < n8) emit(tid, c0);
        if (tid + 256u < n8) emit(tid + 256u, c1);
    } else {
        for (uint32_t i = tid; i < n8; i += 256u) emit(i, *reinterpret_cast<const uint4 *>(row + (size_t)i * 8u));
    }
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
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    bool mv[MT];
    q4_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mv[mt] = M1 ? (lane16 == 0) : (M8 ? (lane16 < (int)M && lane16 < 8) : (m0 + (uint32_t)(mt * 16 + lane16) < M));
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const _Float16 hs = __builtin_bit_cast(_Float16, args.sc[pi][(nt << 4u) + (uint32_t)lane16]);
    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 wc0 = q4_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        uint4 wc1 = (k_start + k_step < ng) ? q4_nt_load_u4(w_base + (size_t)(k_start + k_step) * 32u + lane) : wc0;

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n2 = kg + 2u * k_step;
            uint4 wn2 = wc1;
            if (kg_n2 < ng) wn2 = q4_nt_load_u4(w_base + (size_t)kg_n2 * 32u + lane);
            const uint64_t r0 = (uint64_t)wc0.x | ((uint64_t)wc0.y << 32u);
            const uint64_t r1 = (uint64_t)wc0.z | ((uint64_t)wc0.w << 32u);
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
            wc0 = wc1;
            wc1 = wn2;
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
    const uint32_t ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    const bool m_valid = M1 ? (lane16 == 0) : (M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M));
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const _Float16 h0 = __builtin_bit_cast(_Float16, args.sc[pi][(nt0 << 4u) + (uint32_t)lane16]);
    const _Float16 h1 = __builtin_bit_cast(_Float16, args.sc[pi][((nt0 + 1u) << 4u) + (uint32_t)lane16]);
    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1 = w0 + (size_t)ng * 32u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 ua = q4_nt_load_u4(w0 + (size_t)k_start * 32u + lane);
        uint4 ub = q4_nt_load_u4(w1 + (size_t)k_start * 32u + lane);
        const uint16_t *x_base = x_bf16 + (size_t)lane16 * K + (uint32_t)(khalf * 8);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 ua_n = ua, ub_n = ub;
            if (kg_n < ng) {
                ua_n = q4_nt_load_u4(w0 + (size_t)kg_n * 32u + lane);
                ub_n = q4_nt_load_u4(w1 + (size_t)kg_n * 32u + lane);
            }
            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
            if (m_valid) {
                const uint16_t *xp = x_base + (kg << 5u);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av0, q4_dequant_i8x8_to_f16x8((uint64_t)ua.x | ((uint64_t)ua.y << 32u), h0), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av1, q4_dequant_i8x8_to_f16x8((uint64_t)ua.z | ((uint64_t)ua.w << 32u), h0), acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av0, q4_dequant_i8x8_to_f16x8((uint64_t)ub.x | ((uint64_t)ub.y << 32u), h1), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av1, q4_dequant_i8x8_to_f16x8((uint64_t)ub.z | ((uint64_t)ub.w << 32u), h1), acc1);
            ua = ua_n;
            ub = ub_n;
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
