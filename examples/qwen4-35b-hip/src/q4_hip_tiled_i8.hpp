/*
 * q4_hip_tiled_i8.hpp — Pass 9 Coalesced RDNA4 (gfx1201) WMMA-Tiled INT8_W32 Layout,
 * Load-Time GPU Converters (INT8_W32 -> TILED and EXL3 k_bits=8 -> TILED), and
 * Zero-Overhead 100%-Coalesced FP16 WMMA Projection Kernels (M=1..16 and M>16).
 *
 * Layout of Q4_PROJ_INT8_W32_TILED (N%16==0, K%32==0):
 *   w:   uint64_t[N/16, K/32, 2(sub), 32(lane)]  (1 byte/weight, 256B coalesced per tile!)
 *   suh: uint16_t[N/16, K/32, 16(lane16)]        (FP16 scale per 32-weight group)
 */
#ifndef Q4_HIP_TILED_I8_HPP
#define Q4_HIP_TILED_I8_HPP

/* Included by q4_hip_exl3.hpp after EXL3 & dense primitives are defined. */

/* ========================================================================= */
/* 1. Load-Time GPU Packers: Row-Major INT8_W32 & EXL3 k_bits=8 -> TILED     */
/* ========================================================================= */

__global__ void __launch_bounds__(32) q4_pack_i8_w32_to_tiled_kernel(
    const int8_t   *__restrict__ src_w,   /* [N, K] */
    const uint16_t *__restrict__ src_sc,  /* [N, K/32] F16 */
    uint64_t       *__restrict__ dst_w,   /* [N/16, K/32, 2, 32] */
    uint16_t       *__restrict__ dst_sc,  /* [N/16, K/32, 16] F16 */
    uint32_t        K,
    uint32_t        ng
) {
    const uint32_t nt = blockIdx.x;
    const uint32_t kg = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t lane16 = lane & 15u;
    const uint32_t khalf = lane >> 4u;
    const uint32_t row = nt * 16u + lane16;
    const size_t tg = (size_t)nt * ng + kg;

    if (khalf == 0u) dst_sc[tg * 16u + lane16] = src_sc[(size_t)row * ng + kg];
#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
        const uint32_t k0 = kg * 32u + sub * 16u + khalf * 8u;
        dst_w[(tg * 2u + sub) * 32u + lane] =
            *reinterpret_cast<const uint64_t *>(src_w + (size_t)row * K + k0);
    }
}

/* Pack TILED INT8_W32 -> TILED INT4_W32 (symmetric [-7..+7], 2x smaller, 100% coalesced). */
__global__ void __launch_bounds__(32) q4_pack_tiled_i8_to_i4_kernel(
    const uint64_t *__restrict__ src_w,   /* [N/16, K/32, 2, 32] */
    const uint16_t *__restrict__ src_sc,  /* [N/16, K/32, 16] F16 */
    uint32_t       *__restrict__ dst_w,   /* [N/16, K/32, 2, 32] */
    uint16_t       *__restrict__ dst_sc,  /* [N/16, K/32, 16] F16 */
    uint32_t        ng
) {
    const uint32_t nt = blockIdx.x;
    const uint32_t kg = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t lane16 = lane & 15u;
    const size_t tg = (size_t)nt * ng + kg;

    const float s8 = q4_f16_to_f32(src_sc[tg * 16u + lane16]);
    const uint64_t r0 = src_w[(tg * 2u + 0u) * 32u + lane];
    const uint64_t r1 = src_w[(tg * 2u + 1u) * 32u + lane];
    int am = 0;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        int a0 = abs((int)(int8_t)((r0 >> (b * 8)) & 0xFFu));
        int a1 = abs((int)(int8_t)((r1 >> (b * 8)) & 0xFFu));
        if (a0 > am) am = a0;
        if (a1 > am) am = a1;
    }
    const int partner = __shfl_xor(am, 16, 32);
    if (partner > am) am = partner;
    const float amax = (float)am * s8;
    const _Float16 hs = (amax > 0.0f) ? (_Float16)(amax / 7.0f) : (_Float16)1.0f;
    const float inv = (amax > 0.0f) ? (s8 / (float)hs) : 0.0f;
    if (lane < 16u) dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);

    auto pack8 = [&](uint64_t r) -> uint32_t {
        uint32_t p = 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            int qlo = (int)rintf((float)(int8_t)((r >> (b * 8)) & 0xFFu) * inv);
            int qhi = (int)rintf((float)(int8_t)((r >> ((b + 4) * 8)) & 0xFFu) * inv);
            qlo = (qlo > 7) ? 7 : ((qlo < -7) ? -7 : qlo);
            qhi = (qhi > 7) ? 7 : ((qhi < -7) ? -7 : qhi);
            p |= ((uint32_t)(qlo + 8) | ((uint32_t)(qhi + 8) << 4u)) << (uint32_t)(b * 8);
        }
        return p;
    };
    dst_w[(tg * 2u + 0u) * 32u + lane] = pack8(r0);
    dst_w[(tg * 2u + 1u) * 32u + lane] = pack8(r1);
}

/* Step 1 of EXL3 k_bits=8 -> TILED: decode [N_chunk, K] tiles + apply K-axis fwht128 * suh */
__global__ void __launch_bounds__(128) q4_exl3_k8_fwht_k_kernel(
    const uint32_t *__restrict__ trellis,
    const uint16_t *__restrict__ suh,
    float          *__restrict__ w_tmp, /* [N_chunk, K] F32 */
    uint32_t        n_base,
    uint32_t        N_total,
    uint32_t        K
) {
    constexpr int TW = 64;
    const uint32_t nt_local = blockIdx.x;
    const uint32_t nt_glob = (n_base >> 4u) + nt_local;
    const uint32_t kb = blockIdx.y;
    const uint32_t k_base = kb * 128u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t n_tiles = N_total >> 4u;
    const size_t k_stride_u32 = (size_t)n_tiles * TW;
    const Q4Exl3LaneWin<8> win(lane);

    __shared__ float s_tmp[16][128];

#pragma unroll
    for (uint32_t u = 0u; u < 2u; ++u) {
        const uint32_t kt_in = (uint32_t)wave * 2u + u;
        const uint32_t kt = kb * 8u + kt_in;
        uint32_t reg[2];
        q4_exl3_load_reg<8>(trellis + (size_t)kt * k_stride_u32 + (size_t)nt_glob * TW, lane, reg);
        uint32_t own[4];
        q4_exl3_decode_reg<8>(reg, win, own);
        const q4_f16x8 hv = __builtin_bit_cast(q4_f16x8, own);
        const uint32_t k_loc = kt_in * 16u + (uint32_t)khalf * 8u;
#pragma unroll
        for (int e = 0; e < 8; ++e) s_tmp[col16][k_loc + (uint32_t)e] = (float)hv[e];
    }
    __syncthreads();

    for (uint32_t r = (uint32_t)wave; r < 16u; r += 4u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_tmp[r][lane * 4 + j];
        q4_fwht128(v, lane);
        float *dst = w_tmp + (size_t)(nt_local * 16u + r) * K + k_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            dst[idx] = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(suh[k_base + idx]);
        }
    }
}

/* Step 2 of EXL3 k_bits=8 -> TILED: N-axis fwht128 * svh + quantize directly into TILED INT8_W32 */
__global__ void __launch_bounds__(128) q4_fwht_n_quant_tiled_i8_kernel(
    const float    *__restrict__ w_tmp,  /* [N_chunk, K] F32 */
    const uint16_t *__restrict__ svh,    /* [N_total] F16 */
    uint64_t       *__restrict__ dst_w,  /* [N_total/16, K/32, 2, 32] */
    uint16_t       *__restrict__ dst_sc, /* [N_total/16, K/32, 16] F16 */
    uint32_t        n_base,
    uint32_t        K,
    uint32_t        ng
) {
    const uint32_t nb_local = blockIdx.x;
    const uint32_t n_loc0 = nb_local * 128u;
    const uint32_t n_glob0 = n_base + n_loc0;
    const uint32_t kg = blockIdx.y;
    const uint32_t k0 = kg * 32u;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;

    __shared__ float s_blk[32][128];

    for (uint32_t r = (uint32_t)wave; r < 128u; r += 4u) {
        s_blk[lane][r] = w_tmp[(size_t)(n_loc0 + r) * K + k0 + (uint32_t)lane];
    }
    __syncthreads();

    for (uint32_t kc = (uint32_t)wave; kc < 32u; kc += 4u) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = s_blk[kc][lane * 4 + j];
        q4_fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t idx = (uint32_t)(lane * 4 + j);
            s_blk[kc][idx] = (v[j] * Q4_HAD_SCALE) * q4_f16_to_f32(svh[n_glob0 + idx]);
        }
    }
    __syncthreads();

    const uint32_t r = threadIdx.x; /* 0..127 */
    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        float x = s_blk[c][r];
        vals[c] = x;
        amax = fmaxf(amax, fabsf(x));
    }
    const _Float16 hs = (amax > 0.0f) ? (_Float16)(amax / 127.0f) : (_Float16)1.0f;
    const float inv = (amax > 0.0f) ? (1.0f / (float)hs) : 0.0f;
    const uint32_t nt_glob = (n_glob0 >> 4u) + (r >> 4u);
    const uint32_t lane16 = r & 15u;
    const size_t tg = (size_t)nt_glob * ng + kg;
    dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);

#pragma unroll
    for (uint32_t sub = 0u; sub < 2u; ++sub) {
#pragma unroll
        for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
            uint64_t pack = 0u;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                int qi = (int)rintf(vals[sub * 16u + khalf * 8u + (uint32_t)b] * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                pack |= ((uint64_t)(uint8_t)(int8_t)qi) << (uint32_t)(b * 8);
            }
            dst_w[(tg * 2u + sub) * 32u + (khalf * 16u + lane16)] = pack;
        }
    }
}

static inline SfStatus q4_convert_proj_to_tiled_i8(
    Q4DevProj *p, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    if (p->kind == Q4_PROJ_INT8_W32 && (p->N & 15u) == 0u && (p->K & 31u) == 0u) {
        const uint32_t ng = p->K >> 5u;
        void *nw = nullptr, *ns = nullptr;
        Q4_HIP_CK(hipMalloc(&nw, (size_t)p->N * p->K), err, err_cap);
        Q4_HIP_CK(hipMalloc(&ns, (size_t)p->N * ng * 2u), err, err_cap);
        q4_pack_i8_w32_to_tiled_kernel<<<dim3(p->N >> 4u, ng), 32, 0, stream>>>(
            (const int8_t *)p->w, (const uint16_t *)p->suh,
            (uint64_t *)nw, (uint16_t *)ns, p->K, ng
        );
        Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
        (void)hipFree(p->w);
        (void)hipFree(p->suh);
        p->w = nw;
        p->suh = ns;
        p->kind = Q4_PROJ_INT8_W32_TILED;
        return SF_OK;
    }
    if (p->kind == Q4_PROJ_EXL3 && p->k_bits == 8u && (p->N & 127u) == 0u && (p->K & 127u) == 0u) {
        const uint32_t ng = p->K >> 5u;
        const uint32_t chunk_n = (p->N < 4096u) ? p->N : 4096u;
        const size_t need = (size_t)chunk_n * p->K;
        if (*d_wtmp_cap < need) {
            if (*d_wtmp_cache != nullptr) (void)hipFree(*d_wtmp_cache);
            Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
            *d_wtmp_cap = need;
        }
        void *nw = nullptr, *ns = nullptr;
        const size_t w_bytes = (size_t)p->N * p->K;
        const size_t s_bytes = (size_t)p->N * ng * 2u;
        Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
        Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
        for (uint32_t n_base = 0u; n_base < p->N; n_base += chunk_n) {
            uint32_t cur_n = ((p->N - n_base) < chunk_n) ? (p->N - n_base) : chunk_n;
            q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, p->K >> 7u), 128, 0, stream>>>(
                (const uint32_t *)p->w, (const uint16_t *)p->suh, *d_wtmp_cache,
                n_base, p->N, p->K
            );
            q4_fwht_n_quant_tiled_i8_kernel<<<dim3(cur_n >> 7u, ng), 128, 0, stream>>>(
                *d_wtmp_cache, (const uint16_t *)p->svh,
                (uint64_t *)nw, (uint16_t *)ns, n_base, p->K, ng
            );
        }
        Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
        const size_t old_bytes = w_bytes + (size_t)p->K * 2u + (size_t)p->N * 2u;
        if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
        (void)hipFree(p->w);
        (void)hipFree(p->suh);
        (void)hipFree(p->svh);
        p->w = nw;
        p->suh = ns;
        p->svh = nullptr;
        p->k_bits = 0u;
        p->kind = Q4_PROJ_INT8_W32_TILED;
    }
    return SF_OK;
}

static inline SfStatus q4_clone_tiled_i8_to_i4(
    const Q4DevProj *src, Q4DevProj *dst, size_t *total_bytes,
    hipStream_t stream, char *err, size_t err_cap
) {
    memset(dst, 0, sizeof(*dst));
    if (src->kind != Q4_PROJ_INT8_W32_TILED || (src->N & 15u) != 0u || (src->K & 31u) != 0u) return SF_OK;
    const uint32_t ng = src->K >> 5u;
    const size_t w_bytes = ((size_t)src->N * src->K) >> 1u;
    const size_t s_bytes = (size_t)src->N * ng * 2u;
    void *nw = nullptr, *ns = nullptr;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    q4_pack_tiled_i8_to_i4_kernel<<<dim3(src->N >> 4u, ng), 32, 0, stream>>>(
        (const uint64_t *)src->w, (const uint16_t *)src->suh,
        (uint32_t *)nw, (uint16_t *)ns, ng
    );
    Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
    dst->kind = Q4_PROJ_INT4_W32_TILED;
    dst->K = src->K;
    dst->N = src->N;
    dst->w = nw;
    dst->suh = ns;
    if (total_bytes != nullptr) *total_bytes += w_bytes + s_bytes;
    return SF_OK;
}

static inline SfStatus q4_convert_proj_to_tiled_i4(
    Q4DevProj *p, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    SfStatus s = q4_convert_proj_to_tiled_i8(p, d_wtmp_cache, d_wtmp_cap, total_bytes, stream, err, err_cap);
    if (s != SF_OK || p->kind != Q4_PROJ_INT8_W32_TILED) return s;
    Q4DevProj tmp{};
    s = q4_clone_tiled_i8_to_i4(p, &tmp, nullptr, stream, err, err_cap);
    if (s != SF_OK) return s;
    const size_t old_w = (size_t)p->N * p->K;
    if (total_bytes != nullptr) *total_bytes -= (old_w >> 1u);
    (void)hipFree(p->w);
    (void)hipFree(p->suh);
    *p = tmp;
    return SF_OK;
}

/* ========================================================================= */
/* 2. Coalesced FP16 WMMA Kernels for TILED INT8_W32 & INT4_W32              */
/* ========================================================================= */

/* Bit-exact packed AFFINE-4x8 -> FP16x8 dequant (q in 0..15, sc_bi = lo16:sc | hi16:bias). */
static __device__ __forceinline__ q4_dense_f16x8 q4_dequant_a4x8_to_f16x8(uint32_t raw, uint32_t sc_bi) {
    const uint32_t u_lo = raw & 0x0F0F0F0Fu;
    const uint32_t u_hi = (raw >> 4u) & 0x0F0F0F0Fu;
    const _Float16 sc = __builtin_bit_cast(_Float16, (uint16_t)(sc_bi & 0xFFFFu));
    const _Float16 bi = __builtin_bit_cast(_Float16, (uint16_t)(sc_bi >> 16u));
    const q4_dense_f16x2 off = {(_Float16)-1024.0f, (_Float16)-1024.0f};
    const q4_dense_f16x2 sc2 = {sc, sc};
    const q4_dense_f16x2 bi2 = {bi, bi};
    const q4_dense_f16x2 h01 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04010400u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h23 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_lo, 0x04030402u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h45 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04010400u)) + off) * sc2 + bi2;
    const q4_dense_f16x2 h67 = (__builtin_bit_cast(q4_dense_f16x2, __builtin_amdgcn_perm(0x64646464u, u_hi, 0x04030402u)) + off) * sc2 + bi2;
    uint4 pack;
    pack.x = __builtin_bit_cast(uint32_t, h01);
    pack.y = __builtin_bit_cast(uint32_t, h23);
    pack.z = __builtin_bit_cast(uint32_t, h45);
    pack.w = __builtin_bit_cast(uint32_t, h67);
    return __builtin_bit_cast(q4_dense_f16x8, pack);
}

struct Q4TiledI8MultiArgs {
    const void     *w[4];
    const uint16_t *sc[4];
    void           *y[4];
    uint32_t        N[4];
    uint32_t        nt_off[5];
    uint32_t        count;
};

/*
 * 100% Coalesced Multi-Output FP16 WMMA Kernel for M = 1..16 (BITS = 8 or 4, 2-deep prefetch)!
 *   - M1 == 1: tiny 256-512B LDS s_red for max CU occupancy on M=1 decode.
 *   - NW_K == 4 or 8: 1 N-tile = 16 cols/block, intra-block Split-K.
 */
template <int BITS, int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_multi_m16_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const bool m_valid = (M_MODE == 1) ? (lane16 == 0) : ((M_MODE == 8) ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M));
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    using S_t = typename std::conditional<(BITS == 40), uint32_t, uint16_t>::type;
    const S_t *sc_base = reinterpret_cast<const S_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step  = (uint32_t)NW_K;
    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (k_start < ng) {
        using W_t = typename std::conditional<(BITS == 4 || BITS == 40), uint32_t, uint64_t>::type;
        const W_t *w_base = static_cast<const W_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
        S_t sc_cur = __builtin_nontemporal_load(sc_base + (size_t)k_start * 16u + (uint32_t)lane16);
        W_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + lane);
        W_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)k_start * 64u + 32u + lane);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_nxt = kg + k_step;
            S_t sc_nxt = sc_cur;
            W_t r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kg_nxt < ng) {
                sc_nxt = __builtin_nontemporal_load(sc_base + (size_t)kg_nxt * 16u + (uint32_t)lane16);
                const W_t *wtn = w_base + (size_t)kg_nxt * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane);
                r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            const uint32_t k_grp = kg << 5u;
            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0};
            q4_dense_f16x8 av1 = {0,0,0,0,0,0,0,0};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + k_grp + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            if constexpr (BITS == 40) {
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_a4x8_to_f16x8(r0_cur, sc_cur), acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_a4x8_to_f16x8(r1_cur, sc_cur), acc);
            } else if constexpr (BITS == 4) {
                const _Float16 hs = __builtin_bit_cast(_Float16, sc_cur);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i4x8_to_f16x8(r0_cur, hs), acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i4x8_to_f16x8(r1_cur, hs), acc);
            } else {
                const _Float16 hs = __builtin_bit_cast(_Float16, sc_cur);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(r0_cur, hs), acc);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(r1_cur, hs), acc);
            }
            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    if constexpr (M_MODE == 1) {
        __shared__ float s_red1[NW_K][16];
        if (khalf == 0) s_red1[wave][lane16] = acc[0];
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            float tot = s_red1[0][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane16];
            void *y_out = args.y[pi];
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col] = tot;
            else static_cast<uint16_t *>(y_out)[col] = q4_f32_to_bf16(tot);
        }
        return;
    }
    if constexpr (M_MODE == 8) {
        __shared__ float s_red8[NW_K][8][16];
        if (khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red8[wave][e][lane16] = acc[e];
        }
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            void *y_out = args.y[pi];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if ((uint32_t)e < M) {
                    float tot = s_red8[0][e][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red8[w][e][lane16];
                    const size_t idx = (size_t)e * N + col;
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = tot;
                    else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
        return;
    }

    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][16][16];
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[e];
    __syncthreads();

    if (wave == 0) {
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

#include "q4_hip_tiled_i8_nt2.hpp"
#include "q4_hip_tiled_i8_prefill.hpp"
#include "q4_hip_a4_m64.hpp"
#include "q4_hip_tiled_iu8.hpp"
#include "q4_hip_tiled_i8_w128.hpp"

template <int BITS, int OUT_F32>
static inline void q4_project_tiled_bits_multi(
    const uint16_t  *x_bf16,
    const Q4DevProj *const *ps,
    void            *const *ys,
    uint32_t         count,
    uint32_t         M,
    hipStream_t      stream,
    void            *xh_scratch = nullptr,
    int              pre_quant = 0
) {
    uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < count; ++i) tot_nt += (ps[i]->N >> 4u);
    if (M <= 64u) {
        Q4TiledI8MultiArgs args{};
        args.count = count;
        tot_nt = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            args.w[i] = ps[i]->w;
            args.sc[i] = (const uint16_t *)ps[i]->suh;
            args.y[i] = ys[i];
            args.N[i] = ps[i]->N;
            args.nt_off[i] = tot_nt;
            tot_nt += (ps[i]->N >> 4u);
        }
        args.nt_off[count] = tot_nt;
        if constexpr (BITS == 8) {
            if (q4_project_tiled_iu8_multi<OUT_F32>(x_bf16, args, tot_nt, M, ps[0]->K, xh_scratch, stream, pre_quant)) return;
        }
        if constexpr (BITS == 40) {
            if (M > 32u) {
                if (tot_nt <= 192u) {
                    q4_a4_multi_m64_n16_kernel<OUT_F32><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                    return;
                }
                bool all_n64 = true;
                for (uint32_t i = 0u; i < count; ++i) if ((args.N[i] & 63u) != 0u) all_n64 = false;
                if (all_n64) {
                    q4_a4_multi_m64_kernel<OUT_F32><<<tot_nt >> 2u, 256, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                    return;
                }
            }
        }
        if (M <= 32u || tot_nt < 256u) {
            const bool use_8w = (tot_nt <= 128u && (ps[0]->K >> 5u) >= 32u);
            if (M == 1u) {
                if (use_8w) q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 8, 1><<<tot_nt, 256, 0, stream>>>(x_bf16, args, 1u, ps[0]->K);
                else q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 4, 1><<<tot_nt, 128, 0, stream>>>(x_bf16, args, 1u, ps[0]->K);
            } else if (M <= 16u) {
                bool all_n32 = (tot_nt >= 256u);
                for (uint32_t i = 0u; all_n32 && i < count; ++i) if ((args.N[i] & 31u) != 0u) all_n32 = false;
                if (all_n32) {
                    if (M <= 8u) q4_tiled_i8_multi_m16_nt2_kernel<BITS, OUT_F32, 4, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                    else q4_tiled_i8_multi_m16_nt2_kernel<BITS, OUT_F32, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                } else if (M <= 8u) {
                    if (use_8w) q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 8, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                    else q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 4, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                } else {
                    if (use_8w) q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 8, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                    else q4_tiled_i8_multi_m16_kernel<BITS, OUT_F32, 4, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                }
            } else {
                dim3 g32(tot_nt, (M + 31u) >> 5u);
                if (use_8w) q4_tiled_i8_multi_m32_kernel<BITS, OUT_F32, 8><<<g32, 256, 0, stream>>>(x_bf16, args, M, ps[0]->K);
                else q4_tiled_i8_multi_m32_kernel<BITS, OUT_F32, 4><<<g32, 128, 0, stream>>>(x_bf16, args, M, ps[0]->K);
            }
            return;
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        dim3 g((ps[i]->N + 127u) / 128u, (M + 127u) / 128u);
        q4_tiled_i8_wmma_lds_prefill_kernel<BITS, OUT_F32><<<g, 256, 0, stream>>>(
            x_bf16, ps[i]->w, (const uint16_t *)ps[i]->suh,
            ys[i], M, ps[i]->K, ps[i]->N
        );
    }
}

template <int OUT_F32>
static inline void q4_project_tiled_i8_multi(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, hipStream_t stream, void *xh_scratch = nullptr, int pre_quant = 0
) {
    if (ps[0]->kind == Q4_PROJ_INT8_W128_TILED)
        q4_project_tiled_i8_w128_multi<OUT_F32>(x_bf16, ps, ys, count, M, stream, xh_scratch, pre_quant);
    else if (ps[0]->kind == Q4_PROJ_AFFINE4_W32_TILED)
        q4_project_tiled_bits_multi<40, OUT_F32>(x_bf16, ps, ys, count, M, stream, xh_scratch, pre_quant);
    else if (ps[0]->kind == Q4_PROJ_INT4_W32_TILED)
        q4_project_tiled_bits_multi<4, OUT_F32>(x_bf16, ps, ys, count, M, stream, xh_scratch, pre_quant);
    else
        q4_project_tiled_bits_multi<8, OUT_F32>(x_bf16, ps, ys, count, M, stream, xh_scratch, pre_quant);
}

#endif /* Q4_HIP_TILED_I8_HPP */
