/*
 * q4_tp2_w128_i8.hpp — TP=2 128-bit Coalesced (`uint4`), Per-Channel Scaled INT8 Kernels
 * for 8-bit EXL3 Dense Projections (GDN/QSA) on RDNA4 (gfx1201):
 *   - M = 1..32: zero-prequant FP16 WMMA with 128-bit ping-pong weight loads (1x scale load/tile).
 *   - M = 33..64: 2-M-wave LDS weight-sharing pure-INT32 iu8 WMMA (1x HBM read, 1x epilogue scale).
 *   - M > 64: 256x256 BK=64 (512T) & 256x128 BK=32 (256T) pure-INT32 iu8 WMMA prefill.
 */
#ifndef Q4_TP2_W128_I8_HPP
#define Q4_TP2_W128_I8_HPP

#include "q4_tp2_w128_prefill.hpp"

static constexpr uint32_t Q4_TP2_PROJ_INT8_W128 = 100u;
struct Q4Tp2W128P2p {
    uint16_t *peer_recv; uint32_t *peer_flag; uint32_t *dev_epoch; uint32_t *dev_block_done; size_t slot_u16;
};
typedef uint32_t q4_tp2_w128_u32x4 __attribute__((ext_vector_type(4)));
typedef int      q4_tp2_w128_i32x2 __attribute__((ext_vector_type(2)));
typedef int      q4_tp2_w128_i32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint4 q4_tp2_nt_load_u4(const uint4 *p) {
    const q4_tp2_w128_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const q4_tp2_w128_u32x4 *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
static __device__ __forceinline__ uint32_t q4_tp2_pack_i8x4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ void q4_tp2_w128_p2p_signal(const Q4Tp2W128P2p &p2p, uint32_t ep) {
    const uint32_t prev = __scoped_atomic_fetch_add(p2p.dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    if (prev == gridDim.x - 1u) {
        __scoped_atomic_store_n(p2p.dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        __atomic_store_n(p2p.peer_flag + 64u, ep, __ATOMIC_RELEASE);
    }
}
__global__ void __launch_bounds__(128) q4_tp2_fwht_n_inplace_k(
    float *__restrict__ w_tmp, const uint16_t *__restrict__ svh, uint32_t n_base, uint32_t K
) {
    const uint32_t n_loc0 = blockIdx.x * 128u, n_glob0 = n_base + n_loc0, k0 = blockIdx.y * 32u;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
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

__global__ void __launch_bounds__(256) q4_tp2_row_amax_f32_to_f16_k(
    const float *__restrict__ w_tmp, uint16_t *__restrict__ dst_sc, uint32_t n_base, uint32_t K
) {
    const uint32_t r = blockIdx.x;
    const float *rp = w_tmp + (size_t)r * K;
    float amax = 0.0f;
    for (uint32_t k = threadIdx.x; k < K; k += 256u) amax = fmaxf(amax, fabsf(rp[k]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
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

__global__ void __launch_bounds__(128) q4_tp2_pack_f32_to_w128_k(
    const float *__restrict__ w_tmp, uint4 *__restrict__ dst_w,
    const uint16_t *__restrict__ dst_sc, uint32_t n_base, uint32_t K
) {
    const uint32_t nt_loc = blockIdx.x, nt_glob = (n_base >> 4u) + nt_loc;
    const uint32_t kb = blockIdx.y, ng = K >> 5u;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t lane16 = (uint32_t)(lane & 15), khalf = (uint32_t)(lane >> 4);
    const uint32_t kg = kb * 4u + (uint32_t)wave;
    const float *rp = w_tmp + (size_t)(nt_loc * 16u + lane16) * K + (size_t)kg * 32u + (size_t)khalf * 8u;

    const float sc_f = (float)__builtin_bit_cast(_Float16, dst_sc[nt_glob * 16u + lane16]);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    float v0[8], v1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { v0[i] = rp[i]; v1[i] = rp[16 + i]; }

    dst_w[((size_t)nt_glob * ng + kg) * 32u + (uint32_t)lane] = make_uint4(
        q4_tp2_pack_i8x4(v0[0], v0[1], v0[2], v0[3], inv),
        q4_tp2_pack_i8x4(v0[4], v0[5], v0[6], v0[7], inv),
        q4_tp2_pack_i8x4(v1[0], v1[1], v1[2], v1[3], inv),
        q4_tp2_pack_i8x4(v1[4], v1[5], v1[6], v1[7], inv)
    );
}

static inline SfStatus q4_tp2_convert_proj_to_w128(
    Q4DevProj *p, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    if (p == nullptr || p->kind != Q4_PROJ_EXL3 || p->k_bits != 8u
        || (p->N & 127u) != 0u || (p->K & 127u) != 0u) return SF_OK;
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
    const size_t s_bytes = (size_t)p->N * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    for (uint32_t n_base = 0u; n_base < p->N; n_base += chunk_n) {
        const uint32_t cur_n = ((p->N - n_base) < chunk_n) ? (p->N - n_base) : chunk_n;
        q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            (const uint32_t *)p->w, (const uint16_t *)p->suh, *d_wtmp_cache, n_base, p->N, p->K
        );
        q4_tp2_fwht_n_inplace_k<<<dim3(cur_n >> 7u, p->K >> 5u), 128, 0, stream>>>(
            *d_wtmp_cache, (const uint16_t *)p->svh, n_base, p->K
        );
        q4_tp2_row_amax_f32_to_f16_k<<<cur_n, 256, 0, stream>>>(
            *d_wtmp_cache, (uint16_t *)ns, n_base, p->K
        );
        q4_tp2_pack_f32_to_w128_k<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, p->K
        );
    }
    Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
    const size_t old_bytes = w_bytes + (size_t)p->K * 2u + (size_t)p->N * 2u;
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    (void)hipFree(p->w); (void)hipFree(p->suh); (void)hipFree(p->svh);
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_TP2_PROJ_INT8_W128;
    return SF_OK;
}

/* 2. M = 1..32 Zero-Prequant 128-bit Coalesced FP16 WMMA Kernels (1x scale load/tile!) */
template <int OUT_F32, int NW_K, int MT, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_fp16_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {}
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int M1 = (M_MODE == 1), M8 = (M_MODE == 8);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * (uint32_t)(MT * 16), g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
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
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 wc = q4_tp2_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 wn = wc;
            if (kg_n < ng) wn = q4_tp2_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
            const q4_dense_f16x8 bv0 = q4_dequant_i8x8_to_f16x8((uint64_t)wc.x | ((uint64_t)wc.y << 32u), hs);
            const q4_dense_f16x8 bv1 = q4_dequant_i8x8_to_f16x8((uint64_t)wc.z | ((uint64_t)wc.w << 32u), hs);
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
            wc = wn;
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
    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr && wave == 0) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }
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
                const uint32_t lr = (uint32_t)(r0 + e), r = m0 + (uint32_t)(mt * 16) + lr;
                if (r < M) {
                    float tot = s_red[0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][lr][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) {
                        static_cast<float *>(y_out)[idx] = tot;
                        if (p2p.peer_recv != nullptr)
                            p2p.peer_recv[p2p_off + idx] = __builtin_bit_cast(uint16_t, __float2half_rn(tot));
                    } else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr && wave == 0) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            if (lane == 0) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K; (void)p2p;
#endif
}

template <int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_fp16_nt2_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int M1 = (M_MODE == 1), M8 = (M_MODE == 8);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    const bool m_valid = M1 ? (lane16 == 0) : (M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M));
    q4_f32x8 acc0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}, acc1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const _Float16 h0 = __builtin_bit_cast(_Float16, args.sc[pi][(nt0 << 4u) + (uint32_t)lane16]);
    const _Float16 h1 = __builtin_bit_cast(_Float16, args.sc[pi][((nt0 + 1u) << 4u) + (uint32_t)lane16]);
    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1 = w0 + (size_t)ng * 32u;
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 ua = q4_tp2_nt_load_u4(w0 + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint4 ub = q4_tp2_nt_load_u4(w1 + (size_t)kg * 32u + lane);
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
            if (kg_n < ng) ua_n = q4_tp2_nt_load_u4(w0 + (size_t)kg_n * 32u + lane);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av0, q4_dequant_i8x8_to_f16x8((uint64_t)ub.x | ((uint64_t)ub.y << 32u), h1), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                av1, q4_dequant_i8x8_to_f16x8((uint64_t)ub.z | ((uint64_t)ub.w << 32u), h1), acc1);
            ua = ua_n;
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

/* 3. M = 33..64 LDS Weight-Sharing Pure-INT32 Native GFX12 iu8 WMMA (1x HBM read!) */
__global__ void __launch_bounds__(256) q4_tp2_quant_x_w128_k(
    const uint16_t *__restrict__ x_bf16, uint2 *__restrict__ x_q_u2,
    float *__restrict__ x_sc, uint32_t K
) {
    const uint32_t r = blockIdx.x, n8 = K >> 3u, ng = K >> 5u;
    const uint16_t *row = x_bf16 + (size_t)r * K;
    float amax = 0.0f;
    for (uint32_t i = threadIdx.x; i < n8; i += 256u)
        amax = q4_tp2_p128_u4_amax(*reinterpret_cast<const uint4 *>(row + (size_t)i * 8u), amax);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[8];
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = amax;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m; x_sc[r] = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = (sm[0] > 1e-12f) ? (127.0f / sm[0]) : 0.0f;
    for (uint32_t i = threadIdx.x; i < n8; i += 256u) {
        const uint4 u = *reinterpret_cast<const uint4 *>(row + (size_t)i * 8u);
        const uint2 qv = make_uint2(
            q4_tp2_pack_i8x4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                             __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u), inv),
            q4_tp2_pack_i8x4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                             __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u), inv)
        );
        const uint32_t kg = i >> 2u, sub = (i >> 1u) & 1u, khalf = i & 1u;
        x_q_u2[((((size_t)r * ng + kg) * 2u + khalf) * 2u) + sub] = qv;
    }
}

template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(2 * NW_K * 32) q4_tp2_w128_m64_k(
    const uint4 *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {}
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int mw = wave & 1, kw = wave >> 1, lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi], N = args.N[pi];
    const uint32_t nkb = K >> 7u, ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    const uint32_t m_base = (uint32_t)(mw * 32);
    const bool mv0 = (m_base + (uint32_t)lane16) < M;
    const bool mv1 = (m_base + 16u + (uint32_t)lane16) < M;
    q4_tp2_w128_i32x8 d0 = {0,0,0,0,0,0,0,0}, d1 = {0,0,0,0,0,0,0,0};

    __shared__ union {
        struct { uint4 w[2][NW_K][4][32]; } stg;
        float red[2][NW_K][16][16];
    } sm;

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    if ((uint32_t)kw < nkb) {
        const uint4 *w_kb = w_base + ((size_t)kw * 4u) * 32u;
        sm.stg.w[0][kw][mw * 2 + 0][lane] = q4_tp2_nt_load_u4(w_kb + (size_t)(mw * 2 + 0) * 32u + lane);
        sm.stg.w[0][kw][mw * 2 + 1][lane] = q4_tp2_nt_load_u4(w_kb + (size_t)(mw * 2 + 1) * 32u + lane);
    }

    uint32_t buf = 0u;
    for (uint32_t kb0 = 0u; kb0 < nkb; kb0 += (uint32_t)NW_K, buf ^= 1u) {
        __syncthreads();
        const uint32_t kb_nxt = kb0 + (uint32_t)NW_K + (uint32_t)kw;
        uint4 rn0{}, rn1{};
        if (kb_nxt < nkb) {
            const uint4 *w_kn = w_base + ((size_t)kb_nxt * 4u) * 32u;
            rn0 = q4_tp2_nt_load_u4(w_kn + (size_t)(mw * 2 + 0) * 32u + lane);
            rn1 = q4_tp2_nt_load_u4(w_kn + (size_t)(mw * 2 + 1) * 32u + lane);
        }
        const uint32_t kb = kb0 + (uint32_t)kw;
        if (kb < nkb) {
#pragma unroll
            for (uint32_t g = 0u; g < 4u; ++g) {
                const uint4 wc = sm.stg.w[buf][kw][g][lane];
                const q4_tp2_w128_i32x2 wb0 = {(int)wc.x, (int)wc.y}, wb1 = {(int)wc.z, (int)wc.w};
                const uint32_t kg = kb * 4u + g;
                q4_tp2_w128_i32x2 xa0 = {0,0}, xa1 = {0,0}, xb0 = {0,0}, xb1 = {0,0};
                if (mv0) {
                    const uint4 xv = x_q[((size_t)(m_base + (uint32_t)lane16) * ng + kg) * 2u + (uint32_t)khalf];
                    xa0 = {(int)xv.x, (int)xv.y}; xa1 = {(int)xv.z, (int)xv.w};
                }
                d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d0, false);
                d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d0, false);
                if (mv1) {
                    const uint4 xv = x_q[((size_t)(m_base + 16u + (uint32_t)lane16) * ng + kg) * 2u + (uint32_t)khalf];
                    xb0 = {(int)xv.x, (int)xv.y}; xb1 = {(int)xv.z, (int)xv.w};
                }
                d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb0, true, wb0, d1, false);
                d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xb1, true, wb1, d1, false);
            }
        }
        if (kb_nxt < nkb) {
            sm.stg.w[buf ^ 1u][kw][mw * 2 + 0][lane] = rn0;
            sm.stg.w[buf ^ 1u][kw][mw * 2 + 1][lane] = rn1;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    const float xs0 = (mv0 && khalf == 0) ? x_sc[m_base + (uint32_t)lane16] : 0.0f;
    const float xs1 = (mv1 && khalf == 0) ? x_sc[m_base + 16u + (uint32_t)lane16] : 0.0f;
    q4_f32x8 acc0, acc1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        acc0[e] = (float)d0[e] * (__shfl(xs0, khalf * 8 + e, 32) * wsc);
        acc1[e] = (float)d1[e] * (__shfl(xs1, khalf * 8 + e, 32) * wsc);
    }
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr && kw == 0) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }
    auto emit_tile = [&](const q4_f32x8 &acc, uint32_t row_off) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) sm.red[mw][kw][r0 + e][lane16] = acc[e];
        __syncthreads();
        if (kw == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e), r = m_base + row_off + lr;
                if (r < M) {
                    float tot = sm.red[mw][0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += sm.red[mw][w][lr][lane16];
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) {
                        static_cast<float *>(y_out)[idx] = tot;
                        if (p2p.peer_recv != nullptr)
                            p2p.peer_recv[p2p_off + idx] = __builtin_bit_cast(uint16_t, __float2half_rn(tot));
                    } else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    };
    emit_tile(acc0, 0u);
    emit_tile(acc1, 16u);
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            if (kw == 0) __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (threadIdx.x == 0u) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
        }
    }
#else
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K; (void)p2p;
#endif
}

template <int OUT_F32>
static inline int q4_tp2_w128_dispatch(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream,
    const Q4Tp2W128P2p *opt_p2p = nullptr
) {
    if (M == 0u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = ps[0]->K, nkb = K >> 7u;
    if ((K & 127u) != 0u) return 0;
    if (M > 64u) return q4_tp2_w128_prefill_group<OUT_F32>(x_bf16, ps, ys, count, M, sc, stream);
    const Q4Tp2W128P2p p2p = (opt_p2p != nullptr) ? *opt_p2p : Q4Tp2W128P2p{};

    Q4TiledI8MultiArgs args{};
    args.count = count;
    uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->K != K || (ps[i]->N & 15u) != 0u) return 0;
        args.w[i] = ps[i]->w; args.sc[i] = (const uint16_t *)ps[i]->suh;
        args.y[i] = ys[i]; args.N[i] = ps[i]->N; args.nt_off[i] = tot_nt;
        tot_nt += (ps[i]->N >> 4u);
    }
    args.nt_off[count] = tot_nt;

    const bool use_8w = (tot_nt <= 128u && nkb >= 16u);
    bool all_n32 = (tot_nt >= 256u && p2p.peer_recv == nullptr);
    for (uint32_t i = 0u; i < count && all_n32; ++i) if ((args.N[i] & 31u) != 0u) all_n32 = false;

    if (M == 1u) {
        if (use_8w)       q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 1><<<tot_nt, 256, 0, stream>>>(x_bf16, args, 1u, K);
        else if (all_n32) q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, 1u, K);
        else              q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 1><<<tot_nt, 128, 0, stream>>>(x_bf16, args, 1u, K);
    } else if (M <= 8u) {
        if (all_n32)      q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 8><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K);
        else if (use_8w)  q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p);
        else              q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p);
    } else if (M <= 16u) {
        if (all_n32)      q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K);
        else if (use_8w)  q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p);
        else              q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p);
    } else if (M <= 32u) {
        if (use_8w) q4_tp2_w128_fp16_k<OUT_F32, 8, 2, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p);
        else        q4_tp2_w128_fp16_k<OUT_F32, 4, 2, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p);
    } else {
        const size_t q_bytes = ((size_t)M * K + 255u) & ~size_t(255u);
        uint4 *x_q = reinterpret_cast<uint4 *>(sc->arena);
        float *x_sc = reinterpret_cast<float *>(sc->arena + q_bytes);
        q4_tp2_quant_x_w128_k<<<M, 256, 0, stream>>>(x_bf16, reinterpret_cast<uint2 *>(x_q), x_sc, K);
        if (use_8w) q4_tp2_w128_m64_k<OUT_F32, 4><<<tot_nt, 256, 0, stream>>>(x_q, x_sc, args, M, K, p2p);
        else        q4_tp2_w128_m64_k<OUT_F32, 2><<<tot_nt, 128, 0, stream>>>(x_q, x_sc, args, M, K, p2p);
    }
    return 1;
}

#endif /* Q4_TP2_W128_I8_HPP */
