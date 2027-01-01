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
#if defined(__gfx1200__) || defined(__gfx1201__)
typedef __bf16   q4_w128_bf16x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ q4_w128_bf16x8 q4_tp2_w128_i8x8_to_bf16x8(uint32_t lo, uint32_t hi) {
    uint32_t out[4];
    const uint32_t words[2] = { lo ^ 0x80808080u, hi ^ 0x80808080u };
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const q4_w128_bf16x8 *>(out);
}
#endif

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
        __atomic_thread_fence(__ATOMIC_RELEASE);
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
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap,
    void **defer_free = nullptr, int *n_defer = nullptr
) {
    if (p == nullptr || p->kind != Q4_PROJ_EXL3 || p->k_bits != 8u
        || (p->N & 127u) != 0u || (p->K & 127u) != 0u) return SF_OK;
    const uint32_t nkb = p->K >> 7u;
    const uint32_t chunk_n = (p->N < 4096u) ? p->N : 4096u;
    const size_t need = (size_t)chunk_n * p->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) {
            Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
            (void)hipFree(*d_wtmp_cache);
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
    const size_t old_bytes = w_bytes + (size_t)p->K * 2u + (size_t)p->N * 2u;
    if (total_bytes != nullptr) *total_bytes = *total_bytes + w_bytes + s_bytes - old_bytes;
    if (defer_free != nullptr && n_defer != nullptr) {
        defer_free[(*n_defer)++] = p->w;
        defer_free[(*n_defer)++] = p->suh;
        defer_free[(*n_defer)++] = p->svh;
    } else {
        Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap);
        (void)hipFree(p->w); (void)hipFree(p->suh); (void)hipFree(p->svh);
    }
    p->w = nw; p->suh = ns; p->svh = nullptr; p->k_bits = 0u;
    p->kind = Q4_TP2_PROJ_INT8_W128;
    return SF_OK;
}

/* 2. M = 1..32 Zero-Prequant 128-bit Coalesced FP16 WMMA Kernels (1x scale load/tile!) */
template <int OUT_F32, int NW_K, int MT, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_fp16_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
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

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 wc = q4_tp2_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            uint4 wn = wc;
            if (kg_n < ng) wn = q4_tp2_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
            const q4_w128_bf16x8 bv0 = q4_tp2_w128_i8x8_to_bf16x8(wc.x, wc.y);
            const q4_w128_bf16x8 bv1 = q4_tp2_w128_i8x8_to_bf16x8(wc.z, wc.w);
            const uint32_t k_grp = kg << 5u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q4_w128_bf16x8 av0{}, av1{};
                if (mv[mt]) {
                    const uint16_t *xp = x_bf16 + (size_t)(m0 + (uint32_t)(mt * 16 + lane16)) * K + k_grp + (uint32_t)(khalf * 8);
                    av0 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp);
                    av1 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp + 16u);
                }
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av0, bv0, acc[mt]);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av1, bv1, acc[mt]);
            }
            wc = wn;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    void *y_out = args.y[pi];
    if constexpr (M1) {
        __shared__ float s_red1[NW_K][16];
        if (khalf == 0) s_red1[wave][lane16] = acc[0][0];
        __syncthreads();
        if (wave == 0 && khalf == 0) {
            float tot = s_red1[0][lane16];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane16];
            tot *= wsc;
            if constexpr (OUT_F32) static_cast<float *>(y_out)[col] = tot;
            else static_cast<uint16_t *>(y_out)[col] = q4_f32_to_bf16(tot);
        }
        return;
    }
    const int r0 = khalf * 8;
    constexpr int kRows = M8 ? 8 : 16;
    __shared__ float s_red[NW_K][kRows][16];
    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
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
        if constexpr (kRows == 8) {
            if (khalf == 0 && wave < 8) {
                const uint32_t r = m0 + (uint32_t)(mt * 16 + wave);
                if (r < M) {
                    float tot = s_red[0][wave][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][wave][lane16];
                    tot *= wsc;
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) {
                        static_cast<float *>(y_out)[idx] = tot;
                        if (p2p.peer_recv != nullptr) {
                            const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
                            const uint32_t h_hi = __shfl_xor(h_lo, 1, 32);
                            if ((lane16 & 1) == 0) {
                                *reinterpret_cast<uint32_t *>(p2p.peer_recv + p2p_off + idx) = h_lo | (h_hi << 16u);
                            }
                        }
                    } else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        } else {
#pragma unroll
            for (int lr = wave + khalf * NW_K; lr < 16; lr += 2 * NW_K) {
                const uint32_t r = m0 + (uint32_t)(mt * 16 + lr);
                if (r < M) {
                    float tot = s_red[0][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][lr][lane16];
                    tot *= wsc;
                    const size_t idx = (size_t)r * N + col;
                    if constexpr (OUT_F32) {
                        static_cast<float *>(y_out)[idx] = tot;
                        if (p2p.peer_recv != nullptr) {
                            const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
                            const uint32_t h_hi = __shfl_xor(h_lo, 1, 32);
                            if ((lane16 & 1) == 0) {
                                *reinterpret_cast<uint32_t *>(p2p.peer_recv + p2p_off + idx) = h_lo | (h_hi << 16u);
                            }
                        }
                    } else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
                }
            }
        }
    }
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (threadIdx.x == 0) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K; (void)p2p; (void)d_actual_M;
#endif
}

template <int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_fp16_nt2_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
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

    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * ng) * 32u;
    const uint4 *w1 = w0 + (size_t)ng * 32u;
    const uint32_t k_start = (uint32_t)wave, k_step = (uint32_t)NW_K;

    if (k_start < ng) {
        uint4 ua = q4_tp2_nt_load_u4(w0 + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint4 ub = q4_tp2_nt_load_u4(w1 + (size_t)kg * 32u + lane);
            q4_w128_bf16x8 av0{}, av1{};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp);
                av1 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                av0, q4_tp2_w128_i8x8_to_bf16x8(ua.x, ua.y), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                av1, q4_tp2_w128_i8x8_to_bf16x8(ua.z, ua.w), acc0);
            const uint32_t kg_n = kg + k_step;
            uint4 ua_n = ua;
            if (kg_n < ng) ua_n = q4_tp2_nt_load_u4(w0 + (size_t)kg_n * 32u + lane);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                av0, q4_tp2_w128_i8x8_to_bf16x8(ub.x, ub.y), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                av1, q4_tp2_w128_i8x8_to_bf16x8(ub.z, ub.w), acc1);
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
            const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col0 + (uint32_t)lane]);
            float tot = s_red1[0][lane];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red1[w][lane];
            tot *= wsc;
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
    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }
    const uint32_t col = col0 + (uint32_t)lane;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    constexpr int kRows = M8 ? 8 : 16;
#pragma unroll
    for (int r = wave; r < kRows; r += NW_K) {
        if ((uint32_t)r < M) {
            float tot = s_red[0][r][lane];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) tot += s_red[w][r][lane];
            tot *= wsc;
            const size_t idx = (size_t)r * N + col;
            if constexpr (OUT_F32) {
                static_cast<float *>(y_out)[idx] = tot;
                if (p2p.peer_recv != nullptr) {
                    const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
                    const uint32_t h_hi = __shfl_xor(h_lo, 1, 32);
                    if ((lane & 1) == 0) {
                        *reinterpret_cast<uint32_t *>(p2p.peer_recv + p2p_off + idx) = h_lo | (h_hi << 16u);
                    }
                }
            } else {
                static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
            }
        }
    }
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (threadIdx.x == 0) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K; (void)p2p; (void)d_actual_M;
#endif
}

#include "q4_tp2_w128_m64_fp16.hpp"
#include "q4_tp2_w128_iu8_pq.hpp"

template <int OUT_F32>
static inline int q4_tp2_w128_dispatch(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream,
    const Q4Tp2W128P2p *opt_p2p = nullptr, const uint32_t *d_actual_M = nullptr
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
    bool all_n32 = (tot_nt >= 128u);
    for (uint32_t i = 0u; i < count && all_n32; ++i) if ((args.N[i] & 31u) != 0u) all_n32 = false;

    if (M == 1u) {
        if (use_8w)       q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 1><<<tot_nt, 256, 0, stream>>>(x_bf16, args, 1u, K);
        else if (all_n32 && p2p.peer_recv == nullptr) q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 1><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, 1u, K);
        else              q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 1><<<tot_nt, 128, 0, stream>>>(x_bf16, args, 1u, K);
    } else if (M <= 8u) {
        if (all_n32 && use_8w) q4_tp2_w128_fp16_nt2_k<OUT_F32, 8, 8><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (all_n32)      q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 8><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (use_8w)       q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 8><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else                   q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 8><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
    } else if (M <= 16u) {
        if (all_n32 && use_8w) q4_tp2_w128_fp16_nt2_k<OUT_F32, 8, 0><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (all_n32)      q4_tp2_w128_fp16_nt2_k<OUT_F32, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (use_8w)       q4_tp2_w128_fp16_k<OUT_F32, 8, 1, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else                   q4_tp2_w128_fp16_k<OUT_F32, 4, 1, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
    } else if (M <= 32u) {
        if (all_n32)            q4_tp2_w128_m64_nt2_bf16_k<OUT_F32, 4, 2><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (use_8w)        q4_tp2_w128_fp16_k<OUT_F32, 8, 2, 0><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else                    q4_tp2_w128_fp16_k<OUT_F32, 4, 2, 0><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
    } else if (M <= 48u) {
        if (all_n32)            q4_tp2_w128_m64_nt2_bf16_k<OUT_F32, 4, 3><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (use_8w)        q4_tp2_w128_m64_bf16_k<OUT_F32, 4><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else                    q4_tp2_w128_m64_bf16_k<OUT_F32, 2><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
    } else {
        if (all_n32)            q4_tp2_w128_m64_nt2_bf16_k<OUT_F32, 4, 4><<<tot_nt >> 1u, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else if (use_8w)        q4_tp2_w128_m64_bf16_k<OUT_F32, 4><<<tot_nt, 256, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
        else                    q4_tp2_w128_m64_bf16_k<OUT_F32, 2><<<tot_nt, 128, 0, stream>>>(x_bf16, args, M, K, p2p, d_actual_M);
    }
    return 1;
}

#endif /* Q4_TP2_W128_I8_HPP */
