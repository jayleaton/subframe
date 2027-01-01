/*
 * q4_tp2_w128_iu8_pq.hpp — High-Occupancy Pure-INT8 (`iu8` WMMA) NT=2 W128 Kernels for M = 2..16, K = 2048
 * consuming zero-launch prequantized L2-hot (w128_xq, w128_xsc) from hc_wait_iu8 / gdn_fused / qsa_vreg1:
 *   - OUT_F32=1 (out_proj/o_proj, 64 WGs = 1 WG/CU, XSC_GROUP=64): NT=2, NW_K=16 (512T, 16 waves/CU),
 *     2x x_q/x_sc reuse across 2 N-tiles, 4 uint4 loads issued per 64-elem group, 4 iu8 WMMAs/scale, fused P2P.
 *   - OUT_F32=0 (in_qkv+z 192 WGs, q/k/v/idx_qkv 264 WGs, XSC_GROUP=32): NT=2, NW_K=4 (128T),
 *     2-deep software-pipelined uint4 loads sharing x_q & x_sc across both N-tiles (minimal LDS & x_q reuse).
 */
#ifndef Q4_TP2_W128_IU8_PQ_HPP
#define Q4_TP2_W128_IU8_PQ_HPP

template <int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_iu8_pq_nt2_g64_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void)K;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
    constexpr int M8 = (M_MODE == 8);
    constexpr int kRows = M8 ? 8 : 16;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi];
    if (((nt0 + 1u) << 4u) >= N) return;

    const bool m_valid = M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M);
    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * 64u) * 32u;
    const uint4 *w1 = w0 + 64u * 32u;
    const uint32_t kg0 = (uint32_t)wave * 4u;
    const uint32_t bg0 = (uint32_t)wave * 2u;

    /* Issue all 4 uint4 loads for bg0 (both N-tiles) up front to hide HBM latency. */
    const uint4 u0 = q4_tp2_nt_load_u4(w0 + (size_t)(kg0 + 0u) * 32u + lane);
    const uint4 u1 = q4_tp2_nt_load_u4(w0 + (size_t)(kg0 + 1u) * 32u + lane);
    const uint4 v0 = q4_tp2_nt_load_u4(w1 + (size_t)(kg0 + 0u) * 32u + lane);
    const uint4 v1 = q4_tp2_nt_load_u4(w1 + (size_t)(kg0 + 1u) * 32u + lane);
    const float sc0_r = m_valid ? x_sc[(size_t)bg0 * 16u + (uint32_t)lane16] : 0.0f;

    q4_tp2_w128_i32x2 a0 = {0, 0}, a1 = {0, 0}, a2 = {0, 0}, a3 = {0, 0};
    if (m_valid) {
        const int8_t *xp = x_q + (size_t)lane16 * 2048u + (kg0 << 5u) + (uint32_t)(khalf * 8);
        a0 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp);
        a1 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 16u);
        a2 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 32u);
        a3 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 48u);
    }

    auto wmma4 = [&](const uint4 &wa, const uint4 &wb) __attribute__((always_inline)) -> q4_tp2_w128_i32x8 {
        q4_tp2_w128_i32x8 d = {};
        const q4_tp2_w128_i32x2 b0 = { (int)wa.x, (int)wa.y }, b1 = { (int)wa.z, (int)wa.w };
        const q4_tp2_w128_i32x2 b2 = { (int)wb.x, (int)wb.y }, b3 = { (int)wb.z, (int)wb.w };
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a2, true, b2, d, false);
        d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a3, true, b3, d, false);
        return d;
    };

    const q4_tp2_w128_i32x8 d0a = wmma4(u0, u1);
    const uint4 u2 = q4_tp2_nt_load_u4(w0 + (size_t)(kg0 + 2u) * 32u + lane);
    const uint4 u3 = q4_tp2_nt_load_u4(w0 + (size_t)(kg0 + 3u) * 32u + lane);
    const q4_tp2_w128_i32x8 d1a = wmma4(v0, v1);
    const uint4 v2 = q4_tp2_nt_load_u4(w1 + (size_t)(kg0 + 2u) * 32u + lane);
    const uint4 v3 = q4_tp2_nt_load_u4(w1 + (size_t)(kg0 + 3u) * 32u + lane);
    const float sc1_r = m_valid ? x_sc[(size_t)(bg0 + 1u) * 16u + (uint32_t)lane16] : 0.0f;

    __shared__ float s_red[NW_K][kRows][32];
    const int r0 = khalf * 8;
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float s0 = __shfl(sc0_r, r0 + e, 32);
            s_red[wave][r0 + e][lane16] = (float)d0a[e] * s0;
            s_red[wave][r0 + e][16 + lane16] = (float)d1a[e] * s0;
        }
    }

    if (m_valid) {
        const int8_t *xp = x_q + (size_t)lane16 * 2048u + ((kg0 + 2u) << 5u) + (uint32_t)(khalf * 8);
        a0 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp);
        a1 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 16u);
        a2 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 32u);
        a3 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 48u);
    }
    const q4_tp2_w128_i32x8 d0b = wmma4(u2, u3);
    const q4_tp2_w128_i32x8 d1b = wmma4(v2, v3);
    if (!M8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float s1 = __shfl(sc1_r, r0 + e, 32);
            s_red[wave][r0 + e][lane16] = fmaf((float)d0b[e], s1, s_red[wave][r0 + e][lane16]);
            s_red[wave][r0 + e][16 + lane16] = fmaf((float)d1b[e], s1, s_red[wave][r0 + e][16 + lane16]);
        }
    }
    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }
    __syncthreads();

    const uint32_t col = (nt0 << 4u) + (uint32_t)lane;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    void *y_out = args.y[pi];

    if (wave < kRows && (uint32_t)wave < M) {
        float tot = ((s_red[0][wave][lane] + s_red[1][wave][lane]) + (s_red[2][wave][lane] + s_red[3][wave][lane]))
                  + ((s_red[4][wave][lane] + s_red[5][wave][lane]) + (s_red[6][wave][lane] + s_red[7][wave][lane]))
                  + ((s_red[8][wave][lane] + s_red[9][wave][lane]) + (s_red[10][wave][lane] + s_red[11][wave][lane]))
                  + ((s_red[12][wave][lane] + s_red[13][wave][lane]) + (s_red[14][wave][lane] + s_red[15][wave][lane]));
        tot *= wsc;
        const size_t idx = (size_t)wave * N + col;
        if constexpr (OUT_F32) {
            static_cast<float *>(y_out)[idx] = tot;
            if (p2p.peer_recv != nullptr) {
                const uint32_t h_lo = (uint32_t)__builtin_bit_cast(uint16_t, __float2half_rn(tot));
                const uint32_t u0 = h_lo | (__shfl_xor(h_lo, 1, 32) << 16u);
                const uint32_t u1 = __shfl_xor(u0, 2, 32);
                const uint32_t u2 = __shfl_xor(u0, 4, 32);
                const uint32_t u3 = __shfl_xor(u1, 4, 32);
                if ((lane & 7) == 0) {
                    *reinterpret_cast<uint4 *>(p2p.peer_recv + p2p_off + idx) = make_uint4(u0, u1, u2, u3);
                }
            }
        } else {
            static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(tot);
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
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K; (void)p2p; (void)d_actual_M;
#endif
}

template <int OUT_F32, int NW_K, int M_MODE>
__global__ void __launch_bounds__(NW_K * 32) q4_tp2_w128_iu8_pq_nt2_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    (void)K;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
    constexpr int M8 = (M_MODE == 8);
    constexpr int kRows = M8 ? 8 : 16;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane((int)(threadIdx.x >> 5));
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi];
    if (((nt0 + 1u) << 4u) >= N) return;

    const bool m_valid = M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M);
    const int r0 = khalf * 8;
    float acc0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float acc1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const uint4 *w0 = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt0 * 64u) * 32u;
    const uint4 *w1 = w0 + 64u * 32u;
    constexpr uint32_t kIters = 64u / (uint32_t)NW_K;
    const uint32_t kg_base = (uint32_t)wave * kIters;

    uint4 ua = q4_tp2_nt_load_u4(w0 + (size_t)kg_base * 32u + lane);
    for (uint32_t it = 0u; it < kIters; ++it) {
        const uint32_t kg = kg_base + it;
        const uint4 ub = q4_tp2_nt_load_u4(w1 + (size_t)kg * 32u + lane);
        q4_tp2_w128_i32x2 a0 = {0, 0}, a1 = {0, 0};
        if (m_valid) {
            const int8_t *xp = x_q + (size_t)lane16 * 2048u + (kg << 5u) + (uint32_t)(khalf * 8);
            a0 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp);
            a1 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 16u);
        }
        const float xs_r = m_valid ? x_sc[(size_t)kg * 16u + (uint32_t)lane16] : 0.0f;
        const q4_tp2_w128_i32x2 ba0 = { (int)ua.x, (int)ua.y }, ba1 = { (int)ua.z, (int)ua.w };
        q4_tp2_w128_i32x8 d0 = {};
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, ba0, d0, false);
        d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, ba1, d0, false);
        uint4 ua_n = ua;
        if (it + 1u < kIters) ua_n = q4_tp2_nt_load_u4(w0 + (size_t)(kg + 1u) * 32u + lane);
        const q4_tp2_w128_i32x2 bb0 = { (int)ub.x, (int)ub.y }, bb1 = { (int)ub.z, (int)ub.w };
        q4_tp2_w128_i32x8 d1 = {};
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bb0, d1, false);
        d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bb1, d1, false);
        if (!M8 || khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float sf = __shfl(xs_r, r0 + e, 32);
                acc0[e] = fmaf((float)d0[e], sf, acc0[e]);
                acc1[e] = fmaf((float)d1[e], sf, acc1[e]);
            }
        }
        ua = ua_n;
    }

    __shared__ float s_red[NW_K][kRows][32];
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
    const uint32_t col = (nt0 << 4u) + (uint32_t)lane;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    void *y_out = args.y[pi];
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
    (void)x_q; (void)x_sc; (void)args; (void)M; (void)K; (void)p2p; (void)d_actual_M;
#endif
}

template <int OUT_F32>
static inline int q4_tp2_w128_dispatch_pq(
    const int8_t *x_q, const float *x_sc, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, hipStream_t stream,
    const Q4Tp2W128P2p *opt_p2p = nullptr, const uint32_t *d_actual_M = nullptr
) {
    if (x_q == nullptr || x_sc == nullptr || M < 2u || M > 16u || count == 0u || count > 4u) return 0;
    const uint32_t K = ps[0]->K;
    if (K != 2048u) return 0;
    Q4TiledI8MultiArgs args{};
    args.count = count;
    uint32_t tot_nt = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->kind != Q4_TP2_PROJ_INT8_W128 || ps[i]->K != K || (ps[i]->N & 31u) != 0u) return 0;
        args.w[i] = ps[i]->w; args.sc[i] = (const uint16_t *)ps[i]->suh;
        args.y[i] = ys[i]; args.N[i] = ps[i]->N; args.nt_off[i] = tot_nt;
        tot_nt += (ps[i]->N >> 4u);
    }
    args.nt_off[count] = tot_nt;
    const Q4Tp2W128P2p p2p = (opt_p2p != nullptr) ? *opt_p2p : Q4Tp2W128P2p{};

    if constexpr (OUT_F32) {
        if (M <= 8u) q4_tp2_w128_iu8_pq_nt2_g64_k<1, 16, 8><<<tot_nt >> 1u, 512, 0, stream>>>(x_q, x_sc, args, M, K, p2p, d_actual_M);
        else         q4_tp2_w128_iu8_pq_nt2_g64_k<1, 16, 0><<<tot_nt >> 1u, 512, 0, stream>>>(x_q, x_sc, args, M, K, p2p, d_actual_M);
    } else {
        if (M <= 8u) q4_tp2_w128_iu8_pq_nt2_k<0, 4, 8><<<tot_nt >> 1u, 128, 0, stream>>>(x_q, x_sc, args, M, K, p2p, d_actual_M);
        else         q4_tp2_w128_iu8_pq_nt2_k<0, 4, 0><<<tot_nt >> 1u, 128, 0, stream>>>(x_q, x_sc, args, M, K, p2p, d_actual_M);
    }
    return 1;
}

#endif /* Q4_TP2_W128_IU8_PQ_HPP */
