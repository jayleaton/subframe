/*
 * q4_tp2_w128_m64_fp16.hpp — GFX12 W128 Kernels (M=17..64):
 *   - q4_tp2_w128_m64_nt2_iu8_k<OUT_F32, NW_K, MT>: 2 N-waves x NW_K K-waves pure-INT32 iu8 WMMA
 *     for large BF16-output projections (in_qkv+z, qkv: 12 MiB, 2x WMMA rate, 0 weight dequant).
 *   - q4_tp2_w128_m64_bf16_k<OUT_F32, NW_K>: zero-prequant 2-M-wave BF16 WMMA for F32+P2P output
 *     projections (out_proj, o_proj: 4 MiB, zero quant_x launch, system-scope release P2P fence).
 */
#ifndef Q4_TP2_W128_M64_FP16_HPP
#define Q4_TP2_W128_M64_FP16_HPP

template <int OUT_F32, int NW_K, int MT>
__global__ void __launch_bounds__(NW_K * 64) q4_tp2_w128_m64_nt2_iu8_k(
    const int8_t *__restrict__ x_q,
    const float  *__restrict__ x_sc,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wave_n = wave & 1, wave_k = wave >> 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;
    const uint32_t nt = nt0 + (uint32_t)wave_n;

    const size_t stride16 = (size_t)16u * K;
    const int8_t *xp_base = x_q + (size_t)lane16 * K + (uint32_t)(khalf * 8);
    bool mv[MT];
    q4_tp2_w128_i32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mv[mt] = ((uint32_t)(mt * 16 + lane16) < M);
        acc[mt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave_k;
    if (k_start < ng) {
        uint4 u_cur = q4_tp2_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kg_n = kg + (uint32_t)NW_K;
            uint4 u_nxt = u_cur;
            if (kg_n < ng) u_nxt = q4_tp2_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
            const q4_tp2_w128_i32x2 wb0 = { (int)u_cur.x, (int)u_cur.y };
            const q4_tp2_w128_i32x2 wb1 = { (int)u_cur.z, (int)u_cur.w };
            const uint32_t k_off = kg << 5u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q4_tp2_w128_i32x2 a0 = {0, 0}, a1 = {0, 0};
                if (mv[mt]) {
                    const int8_t *xp = xp_base + (size_t)mt * stride16 + k_off;
                    a0 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp);
                    a1 = *reinterpret_cast<const q4_tp2_w128_i32x2 *>(xp + 16u);
                }
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, wb0, acc[mt], false);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, wb1, acc[mt], false);
            }
            u_cur = u_nxt;
        }
    }

    const uint32_t ep_col = (nt0 << 4u) + (uint32_t)lane;
    const float ep_wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][ep_col]);
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    const int c_off = wave_n * 16 + lane16;
    constexpr int kPair = (NW_K == 4 && (MT & 1) == 0) ? 2 : 1;
    __shared__ int s_red[NW_K][kPair * 16][32];

    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }

#pragma unroll
    for (int mt = 0; mt < MT; mt += kPair) {
        if ((uint32_t)(mt * 16) >= M) break;
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int p = 0; p < kPair; ++p) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[wave_k][p * 16 + r0 + e][c_off] = acc[mt + p][e];
        }
        __syncthreads();
#pragma unroll
        for (int lr = wave; lr < kPair * 16; lr += 2 * NW_K) {
            const uint32_t r = (uint32_t)(mt * 16 + lr);
            if (r < M) {
                int tot_i = s_red[0][lr][lane];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot_i += s_red[w][lr][lane];
                const float tot = (float)tot_i * (x_sc[r] * ep_wsc);
                const size_t idx = (size_t)r * N + ep_col;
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

template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(NW_K * 64) q4_tp2_w128_m64_bf16_k(
    const uint16_t *__restrict__ x_bf16,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wave_m = wave & 1, wave_k = wave >> 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    if ((nt << 4u) >= N) return;

    const uint32_t m_base = (uint32_t)(wave_m * 32);
    const uint32_t r_a = m_base + (uint32_t)lane16;
    const uint32_t r_b = m_base + 16u + (uint32_t)lane16;
    const bool mv0 = (r_a < M), mv1 = (r_b < M), do1 = (m_base + 16u < M);
    const uint16_t *xr0 = x_bf16 + (size_t)(mv0 ? r_a : 0u) * K + (uint32_t)(khalf * 8);
    const uint16_t *xr1 = x_bf16 + (size_t)(mv1 ? r_b : 0u) * K + (uint32_t)(khalf * 8);
    q4_f32x8 acc0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    q4_f32x8 acc1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave_k;
    if (k_start < ng) {
        uint4 u_cur = w_base[(size_t)k_start * 32u + lane];
        for (uint32_t kg = k_start; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kg_n = kg + (uint32_t)NW_K;
            uint4 u_nxt = u_cur;
            if (kg_n < ng) u_nxt = w_base[(size_t)kg_n * 32u + lane];
            const q4_w128_bf16x8 bv0 = q4_tp2_w128_i8x8_to_bf16x8(u_cur.x, u_cur.y);
            const q4_w128_bf16x8 bv1 = q4_tp2_w128_i8x8_to_bf16x8(u_cur.z, u_cur.w);
            const uint32_t k_off = kg << 5u;
            q4_w128_bf16x8 a00{}, a01{};
            if (mv0) {
                a00 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr0 + k_off);
                a01 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr0 + k_off + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a00, bv0, acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a01, bv1, acc0);
            if (do1) {
                q4_w128_bf16x8 a10{}, a11{};
                if (mv1) {
                    a10 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr1 + k_off);
                    a11 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr1 + k_off + 16u);
                }
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a10, bv0, acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a11, bv1, acc1);
            }
            u_cur = u_nxt;
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const float wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][col]);
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][2][16][16];

    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr && wave_k == 0) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }

    auto emit_tile = [&](int mt, const q4_f32x8 &acc) __attribute__((always_inline)) {
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) s_red[wave_k][wave_m][r0 + e][lane16] = acc[e];
        __syncthreads();
        if (wave_k == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t lr = (uint32_t)(r0 + e);
                const uint32_t r = m_base + (uint32_t)(mt * 16) + lr;
                if (r < M) {
                    float tot = s_red[0][wave_m][lr][lane16];
#pragma unroll
                    for (int w = 1; w < NW_K; ++w) tot += s_red[w][wave_m][lr][lane16];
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
    };
    emit_tile(0, acc0);
    emit_tile(1, acc1);

    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            if (wave_k == 0) __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (threadIdx.x == 0) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K; (void)p2p; (void)d_actual_M;
#endif
}

/* Zero-prequant 2-N-wave x NW_K K-wave BF16 WMMA (M=17..64): 1x weight load + unpack across MT tiles! */
template <int OUT_F32, int NW_K, int MT>
__global__ void __launch_bounds__(NW_K * 64) q4_tp2_w128_m64_nt2_bf16_k(
    const uint16_t *__restrict__ x_bf16,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {},
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < M) M = am;
    }
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int wave_n = wave & 1, wave_k = wave >> 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi], N = args.N[pi], ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;
    const uint32_t nt = nt0 + (uint32_t)wave_n;

    const size_t stride16 = (size_t)16u * K;
    const uint16_t *xp_base = x_bf16 + (size_t)lane16 * K + (uint32_t)(khalf * 8);
    bool mv[MT];
    q4_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mv[mt] = ((uint32_t)(mt * 16 + lane16) < M);
        acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    const uint4 *w_base = static_cast<const uint4 *>(args.w[pi]) + ((size_t)nt * ng) * 32u;
    const uint32_t k_start = (uint32_t)wave_k;
    if (k_start < ng) {
        uint4 u_cur = q4_tp2_nt_load_u4(w_base + (size_t)k_start * 32u + lane);
        for (uint32_t kg = k_start; kg < ng; kg += (uint32_t)NW_K) {
            const uint32_t kg_n = kg + (uint32_t)NW_K;
            uint4 u_nxt = u_cur;
            if (kg_n < ng) u_nxt = q4_tp2_nt_load_u4(w_base + (size_t)kg_n * 32u + lane);
            const q4_w128_bf16x8 bv0 = q4_tp2_w128_i8x8_to_bf16x8(u_cur.x, u_cur.y);
            const q4_w128_bf16x8 bv1 = q4_tp2_w128_i8x8_to_bf16x8(u_cur.z, u_cur.w);
            const uint32_t k_off = kg << 5u;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                q4_w128_bf16x8 a0{}, a1{};
                if (mv[mt]) {
                    const uint16_t *xp = xp_base + (size_t)mt * stride16 + k_off;
                    a0 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp);
                    a1 = *reinterpret_cast<const q4_w128_bf16x8 *>(xp + 16u);
                }
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bv0, acc[mt]);
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, bv1, acc[mt]);
            }
            u_cur = u_nxt;
        }
    }

    const uint32_t ep_col = (nt0 << 4u) + (uint32_t)lane;
    const float ep_wsc = (float)__builtin_bit_cast(_Float16, args.sc[pi][ep_col]);
    void *y_out = args.y[pi];
    const int r0 = khalf * 8;
    const int c_off = wave_n * 16 + lane16;
    constexpr int kPair = (NW_K == 4 && (MT & 1) == 0) ? 2 : 1;
    __shared__ float s_red[NW_K][kPair * 16][32];

    uint32_t p2p_ep = 0u; size_t p2p_off = 0u;
    if constexpr (OUT_F32) {
        if (p2p.peer_recv != nullptr) {
            p2p_ep = __scoped_atomic_load_n(p2p.dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
            p2p_off = (size_t)(p2p_ep & 1u) * p2p.slot_u16 + (p2p.slot_u16 - 262144u);
        }
    }

#pragma unroll
    for (int mt = 0; mt < MT; mt += kPair) {
        if ((uint32_t)(mt * 16) >= M) break;
        if (mt > 0) __syncthreads();
#pragma unroll
        for (int p = 0; p < kPair; ++p) {
#pragma unroll
            for (int e = 0; e < 8; ++e) s_red[wave_k][p * 16 + r0 + e][c_off] = acc[mt + p][e];
        }
        __syncthreads();
#pragma unroll
        for (int lr = wave; lr < kPair * 16; lr += 2 * NW_K) {
            const uint32_t r = (uint32_t)(mt * 16 + lr);
            if (r < M) {
                float tot = s_red[0][lr][lane];
#pragma unroll
                for (int w = 1; w < NW_K; ++w) tot += s_red[w][lr][lane];
                tot *= ep_wsc;
                const size_t idx = (size_t)r * N + ep_col;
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

#endif /* Q4_TP2_W128_M64_FP16_HPP */
