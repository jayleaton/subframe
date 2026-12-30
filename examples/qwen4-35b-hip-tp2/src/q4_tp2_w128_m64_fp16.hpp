/*
 * q4_tp2_w128_m64_fp16.hpp — Zero-Barrier 2-M-Wave Native GFX12 BF16 WMMA W128 Kernel (M=33..64).
 * Included by q4_tp2_w128_i8.hpp. Both M-waves share W via L1 cache with zero K-loop barriers,
 * exact int8->bf16 bit-dequant (0 K-loop scale mul), raw uint4 BF16 X loads (0 X conversion ops),
 * MT=2 per M-wave (low VGPRs, 4-8 KiB LDS), and coalesced uint32_t FP16 P2P push.
 */
#ifndef Q4_TP2_W128_M64_FP16_HPP
#define Q4_TP2_W128_M64_FP16_HPP

template <int OUT_F32, int NW_K>
__global__ void __launch_bounds__(NW_K * 64) q4_tp2_w128_m64_bf16_k(
    const uint16_t *__restrict__ x_bf16,
    Q4TiledI8MultiArgs args, uint32_t M, uint32_t K, Q4Tp2W128P2p p2p = {}
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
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
    const bool mv0 = (r_a < M), mv1 = (r_b < M);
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
            q4_w128_bf16x8 a00{}, a01{}, a10{}, a11{};
            if (mv0) {
                a00 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr0 + k_off);
                a01 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr0 + k_off + 16u);
            }
            if (mv1) {
                a10 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr1 + k_off);
                a11 = *reinterpret_cast<const q4_w128_bf16x8 *>(xr1 + k_off + 16u);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a00, bv0, acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a01, bv1, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a10, bv0, acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a11, bv1, acc1);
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
            __syncthreads();
            if (wave == 0) {
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                if (lane == 0) q4_tp2_w128_p2p_signal(p2p, p2p_ep);
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K; (void)p2p;
#endif
}

#endif /* Q4_TP2_W128_M64_FP16_HPP */
