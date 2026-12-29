/*
 * q4_hip_tiled_i8_nt2.hpp — Ping-Pong NT=2 (32 cols/WG) FP16 WMMA Kernel for M=2..16.
 * Halves x_bf16 loads, halves BF16->FP16 conversions, and halves WG epilogue barriers on
 * wide multi-output projections (in_qkv+in_z: 320 WGs = 5/CU; qsa q+k+v+idx: 308 WGs).
 */
#ifndef Q4_HIP_TILED_I8_NT2_HPP
#define Q4_HIP_TILED_I8_NT2_HPP

template <int BITS, int OUT_F32, int NW_K, int M8>
__global__ void __launch_bounds__(NW_K * 32) q4_tiled_i8_multi_m16_nt2_kernel(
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
    const bool m_valid = M8 ? (lane16 < (int)M && lane16 < 8) : ((uint32_t)lane16 < M);
    const uint32_t g_nt0 = blockIdx.x * 2u;
    if (g_nt0 + 1u >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt0 >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = g_nt0 - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if (((nt0 + 1u) << 4u) >= N) return;

    using S_t = typename std::conditional<(BITS == 40), uint32_t, uint16_t>::type;
    using W_t = typename std::conditional<(BITS == 4 || BITS == 40), uint32_t, uint64_t>::type;
    const S_t *sc0_base = reinterpret_cast<const S_t *>(args.sc[pi]) + ((size_t)nt0 * ng) * 16u;
    const S_t *sc1_base = sc0_base + (size_t)ng * 16u;
    const W_t *w0_base  = static_cast<const W_t *>(args.w[pi]) + ((size_t)nt0 * ng) * 64u;
    const W_t *w1_base  = w0_base + (size_t)ng * 64u;
    const uint32_t k_start = (uint32_t)wave;
    const uint32_t k_step  = (uint32_t)NW_K;
    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (k_start < ng) {
        S_t sc0_c = __builtin_nontemporal_load(sc0_base + (size_t)k_start * 16u + (uint32_t)lane16);
        S_t sc1_c = __builtin_nontemporal_load(sc1_base + (size_t)k_start * 16u + (uint32_t)lane16);
        W_t a0_c  = __builtin_nontemporal_load(w0_base + (size_t)k_start * 64u + lane);
        W_t a1_c  = __builtin_nontemporal_load(w0_base + (size_t)k_start * 64u + 32u + lane);
        W_t b0_c  = __builtin_nontemporal_load(w1_base + (size_t)k_start * 64u + lane);
        W_t b1_c  = __builtin_nontemporal_load(w1_base + (size_t)k_start * 64u + 32u + lane);

        for (uint32_t kg = k_start; kg < ng; kg += k_step) {
            const uint32_t kg_n = kg + k_step;
            S_t sc0_n = sc0_c, sc1_n = sc1_c;
            W_t a0_n = a0_c, a1_n = a1_c, b0_n = b0_c, b1_n = b1_c;
            if (kg_n < ng) {
                sc0_n = __builtin_nontemporal_load(sc0_base + (size_t)kg_n * 16u + (uint32_t)lane16);
                sc1_n = __builtin_nontemporal_load(sc1_base + (size_t)kg_n * 16u + (uint32_t)lane16);
                a0_n  = __builtin_nontemporal_load(w0_base + (size_t)kg_n * 64u + lane);
                a1_n  = __builtin_nontemporal_load(w0_base + (size_t)kg_n * 64u + 32u + lane);
                b0_n  = __builtin_nontemporal_load(w1_base + (size_t)kg_n * 64u + lane);
                b1_n  = __builtin_nontemporal_load(w1_base + (size_t)kg_n * 64u + 32u + lane);
            }
            q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0};
            q4_dense_f16x8 av1 = {0,0,0,0,0,0,0,0};
            if (m_valid) {
                const uint16_t *xp = x_bf16 + (size_t)lane16 * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = q4_load_bf16x8_as_f16x8(xp);
                av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
            }
            if constexpr (BITS == 40) {
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_a4x8_to_f16x8(a0_c, sc0_c), acc0);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_a4x8_to_f16x8(a1_c, sc0_c), acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_a4x8_to_f16x8(b0_c, sc1_c), acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_a4x8_to_f16x8(b1_c, sc1_c), acc1);
            } else if constexpr (BITS == 4) {
                const _Float16 h0 = __builtin_bit_cast(_Float16, sc0_c);
                const _Float16 h1 = __builtin_bit_cast(_Float16, sc1_c);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i4x8_to_f16x8(a0_c, h0), acc0);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i4x8_to_f16x8(a1_c, h0), acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i4x8_to_f16x8(b0_c, h1), acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i4x8_to_f16x8(b1_c, h1), acc1);
            } else {
                const _Float16 h0 = __builtin_bit_cast(_Float16, sc0_c);
                const _Float16 h1 = __builtin_bit_cast(_Float16, sc1_c);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(a0_c, h0), acc0);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(a1_c, h0), acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(b0_c, h1), acc1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(b1_c, h1), acc1);
            }
            sc0_c = sc0_n; sc1_c = sc1_n;
            a0_c = a0_n; a1_c = a1_n; b0_c = b0_n; b1_c = b1_n;
        }
    }

    const uint32_t col0 = (nt0 << 4u);
    void *y_out = args.y[pi];
    if constexpr (M8) {
        __shared__ float s_red[NW_K][8][32];
        if (khalf == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s_red[wave][e][lane16] = acc0[e];
                s_red[wave][e][16 + lane16] = acc1[e];
            }
        }
        __syncthreads();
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
        return;
    }

    const int r0 = khalf * 8;
    __shared__ float s_red[NW_K][16][32];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s_red[wave][r0 + e][lane16] = acc0[e];
        s_red[wave][r0 + e][16 + lane16] = acc1[e];
    }
    __syncthreads();
    if (wave < 2) {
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

#endif /* Q4_HIP_TILED_I8_NT2_HPP */
