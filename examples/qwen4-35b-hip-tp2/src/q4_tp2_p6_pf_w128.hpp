/*
 * q4_tp2_p6_pf_w128.hpp — Zero-barrier 1-wave-per-row W128 BF16->INT8 quantizer
 * (K in {512, 1024, 2048}) and software-pipelined N=16 paired FP16 WMMA projection
 * (1x X read, 0 wasted N-tiles) for TP=2 prefill on RDNA4 (gfx1201).
 */
#ifndef Q4_TP2_P6_PF_W128_HPP
#define Q4_TP2_P6_PF_W128_HPP

/* Zero-barrier, zero-LDS 1-wave-per-row BF16 -> INT8 quantizer for K = 256 * N_ITERS (512/1024/2048). */
template <int N_ITERS>
__global__ void __launch_bounds__(256) q4_tp2_quant_x_w128_perrow_1w_k(
    const uint16_t *__restrict__ x_bf16,
    int8_t         *__restrict__ x_q,
    float          *__restrict__ x_sc,
    uint32_t        M
) {
    constexpr uint32_t K = (uint32_t)(N_ITERS * 256);
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + wave;
    if (r >= M) return;
    const uint4 *row = reinterpret_cast<const uint4 *>(x_bf16 + (size_t)r * K);
    uint2 *qrow = reinterpret_cast<uint2 *>(x_q + (size_t)r * K);

    uint4 c[N_ITERS];
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        c[it] = row[(uint32_t)(it * 32) + lane];
        amax = q4_tp2_p128_u4_amax(c[it], amax);
    }
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    amax = fmaxf(amax, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(amax), 0xb1, 0xf, 0xf, true)));
    amax = fmaxf(amax, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(amax), 0x4e, 0xf, 0xf, true)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
#endif
    if (lane == 0u) x_sc[r] = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    auto pack4 = [&](float a, float b, float c0, float d) -> uint32_t {
        const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c0 * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    };
#pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        const uint4 u = c[it];
        qrow[(uint32_t)(it * 32) + lane] = make_uint2(
            pack4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                  __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u)),
            pack4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                  __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u))
        );
    }
}

static inline void q4_tp2_launch_quant_x_w128(
    const uint16_t *x_bf16, int8_t *x_q, float *x_sc, uint32_t M, uint32_t K, hipStream_t stream
) {
    if (K == 2048u)      q4_tp2_quant_x_w128_perrow_1w_k<8><<<(M + 7u) >> 3u, 256u, 0, stream>>>(x_bf16, x_q, x_sc, M);
    else if (K == 1024u) q4_tp2_quant_x_w128_perrow_1w_k<4><<<(M + 7u) >> 3u, 256u, 0, stream>>>(x_bf16, x_q, x_sc, M);
    else if (K == 512u)  q4_tp2_quant_x_w128_perrow_1w_k<2><<<(M + 7u) >> 3u, 256u, 0, stream>>>(x_bf16, x_q, x_sc, M);
    else                 q4_tp2_quant_x_w128_perrow_k<<<M, 256u, 0, stream>>>(x_bf16, x_q, x_sc, K);
}

/* Coalesced BK=64 LDS-staged N==16 paired FP16 WMMA (256T, BM=64): 128B-coalesced 1x X read, 0 spills. */
__global__ void __launch_bounds__(256) q4_tp2_p6_dense_f16_pair16_wmma_k(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ wa, const uint16_t *__restrict__ wb,
    uint16_t *__restrict__ ya_bf16, uint16_t *__restrict__ yb_bf16, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ __attribute__((aligned(16))) uint16_t sx[2][64][72];
    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, lane16 = lane & 15, khalf = lane >> 4;
    const int wm = wave >> 1, wn = wave & 1;
    const uint32_t m0 = blockIdx.y * 64u;
    if (m0 >= M) return;

    const uint32_t lr = (uint32_t)(tid >> 3), lc = (uint32_t)((tid & 7) * 8);
    const uint32_t r0 = (m0 + lr < M) ? (m0 + lr) : (M - 1u);
    const uint32_t r1 = (m0 + lr + 32u < M) ? (m0 + lr + 32u) : (M - 1u);
    const uint16_t *x0_base = x_bf16 + (size_t)r0 * K + lc;
    const uint16_t *x1_base = x_bf16 + (size_t)r1 * K + lc;
    const uint16_t *w_row = (wn ? wb : wa) + (size_t)lane16 * K + (uint32_t)(khalf * 8);

    auto cvt_bf16_f16 = [](uint4 raw) __attribute__((always_inline)) -> uint4 {
        return make_uint4(
            __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(__uint_as_float((raw.x & 0xFFFFu) << 16u), __uint_as_float(raw.x & 0xFFFF0000u)))),
            __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(__uint_as_float((raw.y & 0xFFFFu) << 16u), __uint_as_float(raw.y & 0xFFFF0000u)))),
            __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(__uint_as_float((raw.z & 0xFFFFu) << 16u), __uint_as_float(raw.z & 0xFFFF0000u)))),
            __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(__uint_as_float((raw.w & 0xFFFFu) << 16u), __uint_as_float(raw.w & 0xFFFF0000u))))
        );
    };

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 rx0 = *reinterpret_cast<const uint4 *>(x0_base);
    uint4 rx1 = *reinterpret_cast<const uint4 *>(x1_base);
    *reinterpret_cast<uint4 *>(&sx[0][lr][lc]) = cvt_bf16_f16(rx0);
    *reinterpret_cast<uint4 *>(&sx[0][lr + 32u][lc]) = cvt_bf16_f16(rx1);
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        const int cur = (int)((k0 >> 6u) & 1u), nxt = cur ^ 1;
        if (k0 + 64u < K) {
            rx0 = *reinterpret_cast<const uint4 *>(x0_base + k0 + 64u);
            rx1 = *reinterpret_cast<const uint4 *>(x1_base + k0 + 64u);
        }
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const q4_dense_f16x8 av = *reinterpret_cast<const q4_dense_f16x8 *>(
                &sx[cur][wm * 16 + lane16][kk * 16 + khalf * 8]);
            const q4_dense_f16x8 bv = *reinterpret_cast<const q4_dense_f16x8 *>(
                w_row + k0 + (uint32_t)(kk * 16));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc);
        }
        if (k0 + 64u < K) {
            *reinterpret_cast<uint4 *>(&sx[nxt][lr][lc]) = cvt_bf16_f16(rx0);
            *reinterpret_cast<uint4 *>(&sx[nxt][lr + 32u][lc]) = cvt_bf16_f16(rx1);
            __syncthreads();
        }
    }

    uint16_t *y_sel = wn ? yb_bf16 : ya_bf16;
    const uint32_t out_r0 = m0 + (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = out_r0 + (uint32_t)e;
        if (r < M) y_sel[(size_t)r * 16u + (uint32_t)lane16] = q4_f32_to_bf16(acc[e]);
    }
#else
    (void)x_bf16; (void)wa; (void)wb; (void)ya_bf16; (void)yb_bf16; (void)M; (void)K;
#endif
}

#endif /* Q4_TP2_P6_PF_W128_HPP */
