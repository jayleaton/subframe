// Shared BF16 / SwiGLU / AMAX / Q2 epilogues included inside namespace tf_mg4 by muse_glimmer_w4a4_core.cuh.
#pragma once

// Shared BF16 / SwiGLU / AMAX epilogue for tile accumulators.
template <class G, int OUT, bool AMAX = false>
__device__ __forceinline__ void gemm_epilogue(const float (&acc)[G::MT][G::NT][4], const float* __restrict__ inv,
                                              float alpha, float alpha2, __nv_bfloat16* __restrict__ out, int M, int N,
                                              int m0, int n0, uint32_t* __restrict__ row_amax) {
    constexpr int BM = G::BM, WM = G::WM, MT = G::MT, NT = G::NT, NB = G::NB;
    const int tid = static_cast<int>(fresh_tid()), lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / G::WN, wn = warp % G::WN;
    if constexpr (!AMAX) tf_common::pdl_launch();
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint32_t* s_max = nullptr;
    if constexpr (AMAX) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        s_max = reinterpret_cast<uint32_t*>(smem_raw);
    }
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            uint32_t rm = 0u;
            if (row < M) {
                const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < (OUT == SWIGLU ? NT / 2 : NT); ++j) {
                    const int col =
                        n0 + (G::template frag<OUT>(wn, j) % (OUT == SWIGLU ? NB * 4 : NB * 8)) * 8 + t * 2;
                    if (col >= N) continue;
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        if constexpr (OUT == SWIGLU) {
                            const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                            const float u =
                                __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                            v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_fast(gt)), u);
                        } else {
                            v[e] = acc[i][j][2 * h + e] * alpha * iv;
                        }
                    }
                    const __nv_bfloat162 out2 = __floats2bfloat162_rn(v[0], v[1]);
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<size_t>(row) * N + col) = out2;
                    if constexpr (AMAX) {
                        const uint32_t raw = *reinterpret_cast<const uint32_t*>(&out2);
                        const uint32_t a0 = raw & 0x7fffu, a1 = (raw >> 16) & 0x7fffu;
                        const uint32_t u2 = a0 > a1 ? a0 : a1;
                        if (u2 > rm) rm = u2;
                    }
                }
            }
            if constexpr (AMAX) {
                const uint32_t o1 = __shfl_xor_sync(0xffffffffu, rm, 1);
                if (o1 > rm) rm = o1;
                const uint32_t o2 = __shfl_xor_sync(0xffffffffu, rm, 2);
                if (o2 > rm) rm = o2;
                if (t == 0) s_max[wn * BM + r_loc] = rm;
            }
        }
    if constexpr (AMAX) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (tid < BM && m0 + tid < M) {
            uint32_t m = s_max[tid];
#pragma unroll
            for (int w_i = 1; w_i < G::WN; ++w_i) {
                const uint32_t v = s_max[w_i * BM + tid];
                if (v > m) m = v;
            }
            const uint32_t out_m = (m > 0x7f80u) ? 0x7fc00000u : (m << 16);
            if (out_m != 0u) atomicMax(row_amax + m0 + tid, out_m);
        }
        tf_common::pdl_launch();
    }
}

// y = bf16(alpha * inv[row] * rows x w^T), or SWIGLU's bf16(silu(gate) * up) as tf_swiglu_rows; K % (64 KS) == 0.
template <class G, int OUT, bool B1 = false, bool AMAX = false>
__device__ __forceinline__ void gemm(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                     const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                     const uint8_t* __restrict__ ws, float alpha, const uint32_t* __restrict__ w2,
                                     const uint8_t* __restrict__ ws2, float alpha2, __nv_bfloat16* __restrict__ out,
                                     int M, int N, int K, int group, uint32_t* __restrict__ row_amax = nullptr) {
    constexpr int BM = G::BM, BN = G::BN, MT = G::MT, NT = G::NT;
    static_assert(OUT != SWIGLU || NT % 2 == 0, "SwiGLU pairs half a warp's fragments with the other half");
    static_assert(!AMAX || OUT == SWIGLU, "AMAX assumes SwiGLU tile");
    constexpr int TN = OUT == SWIGLU ? BN / 2 : BN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, TN, group);
    float acc[MT][NT][4];
    if (!Mainloop<G, OUT, B1>::run(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, at.x, at.y, acc)) return;
    const int2 at2 = qmm_frag::tile_of(static_cast<int>(fresh_ctaid()), M, N, BM, TN, group);
    gemm_epilogue<G, OUT, AMAX>(acc, inv, alpha, alpha2, out, M, N, at2.x, at2.y, row_amax);
}

// Fused gate|up + SwiGLU + two-term NVFP4 quant via SMEM staging into down's 128-row tiles; bit-exact across M.
template <class G, bool B1 = false>
__device__ __forceinline__ void gemm_swiglu_q2(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                               const float* __restrict__ inv, const uint32_t* __restrict__ w,
                                               const uint8_t* __restrict__ ws, float alpha,
                                               const uint32_t* __restrict__ w2, const uint8_t* __restrict__ ws2,
                                               float alpha2, float g_out, uint8_t* __restrict__ codes_out,
                                               uint8_t* __restrict__ scales_out, int M, int N, int K, int group) {
    constexpr int BM = G::BM, BN = G::BN, WM = G::WM, WN = G::WN, MT = G::MT, NT = G::NT, NB = G::NB;
    constexpr int LD = 72, C_THR = G::WARPS * 32;
    static_assert(BN == 128 && BM * LD * 2 <= G::SMEM, "64-col SwiGLU tile fits in mainloop SMEM");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp / WN, wn = warp % WN;
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, N, BM, 64, group);
    const int m0 = at.x, n0 = at.y;
    float acc[MT][NT][4];
    if (!Mainloop<G, SWIGLU, B1>::run(Operands{codes, xs, w, ws, w2, ws2, M, N, K}, m0, n0, acc)) return;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    if constexpr (G::COPY) {
        static_assert(C_THR == 256, "named barrier matches compute thread count");
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
    } else {
        __syncthreads();
    }
    __nv_bfloat16* s_y = reinterpret_cast<__nv_bfloat16*>(smem_raw);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r_loc = wm * (BM / WM) + i * 16 + g + h * 8;
            const int row = m0 + r_loc;
            if (row < M) {
                const float iv = inv ? inv[row] : 1.0f;
#pragma unroll
                for (int j = 0; j < NT / 2; ++j) {
                    const int col_loc = (G::template frag<SWIGLU>(wn, j) % (NB * 4)) * 8 + t * 2;
                    if (n0 + col_loc >= N) continue;
                    float v[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float gt = __bfloat162float(__float2bfloat16_rn(acc[i][j][2 * h + e] * alpha * iv));
                        const float u =
                            __bfloat162float(__float2bfloat16_rn(acc[i][j + NT / 2][2 * h + e] * alpha2 * iv));
                        v[e] = __fmul_rn(__fmul_rn(gt, tf_common::sigmoid_rn(gt)), u);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(s_y + r_loc * LD + col_loc) = __floats2bfloat162_rn(v[0], v[1]);
                }
            }
        }
    if constexpr (G::COPY) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
    } else {
        __syncthreads();
    }
    for (int b = threadIdx.x; b < BM * 4; b += C_THR) {
        const int r_loc = b >> 2, q = b & 3;
        const int row = m0 + r_loc, blk = (n0 >> 4) + q;
        if (row < M && blk * 16 < N) {
            const uint4* src = reinterpret_cast<const uint4*>(s_y + r_loc * LD + q * 16);
            float f[16];
            unpack8(src[0], *reinterpret_cast<float(*)[8]>(f));
            unpack8(src[1], *reinterpret_cast<float(*)[8]>(f + 8));
            uint2 hi, lo;
            const uint32_t sf_hi = block4f<true>(f, g_out, hi);
            const uint32_t sf_lo = block4f<false>(f, g_out, lo);
            const int at2 = (blk >> 2) * 8 + (blk & 3);
            put(codes_out, scales_out, row, at2, 2 * N, hi, sf_hi);
            put(codes_out, scales_out, row, at2 + 4, 2 * N, lo, sf_lo);
        }
    }
    tf_common::pdl_launch();
}

__device__ __forceinline__ void load8w(const float* __restrict__ w, float (&v)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w, v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
}
