/*
 * q4_tp2_affine4_prefill.hpp — Fast 64M x 64N x 32K LDS-cached, L2-cached AFFINE-4b-g32
 * FP16 WMMA prefill kernel (M > 64) for DFlash2 draft_absorb (slashing absorb(512) from ~10ms to <0.4ms).
 */
#ifndef Q4_TP2_AFFINE4_PREFILL_HPP
#define Q4_TP2_AFFINE4_PREFILL_HPP

/* 64M x 64N x 32K double-buffered LDS A, L2-cached AFFINE-4b B WMMA (256T = 4M x 2N waves). */
template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_tp2_a4_multi_m64_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u), wave = (int)(tid >> 5u);
    const int wm = wave >> 1, wn = wave & 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt_base = blockIdx.x * 4u, m0 = blockIdx.y * 64u;
    if (g_nt_base >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt_base >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = (g_nt_base - args.nt_off[pi]) + (uint32_t)(wn * 2);
    const uint32_t nt1 = nt0 + 1u, N = args.N[pi], ng = K >> 5u;
    const bool nv0 = ((nt0 << 4u) < N), nv1 = ((nt1 << 4u) < N);

    const uint32_t *sc0 = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt0 * ng) * 16u;
    const uint32_t *sc1 = sc0 + (size_t)ng * 16u;
    const uint32_t *w0 = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt0 * ng) * 64u;
    const uint32_t *w1 = w0 + (size_t)ng * 64u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][32];
    const uint32_t r_ld = tid >> 2u, c8_ld = tid & 3u, sw_ld = c8_ld ^ (r_ld & 3u);
    const uint32_t g_r = m0 + r_ld;
    const bool r_ok = (g_r < M);
    const uint16_t *x_row = r_ok ? (x_bf16 + (size_t)g_r * K + (c8_ld << 3u)) : nullptr;

    uint4 rx{};
    auto fetch_x = [&](uint32_t kg) __attribute__((always_inline)) {
        rx = r_ok ? *reinterpret_cast<const uint4 *>(x_row + ((size_t)kg << 5u)) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_x = [&](uint32_t buf) __attribute__((always_inline)) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r_ld] + (sw_ld << 3u)) = q4_bf16u4_to_f16x8(rx);
    };

    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_x(0u);
    uint32_t sc0_c = nv0 ? sc0[lane16] : 0u, r00_c = nv0 ? w0[lane] : 0u, r01_c = nv0 ? w0[32 + lane] : 0u;
    uint32_t sc1_c = nv1 ? sc1[lane16] : 0u, r10_c = nv1 ? w1[lane] : 0u, r11_c = nv1 ? w1[32 + lane] : 0u;
    stash_x(0u);
    __syncthreads();

    const uint32_t wr = (uint32_t)(wm * 16 + lane16), rsw = wr & 3u;
    const uint32_t c0_off = ((uint32_t)khalf ^ rsw) << 3u;
    const uint32_t c1_off = (((uint32_t)khalf + 2u) ^ rsw) << 3u;

    for (uint32_t kg = 0u; kg < ng; ++kg) {
        const uint32_t cur = kg & 1u, kgn = kg + 1u;
        uint32_t sc0_n = sc0_c, r00_n = r00_c, r01_n = r01_c;
        uint32_t sc1_n = sc1_c, r10_n = r10_c, r11_n = r11_c;
        if (kgn < ng) {
            fetch_x(kgn);
            if (nv0) {
                sc0_n = sc0[(size_t)kgn * 16u + (uint32_t)lane16];
                r00_n = w0[(size_t)kgn * 64u + (uint32_t)lane];
                r01_n = w0[(size_t)kgn * 64u + 32u + (uint32_t)lane];
            }
            if (nv1) {
                sc1_n = sc1[(size_t)kgn * 16u + (uint32_t)lane16];
                r10_n = w1[(size_t)kgn * 64u + (uint32_t)lane];
                r11_n = w1[(size_t)kgn * 64u + 32u + (uint32_t)lane];
            }
        }
        const q4_dense_f16x8 av0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][wr] + c0_off);
        const q4_dense_f16x8 av1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][wr] + c1_off);
        if (nv0) {
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r00_c, sc0_c), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r01_c, sc0_c), acc0);
        }
        if (nv1) {
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r10_c, sc1_c), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r11_c, sc1_c), acc1);
        }
        sc0_c = sc0_n; r00_c = r00_n; r01_c = r01_n;
        sc1_c = sc1_n; r10_c = r10_n; r11_c = r11_n;
        if (kgn < ng) {
            stash_x(cur ^ 1u);
            __syncthreads();
        }
    }

    void *y_out = args.y[pi];
    const uint32_t col0 = (nt0 << 4u) + (uint32_t)lane16, col1 = col0 + 16u;
    const uint32_t r_base = m0 + (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = r_base + (uint32_t)e;
        if (r < M) {
            const size_t base = (size_t)r * N;
            if constexpr (OUT_F32) {
                if (nv0) static_cast<float *>(y_out)[base + col0] = acc0[e];
                if (nv1) static_cast<float *>(y_out)[base + col1] = acc1[e];
            } else {
                if (nv0) static_cast<uint16_t *>(y_out)[base + col0] = q4_f32_to_bf16(acc0[e]);
                if (nv1) static_cast<uint16_t *>(y_out)[base + col1] = q4_f32_to_bf16(acc1[e]);
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Fused SwiGLU(gate, up) + AFFINE-4b-g32 down_proj WMMA (M = 1..64, 16 rows/block.y, 8 waves). */
__global__ void __launch_bounds__(256) q4_tp2_a4_swiglu_down_m16_k(
    const uint16_t *__restrict__ g_bf16, const uint16_t *__restrict__ u_bf16,
    const uint32_t *__restrict__ w_a4, const uint32_t *__restrict__ sc_bi,
    uint16_t *__restrict__ y_out, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt = blockIdx.x, m0 = blockIdx.y * 16u, ng = K >> 5u;
    if ((nt << 4u) >= N || m0 >= M) return;
    const uint32_t *sc_base = sc_bi + ((size_t)nt * ng) * 16u, *w_base = w_a4 + ((size_t)nt * ng) * 64u;
    const bool m_valid = (m0 + (uint32_t)lane16) < M;
    q4_f32x8 acc = {};
    auto load_sw = [](const uint16_t *gp, const uint16_t *up) -> q4_dense_f16x8 {
        const uint4 rg = *reinterpret_cast<const uint4 *>(gp), ru = *reinterpret_cast<const uint4 *>(up);
        const uint16_t *ga = reinterpret_cast<const uint16_t *>(&rg), *ua = reinterpret_cast<const uint16_t *>(&ru);
        q4_dense_f16x8 out;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = (_Float16)q4_round_bf16(q4_silu(q4_bf16_to_f32(ga[j])) * q4_bf16_to_f32(ua[j]));
        return out;
    };
    if ((uint32_t)wave < ng) {
        uint32_t sc_cur = __builtin_nontemporal_load(sc_base + (size_t)wave * 16u + (uint32_t)lane16);
        uint32_t r0_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + lane);
        uint32_t r1_cur = __builtin_nontemporal_load(w_base + (size_t)wave * 64u + 32u + lane);
        for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 8u) {
            const uint32_t kgn = kg + 8u;
            uint32_t sc_nxt = sc_cur, r0_nxt = r0_cur, r1_nxt = r1_cur;
            if (kgn < ng) {
                sc_nxt = __builtin_nontemporal_load(sc_base + (size_t)kgn * 16u + (uint32_t)lane16);
                const uint32_t *wtn = w_base + (size_t)kgn * 64u;
                r0_nxt = __builtin_nontemporal_load(wtn + lane); r1_nxt = __builtin_nontemporal_load(wtn + 32u + lane);
            }
            q4_dense_f16x8 av0 = {}, av1 = {};
            if (m_valid) {
                const size_t off = (size_t)(m0 + (uint32_t)lane16) * K + (kg << 5u) + (uint32_t)(khalf * 8);
                av0 = load_sw(g_bf16 + off, u_bf16 + off); av1 = load_sw(g_bf16 + off + 16u, u_bf16 + off + 16u);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r0_cur, sc_cur), acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r1_cur, sc_cur), acc);
            sc_cur = sc_nxt; r0_cur = r0_nxt; r1_cur = r1_nxt;
        }
    }
    __shared__ float s_red[8][16][16];
    const int r0 = khalf * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[wave][r0 + e][lane16] = acc[e];
    __syncthreads();
    if (wave == 0) {
        const uint32_t col = (nt << 4u) + (uint32_t)lane16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t r = m0 + (uint32_t)(r0 + e);
            if (r < M) {
                const float tot = ((s_red[0][r0 + e][lane16] + s_red[1][r0 + e][lane16])
                                 + (s_red[2][r0 + e][lane16] + s_red[3][r0 + e][lane16]))
                                + ((s_red[4][r0 + e][lane16] + s_red[5][r0 + e][lane16])
                                 + (s_red[6][r0 + e][lane16] + s_red[7][r0 + e][lane16]));
                y_out[(size_t)r * N + col] = q4_f32_to_bf16(tot);
            }
        }
    }
#else
    (void)g_bf16; (void)u_bf16; (void)w_a4; (void)sc_bi; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

#endif /* Q4_TP2_AFFINE4_PREFILL_HPP */
