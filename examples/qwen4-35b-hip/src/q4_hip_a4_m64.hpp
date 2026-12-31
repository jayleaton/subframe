/*
 * q4_hip_a4_m64.hpp — 64M x 64N x 32K double-buffered LDS A / L2-cached affine-4b B
 * multi-output WMMA kernel (M = 33..64, 256T) and vectorized uint4 BF16 SwiGLU.
 */
#ifndef Q4_HIP_A4_M64_HPP
#define Q4_HIP_A4_M64_HPP

template <int OUT_F32>
__global__ void __launch_bounds__(256, 2) q4_a4_multi_m64_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wave = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int wm = wave >> 2;
    const int wn = wave & 3;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt4 = blockIdx.x;
    const uint32_t g_nt = g_nt4 * 4u + (uint32_t)wn;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N || ng == 0u) return;

    const uint32_t *w_base = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
    const uint32_t *sc_base = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][32];
    const uint32_t r0 = tid >> 2u;
    const uint32_t c8 = tid & 3u;
    const uint32_t sw = c8 ^ (r0 & 3u);
    const bool lv = (r0 < M);
    const uint16_t *lx = lv ? (x_bf16 + (size_t)r0 * K + (c8 << 3u)) : nullptr;

    uint4 rx{};
    auto fetch_x = [&](uint32_t kg) {
        rx = lv ? *reinterpret_cast<const uint4 *>(lx + ((size_t)kg << 5u)) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_x = [&](uint32_t buf) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r0] + (sw << 3u)) = q4_bf16u4_to_f16x8(rx);
    };

    fetch_x(0u);
    uint32_t sc_cur = sc_base[lane16];
    uint32_t w0_cur = w_base[lane];
    uint32_t w1_cur = w_base[32u + lane];
    stash_x(0u);
    q4_lds_barrier();

    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t row0 = (uint32_t)(wm * 32 + lane16);
    const uint32_t row1 = row0 + 16u;
    const uint32_t rsw = (uint32_t)(lane16 & 3);
    const uint32_t c8_0 = (uint32_t)khalf ^ rsw;
    const uint32_t c8_1 = (2u + (uint32_t)khalf) ^ rsw;

    for (uint32_t kg = 0u; kg < ng; ++kg) {
        const uint32_t cur = kg & 1u;
        uint32_t sc_nxt = sc_cur, w0_nxt = w0_cur, w1_nxt = w1_cur;
        if (kg + 1u < ng) {
            fetch_x(kg + 1u);
            sc_nxt = sc_base[(size_t)(kg + 1u) * 16u + (uint32_t)lane16];
            const uint32_t *wtn = w_base + (size_t)(kg + 1u) * 64u;
            w0_nxt = wtn[lane];
            w1_nxt = wtn[32u + lane];
        }
        const q4_dense_f16x8 b0 = q4_dequant_a4x8_to_f16x8(w0_cur, sc_cur);
        const q4_dense_f16x8 b1 = q4_dequant_a4x8_to_f16x8(w1_cur, sc_cur);
        const q4_dense_f16x8 a00 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row0] + (c8_0 << 3u));
        const q4_dense_f16x8 a01 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row0] + (c8_1 << 3u));
        const q4_dense_f16x8 a10 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row1] + (c8_0 << 3u));
        const q4_dense_f16x8 a11 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row1] + (c8_1 << 3u));
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a00, b0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a10, b0, acc1);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a01, b1, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a11, b1, acc1);
        sc_cur = sc_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        if (kg + 1u < ng) {
            stash_x(cur ^ 1u);
            q4_lds_barrier();
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const uint32_t r_base = (uint32_t)(wm * 32 + khalf * 8);
    void *y_out = args.y[pi];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = r_base + (uint32_t)e;
        if (r < M) {
            const size_t idx = (size_t)r * N + col;
            if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc0[e];
            else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc0[e]);
        }
        const uint32_t r2 = r + 16u;
        if (r2 < M) {
            const size_t idx = (size_t)r2 * N + col;
            if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc1[e];
            else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc1[e]);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

__global__ void __launch_bounds__(256) q4_swiglu_bf16_vec_kernel(
    const uint16_t *__restrict__ g,
    const uint16_t *__restrict__ u,
    uint16_t       *__restrict__ out,
    size_t          n8
) {
    const size_t idx = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (idx >= n8) return;
    const uint4 gv = reinterpret_cast<const uint4 *>(g)[idx];
    const uint4 uv = reinterpret_cast<const uint4 *>(u)[idx];
    const uint32_t ga[4] = { gv.x, gv.y, gv.z, gv.w };
    const uint32_t ua[4] = { uv.x, uv.y, uv.z, uv.w };
    uint32_t oa[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g0 = __uint_as_float(ga[i] << 16u);
        const float g1 = __uint_as_float(ga[i] & 0xFFFF0000u);
        const float u0 = __uint_as_float(ua[i] << 16u);
        const float u1 = __uint_as_float(ua[i] & 0xFFFF0000u);
        const float y0 = q4_silu(g0) * u0;
        const float y1 = q4_silu(g1) * u1;
        oa[i] = (uint32_t)q4_f32_to_bf16(y0) | ((uint32_t)q4_f32_to_bf16(y1) << 16u);
    }
    reinterpret_cast<uint4 *>(out)[idx] = make_uint4(oa[0], oa[1], oa[2], oa[3]);
}

/* 64M x 16N (128T, 4M x 1N) affine-4b WMMA for narrow N <= 2560 (saturates all 64 CUs with >= 128 WGs!). */
template <int OUT_F32>
__global__ void __launch_bounds__(128, 4) q4_a4_multi_m64_n16_kernel(
    const uint16_t     *__restrict__ x_bf16,
    Q4TiledI8MultiArgs  args,
    uint32_t            M,
    uint32_t            K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wm = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t g_nt = blockIdx.x;
    if (g_nt >= args.nt_off[args.count]) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt = g_nt - args.nt_off[pi];
    const uint32_t N = args.N[pi];
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N || ng == 0u) return;

    const uint32_t *w_base = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt * ng) * 64u;
    const uint32_t *sc_base = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt * ng) * 16u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][32];
    const uint32_t r0 = tid >> 2u;
    const uint32_t r1 = r0 + 32u;
    const uint32_t c8 = tid & 3u;
    const uint32_t sw0 = c8 ^ (r0 & 3u);
    const uint32_t sw1 = c8 ^ (r1 & 3u);
    const bool lv0 = (r0 < M), lv1 = (r1 < M);
    const uint16_t *lx0 = lv0 ? (x_bf16 + (size_t)r0 * K + (c8 << 3u)) : nullptr;
    const uint16_t *lx1 = lv1 ? (x_bf16 + (size_t)r1 * K + (c8 << 3u)) : nullptr;

    uint4 rx0{}, rx1{};
    auto fetch_x = [&](uint32_t kg) {
        const size_t ko = (size_t)kg << 5u;
        rx0 = lv0 ? *reinterpret_cast<const uint4 *>(lx0 + ko) : make_uint4(0u, 0u, 0u, 0u);
        rx1 = lv1 ? *reinterpret_cast<const uint4 *>(lx1 + ko) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_x = [&](uint32_t buf) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r0] + (sw0 << 3u)) = q4_bf16u4_to_f16x8(rx0);
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r1] + (sw1 << 3u)) = q4_bf16u4_to_f16x8(rx1);
    };

    fetch_x(0u);
    uint32_t sc_cur = sc_base[lane16];
    uint32_t w0_cur = w_base[lane];
    uint32_t w1_cur = w_base[32u + lane];
    stash_x(0u);
    q4_lds_barrier();

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t row = (uint32_t)(wm * 16 + lane16);
    const uint32_t rsw = (uint32_t)(lane16 & 3);
    const uint32_t c8_0 = (uint32_t)khalf ^ rsw;
    const uint32_t c8_1 = (2u + (uint32_t)khalf) ^ rsw;

    for (uint32_t kg = 0u; kg < ng; ++kg) {
        const uint32_t cur = kg & 1u;
        uint32_t sc_nxt = sc_cur, w0_nxt = w0_cur, w1_nxt = w1_cur;
        if (kg + 1u < ng) {
            fetch_x(kg + 1u);
            sc_nxt = sc_base[(size_t)(kg + 1u) * 16u + (uint32_t)lane16];
            const uint32_t *wtn = w_base + (size_t)(kg + 1u) * 64u;
            w0_nxt = wtn[lane];
            w1_nxt = wtn[32u + lane];
        }
        const q4_dense_f16x8 b0 = q4_dequant_a4x8_to_f16x8(w0_cur, sc_cur);
        const q4_dense_f16x8 b1 = q4_dequant_a4x8_to_f16x8(w1_cur, sc_cur);
        const q4_dense_f16x8 a0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row] + (c8_0 << 3u));
        const q4_dense_f16x8 a1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row] + (c8_1 << 3u));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc);
        sc_cur = sc_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        if (kg + 1u < ng) {
            stash_x(cur ^ 1u);
            q4_lds_barrier();
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const uint32_t r_base = (uint32_t)(wm * 16 + khalf * 8);
    void *y_out = args.y[pi];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = r_base + (uint32_t)e;
        if (r < M) {
            const size_t idx = (size_t)r * N + col;
            if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[e];
            else static_cast<uint16_t *>(y_out)[idx] = q4_f32_to_bf16(acc[e]);
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

static __device__ __forceinline__ q4_dense_f16x8 q4_swiglu_bf16u4_to_f16x8(uint4 gv, uint4 uv) {
    const uint32_t ga[4] = { gv.x, gv.y, gv.z, gv.w };
    const uint32_t ua[4] = { uv.x, uv.y, uv.z, uv.w };
    q4_dense_f16x8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g0 = __uint_as_float(ga[i] << 16u);
        const float g1 = __uint_as_float(ga[i] & 0xFFFF0000u);
        const float u0 = __uint_as_float(ua[i] << 16u);
        const float u1 = __uint_as_float(ua[i] & 0xFFFF0000u);
        out[2 * i + 0] = (_Float16)(q4_silu(g0) * u0);
        out[2 * i + 1] = (_Float16)(q4_silu(g1) * u1);
    }
    return out;
}

/* Fused SwiGLU(g, u) + Affine-4b Down WMMA for M = 17..64 (128T, 128 WGs for N=2048, 0 SwiGLU HBM roundtrip!). */
__global__ void __launch_bounds__(128, 4) q4_a4_swiglu_down_m64_n16_kernel(
    const uint16_t *__restrict__ g_bf16,
    const uint16_t *__restrict__ u_bf16,
    const void     *__restrict__ w_ptr,
    const uint32_t *__restrict__ sc_ptr,
    uint16_t       *__restrict__ y_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const int wm = __builtin_amdgcn_readfirstlane((int)(tid >> 5u));
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nt = blockIdx.x;
    const uint32_t ng = K >> 5u;
    if ((nt << 4u) >= N || ng == 0u) return;

    const uint32_t *w_base = static_cast<const uint32_t *>(w_ptr) + ((size_t)nt * ng) * 64u;
    const uint32_t *sc_base = sc_ptr + ((size_t)nt * ng) * 16u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][32];
    const uint32_t r0 = tid >> 2u;
    const uint32_t r1 = r0 + 32u;
    const uint32_t c8 = tid & 3u;
    const uint32_t sw0 = c8 ^ (r0 & 3u);
    const uint32_t sw1 = c8 ^ (r1 & 3u);
    const bool lv0 = (r0 < M), lv1 = (r1 < M);
    const uint16_t *lg0 = lv0 ? (g_bf16 + (size_t)r0 * K + (c8 << 3u)) : nullptr;
    const uint16_t *lu0 = lv0 ? (u_bf16 + (size_t)r0 * K + (c8 << 3u)) : nullptr;
    const uint16_t *lg1 = lv1 ? (g_bf16 + (size_t)r1 * K + (c8 << 3u)) : nullptr;
    const uint16_t *lu1 = lv1 ? (u_bf16 + (size_t)r1 * K + (c8 << 3u)) : nullptr;

    uint4 rg0{}, ru0{}, rg1{}, ru1{};
    auto fetch_gu = [&](uint32_t kg) {
        const size_t ko = (size_t)kg << 5u;
        rg0 = lv0 ? *reinterpret_cast<const uint4 *>(lg0 + ko) : make_uint4(0u, 0u, 0u, 0u);
        ru0 = lv0 ? *reinterpret_cast<const uint4 *>(lu0 + ko) : make_uint4(0u, 0u, 0u, 0u);
        rg1 = lv1 ? *reinterpret_cast<const uint4 *>(lg1 + ko) : make_uint4(0u, 0u, 0u, 0u);
        ru1 = lv1 ? *reinterpret_cast<const uint4 *>(lu1 + ko) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_gu = [&](uint32_t buf) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r0] + (sw0 << 3u)) = q4_swiglu_bf16u4_to_f16x8(rg0, ru0);
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r1] + (sw1 << 3u)) = q4_swiglu_bf16u4_to_f16x8(rg1, ru1);
    };

    fetch_gu(0u);
    uint32_t sc_cur = sc_base[lane16];
    uint32_t w0_cur = w_base[lane];
    uint32_t w1_cur = w_base[32u + lane];
    stash_gu(0u);
    q4_lds_barrier();

    q4_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const uint32_t row = (uint32_t)(wm * 16 + lane16);
    const uint32_t rsw = (uint32_t)(lane16 & 3);
    const uint32_t c8_0 = (uint32_t)khalf ^ rsw;
    const uint32_t c8_1 = (2u + (uint32_t)khalf) ^ rsw;

    for (uint32_t kg = 0u; kg < ng; ++kg) {
        const uint32_t cur = kg & 1u;
        uint32_t sc_nxt = sc_cur, w0_nxt = w0_cur, w1_nxt = w1_cur;
        if (kg + 1u < ng) {
            fetch_gu(kg + 1u);
            sc_nxt = sc_base[(size_t)(kg + 1u) * 16u + (uint32_t)lane16];
            const uint32_t *wtn = w_base + (size_t)(kg + 1u) * 64u;
            w0_nxt = wtn[lane];
            w1_nxt = wtn[32u + lane];
        }
        const q4_dense_f16x8 b0 = q4_dequant_a4x8_to_f16x8(w0_cur, sc_cur);
        const q4_dense_f16x8 b1 = q4_dequant_a4x8_to_f16x8(w1_cur, sc_cur);
        const q4_dense_f16x8 a0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row] + (c8_0 << 3u));
        const q4_dense_f16x8 a1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][row] + (c8_1 << 3u));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc);
        sc_cur = sc_nxt; w0_cur = w0_nxt; w1_cur = w1_nxt;
        if (kg + 1u < ng) {
            stash_gu(cur ^ 1u);
            q4_lds_barrier();
        }
    }

    const uint32_t col = (nt << 4u) + (uint32_t)lane16;
    const uint32_t r_base = (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = r_base + (uint32_t)e;
        if (r < M) y_out[(size_t)r * N + col] = q4_f32_to_bf16(acc[e]);
    }
#else
    (void)g_bf16; (void)u_bf16; (void)w_ptr; (void)sc_ptr; (void)y_out; (void)M; (void)K; (void)N;
#endif
}

#endif /* Q4_HIP_A4_M64_HPP */
