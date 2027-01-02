/*
 * q4_tp2_w128_prefill.hpp — TP=2 High-Throughput Grouped 256x256 BK=64 (512T, 64 KiB LDS)
 * & 256x128 BK=32 (256T, 24 KiB LDS) Pure-INT32 GFX12 iu8 WMMA Prefill Kernels (M > 64)
 * for per-channel Q4_TP2_PROJ_INT8_W128, plus Fused Paired F16 WMMA (`in_a + in_b`).
 */
#ifndef Q4_TP2_W128_PREFILL_HPP
#define Q4_TP2_W128_PREFILL_HPP

#include "q4_hip_common.hpp"
#include "q4_w10_api.hpp"

typedef uint32_t q4_tp2_p128_u32x2 __attribute__((ext_vector_type(2)));
typedef float    q4_tp2_p128_f32x4 __attribute__((ext_vector_type(4)));
typedef int      q4_tp2_p128_i32x2 __attribute__((ext_vector_type(2)));
typedef int      q4_tp2_p128_i32x8 __attribute__((ext_vector_type(8)));

struct Q4Tp2W128PrefillArgs {
    const uint4    *w[4];
    const uint16_t *sc[4];
    void           *y[4];
    uint32_t        N[4];
    uint32_t        nb_off[5];
    uint32_t        pair_off[5];
    uint32_t        count;
};

static __device__ __forceinline__ float q4_tp2_p128_u4_amax(uint4 u, float amax) {
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.x << 16u)), fabsf(__uint_as_float(u.x & 0xFFFF0000u))));
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.y << 16u)), fabsf(__uint_as_float(u.y & 0xFFFF0000u))));
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.z << 16u)), fabsf(__uint_as_float(u.z & 0xFFFF0000u))));
    return fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.w << 16u)), fabsf(__uint_as_float(u.w & 0xFFFF0000u))));
}

/* Single-pass BF16 -> row-major INT8 quantizer with per-row x_sc[M] (register-cached for K <= 4096). */
__global__ void __launch_bounds__(256) q4_tp2_quant_x_w128_perrow_k(
    const uint16_t *__restrict__ x_bf16,
    int8_t         *__restrict__ x_q,
    float          *__restrict__ x_sc,
    uint32_t        K,
    const uint32_t *__restrict__ d_actual_M = nullptr
) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x, n8 = K >> 3u;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && r >= am) return;
    }
    const uint16_t *row = x_bf16 + (size_t)r * K;
    int8_t *qrow = x_q + (size_t)r * K;

    uint4 c0{}, c1{};
    const bool cached = (n8 <= 512u);
    float amax = 0.0f;
    if (cached) {
        if (tid < n8) { c0 = *reinterpret_cast<const uint4 *>(row + (size_t)tid * 8u); amax = q4_tp2_p128_u4_amax(c0, amax); }
        if (tid + 256u < n8) { c1 = *reinterpret_cast<const uint4 *>(row + (size_t)(tid + 256u) * 8u); amax = q4_tp2_p128_u4_amax(c1, amax); }
    } else {
        for (uint32_t i = tid; i < n8; i += 256u) amax = q4_tp2_p128_u4_amax(*reinterpret_cast<const uint4 *>(row + (size_t)i * 8u), amax);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
        x_sc[r] = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = (sm[0] > 1e-12f) ? (127.0f / sm[0]) : 0.0f;

    auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    };
    auto emit8 = [&](uint32_t i, uint4 u) {
        *reinterpret_cast<uint2 *>(qrow + (size_t)i * 8u) = make_uint2(
            pack4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                  __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u)),
            pack4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                  __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u))
        );
    };
    if (cached) {
        if (tid < n8) emit8(tid, c0);
        if (tid + 256u < n8) emit8(tid + 256u, c1);
    } else {
        for (uint32_t i = tid; i < n8; i += 256u) emit8(i, *reinterpret_cast<const uint4 *>(row + (size_t)i * 8u));
    }
}

#include "q4_tp2_p6_pf_w128.hpp"

static __device__ __forceinline__ int q4_tp2_w128_a_off(int r, int h) {
    return r * 32 + 16 * (h ^ ((r >> 2) & 1));
}

static __device__ __forceinline__ void q4_tp2_w128_wmma_4x4(
    const int8_t *xa, const uint32_t *wb, q4_tp2_p128_i32x8 (&acc)[4][4]
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint4 a_reg[4], b_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const uint4 *>(xa + i * 512);
#pragma unroll
    for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const uint4 *>(wb + j * 128);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const q4_tp2_p128_i32x2 bk0 = {(int)b_reg[j].x, (int)b_reg[j].y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const q4_tp2_p128_i32x2 ak0 = {(int)a_reg[i].x, (int)a_reg[i].y};
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ak0, true, bk0, acc[i][j], false);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const q4_tp2_p128_i32x2 bk1 = {(int)b_reg[j].z, (int)b_reg[j].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const q4_tp2_p128_i32x2 ak1 = {(int)a_reg[i].z, (int)a_reg[i].w};
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ak1, true, bk1, acc[i][j], false);
        }
    }
#else
    (void)xa; (void)wb; (void)acc;
#endif
}

template <int OUT_F32, bool NT_STORE = true>
static __device__ __forceinline__ void q4_tp2_w128_store4_nt(void *dst, size_t off, q4_tp2_p128_f32x4 u4) {
    if constexpr (OUT_F32) {
        q4_tp2_p128_f32x4 *p = reinterpret_cast<q4_tp2_p128_f32x4 *>(static_cast<float *>(dst) + off);
        if constexpr (NT_STORE) __builtin_nontemporal_store(u4, p);
        else *p = u4;
    } else {
        const uint32_t lo = (uint32_t)q4_f32_to_bf16(u4[0]) | ((uint32_t)q4_f32_to_bf16(u4[1]) << 16u);
        const uint32_t hi = (uint32_t)q4_f32_to_bf16(u4[2]) | ((uint32_t)q4_f32_to_bf16(u4[3]) << 16u);
        q4_tp2_p128_u32x2 *p = reinterpret_cast<q4_tp2_p128_u32x2 *>(static_cast<uint16_t *>(dst) + off);
        const q4_tp2_p128_u32x2 v = {lo, hi};
        if constexpr (NT_STORE) __builtin_nontemporal_store(v, p);
        else *p = v;
    }
}

/* 256M x 256N x 64K double-buffered LDS A+B pure-iu8 WMMA core (512T, 64 KiB LDS, 64 WMMAs/barrier). */
template <int OUT_F32, bool NT_STORE = true>
static __device__ __forceinline__ void q4_tp2_w128_tile_256x256_bk64(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    void *__restrict__ y_out, uint32_t row0, uint32_t cnt,
    uint32_t nb0, uint32_t nb1, bool has_nb1, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][64][128]; } e;
        struct { uint16_t epi[2][64][132]; float xsc[256]; } e16;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = __builtin_amdgcn_readfirstlane(wave >> 2);
    const int wn = __builtin_amdgcn_readfirstlane(wave & 3);
    const int b_nb_w = __builtin_amdgcn_readfirstlane(wn >> 1);
    const uint32_t n_k32 = K >> 5u;

    q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    {
        const int a_row = tid >> 1, a_half = tid & 1;
        const int b_nb_sel = __builtin_amdgcn_readfirstlane(tid >> 8), b_t = tid & 255;
        const uint32_t w_grp = __builtin_amdgcn_readfirstlane(
            (b_nb_sel ? nb1 : nb0) * 8u + (uint32_t)(b_t >> 5));
        const int8_t *x_tile = x_q + (size_t)row0 * K;
        const uint32_t a_row_s = ((uint32_t)a_row < cnt) ? (uint32_t)a_row : (cnt - 1u);
        const uint32_t x_off_u32 = a_row_s * K + (uint32_t)(a_half * 16);
        const uint32_t w_lane_off = (uint32_t)(b_t & 31);
        const uint4 *w_wave = w_tiled + ((size_t)w_grp * n_k32) * 32u;
        const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
        const int b_lane_lds = (((wn & 1) * 4) * 32 + lane) * 4;

        uint4 rx{}, rw{};
        auto fetch32 = [&](const int8_t *xp, const uint4 *wp) __attribute__((always_inline)) {
            rx = *reinterpret_cast<const uint4 *>(xp + x_off_u32);
            rw = wp[w_lane_off];
        };
        auto stash32 = [&](int buf, int s) __attribute__((always_inline)) {
            *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 0) + a_half * 8) = make_uint2(rx.x, rx.y);
            *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 1) + a_half * 8) = make_uint2(rx.z, rx.w);
            *reinterpret_cast<uint4 *>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
        };
        auto compute_sub = [&](int buf, int s) __attribute__((always_inline)) {
            q4_tp2_w128_wmma_4x4(sm.k.xs[buf][s] + a_lane, sm.k.ws[buf][s][b_nb_w] + b_lane_lds, acc);
        };

        fetch32(x_tile, w_wave); stash32(0, 0);
        fetch32(x_tile + 32, w_wave + 32); stash32(0, 1);
        q4_lds_barrier();
        for (uint32_t k32 = 0u; k32 < n_k32; k32 += 4u) {
            if (k32 + 2u < n_k32) fetch32(x_tile + 64, w_wave + 64);
            compute_sub(0, 0);
            if (k32 + 2u < n_k32) { stash32(1, 0); fetch32(x_tile + 96, w_wave + 96); }
            compute_sub(0, 1);
            if (k32 + 2u < n_k32) {
                stash32(1, 1); q4_lds_barrier();
                x_tile += 128; w_wave += 128;
                if (k32 + 4u < n_k32) fetch32(x_tile, w_wave);
                compute_sub(1, 0);
                if (k32 + 4u < n_k32) { stash32(0, 0); fetch32(x_tile + 32, w_wave + 32); }
                compute_sub(1, 1);
                if (k32 + 4u < n_k32) { stash32(0, 1); q4_lds_barrier(); }
            }
        }
    }
    q4_lds_barrier();

    float wsc[4];
    const uint32_t wsc_base = ((b_nb_w ? nb1 : nb0) * 128u) + (uint32_t)((wn & 1) * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);

    const int e_nb_sel = __builtin_amdgcn_readfirstlane(wave >> 3);
    const int e_w8 = __builtin_amdgcn_readfirstlane(wave & 7);
    const uint32_t col_base = (e_nb_sel ? nb1 : nb0) * 128u + (uint32_t)(4 * lane);
    if constexpr (OUT_F32 == 0) {
        if (tid < 256) sm.e16.xsc[tid] = ((uint32_t)tid < cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
        q4_lds_barrier();
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti > 0) q4_lds_barrier();
            const int rbase = wm * 16 + 8 * h;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float xs = sm.e16.xsc[wm * 64 + 16 * ti + 8 * h + r];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + l15;
                    sm.e16.epi[b_nb_w][rbase + r][col] = q4_f32_to_bf16((float)acc[ti][j][r] * (xs * wsc[j]));
                }
            }
            q4_lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const uint32_t row = (uint32_t)((rloc >> 4) * 64 + 16 * ti + (rloc & 15));
                    if (row < cnt) {
                        const q4_tp2_p128_u32x2 v =
                            *reinterpret_cast<const q4_tp2_p128_u32x2 *>(&sm.e16.epi[e_nb_sel][rloc][4 * lane]);
                        q4_tp2_p128_u32x2 *dst = reinterpret_cast<q4_tp2_p128_u32x2 *>(
                            static_cast<uint16_t *>(y_out) + ((size_t)row0 + row) * N + col_base);
                        if constexpr (NT_STORE) __builtin_nontemporal_store(v, dst);
                        else *dst = v;
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti > 0) q4_lds_barrier();
            const int rbase = wm * 16 + 8 * h;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t r_w = (uint32_t)(wm * 64 + 16 * ti + 8 * h + r);
                const float xs = (r_w < cnt) ? x_sc[row0 + r_w] : 0.f;
                const int rloc = rbase + r;
                const int swiz = (rloc & 8) << 1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ((wn & 1) * 64 + j * 16 + l15) ^ swiz;
                    sm.e.epi[b_nb_w][rloc][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
                }
            }
            q4_lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const uint32_t row = (uint32_t)((rloc >> 4) * 64 + 16 * ti + (rloc & 15));
                    if (row < cnt) {
                        const int c4 = (4 * lane) ^ ((rloc & 8) << 1);
                        const q4_tp2_p128_f32x4 u4 =
                            *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[e_nb_sel][rloc][c4]);
                        q4_tp2_w128_store4_nt<OUT_F32, NT_STORE>(y_out, ((size_t)row0 + row) * N + col_base, u4);
                    }
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)y_out;
    (void)row0; (void)cnt; (void)nb0; (void)nb1; (void)has_nb1; (void)K; (void)N;
#endif
}

/* 256M x 128N x 32K double-buffered LDS A+B pure-iu8 WMMA core (256T, 24 KiB LDS, 2 WGs/CU). */
template <int OUT_F32, bool NT_STORE = true>
static __device__ __forceinline__ void q4_tp2_w128_tile_256x128_bk32(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    void *__restrict__ y_out, uint32_t row0, uint32_t cnt, uint32_t nb, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][256 * 32]; uint32_t ws[2][1024]; } k;
        struct { float epi[32][132]; float xsc[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const uint32_t n_k32 = K >> 5u;

    const int8_t *x_tile = x_q + (size_t)row0 * K;
    const size_t x_off = (size_t)((tid < (int)cnt) ? (uint32_t)tid : (cnt - 1u)) * K;
    const uint4 *w_base = w_tiled + ((size_t)(nb * 8u + (uint32_t)(tid >> 5)) * n_k32) * 32u + (tid & 31);

    uint4 rx0{}, rx1{}, rw{};
    auto fetch_step = [&](uint32_t k32) __attribute__((always_inline)) {
        const int8_t *xc = x_tile + x_off + (size_t)k32 * 32u;
        rx0 = *reinterpret_cast<const uint4 *>(xc);
        rx1 = *reinterpret_cast<const uint4 *>(xc + 16);
        rw = w_base[(size_t)k32 * 32u];
    };
    auto stash_step = [&](int buf) __attribute__((always_inline)) {
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_tp2_w128_a_off(tid, 0)) = make_uint4(rx0.x, rx0.y, rx1.x, rx1.y);
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_tp2_w128_a_off(tid, 1)) = make_uint4(rx0.z, rx0.w, rx1.z, rx1.w);
        *reinterpret_cast<uint4 *>(sm.k.ws[buf] + tid * 4) = rw;
    };

    q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
    const int b_lane_lds = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) __attribute__((always_inline)) {
        q4_tp2_w128_wmma_4x4(sm.k.xs[buf] + a_lane, sm.k.ws[buf] + b_lane_lds, acc);
    };

    fetch_step(0u); stash_step(0); q4_lds_barrier();
    for (uint32_t k32 = 0u; k32 < n_k32; k32 += 2u) {
        fetch_step(k32 + 1u);
        compute_buf(0);
        stash_step(1); q4_lds_barrier();
        if (k32 + 2u < n_k32) fetch_step(k32 + 2u);
        compute_buf(1);
        if (k32 + 2u < n_k32) { stash_step(0); q4_lds_barrier(); }
    }
    q4_lds_barrier();

    sm.e.xsc[tid] = (tid < (int)cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
    float wsc[4];
    const uint32_t wsc_base = nb * 128u + (uint32_t)(wn * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);
    q4_lds_barrier();

    const uint32_t col_base = nb * 128u + (uint32_t)(4 * lane);
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if ((uint32_t)(half_wm * 128) >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if ((uint32_t)(half_wm * 128 + 16 * ti) >= cnt) break;
            if (half_wm > 0 || ti > 0) q4_lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const float xs = sm.e.xsc[wm * 64 + 16 * ti + 8 * h + r];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = wn * 64 + j * 16 + l15;
                        sm.e.epi[rbase + r][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
                    }
                }
            }
            q4_lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const uint32_t row = (uint32_t)((half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15));
                if (row < cnt) {
                    const q4_tp2_p128_f32x4 u4 = *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[rloc][4 * lane]);
                    q4_tp2_w128_store4_nt<OUT_F32, NT_STORE>(y_out, ((size_t)row0 + row) * N + col_base, u4);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)y_out;
    (void)row0; (void)cnt; (void)nb; (void)K; (void)N;
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define Q4_TP2_W128_LB256 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define Q4_TP2_W128_LB512 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_TP2_W128_LB256 __launch_bounds__(256)
#define Q4_TP2_W128_LB512 __launch_bounds__(512)
#endif

template <int OUT_F32, bool NT_STORE = true>
__global__ void Q4_TP2_W128_LB512 q4_tp2_w128_group_256x256_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4Tp2W128PrefillArgs args, uint32_t M, uint32_t K
) {
    uint32_t bx, by;
    q4_band_tile(bx, by);
    if (bx >= args.pair_off[args.count]) return;
    uint32_t pi = 0u;
    while (pi + 1u < args.count && bx >= args.pair_off[pi + 1u]) ++pi;
    const uint32_t nb_m = args.N[pi] >> 7u, nb0 = (bx - args.pair_off[pi]) * 2u;
    const bool has_nb1 = (nb0 + 1u < nb_m);
    const uint32_t row0 = by * 256u;
    if (row0 >= M) return;
    q4_tp2_w128_tile_256x256_bk64<OUT_F32, NT_STORE>(
        x_q, x_sc, args.w[pi], args.sc[pi], args.y[pi],
        row0, (M - row0 < 256u) ? (M - row0) : 256u, nb0, has_nb1 ? (nb0 + 1u) : nb0, has_nb1,
        K, args.N[pi]);
}

template <int OUT_F32, bool NT_STORE = true>
__global__ void Q4_TP2_W128_LB256 q4_tp2_w128_group_256x128_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4Tp2W128PrefillArgs args, uint32_t M, uint32_t K
) {
    uint32_t bx, by;
    q4_band_tile(bx, by);
    if (bx >= args.nb_off[args.count]) return;
    uint32_t pi = 0u;
    while (pi + 1u < args.count && bx >= args.nb_off[pi + 1u]) ++pi;
    const uint32_t row0 = by * 256u;
    if (row0 >= M) return;
    q4_tp2_w128_tile_256x128_bk32<OUT_F32, NT_STORE>(
        x_q, x_sc, args.w[pi], args.sc[pi], args.y[pi],
        row0, (M - row0 < 256u) ? (M - row0) : 256u, bx - args.nb_off[pi], K, args.N[pi]);
}

template <int OUT_F32>
static inline int q4_tp2_w128_prefill_group(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M <= 64u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = ps[0]->K;
    if ((K & 127u) != 0u) return 0;
    Q4Tp2W128PrefillArgs args{};
    args.count = count;
    uint32_t tot_nb = 0u, tot_pairs = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if ((ps[i]->N & 127u) != 0u || ps[i]->K != K) return 0;
        const uint32_t nbi = ps[i]->N >> 7u;
        args.w[i] = (const uint4 *)ps[i]->w; args.sc[i] = (const uint16_t *)ps[i]->suh;
        args.y[i] = ys[i]; args.N[i] = ps[i]->N;
        args.nb_off[i] = tot_nb; args.pair_off[i] = tot_pairs;
        tot_nb += nbi; tot_pairs += (nbi + 1u) >> 1u;
    }
    args.nb_off[count] = tot_nb; args.pair_off[count] = tot_pairs;
    if (tot_nb == 0u) return 0;

    const size_t q_bytes = ((size_t)M * K + 255u) & ~size_t(255u);
    const size_t sc_bytes = ((size_t)M * sizeof(float) + 255u) & ~size_t(255u);
    if (q_bytes + sc_bytes > sc->arena_bytes) return 0;

    int8_t *x_q = reinterpret_cast<int8_t *>(sc->arena);
    float *x_sc = reinterpret_cast<float *>(sc->arena + q_bytes);
    q4_tp2_launch_quant_x_w128(x_bf16, x_q, x_sc, M, K, stream);
    const uint32_t my = (M + 255u) >> 8u;
    if (M >= 512u && tot_pairs * my >= 64u) {
        if (M <= 2560u) q4_tp2_w128_group_256x256_k<OUT_F32, false><<<dim3(tot_pairs, my), 512, 0, stream>>>(x_q, x_sc, args, M, K);
        else            q4_tp2_w128_group_256x256_k<OUT_F32, true><<<dim3(tot_pairs, my), 512, 0, stream>>>(x_q, x_sc, args, M, K);
    } else {
        if (M <= 2560u) q4_tp2_w128_group_256x128_k<OUT_F32, false><<<dim3(tot_nb, my), 256, 0, stream>>>(x_q, x_sc, args, M, K);
        else            q4_tp2_w128_group_256x128_k<OUT_F32, true><<<dim3(tot_nb, my), 256, 0, stream>>>(x_q, x_sc, args, M, K);
    }
    return 1;
}

/* Fused paired F16 WMMA projection (N_a == N_b <= 32, e.g. GDN in_a + in_b): 1x X read, 1 launch. */
__global__ void __launch_bounds__(128) q4_tp2_dense_f16_pair_wmma_k(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ wa, const uint16_t *__restrict__ wb,
    uint16_t *__restrict__ ya_bf16, uint16_t *__restrict__ yb_bf16, uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, wm = wave >> 1, wn = wave & 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * 64u + (uint32_t)(wm * 16);
    const uint16_t *w_sel = wn ? wb : wa;
    uint16_t *y_sel = wn ? yb_bf16 : ya_bf16;
    q4_f32x8 acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        acc[mt][1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t koff = k0 + (uint32_t)(khalf * 8);
        q4_dense_f16x8 av[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t mr = m0 + (uint32_t)(mt * 32 + lane16);
            av[mt] = (mr < M) ? q4_load_bf16x8_as_f16x8(x_bf16 + (size_t)mr * K + koff) : q4_dense_f16x8{0,0,0,0,0,0,0,0};
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = (uint32_t)(t * 16 + lane16);
            const q4_dense_f16x8 bv = (col < N) ? *reinterpret_cast<const q4_dense_f16x8 *>(w_sel + (size_t)col * K + koff)
                                                : q4_dense_f16x8{0,0,0,0,0,0,0,0};
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt], bv, acc[mt][t]);
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const uint32_t out_r0 = m0 + (uint32_t)(mt * 32 + khalf * 8);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = (uint32_t)(t * 16 + lane16);
            if (col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t r = out_r0 + (uint32_t)e;
                    if (r < M) y_sel[(size_t)r * N + col] = q4_f32_to_bf16(acc[mt][t][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)wa; (void)wb; (void)ya_bf16; (void)yb_bf16; (void)M; (void)K; (void)N;
#endif
}

static inline void q4_tp2_dense_f16_pair_wmma(
    const uint16_t *x_bf16, const uint16_t *wa, const uint16_t *wb,
    uint16_t *ya_bf16, uint16_t *yb_bf16, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
) {
    if (M == 0u || N == 0u || N > 32u) return;
    if (N == 16u && (K & 63u) == 0u) {
        q4_tp2_p6_dense_f16_pair16_wmma_k<<<dim3(1u, (M + 63u) >> 6u), 256u, 0, stream>>>(
            x_bf16, wa, wb, ya_bf16, yb_bf16, M, K
        );
        return;
    }
    q4_tp2_dense_f16_pair_wmma_k<<<dim3(1u, (M + 63u) >> 6u), 128u, 0, stream>>>(
        x_bf16, wa, wb, ya_bf16, yb_bf16, M, K, N
    );
}

#include "q4_tp2_w128_prefill_rs.hpp"

#endif /* Q4_TP2_W128_PREFILL_HPP */
