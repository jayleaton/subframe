/*
 * q4_hip_tiled_i8_w128_prefill.hpp — High-Throughput Grouped 256x256 BK=64 (512T, 64 KiB LDS)
 * & 256x128 BK=32 (256T, 24 KiB LDS) Native GFX12 iu8 WMMA Prefill & Fused Planar-HC Kernels
 * for Q4_PROJ_INT8_W128_TILED (M > 64) on RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_TILED_I8_W128_PREFILL_HPP
#define Q4_HIP_TILED_I8_W128_PREFILL_HPP

#include "q4_hip_common.hpp"
#include "q4_w10_api.hpp"

typedef uint32_t q4_p128_u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t q4_p128_u32x4 __attribute__((ext_vector_type(4)));
typedef float    q4_p128_f32x4 __attribute__((ext_vector_type(4)));
typedef int      q4_p128_i32x2 __attribute__((ext_vector_type(2)));
typedef int      q4_p128_i32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint4 q4_p128_nt_load_u4(const void *p) {
    const q4_p128_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const q4_p128_u32x4 *>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

struct Q4W128PrefillGroupArgs {
    const uint4    *w[4];
    const uint16_t *sc[4];
    void           *y[4];
    uint32_t        N[4];
    uint32_t        nb_off[5];
    uint32_t        pair_off[5];
    uint32_t        count;
};

static __device__ __forceinline__ float q4_p128_u4_amax(uint4 u, float amax) {
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.x << 16u)), fabsf(__uint_as_float(u.x & 0xFFFF0000u))));
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.y << 16u)), fabsf(__uint_as_float(u.y & 0xFFFF0000u))));
    amax = fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.z << 16u)), fabsf(__uint_as_float(u.z & 0xFFFF0000u))));
    return fmaxf(amax, fmaxf(fabsf(__uint_as_float(u.w << 16u)), fabsf(__uint_as_float(u.w & 0xFFFF0000u))));
}

static __device__ __forceinline__ uint32_t q4_p128_pack4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ uint2 q4_p128_pack8(uint4 u, float inv) {
    return make_uint2(
        q4_p128_pack4(__uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
                      __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u), inv),
        q4_p128_pack4(__uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
                      __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u), inv));
}

/* Single-pass BF16 -> row-major INT8 quantizer (register-cached for K <= 4096). */
__global__ void __launch_bounds__(256) q4_quant_x_i8_perrow_kernel(
    const uint16_t *__restrict__ x_bf16, int8_t *__restrict__ x_q, float *__restrict__ x_sc, uint32_t K
) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x, n8 = K >> 3u;
    const uint16_t *row = x_bf16 + (size_t)r * K;
    int8_t *qrow = x_q + (size_t)r * K;
    uint4 c0{}, c1{};
    const bool cached = (n8 <= 512u);
    float amax = 0.0f;
    if (cached) {
        if (tid < n8) { c0 = q4_p128_nt_load_u4(row + (size_t)tid * 8u); amax = q4_p128_u4_amax(c0, amax); }
        if (tid + 256u < n8) { c1 = q4_p128_nt_load_u4(row + (size_t)(tid + 256u) * 8u); amax = q4_p128_u4_amax(c1, amax); }
    } else {
        for (uint32_t i = tid; i < n8; i += 256u) amax = q4_p128_u4_amax(q4_p128_nt_load_u4(row + (size_t)i * 8u), amax);
    }
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m; x_sc[r] = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = (sm[0] > 1e-12f) ? (127.0f / sm[0]) : 0.0f;
    if (cached) {
        if (tid < n8) *reinterpret_cast<uint2 *>(qrow + (size_t)tid * 8u) = q4_p128_pack8(c0, inv);
        if (tid + 256u < n8) *reinterpret_cast<uint2 *>(qrow + (size_t)(tid + 256u) * 8u) = q4_p128_pack8(c1, inv);
    } else {
        for (uint32_t i = tid; i < n8; i += 256u)
            *reinterpret_cast<uint2 *>(qrow + (size_t)i * 8u) = q4_p128_pack8(q4_p128_nt_load_u4(row + (size_t)i * 8u), inv);
    }
}

/* Low-VGPR 2-wave-per-row BF16 -> INT8 quantizer for K = 2048 (4 rows/WG, 4 uint4/lane, NT loads). */
__global__ void __launch_bounds__(256) q4_quant_x_i8_perrow_w64_k2048_kernel(
    const uint16_t *__restrict__ x_bf16, int8_t *__restrict__ x_q, float *__restrict__ x_sc, uint32_t M
) {
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u, lrow = wave >> 1u, wsub = wave & 1u, r = blockIdx.x * 4u + lrow;
    __shared__ float sm[4][2];
    uint4 c[4];
    float amax = 0.0f;
    if (r < M) {
        const uint16_t *row = x_bf16 + (size_t)r * 2048u;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            c[g] = q4_p128_nt_load_u4(row + (size_t)((wsub * 4u + (uint32_t)g) * 32u + lane) * 8u);
            amax = q4_p128_u4_amax(c[g], amax);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        if (lane == 0u) sm[lrow][wsub] = amax;
    }
    __syncthreads();
    if (r >= M) return;
    const float m = fmaxf(sm[lrow][0], sm[lrow][1]), inv = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    if (wsub == 0u && lane == 0u) x_sc[r] = m * (1.0f / 127.0f);
    int8_t *qrow = x_q + (size_t)r * 2048u;
#pragma unroll
    for (int g = 0; g < 4; ++g)
        *reinterpret_cast<uint2 *>(qrow + (size_t)((wsub * 4u + (uint32_t)g) * 32u + lane) * 8u) = q4_p128_pack8(c[g], inv);
}

static inline void q4_launch_quant_x_i8_perrow(
    const uint16_t *x_bf16, int8_t *x_q, float *x_sc, uint32_t M, uint32_t K, hipStream_t stream
) {
    if (K == 2048u) q4_quant_x_i8_perrow_w64_k2048_kernel<<<(M + 3u) >> 2u, 256, 0, stream>>>(x_bf16, x_q, x_sc, M);
    else            q4_quant_x_i8_perrow_kernel<<<M, 256, 0, stream>>>(x_bf16, x_q, x_sc, K);
}

static __device__ __forceinline__ int q4_w128_a_off(int r, int h) {
    return r * 32 + 16 * (h ^ ((r >> 2) & 1));
}

static __device__ __forceinline__ void q4_w128_wmma_4x4(
    const int8_t *xa, const uint32_t *wb, q4_p128_i32x8 (&acc)[4][4]
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    uint4 a_reg[4], b_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const uint4 *>(xa + i * 512);
#pragma unroll
    for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const uint4 *>(wb + j * 128);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const q4_p128_i32x2 bk0 = {(int)b_reg[j].x, (int)b_reg[j].y};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const q4_p128_i32x2 ak0 = {(int)a_reg[i].x, (int)a_reg[i].y};
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ak0, true, bk0, acc[i][j], false);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const q4_p128_i32x2 bk1 = {(int)b_reg[j].z, (int)b_reg[j].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const q4_p128_i32x2 ak1 = {(int)a_reg[i].z, (int)a_reg[i].w};
            acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, ak1, true, bk1, acc[i][j], false);
        }
    }
#else
    (void)xa; (void)wb; (void)acc;
#endif
}

template <int OUT_F32>
static __device__ __forceinline__ void q4_w128_store4_nt(void *dst, size_t off, q4_p128_f32x4 u4) {
    if constexpr (OUT_F32) {
        __builtin_nontemporal_store(u4, reinterpret_cast<q4_p128_f32x4 *>(static_cast<float *>(dst) + off));
    } else {
        const uint32_t lo = (uint32_t)q4_f32_to_bf16(u4[0]) | ((uint32_t)q4_f32_to_bf16(u4[1]) << 16u);
        const uint32_t hi = (uint32_t)q4_f32_to_bf16(u4[2]) | ((uint32_t)q4_f32_to_bf16(u4[3]) << 16u);
        __builtin_nontemporal_store(q4_p128_u32x2{lo, hi}, reinterpret_cast<q4_p128_u32x2 *>(static_cast<uint16_t *>(dst) + off));
    }
}

static __device__ __forceinline__ void q4_w128_hc_emit4(
    uint16_t *h_planar, const uint16_t *inj_in, float *part_sq,
    uint32_t nb_n, uint32_t h_rs, size_t h_ss,
    size_t g_row, uint32_t col_base, q4_p128_f32x4 u4, int lane
) {
    const uint32_t nb = col_base >> 7u;
    const float b4[4] = {q4_round_bf16(u4[0]), q4_round_bf16(u4[1]), q4_round_bf16(u4[2]), q4_round_bf16(u4[3])};
    const q4_p128_u32x2 inj_raw = *reinterpret_cast<const q4_p128_u32x2 *>(inj_in + g_row * 4u);
    uint16_t *hb = h_planar + g_row * h_rs + col_base;
    const q4_p128_u32x2 h0 = __builtin_nontemporal_load(reinterpret_cast<const q4_p128_u32x2 *>(hb));
    const q4_p128_u32x2 h1 = __builtin_nontemporal_load(reinterpret_cast<const q4_p128_u32x2 *>(hb + h_ss));
    const q4_p128_u32x2 h2 = __builtin_nontemporal_load(reinterpret_cast<const q4_p128_u32x2 *>(hb + 2u * h_ss));
    const q4_p128_u32x2 h3 = __builtin_nontemporal_load(reinterpret_cast<const q4_p128_u32x2 *>(hb + 3u * h_ss));
#pragma clang loop unroll(disable)
    for (uint32_t s = 0u; s < 4u; ++s) {
        const q4_p128_u32x2 hr = (s == 0u) ? h0 : (s == 1u) ? h1 : (s == 2u) ? h2 : h3;
        const uint32_t iw = (s < 2u) ? inj_raw[0] : inj_raw[1];
        const float injs = __uint_as_float((s & 1u) ? (iw & 0xFFFF0000u) : (iw << 16u));
        const float h4[4] = {
            __uint_as_float((hr[0] & 0xFFFFu) << 16u), __uint_as_float(hr[0] & 0xFFFF0000u),
            __uint_as_float((hr[1] & 0xFFFFu) << 16u), __uint_as_float(hr[1] & 0xFFFF0000u),
        };
        uint32_t ob[4];
        float sq = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ob[j] = (uint32_t)q4_f32_to_bf16(h4[j] + q4_round_bf16(b4[j] * injs));
            const float hn = __uint_as_float(ob[j] << 16u);
            sq += hn * hn;
        }
        __builtin_nontemporal_store(
            q4_p128_u32x2{ob[0] | (ob[1] << 16u), ob[2] | (ob[3] << 16u)},
            reinterpret_cast<q4_p128_u32x2 *>(hb + (size_t)s * h_ss)
        );
        if (part_sq != nullptr) {
            const float tot = q4_wave_sum(sq);
            if (lane == 0) part_sq[(g_row * 4u + s) * nb_n + nb] = tot;
        }
    }
}

/* 256M x 256N x 64K double-buffered LDS A+B pure-iu8 WMMA core (512T, 64 KiB LDS, 64 WMMAs/barrier). */
template <int OUT_F32, int FUSE_HC>
static __device__ __forceinline__ void q4_w128_tile_256x256_bk64(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    void *__restrict__ y_out, uint16_t *__restrict__ h_planar,
    const uint16_t *__restrict__ inj_in, float *__restrict__ part_sq,
    uint32_t row0, uint32_t cnt, uint32_t nb0, uint32_t nb1, bool has_nb1,
    uint32_t K, uint32_t N, uint32_t h_rs, size_t h_ss
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float xsc[256]; float epi[2][32][132]; } e;
        struct { float xsc[256]; uint16_t epi16[2][64][132]; } e16;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const uint32_t n_k32 = K >> 5u;

    const int a_row = tid >> 1, a_half = tid & 1;
    const int8_t *x_tile = x_q + (size_t)row0 * K;
    const size_t x_off = (size_t)((a_row < (int)cnt) ? (uint32_t)a_row : (cnt - 1u)) * K + (size_t)(a_half * 16);
    const int b_nb_sel = tid >> 8, b_t = tid & 255;
    const uint4 *w_base = w_tiled + ((size_t)((b_nb_sel ? nb1 : nb0) * 8u + (uint32_t)(b_t >> 5)) * n_k32) * 32u + (b_t & 31);

    uint4 rx{}, rw{};
    auto fetch32 = [&](uint32_t k32) __attribute__((always_inline)) {
        rx = *reinterpret_cast<const uint4 *>(x_tile + x_off + (size_t)k32 * 32u);
        rw = w_base[(size_t)k32 * 32u];
    };
    auto stash32 = [&](int buf, int s) __attribute__((always_inline)) {
        *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_w128_a_off(a_row, 0) + a_half * 8) = make_uint2(rx.x, rx.y);
        *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_w128_a_off(a_row, 1) + a_half * 8) = make_uint2(rx.z, rx.w);
        *reinterpret_cast<uint4 *>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
    };

    q4_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int a_lane = q4_w128_a_off(wm * 64 + l15, h);
    const int b_nb_w = wn >> 1, b_lane_lds = (((wn & 1) * 4) * 32 + lane) * 4;
    auto compute_sub = [&](int buf, int s) __attribute__((always_inline)) {
        q4_w128_wmma_4x4(sm.k.xs[buf][s] + a_lane, sm.k.ws[buf][s][b_nb_w] + b_lane_lds, acc);
    };

    fetch32(0u); stash32(0, 0);
    fetch32(1u); stash32(0, 1);
    q4_lds_barrier();
    for (uint32_t k32 = 0u; k32 < n_k32; k32 += 4u) {
        if (k32 + 2u < n_k32) fetch32(k32 + 2u);
        compute_sub(0, 0);
        if (k32 + 2u < n_k32) { stash32(1, 0); fetch32(k32 + 3u); }
        compute_sub(0, 1);
        if (k32 + 2u < n_k32) {
            stash32(1, 1); q4_lds_barrier();
            if (k32 + 4u < n_k32) fetch32(k32 + 4u);
            compute_sub(1, 0);
            if (k32 + 4u < n_k32) { stash32(0, 0); fetch32(k32 + 5u); }
            compute_sub(1, 1);
            if (k32 + 4u < n_k32) { stash32(0, 1); q4_lds_barrier(); }
        }
    }
    q4_lds_barrier();

    if (tid < 256) sm.e.xsc[tid] = (tid < (int)cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
    float wsc[4];
    const uint32_t wsc_base = ((b_nb_w ? nb1 : nb0) * 128u) + (uint32_t)((wn & 1) * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);
    q4_lds_barrier();

    const int e_nb_sel = wave >> 3, e_w8 = wave & 7;
    const uint32_t col_base = (e_nb_sel ? nb1 : nb0) * 128u + (uint32_t)(4 * lane), nb_n = N >> 7u;
    if constexpr (!OUT_F32 && !FUSE_HC) {
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti > 0) q4_lds_barrier();
            const int rbase = wm * 16 + 8 * h;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float xs = sm.e16.xsc[wm * 64 + 16 * ti + 8 * h + r];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    sm.e16.epi16[b_nb_w][rbase + r][(wn & 1) * 64 + j * 16 + l15] = q4_f32_to_bf16((float)acc[ti][j][r] * (xs * wsc[j]));
            }
            q4_lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const uint32_t row = (uint32_t)((rloc >> 4) * 64 + 16 * ti + (rloc & 15));
                    if (row < cnt)
                        __builtin_nontemporal_store(*reinterpret_cast<const q4_p128_u32x2 *>(&sm.e16.epi16[e_nb_sel][rloc][4 * lane]),
                            reinterpret_cast<q4_p128_u32x2 *>(static_cast<uint16_t *>(y_out) + ((size_t)row0 + row) * N + col_base));
                }
            }
        }
    } else {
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
                        for (int j = 0; j < 4; ++j)
                            sm.e.epi[b_nb_w][rbase + r][(wn & 1) * 64 + j * 16 + l15] = (float)acc[ti][j][r] * (xs * wsc[j]);
                    }
                }
                q4_lds_barrier();
                if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                    for (int p = 0; p < 4; ++p) {
                        const int rloc = e_w8 + 8 * p;
                        const uint32_t row = (uint32_t)((half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15));
                        if (row < cnt) {
                            const q4_p128_f32x4 u4 = *reinterpret_cast<const q4_p128_f32x4 *>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
                            const size_t g_row = (size_t)row0 + row;
                            if constexpr (FUSE_HC) q4_w128_hc_emit4(h_planar, inj_in, part_sq, nb_n, h_rs, h_ss, g_row, col_base, u4, lane);
                            else q4_w128_store4_nt<OUT_F32>(y_out, g_row * N + col_base, u4);
                        }
                    }
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)y_out; (void)h_planar;
    (void)inj_in; (void)part_sq; (void)row0; (void)cnt; (void)nb0; (void)nb1; (void)has_nb1;
    (void)K; (void)N; (void)h_rs; (void)h_ss;
#endif
}

/* 256M x 128N x 32K double-buffered LDS A+B pure-iu8 WMMA core (256T, 24 KiB LDS, 2 WGs/CU). */
template <int OUT_F32, int FUSE_HC>
static __device__ __forceinline__ void q4_w128_tile_256x128_bk32(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    void *__restrict__ y_out, uint16_t *__restrict__ h_planar,
    const uint16_t *__restrict__ inj_in, float *__restrict__ part_sq,
    uint32_t row0, uint32_t cnt, uint32_t nb, uint32_t K, uint32_t N,
    uint32_t h_rs, size_t h_ss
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
        rx0 = *reinterpret_cast<const uint4 *>(xc); rx1 = *reinterpret_cast<const uint4 *>(xc + 16);
        rw = w_base[(size_t)k32 * 32u];
    };
    auto stash_step = [&](int buf) __attribute__((always_inline)) {
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_w128_a_off(tid, 0)) = make_uint4(rx0.x, rx0.y, rx1.x, rx1.y);
        *reinterpret_cast<uint4 *>(sm.k.xs[buf] + q4_w128_a_off(tid, 1)) = make_uint4(rx0.z, rx0.w, rx1.z, rx1.w);
        *reinterpret_cast<uint4 *>(sm.k.ws[buf] + tid * 4) = rw;
    };
    q4_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int a_lane = q4_w128_a_off(wm * 64 + l15, h), b_lane_lds = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) __attribute__((always_inline)) {
        q4_w128_wmma_4x4(sm.k.xs[buf] + a_lane, sm.k.ws[buf] + b_lane_lds, acc);
    };
    fetch_step(0u); stash_step(0); q4_lds_barrier();
    for (uint32_t k32 = 0u; k32 < n_k32; k32 += 2u) {
        fetch_step(k32 + 1u); compute_buf(0); stash_step(1); q4_lds_barrier();
        if (k32 + 2u < n_k32) fetch_step(k32 + 2u);
        compute_buf(1);
        if (k32 + 2u < n_k32) { stash_step(0); q4_lds_barrier(); }
    }
    q4_lds_barrier();
    sm.e.xsc[tid] = (tid < (int)cnt) ? x_sc[row0 + (uint32_t)tid] : 0.f;
    float wsc[4];
    const uint32_t wsc_base = nb * 128u + (uint32_t)(wn * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j) wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);
    q4_lds_barrier();

    const uint32_t col_base = nb * 128u + (uint32_t)(4 * lane), nb_n = N >> 7u;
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
                    const q4_p128_f32x4 u4 = *reinterpret_cast<const q4_p128_f32x4 *>(&sm.e.epi[rloc][4 * lane]);
                    const size_t g_row = (size_t)row0 + row;
                    if constexpr (FUSE_HC) q4_w128_hc_emit4(h_planar, inj_in, part_sq, nb_n, h_rs, h_ss, g_row, col_base, u4, lane);
                    else q4_w128_store4_nt<OUT_F32>(y_out, g_row * N + col_base, u4);
                }
            }
        }
    }
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)y_out; (void)h_planar;
    (void)inj_in; (void)part_sq; (void)row0; (void)cnt; (void)nb; (void)K; (void)N; (void)h_rs; (void)h_ss;
#endif
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define Q4_W128_LB256 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#define Q4_W128_LB512 __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_W128_LB256 __launch_bounds__(256)
#define Q4_W128_LB512 __launch_bounds__(512)
#endif

template <int OUT_F32>
__global__ void Q4_W128_LB512 q4_w128_group_256x256_kernel(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4W128PrefillGroupArgs args, uint32_t M, uint32_t K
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
    q4_w128_tile_256x256_bk64<OUT_F32, 0>(
        x_q, x_sc, args.w[pi], args.sc[pi], args.y[pi], nullptr, nullptr, nullptr,
        row0, (M - row0 < 256u) ? (M - row0) : 256u, nb0, has_nb1 ? (nb0 + 1u) : nb0, has_nb1,
        K, args.N[pi], 0u, 0u);
}

template <int OUT_F32>
__global__ void Q4_W128_LB256 q4_w128_group_256x128_kernel(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    Q4W128PrefillGroupArgs args, uint32_t M, uint32_t K
) {
    uint32_t bx, by;
    q4_band_tile(bx, by);
    if (bx >= args.nb_off[args.count]) return;
    uint32_t pi = 0u;
    while (pi + 1u < args.count && bx >= args.nb_off[pi + 1u]) ++pi;
    const uint32_t row0 = by * 256u;
    if (row0 >= M) return;
    q4_w128_tile_256x128_bk32<OUT_F32, 0>(x_q, x_sc, args.w[pi], args.sc[pi], args.y[pi], nullptr, nullptr, nullptr,
        row0, (M - row0 < 256u) ? (M - row0) : 256u, bx - args.nb_off[pi], K, args.N[pi], 0u, 0u);
}

__global__ void Q4_W128_LB512 q4_w128_hc_256x256_kernel(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    uint16_t *__restrict__ h_planar, const uint16_t *__restrict__ inj_in,
    float *__restrict__ part_sq, uint32_t M, uint32_t K, uint32_t N, uint32_t h_rs, size_t h_ss
) {
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t nb_m = N >> 7u, nb0 = bx * 2u, row0 = by * 256u;
    if (nb0 >= nb_m || row0 >= M) return;
    const bool has_nb1 = (nb0 + 1u < nb_m);
    q4_w128_tile_256x256_bk64<0, 1>(x_q, x_sc, w_tiled, sc_chan, nullptr, h_planar, inj_in, part_sq,
        row0, (M - row0 < 256u) ? (M - row0) : 256u, nb0, has_nb1 ? (nb0 + 1u) : nb0, has_nb1, K, N, h_rs, h_ss);
}

__global__ void Q4_W128_LB256 q4_w128_hc_256x128_kernel(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    uint16_t *__restrict__ h_planar, const uint16_t *__restrict__ inj_in,
    float *__restrict__ part_sq, uint32_t M, uint32_t K, uint32_t N, uint32_t h_rs, size_t h_ss
) {
    uint32_t bx, by;
    q4_band_tile(bx, by);
    const uint32_t row0 = by * 256u;
    if (bx >= (N >> 7u) || row0 >= M) return;
    q4_w128_tile_256x128_bk32<0, 1>(x_q, x_sc, w_tiled, sc_chan, nullptr, h_planar, inj_in, part_sq,
        row0, (M - row0 < 256u) ? (M - row0) : 256u, bx, K, N, h_rs, h_ss);
}

template <int OUT_F32>
static inline int q4_project_tiled_i8_w128_prefill(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *ys,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M <= 64u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = ps[0]->K;
    if ((K & 127u) != 0u) return 0;
    Q4W128PrefillGroupArgs args{};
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
    q4_launch_quant_x_i8_perrow(x_bf16, x_q, x_sc, M, K, stream);
    const uint32_t my = (M + 255u) >> 8u;
    if (M >= 512u && tot_pairs * my >= 64u)
        q4_w128_group_256x256_kernel<OUT_F32><<<dim3(tot_pairs, my), 512, 0, stream>>>(x_q, x_sc, args, M, K);
    else
        q4_w128_group_256x128_kernel<OUT_F32><<<dim3(tot_nb, my), 256, 0, stream>>>(x_q, x_sc, args, M, K);
    return 1;
}
static inline int q4_project_tiled_i8_w128_hc(
    const uint16_t *x_bf16, const Q4DevProj *p, uint16_t *h_planar,
    const uint16_t *inj_in, float *part_sq, uint32_t M,
    uint32_t h_rs, uint32_t h_ss, Q4W10Scratch *sc, hipStream_t stream
) {
    if (p == nullptr || p->kind != Q4_PROJ_INT8_W128_TILED || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = p->K, N = p->N;
    if ((K & 127u) != 0u || (N & 127u) != 0u) return 0;
    const size_t q_bytes = ((size_t)M * K + 255u) & ~size_t(255u), sc_bytes = ((size_t)M * sizeof(float) + 255u) & ~size_t(255u);
    if (q_bytes + sc_bytes > sc->arena_bytes) return 0;
    int8_t *x_q = reinterpret_cast<int8_t *>(sc->arena);
    float *x_sc = reinterpret_cast<float *>(sc->arena + q_bytes);
    q4_launch_quant_x_i8_perrow(x_bf16, x_q, x_sc, M, K, stream);
    const uint32_t nb_n = N >> 7u, pairs = (nb_n + 1u) >> 1u, my = (M + 255u) >> 8u;
    if (M >= 512u && pairs * my >= 64u)
        q4_w128_hc_256x256_kernel<<<dim3(pairs, my), 512, 0, stream>>>(
            x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, h_planar, inj_in, part_sq, M, K, N, h_rs, (size_t)h_ss);
    else
        q4_w128_hc_256x128_kernel<<<dim3(nb_n, my), 256, 0, stream>>>(
            x_q, x_sc, (const uint4 *)p->w, (const uint16_t *)p->suh, h_planar, inj_in, part_sq, M, K, N, h_rs, (size_t)h_ss);
    return 1;
}

#endif /* Q4_HIP_TILED_I8_W128_PREFILL_HPP */
