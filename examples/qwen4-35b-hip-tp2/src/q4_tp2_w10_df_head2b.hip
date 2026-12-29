/*
 * q4_tp2_w10_df_head2b.hip — Fused 2-bit DFlash2 head2b screen -> top-4/strip -> top-K
 * (MR=16 for c=2/4/8 halves 63.5 MiB head2b HBM traffic; eliminates 28 MiB logit write/read).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm16.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12
typedef _Float16 q4_dfh_h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t *q4_dfh_cu32p;
#endif

__device__ __forceinline__ void q4_dfh_block_argmax256(
    float v, uint32_t id, float *s_val, uint32_t *s_id, float *out_v, uint32_t *out_i
) {
    const int lane = (int)(threadIdx.x & 31u), wave = (int)(threadIdx.x >> 5u);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor(v, m, 32); const uint32_t oi = __shfl_xor(id, m, 32);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
    }
    if (lane == 0) { s_val[wave] = v; s_id[wave] = id; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bv = s_val[0]; uint32_t bi = s_id[0];
        for (int w = 1; w < 8; ++w)
            if (s_val[w] > bv || (s_val[w] == bv && s_id[w] < bi)) { bv = s_val[w]; bi = s_id[w]; }
        s_val[0] = bv; s_id[0] = bi;
    }
    __syncthreads();
    *out_v = s_val[0]; *out_i = s_id[0];
}

__global__ void __launch_bounds__(32)
q4_tp2_tk_rot_in_f16_k(
    const void *__restrict__ x_bf16, const __half *__restrict__ suh,
    __half *__restrict__ xh, uint32_t K, uint32_t rows
) {
    const uint32_t g = blockIdx.x, r = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    if (r >= rows || g >= (K >> 7u)) return;
    const long long col = (long long)g * 128 + 4 * lane;
    float v[4], s[4];
    tf_exl3::load4_x(x_bf16, 2, (long long)r * K + col, v);
    tf_exl3::load4_h(suh, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    tf_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= tf_exl3::kHadScale;
    tf_exl3::store4_h(xh, (long long)r * K + col, v);
}

struct Q4Tp2ScreenTop4Args {
    const __half *xh; const tf_exl3::u32x4 *codes; const __half *scales;
    float *cand_vals; uint32_t *cand_ids; uint32_t vocab_start;
    int M, K, N;
};

template <int MR, int PF>
__device__ __forceinline__ void q4_tp2_screen_2b_top4_body(const Q4Tp2ScreenTop4Args &a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    __shared__ float    gsum[MR][32];
    __shared__ float    s_val[4];
    __shared__ uint32_t s_id[4];
    const int tid = (int)threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int M = a.M, K = a.K, N = a.N, G = K >> 7, nb = N >> 7;
    const int j = (int)blockIdx.x * 128 + tid;
    for (int i = tid; i < M * G; i += 128) {
        const int r = i / G, g = i % G;
        const _Float16 *xr = reinterpret_cast<const _Float16 *>(a.xh) + (long long)r * K + g * 128;
        float s = 0.f;
        for (int k = 0; k < 128; ++k) s += static_cast<float>(xr[k]);
        gsum[r][g] = s;
    }
    lds_barrier();

    float out[MR];
#pragma unroll
    for (int r = 0; r < MR; ++r) out[r] = 0.f;
    const u32x4 *col = a.codes + j;
    u32x4 ring[PF][2];
#pragma unroll
    for (int p = 0; p < PF; ++p) {
        const int g = (p < G) ? p : (G - 1);
        ring[p][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * g) * N));
        ring[p][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * g + 1) * N));
    }
    for (int g0 = 0; g0 < G; g0 += PF) {
#pragma unroll
        for (int pp = 0; pp < PF; ++pp) {
            const int g = g0 + pp;
            const u32x4 cur[2] = { ring[pp][0], ring[pp][1] };
            const int gn = (g + PF < G) ? (g + PF) : (G - 1);
            ring[pp][0] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn) * N));
            ring[pp][1] = __builtin_nontemporal_load(gl(col + (long long)(2 * gn + 1) * N));
            const float s = __half2float(a.scales[(long long)g * N + j]);
            float acc[MR];
#pragma unroll
            for (int r = 0; r < MR; ++r) acc[r] = 0.f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int k0 = g * 128 + h * 64 + q * 16;
                    uint32_t hb[8];
#pragma unroll
                    for (int p = 0; p < 8; ++p)
                        hb[p] = ((cur[h][q] >> (2 * p)) & 0x00030003u) | 0x64006400u;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < M) {
                            const q4_dfh_cu32p xr = (q4_dfh_cu32p)(a.xh + (long long)r * K + k0);
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                acc[r] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(q4_dfh_h2_t, hb[p]),
                                    __builtin_bit_cast(q4_dfh_h2_t, xr[p]), acc[r], false);
                            }
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r)
                out[r] += s * (acc[r] - 1025.5f * ((r < M) ? gsum[r][g] : 0.f));
        }
    }

    const uint32_t my_id = a.vocab_start + (uint32_t)j;
    for (int r = 0; r < MR; ++r) {
        if (r >= M) break;
        float val = out[r]; uint32_t id = my_id;
        const size_t base = ((size_t)r * (size_t)nb + (size_t)blockIdx.x) * 4u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float bv = val; uint32_t bi = id;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32); const uint32_t oi = __shfl_xor(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_val[wave] = bv; s_id[wave] = bi; }
            lds_barrier();
            float gv = s_val[0]; uint32_t gi = s_id[0];
#pragma unroll
            for (int w = 1; w < 4; ++w)
                if (s_val[w] > gv || (s_val[w] == gv && s_id[w] < gi)) { gv = s_val[w]; gi = s_id[w]; }
            if (tid == 0) { a.cand_vals[base + (size_t)k] = gv; a.cand_ids[base + (size_t)k] = gi; }
            if (id == gi) { val = -INFINITY; id = 0xFFFFFFFFu; }
            lds_barrier();
        }
    }
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_top4_m1_k(const Q4Tp2ScreenTop4Args a) { q4_tp2_screen_2b_top4_body<1, 1>(a); }
__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_top4_m4_k(const Q4Tp2ScreenTop4Args a) { q4_tp2_screen_2b_top4_body<4, 1>(a); }
__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_top4_m8_k(const Q4Tp2ScreenTop4Args a) { q4_tp2_screen_2b_top4_body<8, 2>(a); }
__global__ void __launch_bounds__(128)
q4_tp2_screen_2b_top4_m16_k(const Q4Tp2ScreenTop4Args a) { q4_tp2_screen_2b_top4_body<16, 1>(a); }

__global__ void __launch_bounds__(256)
q4_tp2_strip_top4_to_topk_k(
    const float *__restrict__ cand_vals, const uint32_t *__restrict__ cand_ids,
    float *__restrict__ out_max, uint32_t *__restrict__ out_ids, float *__restrict__ out_vals,
    uint32_t n_cand, uint32_t top_k
) {
    __shared__ float s_val[8]; __shared__ uint32_t s_id[8];
    const uint32_t row = blockIdx.x;
    const float *cv = cand_vals + (size_t)row * n_cand;
    const uint32_t *ci = cand_ids + (size_t)row * n_cand;
    float vals[16], kv = -INFINITY;
    uint32_t ids[16], cnt = 0u, ki = 0xFFFFFFFFu;
    for (uint32_t i = threadIdx.x; i < n_cand; i += 256u) {
        const float v = cv[i]; const uint32_t id = ci[i];
        vals[cnt] = v; ids[cnt] = id; ++cnt;
        if (v > kv || (v == kv && id < ki)) { kv = v; ki = id; }
    }
    const uint32_t K = (top_k > 32u) ? 32u : top_k;
    for (uint32_t k = 0u; k < K; ++k) {
        float mv = -INFINITY; uint32_t mi = 0xFFFFFFFFu;
        q4_dfh_block_argmax256(kv, ki, s_val, s_id, &mv, &mi);
        if (threadIdx.x == 0u) {
            if (k == 0u && out_max != nullptr) out_max[row] = mv;
            out_ids[(size_t)row * top_k + k] = mi;
            out_vals[(size_t)row * top_k + k] = mv;
        }
        if (ki == mi) {
            kv = -INFINITY; ki = 0xFFFFFFFFu;
            for (uint32_t j = 0u; j < cnt; ++j) {
                if (ids[j] == mi) vals[j] = -INFINITY;
                else if (vals[j] > kv || (vals[j] == kv && ids[j] < ki)) { kv = vals[j]; ki = ids[j]; }
            }
        }
    }
}

static inline size_t q4_dfh_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

int q4_tp2_head2b_topk16(
    const Q4W10Head2b *h2b, const void *x_bf16, uint32_t rows, uint32_t vocab_start,
    uint32_t top_k, float *d_out_max, uint32_t *d_out_top_ids, float *d_out_top_vals,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (h2b == nullptr || !h2b->ready || sc == nullptr || sc->arena == nullptr) return 0;
    if (rows == 0u || rows > h2b->max_rows || top_k == 0u || top_k > 32u) return 0;
    const uint32_t K = h2b->K, N = h2b->N, nb = N >> 7u;
    if (nb == 0u || nb * 4u > 4096u || (K & 127u) != 0u || K > 4096u) return 0;

    const size_t n_cand = (size_t)nb * 4u;
    const size_t cbytes = q4_dfh_align256((size_t)rows * n_cand * sizeof(float));
    if (2u * cbytes > sc->arena_bytes) return 0;
    float *d_cvals = (float *)(sc->arena);
    uint32_t *d_cids = (uint32_t *)(sc->arena + cbytes);

    q4_tp2_tk_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h2b->suh, (__half *)h2b->xh, K, rows
    );
    const uint32_t step = (rows > 8u) ? 16u : 8u;
    for (uint32_t r0 = 0u; r0 < rows; r0 += step) {
        const uint32_t cnt = (rows - r0 < step) ? (rows - r0) : step;
        Q4Tp2ScreenTop4Args sa{};
        sa.xh = (const __half *)h2b->xh + (size_t)r0 * K;
        sa.codes = (const tf_exl3::u32x4 *)h2b->codes;
        sa.scales = (const __half *)h2b->scales;
        sa.cand_vals = d_cvals + (size_t)r0 * n_cand;
        sa.cand_ids = d_cids + (size_t)r0 * n_cand;
        sa.vocab_start = vocab_start;
        sa.M = (int)cnt; sa.K = (int)K; sa.N = (int)N;
        if (cnt == 1u)      q4_tp2_screen_2b_top4_m1_k<<<nb, 128u, 0, stream>>>(sa);
        else if (cnt <= 4u) q4_tp2_screen_2b_top4_m4_k<<<nb, 128u, 0, stream>>>(sa);
        else if (cnt <= 8u) q4_tp2_screen_2b_top4_m8_k<<<nb, 128u, 0, stream>>>(sa);
        else                q4_tp2_screen_2b_top4_m16_k<<<nb, 128u, 0, stream>>>(sa);
    }
    q4_tp2_strip_top4_to_topk_k<<<rows, 256u, 0, stream>>>(
        d_cvals, d_cids, d_out_max, d_out_top_ids, d_out_top_vals, (uint32_t)n_cand, top_k
    );
    return 1;
}
