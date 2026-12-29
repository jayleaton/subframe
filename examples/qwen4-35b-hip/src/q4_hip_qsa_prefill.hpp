/*
 * q4_hip_qsa_prefill.hpp — Pass 21 High-Throughput RDNA4 (gfx1201) QSA Prefill Kernels:
 *   1. q4_qsa_flash_prefill_kernel: 64x64 BF16 fdot2 causal FlashAttention (head_dim=256,
 *      XOR-swizzled LDS, 100% wave utilization, DPP online softmax, fused sigmoid gate).
 *   2. q4_qsa_sparse_fused_prefill_kernel: GQA-grouped 8-wave block sharing 4-token KV
 *      blocks in LDS (8x fewer KV reads, direct BF16 fdot2, 4-token block softmax).
 */
#ifndef Q4_HIP_QSA_PREFILL_HPP
#define Q4_HIP_QSA_PREFILL_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_exl3.hpp"

#if defined(__gfx1200__) || defined(__gfx1201__)
typedef __bf16 q4_qsa_bf16x2 __attribute__((ext_vector_type(2)));
typedef __bf16 q4_qsa_bf16x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float q4_qsa_bf16_dot2(q4_qsa_bf16x2 a, q4_qsa_bf16x2 b, float acc) {
    return __builtin_amdgcn_fdot2_f32_bf16(a, b, acc, false);
}

static __device__ __forceinline__ void q4_qsa_pairs4(const void *at, q4_qsa_bf16x2 out[4]) {
    const uint4 w = *reinterpret_cast<const uint4 *>(at);
    out[0] = __builtin_bit_cast(q4_qsa_bf16x2, w.x);
    out[1] = __builtin_bit_cast(q4_qsa_bf16x2, w.y);
    out[2] = __builtin_bit_cast(q4_qsa_bf16x2, w.z);
    out[3] = __builtin_bit_cast(q4_qsa_bf16x2, w.w);
}

template <int M>
static __device__ __forceinline__ float q4_qsa_row_xor(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 + M, 0xf, 0xf, false));
}

static __device__ __forceinline__ float q4_qsa_row_max16(float x) {
    x = fmaxf(x, q4_qsa_row_xor<8>(x));
    x = fmaxf(x, q4_qsa_row_xor<4>(x));
    x = fmaxf(x, q4_qsa_row_xor<2>(x));
    return fmaxf(x, q4_qsa_row_xor<1>(x));
}

static __device__ __forceinline__ float q4_qsa_row_sum16(float x) {
    x += q4_qsa_row_xor<8>(x);
    x += q4_qsa_row_xor<4>(x);
    x += q4_qsa_row_xor<2>(x);
    return x + q4_qsa_row_xor<1>(x);
}

static __device__ __forceinline__ q4_qsa_bf16x2 q4_qsa_row_lane(q4_qsa_bf16x2 x, uint32_t sel) {
    const int w = __builtin_bit_cast(int, x);
    return __builtin_bit_cast(q4_qsa_bf16x2, __builtin_amdgcn_permlane16(w, w, sel, sel, true, false));
}
#endif

/*
 * 64-row x 64-key BF16 fdot2 Causal FlashAttention for head_dim = 256 (8 waves = 256 threads).
 *   Grid: dim3((rows + 63) / 64, q_heads), Block: 256.
 *   LDS: 32 KB sQ + 8 KB sKV + 256 B s_pos = 40.25 KB (zero bank conflicts!).
 */
__global__ void __launch_bounds__(256) q4_qsa_flash_prefill_kernel(
    const float    *__restrict__ q_f32,    /* [rows, q_heads, 256] F32 */
    const uint16_t *__restrict__ k_cache,  /* [kv_heads, cap, 256] BF16 */
    const uint16_t *__restrict__ v_cache,  /* [kv_heads, cap, 256] BF16 */
    const uint16_t *__restrict__ qg_bf16,  /* [rows, q_heads, 512] BF16 (Q then gate) */
    const uint32_t *__restrict__ pos,      /* [rows] */
    uint16_t       *__restrict__ out_bf16, /* [rows, q_heads, 256] BF16 */
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        kv_heads,
    uint32_t        cap,
    float           scale
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr int kRows = 64, kKeys = 64, kChunk = 64;
    constexpr int kQChunks = 32, kKChunks = 8, kThreads = 256;
    const uint32_t q0 = blockIdx.x * 64u;
    const uint32_t qh = blockIdx.y;
    if (q0 >= rows || qh >= q_heads) return;

    const int q_hi = (int)((rows - q0 < 64u) ? (rows - q0) : 64u);
    const uint32_t kvh = qh / (q_heads / kv_heads);
    const int tid = (int)threadIdx.x;

    __shared__ __attribute__((aligned(16))) uint4 sQ[kRows * kQChunks];  /* 32 KB */
    __shared__ __attribute__((aligned(16))) uint4 sKV[kKeys * kKChunks]; /*  8 KB */
    __shared__ uint32_t s_pos[kRows];

    if (tid < kRows) s_pos[tid] = (tid < q_hi) ? pos[q0 + (uint32_t)tid] : 0u;
    for (int e = tid; e < kRows * kQChunks; e += kThreads) {
        const int r = e / kQChunks, c = e % kQChunks;
        uint16_t h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < q_hi) {
            const float *qp = q_f32 + ((size_t)(q0 + (uint32_t)r) * q_heads + qh) * 256u + (size_t)c * 8u;
            const float4 a = *reinterpret_cast<const float4 *>(qp);
            const float4 b = *reinterpret_cast<const float4 *>(qp + 4u);
            h[0] = q4_f32_to_bf16(a.x); h[1] = q4_f32_to_bf16(a.y);
            h[2] = q4_f32_to_bf16(a.z); h[3] = q4_f32_to_bf16(a.w);
            h[4] = q4_f32_to_bf16(b.x); h[5] = q4_f32_to_bf16(b.y);
            h[6] = q4_f32_to_bf16(b.z); h[7] = q4_f32_to_bf16(b.w);
        }
        sQ[r * kQChunks + (c ^ (r & 7))] = *reinterpret_cast<const uint4 *>(h);
    }
    q4_lds_barrier();

    int max_vis = (int)(s_pos[0] + 1u);
    int min_vis = max_vis;
    for (int r = 1; r < q_hi; ++r) {
        const int v = (int)(s_pos[r] + 1u);
        if (v > max_vis) max_vis = v;
        if (v < min_vis) min_vis = v;
    }

    const uint16_t *kb = k_cache + (size_t)kvh * cap * 256u;
    const uint16_t *vb = v_cache + (size_t)kvh * cap * 256u;

    const int sr = tid >> 4, sk = tid & 15;
    float m_run[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l_run[4] = {0.f, 0.f, 0.f, 0.f};
    float o[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int m = 0; m < 16; ++m) o[i][m] = 0.f;

    uint4 kst[2], va, vb_v;
    auto load_k = [&](int k0, int rows_rem, int c0, bool full) __attribute__((always_inline)) {
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int e = tid + t * kThreads, key = e / kKChunks, c = e % kKChunks;
            const int rk = (full || key < rows_rem) ? (k0 + key) : (k0 + rows_rem - 1);
            kst[t] = *reinterpret_cast<const uint4 *>(kb + (size_t)rk * 256u + (size_t)(c0 + c) * 8u);
        }
    };
    auto load_v = [&](int k0, int rows_rem, int c0, bool full) __attribute__((always_inline)) {
        const int pair = tid / kKChunks, g = tid % kKChunks;
        const int r0 = (full || 2 * pair < rows_rem) ? (k0 + 2 * pair) : (k0 + rows_rem - 1);
        const int r1 = (full || 2 * pair + 1 < rows_rem) ? (k0 + 2 * pair + 1) : (k0 + rows_rem - 1);
        va = *reinterpret_cast<const uint4 *>(vb + (size_t)r0 * 256u + (size_t)(c0 + g) * 8u);
        vb_v = *reinterpret_cast<const uint4 *>(vb + (size_t)r1 * 256u + (size_t)(c0 + g) * 8u);
    };

    if (max_vis > 0) load_k(0, max_vis, 0, false);

    auto run_tile = [&](int k0, bool full) __attribute__((always_inline)) {
        const int rows_rem = max_vis - k0;
        const bool more = (k0 + kKeys < max_vis);
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;

#pragma unroll
        for (int c0 = 0; c0 < kQChunks; c0 += kKChunks) {
            q4_lds_barrier();
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int e = tid + t * kThreads, key = e / kKChunks, c = e % kKChunks;
                const bool ok = full || (key < rows_rem);
                sKV[key * kKChunks + (c ^ ((key >> 2) & 7))] = ok ? kst[t] : make_uint4(0u, 0u, 0u, 0u);
            }
            q4_lds_barrier();
            if (c0 + kKChunks < kQChunks) load_k(k0, rows_rem, c0 + kKChunks, full);
            else load_v(k0, rows_rem, 0, full);

#pragma unroll 2
            for (int c = 0; c < kKChunks; ++c) {
                q4_qsa_bf16x2 qv[4][4], kf[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = sr + 16 * i;
                    q4_qsa_pairs4(&sQ[row * kQChunks + ((c0 + c) ^ (row & 7))], qv[i]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = 4 * sk + j;
                    q4_qsa_pairs4(&sKV[key * kKChunks + (c ^ ((key >> 2) & 7))], kf[j]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int m = 0; m < 4; ++m) acc[i][j] = q4_qsa_bf16_dot2(qv[i][m], kf[j][m], acc[i][j]);
            }
        }

        q4_qsa_bf16x2 ph[4][2];
        float alpha_r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = sr + 16 * i;
            const int vis = (row < q_hi) ? (int)(s_pos[row] + 1u) : 0;
            float tm = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = (full || (row < q_hi && k0 + 4 * sk + j < vis)) ? (acc[i][j] * scale) : -INFINITY;
                tm = fmaxf(tm, acc[i][j]);
            }
            tm = q4_qsa_row_max16(tm);
            const float nm = fmaxf(m_run[i], tm);
            const float alpha = (nm == -INFINITY) ? 1.f : expf(m_run[i] - nm);
            const float m_sub = (nm == -INFINITY) ? 0.f : nm;
            float p[4], psum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                p[j] = expf(acc[i][j] - m_sub);
                psum += p[j];
            }
            psum = q4_qsa_row_sum16(psum);
            l_run[i] = fmaf(alpha, l_run[i], psum);
            m_run[i] = nm;
            const uint32_t p01 = (uint32_t)q4_f32_to_bf16(p[0]) | ((uint32_t)q4_f32_to_bf16(p[1]) << 16u);
            const uint32_t p23 = (uint32_t)q4_f32_to_bf16(p[2]) | ((uint32_t)q4_f32_to_bf16(p[3]) << 16u);
            ph[i][0] = __builtin_bit_cast(q4_qsa_bf16x2, p01);
            ph[i][1] = __builtin_bit_cast(q4_qsa_bf16x2, p23);
            alpha_r[i] = alpha;
        }

#pragma unroll
        for (int at = 0; at < 256 / kChunk; ++at) {
            const int pair = tid / kKChunks, g = tid % kKChunks;
            const uint4 ua = (full || 2 * pair < rows_rem) ? va : make_uint4(0u, 0u, 0u, 0u);
            const uint4 ub = (full || 2 * pair + 1 < rows_rem) ? vb_v : make_uint4(0u, 0u, 0u, 0u);
            const q4_qsa_bf16x8 ha = __builtin_bit_cast(q4_qsa_bf16x8, ua);
            const q4_qsa_bf16x8 hb = __builtin_bit_cast(q4_qsa_bf16x8, ub);
            q4_qsa_bf16x2 lo[4], hi[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                lo[m] = q4_qsa_bf16x2{ha[m], hb[m]};
                hi[m] = q4_qsa_bf16x2{ha[4 + m], hb[4 + m]};
            }
            q4_lds_barrier();
            sKV[pair * 16 + 2 * g]     = __builtin_bit_cast(uint4, lo);
            sKV[pair * 16 + 2 * g + 1] = __builtin_bit_cast(uint4, hi);
            q4_lds_barrier();
            if (at + 1 < 256 / kChunk) load_v(k0, rows_rem, (at + 1) * kKChunks, full);
            else if (more) load_k(k0 + kKeys, rows_rem - kKeys, 0, false);

            float pv[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int m = 0; m < 4; ++m) pv[i][m] = 0.f;
#pragma unroll 4
            for (int pp = 0; pp < kKeys / 2; ++pp) {
                q4_qsa_bf16x2 vv[4];
                q4_qsa_pairs4(&sKV[pp * 16 + sk], vv);
                const uint32_t lsel = (uint32_t)(pp >> 1) * 0x11111111u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const q4_qsa_bf16x2 pp4 = q4_qsa_row_lane(ph[i][pp & 1], lsel);
#pragma unroll
                    for (int m = 0; m < 4; ++m) pv[i][m] = q4_qsa_bf16_dot2(pp4, vv[m], pv[i][m]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int m = 0; m < 4; ++m) o[i][4 * at + m] = fmaf(alpha_r[i], o[i][4 * at + m], pv[i][m]);
        }
    };

    int k0 = 0;
    for (; k0 + kKeys <= min_vis; k0 += kKeys) run_tile(k0, true);
    for (; k0 < max_vis; k0 += kKeys) run_tile(k0, false);

    /* Final normalize + fused sigmoid output gate -> BF16 (64-bit vectorized stores!) */
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = sr + 16 * i;
        if (row >= q_hi) continue;
        const float inv = (l_run[i] > 0.f) ? (1.f / l_run[i]) : 0.f;
        const size_t qg_row = ((size_t)(q0 + (uint32_t)row) * q_heads + qh) * 512u + 256u;
        const size_t out_row = ((size_t)(q0 + (uint32_t)row) * q_heads + qh) * 256u;
#pragma unroll
        for (int at = 0; at < 4; ++at) {
            const int col = 64 * at + 4 * sk;
            const uint2 gr = *reinterpret_cast<const uint2 *>(qg_bf16 + qg_row + col);
            const uint16_t g16[4] = {
                (uint16_t)(gr.x & 0xFFFFu), (uint16_t)(gr.x >> 16u),
                (uint16_t)(gr.y & 0xFFFFu), (uint16_t)(gr.y >> 16u)
            };
            uint16_t y16[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float g = q4_sigmoid(q4_bf16_to_f32(g16[m]));
                y16[m] = q4_f32_to_bf16((o[i][4 * at + m] * inv) * g);
            }
            *reinterpret_cast<uint2 *>(out_bf16 + out_row + col) = *reinterpret_cast<const uint2 *>(y16);
        }
    }
#else
    (void)q_f32; (void)k_cache; (void)v_cache; (void)qg_bf16; (void)pos; (void)out_bf16;
    (void)rows; (void)q_heads; (void)kv_heads; (void)cap; (void)scale;
#endif
}

/*
 * Pass 21 GQA-Grouped Sparse QSA Prefill + Fused Sigmoid Gate (rc >= 32, is_sparse).
 * Grid: dim3(kv_heads, rc), Block: gqa * 32 (256 threads = 8 Q-heads sharing 1 KV-head in LDS!).
 * Cuts K/V HBM traffic by 8x (GQA=8) + 4-token block softmax + direct BF16 fdot2!
 */
__global__ void __launch_bounds__(256) q4_qsa_sparse_fused_prefill_kernel(
    const float    *__restrict__ q_f32,
    const uint16_t *__restrict__ k_cache,
    const uint16_t *__restrict__ v_cache,
    const uint16_t *__restrict__ qg_bf16,
    const uint32_t *__restrict__ pos,
    const uint32_t *__restrict__ sel_blocks,
    const uint32_t *__restrict__ sel_counts,
    uint16_t       *__restrict__ out_bf16,
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        kv_heads,
    uint32_t        cap,
    float           scale
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t kvh = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows || kvh >= kv_heads) return;

    const uint32_t gqa = q_heads / kv_heads;
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u);
    const uint32_t wave = tid >> 5u;
    const uint32_t qh = kvh * gqa + wave;
    const uint32_t d0 = (uint32_t)(lane * 8);

    __shared__ __attribute__((aligned(16))) uint4 s_k[4][32]; /* 2 KB */
    __shared__ __attribute__((aligned(16))) uint4 s_v[4][32]; /* 2 KB */

    q4_qsa_bf16x2 qp2[4];
    if (wave < gqa) {
        const float *qp = q_f32 + ((size_t)r * q_heads + qh) * 256u + d0;
        const float4 q0 = *reinterpret_cast<const float4 *>(qp);
        const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4u);
        const uint16_t q16[8] = {
            q4_f32_to_bf16(q0.x), q4_f32_to_bf16(q0.y), q4_f32_to_bf16(q0.z), q4_f32_to_bf16(q0.w),
            q4_f32_to_bf16(q1.x), q4_f32_to_bf16(q1.y), q4_f32_to_bf16(q1.z), q4_f32_to_bf16(q1.w)
        };
        q4_qsa_pairs4(q16, qp2);
    }

    const uint32_t end_t = pos[r] + 1u;
    const uint32_t tail_start = (end_t >> 2u) << 2u;
    const uint32_t tail_len = end_t - tail_start;
    const uint32_t n_sel = sel_counts[r];
    const uint32_t *sb = sel_blocks + (size_t)r * Q4_QSA_TOP_BLOCKS;
    const uint16_t *kb = k_cache + (size_t)kvh * cap * 256u;
    const uint16_t *vb = v_cache + (size_t)kvh * cap * 256u;

    float ov[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY, lsum = 0.0f;

    const uint32_t n_blks = n_sel + (tail_len > 0u ? 1u : 0u);
    const uint32_t ld_tok = tid >> 5u; /* 0..7 -> 0..3 K, 4..7 V */
    const uint32_t ld_c   = tid & 31u; /* 0..31 -> 8 dims each */
    const uint32_t n_thr  = blockDim.x;

    for (uint32_t bi = 0u; bi < n_blks; ++bi) {
        const bool is_tail = (bi == n_sel);
        const uint32_t t0 = is_tail ? tail_start : (sb[bi] * 4u);
        const uint32_t bcnt = is_tail ? tail_len : 4u;

        if (n_thr >= 256u) {
            const uint32_t j = ld_tok & 3u;
            const bool is_v = (ld_tok >= 4u);
            if (j < bcnt) {
                const uint4 val = *reinterpret_cast<const uint4 *>((is_v ? vb : kb) + (size_t)(t0 + j) * 256u + ld_c * 8u);
                if (is_v) s_v[j][ld_c] = val; else s_k[j][ld_c] = val;
            }
        } else {
            for (uint32_t u = tid; u < 256u; u += n_thr) {
                const uint32_t tok = u >> 5u, c = u & 31u, j = tok & 3u;
                const bool is_v = (tok >= 4u);
                if (j < bcnt) {
                    const uint4 val = *reinterpret_cast<const uint4 *>((is_v ? vb : kb) + (size_t)(t0 + j) * 256u + c * 8u);
                    if (is_v) s_v[j][c] = val; else s_k[j][c] = val;
                }
            }
        }
        q4_lds_barrier();

        if (wave < gqa) {
            float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            float bmax = -INFINITY;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < bcnt) {
                    q4_qsa_bf16x2 kp2[4];
                    q4_qsa_pairs4(&s_k[j][lane], kp2);
                    float dot = q4_qsa_bf16_dot2(qp2[0], kp2[0], 0.f);
                    dot = q4_qsa_bf16_dot2(qp2[1], kp2[1], dot);
                    dot = q4_qsa_bf16_dot2(qp2[2], kp2[2], dot);
                    dot = q4_qsa_bf16_dot2(qp2[3], kp2[3], dot);
                    sc[j] = q4_wave_sum(dot) * scale;
                    bmax = fmaxf(bmax, sc[j]);
                }
            }
            const float nmx = fmaxf(mx, bmax);
            const float alpha = (lsum > 0.f) ? expf(mx - nmx) : 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m) ov[m] *= alpha;
            float psum = 0.f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < bcnt) {
                    const float p = expf(sc[j] - nmx);
                    psum += p;
                    const uint4 vr = s_v[j][lane];
                    const uint16_t *vp = reinterpret_cast<const uint16_t *>(&vr);
#pragma unroll
                    for (int m = 0; m < 8; ++m) ov[m] = fmaf(p, q4_bf16_to_f32(vp[m]), ov[m]);
                }
            }
            lsum = fmaf(lsum, alpha, psum);
            mx = nmx;
        }
        q4_lds_barrier();
    }

    if (wave < gqa) {
        const float inv = (lsum > 0.f) ? (1.f / lsum) : 0.f;
        const uint4 gr = *reinterpret_cast<const uint4 *>(qg_bf16 + ((size_t)r * q_heads + qh) * 512u + 256u + d0);
        const uint16_t *gp = reinterpret_cast<const uint16_t *>(&gr);
        uint16_t yo[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) yo[m] = q4_f32_to_bf16((ov[m] * inv) * q4_sigmoid(q4_bf16_to_f32(gp[m])));
        *reinterpret_cast<uint4 *>(out_bf16 + ((size_t)r * q_heads + qh) * 256u + d0) = *reinterpret_cast<const uint4 *>(yo);
    }
#else
    (void)q_f32; (void)k_cache; (void)v_cache; (void)qg_bf16; (void)pos; (void)sel_blocks;
    (void)sel_counts; (void)out_bf16; (void)rows; (void)q_heads; (void)kv_heads; (void)cap; (void)scale;
#endif
}

#endif /* Q4_HIP_QSA_PREFILL_HPP */
