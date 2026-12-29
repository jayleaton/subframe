// Batched decode/verify chain and exact logical-tile tree GQA over paged fp8_wht KV caches (sm_89+).
#pragma once

#include "muse_glimmer_kv8_fp8.cuh"
#include "muse_glimmer_kv8_segs.cuh"

namespace tf_mg_kv8 {

constexpr int FP8_DEC_CODES = 512;  // 64 keys * 128 bytes / 16 B = 512 uint4 (8192 bytes)

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

// Multi-stream decode/verify GQA on FP8 E4M3 MMA (1..16 chain rows/segment), bit-exact vs 1-row plain decode.
__device__ __forceinline__ void gqa_segs_fp8_wht(const GqaSegsI8& sg, const __nv_bfloat16* __restrict__ q,
                                                 const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
                                                 __nv_bfloat16* __restrict__ out, int H, int HK, int G, float scale,
                                                 long long PS) {
    using namespace tf_prefill_attention;
    constexpr int WARPS = 4, THREADS = 32 * WARPS;
    constexpr float LOG2_PS = 8.0f;
    extern __shared__ uint4 smem[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, qd = lane % 4, mt = lane / 8;
    const int seg = blockIdx.x, hy = blockIdx.y;
    const int groups = G / WARPS;
    const int hk = hy / groups, head = hk * G + (hy % groups) * WARPS + warp;
    const int row_base = sg.ROW0[seg], W = sg.ROWS[seg];
    if (W <= 0) return;
    const int p0 = sg.META[seg][0];
    const int* PT = sg.PT[seg];
    const int tiles = (p0 + W - 1) / BN + 1, items = 2 * tiles, limit = p0 + W;

    auto stage = [&](int item) {
        const int key0 = (item / 2) * BN, into = key0 % PAGE;
        const int64_t page = (PT ? static_cast<int64_t>(PT[key0 / PAGE]) : static_cast<int64_t>(key0 / PAGE)) * PS;
        const char* codes = reinterpret_cast<const char*>((item & 1) ? vc : kc) + page;
        uint4* dst = smem + (item & 1) * FP8_DEC_CODES;
#pragma unroll
        for (int j = 0; j < FP8_DEC_CODES / THREADS; ++j) {
            const int i = threadIdx.x + j * THREADS, r = i / 8, u = i % 8;
            cp16z(dst + sw<64>(r, u), codes + (static_cast<int64_t>(into + r) * HK + hk) * D + u * 16,
                  key0 + r < limit);
        }
    };

    const int r0 = g, r1 = g + 8;
    const int pos0 = p0 + r0, pos1 = p0 + r1;
    const __nv_bfloat16* q_seg = q + static_cast<int64_t>(row_base) * H * D;
    __nv_bfloat16* out_seg = out + static_cast<int64_t>(row_base) * H * D;

    uint32_t qa[4][4];
    {
        const char* qb = reinterpret_cast<const char*>(q_seg + static_cast<int64_t>(head) * D + 4 * qd);
        const int64_t ld = static_cast<int64_t>(H) * D * 2;
        const int rows2[2] = {min(r0, W - 1), min(r1, W - 1)};
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint2 w = *reinterpret_cast<const uint2*>(qb + rows2[i >> 3] * ld + 32 * (i & 7));
            qa[(i & 7) >> 1][2 * (i & 1) + (i >> 3)] = pack_e4m3_4_nan_safe(lo16(w.x), hi16(w.x), lo16(w.y), hi16(w.y));
        }
    }

    const float sq = __fmul_rn(scale, LOG2E);
    float o[8][2][4];
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i / 8][(i / 4) % 2][i % 4] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    stage(0);
    commit();
    auto take = [&](int it) -> const uint4* {
        cp_wait<0>();
        __syncthreads();
        if (it + 1 < items) stage(it + 1);
        commit();
        return smem + (it & 1) * FP8_DEC_CODES;
    };

    auto step = [&](int t, auto masked) {
        constexpr bool MASK = decltype(masked)::value;
        const int kb = t * BN + 2 * qd;
        const uint4* ks = take(2 * t);
        float sc[8][4], tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int n = 0; n < 8; n += 2) {
            float sf[2][4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw<64>(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                if (k == 0) {
                    mma_e4m3_0(sf[0], qa[0], b[0], b[1]);
                    mma_e4m3_0(sf[1], qa[0], b[2], b[3]);
                } else {
                    mma_e4m3(sf[0], qa[k], b[0], b[1]);
                    mma_e4m3(sf[1], qa[k], b[2], b[3]);
                }
            }
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int c = 8 * (n + u);
                float(&x)[4] = sc[n + u];
                x[0] = (!MASK || kb + c <= pos0) ? sf[u][0] : -INFINITY;
                x[1] = (!MASK || kb + c + 1 <= pos0) ? sf[u][1] : -INFINITY;
                x[2] = (!MASK || kb + c <= pos1) ? sf[u][2] : -INFINITY;
                x[3] = (!MASK || kb + c + 1 <= pos1) ? sf[u][3] : -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(x[0], x[1]));
                tm1 = fmaxf(tm1, fmaxf(x[2], x[3]));
            }
        }
        const float raw0 = quad_fmax(tm0), raw1 = quad_fmax(tm1);
        const bool act0 = !MASK || raw0 != -INFINITY;
        const bool act1 = !MASK || raw1 != -INFINITY;
        const float qm0 = act0 ? __fmul_rn(raw0, sq) : -INFINITY;
        const float qm1 = act1 ? __fmul_rn(raw1, sq) : -INFINITY;
        const float n0 = act0 ? fmaxf(m0, qm0) : m0;
        const float n1 = act1 ? fmaxf(m1, qm1) : m1;
        const float a0 = act0 ? (m0 == -INFINITY ? 0.0f : ex2(__fsub_rn(m0, n0))) : 1.0f;
        const float a1 = act1 ? (m1 == -INFINITY ? 0.0f : ex2(__fsub_rn(m1, n1))) : 1.0f;
        const float c0 = __fsub_rn(LOG2_PS, n0), c1 = __fsub_rn(LOG2_PS, n1);
        m0 = n0;
        m1 = n1;

        const uint4* vs = take(2 * t + 1);
        float p0s = 0.0f, p1s = 0.0f;
        uint32_t pa[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nA = 4 * j + 2 * h, nB = nA + 1;
                const int kA = kb + 8 * nA, kB = kb + 8 * nB;
                const float a00 = (!MASK || (act0 && kA <= pos0)) ? ex2(__fmaf_rn(sc[nA][0], sq, c0)) : 0.0f;
                const float a01 = (!MASK || (act0 && kA + 1 <= pos0)) ? ex2(__fmaf_rn(sc[nA][1], sq, c0)) : 0.0f;
                const float a10 = (!MASK || (act1 && kA <= pos1)) ? ex2(__fmaf_rn(sc[nA][2], sq, c1)) : 0.0f;
                const float a11 = (!MASK || (act1 && kA + 1 <= pos1)) ? ex2(__fmaf_rn(sc[nA][3], sq, c1)) : 0.0f;
                const float b00 = (!MASK || (act0 && kB <= pos0)) ? ex2(__fmaf_rn(sc[nB][0], sq, c0)) : 0.0f;
                const float b01 = (!MASK || (act0 && kB + 1 <= pos0)) ? ex2(__fmaf_rn(sc[nB][1], sq, c0)) : 0.0f;
                const float b10 = (!MASK || (act1 && kB <= pos1)) ? ex2(__fmaf_rn(sc[nB][2], sq, c1)) : 0.0f;
                const float b11 = (!MASK || (act1 && kB + 1 <= pos1)) ? ex2(__fmaf_rn(sc[nB][3], sq, c1)) : 0.0f;
                p0s = __fadd_rn(p0s, __fadd_rn(__fadd_rn(a00, a01), __fadd_rn(b00, b01)));
                p1s = __fadd_rn(p1s, __fadd_rn(__fadd_rn(a10, a11), __fadd_rn(b10, b11)));
                pa[j][2 * h] = pack_e4m3_4(a00, a01, b00, b01);
                pa[j][2 * h + 1] = pack_e4m3_4(a10, a11, b10, b11);
            }
        }
        const float qs0 = quad_sum(p0s), qs1 = quad_sum(p1s);
        if (act0) l0 = __fmaf_rn(l0, a0, qs0);
        if (act1) l1 = __fmaf_rn(l1, a1, qs1);
        if (__any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
            for (int i = 0; i < 64; ++i) {
                float& v = o[i / 8][(i / 4) % 2][i % 4];
                v = __fmul_rn(v, i % 4 < 2 ? a0 : a1);
            }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw<64>(8 * (4 * j + mt) + lane % 8, c));
                mma_e4m3(o[c][0], pa[j], prmt(b[0], b[1], 0x6420u), prmt(b[2], b[3], 0x6420u));
                mma_e4m3(o[c][1], pa[j], prmt(b[0], b[1], 0x7531u), prmt(b[2], b[3], 0x7531u));
            }
        }
    };

    const int whole = min(tiles, (p0 + 1) / BN);
    int t = 0;
    for (; t < whole; ++t) step(t, std::false_type{});
    for (; t < tiles; ++t) step(t, std::true_type{});

    wht128_out(o, qd);
    const float d0 = __fmul_rn(tdiv(1.0f, l0), WHT_SCALE), d1 = __fmul_rn(tdiv(1.0f, l1), WHT_SCALE);
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = r ? r1 : r0, d = head * D + 16 * c + 4 * qd;
            const float f = r ? d1 : d0;
            if (row >= W) continue;
            const float y0 = __fmul_rn(o[c][0][2 * r], f), y1 = __fmul_rn(o[c][1][2 * r], f);
            const float y2 = __fmul_rn(o[c][0][2 * r + 1], f), y3 = __fmul_rn(o[c][1][2 * r + 1], f);
            *reinterpret_cast<uint2*>(out_seg + static_cast<int64_t>(row) * H * D + d) =
                make_uint2(pack(y0, y1), pack(y2, y3));
        }
}

#include "muse_glimmer_kv8_fp8_tree.cuh"

#endif  // __CUDA_ARCH__ >= 890

}  // namespace tf_mg_kv8
