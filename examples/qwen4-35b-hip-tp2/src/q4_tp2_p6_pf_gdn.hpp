/*
 * q4_tp2_p6_pf_gdn.hpp — Pass-6 Specialized TP=2 BF16-State Conv4+QK-Norm+Gate Kernel
 * for Double-Buffered Q1/Q2 Pipelined Chunk-64 WY GDN Prefill (0 VGPR spills).
 * Eliminates q4_wy_prep_state_k + q4_wy_store_conv_k (60 launches/step) and folds
 * constant Q/K RMSNorm weights (1/128, 1/sqrt(128)) into compile-time scalars.
 * Included by q4_tp2_w10_gdn_wy.hip after recurrence/gdn_wy_kernels.hpp.
 */
#ifndef Q4_TP2_P6_PF_GDN_HPP
#define Q4_TP2_P6_PF_GDN_HPP

namespace {

struct Q4Tp2P6WyConvArgs {
    const uint16_t *qkv;
    const float    *cw;
    const uint16_t *cst_bf16;
    uint16_t       *nst_bf16;
    const uint16_t *a_in;
    const uint16_t *b_in;
    const float    *a_log;
    const float    *dt_bias;
    uint16_t       *q_sub;
    uint16_t       *k_sub;
    uint16_t       *vb_sub;
    float          *g2_sub;
    float          *b_sub;
    float          *bg_sub;
    float           qk_eps;
    int             sub_off;
    int             sub_len;
    int             total_len;
    int             key_heads;
    int             value_heads;
};

__device__ __forceinline__ tf::rocm::f32x8 q4_p6_wy_load8_win_bf16(
    const uint16_t *__restrict__ qkv, const uint16_t *__restrict__ cst_bf16,
    int ch, int t, int c0
) {
    using namespace tf::rocm;
    if (t < 3) {
        if (cst_bf16 != nullptr) {
            const u32x4 raw = *reinterpret_cast<const u32x4 *>(cst_bf16 + static_cast<size_t>(t) * ch + c0);
            return wy_unpack8_act(raw, 2);
        }
        return f32x8{};
    }
    const u32x4 raw = *reinterpret_cast<const u32x4 *>(qkv + static_cast<size_t>(t - 3) * ch + c0);
    return wy_unpack8_act(raw, 2);
}

__global__ void __launch_bounds__(64)
q4_tp2_p6_gdn_wy_conv_k(Q4Tp2P6WyConvArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    constexpr int BT = kWyBt, D = kWyD, SEG = 32;
    const int kw = a.key_heads * D, vw = a.value_heads * D, ch = 2 * kw + vw;
    const int chunks = (a.sub_len + BT - 1) / BT;
    const int total_heads = 2 * a.key_heads + a.value_heads;
    const int wgs_h = (total_heads + 3) / 4;
    const int nMain = chunks * 2 * wgs_h;
    const int nG = (chunks * a.value_heads + 1) / 2;
    int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int hw = tid >> 4, l16 = tid & 15;

    if (blk < nMain) {
        const int seg_idx = blk / wgs_h;
        const int c_idx = seg_idx >> 1;
        const int half_c = seg_idx & 1;
        const int hd = (blk % wgs_h) * 4 + hw;
        if (hd >= total_heads) return;
        const int dr_base = half_c * SEG;
        const int r0_sub = c_idx * BT + dr_base;
        const int c0 = hd * D + l16 * 8;
        const bool is_v = (hd >= 2 * a.key_heads);
        const bool is_q = (hd < a.key_heads);

        float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 f = *reinterpret_cast<const float4 *>(a.cw + static_cast<size_t>(c0 + j) * 4);
            w0[j] = f.x; w1[j] = f.y; w2[j] = f.z; w3[j] = f.w;
        }
        f32x8 win0 = f32x8{}, win1 = f32x8{}, win2 = f32x8{};
        if (r0_sub < a.sub_len) {
            win0 = q4_p6_wy_load8_win_bf16(a.qkv, a.cst_bf16, ch, a.sub_off + r0_sub + 0, c0);
            win1 = q4_p6_wy_load8_win_bf16(a.qkv, a.cst_bf16, ch, a.sub_off + r0_sub + 1, c0);
            win2 = q4_p6_wy_load8_win_bf16(a.qkv, a.cst_bf16, ch, a.sub_off + r0_sub + 2, c0);
        }

        if (!is_v) {
            const int hk = is_q ? hd : (hd - a.key_heads);
            const float nw_s = is_q ? (1.0f / 128.0f) : 0.08838834764831845f;
            uint16_t *dst = (is_q ? a.q_sub : a.k_sub) + (static_cast<size_t>(c_idx) * a.key_heads + hk) * (BT * D) + dr_base * D;
            u32x4 pf0 = (r0_sub < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r0_sub) * ch + c0))
                : u32x4{0, 0, 0, 0};
            u32x4 pf1 = (r0_sub + 1 < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r0_sub + 1) * ch + c0))
                : u32x4{0, 0, 0, 0};
#pragma nounroll
            for (int dr = 0; dr < SEG; ++dr) {
                const int r_sub = r0_sub + dr;
                const u32x4 cur_raw = pf0;
                pf0 = pf1;
                if (dr + 2 < SEG && r_sub + 2 < a.sub_len) {
                    pf1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r_sub + 2) * ch + c0));
                }
                u32x4 out8 = u32x4{0, 0, 0, 0};
                if (r_sub < a.sub_len) {
                    const f32x8 win3 = wy_unpack8_act(cur_raw, 2);
                    f32x8 v;
                    float sq = 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float acc = win0[j] * w0[j] + win1[j] * w1[j] + win2[j] * w2[j] + win3[j] * w3[j];
                        v[j] = wy_silu2(acc);
                        sq += v[j] * v[j];
                    }
                    win0 = win1; win1 = win2; win2 = win3;
#pragma unroll
                    for (int m = 8; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 16);
                    const float inv = rsqrtf(sq * (1.f / 128.f) + a.qk_eps);
                    out8 = wy_pack8_h(v * (nw_s * inv));
                }
                *reinterpret_cast<u32x4 *>(dst + dr * D + l16 * 8) = out8;
            }
        } else {
            const int hv = hd - 2 * a.key_heads;
            uint16_t *dst = a.vb_sub + (static_cast<size_t>(c_idx) * a.value_heads + hv) * (BT * D) + dr_base * D;
            u32x4 pf0 = (r0_sub < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r0_sub) * ch + c0))
                : u32x4{0, 0, 0, 0};
            u32x4 pf1 = (r0_sub + 1 < a.sub_len)
                ? __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r0_sub + 1) * ch + c0))
                : u32x4{0, 0, 0, 0};
            uint16_t next_b = (l16 == 0 && r0_sub < a.sub_len)
                ? a.b_in[static_cast<size_t>(a.sub_off + r0_sub) * a.value_heads + hv] : 0;
#pragma nounroll
            for (int dr = 0; dr < SEG; ++dr) {
                const int r_sub = r0_sub + dr;
                const u32x4 cur_raw = pf0;
                const uint16_t cur_b = next_b;
                pf0 = pf1;
                if (dr + 2 < SEG && r_sub + 2 < a.sub_len) {
                    pf1 = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(a.qkv + static_cast<size_t>(a.sub_off + r_sub + 2) * ch + c0));
                }
                if (dr + 1 < SEG && r_sub + 1 < a.sub_len && l16 == 0) {
                    next_b = a.b_in[static_cast<size_t>(a.sub_off + r_sub + 1) * a.value_heads + hv];
                }
                u32x4 out8 = u32x4{0, 0, 0, 0};
                if (r_sub < a.sub_len) {
                    const f32x8 win3 = wy_unpack8_act(cur_raw, 2);
                    const float br0 = (l16 == 0) ? wy_sig2(wy_bf16_to_f(cur_b)) : 0.f;
                    const float br = __shfl(br0, 0, 16);
                    f32x8 v;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float acc = win0[j] * w0[j] + win1[j] * w1[j] + win2[j] * w2[j] + win3[j] * w3[j];
                        v[j] = wy_silu2(acc) * br;
                    }
                    win0 = win1; win1 = win2; win2 = win3;
                    out8 = wy_pack8_h(v);
                }
                *reinterpret_cast<u32x4 *>(dst + dr * D + l16 * 8) = out8;
            }
        }
        return;
    }
    blk -= nMain;
    if (blk < nG) {
        const int wave = tid >> 5, lane = tid & 31;
        const int unit = blk * 2 + wave;
        if (unit >= chunks * a.value_heads) return;
        const int hv = unit % a.value_heads, c_idx = unit / a.value_heads;
        const int r0_sub = c_idx * BT;
        const float neg_ea_l2 = -expf(a.a_log[hv]) * kWyLog2E;
        const float dtb = a.dt_bias[hv];
        float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
        const int r_a = r0_sub + lane, r_b = r0_sub + 32 + lane;
        if (r_a < a.sub_len) {
            const size_t at = static_cast<size_t>(a.sub_off + r_a) * a.value_heads + hv;
            const float xa = wy_bf16_to_f(a.a_in[at]) + dtb;
            g0 = neg_ea_l2 * (xa > 20.f ? xa : log1pf(expf(xa)));
            b0 = wy_sig2(wy_bf16_to_f(a.b_in[at]));
        }
        if (r_b < a.sub_len) {
            const size_t at = static_cast<size_t>(a.sub_off + r_b) * a.value_heads + hv;
            const float xa = wy_bf16_to_f(a.a_in[at]) + dtb;
            g1 = neg_ea_l2 * (xa > 20.f ? xa : log1pf(expf(xa)));
            b1 = wy_sig2(wy_bf16_to_f(a.b_in[at]));
        }
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const float u0 = __shfl_up(g0, d, 32);
            const float u1 = __shfl_up(g1, d, 32);
            if (lane >= d) { g0 += u0; g1 += u1; }
        }
        g1 += __shfl(g0, 31, 32);
        const size_t slot = (static_cast<size_t>(c_idx) * a.value_heads + hv) * BT;
        a.g2_sub[slot + lane] = g0;
        a.g2_sub[slot + 32 + lane] = g1;
        a.b_sub[slot + lane] = (r_a < a.sub_len) ? b0 : 0.f;
        a.b_sub[slot + 32 + lane] = (r_b < a.sub_len) ? b1 : 0.f;
        a.bg_sub[slot + lane] = (r_a < a.sub_len) ? (b0 * exp2f(g0)) : 0.f;
        a.bg_sub[slot + 32 + lane] = (r_b < a.sub_len) ? (b1 * exp2f(g1)) : 0.f;
        return;
    }
    blk -= nG;
    if (a.nst_bf16 != nullptr) {
        const size_t i = static_cast<size_t>(blk) * 64 + tid;
        if (i >= static_cast<size_t>(3) * ch) return;
        const int t = static_cast<int>(i / ch), c = static_cast<int>(i % ch);
        const int wt = a.total_len + t;
        a.nst_bf16[i] = (wt < 3) ? (a.cst_bf16 ? a.cst_bf16[static_cast<size_t>(wt) * ch + c] : (uint16_t)0u)
                                 : a.qkv[static_cast<size_t>(wt - 3) * ch + c];
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

#endif /* Q4_TP2_P6_PF_GDN_HPP */
