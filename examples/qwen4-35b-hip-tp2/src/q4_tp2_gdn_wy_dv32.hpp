/*
 * q4_tp2_gdn_wy_dv32.hpp — 64-WG (100% CU Fill on RDNA4) DV=32-Split Chunk-64 WY GDN
 * Recurrence + Fused Bit-Exact Gated RMSNorm & Per-Row INT8 W128 Quantizer.
 * Included by q4_tp2_w10_gdn_wy.hip after recurrence/gdn_wy_kernels.hpp.
 */
#ifndef Q4_TP2_GDN_WY_DV32_HPP
#define Q4_TP2_GDN_WY_DV32_HPP

namespace {

struct Q4Tp2WyRecDv32Args {
    const uint16_t *q_sub;
    const uint16_t *kt_sub;
    const uint16_t *lw_buf;
    const float    *g2_sub;
    float          *state;
    float          *oo_f32;   /* [sub_len, value_heads, 128] FP32 MALL-hot scratch */
    float          *part_ss;  /* [sub_len, value_heads, 8] FP32 partial sum-of-squares */
    int             sub_len;
    int             key_heads;
    int             value_heads;
};

/*
 * Stage 2 (DV=32 split): Grid = dim3(value_heads=16, 4) = 64 WGs (100% CU fill!),
 * Block = 256T (8 waves), 32 KiB LDS (co-schedules 1:1 with 32 KiB tf_gdn_wy_prep on every CU!),
 * bit-exact FP32 H[32, 128] in registers (H[2]).
 */
__global__ void __launch_bounds__(256)
q4_tp2_gdn_wy_rec_dv32_k(Q4Tp2WyRecDv32Args a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    constexpr int BT = kWyBt, DK = kWyD, DV = kWyD, DV_S = 32;
    const int hv = (int)blockIdx.x;
    const int vs = (int)blockIdx.y;
    const int dv_base = vs * DV_S;
    const int hk = hv / (a.value_heads / a.key_heads);
    const int tid = (int)threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int wm = wave >> 1, wn = wave & 1;
    const int h_wv = wave >> 2, h_wk = wave & 3;
    if (a.sub_len <= 0) return;

    __shared__ __attribute__((aligned(16))) uint16_t bufW[BT * DK];   /* 16 KiB: W[64,128] then K^T[128,64] */
    __shared__ __attribute__((aligned(16))) uint16_t bufQ[BT * BT];   /*  8 KiB: Q_half[64,64] then P[64,64] */
    __shared__ __attribute__((aligned(16))) uint16_t s_h[DV_S * DK];  /*  8 KiB: H[32,128] then dt_s+dtt_s */

    uint16_t *dt_s = s_h;
    uint16_t *dtt_s = s_h + DV_S * BT;
    const int t0 = wm * 16, vn_loc = wn * 16, vn_glob = dv_base + vn_loc, row = t0 + l16;

    f32x8 H[2];
    {
        const float *si = a.state + static_cast<size_t>(hv) * DV * DK;
        const int dv = dv_base + h_wv * 16 + l16;
#pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
            const int dk = h_wk * 32 + tk * 16 + half * 8;
            const float4 f0 = *reinterpret_cast<const float4 *>(si + static_cast<size_t>(dv) * DK + dk);
            const float4 f1 = *reinterpret_cast<const float4 *>(si + static_cast<size_t>(dv) * DK + dk + 4);
            H[tk] = f32x8{f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        }
    }

    const int total_chunks = (a.sub_len + BT - 1) / BT;
    for (int c = 0; c < total_chunks; ++c) {
        const int r0_sub = c * BT;
        const int n = min(BT, a.sub_len - r0_sub);
        const size_t slot_v = static_cast<size_t>(c) * a.value_heads + hv;
        const size_t slot_k = static_cast<size_t>(c) * a.key_heads + hk;

        {
            const int dv_loc = h_wv * 16 + l16;
#pragma unroll
            for (int tk = 0; tk < 2; ++tk)
                wy_lds_st8<DK>(s_h, dv_loc, h_wk * 4 + tk * 2 + half, wy_pack8_h(H[tk]));
        }

        const uint16_t *lw = a.lw_buf + slot_v * kWyLwStride;
        const uint16_t *qp = a.q_sub + slot_k * (BT * DK);
        const uint16_t *ktp = a.kt_sub + slot_k * (BT * DK);
        const float g_row = (row < n) ? a.g2_sub[slot_v * BT + row] : 0.f;
        const float g_last = a.g2_sub[slot_v * BT + (n - 1)];

#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int idx = tid + q_i * 256;
            wy_lds_st8<DK>(bufW, idx >> 4, idx & 15, *reinterpret_cast<const u32x4 *>(lw + idx * 8));
        }
#pragma unroll
        for (int q_i = 0; q_i < 2; ++q_i) {
            const int h_idx = tid + q_i * 256;
            const int r = h_idx >> 3, c8 = h_idx & 7;
            wy_lds_st8<BT>(bufQ, r, c8, *reinterpret_cast<const u32x4 *>(qp + r * DK + c8 * 8));
        }
        wy_lds_barrier();

        u32x4 pf_q1[2];
#pragma unroll
        for (int q_i = 0; q_i < 2; ++q_i) {
            const int h_idx = tid + q_i * 256;
            const int r = h_idx >> 3, c8 = h_idx & 7;
            pf_q1[q_i] = *reinterpret_cast<const u32x4 *>(qp + r * DK + 64 + c8 * 8);
        }
        const u32x4 ur = *reinterpret_cast<const u32x4 *>(lw + BT * DK + row * DV + vn_glob + half * 8);

        f32x8 delta = f32x8{}, oo = f32x8{};
#pragma nounroll
        for (int c8 = 0; c8 < 8; c8 += 2) {
            const u32x4 ah = wy_lds_ld8<DK>(s_h, vn_loc + l16, c8 + half);
            const u32x4 bw = wy_lds_ld8<DK>(bufW, row, c8 + half);
            const u32x4 bq = wy_lds_ld8<BT>(bufQ, row, c8 + half);
            delta = wy_wmma_h(ah, bw, delta);
            oo = wy_wmma_h(ah, bq, oo);
        }
#pragma nounroll
        for (int c8 = 8; c8 < DK / 8; c8 += 2) {
            const u32x4 ah = wy_lds_ld8<DK>(s_h, vn_loc + l16, c8 + half);
            const u32x4 bw = wy_lds_ld8<DK>(bufW, row, c8 + half);
            delta = wy_wmma_h(ah, bw, delta);
        }
        wy_lds_barrier();

#pragma unroll
        for (int q_i = 0; q_i < 2; ++q_i) {
            const int h_idx = tid + q_i * 256;
            wy_lds_st8<BT>(bufQ, h_idx >> 3, h_idx & 7, pf_q1[q_i]);
        }
        wy_lds_barrier();

        const u32x4 pf_p0 = *reinterpret_cast<const u32x4 *>(lw + 2 * BT * DK + tid * 8);
        const u32x4 pf_p1 = *reinterpret_cast<const u32x4 *>(lw + 2 * BT * DK + (tid + 256) * 8);
        u32x4 pf_kt[4];
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i)
            pf_kt[q_i] = *reinterpret_cast<const u32x4 *>(ktp + (tid + q_i * 256) * 8);

#pragma nounroll
        for (int c8 = 0; c8 < 8; c8 += 2) {
            const u32x4 ah = wy_lds_ld8<DK>(s_h, vn_loc + l16, 8 + c8 + half);
            const u32x4 bq = wy_lds_ld8<BT>(bufQ, row, c8 + half);
            oo = wy_wmma_h(ah, bq, oo);
        }
        const float eg = (row < n) ? exp2f(g_row) : 0.f;
        oo *= eg;
        delta = wy_unpack8_h(ur) - delta;
        wy_lds_barrier();

        wy_lds_st8<BT>(bufQ, tid >> 3, tid & 7, pf_p0);
        wy_lds_st8<BT>(bufQ, (tid + 256) >> 3, (tid + 256) & 7, pf_p1);
#pragma unroll
        for (int q_i = 0; q_i < 4; ++q_i) {
            const int idx = tid + q_i * 256;
            wy_lds_st8<BT>(bufW, idx >> 3, idx & 7, pf_kt[q_i]);
        }
        {
            const float d_sc = (row < n) ? exp2f(g_last - g_row) : 0.f;
            const int sr = (l16 & 8) >> 3, sub = lane & 7;
            const f32x8 d0 = (row < n) ? delta : f32x8{};
            const int vr = vn_loc + half * 8 + sub;
            wy_lds_st8<BT>(dt_s, vr, (t0 >> 3) + sr, wy_transpose8x8_16(wy_pack8_h(d0), lane));
            wy_lds_st8<BT>(dtt_s, vr, (t0 >> 3) + sr, wy_transpose8x8_16(wy_pack8_h(d0 * d_sc), lane));
        }
        wy_lds_barrier();

        for (int k0 = 0; k0 <= t0; k0 += 16) {
            const u32x4 bp = wy_lds_ld8<BT>(bufQ, row, (k0 >> 3) + half);
            oo = wy_wmma_h(wy_lds_ld8<BT>(dt_s, vn_loc + l16, (k0 >> 3) + half), bp, oo);
        }

        if (row < n) {
            const size_t rh = static_cast<size_t>(r0_sub + row) * a.value_heads + hv;
            const size_t oo_at = rh * DV + vn_glob + half * 8;
            *reinterpret_cast<float4 *>(a.oo_f32 + oo_at) = make_float4(oo[0], oo[1], oo[2], oo[3]);
            *reinterpret_cast<float4 *>(a.oo_f32 + oo_at + 4) = make_float4(oo[4], oo[5], oo[6], oo[7]);
            float sq = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) sq = fmaf(oo[e], oo[e], sq);
            sq += __shfl_xor(sq, 16, 32);
            if (half == 0) a.part_ss[rh * 8u + vs * 2 + wn] = sq;
        }

        {
            const float decay = exp2f(g_last);
            H[0] *= decay;
            H[1] *= decay;
            for (int s0 = 0; s0 < n; s0 += 16) {
                const u32x4 ak0 = wy_lds_ld8<BT>(bufW, h_wk * 32 + l16, (s0 >> 3) + half);
                const u32x4 ak1 = wy_lds_ld8<BT>(bufW, h_wk * 32 + 16 + l16, (s0 >> 3) + half);
                const u32x4 bd = wy_lds_ld8<BT>(dtt_s, h_wv * 16 + l16, (s0 >> 3) + half);
                H[0] = wy_wmma_h(ak0, bd, H[0]);
                H[1] = wy_wmma_h(ak1, bd, H[1]);
            }
        }
        if (c + 1 < total_chunks) wy_lds_barrier();
    }

    {
        float *so = a.state + static_cast<size_t>(hv) * DV * DK;
        const int dv = dv_base + h_wv * 16 + l16;
#pragma unroll
        for (int tk = 0; tk < 2; ++tk) {
            const int dk = h_wk * 32 + tk * 16 + half * 8;
            *reinterpret_cast<float4 *>(so + static_cast<size_t>(dv) * DK + dk) =
                make_float4(H[tk][0], H[tk][1], H[tk][2], H[tk][3]);
            *reinterpret_cast<float4 *>(so + static_cast<size_t>(dv) * DK + dk + 4) =
                make_float4(H[tk][4], H[tk][5], H[tk][6], H[tk][7]);
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

/*
 * Fused bit-exact GDN gated RMSNorm + direct W128 per-row INT8 quantization (or BF16 output).
 * Grid = dim3(sub_len), Block = 256T (16 threads per value_head for value_heads=16, K=2048).
 */
__global__ void __launch_bounds__(256) q4_tp2_gdn_gnorm_quant_w128_k(
    const float    *__restrict__ oo_f32,    /* [sub_len, 2048] FP32 MALL-hot */
    const float    *__restrict__ part_ss,   /* [sub_len, 16, 8] FP32 */
    const float    *__restrict__ norm_w,    /* [128] FP32 */
    const uint16_t *__restrict__ z_bf16,    /* [sub_len, 2048] BF16 */
    uint16_t       *__restrict__ out_bf16,  /* [sub_len, 2048] BF16 (used when out_xq == nullptr) */
    int8_t         *__restrict__ out_xq,    /* [sub_len, 2048] INT8 (optional fused W128 quant) */
    float          *__restrict__ out_xsc,   /* [sub_len] FP32 per-row scale */
    int             sigmoid_gate,
    float           eps
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    const uint32_t r = blockIdx.x, tid = threadIdx.x;
    const uint32_t hv = tid >> 4u, d0 = (tid & 15u) * 8u;
    const size_t rh = (size_t)r * 16u + hv;
    const size_t at = rh * 128u + d0;

    const float4 o0 = *reinterpret_cast<const float4 *>(oo_f32 + at);
    const float4 o1 = *reinterpret_cast<const float4 *>(oo_f32 + at + 4u);
    const float4 s0 = *reinterpret_cast<const float4 *>(part_ss + rh * 8u);
    const float4 s1 = *reinterpret_cast<const float4 *>(part_ss + rh * 8u + 4u);
    const float ss = (s0.x + s0.y) + (s0.z + s0.w) + (s1.x + s1.y) + (s1.z + s1.w);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);

    const float4 nw0 = *reinterpret_cast<const float4 *>(norm_w + d0);
    const float4 nw1 = *reinterpret_cast<const float4 *>(norm_w + d0 + 4u);
    const u32x4 zraw = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(z_bf16 + at));
    const f32x8 zv = wy_unpack8_act(zraw, 2);
    const float oo_v[8] = { o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w };
    const float nw_v[8] = { nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w };

    f32x8 ov;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float g = wy_round_act(sigmoid_gate ? wy_sig2(zv[j]) : wy_silu2(zv[j]), 2);
        ov[j] = oo_v[j] * inv_rms * nw_v[j] * g;
    }
    const u32x4 bf = wy_pack8_act(ov, 2);

    if (out_xq == nullptr) {
        __builtin_nontemporal_store(bf, reinterpret_cast<u32x4 *>(out_bf16 + at));
        return;
    }

    float y[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[2 * i]     = __uint_as_float(bf[i] << 16u);
        y[2 * i + 1] = __uint_as_float(bf[i] & 0xFFFF0000u);
    }
    float am = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = am;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m;
        out_xsc[r] = m * (1.0f / 127.0f);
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
    *reinterpret_cast<uint2 *>(out_xq + at) = make_uint2(
        pack4(y[0], y[1], y[2], y[3]), pack4(y[4], y[5], y[6], y[7])
    );
#else
    (void)oo_f32; (void)part_ss; (void)norm_w; (void)z_bf16;
    (void)out_bf16; (void)out_xq; (void)out_xsc; (void)sigmoid_gate; (void)eps;
    __builtin_trap();
#endif
}

/*
 * Zero-barrier, zero-LDS 1-wave-per-row GDN gated RMSNorm + direct W128 INT8 quantizer.
 * Grid = dim3((sub_len + 7) / 8), Block = 256T (8 rows/WG, 100% coalesced 128B loads/stores).
 */
template <bool NT_IN = true>
__global__ void __launch_bounds__(256) q4_tp2_gdn_gnorm_quant_w128_1w_k(
    const float    *__restrict__ oo_f32,    /* [sub_len, 2048] FP32 MALL-hot */
    const float    *__restrict__ part_ss,   /* [sub_len, 16, 8] FP32 */
    const float    *__restrict__ norm_w,    /* [128] FP32 */
    const uint16_t *__restrict__ z_bf16,    /* [sub_len, 2048] BF16 */
    int8_t         *__restrict__ out_xq,    /* [sub_len, 2048] INT8 */
    float          *__restrict__ out_xsc,   /* [sub_len] FP32 per-row scale */
    uint32_t        sub_len,
    int             sigmoid_gate,
    float           eps
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::rocm;
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 8u + wave;
    if (r >= sub_len) return;
    const uint32_t half_w = lane >> 4u, d0 = (lane & 15u) * 8u;
    const float4 nw0 = *reinterpret_cast<const float4 *>(norm_w + d0);
    const float4 nw1 = *reinterpret_cast<const float4 *>(norm_w + d0 + 4u);
    const float nw_v[8] = { nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w };

    u32x4 bf_buf[8];
    float am = 0.0f;
#pragma unroll
    for (uint32_t h = 0u; h < 8u; ++h) {
        const uint32_t hv = half_w * 8u + h;
        const size_t rh = (size_t)r * 16u + hv;
        const size_t at = rh * 128u + d0;
        const float4 o0 = *reinterpret_cast<const float4 *>(oo_f32 + at);
        const float4 o1 = *reinterpret_cast<const float4 *>(oo_f32 + at + 4u);
        const float4 s0 = *reinterpret_cast<const float4 *>(part_ss + rh * 8u);
        const float4 s1 = *reinterpret_cast<const float4 *>(part_ss + rh * 8u + 4u);
        const float ss = (s0.x + s0.y) + (s0.z + s0.w) + (s1.x + s1.y) + (s1.z + s1.w);
        const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        const u32x4 *zp = reinterpret_cast<const u32x4 *>(z_bf16 + at);
        const u32x4 zraw = NT_IN ? __builtin_nontemporal_load(zp) : *zp;
        const f32x8 zv = wy_unpack8_act(zraw, 2);
        const float oo_v[8] = { o0.x, o0.y, o0.z, o0.w, o1.x, o1.y, o1.z, o1.w };
        f32x8 ov;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float g = wy_round_act(sigmoid_gate ? wy_sig2(zv[j]) : wy_silu2(zv[j]), 2);
            ov[j] = oo_v[j] * inv_rms * nw_v[j] * g;
        }
        const u32x4 bf = wy_pack8_act(ov, 2);
        bf_buf[h] = bf;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            am = fmaxf(am, fmaxf(fabsf(__uint_as_float(bf[i] << 16u)), fabsf(__uint_as_float(bf[i] & 0xFFFF0000u))));
        }
    }
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0xb1, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x4e, 0xf, 0xf, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 32));
    am = fmaxf(am, __shfl_xor(am, 8, 32));
    am = fmaxf(am, __shfl_xor(am, 16, 32));
    if (lane == 0u) out_xsc[r] = am * (1.0f / 127.0f);
    const float inv = (am > 1e-12f) ? (127.0f / am) : 0.0f;
    auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    };
#pragma unroll
    for (uint32_t h = 0u; h < 8u; ++h) {
        const u32x4 bf = bf_buf[h];
        const size_t at = ((size_t)r * 16u + (half_w * 8u + h)) * 128u + d0;
        *reinterpret_cast<uint2 *>(out_xq + at) = make_uint2(
            pack4(__uint_as_float(bf[0] << 16u), __uint_as_float(bf[0] & 0xFFFF0000u),
                  __uint_as_float(bf[1] << 16u), __uint_as_float(bf[1] & 0xFFFF0000u)),
            pack4(__uint_as_float(bf[2] << 16u), __uint_as_float(bf[2] & 0xFFFF0000u),
                  __uint_as_float(bf[3] << 16u), __uint_as_float(bf[3] & 0xFFFF0000u))
        );
    }
#else
    (void)oo_f32; (void)part_ss; (void)norm_w; (void)z_bf16;
    (void)out_xq; (void)out_xsc; (void)sub_len; (void)sigmoid_gate; (void)eps;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

#endif /* Q4_TP2_GDN_WY_DV32_HPP */
