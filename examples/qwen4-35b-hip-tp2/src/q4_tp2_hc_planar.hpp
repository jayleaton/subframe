/*
 * q4_tp2_hc_planar.hpp — Planar-H MALL-hot INT8 WMMA Sequence-Parallel Prefill HC kernels.
 * Included by q4_tp2_w10_hc_sp.hip. Keeps h_planar[4, half_M, 2176] hot in 64 MiB MALL by
 * eliminating x_norm/x_q HBM traffic and striping rows in 2048-row slices (35.6 MiB).
 */
#ifndef Q4_TP2_HC_PLANAR_HPP
#define Q4_TP2_HC_PLANAR_HPP

namespace {

static constexpr int Q4_TP2_HCP_RS = 2176; /* 2048 + 128 padding avoids MALL set aliasing */

static __device__ __forceinline__ void q4_hcp_load_peer_rs8(
    const uint16_t *__restrict__ local_recv_base, size_t slot_u16, uint32_t ep,
    size_t elem_off, float (&pv)[8]
) {
    const uint8_t *slot_u8 = reinterpret_cast<const uint8_t *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    const uint16_t *sc_u16 = reinterpret_cast<const uint16_t *>(slot_u8 + slot_u16);
    const float sc = bf16_to_float(sc_u16[elem_off >> 4u]);
    typedef uint32_t u32x2_nt __attribute__((ext_vector_type(2)));
    const u32x2_nt q2 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_nt *>(slot_u8 + elem_off));
    const int8_t *qb = reinterpret_cast<const int8_t *>(&q2);
#pragma unroll
    for (int j = 0; j < 8; ++j) pv[j] = (float)qb[j] * sc;
}

static __device__ __forceinline__ float q4_hcp_wave_sum(float v) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
#endif
    return v;
}

#if TF_DEVICE_WMMA_GFX12
static __device__ __forceinline__ float q4_hcp_fast_sig(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
static __device__ __forceinline__ float q4_hcp_fast_silu(float x) { return x * q4_hcp_fast_sig(x); }
static __device__ __forceinline__ int q4_hcp_i8_off128(int r, int u) { return r * 128 + ((u ^ (r & 15)) << 3); }
static __device__ __forceinline__ int q4_hcp_i8_off256(int r, int u) { return r * 256 + ((u ^ (r & 15)) << 3); }
static __device__ __forceinline__ float q4_hcp_max_xor16(float am) {
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0xb1, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x4e, 0xf, 0xf, true)));
    am = fmaxf(am, __shfl_xor(am, 4, 16));
    return fmaxf(am, __shfl_xor(am, 8, 16));
}
static __device__ __forceinline__ uint2 q4_hcp_quant8_128(const float (&v)[8], float &out_sc) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    am = q4_hcp_max_xor16(am);
    out_sc = (am > 0.f) ? (am * (1.f / 127.f)) : 0.f;
    const float inv = (am > 0.f) ? (127.f / am) : 0.f;
    return make_uint2(hc_sp_pack4(v[0], v[1], v[2], v[3], inv), hc_sp_pack4(v[4], v[5], v[6], v[7], inv));
}
static __device__ __forceinline__ void q4_hcp_unpack_bf16_norm8(tf_exl3::u32x4 hv, float4 n0, float4 n1, float (&v)[8]) {
    const float ns[8] = { n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float((hv[i] & 0xFFFFu) << 16u) * ns[2 * i];
        v[2 * i + 1] = __uint_as_float(hv[i] & 0xFFFF0000u)      * ns[2 * i + 1];
    }
}
static __device__ __forceinline__ void q4_hcp_deq_fma(float4 sa, float4 sb, float wsc, hc_i32x8 dv, hc_f32x8 &acc) {
    const float sc[8] = { sa.x * wsc, sa.y * wsc, sa.z * wsc, sa.w * wsc,
                          sb.x * wsc, sb.y * wsc, sb.z * wsc, sb.w * wsc };
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(sc[e], (float)dv[e], acc[e]);
}
#endif

/* One-time conversion when SP activates: interleaved h[half_M,4,2048] -> planar h_planar + rinv. */
__global__ void __launch_bounds__(256) q4_tp2_interleaved_to_planar_rinv_k(
    const uint16_t *__restrict__ h_in, uint16_t *__restrict__ h_planar,
    float *__restrict__ rinv, uint32_t half_M, long long h_ss, float eps
) {
    __shared__ float s_smem[8];
    const uint32_t s = blockIdx.x, r = blockIdx.y, tid = threadIdx.x, d0 = tid * 8u;
    if (r >= half_M) return;
    const uint4 rh = *reinterpret_cast<const uint4 *>(h_in + (size_t)(r * 4u + s) * 2048u + d0);
    *reinterpret_cast<uint4 *>(h_planar + (size_t)s * (size_t)h_ss + (size_t)r * Q4_TP2_HCP_RS + d0) = rh;
    const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const float v = bf16_to_float(hp[j]); sum = fmaf(v, v, sum); }
    sum = q4_hcp_wave_sum(sum);
    if ((tid & 31u) == 0u) s_smem[tid >> 5u] = sum;
    __syncthreads();
    if (tid == 0u) {
        const float tot = (s_smem[0] + s_smem[1] + s_smem[2] + s_smem[3])
                        + (s_smem[4] + s_smem[5] + s_smem[6] + s_smem[7]);
        rinv[(size_t)r * 4u + s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
}

/* Fused per-stripe INT8-g16 RS-reduce + in-place planar H inject + rinv[half_M, 4]. */
__global__ void __launch_bounds__(256) q4_tp2_rs_inject_planar_rinv_k(
    const float *__restrict__ local_my_half, const uint16_t *__restrict__ local_recv_base,
    const uint32_t *__restrict__ dev_epoch, size_t slot_u16, uint16_t *__restrict__ h_planar,
    const uint16_t *__restrict__ inj_sp, float *__restrict__ rinv,
    uint32_t rank, uint32_t m0, uint32_t m_count, long long h_ss, float eps
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float s_smem[4][8];
    const uint32_t loc_r = blockIdx.y, tid = threadIdx.x, d0 = tid * 8u;
    if (loc_r >= m_count) return;
    const uint32_t r = m0 + loc_r;
    const uint32_t ep = dev_epoch[0];
    typedef float f32x4_nt __attribute__((ext_vector_type(4)));
    const f32x4_nt *__restrict__ l_src = reinterpret_cast<const f32x4_nt *>(local_my_half + (size_t)r * 2048u);
    const f32x4_nt la = __builtin_nontemporal_load(l_src + tid * 2u);
    const f32x4_nt lb = __builtin_nontemporal_load(l_src + tid * 2u + 1u);
    const float lv[8] = { la[0], la[1], la[2], la[3], lb[0], lb[1], lb[2], lb[3] };
    float pv[8], br[8];
    q4_hcp_load_peer_rs8(local_recv_base, slot_u16, ep, (size_t)r * 2048u + d0, pv);
#pragma unroll
    for (int j = 0; j < 8; ++j) br[j] = round_k<2>((rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float inj = bf16_to_float(inj_sp[(size_t)r * 4u + s]);
        uint16_t *hp_row = h_planar + (size_t)s * (size_t)h_ss + (size_t)r * Q4_TP2_HCP_RS;
        const uint4 rh = *reinterpret_cast<const uint4 *>(hp_row + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        uint16_t ho[8];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = round_k<2>(bf16_to_float(hp[j]) + round_k<2>(br[j] * inj));
            ho[j] = float_to_bf16(v);
            sum = fmaf(v, v, sum);
        }
        *reinterpret_cast<uint4 *>(hp_row + d0) = *reinterpret_cast<const uint4 *>(ho);
        sum = q4_hcp_wave_sum(sum);
        if ((tid & 31u) == 0u) s_smem[s][tid >> 5u] = sum;
    }
    __syncthreads();
    if (tid < 4u) {
        const float tot = (s_smem[tid][0] + s_smem[tid][1] + s_smem[tid][2] + s_smem[tid][3])
                        + (s_smem[tid][4] + s_smem[tid][5] + s_smem[tid][6] + s_smem[tid][7]);
        rinv[(size_t)r * 4u + tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
#else
    (void)local_my_half; (void)local_recv_base; (void)dev_epoch; (void)slot_u16; (void)h_planar; (void)inj_sp; (void)rinv; (void)rank; (void)m0; (void)m_count; (void)h_ss; (void)eps; __builtin_trap();
#endif
}

/* Final 1-row shortcut on Rank 1: planar H[lr] + RS inject + RMSNorm -> interleaved x_out[1,4,2048]. */
__global__ void __launch_bounds__(256) q4_tp2_rs_inject_planar_1row_to_xnorm_k(
    const float *__restrict__ local_last_f32, const uint16_t *__restrict__ local_recv_base,
    const uint32_t *__restrict__ dev_epoch, size_t slot_u16, uint32_t lr,
    const uint16_t *__restrict__ h_planar, const uint16_t *__restrict__ inj_sp,
    const float *__restrict__ scale, uint16_t *__restrict__ x_out,
    uint32_t rank, long long h_ss, float eps
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float s_smem[8];
    const uint32_t s = blockIdx.x, tid = threadIdx.x, d0 = tid * 8u;
    const uint32_t ep = dev_epoch[0];
    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_last_f32);
    const float4 la = l_src[tid * 2u], lb = l_src[tid * 2u + 1u];
    const float lv[8] = { la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w };
    float pv[8];
    q4_hcp_load_peer_rs8(local_recv_base, slot_u16, ep, (size_t)lr * 2048u + d0, pv);

    const float inj = bf16_to_float(inj_sp[(size_t)lr * 4u + s]);
    const uint4 rh = *reinterpret_cast<const uint4 *>(
        h_planar + (size_t)s * (size_t)h_ss + (size_t)lr * Q4_TP2_HCP_RS + d0);
    const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
    const float4 sc0 = *reinterpret_cast<const float4 *>(scale + (size_t)s * 2048u + d0);
    const float4 sc1 = *reinterpret_cast<const float4 *>(scale + (size_t)s * 2048u + d0 + 4u);
    const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
    float vals[8], sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float br = round_k<2>((rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]));
        const float v = round_k<2>(bf16_to_float(hp[j]) + round_k<2>(br * inj));
        vals[j] = v;
        sum = fmaf(v, v, sum);
    }
    sum = q4_hcp_wave_sum(sum);
    if ((tid & 31u) == 0u) s_smem[tid >> 5u] = sum;
    __syncthreads();
    const float tot = (s_smem[0] + s_smem[1] + s_smem[2] + s_smem[3])
                    + (s_smem[4] + s_smem[5] + s_smem[6] + s_smem[7]);
    const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    uint16_t xo[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) xo[j] = float_to_bf16(round_k<2>((vals[j] * rinv) * sc[j]));
    *reinterpret_cast<uint4 *>(x_out + (size_t)s * 2048u + d0) = *reinterpret_cast<const uint4 *>(xo);
#else
    (void)local_last_f32; (void)local_recv_base; (void)dev_epoch; (void)slot_u16; (void)lr; (void)h_planar; (void)inj_sp; (void)scale; (void)x_out; (void)rank; (void)h_ss; (void)eps; __builtin_trap();
#endif
}

#if TF_DEVICE_WMMA_GFX12
#define Q4_HCP_LB256_8 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_HCP_LB256_8 __launch_bounds__(256)
#endif

/* Single-pass BM={16,32}, BN=256, BK=128 INT8 WMMA Planar HC down+gates (<=192 VGPRs, 0 spills). */
template <int BM_TILES>
__global__ void Q4_HCP_LB256_8 q4_tp2_hc_gates_i8_planar_k(
    const void *__restrict__ h_planar, const float *__restrict__ rinv,
    const float *__restrict__ hc_norm, const int8_t *__restrict__ dn_q, const float *__restrict__ dn_sc,
    int8_t *__restrict__ act_q, float *__restrict__ act_sc, void *__restrict__ inj_out,
    int m0, int m_count, int n_down, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int BM = BM_TILES * 16, STREAMS = 4, DIMS = 2048, LOW = 256, K = 8192, N_KB = 64;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int loc_m0 = static_cast<int>(blockIdx.y) * BM, g_m0 = m0 + loc_m0, R = min(BM, m_count - loc_m0);
    if (R <= 0) return;

    const int nt0 = wave * 2, nt1 = nt0 + 1, col0 = nt0 * 16, col1 = nt1 * 16;
    const bool do_inj = (n_down > LOW), has_inj = do_inj && (wave < BM_TILES);

    union HcDownSm {
        struct { int8_t xs[2][BM * 128]; int8_t inj[2][4 * 128]; float x_sc[2][BM]; } k;
        float epi[16][LOW + 4];
    };
    __shared__ __attribute__((aligned(16))) HcDownSm sm;
    __shared__ float s_rinv[BM][4];
    if (tid < BM * 4) s_rinv[tid >> 2][tid & 3] = rinv[(long long)(g_m0 + min(tid >> 2, R - 1)) * 4 + (tid & 3)];
    __syncthreads();

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int xr0 = tid >> 4, xc8 = tid & 15;
    const int r0_c = min(xr0, R - 1), r1_c = (BM_TILES == 2) ? min(xr0 + 16, R - 1) : 0;
    const int mr0 = g_m0 + r0_c, mr1 = g_m0 + r1_c;
    const uint16_t *h16 = static_cast<const uint16_t *>(h_planar);
    const u32x4 *dn_p0 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt0 * K * 16);
    const u32x4 *dn_p1 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt1 * K * 16);
    const int ir = tid >> 3, ik = (tid & 7) * 16;
    const bool load_inj = (do_inj && tid < 32);

    u32x4 hv0{}, hv1{}, iv{};
    int cur_kb = 0;

    auto fetch128 = [&](int kb) {
        const int s = kb >> 4, d_off = (kb & 15) * 128 + xc8 * 8;
        cur_kb = kb;
        const uint16_t *hs = h16 + (long long)s * h_ss + d_off;
        hv0 = *gl(reinterpret_cast<const u32x4 *>(hs + (long long)mr0 * Q4_TP2_HCP_RS));
        if constexpr (BM_TILES == 2) hv1 = *gl(reinterpret_cast<const u32x4 *>(hs + (long long)mr1 * Q4_TP2_HCP_RS));
        if (load_inj) iv = *gl(reinterpret_cast<const u32x4 *>(dn_q + (long long)(LOW + ir) * K + kb * 128 + ik));
    };
    auto stash128 = [&](int buf) {
        const int s = cur_kb >> 4, d_off = (cur_kb & 15) * 128 + xc8 * 8;
        const float *np = hc_norm + (long long)s * DIMS + d_off;
        const float4 nw0 = *gl(reinterpret_cast<const float4 *>(np));
        const float4 nw1 = *gl(reinterpret_cast<const float4 *>(np + 4));
        float v0[8], sc0 = 0.f;
        q4_hcp_unpack_bf16_norm8(hv0, nw0, nw1, v0);
        *reinterpret_cast<uint2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(xr0, xc8)]) = q4_hcp_quant8_128(v0, sc0);
        if (xc8 == 0) sm.k.x_sc[buf][xr0] = s_rinv[r0_c][s] * sc0;
        if constexpr (BM_TILES == 2) {
            float v1[8], sc1 = 0.f;
            q4_hcp_unpack_bf16_norm8(hv1, nw0, nw1, v1);
            *reinterpret_cast<uint2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(xr0 + 16, xc8)]) = q4_hcp_quant8_128(v1, sc1);
            if (xc8 == 0) sm.k.x_sc[buf][xr0 + 16] = s_rinv[r1_c][s] * sc1;
        }
        if (load_inj) *reinterpret_cast<u32x4 *>(&sm.k.inj[buf][ir * 128 + ik]) = iv;
    };

    hc_f32x8 acc0[BM_TILES], acc1[BM_TILES], inj_acc = hc_f32x8{};
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) { acc0[mt] = hc_f32x8{}; acc1[mt] = hc_f32x8{}; }

    auto compute128 = [&](int buf, int kb) {
        const int k32_base = kb * 4;
        hc_i32x8 d0[BM_TILES], d1[BM_TILES];
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) { d0[mt] = hc_i32x8{}; d1[mt] = hc_i32x8{}; }
#pragma unroll
        for (int c32 = 0; c32 < 4; ++c32) {
            const u32x4 w0 = *gl(dn_p0 + (k32_base + c32) * 32 + lane);
            const u32x4 w1 = *gl(dn_p1 + (k32_base + c32) * 32 + lane);
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int u = c32 * 4 + kk * 2 + wm_h;
                const hc_i32x2 wb0 = {(int)w0[2 * kk], (int)w0[2 * kk + 1]};
                const hc_i32x2 wb1 = {(int)w1[2 * kk], (int)w1[2 * kk + 1]};
                const hc_i32x2 xa0 = *reinterpret_cast<const hc_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(wm_m, u)]);
                d0[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d0[0], false);
                d1[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb1, d1[0], false);
                if constexpr (BM_TILES == 2) {
                    const hc_i32x2 xa1 = *reinterpret_cast<const hc_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(16 + wm_m, u)]);
                    d0[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb0, d0[1], false);
                    d1[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d1[1], false);
                }
            }
        }
        const float4 s0a = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][8 * wm_h]);
        const float4 s0b = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][8 * wm_h + 4]);
        const float wsc0 = dn_sc[(long long)(col0 + wm_c) * N_KB + kb];
        const float wsc1 = dn_sc[(long long)(col1 + wm_c) * N_KB + kb];
        q4_hcp_deq_fma(s0a, s0b, wsc0, d0[0], acc0[0]);
        q4_hcp_deq_fma(s0a, s0b, wsc1, d1[0], acc1[0]);
        float4 s1a{}, s1b{};
        if constexpr (BM_TILES == 2) {
            s1a = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][16 + 8 * wm_h]);
            s1b = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][16 + 8 * wm_h + 4]);
            q4_hcp_deq_fma(s1a, s1b, wsc0, d0[1], acc0[1]);
            q4_hcp_deq_fma(s1a, s1b, wsc1, d1[1], acc1[1]);
        }
        if (has_inj) {
            hc_i32x8 d_inj = hc_i32x8{};
            const int rm = (BM_TILES == 2 && wave == 1) ? (16 + wm_m) : wm_m;
#pragma clang loop unroll(disable)
            for (int c32 = 0; c32 < 4; ++c32) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int u = c32 * 4 + kk * 2 + wm_h;
                    const hc_i32x2 xai = *reinterpret_cast<const hc_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(rm, u)]);
                    const hc_i32x2 bi = (wm_c < STREAMS)
                        ? *reinterpret_cast<const hc_i32x2 *>(&sm.k.inj[buf][wm_c * 128 + u * 8])
                        : hc_i32x2{0, 0};
                    d_inj = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xai, true, bi, d_inj, false);
                }
            }
            if (wm_c < STREAMS) {
                const float isc = dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
                if (BM_TILES == 2 && wave == 1) q4_hcp_deq_fma(s1a, s1b, isc, d_inj, inj_acc);
                else                            q4_hcp_deq_fma(s0a, s0b, isc, d_inj, inj_acc);
            }
        }
    };

    fetch128(0); stash128(0); __syncthreads();
#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; ++kb) {
        const int cur = kb & 1, nxt = cur ^ 1;
        if (kb + 1 < N_KB) fetch128(kb + 1);
        compute128(cur, kb);
        if (kb + 1 < N_KB) { stash128(nxt); __syncthreads(); }
    }

#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        const int r_off = mt * 16;
        if (r_off >= R) break;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.epi[8 * wm_h + e][col0 + wm_c] = q4_hcp_fast_silu(acc0[mt][e] * 0.25f);
            sm.epi[8 * wm_h + e][col1 + wm_c] = q4_hcp_fast_silu(acc1[mt][e] * 0.25f);
        }
        __syncthreads();
        if (r_off + xr0 < R) {
            const long long lrow = loc_m0 + r_off + xr0;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float4 a4 = *reinterpret_cast<const float4 *>(&sm.epi[xr0][half * 128 + xc8 * 8]);
                const float4 b4 = *reinterpret_cast<const float4 *>(&sm.epi[xr0][half * 128 + xc8 * 8 + 4]);
                const float v[8] = { a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w };
                float sc = 0.f;
                *reinterpret_cast<uint2 *>(act_q + lrow * LOW + half * 128 + xc8 * 8) = q4_hcp_quant8_128(v, sc);
                if (xc8 == 0) act_sc[lrow * 2 + half] = sc;
            }
        }
    }
    if (has_inj && wm_c < STREAMS && inj_out != nullptr) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = wave * 16 + 8 * wm_h + e;
            if (r < R) {
                static_cast<uint16_t *>(inj_out)[(long long)(g_m0 + r) * STREAMS + wm_c] =
                    float_to_bf16(2.0f * q4_hcp_fast_sig(inj_acc[e] * 0.25f));
            }
        }
    }
#else
    (void)h_planar; (void)rinv; (void)hc_norm; (void)dn_q; (void)dn_sc; (void)act_q; (void)act_sc; (void)inj_out; (void)m0; (void)m_count; (void)n_down; (void)h_ss; __builtin_trap();
#endif
}

/* Persistent BM=64, BN=128 Planar INT8 WMMA HC mix + coalesced INT8-g16 BF16-scale AG (<=192 VGPRs, 0 spills). */
template <int NT_LOCAL>
__global__ void Q4_HCP_LB256_8 q4_tp2_hc_mix_ag_planar_k(
    const int8_t *__restrict__ act_q, const float *__restrict__ act_sc,
    const int8_t *__restrict__ up_q, const float *__restrict__ up_sc,
    const void *__restrict__ h_planar, const float *__restrict__ rinv, const float *__restrict__ hc_norm,
    uint16_t *__restrict__ local_mixed, uint16_t *__restrict__ peer_mixed,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    int m0, int m_count, uint32_t half_M, long long h_ss, uint32_t total_wgs, int is_last_stripe
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, N_KB = 2;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int bx = blockIdx.x, n_by = (m_count + 63) >> 6;
    const int q = bx >> 3, dp_loc = wave & 3, mh = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc, d0_w = bx * 128 + dp_loc * 32, r_base = mh * 32;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1, vj = lane & 7;

    __shared__ union {
        __attribute__((aligned(16))) int8_t act_s[64 * LOW];
        __attribute__((aligned(16))) uint16_t out_s[64][128];
    } sm;

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int loc_m0 = by * 64, g_m0 = m0 + loc_m0, R = min(64, m_count - loc_m0);
        for (int r = tid >> 5; r < R; r += 8) {
            const int a_u = tid & 31;
            *reinterpret_cast<uint2 *>(&sm.act_s[q4_hcp_i8_off256(r, a_u)]) =
                *gl(reinterpret_cast<const uint2 *>(act_q + (long long)(loc_m0 + r) * LOW + a_u * 8));
        }
        __syncthreads();

        const int xmask = by & 3;
        hc_f32x8 pair_a[2] = {hc_f32x8{}, hc_f32x8{}}, pair_b[2] = {hc_f32x8{}, hc_f32x8{}};
        const int mr0 = (r_base + wm_m < R) ? (r_base + wm_m) : 0;
        const int mr1 = (r_base + 16 + wm_m < R) ? (r_base + 16 + wm_m) : 0;
        const int rloc_tr0 = min(r_base + 8 * wm_h + vj, R - 1);
        const int rloc_tr1 = min(r_base + 16 + 8 * wm_h + vj, R - 1);

#pragma clang loop unroll(disable)
        for (int s_i = 0; s_i < STREAMS; ++s_i) {
            const int s = s_i ^ xmask;
            hc_f32x8 ga[2] = {hc_f32x8{}, hc_f32x8{}}, gb[2] = {hc_f32x8{}, hc_f32x8{}};
            const long long s_off = ((long long)s * 32 + d_pair) * 512;
#pragma clang loop unroll(disable)
            for (int kb = 0; kb < N_KB; ++kb) {
                hc_i32x8 da[2] = {hc_i32x8{}, hc_i32x8{}}, db[2] = {hc_i32x8{}, hc_i32x8{}};
                const int p0 = kb * 8;
                u32x4 u_cur = *gl(reinterpret_cast<const u32x4 *>(up_q + (((long long)q * 16 + p0) * 65536) + s_off) + lane);
#pragma unroll
                for (int pp = 0; pp < 8; ++pp) {
                    const int p = p0 + pp;
                    const u32x4 u = u_cur;
                    if (pp + 1 < 8)
                        u_cur = *gl(reinterpret_cast<const u32x4 *>(up_q + (((long long)q * 16 + p + 1) * 65536) + s_off) + lane);
                    const hc_i32x2 wa = {(int)u[0], (int)u[1]}, wb = {(int)u[2], (int)u[3]};
                    const hc_i32x2 xa0 = *reinterpret_cast<const hc_i32x2 *>(&sm.act_s[q4_hcp_i8_off256(mr0, p * 2 + wm_h)]);
                    const hc_i32x2 xa1 = *reinterpret_cast<const hc_i32x2 *>(&sm.act_s[q4_hcp_i8_off256(mr1, p * 2 + wm_h)]);
                    da[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wa, da[0], false);
                    db[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb, db[0], false);
                    da[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wa, da[1], false);
                    db[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb, db[1], false);
                }
                const float sc_a = up_sc[((long long)s * DIMS + d0_w + wm_c) * N_KB + kb];
                const float sc_b = up_sc[((long long)s * DIMS + d0_w + 16 + wm_c) * N_KB + kb];
                const float *asc_b = act_sc + (long long)(loc_m0 + r_base) * 2 + kb;
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rloc = r_base + mt * 16 + 8 * wm_h + e;
                        const float asc = (rloc < R) ? asc_b[(mt * 16 + 8 * wm_h + e) * 2] : 0.f;
                        ga[mt][e] = fmaf(sc_a * asc, (float)da[mt][e], ga[mt][e]);
                        gb[mt][e] = fmaf(sc_b * asc, (float)db[mt][e], gb[mt][e]);
                    }
                }
            }
            const float sc_na = hc_norm[(long long)s * DIMS + d0_w + wm_c];
            const float sc_nb = hc_norm[(long long)s * DIMS + d0_w + 16 + wm_c];
            const float *rv_b = rinv + (long long)(g_m0 + r_base) * 4 + s;
            const uint16_t *hs = static_cast<const uint16_t *>(h_planar) + (long long)s * h_ss + d0_w + 8 * cg;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint16_t *hr = hs + (long long)(g_m0 + (mt == 0 ? rloc_tr0 : rloc_tr1)) * Q4_TP2_HCP_RS;
                const q4_hc_sp_i16x8 xta = __builtin_amdgcn_global_load_tr_b128_v8i16(
                    (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)hr);
                const q4_hc_sp_i16x8 xtb = __builtin_amdgcn_global_load_tr_b128_v8i16(
                    (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)(hr + 16));
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = r_base + mt * 16 + 8 * wm_h + e;
                    const float rv = (rloc < R) ? rv_b[(mt * 16 + 8 * wm_h + e) * 4] : 0.f;
                    const float xa = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xta[e])) * rv) * sc_na;
                    const float xb = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb[e])) * rv) * sc_nb;
                    pair_a[mt][e] = fmaf(q4_hcp_fast_sig(ga[mt][e]), xa, pair_a[mt][e]);
                    pair_b[mt][e] = fmaf(q4_hcp_fast_sig(gb[mt][e]), xb, pair_b[mt][e]);
                }
            }
        }

        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r_base + mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    sm.out_s[r][dp_loc * 32 + wm_c]      = hc_fuse_to_u16<2>(pair_a[mt][e] * 0.25f);
                    sm.out_s[r][dp_loc * 32 + 16 + wm_c] = hc_fuse_to_u16<2>(pair_b[mt][e] * 0.25f);
                }
            }
        }
        __syncthreads();
        const int st_r0 = tid >> 4, st_c8 = (tid & 15) * 8;
        if (peer_mixed != nullptr) {
            uint8_t *__restrict__ p_u8 = reinterpret_cast<uint8_t *>(peer_mixed);
            uint16_t *__restrict__ p_sc = reinterpret_cast<uint16_t *>(p_u8 + (size_t)half_M * DIMS)
                                        + (size_t)bx * (size_t)half_M * 8u;
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out_s[rr][st_c8]);
                u32x4 *lm_dst = reinterpret_cast<u32x4 *>(local_mixed + (long long)(g_m0 + rr) * DIMS + bx * 128 + st_c8);
                if constexpr (NT_LOCAL) __builtin_nontemporal_store(v, lm_dst); else *lm_dst = v;
                const float f0 = __uint_as_float((v[0] & 0xFFFFu) << 16u), f1 = __uint_as_float(v[0] & 0xFFFF0000u);
                const float f2 = __uint_as_float((v[1] & 0xFFFFu) << 16u), f3 = __uint_as_float(v[1] & 0xFFFF0000u);
                const float f4 = __uint_as_float((v[2] & 0xFFFFu) << 16u), f5 = __uint_as_float(v[2] & 0xFFFF0000u);
                const float f6 = __uint_as_float((v[3] & 0xFFFFu) << 16u), f7 = __uint_as_float(v[3] & 0xFFFF0000u);
                float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
                am = fmaxf(am, __shfl_xor(am, 1, 32));
                const uint16_t sc_b = float_to_bf16(am * (1.0f / 127.0f) * 1.004f);
                const float sc_q = bf16_to_float(sc_b);
                const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
                const uint32_t q0 = hc_sp_pack4(f0, f1, f2, f3, inv), q1 = hc_sp_pack4(f4, f5, f6, f7, inv);
                const uint32_t q2 = __shfl_down(q0, 1, 32), q3 = __shfl_down(q1, 1, 32);
                if ((tid & 1) == 0) {
                    *reinterpret_cast<uint4 *>(p_u8 + (size_t)(g_m0 + rr) * DIMS + bx * 128 + st_c8) =
                        make_uint4(q0, q1, q2, q3);
                }
                const uint32_t s32 = (uint32_t)sc_b, p0 = s32 | (__shfl_down(s32, 2, 32) << 16u);
                const uint32_t p1 = __shfl_down(p0, 4, 32), p2 = __shfl_down(p0, 8, 32), p3 = __shfl_down(p1, 8, 32);
                if ((tid & 15) == 0) *reinterpret_cast<uint4 *>(p_sc + (size_t)(g_m0 + rr) * 8u) = make_uint4(p0, p1, p2, p3);
            }
        } else {
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out_s[rr][st_c8]);
                u32x4 *lm = reinterpret_cast<u32x4 *>(local_mixed + (long long)(g_m0 + rr) * DIMS + bx * 128 + st_c8);
                if constexpr (NT_LOCAL) __builtin_nontemporal_store(v, lm); else *lm = v;
            }
        }
        if (by + (int)gridDim.y < n_by) __syncthreads();
    }

    if (peer_mixed != nullptr && is_last_stripe) {
        __threadfence_system(); __syncthreads();
        if (tid == 0) {
            const uint32_t prev = __scoped_atomic_fetch_add(dev_block_done + 3u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == total_wgs - 1u) {
                __scoped_atomic_store_n(dev_block_done + 3u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 36u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
                __scoped_atomic_store_n(dev_epoch + 36u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(peer_flag + 48u, ep, __ATOMIC_RELEASE);
                while (__atomic_load_n(local_flag + 48u, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
            }
        }
    }
#else
    (void)act_q; (void)act_sc; (void)up_q; (void)up_sc; (void)h_planar; (void)rinv; (void)hc_norm; (void)local_mixed; (void)peer_mixed; (void)peer_flag; (void)local_flag; (void)dev_epoch; (void)dev_block_done; (void)m0; (void)m_count; (void)half_M; (void)h_ss; (void)total_wgs; (void)is_last_stripe; __builtin_trap();
#endif
}

static __device__ __forceinline__ void q4_hcp_deq8_to_bf16(uint16_t *dst, const uint8_t *src, float sc) {
    const uint2 q2 = *reinterpret_cast<const uint2 *>(src);
    const int8_t *qb = reinterpret_cast<const int8_t *>(&q2);
    uint16_t out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = float_to_bf16((float)qb[j] * sc);
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(out);
}

/* Race-free 2-pass MALL-hot INT8-g16 BF16-scale AG unpack into peer_buf[half_M, 2048]. */
__global__ void __launch_bounds__(256) q4_tp2_ag_unpack_hi_save_lo_k(
    uint16_t *__restrict__ peer_buf, uint8_t *__restrict__ ag_tmp, uint32_t half_M, uint32_t r_split
) {
    const uint32_t r = blockIdx.y, tid = threadIdx.x;
    if (r >= half_M) return;
    uint8_t *__restrict__ p_u8 = reinterpret_cast<uint8_t *>(peer_buf);
    const uint16_t *__restrict__ p_sc = reinterpret_cast<const uint16_t *>(p_u8 + (size_t)half_M * 2048u);
    if (r >= r_split) {
        const float sc = bf16_to_float(p_sc[(size_t)(tid >> 4u) * (size_t)half_M * 8u + (size_t)r * 8u + ((tid & 15u) >> 1u)]);
        q4_hcp_deq8_to_bf16(peer_buf + (size_t)r * 2048u + tid * 8u, p_u8 + (size_t)r * 2048u + tid * 8u, sc);
    } else if (tid < 128u) {
        *reinterpret_cast<uint4 *>(ag_tmp + (size_t)r * 2048u + tid * 16u) = *reinterpret_cast<const uint4 *>(p_u8 + (size_t)r * 2048u + tid * 16u);
    } else if (tid < 144u) {
        const uint32_t u = tid - 128u;
        uint16_t *__restrict__ tmp_sc = reinterpret_cast<uint16_t *>(ag_tmp + (size_t)r_split * 2048u);
        *reinterpret_cast<uint4 *>(tmp_sc + (size_t)r * 128u + u * 8u) = *reinterpret_cast<const uint4 *>(p_sc + (size_t)u * (size_t)half_M * 8u + (size_t)r * 8u);
    }
}

__global__ void __launch_bounds__(256) q4_tp2_ag_unpack_lo_k(
    uint16_t *__restrict__ peer_buf, const uint8_t *__restrict__ ag_tmp, uint32_t r_split
) {
    const uint32_t r = blockIdx.y, tid = threadIdx.x;
    if (r >= r_split) return;
    const uint16_t *__restrict__ tmp_sc = reinterpret_cast<const uint16_t *>(ag_tmp + (size_t)r_split * 2048u);
    q4_hcp_deq8_to_bf16(peer_buf + (size_t)r * 2048u + tid * 8u, ag_tmp + (size_t)r * 2048u + tid * 8u,
                        bf16_to_float(tmp_sc[(size_t)r * 128u + (tid >> 1u)]));
}

} /* anonymous namespace */
#endif /* Q4_TP2_HC_PLANAR_HPP */
