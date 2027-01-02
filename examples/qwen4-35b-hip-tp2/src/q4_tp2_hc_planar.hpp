/*
 * q4_tp2_hc_planar.hpp — Lossless Planar-H MALL-hot FP16 WMMA Sequence-Parallel Prefill HC kernels.
 * Included by q4_tp2_w10_hc_sp.hip. Keeps h_planar[4, half_M, 2176] hot in 64 MiB MALL with
 * exact FP32 RS peer reads, native FP16 WMMA down+gates, and exact BF16 rounding.
 */
#ifndef Q4_TP2_HC_PLANAR_HPP
#define Q4_TP2_HC_PLANAR_HPP

namespace {

static constexpr int Q4_TP2_HCP_RS = 2176; /* 2048 + 128 padding avoids MALL set aliasing */

static __device__ __forceinline__ void q4_hcp_load_peer_rs8(
    const uint16_t *__restrict__ local_recv_base, size_t slot_u16, uint32_t ep,
    size_t elem_off, float (&pv)[8]
) {
    const float *slot_f32 = reinterpret_cast<const float *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    typedef float f32x4_nt __attribute__((ext_vector_type(4)));
    const f32x4_nt p0 = __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(slot_f32 + elem_off));
    const f32x4_nt p1 = __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(slot_f32 + elem_off + 4u));
    pv[0] = p0[0]; pv[1] = p0[1]; pv[2] = p0[2]; pv[3] = p0[3];
    pv[4] = p1[0]; pv[5] = p1[1]; pv[6] = p1[2]; pv[7] = p1[3];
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
static __device__ __forceinline__ tf_exl3::u32x4 q4_hcp_norm_bf16_to_f16_u4(
    tf_exl3::u32x4 hv, float4 n0, float4 n1, float rinv_v
) {
    const float ns[8] = { n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w };
    tf_exl3::u32x4 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0 = (__uint_as_float((hv[i] & 0xFFFFu) << 16u) * rinv_v) * ns[2 * i];
        const float f1 = (__uint_as_float(hv[i] & 0xFFFF0000u)      * rinv_v) * ns[2 * i + 1];
        const __half2 h2 = __floats2half2_rn(f0, f1);
        out[i] = *reinterpret_cast<const uint32_t *>(&h2);
    }
    return out;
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
    if (tid == 0u) rinv[(size_t)r * 4u + s] = rsqrtf(((s_smem[0] + s_smem[1] + s_smem[2] + s_smem[3]) + (s_smem[4] + s_smem[5] + s_smem[6] + s_smem[7])) * (1.0f / 2048.0f) + eps);
}

/* Final 1-row shortcut on Rank 1: planar H[lr] + exact FP32 RS inject + RMSNorm -> interleaved x_out[1,4,2048]. */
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
        const float br = (rank == 0u) ? (lv[j] + pv[j]) : (pv[j] + lv[j]);
        const float v = fmaf(br, inj, bf16_to_float(hp[j]));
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
    for (int j = 0; j < 8; ++j) xo[j] = float_to_bf16((vals[j] * rinv) * sc[j]);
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

/*
 * Single-pass BM={16,32}, BN=256, BK=64 native FP16 WMMA Planar HC down+gates
 * with balanced split-K inject across waves (<= 9.5 KiB LDS, 0 spills, exact BF16 act/inj).
 */
template <int BM_TILES>
__global__ void Q4_HCP_LB256_8 q4_tp2_hc_gates_f16_planar_k(
    const void *__restrict__ h_planar, const float *__restrict__ rinv,
    const float *__restrict__ hc_norm, const uint16_t *__restrict__ dn_f16,
    uint16_t *__restrict__ act_bf16, void *__restrict__ inj_out,
    int m0, int m_count, int n_down, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int BM = BM_TILES * 16, STREAMS = 4, DIMS = 2048, LOW = 256, K = 8192, N_STEPS = 128;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int loc_m0 = static_cast<int>(blockIdx.y) * BM, g_m0 = m0 + loc_m0, R = min(BM, m_count - loc_m0);
    if (R <= 0) return;

    const int nt0 = wave * 2, nt1 = nt0 + 1, col0 = nt0 * 16, col1 = nt1 * 16;
    const bool do_inj = (n_down > LOW);
    const int inj_mt = (BM_TILES == 2) ? (wave >> 2) : 0;
    const int inj_kk = wave & 3;
    const bool has_inj = do_inj && (BM_TILES == 2 || wave < 4);

    union HcDownF16Sm {
        struct { uint16_t xs[2][BM * 64]; uint16_t inj[2][4 * 64]; } k;
        float inj_red[16][32];
    };
    __shared__ __attribute__((aligned(16))) HcDownF16Sm sm;
    __shared__ float s_rinv[BM][4];
    if (tid < BM * 4) s_rinv[tid >> 2][tid & 3] = rinv[(long long)(g_m0 + min(tid >> 2, R - 1)) * 4 + (tid & 3)];
    __syncthreads();

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int xr0 = tid >> 3, xc8 = tid & 7;
    const bool load_x = (xr0 < BM);
    const int r_c = load_x ? min(xr0, R - 1) : 0;
    const int mr0 = g_m0 + r_c;
    const uint16_t *h16 = static_cast<const uint16_t *>(h_planar);
    const u32x4 *dn_p0 = reinterpret_cast<const u32x4 *>(dn_f16) + (long long)nt0 * 512 * 32;
    const u32x4 *dn_p1 = reinterpret_cast<const u32x4 *>(dn_f16) + (long long)nt1 * 512 * 32;
    const int ir = tid >> 3, ic8 = tid & 7;
    const bool load_inj = (do_inj && tid < 32);

    u32x4 hv0{}, iv{};
    int cur_step = 0;

    auto fetch64 = [&](int step) {
        const int s = step >> 5, d_off = (step & 31) * 64 + xc8 * 8;
        cur_step = step;
        if (load_x) {
            const uint16_t *hs = h16 + (long long)s * h_ss + (long long)mr0 * Q4_TP2_HCP_RS + d_off;
            hv0 = *gl(reinterpret_cast<const u32x4 *>(hs));
        }
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(dn_f16 + (long long)(LOW + ir) * K + step * 64 + ic8 * 8));
        }
    };
    auto stash64 = [&](int buf) {
        if (load_x) {
            const int s = cur_step >> 5, d_off = (cur_step & 31) * 64 + xc8 * 8;
            const float *np = hc_norm + (long long)s * DIMS + d_off;
            const float4 nw0 = *gl(reinterpret_cast<const float4 *>(np));
            const float4 nw1 = *gl(reinterpret_cast<const float4 *>(np + 4));
            *reinterpret_cast<u32x4 *>(&sm.k.xs[buf][hc_swiz64_f16(xr0, xc8)]) =
                q4_hcp_norm_bf16_to_f16_u4(hv0, nw0, nw1, s_rinv[r_c][s]);
        }
        if (load_inj) *reinterpret_cast<u32x4 *>(&sm.k.inj[buf][ir * 64 + ic8 * 8]) = iv;
    };

    hc_f32x8 acc0[BM_TILES], acc1[BM_TILES], inj_acc = hc_f32x8{};
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) { acc0[mt] = hc_f32x8{}; acc1[mt] = hc_f32x8{}; }
    u32x4 w0_cur = *gl(dn_p0 + lane), w1_cur = *gl(dn_p1 + lane);

    auto compute64 = [&](int buf, int step) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const u32x4 w0 = w0_cur, w1 = w1_cur;
            const int nxt_k16 = step * 4 + kk + 1;
            if (nxt_k16 < 512) {
                w0_cur = *gl(dn_p0 + (long long)nxt_k16 * 32 + lane);
                w1_cur = *gl(dn_p1 + (long long)nxt_k16 * 32 + lane);
            }
            const hc_f16x8 wb0 = __builtin_bit_cast(hc_f16x8, w0);
            const hc_f16x8 wb1 = __builtin_bit_cast(hc_f16x8, w1);
            const int c8 = kk * 2 + wm_h;
            const hc_f16x8 xa0 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.k.xs[buf][hc_swiz64_f16(wm_m, c8)]));
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb0, acc0[0]);
            acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb1, acc1[0]);
            if constexpr (BM_TILES == 2) {
                const hc_f16x8 xa1 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.k.xs[buf][hc_swiz64_f16(16 + wm_m, c8)]));
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb0, acc0[1]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb1, acc1[1]);
                if (has_inj && kk == inj_kk) {
                    const hc_f16x8 bi = (wm_c < STREAMS)
                        ? __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.k.inj[buf][wm_c * 64 + c8 * 8]))
                        : hc_f16x8{};
                    inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(inj_mt ? xa1 : xa0, bi, inj_acc);
                }
            } else {
                if (has_inj && kk == inj_kk) {
                    const hc_f16x8 bi = (wm_c < STREAMS)
                        ? __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.k.inj[buf][wm_c * 64 + c8 * 8]))
                        : hc_f16x8{};
                    inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, bi, inj_acc);
                }
            }
        }
    };

    fetch64(0); stash64(0); __syncthreads();
#pragma clang loop unroll(disable)
    for (int step = 0; step < N_STEPS; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < N_STEPS) fetch64(step + 1);
        compute64(cur, step);
        if (step + 1 < N_STEPS) { stash64(nxt); __syncthreads(); }
    }

#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = mt * 16 + 8 * wm_h + e;
            const uint32_t b0 = (uint32_t)float_to_bf16(silu(acc0[mt][e] * 0.25f));
            const uint32_t b0_hi = __shfl_xor(b0, 1, 32);
            const uint32_t b1 = (uint32_t)float_to_bf16(silu(acc1[mt][e] * 0.25f));
            const uint32_t b1_hi = __shfl_xor(b1, 1, 32);
            if ((wm_c & 1) == 0 && r < R) {
                const long long lrow = loc_m0 + r;
                *reinterpret_cast<uint32_t *>(act_bf16 + lrow * LOW + col0 + wm_c) = b0 | (b0_hi << 16u);
                *reinterpret_cast<uint32_t *>(act_bf16 + lrow * LOW + col1 + wm_c) = b1 | (b1_hi << 16u);
            }
        }
    }
    if (do_inj && inj_out != nullptr) {
        __syncthreads();
        if (has_inj && wm_c < STREAMS) {
#pragma unroll
            for (int e = 0; e < 8; ++e) sm.inj_red[8 * wm_h + e][wave * 4 + wm_c] = inj_acc[e];
        }
        __syncthreads();
        if (tid < BM * 4) {
            const int r = tid >> 2, c = tid & 3;
            if (r < R) {
                const int w0 = (BM_TILES == 2) ? ((r >> 4) * 4) : 0;
                const int rloc = r & 15;
                const float sum = (sm.inj_red[rloc][(w0 + 0) * 4 + c] + sm.inj_red[rloc][(w0 + 1) * 4 + c])
                                + (sm.inj_red[rloc][(w0 + 2) * 4 + c] + sm.inj_red[rloc][(w0 + 3) * 4 + c]);
                const float v_out = sum * 0.25f;
                static_cast<uint16_t *>(inj_out)[(long long)(g_m0 + r) * STREAMS + c] =
                    float_to_bf16(2.0f * sigmoid(v_out));
            }
        }
    }
#else
    (void)h_planar; (void)rinv; (void)hc_norm; (void)dn_f16; (void)act_bf16; (void)inj_out; (void)m0; (void)m_count; (void)n_down; (void)h_ss; __builtin_trap();
#endif
}

} /* anonymous namespace */
#endif /* Q4_TP2_HC_PLANAR_HPP */
