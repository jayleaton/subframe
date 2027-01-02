/*
 * q4_tp2_p13_pf_hc.hpp — Lossless Coalesced Planar HC Prefill Kernels for RDNA4 (gfx1201):
 *   1. 128B-coalesced exact-FP32 RS-reduce + in-place planar H inject + rinv (`q4_tp2_p13_rs_inject_planar_rinv_k`).
 *   2. Latency-overlapped native FP16 WMMA Planar HC mix + coalesced exact BF16 dual-write PCIe AG
 *      (`q4_tp2_p13_hc_mix_ag_planar_f16_k`).
 * Included by q4_tp2_w10_hc_sp.hip before q4_tp2_prefill_hc_pipe.hpp.
 */
#ifndef Q4_TP2_P13_PF_HC_HPP
#define Q4_TP2_P13_PF_HC_HPP

namespace {

static __device__ __forceinline__ void q4_p13_load_peer_rs4(
    const float *__restrict__ slot_f32, size_t elem_off, float (&pv)[4]
) {
    typedef float f32x4_nt __attribute__((ext_vector_type(4)));
    const f32x4_nt p = __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(slot_f32 + elem_off));
    pv[0] = p[0]; pv[1] = p[1]; pv[2] = p[2]; pv[3] = p[3];
}

/* Fused per-stripe exact FP32 RS-reduce + in-place planar H inject + rinv[half_M, 4], 100% 128B-coalesced. */
template <bool NT_LOCAL>
__global__ void __launch_bounds__(256) q4_tp2_p13_rs_inject_planar_rinv_k(
    const float *__restrict__ local_my_half, const uint16_t *__restrict__ local_recv_base,
    const uint32_t *__restrict__ dev_epoch, size_t slot_u16, uint16_t *__restrict__ h_planar,
    const uint16_t *__restrict__ inj_sp, float *__restrict__ rinv,
    uint32_t rank, uint32_t m0, uint32_t m_count, long long h_ss, float eps
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float s_smem[4][8];
    const uint32_t loc_r = blockIdx.y;
    if (loc_r >= m_count) return;
    const uint32_t r = m0 + loc_r;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d_a = wave * 256u + lane * 4u;
    const uint32_t d_b = d_a + 128u;
    const uint32_t ep = dev_epoch[0];

    typedef float f32x4_nt __attribute__((ext_vector_type(4)));
    const float *__restrict__ l_row = local_my_half + (size_t)r * 2048u;
    const f32x4_nt la = NT_LOCAL
        ? __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(l_row + d_a))
        : *reinterpret_cast<const f32x4_nt *>(l_row + d_a);
    const f32x4_nt lb = NT_LOCAL
        ? __builtin_nontemporal_load(reinterpret_cast<const f32x4_nt *>(l_row + d_b))
        : *reinterpret_cast<const f32x4_nt *>(l_row + d_b);

    const float *__restrict__ slot_f32 =
        reinterpret_cast<const float *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    const size_t row_off = (size_t)r * 2048u;
    float pva[4], pvb[4];
    q4_p13_load_peer_rs4(slot_f32, row_off + d_a, pva);
    q4_p13_load_peer_rs4(slot_f32, row_off + d_b, pvb);

    float bra[4], brb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        bra[j] = (rank == 0u) ? (la[j] + pva[j]) : (pva[j] + la[j]);
        brb[j] = (rank == 0u) ? (lb[j] + pvb[j]) : (pvb[j] + lb[j]);
    }

    const uint2 inj_raw = *reinterpret_cast<const uint2 *>(inj_sp + (size_t)r * 4u);
    const float inj_v[4] = {
        __uint_as_float((inj_raw.x & 0xFFFFu) << 16u),
        __uint_as_float(inj_raw.x & 0xFFFF0000u),
        __uint_as_float((inj_raw.y & 0xFFFFu) << 16u),
        __uint_as_float(inj_raw.y & 0xFFFF0000u),
    };

#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float inj = inj_v[s];
        uint16_t *hp_row = h_planar + (size_t)s * (size_t)h_ss + (size_t)r * Q4_TP2_HCP_RS;
        const uint2 rha = *reinterpret_cast<const uint2 *>(hp_row + d_a);
        const uint2 rhb = *reinterpret_cast<const uint2 *>(hp_row + d_b);
        const uint16_t *hpa = reinterpret_cast<const uint16_t *>(&rha);
        const uint16_t *hpb = reinterpret_cast<const uint16_t *>(&rhb);
        uint16_t hoa[4], hob[4];
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float va = fmaf(bra[j], inj, bf16_to_float(hpa[j]));
            hoa[j] = float_to_bf16(va);
            sum = fmaf(va, va, sum);
            const float vb = fmaf(brb[j], inj, bf16_to_float(hpb[j]));
            hob[j] = float_to_bf16(vb);
            sum = fmaf(vb, vb, sum);
        }
        *reinterpret_cast<uint2 *>(hp_row + d_a) = *reinterpret_cast<const uint2 *>(hoa);
        *reinterpret_cast<uint2 *>(hp_row + d_b) = *reinterpret_cast<const uint2 *>(hob);
        sum = q4_hcp_wave_sum(sum);
        if (lane == 0u) s_smem[s][wave] = sum;
    }
    __syncthreads();
    if (tid < 4u) {
        const float tot = (s_smem[tid][0] + s_smem[tid][1] + s_smem[tid][2] + s_smem[tid][3])
                        + (s_smem[tid][4] + s_smem[tid][5] + s_smem[tid][6] + s_smem[tid][7]);
        rinv[(size_t)r * 4u + tid] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
#else
    (void)local_my_half; (void)local_recv_base; (void)dev_epoch; (void)slot_u16; (void)h_planar;
    (void)inj_sp; (void)rinv; (void)rank; (void)m0; (void)m_count; (void)h_ss; (void)eps;
    __builtin_trap();
#endif
}

/* Latency-overlapped BM=64, BN=128 native FP16 WMMA Planar HC mix + coalesced exact BF16 PCIe AG. */
template <int NT_LOCAL>
__global__ void Q4_HCP_LB256_8 q4_tp2_p13_hc_mix_ag_planar_f16_k(
    const uint16_t *__restrict__ act_bf16, const uint16_t *__restrict__ up_f16,
    const void *__restrict__ h_planar, const float *__restrict__ rinv, const float *__restrict__ hc_norm,
    uint16_t *__restrict__ local_mixed, uint16_t *__restrict__ peer_mixed,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t *__restrict__ dev_block_done,
    int m0, int m_count, long long h_ss, uint32_t total_wgs, int is_last_stripe
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 5), lane = tid & 31;
    const int bx = blockIdx.x, n_by = (m_count + 63) >> 6;
    const int q = bx >> 3, dp_loc = wave & 3, mh = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc, d0_w = bx * 128 + dp_loc * 32, r_base = mh * 32;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const u32x4 *up_u4 = reinterpret_cast<const u32x4 *>(up_f16);

    __shared__ union {
        struct {
            __attribute__((aligned(16))) uint16_t act_h[64 * LOW];
            float rinv_s[64][4];
        } in;
        __attribute__((aligned(16))) uint16_t out_s[64][136];
    } sm;

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int loc_m0 = by * 64, g_m0 = m0 + loc_m0, R = min(64, m_count - loc_m0);
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(
                act_bf16 + (long long)(loc_m0 + r) * LOW + lane * 8));
            *reinterpret_cast<u32x4 *>(&sm.in.act_h[hc_swiz256_f16(r, lane)]) = hc_sp_bf16_u4_to_f16_u4(v);
        }
        sm.in.rinv_s[tid >> 2][tid & 3] =
            ((tid >> 2) < R) ? rinv[(long long)(g_m0 + (tid >> 2)) * 4 + (tid & 3)] : 0.f;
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
            const long long s_dp = (long long)s * 32 + d_pair;
            long long off0 = ((long long)(q * 16) * 128 + s_dp) * 64;
            u32x4 ua_pf = *gl(up_u4 + off0 + lane);
            u32x4 ub_pf = *gl(up_u4 + off0 + 32 + lane);
#pragma unroll 2
            for (int p = 0; p < 16; ++p) {
                const u32x4 ua = ua_pf, ub = ub_pf;
                if (p + 1 < 16) {
                    const long long offn = ((long long)(q * 16 + p + 1) * 128 + s_dp) * 64;
                    ua_pf = *gl(up_u4 + offn + lane);
                    ub_pf = *gl(up_u4 + offn + 32 + lane);
                }
                const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, ua);
                const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, ub);
                const int c8 = p * 2 + wm_h;
                const hc_f16x8 xa0 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.in.act_h[hc_swiz256_f16(mr0, c8)]));
                const hc_f16x8 xa1 = __builtin_bit_cast(hc_f16x8, *reinterpret_cast<const u32x4 *>(&sm.in.act_h[hc_swiz256_f16(mr1, c8)]));
                ga[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wa, ga[0]);
                gb[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb, gb[0]);
                ga[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wa, ga[1]);
                gb[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb, gb[1]);
            }
            /* Issue all 4 transposed h_planar loads up front, overlapping with exact sigmoid(round_k<2>). */
            const uint16_t *hs = static_cast<const uint16_t *>(h_planar) + (long long)s * h_ss + d0_w + 8 * cg;
            const uint16_t *hr0 = hs + (long long)(g_m0 + rloc_tr0) * Q4_TP2_HCP_RS;
            const uint16_t *hr1 = hs + (long long)(g_m0 + rloc_tr1) * Q4_TP2_HCP_RS;
            const q4_hc_sp_i16x8 xta0 = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)hr0);
            const q4_hc_sp_i16x8 xtb0 = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)(hr0 + 16));
            const q4_hc_sp_i16x8 xta1 = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)hr1);
            const q4_hc_sp_i16x8 xtb1 = __builtin_amdgcn_global_load_tr_b128_v8i16(
                (__attribute__((address_space(1))) q4_hc_sp_i16x8 *)(uintptr_t)(hr1 + 16));

            const float sc_na = hc_norm[(long long)s * DIMS + d0_w + wm_c];
            const float sc_nb = hc_norm[(long long)s * DIMS + d0_w + 16 + wm_c];
            float sa0[8], sb0[8], sa1[8], sb1[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sa0[e] = sigmoid(ga[0][e]);
                sb0[e] = sigmoid(gb[0][e]);
                sa1[e] = sigmoid(ga[1][e]);
                sb1[e] = sigmoid(gb[1][e]);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float rv0 = sm.in.rinv_s[r_base + 8 * wm_h + e][s];
                const float rv1 = sm.in.rinv_s[r_base + 16 + 8 * wm_h + e][s];
                const float xa0v = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xta0[e])) * rv0) * sc_na;
                const float xb0v = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb0[e])) * rv0) * sc_nb;
                const float xa1v = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xta1[e])) * rv1) * sc_na;
                const float xb1v = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb1[e])) * rv1) * sc_nb;
                pair_a[0][e] = fmaf(sa0[e], xa0v, pair_a[0][e]);
                pair_b[0][e] = fmaf(sb0[e], xb0v, pair_b[0][e]);
                pair_a[1][e] = fmaf(sa1[e], xa1v, pair_a[1][e]);
                pair_b[1][e] = fmaf(sb1[e], xb1v, pair_b[1][e]);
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
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out_s[rr][st_c8]);
                const size_t out_off = (size_t)(g_m0 + rr) * DIMS + (size_t)bx * 128u + (size_t)st_c8;
                u32x4 *lm_dst = reinterpret_cast<u32x4 *>(local_mixed + out_off);
                if constexpr (NT_LOCAL) __builtin_nontemporal_store(v, lm_dst); else *lm_dst = v;
                *reinterpret_cast<u32x4 *>(peer_mixed + out_off) = v;
            }
        } else {
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out_s[rr][st_c8]);
                u32x4 *lm = reinterpret_cast<u32x4 *>(local_mixed + (size_t)(g_m0 + rr) * DIMS + (size_t)bx * 128u + (size_t)st_c8);
                if constexpr (NT_LOCAL) __builtin_nontemporal_store(v, lm); else *lm = v;
            }
        }
        if (by + (int)gridDim.y < n_by) __syncthreads();
    }

    if (peer_mixed != nullptr) {
        __threadfence_system();
        if (is_last_stripe) {
            __syncthreads();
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
    }
#else
    (void)act_bf16; (void)up_f16; (void)h_planar; (void)rinv; (void)hc_norm;
    (void)local_mixed; (void)peer_mixed; (void)peer_flag; (void)local_flag; (void)dev_epoch; (void)dev_block_done;
    (void)m0; (void)m_count; (void)h_ss; (void)total_wgs; (void)is_last_stripe;
    __builtin_trap();
#endif
}

} /* anonymous namespace */
#endif /* Q4_TP2_P13_PF_HC_HPP */
