/*
 * q4_tp2_p13_pf_hc.hpp — Pass-13 Coalesced Planar HC Prefill Kernels for RDNA4 (gfx1201):
 *   1. 128B-coalesced RS-reduce + in-place planar H inject + rinv (`q4_tp2_p13_rs_inject_planar_rinv_k`):
 *      eliminates stride-32B NT half-cache-line read amplification on local_my_half (2x fewer HBM reads)
 *      and hits 64 MiB MALL when NT_LOCAL=false (M<=2048).
 *   2. Latency-overlapped Planar HC mix + coalesced 128B p_sc PCIe AllGather (`q4_tp2_p13_hc_mix_ag_planar_k`):
 *      caches rinv[64][4] in LDS, overlaps all 4 global_load_tr_b128_v8i16 loads behind 32 fast_sig ops,
 *      pads out_s[64][136] (zero bank conflicts), and coalesces p_sc into 128B PCIe bursts.
 * Included by q4_tp2_w10_hc_sp.hip before q4_tp2_prefill_hc_pipe.hpp.
 */
#ifndef Q4_TP2_P13_PF_HC_HPP
#define Q4_TP2_P13_PF_HC_HPP

namespace {

static __device__ __forceinline__ void q4_p13_load_peer_rs4(
    const uint8_t *__restrict__ slot_u8, const uint16_t *__restrict__ sc_u16,
    size_t elem_off, float (&pv)[4]
) {
    const float sc = bf16_to_float(sc_u16[elem_off >> 4u]);
    const uint32_t q = __builtin_nontemporal_load(reinterpret_cast<const uint32_t *>(slot_u8 + elem_off));
    const int8_t *qb = reinterpret_cast<const int8_t *>(&q);
#pragma unroll
    for (int j = 0; j < 4; ++j) pv[j] = (float)qb[j] * sc;
}

/* Fused per-stripe INT8-g16 RS-reduce + in-place planar H inject + rinv[half_M, 4], 100% 128B-coalesced. */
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

    const uint8_t *__restrict__ slot_u8 =
        reinterpret_cast<const uint8_t *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    const uint16_t *__restrict__ sc_u16 = reinterpret_cast<const uint16_t *>(slot_u8 + slot_u16);
    const size_t row_off = (size_t)r * 2048u;
    float pva[4], pvb[4];
    q4_p13_load_peer_rs4(slot_u8, sc_u16, row_off + d_a, pva);
    q4_p13_load_peer_rs4(slot_u8, sc_u16, row_off + d_b, pvb);

    float bra[4], brb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        bra[j] = round_k<2>((rank == 0u) ? (la[j] + pva[j]) : (pva[j] + la[j]));
        brb[j] = round_k<2>((rank == 0u) ? (lb[j] + pvb[j]) : (pvb[j] + lb[j]));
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
            const float va = round_k<2>(bf16_to_float(hpa[j]) + round_k<2>(bra[j] * inj));
            hoa[j] = float_to_bf16(va);
            sum = fmaf(va, va, sum);
            const float vb = round_k<2>(bf16_to_float(hpb[j]) + round_k<2>(brb[j] * inj));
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

/* Latency-overlapped BM=64, BN=128 Planar HC mix + 128B-coalesced p_sc PCIe AG (<=192 VGPRs, 0 spills). */
template <int NT_LOCAL>
__global__ void Q4_HCP_LB256_8 q4_tp2_p13_hc_mix_ag_planar_k(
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
        struct {
            __attribute__((aligned(16))) int8_t act_s[64 * LOW];
            float rinv_s[64][4];
        } in;
        struct {
            __attribute__((aligned(16))) uint16_t out_s[64][136];
            __attribute__((aligned(16))) uint4 p_sc_s[64];
        } out;
    } sm;

    for (int by = (int)blockIdx.y; by < n_by; by += (int)gridDim.y) {
        const int loc_m0 = by * 64, g_m0 = m0 + loc_m0, R = min(64, m_count - loc_m0);
        for (int r = tid >> 5; r < R; r += 8) {
            const int a_u = tid & 31;
            *reinterpret_cast<uint2 *>(&sm.in.act_s[q4_hcp_i8_off256(r, a_u)]) =
                *gl(reinterpret_cast<const uint2 *>(act_q + (long long)(loc_m0 + r) * LOW + a_u * 8));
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
                    const hc_i32x2 xa0 = *reinterpret_cast<const hc_i32x2 *>(&sm.in.act_s[q4_hcp_i8_off256(mr0, p * 2 + wm_h)]);
                    const hc_i32x2 xa1 = *reinterpret_cast<const hc_i32x2 *>(&sm.in.act_s[q4_hcp_i8_off256(mr1, p * 2 + wm_h)]);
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
            /* Issue all 4 transposed h_planar loads up front, then overlap with 32 fast_sig + LDS rinv reads! */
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
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float rv0 = sm.in.rinv_s[r_base + 8 * wm_h + e][s];
                const float rv1 = sm.in.rinv_s[r_base + 16 + 8 * wm_h + e][s];
                ga[0][e] = q4_hcp_fast_sig(ga[0][e]) * (rv0 * sc_na);
                gb[0][e] = q4_hcp_fast_sig(gb[0][e]) * (rv0 * sc_nb);
                ga[1][e] = q4_hcp_fast_sig(ga[1][e]) * (rv1 * sc_na);
                gb[1][e] = q4_hcp_fast_sig(gb[1][e]) * (rv1 * sc_nb);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                pair_a[0][e] = fmaf(ga[0][e], hc_fuse_from_u16<2>(static_cast<uint16_t>(xta0[e])), pair_a[0][e]);
                pair_b[0][e] = fmaf(gb[0][e], hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb0[e])), pair_b[0][e]);
                pair_a[1][e] = fmaf(ga[1][e], hc_fuse_from_u16<2>(static_cast<uint16_t>(xta1[e])), pair_a[1][e]);
                pair_b[1][e] = fmaf(gb[1][e], hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb1[e])), pair_b[1][e]);
            }
        }

        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r_base + mt * 16 + 8 * wm_h + e;
                if (r < R) {
                    sm.out.out_s[r][dp_loc * 32 + wm_c]      = hc_fuse_to_u16<2>(pair_a[mt][e] * 0.25f);
                    sm.out.out_s[r][dp_loc * 32 + 16 + wm_c] = hc_fuse_to_u16<2>(pair_b[mt][e] * 0.25f);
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
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out.out_s[rr][st_c8]);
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
                if ((tid & 15) == 0) sm.out.p_sc_s[rr] = make_uint4(p0, p1, p2, p3);
            }
            __syncthreads();
            if (tid < R) {
                *reinterpret_cast<uint4 *>(p_sc + (size_t)(g_m0 + tid) * 8u) = sm.out.p_sc_s[tid];
            }
        } else {
#pragma unroll
            for (int rr = st_r0; rr < R; rr += 16) {
                const u32x4 v = *reinterpret_cast<const u32x4 *>(&sm.out.out_s[rr][st_c8]);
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
    (void)act_q; (void)act_sc; (void)up_q; (void)up_sc; (void)h_planar; (void)rinv; (void)hc_norm;
    (void)local_mixed; (void)peer_mixed; (void)peer_flag; (void)local_flag; (void)dev_epoch; (void)dev_block_done;
    (void)m0; (void)m_count; (void)half_M; (void)h_ss; (void)total_wgs; (void)is_last_stripe;
    __builtin_trap();
#endif
}

/* Split-K balanced-wave Planar HC down+gates (4x fewer inj WMMAs at BM=32, 8x fewer + 12w/EU at BM=16). */
template <int BM_TILES>
static __device__ __forceinline__ void q4_tp2_p13_hc_gates_i8_planar_body(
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
    const bool do_inj = (n_down > LOW);
    const int inj_mt  = (BM_TILES == 2) ? (wave >> 2) : 0;
    const int inj_c32 = (BM_TILES == 2) ? (wave & 3)  : (wave >> 1);
    const int inj_kk  = (BM_TILES == 1) ? (wave & 1)  : -1;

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
    u32x4 w0_cur = *gl(dn_p0 + lane), w1_cur = *gl(dn_p1 + lane);

    auto compute128 = [&](int buf, int kb) {
        const int k32_base = kb * 4;
        hc_i32x8 d0[BM_TILES], d1[BM_TILES], d_inj = hc_i32x8{};
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) { d0[mt] = hc_i32x8{}; d1[mt] = hc_i32x8{}; }
#pragma unroll
        for (int c32 = 0; c32 < 4; ++c32) {
            const u32x4 w0 = w0_cur, w1 = w1_cur;
            const int nxt_k32 = k32_base + c32 + 1;
            if (nxt_k32 < N_KB * 4) {
                w0_cur = *gl(dn_p0 + nxt_k32 * 32 + lane);
                w1_cur = *gl(dn_p1 + nxt_k32 * 32 + lane);
            }
            const bool inj_here = do_inj && (c32 == inj_c32);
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
                    if (inj_here) {
                        const hc_i32x2 bi = (wm_c < STREAMS)
                            ? *reinterpret_cast<const hc_i32x2 *>(&sm.k.inj[buf][wm_c * 128 + u * 8])
                            : hc_i32x2{0, 0};
                        d_inj = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, (inj_mt == 0) ? xa0 : xa1, true, bi, d_inj, false);
                    }
                } else {
                    if (inj_here && kk == inj_kk) {
                        const hc_i32x2 bi = (wm_c < STREAMS)
                            ? *reinterpret_cast<const hc_i32x2 *>(&sm.k.inj[buf][wm_c * 128 + u * 8])
                            : hc_i32x2{0, 0};
                        d_inj = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, bi, d_inj, false);
                    }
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
        if (do_inj && wm_c < STREAMS) {
            const float isc = dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
            if constexpr (BM_TILES == 2) {
                if (inj_mt == 1) q4_hcp_deq_fma(s1a, s1b, isc, d_inj, inj_acc);
                else             q4_hcp_deq_fma(s0a, s0b, isc, d_inj, inj_acc);
            } else {
                q4_hcp_deq_fma(s0a, s0b, isc, d_inj, inj_acc);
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
    if (do_inj && inj_out != nullptr) {
        __syncthreads();
        if (wm_c < STREAMS) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                sm.epi[8 * wm_h + e][wave * 4 + wm_c] = inj_acc[e];
            }
        }
        __syncthreads();
        if (tid < BM * 4) {
            const int r = tid >> 2, c = tid & 3;
            if (r < R) {
                float sum;
                if constexpr (BM_TILES == 2) {
                    const int w0 = (r >> 4) * 4, rloc = r & 15;
                    sum = (sm.epi[rloc][(w0 + 0) * 4 + c] + sm.epi[rloc][(w0 + 1) * 4 + c])
                        + (sm.epi[rloc][(w0 + 2) * 4 + c] + sm.epi[rloc][(w0 + 3) * 4 + c]);
                } else {
                    sum = ((sm.epi[r][0 * 4 + c] + sm.epi[r][1 * 4 + c])
                         + (sm.epi[r][2 * 4 + c] + sm.epi[r][3 * 4 + c]))
                        + ((sm.epi[r][4 * 4 + c] + sm.epi[r][5 * 4 + c])
                         + (sm.epi[r][6 * 4 + c] + sm.epi[r][7 * 4 + c]));
                }
                static_cast<uint16_t *>(inj_out)[(long long)(g_m0 + r) * STREAMS + c] =
                    float_to_bf16(2.0f * q4_hcp_fast_sig(sum * 0.25f));
            }
        }
    }
#else
    (void)h_planar; (void)rinv; (void)hc_norm; (void)dn_q; (void)dn_sc;
    (void)act_q; (void)act_sc; (void)inj_out; (void)m0; (void)m_count; (void)n_down; (void)h_ss;
    __builtin_trap();
#endif
}

__global__ void Q4_HCP_LB256_8 q4_tp2_p13_hc_gates_i8_planar_bm32_k(
    const void *__restrict__ h_planar, const float *__restrict__ rinv,
    const float *__restrict__ hc_norm, const int8_t *__restrict__ dn_q, const float *__restrict__ dn_sc,
    int8_t *__restrict__ act_q, float *__restrict__ act_sc, void *__restrict__ inj_out,
    int m0, int m_count, int n_down, long long h_ss
) {
    q4_tp2_p13_hc_gates_i8_planar_body<2>(
        h_planar, rinv, hc_norm, dn_q, dn_sc, act_q, act_sc, inj_out, m0, m_count, n_down, h_ss);
}

} /* anonymous namespace */
#endif /* Q4_TP2_P13_PF_HC_HPP */
