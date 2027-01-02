/*
 * q4_tp2_df_fused.hpp — Fused DFlash2 propose kernels (eliminates 15 launches/step at c=1..8):
 *   1. q4_tp2_df_qk_rope_attn_k: fuses Q/K RMSNorm+RoPE directly into 8-wave split-KV attention
 *      (eliminates 5 qk_rope_joint launches/step and all d_qf/d_kf HBM traffic for block_rows <= 8).
 *   2. q4_tp2_df_rms_kp_dyn_conv_k<PRE_MODE, M_MODE>: fuses embed_rms / dyn_conv_rms /
 *      dyn_conv_rms_ar into kp_dyn_conv via a per-by co-resident device barrier on exl3_flags[16368..16375]
 *      (eliminates 10 launches/step at both c=1 and c=8).
 */
#ifndef Q4_TP2_DF_FUSED_HPP
#define Q4_TP2_DF_FUSED_HPP

#include "q4_tp2_df_a4_fused.hpp"

/* Fused Q/K RMSNorm + RoPE + 8-wave split-KV DFlash2 attention (block_rows <= 8, 0 extra LDS). */
__global__ void __launch_bounds__(256) q4_tp2_df_qk_rope_attn_k(
    const uint16_t        *__restrict__ q_bf16,
    const uint16_t        *__restrict__ k_bf16,
    const uint16_t        *__restrict__ blk_v_bf16,
    const float           *__restrict__ q_norm,
    const float           *__restrict__ k_norm,
    const Q4DfProposeArgs *__restrict__ args,
    size_t                 layer_kv_elems,
    uint16_t              *__restrict__ out_bf16,
    uint32_t               block_rows,
    uint32_t               win,
    uint32_t               is_causal,
    float                  neg_log2_theta,
    float                  eps,
    uint32_t               n_qh,
    uint32_t               n_kvh,
    uint32_t               kvh_base
) {
    __shared__ float s_mx[8], s_ls[8], s_ov[8][128];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x, r = blockIdx.y, slot_b = blockIdx.z;
    if (r >= block_rows || qh >= n_qh) return;

    const size_t r_base = (size_t)slot_b * block_rows;
    const uint32_t kvh_l = qh >> 3u, kvh_g = kvh_base + kvh_l;
    const uint32_t d0 = (uint32_t)lane, d1 = d0 + 64u, d2 = d0 + 32u, d3 = d0 + 96u;
    auto norm_rope_to_s = [&](const uint16_t *src, const float *nw, uint32_t pos, float *dst) __attribute__((always_inline)) {
        const float a0 = q4_bf16_to_f32(src[d0]), a1 = q4_bf16_to_f32(src[d1]);
        const float a2 = q4_bf16_to_f32(src[d2]), a3 = q4_bf16_to_f32(src[d3]);
        const float inv = rsqrtf(q4_wave_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)))) * (1.0f / 128.0f) + eps);
        const float n0 = q4_round_bf16(a0 * inv * nw[d0]), n1 = q4_round_bf16(a1 * inv * nw[d1]);
        const float n2 = q4_round_bf16(a2 * inv * nw[d2]), n3 = q4_round_bf16(a3 * inv * nw[d3]);
        const float fp = (float)pos;
        float s0, c0, s1, c1;
        __sincosf(fp * exp2f(neg_log2_theta * ((float)d0 * (1.0f / 64.0f))), &s0, &c0);
        __sincosf(fp * exp2f(neg_log2_theta * ((float)d2 * (1.0f / 64.0f))), &s1, &c1);
        dst[d0] = fmaf(n0, c0, -n1 * s0);
        dst[d1] = fmaf(n0, s0,  n1 * c0);
        dst[d2] = fmaf(n2, c1, -n3 * s1);
        dst[d3] = fmaf(n2, s1,  n3 * c1);
    };

    if (wave == 0) {
        norm_rope_to_s(q_bf16 + ((r_base + r) * n_qh + qh) * 128u, q_norm, args->pos[r_base + r], s_ov[0]);
    }
    __syncthreads();
    const float4 qv = reinterpret_cast<const float4 *>(s_ov[0])[lane];
    __syncthreads();

    const uint32_t ctx_len = args->kv_lens[slot_b];
    constexpr float scale_log2 = 0.08838834764831845f * 1.44269504089f;
    const uint32_t win_mask = ((win & (win - 1u)) == 0u) ? (win - 1u) : 0u;
    float ov[4] = {0.f, 0.f, 0.f, 0.f};
    float mx = -INFINITY, lsum = 0.0f;

    const uint32_t end_pos = ctx_len + r;
    uint32_t ctx_start = (end_pos >= win) ? (end_pos + 1u - win) : 0u;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    const uint16_t *kr = args->k_cache[slot_b] + layer_kv_elems + (size_t)kvh_g * win * 128u;
    const uint16_t *vr = args->v_cache[slot_b] + layer_kv_elems + (size_t)kvh_g * win * 128u;

    for (uint32_t t = ctx_start + (uint32_t)wave; t < ctx_len; t += 8u) {
        const uint32_t rp = (win_mask != 0u) ? (t & win_mask) : (t % win);
        const uint64_t pk = reinterpret_cast<const uint64_t *>(kr + (size_t)rp * 128u)[lane];
        const uint64_t pv = reinterpret_cast<const uint64_t *>(vr + (size_t)rp * 128u)[lane];
        const float dot = fmaf(qv.w, q4_bf16_to_f32((uint16_t)(pk >> 48u)),
                          fmaf(qv.z, q4_bf16_to_f32((uint16_t)((pk >> 32u) & 0xFFFFu)),
                          fmaf(qv.y, q4_bf16_to_f32((uint16_t)((pk >> 16u) & 0xFFFFu)),
                               qv.x * q4_bf16_to_f32((uint16_t)(pk & 0xFFFFu)))));
        const float sc = q4_wave_sum(dot) * scale_log2;
        const float nmx = fmaxf(mx, sc);
        const float p = exp2f(sc - nmx);
        const float a = (lsum > 0.0f) ? exp2f(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, a, p);
        ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
        ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
        ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
        ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
        mx = nmx;
    }

    const uint32_t blk_lim = is_causal ? (r + 1u) : block_rows;
    if ((uint32_t)wave < blk_lim) {
        const size_t rb = r_base + (uint32_t)wave;
        norm_rope_to_s(k_bf16 + (rb * n_kvh + kvh_l) * 128u, k_norm, args->pos[rb], s_ov[wave]);
        __builtin_amdgcn_wave_barrier();
        const float4 kf = reinterpret_cast<const float4 *>(s_ov[wave])[lane];
        const uint64_t pv = reinterpret_cast<const uint64_t *>(blk_v_bf16 + (rb * n_kvh + kvh_l) * 128u)[lane];
        const float dot = fmaf(qv.w, kf.w, fmaf(qv.z, kf.z, fmaf(qv.y, kf.y, qv.x * kf.x)));
        const float sc = q4_wave_sum(dot) * scale_log2;
        const float nmx = fmaxf(mx, sc);
        const float p = exp2f(sc - nmx);
        const float a = (lsum > 0.0f) ? exp2f(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, a, p);
        ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
        ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
        ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
        ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
        mx = nmx;
    }

    if (lane == 0) { s_mx[wave] = mx; s_ls[wave] = lsum; }
    *reinterpret_cast<float4 *>(s_ov[wave] + lane * 4) = make_float4(ov[0], ov[1], ov[2], ov[3]);
    __syncthreads();
    if (wave == 0) {
        float gmx = s_mx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_mx[w]);
        float gls = 0.0f, go[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_ls[w] > 0.0f) {
                const float sc = exp2f(s_mx[w] - gmx);
                gls = fmaf(s_ls[w], sc, gls);
                const float4 vo = *reinterpret_cast<const float4 *>(s_ov[w] + lane * 4);
                go[0] = fmaf(vo.x, sc, go[0]); go[1] = fmaf(vo.y, sc, go[1]);
                go[2] = fmaf(vo.z, sc, go[2]); go[3] = fmaf(vo.w, sc, go[3]);
            }
        }
        const float inv = (gls > 0.0f) ? (1.0f / gls) : 0.0f;
        const uint64_t pk = (uint64_t)q4_f32_to_bf16(go[0] * inv)
                          | ((uint64_t)q4_f32_to_bf16(go[1] * inv) << 16u)
                          | ((uint64_t)q4_f32_to_bf16(go[2] * inv) << 32u)
                          | ((uint64_t)q4_f32_to_bf16(go[3] * inv) << 48u);
        reinterpret_cast<uint64_t *>(out_bf16 + ((r_base + r) * n_qh + qh) * 128u)[lane] = pk;
    }
}

/* Fused Phase 0 (PRE_MODE 0=embed_rms, 1=dyn_conv_rms, 2=dyn_conv_rms_ar) + per-by barrier + kp_dyn_conv. */
template <int PRE_MODE, int M_MODE>
__global__ void __launch_bounds__(256) q4_tp2_df_rms_kp_dyn_conv_k(
    const uint16_t *__restrict__ src0,
    const uint32_t *__restrict__ tokens,
    const uint16_t *__restrict__ prev_base_k,
    const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t rank, size_t slot_u16,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ d_xn,
    const uint64_t *__restrict__ kp_w, const uint16_t *__restrict__ kp_sc,
    const uint16_t *__restrict__ kp_base_k,
    uint16_t *__restrict__ d_dyn, uint16_t *__restrict__ d_conv_out,
    uint32_t *__restrict__ sync_flags,
    uint32_t M, uint32_t block_rows, float eps,
    const Q4DfProposeArgs *__restrict__ d_prop_map, Q4DfProposeArgs *__restrict__ d_prop_dst
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t D = 2048u, N = 512u, ng = 64u, groups = 128u;
    constexpr int kRows = (M_MODE == 8) ? 8 : 16;
    const uint32_t bx = blockIdx.x, by = blockIdx.y, m0 = by * 16u;
    if (bx >= 16u || m0 >= M) return;

    if constexpr (PRE_MODE == 0) {
        if (d_prop_map != nullptr && d_prop_dst != nullptr && bx == 0u && by == 0u) {
            const uint32_t n_u32 = (uint32_t)(sizeof(Q4DfProposeArgs) >> 2u);
            const uint32_t *ms = reinterpret_cast<const uint32_t *>(d_prop_map);
            uint32_t *md = reinterpret_cast<uint32_t *>(d_prop_dst);
            for (uint32_t i = threadIdx.x; i < n_u32; i += 256u) md[i] = ms[i];
        }
    }

    __shared__ float smem[8];
    __shared__ uint32_t s_gen, s_ep;
    if (threadIdx.x == 0u) {
        s_gen = __scoped_atomic_load_n(&sync_flags[4u + by], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t target_gen = s_gen;

    const uint32_t t0 = m0 + bx;
    if (t0 < M) {
        const uint32_t c0 = threadIdx.x * 8u;
        float vf[8], ss = 0.0f;
        if constexpr (PRE_MODE == 0) {
            const uint32_t tok = (d_prop_map != nullptr ? d_prop_map->tokens : tokens)[t0];
            const uint4 rv = *reinterpret_cast<const uint4 *>(src0 + (size_t)tok * D + c0);
            *reinterpret_cast<uint4 *>(h_inout + (size_t)t0 * D + c0) = rv;
            const uint16_t *xp = reinterpret_cast<const uint16_t *>(&rv);
#pragma unroll
            for (int j = 0; j < 8; ++j) { vf[j] = q4_bf16_to_f32(xp[j]); ss = fmaf(vf[j], vf[j], ss); }
        } else {
            const uint32_t g = c0 >> 4u;
            const uint16_t *dr = d_dyn + (size_t)t0 * 4u * groups;
            const float d0 = q4_bf16_to_f32(dr[(size_t)2u * groups + g]);
            const uint4 rb0 = *reinterpret_cast<const uint4 *>(prev_base_k + (size_t)2u * D + c0);
            const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t0 * D + c0);
            const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
            const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
            float acc[8];
            if constexpr (PRE_MODE == 2) {
                if (threadIdx.x == 0u) {
                    const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                    s_ep = ep;
                    if (bx == 0u && by == 0u) {
                        while (__atomic_load_n(local_flag + 128u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
                        __atomic_thread_fence(__ATOMIC_ACQUIRE);
                        __scoped_atomic_store_n(dev_epoch + 49u, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    } else {
                        while (__scoped_atomic_load_n(dev_epoch + 49u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < ep)
                            __builtin_amdgcn_s_sleep(1);
                    }
                }
                __syncthreads();
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
                const uint16_t *peer_f16 = local_recv_base + (size_t)(s_ep & 1u) * slot_u16;
                float lv0[8], pv0[8];
                q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(src0 + (size_t)t0 * D + c0), lv0);
                q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)t0 * D + c0), pv0);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float x0 = q4_round_bf16((rank == 0u) ? (lv0[j] + pv0[j]) : (pv0[j] + lv0[j]));
                    acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * x0;
                }
                if ((t0 % block_rows) >= 1u) {
                    const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
                    const uint4 rb1 = *reinterpret_cast<const uint4 *>(prev_base_k + (size_t)3u * D + c0);
                    const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
                    float lv1[8], pv1[8];
                    q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(src0 + (size_t)(t0 - 1u) * D + c0), lv1);
                    q4_unpack_f16_u4(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)(t0 - 1u) * D + c0), pv1);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float x1 = q4_round_bf16((rank == 0u) ? (lv1[j] + pv1[j]) : (pv1[j] + lv1[j]));
                        acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, x1, acc[j]);
                    }
                }
            } else {
                const uint4 rx0 = *reinterpret_cast<const uint4 *>(src0 + (size_t)t0 * D + c0);
                const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);
                if ((t0 % block_rows) >= 1u) {
                    const float d1 = q4_bf16_to_f32(dr[(size_t)3u * groups + g]);
                    const uint4 rb1 = *reinterpret_cast<const uint4 *>(prev_base_k + (size_t)3u * D + c0);
                    const uint4 rx1 = *reinterpret_cast<const uint4 *>(src0 + (size_t)(t0 - 1u) * D + c0);
                    const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
                    const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
                }
            }
            uint16_t yh[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
                yh[j] = b; vf[j] = q4_bf16_to_f32(b); ss = fmaf(vf[j], vf[j], ss);
            }
            *reinterpret_cast<uint4 *>(h_inout + (size_t)t0 * D + c0) = *reinterpret_cast<const uint4 *>(yh);
        }
        const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
        const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
        uint16_t yo[8] = {
            q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
            q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
            q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
            q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
        };
        *reinterpret_cast<uint4 *>(d_xn + (size_t)t0 * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    }

    /* Per-by device barrier: all 16 WGs in by finish Phase 0 before any reads d_xn / writes d_dyn & d_conv_out. */
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(&sync_flags[by], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == 15u) {
            __scoped_atomic_store_n(&sync_flags[by], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&sync_flags[4u + by], target_gen, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&sync_flags[4u + by], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < target_gen)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    /* Phase 1: kp (2048 -> 512 INT8_W32_TILED) + branch-0 dyn_conv (exact match to q4_tp2_df_kp_dyn_conv_k). */
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t nt_a = (bx < 8u) ? bx : (bx + 8u), nt_b = nt_a + 8u;
    const uint32_t mr = m0 + (uint32_t)lane16;
    const bool mv = (M_MODE == 8) ? (lane16 < (int)M && lane16 < 8) : (mr < M);
    const uint16_t *sca_base = kp_sc + ((size_t)nt_a * ng) * 16u;
    const uint16_t *scb_base = kp_sc + ((size_t)nt_b * ng) * 16u;
    const uint64_t *wa_base  = kp_w  + ((size_t)nt_a * ng) * 64u;
    const uint64_t *wb_base  = kp_w  + ((size_t)nt_b * ng) * 64u;

    q4_f32x8 acc0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    q4_f32x8 acc1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 8u) {
        const uint16_t sca = __builtin_nontemporal_load(sca_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t ra0 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + lane);
        const uint64_t ra1 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + 32u + lane);
        const uint16_t scb = __builtin_nontemporal_load(scb_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t rb0 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + lane);
        const uint64_t rb1 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + 32u + lane);
        q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
        if (mv) {
            const uint16_t *xp = d_xn + (size_t)mr * D + (kg << 5u) + (uint32_t)(khalf * 8);
            av0 = q4_load_bf16x8_as_f16x8(xp);
            av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
        }
        const _Float16 ha = __builtin_bit_cast(_Float16, sca), hb = __builtin_bit_cast(_Float16, scb);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(ra0, ha), acc0);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(ra1, ha), acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(rb0, hb), acc1);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(rb1, hb), acc1);
    }

    __shared__ float s_red[8][kRows][32];
    const int r0 = khalf * 8;
    if (M_MODE != 8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][r0 + e][lane16] = acc0[e];
            s_red[wave][r0 + e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();

    const uint32_t col = ((lane < 16) ? (nt_a << 4u) : (nt_b << 4u)) + (uint32_t)lane16;
#pragma unroll
    for (int lr = wave; lr < kRows; lr += 8) {
        const uint32_t t = m0 + (uint32_t)lr;
        if (t < M) {
            const float tot = (s_red[0][lr][lane] + s_red[1][lr][lane]) + (s_red[2][lr][lane] + s_red[3][lr][lane])
                            + (s_red[4][lr][lane] + s_red[5][lr][lane]) + (s_red[6][lr][lane] + s_red[7][lr][lane]);
            const uint16_t bf = q4_f32_to_bf16(tot);
            d_dyn[(size_t)t * N + col] = bf;
            s_red[0][lr][lane] = q4_bf16_to_f32(bf);
        }
    }
    if (bx >= 8u) return;
    __syncthreads();

    const uint32_t c0 = bx * 256u + (uint32_t)lane * 8u, g_loc = (uint32_t)(lane >> 1);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(kp_base_k + c0);
    const uint4 rb1 = *reinterpret_cast<const uint4 *>(kp_base_k + D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
#pragma unroll
    for (int lr = wave; lr < kRows; lr += 8) {
        const uint32_t t = m0 + (uint32_t)lr;
        if (t >= M) continue;
        const float d0 = s_red[0][lr][g_loc];
        const uint4 rx0 = *reinterpret_cast<const uint4 *>(d_xn + (size_t)t * D + c0);
        const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);
        if ((t % block_rows) >= 1u) {
            const float d1 = s_red[0][lr][16u + g_loc];
            const uint4 rx1 = *reinterpret_cast<const uint4 *>(d_xn + (size_t)(t - 1u) * D + c0);
            const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
        }
        uint16_t yo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) yo[j] = q4_f32_to_bf16(acc[j]);
        *reinterpret_cast<uint4 *>(d_conv_out + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    }
#else
    (void)src0; (void)tokens; (void)prev_base_k; (void)local_recv_base; (void)local_flag; (void)dev_epoch;
    (void)rank; (void)slot_u16; (void)h_inout; (void)next_w; (void)d_xn; (void)kp_w; (void)kp_sc;
    (void)kp_base_k; (void)d_dyn; (void)d_conv_out; (void)sync_flags; (void)M; (void)block_rows; (void)eps;
    (void)d_prop_map; (void)d_prop_dst;
#endif
}

template <int PRE_MODE>
static inline bool q4_tp2_df_try_rms_kp_dyn_conv(
    const uint16_t *src0, const uint32_t *tokens, const uint16_t *prev_base_k,
    const Q4Tp2Comm *comm, uint16_t *h_inout, const float *next_w, uint16_t *d_xn,
    const Q4DevProj &kp, const uint16_t *kp_base_k, uint16_t *d_dyn, uint16_t *d_conv_out,
    uint32_t *sync_flags, uint32_t M, uint32_t D, uint32_t group_size, uint32_t block_rows,
    float eps, hipStream_t stream,
    const Q4DfProposeArgs *d_prop_map = nullptr, Q4DfProposeArgs *d_prop_dst = nullptr
) {
    if (sync_flags == nullptr || kp.kind != Q4_PROJ_INT8_W32_TILED || kp.N != 512u || kp.K != 2048u
        || D != 2048u || group_size != 16u || M == 0u || M > 64u || block_rows == 0u || (16u % block_rows) != 0u)
        return false;
    const uint16_t *lr = (comm != nullptr) ? (const uint16_t *)comm->local_recv : nullptr;
    uint32_t *lf = (comm != nullptr) ? comm->local_flag : nullptr;
    uint32_t *de = (comm != nullptr) ? comm->dev_epoch : nullptr;
    const uint32_t rk = (comm != nullptr) ? comm->rank : 0u;
    const size_t su = (comm != nullptr) ? (comm->slot_bytes / sizeof(uint16_t)) : 0u;
    if (M <= 8u) {
        q4_tp2_df_rms_kp_dyn_conv_k<PRE_MODE, 8><<<dim3(16u, 1u), 256, 0, stream>>>(
            src0, tokens, prev_base_k, lr, lf, de, rk, su, h_inout, next_w, d_xn,
            (const uint64_t *)kp.w, (const uint16_t *)kp.suh, kp_base_k, d_dyn, d_conv_out,
            sync_flags, M, block_rows, eps, d_prop_map, d_prop_dst);
    } else {
        q4_tp2_df_rms_kp_dyn_conv_k<PRE_MODE, 16><<<dim3(16u, (M + 15u) >> 4u), 256, 0, stream>>>(
            src0, tokens, prev_base_k, lr, lf, de, rk, su, h_inout, next_w, d_xn,
            (const uint64_t *)kp.w, (const uint16_t *)kp.suh, kp_base_k, d_dyn, d_conv_out,
            sync_flags, M, block_rows, eps, d_prop_map, d_prop_dst);
    }
    return true;
}

/* Fused DFlash2 propose layer stack (embed + 5 layers with fused attn+o_proj, QKV, and final rot_in_f16). */
static inline bool q4_tp2_df_run_propose_layers(
    Q4Backend *be, Q4DrafterBe *dr, uint32_t my_slots, uint32_t block_rows,
    uint32_t my_total_rows, bool tp2_s1, int narrow, uint32_t tk, hipStream_t stream
) {
    const uint32_t D = dr->cfg.hidden_size, win = dr->cfg.sliding_window;
    const size_t layer_kv_elems = (size_t)2u * win * 128u;
    const float neg_log2_theta = -log2f(dr->cfg.rope_theta);
    uint32_t *df_sync = (be->w10.exl3_flags != nullptr) ? &be->w10.exl3_flags[16368u] : nullptr;
    uint32_t *df_conv_done = (be->w10.exl3_flags != nullptr) ? &be->w10.exl3_flags[16360u] : nullptr;
    uint32_t *df_attn_done = (be->w10.exl3_flags != nullptr) ? &be->w10.exl3_flags[16364u] : nullptr;
    bool xh_pre_rotated = false;
    const Q4DfProposeArgs *p_map = nullptr;
#ifdef Q4_ENABLE_TP2
    const Q4Tp2P4State *p4_df = static_cast<const Q4Tp2P4State *>(be->comm.p4_state);
    if (be->topo.tp_rank == 0u && p4_df != nullptr && p4_df->d_prop_map != nullptr)
        p_map = static_cast<const Q4DfProposeArgs *>(p4_df->d_prop_map);
#endif
    const bool tp2_s1_attn = tp2_s1 && (block_rows <= 8u)
        && dr->cfg.num_attention_heads == 16u && dr->cfg.num_key_value_heads == 2u
        && dr->layers[0].q_proj.kind == Q4_TP2_PROJ_AFFINE4 && dr->layers[0].q_proj.N == 2048u
        && dr->layers[0].k_proj.kind == Q4_TP2_PROJ_AFFINE4 && dr->layers[0].k_proj.N == 256u
        && dr->layers[0].v_proj.kind == Q4_TP2_PROJ_AFFINE4 && dr->layers[0].v_proj.N == 256u
        && dr->layers[0].o_proj.kind == Q4_TP2_PROJ_AFFINE4 && dr->layers[0].o_proj.K == 2048u
        && dr->layers[0].o_proj.N == 2048u;
    bool qkv_done = false;
    bool kp_done = (be->embed_kind != Q4_PROJ_INT8_W32) && q4_tp2_df_try_rms_kp_dyn_conv<0>(
        (const uint16_t *)be->embed_w, dr->d_prop_args->tokens, nullptr, nullptr,
        dr->d_h, dr->layers[0].in_norm, dr->d_xn, dr->layers[0].attn_kp, dr->layers[0].attn_base_k,
        dr->d_dyn, dr->d_conv_out, df_sync, my_total_rows, D, dr->cfg.conv_group_size, block_rows,
        dr->cfg.rms_norm_eps, stream, p_map, dr->d_prop_args);
    if (!kp_done) {
        if (be->embed_kind != Q4_PROJ_INT8_W32 && D == 2048u) {
            q4_tp2_df_embed_rms_k<<<my_total_rows, 256, 0, stream>>>((const uint16_t *)be->embed_w,
                dr->d_prop_args->tokens, dr->layers[0].in_norm, dr->d_h, dr->d_xn, my_total_rows, dr->cfg.rms_norm_eps);
        } else {
            if (be->embed_kind == Q4_PROJ_INT8_W32) q4_embed_int8_w32_kernel<<<my_total_rows, 256, 0, stream>>>((const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales, dr->d_prop_args->tokens, dr->d_h, my_total_rows, 1u, D);
            else q4_embed_bf16_kernel<<<my_total_rows, 256, 0, stream>>>((const uint16_t *)be->embed_w, dr->d_prop_args->tokens, dr->d_h, my_total_rows, 1u, D);
            q4_df_rmsnorm_kernel<<<my_total_rows, 256, 0, stream>>>(dr->d_h, dr->layers[0].in_norm, dr->d_xn, my_total_rows, D, dr->cfg.rms_norm_eps);
        }
    }
    for (uint32_t l = 0u; l < dr->cfg.num_layers; ++l) {
        const Q4DfDevLayer &L = dr->layers[l];
        if (!kp_done) {
            q4_tp2_df_kp_dyn_conv(dr->d_xn, L.attn_kp, L.attn_base_k, dr->d_dyn, dr->d_conv_out,
                my_total_rows, D, dr->cfg.conv_group_size, block_rows, stream);
        }
        kp_done = false;
        if (tp2_s1_attn) {
            if (!qkv_done)
                q4_tp2_df_qkv_tp2(dr->d_conv_out, L.q_proj, L.k_proj, L.v_proj, dr->d_q, dr->d_k, dr->d_v, my_total_rows, be->comm.rank, stream);
            qkv_done = false;
            if (my_slots != 1u || !q4_tp2_df_try_qk_attn_o_proj_p2p_m8(
                    dr->d_q, dr->d_k, dr->d_v, L.q_norm, L.k_norm, dr->d_prop_args, (size_t)l * layer_kv_elems,
                    dr->d_attn, L.o_proj, dr->d_u, &be->comm, df_attn_done, block_rows, win, dr->cfg.is_causal,
                    neg_log2_theta, dr->cfg.rms_norm_eps, stream)) {
                q4_tp2_df_qk_rope_attn_k<<<dim3(8u, block_rows, my_slots), 256, 0, stream>>>(
                    dr->d_q, dr->d_k, dr->d_v, L.q_norm, L.k_norm, dr->d_prop_args,
                    (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal, neg_log2_theta,
                    dr->cfg.rms_norm_eps, 8u, 1u, be->comm.rank);
                q4_tp2_df_o_proj_tp2(dr->d_attn, L.o_proj, dr->d_u, my_total_rows, &be->comm, stream);
            }
            if (!q4_tp2_df_try_rms_kp_dyn_conv<2>(dr->d_u, nullptr, L.attn_base_k, &be->comm,
                    dr->d_h, L.post_norm, dr->d_xn, L.mlp_kp, L.mlp_base_k, dr->d_dyn, dr->d_conv_out,
                    df_sync, my_total_rows, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, stream)) {
                q4_tp2_df_dyn_conv_rms_ar_k<<<my_total_rows, 256, 0, stream>>>(
                    dr->d_u, (const uint16_t *)be->comm.local_recv, be->comm.local_flag, be->comm.dev_epoch,
                    be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), dr->d_dyn, L.attn_base_k,
                    dr->d_h, L.post_norm, dr->d_xn, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, 0u);
                q4_tp2_df_kp_dyn_conv(dr->d_xn, L.mlp_kp, L.mlp_base_k, dr->d_dyn, dr->d_conv_out,
                    my_total_rows, D, dr->cfg.conv_group_size, block_rows, stream);
            }
        } else {
            qkv_done = false;
            const Q4DevProj *qkvp[3] = { &L.q_proj, &L.k_proj, &L.v_proj };
            void *qkvo[3] = { dr->d_q, dr->d_k, dr->d_v };
            q4_tp2_df_project_multi<0>(dr->d_conv_out, qkvp, qkvo, 3u, my_total_rows, stream);
            if (block_rows <= 8u) {
                q4_tp2_df_qk_rope_attn_k<<<dim3(16u, block_rows, my_slots), 256, 0, stream>>>(
                    dr->d_q, dr->d_k, dr->d_v, L.q_norm, L.k_norm, dr->d_prop_args,
                    (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal, neg_log2_theta,
                    dr->cfg.rms_norm_eps, 16u, 2u, 0u);
            } else {
                q4_tp2_df_qk_rope_joint_k<<<(my_total_rows * 18u + 7u) / 8u, 256, 0, stream>>>(
                    dr->d_q, dr->d_k, L.q_norm, L.k_norm, dr->d_prop_args->pos, dr->d_qf, dr->d_kf, my_total_rows, neg_log2_theta, dr->cfg.rms_norm_eps);
                q4_df_attn_kernel<<<dim3(16u, block_rows, my_slots), 256, 0, stream>>>(
                    dr->d_qf, dr->d_kf, dr->d_v, dr->d_prop_args, (size_t)l * layer_kv_elems, dr->d_attn, block_rows, win, dr->cfg.is_causal);
            }
            const Q4DevProj *op = &L.o_proj; void *oo = dr->d_conv_out;
            q4_tp2_df_project_multi<0>(dr->d_attn, &op, &oo, 1u, my_total_rows, stream);
            if (!q4_tp2_df_try_rms_kp_dyn_conv<1>(dr->d_conv_out, nullptr, L.attn_base_k, nullptr,
                    dr->d_h, L.post_norm, dr->d_xn, L.mlp_kp, L.mlp_base_k, dr->d_dyn, dr->d_conv_out,
                    df_sync, my_total_rows, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, stream)) {
                q4_tp2_df_dyn_conv_rms_k<<<my_total_rows, 256, 0, stream>>>(
                    dr->d_conv_out, dr->d_dyn, L.attn_base_k, dr->d_h, L.post_norm, dr->d_xn,
                    D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, 0u);
                q4_tp2_df_kp_dyn_conv(dr->d_xn, L.mlp_kp, L.mlp_base_k, dr->d_dyn, dr->d_conv_out,
                    my_total_rows, D, dr->cfg.conv_group_size, block_rows, stream);
            }
        }
        const uint32_t is_last_l = (l + 1u == dr->cfg.num_layers) ? 1u : 0u;
        const float *next_nw = is_last_l ? dr->final_norm : dr->layers[l + 1u].in_norm;
        if (tp2_s1) {
            q4_tp2_df_mlp_tp2(dr->d_conv_out, L.gate_proj, L.up_proj, L.down_proj, dr->d_g, dr->d_u, my_total_rows, &be->comm, stream);
            if (!is_last_l && tp2_s1_attn && q4_tp2_df_try_rms_kp_conv_a4_qkv<2>(dr->d_u, nullptr, L.mlp_base_k, &be->comm,
                    dr->d_h, next_nw, dr->d_xn, dr->layers[l + 1u].attn_kp, dr->layers[l + 1u].attn_base_k,
                    dr->d_dyn, dr->d_conv_out, df_sync, df_conv_done, my_total_rows, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps,
                    dr->layers[l + 1u].q_proj, dr->layers[l + 1u].k_proj, dr->layers[l + 1u].v_proj,
                    dr->d_q, dr->d_k, dr->d_v, be->comm.rank, stream)) {
                kp_done = true; qkv_done = true;
            } else if (!is_last_l && q4_tp2_df_try_rms_kp_dyn_conv<2>(dr->d_u, nullptr, L.mlp_base_k, &be->comm,
                    dr->d_h, next_nw, dr->d_xn, dr->layers[l + 1u].attn_kp, dr->layers[l + 1u].attn_base_k,
                    dr->d_dyn, dr->d_conv_out, df_sync, my_total_rows, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, stream)) {
                kp_done = true;
            } else {
                const uint32_t draft_rows = my_slots * (block_rows - 1u);
                if (is_last_l && narrow && D == 2048u && dr->cfg.conv_group_size == 16u && tk > 0u && tk <= 16u
                    && be->head_screen.ready && be->head_screen.N == 124160u && be->head_screen.K == 2048u
                    && draft_rows > 0u && draft_rows <= be->head_screen.max_rows && be->d_logits != nullptr) {
                    q4_tp2_df_dyn_conv_rms_ar_rot_k<<<my_total_rows, 256, 0, stream>>>(
                        dr->d_u, (const uint16_t *)be->comm.local_recv, be->comm.local_flag, be->comm.dev_epoch,
                        be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), dr->d_dyn, L.mlp_base_k,
                        dr->d_h, next_nw, dr->d_xn, (const __half *)be->head_screen.suh, (__half *)be->head_screen.xh,
                        be->d_logits + (size_t)draft_rows * 1024u, block_rows, dr->cfg.rms_norm_eps);
                    xh_pre_rotated = true;
                } else {
                    q4_tp2_df_dyn_conv_rms_ar_k<<<my_total_rows, 256, 0, stream>>>(
                        dr->d_u, (const uint16_t *)be->comm.local_recv, be->comm.local_flag, be->comm.dev_epoch,
                        be->comm.rank, be->comm.slot_bytes / sizeof(uint16_t), dr->d_dyn, L.mlp_base_k,
                        dr->d_h, next_nw, dr->d_xn, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, is_last_l);
                }
            }
        } else {
            q4_tp2_df_gate_up_swiglu(dr->d_conv_out, L.gate_proj, L.up_proj, dr->d_g, dr->d_u, my_total_rows, stream);
            const Q4DevProj *dp = &L.down_proj; void *do_ = dr->d_conv_out;
            q4_tp2_df_project_multi<0>(dr->d_g, &dp, &do_, 1u, my_total_rows, stream);
            if (!is_last_l && q4_tp2_df_try_rms_kp_dyn_conv<1>(dr->d_conv_out, nullptr, L.mlp_base_k, nullptr,
                    dr->d_h, next_nw, dr->d_xn, dr->layers[l + 1u].attn_kp, dr->layers[l + 1u].attn_base_k,
                    dr->d_dyn, dr->d_conv_out, df_sync, my_total_rows, D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, stream)) {
                kp_done = true;
            } else {
                q4_tp2_df_dyn_conv_rms_k<<<my_total_rows, 256, 0, stream>>>(
                    dr->d_conv_out, dr->d_dyn, L.mlp_base_k, dr->d_h, next_nw, dr->d_xn,
                    D, dr->cfg.conv_group_size, block_rows, dr->cfg.rms_norm_eps, is_last_l);
            }
        }
    }
    return xh_pre_rotated;
}

#endif /* Q4_TP2_DF_FUSED_HPP */
