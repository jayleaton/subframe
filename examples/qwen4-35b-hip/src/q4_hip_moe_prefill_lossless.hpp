/*
 * q4_hip_moe_prefill_lossless.hpp — Lossless M > 64 Native EXL3 MoE Prefill (TP=1):
 *   - Shared expert: native EXL3-8b W8A16 FP16 WMMA via q4_w10_mm_pr_prefill_group
 *     (zero INT8 weight conversion, zero INT8 activations).
 *   - Routed experts: native EXL3-4b/5b/6b W4A16/W5A16 FP16 WMMA via
 *     q4_moe_bucket_sort_tm_kernel<128> + q4_moe_prerot_gu_kernel +
 *     q4_moe_wmma_gu_fused_t128_kernel + q4_moe_wmma_dn_t128_kernel.
 *   - Reduce: fused planar-H residual inject + part_sq[128] refresh (or standard BF16/F32 out).
 */
#ifndef Q4_HIP_MOE_PREFILL_LOSSLESS_HPP
#define Q4_HIP_MOE_PREFILL_LOSSLESS_HPP

#include "q4_hip_moe_prefill.hpp"

/* Fused Routed+Shared MoE reduction directly into Planar-H + part_sq[128] refresh (D % 128 == 0). */
__global__ void __launch_bounds__(256) q4_moe_reduce_planar_hc_kernel(
    const uint16_t *__restrict__ down_bf16,   /* [Mc * 8, D] BF16 */
    const uint32_t *__restrict__ top_ids,     /* [Mc * 8] */
    const float    *__restrict__ sh_out_f32,  /* [Mc, D] F32 */
    const float    *__restrict__ sh_gate_f32, /* [Mc] F32 */
    uint16_t       *__restrict__ h_planar,
    const uint16_t *__restrict__ hc_inj,      /* [M_tot, 4] BF16 */
    float          *__restrict__ hc_part_sq,  /* [M_tot * 4, D/128] F32 */
    uint32_t        row_off,
    uint32_t        h_rs,
    size_t          h_ss,
    uint32_t        D,
    uint32_t        expert_start,
    uint32_t        expert_count
) {
    typedef unsigned int q4_mr_u32x2 __attribute__((ext_vector_type(2)));
    __shared__ uint8_t s_ok[8];
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (tid < 8u) {
        const uint32_t eid = top_ids[(size_t)r * 8u + tid];
        s_ok[tid] = (eid >= expert_start && eid < (expert_start + expert_count)) ? 1u : 0u;
    }
    q4_lds_barrier();

    const int wave = (int)(tid >> 5u);
    const int lane = (int)(tid & 31u);
    const float sg = q4_sigmoid(sh_gate_f32[r]);
    const uint32_t e_base = r * 8u;
    const uint32_t nb_n = D >> 7u;
    const size_t g_row = (size_t)(row_off + r);
    const q4_mr_u32x2 inj_raw = *reinterpret_cast<const q4_mr_u32x2 *>(hc_inj + g_row * 4u);

    for (uint32_t nb = (uint32_t)wave; nb < nb_n; nb += 8u) {
        const uint32_t col = nb * 128u + (uint32_t)(lane * 4);
        float a[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            if (s_ok[k]) {
                const uint2 br = *reinterpret_cast<const uint2 *>(down_bf16 + (size_t)(e_base + k) * D + col);
                a[0] += __uint_as_float((br.x & 0xFFFFu) << 16u);
                a[1] += __uint_as_float(br.x & 0xFFFF0000u);
                a[2] += __uint_as_float((br.y & 0xFFFFu) << 16u);
                a[3] += __uint_as_float(br.y & 0xFFFF0000u);
            }
        }
        const float4 sh = *reinterpret_cast<const float4 *>(sh_out_f32 + (size_t)r * D + col);
        const float b4[4] = {
            fmaf(sg, sh.x, a[0]),
            fmaf(sg, sh.y, a[1]),
            fmaf(sg, sh.z, a[2]),
            fmaf(sg, sh.w, a[3]),
        };
        uint16_t *hb = h_planar + g_row * h_rs + col;
        const q4_mr_u32x2 h0 = __builtin_nontemporal_load(reinterpret_cast<const q4_mr_u32x2 *>(hb));
        const q4_mr_u32x2 h1 = __builtin_nontemporal_load(reinterpret_cast<const q4_mr_u32x2 *>(hb + h_ss));
        const q4_mr_u32x2 h2 = __builtin_nontemporal_load(reinterpret_cast<const q4_mr_u32x2 *>(hb + 2u * h_ss));
        const q4_mr_u32x2 h3 = __builtin_nontemporal_load(reinterpret_cast<const q4_mr_u32x2 *>(hb + 3u * h_ss));
#pragma clang loop unroll(disable)
        for (uint32_t s = 0u; s < 4u; ++s) {
            const q4_mr_u32x2 hr = (s == 0u) ? h0 : (s == 1u) ? h1 : (s == 2u) ? h2 : h3;
            const uint32_t iw = (s < 2u) ? inj_raw[0] : inj_raw[1];
            const float injs = __uint_as_float((s & 1u) ? (iw & 0xFFFF0000u) : (iw << 16u));
            const float h4[4] = {
                __uint_as_float((hr[0] & 0xFFFFu) << 16u), __uint_as_float(hr[0] & 0xFFFF0000u),
                __uint_as_float((hr[1] & 0xFFFFu) << 16u), __uint_as_float(hr[1] & 0xFFFF0000u),
            };
            uint32_t ob[4];
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ob[j] = (uint32_t)q4_f32_to_bf16(fmaf(b4[j], injs, h4[j]));
                const float hn = __uint_as_float(ob[j] << 16u);
                sq += hn * hn;
            }
            __builtin_nontemporal_store(
                q4_mr_u32x2{ob[0] | (ob[1] << 16u), ob[2] | (ob[3] << 16u)},
                reinterpret_cast<q4_mr_u32x2 *>(hb + (size_t)s * h_ss)
            );
            if (hc_part_sq != nullptr) {
                const float tot = q4_wave_sum(sq);
                if (lane == 0) hc_part_sq[(g_row * 4u + s) * nb_n + nb] = tot;
            }
        }
    }
}

static inline void q4_launch_moe_prefill_lossless(
    const Q4DevMoe &moe, Q4W10Scratch *w10,
    const uint16_t *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate_f32,
    void *y_out, int out_is_f32,
    void *hc_h, const void *hc_inj, float *hc_part_sq, uint32_t h_rs, uint32_t h_ss,
    uint32_t M, uint32_t D, uint32_t inter, hipStream_t stream
) {
    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    /* Reserve per-row arena footprint: xg(8*D*2) + xu(8*D*2) + mid(8*inter*2) + sh_g/u(2*inter*2)
     * + sh_out(D*4) + sort_slots(8*4) + shared-expert pre-rotation tail(2*D*2). */
    const size_t per_row = (size_t)16u * D * 2u + (size_t)8u * inter * 2u
                         + (size_t)2u * inter * 2u + (size_t)D * 4u + 32u + (size_t)2u * D * 2u;
    const size_t fixed_meta = 64u * 1024u;
    uint32_t max_chunk = (w10->arena_bytes > fixed_meta)
        ? (uint32_t)((w10->arena_bytes - fixed_meta) / per_row)
        : 64u;
    if (max_chunk > 4096u) max_chunk = 4096u;
    max_chunk &= ~63u;
    if (max_chunk < 64u) max_chunk = 64u;

    for (uint32_t m0 = 0u; m0 < M; m0 += max_chunk) {
        const uint32_t Mc = (M - m0 < max_chunk) ? (M - m0) : max_chunk;
        const uint32_t total_slots = Mc * 8u;
        const uint32_t raw_tiles = total_slots / 128u + moe.expert_count;
        const uint32_t bounded = (total_slots < raw_tiles) ? total_slots : raw_tiles;
        const uint32_t cap_tiles = (bounded < 4096u) ? bounded : 4096u;

        size_t off = 0u;
        auto alloc_a = [&](size_t nb) -> void * {
            void *p = w10->arena + off;
            off += al256(nb);
            return p;
        };
        _Float16 *xg = static_cast<_Float16 *>(alloc_a((size_t)total_slots * D * sizeof(_Float16)));
        _Float16 *xu = static_cast<_Float16 *>(alloc_a((size_t)total_slots * D * sizeof(_Float16)));
        _Float16 *mid_xh = static_cast<_Float16 *>(alloc_a((size_t)total_slots * inter * sizeof(_Float16)));
        uint16_t *sh_g = static_cast<uint16_t *>(alloc_a((size_t)Mc * inter * sizeof(uint16_t)));
        uint16_t *sh_u = static_cast<uint16_t *>(alloc_a((size_t)Mc * inter * sizeof(uint16_t)));
        float    *sh_out = static_cast<float *>(alloc_a((size_t)Mc * D * sizeof(float)));
        uint32_t *sort_slots = static_cast<uint32_t *>(alloc_a((size_t)total_slots * sizeof(uint32_t)));
        uint32_t *tile_le = static_cast<uint32_t *>(alloc_a((size_t)cap_tiles * sizeof(uint32_t)));
        uint32_t *tile_start = static_cast<uint32_t *>(alloc_a((size_t)cap_tiles * sizeof(uint32_t)));
        uint32_t *tile_len = static_cast<uint32_t *>(alloc_a((size_t)cap_tiles * sizeof(uint32_t)));
        uint32_t *num_tiles = static_cast<uint32_t *>(alloc_a(sizeof(uint32_t)));

        uint8_t *tail_buf = w10->arena + off;
        const size_t tail_bytes = (off < w10->arena_bytes) ? (w10->arena_bytes - off) : 0u;
        const uint16_t *xc = x_bf16 + (size_t)m0 * D;
        const uint32_t *tid_c = top_ids + (size_t)m0 * 8u;
        const float    *tw_c = top_w + (size_t)m0 * 8u;
        const float    *sg_c = sh_gate_f32 + m0;

        /* 1. Shared expert via native EXL3 FP16 WMMA (W8A16) */
        const void *sh_ts[2] = { moe.sh_gate_proj.w, moe.sh_up_proj.w };
        const void *sh_suh[2] = { moe.sh_gate_proj.suh, moe.sh_up_proj.suh };
        const void *sh_svh[2] = { moe.sh_gate_proj.svh, moe.sh_up_proj.svh };
        void *sh_ys[2] = { sh_g, sh_u };
        const uint32_t sh_ns[2] = { inter, inter };
        const int sh_f32[2] = { 0, 0 };
        (void)q4_w10_mm_pr_prefill_group(
            xc, 2, sh_ts, sh_suh, sh_svh, sh_ys, sh_ns, sh_f32,
            moe.w10.sh_gu_halves, Mc, D, tail_buf, tail_bytes, stream
        );
        const size_t sh_n = (size_t)Mc * inter;
        q4_swiglu_bf16_kernel<<<(uint32_t)((sh_n + 255u) / 256u), 256u, 0, stream>>>(sh_g, sh_u, sh_g, sh_n);
        const void *dn_t = moe.sh_down_proj.w;
        const void *dn_suh = moe.sh_down_proj.suh;
        const void *dn_svh = moe.sh_down_proj.svh;
        void *dn_y = sh_out;
        const uint32_t dn_n = D;
        const int dn_f32 = 1;
        (void)q4_w10_mm_pr_prefill_group(
            sh_g, 1, &dn_t, &dn_suh, &dn_svh, &dn_y, &dn_n, &dn_f32,
            moe.w10.sh_dn_halves, Mc, inter, tail_buf, tail_bytes, stream
        );

        /* 2. Routed experts via native EXL3 W4A16/W5A16 FP16 WMMA */
        q4_moe_bucket_sort_tm_kernel<128u><<<1, 256, 0, stream>>>(
            tid_c, sort_slots, tile_le, tile_start, tile_len, num_tiles,
            total_slots, moe.expert_start, moe.expert_count, cap_tiles
        );
        q4_moe_prerot_gu_kernel<<<dim3(D / 128u, cap_tiles), 256, 0, stream>>>(
            xc, sort_slots, tile_le, tile_start, tile_len, num_tiles,
            (const uint16_t *)moe.exp_gate_suh, (const uint16_t *)moe.exp_up_suh, xg, xu, D
        );
        dim3 gu_g(inter / 128u, cap_tiles);
        if (moe.gu_k_bits == 4u)
            q4_moe_wmma_gu_fused_t128_kernel<4><<<gu_g, 256, 0, stream>>>(
                xg, xu, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh,
                (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh,
                (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);
        else if (moe.gu_k_bits == 6u)
            q4_moe_wmma_gu_fused_t128_kernel<6><<<gu_g, 256, 0, stream>>>(
                xg, xu, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh,
                (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh,
                (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);
        else
            q4_moe_wmma_gu_fused_t128_kernel<5><<<gu_g, 256, 0, stream>>>(
                xg, xu, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_gate_trellis, (const uint16_t *)moe.exp_gate_svh,
                (const uint8_t *)moe.exp_up_trellis, (const uint16_t *)moe.exp_up_svh,
                (const uint16_t *)moe.exp_dn_suh, mid_xh, moe.gu_trellis_stride, D, inter);

        uint16_t *down_bf16 = reinterpret_cast<uint16_t *>(xg);
        dim3 dn_g(D / 128u, cap_tiles);
        if (moe.dn_k_bits == 4u)
            q4_moe_wmma_dn_t128_kernel<4><<<dn_g, 256, 0, stream>>>(
                mid_xh, tw_c, sort_slots, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh,
                down_bf16, moe.dn_trellis_stride, inter, D);
        else if (moe.dn_k_bits == 6u)
            q4_moe_wmma_dn_t128_kernel<6><<<dn_g, 256, 0, stream>>>(
                mid_xh, tw_c, sort_slots, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh,
                down_bf16, moe.dn_trellis_stride, inter, D);
        else
            q4_moe_wmma_dn_t128_kernel<5><<<dn_g, 256, 0, stream>>>(
                mid_xh, tw_c, sort_slots, tile_le, tile_start, tile_len, num_tiles,
                (const uint8_t *)moe.exp_dn_trellis, (const uint16_t *)moe.exp_dn_svh,
                down_bf16, moe.dn_trellis_stride, inter, D);

        /* 3. Reduce routed + shared into planar-H (with part_sq refresh) or dense y_out */
        if (hc_h != nullptr) {
            q4_moe_reduce_planar_hc_kernel<<<Mc, 256u, 0, stream>>>(
                down_bf16, tid_c, sh_out, sg_c,
                static_cast<uint16_t *>(hc_h), static_cast<const uint16_t *>(hc_inj), hc_part_sq,
                m0, h_rs, (size_t)h_ss, D, moe.expert_start, moe.expert_count
            );
        } else if (y_out != nullptr) {
            if (out_is_f32) {
                float *yc = static_cast<float *>(y_out) + (size_t)m0 * D;
                q4_moe_reduce_prefill_vec_kernel<1, 1><<<Mc, 256u, 0, stream>>>(
                    down_bf16, tid_c, sh_out, sg_c, yc, D, moe.expert_start, moe.expert_count);
            } else {
                uint16_t *yc = static_cast<uint16_t *>(y_out) + (size_t)m0 * D;
                q4_moe_reduce_prefill_vec_kernel<0, 1><<<Mc, 256u, 0, stream>>>(
                    down_bf16, tid_c, sh_out, sg_c, yc, D, moe.expert_start, moe.expert_count);
            }
        }
    }
}

#endif /* Q4_HIP_MOE_PREFILL_LOSSLESS_HPP */
