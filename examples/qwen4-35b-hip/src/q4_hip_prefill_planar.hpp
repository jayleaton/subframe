/*
 * q4_hip_prefill_planar.hpp — Planar-H prefill kernels (embed + PLE + async PLE pipeline)
 * for Qwen4-35B-A3B on RDNA4 (gfx1201).
 *
 * Planar layout: h_planar[s * h_stream_stride + r * h_row_stride + d], with
 * h_row_stride = 2176 and h_stream_stride = M * 2176 + 256, paired with
 * part_sq[(r * 4 + s) * 16 + nb] (nb = d >> 7, sum of v*v over 128 BF16 elements).
 */
#ifndef Q4_HIP_PREFILL_PLANAR_HPP
#define Q4_HIP_PREFILL_PLANAR_HPP

#include "q4_hip_loader.hpp"
#include "q4_hip_tiled_i8_w128_prefill.hpp"

/* ---- Planar Embed + Initial part_sq (Grid: (16, M), Block: 128) ---- */
__global__ void __launch_bounds__(128) q4_embed_bf16_planar_sq_kernel(
    const uint16_t *__restrict__ table,
    const uint32_t *__restrict__ token_ids,
    uint16_t       *__restrict__ h_planar,
    float          *__restrict__ part_sq,
    uint32_t        rows,
    uint32_t        D,
    uint32_t        h_row_stride,
    uint32_t        h_stream_stride
) {
    __shared__ float sm[4];
    const uint32_t nb = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t d = nb * 128u + threadIdx.x;
    const uint32_t tok = token_ids[r];
    const uint16_t v_b = table[(size_t)tok * D + d];
    const size_t base = (size_t)r * h_row_stride + d;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        h_planar[(size_t)s * h_stream_stride + base] = v_b;
    }
    const float vf = q4_bf16_to_f32(v_b);
    float wsum = q4_wave_sum(vf * vf);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = wsum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const float tot = sm[0] + sm[1] + sm[2] + sm[3];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            part_sq[((size_t)r * 4u + s) * 16u + nb] = tot;
        }
    }
}

__global__ void __launch_bounds__(128) q4_embed_int8_w32_planar_sq_kernel(
    const int8_t   *__restrict__ table_q,
    const uint16_t *__restrict__ table_s,
    const uint32_t *__restrict__ token_ids,
    uint16_t       *__restrict__ h_planar,
    float          *__restrict__ part_sq,
    uint32_t        rows,
    uint32_t        D,
    uint32_t        h_row_stride,
    uint32_t        h_stream_stride
) {
    __shared__ float sm[4];
    const uint32_t nb = blockIdx.x;
    const uint32_t r = blockIdx.y;
    if (r >= rows) return;
    const uint32_t d = nb * 128u + threadIdx.x;
    const uint32_t tok = token_ids[r];
    const float sc = q4_f16_to_f32(table_s[(size_t)tok * (D >> 5u) + (d >> 5u)]);
    const uint16_t v_b = q4_f32_to_bf16((float)table_q[(size_t)tok * D + d] * sc);
    const size_t base = (size_t)r * h_row_stride + d;
#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        h_planar[(size_t)s * h_stream_stride + base] = v_b;
    }
    const float vf = q4_bf16_to_f32(v_b);
    float wsum = q4_wave_sum(vf * vf);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = wsum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        const float tot = sm[0] + sm[1] + sm[2] + sm[3];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            part_sq[((size_t)r * 4u + s) * 16u + nb] = tot;
        }
    }
}

/* ---- Planar PLE gate (128-bit coalesced uint4/float4, fused 2-sum reduction) ---- */
__global__ void __launch_bounds__(256) q4_ple_gate_planar_kernel(
    const uint16_t *__restrict__ kv,          /* [sub, 5 * D] BF16 */
    const uint16_t *__restrict__ h_planar,    /* planar [4, M, h_row_stride] BF16 */
    const float    *__restrict__ key_scale,   /* [4 * D] F32 */
    const float    *__restrict__ query_scale, /* [4 * D] F32 */
    const float    *__restrict__ conv_scale,  /* [4 * D] F32 */
    uint16_t       *__restrict__ gated,       /* [sub, 4 * D] BF16 */
    uint16_t       *__restrict__ normed,      /* [sub, 4 * D] BF16 */
    uint32_t        row_off,
    uint32_t        h_row_stride,
    uint32_t        h_stream_stride,
    uint32_t        D,
    float           eps
) {
    __shared__ float smem[16];
    const uint32_t s = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t d0 = tid * 8u;
    const size_t wide = (size_t)4u * D;
    const size_t krow = (size_t)r * (wide + D);
    const size_t grow = (size_t)r * wide;
    const uint16_t *h_row = h_planar + (size_t)s * h_stream_stride
                          + (size_t)(row_off + r) * h_row_stride;

    auto unpack8 = [](uint4 u, float (&dst)[8]) {
        dst[0] = __uint_as_float((u.x & 0xFFFFu) << 16u);
        dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
        dst[2] = __uint_as_float((u.y & 0xFFFFu) << 16u);
        dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
        dst[4] = __uint_as_float((u.z & 0xFFFFu) << 16u);
        dst[5] = __uint_as_float(u.z & 0xFFFF0000u);
        dst[6] = __uint_as_float((u.w & 0xFFFFu) << 16u);
        dst[7] = __uint_as_float(u.w & 0xFFFF0000u);
    };
    auto pack8 = [](const float (&src)[8]) -> uint4 {
        return make_uint4(
            (uint32_t)q4_f32_to_bf16(src[0]) | ((uint32_t)q4_f32_to_bf16(src[1]) << 16u),
            (uint32_t)q4_f32_to_bf16(src[2]) | ((uint32_t)q4_f32_to_bf16(src[3]) << 16u),
            (uint32_t)q4_f32_to_bf16(src[4]) | ((uint32_t)q4_f32_to_bf16(src[5]) << 16u),
            (uint32_t)q4_f32_to_bf16(src[6]) | ((uint32_t)q4_f32_to_bf16(src[7]) << 16u)
        );
    };

    float k[8], q[8], v[8];
    float sk = 0.0f, sq = 0.0f;
    if (d0 < D) {
        unpack8(*reinterpret_cast<const uint4 *>(kv + krow + (size_t)s * D + d0), k);
        unpack8(*reinterpret_cast<const uint4 *>(h_row + d0), q);
        unpack8(*reinterpret_cast<const uint4 *>(kv + krow + wide + d0), v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sk = fmaf(k[j], k[j], sk);
            sq = fmaf(q[j], q[j], sq);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = q[j] = v[j] = 0.0f;
    }
    sk = q4_wave_sum(sk);
    sq = q4_wave_sum(sq);
    if ((tid & 31u) == 0u) {
        smem[tid >> 5u] = sk;
        smem[8u + (tid >> 5u)] = sq;
    }
    __syncthreads();
    const float tot_k = ((smem[0] + smem[1]) + (smem[2] + smem[3]))
                      + ((smem[4] + smem[5]) + (smem[6] + smem[7]));
    const float tot_q = ((smem[8] + smem[9]) + (smem[10] + smem[11]))
                      + ((smem[12] + smem[13]) + (smem[14] + smem[15]));
    const float rk = rsqrtf(tot_k / (float)D + eps);
    const float rq = rsqrtf(tot_q / (float)D + eps);

    float dot = 0.0f;
    if (d0 < D) {
        const float4 ks0 = *reinterpret_cast<const float4 *>(key_scale + (size_t)s * D + d0);
        const float4 ks1 = *reinterpret_cast<const float4 *>(key_scale + (size_t)s * D + d0 + 4u);
        const float4 qs0 = *reinterpret_cast<const float4 *>(query_scale + (size_t)s * D + d0);
        const float4 qs1 = *reinterpret_cast<const float4 *>(query_scale + (size_t)s * D + d0 + 4u);
        const float ks[8] = { ks0.x, ks0.y, ks0.z, ks0.w, ks1.x, ks1.y, ks1.z, ks1.w };
        const float qs[8] = { qs0.x, qs0.y, qs0.z, qs0.w, qs1.x, qs1.y, qs1.z, qs1.w };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float kn = q4_round_bf16((k[j] * rk) * ks[j]);
            const float qn = q4_round_bf16((q[j] * rq) * qs[j]);
            dot += q4_round_bf16(kn * qn);
        }
    }
    dot = q4_block_sum(dot, smem);
    const float g1 = q4_round_bf16(q4_round_bf16(dot) / q4_round_bf16(sqrtf((float)D)));
    const float root = q4_round_bf16(sqrtf(fmaxf(fabsf(g1), 1e-6f)));
    const float g2 = q4_round_bf16((g1 < 0.0f) ? -root : ((g1 > 0.0f) ? root : 0.0f));
    const float gate = q4_round_bf16(q4_sigmoid(g2));

    float sc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = q4_round_bf16(gate * v[j]);
        sc = fmaf(v[j], v[j], sc);
    }
    const float rc = rsqrtf(q4_block_sum(sc, smem) / (float)D + eps);
    if (d0 < D) {
        const float4 cs0 = *reinterpret_cast<const float4 *>(conv_scale + (size_t)s * D + d0);
        const float4 cs1 = *reinterpret_cast<const float4 *>(conv_scale + (size_t)s * D + d0 + 4u);
        const float cs[8] = { cs0.x, cs0.y, cs0.z, cs0.w, cs1.x, cs1.y, cs1.z, cs1.w };
        float nv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) nv[j] = (v[j] * rc) * cs[j];
        const size_t at = grow + (size_t)s * D + d0;
        *reinterpret_cast<uint4 *>(gated + at) = pack8(v);
        *reinterpret_cast<uint4 *>(normed + at) = pack8(nv);
    }
}

/* ---- Zero-copy Planar PLE dilated conv + part_sq refresh (Grid: (16, 4, sub), Block: 128) ---- */
__global__ void __launch_bounds__(128) q4_ple_conv_planar_sq_kernel(
    const uint16_t *__restrict__ ple_tail, /* [9, 8192] BF16 */
    const uint16_t *__restrict__ normed,   /* [sub, 8192] BF16 */
    const float    *__restrict__ weight,   /* [8192, 4] F32 */
    const uint16_t *__restrict__ gated,    /* [sub, 8192] BF16 */
    uint16_t       *__restrict__ h_planar,
    float          *__restrict__ part_sq,
    uint32_t        row_off,
    uint32_t        h_row_stride,
    uint32_t        h_stream_stride,
    uint32_t        D
) {
    __shared__ float sm[4];
    const uint32_t nb = blockIdx.x;
    const uint32_t s = blockIdx.y;
    const uint32_t r = blockIdx.z;
    const uint32_t d = nb * 128u + threadIdx.x;
    const uint32_t c = s * D + d;
    const size_t wide = (size_t)4u * D;

    const float4 w4 = *reinterpret_cast<const float4 *>(weight + (size_t)c * 4u);
    const float wf[4] = { w4.x, w4.y, w4.z, w4.w };
    float acc = 0.0f;
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const uint32_t idx = r + t * 3u;
        const uint16_t cv = (idx < 9u)
            ? ple_tail[(size_t)idx * wide + c]
            : normed[(size_t)(idx - 9u) * wide + c];
        acc = fmaf(q4_bf16_to_f32(cv), wf[t], acc);
    }
    const float res = q4_bf16_to_f32(gated[(size_t)r * wide + c])
                    + q4_round_bf16(q4_silu(q4_round_bf16(acc)));
    const size_t h_idx = (size_t)s * h_stream_stride + (size_t)(row_off + r) * h_row_stride + d;
    const uint16_t h_new = q4_f32_to_bf16(q4_bf16_to_f32(h_planar[h_idx]) + q4_round_bf16(res));
    h_planar[h_idx] = h_new;

    const float vf = q4_bf16_to_f32(h_new);
    float wsum = q4_wave_sum(vf * vf);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = wsum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        part_sq[((size_t)(row_off + r) * 4u + s) * 16u + nb] = sm[0] + sm[1] + sm[2] + sm[3];
    }
}

/* ---- PLE Host Hashing + Async Overlap Pipeline Helpers ---- */
static inline void q4_ple_hash_slots(
    Q4Backend *be, const uint32_t *c_sids, const uint32_t *c_rc, uint32_t c_nslots,
    const uint32_t *c_toks, int is_verify, uint32_t *out_ple_ids
) {
    uint32_t ro = 0u;
    for (uint32_t b = 0u; b < c_nslots; ++b) {
        Q4HipSlot *sl = &be->slots[c_sids[b]];
        const uint32_t rc = c_rc[b];
        int64_t next_hist[Q4_NGRAM_CTX];
        if (is_verify && rc <= Q4_MAX_VERIFY_ROWS) {
            int64_t cur[Q4_NGRAM_CTX] = { sl->ngram_hist[0], sl->ngram_hist[1] };
            for (uint32_t r = 0u; r < rc; ++r) {
                q4_ple_hash_ids(&be->cfg.ple, cur, c_toks + ro + r, 1u,
                                out_ple_ids + (size_t)(ro + r) * Q4_NGRAM_HEADS, next_hist);
                cur[0] = next_hist[0]; cur[1] = next_hist[1];
                sl->replay_ngram_hist[r][0] = cur[0];
                sl->replay_ngram_hist[r][1] = cur[1];
            }
            sl->ngram_hist[0] = cur[0]; sl->ngram_hist[1] = cur[1];
        } else {
            q4_ple_hash_ids(&be->cfg.ple, sl->ngram_hist, c_toks + ro, rc,
                            out_ple_ids + (size_t)ro * Q4_NGRAM_HEADS, next_hist);
            sl->ngram_hist[0] = next_hist[0]; sl->ngram_hist[1] = next_hist[1];
        }
        ro += rc;
    }
}

static inline void q4_ple_wait_h2d_and_prefetch_next(
    Q4Backend *be, uint32_t M, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t cur = be->ple_cur_buf & 1u;
    if (be->ple_async_inflight) {
        q4_st_gather_ple_wait(be->st_ref);
        be->ple_async_inflight = 0;
        if (be->ple_use_armed[cur]) {
            (void)hipStreamWaitEvent(be->ple_stream, be->ple_use_done[cur], 0);
        }
        (void)hipMemcpyAsync(be->d_ple_emb_buf[cur], be->h_ple_pinned_buf[cur],
                             (size_t)M * D * 2u, hipMemcpyHostToDevice, be->ple_stream);
        (void)hipEventRecord(be->ple_ready_ev[cur], be->ple_stream);
        be->ple_h2d_armed[cur] = 1u;
        (void)hipStreamWaitEvent(stream, be->ple_ready_ev[cur], 0);
    }
    if (be->ple_next.active && be->st_ref != nullptr && be->st_ref->ple_num_shards > 0u) {
        const uint32_t nb = be->ple_next.buf_idx & 1u;
        if (be->ple_h2d_armed[nb]) {
            (void)hipEventSynchronize(be->ple_ready_ev[nb]);
            be->ple_h2d_armed[nb] = 0u;
        }
        uint32_t nsid = be->ple_next.slot_id;
        uint32_t ncnt = be->ple_next.count;
        q4_ple_hash_slots(be, &nsid, &ncnt, 1u, be->ple_next.toks, 0, be->h_step_pinned->ple_ids[nb]);
        q4_st_gather_ple_start(be->st_ref, be->h_step_pinned->ple_ids[nb],
                               ncnt * Q4_NGRAM_HEADS, be->h_ple_pinned_buf[nb]);
        be->ple_async_inflight = 1;
        be->ple_next.active = 0;
    }
}

static inline void q4_launch_ple_planar(
    Q4Backend *be, uint16_t *h_planar, float *part_sq,
    const uint32_t *slot_ids, const uint32_t *row_counts, uint32_t num_slots,
    uint32_t M, uint32_t h_rs, uint32_t h_ss, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t wide = 4u * D;
    const uint32_t cur = be->ple_cur_buf & 1u;
    q4_ple_wait_h2d_and_prefetch_next(be, M, stream);
    const uint16_t *ple_emb = be->d_ple_emb_buf[cur];

    constexpr uint32_t SUB_CAP = 1024u; /* ~54 MiB total < 64 MiB MALL */
    uint32_t ro = 0u;
    for (uint32_t b = 0u; b < num_slots; ++b) {
        Q4HipSlot *sl = &be->slots[slot_ids[b]];
        const uint32_t rc = row_counts[b];
        for (uint32_t s0 = 0u; s0 < rc; s0 += SUB_CAP) {
            const uint32_t sc = (rc - s0 < SUB_CAP) ? (rc - s0) : SUB_CAP;
            const size_t q_off = (((size_t)sc * D + 255u) & ~size_t(255u))
                               + (((size_t)sc * sizeof(float) + 255u) & ~size_t(255u));
            uint16_t *p_kv = reinterpret_cast<uint16_t *>(be->w10.arena + q_off);
            uint16_t *p_gated = p_kv + (size_t)sc * 5u * D;
            uint16_t *p_normed = p_gated + (size_t)sc * wide;

            const Q4DevProj *kvp = &be->ple.kv_proj;
            void *kv_out = p_kv;
            if (kvp->kind != Q4_PROJ_INT8_W128_TILED
                || !q4_project_tiled_i8_w128_prefill<0>(
                    ple_emb + (size_t)(ro + s0) * D, &kvp, &kv_out, 1u, sc, &be->w10, stream)) {
                q4_project<0>(ple_emb + (size_t)(ro + s0) * D, be->ple.kv_proj, p_kv, be->d_xh, sc, stream);
            }
            q4_ple_gate_planar_kernel<<<dim3(4u, sc), 256, 0, stream>>>(
                p_kv, h_planar, be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm,
                p_gated, p_normed, ro + s0, h_rs, h_ss, D, be->cfg.rms_norm_eps
            );
            q4_ple_conv_planar_sq_kernel<<<dim3(D / 128u, 4u, sc), 128, 0, stream>>>(
                sl->ple_tail, p_normed, be->ple.conv_w, p_gated, h_planar, part_sq, ro + s0, h_rs, h_ss, D
            );
            if (sc >= 9u) {
                (void)hipMemcpyAsync(sl->ple_tail, p_normed + (size_t)(sc - 9u) * wide,
                                     (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
            } else {
                const uint32_t keep = 9u - sc;
                (void)hipMemcpyAsync(p_gated, sl->ple_tail + (size_t)sc * wide,
                                     (size_t)keep * wide * 2u, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(sl->ple_tail, p_gated,
                                     (size_t)keep * wide * 2u, hipMemcpyDeviceToDevice, stream);
                (void)hipMemcpyAsync(sl->ple_tail + (size_t)keep * wide, p_normed,
                                     (size_t)sc * wide * 2u, hipMemcpyDeviceToDevice, stream);
            }
        }
        ro += rc;
    }
    (void)hipEventRecord(be->ple_use_done[cur], stream);
    be->ple_use_armed[cur] = 1u;
}

static inline void q4_launch_ple_legacy(
    Q4Backend *be, uint16_t *h_cur, const uint32_t *slot_ids, const uint32_t *row_counts,
    uint32_t num_slots, uint32_t M, bool use_meta, int is_verify, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t wide = be->cfg.hc_count * D;
    q4_project<0>(be->d_ple_emb, be->ple.kv_proj, be->d_ple_kv, be->d_xh, M, stream);
    q4_ple_gate_kernel<<<dim3(be->cfg.hc_count, M), 256, 0, stream>>>(
        be->d_ple_kv, h_cur, be->ple.key_norm, be->ple.query_norm, be->ple.conv_norm,
        be->d_ple_gated, be->d_ple_normed, be->cfg.hc_count, D, be->cfg.rms_norm_eps
    );
    if (use_meta) {
        dim3 pg(wide / 256u, num_slots);
        if (is_verify)
            q4_ple_conv_meta_kernel<1><<<pg, 256, 0, stream>>>(
                be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur,
                be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
        else
            q4_ple_conv_meta_kernel<0><<<pg, 256, 0, stream>>>(
                be->d_ple_normed, be->ple.conv_w, be->d_ple_gated, h_cur,
                be->d_slot_meta, wide, Q4_MAX_VERIFY_ROWS);
    } else {
        uint32_t ro = 0u;
        for (uint32_t b = 0u; b < num_slots; ++b) {
            Q4HipSlot *sl = &be->slots[slot_ids[b]];
            uint32_t rc = row_counts[b];
            (void)hipMemcpyAsync(be->d_ple_conv_in, sl->ple_tail, (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
            (void)hipMemcpyAsync(be->d_ple_conv_in + (size_t)9u * wide, be->d_ple_normed + (size_t)ro * wide,
                                 (size_t)rc * wide * 2u, hipMemcpyDeviceToDevice, stream);
            q4_ple_conv_kernel<<<(uint32_t)(((size_t)rc * wide + 255u) / 256u), 256, 0, stream>>>(
                be->d_ple_conv_in, be->ple.conv_w, be->d_ple_gated + (size_t)ro * wide,
                h_cur + (size_t)ro * wide, rc, wide, 4u, 3u
            );
            (void)hipMemcpyAsync(sl->ple_tail, be->d_ple_conv_in + (size_t)rc * wide,
                                 (size_t)9u * wide * 2u, hipMemcpyDeviceToDevice, stream);
            ro += rc;
        }
    }
}

static inline void q4_launch_embed_step(
    Q4Backend *be, uint32_t M, bool use_planar, uint32_t h_rs, uint32_t h_ss, hipStream_t stream
) {
    const uint32_t D = be->cfg.hidden_size;
    if (use_planar) {
        dim3 eg(D / 128u, M);
        if (be->embed_kind == Q4_PROJ_INT8_W32)
            q4_embed_int8_w32_planar_sq_kernel<<<eg, 128, 0, stream>>>(
                (const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales,
                be->d_token_ids, be->d_h, be->d_part_sq, M, D, h_rs, h_ss);
        else
            q4_embed_bf16_planar_sq_kernel<<<eg, 128, 0, stream>>>(
                (const uint16_t *)be->embed_w, be->d_token_ids, be->d_h, be->d_part_sq, M, D, h_rs, h_ss);
    } else if (be->embed_kind == Q4_PROJ_INT8_W32) {
        q4_embed_int8_w32_kernel<<<M, 256, 0, stream>>>(
            (const int8_t *)be->embed_w, (const uint16_t *)be->embed_scales,
            be->d_token_ids, be->d_h, M, be->cfg.hc_count, D);
    } else {
        q4_embed_bf16_kernel<<<M, 256, 0, stream>>>(
            (const uint16_t *)be->embed_w, be->d_token_ids, be->d_h, M, be->cfg.hc_count, D);
    }
}

static inline void q4_launch_qsa_prefill_slots(
    Q4Backend *be, const Q4DevLayer &L, const uint16_t *qsa_v_buf,
    const uint32_t *slot_ids, const uint32_t *pos_offsets,
    const uint32_t *row_counts, uint32_t num_slots, size_t kv_l, size_t idx_rl, size_t idx_pl,
    int is_sparse, float attn_scale, hipStream_t stream
) {
    uint32_t ro = 0u;
    for (uint32_t b = 0u; b < num_slots; ++b) {
        Q4HipSlot *sl = &be->slots[slot_ids[b]];
        uint32_t rc = row_counts[b];
        if (be->w10.arena != nullptr && be->cfg.rotary_dim == 64u) {
            q4_w10_qsa_prefill_v2(
                be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u,
                be->d_z + (size_t)ro * be->qsa_kv_heads * 256u,
                qsa_v_buf + (size_t)ro * be->qsa_kv_heads * 256u,
                be->d_idx_qkv + (size_t)ro * 640u,
                L.qsa.q_norm, L.qsa.k_norm, L.qsa.iq_norm, L.qsa.ik_norm,
                sl->qsa_k + kv_l, sl->qsa_v + kv_l,
                sl->qsa_idx_raw + idx_rl, sl->qsa_idx_pooled + idx_pl,
                be->d_pos + ro, be->d_attn_out + (size_t)ro * be->qsa_q_heads * 256u,
                rc, pos_offsets[b], be->qsa_q_heads, be->qsa_kv_heads,
                be->cfg.indexer_n_heads, be->max_seq_len, is_sparse,
                attn_scale, be->cfg.rope_theta, be->cfg.rms_norm_eps, &be->w10, stream);
        } else {
            const float neg_log2_theta = -log2f(be->cfg.rope_theta);
            uint16_t *q_bf16_buf = reinterpret_cast<uint16_t *>(be->d_q_f32);
            dim3 pgrid(be->qsa_q_heads + 2u * be->qsa_kv_heads + 1u, rc);
            q4_qsa_prep_fused_kernel<1><<<pgrid, 256, 0, stream>>>(
                be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u, be->d_z + (size_t)ro * be->qsa_kv_heads * 256u,
                qsa_v_buf + (size_t)ro * be->qsa_kv_heads * 256u, be->d_idx_qkv + (size_t)ro * 640u,
                L.qsa.q_norm, L.qsa.k_norm, L.qsa.ik_norm, be->d_pos + ro,
                q_bf16_buf + (size_t)ro * be->qsa_q_heads * 256u, sl->qsa_k + kv_l, sl->qsa_v + kv_l,
                sl->qsa_idx_raw + idx_rl, sl->qsa_idx_pooled + idx_pl, rc, be->qsa_q_heads, be->qsa_kv_heads,
                be->cfg.indexer_n_heads, be->cfg.rotary_dim, be->max_seq_len, neg_log2_theta,
                be->cfg.rms_norm_eps, (rc == 1u) ? 1u : 0u);
            if (rc > 1u) {
                q4_qsa_idx_pool_only_kernel<<<rc, 128, 0, stream>>>(
                    sl->qsa_idx_raw + idx_rl, L.qsa.ik_norm, be->d_pos + ro, sl->qsa_idx_pooled + idx_pl,
                    rc, be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
            }
            if (is_sparse) {
                q4_qsa_idx_q_kernel<<<rc * be->cfg.indexer_n_heads, 128, 0, stream>>>(
                    be->d_idx_qkv + (size_t)ro * 640u, L.qsa.iq_norm, be->d_pos + ro,
                    be->d_idx_q_f32 + (size_t)ro * 512u, rc, be->cfg.indexer_n_heads,
                    be->cfg.rotary_dim, be->cfg.rope_theta, be->cfg.rms_norm_eps);
            }
            q4_w10_qsa_prefill(
                q_bf16_buf + (size_t)ro * be->qsa_q_heads * 256u, 1,
                be->d_qkv + (size_t)ro * be->qsa_q_heads * 512u,
                is_sparse ? (be->d_idx_q_f32 + (size_t)ro * 512u) : nullptr,
                sl->qsa_k + kv_l, sl->qsa_v + kv_l, sl->qsa_idx_pooled + idx_pl,
                be->d_pos + ro, be->d_attn_out + (size_t)ro * be->qsa_q_heads * 256u,
                rc, pos_offsets[b], be->qsa_q_heads, be->qsa_kv_heads, be->max_seq_len,
                is_sparse, attn_scale, &be->w10, stream);
        }
        ro += rc;
    }
}

static inline SfStatus q4_ple_stage_chunk(
    Q4Backend *be, const uint32_t *c_sids, const uint32_t *c_rc, uint32_t c_nslots,
    const uint32_t *c_toks, uint32_t M, uint32_t bi, int is_verify, bool use_async_ple,
    const Q4PleNextPrefetch *next_pf, char *err, size_t err_cap
) {
    if (!be->ple.enabled || be->st_ref == nullptr || be->st_ref->ple_num_shards == 0u) return SF_OK;
    Q4StepHostBuf *hb = be->h_step_pinned;
    if (use_async_ple) {
        be->ple_cur_buf = bi;
        if (!be->ple_async_inflight) {
            if (be->ple_h2d_armed[bi]) {
                Q4_HIP_CK(hipEventSynchronize(be->ple_ready_ev[bi]), err, err_cap);
                be->ple_h2d_armed[bi] = 0u;
            }
            q4_ple_hash_slots(be, c_sids, c_rc, c_nslots, c_toks, 0, hb->ple_ids[bi]);
            q4_st_gather_ple_start(be->st_ref, hb->ple_ids[bi], M * Q4_NGRAM_HEADS, be->h_ple_pinned_buf[bi]);
            be->ple_async_inflight = 1;
        }
        if (next_pf != nullptr) be->ple_next = *next_pf;
        else be->ple_next.active = 0;
        return SF_OK;
    }
    if (be->ple_h2d_armed[0]) {
        Q4_HIP_CK(hipEventSynchronize(be->ple_ready_ev[0]), err, err_cap);
        be->ple_h2d_armed[0] = 0u;
    }
    q4_ple_hash_slots(be, c_sids, c_rc, c_nslots, c_toks, is_verify, hb->ple_ids[0]);
    q4_st_gather_ple_bf16(be->st_ref, hb->ple_ids[0], M * Q4_NGRAM_HEADS, be->h_ple_pinned);
    return SF_OK;
}

static inline uint32_t q4_prefill_first_chunk(uint32_t rem, uint32_t step_max) {
    if (rem <= step_max || step_max < 2048u) return (rem > step_max) ? step_max : rem;
    uint32_t r = rem % step_max;
    if (r == 0u) r = step_max;
    if (r < 2048u) r = 2048u;
    r = (r + 255u) & ~255u;
    if (r > step_max) r = step_max;
    return (r > rem) ? rem : r;
}

#endif /* Q4_HIP_PREFILL_PLANAR_HPP */
