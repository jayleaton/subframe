/*
 * q4_tp2_df_bigram.hpp — Fast 16-wave vectorized 1-step-prefetched DFlash2 bigram chain decode,
 * zero-DMA mapped-host absorb tap gather, and by-value GDN/PLE verify commit (0 H2D copyBuffer).
 */
#ifndef Q4_TP2_DF_BIGRAM_HPP
#define Q4_TP2_DF_BIGRAM_HPP

#include "q4_hip_dflash.hpp"

/* 16-wave (512T) vectorized uint4 bigram decode with 1-step-ahead succ_cb prefetch + parallel warp argmax/expf. */
__global__ void __launch_bounds__(512) q4_tp2_df_bigram_decode_k(
    const uint16_t        *__restrict__ pred_cb,
    const uint16_t        *__restrict__ succ_cb,
    const Q4DfProposeArgs *__restrict__ args,
    const uint32_t        *__restrict__ cand_ids,
    const float           *__restrict__ cand_vals,
    const float           *__restrict__ sel_proj,
    uint32_t              *__restrict__ out_tokens,
    float                 *__restrict__ out_confs,
    uint32_t               batch_w,
    uint32_t               top_k,
    uint32_t               vocab_size
) {
    __shared__ __attribute__((aligned(16))) float s_wp[256];
    __shared__ float    s_scores[16];
    __shared__ uint32_t s_toks[16];

    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t K = (top_k <= 16u) ? top_k : 16u;

    if (pred_cb == nullptr || succ_cb == nullptr) {
        if (tid < batch_w) {
            const uint32_t row = b * batch_w + tid;
            out_tokens[row] = cand_ids[(size_t)row * top_k];
            out_confs[row] = 0.5f;
        }
        return;
    }

    const float temp = args->slot_temp[b];
    const uint64_t seed = args->slot_seed[b];
    const uint64_t pos0 = (uint64_t)args->slot_pos0[b];
    const bool sampled = (temp > 0.0f);
    const float inv_temp = sampled ? (1.0f / fmaxf(temp, 1e-6f)) : 1.0f;

    auto load_wp = [&](uint32_t parent, uint32_t row) __attribute__((always_inline)) {
        if (parent < vocab_size) {
            const uint4 pv = *reinterpret_cast<const uint4 *>(pred_cb + (size_t)parent * 256u + lane * 8u);
            const float4 s0 = *reinterpret_cast<const float4 *>(sel_proj + (size_t)row * 256u + lane * 8u);
            const float4 s1 = *reinterpret_cast<const float4 *>(sel_proj + (size_t)row * 256u + lane * 8u + 4u);
            const float4 o0 = make_float4(
                __uint_as_float((pv.x & 0xFFFFu) << 16u) * s0.x,
                __uint_as_float(pv.x & 0xFFFF0000u) * s0.y,
                __uint_as_float((pv.y & 0xFFFFu) << 16u) * s0.z,
                __uint_as_float(pv.y & 0xFFFF0000u) * s0.w);
            const float4 o1 = make_float4(
                __uint_as_float((pv.z & 0xFFFFu) << 16u) * s1.x,
                __uint_as_float(pv.z & 0xFFFF0000u) * s1.y,
                __uint_as_float((pv.w & 0xFFFFu) << 16u) * s1.z,
                __uint_as_float(pv.w & 0xFFFF0000u) * s1.w);
            *reinterpret_cast<float4 *>(&s_wp[lane * 8u]) = o0;
            *reinterpret_cast<float4 *>(&s_wp[lane * 8u + 4u]) = o1;
        } else {
            *reinterpret_cast<float4 *>(&s_wp[lane * 8u]) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4 *>(&s_wp[lane * 8u + 4u]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    const uint32_t row0 = b * batch_w;
    uint32_t tok_cur = (wave < K) ? cand_ids[(size_t)row0 * top_k + wave] : 0u;
    uint4 sc_cur = (wave < K && tok_cur < vocab_size)
        ? *reinterpret_cast<const uint4 *>(succ_cb + (size_t)tok_cur * 256u + lane * 8u)
        : make_uint4(0u, 0u, 0u, 0u);
    if (wave == 0u) load_wp(args->anchors[b], row0);
    __syncthreads();

    for (uint32_t d = 0u; d < batch_w; ++d) {
        const uint32_t row = row0 + d;
        uint32_t tok_nxt = 0u;
        uint4 sc_nxt = make_uint4(0u, 0u, 0u, 0u);
        if (d + 1u < batch_w && wave < K) {
            tok_nxt = cand_ids[(size_t)(row + 1u) * top_k + wave];
            if (tok_nxt < vocab_size)
                sc_nxt = *reinterpret_cast<const uint4 *>(succ_cb + (size_t)tok_nxt * 256u + lane * 8u);
        }
        if (wave < K) {
            float prod = 0.0f;
            if (tok_cur < vocab_size) {
                const float4 w0 = *reinterpret_cast<const float4 *>(&s_wp[lane * 8u]);
                const float4 w1 = *reinterpret_cast<const float4 *>(&s_wp[lane * 8u + 4u]);
                prod = fmaf(w0.x, __uint_as_float((sc_cur.x & 0xFFFFu) << 16u), prod);
                prod = fmaf(w0.y, __uint_as_float(sc_cur.x & 0xFFFF0000u), prod);
                prod = fmaf(w0.z, __uint_as_float((sc_cur.y & 0xFFFFu) << 16u), prod);
                prod = fmaf(w0.w, __uint_as_float(sc_cur.y & 0xFFFF0000u), prod);
                prod = fmaf(w1.x, __uint_as_float((sc_cur.z & 0xFFFFu) << 16u), prod);
                prod = fmaf(w1.y, __uint_as_float(sc_cur.z & 0xFFFF0000u), prod);
                prod = fmaf(w1.z, __uint_as_float((sc_cur.w & 0xFFFFu) << 16u), prod);
                prod = fmaf(w1.w, __uint_as_float(sc_cur.w & 0xFFFF0000u), prod);
            }
            const float edge = q4_wave_sum(prod);
            if (lane == 0u) {
                const float raw = cand_vals[(size_t)row * top_k + wave] + edge;
                const uint64_t key_base = sampled ? q4_sampling_key_base(seed, pos0 + (uint64_t)d) : 0ULL;
                s_scores[wave] = sampled ? (raw * inv_temp + 0.7f * q4_gumbel_keyed(key_base, tok_cur)) : raw;
                s_toks[wave] = tok_cur;
            }
        }
        __syncthreads();

        if (wave == 0u) {
            const float my_sc = (lane < K) ? s_scores[lane] : -1e30f;
            float b_sc = my_sc;
            uint32_t b_k = (lane < K) ? lane : 0u;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float o_sc = __shfl_xor(b_sc, off, 32);
                const uint32_t o_k = __shfl_xor(b_k, off, 32);
                if (o_sc > b_sc || (o_sc == b_sc && o_k < b_k)) { b_sc = o_sc; b_k = o_k; }
            }
            const uint32_t best_tok = (b_sc > -1e30f) ? s_toks[b_k] : s_toks[0];
            float sum_exp = (lane < K) ? expf(my_sc - b_sc) : 0.0f;
            sum_exp += __shfl_xor(sum_exp, 8, 32);
            sum_exp += __shfl_xor(sum_exp, 4, 32);
            sum_exp += __shfl_xor(sum_exp, 2, 32);
            sum_exp += __shfl_xor(sum_exp, 1, 32);
            if (lane == 0u) {
                out_tokens[row] = best_tok;
                out_confs[row] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            }
            if (d + 1u < batch_w) load_wp(best_tok, row + 1u);
        }
        if (d + 1u < batch_w) {
            __syncthreads();
            tok_cur = tok_nxt;
            sc_cur = sc_nxt;
        }
    }
}

/* Zero-DMA mapped-host absorb tap gather: bx==0 && by==0 copies Q4DfAbsorbArgs into HBM d_abs_args. */
__global__ void __launch_bounds__(256) q4_tp2_df_gather_taps_batch_k(
    const Q4DfAbsorbArgs *__restrict__ abs_map,
    Q4DfAbsorbArgs       *__restrict__ abs_dst,
    uint16_t             *__restrict__ ctx_out,
    uint32_t             *__restrict__ pos_out,
    uint32_t              ring_rows,
    uint32_t              row_u16
) {
    const Q4DfAbsorbArgs *args = (abs_map != nullptr) ? abs_map : abs_dst;
    if (abs_map != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        constexpr uint32_t n_u32 = (uint32_t)(sizeof(Q4DfAbsorbArgs) >> 2u);
        const uint32_t *ms = reinterpret_cast<const uint32_t *>(abs_map);
        uint32_t *md = reinterpret_cast<uint32_t *>(abs_dst);
        for (uint32_t i = threadIdx.x; i < n_u32; i += 256u) md[i] = ms[i];
    }
    const uint32_t r = blockIdx.y;
    if (r >= args->total_want) return;
    const uint32_t b = args->slot_of_row[r];
    const uint32_t lr = r - args->row_off[b];
    const uint32_t gp = args->kv_start[b] + lr;
    const uint32_t rp = gp % ring_rows;
    if (blockIdx.x == 0u && threadIdx.x == 0u) pos_out[r] = gp;
    const uint32_t row_u4 = row_u16 >> 3u;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < row_u4) {
        reinterpret_cast<uint4 *>(ctx_out + (size_t)r * row_u16)[idx] =
            reinterpret_cast<const uint4 *>(args->tap_ring[b] + (size_t)rp * row_u16)[idx];
    }
}

/* By-value GDN conv + PLE tail commit/rollback: passes Q4SlotCommitMeta in AQL kernarg (0 hipMemcpyAsync!). */
__global__ void __launch_bounds__(256) q4_tp2_gdn_conv_ple_commit_val_k(
    Q4SlotCommitMeta cm,
    uint32_t         conv_le_u4,
    uint32_t         ple_tail_u4,
    uint32_t         ple_row_u4,
    uint32_t         max_verify,
    uint32_t         num_gdn_layers = 30u
) {
    const uint32_t seg = blockIdx.x;
    const uint32_t b = blockIdx.z;
    if (b >= cm.num_slots) return;
    const uint32_t acc = cm.acc[b];
    const uint32_t rc = cm.replay_cnt[b];
    const uint32_t idx = blockIdx.y * 256u + threadIdx.x;
    if (seg < num_gdn_layers) {
        if (idx >= conv_le_u4 || cm.gdn_conv[b] == nullptr) return;
        uint4 *dst = reinterpret_cast<uint4 *>(cm.gdn_conv[b]) + (size_t)seg * conv_le_u4;
        if (acc == 0u) {
            if (!cm.has_snap[b]) return;
            dst[idx] = (reinterpret_cast<const uint4 *>(cm.gdn_conv_snap[b]) + (size_t)seg * conv_le_u4)[idx];
        } else if (acc < rc) {
            dst[idx] = (reinterpret_cast<const uint4 *>(cm.gdn_conv_rep[b])
                        + ((size_t)seg * max_verify + (size_t)(acc - 1u)) * conv_le_u4)[idx];
        }
        return;
    }
    if (idx >= ple_tail_u4 || cm.ple_tail[b] == nullptr) return;
    uint4 *dst = reinterpret_cast<uint4 *>(cm.ple_tail[b]);
    if (acc == 0u) {
        if (!cm.has_snap[b]) return;
        dst[idx] = reinterpret_cast<const uint4 *>(cm.ple_tail_snap[b])[idx];
    } else if (acc < rc) {
        dst[idx] = reinterpret_cast<const uint4 *>(cm.ple_tail_rep[b])[(size_t)acc * ple_row_u4 + idx];
    }
}

/* Fused last-layer DFlash2 P2P FP16 AR + branch-1 dyn_conv + final RMSNorm + 16x FWHT-128 head_screen rot_in_f16. */
__global__ void __launch_bounds__(256) q4_tp2_df_dyn_conv_rms_ar_rot_k(
    const uint16_t *__restrict__ local_f16, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t rank, size_t slot_u16,
    const uint16_t *__restrict__ dyn, const uint16_t *__restrict__ base_k,
    uint16_t *__restrict__ h_inout, const float *__restrict__ next_w, uint16_t *__restrict__ out_xn,
    const __half *__restrict__ rot_suh, __half *__restrict__ rot_xh, float *__restrict__ rot_gsum,
    uint32_t block_rows, float eps
) {
    __shared__ float smem[8];
    __shared__ uint16_t s_xn[2048];
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        const uint32_t ep = __scoped_atomic_load_n(dev_epoch + 48u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s_ep = ep;
        if (blockIdx.x == 0u) {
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

    auto unpack_f16 = [](uint4 u, float (&v)[8]) __attribute__((always_inline)) {
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2 *>(&w[i]));
            v[2 * i + 0] = f.x; v[2 * i + 1] = f.y;
        }
    };
    const uint32_t t = blockIdx.x, c0 = threadIdx.x * 8u;
    const uint16_t *peer_f16 = local_recv_base + (size_t)(s_ep & 1u) * slot_u16;
    const uint32_t g = c0 >> 4u;
    const uint16_t *dr = dyn + (size_t)t * 512u;
    const float d0 = q4_bf16_to_f32(dr[256u + g]);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(base_k + 4096u + c0);
    const uint4 rr  = *reinterpret_cast<const uint4 *>(h_inout + (size_t)t * 2048u + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
    float lv0[8], pv0[8], acc[8];
    unpack_f16(*reinterpret_cast<const uint4 *>(local_f16 + (size_t)t * 2048u + c0), lv0);
    unpack_f16(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)t * 2048u + c0), pv0);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float x0 = q4_round_bf16((rank == 0u) ? (lv0[j] + pv0[j]) : (pv0[j] + lv0[j]));
        acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * x0;
    }
    const uint32_t local_r = t % block_rows;
    if (local_r >= 1u) {
        const float d1 = q4_bf16_to_f32(dr[384u + g]);
        const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + 6144u + c0);
        const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
        float lv1[8], pv1[8];
        unpack_f16(*reinterpret_cast<const uint4 *>(local_f16 + (size_t)(t - 1u) * 2048u + c0), lv1);
        unpack_f16(*reinterpret_cast<const uint4 *>(peer_f16 + (size_t)(t - 1u) * 2048u + c0), pv1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float x1 = q4_round_bf16((rank == 0u) ? (lv1[j] + pv1[j]) : (pv1[j] + lv1[j]));
            acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, x1, acc[j]);
        }
    }
    uint16_t yh[8];
    float vf[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint16_t b = q4_f32_to_bf16(acc[j] + q4_bf16_to_f32(rp[j]));
        yh[j] = b; vf[j] = q4_bf16_to_f32(b); ss = fmaf(vf[j], vf[j], ss);
    }
    *reinterpret_cast<uint4 *>(h_inout + (size_t)t * 2048u + c0) = *reinterpret_cast<const uint4 *>(yh);
    if (local_r == 0u) return;
    const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(next_w + c0);
    const float4 w1 = *reinterpret_cast<const float4 *>(next_w + c0 + 4u);
    uint16_t yo[8] = {
        q4_f32_to_bf16((vf[0] * inv) * w0.x), q4_f32_to_bf16((vf[1] * inv) * w0.y),
        q4_f32_to_bf16((vf[2] * inv) * w0.z), q4_f32_to_bf16((vf[3] * inv) * w0.w),
        q4_f32_to_bf16((vf[4] * inv) * w1.x), q4_f32_to_bf16((vf[5] * inv) * w1.y),
        q4_f32_to_bf16((vf[6] * inv) * w1.z), q4_f32_to_bf16((vf[7] * inv) * w1.w)
    };
    const uint32_t out_r = (t / block_rows) * (block_rows - 1u) + (local_r - 1u);
    *reinterpret_cast<uint4 *>(out_xn + (size_t)out_r * 2048u + c0) = *reinterpret_cast<const uint4 *>(yo);
    *reinterpret_cast<uint4 *>(s_xn + c0) = *reinterpret_cast<const uint4 *>(yo);
    __syncthreads();

    const int wave = (int)(threadIdx.x >> 5u), lane = (int)(threadIdx.x & 31u);
    constexpr float kHadScale = 0.08838834764831845f;
    auto to_f16_ftz = [](float f) __attribute__((always_inline)) -> uint16_t {
        asm volatile("" : "+v"(f));
        const uint16_t h = __builtin_bit_cast(uint16_t, __float2half_rn(f));
        return ((h & 0x7fffu) < 0x0400u) ? (uint16_t)(h & 0x8000u) : h;
    };
#pragma unroll
    for (int gp = 0; gp < 2; ++gp) {
        const uint32_t gr = (uint32_t)(wave * 2 + gp);
        const uint32_t col = gr * 128u + (uint32_t)lane * 4u;
        const uint2 xb = *reinterpret_cast<const uint2 *>(s_xn + col);
        const uint2 sb = *reinterpret_cast<const uint2 *>(rot_suh + col);
        const float2 s0 = __half22float2(*reinterpret_cast<const __half2 *>(&sb.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const __half2 *>(&sb.y));
        float v[4] = {
            __uint_as_float((xb.x & 0xFFFFu) << 16u) * s0.x,
            __uint_as_float(xb.x & 0xFFFF0000u) * s0.y,
            __uint_as_float((xb.y & 0xFFFFu) << 16u) * s1.x,
            __uint_as_float(xb.y & 0xFFFF0000u) * s1.y
        };
        const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            const bool neg = (lane & mask) != 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float o = __shfl_xor(v[j], mask, 32);
                v[j] = neg ? (o - v[j]) : (v[j] + o);
            }
        }
        const uint16_t h0 = to_f16_ftz(v[0] * kHadScale), h1 = to_f16_ftz(v[1] * kHadScale);
        const uint16_t h2 = to_f16_ftz(v[2] * kHadScale), h3 = to_f16_ftz(v[3] * kHadScale);
        *reinterpret_cast<uint2 *>(rot_xh + (size_t)out_r * 2048u + col) =
            make_uint2((uint32_t)h0 | ((uint32_t)h1 << 16u), (uint32_t)h2 | ((uint32_t)h3 << 16u));
        float gs = (float)__builtin_bit_cast(_Float16, h0) + (float)__builtin_bit_cast(_Float16, h1)
                 + (float)__builtin_bit_cast(_Float16, h2) + (float)__builtin_bit_cast(_Float16, h3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) gs += __shfl_xor(gs, o, 32);
        if (lane == 0) rot_gsum[(size_t)out_r * 16u + gr] = gs;
    }
}

#endif /* Q4_TP2_DF_BIGRAM_HPP */
