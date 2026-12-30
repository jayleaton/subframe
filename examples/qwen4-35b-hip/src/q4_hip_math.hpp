/*
 * q4_hip_math.hpp — Embedding, Hyper-Connections (HC), PLE gate/conv, and
 * Top-K + exact FP64-accumulated LSE kernels for Qwen4-35B-A3B on RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_MATH_HPP
#define Q4_HIP_MATH_HPP

#include "q4_hip_common.hpp"

/* ---- Block reduction helper (up to 1024 threads = 32 waves) ---- */
static __device__ __forceinline__ float q4_block_sum(float v, float *smem) {
    v = q4_wave_sum(v);
    const int wave = threadIdx.x >> 5;
    const int waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) smem[wave] = v;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < waves; ++w) tot += smem[w];
    return tot;
}

/* ---- Token embedding lookup -> replicate across hc_count streams [rows, 4, D] BF16 ---- */
__global__ void __launch_bounds__(256) q4_embed_bf16_kernel(
    const uint16_t *__restrict__ table,
    const uint32_t *__restrict__ token_ids,
    uint16_t       *__restrict__ h_out,
    uint32_t        rows,
    uint32_t        streams,
    uint32_t        D
) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tok = token_ids[r];
    const uint16_t *src = table + (size_t)tok * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        uint16_t v = src[d];
        for (uint32_t s = 0u; s < streams; ++s) {
            h_out[((size_t)r * streams + s) * D + d] = v;
        }
    }
}

__global__ void __launch_bounds__(256) q4_embed_int8_w32_kernel(
    const int8_t   *__restrict__ table_q,
    const uint16_t *__restrict__ table_s,
    const uint32_t *__restrict__ token_ids,
    uint16_t       *__restrict__ h_out,
    uint32_t        rows,
    uint32_t        streams,
    uint32_t        D
) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint32_t tok = token_ids[r];
    const int8_t   *src_q = table_q + (size_t)tok * D;
    const uint16_t *src_s = table_s + (size_t)tok * (D >> 5u);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float sc = q4_f16_to_f32(src_s[d >> 5u]);
        uint16_t v = q4_f32_to_bf16((float)src_q[d] * sc);
        for (uint32_t s = 0u; s < streams; ++s) {
            h_out[((size_t)r * streams + s) * D + d] = v;
        }
    }
}

/* ---- Hyper-Connection: optional branch inject (h += round(branch * inject_s)) + RMSNorm ---- */
template <int OUT_F16 = 0>
__global__ void __launch_bounds__(256) q4_hc_norm_inject_kernel(
    uint16_t       *__restrict__ h,
    const uint16_t *__restrict__ branch,  /* nullable: if NULL, pure RMSNorm */
    const uint16_t *__restrict__ inject,  /* [rows, streams] BF16 */
    uint16_t       *__restrict__ x_out,   /* [rows, streams, D] BF16 or FP16 */
    const float    *__restrict__ scale,   /* [streams, D] F32 (already 1+w) */
    uint32_t        streams,
    uint32_t        D,
    float           eps
) {
    __shared__ float smem[8];
    const uint32_t s = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const size_t base = ((size_t)r * streams + s) * D;
    const float inj = (branch != nullptr && inject != nullptr)
        ? q4_bf16_to_f32(inject[(size_t)r * streams + s]) : 0.0f;

    const uint32_t d0 = threadIdx.x * 8u;
    float vals[8];
    float sum = 0.0f;
    if (d0 + 8u <= D) {
        const uint4 rh = *reinterpret_cast<const uint4 *>(h + base + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        if (branch != nullptr) {
            const uint4 rb = *reinterpret_cast<const uint4 *>(branch + (size_t)r * D + d0);
            const uint16_t *bp = reinterpret_cast<const uint16_t *>(&rb);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = q4_round_bf16(q4_bf16_to_f32(hp[j]) + q4_round_bf16(q4_bf16_to_f32(bp[j]) * inj));
                vals[j] = v;
                sum = fmaf(v, v, sum);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = q4_bf16_to_f32(hp[j]);
                vals[j] = v;
                sum = fmaf(v, v, sum);
            }
        }
    }
    sum = q4_block_sum(sum, smem);
    const float rinv = rsqrtf(sum / (float)D + eps);
    if (d0 + 8u <= D) {
        const float4 sc0 = *reinterpret_cast<const float4 *>(scale + (size_t)s * D + d0);
        const float4 sc1 = *reinterpret_cast<const float4 *>(scale + (size_t)s * D + d0 + 4u);
        const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
        if (branch != nullptr) {
            uint16_t ho[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ho[j] = q4_f32_to_bf16(vals[j]);
            *reinterpret_cast<uint4 *>(h + base + d0) = *reinterpret_cast<const uint4 *>(ho);
        }
        uint16_t xo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float y = q4_round_bf16((vals[j] * rinv) * sc[j]);
            if constexpr (OUT_F16) xo[j] = __builtin_bit_cast(uint16_t, (_Float16)y);
            else xo[j] = q4_f32_to_bf16(y);
        }
        *reinterpret_cast<uint4 *>(x_out + base + d0) = *reinterpret_cast<const uint4 *>(xo);
    }
}

/* ---- HC gates: z_down [rows, low] F32 -> act [rows, low] BF16; z_inj [rows, streams] F32 -> inject BF16 ---- */
__global__ void __launch_bounds__(256) q4_hc_gates_kernel(
    const float *__restrict__ z_down,
    const float *__restrict__ z_inj,   /* nullable */
    uint16_t    *__restrict__ act,
    uint16_t    *__restrict__ inject,  /* nullable */
    uint32_t     rows,
    uint32_t     low,
    uint32_t     streams
) {
    const uint32_t width = low + ((z_inj != nullptr && inject != nullptr) ? streams : 0u);
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * width) return;
    const size_t r = i / width;
    const uint32_t c = (uint32_t)(i % width);
    if (c < low) {
        const float v = q4_round_bf16(q4_round_bf16(z_down[r * low + c]) / (float)streams);
        act[r * low + c] = q4_f32_to_bf16(q4_silu(v));
    } else {
        const uint32_t s = c - low;
        const float v = q4_round_bf16(q4_round_bf16(z_inj[r * streams + s]) / (float)streams);
        inject[r * streams + s] = q4_f32_to_bf16(2.0f * q4_round_bf16(q4_sigmoid(v)));
    }
}

/* ---- HC mix: mixed[r, d] = mean_s(round(sigmoid(round(g[r, s, d])) * x[r, s, d])) ---- */
__global__ void __launch_bounds__(256) q4_hc_mix_kernel(
    const float    *__restrict__ g,
    const uint16_t *__restrict__ x,
    uint16_t       *__restrict__ mixed,
    uint32_t        rows,
    uint32_t        streams,
    uint32_t        D
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * D) return;
    const size_t r = i / D;
    const uint32_t d = (uint32_t)(i % D);
    float total = 0.0f;
    for (uint32_t s = 0u; s < streams; ++s) {
        size_t at = (r * streams + s) * D + d;
        float gate = q4_round_bf16(q4_sigmoid(q4_round_bf16(g[at])));
        total += q4_round_bf16(gate * q4_bf16_to_f32(x[at]));
    }
    mixed[i] = q4_f32_to_bf16(total / (float)streams);
}

/* ---- PLE gate: block (s, r) computes signed-sqrt gated value + RMS-normed conv input ---- */
__global__ void __launch_bounds__(256) q4_ple_gate_kernel(
    const uint16_t *__restrict__ kv,         /* [rows, 5 * D] BF16 */
    const uint16_t *__restrict__ h,          /* [rows, 4 * D] BF16 */
    const float    *__restrict__ key_scale,  /* [4 * D] F32 */
    const float    *__restrict__ query_scale,/* [4 * D] F32 */
    const float    *__restrict__ conv_scale, /* [4 * D] F32 */
    uint16_t       *__restrict__ gated,      /* [rows, 4 * D] BF16 */
    uint16_t       *__restrict__ normed,     /* [rows, 4 * D] BF16 (conv input) */
    uint32_t        streams,
    uint32_t        D,
    float           eps
) {
    __shared__ float smem[8];
    const uint32_t s = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const size_t wide = (size_t)streams * D;
    const size_t krow = (size_t)r * (wide + D);
    const size_t hrow = (size_t)r * wide;
    float k[8], q[8], v[8];
    float sk = 0.0f, sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = threadIdx.x + (uint32_t)j * 256u;
        k[j] = q[j] = v[j] = 0.0f;
        if (d < D) {
            k[j] = q4_bf16_to_f32(kv[krow + (size_t)s * D + d]);
            q[j] = q4_bf16_to_f32(h[hrow + (size_t)s * D + d]);
            v[j] = q4_bf16_to_f32(kv[krow + wide + d]);
            sk += k[j] * k[j];
            sq += q[j] * q[j];
        }
    }
    const float rk = rsqrtf(q4_block_sum(sk, smem) / (float)D + eps);
    const float rq = rsqrtf(q4_block_sum(sq, smem) / (float)D + eps);
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = threadIdx.x + (uint32_t)j * 256u;
        if (d < D) {
            float kn = q4_round_bf16((k[j] * rk) * key_scale[(size_t)s * D + d]);
            float qn = q4_round_bf16((q[j] * rq) * query_scale[(size_t)s * D + d]);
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
        sc += v[j] * v[j];
    }
    const float rc = rsqrtf(q4_block_sum(sc, smem) / (float)D + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t d = threadIdx.x + (uint32_t)j * 256u;
        if (d < D) {
            size_t at = hrow + (size_t)s * D + d;
            gated[at] = q4_f32_to_bf16(v[j]);
            normed[at] = q4_f32_to_bf16((v[j] * rc) * conv_scale[(size_t)s * D + d]);
        }
    }
}

/* ---- PLE dilated causal conv: out = h + gated + silu(conv(cin)) ---- */
__global__ void __launch_bounds__(256) q4_ple_conv_kernel(
    const uint16_t *__restrict__ cin,    /* [tail + rows, wide] BF16 */
    const float    *__restrict__ weight, /* [wide, taps] F32 */
    const uint16_t *__restrict__ gated,  /* [rows, wide] BF16 */
    uint16_t       *__restrict__ h,      /* [rows, wide] BF16 (in-place) */
    uint32_t        rows,
    uint32_t        wide,
    uint32_t        taps,
    uint32_t        dilation
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * wide) return;
    const uint32_t r = (uint32_t)(i / wide);
    const uint32_t c = (uint32_t)(i % wide);
    const uint32_t tail = (taps - 1u) * dilation;
    float acc = 0.0f;
    for (uint32_t t = 0u; t < taps; ++t) {
        uint32_t src_r = r + t * dilation;
        acc += q4_bf16_to_f32(cin[(size_t)src_r * wide + c]) * weight[(size_t)c * taps + t];
    }
    (void)tail;
    float res = q4_bf16_to_f32(gated[i]) + q4_round_bf16(q4_silu(q4_round_bf16(acc)));
    h[i] = q4_f32_to_bf16(q4_bf16_to_f32(h[i]) + q4_round_bf16(res));
}

/* ---- Capture DFlash2 target layer tap [rows, D] BF16 into per-slot tap rings ---- */
__global__ void __launch_bounds__(256) q4_capture_tap_kernel(
    const uint16_t *__restrict__ mixed,     /* [rows, D] BF16 */
    uint16_t *const *__restrict__ slot_rings, /* [rows] pointer to slot's tap_ring */
    const uint32_t  *__restrict__ row_pos,  /* [rows] global position */
    uint32_t         rows,
    uint32_t         D,
    uint32_t         tap_slot,              /* 0..4 */
    uint32_t         num_taps,              /* 5 */
    uint32_t         ring_rows
) {
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    uint16_t *ring = slot_rings[r];
    if (ring == nullptr) return;
    const uint32_t slot_r = row_pos[r] % ring_rows;
    uint16_t *dst = ring + ((size_t)slot_r * num_taps + tap_slot) * D;
    const uint16_t *src = mixed + (size_t)r * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

static constexpr uint32_t Q4_LOGIT_SPLITS = 64u;

static __device__ __forceinline__ void q4_block_argmax_pair(
    float v, uint32_t idx, float *s_max, uint32_t *s_idx, float *out_v, uint32_t *out_i
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor(v, mask, 32);
        uint32_t oi = __shfl_xor(idx, mask, 32);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { s_max[wave] = v; s_idx[wave] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float mv = s_max[0];
        uint32_t mi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_max[w] > mv || (s_max[w] == mv && s_idx[w] < mi)) {
                mv = s_max[w];
                mi = s_idx[w];
            }
        }
        s_max[0] = mv;
        s_idx[0] = mi;
    }
    __syncthreads();
    *out_v = s_max[0];
    *out_i = s_idx[0];
}

/*
 * Stage 1 of 2-stage parallel split-V Argmax + Top-K + FP64 LSE reduction.
 * Grid: (Q4_LOGIT_SPLITS=64, rows), 256 threads. Reads logits ONCE into registers!
 */
__global__ void __launch_bounds__(256) q4_logits_stage1_kernel(
    const float *__restrict__ logits,       /* [rows, vocab_local] F32 */
    float       *__restrict__ part_max,     /* [rows, 64] F32 */
    uint32_t    *__restrict__ part_idx,     /* [rows, 64] global token ID */
    double      *__restrict__ part_sum,     /* [rows, 64] F64 nullable */
    uint32_t    *__restrict__ part_top_ids, /* [rows, 64, top_k] nullable */
    float       *__restrict__ part_top_vals,/* [rows, 64, top_k] nullable */
    uint32_t     vocab_local,
    uint32_t     vocab_offset,
    uint32_t     top_k
) {
    __shared__ float    s_max[8];
    __shared__ uint32_t s_idx[8];
    __shared__ double   s_sum[8];
    __shared__ float    s_wv[8][64];
    __shared__ uint32_t s_wi[8][64];

    const uint32_t sp = blockIdx.x, row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t chunk = (((vocab_local + Q4_LOGIT_SPLITS - 1u) / Q4_LOGIT_SPLITS) + 3u) & ~3u;
    const uint32_t start = sp * chunk;
    const uint32_t end = (start + chunk < vocab_local) ? (start + chunk) : vocab_local;
    const float *L = logits + (size_t)row * vocab_local;

    float vals[16];
    uint32_t alive = 0u;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    uint32_t best_j = 16u;

    /* Vectorized L3-cached float4 loads (4 x float4 = 16 floats/thread, covers vocab <= 262144). */
#pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t base = start + (g * 256u + threadIdx.x) * 4u;
        float q[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        if (base + 3u < end) {
            const float4 f4 = *reinterpret_cast<const float4 *>(L + base);
            q[0] = f4.x; q[1] = f4.y; q[2] = f4.z; q[3] = f4.w;
            alive |= (0xFu << (g * 4u));
        } else if (base < end) {
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (base + c < end) { q[c] = L[base + c]; alive |= (1u << (g * 4u + c)); }
            }
        }
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t j = g * 4u + c;
            vals[j] = q[c];
            if (alive & (1u << j)) {
                const uint32_t gid = vocab_offset + base + c;
                if (q[c] > best_v || (q[c] == best_v && gid < best_i)) { best_v = q[c]; best_i = gid; best_j = j; }
            }
        }
    }
    for (uint32_t i = start + 4096u + threadIdx.x; i < end; i += 256u) {
        const float v = L[i];
        const uint32_t gid = vocab_offset + i;
        if (v > best_v || (v == best_v && gid < best_i)) { best_v = v; best_i = gid; best_j = 16u; }
    }

    float bmax = -INFINITY;
    uint32_t bidx = 0xFFFFFFFFu;
    q4_block_argmax_pair(best_v, best_i, s_max, s_idx, &bmax, &bidx);
    const size_t p_at = (size_t)row * Q4_LOGIT_SPLITS + sp;
    if (threadIdx.x == 0) {
        part_max[p_at] = bmax;
        part_idx[p_at] = bidx;
    }

    if (part_sum != nullptr) {
        float fsum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 16u; ++j) {
            if (alive & (1u << j)) fsum += __expf(vals[j] - bmax);
        }
        for (uint32_t i = start + 4096u + threadIdx.x; i < end; i += 256u) fsum += __expf(L[i] - bmax);
        double lsum = (double)fsum;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) lsum += __shfl_xor(lsum, mask, 32);
        if (lane == 0u) s_sum[wave] = lsum;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0.0;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_sum[w];
            part_sum[p_at] = tot;
        }
    }

    if (part_top_ids != nullptr && part_top_vals != nullptr && top_k > 0u) {
        const uint32_t K = (top_k > 64u) ? 64u : top_k;
        const size_t t_base = p_at * K;
        float kv = best_v;
        uint32_t ki = best_i, kj = best_j;
        for (uint32_t k = 0u; k < K; ++k) {
            float wv = kv;
            uint32_t wi = ki;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ov = __shfl_xor(wv, mask, 32);
                uint32_t oi = __shfl_xor(wi, mask, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
            if (ki == wi && wi != 0xFFFFFFFFu) {
                if (kj < 16u) alive &= ~(1u << kj);
                kv = -INFINITY; ki = 0xFFFFFFFFu; kj = 16u;
#pragma unroll
                for (uint32_t j = 0u; j < 16u; ++j) {
                    if (alive & (1u << j)) {
                        const uint32_t gid = vocab_offset + start + ((j >> 2u) * 256u + threadIdx.x) * 4u + (j & 3u);
                        if (vals[j] > kv || (vals[j] == kv && gid < ki)) { kv = vals[j]; ki = gid; kj = j; }
                    }
                }
            }
        }
        __syncthreads();
        if (wave == 0u) {
            uint32_t ptr = 0u;
            float cv = (lane < 8u) ? s_wv[lane][0] : -INFINITY;
            uint32_t ci = (lane < 8u) ? s_wi[lane][0] : 0xFFFFFFFFu;
            for (uint32_t k = 0u; k < K; ++k) {
                float mv = cv;
                uint32_t mi = ci;
                uint32_t mw = lane;
#pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) {
                    float ov = __shfl_xor(mv, mask, 32);
                    uint32_t oi = __shfl_xor(mi, mask, 32);
                    uint32_t ow = __shfl_xor(mw, mask, 32);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mw = ow; }
                }
                if (lane == 0u) {
                    part_top_ids[t_base + k] = mi;
                    part_top_vals[t_base + k] = mv;
                }
                if (lane == mw && lane < 8u) {
                    ++ptr;
                    if (ptr < K) { cv = s_wv[lane][ptr]; ci = s_wi[lane][ptr]; }
                    else { cv = -INFINITY; ci = 0xFFFFFFFFu; }
                }
            }
        }
    }
}

/*
 * Stage 2 of 2-stage parallel split-V reduction.
 * Grid: (rows), 256 threads. Produces exact global argmax, max logit, FP64 LSE, and top-K.
 */
__global__ void __launch_bounds__(256) q4_logits_stage2_kernel(
    const float    *__restrict__ part_max,      /* [rows, 64] */
    const uint32_t *__restrict__ part_idx,      /* [rows, 64] */
    const double   *__restrict__ part_sum,      /* [rows, 64] nullable */
    const uint32_t *__restrict__ part_top_ids,  /* [rows, 64, top_k] nullable */
    const float    *__restrict__ part_top_vals, /* [rows, 64, top_k] nullable */
    uint32_t       *__restrict__ out_tok,       /* [rows] nullable */
    float          *__restrict__ out_max,       /* [rows] nullable */
    float          *__restrict__ out_lse,       /* [rows] nullable */
    uint32_t       *__restrict__ out_ids,       /* [rows, top_k] nullable */
    float          *__restrict__ out_vals,      /* [rows, top_k] nullable */
    uint32_t        top_k
) {
    __shared__ float    s_max[8];
    __shared__ uint32_t s_idx[8];
    __shared__ double   s_sum[8];
    __shared__ float    s_wv[8][64];
    __shared__ uint32_t s_wi[8][64];

    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const size_t p_base = (size_t)row * Q4_LOGIT_SPLITS;
    float lv = (threadIdx.x < Q4_LOGIT_SPLITS) ? part_max[p_base + threadIdx.x] : -INFINITY;
    uint32_t li = (threadIdx.x < Q4_LOGIT_SPLITS) ? part_idx[p_base + threadIdx.x] : 0xFFFFFFFFu;
    float gmax; uint32_t gidx;
    q4_block_argmax_pair(lv, li, s_max, s_idx, &gmax, &gidx);

    if (threadIdx.x == 0) {
        if (out_tok != nullptr) out_tok[row] = gidx;
        if (out_max != nullptr) out_max[row] = gmax;
    }

    if (part_sum != nullptr && out_lse != nullptr) {
        double term = 0.0;
        if (threadIdx.x < Q4_LOGIT_SPLITS && lv > -INFINITY) {
            term = part_sum[p_base + threadIdx.x] * exp((double)lv - (double)gmax);
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) term += __shfl_xor(term, mask, 32);
        if (lane == 0u) s_sum[wave] = term;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += s_sum[w];
            out_lse[row] = (float)((double)gmax + log(tot));
        }
    }

    if (part_top_ids != nullptr && out_ids != nullptr && out_vals != nullptr && top_k > 0u) {
        const uint32_t K = (top_k > 64u) ? 64u : top_k;
        const uint32_t total = Q4_LOGIT_SPLITS * K;
        const size_t t_base = p_base * K;
        float cv[16];
        uint32_t ci[16];
        uint32_t cnt = 0u;
        float kv = -INFINITY;
        uint32_t ki = 0xFFFFFFFFu;
        for (uint32_t i = threadIdx.x; i < total; i += 256u) {
            float v = part_top_vals[t_base + i];
            uint32_t id = part_top_ids[t_base + i];
            cv[cnt] = v; ci[cnt] = id; ++cnt;
            if (v > kv || (v == kv && id < ki)) { kv = v; ki = id; }
        }
        for (uint32_t k = 0u; k < K; ++k) {
            float wv = kv;
            uint32_t wi = ki;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ov = __shfl_xor(wv, mask, 32);
                uint32_t oi = __shfl_xor(wi, mask, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0u) { s_wv[wave][k] = wv; s_wi[wave][k] = wi; }
            if (ki == wi && wi != 0xFFFFFFFFu) {
                kv = -INFINITY; ki = 0xFFFFFFFFu;
                for (uint32_t j = 0u; j < cnt; ++j) {
                    if (ci[j] == wi) { cv[j] = -INFINITY; }
                    else if (cv[j] > kv || (cv[j] == kv && ci[j] < ki)) { kv = cv[j]; ki = ci[j]; }
                }
            }
        }
        __syncthreads();
        if (wave == 0u) {
            uint32_t ptr = 0u;
            float fv = (lane < 8u) ? s_wv[lane][0] : -INFINITY;
            uint32_t fi = (lane < 8u) ? s_wi[lane][0] : 0xFFFFFFFFu;
            for (uint32_t k = 0u; k < K; ++k) {
                float mv = fv;
                uint32_t mi = fi;
                uint32_t mw = lane;
#pragma unroll
                for (int mask = 4; mask > 0; mask >>= 1) {
                    float ov = __shfl_xor(mv, mask, 32);
                    uint32_t oi = __shfl_xor(mi, mask, 32);
                    uint32_t ow = __shfl_xor(mw, mask, 32);
                    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mw = ow; }
                }
                if (lane == 0u) {
                    out_ids[(size_t)row * top_k + k] = mi;
                    out_vals[(size_t)row * top_k + k] = mv;
                }
                if (lane == mw && lane < 8u) {
                    ++ptr;
                    if (ptr < K) { fv = s_wv[lane][ptr]; fi = s_wi[lane][ptr]; }
                    else { fv = -INFINITY; fi = 0xFFFFFFFFu; }
                }
            }
        }
    }
}

#endif /* Q4_HIP_MATH_HPP */
