/*
 * q4_hip_fused_hc.hpp — Pass 9 Fused RDNA4 (gfx1201) Parallel TP=2 AR+HC, GDN Verify/Commit,
 * and QSA Prep Kernels.
 */
#ifndef Q4_HIP_FUSED_HC_HPP
#define Q4_HIP_FUSED_HC_HPP

#include "q4_hip_loader.hpp"

/* ========================================================================= */
/* 1. Multi-Row Parallel Exact FP32 TP=2 P2P AllReduce + HC Norm/Inject      */
/*    Grid: dim3(M), tpb=256 (1 block/row, 1x uncached read, deadlock-free)  */
/* ========================================================================= */
#ifdef Q4_ENABLE_TP2
template <int OUT_F16>
__global__ void __launch_bounds__(256) q4_tp2_ar_hc_norm_inject_kernel(
    const float    *__restrict__ local_in,
    float          *__restrict__ peer_recv_base,
    const float    *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint16_t       *__restrict__ h,
    const uint16_t *__restrict__ inject,
    uint16_t       *__restrict__ x_out,
    const float    *__restrict__ scale,
    uint32_t        rank,
    size_t          slot_f32,
    uint32_t        M,
    uint32_t        D,
    float           eps
) {
    (void)M;
    __shared__ uint32_t s_ep;
    __shared__ float    s_smem[8];
    const uint32_t r = blockIdx.x;   /* 0..M-1 row */
    const uint32_t tid = threadIdx.x;
    const uint32_t ep_idx = 1u + r;
    if (tid == 0u) {
        s_ep = dev_epoch[ep_idx] + 1u;
        dev_epoch[ep_idx] = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    /* Reserve top 131072 floats (512 KiB) of each ping-pong slot -> supports M <= 64! */
    const size_t off = (size_t)(ep & 1u) * slot_f32 + (slot_f32 - 131072u) + (size_t)r * D;
    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_in + (size_t)r * D);
    float4 *__restrict__ p_dst = reinterpret_cast<float4 *>(peer_recv_base + off);
    p_dst[tid] = l_src[tid];
    p_dst[tid + 256u] = l_src[tid + 256u];
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        __atomic_store_n(peer_flag + 1u + r, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag + 1u + r, __ATOMIC_ACQUIRE) < ep) {}
    }
    __syncthreads();

    const float4 *__restrict__ l_rcv = reinterpret_cast<const float4 *>(local_recv_base + off);
    const uint32_t d0 = tid * 8u;
    const float4 a0 = l_src[tid * 2u], a1 = l_src[tid * 2u + 1u];
    const float4 b0 = l_rcv[tid * 2u], b1 = l_rcv[tid * 2u + 1u];
    float br[8];
    if (rank == 0u) {
        br[0] = q4_round_bf16(a0.x + b0.x); br[1] = q4_round_bf16(a0.y + b0.y);
        br[2] = q4_round_bf16(a0.z + b0.z); br[3] = q4_round_bf16(a0.w + b0.w);
        br[4] = q4_round_bf16(a1.x + b1.x); br[5] = q4_round_bf16(a1.y + b1.y);
        br[6] = q4_round_bf16(a1.z + b1.z); br[7] = q4_round_bf16(a1.w + b1.w);
    } else {
        br[0] = q4_round_bf16(b0.x + a0.x); br[1] = q4_round_bf16(b0.y + a0.y);
        br[2] = q4_round_bf16(b0.z + a0.z); br[3] = q4_round_bf16(b0.w + a0.w);
        br[4] = q4_round_bf16(b1.x + a1.x); br[5] = q4_round_bf16(b1.y + a1.y);
        br[6] = q4_round_bf16(b1.z + a1.z); br[7] = q4_round_bf16(b1.w + a1.w);
    }

#pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const size_t s_base = (size_t)s * D;
        const size_t base = (size_t)(r * 4u + s) * D;
        const float inj = q4_bf16_to_f32(inject[r * 4u + s]);
        const uint4 rh = *reinterpret_cast<const uint4 *>(h + base + d0);
        const uint16_t *hp = reinterpret_cast<const uint16_t *>(&rh);
        float vals[8];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float v = q4_round_bf16(q4_bf16_to_f32(hp[j]) + q4_round_bf16(br[j] * inj));
            vals[j] = v;
            sum = fmaf(v, v, sum);
        }
        sum = q4_wave_sum(sum);
        if ((tid & 31u) == 0u) s_smem[tid >> 5u] = sum;
        __syncthreads();
        const float tot = s_smem[0] + s_smem[1] + s_smem[2] + s_smem[3]
                        + s_smem[4] + s_smem[5] + s_smem[6] + s_smem[7];
        const float rinv = rsqrtf(tot / (float)D + eps);
        uint16_t ho[8], xo[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            ho[j] = q4_f32_to_bf16(vals[j]);
            float y = q4_round_bf16((vals[j] * rinv) * scale[s_base + d0 + j]);
            if constexpr (OUT_F16) xo[j] = __builtin_bit_cast(uint16_t, (_Float16)y);
            else xo[j] = q4_f32_to_bf16(y);
        }
        *reinterpret_cast<uint4 *>(h + base + d0) = *reinterpret_cast<const uint4 *>(ho);
        *reinterpret_cast<uint4 *>(x_out + base + d0) = *reinterpret_cast<const uint4 *>(xo);
        if (s < 3u) __syncthreads();
    }
}
#endif

/* ========================================================================= */
/* 3. Fused GDN (in_a+in_b+gate_beta, conv+qk_norm) & QSA Prep Kernels       */
/* ========================================================================= */
template <int RM, int IS_F16>
__global__ void __launch_bounds__(256) q4_gdn_ab_gate_beta_kernel(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ wa,
    const uint16_t *__restrict__ wb,
    const float    *__restrict__ a_log,
    const float    *__restrict__ dt_bias,
    float          *__restrict__ gate_out,
    float          *__restrict__ beta_out,
    uint32_t        M,
    uint32_t        K,
    uint32_t        v_heads
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t h = blockIdx.x;
    const uint32_t m_offset = blockIdx.y * (uint32_t)RM;
    const uint32_t m_active = (M > m_offset)
        ? ((M - m_offset < (uint32_t)RM) ? (M - m_offset) : (uint32_t)RM) : 0u;
    if (h >= v_heads || m_active == 0u) return;

    const uint16_t *wra = wa + (size_t)h * K;
    const uint16_t *wrb = wb + (size_t)h * K;
    float aa[RM], ab[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) { aa[r] = 0.0f; ab[r] = 0.0f; }

    using q4_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    for (uint32_t k = (uint32_t)wave * 256u + (uint32_t)lane * 8u; k < K; k += 2048u) {
        const q4_u32x4 ra = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4 *>(wra + k));
        const q4_u32x4 rb = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4 *>(wrb + k));
        q4_dense_f16x8 wa8, wb8;
        if constexpr (IS_F16) {
            wa8 = __builtin_bit_cast(q4_dense_f16x8, ra);
            wb8 = __builtin_bit_cast(q4_dense_f16x8, rb);
        } else {
            wa8 = q4_load_bf16x8_as_f16x8(reinterpret_cast<const uint16_t *>(&ra));
            wb8 = q4_load_bf16x8_as_f16x8(reinterpret_cast<const uint16_t *>(&rb));
        }
        const uint4 au = __builtin_bit_cast(uint4, wa8);
        const uint4 bu = __builtin_bit_cast(uint4, wb8);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if ((uint32_t)r < m_active) {
                const q4_dense_f16x8 xv = q4_load_bf16x8_as_f16x8(
                    x_bf16 + (size_t)(m_offset + (uint32_t)r) * K + k
                );
                const uint4 xu = __builtin_bit_cast(uint4, xv);
                float va = q4_fdot2(au.x, xu.x, aa[r]);
                va = q4_fdot2(au.y, xu.y, va);
                va = q4_fdot2(au.z, xu.z, va);
                aa[r] = q4_fdot2(au.w, xu.w, va);
                float vb = q4_fdot2(bu.x, xu.x, ab[r]);
                vb = q4_fdot2(bu.y, xu.y, vb);
                vb = q4_fdot2(bu.z, xu.z, vb);
                ab[r] = q4_fdot2(bu.w, xu.w, vb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) { aa[r] = q4_wave_sum(aa[r]); ab[r] = q4_wave_sum(ab[r]); }

    __shared__ float sa[8][RM], sb[8][RM];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) { sa[wave][r] = aa[r]; sb[wave][r] = ab[r]; }
    }
    __syncthreads();
    if (wave == 0 && lane == 0) {
        const float al = expf(a_log[h]);
        const float dtb = dt_bias[h];
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if ((uint32_t)r < m_active) {
                float ta = 0.0f, tb = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) { ta += sa[w][r]; tb += sb[w][r]; }
                size_t at = (size_t)(m_offset + (uint32_t)r) * v_heads + h;
                beta_out[at] = q4_sigmoid(q4_round_bf16(tb));
                float xa = q4_round_bf16(ta) + dtb;
                float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
                gate_out[at] = expf(-al * sp);
            }
        }
    }
}

__global__ void __launch_bounds__(128) q4_gdn_conv_qknorm_kernel(
    const uint16_t *__restrict__ qkv_in,
    const float    *__restrict__ conv_w,
    uint16_t       *__restrict__ conv_state,
    uint16_t       *__restrict__ conv_replay,
    float          *__restrict__ q_out,
    float          *__restrict__ k_out,
    float          *__restrict__ v_out,
    uint32_t        rows,
    uint32_t        k_heads,
    uint32_t        v_heads,
    float           eps
) {
    __shared__ float smem[4];
    const uint32_t blk = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const uint32_t ch = 2u * kw + vw;
    const uint32_t c = blk * 128u + tid;
    if (c >= ch) return;

    float w0 = conv_w[(size_t)c * 4u + 0u], w1 = conv_w[(size_t)c * 4u + 1u];
    float w2 = conv_w[(size_t)c * 4u + 2u], w3 = conv_w[(size_t)c * 4u + 3u];
    float s0 = q4_bf16_to_f32(conv_state[0u * ch + c]);
    float s1 = q4_bf16_to_f32(conv_state[1u * ch + c]);
    float s2 = q4_bf16_to_f32(conv_state[2u * ch + c]);
    const float inv_dk = rsqrtf(128.0f);

    for (uint32_t r = 0u; r < rows; ++r) {
        float x = q4_bf16_to_f32(qkv_in[(size_t)r * ch + c]);
        float y = q4_silu(s0 * w0 + s1 * w1 + s2 * w2 + x * w3);
        if (blk < 2u * k_heads) {
            float ws = q4_wave_sum(y * y);
            if ((tid & 31u) == 0u) smem[tid >> 5u] = ws;
            __syncthreads();
            float ss = smem[0] + smem[1] + smem[2] + smem[3];
            float inv = rsqrtf(ss + eps);
            if (blk < k_heads) q_out[(size_t)r * kw + c] = y * inv * inv_dk;
            else k_out[(size_t)r * kw + (c - kw)] = y * inv;
            __syncthreads();
        } else {
            v_out[(size_t)r * vw + (c - 2u * kw)] = y;
        }
        s0 = s1; s1 = s2; s2 = x;
        if (conv_replay != nullptr) {
            uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
            rs[0u * ch + c] = q4_f32_to_bf16(s0);
            rs[1u * ch + c] = q4_f32_to_bf16(s1);
            rs[2u * ch + c] = q4_f32_to_bf16(s2);
        }
    }
    conv_state[0u * ch + c] = q4_f32_to_bf16(s0);
    conv_state[1u * ch + c] = q4_f32_to_bf16(s1);
    conv_state[2u * ch + c] = q4_f32_to_bf16(s2);
}

template <int Q_OUT_BF16 = 0>
__global__ void __launch_bounds__(256) q4_qsa_prep_fused_kernel(
    const uint16_t *__restrict__ q_in,
    const uint16_t *__restrict__ k_in,
    const uint16_t *__restrict__ v_in,
    const uint16_t *__restrict__ idx_qkv,
    const float    *__restrict__ q_norm,
    const float    *__restrict__ k_norm,
    const float    *__restrict__ ik_norm,
    const uint32_t *__restrict__ pos,
    void           *__restrict__ q_out,
    uint16_t       *__restrict__ k_cache,
    uint16_t       *__restrict__ v_cache,
    uint16_t       *__restrict__ raw_cache,
    uint16_t       *__restrict__ pool_cache,
    uint32_t        rows,
    uint32_t        q_heads,
    uint32_t        kv_heads,
    uint32_t        idx_heads,
    uint32_t        rotary,
    uint32_t        cap,
    float           neg_log2_theta,
    float           eps,
    uint32_t        do_pool
) {
    __shared__ float s_v[256];
    __shared__ float smem[8];
    const uint32_t blk = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (r >= rows) return;
    const uint32_t p = pos[r];
    const uint32_t half = rotary >> 1u;

    if (blk < q_heads + kv_heads) {
        const bool is_q = (blk < q_heads);
        const uint32_t h = is_q ? blk : (blk - q_heads);
        const float x = is_q
            ? q4_bf16_to_f32(q_in[((size_t)r * q_heads + h) * 512u + d])
            : q4_bf16_to_f32(k_in[((size_t)r * kv_heads + h) * 256u + d]);
        const float w = is_q ? q_norm[d] : k_norm[d];
        float ss = q4_block_sum(x * x, smem);
        s_v[d] = q4_round_bf16(x * rsqrtf(ss / 256.0f + eps) * w);
        __syncthreads();
        float y = s_v[d];
        if (d < rotary) {
            uint32_t f = (d < half) ? d : (d - half);
            float ang = (float)p * exp2f(neg_log2_theta * ((float)f / (float)half));
            float c, s;
            __sincosf(ang, &s, &c);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        if (is_q) {
            const size_t qidx = ((size_t)r * q_heads + h) * 256u + d;
            if constexpr (Q_OUT_BF16) static_cast<uint16_t *>(q_out)[qidx] = q4_f32_to_bf16(y);
            else static_cast<float *>(q_out)[qidx] = q4_round_bf16(y);
        } else {
            k_cache[((size_t)h * cap + p) * 256u + d] = q4_f32_to_bf16(y);
        }
        return;
    }
    if (blk < q_heads + 2u * kv_heads) {
        const uint32_t h = blk - (q_heads + kv_heads);
        v_cache[((size_t)h * cap + p) * 256u + d] = v_in[((size_t)r * kv_heads + h) * 256u + d];
        return;
    }
    const uint32_t width = (idx_heads + 1u) * 128u;
    if (d < 128u) raw_cache[(size_t)(p & (Q4_PREFILL_CHUNK - 1u)) * 128u + d] = idx_qkv[(size_t)r * width + (size_t)idx_heads * 128u + d];
    if (!do_pool || (p & 3u) != 3u) return;
    __syncthreads();
    const uint32_t b = p >> 2u;
    float x = 0.0f;
    if (d < 128u) {
        float mean = 0.0f;
        for (uint32_t k = 0u; k < 4u; ++k) mean += q4_bf16_to_f32(raw_cache[(size_t)((b * 4u + k) & (Q4_PREFILL_CHUNK - 1u)) * 128u + d]);
        x = q4_round_bf16(mean * 0.25f);
    }
    float tot = q4_block_sum(x * x, smem);
    if (d < 128u) s_v[d] = q4_round_bf16(x * rsqrtf(tot / 128.0f + eps) * ik_norm[d]);
    __syncthreads();
    if (d < 128u) {
        float y = s_v[d];
        if (d < rotary) {
            uint32_t f = (d < half) ? d : (d - half);
            float ang = (float)(b * 4u) * exp2f(neg_log2_theta * ((float)f / (float)half));
            float c, s;
            __sincosf(ang, &s, &c);
            y = (d < half) ? (s_v[f] * c - s_v[f + half] * s) : (s_v[f] * s + s_v[f + half] * c);
        }
        pool_cache[(size_t)b * 128u + d] = q4_f32_to_bf16(y);
    }
}

/* Vectorized float4 zero-LDS single-row GDN recurrence (decode fast path: rc==1, no replay). */
__global__ void __launch_bounds__(128) q4_gdn_recur_1row_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ gate,
    const float *__restrict__ beta,
    float       *__restrict__ state,
    float       *__restrict__ y_out,
    uint32_t     k_heads,
    uint32_t     v_heads
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv_row = blockIdx.x * 4u + (uint32_t)wave;
    const uint32_t vh = blockIdx.y;
    if (dv_row >= 128u || vh >= v_heads) return;
    const uint32_t kh = vh / (v_heads / k_heads);

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 kv = reinterpret_cast<const f32x4 *>(k + (size_t)kh * 128u)[lane];
    const f32x4 qv = reinterpret_cast<const f32x4 *>(q + (size_t)kh * 128u)[lane];
    const float g = gate[vh];
    const float b = beta[vh];
    const float vt = v[(size_t)vh * 128u + dv_row];

    f32x4 *sp = reinterpret_cast<f32x4 *>(state + ((size_t)vh * 128u + dv_row) * 128u);
    f32x4 sv = __builtin_nontemporal_load(sp + lane);
    sv *= g;
    float pred = fmaf(sv[3], kv[3], fmaf(sv[2], kv[2], fmaf(sv[1], kv[1], sv[0] * kv[0])));
    pred = q4_wave_sum(pred);
    const float delta = (vt - pred) * b;
    sv[0] = fmaf(kv[0], delta, sv[0]);
    sv[1] = fmaf(kv[1], delta, sv[1]);
    sv[2] = fmaf(kv[2], delta, sv[2]);
    sv[3] = fmaf(kv[3], delta, sv[3]);
    __builtin_nontemporal_store(sv, sp + lane);
    float out = fmaf(sv[3], qv[3], fmaf(sv[2], qv[2], fmaf(sv[1], qv[1], sv[0] * qv[0])));
    out = q4_wave_sum(out);
    if (lane == 0) y_out[(size_t)vh * 128u + dv_row] = out;
}

/*
 * Pass 15 2-Row-Per-Wave Prefetched Zero-Snapshot GDN Verify Recurrence (rows <= 8, grid.x = 16):
 * Halves blocks & redundant LDS loads while prefetching sv1 alongside sv0 compute.
 */
__global__ void __launch_bounds__(128) q4_gdn_recur_verify_kernel(
    const float *__restrict__ q,
    const float *__restrict__ k,
    const float *__restrict__ v,
    const float *__restrict__ gate,
    const float *__restrict__ beta,
    const float *__restrict__ state,
    float       *__restrict__ qkv_replay_layer, /* [Q4_MAX_VERIFY_ROWS, kw+vw+2*v_heads] */
    float       *__restrict__ y_out,
    uint32_t     rows,
    uint32_t     k_heads,
    uint32_t     v_heads
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv0 = blockIdx.x * 8u + (uint32_t)(wave * 2);
    const uint32_t vh = blockIdx.y;
    if (dv0 >= 128u || vh >= v_heads) return;
    const uint32_t ratio = v_heads / k_heads;
    const uint32_t kh = vh / ratio;
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const size_t step_f = (size_t)(kw + vw + 2u * v_heads);

    __shared__ float sk[8][128];
    __shared__ float sq[8][128];
    __shared__ float sg[8];
    __shared__ float sb[8];

    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 *sp0 = reinterpret_cast<const f32x4 *>(state + ((size_t)vh * 128u + dv0) * 128u);
    f32x4 sv0 = __builtin_nontemporal_load(sp0 + lane);
    f32x4 sv1 = __builtin_nontemporal_load(sp0 + 32u + lane);

    for (uint32_t t = 0u; t < rows; ++t) {
        const float kv_d = k[((size_t)t * k_heads + kh) * 128u + threadIdx.x];
        const float qv_d = q[((size_t)t * k_heads + kh) * 128u + threadIdx.x];
        sk[t][threadIdx.x] = kv_d;
        sq[t][threadIdx.x] = qv_d;
        if (threadIdx.x == 0u) {
            sg[t] = gate[(size_t)t * v_heads + vh];
            sb[t] = beta[(size_t)t * v_heads + vh];
        }
        if (blockIdx.x == 0u) {
            float *rp = qkv_replay_layer + (size_t)t * step_f;
            if ((vh % ratio) == 0u) rp[(size_t)kh * 128u + threadIdx.x] = kv_d;
            if (threadIdx.x == 0u) {
                rp[kw + vw + vh] = gate[(size_t)t * v_heads + vh];
                rp[kw + vw + v_heads + vh] = beta[(size_t)t * v_heads + vh];
            }
        }
    }
    __syncthreads();

    for (uint32_t t = 0u; t < rows; ++t) {
        const float g = sg[t];
        const float b = sb[t];
        const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[t])[lane];
        const f32x4 qv = reinterpret_cast<const f32x4 *>(sq[t])[lane];
        const size_t vb = ((size_t)t * v_heads + vh) * 128u + dv0;
        const float vt0 = v[vb], vt1 = v[vb + 1u];

        sv0 *= g; sv1 *= g;
        float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
        float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
        const float d0 = (vt0 - p0) * b, d1 = (vt1 - p1) * b;
        sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
        sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
        sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
        sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
        float o0 = q4_wave_sum(fmaf(sv0[3], qv[3], fmaf(sv0[2], qv[2], fmaf(sv0[1], qv[1], sv0[0] * qv[0]))));
        float o1 = q4_wave_sum(fmaf(sv1[3], qv[3], fmaf(sv1[2], qv[2], fmaf(sv1[1], qv[1], sv1[0] * qv[0]))));
        if (lane == 0) {
            y_out[vb] = o0; y_out[vb + 1u] = o1;
            float *rv = qkv_replay_layer + (size_t)t * step_f + kw + (size_t)vh * 128u + dv0;
            rv[0] = vt0; rv[1] = vt1;
        }
    }
}

/* Pass 15 2-Row-Per-Wave Single-Launch ALL-30-layer GDN SSM commit (grid.x = 16!). */
__global__ void __launch_bounds__(128) q4_gdn_commit_all_layers_kernel(
    const float *__restrict__ qkv_replay,
    float       *__restrict__ gdn_ssm,
    uint32_t     acc_steps,
    uint32_t     k_heads,
    uint32_t     v_heads,
    uint32_t     max_verify
) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t dv0 = blockIdx.x * 8u + (uint32_t)(wave * 2);
    const uint32_t vh = blockIdx.y;
    const uint32_t gl = blockIdx.z;
    if (dv0 >= 128u || vh >= v_heads) return;
    const uint32_t kh = vh / (v_heads / k_heads);
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const size_t step_f = (size_t)(kw + vw + 2u * v_heads);
    const float *rp_layer = qkv_replay + (size_t)gl * max_verify * step_f;

    __shared__ float sk[8][128];
    __shared__ float sg[8];
    __shared__ float sb[8];
    for (uint32_t t = 0u; t < acc_steps; ++t) {
        const float *rp = rp_layer + (size_t)t * step_f;
        sk[t][threadIdx.x] = rp[(size_t)kh * 128u + threadIdx.x];
        if (threadIdx.x == 0u) {
            sg[t] = rp[kw + vw + vh];
            sb[t] = rp[kw + vw + v_heads + vh];
        }
    }
    __syncthreads();

    using f32x4 = float __attribute__((ext_vector_type(4)));
    f32x4 *sp0 = reinterpret_cast<f32x4 *>(
        gdn_ssm + (((size_t)gl * v_heads + vh) * 128u + dv0) * 128u
    );
    f32x4 sv0 = __builtin_nontemporal_load(sp0 + lane);
    f32x4 sv1 = __builtin_nontemporal_load(sp0 + 32u + lane);
    for (uint32_t t = 0u; t < acc_steps; ++t) {
        const float g = sg[t], b = sb[t];
        const f32x4 kv = reinterpret_cast<const f32x4 *>(sk[t])[lane];
        const float *rv = rp_layer + (size_t)t * step_f + kw + (size_t)vh * 128u + dv0;
        const float vt0 = rv[0], vt1 = rv[1];
        sv0 *= g; sv1 *= g;
        float p0 = q4_wave_sum(fmaf(sv0[3], kv[3], fmaf(sv0[2], kv[2], fmaf(sv0[1], kv[1], sv0[0] * kv[0]))));
        float p1 = q4_wave_sum(fmaf(sv1[3], kv[3], fmaf(sv1[2], kv[2], fmaf(sv1[1], kv[1], sv1[0] * kv[0]))));
        const float d0 = (vt0 - p0) * b, d1 = (vt1 - p1) * b;
        sv0[0] = fmaf(kv[0], d0, sv0[0]); sv0[1] = fmaf(kv[1], d0, sv0[1]);
        sv0[2] = fmaf(kv[2], d0, sv0[2]); sv0[3] = fmaf(kv[3], d0, sv0[3]);
        sv1[0] = fmaf(kv[0], d1, sv1[0]); sv1[1] = fmaf(kv[1], d1, sv1[1]);
        sv1[2] = fmaf(kv[2], d1, sv1[2]); sv1[3] = fmaf(kv[3], d1, sv1[3]);
    }
    __builtin_nontemporal_store(sv0, sp0 + lane);
    __builtin_nontemporal_store(sv1, sp0 + 32u + lane);
}

/* Single-launch ALL-30-layer GDN conv_state commit (eliminates 30x hipMemcpyAsync!). */
__global__ void __launch_bounds__(256) q4_gdn_conv_commit_all_kernel(
    const uint16_t *__restrict__ conv_replay,
    uint16_t       *__restrict__ conv_state,
    uint32_t        step_idx,
    uint32_t        conv_layer_elems,
    uint32_t        max_verify
) {
    const uint32_t gl = blockIdx.x;
    const uint32_t idx = blockIdx.y * 256u + threadIdx.x;
    if (idx >= conv_layer_elems) return;
    conv_state[(size_t)gl * conv_layer_elems + idx] =
        conv_replay[((size_t)gl * max_verify + step_idx) * conv_layer_elems + idx];
}

#endif /* Q4_HIP_FUSED_HC_HPP */
