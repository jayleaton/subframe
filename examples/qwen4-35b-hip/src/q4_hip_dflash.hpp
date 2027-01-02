/*
 * q4_hip_dflash.hpp — Standalone 5-layer DFlash2 External Drafter on RDNA4 (gfx1201).
 *
 * Features:
 *   - Load-time BF16 -> INT8_W32 quantization of drafter projections.
 *   - Exact 2-branch, 2-tap grouped dynamic convolution (`attention_conv` & `mlp_conv`).
 *   - Sliding-window (WIN=2048) GQA attention with device-side `d_kv_lens` for HIP Graphs!
 *   - Batched multi-slot C=1..8 drafting in a SINGLE HIP Graph replay!
 *   - Exact `candidate_selector` rank=256 top-16 + bigram chain scoring + calibrated confidences.
 */
#ifndef Q4_HIP_DFLASH_HPP
#define Q4_HIP_DFLASH_HPP

#include "q4_hip_exl3.hpp"
#include "q4_hip_math.hpp"
#include "q4_safetensors.h"
#include "q4_w10_api.hpp"

#include <vector>

static constexpr uint32_t Q4_DF_GRAPH_CAP = 32u;
static constexpr uint32_t Q4_DF_ABSORB_GRAPH_CAP = 64u;

struct Q4DfGraphKey {
    uint32_t num_slots;
    uint32_t batch_w;
    uint8_t  narrow;
    uint8_t  valid;
    uint8_t  _pad[2];
};

struct Q4DfGraphEntry {
    Q4DfGraphKey   key;
    hipGraph_t     graph;
    hipGraphExec_t exec;
};

struct Q4DfAbsorbGraphKey {
    uint32_t total_want;
    uint8_t  valid;
    uint8_t  _pad[3];
};

struct Q4DfAbsorbGraphEntry {
    Q4DfAbsorbGraphKey key;
    hipGraph_t         graph;
    hipGraphExec_t     exec;
};

struct Q4DfProposeArgs {
    uint32_t  tokens[128];
    uint32_t  pos[128];
    uint32_t  kv_lens[8];
    uint32_t  anchors[8];
    uint32_t  slot_pos0[8];
    float     slot_temp[8];
    float     slot_top_p[8];
    float     slot_min_p[8];
    uint32_t  slot_top_k[8];
    uint64_t  slot_seed[8];
    uint16_t *k_cache[8];
    uint16_t *v_cache[8];
};

struct Q4DfAbsorbArgs {
    uint32_t  num_slots;
    uint32_t  total_want;
    uint32_t  row_off[8];
    uint32_t  row_cnt[8];
    uint32_t  kv_start[8];
    uint8_t   slot_of_row[64];
    uint16_t *tap_ring[8];
    uint16_t *k_cache[8];
    uint16_t *v_cache[8];
};

struct Q4DfDevLayer {
    float    *in_norm;       /* [2048] F32 (direct, NOT +1) */
    float    *post_norm;     /* [2048] F32 (direct) */
    float    *q_norm;        /* [128] F32 (direct) */
    float    *k_norm;        /* [128] F32 (direct) */
    uint16_t *attn_base_k;   /* [2, 2, 2048] BF16 */
    uint16_t *mlp_base_k;    /* [2, 2, 2048] BF16 */
    Q4DevProj attn_kp;       /* [512, 2048] INT8_W32 */
    Q4DevProj mlp_kp;        /* [512, 2048] INT8_W32 */
    Q4DevProj q_proj;        /* [2048, 2048] INT8_W32 */
    Q4DevProj k_proj;        /* [256, 2048] INT8_W32 */
    Q4DevProj v_proj;        /* [256, 2048] INT8_W32 */
    Q4DevProj o_proj;        /* [2048, 2048] INT8_W32 */
    Q4DevProj gate_proj;     /* [6144, 2048] INT8_W32 */
    Q4DevProj up_proj;       /* [6144, 2048] INT8_W32 */
    Q4DevProj down_proj;     /* [2048, 6144] INT8_W32 */
};

struct Q4DfSlotState {
    uint16_t *k_cache;       /* [5, 2, 2048, 128] BF16 */
    uint16_t *v_cache;       /* [5, 2, 2048, 128] BF16 */
    uint32_t  kv_len;        /* total context tokens written into drafter KV */
    uint32_t  sl_out_bits;   /* 32-token sliding window of out-of-shortlist committed anchors */
    uint32_t  sl_total;
    uint8_t   sl_widened;
};

static inline void q4_df_sl_observe(Q4DfSlotState *st, uint32_t tok) {
    if (st->sl_widened) return;
    const bool out = (tok >= 98304u && tok < 247936u);
    st->sl_out_bits = (st->sl_out_bits << 1u) | (out ? 1u : 0u);
    st->sl_total += 1u;
    const uint32_t cnt = (uint32_t)__builtin_popcount(st->sl_out_bits);
    if (cnt >= 6u || (st->sl_total <= 32u && cnt >= 4u && cnt * 2u >= st->sl_total)) {
        st->sl_widened = 1u;
    }
}

struct Q4DrafterBe {
    uint32_t       active;     /* 0 on TP=2 Rank 1 (sharded lm_head participant) */
    Q4DflashConfig cfg;
    uint16_t      *d_pred_cb;  /* GPU VRAM [vocab, 256] BF16 (Rank 0 only) */
    uint16_t      *d_succ_cb;  /* GPU VRAM [vocab, 256] BF16 (Rank 0 only) */

    Q4DevProj      fc;         /* [2048, 5*2048] INT8_W32_TILED */
    float         *hidden_norm;/* [2048] F32 (direct) */
    float         *final_norm; /* [2048] F32 (direct) */
    Q4DevProj      sel_proj;   /* [256, 2048] INT8_W32_TILED */
    Q4DevProj      lm_head_i4; /* Drafter-only INT4_W32_TILED lm_head (target verify keeps exact INT8!) */
    Q4DfDevLayer   layers[Q4_DFLASH_MAX_LAYERS];

    uint32_t       max_slots;
    Q4DfSlotState  slots[Q4_MAX_SLOTS];

    /* Scratch buffers for batched C <= 8 x (count + 1) <= 128 draft rows */
    uint32_t         max_draft_rows;
    Q4DfProposeArgs *h_prop_args;  /* pinned single-DMA H2D propose args */
    Q4DfProposeArgs *d_prop_args;  /* device propose args (tokens, pos, kv_lens, anchors, caches) */
    Q4DfAbsorbArgs  *h_abs_args;   /* pinned batched absorb args */
    Q4DfAbsorbArgs  *d_abs_args;   /* device batched absorb args */
    uint32_t        *h_absorb_start;/* pinned 4B kv_start for large single-slot absorb */
    uint32_t        *d_absorb_start;/* device 4B kv_start for large single-slot absorb */
    uint32_t        *d_pos;        /* [C] absorb positions */
    uint16_t        *d_ctx_in;     /* [max_ctx_rows, 5 * 2048] BF16 */
    uint16_t        *d_ctx_h;      /* [max_ctx_rows, 2048] BF16 */
    uint16_t        *d_h;          /* [max_draft_rows, 2048] BF16 */
    uint16_t        *d_xn;         /* [max_draft_rows, 2048] BF16 */
    uint16_t        *d_conv_out;   /* [max_draft_rows, 2048] BF16 */
    uint16_t        *d_dyn;        /* [max_draft_rows, 512] BF16 */
    uint16_t        *d_q;          /* [max_draft_rows, 2048] BF16 */
    uint16_t        *d_k;          /* [max_draft_rows, 256] BF16 */
    uint16_t        *d_v;          /* [max_draft_rows, 256] BF16 */
    float           *d_qf;         /* [max_draft_rows, 16, 128] F32 */
    float           *d_kf;         /* [max_draft_rows, 2, 128] F32 */
    uint16_t        *d_attn;       /* [max_draft_rows, 2048] BF16 */
    uint16_t        *d_g;          /* [max_draft_rows, 6144] BF16 */
    uint16_t        *d_u;          /* [max_draft_rows, 6144] BF16 */
    float           *d_sel;        /* [max_draft_rows, 256] F32 */
    uint32_t        *d_draft_out;  /* [64] in-graph decoded draft tokens */
    float           *d_conf_out;   /* [64] in-graph decoded draft confidences */
    /* Pinned zero-alloc D2H buffers (only 256 bytes each!) */
    uint32_t        *h_draft_out;  /* [64] */
    float           *h_conf_out;   /* [64] */
    uint8_t         *d_scratch_slab;
    uint8_t         *h_scratch_slab;
    Q4DfGraphEntry       graphs[Q4_DF_GRAPH_CAP];
    Q4DfAbsorbGraphEntry absorb_graphs[Q4_DF_ABSORB_GRAPH_CAP];
    size_t               vram_bytes;
};

static inline void q4_df_clear_graphs(Q4DrafterBe *dr) {
    if (dr == nullptr) return;
    for (uint32_t i = 0u; i < Q4_DF_GRAPH_CAP; ++i) {
        if (dr->graphs[i].exec != nullptr) (void)hipGraphExecDestroy(dr->graphs[i].exec);
        if (dr->graphs[i].graph != nullptr) (void)hipGraphDestroy(dr->graphs[i].graph);
        memset(&dr->graphs[i], 0, sizeof(dr->graphs[i]));
    }
    for (uint32_t i = 0u; i < Q4_DF_ABSORB_GRAPH_CAP; ++i) {
        if (dr->absorb_graphs[i].exec != nullptr) (void)hipGraphExecDestroy(dr->absorb_graphs[i].exec);
        if (dr->absorb_graphs[i].graph != nullptr) (void)hipGraphDestroy(dr->absorb_graphs[i].graph);
        memset(&dr->absorb_graphs[i], 0, sizeof(dr->absorb_graphs[i]));
    }
}

/* Quantize host BF16 [N, K] tensor to INT8_W32 on GPU (halves VRAM & bandwidth). */
static SfStatus q4_df_upload_int8(
    const Q4StIndex *st, const char *name, Q4DevProj *out_p,
    size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16) {
        snprintf(err, err_cap, "DFlash2 missing/invalid BF16 tensor: %s", name);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N = (uint32_t)tv.shape[0];
    const uint32_t K = (uint32_t)tv.shape[1];
    const uint32_t ng = K >> 5u;
    std::vector<int8_t> q((size_t)N * K);
    std::vector<uint16_t> sc((size_t)N * ng);
    const uint16_t *src = reinterpret_cast<const uint16_t *>(tv.data);

    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t *sr = src + (size_t)r * K;
        int8_t *qr = q.data() + (size_t)r * K;
        uint16_t *scr = sc.data() + (size_t)r * ng;
        for (uint32_t g = 0u; g < ng; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint32_t bits = (uint32_t)sr[(size_t)g * 32u + j] << 16u;
                float fv = 0.0f;
                memcpy(&fv, &bits, 4u);
                vals[j] = fv;
                float af = fabsf(fv);
                if (af > amax) amax = af;
            }
            float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            __half hs = __float2half(s);
            uint16_t hbits = 0u;
            memcpy(&hbits, &hs, 2u);
            scr[g] = hbits;
            float inv = (amax > 0.0f) ? (1.0f / __half2float(hs)) : 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                int qi = (int)lrintf(vals[j] * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                qr[(size_t)g * 32u + j] = (int8_t)qi;
            }
        }
    }
    out_p->kind = Q4_PROJ_INT8_W32;
    out_p->K = K;
    out_p->N = N;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, q.size()), err, err_cap);
    Q4_HIP_CK(hipMemcpy(dw, q.data(), q.size(), hipMemcpyHostToDevice), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sc.size() * 2u), err, err_cap);
    Q4_HIP_CK(hipMemcpy(ds, sc.data(), sc.size() * 2u, hipMemcpyHostToDevice), err, err_cap);
    out_p->w = dw;
    out_p->suh = ds;
    if (total_bytes != nullptr) *total_bytes += q.size() + sc.size() * 2u;
    return SF_OK;
}

static inline SfStatus q4_df_upload_norm(
    const Q4StIndex *st, const char *name, uint32_t n, float **out_dev,
    size_t *total_bytes, char *err, size_t err_cap
) {
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv)) {
        snprintf(err, err_cap, "DFlash2 missing norm: %s", name);
        return SF_ERR_WEIGHTS;
    }
    std::vector<float> tmp(n);
    SfStatus s = q4_st_read_f32(&tv, tmp.data(), n, 0 /* direct, NOT +1 */);
    if (s != SF_OK) return s;
    void *d = nullptr;
    Q4_HIP_CK(hipMalloc(&d, (size_t)n * sizeof(float)), err, err_cap);
    Q4_HIP_CK(hipMemcpy(d, tmp.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice), err, err_cap);
    *out_dev = (float *)d;
    if (total_bytes != nullptr) *total_bytes += (size_t)n * sizeof(float);
    return SF_OK;
}

/* ---- DFlash2 Device Kernels ---- */

__global__ void __launch_bounds__(256) q4_df_gather_taps_kernel(
    const uint16_t *__restrict__ tap_ring,
    uint16_t       *__restrict__ ctx_out,
    uint32_t       *__restrict__ pos_out,
    const uint32_t *__restrict__ kv_start_ptr,
    uint32_t        want,
    uint32_t        ring_rows,
    uint32_t        row_u16
) {
    const uint32_t r = blockIdx.y;
    if (r >= want) return;
    const uint32_t gp = (*kv_start_ptr) + r;
    const uint32_t rp = gp % ring_rows;
    if (blockIdx.x == 0u && threadIdx.x == 0u) pos_out[r] = gp;
    const uint32_t row_u4 = row_u16 >> 3u;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < row_u4) {
        reinterpret_cast<uint4 *>(ctx_out + (size_t)r * row_u16)[idx] =
            reinterpret_cast<const uint4 *>(tap_ring + (size_t)rp * row_u16)[idx];
    }
}

static __device__ __forceinline__ void q4_df_emit_w32_i8(
    const uint16_t (&yo)[8], uint32_t out_r, uint32_t D,
    int8_t *out_xq, float *out_xsc
) {
    float f[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) f[j] = q4_bf16_to_f32(yo[j]);
    float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if ((threadIdx.x & 3u) == 0u) out_xsc[(size_t)out_r * (D >> 5u) + (threadIdx.x >> 2u)] = amax * (1.0f / 127.0f);
    *reinterpret_cast<uint2 *>(out_xq + (size_t)out_r * D + (size_t)threadIdx.x * 8u) = make_uint2(
        q4_iu8_pack_i8x4(f[0], f[1], f[2], f[3], inv),
        q4_iu8_pack_i8x4(f[4], f[5], f[6], f[7], inv)
    );
}

__global__ void __launch_bounds__(256) q4_df_rmsnorm_kernel(
    const uint16_t *__restrict__ x,
    const float    *__restrict__ w,
    uint16_t       *__restrict__ out,
    uint32_t        rows,
    uint32_t        D,
    float           eps,
    int8_t         *__restrict__ out_xq = nullptr,
    float          *__restrict__ out_xsc = nullptr
) {
    __shared__ float smem[8];
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const uint16_t *xr = x + (size_t)r * D;
    uint16_t *yr = out + (size_t)r * D;
    if (D == 2048u) {
        const uint32_t d0 = threadIdx.x * 8u;
        const uint4 rx = *reinterpret_cast<const uint4 *>(xr + d0);
        const uint16_t *xp = reinterpret_cast<const uint16_t *>(&rx);
        float vf[8];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) { vf[j] = q4_bf16_to_f32(xp[j]); ss = fmaf(vf[j], vf[j], ss); }
        const float inv = rsqrtf(q4_block_sum(ss, smem) * (1.0f / 2048.0f) + eps);
        const float4 w0 = *reinterpret_cast<const float4 *>(w + d0);
        const float4 w1 = *reinterpret_cast<const float4 *>(w + d0 + 4u);
        uint16_t yo[8];
        yo[0] = q4_f32_to_bf16((vf[0] * inv) * w0.x); yo[1] = q4_f32_to_bf16((vf[1] * inv) * w0.y);
        yo[2] = q4_f32_to_bf16((vf[2] * inv) * w0.z); yo[3] = q4_f32_to_bf16((vf[3] * inv) * w0.w);
        yo[4] = q4_f32_to_bf16((vf[4] * inv) * w1.x); yo[5] = q4_f32_to_bf16((vf[5] * inv) * w1.y);
        yo[6] = q4_f32_to_bf16((vf[6] * inv) * w1.z); yo[7] = q4_f32_to_bf16((vf[7] * inv) * w1.w);
        *reinterpret_cast<uint4 *>(yr + d0) = *reinterpret_cast<const uint4 *>(yo);
        if (out_xq != nullptr) q4_df_emit_w32_i8(yo, r, D, out_xq, out_xsc);
        return;
    }
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = q4_bf16_to_f32(xr[d]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(q4_block_sum(ss, smem) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        float v = q4_bf16_to_f32(xr[d]);
        yr[d] = q4_f32_to_bf16((v * inv) * w[d]);
    }
}

/* Vectorized 8-BF16 (uint4) dynamic conv (group_size=16 -> all 8 elems share exact same group!). */
__global__ void __launch_bounds__(256) q4_df_dyn_conv_kernel(
    const uint16_t *__restrict__ x,
    const uint16_t *__restrict__ dyn,
    const uint16_t *__restrict__ base_k,
    const uint16_t *__restrict__ residual,
    uint16_t       *__restrict__ out,
    uint32_t        rows,
    uint32_t        D,
    uint32_t        group_size,
    uint32_t        block_rows,
    uint32_t        branch
) {
    const uint32_t d8 = D >> 3u;
    const size_t i8 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i8 >= (size_t)rows * d8) return;
    const uint32_t t = (uint32_t)(i8 / d8);
    const uint32_t c0 = (uint32_t)(i8 % d8) * 8u;
    const uint32_t groups = D / group_size;
    const uint32_t g = c0 / group_size;

    const uint16_t *b0p = base_k + ((size_t)branch * 2u + 0u) * D + c0;
    const uint16_t *dr = dyn + (size_t)t * 4u * groups;
    const float d0 = q4_bf16_to_f32(dr[(size_t)(branch * 2u + 0u) * groups + g]);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(b0p);
    const uint4 rx0 = *reinterpret_cast<const uint4 *>(x + (size_t)t * D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);

    if ((t % block_rows) >= 1u) {
        const float d1 = q4_bf16_to_f32(dr[(size_t)(branch * 2u + 1u) * groups + g]);
        const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + ((size_t)branch * 2u + 1u) * D + c0);
        const uint4 rx1 = *reinterpret_cast<const uint4 *>(x + (size_t)(t - 1u) * D + c0);
        const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
        const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
    }
    if (residual != nullptr) {
        const uint4 rr = *reinterpret_cast<const uint4 *>(residual + (size_t)t * D + c0);
        const uint16_t *rp = reinterpret_cast<const uint16_t *>(&rr);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] += q4_bf16_to_f32(rp[j]);
    }
    uint16_t yo[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) yo[j] = q4_f32_to_bf16(acc[j]);
    *reinterpret_cast<uint4 *>(out + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yo);
}

__global__ void __launch_bounds__(256) q4_df_qk_rope_kernel(
    const uint16_t *__restrict__ src,
    const float    *__restrict__ norm_w,
    const uint32_t *__restrict__ pos,
    float          *__restrict__ out_f32,
    uint16_t       *__restrict__ kv_ring,
    uint32_t        rows,
    uint32_t        heads,
    uint32_t        win,
    float           theta,
    float           eps
) {
    __shared__ float s_v[8][128];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t g = blockIdx.x * 8u + (uint32_t)wave;
    if (g >= rows * heads) return;
    const uint32_t r = g / heads;
    const uint32_t h = g % heads;

    const uint16_t *sp = src + (size_t)g * 128u;
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        v[j] = q4_bf16_to_f32(sp[d]);
        ss = fmaf(v[j], v[j], ss);
    }
    float inv = rsqrtf(q4_wave_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t d = (uint32_t)(lane + j * 32);
        s_v[wave][d] = q4_round_bf16(v[j] * inv * norm_w[d]);
    }
    __builtin_amdgcn_wave_barrier();

    const uint32_t p = pos[r];
    const uint32_t ring_p = p % win;
    const float neg_log2_theta = -log2f(theta);
    const float fp = (float)p;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t f = (uint32_t)lane + (uint32_t)j * 32u;
        float s, c;
        sincosf(fp * exp2f(neg_log2_theta * ((float)f * (1.0f / 64.0f))), &s, &c);
        const float a = s_v[wave][f], b = s_v[wave][f + 64u];
        const float y0 = fmaf(a, c, -b * s);
        const float y1 = fmaf(a, s,  b * c);
        if (out_f32 != nullptr) {
            out_f32[(size_t)g * 128u + f] = y0;
            out_f32[(size_t)g * 128u + f + 64u] = y1;
        }
        if (kv_ring != nullptr) {
            kv_ring[((size_t)h * win + ring_p) * 128u + f] = q4_f32_to_bf16(y0);
            kv_ring[((size_t)h * win + ring_p) * 128u + f + 64u] = q4_f32_to_bf16(y1);
        }
    }
}

__global__ void __launch_bounds__(256) q4_df_kv_write_v_kernel(
    const uint16_t *__restrict__ v_in,
    const uint32_t *__restrict__ pos,
    uint16_t       *__restrict__ v_ring,
    uint32_t        rows,
    uint32_t        kv_heads,
    uint32_t        win
) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * kv_heads * 128u) return;
    const uint32_t d = (uint32_t)(i & 127u);
    const uint32_t h = (uint32_t)((i >> 7u) % kv_heads);
    const uint32_t r = (uint32_t)(i / ((size_t)kv_heads * 128u));
    v_ring[((size_t)h * win + (pos[r] % win)) * 128u + d] = v_in[i];
}

/* Pass 19 Batched 8-Wave Split-KV Graph-Capturable DFlash2 Attention (grid.z = num_slots!). */
__global__ void __launch_bounds__(256) q4_df_attn_kernel(
    const float           *__restrict__ q_f32,
    const float           *__restrict__ blk_k_f32,
    const uint16_t        *__restrict__ blk_v_bf16,
    const Q4DfProposeArgs *__restrict__ args,
    size_t                 layer_kv_elems,
    uint16_t              *__restrict__ out_bf16,
    uint32_t               block_rows,
    uint32_t               win,
    uint32_t               is_causal
) {
    __shared__ float s_mx[8], s_ls[8], s_ov[8][128];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const uint32_t qh = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const uint32_t slot_b = blockIdx.z;
    if (r >= block_rows || qh >= 16u) return;

    const size_t r_base = (size_t)slot_b * block_rows;
    const uint32_t ctx_len = args->kv_lens[slot_b];
    const uint32_t kvh = qh >> 3u;
    const float scale = 0.08838834764831845f;
    const float4 qv = reinterpret_cast<const float4 *>(q_f32 + ((r_base + r) * 16u + qh) * 128u)[lane];
    float ov[4] = {0.f, 0.f, 0.f, 0.f};

    float mx = -INFINITY, lsum = 0.0f;
    const uint32_t end_pos = ctx_len + r;
    uint32_t ctx_start = (end_pos >= win) ? (end_pos + 1u - win) : 0u;
    if (ctx_start > ctx_len) ctx_start = ctx_len;
    const uint16_t *kr = args->k_cache[slot_b] + layer_kv_elems + (size_t)kvh * win * 128u;
    const uint16_t *vr = args->v_cache[slot_b] + layer_kv_elems + (size_t)kvh * win * 128u;

    for (uint32_t t = ctx_start + (uint32_t)wave; t < ctx_len; t += 8u) {
        const uint32_t rp = t % win;
        const uint64_t pk = reinterpret_cast<const uint64_t *>(kr + (size_t)rp * 128u)[lane];
        const uint64_t pv = reinterpret_cast<const uint64_t *>(vr + (size_t)rp * 128u)[lane];
        float dot = fmaf(qv.w, q4_bf16_to_f32((uint16_t)(pk >> 48u)),
                    fmaf(qv.z, q4_bf16_to_f32((uint16_t)((pk >> 32u) & 0xFFFFu)),
                    fmaf(qv.y, q4_bf16_to_f32((uint16_t)((pk >> 16u) & 0xFFFFu)),
                         qv.x * q4_bf16_to_f32((uint16_t)(pk & 0xFFFFu)))));
        float sc = q4_wave_sum(dot) * scale;
        float nmx = fmaxf(mx, sc);
        float p = expf(sc - nmx);
        float a = (lsum > 0.0f) ? expf(mx - nmx) : 0.0f;
        lsum = fmaf(lsum, a, p);
        ov[0] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv & 0xFFFFu)), ov[0] * a);
        ov[1] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 16u) & 0xFFFFu)), ov[1] * a);
        ov[2] = fmaf(p, q4_bf16_to_f32((uint16_t)((pv >> 32u) & 0xFFFFu)), ov[2] * a);
        ov[3] = fmaf(p, q4_bf16_to_f32((uint16_t)(pv >> 48u)), ov[3] * a);
        mx = nmx;
    }

    const uint32_t blk_lim = is_causal ? (r + 1u) : block_rows;
    for (uint32_t b = (uint32_t)wave; b < blk_lim; b += 8u) {
        const float4 kf = reinterpret_cast<const float4 *>(blk_k_f32 + ((r_base + b) * 2u + kvh) * 128u)[lane];
        const uint64_t pv = reinterpret_cast<const uint64_t *>(blk_v_bf16 + ((r_base + b) * 2u + kvh) * 128u)[lane];
        float dot = fmaf(qv.w, kf.w, fmaf(qv.z, kf.z, fmaf(qv.y, kf.y, qv.x * kf.x)));
        float sc = q4_wave_sum(dot) * scale;
        float nmx = fmaxf(mx, sc);
        float p = expf(sc - nmx);
        float a = (lsum > 0.0f) ? expf(mx - nmx) : 0.0f;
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
                float sc = expf(s_mx[w] - gmx);
                gls = fmaf(s_ls[w], sc, gls);
                const float4 vo = *reinterpret_cast<const float4 *>(s_ov[w] + lane * 4);
                go[0] = fmaf(vo.x, sc, go[0]); go[1] = fmaf(vo.y, sc, go[1]);
                go[2] = fmaf(vo.z, sc, go[2]); go[3] = fmaf(vo.w, sc, go[3]);
            }
        }
        float inv = (gls > 0.0f) ? (1.0f / gls) : 0.0f;
        uint64_t pk = (uint64_t)q4_f32_to_bf16(go[0] * inv)
                    | ((uint64_t)q4_f32_to_bf16(go[1] * inv) << 16u)
                    | ((uint64_t)q4_f32_to_bf16(go[2] * inv) << 32u)
                    | ((uint64_t)q4_f32_to_bf16(go[3] * inv) << 48u);
        reinterpret_cast<uint64_t *>(out_bf16 + ((r_base + r) * 16u + qh) * 128u)[lane] = pk;
    }
}

#include "q4_hip_dflash_batch.hpp"

#endif /* Q4_HIP_DFLASH_HPP */
