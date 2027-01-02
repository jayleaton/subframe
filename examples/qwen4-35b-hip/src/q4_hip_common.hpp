/*
 * q4_hip_common.hpp — Shared HIP/RDNA4 device helpers, weight structs, and slot layouts.
 */
#ifndef Q4_HIP_COMMON_HPP
#define Q4_HIP_COMMON_HPP

#include "q4_types.h"
#include "q4_safetensors.h"
#include "q4_w10_api.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

static constexpr uint32_t Q4_PREFILL_CHUNK = 8192u;
static constexpr uint32_t Q4_IDX_RAW_RING  = 2048u;

#define Q4_HIP_CK(expr, err_buf, err_cap)                                         \
    do {                                                                          \
        hipError_t _e = (expr);                                                   \
        if (_e != hipSuccess) {                                                   \
            if ((err_buf) != nullptr && (err_cap) > 0u) {                         \
                snprintf((err_buf), (err_cap), "HIP error %d (%s) at %s:%d",      \
                         (int)_e, hipGetErrorString(_e), __FILE__, __LINE__);     \
            }                                                                     \
            return SF_ERR_BACKEND;                                                \
        }                                                                         \
    } while (0)

static __device__ __forceinline__ float q4_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16u);
}

static __device__ __forceinline__ uint16_t q4_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16u) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return (uint16_t)((u + bias) >> 16u);
}

static __device__ __forceinline__ float q4_f16_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

static __device__ __forceinline__ float q4_round_bf16(float f) {
    return q4_bf16_to_f32(q4_f32_to_bf16(f));
}

static __device__ __forceinline__ float q4_silu(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

static __device__ __forceinline__ float q4_sigmoid(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

static __device__ __forceinline__ void q4_lds_barrier() {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

static __device__ __forceinline__ uint4 q4_load_tr_b128(const uint16_t *p) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    typedef short q4_i16x8 __attribute__((ext_vector_type(8)));
    auto *gp = (__attribute__((address_space(1))) q4_i16x8 *)(uintptr_t)p;
    return __builtin_bit_cast(uint4, __builtin_amdgcn_global_load_tr_b128_v8i16(gp));
#else
    (void)p;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

static __device__ __forceinline__ void q4_band_tile(uint32_t &bx, uint32_t &by) {
    constexpr uint32_t kBand = 4u;
    const uint32_t cols = gridDim.x;
    const uint32_t rows = gridDim.y;
    const uint32_t b = blockIdx.y * cols + blockIdx.x;
    const uint32_t first = (b / (kBand * cols)) * kBand;
    const uint32_t in_band = b - first * cols;
    const uint32_t height = (rows - first < kBand) ? (rows - first) : kBand;
    by = first + (in_band % height);
    bx = in_band / height;
}

static __device__ __forceinline__ float q4_wave_sum(float v) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor(v, mask, 32);
    }
#endif
    return v;
}

static __device__ __forceinline__ float q4_wave_max(float v) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto step = [&](auto xchg) { v = fmaxf(v, __uint_as_float(xchg(__float_as_uint(v)))); };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
#else
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor(v, mask, 32));
    }
#endif
    return v;
}

/* Unified quantized or dense linear projection on device: Y[M, N] = X[M, K] * W^T. */
struct Q4DevProj {
    uint32_t kind;        /* enum Q4ProjKind */
    uint32_t K;           /* input features */
    uint32_t N;           /* output features */
    uint32_t k_bits;      /* EXL3 bits per weight (4, 5, 6, 8) */
    uint32_t mul1_code;   /* EXL3 mul1 codebook constant (usually 0x83DCD12Du) */
    void    *w;           /* EXL3 trellis [K/16, N/16, k_bits*16] I16, or BF16/F16/I8 [N, K] */
    void    *suh;         /* EXL3 suh [K] F16, or INT8_W32 scales [N, K/32] F16 */
    void    *svh;         /* EXL3 svh [N] F16 */
};

struct Q4DevHc {
    float          *hc_norm; /* [4 * 2048] F32 (already 1+w centred) */
    Q4DevProj       down;    /* [hc_lowrank, 8192] */
    Q4DevProj       inject;  /* [hc_count, 8192] (optional, absent on final mixer) */
    Q4DevProj       up;      /* [8192, hc_lowrank] */
    Q4W10HcWeights  w10;     /* Wave 10 packed INT8 WMMA HC weights */
    uint32_t        has_inject;
};

struct Q4DevGdn {
    Q4DevProj in_qkv;     /* [q_dim + k_dim + v_dim, 2048] (sharded on TP=2) */
    Q4DevProj in_z;       /* [v_dim, 2048] (sharded on TP=2) */
    Q4DevProj in_a;       /* [v_heads, 2048] (sharded on TP=2) */
    Q4DevProj in_b;       /* [v_heads, 2048] (sharded on TP=2) */
    Q4DevProj out_proj;   /* [2048, v_dim] (row-sharded on TP=2 -> partial sum) */
    float    *conv_w;     /* [conv_ch, 4] F32 */
    float    *a_log;      /* [v_heads] F32 */
    float    *dt_bias;    /* [v_heads] F32 */
    float    *norm_w;     /* [128] F32 (direct, NOT +1) */
};

struct Q4DevQsa {
    Q4DevProj q_proj;     /* [2 * q_heads * head_dim, 2048] (Q + gate interleaved per head) */
    Q4DevProj k_proj;     /* [kv_heads * head_dim, 2048] */
    Q4DevProj v_proj;     /* [kv_heads * head_dim, 2048] */
    Q4DevProj o_proj;     /* [2048, q_heads * head_dim] (row-sharded on TP=2) */
    Q4DevProj idx_qkv;    /* [(idx_heads + 1) * idx_dim, 2048] (replicated) */
    float    *q_norm;     /* [256] F32 (1+w centred) */
    float    *k_norm;     /* [256] F32 (1+w centred) */
    float    *iq_norm;    /* [128] F32 (1+w centred) */
    float    *ik_norm;    /* [128] F32 (1+w centred) */
};

struct Q4DevMoe {
    Q4DevProj     router;       /* [256, 2048] */
    Q4DevProj     sh_gate;      /* [1, 2048] */
    Q4DevProj     router257;    /* [257, 2048] stacked router + shared_expert_gate */
    Q4DevProj     sh_gate_proj; /* [sh_inter_local, 2048] */
    Q4DevProj     sh_up_proj;   /* [sh_inter_local, 2048] */
    Q4DevProj     sh_down_proj; /* [2048, sh_inter_local] */
    Q4DevProj     sh_gate_w128; /* optional W128 copy for fast prefill */
    Q4DevProj     sh_up_w128;   /* optional W128 copy for fast prefill */
    Q4DevProj     sh_down_w128; /* optional W128 copy for fast prefill */
    Q4W10MoeTable w10;          /* Wave 10 257-expert pointer/scale table */
    uint32_t  expert_start; /* 0 on TP1/Rank0, 128 on Rank1 */
    uint32_t  expert_count; /* 256 on TP1, 128 on TP2 */
    uint32_t  gu_k_bits;    /* EXL3 k_bits for gate/up */
    uint32_t  dn_k_bits;    /* EXL3 k_bits for down */
    /* Contiguous packed arrays across local experts for zero-indirection MoE dispatch! */
    void     *exp_slab;         /* optional single contiguous slab backing all 9 expert arrays */
    void     *exp_gate_trellis; /* [expert_count, ...] */
    void     *exp_gate_suh;     /* [expert_count, 2048] F16 */
    void     *exp_gate_svh;     /* [expert_count, 512] F16 */
    void     *exp_up_trellis;   /* [expert_count, ...] */
    void     *exp_up_suh;       /* [expert_count, 2048] F16 */
    void     *exp_up_svh;       /* [expert_count, 512] F16 */
    void     *exp_dn_trellis;   /* [expert_count, ...] */
    void     *exp_dn_suh;       /* [expert_count, 512] F16 */
    void     *exp_dn_svh;       /* [expert_count, 2048] F16 */
    size_t    gu_trellis_stride;/* bytes per expert gate/up trellis */
    size_t    dn_trellis_stride;/* bytes per expert down trellis */
};

struct Q4DevLayer {
    uint32_t is_full_attn;
    uint32_t type_index;    /* 0..29 for GDN, 0..9 for QSA */
    Q4DevHc  ahc;
    Q4DevHc  mhc;
    Q4DevGdn gdn;
    Q4DevQsa qsa;
    Q4DevMoe moe;
};

struct Q4DevPle {
    uint32_t  enabled;
    uint32_t  layer_id;     /* 2 */
    Q4DevProj kv_proj;      /* [5 * 2048, 2048] (4 streams K + 1 V) */
    float    *key_norm;     /* [8192] F32 (1+w centred) */
    float    *query_norm;   /* [8192] F32 (1+w centred) */
    float    *conv_norm;    /* [8192] F32 (1+w centred) */
    float    *conv_w;       /* [8192, 4] F32 */
};

/* Per-slot persistent recurrent + KV + PLE state on GPU */
struct Q4HipSlot {
    uint8_t   in_use;
    uint8_t   has_snap;
    uint8_t   prefill_no_logits;
    uint32_t  seq_len;
    uint32_t  snap_len;
    uint32_t  pooled_blocks;
    uint32_t  snap_pooled_blocks;
    uint32_t  replay_count;
    int64_t   ngram_hist[Q4_NGRAM_CTX];
    int64_t   snap_ngram_hist[Q4_NGRAM_CTX];
    int64_t   replay_ngram_hist[Q4_MAX_DRAFT_WIDTH + 1u][Q4_NGRAM_CTX];
    /* GDN recurrent states [30 layers]:
     *   ssm:  [30, v_heads_local, 128, 128] F32
     *   conv: [30, 3, conv_ch_local] BF16 */
    float    *gdn_ssm;
    uint16_t *gdn_conv;
    /* Snapshot + replay buffers for zero-snapshot verify/commit */
    uint16_t *gdn_conv_snap;
    float    *gdn_qkv_replay;      /* [30, MAX_VERIFY, kw + vw + 2*v_heads] F32 (buf 0) */
    float    *gdn_qkv_replay_alt;  /* double-buffer (buf 1) for fused lazy GDN SSM commit */
    uint16_t *gdn_conv_replay;     /* [30, MAX_VERIFY, 3, conv_ch_local] BF16 */
    uint32_t  pending_gdn_acc;     /* deferred GDN SSM commit steps (0..8) */
    uint8_t   gdn_rep_cur;         /* active write buffer index (0 or 1) */
    uint8_t   pending_gdn_buf;     /* buffer index holding pending_gdn_acc replay */
    /* QSA KV caches [10 layers]:
     *   k, v:   [10, kv_heads_local, max_seq, 256] BF16
     *   idx_k:  [10, max_seq, 128] BF16 (raw indexer keys)
     *   pooled: [10, max_seq/4, 128] BF16 (pooled block keys) */
    uint16_t *qsa_k;
    uint16_t *qsa_v;
    uint16_t *qsa_idx_raw;
    uint16_t *qsa_idx_pooled;
    /* PLE dilated causal conv tail: [9, 8192] BF16 ((taps-1)*dilation = 3*3 = 9 rows) */
    uint16_t *ple_tail;
    uint16_t *ple_tail_snap;
    uint16_t *ple_tail_replay;  /* [MAX_VERIFY + 9, 8192] BF16 */
    /* DFlash2 target hidden-state tap ring: [tap_ring_rows, 5 * 2048] BF16 */
    uint16_t *tap_ring;
    uint32_t  tap_written;
    uint8_t  *slot_slab;        /* single contiguous slab backing all per-slot GPU arrays */
};

#endif /* Q4_HIP_COMMON_HPP */
