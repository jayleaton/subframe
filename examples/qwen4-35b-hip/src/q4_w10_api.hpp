/*
 * q4_w10_api.hpp — Clean host C++ interface to the Wave 10 RDNA4 (gfx1201) HIP kernel modules:
 *   1. HC INT8 packed WMMA (`q4_w10_hc.hip`): 1-launch M=1 fused norm+gates+mix, M=2..63 WMMA, M>=64 BM64 prefill.
 *   2. EXL3 MoE decode/verify (`q4_w10_moe.hip`): 2-launch M=1 & 3-launch M=2..16 (routed + shared fused).
 *   3. EXL3 W4A8 INT8 WMMA prefill (`q4_w10_w4a8.hip`): 304 TOPS routed/shared MoE + dense prefill.
 *   4. QSA WMMA12 sparse/dense attention (`q4_w10_qsa.hip`): VREG1 gated decode + MinHash Union8 prefill.
 *   5. EXL3 small-M dense (`q4_w10_dense.hip`): M=1..16 grouped fused-rot WMMA12 native EXL3 projections.
 *   6. GDN WY chunk-64 prefill (`q4_w10_gdn_wy.hip`): fused conv4 + QK-norm + gates + WY WMMA + gnorm.
 */
#ifndef Q4_W10_API_HPP
#define Q4_W10_API_HPP

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>

struct Q4W10HcWeights {
    uint8_t  *slab;    /* optional single contiguous slab backing weights */
    int8_t   *dn_q;    /* packed W12 [n_down, 8192] int8 (TP=2 legacy) */
    float    *dn_sc;   /* [n_down, 64] f32 per-128 block scales */
    int8_t   *up_q;    /* packed W12 [8192, 256] int8 */
    float    *up_sc;   /* [8192, 2] f32 per-128 block scales */
    uint32_t  n_down;  /* 260 (with inject) or 256 (final mixer) */
    uint16_t *dn_f16;  /* lossless native FP16 packed W12 [n_down, 8192] */
    uint16_t *up_f16;  /* lossless native FP16 packed W12 [8192, 256] */
};

struct Q4W10MoeTable {
    uint8_t  *slab;   /* optional single contiguous slab backing all 12 table arrays */
    uint64_t *tp_g;   /* [257] device pointers to gate trellis */
    uint64_t *tp_u;   /* [257] device pointers to up trellis */
    uint64_t *tp_d;   /* [257] device pointers to down trellis */
    int32_t  *k2_g;   /* [257] gate halves (k_bits * 2) */
    int32_t  *k2_u;   /* [257] up halves */
    int32_t  *k2_d;   /* [257] down halves */
    void     *suh_g;  /* [257, 2048] f16 */
    void     *suh_u;  /* [257, 2048] f16 */
    void     *svh_g;  /* [257, inter_local] f16 */
    void     *svh_u;  /* [257, inter_local] f16 */
    void     *suh_d;  /* [257, inter_local] f16 */
    void     *svh_d;  /* [257, 2048] f16 */
    uint32_t  inter_local;
    uint32_t  gu_halves;
    uint32_t  dn_halves;
    uint32_t  sh_gu_halves;
    uint32_t  sh_dn_halves;
    uint32_t  ready;
};

struct Q4W10Scratch {
    void       *hc_work;      /* 512 + 2*16*4128*4 bytes, zeroed at init (self-clearing) */
    uint32_t   *exl3_flags;   /* 16384 * 4 bytes, zeroed at init (self-clearing) */
    void       *sel_work;     /* 64 * 43072 bytes, zeroed at init (self-clearing) */
    uint8_t    *arena;        /* 512 MiB reusable device scratch for MoE / W4A8 / QSA / WY */
    size_t      arena_bytes;
    hipStream_t aux_stream;   /* Secondary stream for GDN WY 2-stream ping-pong overlap */
    hipEvent_t  wy_ready[2];
    hipEvent_t  wy_free[2];
};

struct Q4W10HeadScreen {
    /* Certified 4b + 4b residual target greedy screen */
    void       *codes4;     /* [K/32, N] 16B packed 4-bit Plane 1 */
    void       *scales4;    /* [K/128, N] FP16 Plane 1 scales */
    void       *codes2;     /* [N, K/32] 16B col-major 4-bit Plane 2 residual */
    void       *scales2;    /* [N, K/128] FP16 Plane 2 scales */
    float      *enorm4;     /* [N] FP32 certified L2 error bound after Plane 1 */
    float      *enorm6;     /* [N] FP32 certified L2 error bound after Plane 1+2 */
    /* Fast 2-bit drafter screen (rescored with exact EXL3 top-32 blocks) */
    void       *codes2b;    /* [K/64, N] 16B packed 2-bit codes */
    void       *scales2b;   /* [K/128, N] FP16 per-128 scales */
    /* Reusable device scratch for 32-row chunks */
    void       *xh;         /* [max_rows, K] FP16 rotated input */
    float      *y_f32;      /* [32, N] FP32 Stage 1 exact yhat4 */
    float      *bmax;       /* [32, N/128] FP32 block max */
    float      *bsum;       /* [32, N/128] FP32 block exp-sum relative to bmax */
    float      *bub4;       /* [32, (N/128)*4] FP32 Stage 1 per-wave upper bounds */
    float      *xstats;     /* [32 + 32*(K/32)] FP32 xnorm + gsum32 */
    int        *list;       /* [32 * 64] picked block indices */
    int        *uniq_list;  /* [32 * 64] deduplicated block indices (-1 for dups) */
    float      *best_val;   /* [32] exact threshold per row (global on TP=2) */
    float      *local_best; /* [32] pre-exchange local threshold per row */
    int        *k_req;      /* [32] per-row top-k count for exact screen */
    uint8_t    *need_s2;    /* [N/128] 4-bit wave refinement mask */
    int        *surv_list;  /* [N/128] surviving block indices (-1 if pruned) */
    unsigned   *flags;      /* [2] self-clearing device sync for mark */
    /* Borrowed exact EXL3 lm_head pointers for exact rescore */
    const void *trellis;
    const void *suh;
    const void *svh;
    uint32_t    halves;
    uint32_t    K;
    uint32_t    N;
    uint32_t    max_rows;
    uint32_t    ready;
};

/* Host packers matching Wave 10's GFX12 WMMA 512B coalesced wave bursts. */
static inline void q4_w10_quant_per128_i8(
    const float *src, int8_t *dst_q, float *dst_sc, size_t rows, size_t cols
) {
    const size_t n_kb = cols / 128u;
    for (size_t r = 0u; r < rows; ++r) {
        const float *rp = src + r * cols;
        int8_t *qp = dst_q + r * cols;
        float *sp = dst_sc + r * n_kb;
        for (size_t kb = 0u; kb < n_kb; ++kb) {
            const float *bp = rp + kb * 128u;
            float mx = 0.0f;
            for (size_t j = 0u; j < 128u; ++j) {
                float a = fabsf(bp[j]);
                if (a > mx) mx = a;
            }
            const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            sp[kb] = sc;
            for (size_t j = 0u; j < 128u; ++j) {
                int v = (int)lrintf(bp[j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                qp[kb * 128u + j] = (int8_t)v;
            }
        }
    }
}

static inline void q4_w10_pack_down_w12(const int8_t *src, int8_t *dst, size_t n_down) {
    constexpr size_t K = 8192u;
    for (size_t p = 0u; p < 16u; ++p) {
        for (size_t k32 = 0u; k32 < K / 32u; ++k32) {
            for (size_t lane = 0u; lane < 32u; ++lane) {
                const size_t wm_c = lane & 15u;
                const size_t wm_h = lane >> 4u;
                const size_t row = p * 16u + wm_c;
                const size_t out = p * K * 16u + (k32 * 32u + lane) * 16u;
                const size_t in0 = row * K + k32 * 32u + 8u * wm_h;
                memcpy(dst + out, src + in0, 8u);
                memcpy(dst + out + 8u, src + in0 + 16u, 8u);
            }
        }
    }
    if (n_down > 256u) {
        memcpy(dst + 256u * K, src + 256u * K, (n_down - 256u) * K);
    }
}

static inline void q4_w10_pack_up_w12(const int8_t *src, int8_t *dst) {
    constexpr size_t DIMS = 2048u;
    constexpr size_t LOW = 256u;
    for (size_t q = 0u; q < 2u; ++q) {
        for (size_t p = 0u; p < 16u; ++p) {
            for (size_t s = 0u; s < 4u; ++s) {
                for (size_t dp = 0u; dp < 32u; ++dp) {
                    for (size_t lane = 0u; lane < 32u; ++lane) {
                        const size_t wm_c = lane & 15u;
                        const size_t wm_h = lane >> 4u;
                        const size_t dl_a = q * 1024u + dp * 32u + wm_c;
                        const size_t out = (q * 16u + p) * 65536u + (s * 32u + dp) * 512u + lane * 16u;
                        const size_t in_a = (s * DIMS + dl_a) * LOW + p * 16u + 8u * wm_h;
                        const size_t in_b = (s * DIMS + dl_a + 16u) * LOW + p * 16u + 8u * wm_h;
                        memcpy(dst + out, src + in_a, 8u);
                        memcpy(dst + out + 8u, src + in_b, 8u);
                    }
                }
            }
        }
    }
}

/* --- 1. HC INT8 Packed WMMA (`q4_w10_hc.hip`) --- */
void q4_w10_hc_norm_gates_mix_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
);

void q4_w10_hc_gates_mix_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, hipStream_t stream
);

void q4_w10_hc_norm_gates_mix_wmma(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, float eps, hipStream_t stream
);

void q4_w10_hc_norm_gates_mix_iu8(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps, hipStream_t stream
);

int q4_w10_hc_norm_gates_mix_iu8_ext(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps,
    uint16_t *const *tap_slot_rings, const uint32_t *tap_pos,
    int tap_slot, uint32_t tap_n_taps, uint32_t tap_ring_rows,
    hipStream_t stream
);

struct Q4W10HcTp2Peer {
    const void     *local_recv;
    const uint32_t *dev_epoch;
    size_t          slot_bytes;
    size_t          sc_off_bytes; /* 0 = BF16 recv; >0 = per-128-group INT8 recv + F32 scales at sc_off_bytes */
    uint32_t        rank;
};

struct Q4W10HeadTp2Peer {
    float          *peer_recv_f32;
    const float    *local_recv_f32;
    uint32_t       *peer_flag;
    uint32_t       *local_flag;
    uint32_t       *dev_epoch;
    size_t          slot_f32;
};

void q4_w10_hc_prefill_fused(
    void *h_cur, const void *branch, const void *inj_in, const float *scale,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    float *rinv_scratch, uint32_t rows, float eps,
    const Q4W10HcTp2Peer *tp2_peer, const float *part_sq, hipStream_t stream
);

void q4_w10_hc_gates_mix_planar(
    const void *h_planar, const float *part_sq, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, uint32_t h_row_stride, uint32_t h_stream_stride,
    float eps, hipStream_t stream, uint32_t row_start = 0u
);

/* --- 1b. Lossless Native FP16 WMMA HC (`q4_w10_hc_f16.hip`) --- */
void q4_w10_hc_norm_gates_mix_f16_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
);

int q4_w10_hc_norm_gates_mix_f16_ext(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    void *x_f16, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps,
    uint16_t *const *tap_slot_rings, const uint32_t *tap_pos,
    int tap_slot, uint32_t tap_n_taps, uint32_t tap_ring_rows,
    hipStream_t stream
);

void q4_w10_hc_gates_mix_f16_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, hipStream_t stream
);

void q4_w10_hc_gates_mix_f16_planar(
    const void *h_planar, const float *part_sq, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, uint32_t h_row_stride, uint32_t h_stream_stride,
    float eps, hipStream_t stream, uint32_t row_start = 0u
);

/* --- 2. EXL3 MoE Decode & Verify (`q4_w10_moe.hip`) --- */
void q4_w10_router257_wmma(
    const void *x_bf16, const void *w_272, int w_is_f16, float *out_257,
    uint32_t M, uint32_t D, Q4W10Scratch *sc, hipStream_t stream
);

void q4_w10_moe_decode_m1(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
);

void q4_w10_moe_decode_verify(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
);

void q4_w10_moe_router_verify(
    const void *router257_w, int router_is_f16, float *logits257,
    const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
);

/* --- 3. EXL3 W4A8 INT8 WMMA Prefill (`q4_w10_w4a8.hip`) --- */
typedef void (*Q4W10ShW128Fn)(
    const void *x_bf16, const void *ctx, uint16_t *y_shared,
    uint8_t *scratch, size_t scratch_bytes,
    uint32_t M, uint32_t D, uint32_t inter_local, hipStream_t stream
);

void q4_w10_w4a8_moe_prefill(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
    uint32_t wts_stride,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    void *out, int out_is_f32,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream,
    Q4W10ShW128Fn sh_w128_fn = nullptr, const void *sh_w128_ctx = nullptr
);

int q4_w10_w4a8_dense_hc(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    Q4W10Scratch *sc, hipStream_t stream
);

int q4_w10_w4a8_dense_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
);

/* --- 4. QSA WMMA12 Sparse/Dense Decode & Prefill (`q4_w10_qsa.hip`) --- */
void q4_w10_qsa_decode_meta(
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
    const void *slot_meta_ptr, size_t kv_l, size_t idx_pl,
    const uint32_t *pos, void *out_bf16,
    uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
);

void q4_w10_qsa_decode_meta_v2(
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
    const void *slot_meta_ptr, size_t kv_l, size_t idx_pl,
    const uint32_t *pos, void *out_bf16,
    uint32_t M, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream,
    int skip_prep_pos
);

void q4_w10_qsa_prefill(
    const void *q_in, int q_is_bf16, const void *qg_bf16, const float *idx_q_f32,
    const void *k_bf16, const void *v_bf16, const void *idx_pooled_bf16,
    const uint32_t *pos, void *out_bf16,
    uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
);

void q4_w10_qsa_prefill_v2(
    const void *qg_bf16, const void *k_raw_bf16, const void *v_raw_bf16, const void *idx_qkv_bf16,
    const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm,
    void *k_cache_bf16, void *v_cache_bf16, void *idx_raw_cache_bf16, void *idx_pool_cache_bf16,
    const uint32_t *pos, void *out_bf16,
    uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads, uint32_t idx_heads,
    uint32_t max_seq, int is_sparse, float scale, float theta, float eps,
    Q4W10Scratch *sc, hipStream_t stream
);

/* --- 5. EXL3 Small-M Native Dense (`q4_w10_dense.hip`) --- */
int q4_w10_mm16_dense(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, int y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
);

int q4_w10_mm_pr_logits(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, float **out_bmax, uint32_t **out_bidx, double **out_bsum,
    int want_lse, int skip_y_store,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4W10Scratch *sc, hipStream_t stream
);

int q4_w10_mm_pr_prefill_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    uint8_t *scratch_ptr, size_t scratch_bytes, hipStream_t stream
);

int q4_w10_mm_pr_prefill_hc(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    Q4W10Scratch *sc, hipStream_t stream
);

/* --- 6. GDN WY Chunk-64 Prefill (`q4_w10_gdn_wy.hip`) --- */
void q4_w10_gdn_wy_prefill(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream
);

/* --- 7. EXL3 W4A8 256x128 & 256x256 Prepacked-B Dense + Router (`q4_w10_ptw1.hip`) --- */
int q4_w10_ptw1_dense_group(
    uint32_t halves, int count,
    const int8_t *const *xqs, const float *const *xscs, const float *const *xsms,
    const void *const *ts, const void *const *svhs,
    void *const *ys, const int *y_kinds, const uint32_t *ns,
    uint32_t M, uint32_t K,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
);

int q4_w10_ptw1_dense_hc(
    uint32_t halves,
    const int8_t *xq, const float *x_scale, const float *x_sum,
    const void *t, const void *svh,
    void *h, const void *inject, float *part_sq,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t streams, uint32_t h_row_stride, uint32_t h_stream_stride,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
);

void q4_w10_moe_router_prefill(
    const void *x_bf16, const void *router257_w, int w_is_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
);

/* --- 8. Unified Certified 4b+4b Target & Exact-Rescored 2b Drafter Head Screen (`q4_w10_head2b.hip`) --- */
int q4_w10_head_screen_build(
    const void *trellis, const void *suh, const void *svh,
    uint32_t halves, uint32_t K, uint32_t N, uint32_t max_rows,
    Q4W10HeadScreen *out, size_t *vram_bytes, hipStream_t stream
);
void q4_w10_head_screen_free(Q4W10HeadScreen *h);
int q4_w10_head_screen_step(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    uint32_t *out_tokens, float *out_max, float *out_lse,
    uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start,
    const Q4W10HeadTp2Peer *tp2, hipStream_t stream
);
int q4_w10_head_screen_greedy(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    uint32_t *out_tokens, float *out_max, uint32_t rows, uint32_t vocab_start,
    hipStream_t stream
);
int q4_w10_head_screen_draft_topk(
    const Q4W10HeadScreen *h, const void *x_bf16, float *y_scratch,
    float *out_max, uint32_t *out_top_ids, float *out_top_vals,
    uint32_t rows, uint32_t top_k, uint32_t vocab_start, int narrow, hipStream_t stream
);

#endif /* Q4_W10_API_HPP */
