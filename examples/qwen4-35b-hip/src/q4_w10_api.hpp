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
    int8_t  *dn_q;    /* packed W12 [n_down, 8192] int8 */
    float   *dn_sc;   /* [n_down, 64] f32 per-128 block scales */
    int8_t  *up_q;    /* packed W12 [8192, 256] int8 */
    float   *up_sc;   /* [8192, 2] f32 per-128 block scales */
    uint32_t n_down;  /* 260 (with inject) or 256 (final mixer) */
};

struct Q4W10MoeTable {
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
    void     *hc_work;      /* 512 + 2*16*4128*4 bytes, zeroed at init (self-clearing) */
    uint32_t *exl3_flags;   /* 16384 * 4 bytes, zeroed at init (self-clearing) */
    void     *sel_work;     /* 64 * 43072 bytes, zeroed at init (self-clearing) */
    uint8_t  *arena;        /* 256 MiB reusable device scratch for MoE / W4A8 / QSA / WY */
    size_t    arena_bytes;
};

struct Q4W10Head2b {
    void       *codes;      /* [K/64, N] 16-byte packed 2-bit codes */
    void       *scales;     /* [K/128, N] FP16 per-128 scales */
    void       *bmax;       /* [8, N/128] FP32 block max scratch */
    void       *xh;         /* [max_rows, K] FP16 rotated input scratch */
    const void *suh;        /* borrowed [K] FP16 input Hadamard sign vector */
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

/* --- 2. EXL3 MoE Decode & Verify (`q4_w10_moe.hip`) --- */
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

/* --- 3. EXL3 W4A8 INT8 WMMA Prefill (`q4_w10_w4a8.hip`) --- */
void q4_w10_w4a8_moe_prefill(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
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
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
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

void q4_w10_qsa_prefill(
    const float *q_f32, const void *qg_bf16, const float *idx_q_f32,
    const void *k_bf16, const void *v_bf16, const void *idx_pooled_bf16,
    const uint32_t *pos, void *out_bf16,
    uint32_t rows, uint32_t pos_start, uint32_t heads, uint32_t kv_heads, uint32_t max_seq,
    int is_sparse, float scale, Q4W10Scratch *sc, hipStream_t stream
);

/* --- 5. EXL3 Small-M Native Dense (`q4_w10_dense.hip`) --- */
int q4_w10_mm16_dense(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, int y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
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

/* --- 7. EXL3 W4A8 256x128 & 256x256 Prepacked-B Dense (`q4_w10_ptw1.hip`) --- */
int q4_w10_ptw1_dense_group(
    uint32_t halves, int count,
    const int8_t *const *xqs, const float *const *xscs, const float *const *xsms,
    const void *const *ts, const void *const *svhs,
    void *const *ys, const int *y_kinds, const uint32_t *ns,
    uint32_t M, uint32_t K,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
);

/* --- 8. Drafter-Only 2-Bit Head Screen (`q4_w10_head2b.hip`) --- */
int q4_w10_head2b_build(
    const void *trellis, const void *suh, const void *svh,
    uint32_t halves, uint32_t K, uint32_t N, uint32_t max_rows,
    Q4W10Head2b *out, size_t *vram_bytes, hipStream_t stream
);
void q4_w10_head2b_free(Q4W10Head2b *h);
int q4_w10_head2b_run(
    const Q4W10Head2b *h, const void *x_bf16, float *out_f32, uint32_t rows, hipStream_t stream
);

#endif /* Q4_W10_API_HPP */
