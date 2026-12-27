/*
 * qwen35b_cuda_state.cuh — GPU weight structures, safetensors weight uploader,
 * per-slot KV/QSA/GDN/PLE pools, COW clone, and verify-replay snapshot/rollback.
 */
#ifndef QWEN35B_CUDA_STATE_CUH
#define QWEN35B_CUDA_STATE_CUH

#include "sf_arena.h"
#include "sf_cuda_graph_cache.h"
#include "qwen35b_kernels_attn.cuh"
#include "qwen35b_kernels_math.cuh"
#include "qwen35b_kernels_moe.cuh"
#include "qwen35b_safetensors.h"
#include "qwen35b_types.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QWEN_PREFILL_CHUNK 256u
#define QWEN_ARENA_BYTES   (192ull * 1024ull * 1024ull)

struct QwenHcWeights {
    __nv_bfloat16 *hc_norm;
    __nv_bfloat16 *down;
    __nv_bfloat16 *up;
    __nv_bfloat16 *inject; /* NULL for final hyper_connection_mixer */
};

struct QwenPleWeights {
    __nv_bfloat16 *key_proj;
    __nv_bfloat16 *value_proj;
    __nv_bfloat16 *norm_key;
    __nv_bfloat16 *norm_query;
    __nv_bfloat16 *norm_conv;
    __nv_bfloat16 *conv_w;
};

struct QwenLayerWeights {
    uint32_t       is_full;
    uint32_t       sub_idx; /* index within full_attn (0..9) or gdn (0..29) */
    QwenHcWeights  attn_hc;
    QwenHcWeights  mlp_hc;

    /* Linear attention (GDN) */
    __nv_bfloat16 *gdn_in_qkv;
    __nv_bfloat16 *gdn_in_z;
    __nv_bfloat16 *gdn_in_b;
    __nv_bfloat16 *gdn_in_a;
    __nv_bfloat16 *gdn_conv_w;
    float         *gdn_a_log;
    float         *gdn_dt_bias;
    float         *gdn_norm_w;
    __nv_bfloat16 *gdn_out_proj;

    /* Full attention + QSA indexer */
    __nv_bfloat16 *fa_q_proj;
    __nv_bfloat16 *fa_k_proj;
    __nv_bfloat16 *fa_v_proj;
    __nv_bfloat16 *fa_o_proj;
    __nv_bfloat16 *fa_q_norm;
    __nv_bfloat16 *fa_k_norm;
    __nv_bfloat16 *fa_idx_qk_proj;
    __nv_bfloat16 *fa_idx_q_norm;
    __nv_bfloat16 *fa_idx_k_norm;

    /* Sparse MoE */
    __nv_bfloat16 *moe_gate;
    __nv_bfloat16 *sh_gate_proj;
    __nv_bfloat16 *sh_up_proj;
    __nv_bfloat16 *sh_down_proj;
    __nv_bfloat16 *sh_expert_gate;
    uint8_t       *exp_gate_fp8;
    uint8_t       *exp_up_fp8;
    uint8_t       *exp_down_fp8;
    float         *exp_gate_scale;
    float         *exp_up_scale;
    float         *exp_down_scale;
    __nv_bfloat16 *exp_gate_bf16;
    __nv_bfloat16 *exp_up_bf16;
    __nv_bfloat16 *exp_down_bf16;
};

struct QwenSlotHost {
    uint32_t occupied;
    uint32_t seq_len;
    uint32_t snap_len;
    uint32_t has_snap;
    int64_t  ple_ctx[2];
    int64_t  snap_ple_ctx[2];
    uint32_t verify_pos0;
    uint32_t verify_rc;
    uint32_t verify_tokens[64];
};

struct QwenBackend {
    int               device_index;
    uint32_t          max_slots;
    uint32_t          max_seq_len;
    uint32_t          num_fa_layers;
    uint32_t          num_gdn_layers;
    uint32_t          has_real_weights;
    uint32_t          is_fp8_experts;
    QwenConfig        cfg;
    const QwenStIndex *st;

    cudaStream_t      stream;
    cudaEvent_t       ple_h2d_ev;
    uint32_t          ple_h2d_pending;
    cublasHandle_t    cublas;
    SfCudaGraphCache graph_cache;

    /* Weights */
    __nv_bfloat16    *w_embed;
    __nv_bfloat16    *w_lm_head;
    QwenHcWeights     w_final_hc;
    QwenPleWeights    w_ple;
    QwenLayerWeights  layers[QWEN_MAX_LAYERS];
    void            **gpu_allocs;
    uint32_t          num_gpu_allocs;
    uint32_t          cap_gpu_allocs;
    uint64_t          weights_bytes;

    /* Per-slot GPU state pools */
    __nv_bfloat16    *kv_k_pool;
    __nv_bfloat16    *kv_v_pool;
    __nv_bfloat16    *idx_kr_pool;
    __nv_bfloat16    *idx_kc_pool;
    float            *gdn_ssm_pool;
    __nv_bfloat16    *gdn_conv_pool;
    __nv_bfloat16    *ple_conv_pool;
    uint64_t          kv_pool_bytes;
    uint64_t          recurrent_pool_bytes;

    /* Per-slot snapshot buffers for concurrent multi-slot verify-replay */
    float            *snap_gdn_ssm;
    __nv_bfloat16    *snap_gdn_conv;
    __nv_bfloat16    *snap_ple_conv;

    /* Pre-allocated device scratch arena & fixed decode I/O staging */
    void             *arena_dev;
    SfArena          arena;
    QwenStepMeta     *d_meta;
    QwenStepMeta     *h_meta;
    uint32_t         *d_prefill_tokens;
    __nv_bfloat16    *d_ple_emb;
    uint16_t         *h_ple_emb;
    uint32_t         *d_out_tokens;
    uint32_t         *d_out_top_ids;
    float            *d_out_top_logits;
    float            *d_out_row_lse;
    uint32_t         *h_out_tokens;
    uint32_t         *h_out_top_ids;
    float            *h_out_top_logits;
    float            *h_out_row_lse;

    QwenSlotHost      slots[QWEN_MAX_SLOTS];
    uint64_t          total_graph_launches;
};

static inline void qwen_set_err(char *err, size_t cap, const char *msg) {
    if (err == NULL || cap == 0u) return;
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1u;
    memcpy(err, msg, n);
    err[n] = '\0';
}

static inline void *qwen_gpu_alloc(QwenBackend *be, size_t bytes, uint64_t *counter) {
    void *ptr = NULL;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return NULL;
    if (be->num_gpu_allocs == be->cap_gpu_allocs) {
        uint32_t ncap = (be->cap_gpu_allocs == 0u) ? 512u : (be->cap_gpu_allocs * 2u);
        void **narr = (void **)realloc(be->gpu_allocs, (size_t)ncap * sizeof(void *));
        if (narr == NULL) {
            (void)cudaFree(ptr);
            return NULL;
        }
        be->gpu_allocs = narr;
        be->cap_gpu_allocs = ncap;
    }
    be->gpu_allocs[be->num_gpu_allocs++] = ptr;
    if (counter != NULL) *counter += (uint64_t)bytes;
    return ptr;
}

static inline void qwen_free_weights_and_pools(QwenBackend *be) {
    sf_cuda_graph_cache_clear(&be->graph_cache);
    for (uint32_t i = 0u; i < be->num_gpu_allocs; ++i) {
        (void)cudaFree(be->gpu_allocs[i]);
    }
    free(be->gpu_allocs);
    be->gpu_allocs = NULL;
    be->num_gpu_allocs = 0u;
    be->cap_gpu_allocs = 0u;
    be->weights_bytes = 0u;
    be->kv_pool_bytes = 0u;
    be->recurrent_pool_bytes = 0u;
    be->kv_k_pool = NULL;
    be->kv_v_pool = NULL;
    be->idx_kr_pool = NULL;
    be->idx_kc_pool = NULL;
    be->gdn_ssm_pool = NULL;
    be->gdn_conv_pool = NULL;
    be->ple_conv_pool = NULL;
    be->snap_gdn_ssm = NULL;
    be->snap_gdn_conv = NULL;
    be->snap_ple_conv = NULL;
    memset(be->layers, 0, sizeof(be->layers));
    be->w_embed = NULL;
    be->w_lm_head = NULL;
    memset(&be->w_final_hc, 0, sizeof(be->w_final_hc));
    memset(&be->w_ple, 0, sizeof(be->w_ple));
}

static inline __nv_bfloat16 *upload_bf16(
    QwenBackend *be,
    const QwenStIndex *st,
    const char *name,
    char *err,
    size_t err_cap
) {
    const QwenStTensor *t = qwen_st_find(st, name);
    if (t == NULL) {
        snprintf(err, err_cap, "missing tensor: %s", name);
        return NULL;
    }
    const void *src = qwen_st_data(st, t);
    if (src == NULL) {
        snprintf(err, err_cap, "cannot slice tensor: %s", name);
        return NULL;
    }
    if (t->dtype == QWEN_DTYPE_BF16) {
        void *d = qwen_gpu_alloc(be, (size_t)t->data_bytes, &be->weights_bytes);
        if (d == NULL || cudaMemcpy(d, src, (size_t)t->data_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            snprintf(err, err_cap, "cuda upload failed for %s", name);
            return NULL;
        }
        return (__nv_bfloat16 *)d;
    }
    if (t->dtype == QWEN_DTYPE_F32) {
        size_t n = (size_t)(t->data_bytes / 4u);
        uint16_t *tmp = (uint16_t *)malloc(n * 2u);
        if (tmp == NULL) return NULL;
        const float *fs = (const float *)src;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u = 0u;
            memcpy(&u, &fs[i], 4u);
            u += 0x7FFFu + ((u >> 16u) & 1u);
            tmp[i] = (uint16_t)(u >> 16u);
        }
        void *d = qwen_gpu_alloc(be, n * 2u, &be->weights_bytes);
        int ok = (d != NULL && cudaMemcpy(d, tmp, n * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        free(tmp);
        if (!ok) {
            snprintf(err, err_cap, "cuda upload failed for %s", name);
            return NULL;
        }
        return (__nv_bfloat16 *)d;
    }
    snprintf(err, err_cap, "unsupported dtype %u for BF16 tensor %s", t->dtype, name);
    return NULL;
}

static inline float *upload_f32(
    QwenBackend *be,
    const QwenStIndex *st,
    const char *name,
    char *err,
    size_t err_cap
) {
    const QwenStTensor *t = qwen_st_find(st, name);
    if (t == NULL) {
        snprintf(err, err_cap, "missing tensor: %s", name);
        return NULL;
    }
    const void *src = qwen_st_data(st, t);
    if (src == NULL) return NULL;
    if (t->dtype == QWEN_DTYPE_F32) {
        void *d = qwen_gpu_alloc(be, (size_t)t->data_bytes, &be->weights_bytes);
        if (d == NULL || cudaMemcpy(d, src, (size_t)t->data_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            snprintf(err, err_cap, "cuda upload failed for %s", name);
            return NULL;
        }
        return (float *)d;
    }
    if (t->dtype == QWEN_DTYPE_BF16) {
        size_t n = (size_t)(t->data_bytes / 2u);
        float *tmp = (float *)malloc(n * 4u);
        if (tmp == NULL) return NULL;
        const uint16_t *bs = (const uint16_t *)src;
        for (size_t i = 0u; i < n; ++i) {
            uint32_t u = ((uint32_t)bs[i]) << 16u;
            memcpy(&tmp[i], &u, 4u);
        }
        void *d = qwen_gpu_alloc(be, n * 4u, &be->weights_bytes);
        int ok = (d != NULL && cudaMemcpy(d, tmp, n * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
        free(tmp);
        if (!ok) {
            snprintf(err, err_cap, "cuda upload failed for %s", name);
            return NULL;
        }
        return (float *)d;
    }
    snprintf(err, err_cap, "unsupported dtype %u for F32 tensor %s", t->dtype, name);
    return NULL;
}

static inline int upload_hc(
    QwenBackend *be,
    const QwenStIndex *st,
    const char *prefix,
    int has_inject,
    QwenHcWeights *dst,
    char *err,
    size_t err_cap
) {
    char k[256];
    snprintf(k, sizeof(k), "%s.hc_norm.weight", prefix);
    if ((dst->hc_norm = upload_bf16(be, st, k, err, err_cap)) == NULL) return 0;
    snprintf(k, sizeof(k), "%s.input_mix_weight_down.weight", prefix);
    if ((dst->down = upload_bf16(be, st, k, err, err_cap)) == NULL) return 0;
    snprintf(k, sizeof(k), "%s.input_mix_weight_up.weight", prefix);
    if ((dst->up = upload_bf16(be, st, k, err, err_cap)) == NULL) return 0;
    if (has_inject) {
        snprintf(k, sizeof(k), "%s.block_inject_weight.weight", prefix);
        if ((dst->inject = upload_bf16(be, st, k, err, err_cap)) == NULL) return 0;
    }
    return 1;
}

static inline int upload_experts_for_layer(
    QwenBackend *be,
    const QwenStIndex *st,
    uint32_t L,
    QwenLayerWeights *lw,
    char *err,
    size_t err_cap
) {
    const uint32_t E = be->cfg.num_experts;
    const size_t H = be->cfg.hidden_size;
    const size_t I = be->cfg.moe_intermediate_size;
    char k[256];

    if (be->is_fp8_experts != 0u) {
        size_t w_each = I * H;
        size_t s_gu = (I / 128u) * (H / 128u) * sizeof(float);
        size_t s_dn = (H / 128u) * (I / 128u) * sizeof(float);
        lw->exp_gate_fp8 = (uint8_t *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
        lw->exp_up_fp8   = (uint8_t *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
        lw->exp_down_fp8 = (uint8_t *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
        lw->exp_gate_scale = (float *)qwen_gpu_alloc(be, (size_t)E * s_gu, &be->weights_bytes);
        lw->exp_up_scale   = (float *)qwen_gpu_alloc(be, (size_t)E * s_gu, &be->weights_bytes);
        lw->exp_down_scale = (float *)qwen_gpu_alloc(be, (size_t)E * s_dn, &be->weights_bytes);
        if (!lw->exp_gate_fp8 || !lw->exp_up_fp8 || !lw->exp_down_fp8
            || !lw->exp_gate_scale || !lw->exp_up_scale || !lw->exp_down_scale) {
            qwen_set_err(err, err_cap, "OOM allocating FP8 expert tensors");
            return 0;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            const char *projs[3] = { "gate_proj", "up_proj", "down_proj" };
            uint8_t *wdst[3] = {
                lw->exp_gate_fp8 + (size_t)e * w_each,
                lw->exp_up_fp8   + (size_t)e * w_each,
                lw->exp_down_fp8 + (size_t)e * w_each
            };
            float *sdst[3] = {
                lw->exp_gate_scale + (size_t)e * (s_gu / sizeof(float)),
                lw->exp_up_scale   + (size_t)e * (s_gu / sizeof(float)),
                lw->exp_down_scale + (size_t)e * (s_dn / sizeof(float))
            };
            size_t sbytes[3] = { s_gu, s_gu, s_dn };
            for (int p = 0; p < 3; ++p) {
                snprintf(k, sizeof(k), "model.language_model.layers.%u.mlp.experts.%u.%s.weight", L, e, projs[p]);
                const QwenStTensor *tw = qwen_st_find(st, k);
                if (tw == NULL || cudaMemcpyAsync(wdst[p], qwen_st_data(st, tw), w_each, cudaMemcpyHostToDevice, be->stream) != cudaSuccess) {
                    snprintf(err, err_cap, "failed uploading expert weight %s", k);
                    return 0;
                }
                snprintf(k, sizeof(k), "model.language_model.layers.%u.mlp.experts.%u.%s.weight_scale_inv", L, e, projs[p]);
                const QwenStTensor *ts = qwen_st_find(st, k);
                if (ts == NULL || cudaMemcpyAsync(sdst[p], qwen_st_data(st, ts), sbytes[p], cudaMemcpyHostToDevice, be->stream) != cudaSuccess) {
                    snprintf(err, err_cap, "failed uploading expert scale %s", k);
                    return 0;
                }
            }
        }
        return 1;
    }

    size_t w_each = I * H * sizeof(__nv_bfloat16);
    lw->exp_gate_bf16 = (__nv_bfloat16 *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
    lw->exp_up_bf16   = (__nv_bfloat16 *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
    lw->exp_down_bf16 = (__nv_bfloat16 *)qwen_gpu_alloc(be, (size_t)E * w_each, &be->weights_bytes);
    if (!lw->exp_gate_bf16 || !lw->exp_up_bf16 || !lw->exp_down_bf16) {
        qwen_set_err(err, err_cap, "OOM allocating BF16 expert tensors");
        return 0;
    }
    snprintf(k, sizeof(k), "model.language_model.layers.%u.mlp.experts.gate_up_proj", L);
    const QwenStTensor *tgu = qwen_st_find(st, k);
    snprintf(k, sizeof(k), "model.language_model.layers.%u.mlp.experts.down_proj", L);
    const QwenStTensor *tdn = qwen_st_find(st, k);
    if (tgu != NULL && tdn != NULL) {
        const uint8_t *src_gu = (const uint8_t *)qwen_st_data(st, tgu);
        const uint8_t *src_dn = (const uint8_t *)qwen_st_data(st, tdn);
        if (tgu->dtype != QWEN_DTYPE_BF16 || tdn->dtype != QWEN_DTYPE_BF16
            || src_gu == NULL || src_dn == NULL
            || tgu->data_bytes != (size_t)E * 2u * w_each || tdn->data_bytes != (size_t)E * w_each
            || cudaMemcpyAsync(lw->exp_down_bf16, src_dn, (size_t)E * w_each, cudaMemcpyHostToDevice, be->stream) != cudaSuccess) {
            snprintf(err, err_cap, "failed uploading fused 3D BF16 experts for layer %u", L);
            return 0;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            if (cudaMemcpyAsync(lw->exp_gate_bf16 + (size_t)e * I * H, src_gu + (size_t)e * 2u * w_each, w_each, cudaMemcpyHostToDevice, be->stream) != cudaSuccess
                || cudaMemcpyAsync(lw->exp_up_bf16 + (size_t)e * I * H, src_gu + ((size_t)e * 2u + 1u) * w_each, w_each, cudaMemcpyHostToDevice, be->stream) != cudaSuccess) {
                snprintf(err, err_cap, "failed uploading fused 3D BF16 gate_up layer %u expert %u", L, e);
                return 0;
            }
        }
        return 1;
    }
    for (uint32_t e = 0u; e < E; ++e) {
        const char *projs[3] = { "gate_proj", "up_proj", "down_proj" };
        __nv_bfloat16 *wdst[3] = {
            lw->exp_gate_bf16 + (size_t)e * I * H,
            lw->exp_up_bf16   + (size_t)e * I * H,
            lw->exp_down_bf16 + (size_t)e * I * H
        };
        for (int p = 0; p < 3; ++p) {
            snprintf(k, sizeof(k), "model.language_model.layers.%u.mlp.experts.%u.%s.weight", L, e, projs[p]);
            const QwenStTensor *tw = qwen_st_find(st, k);
            if (tw == NULL || cudaMemcpy(wdst[p], qwen_st_data(st, tw), w_each, cudaMemcpyHostToDevice) != cudaSuccess) {
                snprintf(err, err_cap, "failed uploading BF16 expert %s", k);
                return 0;
            }
        }
    }
    return 1;
}

static inline SfStatus qwen_alloc_slot_pools(QwenBackend *be, char *err, size_t err_cap) {
    uint32_t fa = be->num_fa_layers;
    uint32_t gdn = be->num_gdn_layers;
    size_t S = be->max_slots;
    size_t L = be->max_seq_len;
    size_t hc_dim = (size_t)be->cfg.hidden_size * be->cfg.hc_count;
    size_t kv_each = (size_t)fa * 2u * L * 256u * sizeof(__nv_bfloat16);
    size_t kr_each = (size_t)fa * L * 128u * sizeof(__nv_bfloat16);
    size_t kc_each = (size_t)fa * (L >> 2) * 128u * sizeof(__nv_bfloat16);
    size_t ssm_each = (size_t)gdn * 32u * 128u * 128u * sizeof(float);
    size_t conv_each = (size_t)gdn * 3u * 8192u * sizeof(__nv_bfloat16);
    size_t ple_each = 9u * hc_dim * sizeof(__nv_bfloat16);

    be->kv_k_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * kv_each, &be->kv_pool_bytes);
    be->kv_v_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * kv_each, &be->kv_pool_bytes);
    be->idx_kr_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * kr_each, &be->kv_pool_bytes);
    be->idx_kc_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * kc_each, &be->kv_pool_bytes);
    be->gdn_ssm_pool = (float *)qwen_gpu_alloc(be, S * ssm_each, &be->recurrent_pool_bytes);
    be->gdn_conv_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * conv_each, &be->recurrent_pool_bytes);
    be->ple_conv_pool = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * ple_each, &be->recurrent_pool_bytes);

    be->snap_gdn_ssm = (float *)qwen_gpu_alloc(be, S * ssm_each, &be->recurrent_pool_bytes);
    be->snap_gdn_conv = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * conv_each, &be->recurrent_pool_bytes);
    be->snap_ple_conv = (__nv_bfloat16 *)qwen_gpu_alloc(be, S * ple_each, &be->recurrent_pool_bytes);

    if (!be->kv_k_pool || !be->kv_v_pool || !be->idx_kr_pool || !be->idx_kc_pool
        || !be->gdn_ssm_pool || !be->gdn_conv_pool || !be->ple_conv_pool
        || !be->snap_gdn_ssm || !be->snap_gdn_conv || !be->snap_ple_conv) {
        size_t free_b = 0u, total_b = 0u;
        (void)cudaMemGetInfo(&free_b, &total_b);
        snprintf(
            err, err_cap,
            "OOM allocating slot pools (fa=%u gdn=%u S=%zu L=%zu weights=%.2fGiB free=%.2fGiB err=%s)",
            fa, gdn, S, L,
            (double)be->weights_bytes / 1073741824.0,
            (double)free_b / 1073741824.0,
            cudaGetErrorString(cudaGetLastError())
        );
        return SF_ERR_OUT_OF_MEMORY;
    }
    return SF_OK;
}

static inline void qwen_zero_slot_state(QwenBackend *be, uint32_t slot_id) {
    if (be->gdn_ssm_pool == NULL) return;
    size_t gdn = be->num_gdn_layers;
    size_t hc_dim = (size_t)be->cfg.hidden_size * be->cfg.hc_count;
    size_t ssm_each = gdn * 32u * 128u * 128u * sizeof(float);
    size_t conv_each = gdn * 3u * 8192u * sizeof(__nv_bfloat16);
    size_t ple_each = 9u * hc_dim * sizeof(__nv_bfloat16);
    (void)cudaMemsetAsync((uint8_t *)be->gdn_ssm_pool + (size_t)slot_id * ssm_each, 0, ssm_each, be->stream);
    (void)cudaMemsetAsync((uint8_t *)be->gdn_conv_pool + (size_t)slot_id * conv_each, 0, conv_each, be->stream);
    (void)cudaMemsetAsync((uint8_t *)be->ple_conv_pool + (size_t)slot_id * ple_each, 0, ple_each, be->stream);
}

static inline SfStatus load_real_weights_cuda(
    QwenBackend *be,
    const QwenConfig *cfg,
    const QwenStIndex *st,
    char *err,
    size_t err_cap
) {
    if ((be->w_embed = upload_bf16(be, st, "model.language_model.embed_tokens.weight", err, err_cap)) == NULL
        || (be->w_lm_head = upload_bf16(be, st, "lm_head.weight", err, err_cap)) == NULL
        || !upload_hc(be, st, "model.language_model.hyper_connection_mixer", 0, &be->w_final_hc, err, err_cap)) {
        return SF_ERR_WEIGHTS;
    }
    char pfx[160], key[384];
    if (cfg->ple_layer_idx != UINT32_MAX) {
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.ple", cfg->ple_layer_idx);
        snprintf(key, sizeof(key), "%s.key_proj.weight", pfx);
        be->w_ple.key_proj = upload_bf16(be, st, key, err, err_cap);
        snprintf(key, sizeof(key), "%s.value_proj.weight", pfx);
        be->w_ple.value_proj = upload_bf16(be, st, key, err, err_cap);
        snprintf(key, sizeof(key), "%s.norm_key.weight", pfx);
        be->w_ple.norm_key = upload_bf16(be, st, key, err, err_cap);
        snprintf(key, sizeof(key), "%s.norm_query.weight", pfx);
        be->w_ple.norm_query = upload_bf16(be, st, key, err, err_cap);
        snprintf(key, sizeof(key), "%s.norm_conv.weight", pfx);
        be->w_ple.norm_conv = upload_bf16(be, st, key, err, err_cap);
        snprintf(key, sizeof(key), "%s.conv1d.weight", pfx);
        be->w_ple.conv_w = upload_bf16(be, st, key, err, err_cap);
        if (!be->w_ple.key_proj || !be->w_ple.value_proj || !be->w_ple.norm_key
            || !be->w_ple.norm_query || !be->w_ple.norm_conv || !be->w_ple.conv_w) return SF_ERR_WEIGHTS;
    }
    for (uint32_t L = 0u; L < cfg->num_layers; ++L) {
        QwenLayerWeights *lw = &be->layers[L];
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.attn_hyper_connection", L);
        if (!upload_hc(be, st, pfx, 1, &lw->attn_hc, err, err_cap)) return SF_ERR_WEIGHTS;
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.mlp_hyper_connection", L);
        if (!upload_hc(be, st, pfx, 1, &lw->mlp_hc, err, err_cap)) return SF_ERR_WEIGHTS;
        if (lw->is_full == 0u) {
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.linear_attn", L);
            snprintf(key, sizeof(key), "%s.in_proj_qkv.weight", pfx);
            if (!(lw->gdn_in_qkv = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.in_proj_z.weight", pfx);
            if (!(lw->gdn_in_z = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.in_proj_b.weight", pfx);
            if (!(lw->gdn_in_b = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.in_proj_a.weight", pfx);
            if (!(lw->gdn_in_a = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.conv1d.weight", pfx);
            if (!(lw->gdn_conv_w = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.A_log", pfx);
            if (!(lw->gdn_a_log = upload_f32(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.dt_bias", pfx);
            if (!(lw->gdn_dt_bias = upload_f32(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.norm.weight", pfx);
            if (!(lw->gdn_norm_w = upload_f32(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.out_proj.weight", pfx);
            if (!(lw->gdn_out_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        } else {
            snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.self_attn", L);
            snprintf(key, sizeof(key), "%s.q_proj.weight", pfx);
            if (!(lw->fa_q_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.k_proj.weight", pfx);
            if (!(lw->fa_k_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.v_proj.weight", pfx);
            if (!(lw->fa_v_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.o_proj.weight", pfx);
            if (!(lw->fa_o_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.q_norm.weight", pfx);
            if (!(lw->fa_q_norm = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.k_norm.weight", pfx);
            if (!(lw->fa_k_norm = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.indexer.index_qk_proj.weight", pfx);
            if (!(lw->fa_idx_qk_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.indexer.q_layernorm.weight", pfx);
            if (!(lw->fa_idx_q_norm = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
            snprintf(key, sizeof(key), "%s.indexer.k_layernorm.weight", pfx);
            if (!(lw->fa_idx_k_norm = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        }
        snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u.mlp", L);
        snprintf(key, sizeof(key), "%s.gate.weight", pfx);
        if (!(lw->moe_gate = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        snprintf(key, sizeof(key), "%s.shared_expert.gate_proj.weight", pfx);
        if (!(lw->sh_gate_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        snprintf(key, sizeof(key), "%s.shared_expert.up_proj.weight", pfx);
        if (!(lw->sh_up_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        snprintf(key, sizeof(key), "%s.shared_expert.down_proj.weight", pfx);
        if (!(lw->sh_down_proj = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        snprintf(key, sizeof(key), "%s.shared_expert_gate.weight", pfx);
        if (!(lw->sh_expert_gate = upload_bf16(be, st, key, err, err_cap))) return SF_ERR_WEIGHTS;
        if (!upload_experts_for_layer(be, st, L, lw, err, err_cap)) return SF_ERR_WEIGHTS;
    }
    SfStatus pst = qwen_alloc_slot_pools(be, err, err_cap);
    if (pst != SF_OK) return pst;
    if (cudaStreamSynchronize(be->stream) != cudaSuccess) {
        qwen_set_err(err, err_cap, "cudaStreamSynchronize failed after weight upload");
        return SF_ERR_BACKEND;
    }
    return SF_OK;
}

#endif /* QWEN35B_CUDA_STATE_CUH */
