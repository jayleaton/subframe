/*
 * qwen35b_cuda_forward.cuh — Full 40-layer forward pass (PLE + Hyper-Connections
 * + GDN / Full-Attn+QSA + Sparse MoE + final HC mixer + lm_head) and
 * LmfCudaGraphCache capture/replay callbacks.
 */
#ifndef QWEN35B_CUDA_FORWARD_CUH
#define QWEN35B_CUDA_FORWARD_CUH

#include "qwen35b_cuda_state.cuh"

static inline void qwen_linear_bf16(
    QwenBackend *be,
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *w,
    __nv_bfloat16 *y,
    uint32_t T,
    uint32_t N,
    uint32_t K
) {
    if (T <= 16u) {
        dim3 grid((N + 3u) / 4u, T);
        k_gemv_bf16<<<grid, 128u, 0, be->stream>>>(x, w, y, T, N, K);
    } else {
        float alpha = 1.0f;
        float beta = 0.0f;
        (void)cublasGemmEx(
            be->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)T, (int)K, &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K, &beta,
            y, CUDA_R_16BF, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
    }
}

static inline void qwen_linear_f32(
    QwenBackend *be,
    const __nv_bfloat16 *x,
    const __nv_bfloat16 *w,
    float *y,
    uint32_t T,
    uint32_t N,
    uint32_t K
) {
    if (T <= 16u) {
        dim3 grid((N + 3u) / 4u, T);
        k_gemv_bf16_f32<<<grid, 128u, 0, be->stream>>>(x, w, y, T, N, K);
    } else {
        float alpha = 1.0f;
        float beta = 0.0f;
        (void)cublasGemmEx(
            be->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)T, (int)K, &alpha,
            w, CUDA_R_16BF, (int)K,
            x, CUDA_R_16BF, (int)K, &beta,
            y, CUDA_R_32F, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
    }
}

static inline LmfStatus qwen_run_forward(
    QwenBackend *be,
    uint32_t T,
    int is_decode,
    uint32_t fixed_slot,
    uint32_t fixed_pos0,
    int compute_logits,
    int all_rows_logits,
    uint32_t top_k,
    int return_topk,
    uint32_t *out_tok_dev,
    uint32_t *out_top_ids_dev,
    float *out_top_logits_dev,
    float *out_lse_dev
) {
    const QwenConfig *c = &be->cfg;
    const uint32_t H = c->hidden_size;
    const uint32_t HC = c->hc_count;
    const uint32_t HCD = H * HC;
    const uint32_t V = c->vocab_size;
    const uint32_t I = c->moe_intermediate_size;
    const uint32_t Kexp = c->num_experts_per_tok;

    lmf_arena_reset(&be->arena);
    __nv_bfloat16 *d_H        = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * HCD * 2u);
    __nv_bfloat16 *d_Hn       = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * HCD * 2u);
    __nv_bfloat16 *d_hc_d     = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * c->hc_lowrank * 2u);
    __nv_bfloat16 *d_hc_u     = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * HCD * 2u);
    __nv_bfloat16 *d_hc_inj   = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * HC * 2u);
    __nv_bfloat16 *d_mixed    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * H * 2u);
    __nv_bfloat16 *d_blk_out  = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * H * 2u);

    __nv_bfloat16 *d_qkv      = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 8192u * 2u);
    __nv_bfloat16 *d_z_or_q   = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 4096u * 2u);
    __nv_bfloat16 *d_aout     = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 4096u * 2u);
    __nv_bfloat16 *d_fa_gate  = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 4096u * 2u);
    __nv_bfloat16 *d_k_raw    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 512u * 2u);
    __nv_bfloat16 *d_v_raw    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 512u * 2u);
    __nv_bfloat16 *d_idx_qk   = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 640u * 2u);
    __nv_bfloat16 *d_idx_q    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 512u * 2u);
    __nv_bfloat16 *d_gdn_b    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 32u * 2u);
    __nv_bfloat16 *d_gdn_a    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 32u * 2u);
    float         *d_qsa_sc   = (float *)lmf_arena_alloc(&be->arena, (size_t)T * (be->max_seq_len >> 2) * 4u);
    uint32_t      *d_qsa_sel  = (uint32_t *)lmf_arena_alloc(&be->arena, (size_t)T * QWEN_QSA_BUDGET_GROUPS * 4u);

    float         *d_rlogits  = (float *)lmf_arena_alloc(&be->arena, (size_t)T * c->num_experts * 4u);
    uint32_t      *d_topk_ids = (uint32_t *)lmf_arena_alloc(&be->arena, (size_t)T * Kexp * 4u);
    float         *d_topk_w   = (float *)lmf_arena_alloc(&be->arena, (size_t)T * Kexp * 4u);
    __nv_bfloat16 *d_inter    = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * Kexp * I * 2u);
    __nv_bfloat16 *d_sh_g     = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * I * 2u);
    __nv_bfloat16 *d_sh_u     = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * I * 2u);
    __nv_bfloat16 *d_sh_out   = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * H * 2u);
    __nv_bfloat16 *d_sh_gate  = (__nv_bfloat16 *)lmf_arena_alloc(&be->arena, (size_t)T * 1u * 2u);
    if (be->arena.overflow_count != 0u || d_sh_gate == NULL) {
        return LMF_ERR_OUT_OF_MEMORY;
    }

    dim3 emb_g((H + 255u) / 256u, T);
    if (is_decode) {
        k_embed_repeat_decode<<<emb_g, 256u, 0, be->stream>>>(be->w_embed, be->d_meta, d_H, H, HC, V);
    } else {
        k_embed_repeat_prefill<<<emb_g, 256u, 0, be->stream>>>(be->w_embed, be->d_prefill_tokens, d_H, T, H, HC, V);
    }

    const QwenStepMeta *opt_meta = is_decode ? be->d_meta : NULL;
    float inv_hc = 1.0f / (float)HC;

    for (uint32_t L = 0u; L < c->num_layers; ++L) {
        const QwenLayerWeights *lw = &be->layers[L];

        if (L == c->ple_layer_idx && be->w_ple.key_proj != NULL) {
            qwen_linear_bf16(be, be->d_ple_emb, be->w_ple.key_proj, d_qkv, T, HCD, c->ple_embed_dim);
            qwen_linear_bf16(be, be->d_ple_emb, be->w_ple.value_proj, d_blk_out, T, H, c->ple_embed_dim);
            k_grouped_rmsnorm_1pw<<<dim3(HC, T), 256u, 0, be->stream>>>(d_qkv, be->w_ple.norm_key, d_hc_u, T, HC, H, c->rms_norm_eps);
            k_grouped_rmsnorm_1pw<<<dim3(HC, T), 256u, 0, be->stream>>>(d_H, be->w_ple.norm_query, d_Hn, T, HC, H, c->rms_norm_eps);
            k_ple_gate<<<dim3(HC, T), 256u, 0, be->stream>>>(d_hc_u, d_Hn, d_blk_out, d_qkv, T, H, HC);
            k_grouped_rmsnorm_1pw<<<dim3(HC, T), 256u, 0, be->stream>>>(d_qkv, be->w_ple.norm_conv, d_Hn, T, HC, H, c->rms_norm_eps);
            if (is_decode) {
                k_ple_conv_add_decode<<<dim3((HCD + 255u) / 256u, T), 256u, 0, be->stream>>>(
                    d_H, d_qkv, d_Hn, be->w_ple.conv_w, be->ple_conv_pool, be->d_meta, HCD
                );
            } else {
                __nv_bfloat16 *ps = be->ple_conv_pool + (size_t)fixed_slot * 9u * HCD;
                k_ple_conv_add_prefill<<<(HCD + 255u) / 256u, 256u, 0, be->stream>>>(
                    d_H, d_qkv, d_Hn, be->w_ple.conv_w, ps, T, HCD
                );
            }
        }

        k_grouped_rmsnorm_1pw<<<dim3(HC, T), 256u, 0, be->stream>>>(d_H, lw->attn_hc.hc_norm, d_Hn, T, HC, H, c->rms_norm_eps);
        qwen_linear_bf16(be, d_Hn, lw->attn_hc.down, d_hc_d, T, c->hc_lowrank, HCD);
        k_hc_down_silu<<<(T * c->hc_lowrank + 255u) / 256u, 256u, 0, be->stream>>>(d_hc_d, T * c->hc_lowrank, inv_hc);
        qwen_linear_bf16(be, d_hc_d, lw->attn_hc.up, d_hc_u, T, HCD, c->hc_lowrank);
        k_hc_mix<<<dim3((H + 255u) / 256u, T), 256u, 0, be->stream>>>(d_Hn, d_hc_u, d_mixed, T, H, HC);
        qwen_linear_bf16(be, d_Hn, lw->attn_hc.inject, d_hc_inj, T, HC, HCD);

        if (lw->is_full == 0u) {
            qwen_linear_bf16(be, d_mixed, lw->gdn_in_qkv, d_qkv, T, 8192u, H);
            qwen_linear_bf16(be, d_mixed, lw->gdn_in_z, d_z_or_q, T, 4096u, H);
            qwen_linear_bf16(be, d_mixed, lw->gdn_in_b, d_gdn_b, T, 32u, H);
            qwen_linear_bf16(be, d_mixed, lw->gdn_in_a, d_gdn_a, T, 32u, H);
            if (is_decode) {
                k_gdn_conv_silu_decode<<<dim3((8192u + 255u) / 256u, T), 256u, 0, be->stream>>>(
                    d_qkv, lw->gdn_conv_w, be->gdn_conv_pool, be->d_meta, lw->sub_idx, be->num_gdn_layers, 8192u
                );
                k_gdn_recurrence_decode<<<dim3(32u, T), 128u, 0, be->stream>>>(
                    d_qkv, d_z_or_q, d_gdn_b, d_gdn_a, lw->gdn_a_log, lw->gdn_dt_bias, lw->gdn_norm_w,
                    be->gdn_ssm_pool, d_aout, be->d_meta, lw->sub_idx, be->num_gdn_layers, 32u, 2048u, 8192u, c->rms_norm_eps
                );
            } else {
                __nv_bfloat16 *cs = be->gdn_conv_pool + ((size_t)fixed_slot * be->num_gdn_layers + lw->sub_idx) * 3u * 8192u;
                float *ss = be->gdn_ssm_pool + ((size_t)fixed_slot * be->num_gdn_layers + lw->sub_idx) * 32u * 16384u;
                k_gdn_conv_silu_prefill<<<(8192u + 255u) / 256u, 256u, 0, be->stream>>>(d_qkv, lw->gdn_conv_w, cs, T, 8192u);
                k_gdn_recurrence_prefill<<<32u, 128u, 0, be->stream>>>(
                    d_qkv, d_z_or_q, d_gdn_b, d_gdn_a, lw->gdn_a_log, lw->gdn_dt_bias, lw->gdn_norm_w,
                    ss, d_aout, T, 32u, 2048u, 8192u, c->rms_norm_eps
                );
            }
            qwen_linear_bf16(be, d_aout, lw->gdn_out_proj, d_blk_out, T, H, 4096u);
        } else {
            qwen_linear_bf16(be, d_mixed, lw->fa_q_proj, d_qkv, T, 8192u, H);
            qwen_linear_bf16(be, d_mixed, lw->fa_k_proj, d_k_raw, T, 512u, H);
            qwen_linear_bf16(be, d_mixed, lw->fa_v_proj, d_v_raw, T, 512u, H);
            qwen_linear_bf16(be, d_mixed, lw->fa_idx_qk_proj, d_idx_qk, T, 640u, H);
            k_full_attn_prep<<<dim3(23u, T), 128u, 0, be->stream>>>(
                d_qkv, d_k_raw, d_v_raw, d_idx_qk, lw->fa_q_norm, lw->fa_k_norm, lw->fa_idx_q_norm, lw->fa_idx_k_norm,
                d_z_or_q, d_fa_gate, d_idx_q, be->kv_k_pool, be->kv_v_pool, be->idx_kr_pool, be->idx_kc_pool,
                opt_meta, fixed_slot, fixed_pos0, T, lw->sub_idx, be->num_fa_layers, be->max_seq_len, c->rms_norm_eps, c->rope_theta
            );
            if (!is_decode) {
                uint32_t g0 = fixed_pos0 >> 2;
                uint32_t g1 = (fixed_pos0 + T) >> 2;
                if (g1 > g0) {
                    __nv_bfloat16 *kr = be->idx_kr_pool + ((size_t)fixed_slot * be->num_fa_layers + lw->sub_idx) * be->max_seq_len * 128u;
                    __nv_bfloat16 *kc = be->idx_kc_pool + ((size_t)fixed_slot * be->num_fa_layers + lw->sub_idx) * (be->max_seq_len >> 2) * 128u;
                    k_qsa_compress_groups_prefill<<<g1 - g0, 128u, 0, be->stream>>>(
                        kr, lw->fa_idx_k_norm, kc, g0, g1 - g0, c->rms_norm_eps, c->rope_theta
                    );
                }
            }
            k_qsa_select_groups<<<T, 128u, 0, be->stream>>>(
                d_idx_q, be->idx_kc_pool, d_qsa_sc, d_qsa_sel, opt_meta, fixed_slot, fixed_pos0, T,
                lw->sub_idx, be->num_fa_layers, be->max_seq_len
            );
            k_gqa_attn_gated<<<dim3(16u, T), 128u, 0, be->stream>>>(
                d_z_or_q, d_fa_gate, be->kv_k_pool, be->kv_v_pool, d_qsa_sel, d_aout, opt_meta,
                fixed_slot, fixed_pos0, T, lw->sub_idx, be->num_fa_layers, be->max_seq_len
            );
            qwen_linear_bf16(be, d_aout, lw->fa_o_proj, d_blk_out, T, H, 4096u);
        }
        k_hc_inject<<<dim3((H + 255u) / 256u, T), 256u, 0, be->stream>>>(d_H, d_blk_out, d_hc_inj, T, H, HC);

        k_grouped_rmsnorm_1pw<<<dim3(HC, T), 256u, 0, be->stream>>>(d_H, lw->mlp_hc.hc_norm, d_Hn, T, HC, H, c->rms_norm_eps);
        qwen_linear_bf16(be, d_Hn, lw->mlp_hc.down, d_hc_d, T, c->hc_lowrank, HCD);
        k_hc_down_silu<<<(T * c->hc_lowrank + 255u) / 256u, 256u, 0, be->stream>>>(d_hc_d, T * c->hc_lowrank, inv_hc);
        qwen_linear_bf16(be, d_hc_d, lw->mlp_hc.up, d_hc_u, T, HCD, c->hc_lowrank);
        k_hc_mix<<<dim3((H + 255u) / 256u, T), 256u, 0, be->stream>>>(d_Hn, d_hc_u, d_mixed, T, H, HC);
        qwen_linear_bf16(be, d_Hn, lw->mlp_hc.inject, d_hc_inj, T, HC, HCD);

        qwen_linear_f32(be, d_mixed, lw->moe_gate, d_rlogits, T, c->num_experts, H);
        k_moe_router_topk<<<T, 256u, 0, be->stream>>>(d_rlogits, d_topk_ids, d_topk_w, T, c->num_experts, Kexp);

        qwen_linear_bf16(be, d_mixed, lw->sh_gate_proj, d_sh_g, T, I, H);
        qwen_linear_bf16(be, d_mixed, lw->sh_up_proj, d_sh_u, T, I, H);
        k_silu_mul_bf16<<<(T * I + 255u) / 256u, 256u, 0, be->stream>>>(d_sh_g, d_sh_u, T * I);
        qwen_linear_bf16(be, d_sh_g, lw->sh_down_proj, d_sh_out, T, H, I);
        qwen_linear_bf16(be, d_mixed, lw->sh_expert_gate, d_sh_gate, T, 1u, H);

        k_moe_gate_up_silu<<<dim3((I + 3u) / 4u, Kexp, T), 128u, 0, be->stream>>>(
            d_mixed, d_topk_ids, lw->exp_gate_fp8, lw->exp_gate_scale, lw->exp_up_fp8, lw->exp_up_scale,
            lw->exp_gate_bf16, lw->exp_up_bf16, d_inter, T, Kexp, H, I, be->is_fp8_experts
        );
        k_moe_down_combine<<<dim3((H + 3u) / 4u, T), 128u, 0, be->stream>>>(
            d_inter, d_topk_ids, d_topk_w, lw->exp_down_fp8, lw->exp_down_scale, lw->exp_down_bf16,
            d_sh_out, d_sh_gate, d_blk_out, T, Kexp, H, I, be->is_fp8_experts
        );
        k_hc_inject<<<dim3((H + 255u) / 256u, T), 256u, 0, be->stream>>>(d_H, d_blk_out, d_hc_inj, T, H, HC);
    }

    if (!compute_logits) return LMF_OK;

    uint32_t out_rows = (all_rows_logits || is_decode) ? T : 1u;
    const __nv_bfloat16 *h_tail = (all_rows_logits || is_decode) ? d_H : (d_H + (size_t)(T - 1u) * HCD);
    k_grouped_rmsnorm_1pw<<<dim3(HC, out_rows), 256u, 0, be->stream>>>(
        h_tail, be->w_final_hc.hc_norm, d_Hn, out_rows, HC, H, c->rms_norm_eps
    );
    qwen_linear_bf16(be, d_Hn, be->w_final_hc.down, d_hc_d, out_rows, c->hc_lowrank, HCD);
    k_hc_down_silu<<<(out_rows * c->hc_lowrank + 255u) / 256u, 256u, 0, be->stream>>>(
        d_hc_d, out_rows * c->hc_lowrank, inv_hc
    );
    qwen_linear_bf16(be, d_hc_d, be->w_final_hc.up, d_hc_u, out_rows, HCD, c->hc_lowrank);
    k_hc_mix<<<dim3((H + 255u) / 256u, out_rows), 256u, 0, be->stream>>>(d_Hn, d_hc_u, d_mixed, out_rows, H, HC);

    float *d_logits  = (float *)lmf_arena_alloc(&be->arena, (size_t)16u * V * sizeof(float));
    float *d_pmax    = (float *)lmf_arena_alloc(&be->arena, (size_t)16u * QWEN_LOGITS_BLOCKS * sizeof(float));
    float *d_psum    = (float *)lmf_arena_alloc(&be->arena, (size_t)16u * QWEN_LOGITS_BLOCKS * sizeof(float));
    uint32_t *d_parg = (uint32_t *)lmf_arena_alloc(&be->arena, (size_t)16u * QWEN_LOGITS_BLOCKS * sizeof(uint32_t));
    if (be->arena.overflow_count != 0u || d_parg == NULL) {
        return LMF_ERR_OUT_OF_MEMORY;
    }

    for (uint32_t r0 = 0u; r0 < out_rows; r0 += 16u) {
        uint32_t rcnt = (r0 + 16u <= out_rows) ? 16u : (out_rows - r0);
        qwen_linear_f32(be, d_mixed + (size_t)r0 * H, be->w_lm_head, d_logits, rcnt, V, H);
        k_logits_stage1<<<dim3(QWEN_LOGITS_BLOCKS, rcnt), 256u, 0, be->stream>>>(
            d_logits, d_pmax, d_psum, d_parg, rcnt, V
        );
        k_logits_stage2<<<rcnt, 256u, 0, be->stream>>>(
            d_logits, d_pmax, d_psum, d_parg,
            out_tok_dev + r0,
            out_top_ids_dev ? (out_top_ids_dev + (size_t)r0 * top_k) : NULL,
            out_top_logits_dev ? (out_top_logits_dev + (size_t)r0 * top_k) : NULL,
            out_lse_dev ? (out_lse_dev + r0) : NULL,
            rcnt, V, top_k, (uint32_t)return_topk
        );
    }
    return LMF_OK;
}

static LmfStatus cuda_graph_instantiate(
    const LmfCudaGraphKey *key,
    void *stream_ptr,
    void **out_exec,
    void *user_ctx
) {
    QwenBackend *be = (QwenBackend *)user_ctx;
    cudaStream_t st = (cudaStream_t)stream_ptr;
    uint32_t B = key->m_bucket;
    uint32_t top_k = key->kv_bucket;
    int ret_topk = (key->flags != 0u) ? 1 : 0;

    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        return LMF_ERR_BACKEND;
    }
    LmfStatus fwd_st = qwen_run_forward(
        be, B, 1, 0u, 0u, 1, 1, top_k, ret_topk,
        be->d_out_tokens,
        ret_topk ? be->d_out_top_ids : NULL,
        ret_topk ? be->d_out_top_logits : NULL,
        ret_topk ? be->d_out_row_lse : NULL
    );
    cudaGraph_t graph = NULL;
    cudaError_t end_err = cudaStreamEndCapture(st, &graph);
    if (fwd_st != LMF_OK) {
        if (graph != NULL) (void)cudaGraphDestroy(graph);
        return fwd_st;
    }
    if (end_err != cudaSuccess || graph == NULL) {
        return LMF_ERR_BACKEND;
    }
    cudaGraphExec_t exec = NULL;
    cudaError_t err = cudaGraphInstantiate(&exec, graph, 0ull);
    (void)cudaGraphDestroy(graph);
    if (err != cudaSuccess || exec == NULL) {
        return LMF_ERR_BACKEND;
    }
    *out_exec = (void *)exec;
    return LMF_OK;
}

static LmfStatus cuda_graph_launch(void *exec_ptr, void *stream_ptr, void *user_ctx) {
    QwenBackend *be = (QwenBackend *)user_ctx;
    cudaError_t err = cudaGraphLaunch((cudaGraphExec_t)exec_ptr, (cudaStream_t)stream_ptr);
    if (err != cudaSuccess) return LMF_ERR_BACKEND;
    be->total_graph_launches += 1u;
    return LMF_OK;
}

static void cuda_graph_destroy(void *exec_ptr, void *user_ctx) {
    (void)user_ctx;
    if (exec_ptr != NULL) (void)cudaGraphExecDestroy((cudaGraphExec_t)exec_ptr);
}

#endif /* QWEN35B_CUDA_FORWARD_CUH */
