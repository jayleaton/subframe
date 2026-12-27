/*
 * qwen35b_cuda.cu — Native CUDA Qwen3.5-35B-A3B (`qwen4_moe`) reference core.
 *
 * Built on opt-in primitives:
 *   - primitives/cuda/sf_cuda_loader.h      (driver capability probe)
 *   - primitives/cuda/sf_cuda_graph_cache.h (full-model decode CUDA Graph cache)
 *   - primitives/common/sf_arena.h          (zero-alloc steady-state GPU scratch)
 *   - primitives/common/sf_phase_timer.h    (--profile flag-gated phase timer)
 */
#include "sf_cuda_loader.h"
#include "sf_phase_timer.h"
#include "qwen35b_cuda_forward.cuh"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline SfStatus qwen_wait_ple_host_buf(QwenBackend *be) {
    if (be->ple_h2d_pending != 0u) {
        if (cudaEventSynchronize(be->ple_h2d_ev) != cudaSuccess) return SF_ERR_BACKEND;
        be->ple_h2d_pending = 0u;
    }
    return SF_OK;
}

extern "C" {

SfStatus qwen_backend_probe_caps(
    uint32_t device_index, SfIsaCaps *out_isa, SfDeviceCaps *out_dev, char *err, size_t err_cap
) {
    SfCudaDriver drv;
    SfStatus st = sf_cuda_loader_open(&drv, err, err_cap);
    if (st != SF_OK) return st;
    st = sf_cuda_loader_probe_device(&drv, device_index, out_isa, out_dev, err, err_cap);
    sf_cuda_loader_close(&drv);
    return st;
}

SfStatus qwen_backend_create(
    uint32_t device_index, uint32_t max_slots, uint32_t max_seq_len,
    QwenBackend **out_be, char *err, size_t err_cap
) {
    if (cudaSetDevice((int)device_index) != cudaSuccess) {
        qwen_set_err(err, err_cap, "cudaSetDevice failed");
        return SF_ERR_BACKEND;
    }
    QwenBackend *be = (QwenBackend *)calloc(1u, sizeof(QwenBackend));
    if (be == NULL) return SF_ERR_OUT_OF_MEMORY;
    be->device_index = (int)device_index;
    be->max_slots = max_slots;
    be->max_seq_len = max_seq_len;
    qwen_config_init_defaults(&be->cfg);

    if (cudaStreamCreateWithFlags(&be->stream, cudaStreamNonBlocking) != cudaSuccess
        || cudaEventCreateWithFlags(&be->ple_h2d_ev, cudaEventDisableTiming) != cudaSuccess
        || cublasCreate(&be->cublas) != CUBLAS_STATUS_SUCCESS
        || cublasSetStream(be->cublas, be->stream) != CUBLAS_STATUS_SUCCESS) {
        qwen_backend_destroy(be);
        qwen_set_err(err, err_cap, "failed initializing CUDA stream or cuBLAS");
        return SF_ERR_BACKEND;
    }

    if (cudaMalloc(&be->arena_dev, QWEN_ARENA_BYTES) != cudaSuccess
        || cudaMalloc(&be->d_meta, sizeof(QwenStepMeta)) != cudaSuccess
        || cudaMallocHost(&be->h_meta, sizeof(QwenStepMeta)) != cudaSuccess
        || cudaMalloc(&be->d_prefill_tokens, QWEN_PREFILL_CHUNK * sizeof(uint32_t)) != cudaSuccess
        || cudaMalloc(&be->d_ple_emb, (size_t)QWEN_PREFILL_CHUNK * 2048u * sizeof(__nv_bfloat16)) != cudaSuccess
        || cudaMallocHost(&be->h_ple_emb, (size_t)QWEN_PREFILL_CHUNK * 2048u * sizeof(uint16_t)) != cudaSuccess
        || cudaMalloc(&be->d_out_tokens, QWEN_PREFILL_CHUNK * sizeof(uint32_t)) != cudaSuccess
        || cudaMalloc(&be->d_out_top_ids, (size_t)QWEN_PREFILL_CHUNK * QWEN_TOPK_MAX * sizeof(uint32_t)) != cudaSuccess
        || cudaMalloc(&be->d_out_top_logits, (size_t)QWEN_PREFILL_CHUNK * QWEN_TOPK_MAX * sizeof(float)) != cudaSuccess
        || cudaMalloc(&be->d_out_row_lse, QWEN_PREFILL_CHUNK * sizeof(float)) != cudaSuccess
        || cudaMallocHost(&be->h_out_tokens, QWEN_PREFILL_CHUNK * sizeof(uint32_t)) != cudaSuccess
        || cudaMallocHost(&be->h_out_top_ids, (size_t)QWEN_PREFILL_CHUNK * QWEN_TOPK_MAX * sizeof(uint32_t)) != cudaSuccess
        || cudaMallocHost(&be->h_out_top_logits, (size_t)QWEN_PREFILL_CHUNK * QWEN_TOPK_MAX * sizeof(float)) != cudaSuccess
        || cudaMallocHost(&be->h_out_row_lse, QWEN_PREFILL_CHUNK * sizeof(float)) != cudaSuccess) {
        qwen_backend_destroy(be);
        qwen_set_err(err, err_cap, "OOM allocating CUDA scratch arena or staging buffers");
        return SF_ERR_OUT_OF_MEMORY;
    }
    (void)sf_arena_init(&be->arena, be->arena_dev, QWEN_ARENA_BYTES);
    SfCudaGraphOps gops = { cuda_graph_instantiate, cuda_graph_launch, cuda_graph_destroy, be };
    (void)sf_cuda_graph_cache_init(&be->graph_cache, 32u, &gops);
    *out_be = be;
    return SF_OK;
}

SfStatus qwen_backend_load_weights(
    QwenBackend *be, const char *model_dir, const QwenConfig *cfg,
    const QwenStIndex *st, int has_real_weights, char *err, size_t err_cap
) {
    (void)model_dir;
    qwen_free_weights_and_pools(be);
    be->cfg = *cfg;
    be->st = st;
    be->has_real_weights = (uint32_t)(has_real_weights != 0);
    be->is_fp8_experts = st->has_fp8_experts;

    uint32_t fa = 0u, gdn = 0u;
    for (uint32_t L = 0u; L < cfg->num_layers; ++L) {
        be->layers[L].is_full = cfg->layer_is_full[L];
        be->layers[L].sub_idx = (cfg->layer_is_full[L] != 0u) ? fa++ : gdn++;
    }
    be->num_fa_layers = fa;
    be->num_gdn_layers = gdn;
    if (!has_real_weights) return SF_OK;

    SfStatus r = load_real_weights_cuda(be, cfg, st, err, err_cap);
    if (r != SF_OK) qwen_free_weights_and_pools(be);
    return r;
}

void qwen_backend_destroy(QwenBackend *be) {
    if (be == NULL) return;
    qwen_free_weights_and_pools(be);
    sf_cuda_graph_cache_destroy(&be->graph_cache);
    if (be->arena_dev) (void)cudaFree(be->arena_dev);
    if (be->d_meta) (void)cudaFree(be->d_meta);
    if (be->h_meta) (void)cudaFreeHost(be->h_meta);
    if (be->d_prefill_tokens) (void)cudaFree(be->d_prefill_tokens);
    if (be->d_ple_emb) (void)cudaFree(be->d_ple_emb);
    if (be->h_ple_emb) (void)cudaFreeHost(be->h_ple_emb);
    if (be->d_out_tokens) (void)cudaFree(be->d_out_tokens);
    if (be->d_out_top_ids) (void)cudaFree(be->d_out_top_ids);
    if (be->d_out_top_logits) (void)cudaFree(be->d_out_top_logits);
    if (be->d_out_row_lse) (void)cudaFree(be->d_out_row_lse);
    if (be->h_out_tokens) (void)cudaFreeHost(be->h_out_tokens);
    if (be->h_out_top_ids) (void)cudaFreeHost(be->h_out_top_ids);
    if (be->h_out_top_logits) (void)cudaFreeHost(be->h_out_top_logits);
    if (be->h_out_row_lse) (void)cudaFreeHost(be->h_out_row_lse);
    if (be->cublas) (void)cublasDestroy(be->cublas);
    if (be->ple_h2d_ev) (void)cudaEventDestroy(be->ple_h2d_ev);
    if (be->stream) (void)cudaStreamDestroy(be->stream);
    free(be);
}

void qwen_backend_describe(const QwenBackend *be, SfModelDesc *desc) {
    desc->weights_bytes = be->weights_bytes;
    desc->kv_pool_bytes = be->kv_pool_bytes;
    desc->recurrent_pool_bytes = be->recurrent_pool_bytes;
    desc->scratch_arena_bytes = QWEN_ARENA_BYTES;
}

size_t qwen_backend_caps_json(const QwenBackend *be, char *buf, size_t cap) {
    int n = snprintf(
        buf, cap,
        "{\"backend\":\"cuda\",\"arch\":\"qwen35b_moe\",\"fp8_experts\":%s,"
        "\"ple_host_mmap\":true,\"max_slots\":%u,\"max_seq_len\":%u,"
        "\"cuda_graph_cache\":true,\"logits_topk\":true,\"slot_cow\":true}",
        (be->is_fp8_experts != 0u) ? "true" : "false",
        be->max_slots, be->max_seq_len
    );
    return (n > 0) ? (size_t)n : 0u;
}

SfStatus qwen_backend_slot_alloc(QwenBackend *be, uint32_t *out_slot, char *err, size_t err_cap) {
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        if (be->slots[i].occupied == 0u) {
            memset(&be->slots[i], 0, sizeof(be->slots[i]));
            be->slots[i].occupied = 1u;
            be->slots[i].ple_ctx[0] = (int64_t)be->cfg.eos_token_id;
            be->slots[i].ple_ctx[1] = (int64_t)be->cfg.eos_token_id;
            qwen_zero_slot_state(be, i);
            *out_slot = i;
            return SF_OK;
        }
    }
    qwen_set_err(err, err_cap, "no free slots");
    return SF_ERR_NO_FREE_SLOTS;
}

SfStatus qwen_backend_slot_free(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots) return SF_ERR_INVALID_SLOT;
    memset(&be->slots[slot_id], 0, sizeof(be->slots[slot_id]));
    return SF_OK;
}

SfStatus qwen_backend_slot_reset(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || be->slots[slot_id].occupied == 0u) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].seq_len = 0u;
    be->slots[slot_id].snap_len = 0u;
    be->slots[slot_id].has_snap = 0u;
    be->slots[slot_id].verify_rc = 0u;
    be->slots[slot_id].ple_ctx[0] = (int64_t)be->cfg.eos_token_id;
    be->slots[slot_id].ple_ctx[1] = (int64_t)be->cfg.eos_token_id;
    qwen_zero_slot_state(be, slot_id);
    return SF_OK;
}

SfStatus qwen_backend_slot_clone_cow(
    QwenBackend *be, uint32_t src, uint32_t prefix_tokens, uint32_t *out_dst, char *err, size_t err_cap
) {
    if (src >= be->max_slots || be->slots[src].occupied == 0u) {
        qwen_set_err(err, err_cap, "invalid source slot for slot_clone_cow");
        return SF_ERR_INVALID_SLOT;
    }
    if (prefix_tokens != be->slots[src].seq_len) {
        qwen_set_err(err, err_cap, "hybrid SSM slot_clone_cow requires exact prefix length");
        return SF_ERR_STATE_NOT_REPLAYABLE;
    }
    uint32_t dst = 0u;
    SfStatus st = qwen_backend_slot_alloc(be, &dst, err, err_cap);
    if (st != SF_OK) return st;

    if (be->has_real_weights != 0u) {
        size_t fa = be->num_fa_layers, gdn = be->num_gdn_layers, L = be->max_seq_len;
        size_t hc_dim = (size_t)be->cfg.hidden_size * be->cfg.hc_count;
        size_t ssm_b = gdn * 32u * 128u * 128u * sizeof(float);
        size_t conv_b = gdn * 3u * 8192u * sizeof(__nv_bfloat16);
        size_t ple_b = 9u * hc_dim * sizeof(__nv_bfloat16);
        (void)cudaMemcpyAsync((uint8_t *)be->gdn_ssm_pool + (size_t)dst * ssm_b, (uint8_t *)be->gdn_ssm_pool + (size_t)src * ssm_b, ssm_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->gdn_conv_pool + (size_t)dst * conv_b, (uint8_t *)be->gdn_conv_pool + (size_t)src * conv_b, conv_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->ple_conv_pool + (size_t)dst * ple_b, (uint8_t *)be->ple_conv_pool + (size_t)src * ple_b, ple_b, cudaMemcpyDeviceToDevice, be->stream);
        size_t tok_b = (size_t)prefix_tokens * 256u * sizeof(__nv_bfloat16);
        size_t kr_b = (size_t)prefix_tokens * 128u * sizeof(__nv_bfloat16);
        size_t kc_b = (size_t)(prefix_tokens >> 2) * 128u * sizeof(__nv_bfloat16);
        for (size_t fl = 0u; fl < fa; ++fl) {
            for (size_t h = 0u; h < 2u; ++h) {
                size_t ds = ((((size_t)dst * fa + fl) * 2u + h) * L) * 256u;
                size_t ss = ((((size_t)src * fa + fl) * 2u + h) * L) * 256u;
                if (tok_b > 0u) {
                    (void)cudaMemcpyAsync(be->kv_k_pool + ds, be->kv_k_pool + ss, tok_b, cudaMemcpyDeviceToDevice, be->stream);
                    (void)cudaMemcpyAsync(be->kv_v_pool + ds, be->kv_v_pool + ss, tok_b, cudaMemcpyDeviceToDevice, be->stream);
                }
            }
            if (kr_b > 0u) {
                size_t dkr = ((size_t)dst * fa + fl) * L * 128u;
                size_t skr = ((size_t)src * fa + fl) * L * 128u;
                (void)cudaMemcpyAsync(be->idx_kr_pool + dkr, be->idx_kr_pool + skr, kr_b, cudaMemcpyDeviceToDevice, be->stream);
            }
            if (kc_b > 0u) {
                size_t dkc = ((size_t)dst * fa + fl) * (L >> 2) * 128u;
                size_t skc = ((size_t)src * fa + fl) * (L >> 2) * 128u;
                (void)cudaMemcpyAsync(be->idx_kc_pool + dkc, be->idx_kc_pool + skc, kc_b, cudaMemcpyDeviceToDevice, be->stream);
            }
        }
    }
    be->slots[dst] = be->slots[src];
    be->slots[dst].occupied = 1u;
    be->slots[dst].has_snap = 0u;
    be->slots[dst].snap_len = 0u;
    be->slots[dst].verify_rc = 0u;
    *out_dst = dst;
    return SF_OK;
}

SfStatus qwen_backend_slot_snapshot(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || be->slots[slot_id].occupied == 0u) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].snap_len = be->slots[slot_id].seq_len;
    be->slots[slot_id].snap_ple_ctx[0] = be->slots[slot_id].ple_ctx[0];
    be->slots[slot_id].snap_ple_ctx[1] = be->slots[slot_id].ple_ctx[1];
    be->slots[slot_id].has_snap = 1u;
    be->slots[slot_id].verify_rc = 0u;
    if (be->has_real_weights != 0u) {
        size_t gdn = be->num_gdn_layers, hc_dim = (size_t)be->cfg.hidden_size * be->cfg.hc_count;
        size_t ssm_b = gdn * 32u * 128u * 128u * sizeof(float);
        size_t conv_b = gdn * 3u * 8192u * sizeof(__nv_bfloat16);
        size_t ple_b = 9u * hc_dim * sizeof(__nv_bfloat16);
        (void)cudaMemcpyAsync((uint8_t *)be->snap_gdn_ssm + (size_t)slot_id * ssm_b, (uint8_t *)be->gdn_ssm_pool + (size_t)slot_id * ssm_b, ssm_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->snap_gdn_conv + (size_t)slot_id * conv_b, (uint8_t *)be->gdn_conv_pool + (size_t)slot_id * conv_b, conv_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->snap_ple_conv + (size_t)slot_id * ple_b, (uint8_t *)be->ple_conv_pool + (size_t)slot_id * ple_b, ple_b, cudaMemcpyDeviceToDevice, be->stream);
    }
    return SF_OK;
}

SfStatus qwen_backend_slot_rollback(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || be->slots[slot_id].occupied == 0u) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].seq_len = be->slots[slot_id].snap_len;
    be->slots[slot_id].ple_ctx[0] = be->slots[slot_id].snap_ple_ctx[0];
    be->slots[slot_id].ple_ctx[1] = be->slots[slot_id].snap_ple_ctx[1];
    be->slots[slot_id].verify_rc = 0u;
    if (be->has_real_weights != 0u && be->slots[slot_id].has_snap != 0u) {
        size_t gdn = be->num_gdn_layers, hc_dim = (size_t)be->cfg.hidden_size * be->cfg.hc_count;
        size_t ssm_b = gdn * 32u * 128u * 128u * sizeof(float);
        size_t conv_b = gdn * 3u * 8192u * sizeof(__nv_bfloat16);
        size_t ple_b = 9u * hc_dim * sizeof(__nv_bfloat16);
        (void)cudaMemcpyAsync((uint8_t *)be->gdn_ssm_pool + (size_t)slot_id * ssm_b, (uint8_t *)be->snap_gdn_ssm + (size_t)slot_id * ssm_b, ssm_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->gdn_conv_pool + (size_t)slot_id * conv_b, (uint8_t *)be->snap_gdn_conv + (size_t)slot_id * conv_b, conv_b, cudaMemcpyDeviceToDevice, be->stream);
        (void)cudaMemcpyAsync((uint8_t *)be->ple_conv_pool + (size_t)slot_id * ple_b, (uint8_t *)be->snap_ple_conv + (size_t)slot_id * ple_b, ple_b, cudaMemcpyDeviceToDevice, be->stream);
    }
    return SF_OK;
}

SfStatus qwen_backend_slot_commit_batch(
    QwenBackend *be, const uint32_t *slot_ids, const uint32_t *accepted, uint32_t num_slots
) {
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        if (sid >= be->max_slots || be->slots[sid].occupied == 0u) return SF_ERR_INVALID_SLOT;
        for (uint32_t j = 0u; j < i; ++j) {
            if (slot_ids[j] == sid) return SF_ERR_INVALID_ARG;
        }
        const QwenSlotHost *sl = &be->slots[sid];
        if (sl->verify_rc == 0u) return SF_ERR_STATE_NOT_REPLAYABLE;
        if (accepted[i] > sl->verify_rc) return SF_ERR_INVALID_ARG;
        if (sl->snap_len > be->max_seq_len || accepted[i] > be->max_seq_len - sl->snap_len) {
            return SF_ERR_INVALID_ARG;
        }
    }
    int need_sync = 0;
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t sid = slot_ids[i];
        uint32_t acc = accepted[i];
        QwenSlotHost *sl = &be->slots[sid];
        if (acc == 0u) {
            (void)qwen_backend_slot_rollback(be, sid);
            need_sync = 1;
        } else if (be->has_real_weights != 0u && sl->verify_rc > 1u && acc < sl->verify_rc) {
            (void)qwen_backend_slot_rollback(be, sid);
            uint32_t replay_n = (acc <= 64u) ? acc : 64u;
            SfStatus wst = qwen_wait_ple_host_buf(be);
            if (wst != SF_OK) return wst;
            qwen_ple_gather_host(
                be->st, &be->cfg, sl->ple_ctx, sl->verify_tokens, replay_n,
                sl->ple_ctx, be->h_ple_emb
            );
            (void)cudaMemcpyAsync(be->d_prefill_tokens, sl->verify_tokens, (size_t)replay_n * 4u, cudaMemcpyHostToDevice, be->stream);
            (void)cudaMemcpyAsync(be->d_ple_emb, be->h_ple_emb, (size_t)replay_n * be->cfg.ple_embed_dim * 2u, cudaMemcpyHostToDevice, be->stream);
            (void)cudaEventRecord(be->ple_h2d_ev, be->stream);
            be->ple_h2d_pending = 1u;
            SfStatus fst = qwen_run_forward(
                be, replay_n, 0, sid, sl->verify_pos0, 0, 0, 0u, 0,
                NULL, NULL, NULL, NULL
            );
            if (fst != SF_OK) return fst;
            sl->seq_len = sl->verify_pos0 + replay_n;
            need_sync = 1;
        } else {
            sl->seq_len = sl->snap_len + acc;
        }
        sl->verify_rc = 0u;
    }
    if (need_sync && be->has_real_weights != 0u) {
        if (cudaStreamSynchronize(be->stream) != cudaSuccess) return SF_ERR_BACKEND;
        be->ple_h2d_pending = 0u;
    }
    return SF_OK;
}

SfStatus qwen_backend_slot_stats(const QwenBackend *be, SfSlotStats *out_stats) {
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < be->max_slots; ++i) active += be->slots[i].occupied;
    out_stats->active_slots = active;
    out_stats->free_slots = be->max_slots - active;
    return SF_OK;
}

SfStatus qwen_backend_step(
    QwenBackend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, char *err, size_t err_cap
) {
    uint64_t t0 = sf_phase_now_ns();
    SfPhaseTimer timer;
    SF_PHASE_TIMER_INIT(&timer, in->flags, opt_tel);

    int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    if (want_topk && in->top_k > QWEN_TOPK_MAX) {
        qwen_set_err(err, err_cap, "RETURN_TOPK top_k exceeds QWEN_TOPK_MAX (64)");
        return SF_ERR_INVALID_ARG;
    }
    uint32_t top_k = want_topk ? in->top_k : 0u;
    int is_verify_mode = (in->mode == SF_STEP_VERIFY_REPLAY);

    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t sid = in->slot_ids[i], rc = in->row_counts[i], pos0 = in->pos_offsets[i];
        if (sid >= be->max_slots || be->slots[sid].occupied == 0u) {
            qwen_set_err(err, err_cap, "invalid slot_id in step");
            return SF_ERR_INVALID_SLOT;
        }
        if (rc == 0u) {
            qwen_set_err(err, err_cap, "row_counts[i] must be > 0");
            return SF_ERR_INVALID_ARG;
        }
        if (pos0 >= be->max_seq_len || rc > be->max_seq_len - pos0) {
            qwen_set_err(err, err_cap, "step position exceeds max_seq_len");
            return SF_ERR_INVALID_ARG;
        }
        if (is_verify_mode && rc > 64u) {
            qwen_set_err(err, err_cap, "VERIFY_REPLAY row_count exceeds max verify width (64)");
            return SF_ERR_INVALID_ARG;
        }
    }

    if (be->has_real_weights == 0u) {
        uint32_t cursor = 0u, tk_row = 0u;
        for (uint32_t i = 0u; i < in->num_slots; ++i) {
            uint32_t sid = in->slot_ids[i], rc = in->row_counts[i];
            if (is_verify_mode) {
                be->slots[sid].snap_len = be->slots[sid].seq_len;
                be->slots[sid].verify_rc = rc;
                be->slots[sid].verify_pos0 = in->pos_offsets[i];
            } else {
                be->slots[sid].verify_rc = 0u;
            }
            if (!no_logits && out->out_tokens != NULL && i < out->out_tokens_cap) {
                out->out_tokens[i] = (in->token_ids[cursor + rc - 1u] + 1u) % be->cfg.vocab_size;
            }
            if (want_topk && tk_row < out->out_topk_rows_cap) {
                for (uint32_t k = 0u; k < top_k; ++k) {
                    out->out_top_ids[(size_t)tk_row * in->top_k + k] = k;
                    out->out_top_logits[(size_t)tk_row * in->top_k + k] = 1.0f - 0.1f * (float)k;
                }
                out->out_row_lse[tk_row++] = 12.0f;
            }
            be->slots[sid].seq_len = in->pos_offsets[i] + rc;
            cursor += rc;
        }
        return SF_OK;
    }

    uint32_t graphs_replayed = 0u, total_launches = 0u;
    int all_single = ((in->mode == SF_STEP_DECODE || is_verify_mode)
                      && in->num_slots > 0u && in->num_slots <= QWEN_MAX_SLOTS);
    for (uint32_t i = 0u; all_single && i < in->num_slots; ++i) {
        if (in->row_counts[i] != 1u) all_single = 0;
    }

    if (all_single) {
        uint32_t B = in->num_slots;
        if (qwen_wait_ple_host_buf(be) != SF_OK) {
            qwen_set_err(err, err_cap, "cudaEventSynchronize failed on PLE staging buffer");
            return SF_ERR_BACKEND;
        }
        memset(be->h_meta, 0, sizeof(*be->h_meta));
        be->h_meta->num_slots = B;
        be->h_meta->top_k = top_k;
        be->h_meta->return_topk = (uint32_t)want_topk;

        SF_PHASE_BEGIN(&timer, 1u, "ple_host_gather");
        for (uint32_t b = 0u; b < B; ++b) {
            uint32_t sid = in->slot_ids[b];
            if (is_verify_mode) {
                (void)qwen_backend_slot_snapshot(be, sid);
                be->slots[sid].verify_rc = 1u;
                be->slots[sid].verify_pos0 = in->pos_offsets[b];
                be->slots[sid].verify_tokens[0] = in->token_ids[b];
            } else {
                be->slots[sid].verify_rc = 0u;
            }
            be->h_meta->slot_ids[b] = sid;
            be->h_meta->pos[b] = in->pos_offsets[b];
            be->h_meta->token_ids[b] = in->token_ids[b];
            qwen_ple_gather_host(
                be->st, &be->cfg, be->slots[sid].ple_ctx, &in->token_ids[b], 1u,
                be->slots[sid].ple_ctx, be->h_ple_emb + (size_t)b * be->cfg.ple_embed_dim
            );
            be->slots[sid].seq_len = in->pos_offsets[b] + 1u;
        }
        (void)cudaMemcpyAsync(be->d_meta, be->h_meta, sizeof(QwenStepMeta), cudaMemcpyHostToDevice, be->stream);
        (void)cudaMemcpyAsync(be->d_ple_emb, be->h_ple_emb, (size_t)B * be->cfg.ple_embed_dim * 2u, cudaMemcpyHostToDevice, be->stream);
        (void)cudaEventRecord(be->ple_h2d_ev, be->stream);
        be->ple_h2d_pending = 1u;
        SF_PHASE_END(&timer, 2u);

        SfCudaGraphKey gkey = { SF_STEP_DECODE, B, top_k, (uint32_t)want_topk };
        uint64_t hits_before = be->graph_cache.hits;
        SF_PHASE_BEGIN(&timer, 2u, "cuda_graph_decode");
        SfStatus gst = sf_cuda_graph_cache_launch(&be->graph_cache, &gkey, be->stream);
        if (gst != SF_OK) {
            qwen_set_err(err, err_cap, "CUDA graph capture/launch failed");
            return gst;
        }
        (void)cudaMemcpyAsync(be->h_out_tokens, be->d_out_tokens, (size_t)B * 4u, cudaMemcpyDeviceToHost, be->stream);
        if (want_topk) {
            (void)cudaMemcpyAsync(be->h_out_top_ids, be->d_out_top_ids, (size_t)B * top_k * 4u, cudaMemcpyDeviceToHost, be->stream);
            (void)cudaMemcpyAsync(be->h_out_top_logits, be->d_out_top_logits, (size_t)B * top_k * 4u, cudaMemcpyDeviceToHost, be->stream);
            (void)cudaMemcpyAsync(be->h_out_row_lse, be->d_out_row_lse, (size_t)B * 4u, cudaMemcpyDeviceToHost, be->stream);
        }
        if (cudaStreamSynchronize(be->stream) != cudaSuccess) {
            qwen_set_err(err, err_cap, "cudaStreamSynchronize failed during decode");
            return SF_ERR_BACKEND;
        }
        be->ple_h2d_pending = 0u;
        SF_PHASE_END(&timer, 1u);
        graphs_replayed = (be->graph_cache.hits > hits_before) ? 1u : 0u;
        total_launches = 1u;

        for (uint32_t b = 0u; b < B; ++b) {
            if (out->out_tokens != NULL && b < out->out_tokens_cap) out->out_tokens[b] = be->h_out_tokens[b];
            if (want_topk && b < out->out_topk_rows_cap) {
                memcpy(out->out_top_ids + (size_t)b * in->top_k, be->h_out_top_ids + (size_t)b * top_k, (size_t)top_k * 4u);
                memcpy(out->out_top_logits + (size_t)b * in->top_k, be->h_out_top_logits + (size_t)b * top_k, (size_t)top_k * 4u);
                out->out_row_lse[b] = be->h_out_row_lse[b];
            }
        }
    } else {
        uint32_t cursor = 0u, topk_row = 0u;
        int is_verify = is_verify_mode;
        for (uint32_t i = 0u; i < in->num_slots; ++i) {
            uint32_t sid = in->slot_ids[i], rc = in->row_counts[i], pos0 = in->pos_offsets[i];
            if (is_verify) {
                (void)qwen_backend_slot_snapshot(be, sid);
                be->slots[sid].verify_rc = rc;
                be->slots[sid].verify_pos0 = pos0;
                memcpy(be->slots[sid].verify_tokens, in->token_ids + cursor, (size_t)rc * 4u);
            } else {
                be->slots[sid].verify_rc = 0u;
            }

            for (uint32_t off = 0u; off < rc; off += QWEN_PREFILL_CHUNK) {
                uint32_t chunk = (off + QWEN_PREFILL_CHUNK <= rc) ? QWEN_PREFILL_CHUNK : (rc - off);
                int last_chunk = (off + chunk == rc);
                int need_all = (is_verify || (want_topk && all_rows));
                int need_logits = (!no_logits) && (last_chunk || need_all);
                uint32_t emit_n = need_all ? chunk : 1u;

                if (qwen_wait_ple_host_buf(be) != SF_OK) {
                    qwen_set_err(err, err_cap, "cudaEventSynchronize failed on PLE staging buffer");
                    return SF_ERR_BACKEND;
                }
                qwen_ple_gather_host(
                    be->st, &be->cfg, be->slots[sid].ple_ctx, in->token_ids + cursor + off, chunk,
                    be->slots[sid].ple_ctx, be->h_ple_emb
                );
                (void)cudaMemcpyAsync(be->d_prefill_tokens, in->token_ids + cursor + off, (size_t)chunk * 4u, cudaMemcpyHostToDevice, be->stream);
                (void)cudaMemcpyAsync(be->d_ple_emb, be->h_ple_emb, (size_t)chunk * be->cfg.ple_embed_dim * 2u, cudaMemcpyHostToDevice, be->stream);
                (void)cudaEventRecord(be->ple_h2d_ev, be->stream);
                be->ple_h2d_pending = 1u;

                SfStatus fst = qwen_run_forward(
                    be, chunk, 0, sid, pos0 + off, need_logits, need_all, top_k, want_topk,
                    be->d_out_tokens,
                    want_topk ? be->d_out_top_ids : NULL,
                    want_topk ? be->d_out_top_logits : NULL,
                    want_topk ? be->d_out_row_lse : NULL
                );
                if (fst != SF_OK) {
                    qwen_set_err(err, err_cap, "forward pass failed (scratch arena overflow)");
                    return fst;
                }
                total_launches += be->cfg.num_layers * 16u;

                if (need_logits) {
                    (void)cudaMemcpyAsync(be->h_out_tokens, be->d_out_tokens, (size_t)emit_n * 4u, cudaMemcpyDeviceToHost, be->stream);
                    if (want_topk) {
                        (void)cudaMemcpyAsync(be->h_out_top_ids, be->d_out_top_ids, (size_t)emit_n * top_k * 4u, cudaMemcpyDeviceToHost, be->stream);
                        (void)cudaMemcpyAsync(be->h_out_top_logits, be->d_out_top_logits, (size_t)emit_n * top_k * 4u, cudaMemcpyDeviceToHost, be->stream);
                        (void)cudaMemcpyAsync(be->h_out_row_lse, be->d_out_row_lse, (size_t)emit_n * 4u, cudaMemcpyDeviceToHost, be->stream);
                    }
                    if (cudaStreamSynchronize(be->stream) != cudaSuccess) {
                        qwen_set_err(err, err_cap, "cudaStreamSynchronize failed during prefill");
                        return SF_ERR_BACKEND;
                    }
                    be->ple_h2d_pending = 0u;
                    if (is_verify) {
                        for (uint32_t r = 0u; r < chunk; ++r) {
                            if (out->out_tokens != NULL && (cursor + off + r) < out->out_tokens_cap) {
                                out->out_tokens[cursor + off + r] = be->h_out_tokens[r];
                            }
                            if (want_topk && topk_row < out->out_topk_rows_cap) {
                                memcpy(out->out_top_ids + (size_t)topk_row * in->top_k, be->h_out_top_ids + (size_t)r * top_k, (size_t)top_k * 4u);
                                memcpy(out->out_top_logits + (size_t)topk_row * in->top_k, be->h_out_top_logits + (size_t)r * top_k, (size_t)top_k * 4u);
                                out->out_row_lse[topk_row++] = be->h_out_row_lse[r];
                            }
                        }
                    } else {
                        if (last_chunk && out->out_tokens != NULL && i < out->out_tokens_cap) {
                            out->out_tokens[i] = be->h_out_tokens[emit_n - 1u];
                        }
                        if (want_topk) {
                            for (uint32_t r = 0u; r < emit_n && topk_row < out->out_topk_rows_cap; ++r) {
                                memcpy(out->out_top_ids + (size_t)topk_row * in->top_k, be->h_out_top_ids + (size_t)r * top_k, (size_t)top_k * 4u);
                                memcpy(out->out_top_logits + (size_t)topk_row * in->top_k, be->h_out_top_logits + (size_t)r * top_k, (size_t)top_k * 4u);
                                out->out_row_lse[topk_row++] = be->h_out_row_lse[r];
                            }
                        }
                    }
                }
            }
            be->slots[sid].seq_len = pos0 + rc;
            cursor += rc;
        }
        if (no_logits) {
            if (cudaStreamSynchronize(be->stream) != cudaSuccess) {
                qwen_set_err(err, err_cap, "cudaStreamSynchronize failed after no-logits prefill");
                return SF_ERR_BACKEND;
            }
            be->ple_h2d_pending = 0u;
        }
    }

    if (opt_tel != NULL) {
        uint64_t t1 = sf_phase_now_ns();
        opt_tel->graphs_replayed = graphs_replayed;
        opt_tel->total_launches = total_launches;
        opt_tel->core_host_ns = (t1 >= t0) ? (t1 - t0) : 0u;
        opt_tel->gpu_step_ns = opt_tel->core_host_ns;
    }
    return SF_OK;
}

} /* extern "C" */
