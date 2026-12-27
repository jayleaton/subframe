/*
 * qwen35b_cpu_smoke.c — CPU-safe deterministic smoke backend for CI ABI &
 * kl-eval verification without requiring nvcc or a CUDA GPU.
 *
 * Exercises primitives/common/sf_arena.h, primitives/common/sf_phase_timer.h,
 * and primitives/cuda/sf_cuda_graph_cache.h identically to the CUDA backend.
 */
#include "sf_arena.h"
#include "sf_cuda_graph_cache.h"
#include "sf_phase_timer.h"
#include "qwen35b_types.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct CpuSlot {
    uint32_t occupied;
    uint32_t seq_len;
    uint32_t snap_len;
    uint32_t verify_width;
    uint64_t state_hash;
    uint64_t snap_hash;
    uint64_t verify_hashes[65];
} CpuSlot;

struct QwenBackend {
    uint32_t          max_slots;
    uint32_t          max_seq_len;
    uint32_t          vocab_size;
    CpuSlot           slots[QWEN_MAX_SLOTS];
    uint8_t          *arena_mem;
    SfArena          arena;
    SfCudaGraphCache graph_cache;
    uint64_t          graph_launches;
};

static SfStatus smoke_graph_instantiate(
    const SfCudaGraphKey *key,
    void *stream,
    void **out_exec,
    void *user_ctx
) {
    (void)stream;
    (void)user_ctx;
    *out_exec = (void *)(uintptr_t)((key->step_kind + 1u) * 16u + key->m_bucket);
    return SF_OK;
}

static SfStatus smoke_graph_launch(void *exec, void *stream, void *user_ctx) {
    (void)exec;
    (void)stream;
    QwenBackend *be = (QwenBackend *)user_ctx;
    be->graph_launches += 1u;
    return SF_OK;
}

static void smoke_graph_destroy(void *exec, void *user_ctx) {
    (void)exec;
    (void)user_ctx;
}

static uint64_t mix_u64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31u);
}

static void emit_deterministic_row(
    uint64_t state,
    uint32_t vocab_size,
    uint32_t top_k,
    uint32_t *out_tok,
    uint32_t *out_ids,
    float *out_logits,
    float *out_lse
) {
    uint32_t base = (uint32_t)(mix_u64(state) % (uint64_t)vocab_size);
    if (out_tok != NULL) {
        *out_tok = base;
    }
    if (out_ids == NULL || out_logits == NULL || out_lse == NULL || top_k == 0u) {
        return;
    }
    uint32_t k = (top_k < vocab_size) ? top_k : vocab_size;
    double sum_exp = 0.0;
    double max_l = 8.0;
    for (uint32_t j = 0u; j < k; ++j) {
        uint32_t tid = (base + j * 97u) % vocab_size;
        float logit = (float)(max_l - 0.35 * (double)j);
        out_ids[j] = tid;
        out_logits[j] = logit;
        sum_exp += exp((double)logit - max_l);
    }
    double rem = (double)(vocab_size - k) * exp(-18.0 - max_l);
    *out_lse = (float)(max_l + log(sum_exp + rem));
}

SfStatus qwen_backend_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev,
    char *err,
    size_t err_cap
) {
    if (device_index != 0u) {
        snprintf(err, err_cap, "cpu smoke backend only exposes device 0");
        return SF_ERR_INVALID_ARG;
    }
    memset(out_isa, 0, sizeof(*out_isa));
    out_isa->struct_size = (uint32_t)sizeof(SfIsaCaps);
    out_isa->abi_version = SF_ABI_VERSION;
    out_isa->backend_kind = SF_BACKEND_CPU_MOCK;
    out_isa->wave_size = 1u;

    memset(out_dev, 0, sizeof(*out_dev));
    out_dev->struct_size = (uint32_t)sizeof(SfDeviceCaps);
    out_dev->abi_version = SF_ABI_VERSION;
    out_dev->device_index = device_index;
    out_dev->sm_or_cu_count = 1u;
    out_dev->vram_bytes = 512ull * 1024ull * 1024ull;
    out_dev->runtime_flags = SF_DEV_FLAG_GRAPHS_SUPPORTED;
    snprintf(out_dev->device_name, sizeof(out_dev->device_name), "qwen35b-cpu-smoke");
    return SF_OK;
}

SfStatus qwen_backend_create(
    uint32_t device_index,
    uint32_t max_slots,
    uint32_t max_seq_len,
    QwenBackend **out_be,
    char *err,
    size_t err_cap
) {
    (void)device_index;
    QwenBackend *be = (QwenBackend *)calloc(1u, sizeof(QwenBackend));
    if (be == NULL) {
        snprintf(err, err_cap, "out of memory allocating CPU smoke backend");
        return SF_ERR_OUT_OF_MEMORY;
    }
    be->max_slots = max_slots;
    be->max_seq_len = max_seq_len;
    be->vocab_size = 248320u;
    be->arena_mem = (uint8_t *)calloc(1u, 65536u);
    if (be->arena_mem == NULL) {
        free(be);
        snprintf(err, err_cap, "out of memory allocating scratch arena");
        return SF_ERR_OUT_OF_MEMORY;
    }
    (void)sf_arena_init(&be->arena, be->arena_mem, 65536u);
    SfCudaGraphOps ops = {
        smoke_graph_instantiate,
        smoke_graph_launch,
        smoke_graph_destroy,
        be
    };
    (void)sf_cuda_graph_cache_init(&be->graph_cache, 16u, &ops);
    *out_be = be;
    return SF_OK;
}

SfStatus qwen_backend_load_weights(
    QwenBackend *be,
    const char *model_dir,
    const QwenConfig *cfg,
    const QwenStIndex *st,
    int has_real_weights,
    char *err,
    size_t err_cap
) {
    (void)model_dir;
    (void)st;
    (void)has_real_weights;
    (void)err;
    (void)err_cap;
    be->vocab_size = cfg->vocab_size;
    return SF_OK;
}

void qwen_backend_destroy(QwenBackend *be) {
    if (be == NULL) {
        return;
    }
    sf_cuda_graph_cache_destroy(&be->graph_cache);
    free(be->arena_mem);
    free(be);
}

void qwen_backend_describe(const QwenBackend *be, SfModelDesc *desc) {
    desc->weights_bytes = 0u;
    desc->kv_pool_bytes = (uint64_t)be->max_slots * 4096u;
    desc->recurrent_pool_bytes = (uint64_t)be->max_slots * 4096u;
    desc->scratch_arena_bytes = 65536u;
}

size_t qwen_backend_caps_json(const QwenBackend *be, char *buf, size_t cap) {
    int n = snprintf(
        buf, cap,
        "{\"backend\":\"cpu_mock\",\"mode\":\"cpu_smoke\",\"arch\":\"qwen35b_moe\","
        "\"max_slots\":%u,\"cuda_graph_cache\":true,\"logits_topk\":true}",
        be->max_slots
    );
    return (n > 0) ? (size_t)n : 0u;
}

SfStatus qwen_backend_slot_alloc(
    QwenBackend *be,
    uint32_t *out_slot,
    char *err,
    size_t err_cap
) {
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        if (be->slots[i].occupied == 0u) {
            memset(&be->slots[i], 0, sizeof(be->slots[i]));
            be->slots[i].occupied = 1u;
            *out_slot = i;
            return SF_OK;
        }
    }
    snprintf(err, err_cap, "no free slots");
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
    be->slots[slot_id].verify_width = 0u;
    be->slots[slot_id].state_hash = 0u;
    be->slots[slot_id].snap_hash = 0u;
    return SF_OK;
}

SfStatus qwen_backend_slot_clone_cow(
    QwenBackend *be,
    uint32_t src_slot,
    uint32_t prefix_tokens,
    uint32_t *out_dst,
    char *err,
    size_t err_cap
) {
    if (src_slot >= be->max_slots || be->slots[src_slot].occupied == 0u) {
        snprintf(err, err_cap, "invalid source slot for slot_clone_cow");
        return SF_ERR_INVALID_SLOT;
    }
    if (prefix_tokens != be->slots[src_slot].seq_len) {
        snprintf(err, err_cap, "hybrid SSM slot_clone_cow requires exact prefix match");
        return SF_ERR_STATE_NOT_REPLAYABLE;
    }
    uint32_t dst = 0u;
    SfStatus st = qwen_backend_slot_alloc(be, &dst, err, err_cap);
    if (st != SF_OK) return st;
    be->slots[dst] = be->slots[src_slot];
    be->slots[dst].occupied = 1u;
    *out_dst = dst;
    return SF_OK;
}

SfStatus qwen_backend_slot_snapshot(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || be->slots[slot_id].occupied == 0u) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].snap_len = be->slots[slot_id].seq_len;
    be->slots[slot_id].snap_hash = be->slots[slot_id].state_hash;
    be->slots[slot_id].verify_width = 0u;
    return SF_OK;
}

SfStatus qwen_backend_slot_commit_batch(
    QwenBackend *be,
    const uint32_t *slot_ids,
    const uint32_t *accepted,
    uint32_t num_slots
) {
    for (uint32_t i = 0u; i < num_slots; ++i) {
        uint32_t id = slot_ids[i];
        if (id >= be->max_slots || be->slots[id].occupied == 0u) return SF_ERR_INVALID_SLOT;
        const CpuSlot *s = &be->slots[id];
        if (s->verify_width > 0u) {
            if (accepted[i] > s->verify_width) return SF_ERR_INVALID_ARG;
        } else if (accepted[i] > 0u && (s->seq_len < s->snap_len || accepted[i] > s->seq_len - s->snap_len)) {
            return SF_ERR_INVALID_ARG;
        }
    }
    for (uint32_t i = 0u; i < num_slots; ++i) {
        CpuSlot *s = &be->slots[slot_ids[i]];
        if (s->verify_width > 0u) {
            s->seq_len = s->snap_len + accepted[i];
            s->state_hash = s->verify_hashes[accepted[i]];
            s->verify_width = 0u;
        } else if (accepted[i] == 0u) {
            s->seq_len = s->snap_len;
            s->state_hash = s->snap_hash;
        } else {
            s->seq_len = s->snap_len + accepted[i];
        }
    }
    return SF_OK;
}

SfStatus qwen_backend_slot_rollback(QwenBackend *be, uint32_t slot_id) {
    if (slot_id >= be->max_slots || be->slots[slot_id].occupied == 0u) return SF_ERR_INVALID_SLOT;
    be->slots[slot_id].seq_len = be->slots[slot_id].snap_len;
    be->slots[slot_id].state_hash = be->slots[slot_id].snap_hash;
    be->slots[slot_id].verify_width = 0u;
    return SF_OK;
}

SfStatus qwen_backend_slot_stats(const QwenBackend *be, SfSlotStats *out_stats) {
    uint32_t active = 0u;
    for (uint32_t i = 0u; i < be->max_slots; ++i) {
        active += be->slots[i].occupied;
    }
    out_stats->active_slots = active;
    out_stats->free_slots = be->max_slots - active;
    return SF_OK;
}

SfStatus qwen_backend_step(
    QwenBackend *be,
    const SfStepInput *in,
    SfStepOutput *out,
    SfStepTelemetry *opt_tel,
    char *err,
    size_t err_cap
) {
    uint64_t t0 = sf_phase_now_ns();
    SfPhaseTimer timer;
    SF_PHASE_TIMER_INIT(&timer, in->flags, opt_tel);
    sf_arena_reset(&be->arena);
    (void)sf_arena_alloc(&be->arena, 256u);

    uint32_t graphs_replayed = 0u;
    if (in->mode == SF_STEP_DECODE) {
        SfCudaGraphKey gkey = { in->mode, in->num_slots, 0u, in->flags & SF_STEP_FLAG_RETURN_TOPK };
        uint64_t hits_before = be->graph_cache.hits;
        SF_PHASE_BEGIN(&timer, 1u, "smoke_graph_decode");
        (void)sf_cuda_graph_cache_launch(&be->graph_cache, &gkey, NULL);
        SF_PHASE_END(&timer, 1u);
        if (be->graph_cache.hits > hits_before) {
            graphs_replayed = 1u;
        }
    }

    int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    if (want_topk && in->top_k > QWEN_TOPK_MAX) {
        snprintf(err, err_cap, "RETURN_TOPK top_k exceeds QWEN_TOPK_MAX (64)");
        return SF_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t sid = in->slot_ids[i], rc = in->row_counts[i], pos0 = in->pos_offsets[i];
        if (sid >= be->max_slots || be->slots[sid].occupied == 0u) {
            snprintf(err, err_cap, "slot_id %u out of range or inactive", sid);
            return SF_ERR_INVALID_SLOT;
        }
        if (rc == 0u) {
            snprintf(err, err_cap, "row_counts[%u] must be > 0", i);
            return SF_ERR_INVALID_ARG;
        }
        if (pos0 >= be->max_seq_len || rc > be->max_seq_len - pos0) {
            snprintf(err, err_cap, "step position exceeds max_seq_len");
            return SF_ERR_INVALID_ARG;
        }
        if (in->mode == SF_STEP_VERIFY_REPLAY && rc > 64u) {
            snprintf(err, err_cap, "VERIFY_REPLAY row_count exceeds max verify width (64)");
            return SF_ERR_INVALID_ARG;
        }
    }
    uint32_t cursor = 0u;
    uint32_t topk_row = 0u;

    for (uint32_t i = 0u; i < in->num_slots; ++i) {
        uint32_t sid = in->slot_ids[i];
        uint32_t rc = in->row_counts[i];
        CpuSlot *s = &be->slots[sid];
        if (in->mode == SF_STEP_VERIFY_REPLAY) {
            s->snap_len = s->seq_len;
            s->snap_hash = s->state_hash;
            s->verify_hashes[0] = s->state_hash;
            s->verify_width = rc;
        } else {
            s->verify_width = 0u;
        }
        for (uint32_t r = 0u; r < rc; ++r) {
            uint32_t tok = in->token_ids[cursor + r];
            s->state_hash = mix_u64(s->state_hash ^ ((uint64_t)tok << 17u) ^ (uint64_t)(in->pos_offsets[i] + r));
            if (in->mode == SF_STEP_VERIFY_REPLAY) {
                s->verify_hashes[r + 1u] = s->state_hash;
            }
            int is_last = (r + 1u == rc);
            if (in->mode == SF_STEP_VERIFY_REPLAY) {
                uint32_t *dst_tok = (out->out_tokens != NULL && (cursor + r) < out->out_tokens_cap)
                    ? &out->out_tokens[cursor + r] : NULL;
                int emit_tk = want_topk && topk_row < out->out_topk_rows_cap;
                emit_deterministic_row(
                    s->state_hash, be->vocab_size, in->top_k, dst_tok,
                    emit_tk ? (out->out_top_ids + (size_t)topk_row * in->top_k) : NULL,
                    emit_tk ? (out->out_top_logits + (size_t)topk_row * in->top_k) : NULL,
                    emit_tk ? (out->out_row_lse + topk_row) : NULL
                );
                if (emit_tk) ++topk_row;
            } else if (!no_logits && (is_last || (want_topk && all_rows))) {
                uint32_t *dst_tok = (is_last && out->out_tokens != NULL && i < out->out_tokens_cap)
                    ? &out->out_tokens[i] : NULL;
                int emit_tk = want_topk && topk_row < out->out_topk_rows_cap;
                emit_deterministic_row(
                    s->state_hash, be->vocab_size, in->top_k, dst_tok,
                    emit_tk ? (out->out_top_ids + (size_t)topk_row * in->top_k) : NULL,
                    emit_tk ? (out->out_top_logits + (size_t)topk_row * in->top_k) : NULL,
                    emit_tk ? (out->out_row_lse + topk_row) : NULL
                );
                if (emit_tk) ++topk_row;
            }
        }
        s->seq_len = in->pos_offsets[i] + rc;
        cursor += rc;
    }

    if (opt_tel != NULL) {
        uint64_t t1 = sf_phase_now_ns();
        opt_tel->graphs_replayed = graphs_replayed;
        opt_tel->total_launches = 1u;
        opt_tel->core_host_ns = (t1 >= t0) ? (t1 - t0) : 0u;
        opt_tel->gpu_step_ns = 0u;
    }
    return SF_OK;
}
