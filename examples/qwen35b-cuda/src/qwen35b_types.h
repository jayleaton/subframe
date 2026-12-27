/*
 * qwen35b_types.h — Shared configuration, safetensors index, and backend seam
 * for the Qwen3.5-35B-A3B CUDA reference core (and CPU-safe ABI smoke mode).
 */
#ifndef QWEN35B_TYPES_H
#define QWEN35B_TYPES_H

#include "subframe_core.h"
#include "sf_mmap_weights.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QWEN_MAX_LAYERS     64u
#define QWEN_MAX_SLOTS      16u
#define QWEN_PLE_SHARDS     128u
#define QWEN_PLE_HEADS      16u
#define QWEN_NGRAM_SIZE     3u
#define QWEN_FP8_BLOCK      128u
#define QWEN_TOPK_MAX       64u
#define QWEN_ERR_CAP        256u

enum QwenDtype {
    QWEN_DTYPE_UNKNOWN = 0u,
    QWEN_DTYPE_BF16    = 1u,
    QWEN_DTYPE_F32     = 2u,
    QWEN_DTYPE_F8_E4M3 = 3u,
    QWEN_DTYPE_I64     = 4u,
    QWEN_DTYPE_F16     = 5u
};

typedef struct QwenConfig {
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t head_dim;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t rotary_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel;
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_expert_intermediate_size;
    uint32_t ple_layer_idx;        /* 0-based layer index with PLE (default 1); UINT32_MAX if none */
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel;
    uint32_t ple_ngram_size;
    uint32_t ple_heads_per_ngram;
    uint32_t ple_split_parts;
    uint32_t eos_token_id;
    uint32_t indexer_budget;
    uint32_t indexer_compress_ratio;
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;
    uint32_t indexer_head_dim;
    uint32_t norm_topk_prob;
    uint32_t max_position_embeddings;
    float    rms_norm_eps;
    float    rope_theta;
    uint8_t  layer_is_full[QWEN_MAX_LAYERS]; /* 1 = full_attention, 0 = linear_attention */
} QwenConfig;

typedef struct QwenStTensor {
    char    *name;
    uint32_t shard_idx;
    uint32_t dtype;
    uint32_t rank;
    uint32_t _pad0;
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t shape[4];
} QwenStTensor;

typedef struct QwenStIndex {
    SfMmapFile  *shards;
    uint32_t      num_shards;
    uint32_t      num_tensors;
    uint32_t      hash_cap;
    uint32_t      has_fp8_experts;
    QwenStTensor *tensors;
    uint32_t     *hash_slots; /* index + 1, 0 = empty */

    /* Direct host-mapped PLE n-gram table (via sf_mmap_weights.h) */
    uint32_t       ple_ready;
    uint32_t       ple_is_fp8;
    uint64_t       ple_shard_rows;
    uint32_t       ple_head_dim;
    uint32_t       ple_num_shards;
    float          ple_weight_scale;
    uint32_t       _pad1;
    const uint8_t *ple_shards[QWEN_PLE_SHARDS];
    uint64_t       ple_shard_row_counts[QWEN_PLE_SHARDS];
    int64_t        ple_multipliers[QWEN_NGRAM_SIZE];
    int64_t        ple_head_offsets[QWEN_PLE_HEADS];
    int64_t        ple_head_vocab_sizes[QWEN_PLE_HEADS];
    uint16_t       ple_fp8_to_bf16_lut[256];
} QwenStIndex;

typedef struct QwenBackend QwenBackend;

/* Backend lifecycle & execution hooks implemented by CUDA or CPU smoke backend. */
SfStatus qwen_backend_probe_caps(
    uint32_t device_index,
    SfIsaCaps *out_isa,
    SfDeviceCaps *out_dev,
    char *err,
    size_t err_cap
);

SfStatus qwen_backend_create(
    uint32_t device_index,
    uint32_t max_slots,
    uint32_t max_seq_len,
    QwenBackend **out_be,
    char *err,
    size_t err_cap
);

SfStatus qwen_backend_load_weights(
    QwenBackend *be,
    const char *model_dir,
    const QwenConfig *cfg,
    const QwenStIndex *st,
    int has_real_weights,
    char *err,
    size_t err_cap
);

void qwen_backend_destroy(QwenBackend *be);

void qwen_backend_describe(const QwenBackend *be, SfModelDesc *desc);

size_t qwen_backend_caps_json(const QwenBackend *be, char *buf, size_t cap);

SfStatus qwen_backend_slot_alloc(
    QwenBackend *be,
    uint32_t *out_slot,
    char *err,
    size_t err_cap
);

SfStatus qwen_backend_slot_free(QwenBackend *be, uint32_t slot_id);
SfStatus qwen_backend_slot_reset(QwenBackend *be, uint32_t slot_id);

SfStatus qwen_backend_slot_clone_cow(
    QwenBackend *be,
    uint32_t src_slot,
    uint32_t prefix_tokens,
    uint32_t *out_dst,
    char *err,
    size_t err_cap
);

SfStatus qwen_backend_slot_snapshot(QwenBackend *be, uint32_t slot_id);

SfStatus qwen_backend_slot_commit_batch(
    QwenBackend *be,
    const uint32_t *slot_ids,
    const uint32_t *accepted,
    uint32_t num_slots
);

SfStatus qwen_backend_slot_rollback(QwenBackend *be, uint32_t slot_id);
SfStatus qwen_backend_slot_stats(const QwenBackend *be, SfSlotStats *out_stats);

SfStatus qwen_backend_step(
    QwenBackend *be,
    const SfStepInput *in,
    SfStepOutput *out,
    SfStepTelemetry *opt_tel,
    char *err,
    size_t err_cap
);

#ifdef __cplusplus
}
#endif

#endif /* QWEN35B_TYPES_H */
