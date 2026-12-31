/*
 * q4_types.h — Shared types, config, safetensors descriptors, and backend
 * interface for the standalone Qwen4-35B-A3B HIP Model Core (TP=1 and TP=2).
 */
#ifndef Q4_TYPES_H
#define Q4_TYPES_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ERR_CAP            512u
#define Q4_MAX_LAYERS         64u
#define Q4_MAX_SLOTS          32u
#define Q4_MAX_DRAFT_WIDTH    16u
#define Q4_NGRAM_HEADS        16u
#define Q4_NGRAM_N            3u
#define Q4_NGRAM_CTX          2u
#define Q4_DFLASH_TAPS        5u
#define Q4_DFLASH_MAX_LAYERS  8u
#define Q4_DFLASH_TOPK        16u
#define Q4_DFLASH_SEL_RANK    256u

enum Q4LayerKind {
    Q4_LAYER_LINEAR_GDN = 0u,
    Q4_LAYER_FULL_QSA   = 1u
};

enum Q4Dtype {
    Q4_DTYPE_UNKNOWN = 0u,
    Q4_DTYPE_F32     = 1u,
    Q4_DTYPE_F16     = 2u,
    Q4_DTYPE_BF16    = 3u,
    Q4_DTYPE_I8      = 4u,
    Q4_DTYPE_I16     = 5u,
    Q4_DTYPE_U8      = 6u,
    Q4_DTYPE_I32     = 7u
};

enum Q4ProjKind {
    Q4_PROJ_NONE           = 0u,
    Q4_PROJ_EXL3           = 1u,
    Q4_PROJ_BF16           = 2u,
    Q4_PROJ_F16            = 3u,
    Q4_PROJ_INT8_W32       = 4u,
    Q4_PROJ_INT8_W32_TILED    = 5u,
    Q4_PROJ_INT4_W32_TILED    = 6u,
    Q4_PROJ_AFFINE4_W32_TILED = 7u,
    Q4_PROJ_INT8_W128_TILED   = 8u
};

typedef struct Q4PleParams {
    uint32_t layer_id;          /* 0-based layer index where PLE runs (default 2) */
    uint32_t embed_dim;         /* 2048 */
    uint32_t conv_kernel;       /* 4 */
    uint32_t ngram_n;           /* 3 */
    uint32_t heads_per_ngram;   /* 8 -> 16 total heads */
    uint32_t split_parts;       /* 128 */
    uint64_t vocab_base;        /* 10000000 */
    uint64_t vocab_divisible;   /* 512 */
    uint64_t seed;              /* 1234 */
    int64_t  eos_token_id;      /* 248044 */
    int64_t  multipliers[Q4_NGRAM_N];
    int64_t  table_sizes[Q4_NGRAM_HEADS];
    int64_t  table_offsets[Q4_NGRAM_HEADS];
    uint64_t total_rows;
} Q4PleParams;

typedef struct Q4Config {
    uint32_t num_layers;            /* 40 */
    uint32_t hidden_size;           /* 2048 */
    uint32_t vocab_size;            /* 248320 */
    uint32_t max_position_embeddings;
    uint32_t hc_count;              /* 4 */
    uint32_t hc_lowrank;            /* 256 */
    /* Full/Sparse QSA attention */
    uint32_t num_attention_heads;   /* 16 */
    uint32_t num_key_value_heads;   /* 2 */
    uint32_t head_dim;              /* 256 */
    uint32_t rotary_dim;            /* 64 (0.25 * 256) */
    float    rope_theta;            /* 1e7 */
    float    rms_norm_eps;          /* 1e-6 */
    uint32_t indexer_budget;        /* 2048 */
    uint32_t indexer_compress_ratio;/* 4 */
    uint32_t indexer_head_dim;      /* 128 */
    uint32_t indexer_n_heads;       /* 4 */
    uint32_t indexer_kv_heads;      /* 1 */
    /* Linear GDN attention */
    uint32_t linear_conv_kernel;    /* 4 */
    uint32_t linear_key_heads;      /* 16 */
    uint32_t linear_key_dim;        /* 128 */
    uint32_t linear_value_heads;    /* 32 */
    uint32_t linear_value_dim;      /* 128 */
    uint32_t gdn_gate_silu;         /* 1 = silu(z), 0 = sigmoid(z) */
    /* MoE */
    uint32_t num_experts;           /* 256 */
    uint32_t num_experts_per_tok;   /* 8 */
    uint32_t moe_intermediate_size; /* 512 */
    uint32_t shared_intermediate_size; /* 512 */
    uint32_t eos_token_id;          /* 248044 */
    uint32_t bos_token_id;          /* 248044 */
    uint8_t  layer_types[Q4_MAX_LAYERS];
    Q4PleParams ple;
} Q4Config;

typedef struct Q4DflashConfig {
    uint32_t num_layers;            /* 5 */
    uint32_t hidden_size;           /* 2048 */
    uint32_t intermediate_size;     /* 6144 */
    uint32_t vocab_size;            /* 248320 */
    uint32_t num_attention_heads;   /* 16 */
    uint32_t num_key_value_heads;   /* 2 */
    uint32_t head_dim;              /* 128 */
    uint32_t sliding_window;        /* 2048 */
    uint32_t block_size;            /* 8 */
    uint32_t mask_token_id;         /* 248077 */
    uint32_t conv_kernel_size;      /* 2 */
    uint32_t conv_group_size;       /* 16 */
    uint32_t selector_rank;         /* 256 */
    uint32_t selector_top_k;        /* 16 */
    uint32_t is_causal;             /* 1 = causal block attention, 0 = bidirectional */
    uint32_t num_target_layers;     /* 5 */
    uint32_t target_layer_ids[Q4_DFLASH_TAPS];
    float    rope_theta;            /* 1e7 */
    float    rms_norm_eps;          /* 1e-6 */
} Q4DflashConfig;

typedef struct Q4Topo {
    uint32_t tp_size;
    uint32_t tp_rank;
    uint32_t pp_size;
    uint32_t pp_rank;
    uint32_t ep_size;
    uint32_t ep_rank;
    uint32_t world_size;
    uint32_t global_rank;
    uint32_t comm_transport;
    uint32_t kv_group_mode;
    uint32_t kv_head_start;
    uint32_t kv_head_count;
    uint32_t rendezvous_port;
    char     rendezvous_addr[128];
} Q4Topo;

/* Opaque safetensors index and backend handles */
typedef struct Q4StIndex   Q4StIndex;
typedef struct Q4Backend   Q4Backend;
typedef struct Q4DrafterBe Q4DrafterBe;

/* Config & PLE hash helpers (src/q4_config.c) */
void     q4_config_init_defaults(Q4Config *cfg);
void     q4_dflash_config_init_defaults(Q4DflashConfig *cfg);
SfStatus q4_config_load(const char *model_dir, Q4Config *cfg, int *out_found,
                        char *err, size_t err_cap);
SfStatus q4_dflash_config_load(const char *drafter_dir, Q4DflashConfig *cfg, int *out_found,
                               char *err, size_t err_cap);
void     q4_ple_init_tables(Q4PleParams *ple, uint32_t vocab_size);
void     q4_ple_hash_ids(const Q4PleParams *ple, const int64_t history[Q4_NGRAM_CTX],
                         const uint32_t *tokens, uint32_t count,
                         uint32_t *out_ids, int64_t out_next_history[Q4_NGRAM_CTX]);

/* Backend hooks implemented by q4_cpu_smoke.c (BACKEND=cpu) or q4_hip_backend.hip (BACKEND=hip) */
SfStatus q4_backend_probe_caps(uint32_t device_index, SfIsaCaps *out_isa,
                               SfDeviceCaps *out_dev, char *err, size_t err_cap);
SfStatus q4_backend_create(uint32_t device_index, uint32_t max_slots, uint32_t max_seq_len,
                           const Q4Topo *topo, const char *core_options_json,
                           Q4Backend **out_be, char *err, size_t err_cap);
void     q4_backend_destroy(Q4Backend *be);
SfStatus q4_backend_load_weights(Q4Backend *be, const char *model_dir, const Q4Config *cfg,
                                 Q4StIndex *st, int has_real_weights,
                                 char *err, size_t err_cap);
void     q4_backend_describe(const Q4Backend *be, SfModelDesc *desc);
size_t   q4_backend_caps_json(const Q4Backend *be, char *buf, size_t cap);

SfStatus q4_backend_slot_alloc(Q4Backend *be, uint32_t *out_slot_id, char *err, size_t err_cap);
SfStatus q4_backend_slot_free(Q4Backend *be, uint32_t slot_id);
SfStatus q4_backend_slot_reset(Q4Backend *be, uint32_t slot_id);
SfStatus q4_backend_slot_clone_cow(Q4Backend *be, uint32_t src_slot, uint32_t prefix_tokens,
                                   uint32_t *out_dst_slot, char *err, size_t err_cap);
SfStatus q4_backend_slot_snapshot(Q4Backend *be, uint32_t slot_id);
SfStatus q4_backend_slot_commit_batch(Q4Backend *be, const uint32_t *slot_ids,
                                      const uint32_t *accepted_tokens, uint32_t num_slots);
SfStatus q4_backend_slot_rollback(Q4Backend *be, uint32_t slot_id);
SfStatus q4_backend_slot_stats(const Q4Backend *be, SfSlotStats *out_stats);

SfStatus q4_backend_step(Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
                         SfStepTelemetry *opt_tel, char *err, size_t err_cap);
SfStatus q4_backend_warmup(Q4Backend *be, Q4DrafterBe *opt_dr, const SfWarmupParamsV1 *params,
                           char *err, size_t err_cap);

/* External DFlash2 drafter backend hooks */
SfStatus q4_backend_draft_load(Q4Backend *be, const SfDraftLoadParams *params,
                               Q4DrafterBe **out_dr, SfDrafterDesc *out_desc,
                               char *err, size_t err_cap);
void     q4_backend_draft_destroy(Q4Backend *be, Q4DrafterBe *dr);
SfStatus q4_backend_draft_reset_slot(Q4Backend *be, Q4DrafterBe *dr, uint32_t slot_id);
SfStatus q4_backend_draft_clone_slot(Q4Backend *be, Q4DrafterBe *dr, uint32_t src_slot,
                                     uint32_t dst_slot, uint32_t prefix_tokens);
SfStatus q4_backend_draft_absorb(Q4Backend *be, Q4DrafterBe *dr, const uint32_t *slot_ids,
                                 const uint32_t *accepted_counts, uint32_t num_slots,
                                 char *err, size_t err_cap);
SfStatus q4_backend_draft_propose(Q4Backend *be, Q4DrafterBe *dr,
                                  const SfDraftProposeInput *in, SfDraftProposeOutput *out,
                                  char *err, size_t err_cap);
SfStatus q4_backend_draft_propose_sampled(Q4Backend *be, Q4DrafterBe *dr,
                                          const SfDraftProposeInput *in,
                                          const SfSlotSamplingParamsV1 *slot_sampling,
                                          SfDraftProposeOutput *out,
                                          char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TYPES_H */
