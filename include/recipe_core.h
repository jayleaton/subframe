/*
 * recipe_core.h — recipe-kit v1 C11 Model Core ABI
 *
 * Design invariants:
 *   - Zero external dependencies (standard C11 stddef.h / stdint.h only).
 *   - Coarse-grained step boundary: host calls step() once per batch step.
 *   - Zero heap allocations required inside hot-path step() / draft_*().
 *   - Backend-agnostic across CPU_MOCK, CUDA, HIP, and METAL from day 1.
 *   - Threading contract: RkCore* and RkDrafter* are !Sync and strictly
 *     non-reentrant. core_create, core_load_weights, slot_*, step, draft_*,
 *     and core_destroy MUST be called on the dedicated engine thread.
 *     The shell snapshots core_describe() and core_capabilities_json() once
 *     at startup before serving concurrent HTTP traffic.
 *   - Error string contract: core_last_error(core) returns a NUL-terminated
 *     UTF-8 string and NEVER returns NULL (returns "" if no error). When
 *     core == NULL, it returns the calling thread's last error from
 *     probe_caps() or a failed core_create(). Returned pointers stay valid
 *     until the next ABI call on that core/thread or core_destroy(core).
 *   - Execution scope (v1.0): RkCoreVtableV1.step drives RK_EXEC_CAUSAL_LM,
 *     RK_EXEC_MULTIMODAL_LM, and RK_EXEC_DECISION_HEAD. Non-LLM kinds
 *     (DIFFUSION, AUDIO_ENCODER, TTS_CODEC) are discoverable via RkModelDesc
 *     in v1.0 and attach dedicated extension vtables in v1.x/v2.
 */
#ifndef RECIPE_CORE_H
#define RECIPE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define RK_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define RK_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define RK_STATIC_ASSERT(cond, msg)
#endif

#define RK_ABI_VERSION_MAJOR 1u
#define RK_ABI_VERSION_MINOR 0u
#define RK_ABI_VERSION ((RK_ABI_VERSION_MAJOR << 16u) | RK_ABI_VERSION_MINOR)

#define RK_INVALID_SLOT_ID UINT32_MAX

/* ------------------------------------------------------------------------- */
/* Status codes (stored as int32_t RkStatus)                                 */
/* ------------------------------------------------------------------------- */
typedef int32_t RkStatus;

enum RkStatusCode {
    RK_OK                       = 0,
    RK_ERR_INVALID_ARG          = -1,
    RK_ERR_ABI_MISMATCH         = -2,
    RK_ERR_OUT_OF_MEMORY        = -3,
    RK_ERR_NO_FREE_SLOTS        = -4,
    RK_ERR_INVALID_SLOT         = -5,
    RK_ERR_UNSUPPORTED          = -6,
    RK_ERR_IO                   = -7,
    RK_ERR_BACKEND              = -8,
    RK_ERR_WEIGHTS              = -9,
    RK_ERR_STATE_NOT_REPLAYABLE = -10,
    RK_ERR_BUFFER_TOO_SMALL     = -11,
    RK_ERR_INTERNAL             = -12
};

/* ------------------------------------------------------------------------- */
/* Backend, ISA, and Device Capabilities (split ISA vs runtime SKU/probe)    */
/* ------------------------------------------------------------------------- */
enum RkBackendKind {
    RK_BACKEND_CPU_MOCK = 0u,
    RK_BACKEND_CUDA     = 1u,
    RK_BACKEND_HIP      = 2u,
    RK_BACKEND_METAL    = 3u
};

/* ISA feature bits (RkIsaCaps.feature_flags) */
#define RK_ISA_FEAT_FP16_MMA          (1ull << 0)
#define RK_ISA_FEAT_BF16_MMA          (1ull << 1)
#define RK_ISA_FEAT_FP8_MMA           (1ull << 2)
#define RK_ISA_FEAT_MXFP8             (1ull << 3)
#define RK_ISA_FEAT_FP4_MMA           (1ull << 4)  /* independent: sm_100/103/120/121 */
#define RK_ISA_FEAT_INT8_WMMA         (1ull << 5)
#define RK_ISA_FEAT_TCGEN05           (1ull << 6)  /* strictly sm_100/sm_103 (NOT sm_120/121) */
#define RK_ISA_FEAT_WMMA11            (1ull << 7)  /* RDNA3 gfx11xx */
#define RK_ISA_FEAT_WMMA12            (1ull << 8)  /* RDNA4 gfx12xx */
#define RK_ISA_FEAT_PDL               (1ull << 9)  /* CUDA Programmatic Dependent Launch */
#define RK_ISA_FEAT_METAL_TENSOR_UNIT (1ull << 10) /* Apple g17+ tensor units */
#define RK_ISA_FEAT_ASYNC_COPY        (1ull << 11) /* cp.async / TMA / async DMA */
#define RK_ISA_FEAT_WGMMA             (1ull << 12) /* Hopper sm_90a warp-group MMA */

/* Device runtime feature bits (RkDeviceCaps.runtime_flags) */
#define RK_DEV_FLAG_UNIFIED_MEMORY         (1ull << 0)
#define RK_DEV_FLAG_P2P_SAME_HOST          (1ull << 1)
#define RK_DEV_FLAG_METAL4_QUEUES          (1ull << 2)
#define RK_DEV_FLAG_ANE_AVAILABLE          (1ull << 3)
#define RK_DEV_FLAG_TENSOR_LAYOUT_VERIFIED (1ull << 4)
#define RK_DEV_FLAG_GRAPHS_SUPPORTED       (1ull << 5)
#define RK_DEV_FLAG_NVME_DIRECT            (1ull << 6)

typedef struct RkIsaCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backend_kind;    /* enum RkBackendKind */
    /* Numeric arch ID:
     *   CUDA:  sm version (e.g. 89, 90, 100, 103, 120, 121)
     *   HIP:   gfx decimal (e.g. 1100, 1103, 1200, 1201)
     *   Metal: Apple GPU generation (e.g. 16 for M4/g16, 17 for M5/g17)
     *   CPU:   0 */
    uint32_t arch_id;
    uint32_t arch_variant;    /* 1 = 'a'-suffix accelerated target (e.g. sm_90a/sm_121a), 0 = base */
    uint32_t wave_size;       /* 32 (CUDA/RDNA/Metal) or 64 (CDNA) */
    uint64_t feature_flags;   /* RK_ISA_FEAT_* bitmask */
} RkIsaCaps;

typedef struct RkDeviceCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_index;
    uint32_t sm_or_cu_count;      /* SMs (CUDA), CUs (HIP), GPU cores (Metal) */
    uint32_t os_major;            /* Host OS major version (e.g. macOS 15/26, Linux major) */
    uint32_t os_minor;
    uint64_t vram_bytes;          /* Dedicated VRAM or recommended working set */
    uint64_t uma_carveout_bytes;  /* Critical for UMA SKUs (e.g. 8 GiB handheld gfx1103) */
    uint64_t l2_bytes;            /* L2 / SLC cache size in bytes */
    uint64_t mem_bw_gbps_x10;     /* Measured or probed DRAM bandwidth * 10 (0 if unknown) */
    uint64_t runtime_flags;       /* RK_DEV_FLAG_* bitmask */
    char     device_name[64];     /* NUL-terminated descriptive name (for logs only, never branch) */
} RkDeviceCaps;

/* ------------------------------------------------------------------------- */
/* Multi-Rank Topology (composable TP x PP x EP product, not a union)        */
/* ------------------------------------------------------------------------- */
enum RkCommTransport {
    RK_COMM_NONE       = 0u,
    RK_COMM_PCIE_P2P   = 1u,
    RK_COMM_NVLINK     = 2u,
    RK_COMM_IPC        = 3u,
    RK_COMM_ROCE       = 4u,
    RK_COMM_ROCE_MULTI = 5u,
    RK_COMM_ROCE_RELAY = 6u
};

enum RkKvGroupMode {
    RK_KV_GROUP_EVEN_SHARD   = 0u, /* num_kv_heads divisible by tp_size */
    RK_KV_GROUP_REPLICATED   = 1u, /* full KV heads replicated per rank */
    RK_KV_GROUP_UNEVEN_SPLIT = 2u  /* e.g. TP=3 mapping {0}/{0,1}/{1} via kv_group_start/count */
};

typedef struct RkTopologyConfig {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t tp_size;
    uint32_t pp_size;
    uint32_t ep_size;
    uint32_t tp_rank;
    uint32_t pp_rank;
    uint32_t ep_rank;
    uint32_t world_size;
    uint32_t global_rank;
    uint32_t comm_transport;      /* enum RkCommTransport */
    uint32_t kv_group_mode;       /* enum RkKvGroupMode */
    uint32_t kv_group_start;      /* first global KV head group owned by this rank */
    uint32_t kv_group_count;      /* number of contiguous KV head groups owned by this rank */
    uint32_t rendezvous_port;     /* 0 if single-rank */
    uint32_t _pad0;
    const char *rendezvous_addr;  /* optional NUL-terminated addr/iface (@name resolved by caller) */
    const void *comm_ext;         /* optional core-defined collective bootstrap struct */
} RkTopologyConfig;

/* ------------------------------------------------------------------------- */
/* Model & Execution Descriptor                                              */
/* ------------------------------------------------------------------------- */
enum RkExecutionKind {
    RK_EXEC_CAUSAL_LM     = 0u,
    RK_EXEC_MULTIMODAL_LM = 1u,
    RK_EXEC_DIFFUSION     = 2u,
    RK_EXEC_AUDIO_ENCODER = 3u,
    RK_EXEC_TTS_CODEC     = 4u,
    RK_EXEC_DECISION_HEAD = 5u
};

enum RkWeightFormat {
    RK_FMT_UNKNOWN      = 0u,
    RK_FMT_BF16         = 1u,
    RK_FMT_FP16         = 2u,
    RK_FMT_FP8_BLOCK128 = 3u,
    RK_FMT_MXFP8        = 4u,
    RK_FMT_NVFP4        = 5u,
    RK_FMT_EXL3         = 6u,
    RK_FMT_AWQ          = 7u,
    RK_FMT_GGML         = 8u,
    RK_FMT_MIXED        = 9u,   /* heterogeneous per-layer precision map */
    RK_FMT_CUSTOM       = 255u
};

enum RkVisionPlacement {
    RK_VISION_NONE        = 0u,
    RK_VISION_REPLICATED  = 1u,
    RK_VISION_STAGE0      = 2u,
    RK_VISION_LAST_RANK   = 3u,
    RK_VISION_HOST_STAGED = 4u
};

/* Hybrid state topology bits (RkModelDesc.state_flags) */
#define RK_STATE_PAGED_KV         (1ull << 0)
#define RK_STATE_RECURRENT_SSM    (1ull << 1) /* GDN / Mamba / RWKV */
#define RK_STATE_RECURRENT_REPLAY (1ull << 2) /* supports ReplaySSM auto-snapshot + commit_batch */
#define RK_STATE_MLA_LATENT       (1ull << 3)
#define RK_STATE_CONV_RING        (1ull << 4)
#define RK_STATE_PLE_CONV         (1ull << 5)
#define RK_STATE_LOOPED_STEPS     (1ull << 6) /* execution_steps != physical_layers */

/* Core capability bits (RkModelDesc.core_cap_flags) */
#define RK_CORE_CAP_SLOT_COW         (1ull << 0)
#define RK_CORE_CAP_SLOT_SPILL       (1ull << 1)
#define RK_CORE_CAP_IN_MODEL_MTP     (1ull << 2) /* native MTP executed inside RK_STEP_DECODE | USE_MTP */
#define RK_CORE_CAP_EXT_DRAFTER      (1ull << 3) /* supports draft_* hooks */
#define RK_CORE_CAP_VISION_ENCODE    (1ull << 4)
#define RK_CORE_CAP_LOGITS_TOPK      (1ull << 5) /* supports RK_STEP_FLAG_RETURN_TOPK + out_row_lse */
#define RK_CORE_CAP_BATCHED_PREFILL  (1ull << 6)
#define RK_CORE_CAP_DETERMINISTIC    (1ull << 7)

typedef struct RkModelDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t execution_kind;      /* enum RkExecutionKind */
    uint32_t weight_format;       /* enum RkWeightFormat */
    uint32_t physical_layers;
    uint32_t execution_steps;     /* >= physical_layers for looped models */
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t kv_page_tokens;      /* page size for prefix-cache alignment (0 if unpaged) */
    uint32_t max_batch_slots;     /* max concurrent active slots supported by core */
    uint32_t max_draft_width;     /* max K verified per slot in VERIFY_REPLAY / USE_MTP */
    uint32_t vision_placement;    /* enum RkVisionPlacement */
    uint64_t state_flags;         /* RK_STATE_* bitmask */
    uint64_t core_cap_flags;      /* RK_CORE_CAP_* bitmask */
    uint64_t weights_bytes;       /* loaded device/resident weight footprint */
    uint64_t kv_pool_bytes;
    uint64_t recurrent_pool_bytes;
    uint64_t scratch_arena_bytes;
    char     model_id[64];        /* NUL-terminated canonical model identifier */
} RkModelDesc;

/* ------------------------------------------------------------------------- */
/* Core Creation & Weight Loading (cold path)                                */
/* ------------------------------------------------------------------------- */
typedef struct RkCore RkCore;
typedef struct RkDrafter RkDrafter;
typedef struct RkVisionSpan RkVisionSpan;

typedef struct RkCoreCreateParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_index;
    uint32_t max_batch_slots;     /* requested max slots (0 = core default) */
    uint32_t max_seq_len;         /* requested context limit (0 = model default) */
    uint32_t flags;               /* reserved, must be 0 in v1.0 */
    const RkTopologyConfig *topology; /* NULL for single-rank default */
    const char *core_options_json;    /* optional NUL-terminated JSON for core-specific tuning */
} RkCoreCreateParams;

typedef struct RkWeightLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t flags;               /* reserved, must be 0 in v1.0 */
    uint32_t _pad0;
    const char *model_dir;        /* NUL-terminated directory containing weights/config */
    const char *aux_dir;          /* optional auxiliary path (e.g. PLE shards or drafter dir) */
    const char *spill_dir;        /* optional NVMe spill directory (NULL = disabled) */
} RkWeightLoadParams;

/* ------------------------------------------------------------------------- */
/* Opaque Slot Statistics                                                    */
/* ------------------------------------------------------------------------- */
typedef struct RkSlotStats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t active_slots;
    uint32_t free_slots;
    uint32_t kv_pages_used;
    uint32_t kv_pages_total;
    uint32_t spilled_slots;
    uint32_t _pad0;
} RkSlotStats;

/* ------------------------------------------------------------------------- */
/* Hot-Path Batch Execution (step) — ZERO heap allocs on decode replay       */
/* ------------------------------------------------------------------------- */
enum RkStepMode {
    /* Ragged prompt/chunk prefill (1 or N distinct slots).
     * Compose RK_STEP_FLAG_PREFILL_NO_LOGITS on intermediate chunks to skip HC/LM-head.
     * Compose RK_STEP_FLAG_RETURN_TOPK (+ RK_STEP_FLAG_ALL_ROW_LOGITS) for prefill KL. */
    RK_STEP_PREFILL       = 0u,
    /* Standard decode (1 token/slot) or core-owned native MTP when RK_STEP_FLAG_USE_MTP
     * is set. Compose RK_STEP_FLAG_RETURN_TOPK for decode KL or host stochastic sampling. */
    RK_STEP_DECODE        = 1u,
    /* Read-only / auto-snapshotted speculative verify of caller-supplied
     * [anchor, d_0..d_{k-1}] tokens per slot (no per-slot slot_snapshot needed on hot path).
     * Writes ALL total_tokens target argmax tokens into out_tokens (and optional top-K
     * logits + out_row_lse when RK_STEP_FLAG_RETURN_TOPK is set). Caller follows with a
     * single batched slot_commit_batch() call (accepted_tokens[i] == 0 rolls back slot i). */
    RK_STEP_VERIFY_REPLAY = 2u
};

#define RK_STEP_FLAG_DETERMINISTIC      (1u << 0)
#define RK_STEP_FLAG_USE_MTP            (1u << 1) /* valid on RK_STEP_DECODE when CORE_CAP_IN_MODEL_MTP */
#define RK_STEP_FLAG_RETURN_TOPK        (1u << 2) /* populate out_top_ids, out_top_logits, out_row_lse */
#define RK_STEP_FLAG_CAPTURE_PHASE      (1u << 3) /* populate RkStepTelemetry.phases (CLI --profile) */
#define RK_STEP_FLAG_ALL_ROW_LOGITS     (1u << 4) /* on PREFILL+RETURN_TOPK: emit all total_tokens rows */
#define RK_STEP_FLAG_PREFILL_NO_LOGITS  (1u << 5) /* on intermediate PREFILL chunks: skip HC/LM-head */

typedef struct RkStepInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mode;                /* enum RkStepMode */
    uint32_t flags;               /* RK_STEP_FLAG_* */
    uint32_t num_slots;           /* number of slots in this batch */
    uint32_t total_tokens;        /* sum(row_counts[0..num_slots]) */
    uint32_t top_k;               /* requested top-K per logit row (0 unless RETURN_TOPK) */
    uint32_t _pad0;
    const uint32_t *slot_ids;     /* [num_slots] active slot handles */
    const uint32_t *pos_offsets;  /* [num_slots] starting sequence position for each slot */
    const uint32_t *row_counts;   /* [num_slots] tokens submitted for each slot (1 for decode, K+1 for verify) */
    const uint32_t *token_ids;    /* [total_tokens] flattened input token IDs */
    /* Optional multimodal spans (both NULL for text-only steps):
     * vision_span_counts[i] gives how many spans belong to slot i;
     * vision_spans is flattened with length sum(vision_span_counts[0..num_slots]). */
    const uint32_t *vision_span_counts;
    RkVisionSpan *const *vision_spans;
} RkStepInput;

typedef struct RkStepOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;      /* capacity of out_tokens (>= total_tokens for verify, >= num_slots*(M+1) for MTP) */
    uint32_t out_topk_rows_cap;   /* row capacity of out_top_ids/out_top_logits/out_row_lse */
    /* Output layout by mode:
     *   RK_STEP_PREFILL:       out_tokens[i] = greedy next token for slot i (untouched if PREFILL_NO_LOGITS).
     *   RK_STEP_DECODE (plain):out_tokens[i] = greedy next token for slot i.
     *   RK_STEP_DECODE|USE_MTP:compacted accepted+bonus tokens in out_tokens; out_accepted_counts[i]
     *                          gives emitted count for slot i (1..max_draft_width+1), starting at
     *                          prefix sum of out_accepted_counts[0..i].
     *   RK_STEP_VERIFY_REPLAY: ALL total_tokens target argmax tokens written 1:1 with token_ids
     *                          (out_accepted_counts unused; shell compares drafts & calls slot_commit_batch). */
    uint32_t *out_tokens;         /* caller-owned flat buffer */
    uint32_t *out_accepted_counts;/* [num_slots] caller-owned (required for DECODE|USE_MTP; NULL otherwise) */
    /* Optional top-K logits output (all three NULL unless RK_STEP_FLAG_RETURN_TOPK):
     *   out_top_ids:    [row * top_k + k] descending-logit token IDs
     *   out_top_logits: [row * top_k + k] descending RAW FP32 logits (not softmaxed)
     *   out_row_lse:    [row] FP32 log-sum-exp over the real vocabulary so
     *                   log_prob = (double)out_top_logits[row*top_k+k] - (double)out_row_lse[row]
     *                   is exact for Top-and-KLD (float64) and host seeded sampling. */
    uint32_t *out_top_ids;
    float    *out_top_logits;
    float    *out_row_lse;
} RkStepOutput;

/* ------------------------------------------------------------------------- */
/* Telemetry & Per-Phase Profiling Hook (caller-owned ring, zero allocs)     */
/* ------------------------------------------------------------------------- */
typedef struct RkPhaseSample {
    uint32_t phase_id;            /* core-defined stable ID */
    uint32_t launches;            /* GPU kernel launches in this phase */
    uint64_t duration_ns;         /* GPU or host duration in nanoseconds */
    char     name[24];            /* NUL-terminated short phase label */
} RkPhaseSample;

typedef struct RkStepTelemetry {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t graphs_replayed;     /* number of CUDA/HIP graphs or Metal CBs replayed */
    uint32_t total_launches;      /* total kernel launches inside this step */
    uint32_t kv_pages_used;
    uint32_t phases_cap;          /* capacity of caller-owned phases array */
    uint32_t phases_written;      /* written by core (only when RK_STEP_FLAG_CAPTURE_PHASE) */
    uint32_t _pad0;
    uint64_t core_host_ns;        /* wall-clock host overhead inside core */
    uint64_t gpu_step_ns;         /* measured GPU step duration (0 if not captured) */
    RkPhaseSample *phases;        /* caller-owned array [phases_cap], may be NULL */
} RkStepTelemetry;

/* ------------------------------------------------------------------------- */
/* Optional External Drafter Hooks (external speculative draft models)       */
/* ------------------------------------------------------------------------- */
#define RK_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB (1u << 0)
#define RK_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT     (1u << 1)
#define RK_DRAFTER_FLAG_EMITS_CONFIDENCES       (1u << 2)

typedef struct RkDraftLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;
    uint32_t flags;
    const char *drafter_dir;      /* NUL-terminated directory with drafter weights */
} RkDraftLoadParams;

typedef struct RkDrafterDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;     /* max K proposed per slot (e.g. 14 with Step-2 chaining) */
    uint32_t step1_width;         /* Step-1 draft block width (e.g. 7 before optional Step-2 chaining to max_draft_width) */
    uint32_t est_draft_us;        /* estimated single draft_propose() latency in us */
    uint32_t drafter_flags;       /* RK_DRAFTER_FLAG_* bitmask */
} RkDrafterDesc;

typedef struct RkDraftProposeInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t num_slots;
    uint32_t flags;
    const uint32_t *slot_ids;     /* [num_slots] */
    const uint32_t *pos_offsets;  /* [num_slots] current sequence position for each slot */
    const uint32_t *anchor_tokens;/* [num_slots] last committed token per slot */
    const uint32_t *target_widths;/* [num_slots] requested K per slot (from adaptive width controller) */
} RkDraftProposeInput;

typedef struct RkDraftProposeOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;
    uint32_t _pad0;
    uint32_t *out_draft_tokens;   /* flattened [sum(out_widths)] caller-owned */
    uint32_t *out_widths;         /* [num_slots] actual drafted K per slot */
    float    *out_confidences;    /* optional [sum(out_widths)] confidence values; may be NULL */
} RkDraftProposeOutput;

/* ------------------------------------------------------------------------- */
/* Optional Multimodal / Vision Pre-Encode Hook                              */
/* ------------------------------------------------------------------------- */
enum RkTensorDtype {
    RK_DTYPE_U8   = 0u,
    RK_DTYPE_FP16 = 1u,
    RK_DTYPE_BF16 = 2u,
    RK_DTYPE_FP32 = 3u
};

typedef struct RkVisionInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t dtype;               /* enum RkTensorDtype */
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t insert_token_pos;    /* token position in prompt where span embeds */
    uint32_t _pad0;
    uint64_t data_bytes;
    const void *data;             /* caller-owned pixel/patch bytes */
} RkVisionInput;

/* ------------------------------------------------------------------------- */
/* Core Vtable v1 — Single Entrypoint Exported by Every Core Library         */
/* ------------------------------------------------------------------------- */
typedef struct RkCoreVtableV1 {
    uint32_t struct_size;
    uint32_t abi_version;         /* must match RK_ABI_VERSION major; minor >= 0 */

    /* Discovery & Lifecycle (cold; core_last_error(NULL) uses thread-local error) */
    RkStatus (*probe_caps)(uint32_t device_index, RkIsaCaps *out_isa, RkDeviceCaps *out_dev);
    RkStatus (*core_create)(const RkCoreCreateParams *params, RkCore **out_core);
    RkStatus (*core_load_weights)(RkCore *core, const RkWeightLoadParams *params);
    RkStatus (*core_describe)(const RkCore *core, RkModelDesc *out_desc);
    RkStatus (*core_capabilities_json)(const RkCore *core, char *buf, size_t buf_cap, size_t *out_len);
    void     (*core_destroy)(RkCore *core);
    const char *(*core_last_error)(const RkCore *core);

    /* Explicit Opaque KV / Recurrent State Slot Operations */
    RkStatus (*slot_alloc)(RkCore *core, uint32_t *out_slot_id);
    RkStatus (*slot_free)(RkCore *core, uint32_t slot_id);
    RkStatus (*slot_reset)(RkCore *core, uint32_t slot_id);
    RkStatus (*slot_clone_cow)(RkCore *core, uint32_t src_slot_id, uint32_t prefix_tokens, uint32_t *out_dst_slot_id);
    RkStatus (*slot_snapshot)(RkCore *core, uint32_t slot_id);
    /* Batched commit after RK_STEP_VERIFY_REPLAY: accepted_tokens[i] == 0 rolls back
     * slot_ids[i] to its pre-verify snapshot; > 0 commits accepted_tokens[i] verified
     * tokens. Guaranteed consistent before draft_absorb / slot_clone_cow / step. */
    RkStatus (*slot_commit_batch)(RkCore *core, const uint32_t *slot_ids,
                                  const uint32_t *accepted_tokens, uint32_t num_slots);
    RkStatus (*slot_rollback)(RkCore *core, uint32_t slot_id);
    RkStatus (*slot_spill)(RkCore *core, uint32_t slot_id);
    RkStatus (*slot_restore)(RkCore *core, uint32_t slot_id);
    RkStatus (*slot_stats)(const RkCore *core, RkSlotStats *out_stats);

    /* Hot-Path Unified Batch Execution */
    RkStatus (*step)(RkCore *core, const RkStepInput *in, RkStepOutput *out, RkStepTelemetry *opt_tel);

    /* Optional External Drafter Hooks (all NULL if !(core_cap_flags & RK_CORE_CAP_EXT_DRAFTER)) */
    RkStatus (*draft_load)(RkCore *core, const RkDraftLoadParams *params,
                           RkDrafter **out_drafter, RkDrafterDesc *out_desc);
    void     (*draft_destroy)(RkCore *core, RkDrafter *drafter);
    RkStatus (*draft_reset_slot)(RkCore *core, RkDrafter *drafter, uint32_t slot_id);
    RkStatus (*draft_clone_slot)(RkCore *core, RkDrafter *drafter,
                                 uint32_t src_slot_id, uint32_t dst_slot_id, uint32_t prefix_tokens);
    /* Absorb target hidden-state taps into drafter slot ring buffer.
     * MUST be called both:
     *   (a) immediately post-PREFILL (before any other slot overwrites shared tap scratch),
     *       passing accepted_counts[i] == chunk_tokens (the exact row_counts[i] prefilled
     *       into slot_ids[i]) consistently across core and scheduler, and
     *   (b) immediately post-slot_commit_batch(), passing the same accepted_counts[0..num_slots]
     *       committed for each slot_ids[i]. */
    RkStatus (*draft_absorb)(RkCore *core, RkDrafter *drafter, const uint32_t *slot_ids,
                             const uint32_t *accepted_counts, uint32_t num_slots);
    RkStatus (*draft_propose)(RkCore *core, RkDrafter *drafter,
                              const RkDraftProposeInput *in, RkDraftProposeOutput *out);

    /* Optional Multimodal / Vision Hooks (all NULL if !(core_cap_flags & RK_CORE_CAP_VISION_ENCODE)) */
    RkStatus (*vision_encode)(RkCore *core, const RkVisionInput *in, RkVisionSpan **out_span);
    void     (*vision_span_free)(RkCore *core, RkVisionSpan *span);
} RkCoreVtableV1;

/* Dynamic/static export symbol every core implements */
const RkCoreVtableV1 *rk_core_export_v1(void);

/* ------------------------------------------------------------------------- */
/* Compile-Time ABI Layout Assertions (mirrored in crates/rk-abi)            */
/* ------------------------------------------------------------------------- */
RK_STATIC_ASSERT(sizeof(RkIsaCaps) == 32u, "RkIsaCaps size");
RK_STATIC_ASSERT(offsetof(RkIsaCaps, feature_flags) == 24u, "RkIsaCaps.feature_flags offset");
RK_STATIC_ASSERT(sizeof(RkDeviceCaps) == 128u, "RkDeviceCaps size");
RK_STATIC_ASSERT(offsetof(RkDeviceCaps, vram_bytes) == 24u, "RkDeviceCaps.vram_bytes offset");
RK_STATIC_ASSERT(offsetof(RkDeviceCaps, device_name) == 64u, "RkDeviceCaps.device_name offset");
RK_STATIC_ASSERT(sizeof(RkModelDesc) == 160u, "RkModelDesc size");
RK_STATIC_ASSERT(offsetof(RkModelDesc, state_flags) == 48u, "RkModelDesc.state_flags offset");
RK_STATIC_ASSERT(offsetof(RkModelDesc, model_id) == 96u, "RkModelDesc.model_id offset");
RK_STATIC_ASSERT(sizeof(RkSlotStats) == 32u, "RkSlotStats size");
RK_STATIC_ASSERT(sizeof(RkPhaseSample) == 40u, "RkPhaseSample size");
RK_STATIC_ASSERT(offsetof(RkPhaseSample, duration_ns) == 8u, "RkPhaseSample.duration_ns offset");
RK_STATIC_ASSERT(offsetof(RkPhaseSample, name) == 16u, "RkPhaseSample.name offset");
RK_STATIC_ASSERT(sizeof(RkDrafterDesc) == 24u, "RkDrafterDesc size");

#if UINTPTR_MAX == UINT64_MAX
RK_STATIC_ASSERT(sizeof(RkTopologyConfig) == 80u, "RkTopologyConfig size");
RK_STATIC_ASSERT(offsetof(RkTopologyConfig, kv_group_start) == 48u, "RkTopologyConfig.kv_group_start offset");
RK_STATIC_ASSERT(offsetof(RkTopologyConfig, rendezvous_addr) == 64u, "RkTopologyConfig.rendezvous_addr offset");
RK_STATIC_ASSERT(sizeof(RkCoreCreateParams) == 40u, "RkCoreCreateParams size");
RK_STATIC_ASSERT(offsetof(RkCoreCreateParams, topology) == 24u, "RkCoreCreateParams.topology offset");
RK_STATIC_ASSERT(sizeof(RkWeightLoadParams) == 40u, "RkWeightLoadParams size");
RK_STATIC_ASSERT(offsetof(RkWeightLoadParams, model_dir) == 16u, "RkWeightLoadParams.model_dir offset");
RK_STATIC_ASSERT(sizeof(RkStepInput) == 80u, "RkStepInput size");
RK_STATIC_ASSERT(offsetof(RkStepInput, slot_ids) == 32u, "RkStepInput.slot_ids offset");
RK_STATIC_ASSERT(offsetof(RkStepInput, vision_span_counts) == 64u, "RkStepInput.vision_span_counts offset");
RK_STATIC_ASSERT(sizeof(RkStepOutput) == 56u, "RkStepOutput size");
RK_STATIC_ASSERT(offsetof(RkStepOutput, out_tokens) == 16u, "RkStepOutput.out_tokens offset");
RK_STATIC_ASSERT(offsetof(RkStepOutput, out_row_lse) == 48u, "RkStepOutput.out_row_lse offset");
RK_STATIC_ASSERT(sizeof(RkStepTelemetry) == 56u, "RkStepTelemetry size");
RK_STATIC_ASSERT(offsetof(RkStepTelemetry, core_host_ns) == 32u, "RkStepTelemetry.core_host_ns offset");
RK_STATIC_ASSERT(offsetof(RkStepTelemetry, phases) == 48u, "RkStepTelemetry.phases offset");
RK_STATIC_ASSERT(sizeof(RkDraftLoadParams) == 24u, "RkDraftLoadParams size");
RK_STATIC_ASSERT(offsetof(RkDraftLoadParams, drafter_dir) == 16u, "RkDraftLoadParams.drafter_dir offset");
RK_STATIC_ASSERT(sizeof(RkDraftProposeInput) == 48u, "RkDraftProposeInput size");
RK_STATIC_ASSERT(offsetof(RkDraftProposeInput, pos_offsets) == 24u, "RkDraftProposeInput.pos_offsets offset");
RK_STATIC_ASSERT(sizeof(RkDraftProposeOutput) == 40u, "RkDraftProposeOutput size");
RK_STATIC_ASSERT(offsetof(RkDraftProposeOutput, out_draft_tokens) == 16u, "RkDraftProposeOutput.out_draft_tokens offset");
RK_STATIC_ASSERT(sizeof(RkVisionInput) == 48u, "RkVisionInput size");
RK_STATIC_ASSERT(offsetof(RkVisionInput, data_bytes) == 32u, "RkVisionInput.data_bytes offset");
RK_STATIC_ASSERT(offsetof(RkVisionInput, data) == 40u, "RkVisionInput.data offset");
RK_STATIC_ASSERT(sizeof(RkCoreVtableV1) == 216u, "RkCoreVtableV1 size");
RK_STATIC_ASSERT(offsetof(RkCoreVtableV1, probe_caps) == 8u, "RkCoreVtableV1.probe_caps offset");
RK_STATIC_ASSERT(offsetof(RkCoreVtableV1, slot_commit_batch) == 104u, "RkCoreVtableV1.slot_commit_batch offset");
RK_STATIC_ASSERT(offsetof(RkCoreVtableV1, step) == 144u, "RkCoreVtableV1.step offset");
RK_STATIC_ASSERT(offsetof(RkCoreVtableV1, draft_clone_slot) == 176u, "RkCoreVtableV1.draft_clone_slot offset");
RK_STATIC_ASSERT(offsetof(RkCoreVtableV1, vision_encode) == 200u, "RkCoreVtableV1.vision_encode offset");
#endif

#ifdef __cplusplus
}
#endif

#endif /* RECIPE_CORE_H */
