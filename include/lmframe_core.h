/*
 * lmframe_core.h — LmFrame v1 C11 Model Core ABI
 *
 * Design invariants:
 *   - Zero external dependencies (standard C11 stddef.h / stdint.h only).
 *   - Coarse-grained step boundary: host calls step() once per batch step.
 *   - Zero heap allocations required inside hot-path step() / draft_*().
 *   - Backend-agnostic across CPU_MOCK, CUDA, HIP, and METAL from day 1.
 *   - Threading contract: LmfCore* and LmfDrafter* are !Sync and strictly
 *     non-reentrant. core_create, core_load_weights, slot_*, step, draft_*,
 *     and core_destroy MUST be called on the dedicated engine thread.
 *     The shell snapshots core_describe() and core_capabilities_json() once
 *     at startup before serving concurrent HTTP traffic.
 *   - Error string contract: core_last_error(core) returns a NUL-terminated
 *     UTF-8 string and NEVER returns NULL (returns "" if no error). When
 *     core == NULL, it returns the calling thread's last error from
 *     probe_caps() or a failed core_create(). Returned pointers stay valid
 *     until the next ABI call on that core/thread or core_destroy(core).
 *   - Execution scope (v1.0): LmfCoreVtableV1.step drives LMF_EXEC_CAUSAL_LM,
 *     LMF_EXEC_MULTIMODAL_LM, and LMF_EXEC_DECISION_HEAD. Non-LLM kinds
 *     (DIFFUSION, AUDIO_ENCODER, TTS_CODEC) are discoverable via LmfModelDesc
 *     in v1.0 and attach dedicated extension vtables in v1.x/v2.
 */
#ifndef LMFRAME_CORE_H
#define LMFRAME_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__cplusplus)
#define LMF_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define LMF_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define LMF_STATIC_ASSERT(cond, msg)
#endif

#define LMF_ABI_VERSION_MAJOR 1u
#define LMF_ABI_VERSION_MINOR 0u
#define LMF_ABI_VERSION ((LMF_ABI_VERSION_MAJOR << 16u) | LMF_ABI_VERSION_MINOR)

#define LMF_INVALID_SLOT_ID UINT32_MAX

/* ------------------------------------------------------------------------- */
/* Status codes (stored as int32_t LmfStatus)                                 */
/* ------------------------------------------------------------------------- */
typedef int32_t LmfStatus;

enum LmfStatusCode {
    LMF_OK                       = 0,
    LMF_ERR_INVALID_ARG          = -1,
    LMF_ERR_ABI_MISMATCH         = -2,
    LMF_ERR_OUT_OF_MEMORY        = -3,
    LMF_ERR_NO_FREE_SLOTS        = -4,
    LMF_ERR_INVALID_SLOT         = -5,
    LMF_ERR_UNSUPPORTED          = -6,
    LMF_ERR_IO                   = -7,
    LMF_ERR_BACKEND              = -8,
    LMF_ERR_WEIGHTS              = -9,
    LMF_ERR_STATE_NOT_REPLAYABLE = -10,
    LMF_ERR_BUFFER_TOO_SMALL     = -11,
    LMF_ERR_INTERNAL             = -12
};

/* ------------------------------------------------------------------------- */
/* Backend, ISA, and Device Capabilities (split ISA vs runtime SKU/probe)    */
/* ------------------------------------------------------------------------- */
enum LmfBackendKind {
    LMF_BACKEND_CPU_MOCK = 0u,
    LMF_BACKEND_CUDA     = 1u,
    LMF_BACKEND_HIP      = 2u,
    LMF_BACKEND_METAL    = 3u
};

/* ISA feature bits (LmfIsaCaps.feature_flags) */
#define LMF_ISA_FEAT_FP16_MMA          (1ull << 0)
#define LMF_ISA_FEAT_BF16_MMA          (1ull << 1)
#define LMF_ISA_FEAT_FP8_MMA           (1ull << 2)
#define LMF_ISA_FEAT_MXFP8             (1ull << 3)
#define LMF_ISA_FEAT_FP4_MMA           (1ull << 4)  /* independent: sm_100/103/120/121 */
#define LMF_ISA_FEAT_INT8_WMMA         (1ull << 5)
#define LMF_ISA_FEAT_TCGEN05           (1ull << 6)  /* strictly sm_100/sm_103 (NOT sm_120/121) */
#define LMF_ISA_FEAT_WMMA11            (1ull << 7)  /* RDNA3 gfx11xx */
#define LMF_ISA_FEAT_WMMA12            (1ull << 8)  /* RDNA4 gfx12xx */
#define LMF_ISA_FEAT_PDL               (1ull << 9)  /* CUDA Programmatic Dependent Launch */
#define LMF_ISA_FEAT_METAL_TENSOR_UNIT (1ull << 10) /* Apple g17+ tensor units */
#define LMF_ISA_FEAT_ASYNC_COPY        (1ull << 11) /* cp.async / TMA / async DMA */
#define LMF_ISA_FEAT_WGMMA             (1ull << 12) /* Hopper sm_90a warp-group MMA */

/* Device runtime feature bits (LmfDeviceCaps.runtime_flags) */
#define LMF_DEV_FLAG_UNIFIED_MEMORY         (1ull << 0)
#define LMF_DEV_FLAG_P2P_SAME_HOST          (1ull << 1)
#define LMF_DEV_FLAG_METAL4_QUEUES          (1ull << 2)
#define LMF_DEV_FLAG_ANE_AVAILABLE          (1ull << 3)
#define LMF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED (1ull << 4)
#define LMF_DEV_FLAG_GRAPHS_SUPPORTED       (1ull << 5)
#define LMF_DEV_FLAG_NVME_DIRECT            (1ull << 6)

typedef struct LmfIsaCaps {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t backend_kind;    /* enum LmfBackendKind */
    /* Numeric arch ID:
     *   CUDA:  sm version (e.g. 89, 90, 100, 103, 120, 121)
     *   HIP:   gfx decimal (e.g. 1100, 1103, 1200, 1201)
     *   Metal: Apple GPU generation (e.g. 16 for M4/g16, 17 for M5/g17)
     *   CPU:   0 */
    uint32_t arch_id;
    uint32_t arch_variant;    /* 1 = 'a'-suffix accelerated target (e.g. sm_90a/sm_121a), 0 = base */
    uint32_t wave_size;       /* 32 (CUDA/RDNA/Metal) or 64 (CDNA) */
    uint64_t feature_flags;   /* LMF_ISA_FEAT_* bitmask */
} LmfIsaCaps;

typedef struct LmfDeviceCaps {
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
    uint64_t runtime_flags;       /* LMF_DEV_FLAG_* bitmask */
    char     device_name[64];     /* NUL-terminated descriptive name (for logs only, never branch) */
} LmfDeviceCaps;

/* ------------------------------------------------------------------------- */
/* Multi-Rank Topology (composable TP x PP x EP product, not a union)        */
/* ------------------------------------------------------------------------- */
enum LmfCommTransport {
    LMF_COMM_NONE       = 0u,
    LMF_COMM_PCIE_P2P   = 1u,
    LMF_COMM_NVLINK     = 2u,
    LMF_COMM_IPC        = 3u,
    LMF_COMM_ROCE       = 4u,
    LMF_COMM_ROCE_MULTI = 5u,
    LMF_COMM_ROCE_RELAY = 6u
};

enum LmfKvGroupMode {
    LMF_KV_GROUP_EVEN_SHARD   = 0u, /* num_kv_heads divisible by tp_size */
    LMF_KV_GROUP_REPLICATED   = 1u, /* full KV heads replicated per rank */
    LMF_KV_GROUP_UNEVEN_SPLIT = 2u  /* e.g. TP=3 mapping {0}/{0,1}/{1} via kv_group_start/count */
};

typedef struct LmfTopologyConfig {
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
    uint32_t comm_transport;      /* enum LmfCommTransport */
    uint32_t kv_group_mode;       /* enum LmfKvGroupMode */
    uint32_t kv_group_start;      /* first global KV head group owned by this rank */
    uint32_t kv_group_count;      /* number of contiguous KV head groups owned by this rank */
    uint32_t rendezvous_port;     /* 0 if single-rank */
    uint32_t _pad0;
    const char *rendezvous_addr;  /* optional NUL-terminated addr/iface (@name resolved by caller) */
    const void *comm_ext;         /* optional core-defined collective bootstrap struct */
} LmfTopologyConfig;

/* ------------------------------------------------------------------------- */
/* Model & Execution Descriptor                                              */
/* ------------------------------------------------------------------------- */
enum LmfExecutionKind {
    LMF_EXEC_CAUSAL_LM     = 0u,
    LMF_EXEC_MULTIMODAL_LM = 1u,
    LMF_EXEC_DIFFUSION     = 2u,
    LMF_EXEC_AUDIO_ENCODER = 3u,
    LMF_EXEC_TTS_CODEC     = 4u,
    LMF_EXEC_DECISION_HEAD = 5u
};

enum LmfWeightFormat {
    LMF_FMT_UNKNOWN      = 0u,
    LMF_FMT_BF16         = 1u,
    LMF_FMT_FP16         = 2u,
    LMF_FMT_FP8_BLOCK128 = 3u,
    LMF_FMT_MXFP8        = 4u,
    LMF_FMT_NVFP4        = 5u,
    LMF_FMT_EXL3         = 6u,
    LMF_FMT_AWQ          = 7u,
    LMF_FMT_GGML         = 8u,
    LMF_FMT_MIXED        = 9u,   /* heterogeneous per-layer precision map */
    LMF_FMT_CUSTOM       = 255u
};

enum LmfVisionPlacement {
    LMF_VISION_NONE        = 0u,
    LMF_VISION_REPLICATED  = 1u,
    LMF_VISION_STAGE0      = 2u,
    LMF_VISION_LAST_RANK   = 3u,
    LMF_VISION_HOST_STAGED = 4u
};

/* Hybrid state topology bits (LmfModelDesc.state_flags) */
#define LMF_STATE_PAGED_KV         (1ull << 0)
#define LMF_STATE_RECURRENT_SSM    (1ull << 1) /* GDN / Mamba / RWKV */
#define LMF_STATE_RECURRENT_REPLAY (1ull << 2) /* supports ReplaySSM auto-snapshot + commit_batch */
#define LMF_STATE_MLA_LATENT       (1ull << 3)
#define LMF_STATE_CONV_RING        (1ull << 4)
#define LMF_STATE_PLE_CONV         (1ull << 5)
#define LMF_STATE_LOOPED_STEPS     (1ull << 6) /* execution_steps != physical_layers */

/* Core capability bits (LmfModelDesc.core_cap_flags) */
#define LMF_CORE_CAP_SLOT_COW         (1ull << 0)
#define LMF_CORE_CAP_SLOT_SPILL       (1ull << 1)
#define LMF_CORE_CAP_IN_MODEL_MTP     (1ull << 2) /* native MTP executed inside LMF_STEP_DECODE | USE_MTP */
#define LMF_CORE_CAP_EXT_DRAFTER      (1ull << 3) /* supports draft_* hooks */
#define LMF_CORE_CAP_VISION_ENCODE    (1ull << 4)
#define LMF_CORE_CAP_LOGITS_TOPK      (1ull << 5) /* supports LMF_STEP_FLAG_RETURN_TOPK + out_row_lse */
#define LMF_CORE_CAP_BATCHED_PREFILL  (1ull << 6)
#define LMF_CORE_CAP_DETERMINISTIC    (1ull << 7)

typedef struct LmfModelDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t execution_kind;      /* enum LmfExecutionKind */
    uint32_t weight_format;       /* enum LmfWeightFormat */
    uint32_t physical_layers;
    uint32_t execution_steps;     /* >= physical_layers for looped models */
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t kv_page_tokens;      /* page size for prefix-cache alignment (0 if unpaged) */
    uint32_t max_batch_slots;     /* max concurrent active slots supported by core */
    uint32_t max_draft_width;     /* max K verified per slot in VERIFY_REPLAY / USE_MTP */
    uint32_t vision_placement;    /* enum LmfVisionPlacement */
    uint64_t state_flags;         /* LMF_STATE_* bitmask */
    uint64_t core_cap_flags;      /* LMF_CORE_CAP_* bitmask */
    uint64_t weights_bytes;       /* loaded device/resident weight footprint */
    uint64_t kv_pool_bytes;
    uint64_t recurrent_pool_bytes;
    uint64_t scratch_arena_bytes;
    char     model_id[64];        /* NUL-terminated canonical model identifier */
} LmfModelDesc;

/* ------------------------------------------------------------------------- */
/* Core Creation & Weight Loading (cold path)                                */
/* ------------------------------------------------------------------------- */
typedef struct LmfCore LmfCore;
typedef struct LmfDrafter LmfDrafter;
typedef struct LmfVisionSpan LmfVisionSpan;

typedef struct LmfCoreCreateParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t device_index;
    uint32_t max_batch_slots;     /* requested max slots (0 = core default) */
    uint32_t max_seq_len;         /* requested context limit (0 = model default) */
    uint32_t flags;               /* reserved, must be 0 in v1.0 */
    const LmfTopologyConfig *topology; /* NULL for single-rank default */
    const char *core_options_json;    /* optional NUL-terminated JSON for core-specific tuning */
} LmfCoreCreateParams;

typedef struct LmfWeightLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t flags;               /* reserved, must be 0 in v1.0 */
    uint32_t _pad0;
    const char *model_dir;        /* NUL-terminated directory containing weights/config */
    const char *aux_dir;          /* optional auxiliary path (e.g. PLE shards or drafter dir) */
    const char *spill_dir;        /* optional NVMe spill directory (NULL = disabled) */
} LmfWeightLoadParams;

/* ------------------------------------------------------------------------- */
/* Opaque Slot Statistics                                                    */
/* ------------------------------------------------------------------------- */
typedef struct LmfSlotStats {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t active_slots;
    uint32_t free_slots;
    uint32_t kv_pages_used;
    uint32_t kv_pages_total;
    uint32_t spilled_slots;
    uint32_t _pad0;
} LmfSlotStats;

/* ------------------------------------------------------------------------- */
/* Hot-Path Batch Execution (step) — ZERO heap allocs on decode replay       */
/* ------------------------------------------------------------------------- */
enum LmfStepMode {
    /* Ragged prompt/chunk prefill (1 or N distinct slots).
     * Compose LMF_STEP_FLAG_PREFILL_NO_LOGITS on intermediate chunks to skip HC/LM-head.
     * Compose LMF_STEP_FLAG_RETURN_TOPK (+ LMF_STEP_FLAG_ALL_ROW_LOGITS) for prefill KL. */
    LMF_STEP_PREFILL       = 0u,
    /* Standard decode (1 token/slot) or core-owned native MTP when LMF_STEP_FLAG_USE_MTP
     * is set. Compose LMF_STEP_FLAG_RETURN_TOPK for decode KL or host stochastic sampling. */
    LMF_STEP_DECODE        = 1u,
    /* Read-only / auto-snapshotted speculative verify of caller-supplied
     * [anchor, d_0..d_{k-1}] tokens per slot (no per-slot slot_snapshot needed on hot path).
     * Writes ALL total_tokens target argmax tokens into out_tokens (and optional top-K
     * logits + out_row_lse when LMF_STEP_FLAG_RETURN_TOPK is set). Caller follows with a
     * single batched slot_commit_batch() call (accepted_tokens[i] == 0 rolls back slot i). */
    LMF_STEP_VERIFY_REPLAY = 2u
};

#define LMF_STEP_FLAG_DETERMINISTIC      (1u << 0)
#define LMF_STEP_FLAG_USE_MTP            (1u << 1) /* valid on LMF_STEP_DECODE when CORE_CAP_IN_MODEL_MTP */
#define LMF_STEP_FLAG_RETURN_TOPK        (1u << 2) /* populate out_top_ids, out_top_logits, out_row_lse */
#define LMF_STEP_FLAG_CAPTURE_PHASE      (1u << 3) /* populate LmfStepTelemetry.phases (CLI --profile) */
#define LMF_STEP_FLAG_ALL_ROW_LOGITS     (1u << 4) /* on PREFILL+RETURN_TOPK: emit all total_tokens rows */
#define LMF_STEP_FLAG_PREFILL_NO_LOGITS  (1u << 5) /* on intermediate PREFILL chunks: skip HC/LM-head */

typedef struct LmfStepInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t mode;                /* enum LmfStepMode */
    uint32_t flags;               /* LMF_STEP_FLAG_* */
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
    LmfVisionSpan *const *vision_spans;
} LmfStepInput;

typedef struct LmfStepOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;      /* capacity of out_tokens (>= total_tokens for verify, >= num_slots*(M+1) for MTP) */
    uint32_t out_topk_rows_cap;   /* row capacity of out_top_ids/out_top_logits/out_row_lse */
    /* Output layout by mode:
     *   LMF_STEP_PREFILL:       out_tokens[i] = greedy next token for slot i (untouched if PREFILL_NO_LOGITS).
     *   LMF_STEP_DECODE (plain):out_tokens[i] = greedy next token for slot i.
     *   LMF_STEP_DECODE|USE_MTP:compacted accepted+bonus tokens in out_tokens; out_accepted_counts[i]
     *                          gives emitted count for slot i (1..max_draft_width+1), starting at
     *                          prefix sum of out_accepted_counts[0..i].
     *   LMF_STEP_VERIFY_REPLAY: ALL total_tokens target argmax tokens written 1:1 with token_ids
     *                          (out_accepted_counts unused; shell compares drafts & calls slot_commit_batch). */
    uint32_t *out_tokens;         /* caller-owned flat buffer */
    uint32_t *out_accepted_counts;/* [num_slots] caller-owned (required for DECODE|USE_MTP; NULL otherwise) */
    /* Optional top-K logits output (all three NULL unless LMF_STEP_FLAG_RETURN_TOPK):
     *   out_top_ids:    [row * top_k + k] descending-logit token IDs
     *   out_top_logits: [row * top_k + k] descending RAW FP32 logits (not softmaxed)
     *   out_row_lse:    [row] FP32 log-sum-exp over the real vocabulary so
     *                   log_prob = (double)out_top_logits[row*top_k+k] - (double)out_row_lse[row]
     *                   is exact for Top-and-KLD (float64) and host seeded sampling. */
    uint32_t *out_top_ids;
    float    *out_top_logits;
    float    *out_row_lse;
} LmfStepOutput;

/* ------------------------------------------------------------------------- */
/* Telemetry & Per-Phase Profiling Hook (caller-owned ring, zero allocs)     */
/* ------------------------------------------------------------------------- */
typedef struct LmfPhaseSample {
    uint32_t phase_id;            /* core-defined stable ID */
    uint32_t launches;            /* GPU kernel launches in this phase */
    uint64_t duration_ns;         /* GPU or host duration in nanoseconds */
    char     name[24];            /* NUL-terminated short phase label */
} LmfPhaseSample;

typedef struct LmfStepTelemetry {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t graphs_replayed;     /* number of CUDA/HIP graphs or Metal CBs replayed */
    uint32_t total_launches;      /* total kernel launches inside this step */
    uint32_t kv_pages_used;
    uint32_t phases_cap;          /* capacity of caller-owned phases array */
    uint32_t phases_written;      /* written by core (only when LMF_STEP_FLAG_CAPTURE_PHASE) */
    uint32_t _pad0;
    uint64_t core_host_ns;        /* wall-clock host overhead inside core */
    uint64_t gpu_step_ns;         /* measured GPU step duration (0 if not captured) */
    LmfPhaseSample *phases;        /* caller-owned array [phases_cap], may be NULL */
} LmfStepTelemetry;

/* ------------------------------------------------------------------------- */
/* Optional External Drafter Hooks (external speculative draft models)       */
/* ------------------------------------------------------------------------- */
#define LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB (1u << 0)
#define LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT     (1u << 1)
#define LMF_DRAFTER_FLAG_EMITS_CONFIDENCES       (1u << 2)

typedef struct LmfDraftLoadParams {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;
    uint32_t flags;
    const char *drafter_dir;      /* NUL-terminated directory with drafter weights */
} LmfDraftLoadParams;

typedef struct LmfDrafterDesc {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t max_draft_width;     /* max K proposed per slot (e.g. 14 with Step-2 chaining) */
    uint32_t step1_width;         /* Step-1 draft block width (e.g. 7 before optional Step-2 chaining to max_draft_width) */
    uint32_t est_draft_us;        /* estimated single draft_propose() latency in us */
    uint32_t drafter_flags;       /* LMF_DRAFTER_FLAG_* bitmask */
} LmfDrafterDesc;

typedef struct LmfDraftProposeInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t num_slots;
    uint32_t flags;
    const uint32_t *slot_ids;     /* [num_slots] */
    const uint32_t *pos_offsets;  /* [num_slots] current sequence position for each slot */
    const uint32_t *anchor_tokens;/* [num_slots] last committed token per slot */
    const uint32_t *target_widths;/* [num_slots] requested K per slot (from adaptive width controller) */
} LmfDraftProposeInput;

typedef struct LmfDraftProposeOutput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t out_tokens_cap;
    uint32_t _pad0;
    uint32_t *out_draft_tokens;   /* flattened [sum(out_widths)] caller-owned */
    uint32_t *out_widths;         /* [num_slots] actual drafted K per slot */
    float    *out_confidences;    /* optional [sum(out_widths)] confidence values; may be NULL */
} LmfDraftProposeOutput;

/* ------------------------------------------------------------------------- */
/* Optional Multimodal / Vision Pre-Encode Hook                              */
/* ------------------------------------------------------------------------- */
enum LmfTensorDtype {
    LMF_DTYPE_U8   = 0u,
    LMF_DTYPE_FP16 = 1u,
    LMF_DTYPE_BF16 = 2u,
    LMF_DTYPE_FP32 = 3u
};

typedef struct LmfVisionInput {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t dtype;               /* enum LmfTensorDtype */
    uint32_t width;
    uint32_t height;
    uint32_t channels;
    uint32_t insert_token_pos;    /* token position in prompt where span embeds */
    uint32_t _pad0;
    uint64_t data_bytes;
    const void *data;             /* caller-owned pixel/patch bytes */
} LmfVisionInput;

/* ------------------------------------------------------------------------- */
/* Core Vtable v1 — Single Entrypoint Exported by Every Core Library         */
/* ------------------------------------------------------------------------- */
typedef struct LmfCoreVtableV1 {
    uint32_t struct_size;
    uint32_t abi_version;         /* must match LMF_ABI_VERSION major; minor >= 0 */

    /* Discovery & Lifecycle (cold; core_last_error(NULL) uses thread-local error) */
    LmfStatus (*probe_caps)(uint32_t device_index, LmfIsaCaps *out_isa, LmfDeviceCaps *out_dev);
    LmfStatus (*core_create)(const LmfCoreCreateParams *params, LmfCore **out_core);
    LmfStatus (*core_load_weights)(LmfCore *core, const LmfWeightLoadParams *params);
    LmfStatus (*core_describe)(const LmfCore *core, LmfModelDesc *out_desc);
    LmfStatus (*core_capabilities_json)(const LmfCore *core, char *buf, size_t buf_cap, size_t *out_len);
    void     (*core_destroy)(LmfCore *core);
    const char *(*core_last_error)(const LmfCore *core);

    /* Explicit Opaque KV / Recurrent State Slot Operations */
    LmfStatus (*slot_alloc)(LmfCore *core, uint32_t *out_slot_id);
    LmfStatus (*slot_free)(LmfCore *core, uint32_t slot_id);
    LmfStatus (*slot_reset)(LmfCore *core, uint32_t slot_id);
    LmfStatus (*slot_clone_cow)(LmfCore *core, uint32_t src_slot_id, uint32_t prefix_tokens, uint32_t *out_dst_slot_id);
    LmfStatus (*slot_snapshot)(LmfCore *core, uint32_t slot_id);
    /* Batched commit after LMF_STEP_VERIFY_REPLAY: accepted_tokens[i] == 0 rolls back
     * slot_ids[i] to its pre-verify snapshot; > 0 commits accepted_tokens[i] verified
     * tokens. Guaranteed consistent before draft_absorb / slot_clone_cow / step. */
    LmfStatus (*slot_commit_batch)(LmfCore *core, const uint32_t *slot_ids,
                                  const uint32_t *accepted_tokens, uint32_t num_slots);
    LmfStatus (*slot_rollback)(LmfCore *core, uint32_t slot_id);
    LmfStatus (*slot_spill)(LmfCore *core, uint32_t slot_id);
    LmfStatus (*slot_restore)(LmfCore *core, uint32_t slot_id);
    LmfStatus (*slot_stats)(const LmfCore *core, LmfSlotStats *out_stats);

    /* Hot-Path Unified Batch Execution */
    LmfStatus (*step)(LmfCore *core, const LmfStepInput *in, LmfStepOutput *out, LmfStepTelemetry *opt_tel);

    /* Optional External Drafter Hooks (all NULL if !(core_cap_flags & LMF_CORE_CAP_EXT_DRAFTER)) */
    LmfStatus (*draft_load)(LmfCore *core, const LmfDraftLoadParams *params,
                           LmfDrafter **out_drafter, LmfDrafterDesc *out_desc);
    void     (*draft_destroy)(LmfCore *core, LmfDrafter *drafter);
    LmfStatus (*draft_reset_slot)(LmfCore *core, LmfDrafter *drafter, uint32_t slot_id);
    LmfStatus (*draft_clone_slot)(LmfCore *core, LmfDrafter *drafter,
                                 uint32_t src_slot_id, uint32_t dst_slot_id, uint32_t prefix_tokens);
    /* Absorb target hidden-state taps into drafter slot ring buffer.
     * MUST be called both:
     *   (a) immediately post-PREFILL (before any other slot overwrites shared tap scratch),
     *       passing accepted_counts[i] == chunk_tokens (the exact row_counts[i] prefilled
     *       into slot_ids[i]) consistently across core and scheduler, and
     *   (b) immediately post-slot_commit_batch(), passing the same accepted_counts[0..num_slots]
     *       committed for each slot_ids[i]. */
    LmfStatus (*draft_absorb)(LmfCore *core, LmfDrafter *drafter, const uint32_t *slot_ids,
                             const uint32_t *accepted_counts, uint32_t num_slots);
    LmfStatus (*draft_propose)(LmfCore *core, LmfDrafter *drafter,
                              const LmfDraftProposeInput *in, LmfDraftProposeOutput *out);

    /* Optional Multimodal / Vision Hooks (all NULL if !(core_cap_flags & LMF_CORE_CAP_VISION_ENCODE)) */
    LmfStatus (*vision_encode)(LmfCore *core, const LmfVisionInput *in, LmfVisionSpan **out_span);
    void     (*vision_span_free)(LmfCore *core, LmfVisionSpan *span);
} LmfCoreVtableV1;

/* Dynamic/static export symbol every core implements */
const LmfCoreVtableV1 *lmf_core_export_v1(void);

/* ------------------------------------------------------------------------- */
/* Compile-Time ABI Layout Assertions (mirrored in crates/rk-abi)            */
/* ------------------------------------------------------------------------- */
LMF_STATIC_ASSERT(sizeof(LmfIsaCaps) == 32u, "LmfIsaCaps size");
LMF_STATIC_ASSERT(offsetof(LmfIsaCaps, feature_flags) == 24u, "LmfIsaCaps.feature_flags offset");
LMF_STATIC_ASSERT(sizeof(LmfDeviceCaps) == 128u, "LmfDeviceCaps size");
LMF_STATIC_ASSERT(offsetof(LmfDeviceCaps, vram_bytes) == 24u, "LmfDeviceCaps.vram_bytes offset");
LMF_STATIC_ASSERT(offsetof(LmfDeviceCaps, device_name) == 64u, "LmfDeviceCaps.device_name offset");
LMF_STATIC_ASSERT(sizeof(LmfModelDesc) == 160u, "LmfModelDesc size");
LMF_STATIC_ASSERT(offsetof(LmfModelDesc, state_flags) == 48u, "LmfModelDesc.state_flags offset");
LMF_STATIC_ASSERT(offsetof(LmfModelDesc, model_id) == 96u, "LmfModelDesc.model_id offset");
LMF_STATIC_ASSERT(sizeof(LmfSlotStats) == 32u, "LmfSlotStats size");
LMF_STATIC_ASSERT(sizeof(LmfPhaseSample) == 40u, "LmfPhaseSample size");
LMF_STATIC_ASSERT(offsetof(LmfPhaseSample, duration_ns) == 8u, "LmfPhaseSample.duration_ns offset");
LMF_STATIC_ASSERT(offsetof(LmfPhaseSample, name) == 16u, "LmfPhaseSample.name offset");
LMF_STATIC_ASSERT(sizeof(LmfDrafterDesc) == 24u, "LmfDrafterDesc size");

#if UINTPTR_MAX == UINT64_MAX
LMF_STATIC_ASSERT(sizeof(LmfTopologyConfig) == 80u, "LmfTopologyConfig size");
LMF_STATIC_ASSERT(offsetof(LmfTopologyConfig, kv_group_start) == 48u, "LmfTopologyConfig.kv_group_start offset");
LMF_STATIC_ASSERT(offsetof(LmfTopologyConfig, rendezvous_addr) == 64u, "LmfTopologyConfig.rendezvous_addr offset");
LMF_STATIC_ASSERT(sizeof(LmfCoreCreateParams) == 40u, "LmfCoreCreateParams size");
LMF_STATIC_ASSERT(offsetof(LmfCoreCreateParams, topology) == 24u, "LmfCoreCreateParams.topology offset");
LMF_STATIC_ASSERT(sizeof(LmfWeightLoadParams) == 40u, "LmfWeightLoadParams size");
LMF_STATIC_ASSERT(offsetof(LmfWeightLoadParams, model_dir) == 16u, "LmfWeightLoadParams.model_dir offset");
LMF_STATIC_ASSERT(sizeof(LmfStepInput) == 80u, "LmfStepInput size");
LMF_STATIC_ASSERT(offsetof(LmfStepInput, slot_ids) == 32u, "LmfStepInput.slot_ids offset");
LMF_STATIC_ASSERT(offsetof(LmfStepInput, vision_span_counts) == 64u, "LmfStepInput.vision_span_counts offset");
LMF_STATIC_ASSERT(sizeof(LmfStepOutput) == 56u, "LmfStepOutput size");
LMF_STATIC_ASSERT(offsetof(LmfStepOutput, out_tokens) == 16u, "LmfStepOutput.out_tokens offset");
LMF_STATIC_ASSERT(offsetof(LmfStepOutput, out_row_lse) == 48u, "LmfStepOutput.out_row_lse offset");
LMF_STATIC_ASSERT(sizeof(LmfStepTelemetry) == 56u, "LmfStepTelemetry size");
LMF_STATIC_ASSERT(offsetof(LmfStepTelemetry, core_host_ns) == 32u, "LmfStepTelemetry.core_host_ns offset");
LMF_STATIC_ASSERT(offsetof(LmfStepTelemetry, phases) == 48u, "LmfStepTelemetry.phases offset");
LMF_STATIC_ASSERT(sizeof(LmfDraftLoadParams) == 24u, "LmfDraftLoadParams size");
LMF_STATIC_ASSERT(offsetof(LmfDraftLoadParams, drafter_dir) == 16u, "LmfDraftLoadParams.drafter_dir offset");
LMF_STATIC_ASSERT(sizeof(LmfDraftProposeInput) == 48u, "LmfDraftProposeInput size");
LMF_STATIC_ASSERT(offsetof(LmfDraftProposeInput, pos_offsets) == 24u, "LmfDraftProposeInput.pos_offsets offset");
LMF_STATIC_ASSERT(sizeof(LmfDraftProposeOutput) == 40u, "LmfDraftProposeOutput size");
LMF_STATIC_ASSERT(offsetof(LmfDraftProposeOutput, out_draft_tokens) == 16u, "LmfDraftProposeOutput.out_draft_tokens offset");
LMF_STATIC_ASSERT(sizeof(LmfVisionInput) == 48u, "LmfVisionInput size");
LMF_STATIC_ASSERT(offsetof(LmfVisionInput, data_bytes) == 32u, "LmfVisionInput.data_bytes offset");
LMF_STATIC_ASSERT(offsetof(LmfVisionInput, data) == 40u, "LmfVisionInput.data offset");
LMF_STATIC_ASSERT(sizeof(LmfCoreVtableV1) == 216u, "LmfCoreVtableV1 size");
LMF_STATIC_ASSERT(offsetof(LmfCoreVtableV1, probe_caps) == 8u, "LmfCoreVtableV1.probe_caps offset");
LMF_STATIC_ASSERT(offsetof(LmfCoreVtableV1, slot_commit_batch) == 104u, "LmfCoreVtableV1.slot_commit_batch offset");
LMF_STATIC_ASSERT(offsetof(LmfCoreVtableV1, step) == 144u, "LmfCoreVtableV1.step offset");
LMF_STATIC_ASSERT(offsetof(LmfCoreVtableV1, draft_clone_slot) == 176u, "LmfCoreVtableV1.draft_clone_slot offset");
LMF_STATIC_ASSERT(offsetof(LmfCoreVtableV1, vision_encode) == 200u, "LmfCoreVtableV1.vision_encode offset");
#endif

#ifdef __cplusplus
}
#endif

#endif /* LMFRAME_CORE_H */
