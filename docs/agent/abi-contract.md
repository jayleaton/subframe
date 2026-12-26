# LmFrame C11 Model Core ABI v1.0 Contract

Source of truth: [`include/lmframe_core.h`](../../include/lmframe_core.h) (mirrored in [`crates/rk-abi/`](../../crates/rk-abi/src/lib.rs)).

## 1. Entrypoint & Versioning

Every model core library exports exactly one C symbol:

```c
const LmfCoreVtableV1 *lmf_core_export_v1(void);
```

- `LMF_ABI_VERSION_MAJOR = 1u`, `LMF_ABI_VERSION_MINOR = 0u`, `LMF_ABI_VERSION = (1u << 16u) | 0u` (`0x00010000`).
- Returned pointer must be non-NULL and valid for the lifetime of the loaded library.
- `vtable->struct_size >= sizeof(LmfCoreVtableV1)` (`216` bytes on 64-bit).
- `(vtable->abi_version >> 16u) == LMF_ABI_VERSION_MAJOR`.
- Every versioned struct (`LmfIsaCaps`, `LmfDeviceCaps`, `LmfTopologyConfig`, `LmfModelDesc`, `LmfCoreCreateParams`, `LmfWeightLoadParams`, `LmfSlotStats`, `LmfStepInput`, `LmfStepOutput`, `LmfStepTelemetry`, `LmfDraftLoadParams`, `LmfDrafterDesc`, `LmfDraftProposeInput`, `LmfDraftProposeOutput`, `LmfVisionInput`, `LmfCoreVtableV1`) begins with `{ uint32_t struct_size; uint32_t abi_version; }`. Cores must validate `struct_size` and major version on inputs and populate both on outputs.

## 2. Core Invariants

1. **Zero external dependencies**: header requires only `<stddef.h>` and `<stdint.h>`.
2. **Coarse-grained step boundary**: shell calls `step()` once per batch step; core owns all forward-pass kernels, KV/recurrent storage, and graph capture.
3. **Zero hot-path heap allocations**: `step()`, `slot_commit_batch()`, `draft_absorb()`, and `draft_propose()` must not require heap allocations in steady state.
4. **Threading (`!Send + !Sync`, non-reentrant)**: `core_create`, `core_load_weights`, `slot_*`, `step`, `draft_*`, `vision_*`, and `core_destroy` are called strictly on the shell's dedicated engine thread. The shell snapshots `probe_caps()`, `core_describe()`, and `core_capabilities_json()` once at startup before serving HTTP traffic.
5. **Error string contract**: `core_last_error(core)` returns a NUL-terminated UTF-8 string and **never returns NULL** (return `""` when no error). When `core == NULL`, return the calling thread's last error from `probe_caps()` or a failed `core_create()`. Returned pointers remain valid until the next ABI call on that core/thread or `core_destroy(core)`.
6. **Explicit rejection of unsupported flags**: if a core does not advertise `LMF_CORE_CAP_LOGITS_TOPK`, `step()` with `LMF_STEP_FLAG_RETURN_TOPK` **must** return `LMF_ERR_UNSUPPORTED`. Same for `LMF_CORE_CAP_IN_MODEL_MTP` + `LMF_STEP_FLAG_USE_MTP`. `lmf check-abi` enforces both.

## 3. Vtable Function Groups (`LmfCoreVtableV1`)

### Required Functions (18 — ALL must be non-NULL)

| Group | Function | Role |
| --- | --- | --- |
| **Lifecycle & Discovery (7)** | `probe_caps(device_index, out_isa, out_dev)` | Populate `LmfIsaCaps` and `LmfDeviceCaps` before core creation |
| | `core_create(params, out_core)` | Allocate core instance; honor `device_index`, `max_batch_slots`, `max_seq_len`, optional `topology`, optional `core_options_json` |
| | `core_load_weights(core, params)` | Load weights from `params->model_dir` (optional `aux_dir`, `spill_dir`) |
| | `core_describe(core, out_desc)` | Fill `LmfModelDesc` (`vocab_size > 0`, `max_batch_slots > 0`, `model_id` NUL-terminated) |
| | `core_capabilities_json(core, buf, buf_cap, out_len)` | Write valid JSON **object**; always set `*out_len = strlen(json)`; return `LMF_ERR_BUFFER_TOO_SMALL` if `buf == NULL \|\| buf_cap < len + 1` |
| | `core_destroy(core)` | Release all core resources (safe on `NULL`) |
| | `core_last_error(core)` | Thread-local error when `core == NULL`, else per-core error; never `NULL` |
| **Slot State (10)** | `slot_alloc(core, out_slot_id)` | Allocate an opaque slot ID (`!= LMF_INVALID_SLOT_ID`) or `LMF_ERR_NO_FREE_SLOTS` |
| | `slot_free(core, slot_id)` | Free slot and reset active count (`slot_stats().active_slots` must return to 0) |
| | `slot_reset(core, slot_id)` | Clear slot sequence/KV/recurrent state without freeing handle |
| | `slot_clone_cow(core, src, prefix_tokens, out_dst)` | Copy-on-write prefix clone (return `LMF_ERR_UNSUPPORTED` if `!LMF_CORE_CAP_SLOT_COW`) |
| | `slot_snapshot(core, slot_id)` | Save slot position/recurrent state for subsequent rollback |
| | `slot_commit_batch(core, slot_ids, accepted_tokens, num_slots)` | Commit post-verify accepted counts (`accepted_tokens[i] == 0` rolls back slot `i`) |
| | `slot_rollback(core, slot_id)` | Restore slot to last snapshot |
| | `slot_spill(core, slot_id)` / `slot_restore(core, slot_id)` | Tiered spill/restore (return `LMF_ERR_UNSUPPORTED` if `!LMF_CORE_CAP_SLOT_SPILL`) |
| | `slot_stats(core, out_stats)` | Report `active_slots`, `free_slots`, `kv_pages_used`, `kv_pages_total`, `spilled_slots` |
| **Hot Path (1)** | `step(core, in, out, opt_tel)` | Unified batch prefill / decode / verify-replay execution |

#### Slot State Edge Semantics

- **`slot_clone_cow(core, src, prefix_tokens, out_dst)`**: allocates and returns a new opaque slot handle in `*out_dst` (unlike `draft_clone_slot`, which copies into an existing `dst_slot_id`) with sequence length set to `prefix_tokens`. Must reject `prefix_tokens > src_seq_len` with `LMF_ERR_INVALID_ARG` (or `LMF_ERR_STATE_NOT_REPLAYABLE` for hybrid/recurrent cores that only support exact-prefix cloning), full slot table with `LMF_ERR_NO_FREE_SLOTS`, and unadvertised `LMF_CORE_CAP_SLOT_COW` with `LMF_ERR_UNSUPPORTED`.
- **`slot_commit_batch(core, slot_ids, accepted_tokens, num_slots)`**: `accepted_tokens[i]` is counted relative to the pre-`VERIFY_REPLAY` snapshot (`0` = full rollback to the snapshot; `1 + accepted_drafts` when the anchor token plus `accepted_drafts` verified drafts are retained).
- **`slot_snapshot` / `slot_rollback`**: `LMF_STEP_VERIFY_REPLAY` auto-snapshots each slot before verification; callers may also snapshot/rollback explicitly around speculative updates.

### Optional Hook Groups (All-or-Nothing)

`CoreLibrary` loader rejects partially populated groups with `IncompleteOptionalGroup`:

- **External Drafter (6 hooks)** — all non-NULL if `LMF_CORE_CAP_EXT_DRAFTER`, else all `NULL`:
  `draft_load`, `draft_destroy`, `draft_reset_slot`, `draft_clone_slot`, `draft_absorb`, `draft_propose`.
  `draft_absorb` is called both immediately post-`PREFILL` (`accepted_counts[i] == chunk_tokens`) and immediately post-`slot_commit_batch`.
- **Multimodal Vision (2 hooks)** — both non-NULL if `LMF_CORE_CAP_VISION_ENCODE`, else both `NULL`:
  `vision_encode`, `vision_span_free`.

## 4. `step()` Modes, Flags & Output Layout

| `in->mode` | Meaning | `out->out_tokens` Layout |
| --- | --- | --- |
| `LMF_STEP_PREFILL` (`0`) | Ragged prompt/chunk prefill (`row_counts[i] >= 1`) | `out_tokens[i]` = greedy next token for slot `i` (untouched if `LMF_STEP_FLAG_PREFILL_NO_LOGITS`) |
| `LMF_STEP_DECODE` (`1`) | 1 token/slot decode (or native MTP with `USE_MTP`) | Plain: `out_tokens[i]`. With `USE_MTP`: compacted accepted+bonus tokens; `out_accepted_counts[i]` in `1..max_draft_width+1` |
| `LMF_STEP_VERIFY_REPLAY` (`2`) | Auto-snapshotted verify of `[anchor, d_0..d_{k-1}]` (`row_counts[i] == k+1`) | ALL `total_tokens` target argmax tokens written 1:1 with `token_ids`; followed by `slot_commit_batch()` |

### `LMF_STEP_FLAG_RETURN_TOPK` Row Indexing & Ordering Invariants

| `in->mode` & Flags | `out->out_tokens` Layout | `out_top_ids` / `out_top_logits` / `out_row_lse` Rows |
| --- | --- | --- |
| `PREFILL` + `RETURN_TOPK` (without `ALL_ROW_LOGITS`) | `out_tokens[i]` = last-token argmax for slot `i` | `num_slots` rows indexed by slot `i` (last token of slot `i`; used for `temperature > 0` first-token sampling; skipped if `PREFILL_NO_LOGITS`) |
| `PREFILL` + `RETURN_TOPK \| ALL_ROW_LOGITS` | `out_tokens[i]` = last-token argmax for slot `i` (unless `PREFILL_NO_LOGITS`) | `total_tokens` rows flattened 1:1 with `token_ids[0..total_tokens]` (used by `lmf kl-eval --mode prefill`) |
| `DECODE` + `RETURN_TOPK` (plain, without `USE_MTP`) | `out_tokens[i]` = argmax for slot `i` | `num_slots` rows indexed by slot `i` |
| `VERIFY_REPLAY` + `RETURN_TOPK` | `out_tokens[0..total_tokens]` = target argmax 1:1 with `token_ids` | `total_tokens` rows flattened 1:1 with `token_ids[0..total_tokens]` |

**Ordering & exactness invariants:**
- Deterministic tie-breaking MUST sort candidates by `(logit desc, token_id asc)`.
- `out_top_ids[row * top_k + 0]` MUST equal the corresponding greedy `out_tokens` argmax for that row.
- `out_top_logits[row * top_k + j]` MUST be finite and non-increasing (`[j - 1] >= [j]`), and `out_row_lse[row]` MUST be finite full-vocab log-sum-exp (`>= out_top_logits[row * top_k + 0]`).

### `LmfStepInput.flags` Bitmask

- `LMF_STEP_FLAG_DETERMINISTIC` (`1 << 0`): deterministic tie-breaking / execution.
- `LMF_STEP_FLAG_USE_MTP` (`1 << 1`): native in-model MTP on `LMF_STEP_DECODE` (requires `LMF_CORE_CAP_IN_MODEL_MTP` and `out_accepted_counts != NULL`).
- `LMF_STEP_FLAG_RETURN_TOPK` (`1 << 2`): populate `out_top_ids[row*k+j]`, raw descending FP32 `out_top_logits[row*k+j]`, and full-vocab FP32 `out_row_lse[row]` so `log_prob = (double)out_top_logits[row*k+j] - (double)out_row_lse[row]` is exact for float64 Top-and-KLD and seeded sampling. Requires `LMF_CORE_CAP_LOGITS_TOPK`.
- `LMF_STEP_FLAG_CAPTURE_PHASE` (`1 << 3`): populate `opt_tel->phases[0..phases_cap]` and set `opt_tel->phases_written`.
- `LMF_STEP_FLAG_ALL_ROW_LOGITS` (`1 << 4`): with `PREFILL | RETURN_TOPK`, emit top-K + `row_lse` for all `total_tokens` rows (used by `lmf kl-eval --mode prefill`).
- `LMF_STEP_FLAG_PREFILL_NO_LOGITS` (`1 << 5`): skip LM-head on intermediate prefill chunks.

## 5. Status Codes (`LmfStatus` = `int32_t`)

| Code | Value | Meaning |
| --- | --- | --- |
| `LMF_OK` | `0` | Success |
| `LMF_ERR_INVALID_ARG` | `-1` | NULL pointer, bad `struct_size`, invalid count/range |
| `LMF_ERR_ABI_MISMATCH` | `-2` | Unsupported `abi_version` major |
| `LMF_ERR_OUT_OF_MEMORY` | `-3` | Host or device allocation failure |
| `LMF_ERR_NO_FREE_SLOTS` | `-4` | All batch slots occupied |
| `LMF_ERR_INVALID_SLOT` | `-5` | Unknown or out-of-range `slot_id` |
| `LMF_ERR_UNSUPPORTED` | `-6` | Optional capability/flag not implemented |
| `LMF_ERR_IO` | `-7` | Filesystem/network/device I/O failure |
| `LMF_ERR_BACKEND` | `-8` | GPU/driver/runtime backend error |
| `LMF_ERR_WEIGHTS` | `-9` | Missing/corrupt/incompatible weights |
| `LMF_ERR_STATE_NOT_REPLAYABLE` | `-10` | Recurrent state cannot be rolled back |
| `LMF_ERR_BUFFER_TOO_SMALL` | `-11` | Output buffer too small (e.g. `core_capabilities_json`) |
| `LMF_ERR_INTERNAL` | `-12` | Unexpected internal error |

## 6. Exact 64-Bit Struct Sizes & Key Offsets (LP64)

Verified by compile-time `LMF_STATIC_ASSERT` in `include/lmframe_core.h` and mirrored in `crates/rk-abi`:

| Struct | `sizeof` | Checked Field Offsets |
| --- | --- | --- |
| `LmfIsaCaps` | `32` | `feature_flags @ 24` |
| `LmfDeviceCaps` | `128` | `vram_bytes @ 24`, `device_name @ 64` |
| `LmfTopologyConfig` | `80` | `kv_group_start @ 48`, `rendezvous_addr @ 64` |
| `LmfModelDesc` | `160` | `state_flags @ 48`, `model_id @ 96` |
| `LmfCoreCreateParams` | `40` | `topology @ 24` |
| `LmfWeightLoadParams` | `40` | `model_dir @ 16` |
| `LmfSlotStats` | `32` | `active_slots @ 8`, `_pad0 @ 28` |
| `LmfStepInput` | `80` | `slot_ids @ 32`, `vision_span_counts @ 64` |
| `LmfStepOutput` | `56` | `out_tokens @ 16`, `out_row_lse @ 48` |
| `LmfPhaseSample` | `40` | `duration_ns @ 8`, `name @ 16` |
| `LmfStepTelemetry` | `56` | `core_host_ns @ 32`, `phases @ 48` |
| `LmfDraftLoadParams` | `24` | `drafter_dir @ 16` |
| `LmfDrafterDesc` | `24` | `drafter_flags @ 20` |
| `LmfDraftProposeInput` | `48` | `pos_offsets @ 24` |
| `LmfDraftProposeOutput` | `40` | `out_draft_tokens @ 16` |
| `LmfVisionInput` | `48` | `data_bytes @ 32`, `data @ 40` |
| `LmfCoreVtableV1` | `216` | `probe_caps @ 8`, `slot_commit_batch @ 104`, `step @ 144`, `draft_clone_slot @ 176`, `vision_encode @ 200` |

## 7. Key Enum & Bitmask Quick Reference

- **`LmfBackendKind`**: `LMF_BACKEND_CPU_MOCK=0`, `LMF_BACKEND_CUDA=1`, `LMF_BACKEND_HIP=2`, `LMF_BACKEND_METAL=3`.
- **`LmfExecutionKind`**: `CAUSAL_LM=0`, `MULTIMODAL_LM=1`, `DIFFUSION=2`, `AUDIO_ENCODER=3`, `TTS_CODEC=4`, `DECISION_HEAD=5` (v1.0 `step()` drives `0`, `1`, `5`).
- **`LmfWeightFormat`**: `UNKNOWN=0`, `BF16=1`, `FP16=2`, `FP8_BLOCK128=3`, `MXFP8=4`, `NVFP4=5`, `EXL3=6`, `AWQ=7`, `GGML=8`, `MIXED=9`, `CUSTOM=255`.
- **`LmfModelDesc.core_cap_flags`**: `SLOT_COW (1<<0)`, `SLOT_SPILL (1<<1)`, `IN_MODEL_MTP (1<<2)`, `EXT_DRAFTER (1<<3)`, `VISION_ENCODE (1<<4)`, `LOGITS_TOPK (1<<5)`, `BATCHED_PREFILL (1<<6)`, `DETERMINISTIC (1<<7)`.
- **`LmfModelDesc.state_flags`**: `PAGED_KV (1<<0)`, `RECURRENT_SSM (1<<1)`, `RECURRENT_REPLAY (1<<2)`, `MLA_LATENT (1<<3)`, `CONV_RING (1<<4)`, `PLE_CONV (1<<5)`, `LOOPED_STEPS (1<<6)`.
- **`LmfIsaCaps.feature_flags`**: `FP16_MMA (1<<0)` .. `WGMMA (1<<12)` — note `LMF_ISA_FEAT_TCGEN05 (1<<6)` is strictly `sm_100`/`sm_103` (never `sm_120`/`sm_121`).
