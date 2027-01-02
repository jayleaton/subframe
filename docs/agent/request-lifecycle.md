# SubFrame Request Lifecycle, Ownership & Zero-Alloc Scope

End-to-end execution flow connecting the HTTP/CLI shell (`rk-server`, `subframe`, `rk-cli`), the dedicated engine-thread scheduler (`rk-scheduler`), the KV prefix cache (`rk-kv`), and the C11 model core (`rk-abi` / `include/subframe_core.h`).

## 1. End-to-End Request Trace

```text
create -> load -> validate -> admit -> prefix lookup -> chunked prefill
  -> decode / verify-replay / native MTP -> commit & drafter absorb
  -> stream tokens -> cancel / finish / free -> hot reload
```

1. **Create & Load (`CoreLaunchConfig`)**:
   - `CoreLaunchConfig::validate()` verifies reserved `flags == 0`, non-empty `model_dir`, interior-NUL safety, and `TopologyConfig::validate()` (`tp * pp * ep == world_size`, rank bounds, transport/rendezvous rules, KV group rules; see [Multi-Rank TP & PP](multi-rank-tp-pp.md)) before crossing FFI. In multi-rank launches (`world_size > 1`), coordinator rank 0 drives follower `subframe worker` ranks in lockstep over the control-plane rendezvous link and collects final tokens/logits from the terminal PP output rank.
   - On the dedicated `!Send + !Sync` engine thread, `CoreHandle::create` -> `CoreHandle::load_weights` -> `CoreHandle::snapshot_metadata` runs once.
   - `validate_core_metadata()` verifies `SfIsaCaps`, `SfDeviceCaps`, and `SfModelDesc` headers (`struct_size`, major version, `vocab_size > 0`, `max_batch_slots > 0`, `max_seq_len > 0`) and computes `ValidatedCoreFeatures`.
   - `Scheduler::new` derives semantic `SpeculationLimits` (`target_max_draft_width`, `verify_max_draft_width`, `mtp_max_draft_width` — preserving `0` as disabled) independently from `StepScratchBuffers.draft_stride` (storage stride floored to `1`).
2. **Admit & Prefix Cache Lookup (`rk-kv`)**:
   - `rk-server` tokenizes prompts with Hugging Face `tokenizers` and renders chat templates with `minijinja`. Chat requests accept OpenAI `image_url` parts (base64 `data:` URIs or bounded `http(s)` URLs; PNG/JPEG/WebP/GIF headers; at most 8 images, 8 MiB each, 32 MiB total, 10 s fetch timeout, 3 redirects) only when the loaded core advertises `SF_CORE_CAP_VISION_ENCODE`; each image becomes a reserved prompt placeholder with its token offset passed through `SfVisionInput`/`vision_encode`. Text-only cores fail closed with HTTP `400` on `image_url`, and unsupported parts (`input_audio`, `video_url`) or schema/sampling fields fail closed with HTTP `400`.
   - `PrefixCache` tracks in-memory prefix cache metadata (and triggers core `slot_clone_cow`/`slot_spill` hooks; a persistent host/NVMe state store is planned for v1.1) and matches the longest reusable cached prefix for `(prompt_tokens, vision_hashes)`:
     - **Exact greedy hit** (`temperature <= 0.0`, `entry_len == prompt.len()`, identical `vision_spans`): clones full prompt state and immediately emits the cached first greedy token without calling `PREFILL`.
     - **Non-exact / sampled / prefix hit**: caps candidate length to `prompt.len() - 1` *before* page alignment (`kv_page_tokens`) and ranking, guaranteeing `prefill_cursor < prompt.len()` so `PREFILL` never dispatches a zero-row step.
     - **Hybrid recurrent/SSM cores** (`SF_STATE_RECURRENT_SSM` without replayable page slices): clones only whole-state exact entries; non-exact requests prefill from position `0`.
3. **Chunked Prefill (`scheduler_prefill.rs`)**:
   - Intermediate chunks pass `SF_STEP_FLAG_PREFILL_NO_LOGITS` (skipping LM-head); final chunks emit greedy `out_tokens` (or `RETURN_TOPK` when `temperature > 0.0`).
   - If an external drafter advertises `SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB`, `draft_absorb` runs immediately after each prefill step with `accepted_counts[i] == row_counts[i]` before any other slot can overwrite shared tap scratch.
   - Completed greedy prompts with `SF_CORE_CAP_SLOT_COW` are cloned into `PrefixCache` before decoding.
4. **Steady-State Decode / Speculative Execution (`scheduler_steps.rs`, `scheduler_verify.rs`)**:
   - Each decode slot routes into one of four pre-allocated scratch buckets:
     - `decode_sampled_idx` (`temperature > 0.0`): `SF_STEP_DECODE | SF_STEP_FLAG_RETURN_TOPK` + deterministic host SplitMix64 sampling.
     - `decode_verify_idx` (`SpecMode::Draft` or `SpecMode::Auto` with external drafter or `CopyIndex`, `verify_max_draft_width > 0`): optional `draft_propose` + VL3/CopyIndex grafting -> `SF_STEP_VERIFY_REPLAY` -> host argmax comparison -> single batched `slot_commit_batch` -> immediate `draft_absorb`. Metrics record `speculative_draft_tokens_total`, `speculative_draft_accepted_total`, and `speculative_draft_delivered_total` (strictly separating stop-truncated deliveries from accepted drafts).
     - `decode_mtp_idx` (`SpecMode::Mtp` or `SpecMode::Auto` without external drafter, `mtp_max_draft_width > 0`, `remaining > mtp_max_draft_width`): `SF_STEP_DECODE | SF_STEP_FLAG_USE_MTP`. Metrics record `speculative_mtp_{capacity_tokens,bonus_emitted,bonus_delivered,steps}_total` separately from measured `VERIFY_REPLAY` draft counters.
     - `decode_plain_idx` (all remaining greedy slots, including `max_draft_width == 0` and MTP tail `remaining <= mtp_max_draft_width`): plain `SF_STEP_DECODE`.
5. **Cancellation & Slot Retirement**:
   - Dropping `RequestStream` flips an `AtomicBool` cancel flag observed at the next chunk/step boundary; `finish_slot` rolls back any active verify state, calls `slot_free`, resets the drafter slot, emits `TokenEvent::Finished`, and updates `/v1/load` gauges.
6. **Hot Reload (`EngineHandle::reload`)**:
   - Replacement `create_cfg` and `weight_cfg` are validated **before** draining or destroying the active core, so invalid reload configs leave live serving untouched.
   - Valid reloads drain in-flight work and drop the old `CoreHandle` before loading replacement weights (no 2x VRAM peak). On single-rank launches, if replacement loading fails, the engine restores the prior working core and keeps the prior configuration intact; if restoration also fails, the engine is marked unavailable (`GET /health` returns HTTP `503`, `ready: false`). On multi-rank launches, if a worker reload or rank connection fails, the engine fails closed and marks itself unavailable rather than falling back to rank-0-only serving. Note that replacing a compiled `.so`/`.dylib` in-place requires a distinct library path because OS `dlopen` caches shared libraries by path.

## 2. Buffer Ownership & Error-Recovery Contract

- **Caller-owned hot-path buffers**: `StepScratchBuffers` owns all `slot_ids`, `pos_offsets`, `row_counts`, `token_ids`, `out_tokens`, `out_accepted_counts`, `out_top_*`, `commit_*`, `draft_*`, and `phases` slices. Pointers passed into `step()` are borrowed strictly for the duration of the call.
- **Core preflight & zero-mutation on error**: Cores MUST validate `struct_size`, `abi_version`, mode, flags, active slot IDs, geometry (`row_counts`, `sum(row_counts) == total_tokens`, `pos + rc <= max_seq_len`), and mode-specific `out_tokens_cap` (`SF_ERR_BUFFER_TOO_SMALL`) before mutating slot state.

## 3. Precise Scope of Steady-State Zero-Allocation Guarantee

The scheduler's zero-allocation invariant applies specifically to **steady-state decode/verify ticks on the dedicated engine thread** — after slots are admitted and prefilled, while no request is admitted or retired during the tick and no step carries more than 64 inline vision spans (`STACK_VISION_SPANS`). Request admission (`Vec` prompt/stop-list ownership, vision encoding), completion (`TokenEvent::Finished` channel handoff), HTTP JSON/SSE framing (`rk-server`), and cold startup/reload allocate normally.

Verified continuously by:

```sh
cargo test --offline --locked -p rk-scheduler --test zero_alloc_scheduler -- --nocapture
# ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0
```
