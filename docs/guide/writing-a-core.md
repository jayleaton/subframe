# Writing a Custom Model Core

SubFrame separates serving infrastructure from model execution at one C11 boundary: [`include/subframe_core.h`](../../include/subframe_core.h) (`v1.0-candidate`, `0.x` pre-freeze). Your core owns weights, KV/recurrent memory layouts, and kernels; the Rust shell handles HTTP/SSE, continuous batching, tokenization, prefix-cache lookup, and metrics.

## 1. Architecture at a Glance

```text
  HTTP/SSE Client
        │
        ▼
  rk-server (Axum) ──▶ rk-scheduler (dedicated engine thread, zero-alloc steady state)
                             │
                             ▼  coarse-grained C11 ABI (include/subframe_core.h v1.0-candidate)
                    sf_core_export_v1() ──▶ Your Core (.so / .dylib / static Rust vtable)
```

Everything inside `step()` runs synchronously on the shell's single dedicated engine thread (`!Send + !Sync`). You never need locks inside your core for slot state, scratch arenas, or CUDA/HIP/Metal streams.

## 2. Lifecycle & Discovery (Cold Path)

Start from a scaffolded template (`subframe new my-core` defaults to Rust; pass `--lang <rust|c|cpp|zig>` for another language). Every core implements these 7 cold-path functions:

1. **`probe_caps(device_index, out_isa, out_dev)`**: Inspect hardware before core creation. Populate `struct_size`, `abi_version = SF_ABI_VERSION`, `backend_kind`, `arch_id`, `wave_size`, `feature_flags` (`SfIsaCaps`), and VRAM / UMA carveout / L2 / runtime flags (`SfDeviceCaps`). Never branch on `device_name` — it is for logs only.
2. **`core_create(params, out_core)`**: Validate `params->struct_size` and `(params->abi_version >> 16) == SF_ABI_VERSION_MAJOR`. Allocate your `SfCore` state, device context/streams, KV/recurrent slot pools, and scratch arenas up front so `step()` never calls `malloc`. Parse optional `params->core_options_json` if your core exposes core-specific options.
3. **`core_load_weights(core, params)`**: Load weights from `params->model_dir` (plus optional `params->aux_dir` and `params->spill_dir`). Inspect safetensors layouts quickly during development with `subframe inspect <model-dir> --tensors`.
4. **`core_describe(core, out_desc)`**: Populate `SfModelDesc` accurately — especially `vocab_size`, `max_seq_len`, `kv_page_tokens`, `max_batch_slots`, `state_flags`, `core_cap_flags`, and `model_id`.
5. **`core_capabilities_json(core, buf, buf_cap, out_len)`**: Write a valid JSON object describing your core. Follow the two-call buffer sizing protocol: always set `*out_len = len` (bytes excluding NUL), return `SF_ERR_BUFFER_TOO_SMALL` if `buf == NULL || buf_cap < len + 1`, otherwise copy with NUL terminator and return `SF_OK`.
6. **`core_destroy(core)`**: Free all host and device resources (must be safe if `core == NULL`).
7. **`core_last_error(core)`**: Return a NUL-terminated UTF-8 string and **never return `NULL`** (return `""` when no error). When `core == NULL`, return a `_Thread_local` buffer populated by `probe_caps` or failed `core_create`.

## 3. Opaque Slot Operations

The scheduler manages batch slots strictly through opaque `uint32_t` slot IDs:

- **`slot_alloc` / `slot_free` / `slot_reset` / `slot_stats`**: Maintain a fixed-size slot table (`<= max_batch_slots`). `slot_free` must reclaim the slot so `slot_stats().active_slots` returns to `0` when all slots are freed.
- **`slot_snapshot` / `slot_rollback` / `slot_commit_batch`**: Support speculative verification. Before verifying drafts (`SF_STEP_VERIFY_REPLAY`), auto-snapshot each slot's sequence position (and recurrent state if `SF_STATE_RECURRENT_REPLAY`). Then `slot_commit_batch(core, slot_ids, accepted_tokens, num_slots)` advances slot `i` by `accepted_tokens[i]` — or rolls it back when `accepted_tokens[i] == 0`.
- **`slot_clone_cow`, `slot_spill`, `slot_restore`**: Implement if you advertise `SF_CORE_CAP_SLOT_COW` or `SF_CORE_CAP_SLOT_SPILL`; otherwise return `SF_ERR_UNSUPPORTED` with an informative `core_last_error` message.

## 4. Implementing `step()` (Hot Path)

`step(core, in, out, opt_tel)` handles three modes:

1. **`SF_STEP_PREFILL`**: Ragged prompt/chunk prefill for `in->num_slots` slots, with `in->row_counts[i]` tokens starting at `in->pos_offsets[i]` flattened in `in->token_ids[0..in->total_tokens]`.
   - If `SF_STEP_FLAG_PREFILL_NO_LOGITS` is set (intermediate chunk), skip the LM-head and leave `out->out_tokens` untouched.
   - Otherwise write the greedy next token for slot `i` into `out->out_tokens[i]`.
2. **`SF_STEP_DECODE`**:
   - Plain decode (`row_counts[i] == 1`): write greedy next token into `out->out_tokens[i]`.
   - Native MTP (`SF_STEP_FLAG_USE_MTP`, requires `SF_CORE_CAP_IN_MODEL_MTP`): pack accepted + bonus tokens contiguously into `out->out_tokens` and write each slot's emitted count (`1..max_draft_width+1`) into `out->out_accepted_counts[i]`.
3. **`SF_STEP_VERIFY_REPLAY`**: Caller submits `[anchor, d_0..d_{k-1}]` (`row_counts[i] == k + 1`) per slot. Auto-snapshot slot state, run verification, and write **all** `total_tokens` target argmax tokens 1:1 into `out->out_tokens[0..total_tokens]`. The scheduler compares drafts and calls `slot_commit_batch()`.

### Adding `SF_CORE_CAP_LOGITS_TOPK` (For `subframe kl-eval` and Stochastic Sampling)

When `SF_STEP_FLAG_RETURN_TOPK` is set:
- Compute the exact full-vocabulary log-sum-exp (`lse = log(sum_v exp(logit_v))`, numerically stabilized with max subtraction) and write it to `out->out_row_lse[row]`.
- Write the top `in->top_k` descending token IDs to `out->out_top_ids[row * top_k + k]` and their **raw unnormalized FP32 logits** to `out->out_top_logits[row * top_k + k]`, breaking ties deterministically by `(logit desc, token_id asc)` so `out_top_ids[row * top_k + 0]` always equals the greedy `out_tokens` argmax.
- See the 4-row `(mode, flags)` row-indexing table in [`docs/agent/abi-contract.md`](../agent/abi-contract.md#4-step-modes-flags--output-layout) for exact row counts across `PREFILL` (last-token per slot vs. `ALL_ROW_LOGITS`), `DECODE`, and `VERIFY_REPLAY`.
- If you do **not** implement `RETURN_TOPK` yet, keep `SF_CORE_CAP_LOGITS_TOPK` cleared and return `SF_ERR_UNSUPPORTED` whenever `SF_STEP_FLAG_RETURN_TOPK` is set.

### Tokenizer Fallback & Vocabulary Sizing (`MockTokenizer`)

When `<model_dir>/tokenizer.json` is absent, the serving shell falls back to `MockTokenizer` (`vocab_size = 32_768`, `eos_token_id = 32_767`):
- **Encoding**: IDs `0..256` are raw UTF-8 bytes (preserving lossless round-trips for arbitrary text); IDs `256..256+N` encode built-in ASCII words on word boundaries (unlisted words fall back to raw UTF-8 bytes).
- **Decoding**: IDs `< 256` emit raw bytes, IDs `256..256+N` emit the wordlist entry, and higher IDs map deterministically modulo the wordlist size with a leading space.
- Set `vocab_size >= 256` at minimum — and `>= 32_000` (`32_768` for exact `rk-mock-core` parity) when exercising `MockTokenizer`, `subframe kl-eval` against `mock`, or `CopyIndex` n-gram speculation.

### Recording Phase Telemetry (`SF_STEP_FLAG_CAPTURE_PHASE`)

When `opt_tel != NULL`, fill `graphs_replayed`, `total_launches`, `kv_pages_used`, `core_host_ns`, and `gpu_step_ns`. Only populate `opt_tel->phases` when `SF_STEP_FLAG_CAPTURE_PHASE` is set (`subframe bench-decode --profile`).

## 5. Optional External Drafter & Vision Hooks

Both optional groups are **all-or-nothing** in `SfCoreVtableV1`:
- **External drafter**: populate all 8 (`draft_load`, `draft_destroy`, `draft_reset_slot`, `draft_clone_slot`, `draft_absorb`, `draft_propose`, `draft_spill`, `draft_restore`) and advertise `SF_CORE_CAP_EXT_DRAFTER`, or set all 8 to `NULL`.
- **Multimodal vision (experimental, subject to change before 1.0 freeze)**: populate both (`vision_encode`, `vision_span_free`) and advertise `SF_CORE_CAP_VISION_ENCODE`, or set both to `NULL`. Note that these are ABI-level hooks only; HTTP multimodal ingress (`image_url`, `input_audio`) is planned for v1.1 and currently fails closed with HTTP `400`.

## 6. Choosing Your Language

- **C11 / C++17**: Include `include/subframe_core.h` directly; compile with `-Wall -Wextra -Werror -Wpedantic -Wpadded -fPIC`. In C++, wrap `sf_core_export_v1` in `extern "C"` (the header already does this) and never let exceptions escape across the ABI.
- **Rust (`cdylib`)**: Mirror `include/subframe_core.h` with `#[repr(C)]` types (see `templates/rust/src/abi.rs`), export `#[unsafe(no_mangle)] pub extern "C" fn sf_core_export_v1()`, and wrap any fallible code so panics never unwind across FFI.
- **Zig**: Use `b.addTranslateC(.{ .root_source_file = b.path("include/subframe_core.h"), ... })` as in `templates/zig/build.zig` and `export fn sf_core_export_v1() callconv(.c)`.
- **Go / Swift / Mojo / Cython**: Any language with C11 FFI can target the same ABI; see the unverified FFI checklists in [Any-Language C11 ABI Spec](../agent/any-language-abi.md) (only C, C++, Rust, and Zig starter templates are verified in CI).

## 7. Studying the Shipped Reference Cores (`examples/`)

When moving from a `subframe new` starter template to a real model architecture, inspect the two complete reference cores in [`examples/`](../../examples/) (both compiled and ABI/KL smoke-tested on CPU by `make examples-check`):

- **Zig 0.17 Hybrid GQA + Gated DeltaNet Core**: demonstrates a 24-layer 3:1 hybrid architecture in pure Zig with zero-copy POSIX `mmap` single/multi-shard `.safetensors` loading (BF16/F16/F32 dense and MLX affine 4-bit/8-bit), exact FP64-LSE `SF_CORE_CAP_LOGITS_TOPK`, hybrid KV + recurrent `slot_clone_cow`, exact `SF_STATE_RECURRENT_REPLAY` partial-accept replay in `slot_commit_batch()`, per-phase timing breakdown, and deterministic synthetic smoke weights for CI.
- **C11/CUDA Hybrid Sparse MoE Core**: demonstrates a 40-layer hybrid Gated DeltaNet + GQA + 256-expert Sparse MoE + hashed Per-Layer Embedding core adopting strictly opt-in [`primitives/`](primitives.md) headers (`sf_cuda_loader`, `sf_cuda_caps`, `sf_cuda_graph_cache`, `sf_mmap_weights`, `sf_arena`, `sf_phase_timer`) with dual `BACKEND=cpu` ABI smoke and `BACKEND=cuda` FP8/BF16 builds.
