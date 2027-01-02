---
name: subframe-new-core
description: "Scaffold, implement, compile, ABI-validate, and serve a new SubFrame model core (CI-verified C11, C++17, Rust, Zig templates, or any C11-ABI language) behind include/subframe_core.h v1.0-candidate (0.x pre-freeze)."
---

# SubFrame: Create a New Model Core

Use this skill when creating a new inference model core for SubFrame (`subframe new`, custom C/C++/Rust/Zig shared library, or FFI binding from Go/Swift/Mojo/Cython).

## 1. Scaffold with `subframe new`

`subframe new` defaults to Rust (`--lang rust`) and `--backend cpu`. Choose language (`rust`, `c`, `cpp`, `zig`) and backend (`cpu`, `cuda`, `hip`, `metal`; note `--lang c` accepts `cpu` or `cuda`):

```sh
subframe new my-core                       # Rust + CPU (default)
# or:
subframe new my-core --backend cuda        # Rust + CUDA
subframe new my-core --lang c --backend cpu
subframe new my-core --lang cpp --backend cuda
subframe new my-core --lang zig --backend metal
```

For another language with C11 FFI (unverified checklists for Go, Swift, Mojo, Python/Cython — not tested in CI), read [`docs/agent/any-language-abi.md`](../../docs/agent/any-language-abi.md) and export `const SfCoreVtableV1 *sf_core_export_v1(void)`.

## 2. Build & Run Baseline ABI Check

```sh
cd my-core
# C / C++:
make                  # or: make BACKEND=cuda | hip | metal
# Rust:
cargo build           # use `cargo build --release` (and --core target/release/lib<name>.so) before benchmarking
# Zig:
zig build             # use `zig build -Doptimize=ReleaseFast` before benchmarking real kernels

# Validate against include/subframe_core.h (v1.0-candidate, 0.x pre-freeze) via ./subframe.toml
subframe check-abi --json
```

Expected: `"status": "ok"` and exit code `0`.

## 3. Implement Core Contracts (Required Rules)

Consult [`docs/agent/abi-contract.md`](../../docs/agent/abi-contract.md) for exact struct sizes and offsets:

1. **Single export**: `const SfCoreVtableV1 *sf_core_export_v1(void)` returning a static vtable (`struct_size == 232`, `abi_version == SF_ABI_VERSION`).
2. **All 18 required vtable pointers non-NULL**: `probe_caps`, `core_create`, `core_load_weights`, `core_describe`, `core_capabilities_json`, `core_destroy`, `core_last_error`, `slot_alloc`, `slot_free`, `slot_reset`, `slot_clone_cow`, `slot_snapshot`, `slot_commit_batch`, `slot_rollback`, `slot_spill`, `slot_restore`, `slot_stats`, `step`.
3. **Optional groups are all-or-nothing**: set all 8 `draft_*` pointers (and both `vision_*` pointers) either all non-NULL or all `NULL`. Note that `vision_encode` / `vision_span_free` and `SfTopologyConfig` are **experimental (subject to change before 1.0 freeze)**: HTTP multimodal ingress (`image_url`, `input_audio`) is planned for v1.1 (currently fails closed with HTTP `400`), while multi-rank control-plane orchestration exists in `subframe serve`/`worker` (mock-verified on loopback; GPU data-plane collectives remain core-owned).
4. **Error contract**: `core_last_error(core)` never returns `NULL` (return `""` when clear; return thread-local buffer when `core == NULL`).
5. **Capabilities JSON**: `core_capabilities_json()` must write a valid JSON **object**, always set `*out_len`, and return `SF_ERR_BUFFER_TOO_SMALL` if `buf == NULL || buf_cap < len + 1`.
6. **Unsupported flags**: if you do not advertise `SF_CORE_CAP_LOGITS_TOPK`, `step()` MUST return `SF_ERR_UNSUPPORTED` when `SF_STEP_FLAG_RETURN_TOPK` is set. Same for `SF_CORE_CAP_IN_MODEL_MTP` + `SF_STEP_FLAG_USE_MTP`.
7. **Zero hot-path allocations**: pre-allocate scratch arenas, KV pools, and graph caches during `core_create` / `core_load_weights` — never `malloc` inside steady-state `step()`.
8. **Zero tuning env vars**: expose knobs via `subframe.toml`, CLI flags, `core_options_json`, or `SF_STEP_FLAG_*` — never hidden environment variables.

## 4. Enable `subframe kl-eval` & Seeded Sampling (Recommended)

To support fail-closed float64 top-K truncated KL approximation (`subframe kl-eval`) and host stochastic sampling (`temperature > 0`):
- Advertise `SF_CORE_CAP_LOGITS_TOPK` in `SfModelDesc.core_cap_flags`.
- On `SF_STEP_FLAG_RETURN_TOPK`: write descending token IDs to `out_top_ids`, descending **raw FP32 logits** (not softmaxed) to `out_top_logits`, and exact full-vocab FP32 log-sum-exp to `out_row_lse` (`log_prob = (double)logit - (double)lse`).
- On `SF_STEP_PREFILL | SF_STEP_FLAG_RETURN_TOPK | SF_STEP_FLAG_ALL_ROW_LOGITS`: emit all `total_tokens` rows.

## 5. Verification Checklist

- [ ] Compiles cleanly with strict warnings (`-std=c11 -Wall -Wextra -Werror -Wpedantic -Wpadded` for C).
- [ ] `subframe check-abi --json` exits `0` with zero slot leaks.
- [ ] `subframe capabilities` outputs expected ISA, device, model geometry, and `core_capabilities`.
- [ ] `subframe bench-decode --steps 64 --warmup 8 --profile --json` reports positive `tokens_per_sec` and clean phase waterfall.
- [ ] If `SF_CORE_CAP_LOGITS_TOPK` is set: verify plumbing with self-reference `subframe kl-eval --core ./libmy_core.so --ref-core ./libmy_core.so --mode decode16 --tokens 64` (self-consistency only), AND verify real numerical parity against an independent reference across required regimes (`decode`, `prefill`, `batched_decode`, `>= 256` tokens each) with a precision matrix audit.
- [ ] `subframe serve --port 8080` answers `GET /health` and `POST /v1/chat/completions` (`stream: false` and `stream: true`).
- [ ] Before shipping or cutting a release candidate, complete the full canonical verification workflow in [`subframe-verify`](../subframe-verify/SKILL.md) (fail-closed `subframe gate --release-candidate`, independent-reference KL + precision matrix, negative controls, BetterBench receipts, and `make publish-check-history`).
