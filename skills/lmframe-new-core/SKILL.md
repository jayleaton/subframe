---
name: lmframe-new-core
description: "Scaffold, implement, compile, ABI-validate, and serve a new LmFrame model core (C11, C++17, Rust, Zig, or any C11-ABI language) behind include/lmframe_core.h v1.0."
---

# LmFrame: Create a New Model Core

Use this skill when creating a new inference model core for LmFrame (`lmf new`, custom C/C++/Rust/Zig shared library, or FFI binding from Go/Swift/Mojo/Cython).

## 1. Scaffold with `lmf new`

Choose language (`c`, `cpp`, `rust`, `zig`) and backend (`cpu`, `cuda`, `hip`, `metal`; note `--lang c` accepts `cpu` or `cuda`):

```sh
lmf new my-core --lang c --backend cpu
# or:
lmf new my-core --lang cpp --backend cuda
lmf new my-core --lang rust --backend cuda
lmf new my-core --lang zig --backend metal
```

For another language (Go, Swift, Mojo, Python/Cython), read [`docs/agent/any-language-abi.md`](../../docs/agent/any-language-abi.md) and export `const LmfCoreVtableV1 *lmf_core_export_v1(void)`.

## 2. Build & Run Baseline ABI Check

```sh
cd my-core
# C / C++:
make                  # or: make BACKEND=cuda | hip | metal
# Rust:
cargo build           # use `cargo build --release` (and --core target/release/lib<name>.so) before benchmarking
# Zig:
zig build             # use `zig build -Doptimize=ReleaseFast` before benchmarking real kernels

# Validate against include/lmframe_core.h v1.0 via ./lmframe.toml
lmf check-abi --json
```

Expected: `"status": "ok"` and exit code `0`.

## 3. Implement Core Contracts (Required Rules)

Consult [`docs/agent/abi-contract.md`](../../docs/agent/abi-contract.md) for exact struct sizes and offsets:

1. **Single export**: `const LmfCoreVtableV1 *lmf_core_export_v1(void)` returning a static vtable (`struct_size == 216`, `abi_version == LMF_ABI_VERSION`).
2. **All 18 required vtable pointers non-NULL**: `probe_caps`, `core_create`, `core_load_weights`, `core_describe`, `core_capabilities_json`, `core_destroy`, `core_last_error`, `slot_alloc`, `slot_free`, `slot_reset`, `slot_clone_cow`, `slot_snapshot`, `slot_commit_batch`, `slot_rollback`, `slot_spill`, `slot_restore`, `slot_stats`, `step`.
3. **Optional groups are all-or-nothing**: set all 6 `draft_*` pointers (and both `vision_*` pointers) either all non-NULL or all `NULL`.
4. **Error contract**: `core_last_error(core)` never returns `NULL` (return `""` when clear; return thread-local buffer when `core == NULL`).
5. **Capabilities JSON**: `core_capabilities_json()` must write a valid JSON **object**, always set `*out_len`, and return `LMF_ERR_BUFFER_TOO_SMALL` if `buf == NULL || buf_cap < len + 1`.
6. **Unsupported flags**: if you do not advertise `LMF_CORE_CAP_LOGITS_TOPK`, `step()` MUST return `LMF_ERR_UNSUPPORTED` when `LMF_STEP_FLAG_RETURN_TOPK` is set. Same for `LMF_CORE_CAP_IN_MODEL_MTP` + `LMF_STEP_FLAG_USE_MTP`.
7. **Zero hot-path allocations**: pre-allocate scratch arenas, KV pools, and graph caches during `core_create` / `core_load_weights` — never `malloc` inside steady-state `step()`.
8. **Zero tuning env vars**: expose knobs via `lmframe.toml`, CLI flags, `core_options_json`, or `LMF_STEP_FLAG_*` — never hidden environment variables.

## 4. Enable `lmf kl-eval` & Seeded Sampling (Recommended)

To support exact float64 Top-and-KLD (`lmf kl-eval`) and host stochastic sampling (`temperature > 0`):
- Advertise `LMF_CORE_CAP_LOGITS_TOPK` in `LmfModelDesc.core_cap_flags`.
- On `LMF_STEP_FLAG_RETURN_TOPK`: write descending token IDs to `out_top_ids`, descending **raw FP32 logits** (not softmaxed) to `out_top_logits`, and exact full-vocab FP32 log-sum-exp to `out_row_lse` (`log_prob = (double)logit - (double)lse`).
- On `LMF_STEP_PREFILL | LMF_STEP_FLAG_RETURN_TOPK | LMF_STEP_FLAG_ALL_ROW_LOGITS`: emit all `total_tokens` rows.

## 5. Verification Checklist

- [ ] Compiles cleanly with strict warnings (`-std=c11 -Wall -Wextra -Werror -Wpedantic -Wpadded` for C).
- [ ] `lmf check-abi --json` exits `0` with zero slot leaks.
- [ ] `lmf capabilities` outputs expected ISA, device, model geometry, and `core_capabilities`.
- [ ] `lmf bench-decode --steps 64 --warmup 8 --profile --json` reports positive `tokens_per_sec` and clean phase waterfall.
- [ ] If `LMF_CORE_CAP_LOGITS_TOPK` is set: `lmf kl-eval --mode decode16 --tokens 64` succeeds.
- [ ] `lmf serve --port 8080` answers `GET /health` and `POST /v1/chat/completions` (`stream: false` and `stream: true`).
