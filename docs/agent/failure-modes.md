# LmFrame Failure Modes & Exact Fixes

Lookup table of real errors produced by `lmf`, `rk-abi`, `rk-server`, `rk-scheduler`, and `make check`, paired with root cause and exact remediation.

## 1. Core Loading & `dlopen` Failures

| Exact Error Pattern | Cause | Exact Fix |
| --- | --- | --- |
| `core library \`...\` not found` | Shared library was not built yet, or `[core].library` path is wrong | Build first (`make`, `cargo build`, or `zig build`) or pass `--core ./lib<name>.so` |
| `failed to load core library: ... cannot open shared object file` | On Linux, `dlopen("libfoo.so")` searches `LD_LIBRARY_PATH` instead of `.` when the file is missing or in another dir; or a transitive `.so` dependency is missing | Prefix local paths with `./libfoo.so` (all `lmf new` C/C++ manifests emit `./lib...`). Check missing deps with `ldd ./libfoo.so` (Linux) or `otool -L ./libfoo.dylib` (macOS) |
| `core library missing lmf_core_export_v1 symbol` | Symbol is mangled (C++ missing `extern "C"`), private (`static` / hidden visibility), or crate missing `#[unsafe(no_mangle)] pub extern "C" fn` / `crate-type = ["cdylib"]` | Export unmangled `const LmfCoreVtableV1 *lmf_core_export_v1(void)` and verify with `nm -D ./libfoo.so \| grep lmf_core_export_v1` |
| `lmf_core_export_v1 returned NULL` | Exported function returned null pointer | Return `&kCoreVtable` (static lifetime) |
| `vtable struct_size <found> < expected 216` | Uninitialized `struct_size` or stale header copy | Set `.struct_size = (uint32_t)sizeof(LmfCoreVtableV1)` using current `include/lmframe_core.h` |
| `incompatible core ABI version <M>.<m> (expected major 1)` | Wrong `abi_version` | Set `.abi_version = LMF_ABI_VERSION` (`0x00010000`) in vtable, `LmfIsaCaps`, `LmfDeviceCaps`, `LmfModelDesc`, and `LmfSlotStats` |
| `core vtable missing required fn \`<name>\`` | One of the 18 required vtable pointers is `NULL` | Implement all 18 required functions; for unsupported optional slot ops (`slot_clone_cow`, `slot_spill`, `slot_restore`), supply a stub returning `LMF_ERR_UNSUPPORTED` |
| `core vtable partially populated optional \`draft_*\` hooks` (or `vision_*`) | Only some pointers in an optional group are non-NULL | Set **all 6** `draft_*` (or **both** `vision_*`) pointers either all non-NULL or all `NULL` |

## 2. `lmf check-abi` & `lmf kl-eval` Failures

| Exact Error Pattern | Cause | Exact Fix |
| --- | --- | --- |
| `core_describe returned invalid geometry: vocab_size=0, max_batch_slots=0` | `core_describe` left geometry fields zeroed | Populate `out_desc->vocab_size > 0` and `out_desc->max_batch_slots > 0` |
| `core_capabilities_json did not return valid JSON` / `must return a JSON object` | Returned non-JSON, array, or forgot NUL terminator / `*out_len` | Always write `*out_len = len` (excluding NUL); if `buf == NULL \|\| buf_cap < len + 1` return `LMF_ERR_BUFFER_TOO_SMALL`; otherwise write `{...}\0` and return `LMF_OK` |
| `core does not advertise LMF_CORE_CAP_LOGITS_TOPK, expected LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_RETURN_TOPK` | `step()` silently ignored `LMF_STEP_FLAG_RETURN_TOPK` instead of failing | Either implement top-K + `out_row_lse` and set `LMF_CORE_CAP_LOGITS_TOPK`, or guard `step()` to return `LMF_ERR_UNSUPPORTED` when `(in->flags & LMF_STEP_FLAG_RETURN_TOPK) != 0` |
| `core does not advertise LMF_CORE_CAP_IN_MODEL_MTP, expected LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_USE_MTP` | `step()` silently ignored `LMF_STEP_FLAG_USE_MTP` | Implement native MTP + set `LMF_CORE_CAP_IN_MODEL_MTP`, or return `LMF_ERR_UNSUPPORTED` when `LMF_STEP_FLAG_USE_MTP` is set |
| `core \`...\` does not advertise LMF_CORE_CAP_LOGITS_TOPK required by \`lmf kl-eval\`` | Ran `lmf kl-eval` against a starter/core without top-K logit export | Implement `LMF_STEP_FLAG_RETURN_TOPK` (and `LMF_STEP_FLAG_ALL_ROW_LOGITS` for `--mode prefill`), fill `out_top_ids`, raw FP32 `out_top_logits`, and full-vocab `out_row_lse`, and advertise `LMF_CORE_CAP_LOGITS_TOPK` in `LmfModelDesc.core_cap_flags` |
| `slot_stats leaked slots after slot_free: active_slots=<n>` | `slot_free` did not clear the slot's active bit/state | Clear the slot entry in `slot_free` and compute `active_slots` accurately in `slot_stats` |
| `LMF_STEP_PREFILL emitted out-of-range token <t> >= vocab_size <v>` | Uninitialized `out_tokens[i]` or wrong modulo/vocab bound | Write valid token IDs in `[0, vocab_size)` for every slot |

## 3. Manifest, Server & Scheduler Failures

| Exact Error Pattern | Cause | Exact Fix |
| --- | --- | --- |
| `invalid manifest \`...\`: line N: unknown section \`[...]\`` | Typo or extra TOML table | Use only `[project]`, `[core]`, `[serve]` |
| `invalid manifest \`...\`: line N: unknown key \`...\` in section \`[...]\`` | Unsupported key in `lmframe.toml` | Check valid keys in [cli-and-manifest.md](cli-and-manifest.md#2-lmframetoml-manifest-schema) |
| `reload endpoint is disabled; start server with --allow-reload` | `POST /v1/internal/reload` called without opt-in | Start with `lmf serve --allow-reload` or set `allow_reload = true` under `[serve]` in `lmframe.toml` |
| `steady-state ... tick() allocated <N> times` | Heap allocation introduced inside `Scheduler::tick()` or a hot-path helper | Pre-allocate scratch buffers in `crates/rk-scheduler/src/scratch.rs` during init; re-run `cargo test -p rk-scheduler --test zero_alloc_scheduler -- --nocapture` |
| `failed to invoke \`python3 -m recipe_testkit gate\`` | `python3` not on `PATH` or `testkit/src` not found | Ensure Python 3.11+ is on `PATH` and pass `lmf gate --testkit-dir <path/to/testkit/src>` |

## 4. Repository Hygiene & CI Gate Failures (`make check`)

| Gate | Error Pattern | Exact Fix |
| --- | --- | --- |
| `abi-check` / `primitives-check` | `-Wpadded` or `-Wpedantic` error | Add explicit `uint32_t _pad0;` fields so structs have zero implicit compiler padding; compile with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wpadded` |
| `names` | `real-names: shared recipe-kit code must stay model-, engine-, and machine-agnostic` | Replace matched model/recipe/machine name with generic placeholders (`my-core`, `org/example-model`, `mock`) |
| `lines` | `<file>: <N> lines (limit 600)` | Split the file into cohesive modules each `<= 600` lines and re-run `python3 scripts/max_lines.py 600` |
| `scrub` / `publish-check` | `publish-check: FAIL` (private IP, `/home/<user>/`, `~/...`, non-public email, AI trailer, secret) | Remove the private identifier (use `127.0.0.1`, `/home/user/` or relative paths, `noreply@github.com` / `*@example.com`, zero AI trailers) and re-run `PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .` |
| `whitespace` | Trailing spaces or conflict markers in `git diff --check` | Strip trailing whitespace and re-run `make whitespace` |
