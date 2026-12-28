# SubFrame Extensibility Recipes & v1.x Roadmap

Concrete recipes for extending SubFrame without breaking the `v1.0-candidate` (`0.x` pre-freeze) C11 ABI baseline (`include/subframe_core.h`, `sizeof(SfCoreVtableV1) == 216` on 64-bit).

## 1. Recipe: Adding a New Hardware Backend

1. **Core-first inspectability (zero shell edits required to prototype)**:
   - A core may return a custom numeric `SfIsaCaps.backend_kind` immediately; `rk-abi` maps unrecognized IDs to `"unknown"` while preserving the exact numeric `isa.backend_kind` in `subframe capabilities`, `GET /v1/capabilities`, and `subframe check-abi`.
2. **First-class registration (when promoting a backend into the repo)**:
   - Reserve the next enum value in `include/subframe_core.h` (`enum SfBackendKind`), mirror it in `crates/rk-abi/src/consts.rs` (`SF_BACKEND_*` + `backend_kind_str`) and `templates/rust/src/abi.rs`.
   - Run `cargo test -p rk-abi --test c_abi_parity` to prove byte-for-byte parity across C11, `rk-abi`, and `templates/rust/src/abi.rs`.
   - Add strictly opt-in runtime headers under `primitives/<backend>/` that compile on CPU-only hosts without vendor SDKs (`make primitives-check`).
   - Add a hardware-only profile under `hardware/<sku>.toml` (zero tuning env vars; capture measured `[roofline]` receipts on real hardware via `roofline-probe`, never copy vendor specs).
   - Add the backend string to `ALL_BACKENDS` and relevant `LANG_SPECS` entries in `crates/rk-cli/src/new_cmd.rs` — `subframe new --help`, argument validation, and unit tests update automatically from that single table.

## 2. Recipe: Adding a New `recipe_testkit` Verification Gate

Every verification gate in `testkit/` MUST pass clean on the stand-in server AND fail red on its own planted fault (`testkit/src/recipe_testkit/cli.py`).

1. **Implement the gate module** under `testkit/src/recipe_testkit/gates/<name>.py`:
   - Return a `GateResult(gate="<name>", passed=..., detail=..., elapsed=..., rows=...)`.
   - Keep runtime imports strictly Python 3.11+ stdlib (`urllib`, `json`, `hashlib`, etc.).
2. **Register the gate in `testkit/src/recipe_testkit/cli.py`**:
   - Add `"<name>"` to `ORDER` and wire its execution helper inside `gates(...)`.
   - Add any required CLI flag to `build_parser()` / `Inputs` and document prerequisites in `docs/agent/verification.md`.
   - If the fault tag differs from the gate name, register it in `FAULT` (`FAULT.get(name, name)`).
3. **Plant the corresponding fault in the stand-in server** (`testkit/src/recipe_testkit/mock/server.py`):
   - When `fault == "<fault_tag>"`, inject the minimal realistic failure mode the gate is meant to catch.
4. **Verify clean + planted-fault + receipts**:
   - Add unit tests in `testkit/tests/` covering clean pass, fault fail, and edge cases.
   - Run `PYTHONPATH=testkit/src python3 -m recipe_testkit selftest` and confirm your gate prints green clean and red on its planted fault.
   - Run `make py-lint py-test selftest scrub names lines`.

## 3. v1.x Extension-Table Contract (`sf_core_query_extension_v1`)

Declared directly in `include/subframe_core.h`. To add non-causal execution interfaces (e.g., diffusion denoisers, audio encoders, TTS codecs, or extended telemetry) without changing `SfCoreVtableV1` (`216` bytes):

```c
typedef struct SfExtensionHeader {
    uint32_t struct_size;
    uint32_t abi_version;
} SfExtensionHeader;

const void *sf_core_query_extension_v1(const char *ext_id);
```

- Cores remain valid v1.0 libraries without exporting `sf_core_query_extension_v1`.
- `CoreLibrary::load_dynamic` resolves the symbol optionally; static Rust cores pass it via `unsafe { CoreLibrary::from_static_with_extensions(...) }` / `unsafe { CoreSource::from_static_vtable_with_extensions(...) }`.
- `CoreLibrary::query_extension_raw` checks `ext_id` NUL safety, non-NULL return, `struct_size >= min_size`, and major-version equality (`(abi_version >> 16) == SF_ABI_VERSION_MAJOR`).

## 4. Recipe: Swapping Shell Subsystems (Ports & Adapters)

When a model or deployment needs a custom KV layout, out-of-core KV spill backend, non-Jinja chat protocol, custom tool/reasoning wire codec, or custom batching/speculation policy, swap the corresponding **Port** via `subframe::ports::*` on `subframe::Server::builder(core)` instead of forking the shell:

| Port | Boundary (`subframe::ports::*`) | Shipped Default Adapter | Builder Hook |
| --- | --- | --- | --- |
| Model Core & KV | `SfCoreVtableV1` (`include/subframe_core.h`), `CoreSource`, `InferenceBackend` | Any C/C++/Rust/Zig core | `Server::builder(core)` / `Server::from_state(...)` |
| KV Spill / Prefix Store | `KvSpillStore` (`crates/rk-kv/src/spill_store.rs`) | `CoreKvSpillStore` | `.kv_spill_store(Arc<dyn KvSpillStore>)` |
| Tokenizer & Prompt Formatter | `Tokenizer`, `PromptFormatter` (`crates/rk-tokenizer/src/prompt_formatter.rs`) | `HfTokenizer` / `MockTokenizer`, `JinjaPromptFormatter` | `.tokenizer(...)`, `.prompt_formatter(...)` |
| Output / Tool & Reasoning Codec | `OutputCodec`, `OutputCodecStream` (`crates/rk-server/src/codec.rs`) | `DefaultOutputCodec` | `.output_codec(Arc<dyn OutputCodec>)` |
| Scheduler / Speculation Policy | `SchedulerPolicy` (`crates/rk-scheduler/src/policy.rs`) | `DefaultSchedulerPolicy` | `.scheduler_policy(Arc<dyn SchedulerPolicy>)` |

Key invariants:
- **Custom KV / recurrent / hybrid layouts require zero shell edits**: per-slot memory layout is 100% opaque behind `slot_id` in `SfCoreVtableV1`.
- **Zero-alloc steady-state hot path**: `SchedulerPolicy` receives borrowed slices and `Copy` context structs so `Scheduler::tick()` performs zero heap allocations per step (`cargo test -p rk-scheduler --test zero_alloc_scheduler`).
- **Safety clamping**: the scheduler clamps any `DecodeRoute` returned by a custom `SchedulerPolicy` against core capabilities (e.g., falling back to `Plain` or `Sampled` if MTP/drafter/top-K logits are unavailable).

## 5. Extensibility Matrix

| Extension Surface | Where It Lives | v1.0 Binary ABI Impact | Primary Verification Gate |
| --- | --- | --- | --- |
| New hardware backend | `primitives/<be>/`, `hardware/*.toml`, `rk-abi/consts.rs`, `rk-cli/new_cmd.rs` | None (enum value + inspectable unknown ID) | `c_abi_parity`, `primitives-check`, `templates-check` |
| New model architecture or custom KV/SSM layout | Core library behind opaque `slot_id` in `sf_core_export_v1` + `core_options_json` | None | `subframe check-abi`, `subframe kl-eval`, `subframe gate` |
| Custom KV spill / prefix store | `KvSpillStore` (`crates/rk-kv/src/spill_store.rs`) via `.kv_spill_store(...)` | None | `rk-kv --test spill_store_port`, `subframe --test ports_and_adapters` |
| Custom tokenizer or prompt formatter | `Tokenizer`, `PromptFormatter` (`crates/rk-tokenizer/`) via `.tokenizer(...)` / `.prompt_formatter(...)` | None | `rk-server --test output_codec_and_prompt_port`, `subframe --test ports_and_adapters` |
| Custom output / reasoning / tool-call codec | `OutputCodec`, `OutputCodecStream` (`crates/rk-server/src/codec.rs`) via `.output_codec(...)` | None | `rk-server --test output_codec_and_prompt_port`, `subframe --test ports_and_adapters` |
| Custom scheduler / speculation policy | `SchedulerPolicy` (`crates/rk-scheduler/src/policy.rs`) via `.scheduler_policy(...)` | None | `rk-scheduler --test scheduler_policy_port`, `zero_alloc_scheduler` |
| New quantization format | `SfWeightFormat` (`SF_FMT_CUSTOM` or new enum) + core kernels | None | `subframe check-abi`, `subframe kl-eval` |
| New external drafter | Core `draft_*` vtable hooks + `SF_CORE_CAP_EXT_DRAFTER` | None | `rk-scheduler` parity & width tests, `subframe gate` |
| New multimodal encoder | Experimental ABI `vision_*` hooks + `SF_CORE_CAP_VISION_ENCODE` (ABI-level only; HTTP multimodal ingress planned for v1.1 — HTTP server currently returns `400` on image/audio parts) | Experimental (pre-freeze) | `subframe check-abi`, `rk-scheduler` prefix tests |
| Non-LLM execution kind (`DIFFUSION`, `AUDIO_ENCODER`, `TTS_CODEC`) | `sf_core_query_extension_v1` extension vtable | None (additive symbol) | `abi_hardening` extension query tests |
| New starter language | `templates/<lang>/`, `LANG_SPECS` in `rk-cli/new_cmd.rs`, `Makefile` | None | `templates-check`, `c_abi_parity` |
| New Prometheus telemetry series | `crates/rk-telemetry/src/lib.rs` (additive `rk:*` series) | None | `rk-telemetry` tests, `spec_parity_http` |
| New verification gate | `testkit/src/recipe_testkit/gates/`, `cli.py`, `mock/server.py` | None | `make py-test selftest` |
