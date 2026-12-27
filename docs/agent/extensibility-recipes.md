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

## 4. Extensibility Matrix

| Extension Surface | Where It Lives | v1.0 Binary ABI Impact | Primary Verification Gate |
| --- | --- | --- | --- |
| New hardware backend | `primitives/<be>/`, `hardware/*.toml`, `rk-abi/consts.rs`, `rk-cli/new_cmd.rs` | None (enum value + inspectable unknown ID) | `c_abi_parity`, `primitives-check`, `templates-check` |
| New model architecture | Core library behind `sf_core_export_v1` + `core_options_json` | None | `subframe check-abi`, `subframe kl-eval`, `subframe gate` |
| New quantization format | `SfWeightFormat` (`SF_FMT_CUSTOM` or new enum) + core kernels | None | `subframe check-abi`, `subframe kl-eval` |
| New external drafter | Core `draft_*` vtable hooks + `SF_CORE_CAP_EXT_DRAFTER` | None | `rk-scheduler` parity & width tests, `subframe gate` |
| New multimodal encoder | Experimental ABI `vision_*` hooks + `SF_CORE_CAP_VISION_ENCODE` (ABI-level only; HTTP multimodal ingress planned for v1.1 — HTTP server currently returns `400` on image/audio parts) | Experimental (pre-freeze) | `subframe check-abi`, `rk-scheduler` prefix tests |
| Non-LLM execution kind (`DIFFUSION`, `AUDIO_ENCODER`, `TTS_CODEC`) | `sf_core_query_extension_v1` extension vtable | None (additive symbol) | `abi_hardening` extension query tests |
| New starter language | `templates/<lang>/`, `LANG_SPECS` in `rk-cli/new_cmd.rs`, `Makefile` | None | `templates-check`, `c_abi_parity` |
| New speculation / sampling policy | `rk-scheduler` (`SpeculationLimits`, `SamplingPolicy`, `SpecMode`) | None | `spec_width_limits`, `zero_alloc_scheduler` |
| New Prometheus telemetry series | `crates/rk-telemetry/src/lib.rs` (additive `rk:*` series) | None | `rk-telemetry` tests, `spec_parity_http` |
| New verification gate | `testkit/src/recipe_testkit/gates/`, `cli.py`, `mock/server.py` | None | `make py-test selftest` |
