---
name: subframe-rust-embed
description: "Embed SubFrame's OpenAI-compatible HTTP/SSE serving shell in a Rust binary or Axum service via subframe::Server::builder(core)."
---

# SubFrame: Embed the Serving Shell in Rust

Use this skill when embedding SubFrame directly in a Rust binary (library mode) instead of running the standalone `subframe serve` CLI.

Source of truth: [`crates/subframe/src/lib.rs`](../../crates/subframe/src/lib.rs), [`crates/subframe/src/ports.rs`](../../crates/subframe/src/ports.rs), [`crates/subframe/src/builder.rs`](../../crates/subframe/src/builder.rs), [`crates/subframe/examples/custom_adapters.rs`](../../crates/subframe/examples/custom_adapters.rs), and [`crates/subframe/tests/ports_and_adapters.rs`](../../crates/subframe/tests/ports_and_adapters.rs).

## 1. Add Dependencies

```toml
[dependencies]
# In-workspace path (for external/out-of-tree crates, point to "<path-to-subframe>/crates/subframe")
subframe = { path = "crates/subframe" }
tokio = { version = "1", features = ["rt-multi-thread", "net", "macros", "signal"] }

# Optional: only needed if you want to smoke-test with `rk_mock_core::vtable()`
# (rk-mock-core is not re-exported by `subframe` so production binaries stay lean)
# rk-mock-core = { path = "crates/rk-mock-core" }
```

Top-level `subframe::*` re-exports:

```rust
use subframe::{
    CoreLibrary, CoreSource, DrafterLoadConfig, KvBudget, SfCoreVtableV1,
    MetricsRegistry, MockTokenizer, Server, SpecMode, Tokenizer, TokenizerConfig,
};
```

`subframe::axum` is also re-exported (use it with `server.router()` to avoid `axum` version skew).

## 2. Choose a `CoreSource`

`Server::builder(core)` accepts anything implementing `Into<CoreSource>`:
- **Static vtable (zero `dlopen`)**: `let src = unsafe { subframe::CoreSource::from_static_vtable(my_core::vtable()) }?;` (or `rk_mock_core::vtable()` when `rk-mock-core` is added above).
- **Dynamic shared library**: `let src = unsafe { subframe::CoreSource::dynamic("./libmy_core.so") }?;`
- **Pre-loaded `Arc<CoreLibrary>`**: pass `Arc<subframe::CoreLibrary>`.

## 3. Configure & Boot `subframe::Server`

```rust
use subframe::{CoreSource, DrafterLoadConfig, KvBudget, Server, SpecMode};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:8080").await?;
    let core = unsafe { CoreSource::from_static_vtable(my_core::vtable()) }?;

    let running = Server::builder(core)
        .model_dir("path/to/weights")          // requires tokenizer.json for real dirs; MockTokenizer only for mock sentinels or .tokenizer(...)
        .model_name("my-embedded-model")       // overrides /v1/models ID (default: core model_id)
        .device(0)
        .max_batch_size(16)                    // >= 1
        .max_context_tokens(8192)              // >= 1 (clamped to core max_seq_len if > 0)
        .spec_mode(SpecMode::Auto)             // Auto | Off | Mtp | Draft
        .prefill_chunks(8192, 1536)            // (cold, mixed), both >= 1
        .kv_budget(KvBudget {
            device_bytes: 16 << 30,
            host_ram_bytes: 32 << 30,
            nvme_bytes: 0,
        })
        .allow_reload(false)                   // true unlocks POST /v1/internal/reload
        .build()?
        .spawn_on(listener)?;

    println!("serving on http://{}", running.local_addr());
    tokio::signal::ctrl_c().await?;
    running.shutdown().await?;
    Ok(())
}
```

### Optional Builder Methods & Swappable Ports (`subframe::ports::*`)

Every shell subsystem has a trait **Port** and a shipped zero-config **Default Adapter** re-exported under `subframe::ports::*`:

- **Model Core & KV Port**: `CoreSource` / `SfCoreVtableV1` (`include/subframe_core.h`) + `InferenceBackend` (`Server::builder(core)` / `Server::from_state(...)`) — per-slot KV/SSM/hybrid layouts stay 100% opaque behind `slot_id`.
- **KV Spill / Prefix Store Port**: `.kv_spill_store(Arc<dyn KvSpillStore>)` (default: `CoreKvSpillStore`).
- **Tokenizer & Prompt Formatter Port**: `.tokenizer(Arc<dyn Tokenizer>, TokenizerConfig)` (default: `HfTokenizer` / `MockTokenizer`) and `.prompt_formatter(Arc<dyn PromptFormatter>)` (default: `JinjaPromptFormatter`).
- **Output / Tool & Reasoning Codec Port**: `.output_codec(Arc<dyn OutputCodec>)` (default: `DefaultOutputCodec`).
- **Scheduler / Speculation Policy Port**: `.scheduler_policy(Arc<dyn SchedulerPolicy>)` (default: `DefaultSchedulerPolicy`; keep callbacks allocation-free to preserve zero-alloc `Scheduler::tick()`).

Other builder options:
- `.aux_dir(dir)` / `.spill_dir(dir)`: forwarded to `SfWeightLoadParams`.
- `.drafter(DrafterLoadConfig { drafter_dir, max_draft_width, flags })`: ignored when `SpecMode::Off` or `SpecMode::Mtp`.
- `.core_options_json(json)`: forwarded to `SfCoreCreateParams.core_options_json`.
- `.metrics(Arc<MetricsRegistry>)`: share an existing Prometheus metrics registry.
- `.bind_addr("127.0.0.1:8080")`: used by `server.serve(shutdown_future).await`.

### Mounting into an Existing Axum Application

Use the re-exported `subframe::axum` crate so router types match with zero version skew:

```rust
let sf_router: subframe::axum::Router = server.router();
let app = subframe::axum::Router::new().merge(sf_router);
```

This mounts all 10 canonical endpoints (`/health`, `/metrics`, `/v1/load`, `/v1/models`, `/v1/capabilities`, `/tokenize`, `/v1/completions`, `/v1/chat/completions`, `/v1/internal/teacher_force`, `/v1/internal/reload`) inside your own Axum service.

## 4. Verification Checklist

- [ ] Run `cargo test -p subframe` (exercises `library_mode` and `ports_and_adapters`).
- [ ] Run `cargo run -p subframe --example custom_adapters` when swapping custom adapters.
- [ ] Verify `GET /health`, `GET /v1/models`, `GET /v1/capabilities`, and `POST /v1/chat/completions` (both `stream: false` and `stream: true` ending in `data: [DONE]`).
- [ ] Verify graceful shutdown via `RunningServer::shutdown().await` (or `shutdown` future in `serve`/`serve_on`).
- [ ] Before shipping or cutting a release candidate, follow the canonical release verification workflow in [`subframe-verify`](../subframe-verify/SKILL.md) (fail-closed `subframe gate --release-candidate`, independent-reference KL + precision matrix, negative controls, and `make publish-check-history`).
