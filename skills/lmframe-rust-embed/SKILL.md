---
name: lmframe-rust-embed
description: "Embed LmFrame's OpenAI-compatible HTTP/SSE serving shell in a Rust binary or Axum service via lmframe::Server::builder(core)."
---

# LmFrame: Embed the Serving Shell in Rust

Use this skill when embedding LmFrame directly in a Rust binary (library mode) instead of running the standalone `lmf serve` CLI.

Source of truth: [`crates/lmframe/src/lib.rs`](../../crates/lmframe/src/lib.rs), [`crates/lmframe/src/server.rs`](../../crates/lmframe/src/server.rs), and [`crates/lmframe/tests/library_mode.rs`](../../crates/lmframe/tests/library_mode.rs).

## 1. Add Dependencies

```toml
[dependencies]
# In-workspace path (for external/out-of-tree crates, point to "<path-to-recipe-kit>/crates/lmframe")
lmframe = { path = "crates/lmframe" }
tokio = { version = "1", features = ["rt-multi-thread", "net", "macros", "signal"] }

# Optional: only needed if you want to smoke-test with `rk_mock_core::vtable()`
# (rk-mock-core is not re-exported by `lmframe` so production binaries stay lean)
# rk-mock-core = { path = "crates/rk-mock-core" }
```

Top-level `lmframe::*` re-exports:

```rust
use lmframe::{
    CoreLibrary, CoreSource, DrafterLoadConfig, KvBudget, LmfCoreVtableV1,
    MetricsRegistry, MockTokenizer, Server, SpecMode, Tokenizer, TokenizerConfig,
};
```

`lmframe::axum` is also re-exported (use it with `server.router()` to avoid `axum` version skew).

## 2. Choose a `CoreSource`

`Server::builder(core)` accepts anything implementing `Into<CoreSource>`:
- **Static vtable (zero `dlopen`)**: pass `&'static LmfCoreVtableV1` (e.g. `my_core::vtable()`, or `rk_mock_core::vtable()` when `rk-mock-core` is added above).
- **Dynamic shared library**: `let src = unsafe { lmframe::CoreSource::dynamic("./libmy_core.so") }?;`
- **Pre-loaded `Arc<CoreLibrary>`**: pass `Arc<lmframe::CoreLibrary>`.

## 3. Configure & Boot `lmframe::Server`

```rust
use lmframe::{DrafterLoadConfig, KvBudget, Server, SpecMode};
use tokio::net::TcpListener;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let listener = TcpListener::bind("127.0.0.1:8080").await?;

    let running = Server::builder(my_core::vtable())
        .model_dir("path/to/weights")          // loads tokenizer.json if present, else MockTokenizer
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

### Optional Builder Methods
- `.aux_dir(dir)` / `.spill_dir(dir)`: forwarded to `LmfWeightLoadParams`.
- `.drafter(DrafterLoadConfig { drafter_dir, max_draft_width, flags })`: ignored when `SpecMode::Off` or `SpecMode::Mtp`.
- `.core_options_json(json)`: forwarded to `LmfCoreCreateParams.core_options_json`.
- `.tokenizer(Arc<dyn Tokenizer>, TokenizerConfig)`: supply a custom tokenizer instead of auto-loading `tokenizer.json`.
- `.metrics(Arc<MetricsRegistry>)`: share an existing Prometheus metrics registry.
- `.bind_addr("127.0.0.1:8080")`: used by `server.serve(shutdown_future).await`.

### Mounting into an Existing Axum Application

Use the re-exported `lmframe::axum` crate so router types match with zero version skew:

```rust
let lmf_router: lmframe::axum::Router = server.router();
let app = lmframe::axum::Router::new().merge(lmf_router);
```

This mounts all 10 canonical endpoints (`/health`, `/metrics`, `/v1/load`, `/v1/models`, `/v1/capabilities`, `/tokenize`, `/v1/completions`, `/v1/chat/completions`, `/v1/internal/teacher_force`, `/v1/internal/reload`) inside your own Axum service.

## 4. Verification Checklist

- [ ] Run `cargo test -p lmframe` (exercises `library_mode_server_serves_health_models_and_chat_completions`).
- [ ] Verify `GET /health`, `GET /v1/models`, `GET /v1/capabilities`, and `POST /v1/chat/completions` (both `stream: false` and `stream: true` ending in `data: [DONE]`).
- [ ] Verify graceful shutdown via `RunningServer::shutdown().await` (or `shutdown` future in `serve`/`serve_on`).
