# Embedding LmFrame in Rust (Library Mode)

If you are building a Rust service, desktop runtime, or custom binary, you do not need to shell out to `lmf serve`. The [`crates/lmframe`](../../crates/lmframe/src/lib.rs) umbrella crate exposes the entire serving shell through `lmframe::Server::builder(core)`.

## 1. Dependencies

Add `lmframe` and `tokio` to your `Cargo.toml`:

```toml
[dependencies]
lmframe = { path = "crates/lmframe" } # or "/path/to/recipe-kit/crates/lmframe" out-of-tree
tokio = { version = "1", features = ["rt-multi-thread", "net", "macros", "signal"] }

# Optional: add rk-mock-core for quick smoke tests using rk_mock_core::vtable()
# rk-mock-core = { path = "crates/rk-mock-core" }
```

`lmframe` also re-exports `lmframe::axum` (matching the shell's exact `axum` version) and every subsystem crate under ergonomic module names:
`lmframe::abi`, `lmframe::scheduler`, `lmframe::http`, `lmframe::kv`, `lmframe::tokenizer`, `lmframe::weights`, and `lmframe::telemetry`.

## 2. Static Linking vs. Dynamic Loading (`CoreSource`)

`Server::builder` accepts anything implementing `Into<CoreSource>`:

### Option A: Static Vtable (Zero `dlopen`, Single Binary)

Link your Rust (or C/C++ staticlib) core directly and pass `&'static LmfCoreVtableV1`:

```rust
use lmframe::{Server, SpecMode};

let server = Server::builder(my_core::vtable())
    .model_dir("weights/my-model")
    .model_name("my-model")
    .max_batch_size(16)
    .max_context_tokens(8192)
    .spec_mode(SpecMode::Auto)
    .build()?;
```

### Option B: Dynamic Shared Library (`CoreSource::dynamic`)

Load any `.so` or `.dylib` built in C, C++, Rust, Zig, Go, Swift, or Mojo:

```rust
use lmframe::{CoreSource, Server};

let core = unsafe { CoreSource::dynamic("./libmy_core.so") }?;
let server = Server::builder(core)
    .model_dir("weights/my-model")
    .bind_addr("127.0.0.1:8080")
    .build()?;
```

`CoreSource::dynamic` resolves `lmf_core_export_v1`, validates `struct_size`, ABI major version, all 18 required vtable functions, and optional hook-group completeness before `build()` runs.

## 3. Configuring Budgets, Speculation & Tokenizer

```rust
use lmframe::{DrafterLoadConfig, KvBudget, Server, SpecMode};

let server = Server::builder(my_core::vtable())
    .model_dir("weights/my-model")
    .aux_dir("weights/aux")
    .spill_dir("/tmp/kv-spill")
    .device(0)
    .max_batch_size(16)
    .max_context_tokens(32_768)
    .prefill_chunks(8192, 1536) // (cold, mixed)
    .kv_budget(KvBudget {
        device_bytes: 24 << 30,
        host_ram_bytes: 32 << 30,
        nvme_bytes: 64 << 30,
    })
    .spec_mode(SpecMode::Auto)
    .drafter(DrafterLoadConfig {
        drafter_dir: "weights/drafter".to_string(),
        max_draft_width: 0, // 0 = drafter default
        flags: 0,
    })
    .core_options_json(r#"{"graph_cache":true}"#)
    .allow_reload(false)
    .build()?;
```

- **Automatic tokenizer loading**: if `<model_dir>/tokenizer.json` exists, `build()` loads the Hugging Face tokenizer and chat template (`tokenizer_config.json` / `chat_template.jinja`) automatically. Otherwise it falls back to `MockTokenizer`. Pass `.tokenizer(arc_tok, tok_cfg)` to override.
- **Metrics sharing**: pass `.metrics(Arc<MetricsRegistry>)` to combine LmFrame's Prometheus metrics with your own telemetry.

## 4. Running the Server (Three Patterns)

### Pattern 1: Foreground with Graceful Shutdown (`serve`)

```rust
server
    .serve(async {
        let _ = tokio::signal::ctrl_c().await;
    })
    .await?;
```

### Pattern 2: Background Task on an Ephemeral or Pre-Bound Listener (`spawn_on`)

Ideal for integration tests and multi-service daemons:

```rust
use tokio::net::TcpListener;

let listener = TcpListener::bind("127.0.0.1:0").await?;
let running = server.spawn_on(listener)?;
let addr = running.local_addr();
println!("listening on http://{addr} ({})", running.metadata().backend_name());

// ... send requests ...

running.shutdown().await?;
```

### Pattern 3: Mount into an Existing Axum Service (`router`)

Use the re-exported `lmframe::axum` to avoid `axum` version skew:

```rust
let lmf_router: lmframe::axum::Router = server.router();
let app = lmframe::axum::Router::new()
    .merge(lmf_router);
```

Unlike `RunningServer::shutdown().await` (returned by `server.spawn_on(listener)`), `Server` itself does not expose a `.shutdown()` method: when mounting `server.router()`, both `Server` and any cloned `Router` hold an `Arc` to the scheduler backend, and the dedicated engine thread shuts down cleanly on drop once both `Server` and the mounted router are dropped.

See the full runnable integration test in [`crates/lmframe/tests/library_mode.rs`](../../crates/lmframe/tests/library_mode.rs) (`cargo test -p lmframe`).
