# Embedding SubFrame in Rust (Library Mode)

If you are building a Rust service, desktop runtime, or custom binary, you do not need to shell out to `subframe serve`. The [`crates/subframe`](../../crates/subframe/src/lib.rs) umbrella crate exposes the entire serving shell through `subframe::Server::builder(core)`.

## 1. Dependencies

Add `subframe` and `tokio` to your `Cargo.toml`:

```toml
[dependencies]
subframe = { path = "crates/subframe" } # or "/path/to/recipe-kit/crates/subframe" out-of-tree
tokio = { version = "1", features = ["rt-multi-thread", "net", "macros", "signal"] }

# Optional: add rk-mock-core for quick smoke tests using rk_mock_core::vtable()
# rk-mock-core = { path = "crates/rk-mock-core" }
```

`subframe` also re-exports `subframe::axum` (matching the shell's exact `axum` version) and every subsystem crate under ergonomic module names:
`subframe::abi`, `subframe::scheduler`, `subframe::http`, `subframe::kv`, `subframe::tokenizer`, `subframe::weights` (Rust safetensors header/index reader used by `subframe inspect`; cores own runtime weight loading), and `subframe::telemetry`.

## 2. Static Linking vs. Dynamic Loading (`CoreSource`)

`Server::builder` accepts anything implementing `Into<CoreSource>`:

### Option A: Static Vtable (Zero `dlopen`, Single Binary)

Link your Rust (or C/C++ staticlib) core directly and wrap `&'static SfCoreVtableV1` with `unsafe { CoreSource::from_static_vtable(...) }`:

```rust
use subframe::{CoreSource, Server, SpecMode};

let core = unsafe { CoreSource::from_static_vtable(my_core::vtable()) }?;
let server = Server::builder(core)
    .model_dir("weights/my-model")
    .model_name("my-model")
    .max_batch_size(16)
    .max_context_tokens(8192)
    .spec_mode(SpecMode::Auto)
    .build()?;
```

### Option B: Dynamic Shared Library (`CoreSource::dynamic`)

Load any `.so` or `.dylib` built in C, C++, Rust, Zig (CI-verified starter templates) or any other language with C11 FFI:

```rust
use subframe::{CoreSource, Server};

let core = unsafe { CoreSource::dynamic("./libmy_core.so") }?;
let server = Server::builder(core)
    .model_dir("weights/my-model")
    .bind_addr("127.0.0.1:8080")
    .build()?;
```

`CoreSource::dynamic` resolves `sf_core_export_v1`, validates `struct_size`, ABI major version, all 18 required vtable functions, and optional hook-group completeness before `build()` runs.

## 3. Configuring Budgets, Speculation & Tokenizer

```rust
use subframe::{CoreSource, DrafterLoadConfig, KvBudget, Server, SpecMode};

let core = unsafe { CoreSource::from_static_vtable(my_core::vtable()) }?;
let server = Server::builder(core)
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

- **Automatic tokenizer loading**: if `<model_dir>/tokenizer.json` exists, `build()` loads it via Hugging Face `tokenizers` and renders chat templates (`tokenizer_config.json` / `chat_template.jinja`) with `minijinja` automatically (failing closed with HTTP `400` on unsupported multimodal/schema inputs). For real `model_dir` paths, `build()` fails closed if `tokenizer.json` is missing or invalid instead of silently falling back; `MockTokenizer` is used only for mock sentinel paths (`"mock"`, `"mock/weights"`, `""`) or when explicitly injected via `.tokenizer(arc_tok, tok_cfg)`.
- **Metrics sharing**: pass `.metrics(Arc<MetricsRegistry>)` to combine SubFrame's Prometheus metrics with your own telemetry.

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

Use the re-exported `subframe::axum` to avoid `axum` version skew:

```rust
let sf_router: subframe::axum::Router = server.router();
let app = subframe::axum::Router::new()
    .merge(sf_router);
```

Unlike `RunningServer::shutdown().await` (returned by `server.spawn_on(listener)`), `Server` itself does not expose a `.shutdown()` method: when mounting `server.router()`, both `Server` and any cloned `Router` hold an `Arc` to the scheduler backend, and the dedicated engine thread shuts down cleanly on drop once both `Server` and the mounted router are dropped.

## 5. Ports & Adapters (Swapping Any Shell Subsystem)

Every major serving subsystem in SubFrame is modeled as a **Port** (an explicit C11 ABI boundary or Rust trait) paired with a zero-config shipped **Default Adapter**. Existing `Server::builder(core)` callers inherit every default adapter automatically, and you can replace any single port (or all five) without modifying the shell or your model core.

Import all port traits and default adapters from `subframe::ports::*`:

| Port | Trait / ABI Boundary | Shipped Default Adapter | Builder Hook |
| --- | --- | --- | --- |
| **Model Core & KV** | C11 `SfCoreVtableV1` (`include/subframe_core.h`) + `sf_core_query_extension_v1` + `CoreSource` / `InferenceBackend` | Any C/C++/Rust/Zig core (`rk-mock-core` for tests) | `Server::builder(core)` / `Server::from_state(...)` |
| **KV Spill / Prefix Store** | `KvSpillStore` (`rk-kv`) | `CoreKvSpillStore` (delegates to core `slot_spill`/`slot_restore`) | `.kv_spill_store(Arc<dyn KvSpillStore>)` |
| **Tokenizer & Prompt Formatter** | `Tokenizer` + `PromptFormatter` (`rk-tokenizer`) | `HfTokenizer` / `MockTokenizer` + `JinjaPromptFormatter` | `.tokenizer(...)`, `.prompt_formatter(Arc<dyn PromptFormatter>)` |
| **Output / Tool & Reasoning Codec** | `OutputCodec` + `OutputCodecStream` (`rk-server`) | `DefaultOutputCodec` (think-tag & tool-call parser) | `.output_codec(Arc<dyn OutputCodec>)` |
| **Scheduler / Speculation Policy** | `SchedulerPolicy` (`rk-scheduler`) | `DefaultSchedulerPolicy` (FIFO + adaptive draft width) | `.scheduler_policy(Arc<dyn SchedulerPolicy>)` |

### Why exotic KV layouts need zero shell edits

The **Model Core & KV Port** treats per-request state strictly as an opaque `slot_id` (`u32`). Whether your model uses standard paged GQA KV, compressed latent KV, sliding-window caches, recurrent state-space matrices, `conv1d` rings, or hybrid combinations, the entire layout stays private inside the Model Core behind `slot_alloc` / `slot_free` / `slot_clone_cow` / `slot_snapshot` / `slot_rollback` / `step()`.

### Zero-allocation hot path for `SchedulerPolicy`

`SchedulerPolicy` callbacks (`select_next_admission`, `prefill_chunk_budget`, `select_decode_route`, `select_draft_width`, `on_verify_observation`) execute on the dedicated engine thread using caller-owned scratch slices and value types (`Copy` contexts, `&[WaitingCandidate]`). Keep custom `SchedulerPolicy` implementations allocation-free so steady-state `Scheduler::tick()` stays at **0 heap allocations** (verified by `cargo test -p rk-scheduler --test zero_alloc_scheduler`).

### Swapping custom adapters on `Server::builder(core)`

```rust
use std::sync::Arc;
use subframe::ports::{
    CoreSource, KvSpillStore, OutputCodec, PromptFormatter, SchedulerPolicy, Tokenizer,
    TokenizerConfig,
};
use subframe::{Server, SpecMode};

let core = unsafe { CoreSource::dynamic("./libmy_core.so") }?;
let server = Server::builder(core)
    .model_name("my-custom-engine")
    .spec_mode(SpecMode::Auto)
    .tokenizer(my_tokenizer as Arc<dyn Tokenizer>, TokenizerConfig::without_template())
    .prompt_formatter(my_formatter as Arc<dyn PromptFormatter>)
    .output_codec(my_codec as Arc<dyn OutputCodec>)
    .kv_spill_store(my_spill_store as Arc<dyn KvSpillStore>)
    .scheduler_policy(my_policy as Arc<dyn SchedulerPolicy>)
    .build()?;
```

See the full runnable example in [`crates/subframe/examples/custom_adapters.rs`](../../crates/subframe/examples/custom_adapters.rs) (`cargo run -p subframe --example custom_adapters`) and the end-to-end HTTP/SSE integration tests in [`crates/subframe/tests/library_mode.rs`](../../crates/subframe/tests/library_mode.rs) and [`crates/subframe/tests/ports_and_adapters.rs`](../../crates/subframe/tests/ports_and_adapters.rs) (`cargo test -p subframe`).
