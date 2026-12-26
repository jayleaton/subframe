# SubFrame (`recipe-kit`)

[**SubFrame**](https://subframe.sh) is an inference engine framework (`0.x` preview) for building custom model cores in **any language with C11 FFI** behind a zero-overhead `v1.0-candidate` (pre-freeze) C11 ABI (`include/subframe_core.h`), paired with a Rust HTTP/SSE serving shell, continuous-batching scheduler, engine-agnostic verification harness (`recipe_testkit`), and strictly opt-in kernel primitives.

> **Status (`0.x` pre-freeze):** The C11 ABI in [`include/subframe_core.h`](include/subframe_core.h) is **`v1.0-candidate` (0.x pre-freeze)** until a full-weight production model recipe is ported with reference parity. `SfTopologyConfig` (multi-rank topology) and `vision_encode` (multimodal hooks) are **experimental** (subject to change before 1.0 freeze; HTTP vision ingress and multi-rank launch orchestration are planned for v1.1).

> **Using an AI coding agent?** Point it to [llms.txt](llms.txt), [AGENTS.md](AGENTS.md), [docs/agent/](docs/agent/abi-contract.md), and [skills/](skills/subframe-new-core/SKILL.md).

## Why SubFrame

Most serving stacks force custom kernels through Python wrappers, dynamic op registries, or framework-owned graph abstractions. SubFrame splits responsibility cleanly at a single coarse-grained batch step boundary:

- **Your model core owns the hot path**: weight loading, forward pass, custom CUDA/HIP/Metal/CPU kernels, quantization, KV/recurrent state layout, and graph capture. One C11 entrypoint (`sf_core_export_v1`) — zero per-op dynamic dispatch.
- **SubFrame owns the outer shell**: OpenAI-compatible text HTTP/SSE serving (`axum`), continuous batching & speculative decode orchestration (`Auto`/`Off`/`Mtp`/`Draft` + CopyIndex), Hugging Face `tokenizers` + `minijinja` Jinja chat templates (failing closed with HTTP `400` on unsupported multimodal/schema inputs), Rust safetensors header/index inspection (`rk-weights` / `subframe inspect`), KV prefix cache metadata & core spill hooks, Prometheus metrics, and verification gates.
- **Zero steady-state engine-thread heap allocations**: verified by counting-allocator tests (`ZERO_ALLOC_SCHEDULER_RECEIPT`) across steady-state plain decode, speculative `VERIFY_REPLAY`, native MTP, and seeded stochastic sampling ticks (HTTP parsing, tokenization, and request admission allocate normally; see [Request Lifecycle](docs/agent/request-lifecycle.md)).
- **Strictly opt-in primitives**: headers under `primitives/{common,cuda,hip,metal}` compile cleanly on CPU-only hosts with zero GPU SDK lock-in. Adopt any subset — or none at all.

## Two Ways to Run

### 1. Plugin Mode (`subframe` CLI + `subframe.toml`)

Build a shared library (`.so` / `.dylib`) exporting `const SfCoreVtableV1 *sf_core_export_v1(void)` using one of the four CI-verified starter templates (**C, C++, Rust, or Zig**) — or any other language with C11 FFI — and let `subframe` validate, benchmark, evaluate KL, and serve it.

```sh
# Build the SubFrame CLI
cargo build --bin subframe

# 60-second quickstart: scaffold, build, ABI-check, and serve a C11 core
./target/debug/subframe new my-core --lang c --backend cpu
cd my-core
make
../target/debug/subframe check-abi
../target/debug/subframe bench-decode --steps 64 --profile
../target/debug/subframe serve --port 8080
```

Test the running server:

```sh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/capabilities
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-core","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0.0,"stream":true}'
```

### 2. Library Mode (Rust `subframe::Server::builder(core)`)

Embed the full serving shell directly into a Rust binary with static linking (zero `dlopen`) or dynamic loading (`CoreSource::dynamic`):

```rust
use subframe::{Server, SpecMode};
use tokio::net::TcpListener;

let listener = TcpListener::bind("127.0.0.1:8080").await?;
let running = Server::builder(my_core::vtable())
    .model_dir("path/to/weights")
    .model_name("my-served-model")
    .max_batch_size(16)
    .max_context_tokens(8192)
    .spec_mode(SpecMode::Auto)
    .build()?
    .spawn_on(listener)?;
// ...
running.shutdown().await?;
```

See [docs/guide/rust-embedding.md](docs/guide/rust-embedding.md) and [crates/subframe/tests/library_mode.rs](crates/subframe/tests/library_mode.rs) for a complete runnable example.

## CI-Verified Starter Templates (`subframe new`)

These four starter templates (`c`, `cpp`, `rust`, `zig`) are scaffolded, compiled with their native toolchains, and validated with `subframe check-abi` on every `make check`:

| Language | Command | Supported `--backend` | Build Command | Output Library |
| --- | --- | --- | --- | --- |
| **C11** | `subframe new my-core --lang c` | `cpu`, `cuda` | `make` (`make BACKEND=cuda`) | `./libmy_core.{so,dylib}` |
| **C++17** | `subframe new my-core --lang cpp` | `cpu`, `cuda`, `hip`, `metal` | `make` (`make BACKEND=hip`) | `./libmy_core.{so,dylib}` |
| **Rust** | `subframe new my-core --lang rust` | `cpu`, `cuda`, `hip`, `metal` | `cargo build` | `target/debug/libmy_core.{so,dylib}` |
| **Zig** | `subframe new my-core --lang zig` | `cpu`, `cuda`, `hip`, `metal` | `zig build` | `zig-out/lib/libmy_core.{so,dylib}` |

Any language with C11 FFI can implement the same ABI; [Any-Language C11 ABI Spec](docs/agent/any-language-abi.md) includes unverified FFI checklists for Go, Swift, Mojo, and Python/Cython (not tested in CI).

## `subframe` CLI & HTTP Surface

- **CLI subcommands**: `new`, `check-abi`, `serve`, `bench-decode`, `kl-eval`, `capabilities`, `inspect`, `gate`, `info`.
- **Canonical HTTP/SSE endpoints**: `GET /health`, `GET /metrics`, `GET /v1/load`, `GET /v1/models`, `GET /v1/capabilities`, `POST /tokenize`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /v1/internal/teacher_force`, `POST /v1/internal/reload` (requires `--allow-reload`).

## Verification & Local CI

```sh
# Full local CI (Rust, ABI header, primitives, all 4 templates, example CPU smoke, testkit, selftest, hygiene)
make check

# Run every verification gate on clean + planted-fault stand-in
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# Full tree + git history public-identifier hygiene check
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .
```

## Documentation

| Track | Files |
| --- | --- |
| **Agent-First Reference** | [llms.txt](llms.txt) · [AGENTS.md](AGENTS.md) · [ABI Contract](docs/agent/abi-contract.md) · [Any-Language ABI](docs/agent/any-language-abi.md) · [CLI & Manifest](docs/agent/cli-and-manifest.md) · [Request Lifecycle](docs/agent/request-lifecycle.md) · [Extensibility Recipes](docs/agent/extensibility-recipes.md) · [Failure Modes](docs/agent/failure-modes.md) · [Verification](docs/agent/verification.md) |
| **Drop-In Agent Skills** | [subframe-new-core](skills/subframe-new-core/SKILL.md) · [subframe-verify](skills/subframe-verify/SKILL.md) · [subframe-primitives](skills/subframe-primitives/SKILL.md) · [subframe-rust-embed](skills/subframe-rust-embed/SKILL.md) |
| **Hand-Coder Guides** | [Getting Started](docs/guide/getting-started.md) · [Writing a Core](docs/guide/writing-a-core.md) · [Rust Embedding](docs/guide/rust-embedding.md) · [Opt-In Primitives](docs/guide/primitives.md) · [Verification & Benchmarking](docs/guide/verification-and-benchmarking.md) |
| **Subsystem Docs** | [CONTRIBUTING.md](CONTRIBUTING.md) · [primitives/README.md](primitives/README.md) · [hardware/README.md](hardware/README.md) |
