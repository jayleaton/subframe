<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/subframe-mark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/subframe-mark-light.svg">
    <img src="docs/assets/subframe-mark-light.svg" alt="SubFrame logo" width="96" height="96">
  </picture>
</div>

# SubFrame (`recipe-kit`)

<div align="center">
  <a href="https://subframe.sh"><img src="https://img.shields.io/badge/Website-subframe.sh-174e99" alt="Website: subframe.sh"></a>
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&amp;logoColor=white" alt="Follow @jayleaton on X"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&amp;logoColor=black" alt="Buy Me a Coffee"></a>
</div>

[**SubFrame**](https://subframe.sh) is an inference engine framework (`0.x` preview) for building custom model cores in **any language with C11 FFI** behind a zero-overhead `v1.0-candidate` (pre-freeze) C11 ABI ([`include/subframe_core.h`](include/subframe_core.h)), paired with a Rust HTTP/SSE serving shell, continuous-batching scheduler, strictly opt-in kernel primitives, and an engine-agnostic verification harness (`recipe_testkit`).

> **Status (`0.x` pre-freeze):** The C11 ABI in [`include/subframe_core.h`](include/subframe_core.h) is **`v1.0-candidate` (0.x pre-freeze)** until a full-weight production model recipe is ported with reference parity. `SfTopologyConfig` (multi-rank topology) and `vision_encode` (multimodal hooks) are **experimental** (subject to change before 1.0 freeze): HTTP vision ingress is planned for v1.1, while multi-rank control-plane orchestration (`subframe serve` / `subframe worker`) is implemented and mock-verified on loopback (GPU data-plane collectives remain core-owned and are not GPU-CI-verified).

> **Using an AI coding agent?** Point it to [llms.txt](llms.txt), [AGENTS.md](AGENTS.md), [docs/agent/](docs/agent/abi-contract.md), and [skills/](skills/subframe-new-core/SKILL.md).

## Why SubFrame

Most serving stacks force custom kernels through Python wrappers, dynamic op registries, or framework-owned graph abstractions. SubFrame splits responsibility cleanly at a single coarse-grained batch `step()` boundary:

```text
  OpenAI HTTP/SSE Client
          │
          ▼
  Rust Shell (rk-server + rk-scheduler + rk-tokenizer + rk-kv + rk-telemetry)
          │   coarse-grained C11 ABI (include/subframe_core.h v1.0-candidate)
          ▼
  Your Model Core (.so / .dylib / static Rust vtable) + strictly opt-in primitives/
```

- **Your model core owns the hot path**: weight loading, forward pass, custom CUDA/HIP/Metal/CPU kernels, quantization, KV/recurrent state layout, and graph capture behind one C11 entrypoint (`sf_core_export_v1`) — zero per-op dynamic dispatch.
- **SubFrame owns the outer shell**: OpenAI-compatible text HTTP/SSE serving (`axum`), continuous batching & speculative decode orchestration (`Auto`/`Off`/`Mtp`/`Draft` + CopyIndex), Hugging Face `tokenizers` + `minijinja` Jinja chat templates (failing closed with HTTP `400` on unsupported multimodal/schema inputs), Rust safetensors header/index inspection (`rk-weights` / `subframe inspect`), KV prefix cache metadata & core spill hooks, Prometheus metrics, and verification gates.
- **Zero steady-state engine-thread heap allocations**: verified by counting-allocator tests (`ZERO_ALLOC_SCHEDULER_RECEIPT`) across steady-state plain decode, speculative `VERIFY_REPLAY`, native MTP, and seeded stochastic sampling ticks (HTTP parsing, tokenization, and request admission allocate normally; see [Request Lifecycle](docs/agent/request-lifecycle.md)).
- **Strictly opt-in primitives**: headers under [`primitives/`](primitives/README.md) (`common`, `cuda`, `hip`, `metal`) compile cleanly on CPU-only hosts with zero GPU SDK lock-in. Adopt any subset — or none at all.
- **Ports & Adapters (zero shell forks)**: every major shell subsystem is an explicit port under [`subframe::ports::*`](crates/subframe/src/ports.rs) — Model Core & KV (`SfCoreVtableV1` + opaque `slot_id`), KV spill/prefix store, tokenizer & prompt formatter, output/tool/reasoning codec, and scheduler/speculation policy — each with a zero-config shipped default adapter that can be swapped on `Server::builder(core)` without touching the shell or model core. Run the full example in [`crates/subframe/examples/custom_adapters.rs`](crates/subframe/examples/custom_adapters.rs) (`cargo run -p subframe --example custom_adapters`).

## 60-Second Quickstart

### 1. Plugin Mode (`subframe` CLI + `subframe.toml`)

Scaffold a shared-library core in **C, C++, Rust, or Zig**, compile it with its native toolchain, validate the ABI, inspect capabilities, microbenchmark decode, check KL parity, serve OpenAI HTTP/SSE, and run a correctness gate:

```sh
# Build the SubFrame CLI
cargo build --bin subframe

# Scaffold, compile, validate, and benchmark a starter Rust core (default)
./target/debug/subframe new my-core
cd my-core
cargo build
../target/debug/subframe check-abi
../target/debug/subframe capabilities
../target/debug/subframe bench-decode --steps 64 --profile

# Verify float64 teacher-forced KL self-consistency on the built-in mock core
# (your own core unlocks kl-eval once it advertises SF_CORE_CAP_LOGITS_TOPK)
../target/debug/subframe kl-eval --core mock --ref-core mock --mode decode --tokens 64

# Run the built-in quick correctness gate (clean stand-in mock server)
../target/debug/subframe gate --mock --quick

# Serve your compiled core over OpenAI-compatible HTTP/SSE
../target/debug/subframe serve --port 8080
```

Query the running server from a second terminal:

```sh
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/capabilities
curl -N -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-core","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0.0,"stream":true}'
```

### 2. Library Mode (Rust `subframe::Server::builder(core)`)

Embed the full serving shell directly into a Rust binary with static linking (zero `dlopen`) or dynamic loading (`CoreSource::dynamic`):

```rust
use subframe::{CoreSource, Server, SpecMode};
use tokio::net::TcpListener;

let listener = TcpListener::bind("127.0.0.1:8080").await?;
let core = unsafe { CoreSource::from_static_vtable(my_core::vtable()) }?;
let running = Server::builder(core)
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

See [docs/guide/rust-embedding.md](docs/guide/rust-embedding.md), [crates/subframe/examples/custom_adapters.rs](crates/subframe/examples/custom_adapters.rs) (Ports & Adapters), and [crates/subframe/tests/library_mode.rs](crates/subframe/tests/library_mode.rs) for complete runnable examples.

## Reference Example Cores

Beyond the minimal `subframe new` starter templates, [`examples/`](examples/) ships two full-featured reference model cores built directly against `include/subframe_core.h` and exercised on every `make examples-check`:

| Example Core | Language / Target | Architecture & ABI Highlights |
| --- | --- | --- |
| **Hybrid GQA + Gated DeltaNet Core** | Zig 0.17 (CPU) | 24-layer 3:1 hybrid backbone (18 recurrent Gated DeltaNet + 6 full GQA with output gating & partial NeoX RoPE); zero-copy POSIX `mmap` single/multi-shard `.safetensors` loader supporting BF16/F16/F32 dense and MLX affine 4-bit/8-bit quantized checkpoints; full `SF_CORE_CAP_LOGITS_TOPK` (FP64 LSE), `SF_CORE_CAP_SLOT_COW`, `SF_STATE_RECURRENT_REPLAY` partial-accept replay, phase profiling, and deterministic CPU smoke mode |
| **Hybrid Sparse MoE Core** | C11 / CUDA (`BACKEND=cpu\|cuda`) | 40-layer hybrid backbone (30 Gated DeltaNet + 10 GQA, 256-expert top-8 Sparse MoE + shared expert, hashed n-gram Per-Layer Embedding); adopts opt-in `primitives/cuda/` and `primitives/common/` headers (`sf_cuda_loader`, `sf_cuda_caps`, `sf_cuda_graph_cache`, `sf_mmap_weights`, `sf_arena`, `sf_phase_timer`); dual CPU ABI smoke and CUDA FP8/BF16 builds |

Build, unit-test (`zig build test` and C loader/replay tests), and ABI/KL smoke-test all reference cores on any CPU host with `BACKEND=cpu` (no checkpoint download or GPU required; CUDA `.cu`/`.cuh` kernels are not built in CPU CI):

```sh
ls examples/
make examples-check
```

See each directory's `README.md`, `Makefile`, and `subframe.toml` under [`examples/`](examples/) for checkpoint loading, live `subframe serve`, `subframe kl-eval`, and `subframe gate` commands.

## CI-Verified Starter Templates (`subframe new`)

These four starter templates (`c`, `cpp`, `rust`, `zig`) are scaffolded, compiled with their native toolchains, and validated with `subframe check-abi` on every `make check`:

| Language | Command | Supported `--backend` | Build Command | Output Library |
| --- | --- | --- | --- | --- |
| **Rust** (default) | `subframe new my-core` | `cpu`, `cuda`, `hip`, `metal` | `cargo build` | `target/debug/libmy_core.{so,dylib}` |
| **C11** | `subframe new my-core --lang c` | `cpu`, `cuda` | `make` (`make BACKEND=cuda`) | `./libmy_core.{so,dylib}` |
| **C++17** | `subframe new my-core --lang cpp` | `cpu`, `cuda`, `hip`, `metal` | `make` (`make BACKEND=hip`) | `./libmy_core.{so,dylib}` |
| **Zig** | `subframe new my-core --lang zig` | `cpu`, `cuda`, `hip`, `metal` | `zig build` | `zig-out/lib/libmy_core.{so,dylib}` |

Any language with C11 FFI can implement the same ABI; [Any-Language C11 ABI Spec](docs/agent/any-language-abi.md) includes unverified FFI checklists for Go, Swift, Mojo, and Python/Cython (not tested in CI).

## `subframe` CLI & HTTP Surface

- **CLI subcommands**: `new`, `check-abi`, `serve`, `worker`, `bench` (BetterBench default served speed & comparison runner), `bench-decode`, `kl-eval`, `capabilities`, `inspect`, `gate`, `info`.
- **Canonical HTTP/SSE endpoints**: `GET /health`, `GET /metrics`, `GET /v1/load`, `GET /v1/models`, `GET /v1/capabilities`, `POST /tokenize`, `POST /v1/completions`, `POST /v1/chat/completions`, `POST /v1/internal/teacher_force`, `POST /v1/internal/reload` (requires `--allow-reload`).

## Monorepo Layout

| Path | Ownership & Role |
| --- | --- |
| [`include/`](include/subframe_core.h) | Zero-dependency C11/C++17 Model Core ABI `v1.0-candidate` (`0.x` pre-freeze; `sf_core_export_v1`, `SfCoreVtableV1`, `sf_core_query_extension_v1`) |
| [`crates/`](crates/subframe/src/lib.rs) | Rust serving shell workspace (`subframe` umbrella crate, `rk-abi`, `rk-cli`, `rk-scheduler`, `rk-server`, `rk-kv`, `rk-tokenizer`, `rk-weights`, `rk-telemetry`, `rk-mock-core`) |
| [`primitives/`](primitives/README.md) | Strictly opt-in header-only/C11 building blocks (`common`, `cuda`, `hip`, `metal`) with zero compile-time GPU SDK lock-in |
| [`templates/`](templates/) | CI-verified starter cores scaffolded by `subframe new` (`c`, `cpp`, `rust`, `zig`) |
| [`examples/`](examples/) | Reference model cores (Zig 0.17 hybrid GQA + Gated DeltaNet core and C11/CUDA hybrid MoE core) |
| [`hardware/`](hardware/README.md) | Hardware-only profiles (`*.toml`; capture measured `[roofline]` receipts via `roofline-probe`) |
| [`testkit/`](testkit/) | Stdlib-only Python 3.11+ `recipe_testkit` verification harness (13 gates with planted faults including `image_prefix_cache` and `cold_warm`, BetterBench default speed/comparison runner, OpenCode concurrency, ABBA, soak, roofline-probe, `publish-check`) |
| [`apps/web/`](apps/web/) | `subframe.sh` Go + Datastar + `templ` web application serving live docs and CLI scaffolding |
| [`packages/uikit/`](packages/uikit/) | Shared `templ` UI components and blueprint design tokens (`theme.css`, `base.css`) |
| [`docs/`](docs/README.md) | Authoritative human guides (`docs/guide/`), agent contracts (`docs/agent/`), and monorepo architecture notes |
| [`skills/`](skills/subframe-new-core/SKILL.md) | Drop-in agent skills (`subframe-new-core`, `subframe-verify`, `subframe-primitives`, `subframe-rust-embed`) |

## Local Development & Verification

```sh
# Full local CI — all 14 gates (Rust, ABI header, primitives, 4 templates, example CPU smoke,
# Go web lint/race-tests/build, Python lint/tests, selftest, publish-check, shellcheck, names, lines, whitespace)
make check

# Run the subframe.sh docs & web app locally on http://0.0.0.0:3000
make web-dev

# Run Go web checks only (gofmt, golangci-lint, namelint, boundary checks, go test -race, static build)
make web-check

# Run every verification gate on clean + planted-fault stand-in
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# Full tree + git history public-identifier hygiene check (required before PRs)
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .
```

## Documentation

| Track | Files |
| --- | --- |
| **Hand-Coder Guides** | [Getting Started](docs/guide/getting-started.md) · [Writing a Core](docs/guide/writing-a-core.md) · [Rust Embedding](docs/guide/rust-embedding.md) · [Opt-In Primitives](docs/guide/primitives.md) · [Multi-GPU TP/PP](docs/guide/multi-gpu-tp-pp.md) · [Verification & Benchmarking](docs/guide/verification-and-benchmarking.md) |
| **Agent-First Reference** | [llms.txt](llms.txt) · [AGENTS.md](AGENTS.md) · [ABI Contract](docs/agent/abi-contract.md) · [Any-Language ABI](docs/agent/any-language-abi.md) · [CLI & Manifest](docs/agent/cli-and-manifest.md) · [Request Lifecycle](docs/agent/request-lifecycle.md) · [Extensibility Recipes](docs/agent/extensibility-recipes.md) · [Failure Modes](docs/agent/failure-modes.md) · [Verification](docs/agent/verification.md) |
| **Drop-In Agent Skills** | [subframe-new-core](skills/subframe-new-core/SKILL.md) · [subframe-verify](skills/subframe-verify/SKILL.md) · [subframe-primitives](skills/subframe-primitives/SKILL.md) · [subframe-rust-embed](skills/subframe-rust-embed/SKILL.md) |
| **Monorepo & Subsystems** | [docs/README.md](docs/README.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [primitives/README.md](primitives/README.md) · [hardware/README.md](hardware/README.md) |
