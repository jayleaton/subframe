<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/subframe-mark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/subframe-mark-light.svg">
    <img src="docs/assets/subframe-mark-light.svg" alt="SubFrame logo" width="96" height="96">
  </picture>
</div>

# SubFrame

<div align="center">
  <a href="https://subframe.sh"><img src="https://img.shields.io/badge/Website-subframe.sh-174e99" alt="Website: subframe.sh"></a>
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&amp;logoColor=white" alt="Follow @jayleaton on X"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&amp;logoColor=black" alt="Buy Me a Coffee"></a>
</div>

**SubFrame** is the open-source inference engine framework for LLM model cores. Write only your model core and kernels — in Rust, C, C++, Zig, or any language with C11 FFI — behind one zero-overhead C11 ABI, and SubFrame gives you the production Rust serving shell, continuous batching, speculative decode, prefix caching, multi-GPU TP/PP, and a verification suite out of the box.

> **Status (`0.x` preview):** The Model Core ABI is pre-freeze until a full-weight model port lands with reference parity; HTTP vision ingress is planned for v1.1.

## Get Started in 60 Seconds

Install the `subframe` CLI straight from source — no repo clone needed, the binary embeds the ABI header and all four starter templates (Rust, C, C++, Zig):

```sh
cargo install --git https://github.com/jayleaton/subframe rk-cli
subframe new my-core          # Rust (default), or --lang c | cpp | zig
cd my-core && cargo build
subframe check-abi
subframe serve --port 8080
```

In a second terminal, send a chat completion:

```sh
curl -N -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"my-core","messages":[{"role":"user","content":"hello"}],"max_tokens":16,"temperature":0.0,"stream":true}'
```

## How It Works

```text
  OpenAI HTTP/SSE Client
          │
          ▼
  Rust Serving Shell — HTTP, batching, caching, tokenization, metrics
          │   coarse-grained C11 ABI  (include/subframe_core.h)
          ▼
  Your Model Core (.so / .dylib / static Rust) + optional primitives/
```

- **Your core owns the hot path.** Weight loading, forward pass, custom CUDA/HIP/Metal/CPU kernels, quantization, and cache layout live in your code behind one batch-level `step()` callback — no Python wrappers, no dynamic op registry, no per-op dispatch.
- **SubFrame owns the serving shell.** OpenAI-compatible HTTP/SSE endpoints, continuous batching, speculative decode, Hugging Face tokenization with Jinja chat templates, KV prefix caching with spill hooks, Prometheus metrics, and per-phase timing.
- **Ports & Adapters, no forks.** Every shell subsystem is an explicit port under [`subframe::ports::*`](crates/subframe/src/ports.rs) — model/KV state, spill/prefix store, tokenizer and prompt formatter, output codec, scheduler policy — each with a shipped default you can swap on `Server::builder(core)` without touching the shell or your core (see the [runnable example](crates/subframe/examples/custom_adapters.rs)).
- **Multi-GPU TP/PP/EP.** `subframe serve` and `subframe worker` orchestrate tensor, pipeline, and expert parallelism across ranks, while model cores own the data-plane collectives.
- **Strictly opt-in primitives.** Header-only and C11 helpers under [`primitives/`](primitives/README.md) (common, CUDA, HIP, Metal) compile on CPU-only machines with zero GPU SDK lock-in. Adopt any subset — or none.
- **Verified end to end.** A 13-gate verification harness where every gate ships with a planted fault, float64 KL evaluation, decode profiling, and BetterBench served-speed comparisons.

## Embed in Rust (Library Mode)

Embed the full serving shell directly in a Rust binary with static linking (zero `dlopen`) or dynamic loading:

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
```

See [Rust Embedding](docs/guide/rust-embedding.md) for the full walkthrough, [`custom_adapters.rs`](crates/subframe/examples/custom_adapters.rs) for swapping every shell port on `Server::builder(core)`, and [`library_mode.rs`](crates/subframe/tests/library_mode.rs) for a runnable example.

## Reference Model Cores

Beyond the four starter templates (Rust, C11, C++17, Zig across CPU, CUDA, HIP, and Metal), [`examples/`](examples/) ships two complete reference cores built directly against the ABI and exercised on every `make examples-check`:

| Core | Language / Target | What it shows |
| --- | --- | --- |
| **Hybrid Attention + Gated DeltaNet** | Zig 0.17 (CPU) | 24-layer 3:1 hybrid backbone, zero-copy `mmap` safetensors loader for BF16/F16/F32 and 4-bit/8-bit quantized weights, copy-on-write prefix states, partial-accept speculative replay |
| **Hybrid Sparse MoE** | C11 / CUDA (`BACKEND=cpu\|cuda`) | 40-layer hybrid backbone with 256 experts (top-8), opt-in CUDA and common primitives, CUDA graph capture, dual CPU smoke and CUDA FP8/BF16 builds |

Both cores build, test, and ABI smoke-test on any CPU host with no checkpoint download or GPU required:

```sh
make examples-check
```

See each example's `README.md`, `Makefile`, and `subframe.toml` for checkpoint loading, live `subframe serve`, KL evaluation, and gate commands. Any language with C11 FFI can target the same ABI — see the [Any-Language ABI spec](docs/agent/any-language-abi.md).

## Using an AI Coding Agent?

Point your agent at [`llms.txt`](llms.txt) for the full repository map, [`AGENTS.md`](AGENTS.md) for project rules and verification, [`docs/agent/`](docs/agent/abi-contract.md) for the exact ABI, CLI, and lifecycle contracts, and [`skills/`](skills/subframe-kernel-recipe/SKILL.md) for drop-in workflows.

## Documentation

| Track | Files |
| --- | --- |
| **Guides** | [Getting Started](docs/guide/getting-started.md) · [Writing a Core](docs/guide/writing-a-core.md) · [Rust Embedding](docs/guide/rust-embedding.md) · [Opt-In Primitives](docs/guide/primitives.md) · [Multi-GPU TP/PP](docs/guide/multi-gpu-tp-pp.md) · [Verification & Benchmarking](docs/guide/verification-and-benchmarking.md) |
| **Agent Reference** | [llms.txt](llms.txt) · [ABI Contract](docs/agent/abi-contract.md) · [Any-Language ABI](docs/agent/any-language-abi.md) · [CLI & Manifest](docs/agent/cli-and-manifest.md) · [Request Lifecycle](docs/agent/request-lifecycle.md) · [Extensibility Recipes](docs/agent/extensibility-recipes.md) · [Failure Modes](docs/agent/failure-modes.md) · [Verification](docs/agent/verification.md) |
| **Agent Skills** | [subframe-kernel-recipe](skills/subframe-kernel-recipe/SKILL.md) · [subframe-new-core](skills/subframe-new-core/SKILL.md) · [subframe-verify](skills/subframe-verify/SKILL.md) · [subframe-primitives](skills/subframe-primitives/SKILL.md) · [subframe-rust-embed](skills/subframe-rust-embed/SKILL.md) |
| **Subsystems** | [docs/README.md](docs/README.md) · [primitives/README.md](primitives/README.md) · [hardware/README.md](hardware/README.md) |

## Contributing & Local Development

Contributions are welcome — start with [CONTRIBUTING.md](CONTRIBUTING.md). From a repo checkout:

```sh
# Full local CI — all 14 gates (Rust, ABI header, primitives, 4 templates,
# example CPU smoke, Go web, Python, selftest, publish-check, shell, names, lines, whitespace)
make check

# Run the subframe.sh docs & web app locally on http://0.0.0.0:3000
make web-dev
```

| Path | Role |
| --- | --- |
| [`include/`](include/subframe_core.h) | Zero-dependency C11/C++17 Model Core ABI header |
| [`crates/`](crates/subframe/src/lib.rs) | Rust serving shell workspace (`subframe`, `rk-cli`, `rk-server`, `rk-scheduler`, `rk-abi`, `rk-tokenizer`, `rk-kv`, `rk-weights`, `rk-telemetry`, `rk-mock-core`) |
| [`primitives/`](primitives/README.md) | Strictly opt-in header-only/C11 building blocks (`common`, `cuda`, `hip`, `metal`) |
| [`templates/`](templates/) | CI-verified starter cores scaffolded by `subframe new` (`c`, `cpp`, `rust`, `zig`) |
| [`examples/`](examples/) | Reference model cores (Zig 0.17 hybrid attention + Gated DeltaNet, C11/CUDA hybrid sparse MoE) |
| [`hardware/`](hardware/README.md) | Hardware-only profiles (`*.toml`) |
| [`testkit/`](testkit/) | Stdlib-only Python 3.11+ verification harness and BetterBench runner |
| [`apps/web/`](apps/web/) · [`packages/uikit/`](packages/uikit/) | `subframe.sh` Go + Datastar + `templ` web app and shared UI components |
| [`docs/`](docs/README.md) | Human guides (`docs/guide/`), agent contracts (`docs/agent/`), and architecture notes |
| [`skills/`](skills/subframe-kernel-recipe/SKILL.md) | Drop-in agent skills for kernel recipes, core scaffolding, verification, primitives, and Rust embedding |
