# LmFrame (`recipe-kit`)

Inference engine framework for building custom model cores in any language (C, C++, Rust, Zig) over a zero-overhead C11 ABI (`include/lmframe_core.h`), paired with a Rust HTTP/SSE serving shell, engine-agnostic verification harness (`recipe_testkit`), hardware profiles, and strictly opt-in kernel primitives.

## Components

- **C11 Model Core ABI (`include/lmframe_core.h`)**: backend-agnostic v1 ABI (`lmf_core_export_v1`) across CPU, CUDA, HIP, and Metal with zero per-op dynamic dispatch or hot-path heap allocations.
- **Unified CLI (`lmf`) & Manifest (`lmframe.toml`)**: `lmf new` (C, C++, Rust, Zig starter templates), `lmf check-abi`, `lmf serve`, `lmf bench-decode`, `lmf kl-eval`, `lmf capabilities`, `lmf inspect`, `lmf gate`, and `lmf info`.
- **Rust Umbrella Crate (`crates/lmframe`)**: library-mode embedding via `lmframe::Server::builder(core)` plus ergonomic re-exports of the serving shell (`rk-abi`, `rk-server`, `rk-scheduler`, `rk-tokenizer`, `rk-weights`, `rk-kv`, `rk-telemetry`).
- **Verification Harness (`testkit/`)**: stdlib-only Python 3.11+ package (`recipe_testkit`) providing served correctness gates with planted faults, ABBA benchmarking, soak testing, scorecards, roofline probing, receipt validation, and privacy scanning.
- **Opt-In Primitives (`primitives/`)** and **Starter Templates (`templates/{c,cpp,rust,zig}/`)**: strictly opt-in runtime/kernel building blocks and CI-verified multi-language starter cores.

## Quickstart

```sh
make check
cargo run --bin lmf -- new my-core --lang c
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check .
```
