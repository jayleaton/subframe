# recipe-kit

Standalone Rust inference shell, engine-agnostic verification harness (`recipe_testkit`), hardware profiles, and strictly opt-in kernel primitives for local AI recipes.

## Components

- **Rust Shell Workspace (`crates/`)**: backend-agnostic C-ABI boundary (`rk-abi`) for CUDA, HIP, Metal, and CPU model cores, plus HTTP/SSE serving (`rk-server`), batch scheduler (`rk-scheduler`), tokenizer (`rk-tokenizer`), weight loader (`rk-weights`), tiered KV manager (`rk-kv`), telemetry (`rk-telemetry`), CLI (`rk-cli`), and offline deterministic stand-in (`rk-mock-core`).
- **Verification Harness (`testkit/`)**: stdlib-only Python 3.11+ package (`recipe_testkit`) providing served correctness gates with planted faults (`hashes`, `cache_parity`, `long_context`, `nondeterminism`, `canary`, `mmlu`, `grounded`, `tools`, `readiness`, `coding_acceptance`, `kl_eval`), ABBA benchmarking (`abba`, `decide`), mixed-traffic soak testing (`soak`), scorecards (`scorecard`), receipt-backed Markdown results (`results`), GPU roofline probing (`roofline-probe`), receipt validation (`receipt`), and repository privacy scanning (`publish-check`).
- **Hardware Profiles (`hardware/`)**: hardware-only specifications for single- and multi-device targets.
- **Opt-In Primitives (`primitives/`)** and **Model Core Template (`templates/model-core/`)**: building blocks for custom model cores with zero mandatory hot-path overhead.

## Quickstart

```sh
make check
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check .
```
