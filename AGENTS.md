# Working on recipe-kit

Before editing, read [CONTRIBUTING.md](CONTRIBUTING.md) and any `AGENTS.md` in subdirectories you touch.

## Core engineering rules

- **Zero hot-path abstraction tax.** The Rust shell (`crates/`) owns HTTP/SSE, batch scheduling, tokenization, weight loading, KV tiering, telemetry, and CLI orchestration. Model cores own the forward pass and hot kernels through the C-compatible `rk-abi` boundary with zero per-op dynamic dispatch or hidden wrapper overhead.
- **Strictly opt-in primitives.** Anything under `primitives/` is opt-in per recipe; never force a model core to route through a shared primitive when a specialized kernel is faster.
- **No model, recipe, or machine names in shared code.** Shared shell crates, `primitives/`, `templates/`, and `testkit/` stay strictly engine- and model-agnostic (`make names` enforces this).
- **Every gate has a planted fault.** Every verification gate in `testkit/` must prove both a clean pass and a red failure on its planted fault (`python3 -m recipe_testkit selftest`).
- **Zero tuning environment variables in shipped profiles.** Never hide performance or correctness switches in undocumented environment variables. Explicit CLI flags and manifest fields configure runtime behavior; `[comm]` entries in `hardware/*.toml` hold strictly hardware-transport facts.
- **Strict public-identifier hygiene.** `publish-check` runs in `make check` from commit 1. Keep private IP addresses, hostnames, usernames, local paths, credentials, and AI trailers out of every file and commit.

## Workflow and verification

- Run `make check` before every commit (`scripts/ci-local.sh` runs it in pre-commit). Everything must be green.
- One job per pull request into `main` from a topic branch. Never push directly to `main` after bootstrap.
- Author commits strictly as `Jay Leaton <58495321+jayleaton@users.noreply.github.com>` with zero AI attribution trailers.
- Never present an estimate as a measurement; measured roofline ceilings come only from `roofline-probe` receipts.
