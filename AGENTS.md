# Working on SubFrame

SubFrame ([subframe.sh](https://subframe.sh), hosted in `subframe`) is an inference engine framework pairing a zero-overhead C11 Model Core ABI (`include/subframe_core.h`) with a Rust HTTP/SSE serving shell (`crates/`), a unified CLI (`subframe`), strictly opt-in kernel primitives (`primitives/`), CI-verified starter templates (`templates/`), and an engine-agnostic verification harness (`testkit/`).

Before editing, read [CONTRIBUTING.md](CONTRIBUTING.md) and consult [llms.txt](llms.txt) for the full map of agent contracts and skills.

## Repository Map

| Path | Ownership & Role |
| --- | --- |
| `include/subframe_core.h` | Zero-dependency C11/C++17 Model Core ABI `v1.0-candidate` (`0.x` pre-freeze; `sf_core_export_v1`, `SfCoreVtableV1`, `sf_core_query_extension_v1`) |
| `crates/subframe/` | Rust umbrella crate exposing library-mode `subframe::Server::builder(core)` and shell re-exports |
| `crates/rk-abi/` | Safe Rust wrapper, dynamic/static `CoreLibrary` loader, `!Send + !Sync` `CoreHandle`, zero-alloc `step()` |
| `crates/rk-cli/` | `subframe` CLI (`new`, `check-abi`, `serve`, `worker`, `bench`, `bench-decode`, `kl-eval`, `capabilities`, `inspect`, `gate`, `info`) + `subframe.toml` loader |
| `crates/rk-scheduler/` | Dedicated engine-thread continuous batching, speculative decode (`Auto`/`Off`/`Mtp`/`Draft`), CopyIndex, zero-alloc steady-state tick |
| `crates/rk-server/` | Axum OpenAI-compatible HTTP/SSE shell (`/health`, `/metrics`, `/v1/load`, `/v1/models`, `/v1/capabilities`, `/tokenize`, `/v1/completions`, `/v1/chat/completions`, `/v1/internal/teacher_force`, `/v1/internal/reload`) |
| `crates/rk-kv/`, `rk-tokenizer/`, `rk-weights/`, `rk-telemetry/`, `rk-mock-core/` | KV prefix cache metadata & spill hooks, Hugging Face `tokenizers` + `minijinja` Jinja chat templates, Rust safetensors header/index reader (`subframe inspect`), Prometheus/phase telemetry, reference mock core |
| `templates/{c,cpp,rust,zig}/` | CI-verified starter cores scaffolded by `subframe new <name> --lang <c\|cpp\|rust\|zig>` |
| `examples/` | Reference model cores (Zig 0.17 hybrid GQA + Gated DeltaNet core and C11/CUDA hybrid MoE core; CPU smoke-verified by `make examples-check`) |
| `primitives/{common,cuda,hip,metal}/` | Strictly opt-in header-only/C11 runtime & kernel building blocks (zero compile-time GPU SDK lock-in) |
| `hardware/*.toml` | Hardware-only profiles (chip, memory floors, NVMe cache, `[comm]` transport metadata; use `roofline-probe` to capture measured `[roofline]` receipts) |
| `testkit/` | Stdlib-only Python 3.11+ `recipe_testkit` verification harness (13 gates with planted faults including `image_prefix_cache` and `cold_warm`, BetterBench default speed/comparison runner, OpenCode concurrency, ABBA, soak, roofline-probe, `publish-check`) |
| `apps/web/` | `subframe.sh` Go + Datastar + `templ` web app (`cmd/server`, layered `internal/`, `ui/`) |
| `packages/uikit/` | Shared `templ` components and blueprint design tokens (`theme.css`, `base.css`) |
| `docs/agent/` | Agent-first specs: [ABI contract](docs/agent/abi-contract.md), [any-language ABI](docs/agent/any-language-abi.md), [CLI & manifest](docs/agent/cli-and-manifest.md), [multi-rank TP/PP](docs/agent/multi-rank-tp-pp.md), [request lifecycle](docs/agent/request-lifecycle.md), [extensibility recipes](docs/agent/extensibility-recipes.md), [failure modes](docs/agent/failure-modes.md), [verification](docs/agent/verification.md) |
| `skills/*/SKILL.md` | Drop-in agent skills ([`subframe-kernel-recipe`](skills/subframe-kernel-recipe/SKILL.md), `subframe-new-core`, `subframe-verify`, `subframe-primitives`, `subframe-rust-embed`) |
| `docs/guide/` | Human walkthroughs for building cores, embedding in Rust, adopting primitives, [multi-GPU TP/PP](docs/guide/multi-gpu-tp-pp.md), and running gates/benchmarks |

## Core Engineering Rules

- **Zero hot-path abstraction tax.** The Rust shell (`crates/`) owns HTTP/SSE, batch scheduling, Hugging Face tokenization & `minijinja` chat templates, safetensors header/index inspection (`rk-weights` / `subframe inspect`), KV prefix cache metadata & core spill hooks, telemetry, and CLI orchestration. Model cores own weight loading, forward pass, and hot kernels behind the coarse-grained C11 `step()` boundary with zero per-op dynamic dispatch and zero steady-state heap allocations.
- **Strictly opt-in primitives.** Everything under `primitives/` is opt-in per core; never force a model core through a shared primitive when a specialized kernel is faster.
- **No model, recipe, or machine names in shared code.** Shared shell crates, `primitives/`, `templates/`, `testkit/`, `docs/`, and `skills/` stay strictly engine-, model-, and machine-agnostic (`make names` enforces this via `scripts/real_names.py`).
- **BetterBench is the default speed and comparison benchmark.** Use `subframe bench` / `recipe_testkit bench` (backed by `betterbench`) for all standard served speed checks and head-to-head comparisons; never substitute ad-hoc or biased benchmarks unless explicitly approved.
- **Every gate has a planted fault.** Every verification gate in `testkit/` must pass clean and fail red on its planted fault (`PYTHONPATH=testkit/src python3 -m recipe_testkit selftest`).
- **Zero tuning environment variables in shipped profiles.** Never hide performance or correctness switches in undocumented environment variables. Use explicit CLI flags, `subframe.toml`, or ABI flags (`SF_STEP_FLAG_*`). `[comm]` in `hardware/*.toml` holds strictly hardware-transport facts.
- **File size discipline.** Every tracked text file must stay `<= 600` lines (`scripts/max_lines.py 600`).
- **Strict public-identifier hygiene.** `publish-check` runs in `make check`. Keep private IPs, hostnames, usernames, local paths, credentials, private emails, and AI attribution trailers out of every file and commit.

## Workflow & Verification

- Run `make check` before every commit (`scripts/ci-local.sh` invokes it in pre-commit). All 14 gates must be green:
  `rust-check`, `abi-check`, `primitives-check`, `templates-check`, `examples-check`, `web-check`, `py-lint`, `py-test`, `selftest`, `scrub`, `shell`, `names`, `lines`, `whitespace`.
- After pushing a PR branch, attest the exact pushed head with `make ci-local RAN="<what you ran>"` (typically `RAN="make check"`). It runs nothing: it posts the `local-ci` commit status on that SHA and fills the PR body's "Local verification" section (open the PR from [.github/pull_request_template.md](.github/pull_request_template.md)). A new push or rebase needs a new attestation; report a failed head with `FAILED="<what failed>"` and fix it in a new commit. PR CI runs only two lightweight jobs, `Secret scan` and `Local verification`, on trusted base code (`pull_request_target`), and `CI_RUNNER` selects the runner.
- Before opening or updating a PR, also verify full git history hygiene:
  `PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .`
- Verify any new or modified model core against the compiled `subframe` binary:
  `subframe check-abi`, `subframe bench` (BetterBench default served speed/comparison), `subframe bench-decode --steps 64 --profile --json`, `subframe kl-eval` (when `SF_CORE_CAP_LOGITS_TOPK` is supported), `subframe gate` (including `image_prefix_cache` and `cold_warm`), and `recipe_testkit opencode-concurrency` / `cold-warm`.
- One job per pull request; normal feature, bugfix, and docs PRs target `dev` from a topic branch cut from `dev`. Only release promotions target `main` from `dev`, and `main` requires `@jayleaton` code-owner approval (`.github/CODEOWNERS`). Never push directly to `main` or `dev`. Use the issue and PR templates under `.github/`; report security issues privately per `SECURITY.md`.
- Author commits strictly as `Jay Leaton <58495321+jayleaton@users.noreply.github.com>` with zero AI attribution trailers.
- Never present an estimate as a measurement; measured roofline ceilings come only from `roofline-probe` receipts.
