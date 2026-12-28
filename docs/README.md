# SubFrame Documentation & Monorepo Architecture

`docs/` is the single source of truth for SubFrame's documentation. The Go + Datastar web application ([`apps/web/`](../apps/web/)) renders `README.md`, `docs/guide/`, `docs/agent/`, `skills/`, and `llms.txt` directly without duplicating markdown files.

## Monorepo Layout

| Workspace | Role |
| --- | --- |
| `include/` | Zero-dependency C11/C++17 Model Core ABI `v1.0-candidate` (`0.x` pre-freeze; `include/subframe_core.h`) |
| `crates/` | Rust serving shell workspace (`subframe` umbrella crate, `rk-abi`, `rk-cli`, `rk-scheduler`, `rk-server`, `rk-kv`, `rk-tokenizer`, `rk-weights`, `rk-telemetry`, `rk-mock-core`) |
| `primitives/` | Strictly opt-in header-only/C11 building blocks (`common`, `cuda`, `hip`, `metal`) with zero compile-time GPU SDK lock-in |
| `templates/` | CI-verified starter templates for `subframe new` (`c`, `cpp`, `rust`, `zig`) |
| `examples/` | Reference model cores (Zig 0.17 hybrid GQA + Gated DeltaNet core and C11/CUDA hybrid MoE core) |
| `hardware/` | Hardware-only profiles (`*.toml`; measured `[roofline]` sections populated via `roofline-probe`) |
| `testkit/` | Stdlib-only Python 3.11+ `recipe_testkit` verification harness (13 gates with planted faults including `image_prefix_cache` and `cold_warm`, BetterBench default speed/comparison runner, OpenCode concurrency, ABBA, soak, roofline-probe, `publish-check`) |
| `apps/web/` | `subframe.sh` Go + Datastar + `templ` web app (`cmd/server`, `internal/{access,api,apiclient,config,server,services,validate}`, `ui/`) |
| `packages/uikit/` | Shared `templ` components and blueprint design tokens (`theme.css`, `base.css`); never imports `apps/` |
| `docs/` | Authoritative human guides (`docs/guide/`, including [multi-GPU TP & PP](guide/multi-gpu-tp-pp.md)), agent contracts (`docs/agent/`, including [multi-rank TP & PP](agent/multi-rank-tp-pp.md)), and monorepo architecture notes |
| `skills/` | Drop-in agent skills ([`subframe-kernel-recipe`](../skills/subframe-kernel-recipe/SKILL.md), `subframe-new-core`, `subframe-verify`, `subframe-primitives`, `subframe-rust-embed`) |

## Web App Layering (`apps/web/`)

Layering is enforced mechanically by `.golangci.yml` (`depguard`, `forbidigo`, `mnd`), `scripts/namelint`, `scripts/check-test-boundaries.sh`, and `scripts/check-ui-api-paths.sh`:

1. **`services`** (`apps/web/internal/services`): transport-agnostic business logic over small consumer-defined ports (`ContentStore`) returning `*services.Error`. Loads and validates repository markdown links when `VerifyLinks` is enabled (on in development and unit tests).
2. **`api`** (`apps/web/internal/api`): JSON endpoints under `/api/core/v1` (`api.Endpoint`, `api.Route`, envelope `{"data": T|null, "error": string|null}`) and the in-process `api.Client`.
3. **`apiclient`** (`apps/web/internal/apiclient`): contract-only package with no `net/http`; the only app data package `apps/web/ui/**` imports.
4. **`ui`** (`apps/web/ui`): server-rendered `templ` pages and CSRF-protected Datastar SSE server actions (`/actions/search`, `/actions/scaffold`) calling `apiclient.Client`. Browsers never call `/api/...` directly.
5. **`server` & `cmd/server`** (`apps/web/internal/server`, `apps/web/cmd/server`): middleware, `/healthz`, `apiOnly` browser isolation, filesystem `DirStore` adapter, and the `server serve` binary binding `0.0.0.0:PORT` (default `3000`).

## Local Commands

```sh
make web-generate   # Regenerate mockgen mocks and templ Go files
make web-lint       # gofmt, golangci-lint (depguard/mnd/forbidigo), namelint, test-boundary & UI API-path checks
make web-test       # go test -race ./... (strictly within services and api test boundaries)
make web-build      # Static CGO_ENABLED=0 binary at bin/server
make web-check      # Run web-lint, web-test, and web-build together
make web-dev        # Run apps/web locally on 0.0.0.0:3000 (VerifyLinks enabled)
make check          # Full 14-gate repository CI (Rust, ABI, primitives, templates, examples, web, testkit, hygiene)
```
