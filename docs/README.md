# SubFrame Documentation & Monorepo Architecture

`docs/` is the single source of truth for SubFrame's documentation. The Go + Datastar web application (`apps/web/`) renders `README.md`, `docs/guide/`, `docs/agent/`, `skills/`, and `llms.txt` directly without duplicating markdown files.

## Monorepo Layout

| Workspace | Role |
| --- | --- |
| `apps/web/` | `subframe.sh` Go + Datastar + `templ` web app (`cmd/server`, `internal/{access,api,apiclient,config,server,services,validate}`, `ui/`) |
| `packages/uikit/` | Shared `templ` components and blueprint design tokens (`theme.css`, `base.css`); never imports `apps/` |
| `docs/` | Authoritative guides (`docs/guide/`) and agent specs (`docs/agent/`) |
| `include/`, `crates/`, `primitives/`, `templates/`, `examples/`, `hardware/`, `testkit/`, `skills/` | SubFrame C11 ABI, Rust serving shell, opt-in GPU primitives, starter templates, verification harness, and agent skills |

## Web App Layering (`apps/web/`)

Layering is enforced mechanically by `.golangci.yml` (`depguard`, `forbidigo`, `mnd`), `scripts/namelint`, `scripts/check-test-boundaries.sh`, and `scripts/check-ui-api-paths.sh`:

1. **`services`** (`apps/web/internal/services`): transport-agnostic business logic over small consumer-defined ports (`ContentStore`) returning `*services.Error`.
2. **`api`** (`apps/web/internal/api`): JSON endpoints under `/api/core/v1` (`api.Endpoint`, `api.Route`, envelope `{"data": T|null, "error": string|null}`) and the in-process `api.Client`.
3. **`apiclient`** (`apps/web/internal/apiclient`): contract-only package with no `net/http`; the only app data package `apps/web/ui/**` imports.
4. **`ui`** (`apps/web/ui`): server-rendered `templ` pages and CSRF-protected Datastar SSE server actions (`/actions/search`, `/actions/scaffold`) calling `apiclient.Client`. Browsers never call `/api/...` directly.
5. **`server` & `cmd/server`** (`apps/web/internal/server`, `apps/web/cmd/server`): middleware, `/healthz`, `apiOnly` browser isolation, filesystem `DirStore` adapter, and the `server serve` binary binding `0.0.0.0:PORT` (default `3000`).

## Web Commands

```sh
make web-generate   # Regenerate mockgen mocks and templ Go files
make web-lint       # gofmt, golangci-lint (depguard/mnd/forbidigo), namelint, test-boundary & UI API-path checks
make web-test       # go test -race ./... (strictly within services and api test boundaries)
make web-build      # Static CGO_ENABLED=0 binary at bin/server
make web-dev        # Run apps/web locally on 0.0.0.0:3000
```
