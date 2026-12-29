# Contributing to SubFrame

SubFrame is a standalone Rust inference shell, engine-agnostic verification harness, and strictly opt-in kernel primitives library for local AI recipes.

## Branching strategy

SubFrame uses a two-branch model:

| Branch | Role | How changes land |
| --- | --- | --- |
| `main` | Release / build branch. Every commit is release-ready. | Release promotions from `dev` only, via PR approved by `@jayleaton`. Protected: no direct pushes or unapproved merges. |
| `dev` | Integration / working branch. | Feature, bugfix, and docs PRs from topic branches cut from `dev`. |
| `<type>/<topic>` | Short-lived topic branches (for example `feat/...`, `fix/...`, `docs/...`, `chore/...`). | Open a PR into `dev`; delete after merge. |

Workflow defaults:

1. Cut a topic branch from `dev` and keep one logical change per PR.
2. Fill in [.github/pull_request_template.md](.github/pull_request_template.md): summary, target branch, type of change, verification checklist, and the `Local verification` section (filled by `make ci-local`, never by hand).
3. Open the PR against `dev`. Report bugs and propose features or model cores with the issue forms in [.github/ISSUE_TEMPLATE/](.github/ISSUE_TEMPLATE/); blank issues are disabled. Report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md).
4. Run `make check` on the change, push, then attest the exact head with `make ci-local RAN="make check"` (see below). External contributors working from a fork follow [External / fork PRs](#external--fork-prs) instead. A new push or rebase needs a new attestation.
5. `.github/CODEOWNERS` assigns `* @jayleaton`, so `main` requires `@jayleaton`'s code-owner approval before merge. Never merge your own PR into `main`; maintainers promote releases by opening a `dev` -> `main` PR with the same checks and attestation.
6. Never push directly to `main` or `dev`; both receive changes through pull requests.

## Review expectations

- Normal PRs target `dev` and need a passing `local-ci` attestation, a clean `Secret scan`, and maintainer review before merge.
- Release promotions target `main` and require `@jayleaton` approval through `.github/CODEOWNERS` and branch protection.
- Address review feedback in new commits, then re-run the needed checks and `make ci-local RAN="<what you ran>"` for the new head.
- Keep discussion focused on the change; report security issues privately per [SECURITY.md](SECURITY.md), never in public issues or PRs.

## Repository layout

| Path | Role |
| --- | --- |
| `crates/` | Rust workspace for the inference shell (`subframe` umbrella crate, `rk-abi`, `rk-server`, `rk-scheduler`, `rk-tokenizer`, `rk-weights`, `rk-kv`, `rk-telemetry`, `rk-cli` (`subframe`), `rk-mock-core`) |
| `include/subframe_core.h` | Zero-dependency C11/C++17 Model Core ABI (`sf_core_export_v1`) |
| `primitives/` | Strictly opt-in backend/runtime kernel primitives (CUDA, HIP, Metal, CPU) |
| `templates/` | CI-verified starter templates for `subframe new` (`c`, `cpp`, `rust`, `zig`) |
| `examples/` | Reference model cores (Zig 0.17 hybrid GQA + Gated DeltaNet core and C11/CUDA hybrid MoE core) |
| `testkit/` | Engine-agnostic Python verification harness (`recipe_testkit`, stdlib-only runtime) |
| `hardware/` | Shared hardware profiles (`*.toml`) holding hardware-only facts |
| `apps/web/` | Go + Datastar + `templ` web application serving `subframe.sh` and `docs/` |
| `packages/uikit/` | Shared `templ` components and design tokens (`theme.css`, `base.css`) |
| `docs/` | Authoritative guides (`docs/guide/`), agent specs (`docs/agent/`), and monorepo architecture notes (`docs/README.md`) |
| `scripts/` | Local CI and repository hygiene checks |

## Checks

```sh
make check
```

`make check` runs all Rust, Python, verification, and hygiene gates:

| Target | Checks |
| --- | --- |
| `rust-check` | `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` |
| `abi-check` | Strict C11 and C++17 compile checks on `include/subframe_core.h` |
| `primitives-check` | Strict C11 and C++17 header checks and host unit tests under `primitives/` |
| `templates-check` | Scaffolds `c`, `cpp`, `rust`, and `zig` cores via `subframe new`, compiles each with its native toolchain, and runs `subframe check-abi` |
| `examples-check` | Builds example cores in CPU mock mode and runs `subframe check-abi` and self-reference `subframe kl-eval` smoke checks (hardware GPU kernels are not executed on CPU CI hosts) |
| `web-check` | Runs Go `gofmt`, `golangci-lint`, `namelint`, layering/UI boundary checks, `go test -race ./...`, and static `CGO_ENABLED=0` `bin/server` build |
| `py-lint` | `ruff check` and `ruff format --check` (pinned via `uvx`) |
| `py-test` | `pytest` on `testkit/tests` |
| `selftest` | `python3 -m recipe_testkit selftest` (every gate passes clean and fails on its planted fault) |
| `scrub` | `python3 -m recipe_testkit publish-check .` (privacy, secrets, IPs, paths, AI trailers) |
| `shell` | `shellcheck` on `scripts/*.sh` |
| `names` | `python3 scripts/real_names.py` (no model, recipe, or machine names in shared code) |
| `lines` | `python3 scripts/max_lines.py 600` (no source file over 600 lines) |
| `whitespace` | `git diff --check` on staged and working changes |

Requirements: Rust (`rustc` / `cargo`), C/C++ compiler (`cc` / `c++`), `zig`, `go`, Python 3.11+, `uv` (`uvx`), `pytest`, `shellcheck`, and `git`. Runtime code inside `testkit/src/recipe_testkit` uses only the Python standard library. See [docs/agent/verification.md](docs/agent/verification.md) for tier breakdowns and verification recipes.

## Local CI and PR attestation

The full suite runs locally, not on GitHub Actions. `.github/workflows/ci.yml` runs only on `pull_request_target` (`types: [edited]`, triggered when `make ci-local` attests a PR) and runs nothing on pushes to `main`. It runs two lightweight checks on trusted base code (runner selected by the `CI_RUNNER` repository variable): `Secret scan` on the changed files and `Local verification` of the pushed head's attestation.

After running the checks the change needs (the full suite is `make check`) and pushing the branch, attest that exact head:

```sh
make ci-local RAN="make check"
```

It runs no checks itself; it posts the `local-ci` commit status on the pushed SHA and fills the PR body's "Local verification" section (use [.github/pull_request_template.md](.github/pull_request_template.md) when opening the PR). A new push or rebase needs a new attestation. To report a failed head, run `make ci-local FAILED="<what failed>"` and fix it in a new commit rather than re-attesting. `make secret-scan` runs the pinned gitleaks scan on changed files (`ARGS=--all` scans every tracked file). `scripts/ci-local.sh` remains the hook-compatible entry point for `make check`.

## External / fork PRs

Contributions from forks targeting `dev` are welcome. `make ci-local` attests only a branch pushed to `jayleaton/subframe`; it refuses fork heads by design because it writes the `local-ci` status and the PR body on this repository, and the required checks always run trusted base code on the head as data.

If you are contributing from a fork:

1. Cut your topic branch from `dev`, make your change, and open the PR against `dev` from your fork.
2. Run `make check` on your exact head (or the relevant subset) and paste the command and result summary in the PR description. Leave the `Local verification` section untouched: it is filled only by `make ci-local`.
3. A maintainer then:
   1. imports your commits onto a branch of `jayleaton/subframe` (preserving your authorship) and pushes it;
   2. opens or updates the merge PR from that branch against `dev`, linking back to your fork PR;
   3. runs the required checks on that exact imported head; and
   4. runs `make ci-local RAN="<what they ran>"` to post `local-ci`, fill the merge PR's `Local verification` section, and trigger `Secret scan` and `Local verification`.

The `Secret scan` and `Local verification` checks then run on the trusted base, and the normal review rules apply.

Do not open fork PRs against `main`; release promotions come from `dev` via a maintainer PR.

## Code standards

- Keep each module focused on one job and at or below 600 lines.
- No compatibility shims when refactors and adopters land together.
- Write tests that prove real failures and their fixes; avoid redundant boilerplate.
- Never place tuning environment variables in shipped profiles.
- Every gate in `recipe_testkit` must have a planted fault verified in `selftest`.

## Public identity and privacy

- Keep commits small and focused on one logical change, with concise imperative messages (for example `fix: ...` or `docs: ...`).
- Commit using `Jay Leaton <58495321+jayleaton@users.noreply.github.com>` with no AI co-author or generation trailers.
- Never commit private IP addresses, hostnames, local user paths, private emails, keys, or secrets. Test fixtures that exercise the scrubber must construct private-looking strings at run time so `make scrub` passes with zero exclusions.
