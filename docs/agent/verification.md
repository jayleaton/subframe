# SubFrame Verification Recipes

Every command below is verified against the real `subframe` binary and `make check` targets.

## 1. Full Repository CI (`make check` — 14 Targets)

Run before every commit (`scripts/ci-local.sh` invokes this in pre-commit). Prerequisites: `cargo`/`rustc`, `cc`, `c++`, `zig` (for `templates-check` and Zig examples), `go` (for `web-check`), Python 3.11+, `uv` (`uvx`), `pytest`, `shellcheck`, and `git`.

```sh
make check
```

After pushing a PR branch, run `make ci-local RAN="make check"` to attest that exact head (`local-ci` status plus the PR body's "Local verification" section). PR CI runs only the `Secret scan` and `Local verification` jobs; see [CONTRIBUTING.md](../../CONTRIBUTING.md#local-ci-and-pr-attestation).

| Tier | Target | What It Proves |
| --- | --- | --- |
| **Static / Lint / Parity** | `rust-check` | `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (including automated C11-vs-Rust ABI parity `c_abi_parity` against `include/subframe_core.h` and `templates/rust/src/abi.rs`) |
| **Static / Lint / Parity** | `abi-check` | `include/subframe_core.h` compiles cleanly under strict C11 & C++17 (`-Wall -Wextra -Werror -Wpedantic -Wpadded`) |
| **Static / Lint / Parity** | `primitives-check` | All headers in `primitives/{common,cuda,hip,metal}` pass C11/C++17 syntax checks + host unit tests (`test_common`, `test_phase_timer_disabled`, `test_backends`, `test_cxx17`) |
| **Starter & CPU Smoke** | `templates-check` | Scaffolds `c` (`cpu`+`cuda`), `cpp` (`cuda`+`hip`+`metal`), `rust`, and `zig` via `subframe new`, compiles each with its native toolchain (requires `zig`), runs `subframe check-abi`, and verifies `kl-eval` rejects cores without `SF_CORE_CAP_LOGITS_TOPK` |
| **Starter & CPU Smoke** | `examples-check` | Compiles each `examples/*/Makefile` with `BACKEND=cpu`, runs host/unit tests (`zig build test` for the Zig reference core; crafted-checkpoint & partial-accept replay C tests for the C11/CUDA reference core), runs `subframe check-abi`, and runs a self-reference `subframe kl-eval` (`--core lib --ref-core lib`). Proves CPU smoke, ABI, and loader/replay plumbing only — CUDA `.cu`/`.cuh` files are not built in CPU CI, and real accuracy requires an independent reference core |
| **Web / Docs** | `web-check` | `gofmt`, `golangci-lint` (`depguard`/`forbidigo`/`mnd`), `namelint`, test-boundary & UI API-path checks, `go test -race ./...`, and static `CGO_ENABLED=0` `bin/server` build |
| **Static / Lint / Parity** | `py-lint` | `uvx ruff@0.17.6 check` and `format --check` on `testkit` and `scripts` |
| **Synthetic Selftest** | `py-test` | `PYTHONPATH=testkit/src pytest -q testkit/tests` |
| **Synthetic Selftest** | `selftest` | `PYTHONPATH=testkit/src python3 -m recipe_testkit selftest` (all 13 gates green clean / red on planted fault, plus RC KL positive controls and planted faults) |
| **Static / Lint / Parity** | `scrub` | `PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check .` |
| **Static / Lint / Parity** | `shell` | `shellcheck scripts/*.sh` |
| **Static / Lint / Parity** | `names` | `python3 scripts/real_names.py --selftest` and repo scan (no real model/recipe/machine names in shared code) |
| **Static / Lint / Parity** | `lines` | `python3 scripts/max_lines.py 600` (no text file > 600 lines) |
| **Static / Lint / Parity** | `whitespace` | `git diff --check` on working tree and staged changes |

## 2. Public-Identifier Hygiene (Tree + Full Git History)

Tree-only `make scrub` runs inside `make check` (safe in shallow CI clones), while full-history scanning is required before opening, updating, or releasing any branch (`make publish-check-history` is intentionally separate from `make check` so shallow CI clones stay green):

```sh
make publish-check-history                          # outgoing refs (origin/dev..HEAD, else origin/main..HEAD, else HEAD)
make publish-check-history REVS=--all               # full history across all refs (standalone public releases)
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history --revs origin/dev..HEAD .
```

`publish-check --history` scans commit identities, commit messages, historical forbidden filenames (e.g. `.out`, `.log`, `.env`, keys, dumps, weights, profiler artifacts) and path patterns across all scanned refs, as well as every reachable text blob.

Expected: `publish-check: PASS (<N> files and <M> commit(s) clean)`.

## 3. Core ABI Validation (`subframe check-abi`)

```sh
# Against built-in mock core
subframe check-abi --core mock --json

# Against a project with ./subframe.toml
cd my-core && subframe check-abi

# Against an explicit compiled shared library
subframe check-abi --core ./libmy_core.so --model /path/to/weights --device 0 --json
```

Expected (text): `abi v1.0: ok (core=..., backend=..., model=..., vocab=..., slots=...)`.

## 4. In-Process Decode Microbenchmark & Phase Waterfall (`subframe bench-decode`)

```sh
# Plain decode throughput + host overhead percentiles
subframe bench-decode --core ./libmy_core.so --batch-size 1 --prompt-tokens 64 --steps 64 --warmup 8

# With per-phase waterfall profiling (SF_STEP_FLAG_CAPTURE_PHASE) + JSON receipt
subframe bench-decode --core ./libmy_core.so --steps 64 --warmup 8 --profile --json
```

JSON fields: `mode` (`"plain_decode"` — direct `SF_STEP_DECODE` without speculation), `tokens_per_sec`, `ms_per_token`, `wall_step_p50_us`, `wall_step_p99_us`, `host_overhead_p50_us`, `host_overhead_p99_us`, `gpu_step_mean_us`, `graphs_replayed_total`, `graphs_replayed_per_step`, `launches_per_step`, `phase_mean_us`.

## 5. Float64 Top-K Truncated Teacher-Forced KL Approximation (`subframe kl-eval`)

Requires `SF_CORE_CAP_LOGITS_TOPK` (`out_top_ids`, raw FP32 `out_top_logits`, full-vocab FP32 `out_row_lse`) and `vocab_size >= 4096` for the built-in deterministic probe sequence. `kl-eval` computes a fail-closed float64 **top-K truncated KL approximation** (`estimator: "topk_truncated_kl_approx"`) with tail-mass accounting and missing-support tracking (`fallback_policy: "cand_min_log_prob_minus_2"`, `missing_support_count`, `missing_support_rows`, `ref_support_entries`), rejecting empty rows, mismatched widths, duplicate or out-of-range token IDs, non-finite/overflowing logits, and negative/non-finite KL:

```sh
# In-process candidate core vs reference core (decode16 / decode / prefill)
subframe kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --mode decode16 --tokens 256 --top-k 64 --out kl_decode16.json

# Live HTTP servers via POST /v1/internal/teacher_force
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 \
  --mode prefill --tokens 256 --top-k 64 --out kl_prefill.json
```

Self-consistency check (`--core mock --ref-core mock`) must report `mean_kl == 0.0`, `peak_kl == 0.0`, `top1_match_rate == 1.0`, `missing_support_count == 0`, and is strictly **self-consistency only** (ineligible for release). For real accuracy verification, always pair `--core`/`--url` with an independent `--ref-core`/`--ref-url` across required regimes (`decode`, `prefill`, `batched_decode`, plus any recipe-declared regimes) with `>= 256` scored positions per regime and a `precision_matrix` audit, then gate with `subframe gate --release-candidate` (which emits `LOSSLESS` or `PRECISION_MATCHED` on pass and `LOSSY_FAIL` on any failure).

## 6. Zero-Allocation Scheduler Receipt (`ZERO_ALLOC_SCHEDULER_RECEIPT`)

Proves zero heap allocations on the engine thread during steady-state decode/verify ticks (no request admission, completion, or >64 vision spans in the measured ticks) across plain decode, speculative `VERIFY_REPLAY` + Option B + VL3 + CopyIndex, native MTP, and seeded SplitMix64 `RETURN_TOPK` sampling:

```sh
cargo test -p rk-scheduler --test zero_alloc_scheduler -- --nocapture
```

Expected receipt line:
```text
ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0
```

## 7. Served Correctness Gates & Testkit Verification

```sh
# Quick smoke gate on stand-in mock server via subframe wrapper
subframe gate --mock --quick

# Full 13-gate + RC KL planted-fault selftest (clean PASS + planted-fault FAIL for every gate and RC KL cheat)
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# Fail-closed release-candidate gate (mandatory independent-ref multi-regime KL + precision matrix, 0 skips allowed)
subframe gate --release-candidate --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json --long-context 8192 --mmlu testkit:mmlu200 \
  --grounded testkit:office-grounded --tool-chains testkit:office-tools \
  --kl-receipt receipts/kl_matrix.json \
  --head '{"kit":"subframe-0.1","dev":false,"recipe":"my-core","machine":{"gpu_sku":"cpu","gpu_count":0,"card_topology":"none"}}' \
  --receipt receipts/gate_rc.json

# Gate a running OpenAI-compatible server and emit a verified receipt
subframe gate --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json --mmlu testkit:mmlu200 \
  --grounded testkit:office-grounded --tool-chains testkit:office-tools \
  --kl-cmd "subframe kl-eval --url {url} --ref-url http://127.0.0.1:8081 --out {out}" \
  --head '{"kit":"subframe-0.1","dev":"cpu","recipe":"my-core","machine":{"gpu_sku":"cpu","gpu_count":0,"card_topology":"none"}}' \
  --receipt receipts/gate.json

# Verify any generated receipt
PYTHONPATH=testkit/src python3 -m recipe_testkit receipt receipts/gate.json
```

**Fail-closed execution & `--release-candidate` mode:** `subframe gate` / `recipe_testkit gate` exits non-zero when `0` gates execute (all skipped or empty selection) or when any gate explicitly requested via `--only` or `--quick` is skipped due to missing inputs. With `--release-candidate`, `--quick` and `--skip kl_eval` are rejected, **any** skipped gate fails the run, and `kl_eval` fails closed (`verdict: "LOSSY_FAIL"`) unless `--kl-cmd` or `--kl-receipt` passes independent-reference provenance, multi-regime raw counts (`>= 256` per required regime; default `decode,prefill,batched_decode`), finite values, top-K support, mean/p99/peak KL, top-1 (`>= 0.96`), paired greedy parity, and `precision_matrix` validation (emitting `LOSSLESS` only with exact math + bit-identical logits, `PRECISION_MATCHED` otherwise, or `LOSSY_FAIL` on any violation). See [`skills/subframe-verify/SKILL.md`](../../skills/subframe-verify/SKILL.md) for the canonical release workflow and negative controls.

**Receipt `--head` schema (required with `--receipt`):** JSON object containing `kit`, `dev`, and `recipe`; when `machine` is included, it MUST be an object with keys `gpu_sku`, `gpu_count`, and `card_topology`. Receipts reject private filesystem paths, IP addresses, URLs, and emails.

### Gate Prerequisites & Context Requirements

| Gate | Required CLI Flag | Weight / Context Requirement |
| --- | --- | --- |
| `hashes` | `--hashes <path>` | Deterministic core; works on synthetic cores (`max_context_tokens >= 4096`) |
| `cache_parity` | *(none)* | Works on synthetic cores (`max_context_tokens >= 4096`) |
| `long_context` | `--long-context <N,...>` | `max_context_tokens >= max(N)` |
| `nondeterminism` | `--hashes <path>` | Uses first prompt & `seeds[0]` from `hashes.json`; works on synthetic cores |
| `canary` | *(none)* | Real instruction-tuned weights (checks for `U+FFFD` replacement characters and repetition loops; random-weight synthetic cores with `MockTokenizer` can emit bytes `128..255` that decode to `U+FFFD`) |
| `mmlu` | `--mmlu <path\|testkit:mmlu200>` | Real instruction-tuned weights |
| `grounded` | `--grounded <path\|testkit:office-grounded>` | Real instruction-tuned weights |
| `tools` | `--tool-chains <path\|testkit:office-tools>` | Real instruction-tuned weights |
| `readiness` | *(none)* | `max_context_tokens >= 8192` + real instruction-tuned weights (tool calls, prefix cache, cold prefill) |
| `image_prefix_cache` | *(none)* | Sends OpenAI `image_url` PNG turns alongside shared-prefix text turns; verifies vision reuse/invalidation on multimodal servers and fail-closed 4xx without prefix-cache eviction on text-only servers |
| `cold_warm` | *(none)* | Verifies cold request (`cached_tokens == 0`) vs warm shared-prefix speedup (`warm_ttft < cold_ttft`, `cached_tokens > 0`, steady decode tok/s) |
| `coding_acceptance` | *(none)* | Real instruction-tuned weights |
| `kl_eval` | `--kl-cmd` or `--kl-receipt` | Core advertising `SF_CORE_CAP_LOGITS_TOPK` (`{url}`, `{model}`, `{out}` placeholders); mandatory with multi-regime KL + precision matrix under `--release-candidate` |

### Minimal `gates/hashes.json` (Schema 1)

Record `subframe.token_sha` (12 lowercase hex) or `subframe.token_sha256` (64 lowercase hex) from `/v1/completions` and `/v1/chat/completions` responses (`recipe_testkit` also accepts legacy `recipe_kit.*` keys):

```json
{
  "schema": 1,
  "tokens": 16,
  "greedy_seed": 1234,
  "sampled": {"temperature": 0.7, "top_p": 0.95},
  "seeds": [101, 202],
  "prompts": {
    "fibonacci-raw": {"kind": "completion", "prompt": "Write an iterative Fibonacci function in Python."},
    "gpu-chat-no-think": {"kind": "chat", "prompt": "Explain GPU memory bandwidth in two short sentences.", "thinking": false}
  },
  "expected": {
    "*": {
      "fibonacci-raw": {"greedy": "<12-or-64-hex>", "sampled": ["<hex-seed-101>", "<hex-seed-202>"]},
      "gpu-chat-no-think": {"greedy": "<12-or-64-hex>", "sampled": ["<hex-seed-101>", "<hex-seed-202>"]}
    }
  }
}
```

`prompts.<name>.kind` is `"completion"`, `"chat"`, or `"image"` (with `"image"` path/data URL). `expected` layers `"*"`, `--profile <name>`, topology tag (`tpN`, `ppN`, `tpN-ppM`), and `<profile>@<tag>`. `sampled` hashes must match `len(seeds)` (or omit `sampled` for greedy-only `--quick`).

## 8. Default Benchmarks (BetterBench), OpenCode Concurrency, Cold-Warm, Roofline & Soak (`subframe bench` / `recipe_testkit`)

- **BetterBench-first policy (default speed & head-to-head comparison benchmark)**: BetterBench is the standard unbiased benchmark for all served speed checks and comparisons. `subframe bench` (wrapping `recipe_testkit bench`) runs BetterBench by default and rejects non-BetterBench/ad-hoc benchmarks unless explicitly approved (`--allow-custom-benchmark`):
  ```sh
  # Single served speed run + verified receipt (or --mock for offline smoke)
  subframe bench --url http://127.0.0.1:8080 --model my-core --target candidate --receipt receipts/betterbench.json

  # Head-to-head comparison of two BetterBench results/receipts or live URLs
  subframe bench --compare base.json cand.json --base-name baseline --cand-name candidate --receipt receipts/compare.json
  subframe bench --compare-urls http://127.0.0.1:8080 http://127.0.0.1:8081 --model my-core
  ```
- **OpenCode concurrency + real-app builds + image/KV cache verification**: launches parallel `opencode run` sessions building playable apps (HTML/JS Tetris + multi-section responsive website) in isolated workspaces, verifying tool execution, generated artifacts, zero cross-session contamination, and multimodal `image_url` prefix-cache safety:
  ```sh
  PYTHONPATH=testkit/src python3 -m recipe_testkit opencode-concurrency \
    --url http://127.0.0.1:8080 --model my-core --concurrency 2 --tasks tetris,website
  ```
- **Cold-start vs warm-start benchmark & gate**: measures fresh-server cold boot readiness latency (when `--server-cmd` is provided) plus cold first-request TTFT / `cached_tokens == 0` vs warm shared-prefix TTFT speedup, `cached_tokens > 0`, and steady decode tok/s:
  ```sh
  PYTHONPATH=testkit/src python3 -m recipe_testkit cold-warm \
    --server-cmd "subframe serve --port 18091 --core ./libmy_core.so --model /path/to/weights" \
    --port 18091 --model my-core --receipt receipts/cold-warm.json
  # Or against an already-running server via `subframe gate --url ... --only cold_warm`
  ```
- **Measured roofline ceiling** (shipped `hardware/*.toml` profiles start without `[roofline]` sections; measure on your target host and never substitute vendor specs — `--mock --write` is rejected and `hardware.load()` verifies that `[roofline]` references an existing non-mock receipt whose ceilings match):
  `PYTHONPATH=testkit/src python3 -m recipe_testkit roofline-probe --write hardware/<name>.toml`
- **Same-host ABBA comparison** (when explicitly needed alongside BetterBench for micro-controlled A/B verification):
  `PYTHONPATH=testkit/src python3 -m recipe_testkit abba --help` (and `decide` for recorded cell directories).
- **Soak test**:
  `PYTHONPATH=testkit/src python3 -m recipe_testkit soak --url http://127.0.0.1:8080 --model my-core --minutes 30`
