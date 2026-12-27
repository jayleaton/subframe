# Verification & Benchmarking Guide

SubFrame ships an end-to-end verification and measurement stack spanning the C11 ABI, in-process decode latency, float64 KL divergence, served OpenAI correctness gates with planted faults, ABBA benchmarks, soak testing, and measured hardware rooflines.

## 1. Local CI (`make check`)

Before committing any change to `recipe-kit`, run:

```sh
make check
```

This runs all 14 checks in one command: Rust formatting/clippy/tests (`rust-check`), strict C11/C++17 ABI header compilation (`abi-check`), primitive header + host unit tests (`primitives-check`), scaffolding + building + ABI-checking all 4 `subframe new` templates (`templates-check`), CPU `BACKEND=cpu` builds, host unit tests (`zig build test` and C loader/replay tests), ABI checks, and self-reference KL smoke checks on reference cores (`examples-check`; CUDA `.cu`/`.cuh` files are not built in CPU CI), Go web linting, boundary checks, race-tested docs/link verification, and static binary build (`web-check`), Python ruff lint/format (`py-lint`), `pytest` (`py-test`), `recipe_testkit selftest` (`selftest`), `publish-check` (`scrub`), `shellcheck` (`shell`), `real_names.py` (`names`), `max_lines.py 600` (`lines`), and `git diff --check` (`whitespace`).

Before opening a pull request, also scan full commit history:

```sh
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .
```

## 2. Validating a Model Core (`subframe check-abi`, `subframe bench-decode`, `subframe kl-eval`)

### ABI Contract Check
```sh
subframe check-abi --core ./libmy_core.so --model /path/to/weights --json
```
Verifies vtable layout, `probe_caps`, `core_create`, `core_load_weights`, `core_describe`, valid JSON object from `core_capabilities_json`, slot lifecycle, `PREFILL`, `DECODE`, `VERIFY_REPLAY` + `slot_commit_batch`, positive-path `slot_clone_cow` (when `SF_CORE_CAP_SLOT_COW` is advertised) and `RETURN_TOPK` / `ALL_ROW_LOGITS` invariants (when `SF_CORE_CAP_LOGITS_TOPK` is advertised), explicit `SF_ERR_UNSUPPORTED` on unadvertised optional flags, and zero slot leaks.

### In-Process Decode Microbenchmark & Phase Waterfall
```sh
subframe bench-decode --core ./libmy_core.so --model /path/to/weights \
  --batch-size 1 --prompt-tokens 64 --steps 64 --warmup 8 --profile --json
```
Measures plain-decode throughput directly through `CoreHandle` with zero HTTP/tokenizer noise, reporting `mode: "plain_decode"`, `tokens_per_sec`, `ms_per_token`, `host_overhead_p50_us`, `host_overhead_p99_us`, `gpu_step_mean_us`, and per-phase `phase_mean_us`.

### Teacher-Forced Float64 Top-K Truncated KL Approximation (`subframe kl-eval`)
Once your core advertises `SF_CORE_CAP_LOGITS_TOPK` and populates `out_top_ids`, raw FP32 `out_top_logits`, and full-vocab `out_row_lse`:

```sh
# In-process core vs reference core
subframe kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --model /path/to/weights --mode decode16 --tokens 256 --top-k 64 --out kl_decode16.json

# Live HTTP servers (uses POST /v1/internal/teacher_force)
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 \
  --mode prefill --tokens 256 --top-k 64 --out kl_prefill.json
```

`--mode` supports `decode`, `decode16`, and `prefill`. The fail-closed output JSON reports `estimator` (`"topk_truncated_kl_approx"`), `fallback_policy`, `missing_support_count`, `missing_support_rows`, `ref_support_entries`, `tokens_compared`, `mean_kl`, `peak_kl`, `p95_kl`, `p99_kl`, and `top1_match_rate`.

## 3. Served Correctness Gates (`subframe gate` & `recipe_testkit`)

Every gate in `recipe_testkit` must prove both a green pass on a clean server and a red failure on its planted fault. Verify the harness itself with:

```sh
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest
```

To gate your running server (11 gates: `hashes`, `cache_parity`, `long_context`, `nondeterminism`, `canary`, `mmlu`, `grounded`, `tools`, `readiness`, `coding_acceptance`, `kl_eval`):

```sh
subframe gate --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json \
  --mmlu testkit:mmlu200 \
  --grounded testkit:office-grounded \
  --tool-chains testkit:office-tools \
  --kl-cmd "subframe kl-eval --url {url} --ref-url http://127.0.0.1:8081 --out {out}" \
  --head '{"kit":"subframe-0.1","dev":"cpu","recipe":"my-core","machine":{"gpu_sku":"cpu","gpu_count":0,"card_topology":"none"}}' \
  --receipt receipts/gate.json
```

When `--receipt` is passed, `--head` must provide `kit`, `dev`, and `recipe`; if `machine` is present, it must be an object with `gpu_sku`, `gpu_count`, and `card_topology`.

Validate any receipt with:

```sh
PYTHONPATH=testkit/src python3 -m recipe_testkit receipt receipts/gate.json
```

### Gate Prerequisites & Minimal `gates/hashes.json` (Schema 1)

- **`--hashes <path>`** is required by both `hashes` and `nondeterminism` (otherwise they report `SKIP: needs --hashes`). `gate` fails closed (exits non-zero) if `0` gates execute or if any gate explicitly requested via `--only` / `--quick` is skipped due to missing inputs.
- **`--long-context <N,...>`**, **`--mmlu`**, **`--grounded`**, **`--tool-chains`**, and **`--kl-cmd`** unlock `long_context`, `mmlu`, `grounded`, `tools`, and `kl_eval` respectively.
- **`cache_parity`**, **`hashes`**, **`nondeterminism`**, and **`kl_eval`** work on synthetic or toy cores (`max_context_tokens >= 4096`). **`canary`** works on clean text-emitting mock cores (such as `rk-mock-core`), while random-weight synthetic cores using `MockTokenizer` can emit bytes `128..255` that decode to `U+FFFD` and fail `canary`. **`readiness`** (`max_context_tokens >= 8192`), **`coding_acceptance`**, **`mmlu`**, **`grounded`**, and **`tools`** require real instruction-tuned weights.

Minimal Schema 1 `gates/hashes.json` (copy 12- or 64-char lowercase hex digests from `subframe.token_sha` / `subframe.token_sha256` in completion responses; `recipe_testkit` also accepts legacy `recipe_kit.*` keys):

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
      "fibonacci-raw": {"greedy": "<12-or-64-hex>", "sampled": ["<hex-101>", "<hex-202>"]},
      "gpu-chat-no-think": {"greedy": "<12-or-64-hex>", "sampled": ["<hex-101>", "<hex-202>"]}
    }
  }
}
```

## 4. Measured Rooflines, ABBA Benchmarks & Soak Tests

- **Roofline Probe**: Shipped `hardware/*.toml` profiles start without `[roofline]` sections (never copy TFLOP/s or GB/s numbers from marketing spec sheets). Measure the actual machine and write a receipt-backed `[roofline]` section into `hardware/<name>.toml`:
  ```sh
  PYTHONPATH=testkit/src python3 -m recipe_testkit roofline-probe --write hardware/<name>.toml
  ```
- **ABBA Comparison**: Compare two builds or cores on the same host with interleaved fresh servers (`abba`) and replay cell directories into a statistical verdict (`decide`):
  ```sh
  PYTHONPATH=testkit/src python3 -m recipe_testkit abba --help
  PYTHONPATH=testkit/src python3 -m recipe_testkit decide --help
  ```
- **Soak Test**: Verify memory floors, thermal ceilings, and long-horizon stability:
  ```sh
  PYTHONPATH=testkit/src python3 -m recipe_testkit soak --url http://127.0.0.1:8080 \
    --model my-core --minutes 30 --workers 4 --floor-gib 4.0 --hard-c 90
  ```
- **Zero-Allocation Scheduler Check**: Prove zero heap allocations on the dedicated engine thread across steady-state decode, speculative `VERIFY_REPLAY`, native MTP, and seeded sampling ticks (HTTP parsing, tokenization, and request admission still allocate per request):
  ```sh
  cargo test -p rk-scheduler --test zero_alloc_scheduler -- --nocapture
  ```
