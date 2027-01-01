---
name: subframe-verify
description: "Canonical SubFrame verification and release-candidate gating workflow: ABI checks, independent-reference multi-regime KL + precision matrix, fail-closed --release-candidate gate, BetterBench, negative controls, make check, and full-history publish-check."
---

# SubFrame: Canonical Verification & Release-Candidate Gate

Use this skill before declaring any model core, ABI change, shell change, optimization, or release candidate ready. Never substitute estimates, compile-only checks, or self-consistency replays for independent execution receipts.

## 1. Release-Candidate Verification Flow (Mandatory Before Shipping)

Every release candidate must clear all five stages on the exact outgoing build and commit SHA:

1. **ABI & capability contract** (`subframe check-abi --json` exits `0`, zero slot leaks).
2. **Independent-reference multi-regime KL + precision matrix** (`>= 256` scored positions per required regime, independent reference provenance, no undisclosed precision drops, verdict `LOSSLESS` or `PRECISION_MATCHED`).
3. **Fail-closed release-candidate gate** (`subframe gate --release-candidate ...` with zero skipped gates and explicit `kl_verdict`).
4. **BetterBench served speed bound to the exact verified build/flags** (`subframe bench`, plus `opencode-concurrency` and `cold-warm` receipts).
5. **Full-history public-identifier & forbidden-filename scan** (`make publish-check-history` / `publish-check --history .` exits `0`).

### 1A. Core ABI, Capabilities & In-Process Microbenchmark

```sh
# 1. ABI contract + slot lifecycle + positive SLOT_COW/IN_MODEL_MTP/LOGITS_TOPK + negative unsupported-flag checks
subframe check-abi --core ./libmy_core.so --model /path/to/weights --json

# 2. Merged ISA / device / model / core capability snapshot
subframe capabilities --core ./libmy_core.so --model /path/to/weights

# 3. In-process decode microbenchmark + host overhead + phase waterfall (label separately from served BetterBench)
subframe bench-decode --core ./libmy_core.so --model /path/to/weights \
  --batch-size 1 --prompt-tokens 64 --steps 64 --warmup 8 --profile --json
```

### 1B. Independent-Reference Multi-Regime KL & Precision Matrix

- **Self-consistency is NOT accuracy proof:** `subframe kl-eval --core X --ref-core X` verifies repeatability/plumbing only (`SELF_CONSISTENCY_ONLY`) and is automatically rejected in `--release-candidate` mode.
- **Independent reference required:** Pair the candidate against an independent reference engine (`--ref-core` or `--ref-url`) with distinct `engine`, `build_digest`, and `endpoint_id`, matching `weights_digest`/`tokenizer_digest`, and identical token IDs/positions/masks.
- **Multi-regime coverage required:** Evaluate every applicable dispatch regime (`decode`, `prefill`, `batched_decode`, plus any recipe-declared regimes such as speculative verify/commit paths) with `>= 256` actually scored positions per regime and `--top-k 64` (`>= 32` minimum in RC mode). Never pool away a failing minority regime (such as an `M >= 8` switch).
- **Precision matrix audit required:** Supply `precision_matrix` rows covering every layer/operator and dispatch regime (`reference_precision`, `candidate_precision`, `verdict`). Zero KL alone never proves `LOSSLESS`:
  - `LOSSLESS` requires lossless precision rows plus `bit_identical_logits: true`, zero KL (`mean_kl == p99_kl == peak_kl == 0`), `top1_match_rate == 1.0`, zero missing support, and zero paired greedy divergences across all regimes.
  - `PRECISION_MATCHED` requires reference precision or higher throughout (no `LOSSY` rows or undisclosed precision drops) and all per-regime KL, top-1 (`>= 0.96`), support, and paired greedy budgets within bounds.
  - `LOSSY_FAIL` is emitted on any threshold violation, non-finite metric (`NaN`/`Inf`), missing cell, non-independent/circular reference, duplicated trace replay, or undisclosed precision drop.

```sh
# In-process independent reference across decode and prefill regimes
subframe kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --model /path/to/weights --mode decode --tokens 256 --top-k 64 --out receipts/kl_decode.json
subframe kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --model /path/to/weights --mode prefill --tokens 256 --top-k 64 --out receipts/kl_prefill.json

# Or against live candidate and independent reference servers
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 \
  --mode prefill --tokens 256 --top-k 64 --out receipts/kl_prefill.json
```

### 1C. Fail-Closed Release-Candidate Gate (`--release-candidate`)

`--release-candidate` refuses `--quick`, refuses `--skip kl_eval`, forbids any skipped gate, and fails closed (`LOSSY_FAIL`) if neither `--kl-cmd` nor `--kl-receipt` supplies a complete independent-reference multi-regime KL + precision matrix report:

```sh
# Full fail-closed release-candidate gate with pre-captured KL + precision matrix receipt
subframe gate --release-candidate \
  --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json --long-context 8192 \
  --mmlu testkit:mmlu200 --grounded testkit:office-grounded --tool-chains testkit:office-tools \
  --kl-receipt receipts/kl_matrix.json \
  --head '{"kit":"subframe-0.1","dev":false,"recipe":"my-core","machine":{"gpu_sku":"<sku>","gpu_count":1,"card_topology":"single"}}' \
  --receipt receipts/gate_rc.json

# Or run a command that produces the multi-regime KL + precision matrix JSON into {out}
subframe gate --release-candidate \
  --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json --long-context 8192 \
  --mmlu testkit:mmlu200 --grounded testkit:office-grounded --tool-chains testkit:office-tools \
  --kl-cmd "./scripts/run_rc_kl_matrix.sh --url {url} --model {model} --out {out}" \
  --head '{"kit":"subframe-0.1","dev":false,"recipe":"my-core","machine":{"gpu_sku":"<sku>","gpu_count":1,"card_topology":"single"}}' \
  --receipt receipts/gate_rc.json

# Verify the receipt schema and public-identifier hygiene
PYTHONPATH=testkit/src python3 -m recipe_testkit receipt receipts/gate_rc.json
```

## 2. Negative Controls (Prove the Gate Fails Closed)

Before trusting a green RC receipt, verify both the automated selftest suite and an explicit missing-reference negative control:

```sh
# 1. Full 13-gate + RC KL planted-fault selftest (every gate & planted RC fault must fail red; clean controls pass green)
# Covers: self_kl_zero, one_token_zero_top1, missing_regime_cell, nan_metric,
# failing_minority_m8, undisclosed_precision_drop, circular_reference, same_backend_endpoint, rc_missing_kl_input
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# 2. Explicit negative control: --release-candidate without --kl-cmd/--kl-receipt MUST exit 1 (LOSSY_FAIL)
PYTHONPATH=testkit/src python3 -m recipe_testkit gate --release-candidate \
  --url http://127.0.0.1:8080 --only kl_eval

# 3. Clean positive control on the stand-in mock server (all 13 gates pass, 0 skipped, kl_verdict=PRECISION_MATCHED)
PYTHONPATH=testkit/src python3 -m recipe_testkit gate --release-candidate --mock
```

## 3. Served Speed, Concurrency & Cold/Warm Benchmarks

Bind every speed receipt to the exact same build digest, launch flags, and verified regimes checked in §1:

```sh
# Default served speed / head-to-head comparison benchmark (BetterBench is the required default)
subframe bench --url http://127.0.0.1:8080 --model my-core --target candidate --receipt receipts/betterbench.json
subframe bench --compare base.json cand.json --base-name baseline --cand-name candidate --receipt receipts/compare.json

# Concurrent real-app workload + multimodal image/KV prefix-cache safety
PYTHONPATH=testkit/src python3 -m recipe_testkit opencode-concurrency \
  --url http://127.0.0.1:8080 --model my-core --concurrency 2 --tasks tetris,website

# Cold-start vs warm-start benchmark (fresh server boot latency + cold miss vs warm prefix-cache speedup)
PYTHONPATH=testkit/src python3 -m recipe_testkit cold-warm \
  --url http://127.0.0.1:8080 --model my-core --receipt receipts/cold-warm.json
```

### Gate Prerequisites & Minimal `gates/hashes.json` (Schema 1)

| Gate | Required Flag | Notes |
| --- | --- | --- |
| `hashes`, `nondeterminism` | `--hashes <path>` | Both require a Schema 1 hashes table (`nondeterminism` uses its first prompt + `seeds[0]`) |
| `cache_parity` | *(none)* | Runs on any core (`max_context_tokens >= 4096`) |
| `canary` | *(none)* | Requires instruction-tuned weights (checks for `U+FFFD` and repetition loops) |
| `long_context` | `--long-context <N,...>` | Requires `max_context_tokens >= max(N)` |
| `kl_eval` | `--kl-cmd` or `--kl-receipt` | Mandatory in `--release-candidate` mode; core needs `SF_CORE_CAP_LOGITS_TOPK` |
| `mmlu`, `grounded`, `tools` | `--mmlu`, `--grounded`, `--tool-chains` | Built-ins: `testkit:mmlu200`, `testkit:office-grounded`, `testkit:office-tools` |
| `image_prefix_cache` | *(none)* | Verifies multimodal `image_url` prefix reuse/invalidation or clean 4xx without text KV eviction |
| `cold_warm` | *(none)* | Verifies cold miss (`cached_tokens == 0`) vs warm shared-prefix TTFT speedup and steady decode |
| `readiness`, `coding_acceptance` | *(none)* | Require instruction-tuned weights (`readiness` also requires `max_context_tokens >= 8192`) |

Minimal Schema 1 `gates/hashes.json` (populate hex digests from `subframe.token_sha` or `subframe.token_sha256` in responses):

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

## 4. Zero-Allocation Hot-Path Proof

Whenever `crates/rk-abi` or `crates/rk-scheduler` changes, confirm zero steady-state engine-thread heap allocations across decode/verify ticks (see [`docs/agent/request-lifecycle.md`](../../docs/agent/request-lifecycle.md)):

```sh
cargo test -p rk-scheduler --test zero_alloc_scheduler -- --nocapture
```

Required output line:
```text
ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0
```

## 5. Full Repository Local CI & Full-History Hygiene

Tree-only `make scrub` is **not** sufficient before pushing or publishing a release because deleted private paths, hostnames, credentials, or forbidden artifacts (such as `.out`, `.log`, `.env`, keys, or dumps) remain reachable in git history. Run both `make check` and full-history scanning on the exact commit SHA:

```sh
make check
make publish-check-history                          # scans outgoing refs (origin/dev..HEAD by default)
make publish-check-history REVS=--all               # scans full git history across all refs (standalone releases)
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .
```

All 14 `make check` targets (`rust-check`, `abi-check`, `primitives-check`, `templates-check`, `examples-check`, `web-check`, `py-lint`, `py-test`, `selftest`, `scrub`, `shell`, `names`, `lines`, `whitespace`) and `make publish-check-history` (plus `REVS=--all` for standalone public releases) must exit `0`.

## 6. Troubleshooting

If any check fails, look up the exact error string in [`docs/agent/failure-modes.md`](../../docs/agent/failure-modes.md).
