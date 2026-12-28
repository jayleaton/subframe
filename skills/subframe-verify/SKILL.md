---
name: subframe-verify
description: "Verify a SubFrame model core or repository change with real receipts: subframe check-abi, bench-decode, kl-eval, gate, zero-alloc scheduler proof, make check, and publish-check --history."
---

# SubFrame: End-to-End Verification & Receipts

Use this skill before declaring any model core, ABI change, shell change, or PR ready. Never substitute estimates or compile-only checks for real execution receipts.

## 1. Model Core Verification (Plugin or Static Core)

Run directly against the compiled `subframe` binary (`cargo build --bin subframe`):

```sh
# 1. ABI contract + slot lifecycle + positive SLOT_COW/IN_MODEL_MTP/LOGITS_TOPK + negative unsupported-flag checks
subframe check-abi --core ./libmy_core.so --model /path/to/weights --json

# 2. Merged ISA / device / model / core capability snapshot
subframe capabilities --core ./libmy_core.so --model /path/to/weights

# 3. Default served speed / head-to-head comparison benchmark (BetterBench is the required default; no biased benchmarks)
subframe bench --url http://127.0.0.1:8080 --model my-core --target candidate --receipt receipts/betterbench.json
subframe bench --compare base.json cand.json --base-name baseline --cand-name candidate --receipt receipts/compare.json

# 4. In-process decode microbenchmark + host overhead + phase waterfall
subframe bench-decode --core ./libmy_core.so --model /path/to/weights \
  --batch-size 1 --prompt-tokens 64 --steps 64 --warmup 8 --profile --json

# 5. Fail-closed float64 top-K truncated KL approximation (requires SF_CORE_CAP_LOGITS_TOPK and vocab_size >= 4096)
subframe kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --model /path/to/weights --mode decode16 --tokens 256 --top-k 64 --out kl_decode16.json
```

If evaluating a live server instead of an in-process `.so`:
```sh
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 \
  --mode prefill --tokens 256 --top-k 64 --out kl_prefill.json
```

## 2. Served Correctness Gates (`subframe gate` / `recipe_testkit`)

```sh
# Fast stand-in smoke check
subframe gate --mock --quick

# Full 13-gate planted-fault selftest (every gate must pass clean AND fail red on its fault)
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# Concurrent OpenCode real-app workload (Tetris + website) + multimodal image/KV prefix-cache safety
PYTHONPATH=testkit/src python3 -m recipe_testkit opencode-concurrency \
  --url http://127.0.0.1:8080 --model my-core --concurrency 2 --tasks tetris,website

# Cold-start vs warm-start benchmark (fresh server boot latency + cold miss vs warm prefix-cache speedup)
PYTHONPATH=testkit/src python3 -m recipe_testkit cold-warm \
  --url http://127.0.0.1:8080 --model my-core --receipt receipts/cold-warm.json

# Gate a real running server and write a verified receipt (`--head` is required with `--receipt`; fails closed if 0 gates run or an explicit `--only`/`--quick` gate is skipped)
subframe gate --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json \
  --head '{"kit":"subframe-0.1","dev":"cpu","recipe":"my-core","machine":{"gpu_sku":"cpu","gpu_count":0,"card_topology":"none"}}' \
  --receipt receipts/gate.json

# Verify the receipt schema and public-identifier hygiene
PYTHONPATH=testkit/src python3 -m recipe_testkit receipt receipts/gate.json
```

### Gate Prerequisites & Minimal `gates/hashes.json` (Schema 1)

| Gate | Required Flag | Notes |
| --- | --- | --- |
| `hashes`, `nondeterminism` | `--hashes <path>` | Both require a Schema 1 hashes table (`nondeterminism` uses its first prompt + `seeds[0]`) |
| `cache_parity` | *(none)* | Runs on any core (`max_context_tokens >= 4096`) |
| `canary` | *(none)* | Requires instruction-tuned weights (checks for `U+FFFD` and repetition loops; random-weight synthetic cores with `MockTokenizer` can emit bytes `128..255` -> `U+FFFD`) |
| `long_context` | `--long-context <N,...>` | Requires `max_context_tokens >= max(N)` |
| `kl_eval` | `--kl-cmd "<cmd>"` | Placeholders `{url}`, `{model}`, `{out}`; core needs `SF_CORE_CAP_LOGITS_TOPK` |
| `mmlu`, `grounded`, `tools` | `--mmlu`, `--grounded`, `--tool-chains` | Built-ins: `testkit:mmlu200`, `testkit:office-grounded`, `testkit:office-tools` (instruction-tuned weights) |
| `image_prefix_cache` | *(none)* | Verifies multimodal `image_url` prefix reuse/invalidation on vision servers and clean 4xx fail-closed handling without evicting text KV prefix cache on text-only servers |
| `cold_warm` | *(none)* | Verifies cold request (`cached_tokens == 0`) vs warm shared-prefix speedup (`warm_ttft < cold_ttft`, `cached_tokens > 0`, steady decode tok/s) |
| `readiness`, `coding_acceptance` | *(none)* | Require instruction-tuned weights (`readiness` also requires `max_context_tokens >= 8192`) |

Minimal Schema 1 `gates/hashes.json` (populate hex digests from `subframe.token_sha` or `subframe.token_sha256` in completion responses; `recipe_testkit` also accepts legacy `recipe_kit.*` keys):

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

## 3. Zero-Allocation Hot-Path Proof

Whenever `crates/rk-abi` or `crates/rk-scheduler` changes, confirm zero steady-state engine-thread heap allocations across decode/verify ticks (per-request HTTP parsing, tokenization, and request admission allocate normally; see [`docs/agent/request-lifecycle.md`](../../docs/agent/request-lifecycle.md)):

```sh
cargo test -p rk-scheduler --test zero_alloc_scheduler -- --nocapture
```

Required output line:
```text
ZERO_ALLOC_SCHEDULER_RECEIPT: plain=0 verify_replay=0 mtp=0 sampled=0
```

## 4. Full Repository Local CI & History Hygiene

Run on the exact commit SHA before every commit and PR:

```sh
make check
PYTHONPATH=testkit/src python3 -m recipe_testkit publish-check --history .
```

All 14 `make check` targets (`rust-check`, `abi-check`, `primitives-check`, `templates-check`, `examples-check`, `web-check`, `py-lint`, `py-test`, `selftest`, `scrub`, `shell`, `names`, `lines`, `whitespace`) and `publish-check --history .` must exit `0`.

## 5. Troubleshooting

If any check fails, look up the exact error string in [`docs/agent/failure-modes.md`](../../docs/agent/failure-modes.md).
