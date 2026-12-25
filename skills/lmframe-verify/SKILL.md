---
name: lmframe-verify
description: "Verify an LmFrame model core or repository change with real receipts: lmf check-abi, bench-decode, kl-eval, gate, zero-alloc scheduler proof, make check, and publish-check --history."
---

# LmFrame: End-to-End Verification & Receipts

Use this skill before declaring any model core, ABI change, shell change, or PR ready. Never substitute estimates or compile-only checks for real execution receipts.

## 1. Model Core Verification (Plugin or Static Core)

Run directly against the compiled `lmf` binary (`cargo build --bin lmf`):

```sh
# 1. ABI contract + slot lifecycle + negative unsupported-flag checks
lmf check-abi --core ./libmy_core.so --model /path/to/weights --json

# 2. Merged ISA / device / model / core capability snapshot
lmf capabilities --core ./libmy_core.so --model /path/to/weights

# 3. In-process decode throughput + host overhead + phase waterfall
lmf bench-decode --core ./libmy_core.so --model /path/to/weights \
  --batch-size 1 --prompt-tokens 64 --steps 64 --warmup 8 --profile --json

# 4. Exact float64 Top-and-KLD (requires LMF_CORE_CAP_LOGITS_TOPK)
lmf kl-eval --core ./libmy_core.so --ref-core ./libref_core.so \
  --model /path/to/weights --mode decode16 --tokens 256 --top-k 64 --out kl_decode16.json
```

If evaluating a live server instead of an in-process `.so`:
```sh
lmf kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 \
  --mode prefill --tokens 256 --top-k 64 --out kl_prefill.json
```

## 2. Served Correctness Gates (`lmf gate` / `recipe_testkit`)

```sh
# Fast stand-in smoke check
lmf gate --mock --quick

# Full 11-gate planted-fault selftest (every gate must pass clean AND fail red on its fault)
PYTHONPATH=testkit/src python3 -m recipe_testkit selftest

# Gate a real running server and write a receipt
lmf gate --url http://127.0.0.1:8080 --model my-core \
  --hashes gates/hashes.json --receipt receipts/gate.json

# Verify the receipt schema and public-identifier hygiene
PYTHONPATH=testkit/src python3 -m recipe_testkit receipt receipts/gate.json
```

## 3. Zero-Allocation Hot-Path Proof

Whenever `crates/rk-abi` or `crates/rk-scheduler` changes, confirm zero steady-state allocations:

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

All 12 `make check` targets (`rust-check`, `abi-check`, `primitives-check`, `templates-check`, `py-lint`, `py-test`, `selftest`, `scrub`, `shell`, `names`, `lines`, `whitespace`) and `publish-check --history .` must exit `0`.

## 5. Troubleshooting

If any check fails, look up the exact error string in [`docs/agent/failure-modes.md`](../../docs/agent/failure-modes.md).
