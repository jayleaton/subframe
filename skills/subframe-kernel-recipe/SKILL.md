---
name: subframe-kernel-recipe
description: "Use when starting a standalone SubFrame inference recipe, integrating custom kernels into a model core, or deciding what to optimize and how to verify it against a reference."
---

# Build a kernel recipe with SubFrame

Start with one device, one working reference and a repeatable workload. Record the
checkpoint and tokenizer revisions, precision, context length, batch sizes and
target hardware. Decide whether the change must preserve exact tokens or needs
an explicit quality budget. Keep the reference runnable throughout development.

## Draw the boundary at one batched step

| SubFrame supplies | Your recipe implements |
| --- | --- |
| OpenAI-compatible HTTP/SSE, Hugging Face tokenization, `minijinja` chat templates and a tool-call/reasoning codec | Weight validation, loading, packing and the forward pass |
| Continuous batching and speculative decode scheduling | Prefill, decode, verification and any model-specific draft kernels |
| Prefix-cache metadata and spill hooks | Opaque KV, recurrent or hybrid state behind each `slot_id`, including snapshot, restore and commit semantics |
| Multi-rank coordination and `subframe worker` | Weight shards, device placement, collectives and pipeline transfers |

Keep the stock CLI for kernel work. If a service needs a different tool syntax,
embed with `subframe::Server::builder(core)` and supply an `OutputCodec` through
`.output_codec(...)`. The [Rust embedding skill](../subframe-rust-embed/SKILL.md)
covers the other `subframe::ports::*` adapters for inference, spill storage,
tokenization, formatting and scheduling. See `crates/subframe/src/ports.rs` and
`crates/subframe/examples/custom_adapters.rs` to swap a port without forking.

## Set up a standalone repository

With `subframe` on PATH, run this outside the framework checkout for a CPU
smoke test. The [new-core skill](../subframe-new-core/SKILL.md) covers C++,
Rust and Zig builds too.

```sh
subframe new my-core --lang c --backend cpu
cd my-core
make
subframe check-abi --json
```

This checks a mock implementation. For an existing engine, keep its build and
use the generated project alongside it as an ABI reference. Organize the
standalone recipe around these pieces:

- **ABI and build** — Pin `include/subframe_core.h` to the CLI revision. Keep
  `src/core.c` thin, exporting `sf_core_export_v1` with a stable `SfCoreVtableV1`.
  Link the loader, slot management and backend kernels into the same library.
- **Launch settings** — In [subframe.toml](../../docs/agent/cli-and-manifest.md),
  point `[core].library` at the built plugin and replace `[core].model` with the
  weights directory. Resolve relative paths from the manifest. Start with
  `spec_mode = "off"` under `[core]`. Set `max_batch_size` and `max_context_tokens`
  under `[serve]` to fit weights, slot state and scratch space together.
- **Tests and evidence** — Keep small reference vectors and replay tests with
  the source. Store large weights separately. Save build revisions, launch
  settings, quality results and benchmark receipts for each comparison.

## Implement and test the first kernel

1. Validate shapes and strides at load time. Bind specialized kernels then,
   preallocate slot storage and scratch, and keep per-op dynamic dispatch out
   of `step()`. Own graph capture and replay in the backend. Check a device
   trace for launch gaps before investing in graphs.
2. Adopt [primitives](../subframe-primitives/SKILL.md) individually. Examples
   include `primitives/common/sf_arena.h`, `primitives/cuda/sf_cuda_graph_cache.h`,
   `primitives/hip/sf_hip_frame_graphs.h` and `primitives/metal/sf_metal_cb.h`.
   Keep a specialized path when it wins on the target workload.
3. Compare kernel outputs against the reference for one row, a mixed batch and
   a tail tile. Then check state across calls. For `SF_STEP_VERIFY_REPLAY`,
   snapshot each slot before processing the anchor and drafts. Call
   `slot_commit_batch` with counts zero and two on separate slots. The next
   decode must match independent runs retaining nothing and retaining the
   anchor plus one draft, respectively. Restore recurrent state as well as KV.
4. Advertise only implemented capabilities. Use `sf_core_query_extension_v1`
   for optional extensions such as `subframe.sampling_step.v1`. Follow the
   [ABI contract](../../docs/agent/abi-contract.md) for unsupported operations.
   Instrument allocations after warmup and verify zero steady-state heap
   allocations in decode, replay and commit, including sampled paths.

## Measure before tuning

Use a matching hardware-only profile from `hardware/*.toml`. Keep transport
facts in `[comm]` and tuning choices explicit in the recipe. On CUDA or HIP,
set `PROFILE` to an existing writable copy of the profile in the recipe and
`TESTKIT` to the absolute path of SubFrame's `testkit/src`. From the recipe root:

```sh
PYTHONPATH="$TESTKIT" python3 -m recipe_testkit roofline-probe --write "$PROFILE"
subframe check-abi --json
subframe bench-decode --steps 64 --profile --json
```

Keep the probe receipt with the profile. Only a real probe establishes measured
ceilings. Estimate a lower bound on seconds per token as the larger of bytes
transferred divided by measured bytes/s and operations divided by measured
operations/s at matching precision. Account for accepted tokens in speculative
runs. Profile prefill and decode separately, rank kernels by recoverable time
and change one thing. Recheck at served row counts with realistic cache reuse.

For multiple GPUs, compare against the single-rank reference first. Use
`subframe serve --profile "$PROFILE" --tp 2 --devices 0,1` to split tensors
or replace `--tp 2` with `--pp 2` to split stages. Follow the
[multi-rank guide](../../docs/agent/multi-rank-tp-pp.md) for worker ranks and
rendezvous. Verify numerical parity and measure transfer time on real devices.

## Prove the served result

Run `subframe serve` from the recipe root. In another terminal set `URL` and
`REF_URL` to the candidate and independent reference server origins, `MODEL`
to the served model ID and `TESTKIT` as above. Install BetterBench for speed runs.

```sh
subframe kl-eval --url "$URL" --ref-url "$REF_URL" --out kl.json
subframe gate --testkit-dir "$TESTKIT" --url "$URL" --model "$MODEL"
subframe bench --testkit-dir "$TESTKIT" --url "$URL" --model "$MODEL" --target candidate --receipt candidate.json
```

- Run top-K KL only when both cores support `SF_CORE_CAP_LOGITS_TOPK` and
  vocabulary size is at least 4096. For lossless changes compare greedy token
  hashes and seeded samples. For precision changes also check task quality.
- Inspect skips across all 13 verification gates. For any release candidate or
  published claim, follow the canonical workflow in
  [`subframe-verify`](../subframe-verify/SKILL.md): run
  `subframe gate --release-candidate` with an independent-reference multi-regime
  KL + precision matrix receipt (`LOSSLESS` or `PRECISION_MATCHED`, zero skipped
  gates), verify negative controls (`recipe_testkit selftest`), and run
  `make publish-check-history` (`publish-check --history .`).
- Use `subframe bench` with BetterBench for both builds. Alternate baseline
  and candidate in A/B/B/A order with distinct receipts, identical prompts,
  concurrency, cache state and power settings. Report median and spread for
  prefill and decode separately. Treat differences within noise as inconclusive.

Return the reproducible build and launch commands, changed kernel, reference,
gate coverage, quality deltas and measured speed with receipts. Identify
untested hardware or missing evidence explicitly.
