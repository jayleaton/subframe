# qwen35b-cuda

Self-contained C11/CUDA reference Model Core for the Qwen3.5-35B-A3B hybrid MoE architecture implementing `include/subframe_core.h` v1.0 (`sf_core_export_v1`).

## Architecture Highlights

- **Hybrid 40-layer backbone**: 30 Gated DeltaNet (`linear_attention`) layers + 10 QSA-indexed GQA (`full_attention`) layers with 4-stream gated hyper-connections (`hc_count = 4`), 256-expert top-8 Sparse MoE (`moe_intermediate_size = 512`) + sigmoid-gated shared expert, and hashed n-gram Per-Layer Embedding (PLE) at layer 2 (`ple_layer_ids = [2]`).
- **Strictly opt-in SubFrame primitives**:
  - `primitives/cuda/sf_cuda_loader.h` + `sf_cuda_caps.h`: runtime `libcuda.so.1` capability probing.
  - `primitives/cuda/sf_cuda_graph_cache.h`: shape-keyed LRU CUDA Graph capture & replay cache (`graphs_replayed > 0` on steady-state decode).
  - `primitives/common/sf_mmap_weights.h`: zero-copy POSIX `mmap` safetensors shard loading and direct host-mapped 128-shard PLE n-gram table gather.
  - `primitives/common/sf_arena.h`: zero-allocation steady-state GPU scratch arena.
  - `primitives/common/sf_phase_timer.h`: flag-gated `--profile` phase waterfall telemetry.
- **Full SubFrame ABI capabilities**:
  - `SF_CORE_CAP_LOGITS_TOPK` (`SF_STEP_FLAG_RETURN_TOPK`, `SF_STEP_FLAG_ALL_ROW_LOGITS`, exact FP32 `out_row_lse`) for native `subframe kl-eval` and stochastic sampling.
  - `SF_CORE_CAP_SLOT_COW` (`slot_clone_cow`) for hybrid KV + recurrent SSM + conv1d + PLE prefix caching (`cache_parity` and multi-turn `prefix_cache`).
  - `SF_CORE_CAP_DETERMINISTIC` + `SF_STATE_RECURRENT_REPLAY` (`slot_snapshot`, `slot_rollback`, `slot_commit_batch`).
- **Dual build modes**:
  - `BACKEND=cpu` (default): CPU-safe ABI smoke build with zero CUDA SDK dependency, verified in `make check`.
  - `BACKEND=cuda`: full CUDA implementation targeting FP8 block-128 MoE + BF16 dense checkpoints with cuBLAS Tensor Core prefill and CUDA-graph-captured decode.

## Build & Verify

### CPU ABI smoke mode (no GPU required)

```sh
make BACKEND=cpu
subframe check-abi
subframe capabilities
subframe kl-eval --mode decode --tokens 16 --ref-core ./libqwen35b_cuda.so
```

### CUDA build & live serving

```sh
make BACKEND=cuda CUDA_ARCH=native
subframe check-abi --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8
subframe capabilities --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8
subframe bench-decode --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8 --steps 64 --profile
subframe serve --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8 --port 8080
```

Once serving on `http://127.0.0.1:8080`:

```sh
subframe gate --url http://127.0.0.1:8080 --model qwen35b-cuda --only cache_parity,canary,grounded
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8080 --mode decode --tokens 32
```

## Ports & Adapters (Opaque Hybrid MoE/GDN/PLE State + Custom Shell Adapters)

SubFrame separates model-owned state from shell-owned serving subsystems through five explicit **Ports & Adapters**:

- **Zero shell edits for exotic hybrid state (Model Core & KV Port)**: All 40 layers of Qwen3.5-35B-A3B state — 30 Gated DeltaNet recurrent + `conv1d` slots, 10 QSA-indexed GQA KV pools, 4-stream hyper-connection buffers, 256-expert MoE scratch, and layer-2 PLE n-gram tables — stay 100% private behind the opaque `slot_id` C11 vtable (`include/subframe_core.h`). Adding a novel KV, MLA, or recurrent layout changes only the Model Core, never the Rust shell.
- **Swap any shell port on `Server::builder(core)`**: Embed `./libqwen35b_cuda.so` directly in a Rust service and swap custom adapters for host/NVMe/network KV spill stores (`.kv_spill_store(...)`), tokenizers & prompt formatters (`.tokenizer(...)`, `.prompt_formatter(...)`), reasoning/tool output codecs (`.output_codec(...)`), or zero-allocation batching/speculation policies (`.scheduler_policy(...)`) while keeping the CUDA core untouched:

```rust
use std::sync::Arc;
use subframe::ports::{
    CoreKvSpillStore, CoreSource, DefaultOutputCodec, DefaultSchedulerPolicy, JinjaPromptFormatter,
};
use subframe::{Server, SpecMode};

let core = unsafe { CoreSource::dynamic("./libqwen35b_cuda.so") }?;
let server = Server::builder(core)
    .model_dir("/path/to/Qwen35B-A3B-FP8")
    .model_name("qwen35b-cuda")
    .spec_mode(SpecMode::Auto)
    // Swap any default adapter below for your own trait implementation:
    .kv_spill_store(Arc::new(CoreKvSpillStore))
    .prompt_formatter(Arc::new(JinjaPromptFormatter))
    .output_codec(Arc::new(DefaultOutputCodec))
    .scheduler_policy(Arc::new(DefaultSchedulerPolicy))
    .build()?;
```

See [`docs/guide/rust-embedding.md`](../../docs/guide/rust-embedding.md) and [`crates/subframe/examples/custom_adapters.rs`](../../crates/subframe/examples/custom_adapters.rs) for runnable custom adapters.
