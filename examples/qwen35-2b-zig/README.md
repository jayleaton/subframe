# qwen35-2b-zig

Self-contained Zig 0.17.0 SubFrame Model Core (`libqwen35_2b_zig.so` / `.dylib`) implementing the Qwen3.5-2B hybrid architecture against `include/subframe_core.h` v1.0 (`sf_core_export_v1`).

## Architecture Overview

Qwen3.5-2B pairs 18 recurrent Gated DeltaNet (`linear_attention`) layers with 6 full Grouped-Query Attention (`full_attention`) layers in a 3:1 repeating pattern (`num_hidden_layers = 24`, `hidden_size = 2048`, `intermediate_size = 6144`, `vocab_size = 248320`):

- **Gated DeltaNet (`linear_attention`)**: `in_proj_qkv` / `in_proj_z` / `in_proj_a` / `in_proj_b`, causal depthwise `conv1d` (`kernel = 4`) + SiLU, L2/RMS-normalized Q/K, FP32 recurrent delta-rule state (`16` value heads × `128 × 128`), and SiLU-gated RMSNorm (`linear_attn.norm.weight`) into `out_proj`.
- **Full Attention (`full_attention`)**: `8` query heads, `2` KV heads, `head_dim = 256`, per-head `q_norm` / `k_norm`, partial NeoX RoPE (`rotary_dim = 64`, `rope_theta = 1e7`), BF16 per-slot KV cache, sigmoid attention output gating (`attn_output_gate = true`), and `o_proj`.
- **SwiGLU FFN & LM Head**: `gate_proj`, `up_proj`, `down_proj`, and tied or untied `embed_tokens` / `lm_head`.
- **Checkpoint Formats**:
  - Real HuggingFace `config.json` (nested `text_config` or flat) + POSIX `mmap` `.safetensors` shards (single file, `model.safetensors.index.json`, or multi-shard directory).
  - Supports **BF16 / F16 / F32** dense tensors and **MLX affine 4-bit / 8-bit** group-quantized linear weights (`.weight` U32 + `.scales` + `.biases`, e.g. `mlx-community/Qwen3.5-2B-MLX-4bit`), automatically handling both `language_model.model.*` and `model.*` tensor prefixes.
  - Lightweight deterministic synthetic-weights smoke mode (4-layer 3:1 hybrid Qwen3.5 geometry, `vocab_size = 4096`) when `--model` is empty, `mock`, or `mock/weights`, executing the exact same forward-pass code path with zero multi-GB downloads in CI.

## SubFrame ABI Mapping (`include/subframe_core.h`)

| Module | Responsibility |
| --- | --- |
| `src/core.zig` | Exported `sf_core_export_v1` / `SfCoreVtableV1`, compile-time ABI layout checks, lifecycle, slot management, telemetry |
| `src/step.zig` | Preflight validation, zero-allocation steady-state `step()`, and `slot_commit_batch()` exact partial-accept replay |
| `src/config.zig` | HuggingFace `config.json` parser (`text_config`, `layer_types`, `rope_parameters`, MLX quantization metadata) |
| `src/safetensors.zig` | Zero-copy POSIX `mmap` single- and multi-shard `.safetensors` reader |
| `src/weights.zig` | Dense BF16/F16/F32 and MLX affine 4-bit/8-bit tensor loader + deterministic synthetic smoke initializer |
| `src/kv.zig` | Pre-allocated per-slot hybrid KV cache (BF16) + GDN FP32 recurrent & conv1d pools, COW clone, snapshot/rollback |
| `src/math.zig` | Scratch workspace, monotonic timing, RMSNorm, partial NeoX RoPE, embedding lookup, and SIMD matvec kernels |
| `src/layers.zig` | Hybrid forward pass (GQA + output gate, Gated DeltaNet, SwiGLU, LM head, exact top-K + FP64 LSE) |
| `src/tests.zig`, `src/tests_regression.zig` | Unit, safetensors integration (MLX 4-bit/8-bit and HF BF16), and ABI regression tests |

Advertised capabilities:
- `SF_CORE_CAP_LOGITS_TOPK` (`SF_STEP_FLAG_RETURN_TOPK`, `SF_STEP_FLAG_ALL_ROW_LOGITS`, exact FP32 `out_row_lse` computed in FP64)
- `SF_CORE_CAP_SLOT_COW` (`slot_clone_cow` copying both KV prefix and recurrent GDN + conv1d states)
- `SF_CORE_CAP_DETERMINISTIC` + `SF_STATE_RECURRENT_REPLAY` (`slot_snapshot`, `slot_rollback`, `slot_commit_batch` with exact partial-accept replay)
- Per-phase timing breakdown (`embed`, `gdn_layers`, `attn_layers`, `mlp_layers`, `lm_head_topk`) when `SF_STEP_FLAG_CAPTURE_PHASE` (`--profile`) is set

## Build & Verify (Zig 0.17.0)

### 1. Build and run Zig unit + safetensors integration tests

```sh
cd examples/qwen35-2b-zig
make BACKEND=cpu
zig build test
```

### 2. CPU ABI, benchmark, and KL-eval smoke checks (no checkpoint download required)

```sh
subframe check-abi --core ./libqwen35_2b_zig.so
subframe capabilities --core ./libqwen35_2b_zig.so
subframe bench-decode --core ./libqwen35_2b_zig.so --steps 64 --profile --json
subframe kl-eval --core ./libqwen35_2b_zig.so --mode decode --tokens 16 --ref-core ./libqwen35_2b_zig.so
```

### 3. Running against a real HuggingFace `Qwen3.5-2B` checkpoint

Download either an MLX 4-bit checkpoint (such as `mlx-community/Qwen3.5-2B-MLX-4bit`) or a BF16 HuggingFace `Qwen3.5-2B` checkpoint outside the repository, then point `--model` at that directory:

```sh
subframe check-abi --core ./libqwen35_2b_zig.so --model /path/to/Qwen3.5-2B-MLX-4bit
subframe capabilities --core ./libqwen35_2b_zig.so --model /path/to/Qwen3.5-2B-MLX-4bit
subframe bench-decode --core ./libqwen35_2b_zig.so --model /path/to/Qwen3.5-2B-MLX-4bit --steps 16 --profile --json
subframe serve --core ./libqwen35_2b_zig.so --model /path/to/Qwen3.5-2B-MLX-4bit --port 8080
```

Once serving on `http://127.0.0.1:8080`:

```sh
subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8080 --mode decode --tokens 16
subframe gate --url http://127.0.0.1:8080 --model qwen35-2b-zig --only cache_parity,canary
```

> **Note:** This example executes on CPU in pure Zig to demonstrate a clean, dependency-free hybrid Qwen3.5-2B Model Core over the SubFrame C11 ABI. For production latency on full 2B checkpoints, pair the same ABI and hybrid slot-state architecture with GPU kernels (CUDA, HIP, or Metal).

## Ports & Adapters (Opaque Hybrid KV + Custom Shell Adapters)

SubFrame's serving shell follows a **Ports & Adapters** architecture so custom memory layouts and serving policies never require forking the shell:

- **Zero shell edits for hybrid KV/SSM layouts (Model Core & KV Port)**: Qwen3.5-2B's mixed per-slot state — BF16 GQA KV tensors (`[num_full_layers][num_kv_heads][max_seq_len][head_dim]`) plus FP32 Gated DeltaNet recurrent matrices (`[num_linear_layers][num_v_heads][dk * dv]`) and `conv1d` buffers — lives 100% inside [`src/kv.zig`](src/kv.zig) behind the opaque C11 `slot_id` boundary (`include/subframe_core.h`). The Rust shell never inspects or assumes a uniform paged-KV tensor shape.
- **Swap any shell port without touching the Zig core**: When embedding `./libqwen35_2b_zig.so` from Rust, load it via `CoreSource::dynamic(...)` and plug custom adapters onto `subframe::Server::builder(core)` for KV spill storage (`.kv_spill_store(...)`), tokenization & chat prompt framing (`.tokenizer(...)`, `.prompt_formatter(...)`), reasoning/tool-call wire codecs (`.output_codec(...)`), or zero-allocation scheduling policies (`.scheduler_policy(...)`):

```rust
use std::sync::Arc;
use subframe::ports::{
    CoreKvSpillStore, CoreSource, DefaultOutputCodec, DefaultSchedulerPolicy, JinjaPromptFormatter,
};
use subframe::{Server, SpecMode};

let core = unsafe { CoreSource::dynamic("./libqwen35_2b_zig.so") }?;
let server = Server::builder(core)
    .model_dir("/path/to/Qwen3.5-2B-MLX-4bit")
    .model_name("qwen35-2b-zig")
    .spec_mode(SpecMode::Auto)
    // Replace any shipped default adapter below with your own trait implementation:
    .kv_spill_store(Arc::new(CoreKvSpillStore))
    .prompt_formatter(Arc::new(JinjaPromptFormatter))
    .output_codec(Arc::new(DefaultOutputCodec))
    .scheduler_policy(Arc::new(DefaultSchedulerPolicy))
    .build()?;
```

See [`docs/guide/rust-embedding.md`](../../docs/guide/rust-embedding.md) and [`crates/subframe/examples/custom_adapters.rs`](../../crates/subframe/examples/custom_adapters.rs) for full custom adapter examples.
