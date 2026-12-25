# qwen35b-cuda

Self-contained C11/CUDA reference Model Core for the Qwen3.5-35B-A3B hybrid MoE architecture implementing `include/lmframe_core.h` v1.0 (`lmf_core_export_v1`).

## Architecture Highlights

- **Hybrid 40-layer backbone**: 30 Gated DeltaNet (`linear_attention`) layers + 10 QSA-indexed GQA (`full_attention`) layers with 4-stream gated hyper-connections (`hc_count = 4`), 256-expert top-8 Sparse MoE (`moe_intermediate_size = 512`) + sigmoid-gated shared expert, and hashed n-gram Per-Layer Embedding (PLE) at layer 2 (`ple_layer_ids = [2]`).
- **Strictly opt-in LmFrame primitives**:
  - `primitives/cuda/lmf_cuda_loader.h` + `lmf_cuda_caps.h`: runtime `libcuda.so.1` capability probing.
  - `primitives/cuda/lmf_cuda_graph_cache.h`: shape-keyed LRU CUDA Graph capture & replay cache (`graphs_replayed > 0` on steady-state decode).
  - `primitives/common/lmf_mmap_weights.h`: zero-copy POSIX `mmap` safetensors shard loading and direct host-mapped 128-shard PLE n-gram table gather.
  - `primitives/common/lmf_arena.h`: zero-allocation steady-state GPU scratch arena.
  - `primitives/common/lmf_phase_timer.h`: flag-gated `--profile` phase waterfall telemetry.
- **Full LmFrame ABI capabilities**:
  - `LMF_CORE_CAP_LOGITS_TOPK` (`LMF_STEP_FLAG_RETURN_TOPK`, `LMF_STEP_FLAG_ALL_ROW_LOGITS`, exact FP32 `out_row_lse`) for native `lmf kl-eval` and stochastic sampling.
  - `LMF_CORE_CAP_SLOT_COW` (`slot_clone_cow`) for hybrid KV + recurrent SSM + conv1d + PLE prefix caching (`cache_parity` and multi-turn `prefix_cache`).
  - `LMF_CORE_CAP_DETERMINISTIC` + `LMF_STATE_RECURRENT_REPLAY` (`slot_snapshot`, `slot_rollback`, `slot_commit_batch`).
- **Dual build modes**:
  - `BACKEND=cpu` (default): CPU-safe ABI smoke build with zero CUDA SDK dependency, verified in `make check`.
  - `BACKEND=cuda`: full CUDA implementation targeting FP8 block-128 MoE + BF16 dense checkpoints with cuBLAS Tensor Core prefill and CUDA-graph-captured decode.

## Build & Verify

### CPU ABI smoke mode (no GPU required)

```sh
make BACKEND=cpu
lmf check-abi
lmf capabilities
lmf kl-eval --mode decode --tokens 16 --ref-core ./libqwen35b_cuda.so
```

### CUDA build & live serving

```sh
make BACKEND=cuda CUDA_ARCH=native
lmf check-abi --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8
lmf capabilities --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8
lmf bench-decode --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8 --steps 64 --profile
lmf serve --core ./libqwen35b_cuda.so --model /path/to/Qwen35B-A3B-FP8 --port 8080
```

Once serving on `http://127.0.0.1:8080`:

```sh
lmf gate --url http://127.0.0.1:8080 --model qwen35b-cuda --only cache_parity,canary,grounded
lmf kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8080 --mode decode --tokens 32
```
