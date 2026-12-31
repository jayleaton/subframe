# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 CUDA Example Core

A drop-in SubFrame Model Core (`include/subframe_core.h`, ABI `v1.0-candidate`) implementing the **Muse-Glimmer-1.5-30B-NVFP4** hybrid sliding-window / global NoPE transformer with **W4A4** (`sm_12x`) + **W4A16** NVFP4 GEMMs, **FP8/INT8 WHT** quantized global KV cache, CUDA graphs, and an optional **DFlash-2** tree speculative drafter — written in Zig + CUDA C++ and served by the shared SubFrame Rust HTTP/SSE shell.

This example demonstrates the core SubFrame workflow: drop existing specialized kernels and model runtime behind `sf_core_export_v1()` + `sf_core_query_extension_v1("subframe.sampling_step.v1")` while letting SubFrame own HTTP/SSE serving, tokenization, Jinja chat templates, continuous batch scheduling, KV prefix cache management, and verification gates.

## Architecture Highlights

- **Target model (`src/mg_q/`):** 52-layer hybrid sliding-window (2048-token RoPE) + global NoPE attention with ModelOpt NVFP4 weights, two-term W4A4 prompt MLPs and fused QKVG projections on `sm_12x`, W4A16 decode GEMMs, FP8/INT8 Hadamard-transformed global KV cache, and softcapped (`20.0`) output logits.
- **Speculative decoding (`src/mg_q/dflash2*.zig` + `src/subframe_core_draft.zig`):** In-model DFlash-2 tree speculative decoding (up to 15 draft tokens per round) with dynamic per-slot draft allocation, greedy tree walking, and sampled verification via `SF_EXT_SAMPLING_STEP_V1`.
- **Self-contained CUDA kernel set (`kernels/cuda/`):** 24 `.cu` translation units compiled with `nvcc --fatbin` and embedded directly into `libmuse_glimmer_30b_cuda.so` via `build.zig` (loaded at runtime through the CUDA Driver API `libcuda.so.1` with zero host-side CUDA toolkit link dependency).
- **CPU smoke mode (`BACKEND=cpu`):** Deterministic synthetic-weights smoke implementation (`src/cpu_smoke.zig`) supporting the full `SfCoreVtableV1` + `SF_EXT_SAMPLING_STEP_V1` surface so CPU-only CI can run `make test`, `subframe check-abi`, and `subframe kl-eval`.

## Building

### CPU smoke build (no `nvcc` required)

```bash
make BACKEND=cpu
make BACKEND=cpu test
subframe check-abi --core ./libmuse_glimmer_30b_cuda.so
subframe kl-eval --core ./libmuse_glimmer_30b_cuda.so --mode decode --tokens 8 --ref-core ./libmuse_glimmer_30b_cuda.so
```

### Full CUDA build (`nvcc` + Zig 0.17)

```bash
# Default targets Blackwell (SM=121); override SM=89 or SM=90 for Ada/Hopper.
make BACKEND=cuda SM=121
```

## Running with SubFrame

Point `subframe` at a local Muse-Glimmer-1.5-30B-NVFP4 Hugging Face checkpoint directory (and optional DFlash-2 assistant directory via `--drafter-dir`):

```bash
# Verify ABI contract against real weights on GPU
subframe check-abi \
  --core ./libmuse_glimmer_30b_cuda.so \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4

# Serve OpenAI-compatible HTTP/SSE API
subframe serve \
  --core ./libmuse_glimmer_30b_cuda.so \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --spec-mode mtp \
  --host 127.0.0.1 --port 8080
```

## Layout

| Path | Role |
| --- | --- |
| `build.zig`, `Makefile` | Zig 0.17 build graph (`-Dbackend=cpu\|cuda`, `-Dsm=<arch>`, 24 `nvcc --fatbin` steps) |
| `src/cuda_*.zig`, `src/subframe_core_*.zig` | SubFrame v1.0-candidate C11 vtable, slot/KV lifecycle, prefill/decode/verify, DFlash-2 MTP/drafter bridge |
| `src/cpu_smoke.zig`, `src/tests.zig` | Deterministic CPU smoke core and unit tests |
| `src/mg_q/` | Muse-Glimmer-1.5 NVFP4 model loader, forward pass, W4A4/KV8 launchers, DFlash-2 drafter |
| `src/cuda_rt/`, `src/core_rt/`, `src/lanes_rt/` | Minimal CUDA Driver API runtime, safetensors/KV pool helpers, sampling & draft-tree allocator |
| `kernels/cuda/` | 24 CUDA C++ kernels and headers (W4A4, W4A16 QMMF, FP8/INT8 WHT KV8, sliding/global attention, DFlash-2, sampling) |
