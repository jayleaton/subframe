# Qwen4-35B-A3B Standalone HIP Model Core (TP=1)

Standalone C11 + HIP (`gfx1201` / RDNA4) SubFrame Model Core implementing the
40-layer hybrid **Qwen4-35B-A3B** architecture (`EXL3` + `INT8_W32` + `DFlash2`
external drafter) behind `include/subframe_core.h` (`v1.0-candidate`).

## Architecture Covered

- **40 Hybrid Layers**: 30 Gated DeltaNet (`GDN`) linear-attention layers +
  10 Indexed Sparse Attention (`QSA`) full/sparse GQA layers (exact top-512
  4-token block indexer for contexts `>= 2048`).
- **4-Stream Hyper-Connections (`HC`)**: fused branch-inject + centred RMSNorm
  (`1 + w`) + low-rank SiLU/sigmoid stream mixing across attention, MoE, and
  final `hyper_connection_mixer`.
- **Per-Layer Embeddings (`PLE`)**: 128-shard host-mmap `ngram_embedding`
  lookup (16 prime-table heads, splitmix64 n-gram hashing) + signed-sqrt gate +
  4-tap dilated causal conv (`dilation = 3`).
- **256-Expert MoE**: top-8 router + fused EXL3 `mul1` (`k_bits ∈ {4,5,6,8}`)
  gate/up/SwiGLU/Hadamard + down accumulation + sigmoid-gated shared expert.
- **RDNA4 (`gfx1201`) Kernels**: direct register-to-WMMA EXL3 prefill
  (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`, zero LDS transpose),
  GPU bucket-sorted grouped WMMA MoE prefill (`M >= 16`), paired-row zero-LDS
  sparse QSA prefill (`pos >= 2048`), split-K fused EXL3 decode for narrow-N
  projections (`out_proj`/`o_proj`), low-VGPR split gate/up + fused SwiGLU-down
  MoE decode, zero-LDS fused Hyper-Connections (`BN=128` + `global_load_tr_b128`),
  and single unsplit HIP graph capture/replay (`M <= 16`).
- **DFlash2 External Drafter (`SF_CORE_CAP_EXT_DRAFTER`)**: 5-layer drafter
  quantized to `INT8_W32` at load time, target tap capture at layers
  `{19, 23, 27, 31, 35}`, grouped dynamic conv, sliding-window GQA (`WIN=2048`),
  batched multi-slot (`C=1..8`) drafting, and rank-256 host bigram chain decode.

## Measured Performance (1× AMD Radeon AI PRO R9700, `gfx1201`, EXL3 4.36bpw + DFlash2)

- **`subframe check-abi` (real HIP weights)**: 11/11 checks PASS (`19,691.6 MiB` weights).
- **`subframe bench-decode` (plain decode, 1 unsplit HIP graph/step)**:
  - `B=1`: `7.25 ms/tok` (`137.91 tok/s`, wall `p50 = 7.24 ms`, `p99 = 7.46 ms`)
  - `B=8`: `11.50 ms/step` (`695.46 tok/s`, wall `p50 = 11.48 ms`, `p99 = 11.68 ms`)
- **Unmodified BetterBench (`temp=0.7`, cold prefix cache, `max_context=36864`)**:
  - Single-stream combined median: `210.6 tok/s` (`TTFT p50 = 47 ms`, `update p99 = 16.4 ms`, `json 301.2 tok/s`, `math 281.0 tok/s`, 160/160 runs)
  - Concurrency (`48/48` ok each): `c=1: 194.5`, `c=2: 280.8`, `c=4: 373.5`, `c=8: 424.4 tok/s`
  - Prefill median: `2K: 7,376`, `8K: 8,735`, `16K: 9,284`, `32K: 9,586 tok/s`
- **`subframe gate` (`canary, cache_parity, readiness, cold_warm`)**: 4/4 PASS (`5.87×` warm TTFT speedup).

## Build & Verify

CPU smoke build (used by CI `make examples-check`):

```bash
make BACKEND=cpu test
subframe check-abi --core libqwen4_35b_hip.so
```

HIP `gfx1201` build on AMD Radeon AI PRO R9700:

```bash
make BACKEND=hip HIP_ARCH=gfx1201
subframe check-abi --core libqwen4_35b_hip.so
subframe serve \
  --core ./libqwen4_35b_hip.so \
  --model /path/to/Qwen4-35B-A3B-EXL3 \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2 \
  --device 0 \
  --port 8080
```
