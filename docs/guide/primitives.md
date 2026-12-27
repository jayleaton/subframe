# Adopting Strictly Opt-In Primitives

Everything under [`primitives/`](../../primitives/README.md) is **strictly opt-in**. A model core can include one header, several headers, or none at all. Every header compiles cleanly on CPU-only build hosts under strict C11 and C++17 (`-Wall -Wextra -Werror -Wpedantic -Wpadded`) with zero compile-time CUDA, ROCm, or Metal SDK dependencies.

## 1. Cross-Backend Primitives (`primitives/common/`)

Add `-Iinclude -Iprimitives/common` to your build flags.

### Deterministic Scratch Arena (`sf_arena.h`)
Pre-allocate one host or GPU buffer during `core_create`, wrap it in `SfArena`, and slice aligned buffers inside `step()` with zero `malloc` calls:

```c
#include "sf_arena.h"

SfArena scratch;
sf_arena_init_addr(&scratch, device_base_addr, scratch_bytes);

/* Inside step(): */
size_t off = 0;
uintptr_t q_addr = 0;
SfStatus st = sf_arena_alloc_offset(&scratch, q_bytes, SF_ARENA_ALIGN_256, &off, &q_addr);
```

Supports checkpoint/rewind (`SfArenaMark`) and tracks `high_water`, `alloc_count`, and `overflow_count`.

### Read-Only Weight Mapping (`sf_mmap_weights.h`)
Map safetensors or packed weight files read-only without leaking file descriptors (closes `fd` immediately after `mmap`):

```c
#include "sf_mmap_weights.h"

SfMmapFile weights;
if (sf_mmap_open(path, &weights) == SF_OK) {
    const void *slice = NULL;
    sf_mmap_slice(&weights, byte_offset, byte_len, &slice);
    /* ... upload or read ... */
    sf_mmap_close(&weights);
}
```

### Zero-Overhead Phase Waterfall Timer (`sf_phase_timer.h`)
Record per-phase timings directly into `SfStepTelemetry.phases` when `--profile` (`SF_STEP_FLAG_CAPTURE_PHASE`) is active, with **zero environment variables**:

```c
#include "sf_phase_timer.h"

SfPhaseTimer pt;
sf_phase_timer_init(&pt, in->flags, opt_tel);
sf_phase_timer_begin(&pt, 1u, "attention");
/* ... run attention ... */
/* Record duration or end phase; compile with -DSF_ENABLE_PHASE_TIMER=0 for zero instructions. */
```

### M-Bucket Dispatch Table (`sf_mbucket_table.h`), Pinned Ring (`sf_pinned_ring.h`) & Multi-Rank Topology (`sf_comm_topo.h`)
- `sf_mbucket_table.h`: Bind discrete kernel or graph entries (`M = 1, 2, 4, 8, 16, 32, 64`) at load time and dispatch via `O(1)` exact/ceiling LUTs with zero virtual interfaces.
- `sf_pinned_ring.h`: Lock-free SPSC pinned-memory bounce ring for H2D/D2H transfers with custom allocator hooks (`cudaMallocHost`, `hipHostMalloc`, or `aligned_alloc`).
- `sf_comm_topo.h`: Multi-rank TP/PP/EP rank-grid math (up to 16 ranks), TP peer groups, PP stage prev/next linkage, KV head-group sharding (`EVEN_SHARD`, `REPLICATED`, `UNEVEN_SPLIT`), balanced PP layer ranges, and backend-agnostic ring / halving-doubling / direct-P2P schedule helpers. See [Multi-GPU TP & PP Guide](multi-gpu-tp-pp.md).

## 2. CUDA Primitives (`primitives/cuda/`)

Add `-Iinclude -Iprimitives/cuda`. Link `-ldl` if compiling `sf_cuda_loader.c`.

- **`sf_cuda_loader.{h,c}`**: Runtime `dlopen("libcuda.so.1")` Driver API loader. Returns `SF_ERR_UNSUPPORTED` cleanly on CPU-only machines so your core binary builds and runs ABI tests anywhere.
- **`sf_cuda_caps.h`**: Maps SM versions (`sm_70`..`sm_121`) into `SfIsaCaps` and `SfDeviceCaps`. Enforces the real hardware boundary: `SF_ISA_FEAT_TCGEN05` is set **only** on `sm_100`/`sm_103` (never `sm_120`/`sm_121`), while `SF_ISA_FEAT_FP4_MMA` and `SF_ISA_FEAT_MXFP8` are set on `sm_100`/`103`/`120`/`121`.
- **`sf_cuda_graph_cache.h`**: Fixed-capacity LRU CUDA Graph executive cache keyed by `(step_kind, m_bucket, kv_bucket, flags)` using caller-injected `instantiate`/`launch`/`destroy` callbacks.
- **`sf_cuda_pdl.h`**: Inline PTX `SF_CUDA_PDL_WAIT()` and `SF_CUDA_PDL_LAUNCH_DEPENDENTS()` macros (guarded by `__CUDA_ARCH__ >= 900`, safe no-op elsewhere) plus `SfCudaPdlLaunchAttr` for `cuLaunchKernelEx`.
- **`sf_cuda_comm.h`**: Static-dispatch `SfCudaPeerSlotsDesc`, `SfCudaOwnerSlotsDesc`, epoch barrier, ring-allreduce, RoCE multi-rail, and double-buffered `SfCudaPpStageRingDesc` PP handoff descriptors without forcing specialized exchanges through a virtual transport interface.

## 3. HIP / ROCm Primitives (`primitives/hip/`)

Add `-Iinclude -Iprimitives/hip`:

- **`sf_hip_caps.h`**: Parses `gcnArchName` (`"gfx1201"`, `"gfx1151:sramecc+:xnack-"`) and maps `gfx942` (CDNA3 wave64), `gfx11xx` (RDNA3/3.5 wave32 `WMMA11`), and `gfx12xx` (RDNA4 wave32 `WMMA12` + FP8), tracking `uma_carveout_bytes` explicitly for APU/UMA SKUs.
- **`sf_hip_comm.h`**: Static-dispatch `SfHipPeerSlotsDesc`, `SfHipOwnerSlotsDesc`, `SfHipP2pBarrier`, `SfHipRingDesc`, and double-buffered `SfHipPpStageRingDesc` for PCIe P2P (e.g. 2x–8x R9700) and CDNA xGMI multi-GPU cores.
- **`sf_hip_frame_graphs.h`**: Shape-keyed fixed-capacity LRU HIP FrameGraphs cache.
- **`sf_hip_wmma_repack.h`**: Offline/load-time Wave32 `16x16` WMMA weight tile repack/unpack helpers.

## 4. Metal Primitives (`primitives/metal/`)

Add `-Iinclude -Iprimitives/metal`:

- **`sf_metal_caps.{h,mm}`**: Maps `apple7`..`apple10` GPU families to `SfIsaCaps`/`SfDeviceCaps` and computes safe unified-memory working-set budgets (`sf_metal_working_set_budget_bytes`) so macOS never hits page-out stalls. Gates tensor-unit paths on both `SF_ISA_FEAT_METAL_TENSOR_UNIT` and `SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED`.
- **`sf_metal_residency.h`**: Fixed-capacity wired-residency tracker enforcing the unified-memory ceiling.
- **`sf_metal_cb.h`**: Triple-buffered command-buffer ring (`FREE -> ENCODING -> COMMITTED -> FREE`).

## 5. Verifying Primitives & Real Usage

Run the full C11 + C++17 host test suite for all primitives:

```sh
make primitives-check
```

For an end-to-end example wiring `sf_arena.h`, `sf_mmap_weights.h`, `sf_phase_timer.h`, `sf_cuda_loader.h`, `sf_cuda_caps.h`, and `sf_cuda_graph_cache.h` into a real model core (with a CPU-safe `BACKEND=cpu` ABI smoke mode verified by `make examples-check`), inspect the C11/CUDA hybrid MoE reference core under [`examples/`](../../examples/).
