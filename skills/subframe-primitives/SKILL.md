---
name: subframe-primitives
description: "Adopt strictly opt-in runtime and kernel headers from primitives/{common,cuda,hip,metal} in a SubFrame model core without hot-path abstraction tax or GPU SDK lock-in."
---

# SubFrame: Adopting Opt-In Primitives

Use this skill when building or optimizing a model core and deciding which building blocks under `primitives/` to include.

## Core Rules

1. **Strictly opt-in**: adopt any single header, any combination, or zero. Never route a faster specialized kernel through a generic wrapper.
2. **Zero GPU SDK compile-time lock-in**: every header compiles cleanly on CPU-only hosts under `-std=c11` and `-std=c++17` with `-Wall -Wextra -Werror -Wpedantic -Wpadded`.
3. **Zero hot-path heap allocations**: all pools, arenas, LUTs, graph caches, residency sets, and CB rings are fixed-capacity after init.
4. **Zero tuning env vars**: phase timing is gated strictly by compile-time `-DSF_ENABLE_PHASE_TIMER=0|1` and runtime `SF_STEP_FLAG_CAPTURE_PHASE`.

## Primitive Catalog & When to Pick Each

### Cross-Backend (`-Iinclude -Iprimitives/common`)
- `sf_arena.h`: Bump/scratch arena with 64/128/256-byte alignment (`sf_arena_init`, `sf_arena_init_addr`, `sf_arena_alloc_offset`, `sf_arena_alloc_aligned`) for host pointers or opaque GPU device addresses.
- `sf_mmap_weights.h`: Read-only POSIX `mmap` + `madvise` helper (`sf_mmap_open`, `sf_mmap_slice`, `sf_mmap_close`) with immediate FD close and bounds checks.
- `sf_mbucket_table.h`: Fixed-capacity `O(1)` M-bucket dispatch LUT (`sf_mbucket_init`, `sf_mbucket_bind`) for discrete batch/sequence buckets (`1, 2, 4, 8, 16, 32, 64`).
- `sf_pinned_ring.h`: Lock-free SPSC pinned-memory staging ring for H2D/D2H transfers with custom `SfPinnedAllocator` hooks (`cudaMallocHost`, `hipHostMalloc`, or `aligned_alloc`).
- `sf_phase_timer.h`: Waterfall phase timer writing directly into `SfStepTelemetry.phases` (`sf_phase_timer_init`, `sf_phase_timer_begin`, `sf_phase_timer_record_ns`). Compile with `-DSF_ENABLE_PHASE_TIMER=0` for zero instructions on release decode paths.

### CUDA (`-Iinclude -Iprimitives/cuda`)
- `sf_cuda_caps.h`: Maps SM major/minor (`sm_70`..`sm_121`) to `SfIsaCaps`/`SfDeviceCaps`. Enforces exact ISA boundaries: `SF_ISA_FEAT_TCGEN05` strictly on `sm_100`/`sm_103` (never `sm_120`/`sm_121`), `SF_ISA_FEAT_FP4_MMA` and `SF_ISA_FEAT_MXFP8` on `sm_100`/`103`/`120`/`121`.
- `sf_cuda_loader.h` + compile `primitives/cuda/sf_cuda_loader.c` (`-ldl`): Runtime `dlopen("libcuda.so.1")` Driver API loader with graceful `SF_ERR_UNSUPPORTED` on CPU-only machines (`sf_cuda_loader_open`, `sf_cuda_loader_probe_device`, `sf_cuda_loader_close`).
- `sf_cuda_graph_cache.h`: Fixed-capacity LRU CUDA Graph cache keyed by `(step_kind, m_bucket, kv_bucket, flags)` with injected `instantiate`/`launch`/`destroy` callbacks.
- `sf_cuda_pdl.h`: Portable Programmatic Dependent Launch (`SF_CUDA_PDL_WAIT()`, `SF_CUDA_PDL_LAUNCH_DEPENDENTS()`, guarded by `__CUDA_ARCH__ >= 900`) and 72-byte `SfCudaPdlLaunchAttr`.
- `sf_cuda_comm.h`: Static-dispatch `SfCudaPeerSlotsDesc` (`PeerSlots`), `SfCudaOwnerSlotsDesc` (`OwnerSlots`), epoch barrier, ring-allreduce, and RoCE multi-rail descriptors.

### HIP / ROCm (`-Iinclude -Iprimitives/hip`)
- `sf_hip_caps.h`: Parses `gcnArchName` (`sf_hip_parse_gfx_arch`) and maps `gfx942` (CDNA3 wave64), `gfx11xx` (RDNA3/3.5 wave32 `WMMA11`), and `gfx12xx` (RDNA4 wave32 `WMMA12` + FP8) plus explicit `uma_carveout_bytes`.
- `sf_hip_frame_graphs.h`: Shape-keyed fixed-capacity LRU HIP FrameGraphs cache with injected callbacks.
- `sf_hip_wmma_repack.h`: Offline/load-time Wave32 `16x16` WMMA weight tile repack/unpack helpers.

### Metal (`-Iinclude -Iprimitives/metal`)
- `sf_metal_caps.h` (+ optional `sf_metal_caps.mm` on macOS): Maps `apple7`..`apple10` to `SfIsaCaps`/`SfDeviceCaps` and computes safe unified-memory working-set budgets (`sf_metal_working_set_budget_bytes`). Gates tensor units on BOTH `SF_ISA_FEAT_METAL_TENSOR_UNIT` and `SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED`.
- `sf_metal_residency.h`: Fixed-capacity wired-residency tracker enforcing unified-memory ceilings.
- `sf_metal_cb.h`: Triple-buffered command-buffer ring (`FREE -> ENCODING -> COMMITTED -> FREE`).

## Verification

After adding or integrating primitives, run:
```sh
make primitives-check
```
And compile your core with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wpadded` (or `-std=c++17`), then run `subframe check-abi`. Before shipping or cutting a release candidate that adopts new primitives, follow the canonical release verification workflow in [`subframe-verify`](../subframe-verify/SKILL.md) (fail-closed `subframe gate --release-candidate`, independent-reference KL + precision matrix, negative controls, and `make publish-check-history`).
