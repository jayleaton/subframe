# Strictly Opt-In Runtime and Kernel Primitives

This directory holds optional, backend-specific runtime and kernel building blocks (`common`, `cuda`, `hip`, `metal`) that bespoke model cores may opt into independently.

## Rules

- **Strictly opt-in:** A model core may adopt all, some, or zero primitives and may bypass any primitive in favor of a specialized kernel with zero penalty.
- **Zero hot-path abstraction tax:** No dynamic op registries, no IR graphs, no virtual collective dispatch, and zero heap allocations on steady-state hot paths.
- **Zero compile-time GPU SDK lock-in:** Every header compiles cleanly under strict C11 and C++17 (`-Wall -Wextra -Werror -Wpedantic -Wpadded`) on CPU-only build hosts without CUDA, ROCm, or Metal SDKs installed.
- **Zero tuning environment variables:** Runtime behavior (such as phase profiling) is controlled strictly through explicit ABI flags (`SF_STEP_FLAG_*`) and compile-time switches (`SF_ENABLE_PHASE_TIMER`).

## Layout

| Path | Role |
| --- | --- |
| `common/sf_pinned_ring.h` | Lock-free SPSC pinned-memory staging ring and contiguous bounce slots with custom allocator hooks |
| `common/sf_arena.h` | Deterministic 64/128/256-byte aligned scratch arena with mark/rewind and overflow detection |
| `common/sf_mmap_weights.h` | Read-only POSIX `mmap` + `madvise` / prewarm helper with bounds-checked slice lookup |
| `common/sf_mbucket_table.h` | Fixed-capacity M-bucket dispatch table (`O(1)` LUT lookup, zero allocs after init) |
| `common/sf_phase_timer.h` | Compile-time (`SF_ENABLE_PHASE_TIMER=0` zero-instruction) and flag-gated phase waterfall timer |
| `common/sf_comm_topo.h` | Multi-rank TP/PP/EP rank-grid math (up to 16 ranks), KV head sharding, balanced PP layer ranges, and ring / halving-doubling / direct-P2P collective schedules |
| `common/sf_ipc_exchange.h` | POSIX `AF_UNIX` multi-rank IPC blob allgather (abstract namespace + filesystem socket fallback, monotonic timeout, zero GPU SDK deps) |
| `cuda/sf_cuda_caps.h` | Pure C11 CUDA ISA (`sm_80..121`, strict `tcgen05` on `sm_100`/`sm_103` only) and device caps mapper |
| `cuda/sf_cuda_loader.{h,c}` | Runtime `dlopen("libcuda.so.1")` Driver API loader with graceful CPU-host fallback |
| `cuda/sf_cuda_graph_cache.h` | Shape-keyed fixed-capacity LRU CUDA Graph executive cache with injected callbacks |
| `cuda/sf_cuda_pdl.h` | Portable Programmatic Dependent Launch (`griddepcontrol`) macros and launch attribute helpers |
| `cuda/sf_cuda_comm.h` | Static-dispatch P2P `PeerSlots`, asymmetric `OwnerSlots`, epoch barrier, ring-allreduce, RoCE rail, and double-buffered PP stage ring helpers |
| `hip/sf_hip_caps.h` | Pure C11 HIP ISA (`gfx942`, `gfx1100`..`1151`, `gfx1200`..`1201`) and `uma_carveout_bytes` mapper |
| `hip/sf_hip_comm.h` | Static-dispatch HIP/ROCm P2P `PeerSlots`, `OwnerSlots`, system-scope P2P fence/signal helpers, epoch barrier, ring-allreduce, and double-buffered PP stage ring helpers |
| `hip/sf_hip_frame_graphs.h` | Shape-keyed LRU HIP FrameGraphs cache (inline up to 256 entries or caller-supplied backing storage) with injected callbacks |
| `hip/sf_hip_wmma_repack.h` | Offline Wave32 `16x16` WMMA weight tile repack / unpack helpers |
| `metal/sf_metal_caps.{h,mm}` | Apple Silicon GPU family (`apple7`..`apple10`) caps mapper and unified-memory working-set budget math |
| `metal/sf_metal_residency.h` | Fixed-capacity wired-residency tracker enforcing unified-memory budget limits |
| `metal/sf_metal_cb.h` | Triple-buffered command-buffer ring and inflight FIFO state machine |
| `tests/` | Host C11 and C++17 unit test suites executed by `make primitives-check` |

See also [Multi-Rank TP & PP Architecture Contract](../docs/agent/multi-rank-tp-pp.md) and [Multi-GPU TP & PP Guide](../docs/guide/multi-gpu-tp-pp.md).
