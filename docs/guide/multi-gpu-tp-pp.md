# Multi-GPU Tensor & Pipeline Parallelism (TP & PP)

SubFrame supports Tensor Parallelism (TP2..TP8), Pipeline Parallelism (PP2..PP8), and hybrid TP×PP topologies across single-node multi-GPU hosts (PCIe P2P, NVLink, xGMI) and multi-node clusters (RoCE v2) without forcing your model core through a virtual collective layer.

For the normative contract and rank-grid tables, see [Multi-Rank TP & PP Architecture Contract](../agent/multi-rank-tp-pp.md).

## 1. Shell vs. Model Core: Who Owns What

```text
                       HTTP / SSE Clients
                               |
                +--------------+--------------+
                | SubFrame Coordinator (r=0)  |  <-- HTTP/SSE, tokenizer, batching,
                |  rk-server + rk-scheduler   |      slot lifecycle, PP terminal tokens
                +--------------+--------------+
                 control-plane lockstep RPCs
                /              |              \
     +---------+--+      +-----+------+      +-+----------+
     | Rank 0 Core|      | Rank 1 Core| ...  | Rank N Core|
     |  (local)   |      |  (worker)  |      |  (worker)  |
     +-----+------+      +-----+------+      +-----+------+
           \___________________^___________________/
            Data plane (owned 100% by model core):
            TP all-reduce / P2P / RoCE + PP stage sends
```

- **SubFrame shell owns** worker spawning and external-worker rendezvous, topology validation, lockstep slot operations (`slot_alloc`, `slot_clone_cow`, `slot_commit_batch`, `slot_free`), lockstep `step()` batch arguments, collecting final tokens/top-K logits from rank `0` (`pp_size == 1`) or the terminal PP output rank (`pp_rank == pp_size - 1`, `tp_rank == 0`, `ep_rank == 0` when `pp_size > 1`), and fail-closed teardown (`GET /health` returns HTTP `503` `ready: false` and requests fail closed if any rank dies or fails distributed reload, never falling back to rank-0-only serving).
- **Your model core owns** weight sharding during `core_load_weights()`, TP collectives inside `step()`, and PP activation recv/send across stage boundaries. You can use NCCL, RCCL, custom P2P/IPC kernels, RoCE RDMA verbs, or opt into SubFrame's header-only comm primitives.

## 2. Launching Single-Node Multi-GPU Configurations

### 2x AMD Radeon AI PRO R9700 (TP2 over PCIe P2P)

Use [`hardware/r9700x2.toml`](../../hardware/r9700x2.toml) for a dual-R9700 (`gfx1201`) workstation:

```sh
subframe serve \
  --core ./libmy_hip_core.so \
  --model ./weights \
  --profile hardware/r9700x2.toml \
  --tp 2 \
  --devices 0,1
```

### 4x or 8x Discrete GPUs (TP4, TP8, PP2, or Hybrid TP2×PP2)

```sh
# TP4 on 4 local GPUs
subframe serve --core ./libmy_core.so --model ./weights --tp 4 --devices 0,1,2,3

# TP8 on 8 local GPUs
subframe serve --core ./libmy_core.so --model ./weights --tp 8 --devices 0,1,2,3,4,5,6,7

# PP2 across 2 GPUs (e.g. when model fits across 2 cards with low interconnect bandwidth)
subframe serve --core ./libmy_core.so --model ./weights --pp 2 --devices 0,1

# Hybrid TP2 x PP2 on 4 GPUs: stage 0 = [GPU 0, GPU 1], stage 1 = [GPU 2, GPU 3]
subframe serve --core ./libmy_core.so --model ./weights --tp 2 --pp 2 --devices 0,1,2,3
```

## 3. Launching Multi-Node Configurations (RoCE v2)

For two NVIDIA DGX Spark (GB10) nodes connected over ConnectX-7 RoCE v2 ([`hardware/gb10x2.toml`](../../hardware/gb10x2.toml)), launch rank 0 as coordinator with `--external-workers` and rank 1 with `subframe worker`:

```sh
# On node 0 (coordinator, global rank 0):
subframe serve \
  --core ./libmy_cuda_core.so \
  --model ./weights \
  --profile hardware/gb10x2.toml \
  --tp 2 \
  --rank 0 \
  --rendezvous 198.51.100.10:29500 \
  --comm-transport roce \
  --external-workers

# On node 1 (follower worker, global rank 1):
subframe worker \
  --core ./libmy_cuda_core.so \
  --model ./weights \
  --profile hardware/gb10x2.toml \
  --tp 2 \
  --rank 1 \
  --rendezvous 198.51.100.10:29500 \
  --comm-transport roce
```

Replace `198.51.100.10:29500` with your coordinator's reachable control-plane address and port (passing `--external-workers` without `--rendezvous` defaults the coordinator bind address to `0.0.0.0:29500`). Note that `rk-cli` skips `[comm]` inline tables in `hardware/*.toml` and does not resolve `@rdma-*` placeholders (`@rdma-netdev`, `@rdma-devices`, `@roce-v2-gid`); those remain declarative hardware-transport metadata resolved by your external launcher or host script (or `recipe_testkit.hardware`) so private interface names are never committed to git.

## 4. Adopting Opt-In Comm Primitives in Your Model Core

All communication primitives are **strictly opt-in**, header-only C11/C++17, and compile cleanly with zero CUDA or ROCm SDK headers installed. See [Primitives Guide](primitives.md) for the full inventory.

### Step A: Topology, KV Sharding, and PP Layer Slicing (`sf_comm_topo.h`)

Add `-Iinclude -Iprimitives/common` and derive every shard boundary deterministically from `params->topology`:

```c
#include "subframe_core.h"
#include "sf_comm_topo.h"

SfStatus init_shards(const SfTopologyConfig *topo, uint32_t total_layers, uint32_t total_kv_heads) {
    SfStatus st = sf_topo_validate(topo);
    if (st != SF_OK) {
        return st;
    }

    /* 1. Find TP peers in the same PP/EP stage. */
    uint32_t tp_peers[SF_COMM_MAX_RANKS];
    uint32_t tp_count = 0;
    sf_topo_tp_group_peers(topo, tp_peers, SF_COMM_MAX_RANKS, &tp_count);

    /* 2. Compute exact KV head slice (handles EVEN_SHARD, REPLICATED, and UNEVEN_SPLIT). */
    SfTopoKvShard kv_shard;
    st = sf_topo_kv_shard(topo, total_kv_heads, &kv_shard);
    if (st != SF_OK) {
        return st;
    }

    /* 3. Compute balanced contiguous physical layers [layer_start, layer_end) for this PP stage. */
    SfTopoLayerRange layers;
    st = sf_topo_pp_layer_range(total_layers, topo->pp_size, topo->pp_rank, &layers);
    if (st != SF_OK) {
        return st;
    }

    /* 4. Resolve upstream / downstream PP stage ranks (SF_COMM_INVALID_RANK at ends). */
    uint32_t pp_prev = sf_topo_pp_prev_rank(topo);
    uint32_t pp_next = sf_topo_pp_next_rank(topo);
    int emits_logits = sf_topo_is_last_pp_stage(topo);

    /* 5. Pick a backend-agnostic collective schedule for your TP group. */
    SfCommHdDesc hd;
    SfCommRingDesc ring;
    if ((topo->tp_size & (topo->tp_size - 1u)) == 0u) {
        sf_comm_hd_init(&hd, topo->tp_size, topo->tp_rank);
    }
    sf_comm_ring_init(&ring, topo->tp_size, topo->tp_rank);
    (void)tp_peers; (void)tp_count; (void)kv_shard; (void)layers;
    (void)pp_prev; (void)pp_next; (void)emits_logits;
    return SF_OK;
}
```

### Step B: Backend Descriptors (`sf_cuda_comm.h` and `sf_hip_comm.h`)

Both CUDA ([`primitives/cuda/sf_cuda_comm.h`](../../primitives/cuda/sf_cuda_comm.h)) and HIP ([`primitives/hip/sf_hip_comm.h`](../../primitives/hip/sf_hip_comm.h)) expose matching static-dispatch descriptors for up to 8 ranks:

- **TP PeerSlots (`SfCudaPeerSlotsDesc` / `SfHipPeerSlotsDesc`)**: direct peer buffer and signal tables for low-latency P2P all-reduce kernels.
- **Asymmetric OwnerSlots (`SfCudaOwnerSlotsDesc` / `SfHipOwnerSlotsDesc`)**: owner-swap shard layout when one rank aggregates uneven partitions.
- **P2P Epoch Barrier (`SfCudaP2pBarrier` / `SfHipP2pBarrier`)**: lock-free release/acquire epoch barrier over peer-mapped `uint32_t` flags (wrap-around safe across `UINT32_MAX -> 0`).
- **Ring-Allreduce (`SfCudaRingDesc` / `SfHipRingDesc`)**: exact chunk byte ranges for scatter-reduce + allgather steps.
- **Double-Buffered PP Stage Ring (`SfCudaPpStageRingDesc` / `SfHipPpStageRingDesc`)**: ping-pong microbatch activation staging between `pp_prev` and `pp_next`:

```c
#include "sf_comm_topo.h"
#include "sf_hip_comm.h" /* or sf_cuda_comm.h for CUDA */

SfHipPpStageRingDesc pp_ring;
sf_hip_pp_stage_ring_init(
    &pp_ring,
    topo->pp_size,
    topo->pp_rank,
    sf_topo_pp_prev_rank(topo),
    sf_topo_pp_next_rank(topo),
    topo->comm_transport,
    2u,                     /* double-buffered activation slots */
    max_microbatch_bytes
);
/* Populate pp_ring.recv_slot_ptrs[0..1] / send_slot_ptrs[0..1] from IPC/P2P handles. */

/* Inside step(), acquire the next ping-pong buffer slot with zero allocations: */
if (sf_hip_pp_stage_has_prev(&pp_ring)) {
    uint32_t slot = 0;
    uint64_t recv_buf = 0, recv_sig = 0, seq = 0;
    sf_hip_pp_stage_acquire_recv(&pp_ring, activation_bytes, &slot, &recv_buf, &recv_sig, &seq);
}
if (sf_hip_pp_stage_has_next(&pp_ring)) {
    uint32_t slot = 0;
    uint64_t send_buf = 0, send_sig = 0, seq = 0;
    sf_hip_pp_stage_acquire_send(&pp_ring, activation_bytes, &slot, &send_buf, &send_sig, &seq);
}
```

## 5. Verifying Multi-Rank Correctness & Performance

1. **Host unit tests for topology & comm primitives**:
   ```sh
   make primitives-check
   ```
2. **Multi-rank CLI & mock decode smoke check** (verifies shell control-plane orchestration on loopback with mock ranks; GPU data-plane collectives require real multi-GPU hardware verification):
   ```sh
   subframe bench-decode --core mock --tp 2 --steps 16 --json
   subframe bench-decode --core mock --tp 2 --pp 2 --steps 16 --json
   ```
3. **Numerical parity against a single-rank reference** (see [Verification & Benchmarking](verification-and-benchmarking.md)):
   ```sh
   subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081 --mode decode16 --tokens 256
   ```
4. **Live serving gates**:
   ```sh
   subframe gate --url http://127.0.0.1:8080 --model <served-model-id>
   ```
5. **Measured rooflines**: capture real host bandwidth and compute ceilings with `python3 -m recipe_testkit roofline-probe --write hardware/<profile>.toml` before judging collective efficiency.
