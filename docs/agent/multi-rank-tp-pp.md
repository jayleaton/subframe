# Multi-Rank TP & PP Architecture Contract

Normative specification for Tensor Parallelism (TP), Pipeline Parallelism (PP), and hybrid TP×PP (up to 8+ ranks) across the SubFrame serving shell, the C11 Model Core ABI ([`include/subframe_core.h`](../../include/subframe_core.h)), and the strictly opt-in communication primitives under `primitives/`.

For a hands-on walkthrough with code snippets, see [Multi-GPU TP & PP Guide](../guide/multi-gpu-tp-pp.md).

## 1. Exact Responsibility Split

SubFrame preserves a hard boundary between **control-plane orchestration** (owned by the Rust shell) and **data-plane collectives & weight sharding** (owned by each model core):

| Concern | Owner | Contract |
| --- | --- | --- |
| Rank launch (single-node local workers) | SubFrame shell (`rk-cli`) | Spawns `world_size - 1` child rank workers bound to `--devices`, passing deterministic `SfTopologyConfig` coordinates and rendezvous metadata. |
| Rank launch (multi-node external workers) | SubFrame shell (`subframe serve --external-workers` + `subframe worker`) | Coordinator (rank 0) binds `--rendezvous <host>:<port>` and waits for all `world_size - 1` external workers to attach before exposing `/health` ready. |
| Control-plane rendezvous & topology validation | SubFrame shell (`rk-abi`, `rk-cli`) | Validates `tp_size * pp_size * ep_size == world_size`, rank bounds, `SF_COMM_*` transport rules, and `SF_KV_GROUP_*` invariants before creating cores. |
| Lockstep slot & batch dispatch | SubFrame shell (`rk-scheduler`) | Broadcasts identical `slot_alloc`, `slot_free`, `slot_reset`, `slot_clone_cow`, `slot_commit_batch`, and `step()` arguments (`slot_ids`, `pos_offsets`, `row_counts`, `token_ids`, `flags`) to every rank in lockstep. |
| PP terminal-stage token & logit collection | SubFrame shell (`rk-scheduler`) | Collects final sampled/greedy `out_tokens` and optional `RETURN_TOPK` logits + `out_row_lse` from rank `0` when `pp_size == 1`, or from the designated terminal PP output rank (`pp_rank == pp_size - 1`, `tp_rank == 0`, `ep_rank == 0`, i.e. `global_rank = (pp_size - 1) * ep_size * tp_size`) when `pp_size > 1`; intermediate PP stages execute their layer range and forward activations without emitting vocabulary logits. |
| Fail-closed health & teardown | SubFrame shell (`rk-scheduler`, `rk-server`) | Any rank failure, disconnect, failed distributed reload, rendezvous timeout, or ABI error tears down the worker group, marks the engine unavailable (`GET /health` returns HTTP `503`, `ready: false`), and fails requests closed instead of hanging or falling back to rank-0-only serving. |
| Weight sharding & layer slicing | Model core (`core_load_weights`) | Reads `SfTopologyConfig` passed to `core_create()`, loads only its column/row TP shard, its KV head-group slice (`SF_KV_GROUP_*`), and its physical PP layer range `[layer_start, layer_end)`. |
| Data-plane TP collectives | Model core (`step`) | Runs all-reduce / reduce-scatter / all-gather across its TP peer group via NCCL, RCCL, custom P2P kernels, RoCE RDMA, or opt-in helpers (`sf_comm_topo.h`, `sf_cuda_comm.h`, `sf_hip_comm.h`). |
| Data-plane PP activation handoff | Model core (`step`) | Receives hidden-state activations from `pp_prev` (when `pp_rank > 0`) and sends post-stage activations to `pp_next` (when `pp_rank + 1 < pp_size`). |

> **Zero forced collective abstraction:** The shell never intercepts GPU tensors, never wraps NCCL/RCCL behind a virtual transport vtable, and never adds per-layer FFI hops. Every rank executes a single coarse-grained `step()` per batch tick.

## 2. Canonical Rank-Grid Layout

SubFrame uses a single deterministic 3D rank grid with **TP innermost (fastest-varying), EP middle, and PP outermost (slowest-varying)**:

```text
global_rank = (pp_rank * ep_size + ep_rank) * tp_size + tp_rank

tp_rank = global_rank % tp_size
ep_rank = (global_rank / tp_size) % ep_size
pp_rank = global_rank / (tp_size * ep_size)
```

Why TP is innermost: TP collectives execute every transformer layer on the critical path and require the lowest-latency, highest-bandwidth links (same-node NVLink, xGMI, or PCIe P2P). PP transfers activations only across stage boundaries, making it resilient to cross-NUMA or cross-node hops.

| Topology | `world_size` | TP groups (global ranks) | PP chains (`stage 0 -> ... -> stage N-1`) |
| --- | --- | --- | --- |
| TP2 (`tp=2, pp=1`) | 2 | `[0, 1]` | `0`, `1` (single stage) |
| TP4 (`tp=4, pp=1`) | 4 | `[0, 1, 2, 3]` | single stage |
| TP8 (`tp=8, pp=1`) | 8 | `[0, 1, 2, 3, 4, 5, 6, 7]` | single stage |
| PP2 (`tp=1, pp=2`) | 2 | `[0]`, `[1]` | `0 -> 1` |
| PP4 (`tp=1, pp=4`) | 4 | `[0]`, `[1]`, `[2]`, `[3]` | `0 -> 1 -> 2 -> 3` |
| PP8 (`tp=1, pp=8`) | 8 | `[0]` .. `[7]` | `0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7` |
| TP2×PP2 (`tp=2, pp=2`) | 4 | `[0, 1]`, `[2, 3]` | `0 -> 2`, `1 -> 3` |
| TP4×PP2 (`tp=4, pp=2`) | 8 | `[0, 1, 2, 3]`, `[4, 5, 6, 7]` | `0 -> 4`, `1 -> 5`, `2 -> 6`, `3 -> 7` |
| TP2×PP4 (`tp=2, pp=4`) | 8 | `[0, 1]`, `[2, 3]`, `[4, 5]`, `[6, 7]` | `0 -> 2 -> 4 -> 6`, `1 -> 3 -> 5 -> 7` |

## 3. CLI Launch & Manifest Patterns

### Single-Node Multi-GPU (`subframe serve` & `subframe bench-decode`)

Launch all ranks on one host from a single command. The coordinator owns rank 0 (default `--rendezvous 127.0.0.1:0`, `--comm-transport pcie_p2p` when `world_size > 1`) and auto-spawns local `subframe worker` child processes bound to `--devices` (defaults to `0..world_size-1` on GPU backends, or `0` for all ranks on `mock`):

```sh
# 2-GPU TP (e.g. 2x AMD R9700 over PCIe P2P)
subframe serve --core ./libmy_core.so --model ./weights \
  --profile hardware/r9700x2.toml --tp 2 --devices 0,1

# 4-GPU or 8-GPU TP on a single host
subframe serve --core ./libmy_core.so --model ./weights --tp 4 --devices 0,1,2,3
subframe serve --core ./libmy_core.so --model ./weights --tp 8 --devices 0,1,2,3,4,5,6,7

# 2-stage PP or hybrid TP2xPP2 on 4 GPUs
subframe serve --core ./libmy_core.so --model ./weights --pp 2 --devices 0,1
subframe serve --core ./libmy_core.so --model ./weights --tp 2 --pp 2 --devices 0,1,2,3

# In-process multi-rank decode microbenchmark
subframe bench-decode --core ./libmy_core.so --model ./weights --tp 2 --devices 0,1 --steps 64 --profile --json
```

### Multi-Node (`subframe serve --external-workers` + `subframe worker`)

For multi-node setups such as 2x DGX Spark GB10 over RoCE v2 (`hardware/gb10x2.toml`), run the coordinator on rank 0 with `--external-workers` (default `--rendezvous 0.0.0.0:29500`) and attach each remote follower with `subframe worker` (requires `--rank <1..world_size-1>` and `--rendezvous <host:port>` with non-zero port):

```sh
# Node 0 (coordinator, rank 0)
subframe serve --core ./libmy_core.so --model ./weights \
  --profile hardware/gb10x2.toml \
  --tp 2 --rank 0 --rendezvous <host>:<port> \
  --comm-transport roce --external-workers

# Node 1 (follower worker, rank 1)
subframe worker --core ./libmy_core.so --model ./weights \
  --profile hardware/gb10x2.toml \
  --tp 2 --rank 1 --rendezvous <host>:<port> \
  --comm-transport roce
```

For multi-node PP or hybrid TP×PP (e.g., two 4-GPU hosts running TP4×PP2), pass `--tp 4 --pp 2` and each rank's `--rank <0..7>` with the same `--rendezvous <host>:<port>` (plus `--device <idx>` or `--devices <d0,...>`).

### HTTP & Benchmark Topology Telemetry

`GET /health`, `GET /v1/models` (on `data[0]`), `GET /v1/capabilities`, and `subframe bench-decode --json` all report the active topology block:

```json
"topology": {
  "tp_size": 2,
  "pp_size": 1,
  "ep_size": 1,
  "world_size": 2,
  "comm_transport": "pcie_p2p"
}
```

### `[topology]` in `subframe.toml` & `SfTopologyConfig`

Every rank receives an `SfTopologyConfig` inside `SfCoreCreateParams.topology` (see [ABI contract](abi-contract.md) and [CLI & manifest](cli-and-manifest.md)):

- `tp_size`, `pp_size`, `ep_size`, `world_size` (`tp_size * pp_size * ep_size == world_size`)
- `tp_rank`, `pp_rank`, `ep_rank`, `global_rank` (canonical coordinates)
- `comm_transport`: `SF_COMM_PCIE_P2P`, `SF_COMM_NVLINK`, `SF_COMM_IPC`, `SF_COMM_ROCE`, `SF_COMM_ROCE_MULTI`, `SF_COMM_ROCE_RELAY` (`SF_COMM_NONE` invalid when `world_size > 1`)
- `kv_group_mode`:
  - `SF_KV_GROUP_EVEN_SHARD`: `total_kv_heads % tp_size == 0`
  - `SF_KV_GROUP_REPLICATED`: every TP rank holds all `total_kv_heads` (used when `total_kv_heads < tp_size`, e.g., 4 KV heads on TP8)
  - `SF_KV_GROUP_UNEVEN_SPLIT`: explicit contiguous `[kv_group_start, kv_group_start + kv_group_count)` per rank (e.g., 6 KV heads across TP4 as `2, 2, 1, 1`)
- `rendezvous_addr` + `rendezvous_port`: required (`non-empty` and `> 0`) for all `SF_COMM_ROCE*` transports.

## 4. Strictly Opt-In Primitives

Cores may include any subset of these zero-dependency C11/C++17 headers — or none at all:

| Header | Purpose | Key Types & Helpers |
| --- | --- | --- |
| [`primitives/common/sf_comm_topo.h`](../../primitives/common/sf_comm_topo.h) | Backend-agnostic TP/PP/EP grid math (up to `SF_COMM_MAX_RANKS = 16`), KV sharding, PP layer ranges, and collective schedules | `sf_topo_validate`, `sf_topo_decompose_rank`, `sf_topo_global_rank`, `sf_topo_tp_group_peers`, `sf_topo_pp_prev_rank`, `sf_topo_pp_next_rank`, `sf_topo_is_first_pp_stage`, `sf_topo_is_last_pp_stage`, `sf_topo_kv_shard`, `sf_topo_pp_layer_range`, `SfCommRingDesc`, `SfCommHdDesc` (halving-doubling), `SfCommDirectP2pPlan` |
| [`primitives/cuda/sf_cuda_comm.h`](../../primitives/cuda/sf_cuda_comm.h) | CUDA static-dispatch TP & PP descriptors (zero CUDA/NCCL SDK compile-time dependency) | `SfCudaPeerSlotsDesc`, `SfCudaOwnerSlotsDesc`, `SfCudaP2pBarrier`, `SfCudaRingDesc`, `SfCudaRoceRailDesc`, `SfCudaPpStageRingDesc` |
| [`primitives/hip/sf_hip_comm.h`](../../primitives/hip/sf_hip_comm.h) | AMD ROCm/HIP static-dispatch TP & PP descriptors (zero ROCm/RCCL SDK compile-time dependency) | `SfHipPeerSlotsDesc`, `SfHipOwnerSlotsDesc`, `SfHipP2pBarrier`, `SfHipRingDesc`, `SfHipPpStageRingDesc` |

## 5. Hardware Profiles & Zero-Tuning-Env-Var Rule

Multi-GPU profiles under [`hardware/`](../../hardware/README.md) (`gb10x2.toml`, `r9700x2.toml`, `rtx6000x2.toml`, `rtx6000x3.toml`) store **strictly hardware-transport facts** (`transport`, `numa`, transport `env`/`multi_card_env`, and `@rdma-*` placeholders). Note that `rk-cli` (`crates/rk-cli/src/profile.rs`) parses only scalar keys from `[chip]`, `[memory]`, `[nvme]`, and `[scheduler]`/`[serve]` and skips `[comm]` inline tables and `@name` placeholders — those remain declarative metadata consumed by external multi-node launchers, host scripts, or `recipe_testkit.hardware`, while `subframe` takes `--comm-transport` and `--rendezvous` explicitly. Never place model or runtime performance tuning switches in environment variables or hardware profiles; expose them via CLI flags, `subframe.toml`, or ABI flags (`SF_STEP_FLAG_*`).

## 6. Verification Checklist

- Primitives & host unit tests (TP2/TP4/TP8, PP2/PP4/PP8, TP2×PP2, TP4×PP2, TP2×PP4, uneven KV splits, PP layer splits): `make primitives-check`
- Distributed CLI & mock multi-rank control-plane orchestration tests (loopback mock ranks; GPU data-plane collectives remain core-owned and require real multi-GPU hardware verification): `cargo test -p rk-cli --test distributed_cli` and `subframe bench-decode --core mock --tp 2 --steps 16 --json`
- Core ABI contract: `subframe check-abi`
- Numerical parity between multi-rank (TP/PP) and single-rank reference: `subframe kl-eval --url http://127.0.0.1:8080 --ref-url http://127.0.0.1:8081` (see [Verification](verification.md))
- Live serving gates & soak: `subframe gate --url http://127.0.0.1:8080`
