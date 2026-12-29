# Qwen4-35B-A3B Standalone HIP Model Core (TP=2)

Standalone 2-GPU Tensor-Parallel + Expert-Parallel (`TP=2` / `EP=2`) HIP Model
Core for **Qwen4-35B-A3B** (`EXL3` + `INT8_W32` + Rank-0-local `DFlash2`) on
2× AMD Radeon AI PRO R9700 (`gfx1201`) connected over PCIe Gen5 x16 P2P.

## TP=2 Architecture & SubFrame Primitives

- **Zero-RCCL Custom Uncached HIP P2P IPC AllReduce** (`src/q4_tp2_comm.hpp`):
  - Wires SubFrame's strictly opt-in `primitives/common/sf_comm_topo.h` and
    `primitives/hip/sf_hip_comm.h` descriptors.
  - Exchanges `hipIpcMemHandle_t` handles for uncached peer buffers and flags
    over a Linux abstract UNIX socket keyed by `SfTopologyConfig.rendezvous_port`.
  - Runs all 80 AllReduces per forward pass inside a **single unsplit HIP graph**
    via a device-side monotonic epoch counter (`dev_epoch`), with deterministic
    sum order (`Rank 0: local + peer`, `Rank 1: peer + local`).
  - Uses `sf_comm_select_schedule()` to select single-launch direct FP32 P2P
    for decode/verify (`<= 256 KiB`) and multi-block exact FP32 exchange for prefill.
- **Load-Time EXL3 + EP2 Sharding** (`src/q4_tp2_shard.hpp`):
  - Every sharded dimension is an exact multiple of `128` (EXL3 `fwht128` block):
    - `GDN`: 8 K-heads / 16 V-heads per rank (`in_proj_qkv` 3-span sliced, `out_proj` row-sliced).
    - `QSA`: 8 Q-heads / 1 KV-head per rank (`q/k/v_proj` column-sliced, `o_proj` row-sliced).
    - `MoE`: **balanced TP=2** across all 256 routed experts and the shared
      expert (`gate`/`up` column-sharded `512 -> 256` per rank, `down`
      row-sharded `512 -> 256` per rank — exact multiple of `128`, eliminating
      EP=2 per-token load imbalance).
    - `lm_head`: **vocab-sharded** across both ranks (`124,160` rows/rank, exact
      multiple of `128`) with P2P argmax/top-K/LSE merge (`~1.92×` speedup on
      both target decode and DFlash2 draft proposals).
    - `DFlash2`: 5-layer drafter runs on Rank 0; draft hidden states broadcast
      over P2P to run the sharded `lm_head` across both GPUs.
  - Fuses every inter-layer TP=2 AllReduce directly with the next layer's
    `hc_norm_inject` kernel inside the single unsplit HIP graph.

## Measured Performance (2× AMD Radeon AI PRO R9700, `gfx1201`, PCIe P2P, EXL3 4.36bpw + DFlash2)

- **`subframe check-abi` (real HIP weights)**: 11/11 checks PASS.
- **Numerical parity (`TP=2` vs `TP=1`, real-text 256-token `teacher_force`)**:
  - `mean KL = 0.00555`, `top-1 match = 250/256 (97.66%)`
  - 2,560-token sparse tail (`pos 2048..2559`) `mean KL = 0.00341`
- **`subframe bench-decode` (plain decode, 1 unsplit HIP graph/step including all 80 P2P AllReduces)**:
  - `B=1`: `5.80 ms/tok` (`172.39 tok/s`, `+25.0%` over TP=1; wall `p50 = 5.69 ms`, sharded `lm_head` `1.93×` faster)
  - `B=8`: `9.03 ms/step` (`884.69 tok/s`, `+27.2%` over TP=1; wall `p50 = 8.91 ms`, `p99 = 9.89 ms`)
- **Unmodified BetterBench (`temp=0.7`, cold prefix cache, `max_context=36864`)**:
  - Single-stream combined median: `253.1 tok/s` (`+20.2%` over TP=1, `+18.4%..+32.3%` SIG across all 8 categories; `TTFT p50 = 38 ms`, `update p99 = 12.8 ms`, `math 378.2 tok/s`, `json 343.2 tok/s`, 160/160 runs)
  - Concurrency (`48/48` ok each): `c=1: 243.5`, `c=2: 372.7`, `c=4: 497.9`, `c=8: 492.0 tok/s`
  - Prefill median: `2K: 8,075`, `8K: 8,475`, `16K: 8,794`, `32K: 9,100 tok/s`
- **`subframe gate` (`canary, cache_parity, readiness, cold_warm`)**: 4/4 PASS (`7.47×` warm TTFT speedup).

## Build & Verify

CPU smoke build (used by CI `make examples-check`):

```bash
make BACKEND=cpu test
subframe check-abi --core libqwen4_35b_hip_tp2.so
```

HIP `gfx1201` build and 2-GPU launch via SubFrame multi-rank orchestrator:

```bash
make BACKEND=hip HIP_ARCH=gfx1201
subframe check-abi --core libqwen4_35b_hip_tp2.so
subframe serve \
  --core ./libqwen4_35b_hip_tp2.so \
  --model /path/to/Qwen4-35B-A3B-EXL3 \
  --drafter /path/to/Qwen4-35B-A3B-Dflash2 \
  --tp 2 \
  --devices 0,1 \
  --profile ../../hardware/r9700x2.toml \
  --port 8080
```
