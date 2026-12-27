# Hardware profiles

A hardware profile holds the hardware-only facts shared by every recipe targeting that class of device:
chip architecture, rank count, interconnect transport metadata, memory floors, NVMe cache budget, thermal and power
limits, and an optional `[roofline]` section populated on-host by `roofline-probe`.

> **Measured `[roofline]` receipts:** Shipped profiles in `hardware/*.toml` do **not** include pre-populated `[roofline]` sections (0 of 13 ship with `[roofline]`), because measured ceilings must come from real hardware runs rather than vendor spec sheets. Run `python3 -m recipe_testkit roofline-probe --write hardware/<name>.toml` on your target machine to capture measured `[roofline]` receipts into a profile (`--mock --write` is rejected, and `recipe_testkit.hardware.load()` verifies that `[roofline]` references an existing non-mock receipt whose ceilings match).

> **`[comm]` metadata:** `subframe serve` and `subframe worker` (`rk-cli`) parse scalar keys from `[chip]`, `[memory]`, `[nvme]`, and optional `[scheduler]`/`[serve]`, and skip `[comm]` inline tables (`env` / `multi_card_env`) and `@name` placeholders (`crates/rk-cli/src/profile.rs`). `[comm]` remains declarative hardware-transport metadata for external multi-rank launchers, host scripts, and `recipe_testkit.hardware` — never model tuning switches. Multi-rank `subframe` launches configure transport and rendezvous directly via `--comm-transport` and `--rendezvous` (see [docs/agent/multi-rank-tp-pp.md](../docs/agent/multi-rank-tp-pp.md)).

Profiles in this directory:
[`gb10`](gb10.toml), [`gb10x1`](gb10x1.toml), [`gb10x2`](gb10x2.toml),
[`rtx6000`](rtx6000.toml), [`rtx6000x1`](rtx6000x1.toml), [`rtx6000x2`](rtx6000x2.toml),
[`rtx6000x3`](rtx6000x3.toml), [`rtx5070tix1`](rtx5070tix1.toml),
[`r9700`](r9700.toml), [`r9700x1`](r9700x1.toml), [`r9700x2`](r9700x2.toml),
[`apple_m5`](apple_m5.toml), and [`apple-silicon`](apple-silicon.toml).

```toml
[chip]
arch = 120                     # CUDA compute capability int, or HIP/Metal architecture string
gpu = "sm_120"                 # Backend build target identifier
ranks = 1                      # Minimum devices a served model spans
max_ranks = 8                  # Optional upper bound across TP/PP topologies
sku = "RTX PRO 6000 Blackwell" # Display SKU fallback for receipts
memory_gib = 96                # Per-device memory in GiB
unified = false                # True when host and device share physical memory

[comm]
transport = "pcie-p2p"         # pcie-p2p, nvlink, roce, or none
numa = "same-node"             # Optional NUMA placement hint: same-node or any
# Hardware-transport env only. Never place model tuning env vars here.
# "@name" tokens are resolved on the host at launch and never committed to git.
multi_card_env = { NCCL_P2P_LEVEL = "SYS" }

[memory]
floor_gib = 4.0                # Soak fails below this free memory floor
gate_gib = "by-recipe"
drop_caches = true

[nvme]
path = "prompt-cache"
capacity_gib = 128
min_free_gib = 32
daily_gib = 512
ram_cache_gib = 32
read_gbps = 2.5

# [roofline]
# Populated ONLY by `python3 -m recipe_testkit roofline-probe --write hardware/NAME.toml`
# (never copy vendor spec sheets, and `--mock --write` is refused). Illustrative schema:
# source = "measured"
# receipt = "receipts/roofline-NAME.json"
# fp4_tflops = <measured-fp4-tflops>
# fp8_tflops = <measured-fp8-tflops>
# bf16_tflops = <measured-bf16-tflops>
# dram_gbps = <measured-dram-gbps>
# l2_gbps = <measured-l2-gbps>

[thermal]
pause_c = 85
resume_c = 75
hard_c = 90
hard_hold_s = 30

[power]
limit_w = 600

[bench]
note = "numbers from one host do not predict another host: publish same-host ABBA only"
```

## Rules

- One file per hardware class (chip, count, and interconnect).
- Hardware facts only: model and runtime tuning switches never belong here.
- Zero private hostnames, IP addresses, usernames, paths, serials, or credentials (`publish-check` scans these files).
- `[roofline]` is omitted until measured on-host; when present, it must always carry `source = "measured"` and a valid non-mock receipt path written by `roofline-probe` whose recorded ceilings match the profile.
