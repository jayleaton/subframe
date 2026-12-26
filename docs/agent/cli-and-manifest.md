# LmFrame CLI (`lmf`) & Manifest (`lmframe.toml`) Reference

Source of truth: [`crates/rk-cli/src/`](../../crates/rk-cli/src/main.rs) and [`crates/rk-cli/src/manifest.rs`](../../crates/rk-cli/src/manifest.rs).

## 1. CLI Subcommands (`lmf`)

Exit code is `0` on success (including `-h` / `--help` on `lmf` and all 9 subcommands), `2` on usage/runtime error. Run `lmf --version` (`-V`) or `lmf <subcommand> --help` (`-h`).

### `lmf new` — Scaffold a starter core + `lmframe.toml` + `include/lmframe_core.h`
```sh
lmf new <name> [--lang <c|cpp|rust|zig>] [--backend <cpu|cuda|hip|metal>] [--dir <path>] [--force]
```
- `<name>` must start with an ASCII letter and contain only `[A-Za-z0-9_-]`.
- Short flags: `-l` (`--lang`), `-b` (`--backend`), `-o` (`--dir`).
- Defaults: `--lang c`, `--backend cpu`, `--dir ./<name>`.
- `--lang c` allows `--backend cpu|cuda`; `cpp`, `rust`, `zig` allow `cpu|cuda|hip|metal`.
- Refuses to overwrite an existing directory without `--force`.

### `lmf check-abi` — Validate core against `include/lmframe_core.h` v1.0
```sh
lmf check-abi [--core <path|mock>] [--model <dir>] [--device <idx>] [--manifest <lmframe.toml>] [--json]
```
- Runs: dynamic/static load -> `probe_caps` struct-size check -> `core_create` -> `core_load_weights` -> `core_describe` & `core_capabilities_json` (must be JSON object) -> `slot_alloc` -> `slot_stats` -> `PREFILL` -> positive `slot_clone_cow` check (when `LMF_CORE_CAP_SLOT_COW` is advertised; reported as `"slot_cow"` in `--json` `"checks"`) -> `DECODE` -> positive `USE_MTP` check (`1 <= out_accepted_counts[0] <= max_draft_width + 1`, token bounds, and deterministic plain-decode parity when `LMF_CORE_CAP_IN_MODEL_MTP` is advertised; reported as `"in_model_mtp"`) -> `slot_snapshot` -> `slot_rollback` -> `VERIFY_REPLAY` -> `slot_commit_batch` -> buffer-capacity, `PREFILL_NO_LOGITS`, and bad-geometry preflight probes (short-by-one `PREFILL`/`DECODE`/`VERIFY_REPLAY` must return `LMF_ERR_BUFFER_TOO_SMALL` without advancing slot state, and invalid `row_counts` must fail; reported as `"step_buffer_and_geometry"`) -> negative checks (`LMF_ERR_UNSUPPORTED` on unadvertised `RETURN_TOPK` / `USE_MTP`) -> positive `RETURN_TOPK` + `ALL_ROW_LOGITS` check (`top_ids[0] == argmax`, descending `top_logits`, finite `row_lse`, when `LMF_CORE_CAP_LOGITS_TOPK` is advertised; reported as `"logits_topk"`) -> `slot_reset` -> `slot_free` -> zero-leak `slot_stats`.
- Creates a 4-slot probe instance (`max_batch_slots = 4`, `max_seq_len = 256`) regardless of `[serve].max_batch_size` in `lmframe.toml`.

### `lmf serve` — Boot OpenAI-compatible HTTP/SSE server
```sh
lmf serve [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>] \
          [--aux-dir <dir>] [--spill-dir <dir>] [--core-options-json <json>] \
          [--model-name <name>] [--profile <hardware.toml>] \
          [--drafter <path|mock|none>] [--spec-mode <auto|off|mtp|draft>] \
          [--host <addr>] [--port <port>] [--allow-reload] \
          [--max-batch-size <n>] [--max-context-tokens <n>] [--device <idx>]
```
- Defaults: `--core mock`, `--model mock/weights`, `--host 127.0.0.1`, `--port 8080`, `--device 0`, `--max-batch-size 16`, `--max-context-tokens 49152`, `--spec-mode auto`, `--allow-reload` off (`false`).
- Precedence (highest wins): **CLI flag > `lmframe.toml` > `--profile hardware/*.toml` > built-in default**.
- `--spec-mode` values: `auto` (drafter -> MTP -> CopyIndex), `off` (also accepts `none`), `mtp`, `draft`.
- `--allow-reload` enables `POST /v1/internal/reload` (otherwise HTTP `403 reload_disabled`).

### `lmf bench-decode` — In-process decode microbenchmark directly over `CoreHandle`
```sh
lmf bench-decode [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>] \
                 [--batch-size <n>] [--prompt-tokens <n>] [--steps <n>] \
                 [--warmup <n>] [--profile] [--device <idx>] [--json]
```
- Defaults: `--batch-size 1`, `--prompt-tokens 64`, `--steps 64`, `--warmup 8`.
- `--profile` sets `LMF_STEP_FLAG_CAPTURE_PHASE` (up to 64 phase samples per step) and aggregates `phase_mean_us` per phase.
- `--json` reports `mode` (`"plain_decode"`), `tokens_per_sec`, `ms_per_token`, `wall_step_p50_us`, `wall_step_p99_us`, `host_overhead_p50_us`, `host_overhead_p99_us` (falling back to `wall_step_ns - gpu_step_ns` when a core leaves `core_host_ns == 0`), `gpu_step_mean_us`, `graphs_replayed_total`, `graphs_replayed_per_step`, `launches_per_step`, and `phase_mean_us`. Text output likewise includes `mode=plain_decode`.

### `lmf kl-eval` — Exact float64 Top-and-KLD teacher-forced KL evaluation
```sh
lmf kl-eval [--manifest <lmframe.toml>] [--core <path|mock>] [--ref-core <path|mock>] \
            [--url <http://host:port>] [--ref-url <http://host:port>] \
            [--mode <decode|decode16|prefill>] [--tokens <n>] [--top-k <k>] \
            [--device <idx>] [--model <dir>] [--out <path>]
```
- Defaults: `--ref-core mock`, `--mode decode16`, `--tokens 256`, `--top-k 64`.
- Requires `LMF_CORE_CAP_LOGITS_TOPK` (`LMF_STEP_FLAG_RETURN_TOPK` + `out_row_lse`) and `vocab_size >= 4096` for the built-in deterministic probe sequence.
- `--url` / `--ref-url` evaluate live servers via `POST /v1/internal/teacher_force` (`http://` only).
- Emits JSON with `mean_kl`, `peak_kl`, `p95_kl`, `p99_kl`, `top1_match_rate`, `tokens_compared`.

### `lmf capabilities` — Print merged ISA, device, model, and core capabilities JSON
```sh
lmf capabilities [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>] [--device <idx>]
```
- Emits both raw bitmasks and decoded flag-name arrays (`isa.feature_flag_names`, `device.runtime_flag_names`, `model.state_flag_names`, `model.core_cap_flag_names`) plus model memory footprint fields (`weights_bytes`, `kv_pool_bytes`, `recurrent_pool_bytes`, `scratch_arena_bytes`). Matches `GET /v1/capabilities`.

### `lmf inspect` — Inspect a safetensors directory or shard file
```sh
lmf inspect <model-dir|file.safetensors> [--tensors] [--json]
```

### `lmf gate` — Wrapper invoking `python3 -m recipe_testkit gate`
```sh
lmf gate [--testkit-dir <path/to/testkit/src>] [--url <http://host:port>] [--model <name>] \
         [--only <g1,g2>] [--skip <g1,g2>] [--hashes <gates/hashes.json>] [--profile <name>] \
         [--repeats <n>] [--kl-cmd "<cmd>"] [--head '<json>'] [--receipt <path>] [--mock] [--quick]
```
- Auto-discovers `testkit/src` from current directory ancestors or `lmf` binary ancestors.
- Common forwarded flags: `--only` / `--skip` select gates; `--hashes` unlocks `hashes` and `nondeterminism`; `--repeats` sets concurrency for `nondeterminism`; `--kl-cmd` runs `kl_eval`; `--head` supplies the receipt header JSON required with `--receipt`; `--mock --quick` runs a fast stand-in smoke check. Run `lmf gate --help` for the complete list.

### `lmf info` — Print CLI version, ABI version, default mock backend, and endpoints
```sh
lmf info
```

## 2. `lmframe.toml` Manifest Schema

Auto-discovered from `./lmframe.toml` unless `--manifest <path>` is passed. Four sections are allowed: `[project]`, `[core]`, `[topology]`, `[serve]`. Unknown sections, unknown keys, or invalid topology invariants fail parsing immediately with line numbers.

```toml
[project]
name = "my-core"                  # string
language = "c"                    # string: c | cpp | rust | zig (used for build hints)
backend = "cpu"                   # string: cpu | cuda | hip | metal

[core]
library = "./libmy_core.so"       # non-empty path or literal "mock"
model = "mock/weights"            # non-empty dir or literal "mock" / "mock/weights"
aux_dir = ""                      # optional auxiliary path (resolved relative to manifest)
spill_dir = ""                    # optional KV spill dir (resolved relative to manifest)
core_options_json = ""            # optional core-specific JSON string passed to core_create
model_name = "my-served-model"    # optional served /v1/models ID override
profile = "hardware/rtx6000.toml" # optional hardware profile path
device = 0                        # u32 device index
drafter = "none"                  # optional drafter dir, "mock", "none", or ""
spec_mode = "auto"                # "auto" | "off" | "mtp" | "draft"

[topology]                        # optional multi-rank config (validated via TopologyConfig::validate)
tp_size = 1                       # u32 >= 1; tp_size * pp_size * ep_size == world_size
pp_size = 1                       # u32 >= 1
ep_size = 1                       # u32 >= 1
tp_rank = 0                       # u32 < tp_size
pp_rank = 0                       # u32 < pp_size
ep_rank = 0                       # u32 < ep_size
world_size = 1                    # u32 >= 1
global_rank = 0                   # u32 < world_size
comm_transport = "none"           # none | pcie_p2p | nvlink | ipc | roce | roce_multi | roce_relay
kv_group_mode = "even_shard"      # even_shard | replicated | uneven_split
kv_group_start = 0                # u32
kv_group_count = 0                # u32 (>= 1 when kv_group_mode = "uneven_split")
rendezvous_port = 0               # u32 (> 0 required for roce* transports)
rendezvous_addr = ""              # string (non-empty required for roce* transports)

[serve]
host = "127.0.0.1"                # bind host
port = 8080                       # u16 port
max_batch_size = 16               # usize (>= 1)
max_context_tokens = 4096         # usize (>= 1, underscores allowed e.g. 16_384)
allow_reload = false              # bool
```

- **Path resolution**: Relative paths in `[core].library`, `[core].model`, `[core].aux_dir`, `[core].spill_dir`, `[core].profile`, and `[core].drafter` are resolved relative to the directory containing `lmframe.toml`. Literal sentinel strings (`"mock"`, `"mock/weights"`, `"none"`, `""`) are preserved verbatim.
- **Unified launch validation**: `[core]` and `[topology]` resolve through `CoreLaunchConfig::validate()` across `serve`, `check-abi`, `capabilities`, `bench-decode`, `kl-eval`, `lmframe::Server::builder`, and `EngineHandle::reload`.
- **Zero tuning env vars**: LmFrame never reads hidden performance/correctness environment variables. Configure everything through `lmframe.toml`, CLI flags, or `hardware/*.toml`.

## 3. Hardware Profiles (`--profile hardware/<name>.toml`)

`lmf serve` reads `[chip]` (`sku`, `memory_gib`, `unified`), `[memory]` (`floor_gib`), `[nvme]` (`capacity_gib`, `ram_cache_gib`), and optional `[scheduler]` / `[serve]` (`max_batch_size`, `max_context_tokens`, `prefill_chunk_cold`, `prefill_chunk_mixed`, `spec_mode`, `drafter`) to compute `KvBudget` and scheduler defaults. `[comm]` holds hardware-transport facts only.

## 4. Canonical HTTP/SSE Endpoints

Exposed identically by `lmf serve` and Rust `lmframe::Server`:

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Readiness JSON (`status`, `ready`, `model`, `backend`) |
| `GET /metrics` | Prometheus text exposition (`0.0.4`, `rk:` prefix; verified draft counters `rk:speculative_draft_{tokens,accepted,delivered}_total` kept separate from native MTP counters `rk:speculative_mtp_{capacity_tokens,bonus_emitted,bonus_delivered,steps}_total`) |
| `GET /v1/load` | Active running/waiting scheduler & HTTP counts |
| `GET /v1/models` | OpenAI model list |
| `GET /v1/capabilities` | Merged ISA, device, model, and core capabilities JSON |
| `POST /tokenize` | Tokenize `prompt`, `text`, or `messages` (rendered via chat template) |
| `POST /v1/completions` | OpenAI text completions (JSON + SSE streaming) |
| `POST /v1/chat/completions` | OpenAI chat completions (JSON + SSE streaming + tool calls) |
| `POST /v1/internal/teacher_force` | Teacher-forced top-K logits + `row_lse` for `lmf kl-eval --url` |
| `POST /v1/internal/reload` | Hot-reload core/weights/tokenizer (requires `--allow-reload`) |

### Internal Control Endpoint Payloads

- **`POST /v1/internal/reload`** (requires `lmf serve --allow-reload`, else HTTP `403`):
  - Request: `{}` (or `{"model_dir":"path/to/weights","core_path":"./libmy_core.so"}`, both optional).
  - Response (`200 OK`): `{"status":"reloaded","model_id":"my-core","backend":"cpu_mock"}`.
- **`POST /v1/internal/teacher_force`** (requires `LMF_CORE_CAP_LOGITS_TOPK`):
  - Request: `{"token_ids":[1,2,3],"mode":"decode","top_k":64}` (`mode`: `"decode"`, `"decode16"`, or `"prefill"`; defaults: `"decode"`, `top_k: 64`).
  - Response (`200 OK`): `{"mode":"decode","top_k":64,"backend":"cpu_mock","model_id":"my-core","rows":[{"top_ids":[...],"top_logits":[...],"row_lse":12.34}]}`.
