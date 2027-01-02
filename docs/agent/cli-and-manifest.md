# SubFrame CLI (`subframe`) & Manifest (`subframe.toml`) Reference

Source of truth: [`crates/rk-cli/src/`](../../crates/rk-cli/src/main.rs) and [`crates/rk-cli/src/manifest.rs`](../../crates/rk-cli/src/manifest.rs).

## 1. CLI Subcommands (`subframe`)

Exit code is `0` on success (including `-h` / `--help` on `subframe` and all 11 subcommands), `2` on usage/runtime error. Run `subframe --version` (`-V`) or `subframe <subcommand> --help` (`-h`).

### `subframe new` — Scaffold a starter core + `subframe.toml` + `include/subframe_core.h`
```sh
subframe new <name> [--lang <rust|c|cpp|zig>] [--backend <cpu|cuda|hip|metal>] [--dir <path>] [--force]
```
- `<name>` must start with an ASCII letter and contain only `[A-Za-z0-9_-]`.
- Short flags: `-l` (`--lang`), `-b` (`--backend`), `-o` (`--dir`).
- Defaults: `--lang rust`, `--backend cpu`, `--dir ./<name>`.
- `--lang c` allows `--backend cpu|cuda`; `rust`, `cpp`, `zig` allow `cpu|cuda|hip|metal`.
- Refuses to overwrite an existing directory without `--force`.

### `subframe check-abi` — Validate core against `include/subframe_core.h` (`v1.0-candidate`, `0.x` pre-freeze)
```sh
subframe check-abi [--core <path|mock>] [--model <dir>] [--device <idx>] [--deterministic] [--manifest <subframe.toml>] [--json]
```
- Runs: dynamic/static load -> `probe_caps` struct-size check -> `core_create` -> `core_load_weights` -> `core_describe` & `core_capabilities_json` (must be JSON object) -> `slot_alloc` -> `slot_stats` -> `PREFILL` -> positive `slot_clone_cow` check (when `SF_CORE_CAP_SLOT_COW` is advertised; reported as `"slot_cow"` in `--json` `"checks"`) -> `DECODE` -> positive `USE_MTP` check (`1 <= out_accepted_counts[0] <= max_draft_width + 1`, token bounds, and deterministic plain-decode parity when `SF_CORE_CAP_IN_MODEL_MTP` is advertised; reported as `"in_model_mtp"`) -> `slot_snapshot` -> `slot_rollback` -> `VERIFY_REPLAY` -> `slot_commit_batch` -> buffer-capacity, `PREFILL_NO_LOGITS`, and bad-geometry preflight probes (short-by-one `PREFILL`/`DECODE`/`VERIFY_REPLAY` must return `SF_ERR_BUFFER_TOO_SMALL` without advancing slot state, and invalid `row_counts` must fail; reported as `"step_buffer_and_geometry"`) -> negative checks (`SF_ERR_UNSUPPORTED` on unadvertised `RETURN_TOPK` / `USE_MTP`) -> positive `RETURN_TOPK` + `ALL_ROW_LOGITS` check (`top_ids[0] == argmax`, descending `top_logits`, finite `row_lse`, when `SF_CORE_CAP_LOGITS_TOPK` is advertised; reported as `"logits_topk"`) -> `slot_reset` -> `slot_free` -> zero-leak `slot_stats`.
- Creates a 4-slot probe instance (`max_batch_slots = 4`, `max_seq_len = 256`) regardless of `[serve].max_batch_size` in `subframe.toml`.

### `subframe serve` — Boot OpenAI-compatible HTTP/SSE server
```sh
subframe serve [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>] \
          [--tokenizer <path>] [--think-tags <open,close|none>] \
          [--aux-dir <dir>] [--spill-dir <dir>] [--core-options-json <json>] \
          [--model-name <name>] [--profile <hardware.toml>] \
          [--drafter <path|mock|none>] [--spec-mode <auto|off|mtp|draft>] \
          [--host <addr>] [--port <port>] [--allow-reload] \
          [--max-batch-size <n>] [--max-context-tokens <n>] [--device <idx>] [--deterministic] \
          [--tp <n>] [--pp <n>] [--ep <n>] [--rank <r>] [--devices <d0,d1,...>] \
          [--comm-transport <kind>] [--rendezvous <host:port>] [--external-workers]
```
- Defaults: `--core mock`, `--model mock/weights`, `--host 127.0.0.1`, `--port 8080`, `--device 0`, `--max-batch-size 16`, `--max-context-tokens 49152`, `--spec-mode auto`, `--allow-reload` off (`false`), `--tp 1`, `--pp 1`, `--ep 1`, `--rank 0`.
- When `world_size = tp * pp * ep > 1`, `--comm-transport` defaults to `pcie_p2p` and `--rendezvous` defaults to `127.0.0.1:0` (auto-spawning local `subframe worker` child ranks on `--devices`, or `0..world_size-1` on GPU backends / all `0` on `mock`). With `--external-workers`, `--rendezvous` defaults to `0.0.0.0:29500` and waits for remote `subframe worker` processes. See [Multi-Rank TP & PP](multi-rank-tp-pp.md).
- Precedence (highest wins): **CLI flag > `subframe.toml` > `--profile hardware/*.toml` > built-in default**.
- `--spec-mode` values: `auto` (drafter -> MTP -> CopyIndex), `off` (also accepts `none`), `mtp`, `draft`.
- `--allow-reload` enables `POST /v1/internal/reload` (otherwise HTTP `403 reload_disabled`).

### `subframe worker` — Headless multi-rank follower (ranks `1..world_size-1`)
```sh
subframe worker --tp <n> [--pp <n>] [--ep <n>] --rank <r> --rendezvous <host:port> \
          [--manifest <subframe.toml> | --no-manifest] [--core <path|mock>] [--model <dir>] \
          [--aux-dir <dir>] [--spill-dir <dir>] [--core-options-json <json>] \
          [--profile <hardware.toml>] [--drafter <path|mock|none>] [--spec-mode <auto|off|mtp|draft>] \
          [--max-batch-size <n>] [--max-context-tokens <n>] \
          [--device <idx>] [--deterministic] [--devices <d0,d1,...>] [--comm-transport <kind>]
```
- Requires `world_size > 1`, `1 <= --rank < world_size`, and a non-zero `--rendezvous <host:port>`. `--comm-transport` defaults to `pcie_p2p`.
- Drives its local core in lockstep with coordinator rank 0 over the control-plane rendezvous link and exits cleanly on coordinator shutdown.

### `subframe bench` — Default served speed & comparison benchmark (BetterBench)
```sh
subframe bench [--testkit-dir <path/to/testkit/src>] [--url <http://host:port>] [--model <name>] \
          [--compare <base.json> <cand.json> | --compare-urls <url_a> <url_b>] \
          [--target <name>] [--receipt <path>] [--out <path>] [--mock | --compare-mock]
```
- Thin wrapper around `python3 -m recipe_testkit bench` (auto-discovers `testkit/src`).
- Enforces **BetterBench as the default unbiased benchmark** for all speed checks and head-to-head comparisons; rejects non-BetterBench `--benchmark` values unless `--allow-custom-benchmark` is explicitly approved.

### `subframe bench-decode` — In-process decode microbenchmark directly over `CoreHandle`
```sh
subframe bench-decode [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>] \
                 [--batch-size <n>] [--prompt-tokens <n>] [--steps <n>] \
                 [--warmup <n>] [--profile] [--device <idx>] [--deterministic] \
                 [--tp <n>] [--pp <n>] [--ep <n>] [--devices <d0,d1,...>] \
                 [--comm-transport <kind>] [--rendezvous <host:port>] [--external-workers] [--json]
```
- Defaults: `--batch-size 1`, `--prompt-tokens 64`, `--steps 64`, `--warmup 8`, `--tp 1`, `--pp 1`, `--ep 1`.
- `--profile` sets `SF_STEP_FLAG_CAPTURE_PHASE` (up to 64 phase samples per step) and aggregates `phase_mean_us` per phase.
- `--json` reports `mode` (`"plain_decode"`), `topology` (`tp_size`, `pp_size`, `ep_size`, `world_size`, `comm_transport`), `tokens_per_sec`, `ms_per_token`, `wall_step_p50_us`, `wall_step_p99_us`, `host_overhead_p50_us`, `host_overhead_p99_us` (falling back to `wall_step_ns - gpu_step_ns` when a core leaves `core_host_ns == 0`), `gpu_step_mean_us`, `graphs_replayed_total`, `graphs_replayed_per_step`, `launches_per_step`, and `phase_mean_us`. Text output likewise includes `mode=plain_decode`.

### `subframe kl-eval` — Fail-closed float64 top-K truncated teacher-forced KL approximation
```sh
subframe kl-eval [--manifest <subframe.toml>] [--core <path|mock>] [--ref-core <path|mock>] \
            [--url <http://host:port>] [--ref-url <http://host:port>] \
            [--mode <decode|decode16|prefill>] [--tokens <n>] [--top-k <k>] \
            [--device <idx>] [--deterministic] [--model <dir>] [--ref-model <dir>] [--out <path>]
```
- Defaults: `--ref-core mock`, `--mode decode16`, `--tokens 256`, `--top-k 64`.
- Requires `SF_CORE_CAP_LOGITS_TOPK` (`SF_STEP_FLAG_RETURN_TOPK` + `out_row_lse`) and `vocab_size >= 4096` for the built-in deterministic probe sequence. Rejects empty rows, mismatched widths, duplicate/out-of-range IDs, non-finite/overflowing logits, and negative/non-finite KL.
- `--url` / `--ref-url` evaluate live servers via `POST /v1/internal/teacher_force` (`http://` only).
- Emits JSON with `estimator` (`"topk_truncated_kl_approx"`), `fallback_policy`, `missing_support_count`, `missing_support_rows`, `ref_support_entries`, `mean_kl`, `peak_kl`, `p95_kl`, `p99_kl`, `top1_match_rate`, `tokens_compared`.

### `subframe capabilities` — Print merged ISA, device, model, and core capabilities JSON
```sh
subframe capabilities [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>] [--device <idx>]
```
- Emits both raw bitmasks and decoded flag-name arrays (`isa.feature_flag_names`, `device.runtime_flag_names`, `model.state_flag_names`, `model.core_cap_flag_names`) plus model memory footprint fields (`weights_bytes`, `kv_pool_bytes`, `recurrent_pool_bytes`, `scratch_arena_bytes`). Matches `GET /v1/capabilities`.

### `subframe inspect` — Inspect a safetensors directory or shard file
```sh
subframe inspect <model-dir|file.safetensors> [--tensors] [--json]
```
- Powered by `rk-weights`, a Rust safetensors header/index reader for CLI inspection; model cores own runtime weight loading inside `core_load_weights`.

### `subframe gate` — Wrapper invoking `python3 -m recipe_testkit gate`
```sh
subframe gate [--testkit-dir <path/to/testkit/src>] [--url <http://host:port>] [--model <name>] \
         [--only <g1,g2>] [--skip <g1,g2>] [--hashes <gates/hashes.json>] [--profile <name>] \
         [--repeats <n>] [--kl-cmd "<cmd>"] [--head '<json>'] [--receipt <path>] [--mock] [--quick]
```
- Auto-discovers `testkit/src` from current directory ancestors or `subframe` binary ancestors.
- **Fail-closed execution**: exits non-zero if `0` gates execute (e.g., all skipped or empty selection) or if any gate explicitly requested via `--only` or `--quick` is skipped due to missing inputs.
- Common forwarded flags: `--only` / `--skip` select gates; `--hashes` unlocks `hashes` and `nondeterminism`; `--repeats` sets concurrency for `nondeterminism`; `--kl-cmd` runs `kl_eval`; `--head` supplies the receipt header JSON required with `--receipt`; `--mock --quick` runs a fast stand-in smoke check. Run `subframe gate --help` for the complete list.

### `subframe info` — Print CLI version, ABI version, default mock backend, and endpoints
```sh
subframe info
```

## 2. `subframe.toml` Manifest Schema

Auto-discovered from `./subframe.toml` unless `--manifest <path>` is passed. Four sections are allowed: `[project]`, `[core]`, `[topology]`, `[serve]`. Unknown sections, unknown keys, or invalid topology invariants fail parsing immediately with line numbers.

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
deterministic = false             # bool: sets SF_CORE_CREATE_FLAG_DETERMINISTIC at core_create
drafter = "none"                  # optional drafter dir, "mock", "none", or ""
spec_mode = "auto"                # "auto" | "off" | "mtp" | "draft"

[topology]                        # Multi-rank TP/PP/EP defaults (CLI flags override; see multi-rank-tp-pp.md)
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

- **Path resolution**: Relative paths in `[core].library`, `[core].model`, `[core].aux_dir`, `[core].spill_dir`, `[core].profile`, and `[core].drafter` are resolved relative to the directory containing `subframe.toml`. Literal sentinel strings (`"mock"`, `"mock/weights"`, `"none"`, `""`) are preserved verbatim.
- **Unified launch validation**: `[core]` and `[topology]` resolve through `CoreLaunchConfig::validate()` across `serve`, `check-abi`, `capabilities`, `bench-decode`, `kl-eval`, `subframe::Server::builder`, and `EngineHandle::reload`.
- **Zero tuning env vars**: SubFrame never reads hidden performance/correctness environment variables. Configure everything through `subframe.toml`, CLI flags, or `hardware/*.toml`.

## 3. Hardware Profiles (`--profile hardware/<name>.toml`)

`subframe serve` and `subframe worker` read scalar keys from `[chip]` (`sku`, `memory_gib`, `unified`), `[memory]` (`floor_gib`), `[nvme]` (`capacity_gib`, `ram_cache_gib`), and optional `[scheduler]` / `[serve]` (`max_batch_size`, `max_context_tokens`, `prefill_chunk_cold`, `prefill_chunk_mixed`, `spec_mode`, `drafter`) to compute `KvBudget` and scheduler defaults. Inline tables in `[comm]` (`env`/`multi_card_env` and `@name` placeholders) are skipped by `rk-cli` (`crates/rk-cli/src/profile.rs`) and remain declarative hardware-transport metadata for external launchers, host scripts, or `recipe_testkit.hardware`. Shipped profiles do not include `[roofline]` sections; run `roofline-probe --write hardware/<name>.toml` on the target machine to record measured ceilings.

## 4. Canonical HTTP/SSE Endpoints

Exposed identically by `subframe serve` and Rust `subframe::Server`:

| Method & Path | Purpose |
| --- | --- |
| `GET /health` | Readiness JSON (`status`, `ready`, `model`, `backend`, `topology`); returns HTTP `200` (`ready: true`) when serving and HTTP `503` (`ready: false`) when the engine is unavailable/poisoned or a distributed rank is lost |
| `GET /metrics` | Prometheus text exposition (`0.0.4`, `rk:` prefix; verified draft counters `rk:speculative_draft_{tokens,accepted,delivered}_total` kept separate from native MTP counters `rk:speculative_mtp_{capacity_tokens,bonus_emitted,bonus_delivered,steps}_total`) |
| `GET /v1/load` | Active running/waiting scheduler & HTTP counts |
| `GET /v1/models` | OpenAI model list (includes `topology` and `capabilities`: `thinking_switch`, `thinking_applicable`, `vision` reflecting the loaded core's `SF_CORE_CAP_VISION_ENCODE`) |
| `GET /v1/capabilities` | Merged ISA, device, model, `topology`, and core capabilities JSON |
| `POST /tokenize` | Tokenize `prompt`, `text`, or `messages` (Hugging Face `tokenizers` + `minijinja` Jinja chat template) |
| `POST /v1/completions` | OpenAI text completions (JSON + SSE streaming, emitting token hashes under `"subframe"`) |
| `POST /v1/chat/completions` | OpenAI chat completions (JSON + SSE streaming, Hugging Face `tokenizers` + `minijinja` templates, tool calls, `"subframe"` token hashes; accepts `image_url` data URIs and bounded `http(s)` URLs when the core advertises `SF_CORE_CAP_VISION_ENCODE`, failing closed with HTTP `400` on text-only cores, unsupported parts such as `input_audio`/`video_url`, or unsupported schema/sampling fields) |
| `POST /v1/internal/teacher_force` | Teacher-forced top-K logits + `row_lse` for `subframe kl-eval --url` |
| `POST /v1/internal/reload` | Hot-reload core/weights/tokenizer (requires `--allow-reload`) |

### Internal Control Endpoint Payloads

- **`POST /v1/internal/reload`** (requires `subframe serve --allow-reload`, else HTTP `403`):
  - Request: `{}` (or `{"model_dir":"path/to/weights","core_path":"./libmy_core.so"}`, both optional). Note: replacing a compiled shared library in-place requires a distinct `core_path` because OS `dlopen` caches by path. In multi-rank mode, a failed worker reload marks the engine unavailable (`GET /health` returns HTTP `503`) rather than falling back to rank-0-only serving.
  - Response (`200 OK`): `{"status":"reloaded","model_id":"my-core","backend":"cpu_mock"}`.
- **`POST /v1/internal/teacher_force`** (requires `SF_CORE_CAP_LOGITS_TOPK`):
  - Request: `{"token_ids":[1,2,3],"mode":"decode","top_k":64}` (`mode`: `"decode"`, `"decode16"`, or `"prefill"`; defaults: `"decode"`, `top_k: 64`).
  - Response (`200 OK`): `{"mode":"decode","top_k":64,"backend":"cpu_mock","model_id":"my-core","rows":[{"top_ids":[...],"top_logits":[...],"row_lse":12.34}]}`.
