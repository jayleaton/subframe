//! Help text for `subframe` and all 11 subcommands.

pub(crate) fn usage() -> String {
    [
        "SubFrame CLI (`subframe`)",
        "",
        "Usage: subframe <subcommand> [options]",
        "",
        "Subcommands:",
        "  new            Scaffold a new Rust, C, C++, or Zig model core with subframe.toml",
        "  check-abi      Validate a model core against include/subframe_core.h v1",
        "  serve          Boot OpenAI-compatible HTTP/SSE server (reads ./subframe.toml if present)",
        "  worker         Run headless multi-rank follower (ranks 1..world_size-1) for TP/PP/EP",
        "  bench          Run default served speed/comparison benchmark via BetterBench (`recipe_testkit bench`)",
        "  bench-decode   Run in-process decode microbenchmark directly over CoreHandle",
        "  kl-eval        Run Top-and-KLD teacher-forced KL evaluation",
        "  capabilities   Print merged ISA, device, model, and core capabilities JSON",
        "  inspect        Inspect safetensors model directory or shard file",
        "  gate           Run verification gates via `recipe_testkit gate`",
        "  info           Print CLI version, ABI version, mock backend, and endpoints",
        "",
        "Run `subframe <subcommand> --help` for subcommand options.",
    ]
    .join("\n")
}

pub(crate) fn new_help() -> String {
    let langs = crate::new_cmd::lang_choices_pipe();
    let backends = crate::new_cmd::backend_choices_pipe();
    let restrictions = crate::new_cmd::backend_restrictions_note();
    let langs_csv: Vec<&str> = crate::new_cmd::LANG_SPECS
        .iter()
        .map(|s| s.canonical)
        .collect();
    let backends_csv = crate::new_cmd::ALL_BACKENDS.join(", ");
    [
        format!(
            "Usage: subframe new <name> [--lang <{langs}>] [--backend <{backends}>] [--dir <path>] [--force]"
        ),
        String::new(),
        "Scaffold a new SubFrame model core with vendored include/subframe_core.h and subframe.toml."
            .to_string(),
        String::new(),
        "Options:".to_string(),
        format!(
            "  -l, --lang <lang>        Core language: {} (default: {})",
            langs_csv.join(", "),
            crate::new_cmd::DEFAULT_LANG.as_str()
        ),
        format!(
            "  -b, --backend <backend>  Target backend: {backends_csv} (default: cpu){restrictions}"
        ),
        "  -o, --dir <path>         Output directory (default: ./<name>)".to_string(),
        "      --force              Overwrite an existing target directory".to_string(),
        "  -h, --help               Print this help and exit 0".to_string(),
    ]
    .join("\n")
}

pub(crate) fn check_abi_help() -> String {
    [
        "Usage: subframe check-abi [--core <path|mock>] [--model <dir>] [--device <idx>] [--manifest <subframe.toml>] [--json]",
        "",
        "Validate a static or dynamic core against include/subframe_core.h v1.0 (4-slot probe instance).",
        "",
        "Options:",
        "  --core <path|mock>       Core shared library path or `mock` (default: manifest or mock)",
        "  --model <dir>            Model weights directory (default: manifest or mock/weights)",
        "  --device <idx>           Device index (default: manifest or 0)",
        "  --deterministic          Request deterministic load-time execution (SF_CORE_CREATE_FLAG_DETERMINISTIC)",
        "  --manifest <path>        Explicit subframe.toml path (auto-discovers ./subframe.toml)",
        "  --json                   Emit structured JSON report",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn serve_help() -> String {
    [
        "Usage: subframe serve [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>]",
        "                      [--tokenizer <path>] [--think-tags <open,close|none>]",
        "                      [--reasoning-open <str> --reasoning-close <str>]",
        "                      [--model-name <name>] [--profile <hardware.toml>]",
        "                      [--drafter <path|mock|none>] [--spec-mode <auto|off|mtp|draft>]",
        "                      [--host <addr>] [--port <port>] [--allow-reload] [--allow-teacher-force]",
        "                      [--reload-allowed-dir <dir>] [--max-batch-size <n>]",
        "                      [--max-pending-requests <n>] [--max-context-tokens <n>]",
        "                      [--prefill-chunk-cold <n>] [--burst-coalesce-ms <n>] [--device <idx>]",
        "",
        "Boot the OpenAI-compatible HTTP/SSE serving shell.",
        "",
        "Options:",
        "  --manifest <path>        Explicit subframe.toml path (auto-discovers ./subframe.toml)",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --tokenizer <path>       Explicit tokenizer directory or tokenizer.json file path",
        "  --think-tags <open,close|none>  Override reasoning tags (e.g. `<think>,</think>` or `none`)",
        "  --reasoning-open <str>   Explicit reasoning opening delimiter (exact string; pair with --reasoning-close)",
        "  --reasoning-close <str>  Explicit reasoning closing delimiter (exact string; pair with --reasoning-open)",
        "  --aux-dir <dir>          Optional auxiliary weights/assets directory",
        "  --spill-dir <dir>        Optional KV spill directory",
        "  --core-options-json <s>  Optional core-specific JSON options string",
        "  --model-name <name>      Override served /v1/models ID",
        "  --profile <path>         Hardware profile TOML (hardware/*.toml)",
        "  --drafter <path|mock|none>  External drafter weights dir, `mock`, or `none` (forwarded to --aux-dir under --spec-mode mtp when --aux-dir is unset)",
        "  --spec-mode <mode>       Speculation mode: auto (default), off, mtp, draft",
        "  --host <addr>            Bind address (default: 127.0.0.1)",
        "  --port <port>            Bind port (default: 8080)",
        "  --allow-reload           Enable POST /v1/internal/reload (single-rank only)",
        "  --allow-teacher-force    Enable POST /v1/internal/teacher_force on non-loopback binds",
        "  --reload-allowed-dir <d> Permit /v1/internal/reload paths under directory <d> (repeatable)",
        "  --max-batch-size <n>     Max concurrent batch slots (default: 16)",
        "  --max-pending-requests <n> Max queued waiting requests before HTTP 429 (default: max(batch*8, 256))",
        "  --max-context-tokens <n> Max prompt + completion tokens (default: 49152)",
        "  --prefill-chunk-cold <n> Cold prefill chunk size in tokens (overrides manifest/profile/default 8192)",
        "  --prefill-chunk-mixed <n> Mixed prefill/decode chunk size in tokens (overrides manifest/profile/default 1024)",
        "  --no-prefix-cache        Disable KV prefix cache reuse across requests",
        "  --dp <n>                 Launch N data-parallel replicas behind a least-inflight HTTP/SSE router (default: 1)",
        "  --burst-coalesce-ms <n>  Idle-wakeup burst prefill coalescing cap in ms (default: 4; 0 disables)",
        "  --device <idx>           Device index (default: 0)",
        "  --deterministic          Request deterministic load-time execution (SF_CORE_CREATE_FLAG_DETERMINISTIC)",
        "  --tp <n>                 Tensor-parallel degree (default: 1)",
        "  --pp <n>                 Pipeline-parallel stages (default: 1)",
        "  --ep <n>                 Expert-parallel degree (default: 1)",
        "  --rank <r>               Global rank (must be 0 for `serve`)",
        "  --devices <d0,d1,...>    Comma-separated device indices for all ranks",
        "  --comm-transport <kind>  pcie_p2p (default when world>1), nvlink, ipc, roce, roce_multi, roce_relay",
        "  --rendezvous <host:port> Control-plane rendezvous bind address (default: 127.0.0.1:0)",
        "  --rendezvous-token <s>   Shared secret authenticating rendezvous Handshake (required on non-loopback)",
        "  --external-workers       Wait for externally launched `subframe worker` ranks instead of auto-spawning",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn worker_help() -> String {
    [
        "Usage: subframe worker --tp <n> [--pp <n>] [--ep <n>] --rank <r> --rendezvous <host:port>",
        "                       [--core <path|mock>] [--model <dir>] [--device <idx>] [options]",
        "",
        "Run a headless multi-rank follower (ranks 1..world_size-1) driven by Rank 0 in lockstep.",
        "",
        "Options:",
        "  --manifest <path>        Explicit subframe.toml path (auto-discovers ./subframe.toml)",
        "  --no-manifest            Disable automatic ./subframe.toml discovery",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --aux-dir <dir>          Optional auxiliary weights/assets directory",
        "  --spill-dir <dir>        Optional KV spill directory",
        "  --core-options-json <s>  Optional core-specific JSON options string",
        "  --profile <path>         Hardware profile TOML (hardware/*.toml)",
        "  --drafter <path|mock|none>  External drafter weights dir, `mock`, or `none` (forwarded to --aux-dir under --spec-mode mtp when --aux-dir is unset)",
        "  --spec-mode <mode>       Speculation mode: auto (default), off, mtp, draft",
        "  --max-batch-size <n>     Max concurrent batch slots (default: 16)",
        "  --max-context-tokens <n> Max prompt + completion tokens (default: 49152)",
        "  --device <idx>           Local device index for this rank",
        "  --deterministic          Request deterministic load-time execution (SF_CORE_CREATE_FLAG_DETERMINISTIC)",
        "  --tp <n>                 Tensor-parallel degree (default: 1)",
        "  --pp <n>                 Pipeline-parallel stages (default: 1)",
        "  --ep <n>                 Expert-parallel degree (default: 1)",
        "  --rank <r>               Global rank (required: 1..world_size-1)",
        "  --devices <d0,d1,...>    Optional full device list indexed by --rank",
        "  --comm-transport <kind>  pcie_p2p (default), nvlink, ipc, roce, roce_multi, roce_relay",
        "  --rendezvous <host:port> Coordinator control-plane rendezvous address (required)",
        "  --rendezvous-token <s>   Shared secret matching coordinator `--rendezvous-token`",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn bench_decode_help() -> String {
    [
        "Usage: subframe bench-decode [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>]",
        "                             [--mode <decode|prefill|verify|mtp>] [--drafter <path|mock|none>]",
        "                             [--aux-dir <dir>] [--verify-width <k>] [--prefill-lengths <l0,l1,...>]",
        "                             [--prefill-chunk <n>] [--batch-size <n>] [--prompt-tokens <n>]",
        "                             [--steps <n>] [--warmup <n>] [--profile] [--device <idx>] [--json]",
        "",
        "Run an in-process decode, prefill, speculative verify, or MTP microbenchmark directly over CoreHandle.",
        "",
        "Options:",
        "  --manifest <path>        Explicit subframe.toml path",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --mode <mode>            Benchmark mode: decode (default), prefill, verify, or mtp",
        "  --drafter <path|mock|none> External drafter directory for `--mode verify`",
        "  --aux-dir <dir>          Optional auxiliary weights/assets directory (e.g. MTP heads)",
        "  --verify-width <k>       Draft width per verify step under `--mode verify`",
        "  --prefill-lengths <csv>  Comma-separated prompt lengths for `--mode prefill` (e.g. 512,2048,8192)",
        "  --prefill-chunk <n>      Prefill chunk size in tokens (default: 8192)",
        "  --batch-size <n>         Batch size (default: 1)",
        "  --prompt-tokens <n>      Prompt length before decode (default: 64)",
        "  --steps <n>              Measured steps/iterations (default: 64; 5 for prefill)",
        "  --warmup <n>             Warmup steps/iterations (default: 8; 1 for prefill)",
        "  --profile                Capture per-phase timings (SF_STEP_FLAG_CAPTURE_PHASE)",
        "  --device <idx>           Device index (default: 0)",
        "  --deterministic          Request deterministic load-time execution (SF_CORE_CREATE_FLAG_DETERMINISTIC)",
        "  --tp <n>                 Tensor-parallel degree (default: 1)",
        "  --pp <n>                 Pipeline-parallel stages (default: 1)",
        "  --ep <n>                 Expert-parallel degree (default: 1)",
        "  --devices <d0,d1,...>    Comma-separated device indices for all ranks",
        "  --comm-transport <kind>  pcie_p2p (default when world>1), nvlink, ipc, roce, roce_multi, roce_relay",
        "  --rendezvous <host:port> Control-plane rendezvous bind address",
        "  --rendezvous-token <s>   Shared secret authenticating rendezvous Handshake (required on non-loopback)",
        "  --external-workers       Wait for externally launched `subframe worker` ranks",
        "  --verify-kl-receipt <p>  Verify artifact/flag digests and traced regime against a release KL receipt",
        "  --json                   Emit JSON report (`benchmark_kind: in_process_microbenchmark`)",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn kl_eval_help() -> String {
    [
        "Usage: subframe kl-eval [--manifest <subframe.toml>] [--core <path>] [--url <http://host:port>]",
        "                        (--ref-logits <path> | --ref-core <path> | --ref-url <http://...> --ref-model <id>)",
        "                        [--mode <decode|prefill|batched_decode|verify|mtp> | --regimes <csv> | --release-matrix]",
        "                        [--tokens <n>] [--tokens-file <path> | --prompt-file <path>] [--tokenizer <path>]",
        "                        [--chunk-size <n>] [--batch-size <n>] [--eval-tail <n>] [--top-k <k>]",
        "                        [--seed <u64>] [--max-mean-kl <f>] [--max-peak-kl <f>] [--max-tail-kl <f>]",
        "                        [--min-top1-rate <f>] [--min-scored-positions <n>] [--allow-self-reference]",
        "                        [--device <idx>] [--model <dir>] [--ref-model <dir>] [--out <path>] [--json]",
        "",
        "Run fail-closed float64 Top-and-KLD teacher-forced KL evaluation with independent reference provenance",
        "and multi-regime dispatch coverage (requires SF_CORE_CAP_LOGITS_TOPK).",
        "",
        "Options:",
        "  --manifest <path>        Explicit subframe.toml path",
        "  --core <path|mock>       Candidate core library path (`mock` requires --allow-self-reference)",
        "  --ref-logits <path>      Independent reference top-K logits JSON artifact (with provenance & token_ids)",
        "  --ref-core <path>        Independent reference core library path (distinct binary SHA-256)",
        "  --url <http://...>       Evaluate a live candidate server via /v1/internal/teacher_force",
        "  --ref-url <http://...>   Evaluate a live independent reference server (requires --ref-model)",
        "  --allow-self-reference   Explicit opt-in for mock/self-consistency diagnostics (`SELF_CONSISTENCY_ONLY`)",
        "  --mode <mode>            Single regime: decode, prefill, batched_decode, verify/verify16, mtp (`decode16` removed)",
        "  --regimes <csv>          Multi-regime list (e.g. decode,prefill:7,prefill:8,prefill:9,prefill:256,batched_decode:4,verify:16,mtp)",
        "  --release-matrix         Run capability-derived release matrix (>=256 scored tokens per regime after warmup)",
        "  --tokens <n>             Number of canonical tokens (default: 256; 272 in --release-matrix)",
        "  --tokens-file <path>     JSON array or `{tokens|token_ids:[...]}` input token file",
        "  --prompt-file <path>     UTF-8 text file tokenized via model dir or `--tokenizer`",
        "  --tokenizer <path>       Tokenizer dir or tokenizer.json file for `--prompt-file`",
        "  --chunk-size <n>         Rows per prefill chunk (default: 64) or verify block width (default: 16)",
        "  --batch-size <n>         Concurrent slots for batched_decode / mtp (alias: --slots)",
        "  --eval-tail <n>          Warm up prefix without logits and evaluate only the final <n> tokens",
        "  --top-k <k>              Top-K logits per row (default: 64)",
        "  --seed <u64>             PRNG seed for canonical token sequence",
        "  --max-mean-kl <f>        Mean KL ceiling per regime (default: 0.05)",
        "  --max-p99-kl <f>         P99 KL ceiling per regime (default: 0.25)",
        "  --max-peak-kl <f>        Peak KL ceiling per regime (default: 0.50)",
        "  --max-tail-kl <f>        Peak tail KL ceiling per regime (default: 0.50)",
        "  --min-top1-rate <f>      Minimum top-1 match rate per regime (default: 0.85; 0.96 in --release-matrix)",
        "  --min-scored-positions <n> Minimum scored positions per regime (floor 256 in --release-matrix)",
        "  --precision-matrix <p>   Optional JSON file of per-op/per-regime precision audit rows",
        "  --device <idx>           Device index (default: 0)",
        "  --deterministic          Request deterministic load-time execution (SF_CORE_CREATE_FLAG_DETERMINISTIC)",
        "  --tp <n>                 Tensor-parallel degree for candidate core (default: 1)",
        "  --pp <n>                 Pipeline-parallel stages for candidate core (default: 1)",
        "  --ep <n>                 Expert-parallel degree for candidate core (default: 1)",
        "  --devices <d0,d1,...>    Comma-separated device indices for multi-rank candidate core",
        "  --model <dir>            Candidate model weights directory",
        "  --ref-model <dir>        Reference model ID / weights directory (required with --ref-url)",
        "  --out <path>             Write JSON receipt to file (written even on failure)",
        "  --json                   Accepted as a no-op (output is always JSON)",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn capabilities_help() -> String {
    [
        "Usage: subframe capabilities [--manifest <subframe.toml>] [--core <path|mock>] [--model <dir>] [--device <idx>] [--json]",
        "",
        "Print merged ISA, device, model, and core capabilities JSON.",
        "",
        "Options:",
        "  --manifest <path>        Explicit subframe.toml path",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --device <idx>           Device index (default: 0)",
        "  --json                   Accepted as a no-op (output is always JSON)",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn inspect_help() -> String {
    [
        "Usage: subframe inspect <model-dir|file.safetensors> [--tensors] [--json]",
        "",
        "Inspect a safetensors model directory or shard file.",
        "",
        "Options:",
        "  --tensors                Include per-tensor dtype, shape, byte length, and shard",
        "  --json                   Emit structured JSON output",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn gate_wrapper_header() -> String {
    [
        "Usage: subframe gate [--testkit-dir <path/to/testkit/src>] [--release-candidate] [--kl-receipt <path>] [recipe_testkit gate options...]",
        "",
        "SubFrame wrapper around `python3 -m recipe_testkit gate` (auto-discovers testkit/src).",
        "Wrapper options:",
        "  --testkit-dir <path>     Explicit path to testkit/src containing recipe_testkit",
        "  --release-candidate      Fail-closed RC mode: forbids --mock/--quick/skipping kl_eval and requires independent-ref KL",
        "  --kl-receipt <path>      Pre-generated release-eligible multi-regime `subframe kl-eval` JSON receipt",
    ]
    .join("\n")
}

pub(crate) fn bench_wrapper_header() -> String {
    [
        "Usage: subframe bench [--testkit-dir <path/to/testkit/src>] [recipe_testkit bench options...]",
        "",
        "SubFrame default served speed and head-to-head comparison wrapper around `python3 -m recipe_testkit bench`.",
        "BetterBench is the required default unbiased benchmark (custom/ad-hoc benchmarks are rejected unless explicitly approved).",
        "Wrapper options:",
        "  --testkit-dir <path>     Explicit path to testkit/src containing recipe_testkit",
    ]
    .join("\n")
}

pub(crate) fn info_help() -> String {
    [
        "Usage: subframe info",
        "",
        "Print SubFrame CLI version, ABI version, default mock backend, and canonical HTTP endpoints.",
        "",
        "Options:",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}
