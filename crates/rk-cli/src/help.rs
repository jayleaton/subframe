//! Help text for `lmf` and all 9 subcommands.

pub(crate) fn usage() -> String {
    [
        "LmFrame CLI (`lmf`)",
        "",
        "Usage: lmf <subcommand> [options]",
        "",
        "Subcommands:",
        "  new            Scaffold a new C, C++, Rust, or Zig model core with lmframe.toml",
        "  check-abi      Validate a model core against include/lmframe_core.h v1",
        "  serve          Boot OpenAI-compatible HTTP/SSE server (reads ./lmframe.toml if present)",
        "  bench-decode   Run in-process decode microbenchmark directly over CoreHandle",
        "  kl-eval        Run Top-and-KLD teacher-forced KL evaluation",
        "  capabilities   Print merged ISA, device, model, and core capabilities JSON",
        "  inspect        Inspect safetensors model directory or shard file",
        "  gate           Run verification gates via `recipe_testkit gate`",
        "  info           Print CLI version, ABI version, mock backend, and endpoints",
        "",
        "Run `lmf <subcommand> --help` for subcommand options.",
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
            "Usage: lmf new <name> [--lang <{langs}>] [--backend <{backends}>] [--dir <path>] [--force]"
        ),
        String::new(),
        "Scaffold a new LmFrame model core with vendored include/lmframe_core.h and lmframe.toml."
            .to_string(),
        String::new(),
        "Options:".to_string(),
        format!(
            "  -l, --lang <lang>        Core language: {} (default: {})",
            langs_csv.join(", "),
            langs_csv[0]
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
        "Usage: lmf check-abi [--core <path|mock>] [--model <dir>] [--device <idx>] [--manifest <lmframe.toml>] [--json]",
        "",
        "Validate a static or dynamic core against include/lmframe_core.h v1.0 (4-slot probe instance).",
        "",
        "Options:",
        "  --core <path|mock>       Core shared library path or `mock` (default: manifest or mock)",
        "  --model <dir>            Model weights directory (default: manifest or mock/weights)",
        "  --device <idx>           Device index (default: manifest or 0)",
        "  --manifest <path>        Explicit lmframe.toml path (auto-discovers ./lmframe.toml)",
        "  --json                   Emit structured JSON report",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn serve_help() -> String {
    [
        "Usage: lmf serve [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>]",
        "                 [--model-name <name>] [--profile <hardware.toml>]",
        "                 [--drafter <path|mock|none>] [--spec-mode <auto|off|mtp|draft>]",
        "                 [--host <addr>] [--port <port>] [--allow-reload]",
        "                 [--max-batch-size <n>] [--max-context-tokens <n>] [--device <idx>]",
        "",
        "Boot the OpenAI-compatible HTTP/SSE serving shell.",
        "",
        "Options:",
        "  --manifest <path>        Explicit lmframe.toml path (auto-discovers ./lmframe.toml)",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --aux-dir <dir>          Optional auxiliary weights/assets directory",
        "  --spill-dir <dir>        Optional KV spill directory",
        "  --core-options-json <s>  Optional core-specific JSON options string",
        "  --model-name <name>      Override served /v1/models ID",
        "  --profile <path>         Hardware profile TOML (hardware/*.toml)",
        "  --drafter <path|mock|none>  External drafter weights dir, `mock`, or `none`",
        "  --spec-mode <mode>       Speculation mode: auto (default), off, mtp, draft",
        "  --host <addr>            Bind address (default: 127.0.0.1)",
        "  --port <port>            Bind port (default: 8080)",
        "  --allow-reload           Enable POST /v1/internal/reload",
        "  --max-batch-size <n>     Max concurrent batch slots (default: 16)",
        "  --max-context-tokens <n> Max prompt + completion tokens (default: 49152)",
        "  --device <idx>           Device index (default: 0)",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn bench_decode_help() -> String {
    [
        "Usage: lmf bench-decode [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>]",
        "                        [--batch-size <n>] [--prompt-tokens <n>] [--steps <n>]",
        "                        [--warmup <n>] [--profile] [--device <idx>] [--json]",
        "",
        "Run an in-process decode microbenchmark directly over CoreHandle.",
        "",
        "Options:",
        "  --manifest <path>        Explicit lmframe.toml path",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --batch-size <n>         Batch size (default: 1)",
        "  --prompt-tokens <n>      Prompt length before decode (default: 64)",
        "  --steps <n>              Measured decode steps (default: 64)",
        "  --warmup <n>             Warmup decode steps (default: 8)",
        "  --profile                Capture per-phase timings (LMF_STEP_FLAG_CAPTURE_PHASE)",
        "  --device <idx>           Device index (default: 0)",
        "  --json                   Emit JSON report",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn kl_eval_help() -> String {
    [
        "Usage: lmf kl-eval [--manifest <lmframe.toml>] [--core <path|mock>] [--ref-core <path|mock>]",
        "                   [--url <http://host:port>] [--ref-url <http://host:port>]",
        "                   [--mode <decode|decode16|prefill>] [--tokens <n>] [--top-k <k>]",
        "                   [--device <idx>] [--model <dir>] [--out <path>]",
        "",
        "Run exact float64 Top-and-KLD teacher-forced KL evaluation (requires LMF_CORE_CAP_LOGITS_TOPK).",
        "",
        "Options:",
        "  --manifest <path>        Explicit lmframe.toml path",
        "  --core <path|mock>       Candidate core library path or `mock`",
        "  --ref-core <path|mock>   Reference core library path or `mock` (default: mock)",
        "  --url <http://...>       Evaluate a live candidate server via /v1/internal/teacher_force",
        "  --ref-url <http://...>   Evaluate a live reference server via /v1/internal/teacher_force",
        "  --mode <mode>            Evaluation mode: decode16 (default), decode, prefill",
        "  --tokens <n>             Number of canonical tokens to compare (default: 256)",
        "  --top-k <k>              Top-K logits per row (default: 64)",
        "  --device <idx>           Device index (default: 0)",
        "  --model <dir>            Model weights directory",
        "  --out <path>             Write JSON metrics to file",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn capabilities_help() -> String {
    [
        "Usage: lmf capabilities [--manifest <lmframe.toml>] [--core <path|mock>] [--model <dir>] [--device <idx>]",
        "",
        "Print merged ISA, device, model, and core capabilities JSON.",
        "",
        "Options:",
        "  --manifest <path>        Explicit lmframe.toml path",
        "  --core <path|mock>       Core shared library path or `mock`",
        "  --model <dir>            Model weights directory",
        "  --device <idx>           Device index (default: 0)",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}

pub(crate) fn inspect_help() -> String {
    [
        "Usage: lmf inspect <model-dir|file.safetensors> [--tensors] [--json]",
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
        "Usage: lmf gate [--testkit-dir <path/to/testkit/src>] [recipe_testkit gate options...]",
        "",
        "LmFrame wrapper around `python3 -m recipe_testkit gate` (auto-discovers testkit/src).",
        "Wrapper options:",
        "  --testkit-dir <path>     Explicit path to testkit/src containing recipe_testkit",
    ]
    .join("\n")
}

pub(crate) fn info_help() -> String {
    [
        "Usage: lmf info",
        "",
        "Print LmFrame CLI version, ABI version, default mock backend, and canonical HTTP endpoints.",
        "",
        "Options:",
        "  -h, --help               Print this help and exit 0",
    ]
    .join("\n")
}
