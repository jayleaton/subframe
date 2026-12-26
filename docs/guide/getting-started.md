# Getting Started with SubFrame

This walkthrough takes you from a fresh checkout to building, validating, benchmarking, and serving your own model core over OpenAI-compatible HTTP/SSE in under 5 minutes.

## Prerequisites

- **Rust toolchain** (`cargo` / `rustc`) to build the `subframe` CLI and serving shell.
- **Native compiler for your core language**:
  - C11 (`cc`) or C++17 (`c++`)
  - Rust (`cargo`)
  - Zig (`zig`, for `--lang zig`)
- **Python 3.11+** (optional, required for `subframe gate` and `recipe_testkit`).

## 1. Build the `subframe` CLI

From the repository root:

```sh
cargo build --bin subframe
./target/debug/subframe info
```

`subframe info` prints the CLI version, ABI version (`abi v1.0`), built-in mock backend, and all 10 canonical HTTP endpoints. Add `./target/debug` to your `PATH` (or invoke it by path) for the commands below.

## 2. Scaffold a Starter Core (`subframe new`)

Pick your language (`c`, `cpp`, `rust`, or `zig`) and target backend (`cpu`, `cuda`, `hip`, or `metal`; note `--lang c` supports `cpu` and `cuda`):

```sh
./target/debug/subframe new my-core --lang c --backend cpu
cd my-core
```

`subframe new` generates a self-contained project:
- `include/subframe_core.h` — vendored copy of the zero-dependency C11 ABI `v1.0-candidate` (`0.x` pre-freeze) header.
- `subframe.toml` — project manifest discovered automatically by `subframe check-abi`, `subframe serve`, `subframe bench-decode`, `subframe kl-eval`, and `subframe capabilities`.
- `src/core.c` + `Makefile` (or `src/core.cpp`, `Cargo.toml` + `src/lib.rs` + `src/abi.rs`, or `build.zig` + `src/core.zig`).

## 3. Compile & Validate the ABI (`subframe check-abi`)

Compile using your language's native toolchain and run `subframe check-abi`:

```sh
# C / C++:
make
# Rust: cargo build
# Zig:  zig build

../target/debug/subframe check-abi
```

You should see:

```text
abi v1.0: ok (core=./libmy_core.so, backend=cpu_mock, model=my-core, vocab=32000, slots=4)
```

`subframe check-abi` exercises `probe_caps`, `core_create`, `core_load_weights`, `core_describe`, `core_capabilities_json`, slot allocation/stats, `PREFILL`, `DECODE`, `slot_snapshot`/`slot_rollback`, `VERIFY_REPLAY` + `slot_commit_batch`, explicit `SF_ERR_UNSUPPORTED` rejection of unadvertised optional flags, and zero-leak `slot_free`.

Pass `--json` for structured output, or run `subframe capabilities` to inspect the full merged ISA, device, model, and core capability JSON.

## 4. Microbenchmark In-Process Decode (`subframe bench-decode`)

Measure decode throughput and host overhead directly over `CoreHandle` with zero HTTP layer involved (for real kernels, build in release mode first: `zig build -Doptimize=ReleaseFast` for Zig, or `cargo build --release` with `--core target/release/lib<name>.so` for Rust):

```sh
../target/debug/subframe bench-decode --steps 64 --warmup 8 --profile
```

Add `--json` to capture machine-readable latency percentiles (`host_overhead_p50_us`, `host_overhead_p99_us`) and per-phase means (`phase_mean_us`).

## 5. Serve OpenAI-Compatible HTTP/SSE (`subframe serve`)

Start the server using your `./subframe.toml`:

```sh
../target/debug/subframe serve --port 8080
```

In a second terminal, query the live endpoints:

```sh
# Readiness check
curl -s http://127.0.0.1:8080/health

# Merged hardware + core capabilities
curl -s http://127.0.0.1:8080/v1/capabilities

# Non-streaming chat completion
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-core",
    "messages": [{"role": "user", "content": "Hello SubFrame"}],
    "max_tokens": 16,
    "temperature": 0.0,
    "stream": false
  }'

# Streaming SSE chat completion (ends with `data: [DONE]`)
curl -N -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "my-core",
    "messages": [{"role": "user", "content": "Stream a few tokens"}],
    "max_tokens": 16,
    "temperature": 0.0,
    "stream": true
  }'
```

## Next Steps

- Implement real weights and kernels: [Writing a Custom Model Core](writing-a-core.md)
- Embed SubFrame inside a Rust application: [Rust Library-Mode Embedding](rust-embedding.md)
- Opt into CUDA/HIP/Metal/common helpers: [Adopting Opt-In Primitives](primitives.md)
- Run correctness gates, KL evaluation, and benchmarks: [Verification & Benchmarking](verification-and-benchmarking.md)
