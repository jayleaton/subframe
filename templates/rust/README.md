# {{NAME}} (SubFrame Rust `cdylib` Model Core)

Generated with `subframe new {{NAME}} --lang rust`.

## Build & Verify

```sh
cargo build
subframe check-abi             # validates ABI contract via ./subframe.toml
subframe serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```

For real throughput measurements (`subframe bench-decode`), compile with `cargo build --release` and point `[core].library` in `subframe.toml` (or `--core`) at `./target/release/lib{{LIB_NAME}}.{so,dylib}`.
