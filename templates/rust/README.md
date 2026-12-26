# {{NAME}} (LmFrame Rust `cdylib` Model Core)

Generated with `lmf new {{NAME}} --lang rust`.

## Build & Verify

```sh
cargo build
lmf check-abi             # validates ABI contract via ./lmframe.toml
lmf serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```

For real throughput measurements (`lmf bench-decode`), compile with `cargo build --release` and point `[core].library` in `lmframe.toml` (or `--core`) at `./target/release/lib{{LIB_NAME}}.{so,dylib}`.
