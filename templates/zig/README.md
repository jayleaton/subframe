# {{NAME}} (LmFrame Zig 0.17 Model Core)

Generated with `lmf new {{NAME}} --lang zig`.

## Build & Verify

```sh
zig build
lmf check-abi             # validates ABI contract via ./lmframe.toml
lmf serve                 # serves OpenAI-compatible HTTP/SSE on :8080

# Before running `lmf bench-decode` on real kernels, build optimized:
zig build -Doptimize=ReleaseFast
lmf bench-decode --steps 64 --warmup 8 --profile --json
```
