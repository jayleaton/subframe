# {{NAME}} (SubFrame Zig 0.17 Model Core)

Generated with `subframe new {{NAME}} --lang zig`.

## Build & Verify

```sh
zig build
subframe check-abi             # validates ABI contract via ./subframe.toml
subframe serve                 # serves OpenAI-compatible HTTP/SSE on :8080

# Before running `subframe bench-decode` on real kernels, build optimized:
zig build -Doptimize=ReleaseFast
subframe bench-decode --steps 64 --warmup 8 --profile --json
```
