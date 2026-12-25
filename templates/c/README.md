# {{NAME}} (LmFrame C11 Model Core)

Generated with `lmf new {{NAME}} --lang c --backend {{BACKEND}}`.

## Build & Verify

```sh
make                      # default BACKEND={{BACKEND}}
make BACKEND=cuda         # CUDA backend mode
lmf check-abi             # validates ABI contract via ./lmframe.toml
lmf serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```
