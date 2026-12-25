# {{NAME}} (LmFrame C++17 Model Core)

Generated with `lmf new {{NAME}} --lang cpp --backend {{BACKEND}}`.

## Build & Verify

```sh
make                      # default BACKEND={{BACKEND}}
make BACKEND=cuda         # CUDA backend mode
make BACKEND=hip          # HIP backend mode
make BACKEND=metal        # Metal backend mode
lmf check-abi             # validates ABI contract via ./lmframe.toml
lmf serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```
