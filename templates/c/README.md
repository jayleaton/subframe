# {{NAME}} (SubFrame C11 Model Core)

Generated with `subframe new {{NAME}} --lang c --backend {{BACKEND}}`.

## Build & Verify

```sh
make                      # default BACKEND={{BACKEND}}
make BACKEND=cuda         # CUDA backend mode
subframe check-abi             # validates ABI contract via ./subframe.toml
subframe serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```
