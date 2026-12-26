# {{NAME}} (SubFrame C++17 Model Core)

Generated with `subframe new {{NAME}} --lang cpp --backend {{BACKEND}}`.

## Build & Verify

```sh
make                      # default BACKEND={{BACKEND}} (CPU-only starter build)
make BACKEND=cuda         # CUDA starter mode (add src/*.cu or CUDA_REAL=1 for nvcc)
make BACKEND=hip          # HIP starter mode (add src/*.hip or HIP_REAL=1 for hipcc)
make BACKEND=metal        # Metal starter mode (add src/*.mm or METAL_REAL=1 for ObjC++ + Metal)
subframe check-abi             # validates ABI contract via ./subframe.toml
subframe serve                 # serves OpenAI-compatible HTTP/SSE on :8080
```

When building Metal cores on macOS hosts without Xcode's offline `xcrun metal` compiler, compile embedded MSL kernels at startup with `[device newLibraryWithSource:options:error:]`.
