# Model Core Template (`recipe_core.h` v1)

Minimal C11 starter template for building a bespoke CUDA, HIP, Metal, or CPU model core that plugs into the `recipe-kit` Rust shell via `rk_core_export_v1`.

## Layout

- `src/core.c`: implements the 18 required `RkCoreVtableV1` entrypoints with optional drafter and vision hooks left `NULL`.
- `Makefile`: builds `libmodel_core.so` (or `.dylib` on macOS) strictly against `../../include/recipe_core.h` with `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wpadded`.

## Build

```sh
make
```

## Adapting for a Real Backend

1. Populate `probe_caps` with your backend's `RkIsaCaps` (`arch_id`, `arch_variant`, `wave_size`, `feature_flags`) and `RkDeviceCaps`.
2. Allocate scratch arenas and KV/recurrent slot pools once during `core_create` / `core_load_weights` so hot-path `step()` executes with zero heap allocations.
3. Implement `slot_clone_cow`, `slot_commit_batch`, and optional `draft_*` / `vision_*` hooks as advertised in `RkModelDesc.core_cap_flags`.
