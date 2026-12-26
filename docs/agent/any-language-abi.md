# Any-Language C11 ABI Specification (1-Page Reference)

Any language that can compile a native shared library (`.so` on Linux, `.dylib` on macOS) with C calling convention can implement a SubFrame model core behind [`include/subframe_core.h`](../../include/subframe_core.h) (`v1.0-candidate`, `0.x` pre-freeze) — no Rust required.

> **CI coverage:** **C, C++, Rust, and Zig** are the four CI-verified starter templates (`make templates-check`). The Go, Swift, Mojo, and Python/Cython checklists below describe how to target the same C11 ABI from those ecosystems and are **not tested in CI**.

## 1. Minimum Contract (What Your Binary Must Export)

1. Export one unmangled C symbol:
   ```c
   const SfCoreVtableV1 *sf_core_export_v1(void);
   ```
2. Populate a static `SfCoreVtableV1` (`216` bytes on 64-bit) with:
   - `struct_size = 216`, `abi_version = 0x00010000` (`SF_ABI_VERSION`).
   - All **18 required function pointers** non-NULL (`probe_caps`, `core_create`, `core_load_weights`, `core_describe`, `core_capabilities_json`, `core_destroy`, `core_last_error`, `slot_alloc`, `slot_free`, `slot_reset`, `slot_clone_cow`, `slot_snapshot`, `slot_commit_batch`, `slot_rollback`, `slot_spill`, `slot_restore`, `slot_stats`, `step`).
   - Optional `draft_*` (6 pointers) and `vision_*` (2 pointers) set to **all NULL** or **all non-NULL**.
3. Follow the 5 runtime invariants:
   - Validate `struct_size` and `(abi_version >> 16) == 1` on inputs; set both on outputs.
   - `core_last_error(core)` never returns `NULL` (return `""` when clear; thread-local when `core == NULL`).
   - `core_capabilities_json()` writes a valid JSON object, sets `*out_len`, and returns `SF_ERR_BUFFER_TOO_SMALL` when `buf == NULL || buf_cap < len + 1`.
   - Return `SF_ERR_UNSUPPORTED` (`-6`) when `step()` receives `SF_STEP_FLAG_RETURN_TOPK` or `SF_STEP_FLAG_USE_MTP` without advertising the corresponding `SF_CORE_CAP_*` bit.
   - Never hold references to caller-owned `SfStepInput`/`SfStepOutput` buffers after `step()` returns; never panic/throw across the C ABI boundary.

## 2. Language FFI Checklists (Not Tested in CI)

### Go (`cgo` + `-buildmode=c-shared`)
- Include `#include "subframe_core.h"` in the cgo preamble; keep the static `SfCoreVtableV1` table in a tiny C shim file (`vtable.c`) whose slots call `//export`-annotated Go functions (avoids Go pointer-to-Go-pointer cgo rules).
- Store `SfCore` instances in `runtime/cgo.Handle` (cast handle integer to `uintptr` / opaque `SfCore*`) so GC never moves or collects them; free via `handle.Delete()` in `core_destroy`.
- Keep hot-path `step()` allocation-free by reading `in->token_ids` via `unsafe.Slice` into pre-allocated buffers.
- Build: `CGO_ENABLED=1 go build -buildmode=c-shared -o ./libmy_core.so .`

### Swift (`@_cdecl` + C modulemap)
- Expose `include/subframe_core.h` via a C target (`module.modulemap`) and implement a thin C shim (`vtable.c`) returning `&kVtable`, pointing to `@_cdecl("my_step")` functions.
- Bridge `SfCore*` via `Unmanaged<CoreBox>.passRetained(box).toOpaque()` in `core_create` and `Unmanaged<CoreBox>.fromOpaque(ptr).release()` in `core_destroy`.
- Store error strings in a fixed `[CChar]` buffer inside `CoreBox` (and `pthread_key_t` / thread-local C buffer for `core == NULL`) so `core_last_error` returns a stable `const char *`.
- Build: `swift build -c release` producing a `type: .dynamic` library (`libmy_core.dylib` / `libmy_core.so`).

### Mojo (`@export` / C ABI shim)
- Match the exact 64-bit struct layouts in [abi-contract.md](abi-contract.md) (verify every `sizeof` and `offsetof` at compile time against `include/subframe_core.h`).
- Export `sf_core_export_v1` (or each C callback wired into a 20-line C vtable shim) with `@export(ABI="C")`, returning a pointer to a static `SfCoreVtableV1`.
- Manage `SfCore` via explicit `UnsafePointer` heap allocation in `core_create` and free in `core_destroy`; keep `step()` zero-alloc using pre-allocated arenas/device buffers.
- Build as shared library (`mojo build --emit shared-lib -o ./libmy_core.so src/core.mojo`).

### Python / Cython (`cdef public` or C wrapper)
- Compile a Cython extension (`cython --3str`) or C shim that initializes the Python interpreter (if embedded) once in `core_create` and exports `sf_core_export_v1`.
- **Important**: acquire/release the GIL safely on the engine thread if calling Python objects, or keep `step()` strictly `nogil` C/C++/CUDA for zero overhead.
- Link against `libpython` (`python3-config --ldflags --embed`) when building `./libmy_core.so`.

## 3. Universal 2-Command Verification

Regardless of language, validate your compiled shared library directly with the `subframe` binary:

```sh
subframe check-abi --core ./libmy_core.so --json
subframe bench-decode --core ./libmy_core.so --steps 32 --warmup 4 --json
```

If `subframe check-abi` exits `0` (`abi v1.0: ok`), add a `subframe.toml` pointing `[core].library = "./libmy_core.so"` and run `subframe serve`.
