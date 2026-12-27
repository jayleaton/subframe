//! ABI dynamic loader hardening tests (Unix `RTLD_NODELETE` retention).

#[cfg(unix)]
#[test]
fn dynamic_library_stays_resident_after_drop_via_rtld_nodelete() {
    use rk_abi::{CoreLibrary, SF_ABI_VERSION};
    use std::ffi::CString;
    use std::path::PathBuf;
    use std::process::Command;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("rk_abi_nodelete_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let include_dir = repo_root.join("include");

    let src = dir.join("stub_core.c");
    let lib_path = dir.join(if cfg!(target_os = "macos") {
        "libstub_nodelete.dylib"
    } else {
        "libstub_nodelete.so"
    });
    std::fs::write(
        &src,
        r#"
#include "subframe_core.h"
#include <stddef.h>

static SfStatus s_probe_caps(uint32_t d, SfIsaCaps *i, SfDeviceCaps *dv) {
    (void)d; (void)i; (void)dv; return SF_OK;
}
static SfStatus s_create(const SfCoreCreateParams *p, SfCore **out) {
    (void)p; if (out) *out = (SfCore *)(uintptr_t)0x1; return SF_OK;
}
static SfStatus s_load(SfCore *c, const SfWeightLoadParams *p) { (void)c; (void)p; return SF_OK; }
static SfStatus s_desc(const SfCore *c, SfModelDesc *o) { (void)c; (void)o; return SF_OK; }
static SfStatus s_caps(const SfCore *c, char *b, size_t cap, size_t *n) {
    (void)c; (void)b; (void)cap; if (n) *n = 0; return SF_OK;
}
static void s_destroy(SfCore *c) { (void)c; }
static const char *s_err(const SfCore *c) { (void)c; return ""; }
static SfStatus s_alloc(SfCore *c, uint32_t *o) { (void)c; (void)o; return SF_OK; }
static SfStatus s_free(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_reset(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_clone(SfCore *c, uint32_t s, uint32_t p, uint32_t *o) {
    (void)c; (void)s; (void)p; (void)o; return SF_OK;
}
static SfStatus s_snap(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_commit(SfCore *c, const uint32_t *s, const uint32_t *a, uint32_t n) {
    (void)c; (void)s; (void)a; (void)n; return SF_OK;
}
static SfStatus s_rollback(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_spill(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_restore(SfCore *c, uint32_t id) { (void)c; (void)id; return SF_OK; }
static SfStatus s_stats(const SfCore *c, SfSlotStats *o) { (void)c; (void)o; return SF_OK; }
static SfStatus s_step(SfCore *c, const SfStepInput *i, SfStepOutput *o, SfStepTelemetry *t) {
    (void)c; (void)i; (void)o; (void)t; return SF_OK;
}

static const SfCoreVtableV1 STUB_VTABLE = {
    .struct_size = (uint32_t)sizeof(SfCoreVtableV1),
    .abi_version = SF_ABI_VERSION,
    .probe_caps = s_probe_caps,
    .core_create = s_create,
    .core_load_weights = s_load,
    .core_describe = s_desc,
    .core_capabilities_json = s_caps,
    .core_destroy = s_destroy,
    .core_last_error = s_err,
    .slot_alloc = s_alloc,
    .slot_free = s_free,
    .slot_reset = s_reset,
    .slot_clone_cow = s_clone,
    .slot_snapshot = s_snap,
    .slot_commit_batch = s_commit,
    .slot_rollback = s_rollback,
    .slot_spill = s_spill,
    .slot_restore = s_restore,
    .slot_stats = s_stats,
    .step = s_step,
};

const SfCoreVtableV1 *sf_core_export_v1(void) {
    return &STUB_VTABLE;
}
"#,
    )
    .expect("write stub_core.c");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let shared_flag = if cfg!(target_os = "macos") {
        "-dynamiclib"
    } else {
        "-shared"
    };
    let status = Command::new(&cc)
        .args([
            "-std=c11",
            "-fPIC",
            shared_flag,
            "-I",
            include_dir.to_str().expect("include str"),
            "-o",
            lib_path.to_str().expect("lib str"),
            src.to_str().expect("src str"),
        ])
        .status()
        .expect("invoke C compiler");
    assert!(status.success(), "compiling stub core failed");

    {
        let lib = unsafe { CoreLibrary::load_dynamic(&lib_path) }.expect("load stub core");
        assert_eq!(lib.vtable().abi_version, SF_ABI_VERSION);
    }
    // After CoreLibrary is dropped, RTLD_NODELETE must keep the DSO mapped in-process.
    let c_path = CString::new(lib_path.to_string_lossy().as_bytes()).expect("CString");
    let probe = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
    assert!(
        !probe.is_null(),
        "expected DSO to remain resident via RTLD_NODELETE after CoreLibrary drop"
    );
    unsafe {
        libc::dlclose(probe);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
