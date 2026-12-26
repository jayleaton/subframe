//! Dynamic (`libloading`) and static core library loader with vtable validation.

use crate::config::validate_descriptor_header;
use crate::consts::{LMF_ABI_VERSION_MAJOR, LMF_OK};
use crate::error::{AbiError, StatusCode};
use crate::types::{LmfDeviceCaps, LmfIsaCaps};
use crate::vtable::{
    LMF_CORE_QUERY_EXTENSION_V1_SYMBOL, LMF_CORE_VTABLE_V1_0_MIN_SIZE, LmfCoreExportV1Fn,
    LmfCoreQueryExtensionV1Fn, LmfCoreVtableV1, LmfExtensionHeader,
};
use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use core::ptr;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Loaded model core library (`dlopen` or statically linked) with a validated v1 vtable.
pub struct CoreLibrary {
    _dynamic: Option<libloading::Library>,
    vtable: *const LmfCoreVtableV1,
    query_extension: Option<LmfCoreQueryExtensionV1Fn>,
}

// SAFETY: `CoreLibrary` only owns the immutable vtable pointer and OS shared-library
// handle. Mutable core instances (`CoreHandle`) remain strictly `!Send` and `!Sync`.
unsafe impl Send for CoreLibrary {}
unsafe impl Sync for CoreLibrary {}

impl core::fmt::Debug for CoreLibrary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CoreLibrary")
            .field("is_dynamic", &self._dynamic.is_some())
            .field("abi_version", &self.vtable().abi_version)
            .field("struct_size", &self.vtable().struct_size)
            .field("has_extension_query", &self.query_extension.is_some())
            .finish()
    }
}

impl CoreLibrary {
    /// Dynamically open a shared library and resolve `lmf_core_export_v1`.
    ///
    /// # Safety
    /// Loading a native shared library executes its platform initializers and trusts the
    /// exported `lmf_core_export_v1` function pointer table to conform to `lmframe_core.h` v1.
    pub unsafe fn load_dynamic(path: impl AsRef<Path>) -> Result<Arc<Self>, AbiError> {
        let load_path = normalize_dynamic_load_path(path.as_ref());
        // SAFETY: Caller upholds shared-library loading safety contract.
        let lib = unsafe { libloading::Library::new(&load_path) }
            .map_err(|err| AbiError::LibraryLoad(err.to_string()))?;

        // SAFETY: `lmf_core_export_v1` has C signature `const LmfCoreVtableV1 *(*)(void)`.
        let export_fn: libloading::Symbol<'_, LmfCoreExportV1Fn> = unsafe {
            lib.get(b"lmf_core_export_v1\0")
                .map_err(|err| AbiError::SymbolNotFound(err.to_string()))?
        };
        // SAFETY: Invoking the resolved entrypoint returns a static vtable pointer or NULL.
        let vtable_ptr = unsafe { export_fn() };
        validate_vtable_ptr(vtable_ptr)?;

        // Optional v1.x extension query symbol; absence indicates baseline v1.0 only.
        // SAFETY: `_dynamic` keeps the shared library loaded for the lifetime of `CoreLibrary`.
        let query_extension = unsafe {
            lib.get::<LmfCoreQueryExtensionV1Fn>(LMF_CORE_QUERY_EXTENSION_V1_SYMBOL)
                .ok()
                .map(|sym| *sym)
        };

        Ok(Arc::new(Self {
            _dynamic: Some(lib),
            vtable: vtable_ptr,
            query_extension,
        }))
    }

    /// Construct a `CoreLibrary` from a statically linked vtable reference.
    pub fn from_static_vtable(vtable: &'static LmfCoreVtableV1) -> Result<Arc<Self>, AbiError> {
        Self::from_static_vtable_with_extensions(vtable, None)
    }

    /// Construct a `CoreLibrary` from a statically linked vtable and an optional v1.x extension
    /// query function (`lmf_core_query_extension_v1` equivalent).
    pub fn from_static_vtable_with_extensions(
        vtable: &'static LmfCoreVtableV1,
        query_extension: Option<LmfCoreQueryExtensionV1Fn>,
    ) -> Result<Arc<Self>, AbiError> {
        let ptr = ptr::from_ref(vtable);
        validate_vtable_ptr(ptr)?;
        Ok(Arc::new(Self {
            _dynamic: None,
            vtable: ptr,
            query_extension,
        }))
    }

    #[must_use]
    pub fn has_extension_query(&self) -> bool {
        self.query_extension.is_some()
    }

    /// Query an opt-in v1.x named extension table via `lmf_core_query_extension_v1`.
    ///
    /// Returns `Ok(None)` when the core does not export `lmf_core_query_extension_v1` or does
    /// not implement `ext_id`. When non-null, validates the leading [`LmfExtensionHeader`]
    /// (`struct_size >= min_size` and major version `== LMF_ABI_VERSION_MAJOR`).
    pub fn query_extension_raw(
        &self,
        ext_id: &str,
        min_size: u32,
    ) -> Result<Option<*const c_void>, AbiError> {
        let c_id = CString::new(ext_id).map_err(|_| AbiError::InteriorNul("ext_id"))?;
        let Some(query_fn) = self.query_extension else {
            return Ok(None);
        };
        // SAFETY: `c_id` is a valid NUL-terminated C string and `query_fn` lives as long as `self`.
        let ptr = unsafe { query_fn(c_id.as_ptr()) };
        if ptr.is_null() {
            return Ok(None);
        }
        let header_min = (min_size as usize).max(size_of::<LmfExtensionHeader>());
        // SAFETY: Every extension table returned by `lmf_core_query_extension_v1` begins with
        // `LmfExtensionHeader { struct_size, abi_version }`.
        let header = unsafe { ptr.cast::<LmfExtensionHeader>().read() };
        validate_descriptor_header(
            "LmfExtensionHeader",
            header.struct_size,
            header_min,
            header.abi_version,
        )?;
        Ok(Some(ptr))
    }

    #[must_use]
    pub fn vtable(&self) -> &LmfCoreVtableV1 {
        // SAFETY: Validated non-null on construction and backed by `_dynamic` or `'static`.
        unsafe { &*self.vtable }
    }

    #[must_use]
    pub fn has_drafter_hooks(&self) -> bool {
        self.vtable().draft_load.is_some()
    }

    #[must_use]
    pub fn has_vision_hooks(&self) -> bool {
        self.vtable().vision_encode.is_some()
    }

    /// Safely retrieve the calling thread's last error via `core_last_error(NULL)`.
    #[must_use]
    pub fn last_thread_error(&self) -> String {
        let Some(f) = self.vtable().core_last_error else {
            return String::new();
        };
        // SAFETY: ABI contract guarantees `core_last_error(NULL)` returns a NUL-terminated string.
        c_error_ptr_to_string(unsafe { f(ptr::null()) })
    }

    /// Probe ISA and runtime device capabilities for `device_index`.
    pub fn probe_caps(&self, device_index: u32) -> Result<(LmfIsaCaps, LmfDeviceCaps), AbiError> {
        let probe = self
            .vtable()
            .probe_caps
            .ok_or(AbiError::MissingRequiredFn("probe_caps"))?;
        let mut isa = LmfIsaCaps::default();
        let mut dev = LmfDeviceCaps::default();
        // SAFETY: `isa` and `dev` are valid initialized `#[repr(C)]` out structs.
        let status = unsafe { probe(device_index, &mut isa, &mut dev) };
        if status != LMF_OK {
            return Err(AbiError::Status {
                code: StatusCode::from_raw(status),
                message: self.last_thread_error(),
            });
        }
        validate_descriptor_header(
            "LmfIsaCaps",
            isa.struct_size,
            size_of::<LmfIsaCaps>(),
            isa.abi_version,
        )?;
        validate_descriptor_header(
            "LmfDeviceCaps",
            dev.struct_size,
            size_of::<LmfDeviceCaps>(),
            dev.abi_version,
        )?;
        Ok((isa, dev))
    }
}

pub(crate) fn c_error_ptr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: Core ABI contract requires `core_last_error` to return a NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

fn validate_vtable_ptr(ptr: *const LmfCoreVtableV1) -> Result<(), AbiError> {
    if ptr.is_null() {
        return Err(AbiError::NullVtable);
    }
    // SAFETY: Reading leading `struct_size` before dereferencing full table.
    let header_size = unsafe { ptr::addr_of!((*ptr).struct_size).read() };
    let expected = LMF_CORE_VTABLE_V1_0_MIN_SIZE;
    if header_size < expected {
        return Err(AbiError::VtableTooSmall {
            found: header_size,
            expected,
        });
    }
    // SAFETY: `header_size >= size_of::<LmfCoreVtableV1>()`.
    let vt = unsafe { &*ptr };
    let found_major = vt.abi_version >> 16;
    let found_minor = vt.abi_version & 0xffff;
    if found_major != LMF_ABI_VERSION_MAJOR {
        return Err(AbiError::AbiVersionMismatch {
            found_major,
            found_minor,
            expected_major: LMF_ABI_VERSION_MAJOR,
        });
    }

    macro_rules! require_fn {
        ($field:ident) => {
            if vt.$field.is_none() {
                return Err(AbiError::MissingRequiredFn(stringify!($field)));
            }
        };
    }

    require_fn!(probe_caps);
    require_fn!(core_create);
    require_fn!(core_load_weights);
    require_fn!(core_describe);
    require_fn!(core_capabilities_json);
    require_fn!(core_destroy);
    require_fn!(core_last_error);
    require_fn!(slot_alloc);
    require_fn!(slot_free);
    require_fn!(slot_reset);
    require_fn!(slot_clone_cow);
    require_fn!(slot_snapshot);
    require_fn!(slot_commit_batch);
    require_fn!(slot_rollback);
    require_fn!(slot_spill);
    require_fn!(slot_restore);
    require_fn!(slot_stats);
    require_fn!(step);

    let drafter = [
        vt.draft_load.is_some(),
        vt.draft_destroy.is_some(),
        vt.draft_reset_slot.is_some(),
        vt.draft_clone_slot.is_some(),
        vt.draft_absorb.is_some(),
        vt.draft_propose.is_some(),
    ];
    if drafter.iter().any(|&p| p) && !drafter.iter().all(|&p| p) {
        return Err(AbiError::IncompleteOptionalGroup("draft_*"));
    }
    let vision = [vt.vision_encode.is_some(), vt.vision_span_free.is_some()];
    if vision.iter().any(|&p| p) && !vision.iter().all(|&p| p) {
        return Err(AbiError::IncompleteOptionalGroup("vision_*"));
    }
    Ok(())
}

fn normalize_dynamic_load_path(path_ref: &Path) -> PathBuf {
    if path_ref.parent().is_some_and(|p| p.as_os_str().is_empty()) && path_ref.exists() {
        Path::new(".").join(path_ref)
    } else {
        path_ref.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_existing_filename_gets_dot_slash_prefix() {
        // Cargo.toml exists in the crate directory during `cargo test`.
        let normalized = normalize_dynamic_load_path(Path::new("Cargo.toml"));
        assert_eq!(normalized, PathBuf::from("./Cargo.toml"));

        // Non-existent bare names and paths with directories stay untouched.
        assert_eq!(
            normalize_dynamic_load_path(Path::new("libmissing_lmf_test.so")),
            PathBuf::from("libmissing_lmf_test.so")
        );
        assert_eq!(
            normalize_dynamic_load_path(Path::new("./Cargo.toml")),
            PathBuf::from("./Cargo.toml")
        );
    }
}
