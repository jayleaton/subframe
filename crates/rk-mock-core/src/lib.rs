//! Deterministic CPU reference model core (`rlib` + `cdylib`) implementing `subframe_core.h` v1.

mod ffi_core;
mod ffi_ext;
mod ffi_sampling;
mod ffi_step;
mod ffi_warmup;
pub mod state;

pub use ffi_ext::{MOCK_VTABLE_V1, sf_core_export_v1};
pub use ffi_sampling::{MOCK_SAMPLING_STEP_EXT_V1, sf_core_query_extension_v1};
pub use ffi_warmup::{MOCK_CORE_LIMITS_EXT_V1, MOCK_WARMUP_EXT_V1};
use rk_abi::{AbiError, CoreLibrary, SfCoreQueryExtensionV1Fn, SfCoreVtableV1};
use std::sync::Arc;

/// Return the statically linked `rk-mock-core` v1 vtable.
#[must_use]
pub const fn vtable() -> &'static SfCoreVtableV1 {
    &MOCK_VTABLE_V1
}

/// Return the statically linked `rk-mock-core` v1.x extension query function.
#[must_use]
pub const fn query_extension_fn() -> SfCoreQueryExtensionV1Fn {
    sf_core_query_extension_v1
}

/// Load `rk-mock-core` statically with both its v1 vtable and v1.x extension table.
pub fn load_static() -> Result<Arc<CoreLibrary>, AbiError> {
    // SAFETY: `MOCK_VTABLE_V1` and `sf_core_query_extension_v1` conform to `include/subframe_core.h` v1.
    unsafe { CoreLibrary::from_static_with_extensions(vtable(), Some(sf_core_query_extension_v1)) }
}
