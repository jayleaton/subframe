//! Deterministic CPU reference model core (`rlib` + `cdylib`) implementing `subframe_core.h` v1.

mod ffi_core;
mod ffi_ext;
mod ffi_step;
pub mod state;

pub use ffi_ext::{MOCK_VTABLE_V1, sf_core_export_v1};
use rk_abi::SfCoreVtableV1;

/// Return the statically linked `rk-mock-core` v1 vtable.
#[must_use]
pub const fn vtable() -> &'static SfCoreVtableV1 {
    &MOCK_VTABLE_V1
}
