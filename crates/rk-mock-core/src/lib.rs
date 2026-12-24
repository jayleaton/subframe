//! Deterministic CPU reference model core (`rlib` + `cdylib`) implementing `recipe_core.h` v1.

mod ffi_core;
mod ffi_ext;
mod ffi_step;
pub mod state;

pub use ffi_ext::{MOCK_VTABLE_V1, rk_core_export_v1};
use rk_abi::RkCoreVtableV1;

/// Return the statically linked `rk-mock-core` v1 vtable.
#[must_use]
pub const fn vtable() -> &'static RkCoreVtableV1 {
    &MOCK_VTABLE_V1
}
