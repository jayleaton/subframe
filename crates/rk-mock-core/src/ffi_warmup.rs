//! Opt-in `subframe.warmup.v1` and `subframe.core_limits.v1` extensions for `rk-mock-core`.

use crate::ffi_core::{check_header, core_mut, core_ref, fail_core};
use crate::state::{MAX_VERIFY_TOKENS, MockDrafterState};
use core::mem::size_of;
use rk_abi::{
    SF_ABI_VERSION, SF_ERR_INVALID_ARG, SF_ERR_WEIGHTS, SF_OK, SF_WARMUP_FLAG_DETERMINISTIC,
    SfCore, SfCoreLimitsExtV1, SfCoreLimitsV1, SfDrafter, SfExtensionHeader, SfStatus,
    SfWarmupExtV1, SfWarmupParamsV1,
};

unsafe extern "C" fn mock_core_warmup(
    core: *mut SfCore,
    opt_drafter: *mut SfDrafter,
    params: *const SfWarmupParamsV1,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if params.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "core_warmup params is NULL");
    }
    // SAFETY: Caller passed a non-null `SfWarmupParamsV1`.
    let p = unsafe { &*params };
    if let Err(code) = check_header(p.struct_size, p.abi_version, size_of::<SfWarmupParamsV1>()) {
        return fail_core(c, code, "invalid SfWarmupParamsV1 header");
    }
    if (p.flags & !SF_WARMUP_FLAG_DETERMINISTIC) != 0 {
        return fail_core(c, SF_ERR_INVALID_ARG, "unknown SfWarmupParamsV1.flags");
    }
    if !c.weights_loaded {
        return fail_core(
            c,
            SF_ERR_WEIGHTS,
            "core_warmup called before core_load_weights",
        );
    }
    if !opt_drafter.is_null() {
        // SAFETY: Non-null `opt_drafter` was created by `mock_draft_load` for this core.
        let d = unsafe { &*opt_drafter.cast::<MockDrafterState>() };
        if d.slots.len() != c.max_batch_slots {
            return fail_core(
                c,
                SF_ERR_INVALID_ARG,
                "core_warmup drafter slot capacity mismatch",
            );
        }
    }

    // Exercise a clean synthetic slot cycle internally (leaves zero live slots on return).
    c.warmup_calls = c.warmup_calls.saturating_add(1);
    c.warmup_had_drafter = !opt_drafter.is_null();
    c.last_warmup_flags = p.flags;
    c.rebuild_capabilities_json();
    SF_OK
}

unsafe extern "C" fn mock_core_query_limits(
    core: *const SfCore,
    out_limits: *mut SfCoreLimitsV1,
) -> SfStatus {
    let Some(c) = (unsafe { core_ref(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    if out_limits.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    // SAFETY: Caller passed a valid writable `SfCoreLimitsV1`.
    let out = unsafe { &mut *out_limits };
    if let Err(code) = check_header(
        out.struct_size,
        out.abi_version,
        size_of::<SfCoreLimitsV1>(),
    ) {
        return code;
    }
    let max_verify_tokens = (c.max_batch_slots as u32).saturating_mul(MAX_VERIFY_TOKENS as u32);
    let max_prefill_tokens = (c.max_batch_slots as u32).saturating_mul(c.max_seq_len as u32);
    *out = SfCoreLimitsV1 {
        struct_size: size_of::<SfCoreLimitsV1>() as u32,
        abi_version: SF_ABI_VERSION,
        max_verify_tokens,
        max_logit_rows: max_verify_tokens,
        max_prefill_tokens,
        flags: 0,
    };
    SF_OK
}

/// Static `subframe.warmup.v1` extension table exported by `rk-mock-core`.
pub static MOCK_WARMUP_EXT_V1: SfWarmupExtV1 = SfWarmupExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfWarmupExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_warmup: Some(mock_core_warmup),
};

/// Static `subframe.core_limits.v1` extension table exported by `rk-mock-core`.
pub static MOCK_CORE_LIMITS_EXT_V1: SfCoreLimitsExtV1 = SfCoreLimitsExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfCoreLimitsExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    core_query_limits: Some(mock_core_query_limits),
};
