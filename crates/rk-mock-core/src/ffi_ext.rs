//! External drafter, multimodal vision hooks, and `sf_core_export_v1` vtable export.

use crate::ffi_core::{
    check_header, core_mut, fail_core, mock_core_capabilities_json, mock_core_create,
    mock_core_describe, mock_core_destroy, mock_core_last_error, mock_core_load_weights,
    mock_probe_caps, mock_slot_alloc, mock_slot_clone_cow, mock_slot_commit_batch, mock_slot_free,
    mock_slot_reset, mock_slot_restore, mock_slot_rollback, mock_slot_snapshot, mock_slot_spill,
    mock_slot_stats,
};
use crate::ffi_step::mock_step;
use crate::state::{
    DrafterSlot, MOCK_MAX_DRAFT_WIDTH, MOCK_STEP1_WIDTH, MOCK_VOCAB_SIZE, MockDrafterState,
    MockVisionSpanState, advance_state, argmax_token,
};
use core::mem::size_of;
use rk_abi::{
    SF_ABI_VERSION, SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB, SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB, SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT,
    SF_DRAFTER_FLAG_SUPPORTS_SPILL, SF_DTYPE_FP32, SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INVALID_ARG,
    SF_ERR_INVALID_SLOT, SF_ERR_STATE_NOT_REPLAYABLE, SF_OK, SfCore, SfCoreVtableV1,
    SfDraftLoadParams, SfDraftProposeInput, SfDraftProposeOutput, SfDrafter, SfDrafterDesc,
    SfStatus, SfVisionInput, SfVisionSpan,
};

unsafe extern "C" fn mock_draft_load(
    core: *mut SfCore,
    params: *const SfDraftLoadParams,
    out_drafter: *mut *mut SfDrafter,
    out_desc: *mut SfDrafterDesc,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if params.is_null() || out_drafter.is_null() || out_desc.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "draft_load received NULL pointer");
    }
    // SAFETY: `params` and `out_desc` are non-null.
    let p = unsafe { &*params };
    let desc = unsafe { &mut *out_desc };
    if let Err(code) = check_header(p.struct_size, p.abi_version, size_of::<SfDraftLoadParams>()) {
        return fail_core(c, code, "invalid SfDraftLoadParams header");
    }
    if let Err(code) = check_header(
        desc.struct_size,
        desc.abi_version,
        size_of::<SfDrafterDesc>(),
    ) {
        return fail_core(c, code, "invalid SfDrafterDesc header");
    }
    let width = if p.max_draft_width == 0 {
        MOCK_MAX_DRAFT_WIDTH
    } else {
        p.max_draft_width.min(MOCK_MAX_DRAFT_WIDTH)
    };
    let step1 = MOCK_STEP1_WIDTH.min(width);
    let drafter = Box::new(MockDrafterState {
        max_draft_width: width,
        step1_width: step1,
        slots: vec![DrafterSlot::default(); c.max_batch_slots],
    });
    *desc = SfDrafterDesc {
        struct_size: size_of::<SfDrafterDesc>() as u32,
        abi_version: SF_ABI_VERSION,
        max_draft_width: width,
        step1_width: step1,
        est_draft_us: 25,
        drafter_flags: SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB
            | SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT
            | SF_DRAFTER_FLAG_EMITS_CONFIDENCES
            | SF_DRAFTER_FLAG_SUPPORTS_SPILL
            | SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB,
    };
    // SAFETY: `out_drafter` is non-null.
    unsafe {
        *out_drafter = Box::into_raw(drafter).cast::<SfDrafter>();
    }
    SF_OK
}

unsafe extern "C" fn mock_draft_destroy(_core: *mut SfCore, drafter: *mut SfDrafter) {
    if !drafter.is_null() {
        // SAFETY: Allocated via `Box::into_raw` in `mock_draft_load`.
        drop(unsafe { Box::from_raw(drafter.cast::<MockDrafterState>()) });
    }
}

unsafe extern "C" fn mock_draft_reset_slot(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_id: u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if drafter.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "drafter is NULL");
    }
    // SAFETY: Non-null `drafter` created by `mock_draft_load`.
    let d = unsafe { &mut *drafter.cast::<MockDrafterState>() };
    let Some(slot) = d.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "drafter slot_id out of range");
    };
    *slot = DrafterSlot::default();
    SF_OK
}

unsafe extern "C" fn mock_draft_clone_slot(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    src_slot_id: u32,
    dst_slot_id: u32,
    prefix_tokens: u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if drafter.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "drafter is NULL");
    }
    // SAFETY: Non-null `drafter` created by `mock_draft_load`.
    let d = unsafe { &mut *drafter.cast::<MockDrafterState>() };
    let src_i = src_slot_id as usize;
    let dst_i = dst_slot_id as usize;
    if src_i >= d.slots.len() || dst_i >= d.slots.len() {
        return fail_core(c, SF_ERR_INVALID_SLOT, "drafter clone slot_id out of range");
    }
    if d.slots[src_i].spilled {
        return fail_core(c, SF_ERR_INVALID_SLOT, "drafter src_slot_id is spilled");
    }
    let Some(core_src) = c.slots.get(src_i) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "core src_slot_id out of range");
    };
    let prefix = prefix_tokens as usize;
    if prefix > core_src.seq_len {
        return fail_core(
            c,
            SF_ERR_STATE_NOT_REPLAYABLE,
            "draft_clone_slot prefix exceeds source length",
        );
    }
    d.slots[dst_i] = DrafterSlot {
        spilled: false,
        absorbed_state: core_src.state_history[prefix],
        absorbed_len: prefix,
        last_absorbed_count: prefix_tokens,
    };
    SF_OK
}

unsafe extern "C" fn mock_draft_absorb(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_ids: *const u32,
    accepted_counts: *const u32,
    num_slots: u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let n = num_slots as usize;
    if n == 0 {
        return SF_OK;
    }
    if drafter.is_null() || slot_ids.is_null() || accepted_counts.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "draft_absorb received NULL pointer");
    }
    // SAFETY: Non-null `drafter` and slices sized `n`.
    let d = unsafe { &mut *drafter.cast::<MockDrafterState>() };
    let ids = unsafe { core::slice::from_raw_parts(slot_ids, n) };
    let counts = unsafe { core::slice::from_raw_parts(accepted_counts, n) };
    for i in 0..n {
        let idx = ids[i] as usize;
        let Some(c_slot) = c.slots.get(idx) else {
            return fail_core(c, SF_ERR_INVALID_SLOT, "draft_absorb slot_id out of range");
        };
        if !c_slot.active || c_slot.spilled {
            return fail_core(c, SF_ERR_INVALID_SLOT, "draft_absorb slot inactive");
        }
        if d.slots[idx].spilled {
            return fail_core(c, SF_ERR_INVALID_SLOT, "draft_absorb slot is spilled");
        }
        d.slots[idx] = DrafterSlot {
            spilled: false,
            absorbed_state: c_slot.current_state(),
            absorbed_len: c_slot.seq_len,
            last_absorbed_count: counts[i],
        };
    }
    SF_OK
}

unsafe extern "C" fn mock_draft_propose(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    input: *const SfDraftProposeInput,
    output: *mut SfDraftProposeOutput,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if drafter.is_null() || input.is_null() || output.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "draft_propose received NULL pointer");
    }
    // SAFETY: Non-null pointers validated above.
    let d = unsafe { &*drafter.cast::<MockDrafterState>() };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    if let Err(code) = check_header(
        inp.struct_size,
        inp.abi_version,
        size_of::<SfDraftProposeInput>(),
    ) {
        return fail_core(c, code, "invalid SfDraftProposeInput header");
    }
    if let Err(code) = check_header(
        out.struct_size,
        out.abi_version,
        size_of::<SfDraftProposeOutput>(),
    ) {
        return fail_core(c, code, "invalid SfDraftProposeOutput header");
    }

    let n = inp.num_slots as usize;
    if n == 0 {
        return SF_OK;
    }
    if inp.slot_ids.is_null()
        || inp.pos_offsets.is_null()
        || inp.anchor_tokens.is_null()
        || inp.target_widths.is_null()
        || out.out_draft_tokens.is_null()
        || out.out_widths.is_null()
    {
        return fail_core(c, SF_ERR_INVALID_ARG, "draft_propose array pointer is NULL");
    }
    // SAFETY: Slices have length `n`.
    let slot_ids = unsafe { core::slice::from_raw_parts(inp.slot_ids, n) };
    let pos_offsets = unsafe { core::slice::from_raw_parts(inp.pos_offsets, n) };
    let anchors = unsafe { core::slice::from_raw_parts(inp.anchor_tokens, n) };
    let widths = unsafe { core::slice::from_raw_parts(inp.target_widths, n) };

    let mut cursor = 0usize;
    let cap = out.out_tokens_cap as usize;
    for i in 0..n {
        let idx = slot_ids[i] as usize;
        let Some(d_slot) = d.slots.get(idx) else {
            return fail_core(c, SF_ERR_INVALID_SLOT, "draft_propose slot_id out of range");
        };
        if d_slot.spilled {
            return fail_core(c, SF_ERR_INVALID_SLOT, "draft_propose slot is spilled");
        }
        let k = widths[i].min(d.max_draft_width) as usize;
        if cursor + k > cap {
            return fail_core(c, SF_ERR_BUFFER_TOO_SMALL, "out_draft_tokens cap too small");
        }
        let pos0 = pos_offsets[i];
        let mut cur = advance_state(d_slot.absorbed_state, pos0, anchors[i], 0);
        let match_len = if k == 0 {
            0
        } else {
            1 + ((cur >> 40) as usize % k)
        };
        for j in 0..k {
            let exact_tok = argmax_token(cur);
            let (draft_tok, conf) = if j < match_len {
                (exact_tok, (0.94 - 0.02 * (j as f32)).max(0.5))
            } else {
                (
                    (exact_tok.wrapping_add(1)) & (MOCK_VOCAB_SIZE - 1),
                    (0.35 - 0.02 * ((j - match_len) as f32)).max(0.05),
                )
            };
            // SAFETY: `cursor + j < cap`.
            unsafe {
                *out.out_draft_tokens.add(cursor + j) = if c.topology.is_non_terminal_pp_stage() {
                    c.topology.sentinel_token()
                } else {
                    draft_tok
                };
                if !out.out_confidences.is_null() {
                    *out.out_confidences.add(cursor + j) = conf;
                }
            }
            cur = advance_state(cur, pos0 + 1 + (j as u32), draft_tok, 0);
        }
        // SAFETY: `out_widths` has length `>= n`.
        unsafe {
            *out.out_widths.add(i) = k as u32;
        }
        cursor += k;
    }
    SF_OK
}

unsafe extern "C" fn mock_draft_spill(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_id: u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if drafter.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "drafter is NULL");
    }
    // SAFETY: Non-null `drafter` created by `mock_draft_load`.
    let d = unsafe { &mut *drafter.cast::<MockDrafterState>() };
    let Some(slot) = d.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "draft_spill slot_id out of range");
    };
    slot.spilled = true;
    SF_OK
}

unsafe extern "C" fn mock_draft_restore(
    core: *mut SfCore,
    drafter: *mut SfDrafter,
    slot_id: u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if drafter.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "drafter is NULL");
    }
    // SAFETY: Non-null `drafter` created by `mock_draft_load`.
    let d = unsafe { &mut *drafter.cast::<MockDrafterState>() };
    let Some(slot) = d.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "draft_restore slot_id out of range");
    };
    slot.spilled = false;
    SF_OK
}

unsafe extern "C" fn mock_vision_encode(
    core: *mut SfCore,
    input: *const SfVisionInput,
    out_span: *mut *mut SfVisionSpan,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if input.is_null() || out_span.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "vision_encode received NULL pointer");
    }
    // SAFETY: Non-null `input` validated above.
    let inp = unsafe { &*input };
    if let Err(code) = check_header(inp.struct_size, inp.abi_version, size_of::<SfVisionInput>()) {
        return fail_core(c, code, "invalid SfVisionInput header");
    }
    if inp.dtype > SF_DTYPE_FP32 {
        return fail_core(c, SF_ERR_INVALID_ARG, "unknown SfTensorDtype");
    }
    if inp.data_bytes > 0 && inp.data.is_null() {
        return fail_core(
            c,
            SF_ERR_INVALID_ARG,
            "vision data is NULL with data_bytes > 0",
        );
    }

    let mut digest = 0xcbf2_9ce4_8422_2325_u64
        ^ u64::from(inp.dtype)
        ^ (u64::from(inp.width) << 8)
        ^ (u64::from(inp.height) << 24)
        ^ (u64::from(inp.channels) << 40)
        ^ (u64::from(inp.insert_token_pos) << 48);
    if inp.data_bytes > 0 {
        // SAFETY: Caller guarantees `inp.data` is readable for `inp.data_bytes`.
        let bytes =
            unsafe { core::slice::from_raw_parts(inp.data.cast::<u8>(), inp.data_bytes as usize) };
        for &b in bytes {
            digest ^= u64::from(b);
            digest = digest.wrapping_mul(0x0100_0000_01b3);
        }
    }
    let span = Box::new(MockVisionSpanState {
        insert_token_pos: inp.insert_token_pos,
        digest,
    });
    // SAFETY: `out_span` is non-null.
    unsafe {
        *out_span = Box::into_raw(span).cast::<SfVisionSpan>();
    }
    SF_OK
}

unsafe extern "C" fn mock_vision_span_free(_core: *mut SfCore, span: *mut SfVisionSpan) {
    if !span.is_null() {
        // SAFETY: Allocated via `Box::into_raw` in `mock_vision_encode`.
        drop(unsafe { Box::from_raw(span.cast::<MockVisionSpanState>()) });
    }
}

/// Static v1 vtable exported by `rk-mock-core`.
pub static MOCK_VTABLE_V1: SfCoreVtableV1 = SfCoreVtableV1 {
    struct_size: size_of::<SfCoreVtableV1>() as u32,
    abi_version: SF_ABI_VERSION,
    probe_caps: Some(mock_probe_caps),
    core_create: Some(mock_core_create),
    core_load_weights: Some(mock_core_load_weights),
    core_describe: Some(mock_core_describe),
    core_capabilities_json: Some(mock_core_capabilities_json),
    core_destroy: Some(mock_core_destroy),
    core_last_error: Some(mock_core_last_error),
    slot_alloc: Some(mock_slot_alloc),
    slot_free: Some(mock_slot_free),
    slot_reset: Some(mock_slot_reset),
    slot_clone_cow: Some(mock_slot_clone_cow),
    slot_snapshot: Some(mock_slot_snapshot),
    slot_commit_batch: Some(mock_slot_commit_batch),
    slot_rollback: Some(mock_slot_rollback),
    slot_spill: Some(mock_slot_spill),
    slot_restore: Some(mock_slot_restore),
    slot_stats: Some(mock_slot_stats),
    step: Some(mock_step),
    draft_load: Some(mock_draft_load),
    draft_destroy: Some(mock_draft_destroy),
    draft_reset_slot: Some(mock_draft_reset_slot),
    draft_clone_slot: Some(mock_draft_clone_slot),
    draft_absorb: Some(mock_draft_absorb),
    draft_propose: Some(mock_draft_propose),
    draft_spill: Some(mock_draft_spill),
    draft_restore: Some(mock_draft_restore),
    vision_encode: Some(mock_vision_encode),
    vision_span_free: Some(mock_vision_span_free),
};

/// Required C ABI dynamic/static symbol exported by `rk-mock-core`.
#[unsafe(no_mangle)]
pub extern "C" fn sf_core_export_v1() -> *const SfCoreVtableV1 {
    &MOCK_VTABLE_V1
}
