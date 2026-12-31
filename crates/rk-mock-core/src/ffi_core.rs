//! Core discovery, lifecycle, and opaque slot C ABI entrypoints for `rk-mock-core`.

use crate::state::{
    DEFAULT_KV_PAGE_TOKENS, DEFAULT_MAX_BATCH_SLOTS, DEFAULT_MAX_SEQ_LEN, MAX_ALLOWED_BATCH_SLOTS,
    MAX_ALLOWED_SEQ_LEN, MOCK_MAX_DRAFT_WIDTH, MOCK_VOCAB_SIZE, MockCoreState, MockTopology,
    clear_thread_error, set_thread_error, thread_error_ptr,
};
use core::ffi::{CStr, c_char};
use core::mem::size_of;
use core::ptr;
use rk_abi::{
    SF_ABI_VERSION, SF_ABI_VERSION_MAJOR, SF_BACKEND_CPU_MOCK, SF_CORE_CAP_BATCHED_PREFILL,
    SF_CORE_CAP_DETERMINISTIC, SF_CORE_CAP_EXT_DRAFTER, SF_CORE_CAP_IN_MODEL_MTP,
    SF_CORE_CAP_LOGITS_TOPK, SF_CORE_CAP_SLOT_COW, SF_CORE_CAP_SLOT_SPILL,
    SF_CORE_CAP_VISION_ENCODE, SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_DEV_FLAG_UNIFIED_MEMORY,
    SF_ERR_ABI_MISMATCH, SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INVALID_ARG, SF_ERR_INVALID_SLOT,
    SF_ERR_NO_FREE_SLOTS, SF_ERR_STATE_NOT_REPLAYABLE, SF_EXEC_MULTIMODAL_LM, SF_FMT_CUSTOM, SF_OK,
    SF_STATE_PAGED_KV, SF_STATE_RECURRENT_REPLAY, SF_STATE_RECURRENT_SSM, SF_VISION_HOST_STAGED,
    SfCore, SfCoreCreateParams, SfDeviceCaps, SfIsaCaps, SfModelDesc, SfSlotStats, SfStatus,
    SfWeightLoadParams, write_fixed_c_str,
};

#[inline]
pub(crate) fn check_header(
    struct_size: u32,
    abi_version: u32,
    expected_size: usize,
) -> Result<(), SfStatus> {
    if (struct_size as usize) < expected_size {
        return Err(SF_ERR_INVALID_ARG);
    }
    if (abi_version >> 16) != SF_ABI_VERSION_MAJOR {
        return Err(SF_ERR_ABI_MISMATCH);
    }
    Ok(())
}

#[inline]
pub(crate) fn fail_core(core: &mut MockCoreState, code: SfStatus, msg: &str) -> SfStatus {
    core.last_err.set(msg);
    code
}

#[inline]
pub(crate) unsafe fn core_mut<'a>(core: *mut SfCore) -> Option<&'a mut MockCoreState> {
    if core.is_null() {
        set_thread_error("core pointer is NULL");
        return None;
    }
    // SAFETY: Non-null `SfCore*` was allocated via `Box::into_raw` in `mock_core_create`.
    Some(unsafe { &mut *core.cast::<MockCoreState>() })
}

#[inline]
pub(crate) unsafe fn core_ref<'a>(core: *const SfCore) -> Option<&'a MockCoreState> {
    if core.is_null() {
        set_thread_error("core pointer is NULL");
        return None;
    }
    // SAFETY: Non-null `SfCore*` was allocated via `Box::into_raw` in `mock_core_create`.
    Some(unsafe { &*core.cast::<MockCoreState>() })
}

pub(crate) unsafe extern "C" fn mock_probe_caps(
    device_index: u32,
    out_isa: *mut SfIsaCaps,
    out_dev: *mut SfDeviceCaps,
) -> SfStatus {
    clear_thread_error();
    if out_isa.is_null() || out_dev.is_null() {
        set_thread_error("probe_caps received NULL output pointer");
        return SF_ERR_INVALID_ARG;
    }
    if device_index != 0 {
        set_thread_error("mock CPU core only exposes device_index 0");
        return SF_ERR_INVALID_ARG;
    }
    // SAFETY: Caller passed valid out pointers.
    let isa = unsafe { &mut *out_isa };
    let dev = unsafe { &mut *out_dev };
    if let Err(code) = check_header(isa.struct_size, isa.abi_version, size_of::<SfIsaCaps>()) {
        set_thread_error("invalid SfIsaCaps header");
        return code;
    }
    if let Err(code) = check_header(dev.struct_size, dev.abi_version, size_of::<SfDeviceCaps>()) {
        set_thread_error("invalid SfDeviceCaps header");
        return code;
    }

    *isa = SfIsaCaps {
        struct_size: size_of::<SfIsaCaps>() as u32,
        abi_version: SF_ABI_VERSION,
        backend_kind: SF_BACKEND_CPU_MOCK,
        arch_id: 0,
        arch_variant: 0,
        wave_size: 1,
        feature_flags: 0,
    };
    *dev = SfDeviceCaps {
        struct_size: size_of::<SfDeviceCaps>() as u32,
        abi_version: SF_ABI_VERSION,
        device_index: 0,
        sm_or_cu_count: 1,
        os_major: 6,
        os_minor: 0,
        vram_bytes: 512 * 1024 * 1024,
        uma_carveout_bytes: 512 * 1024 * 1024,
        l2_bytes: 4 * 1024 * 1024,
        mem_bw_gbps_x10: 500,
        runtime_flags: SF_DEV_FLAG_UNIFIED_MEMORY,
        device_name: [0; 64],
    };
    write_fixed_c_str(&mut dev.device_name, "cpu-mock-device");
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_core_create(
    params: *const SfCoreCreateParams,
    out_core: *mut *mut SfCore,
) -> SfStatus {
    clear_thread_error();
    if params.is_null() || out_core.is_null() {
        set_thread_error("core_create received NULL params or out_core");
        return SF_ERR_INVALID_ARG;
    }
    // SAFETY: Non-null `params` validated above.
    let p = unsafe { &*params };
    if let Err(code) = check_header(
        p.struct_size,
        p.abi_version,
        size_of::<SfCoreCreateParams>(),
    ) {
        set_thread_error("invalid SfCoreCreateParams header");
        return code;
    }
    // SAFETY: Non-null `p.topology` validated inside `MockTopology::from_raw`.
    let topology = match unsafe { MockTopology::from_raw(p.topology) } {
        Ok(topo) => topo,
        Err((code, msg)) => {
            set_thread_error(msg);
            return code;
        }
    };
    if topology.world_size == 1 && p.device_index != 0 {
        set_thread_error("mock CPU core only supports device_index 0");
        return SF_ERR_INVALID_ARG;
    }
    if (p.flags & !SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0 {
        set_thread_error("unknown SfCoreCreateParams.flags bits");
        return SF_ERR_INVALID_ARG;
    }
    let max_slots = if p.max_batch_slots == 0 {
        DEFAULT_MAX_BATCH_SLOTS
    } else {
        p.max_batch_slots as usize
    };
    let max_seq = if p.max_seq_len == 0 {
        DEFAULT_MAX_SEQ_LEN
    } else {
        p.max_seq_len as usize
    };
    if max_slots > MAX_ALLOWED_BATCH_SLOTS || max_seq > MAX_ALLOWED_SEQ_LEN {
        set_thread_error("requested max_batch_slots or max_seq_len exceeds mock limits");
        return SF_ERR_INVALID_ARG;
    }

    let state = Box::new(MockCoreState::new(
        p.device_index,
        max_slots,
        max_seq,
        topology,
    ));
    // SAFETY: `out_core` is non-null.
    unsafe {
        *out_core = Box::into_raw(state).cast::<SfCore>();
    }
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_core_load_weights(
    core: *mut SfCore,
    params: *const SfWeightLoadParams,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if params.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "weight load params is NULL");
    }
    // SAFETY: `params` is non-null.
    let p = unsafe { &*params };
    if let Err(code) = check_header(
        p.struct_size,
        p.abi_version,
        size_of::<SfWeightLoadParams>(),
    ) {
        return fail_core(c, code, "invalid SfWeightLoadParams header");
    }
    if p.flags != 0 {
        return fail_core(
            c,
            SF_ERR_INVALID_ARG,
            "reserved SfWeightLoadParams.flags must be 0",
        );
    }
    if p.model_dir.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "model_dir is NULL");
    }
    // SAFETY: ABI guarantees NUL-terminated `model_dir`.
    if unsafe { CStr::from_ptr(p.model_dir) }.to_bytes().is_empty() {
        return fail_core(c, SF_ERR_INVALID_ARG, "model_dir is empty");
    }
    c.weights_loaded = true;
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_core_describe(
    core: *const SfCore,
    out_desc: *mut SfModelDesc,
) -> SfStatus {
    let Some(c) = (unsafe { core_ref(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    if out_desc.is_null() {
        set_thread_error("core_describe out_desc is NULL");
        return SF_ERR_INVALID_ARG;
    }
    // SAFETY: `out_desc` is non-null.
    let d = unsafe { &mut *out_desc };
    if let Err(code) = check_header(d.struct_size, d.abi_version, size_of::<SfModelDesc>()) {
        set_thread_error("invalid SfModelDesc header");
        return code;
    }
    *d = SfModelDesc {
        struct_size: size_of::<SfModelDesc>() as u32,
        abi_version: SF_ABI_VERSION,
        execution_kind: SF_EXEC_MULTIMODAL_LM,
        weight_format: SF_FMT_CUSTOM,
        physical_layers: 4,
        execution_steps: 4,
        vocab_size: MOCK_VOCAB_SIZE,
        max_seq_len: c.max_seq_len as u32,
        kv_page_tokens: DEFAULT_KV_PAGE_TOKENS,
        max_batch_slots: c.max_batch_slots as u32,
        max_draft_width: MOCK_MAX_DRAFT_WIDTH,
        vision_placement: SF_VISION_HOST_STAGED,
        state_flags: SF_STATE_PAGED_KV | SF_STATE_RECURRENT_SSM | SF_STATE_RECURRENT_REPLAY,
        core_cap_flags: SF_CORE_CAP_SLOT_COW
            | SF_CORE_CAP_SLOT_SPILL
            | SF_CORE_CAP_IN_MODEL_MTP
            | SF_CORE_CAP_EXT_DRAFTER
            | SF_CORE_CAP_VISION_ENCODE
            | SF_CORE_CAP_LOGITS_TOPK
            | SF_CORE_CAP_BATCHED_PREFILL
            | SF_CORE_CAP_DETERMINISTIC,
        weights_bytes: 1024 * 1024,
        kv_pool_bytes: (c.max_batch_slots * (c.max_seq_len + 1) * size_of::<u64>()) as u64,
        recurrent_pool_bytes: (c.max_batch_slots * size_of::<u64>()) as u64,
        scratch_arena_bytes: 64 * 1024,
        model_id: c.model_id,
    };
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_core_capabilities_json(
    core: *const SfCore,
    buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SfStatus {
    let Some(c) = (unsafe { core_ref(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    if out_len.is_null() {
        set_thread_error("core_capabilities_json out_len is NULL");
        return SF_ERR_INVALID_ARG;
    }
    let bytes = c.capabilities_json.as_bytes();
    // SAFETY: `out_len` is non-null.
    unsafe {
        *out_len = bytes.len();
    }
    if buf.is_null() || buf_cap < bytes.len() + 1 {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    // SAFETY: `buf` has at least `bytes.len() + 1` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
        *buf.add(bytes.len()) = 0;
    }
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_core_destroy(core: *mut SfCore) {
    if !core.is_null() {
        // SAFETY: Allocated via `Box::into_raw` in `mock_core_create`.
        drop(unsafe { Box::from_raw(core.cast::<MockCoreState>()) });
    }
}

pub(crate) unsafe extern "C" fn mock_core_last_error(core: *const SfCore) -> *const c_char {
    if core.is_null() {
        return thread_error_ptr();
    }
    // SAFETY: Non-null `SfCore*` points to a live `MockCoreState`.
    let c = unsafe { &*core.cast::<MockCoreState>() };
    let p = c.last_err.as_ptr();
    // SAFETY: `FixedErrorBuf::as_ptr` always points to a valid NUL-terminated buffer.
    if unsafe { *p } == 0 {
        return thread_error_ptr();
    }
    p
}

pub(crate) unsafe extern "C" fn mock_slot_alloc(
    core: *mut SfCore,
    out_slot_id: *mut u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if out_slot_id.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "slot_alloc out_slot_id is NULL");
    }
    for (idx, slot) in c.slots.iter_mut().enumerate() {
        if !slot.active {
            slot.active = true;
            slot.reset_contents();
            // SAFETY: `out_slot_id` is non-null.
            unsafe {
                *out_slot_id = idx as u32;
            }
            return SF_OK;
        }
    }
    fail_core(c, SF_ERR_NO_FREE_SLOTS, "all mock slots are active")
}

pub(crate) unsafe extern "C" fn mock_slot_free(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id is not active");
    }
    slot.active = false;
    slot.reset_contents();
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_reset(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id is not active");
    }
    slot.reset_contents();
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_clone_cow(
    core: *mut SfCore,
    src_slot_id: u32,
    prefix_tokens: u32,
    out_dst_slot_id: *mut u32,
) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if out_dst_slot_id.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "out_dst_slot_id is NULL");
    }
    let src_idx = src_slot_id as usize;
    let Some(src) = c.slots.get(src_idx) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "src_slot_id out of range");
    };
    if !src.active || src.spilled {
        return fail_core(c, SF_ERR_INVALID_SLOT, "src_slot_id is inactive or spilled");
    }
    let prefix = prefix_tokens as usize;
    if prefix > src.seq_len {
        return fail_core(
            c,
            SF_ERR_STATE_NOT_REPLAYABLE,
            "prefix_tokens exceeds src slot sequence length",
        );
    }
    let Some(dst_idx) = c.slots.iter().position(|s| !s.active) else {
        return fail_core(c, SF_ERR_NO_FREE_SLOTS, "no free slots for CoW clone");
    };

    let (src_ref, dst_ref) = if src_idx < dst_idx {
        let (left, right) = c.slots.split_at_mut(dst_idx);
        (&left[src_idx], &mut right[0])
    } else {
        let (left, right) = c.slots.split_at_mut(src_idx);
        (&right[0], &mut left[dst_idx])
    };
    dst_ref.active = true;
    dst_ref.reset_contents();
    dst_ref.seq_len = prefix;
    dst_ref.state_history[..=prefix].copy_from_slice(&src_ref.state_history[..=prefix]);
    // SAFETY: `out_dst_slot_id` is non-null.
    unsafe {
        *out_dst_slot_id = dst_idx as u32;
    }
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_snapshot(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active || slot.spilled {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot is inactive or spilled");
    }
    slot.has_snapshot = true;
    slot.snapshot_len = slot.seq_len;
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_commit_batch(
    core: *mut SfCore,
    slot_ids: *const u32,
    accepted_tokens: *const u32,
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
    if slot_ids.is_null() || accepted_tokens.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "slot_commit_batch NULL slice");
    }
    // SAFETY: Caller guarantees `slot_ids` and `accepted_tokens` have `n` items.
    let ids = unsafe { core::slice::from_raw_parts(slot_ids, n) };
    let acc = unsafe { core::slice::from_raw_parts(accepted_tokens, n) };

    // Preflight-validate all entries before mutating any slot state.
    for i in 0..n {
        let id = ids[i];
        let Some(slot) = c.slots.get(id as usize) else {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
        };
        if !slot.active || slot.spilled {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot is inactive or spilled");
        }
        if ids[..i].contains(&id) {
            return fail_core(
                c,
                SF_ERR_INVALID_ARG,
                "duplicate slot_id in slot_commit_batch",
            );
        }
        let k = acc[i] as usize;
        if !slot.pending_verify {
            return fail_core(
                c,
                SF_ERR_STATE_NOT_REPLAYABLE,
                "slot_commit_batch called without pending VERIFY_REPLAY",
            );
        }
        if k > slot.pending_verify_len {
            return fail_core(
                c,
                SF_ERR_INVALID_ARG,
                "accepted_tokens exceeds verified token count",
            );
        }
        if k > 0 && slot.pending_verify_base_len + k > c.max_seq_len {
            return fail_core(c, SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    for i in 0..n {
        let slot = &mut c.slots[ids[i] as usize];
        let k = acc[i] as usize;
        if k == 0 {
            slot.seq_len = slot.snapshot_len;
        } else {
            let base = slot.pending_verify_base_len;
            slot.state_history[base + 1..base + 1 + k]
                .copy_from_slice(&slot.pending_verify_states[..k]);
            slot.seq_len = base + k;
        }
        slot.pending_verify = false;
        slot.pending_verify_len = 0;
        slot.has_snapshot = false;
    }
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_rollback(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active || slot.spilled {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot is inactive or spilled");
    }
    if !slot.has_snapshot {
        return fail_core(
            c,
            SF_ERR_STATE_NOT_REPLAYABLE,
            "slot_rollback called without snapshot",
        );
    }
    slot.seq_len = slot.snapshot_len;
    slot.has_snapshot = false;
    slot.pending_verify = false;
    slot.pending_verify_len = 0;
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_spill(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot is not active");
    }
    slot.spilled = true;
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_restore(core: *mut SfCore, slot_id: u32) -> SfStatus {
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    let Some(slot) = c.slots.get_mut(slot_id as usize) else {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
    };
    if !slot.active {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot is not active");
    }
    slot.spilled = false;
    SF_OK
}

pub(crate) unsafe extern "C" fn mock_slot_stats(
    core: *const SfCore,
    out_stats: *mut SfSlotStats,
) -> SfStatus {
    let Some(c) = (unsafe { core_ref(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    if out_stats.is_null() {
        set_thread_error("slot_stats out_stats is NULL");
        return SF_ERR_INVALID_ARG;
    }
    // SAFETY: `out_stats` is non-null.
    let s = unsafe { &mut *out_stats };
    if let Err(code) = check_header(s.struct_size, s.abi_version, size_of::<SfSlotStats>()) {
        set_thread_error("invalid SfSlotStats header");
        return code;
    }
    let active = c.slots.iter().filter(|sl| sl.active).count() as u32;
    let spilled = c.slots.iter().filter(|sl| sl.active && sl.spilled).count() as u32;
    *s = SfSlotStats {
        struct_size: size_of::<SfSlotStats>() as u32,
        abi_version: SF_ABI_VERSION,
        active_slots: active,
        free_slots: (c.max_batch_slots as u32) - active,
        kv_pages_used: c.kv_pages_used(),
        kv_pages_total: c.kv_pages_total(),
        spilled_slots: spilled,
        _pad0: 0,
    };
    SF_OK
}
