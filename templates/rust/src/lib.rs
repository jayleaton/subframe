//! {{NAME}} — standalone Rust `cdylib` model core implementing `include/subframe_core.h` v1.0.

mod abi;

use abi::{
    SF_ABI_VERSION, SF_ABI_VERSION_MAJOR, SF_BACKEND_CPU_MOCK, SF_BACKEND_CUDA,
    SF_BACKEND_HIP, SF_BACKEND_METAL, SF_CORE_CAP_DETERMINISTIC, SF_ERR_ABI_MISMATCH,
    SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INVALID_ARG, SF_ERR_INVALID_SLOT, SF_ERR_NO_FREE_SLOTS,
    SF_ERR_STATE_NOT_REPLAYABLE, SF_ERR_UNSUPPORTED, SF_EXEC_CAUSAL_LM, SF_FMT_CUSTOM, SF_OK,
    SF_STEP_DECODE, SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_DETERMINISTIC,
    SF_STEP_FLAG_PREFILL_NO_LOGITS, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, SfCoreCreateParams,
    SfCoreVtableV1, SfDeviceCaps, SfIsaCaps, SfModelDesc, SfSlotStats, SfStepInput, SfStepOutput,
    SfStepTelemetry, SfWeightLoadParams,
};
use core::cell::RefCell;
use core::ffi::c_char;
use core::mem::size_of;
use core::ptr;

const MAX_SLOTS: usize = 16;
const VOCAB_SIZE: u32 = 32_768;
const MAX_SEQ_LEN: u32 = 4096;
const SUPPORTED_STEP_FLAGS: u32 =
    SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_CAPTURE_PHASE | SF_STEP_FLAG_PREFILL_NO_LOGITS;
const SELECTED_BACKEND: &str = "{{BACKEND}}";

const fn selected_backend_kind() -> u32 {
    match SELECTED_BACKEND.as_bytes() {
        b"cuda" => SF_BACKEND_CUDA,
        b"hip" => SF_BACKEND_HIP,
        b"metal" => SF_BACKEND_METAL,
        _ => SF_BACKEND_CPU_MOCK,
    }
}

const fn selected_wave_size() -> u32 {
    match SELECTED_BACKEND.as_bytes() {
        b"cuda" | b"hip" | b"metal" => 32,
        _ => 1,
    }
}

const fn selected_device_name() -> &'static str {
    match SELECTED_BACKEND.as_bytes() {
        b"cuda" => "cuda-rust-template-device",
        b"hip" => "hip-rust-template-device",
        b"metal" => "metal-rust-template-device",
        _ => "cpu-rust-template-device",
    }
}

const CAPABILITIES_JSON: &[u8] = match SELECTED_BACKEND.as_bytes() {
    b"cuda" => b"{\"backend\":\"cuda\",\"lang\":\"rust\",\"model_id\":\"{{NAME}}\"}",
    b"hip" => b"{\"backend\":\"hip\",\"lang\":\"rust\",\"model_id\":\"{{NAME}}\"}",
    b"metal" => b"{\"backend\":\"metal\",\"lang\":\"rust\",\"model_id\":\"{{NAME}}\"}",
    _ => b"{\"backend\":\"cpu_mock\",\"lang\":\"rust\",\"model_id\":\"{{NAME}}\"}",
};

#[repr(C)]
pub struct SfCore {
    max_slots: u32,
    active_mask: u32,
    seq_lens: [u32; MAX_SLOTS],
    snap_lens: [u32; MAX_SLOTS],
    verified_counts: [u32; MAX_SLOTS],
    last_error: [c_char; 128],
}

thread_local! {
    static THREAD_ERR: RefCell<[c_char; 128]> = const { RefCell::new([0; 128]) };
}

fn write_c_str(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    let n = src.len().min(dst.len().saturating_sub(1));
    for (slot, &b) in dst.iter_mut().take(n).zip(src.as_bytes().iter()) {
        *slot = b as c_char;
    }
}

fn set_thread_err(msg: &str) {
    THREAD_ERR.with(|buf| write_c_str(&mut buf.borrow_mut()[..], msg));
}

fn fail_core(core: &mut SfCore, code: i32, msg: &str) -> i32 {
    write_c_str(&mut core.last_error, msg);
    code
}

fn check_out_header(struct_size: u32, abi_version: u32, min_size: usize) -> i32 {
    if struct_size < min_size as u32 {
        return SF_ERR_INVALID_ARG;
    }
    if abi_version != 0 && (abi_version >> 16) != SF_ABI_VERSION_MAJOR {
        return SF_ERR_ABI_MISMATCH;
    }
    SF_OK
}

unsafe extern "C" fn probe_caps(
    device_index: u32,
    out_isa: *mut SfIsaCaps,
    out_dev: *mut SfDeviceCaps,
) -> i32 {
    set_thread_err("");
    if out_isa.is_null() || out_dev.is_null() {
        set_thread_err("probe_caps received NULL output pointer");
        return SF_ERR_INVALID_ARG;
    }
    let st = check_out_header(unsafe { (*out_isa).struct_size }, unsafe { (*out_isa).abi_version }, size_of::<SfIsaCaps>());
    if st != SF_OK {
        set_thread_err("invalid SfIsaCaps header");
        return st;
    }
    let st = check_out_header(unsafe { (*out_dev).struct_size }, unsafe { (*out_dev).abi_version }, size_of::<SfDeviceCaps>());
    if st != SF_OK {
        set_thread_err("invalid SfDeviceCaps header");
        return st;
    }
    if device_index != 0 {
        set_thread_err("template core only exposes device 0");
        return SF_ERR_INVALID_ARG;
    }
    unsafe {
        *out_isa = SfIsaCaps {
            struct_size: size_of::<SfIsaCaps>() as u32,
            abi_version: SF_ABI_VERSION,
            backend_kind: selected_backend_kind(),
            arch_id: 0,
            arch_variant: 0,
            wave_size: selected_wave_size(),
            feature_flags: 0,
        };
        let mut dev = SfDeviceCaps {
            struct_size: size_of::<SfDeviceCaps>() as u32,
            abi_version: SF_ABI_VERSION,
            device_index: 0,
            sm_or_cu_count: 1,
            os_major: 0,
            os_minor: 0,
            vram_bytes: 0,
            uma_carveout_bytes: 0,
            l2_bytes: 0,
            mem_bw_gbps_x10: 0,
            runtime_flags: 0,
            device_name: [0; 64],
        };
        write_c_str(&mut dev.device_name, selected_device_name());
        *out_dev = dev;
    }
    SF_OK
}

unsafe extern "C" fn core_create(
    params: *const SfCoreCreateParams,
    out_core: *mut *mut SfCore,
) -> i32 {
    set_thread_err("");
    if params.is_null() || out_core.is_null() {
        set_thread_err("core_create received NULL pointer");
        return SF_ERR_INVALID_ARG;
    }
    let p = unsafe { &*params };
    if p.struct_size < size_of::<SfCoreCreateParams>() as u32 {
        set_thread_err("SfCoreCreateParams.struct_size too small");
        return SF_ERR_INVALID_ARG;
    }
    if (p.abi_version >> 16) != SF_ABI_VERSION_MAJOR {
        set_thread_err("ABI major version mismatch");
        return SF_ERR_ABI_MISMATCH;
    }
    let max_slots = if p.max_batch_slots == 0 || p.max_batch_slots > MAX_SLOTS as u32 {
        MAX_SLOTS as u32
    } else {
        p.max_batch_slots
    };
    let core = Box::new(SfCore {
        max_slots,
        active_mask: 0,
        seq_lens: [0; MAX_SLOTS],
        snap_lens: [0; MAX_SLOTS],
        verified_counts: [0; MAX_SLOTS],
        last_error: [0; 128],
    });
    unsafe { *out_core = Box::into_raw(core) };
    SF_OK
}

unsafe extern "C" fn core_load_weights(
    core: *mut SfCore,
    params: *const SfWeightLoadParams,
) -> i32 {
    if core.is_null() || params.is_null() || unsafe { (*params).model_dir.is_null() } {
        return SF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    let p = unsafe { &*params };
    if p.struct_size < size_of::<SfWeightLoadParams>() as u32 {
        return fail_core(c, SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if (p.abi_version >> 16) != SF_ABI_VERSION_MAJOR {
        return fail_core(c, SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    c.last_error[0] = 0;
    SF_OK
}

unsafe extern "C" fn core_describe(core: *const SfCore, out_desc: *mut SfModelDesc) -> i32 {
    if core.is_null() || out_desc.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    let st = check_out_header(unsafe { (*out_desc).struct_size }, unsafe { (*out_desc).abi_version }, size_of::<SfModelDesc>());
    if st != SF_OK {
        return st;
    }
    let c = unsafe { &*core };
    let mut desc = SfModelDesc {
        struct_size: size_of::<SfModelDesc>() as u32,
        abi_version: SF_ABI_VERSION,
        execution_kind: SF_EXEC_CAUSAL_LM,
        weight_format: SF_FMT_CUSTOM,
        physical_layers: 1,
        execution_steps: 1,
        vocab_size: VOCAB_SIZE,
        max_seq_len: MAX_SEQ_LEN,
        kv_page_tokens: 16,
        max_batch_slots: c.max_slots,
        max_draft_width: 0,
        vision_placement: 0,
        state_flags: 0,
        core_cap_flags: SF_CORE_CAP_DETERMINISTIC,
        weights_bytes: 0,
        kv_pool_bytes: 0,
        recurrent_pool_bytes: 0,
        scratch_arena_bytes: 0,
        model_id: [0; 64],
    };
    write_c_str(&mut desc.model_id, "{{NAME}}");
    unsafe { *out_desc = desc };
    SF_OK
}

unsafe extern "C" fn core_capabilities_json(
    core: *const SfCore,
    buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if core.is_null() || out_len.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    unsafe { *out_len = CAPABILITIES_JSON.len() };
    if buf.is_null() || buf_cap < CAPABILITIES_JSON.len() + 1 {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    unsafe {
        ptr::copy_nonoverlapping(
            CAPABILITIES_JSON.as_ptr().cast::<c_char>(),
            buf,
            CAPABILITIES_JSON.len(),
        );
        *buf.add(CAPABILITIES_JSON.len()) = 0;
    }
    SF_OK
}

unsafe extern "C" fn core_destroy(core: *mut SfCore) {
    if !core.is_null() {
        drop(unsafe { Box::from_raw(core) });
    }
}

unsafe extern "C" fn core_last_error(core: *const SfCore) -> *const c_char {
    if core.is_null() {
        THREAD_ERR.with(|buf| buf.borrow().as_ptr())
    } else {
        unsafe { (*core).last_error.as_ptr() }
    }
}

unsafe extern "C" fn slot_alloc(core: *mut SfCore, out_slot_id: *mut u32) -> i32 {
    if core.is_null() || out_slot_id.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    for i in 0..c.max_slots {
        if (c.active_mask & (1u32 << i)) == 0 {
            c.active_mask |= 1u32 << i;
            c.seq_lens[i as usize] = 0;
            c.snap_lens[i as usize] = 0;
            c.verified_counts[i as usize] = 0;
            unsafe { *out_slot_id = i };
            return SF_OK;
        }
    }
    fail_core(c, SF_ERR_NO_FREE_SLOTS, "no free slots")
}

unsafe extern "C" fn slot_free(core: *mut SfCore, slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots || (c.active_mask & (1u32 << slot_id)) == 0 {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    c.active_mask &= !(1u32 << slot_id);
    c.seq_lens[slot_id as usize] = 0;
    c.snap_lens[slot_id as usize] = 0;
    c.verified_counts[slot_id as usize] = 0;
    SF_OK
}

unsafe extern "C" fn slot_reset(core: *mut SfCore, slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots || (c.active_mask & (1u32 << slot_id)) == 0 {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    c.seq_lens[slot_id as usize] = 0;
    c.snap_lens[slot_id as usize] = 0;
    c.verified_counts[slot_id as usize] = 0;
    SF_OK
}

unsafe extern "C" fn slot_clone_cow(core: *mut SfCore, _s: u32, _p: u32, _d: *mut u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    fail_core(unsafe { &mut *core }, SF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core")
}

unsafe extern "C" fn slot_snapshot(core: *mut SfCore, slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots || (c.active_mask & (1u32 << slot_id)) == 0 {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    c.snap_lens[slot_id as usize] = c.seq_lens[slot_id as usize];
    SF_OK
}

unsafe extern "C" fn slot_commit_batch(
    core: *mut SfCore,
    slot_ids: *const u32,
    accepted: *const u32,
    num_slots: u32,
) -> i32 {
    if core.is_null() || (num_slots > 0 && (slot_ids.is_null() || accepted.is_null())) {
        return SF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    let n = num_slots as usize;
    // Preflight all entries before mutating any slot so failures leave state untouched.
    for i in 0..n {
        let id = unsafe { *slot_ids.add(i) };
        let acc = unsafe { *accepted.add(i) };
        if id >= c.max_slots || (c.active_mask & (1u32 << id)) == 0 {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        for j in 0..i {
            if unsafe { *slot_ids.add(j) } == id {
                return fail_core(c, SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
            }
        }
        let idx = id as usize;
        if c.verified_counts[idx] == 0 {
            return fail_core(c, SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        }
        if acc > c.verified_counts[idx] {
            return fail_core(c, SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        }
        if c.snap_lens[idx] > MAX_SEQ_LEN || acc > MAX_SEQ_LEN - c.snap_lens[idx] {
            return fail_core(c, SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    for i in 0..n {
        let idx = unsafe { *slot_ids.add(i) } as usize;
        c.seq_lens[idx] = c.snap_lens[idx] + unsafe { *accepted.add(i) };
        c.verified_counts[idx] = 0;
    }
    SF_OK
}

unsafe extern "C" fn slot_rollback(core: *mut SfCore, slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots || (c.active_mask & (1u32 << slot_id)) == 0 {
        return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    c.seq_lens[slot_id as usize] = c.snap_lens[slot_id as usize];
    c.verified_counts[slot_id as usize] = 0;
    SF_OK
}

unsafe extern "C" fn slot_spill(core: *mut SfCore, _slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    fail_core(unsafe { &mut *core }, SF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core")
}

unsafe extern "C" fn slot_restore(core: *mut SfCore, _slot_id: u32) -> i32 {
    if core.is_null() { return SF_ERR_INVALID_ARG; }
    fail_core(unsafe { &mut *core }, SF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core")
}

unsafe extern "C" fn slot_stats(core: *const SfCore, out_stats: *mut SfSlotStats) -> i32 {
    if core.is_null() || out_stats.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    let st = check_out_header(unsafe { (*out_stats).struct_size }, unsafe { (*out_stats).abi_version }, size_of::<SfSlotStats>());
    if st != SF_OK {
        return st;
    }
    let c = unsafe { &*core };
    let active = c.active_mask.count_ones();
    unsafe {
        *out_stats = SfSlotStats {
            struct_size: size_of::<SfSlotStats>() as u32,
            abi_version: SF_ABI_VERSION,
            active_slots: active,
            free_slots: c.max_slots.saturating_sub(active),
            kv_pages_used: 0,
            kv_pages_total: 0,
            spilled_slots: 0,
            _pad0: 0,
        };
    }
    SF_OK
}

unsafe extern "C" fn step(
    core: *mut SfCore,
    input: *const SfStepInput,
    output: *mut SfStepOutput,
    opt_tel: *mut SfStepTelemetry,
) -> i32 {
    if core.is_null() || input.is_null() || output.is_null() {
        return SF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    if inp.struct_size < size_of::<SfStepInput>() as u32
        || out.struct_size < size_of::<SfStepOutput>() as u32
    {
        return fail_core(c, SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if (inp.abi_version >> 16) != SF_ABI_VERSION_MAJOR
        || (out.abi_version >> 16) != SF_ABI_VERSION_MAJOR
    {
        return fail_core(c, SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if !opt_tel.is_null() {
        let tel = unsafe { &*opt_tel };
        if tel.struct_size < size_of::<SfStepTelemetry>() as u32 {
            return fail_core(c, SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        }
        if (tel.abi_version >> 16) != SF_ABI_VERSION_MAJOR {
            return fail_core(c, SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
        }
    }
    if (inp.flags & !SUPPORTED_STEP_FLAGS) != 0 {
        return fail_core(
            c,
            SF_ERR_UNSUPPORTED,
            "unsupported or unknown SF_STEP_FLAG_* bit in starter core",
        );
    }
    if inp.mode != SF_STEP_PREFILL
        && inp.mode != SF_STEP_DECODE
        && inp.mode != SF_STEP_VERIFY_REPLAY
    {
        return fail_core(c, SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    let n = inp.num_slots as usize;
    if n == 0 {
        if inp.total_tokens != 0 {
            return fail_core(c, SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if !opt_tel.is_null() {
            let tel = unsafe { &mut *opt_tel };
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.phases_written = 0;
        }
        return SF_OK;
    }
    if inp.slot_ids.is_null() || inp.pos_offsets.is_null() || inp.row_counts.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    // Preflight all slots, row counts, bounds, and output capacities before mutating state.
    let mut total_rows: u64 = 0;
    for i in 0..n {
        let id = unsafe { *inp.slot_ids.add(i) };
        let rc = unsafe { *inp.row_counts.add(i) };
        let pos = unsafe { *inp.pos_offsets.add(i) };
        if id >= c.max_slots || (c.active_mask & (1u32 << id)) == 0 {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if inp.mode == SF_STEP_DECODE {
            if rc != 1 {
                return fail_core(c, SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if rc == 0 {
            return fail_core(c, SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if pos > MAX_SEQ_LEN || rc > MAX_SEQ_LEN - pos {
            return fail_core(c, SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows = total_rows.saturating_add(u64::from(rc));
    }
    if total_rows != u64::from(inp.total_tokens) {
        return fail_core(c, SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if total_rows > 0 && inp.token_ids.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    let required_out: u64 = if inp.mode == SF_STEP_VERIFY_REPLAY {
        total_rows
    } else if inp.mode == SF_STEP_DECODE || (inp.flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0 {
        n as u64
    } else {
        0
    };
    if required_out > 0 && (out.out_tokens.is_null() || u64::from(out.out_tokens_cap) < required_out)
    {
        return fail_core(c, SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    let mut cursor: usize = 0;
    for i in 0..n {
        let id = unsafe { *inp.slot_ids.add(i) };
        let rc = unsafe { *inp.row_counts.add(i) } as usize;
        if inp.mode == SF_STEP_VERIFY_REPLAY {
            c.snap_lens[id as usize] = c.seq_lens[id as usize];
            c.verified_counts[id as usize] = rc as u32;
            for r in 0..rc {
                let idx = cursor.wrapping_add(r);
                let tok = unsafe { *inp.token_ids.add(idx) };
                unsafe { *out.out_tokens.add(idx) = tok.wrapping_add(1) % VOCAB_SIZE };
            }
        } else {
            c.verified_counts[id as usize] = 0;
            if required_out > 0 {
                let last_tok = unsafe { *inp.token_ids.add(cursor.wrapping_add(rc - 1)) };
                unsafe { *out.out_tokens.add(i) = last_tok.wrapping_add(1) % VOCAB_SIZE };
            }
        }
        c.seq_lens[id as usize] = unsafe { *inp.pos_offsets.add(i) }.saturating_add(rc as u32);
        cursor = cursor.saturating_add(rc);
    }

    if !opt_tel.is_null() {
        let tel = unsafe { &mut *opt_tel };
        tel.graphs_replayed = 0;
        tel.total_launches = 1;
        tel.phases_written = 0;
    }
    SF_OK
}

static CORE_VTABLE_V1: SfCoreVtableV1 = SfCoreVtableV1 {
    struct_size: size_of::<SfCoreVtableV1>() as u32,
    abi_version: SF_ABI_VERSION,
    probe_caps: Some(probe_caps),
    core_create: Some(core_create),
    core_load_weights: Some(core_load_weights),
    core_describe: Some(core_describe),
    core_capabilities_json: Some(core_capabilities_json),
    core_destroy: Some(core_destroy),
    core_last_error: Some(core_last_error),
    slot_alloc: Some(slot_alloc),
    slot_free: Some(slot_free),
    slot_reset: Some(slot_reset),
    slot_clone_cow: Some(slot_clone_cow),
    slot_snapshot: Some(slot_snapshot),
    slot_commit_batch: Some(slot_commit_batch),
    slot_rollback: Some(slot_rollback),
    slot_spill: Some(slot_spill),
    slot_restore: Some(slot_restore),
    slot_stats: Some(slot_stats),
    step: Some(step),
    draft_load: None,
    draft_destroy: None,
    draft_reset_slot: None,
    draft_clone_slot: None,
    draft_absorb: None,
    draft_propose: None,
    draft_spill: None,
    draft_restore: None,
    vision_encode: None,
    vision_span_free: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn sf_core_export_v1() -> *const SfCoreVtableV1 {
    &CORE_VTABLE_V1
}
