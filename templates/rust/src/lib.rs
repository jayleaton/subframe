//! {{NAME}} — standalone Rust `cdylib` model core implementing `include/lmframe_core.h` v1.0.

mod abi;

use abi::{
    LMF_ABI_VERSION, LMF_ABI_VERSION_MAJOR, LMF_BACKEND_CPU_MOCK, LMF_BACKEND_CUDA,
    LMF_BACKEND_HIP, LMF_BACKEND_METAL, LMF_CORE_CAP_DETERMINISTIC, LMF_ERR_ABI_MISMATCH,
    LMF_ERR_BUFFER_TOO_SMALL, LMF_ERR_INVALID_ARG, LMF_ERR_INVALID_SLOT, LMF_ERR_NO_FREE_SLOTS,
    LMF_ERR_UNSUPPORTED, LMF_EXEC_CAUSAL_LM, LMF_FMT_CUSTOM, LMF_OK, LMF_STEP_DECODE,
    LMF_STEP_FLAG_PREFILL_NO_LOGITS, LMF_STEP_FLAG_RETURN_TOPK, LMF_STEP_FLAG_USE_MTP,
    LMF_STEP_PREFILL, LMF_STEP_VERIFY_REPLAY, LmfCoreCreateParams, LmfCoreVtableV1, LmfDeviceCaps,
    LmfIsaCaps, LmfModelDesc, LmfSlotStats, LmfStepInput, LmfStepOutput, LmfStepTelemetry,
    LmfWeightLoadParams,
};
use core::cell::RefCell;
use core::ffi::c_char;
use core::mem::size_of;
use core::ptr;

const MAX_SLOTS: usize = 16;
const VOCAB_SIZE: u32 = 32_768;
const MAX_SEQ_LEN: u32 = 4096;
const SELECTED_BACKEND: &str = "{{BACKEND}}";

const fn selected_backend_kind() -> u32 {
    match SELECTED_BACKEND.as_bytes() {
        b"cuda" => LMF_BACKEND_CUDA,
        b"hip" => LMF_BACKEND_HIP,
        b"metal" => LMF_BACKEND_METAL,
        _ => LMF_BACKEND_CPU_MOCK,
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
pub struct LmfCore {
    max_slots: u32,
    active_mask: u32,
    seq_lens: [u32; MAX_SLOTS],
    snap_lens: [u32; MAX_SLOTS],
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

fn fail_core(core: &mut LmfCore, code: i32, msg: &str) -> i32 {
    write_c_str(&mut core.last_error, msg);
    code
}

unsafe extern "C" fn probe_caps(
    device_index: u32,
    out_isa: *mut LmfIsaCaps,
    out_dev: *mut LmfDeviceCaps,
) -> i32 {
    set_thread_err("");
    if out_isa.is_null() || out_dev.is_null() {
        set_thread_err("probe_caps received NULL output pointer");
        return LMF_ERR_INVALID_ARG;
    }
    if device_index != 0 {
        set_thread_err("template core only exposes device 0");
        return LMF_ERR_INVALID_ARG;
    }
    unsafe {
        *out_isa = LmfIsaCaps {
            struct_size: size_of::<LmfIsaCaps>() as u32,
            abi_version: LMF_ABI_VERSION,
            backend_kind: selected_backend_kind(),
            arch_id: 0,
            arch_variant: 0,
            wave_size: selected_wave_size(),
            feature_flags: 0,
        };
        let mut dev = LmfDeviceCaps {
            struct_size: size_of::<LmfDeviceCaps>() as u32,
            abi_version: LMF_ABI_VERSION,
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
    LMF_OK
}

unsafe extern "C" fn core_create(
    params: *const LmfCoreCreateParams,
    out_core: *mut *mut LmfCore,
) -> i32 {
    set_thread_err("");
    if params.is_null() || out_core.is_null() {
        set_thread_err("core_create received NULL pointer");
        return LMF_ERR_INVALID_ARG;
    }
    let p = unsafe { &*params };
    if p.struct_size < size_of::<LmfCoreCreateParams>() as u32 {
        set_thread_err("LmfCoreCreateParams.struct_size too small");
        return LMF_ERR_INVALID_ARG;
    }
    if (p.abi_version >> 16) != LMF_ABI_VERSION_MAJOR {
        set_thread_err("ABI major version mismatch");
        return LMF_ERR_ABI_MISMATCH;
    }
    let max_slots = if p.max_batch_slots == 0 || p.max_batch_slots > MAX_SLOTS as u32 {
        MAX_SLOTS as u32
    } else {
        p.max_batch_slots
    };
    let core = Box::new(LmfCore {
        max_slots,
        active_mask: 0,
        seq_lens: [0; MAX_SLOTS],
        snap_lens: [0; MAX_SLOTS],
        last_error: [0; 128],
    });
    unsafe { *out_core = Box::into_raw(core) };
    LMF_OK
}

unsafe extern "C" fn core_load_weights(
    core: *mut LmfCore,
    params: *const LmfWeightLoadParams,
) -> i32 {
    if core.is_null() || params.is_null() || unsafe { (*params).model_dir.is_null() } {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    let p = unsafe { &*params };
    if p.struct_size < size_of::<LmfWeightLoadParams>() as u32 {
        return fail_core(c, LMF_ERR_INVALID_ARG, "LmfWeightLoadParams.struct_size too small");
    }
    if (p.abi_version >> 16) != LMF_ABI_VERSION_MAJOR {
        return fail_core(c, LMF_ERR_ABI_MISMATCH, "LmfWeightLoadParams ABI major mismatch");
    }
    c.last_error[0] = 0;
    LMF_OK
}

unsafe extern "C" fn core_describe(core: *const LmfCore, out_desc: *mut LmfModelDesc) -> i32 {
    if core.is_null() || out_desc.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &*core };
    let mut desc = LmfModelDesc {
        struct_size: size_of::<LmfModelDesc>() as u32,
        abi_version: LMF_ABI_VERSION,
        execution_kind: LMF_EXEC_CAUSAL_LM,
        weight_format: LMF_FMT_CUSTOM,
        physical_layers: 1,
        execution_steps: 1,
        vocab_size: VOCAB_SIZE,
        max_seq_len: MAX_SEQ_LEN,
        kv_page_tokens: 16,
        max_batch_slots: c.max_slots,
        max_draft_width: 0,
        vision_placement: 0,
        state_flags: 0,
        core_cap_flags: LMF_CORE_CAP_DETERMINISTIC,
        weights_bytes: 0,
        kv_pool_bytes: 0,
        recurrent_pool_bytes: 0,
        scratch_arena_bytes: 0,
        model_id: [0; 64],
    };
    write_c_str(&mut desc.model_id, "{{NAME}}");
    unsafe { *out_desc = desc };
    LMF_OK
}

unsafe extern "C" fn core_capabilities_json(
    core: *const LmfCore,
    buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if core.is_null() || out_len.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    unsafe { *out_len = CAPABILITIES_JSON.len() };
    if buf.is_null() || buf_cap < CAPABILITIES_JSON.len() + 1 {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    unsafe {
        ptr::copy_nonoverlapping(
            CAPABILITIES_JSON.as_ptr().cast::<c_char>(),
            buf,
            CAPABILITIES_JSON.len(),
        );
        *buf.add(CAPABILITIES_JSON.len()) = 0;
    }
    LMF_OK
}

unsafe extern "C" fn core_destroy(core: *mut LmfCore) {
    if !core.is_null() {
        drop(unsafe { Box::from_raw(core) });
    }
}

unsafe extern "C" fn core_last_error(core: *const LmfCore) -> *const c_char {
    if core.is_null() {
        THREAD_ERR.with(|buf| buf.borrow().as_ptr())
    } else {
        unsafe { (*core).last_error.as_ptr() }
    }
}

unsafe extern "C" fn slot_alloc(core: *mut LmfCore, out_slot_id: *mut u32) -> i32 {
    if core.is_null() || out_slot_id.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    for i in 0..c.max_slots {
        if (c.active_mask & (1u32 << i)) == 0 {
            c.active_mask |= 1u32 << i;
            c.seq_lens[i as usize] = 0;
            c.snap_lens[i as usize] = 0;
            unsafe { *out_slot_id = i };
            return LMF_OK;
        }
    }
    fail_core(c, LMF_ERR_NO_FREE_SLOTS, "no free slots")
}

unsafe extern "C" fn slot_free(core: *mut LmfCore, slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots {
        return LMF_ERR_INVALID_SLOT;
    }
    c.active_mask &= !(1u32 << slot_id);
    c.seq_lens[slot_id as usize] = 0;
    c.snap_lens[slot_id as usize] = 0;
    LMF_OK
}

unsafe extern "C" fn slot_reset(core: *mut LmfCore, slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots {
        return LMF_ERR_INVALID_SLOT;
    }
    c.seq_lens[slot_id as usize] = 0;
    c.snap_lens[slot_id as usize] = 0;
    LMF_OK
}

unsafe extern "C" fn slot_clone_cow(
    core: *mut LmfCore,
    _src: u32,
    _prefix: u32,
    _dst: *mut u32,
) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    fail_core(
        unsafe { &mut *core },
        LMF_ERR_UNSUPPORTED,
        "slot_clone_cow not implemented in starter core",
    )
}

unsafe extern "C" fn slot_snapshot(core: *mut LmfCore, slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots {
        return LMF_ERR_INVALID_SLOT;
    }
    c.snap_lens[slot_id as usize] = c.seq_lens[slot_id as usize];
    LMF_OK
}

unsafe extern "C" fn slot_commit_batch(
    core: *mut LmfCore,
    slot_ids: *const u32,
    accepted: *const u32,
    num_slots: u32,
) -> i32 {
    if core.is_null() || (num_slots > 0 && (slot_ids.is_null() || accepted.is_null())) {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    for i in 0..num_slots as usize {
        let id = unsafe { *slot_ids.add(i) };
        if id >= c.max_slots {
            return LMF_ERR_INVALID_SLOT;
        }
        c.seq_lens[id as usize] =
            c.snap_lens[id as usize].saturating_add(unsafe { *accepted.add(i) });
    }
    LMF_OK
}

unsafe extern "C" fn slot_rollback(core: *mut LmfCore, slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    if slot_id >= c.max_slots {
        return LMF_ERR_INVALID_SLOT;
    }
    c.seq_lens[slot_id as usize] = c.snap_lens[slot_id as usize];
    LMF_OK
}

unsafe extern "C" fn slot_spill(core: *mut LmfCore, _slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    fail_core(
        unsafe { &mut *core },
        LMF_ERR_UNSUPPORTED,
        "slot_spill not implemented in starter core",
    )
}

unsafe extern "C" fn slot_restore(core: *mut LmfCore, _slot_id: u32) -> i32 {
    if core.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    fail_core(
        unsafe { &mut *core },
        LMF_ERR_UNSUPPORTED,
        "slot_restore not implemented in starter core",
    )
}

unsafe extern "C" fn slot_stats(core: *const LmfCore, out_stats: *mut LmfSlotStats) -> i32 {
    if core.is_null() || out_stats.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &*core };
    let active = c.active_mask.count_ones();
    unsafe {
        *out_stats = LmfSlotStats {
            struct_size: size_of::<LmfSlotStats>() as u32,
            abi_version: LMF_ABI_VERSION,
            active_slots: active,
            free_slots: c.max_slots.saturating_sub(active),
            kv_pages_used: 0,
            kv_pages_total: 0,
            spilled_slots: 0,
            _pad0: 0,
        };
    }
    LMF_OK
}

unsafe extern "C" fn step(
    core: *mut LmfCore,
    input: *const LmfStepInput,
    output: *mut LmfStepOutput,
    opt_tel: *mut LmfStepTelemetry,
) -> i32 {
    if core.is_null() || input.is_null() || output.is_null() {
        return LMF_ERR_INVALID_ARG;
    }
    let c = unsafe { &mut *core };
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    if inp.struct_size < size_of::<LmfStepInput>() as u32
        || out.struct_size < size_of::<LmfStepOutput>() as u32
    {
        return fail_core(c, LMF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if (inp.abi_version >> 16) != LMF_ABI_VERSION_MAJOR
        || (out.abi_version >> 16) != LMF_ABI_VERSION_MAJOR
    {
        return fail_core(c, LMF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if !opt_tel.is_null() {
        let tel = unsafe { &*opt_tel };
        if tel.struct_size < size_of::<LmfStepTelemetry>() as u32 {
            return fail_core(c, LMF_ERR_INVALID_ARG, "LmfStepTelemetry.struct_size too small");
        }
        if (tel.abi_version >> 16) != LMF_ABI_VERSION_MAJOR {
            return fail_core(c, LMF_ERR_ABI_MISMATCH, "LmfStepTelemetry ABI major mismatch");
        }
    }
    if (inp.flags & (LMF_STEP_FLAG_RETURN_TOPK | LMF_STEP_FLAG_USE_MTP)) != 0 {
        return fail_core(
            c,
            LMF_ERR_UNSUPPORTED,
            "LMF_STEP_FLAG_RETURN_TOPK and LMF_STEP_FLAG_USE_MTP are not implemented in starter core",
        );
    }
    if inp.mode != LMF_STEP_PREFILL
        && inp.mode != LMF_STEP_DECODE
        && inp.mode != LMF_STEP_VERIFY_REPLAY
    {
        return fail_core(c, LMF_ERR_INVALID_ARG, "unknown LmfStepMode");
    }
    let n = inp.num_slots as usize;
    if n == 0 {
        if inp.total_tokens != 0 {
            return fail_core(c, LMF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if !opt_tel.is_null() {
            let tel = unsafe { &mut *opt_tel };
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.phases_written = 0;
        }
        return LMF_OK;
    }
    if inp.slot_ids.is_null() || inp.pos_offsets.is_null() || inp.row_counts.is_null() {
        return fail_core(c, LMF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    // Preflight all slots, row counts, bounds, and output capacities before mutating state.
    let mut total_rows: u64 = 0;
    for i in 0..n {
        let id = unsafe { *inp.slot_ids.add(i) };
        let rc = unsafe { *inp.row_counts.add(i) };
        let pos = unsafe { *inp.pos_offsets.add(i) };
        if id >= c.max_slots || (c.active_mask & (1u32 << id)) == 0 {
            return fail_core(c, LMF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if inp.mode == LMF_STEP_DECODE {
            if rc != 1 {
                return fail_core(c, LMF_ERR_INVALID_ARG, "LMF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if rc == 0 {
            return fail_core(c, LMF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if pos > MAX_SEQ_LEN || rc > MAX_SEQ_LEN - pos {
            return fail_core(c, LMF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows = total_rows.saturating_add(u64::from(rc));
    }
    if total_rows != u64::from(inp.total_tokens) {
        return fail_core(c, LMF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if total_rows > 0 && inp.token_ids.is_null() {
        return fail_core(c, LMF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    let required_out: u64 = if inp.mode == LMF_STEP_VERIFY_REPLAY {
        total_rows
    } else if inp.mode == LMF_STEP_DECODE || (inp.flags & LMF_STEP_FLAG_PREFILL_NO_LOGITS) == 0 {
        n as u64
    } else {
        0
    };
    if required_out > 0 && (out.out_tokens.is_null() || u64::from(out.out_tokens_cap) < required_out)
    {
        return fail_core(c, LMF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    let mut cursor: usize = 0;
    for i in 0..n {
        let id = unsafe { *inp.slot_ids.add(i) };
        let rc = unsafe { *inp.row_counts.add(i) } as usize;
        if inp.mode == LMF_STEP_VERIFY_REPLAY {
            c.snap_lens[id as usize] = c.seq_lens[id as usize];
            for r in 0..rc {
                let idx = cursor.wrapping_add(r);
                let tok = unsafe { *inp.token_ids.add(idx) };
                unsafe { *out.out_tokens.add(idx) = tok.wrapping_add(1) % VOCAB_SIZE };
            }
        } else if required_out > 0 {
            let last_tok = unsafe { *inp.token_ids.add(cursor.wrapping_add(rc - 1)) };
            unsafe { *out.out_tokens.add(i) = last_tok.wrapping_add(1) % VOCAB_SIZE };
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
    LMF_OK
}

static CORE_VTABLE_V1: LmfCoreVtableV1 = LmfCoreVtableV1 {
    struct_size: size_of::<LmfCoreVtableV1>() as u32,
    abi_version: LMF_ABI_VERSION,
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
    vision_encode: None,
    vision_span_free: None,
};

#[unsafe(no_mangle)]
pub extern "C" fn lmf_core_export_v1() -> *const LmfCoreVtableV1 {
    &CORE_VTABLE_V1
}
