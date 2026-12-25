//! `#[repr(C)]` bindings mirroring `include/lmframe_core.h` v1.0.

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

pub const LMF_ABI_VERSION_MAJOR: u32 = 1;
pub const LMF_ABI_VERSION_MINOR: u32 = 0;
pub const LMF_ABI_VERSION: u32 = (LMF_ABI_VERSION_MAJOR << 16) | LMF_ABI_VERSION_MINOR;

pub const LMF_OK: i32 = 0;
pub const LMF_ERR_INVALID_ARG: i32 = -1;
pub const LMF_ERR_ABI_MISMATCH: i32 = -2;
pub const LMF_ERR_NO_FREE_SLOTS: i32 = -4;
pub const LMF_ERR_INVALID_SLOT: i32 = -5;
pub const LMF_ERR_UNSUPPORTED: i32 = -6;
pub const LMF_ERR_BUFFER_TOO_SMALL: i32 = -11;

pub const LMF_BACKEND_CPU_MOCK: u32 = 0;
pub const LMF_BACKEND_CUDA: u32 = 1;
pub const LMF_BACKEND_HIP: u32 = 2;
pub const LMF_BACKEND_METAL: u32 = 3;
pub const LMF_EXEC_CAUSAL_LM: u32 = 0;
pub const LMF_FMT_CUSTOM: u32 = 255;
pub const LMF_CORE_CAP_DETERMINISTIC: u64 = 1 << 7;
pub const LMF_STEP_VERIFY_REPLAY: u32 = 2;
pub const LMF_STEP_FLAG_USE_MTP: u32 = 1 << 1;
pub const LMF_STEP_FLAG_RETURN_TOPK: u32 = 1 << 2;
pub const LMF_STEP_FLAG_PREFILL_NO_LOGITS: u32 = 1 << 5;

#[repr(C)]
pub struct LmfDrafter {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct LmfVisionSpan {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct LmfIsaCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub backend_kind: u32,
    pub arch_id: u32,
    pub arch_variant: u32,
    pub wave_size: u32,
    pub feature_flags: u64,
}

#[repr(C)]
pub struct LmfDeviceCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub device_index: u32,
    pub sm_or_cu_count: u32,
    pub os_major: u32,
    pub os_minor: u32,
    pub vram_bytes: u64,
    pub uma_carveout_bytes: u64,
    pub l2_bytes: u64,
    pub mem_bw_gbps_x10: u64,
    pub runtime_flags: u64,
    pub device_name: [c_char; 64],
}

#[repr(C)]
pub struct LmfTopologyConfig {
    pub struct_size: u32,
    pub abi_version: u32,
    pub tp_size: u32,
    pub pp_size: u32,
    pub ep_size: u32,
    pub tp_rank: u32,
    pub pp_rank: u32,
    pub ep_rank: u32,
    pub world_size: u32,
    pub global_rank: u32,
    pub comm_transport: u32,
    pub kv_group_mode: u32,
    pub kv_group_start: u32,
    pub kv_group_count: u32,
    pub rendezvous_port: u32,
    pub _pad0: u32,
    pub rendezvous_addr: *const c_char,
    pub comm_ext: *const c_void,
}

#[repr(C)]
pub struct LmfModelDesc {
    pub struct_size: u32,
    pub abi_version: u32,
    pub execution_kind: u32,
    pub weight_format: u32,
    pub physical_layers: u32,
    pub execution_steps: u32,
    pub vocab_size: u32,
    pub max_seq_len: u32,
    pub kv_page_tokens: u32,
    pub max_batch_slots: u32,
    pub max_draft_width: u32,
    pub vision_placement: u32,
    pub state_flags: u64,
    pub core_cap_flags: u64,
    pub weights_bytes: u64,
    pub kv_pool_bytes: u64,
    pub recurrent_pool_bytes: u64,
    pub scratch_arena_bytes: u64,
    pub model_id: [c_char; 64],
}

#[repr(C)]
pub struct LmfCoreCreateParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub device_index: u32,
    pub max_batch_slots: u32,
    pub max_seq_len: u32,
    pub flags: u32,
    pub topology: *const LmfTopologyConfig,
    pub core_options_json: *const c_char,
}

#[repr(C)]
pub struct LmfWeightLoadParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub model_dir: *const c_char,
    pub aux_dir: *const c_char,
    pub spill_dir: *const c_char,
}

#[repr(C)]
pub struct LmfSlotStats {
    pub struct_size: u32,
    pub abi_version: u32,
    pub active_slots: u32,
    pub free_slots: u32,
    pub kv_pages_used: u32,
    pub kv_pages_total: u32,
    pub spilled_slots: u32,
    pub _pad0: u32,
}

#[repr(C)]
pub struct LmfStepInput {
    pub struct_size: u32,
    pub abi_version: u32,
    pub mode: u32,
    pub flags: u32,
    pub num_slots: u32,
    pub total_tokens: u32,
    pub top_k: u32,
    pub _pad0: u32,
    pub slot_ids: *const u32,
    pub pos_offsets: *const u32,
    pub row_counts: *const u32,
    pub token_ids: *const u32,
    pub vision_span_counts: *const u32,
    pub vision_spans: *const *mut LmfVisionSpan,
}

#[repr(C)]
pub struct LmfStepOutput {
    pub struct_size: u32,
    pub abi_version: u32,
    pub out_tokens_cap: u32,
    pub out_topk_rows_cap: u32,
    pub out_tokens: *mut u32,
    pub out_accepted_counts: *mut u32,
    pub out_top_ids: *mut u32,
    pub out_top_logits: *mut f32,
    pub out_row_lse: *mut f32,
}

#[repr(C)]
pub struct LmfPhaseSample {
    pub phase_id: u32,
    pub launches: u32,
    pub duration_ns: u64,
    pub name: [c_char; 24],
}

#[repr(C)]
pub struct LmfStepTelemetry {
    pub struct_size: u32,
    pub abi_version: u32,
    pub graphs_replayed: u32,
    pub total_launches: u32,
    pub kv_pages_used: u32,
    pub phases_cap: u32,
    pub phases_written: u32,
    pub _pad0: u32,
    pub core_host_ns: u64,
    pub gpu_step_ns: u64,
    pub phases: *mut LmfPhaseSample,
}

#[repr(C)]
pub struct LmfCoreVtableV1 {
    pub struct_size: u32,
    pub abi_version: u32,
    pub probe_caps: Option<unsafe extern "C" fn(u32, *mut LmfIsaCaps, *mut LmfDeviceCaps) -> i32>,
    pub core_create: Option<
        unsafe extern "C" fn(*const LmfCoreCreateParams, *mut *mut crate::LmfCore) -> i32,
    >,
    pub core_load_weights:
        Option<unsafe extern "C" fn(*mut crate::LmfCore, *const LmfWeightLoadParams) -> i32>,
    pub core_describe:
        Option<unsafe extern "C" fn(*const crate::LmfCore, *mut LmfModelDesc) -> i32>,
    pub core_capabilities_json:
        Option<unsafe extern "C" fn(*const crate::LmfCore, *mut c_char, usize, *mut usize) -> i32>,
    pub core_destroy: Option<unsafe extern "C" fn(*mut crate::LmfCore)>,
    pub core_last_error: Option<unsafe extern "C" fn(*const crate::LmfCore) -> *const c_char>,
    pub slot_alloc: Option<unsafe extern "C" fn(*mut crate::LmfCore, *mut u32) -> i32>,
    pub slot_free: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_reset: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_clone_cow:
        Option<unsafe extern "C" fn(*mut crate::LmfCore, u32, u32, *mut u32) -> i32>,
    pub slot_snapshot: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_commit_batch:
        Option<unsafe extern "C" fn(*mut crate::LmfCore, *const u32, *const u32, u32) -> i32>,
    pub slot_rollback: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_spill: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_restore: Option<unsafe extern "C" fn(*mut crate::LmfCore, u32) -> i32>,
    pub slot_stats: Option<unsafe extern "C" fn(*const crate::LmfCore, *mut LmfSlotStats) -> i32>,
    pub step: Option<
        unsafe extern "C" fn(
            *mut crate::LmfCore,
            *const LmfStepInput,
            *mut LmfStepOutput,
            *mut LmfStepTelemetry,
        ) -> i32,
    >,
    pub draft_load: Option<
        unsafe extern "C" fn(
            *mut crate::LmfCore,
            *const c_void,
            *mut *mut LmfDrafter,
            *mut c_void,
        ) -> i32,
    >,
    pub draft_destroy: Option<unsafe extern "C" fn(*mut crate::LmfCore, *mut LmfDrafter)>,
    pub draft_reset_slot:
        Option<unsafe extern "C" fn(*mut crate::LmfCore, *mut LmfDrafter, u32) -> i32>,
    pub draft_clone_slot:
        Option<unsafe extern "C" fn(*mut crate::LmfCore, *mut LmfDrafter, u32, u32, u32) -> i32>,
    pub draft_absorb: Option<
        unsafe extern "C" fn(
            *mut crate::LmfCore,
            *mut LmfDrafter,
            *const u32,
            *const u32,
            u32,
        ) -> i32,
    >,
    pub draft_propose: Option<
        unsafe extern "C" fn(*mut crate::LmfCore, *mut LmfDrafter, *const c_void, *mut c_void) -> i32,
    >,
    pub vision_encode: Option<
        unsafe extern "C" fn(*mut crate::LmfCore, *const c_void, *mut *mut LmfVisionSpan) -> i32,
    >,
    pub vision_span_free: Option<unsafe extern "C" fn(*mut crate::LmfCore, *mut LmfVisionSpan)>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<LmfIsaCaps>() == 32);
    assert!(size_of::<LmfDeviceCaps>() == 128);
    assert!(size_of::<LmfModelDesc>() == 160);
    assert!(size_of::<LmfStepInput>() == 80);
    assert!(size_of::<LmfStepOutput>() == 56);
    assert!(size_of::<LmfCoreVtableV1>() == 216);
    assert!(offset_of!(LmfCoreVtableV1, step) == 144);
};
