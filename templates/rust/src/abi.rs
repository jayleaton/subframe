//! `#[repr(C)]` bindings mirroring `include/subframe_core.h` v1.0.
#![allow(dead_code)]

use core::ffi::{c_char, c_void};
use core::mem::{offset_of, size_of};

pub const SF_ABI_VERSION_MAJOR: u32 = 1;
pub const SF_ABI_VERSION_MINOR: u32 = 0;
pub const SF_ABI_VERSION: u32 = (SF_ABI_VERSION_MAJOR << 16) | SF_ABI_VERSION_MINOR;

pub const SF_INVALID_SLOT_ID: u32 = u32::MAX;

// Status codes (`SfStatus`)
pub const SF_OK: i32 = 0;
pub const SF_ERR_INVALID_ARG: i32 = -1;
pub const SF_ERR_ABI_MISMATCH: i32 = -2;
pub const SF_ERR_OUT_OF_MEMORY: i32 = -3;
pub const SF_ERR_NO_FREE_SLOTS: i32 = -4;
pub const SF_ERR_INVALID_SLOT: i32 = -5;
pub const SF_ERR_UNSUPPORTED: i32 = -6;
pub const SF_ERR_IO: i32 = -7;
pub const SF_ERR_BACKEND: i32 = -8;
pub const SF_ERR_WEIGHTS: i32 = -9;
pub const SF_ERR_STATE_NOT_REPLAYABLE: i32 = -10;
pub const SF_ERR_BUFFER_TOO_SMALL: i32 = -11;
pub const SF_ERR_INTERNAL: i32 = -12;

// Backend kind (`enum SfBackendKind`)
pub const SF_BACKEND_CPU_MOCK: u32 = 0;
pub const SF_BACKEND_CUDA: u32 = 1;
pub const SF_BACKEND_HIP: u32 = 2;
pub const SF_BACKEND_METAL: u32 = 3;

// ISA feature bits (`SfIsaCaps.feature_flags`)
pub const SF_ISA_FEAT_FP16_MMA: u64 = 1u64 << 0;
pub const SF_ISA_FEAT_BF16_MMA: u64 = 1u64 << 1;
pub const SF_ISA_FEAT_FP8_MMA: u64 = 1u64 << 2;
pub const SF_ISA_FEAT_MXFP8: u64 = 1u64 << 3;
pub const SF_ISA_FEAT_FP4_MMA: u64 = 1u64 << 4;
pub const SF_ISA_FEAT_INT8_WMMA: u64 = 1u64 << 5;
pub const SF_ISA_FEAT_TCGEN05: u64 = 1u64 << 6;
pub const SF_ISA_FEAT_WMMA11: u64 = 1u64 << 7;
pub const SF_ISA_FEAT_WMMA12: u64 = 1u64 << 8;
pub const SF_ISA_FEAT_PDL: u64 = 1u64 << 9;
pub const SF_ISA_FEAT_METAL_TENSOR_UNIT: u64 = 1u64 << 10;
pub const SF_ISA_FEAT_ASYNC_COPY: u64 = 1u64 << 11;
pub const SF_ISA_FEAT_WGMMA: u64 = 1u64 << 12;

// Device runtime feature bits (`SfDeviceCaps.runtime_flags`)
pub const SF_DEV_FLAG_UNIFIED_MEMORY: u64 = 1u64 << 0;
pub const SF_DEV_FLAG_P2P_SAME_HOST: u64 = 1u64 << 1;
pub const SF_DEV_FLAG_METAL4_QUEUES: u64 = 1u64 << 2;
pub const SF_DEV_FLAG_ANE_AVAILABLE: u64 = 1u64 << 3;
pub const SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED: u64 = 1u64 << 4;
pub const SF_DEV_FLAG_GRAPHS_SUPPORTED: u64 = 1u64 << 5;
pub const SF_DEV_FLAG_NVME_DIRECT: u64 = 1u64 << 6;

// Collective transport (`enum SfCommTransport`)
pub const SF_COMM_NONE: u32 = 0;
pub const SF_COMM_PCIE_P2P: u32 = 1;
pub const SF_COMM_NVLINK: u32 = 2;
pub const SF_COMM_IPC: u32 = 3;
pub const SF_COMM_ROCE: u32 = 4;
pub const SF_COMM_ROCE_MULTI: u32 = 5;
pub const SF_COMM_ROCE_RELAY: u32 = 6;

// KV group sharding (`enum SfKvGroupMode`)
pub const SF_KV_GROUP_EVEN_SHARD: u32 = 0;
pub const SF_KV_GROUP_REPLICATED: u32 = 1;
pub const SF_KV_GROUP_UNEVEN_SPLIT: u32 = 2;

// Execution kind (`enum SfExecutionKind`)
pub const SF_EXEC_CAUSAL_LM: u32 = 0;
pub const SF_EXEC_MULTIMODAL_LM: u32 = 1;
pub const SF_EXEC_DIFFUSION: u32 = 2;
pub const SF_EXEC_AUDIO_ENCODER: u32 = 3;
pub const SF_EXEC_TTS_CODEC: u32 = 4;
pub const SF_EXEC_DECISION_HEAD: u32 = 5;

// Weight format (`enum SfWeightFormat`)
pub const SF_FMT_UNKNOWN: u32 = 0;
pub const SF_FMT_BF16: u32 = 1;
pub const SF_FMT_FP16: u32 = 2;
pub const SF_FMT_FP8_BLOCK128: u32 = 3;
pub const SF_FMT_MXFP8: u32 = 4;
pub const SF_FMT_NVFP4: u32 = 5;
pub const SF_FMT_EXL3: u32 = 6;
pub const SF_FMT_AWQ: u32 = 7;
pub const SF_FMT_GGML: u32 = 8;
pub const SF_FMT_MIXED: u32 = 9;
pub const SF_FMT_CUSTOM: u32 = 255;

// Vision encoder placement (`enum SfVisionPlacement`)
pub const SF_VISION_NONE: u32 = 0;
pub const SF_VISION_REPLICATED: u32 = 1;
pub const SF_VISION_STAGE0: u32 = 2;
pub const SF_VISION_LAST_RANK: u32 = 3;
pub const SF_VISION_HOST_STAGED: u32 = 4;

// Hybrid state topology bits (`SfModelDesc.state_flags`)
pub const SF_STATE_PAGED_KV: u64 = 1u64 << 0;
pub const SF_STATE_RECURRENT_SSM: u64 = 1u64 << 1;
pub const SF_STATE_RECURRENT_REPLAY: u64 = 1u64 << 2;
pub const SF_STATE_MLA_LATENT: u64 = 1u64 << 3;
pub const SF_STATE_CONV_RING: u64 = 1u64 << 4;
pub const SF_STATE_AUX_EMBED_CONV: u64 = 1u64 << 5;
pub const SF_STATE_LOOPED_STEPS: u64 = 1u64 << 6;

// Core capability bits (`SfModelDesc.core_cap_flags`)
pub const SF_CORE_CAP_SLOT_COW: u64 = 1u64 << 0;
pub const SF_CORE_CAP_SLOT_SPILL: u64 = 1u64 << 1;
pub const SF_CORE_CAP_IN_MODEL_MTP: u64 = 1u64 << 2;
pub const SF_CORE_CAP_EXT_DRAFTER: u64 = 1u64 << 3;
pub const SF_CORE_CAP_VISION_ENCODE: u64 = 1u64 << 4;
pub const SF_CORE_CAP_LOGITS_TOPK: u64 = 1u64 << 5;
pub const SF_CORE_CAP_BATCHED_PREFILL: u64 = 1u64 << 6;
pub const SF_CORE_CAP_DETERMINISTIC: u64 = 1u64 << 7;

// Core create flags (`SfCoreCreateParams.flags`)
pub const SF_CORE_CREATE_FLAG_DETERMINISTIC: u32 = 1u32 << 0;

// Step mode (`enum SfStepMode`)
pub const SF_STEP_PREFILL: u32 = 0;
pub const SF_STEP_DECODE: u32 = 1;
pub const SF_STEP_VERIFY_REPLAY: u32 = 2;

// Step flags (`SfStepInput.flags`)
pub const SF_STEP_FLAG_DETERMINISTIC: u32 = 1u32 << 0;
pub const SF_STEP_FLAG_USE_MTP: u32 = 1u32 << 1;
pub const SF_STEP_FLAG_RETURN_TOPK: u32 = 1u32 << 2;
pub const SF_STEP_FLAG_CAPTURE_PHASE: u32 = 1u32 << 3;
pub const SF_STEP_FLAG_ALL_ROW_LOGITS: u32 = 1u32 << 4;
pub const SF_STEP_FLAG_PREFILL_NO_LOGITS: u32 = 1u32 << 5;

// Drafter flags (`SfDrafterDesc.drafter_flags`)
pub const SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB: u32 = 1u32 << 0;
pub const SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT: u32 = 1u32 << 1;
pub const SF_DRAFTER_FLAG_EMITS_CONFIDENCES: u32 = 1u32 << 2;
pub const SF_DRAFTER_FLAG_SUPPORTS_SPILL: u32 = 1u32 << 3;
pub const SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB: u32 = 1u32 << 4;

// Vision tensor dtype (`enum SfTensorDtype`)
pub const SF_DTYPE_U8: u32 = 0;
pub const SF_DTYPE_FP16: u32 = 1;
pub const SF_DTYPE_BF16: u32 = 2;
pub const SF_DTYPE_FP32: u32 = 3;

#[repr(C)]
pub struct SfDrafter {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct SfVisionSpan {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct SfIsaCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub backend_kind: u32,
    pub arch_id: u32,
    pub arch_variant: u32,
    pub wave_size: u32,
    pub feature_flags: u64,
}

#[repr(C)]
pub struct SfDeviceCaps {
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
pub struct SfTopologyConfig {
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
pub struct SfModelDesc {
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
pub struct SfCoreCreateParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub device_index: u32,
    pub max_batch_slots: u32,
    pub max_seq_len: u32,
    pub flags: u32,
    pub topology: *const SfTopologyConfig,
    pub core_options_json: *const c_char,
}

#[repr(C)]
pub struct SfWeightLoadParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub model_dir: *const c_char,
    pub aux_dir: *const c_char,
    pub spill_dir: *const c_char,
}

#[repr(C)]
pub struct SfSlotStats {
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
pub struct SfStepInput {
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
    pub vision_spans: *const *mut SfVisionSpan,
}

#[repr(C)]
pub struct SfStepOutput {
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
pub struct SfPhaseSample {
    pub phase_id: u32,
    pub launches: u32,
    pub duration_ns: u64,
    pub name: [c_char; 24],
}

#[repr(C)]
pub struct SfStepTelemetry {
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
    pub phases: *mut SfPhaseSample,
}

#[repr(C)]
pub struct SfCoreVtableV1 {
    pub struct_size: u32,
    pub abi_version: u32,
    pub probe_caps: Option<unsafe extern "C" fn(u32, *mut SfIsaCaps, *mut SfDeviceCaps) -> i32>,
    pub core_create:
        Option<unsafe extern "C" fn(*const SfCoreCreateParams, *mut *mut crate::SfCore) -> i32>,
    pub core_load_weights:
        Option<unsafe extern "C" fn(*mut crate::SfCore, *const SfWeightLoadParams) -> i32>,
    pub core_describe: Option<unsafe extern "C" fn(*const crate::SfCore, *mut SfModelDesc) -> i32>,
    pub core_capabilities_json:
        Option<unsafe extern "C" fn(*const crate::SfCore, *mut c_char, usize, *mut usize) -> i32>,
    pub core_destroy: Option<unsafe extern "C" fn(*mut crate::SfCore)>,
    pub core_last_error: Option<unsafe extern "C" fn(*const crate::SfCore) -> *const c_char>,
    pub slot_alloc: Option<unsafe extern "C" fn(*mut crate::SfCore, *mut u32) -> i32>,
    pub slot_free: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_reset: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_clone_cow: Option<unsafe extern "C" fn(*mut crate::SfCore, u32, u32, *mut u32) -> i32>,
    pub slot_snapshot: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_commit_batch:
        Option<unsafe extern "C" fn(*mut crate::SfCore, *const u32, *const u32, u32) -> i32>,
    pub slot_rollback: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_spill: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_restore: Option<unsafe extern "C" fn(*mut crate::SfCore, u32) -> i32>,
    pub slot_stats: Option<unsafe extern "C" fn(*const crate::SfCore, *mut SfSlotStats) -> i32>,
    pub step: Option<
        unsafe extern "C" fn(
            *mut crate::SfCore,
            *const SfStepInput,
            *mut SfStepOutput,
            *mut SfStepTelemetry,
        ) -> i32,
    >,
    pub draft_load: Option<
        unsafe extern "C" fn(
            *mut crate::SfCore,
            *const c_void,
            *mut *mut SfDrafter,
            *mut c_void,
        ) -> i32,
    >,
    pub draft_destroy: Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter)>,
    pub draft_reset_slot:
        Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter, u32) -> i32>,
    pub draft_clone_slot:
        Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter, u32, u32, u32) -> i32>,
    pub draft_absorb: Option<
        unsafe extern "C" fn(
            *mut crate::SfCore,
            *mut SfDrafter,
            *const u32,
            *const u32,
            u32,
        ) -> i32,
    >,
    pub draft_propose: Option<
        unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter, *const c_void, *mut c_void) -> i32,
    >,
    pub draft_spill: Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter, u32) -> i32>,
    pub draft_restore: Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfDrafter, u32) -> i32>,
    pub vision_encode: Option<
        unsafe extern "C" fn(*mut crate::SfCore, *const c_void, *mut *mut SfVisionSpan) -> i32,
    >,
    pub vision_span_free: Option<unsafe extern "C" fn(*mut crate::SfCore, *mut SfVisionSpan)>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<SfIsaCaps>() == 32);
    assert!(size_of::<SfDeviceCaps>() == 128);
    assert!(size_of::<SfModelDesc>() == 160);
    assert!(size_of::<SfStepInput>() == 80);
    assert!(size_of::<SfStepOutput>() == 56);
    assert!(size_of::<SfCoreVtableV1>() == 232);
    assert!(offset_of!(SfCoreVtableV1, step) == 144);
    assert!(offset_of!(SfCoreVtableV1, vision_encode) == 216);
};
