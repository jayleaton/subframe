//! `#[repr(C)]` data structs mirroring `include/lmframe_core.h` v1.0.

use crate::consts::{
    LMF_ABI_VERSION, LMF_BACKEND_CPU_MOCK, LMF_COMM_NONE, LMF_DTYPE_U8, LMF_EXEC_CAUSAL_LM,
    LMF_FMT_UNKNOWN, LMF_KV_GROUP_EVEN_SHARD, LMF_STEP_DECODE, LMF_VISION_NONE, LmfVisionSpan,
};
use core::ffi::{c_char, c_void};
use core::mem::size_of;
use core::ptr;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmfIsaCaps {
    pub struct_size: u32,
    pub abi_version: u32,
    pub backend_kind: u32,
    pub arch_id: u32,
    pub arch_variant: u32,
    pub wave_size: u32,
    pub feature_flags: u64,
}

impl Default for LmfIsaCaps {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            backend_kind: LMF_BACKEND_CPU_MOCK,
            arch_id: 0,
            arch_variant: 0,
            wave_size: 1,
            feature_flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl Default for LmfDeviceCaps {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            device_index: 0,
            sm_or_cu_count: 0,
            os_major: 0,
            os_minor: 0,
            vram_bytes: 0,
            uma_carveout_bytes: 0,
            l2_bytes: 0,
            mem_bw_gbps_x10: 0,
            runtime_flags: 0,
            device_name: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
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

impl Default for LmfTopologyConfig {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            tp_size: 1,
            pp_size: 1,
            ep_size: 1,
            tp_rank: 0,
            pp_rank: 0,
            ep_rank: 0,
            world_size: 1,
            global_rank: 0,
            comm_transport: LMF_COMM_NONE,
            kv_group_mode: LMF_KV_GROUP_EVEN_SHARD,
            kv_group_start: 0,
            kv_group_count: 0,
            rendezvous_port: 0,
            _pad0: 0,
            rendezvous_addr: ptr::null(),
            comm_ext: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl Default for LmfModelDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            execution_kind: LMF_EXEC_CAUSAL_LM,
            weight_format: LMF_FMT_UNKNOWN,
            physical_layers: 0,
            execution_steps: 0,
            vocab_size: 0,
            max_seq_len: 0,
            kv_page_tokens: 0,
            max_batch_slots: 0,
            max_draft_width: 0,
            vision_placement: LMF_VISION_NONE,
            state_flags: 0,
            core_cap_flags: 0,
            weights_bytes: 0,
            kv_pool_bytes: 0,
            recurrent_pool_bytes: 0,
            scratch_arena_bytes: 0,
            model_id: [0; 64],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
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

impl Default for LmfCoreCreateParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            device_index: 0,
            max_batch_slots: 0,
            max_seq_len: 0,
            flags: 0,
            topology: ptr::null(),
            core_options_json: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmfWeightLoadParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub flags: u32,
    pub _pad0: u32,
    pub model_dir: *const c_char,
    pub aux_dir: *const c_char,
    pub spill_dir: *const c_char,
}

impl Default for LmfWeightLoadParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            flags: 0,
            _pad0: 0,
            model_dir: ptr::null(),
            aux_dir: ptr::null(),
            spill_dir: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

impl Default for LmfSlotStats {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            active_slots: 0,
            free_slots: 0,
            kv_pages_used: 0,
            kv_pages_total: 0,
            spilled_slots: 0,
            _pad0: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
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

impl Default for LmfStepInput {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            mode: LMF_STEP_DECODE,
            flags: 0,
            num_slots: 0,
            total_tokens: 0,
            top_k: 0,
            _pad0: 0,
            slot_ids: ptr::null(),
            pos_offsets: ptr::null(),
            row_counts: ptr::null(),
            token_ids: ptr::null(),
            vision_span_counts: ptr::null(),
            vision_spans: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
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

impl Default for LmfStepOutput {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            out_tokens_cap: 0,
            out_topk_rows_cap: 0,
            out_tokens: ptr::null_mut(),
            out_accepted_counts: ptr::null_mut(),
            out_top_ids: ptr::null_mut(),
            out_top_logits: ptr::null_mut(),
            out_row_lse: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LmfPhaseSample {
    pub phase_id: u32,
    pub launches: u32,
    pub duration_ns: u64,
    pub name: [c_char; 24],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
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

impl Default for LmfStepTelemetry {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            graphs_replayed: 0,
            total_launches: 0,
            kv_pages_used: 0,
            phases_cap: 0,
            phases_written: 0,
            _pad0: 0,
            core_host_ns: 0,
            gpu_step_ns: 0,
            phases: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmfDraftLoadParams {
    pub struct_size: u32,
    pub abi_version: u32,
    pub max_draft_width: u32,
    pub flags: u32,
    pub drafter_dir: *const c_char,
}

impl Default for LmfDraftLoadParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            max_draft_width: 0,
            flags: 0,
            drafter_dir: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmfDrafterDesc {
    pub struct_size: u32,
    pub abi_version: u32,
    pub max_draft_width: u32,
    pub step1_width: u32,
    pub est_draft_us: u32,
    pub drafter_flags: u32,
}

impl Default for LmfDrafterDesc {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            max_draft_width: 0,
            step1_width: 0,
            est_draft_us: 0,
            drafter_flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmfDraftProposeInput {
    pub struct_size: u32,
    pub abi_version: u32,
    pub num_slots: u32,
    pub flags: u32,
    pub slot_ids: *const u32,
    pub pos_offsets: *const u32,
    pub anchor_tokens: *const u32,
    pub target_widths: *const u32,
}

impl Default for LmfDraftProposeInput {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            num_slots: 0,
            flags: 0,
            slot_ids: ptr::null(),
            pos_offsets: ptr::null(),
            anchor_tokens: ptr::null(),
            target_widths: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmfDraftProposeOutput {
    pub struct_size: u32,
    pub abi_version: u32,
    pub out_tokens_cap: u32,
    pub _pad0: u32,
    pub out_draft_tokens: *mut u32,
    pub out_widths: *mut u32,
    pub out_confidences: *mut f32,
}

impl Default for LmfDraftProposeOutput {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            out_tokens_cap: 0,
            _pad0: 0,
            out_draft_tokens: ptr::null_mut(),
            out_widths: ptr::null_mut(),
            out_confidences: ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LmfVisionInput {
    pub struct_size: u32,
    pub abi_version: u32,
    pub dtype: u32,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub insert_token_pos: u32,
    pub _pad0: u32,
    pub data_bytes: u64,
    pub data: *const c_void,
}

impl Default for LmfVisionInput {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: LMF_ABI_VERSION,
            dtype: LMF_DTYPE_U8,
            width: 0,
            height: 0,
            channels: 0,
            insert_token_pos: 0,
            _pad0: 0,
            data_bytes: 0,
            data: ptr::null(),
        }
    }
}
