//! High-level configuration, startup metadata snapshot, and zero-alloc step slice views.

use crate::consts::{
    LMF_ABI_VERSION_MAJOR, LMF_CORE_CAP_EXT_DRAFTER, LMF_CORE_CAP_IN_MODEL_MTP,
    LMF_CORE_CAP_LOGITS_TOPK, LMF_CORE_CAP_SLOT_COW, LMF_CORE_CAP_SLOT_SPILL,
    LMF_CORE_CAP_VISION_ENCODE, backend_kind_str, fixed_c_str,
};
use crate::ext_handles::VisionSpanHandle;
use crate::types::{LmfDeviceCaps, LmfIsaCaps, LmfModelDesc, LmfPhaseSample};

/// Immutable startup metadata snapshot safe to share across HTTP/telemetry threads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreMetadata {
    pub isa: LmfIsaCaps,
    pub device: LmfDeviceCaps,
    pub model: LmfModelDesc,
    pub capabilities_json: String,
}

impl CoreMetadata {
    #[must_use]
    pub fn model_id(&self) -> &str {
        fixed_c_str(&self.model.model_id)
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        fixed_c_str(&self.device.device_name)
    }

    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        backend_kind_str(self.isa.backend_kind)
    }

    #[must_use]
    pub const fn is_compatible(&self) -> bool {
        (self.model.abi_version >> 16) == LMF_ABI_VERSION_MAJOR
    }

    #[must_use]
    pub const fn supports_slot_cow(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_SLOT_COW) != 0
    }

    #[must_use]
    pub const fn supports_slot_spill(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_SLOT_SPILL) != 0
    }

    #[must_use]
    pub const fn supports_in_model_mtp(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_IN_MODEL_MTP) != 0
    }

    #[must_use]
    pub const fn supports_ext_drafter(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_EXT_DRAFTER) != 0
    }

    #[must_use]
    pub const fn supports_vision_encode(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_VISION_ENCODE) != 0
    }

    #[must_use]
    pub const fn supports_logits_topk(&self) -> bool {
        (self.model.core_cap_flags & LMF_CORE_CAP_LOGITS_TOPK) != 0
    }
}

/// Safe owned configuration for `CoreHandle::create`.
#[derive(Debug, Clone, Default)]
pub struct CoreCreateConfig {
    pub device_index: u32,
    pub max_batch_slots: u32,
    pub max_seq_len: u32,
    pub flags: u32,
    pub topology: Option<TopologyConfig>,
    pub core_options_json: Option<String>,
}

/// Safe owned multi-rank topology configuration.
#[derive(Debug, Clone)]
pub struct TopologyConfig {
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
    pub rendezvous_addr: Option<String>,
}

impl Default for TopologyConfig {
    fn default() -> Self {
        Self {
            tp_size: 1,
            pp_size: 1,
            ep_size: 1,
            tp_rank: 0,
            pp_rank: 0,
            ep_rank: 0,
            world_size: 1,
            global_rank: 0,
            comm_transport: 0,
            kv_group_mode: 0,
            kv_group_start: 0,
            kv_group_count: 0,
            rendezvous_port: 0,
            rendezvous_addr: None,
        }
    }
}

/// Safe owned configuration for `CoreHandle::load_weights`.
#[derive(Debug, Clone, Default)]
pub struct WeightLoadConfig {
    pub model_dir: String,
    pub aux_dir: Option<String>,
    pub spill_dir: Option<String>,
    pub flags: u32,
}

/// Zero-alloc slice view for `CoreHandle::step`.
pub struct StepInputView<'a> {
    pub mode: u32,
    pub flags: u32,
    pub top_k: u32,
    pub slot_ids: &'a [u32],
    pub pos_offsets: &'a [u32],
    pub row_counts: &'a [u32],
    pub token_ids: &'a [u32],
    pub vision_span_counts: Option<&'a [u32]>,
    pub vision_spans: Option<&'a [&'a VisionSpanHandle]>,
}

/// Zero-alloc caller-owned output slice view for `CoreHandle::step`.
pub struct StepOutputView<'a> {
    pub out_tokens: Option<&'a mut [u32]>,
    pub out_accepted_counts: Option<&'a mut [u32]>,
    pub out_top_ids: Option<&'a mut [u32]>,
    pub out_top_logits: Option<&'a mut [f32]>,
    pub out_row_lse: Option<&'a mut [f32]>,
    pub out_topk_rows_cap: u32,
}

/// Safe, zero-allocation telemetry output wrapper for `CoreHandle::step`.
#[derive(Debug, Default)]
pub struct StepTelemetryView<'a> {
    pub graphs_replayed: u32,
    pub total_launches: u32,
    pub kv_pages_used: u32,
    pub core_host_ns: u64,
    pub gpu_step_ns: u64,
    pub phases_written: u32,
    pub phases: Option<&'a mut [LmfPhaseSample]>,
}

impl<'a> StepTelemetryView<'a> {
    /// Create a zeroed telemetry view optionally backed by a caller-owned phase slice.
    #[must_use]
    pub fn new(phases: Option<&'a mut [LmfPhaseSample]>) -> Self {
        Self {
            phases,
            ..Self::default()
        }
    }

    /// Slice of phase samples actually written by the core in the most recent `step`.
    #[must_use]
    pub fn written_phases(&self) -> &[LmfPhaseSample] {
        match self.phases.as_deref() {
            Some(buf) => {
                let len = (self.phases_written as usize).min(buf.len());
                &buf[..len]
            }
            None => &[],
        }
    }
}
