//! High-level configuration, startup metadata snapshot, and zero-alloc step slice views.

use crate::consts::{
    SF_ABI_VERSION_MAJOR, SF_COMM_NONE, SF_COMM_ROCE, SF_COMM_ROCE_MULTI, SF_COMM_ROCE_RELAY,
    SF_CORE_CAP_BATCHED_PREFILL, SF_CORE_CAP_DETERMINISTIC, SF_CORE_CAP_EXT_DRAFTER,
    SF_CORE_CAP_IN_MODEL_MTP, SF_CORE_CAP_LOGITS_TOPK, SF_CORE_CAP_SLOT_COW,
    SF_CORE_CAP_SLOT_SPILL, SF_CORE_CAP_VISION_ENCODE, SF_CORE_CREATE_FLAG_DETERMINISTIC,
    SF_KV_GROUP_UNEVEN_SPLIT, SF_STATE_RECURRENT_REPLAY, SF_STATE_RECURRENT_SSM, backend_kind_str,
    fixed_c_str,
};
use crate::error::AbiError;
use crate::ext_handles::VisionSpanHandle;
use crate::loader::CoreLibrary;
use crate::types::{SfDeviceCaps, SfIsaCaps, SfModelDesc, SfPhaseSample};
use core::mem::size_of;

/// Validated, shell-authoritative feature flags computed once during `CoreHandle::snapshot_metadata()`.
///
/// Optional hook groups (`draft_*`, `vision_*`) may be populated in the vtable even when the
/// corresponding `SF_CORE_CAP_*` bit is clear (present-but-disabled); the shell honors these
/// validated booleans and never invokes disabled optional hook groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ValidatedCoreFeatures {
    pub slot_cow: bool,
    pub slot_spill: bool,
    pub in_model_mtp: bool,
    pub ext_drafter: bool,
    pub vision_encode: bool,
    pub logits_topk: bool,
    pub batched_prefill: bool,
    pub deterministic: bool,
    pub recurrent_ssm: bool,
    pub recurrent_replay: bool,
    pub sampled_step: bool,
    pub sampled_draft: bool,
    pub warmup: bool,
    pub max_verify_tokens: Option<u32>,
    pub max_logit_rows: Option<u32>,
    pub max_prefill_tokens: Option<u32>,
}

/// Validate a C ABI descriptor's `(struct_size, abi_version)` header against v1.x rules.
pub(crate) fn validate_descriptor_header(
    descriptor: &'static str,
    struct_size: u32,
    min_size: usize,
    abi_version: u32,
) -> Result<(), AbiError> {
    if (struct_size as usize) < min_size {
        return Err(AbiError::InvalidDescriptor {
            descriptor,
            reason: format!("struct_size {struct_size} < minimum {min_size}"),
        });
    }
    let found_major = abi_version >> 16;
    let found_minor = abi_version & 0xffff;
    if found_major != SF_ABI_VERSION_MAJOR {
        return Err(AbiError::AbiVersionMismatch {
            found_major,
            found_minor,
            expected_major: SF_ABI_VERSION_MAJOR,
        });
    }
    Ok(())
}

/// Validate `SfIsaCaps`, `SfDeviceCaps`, and `SfModelDesc` against the loaded vtable
/// and compute shell-authoritative [`ValidatedCoreFeatures`].
pub fn validate_core_metadata(
    library: &CoreLibrary,
    isa: &SfIsaCaps,
    device: &SfDeviceCaps,
    model: &SfModelDesc,
) -> Result<ValidatedCoreFeatures, AbiError> {
    validate_descriptor_header(
        "SfIsaCaps",
        isa.struct_size,
        size_of::<SfIsaCaps>(),
        isa.abi_version,
    )?;
    validate_descriptor_header(
        "SfDeviceCaps",
        device.struct_size,
        size_of::<SfDeviceCaps>(),
        device.abi_version,
    )?;
    validate_descriptor_header(
        "SfModelDesc",
        model.struct_size,
        size_of::<SfModelDesc>(),
        model.abi_version,
    )?;

    if model.vocab_size == 0 {
        return Err(AbiError::InvalidDescriptor {
            descriptor: "SfModelDesc",
            reason: "vocab_size must be > 0".to_string(),
        });
    }
    if model.max_batch_slots == 0 {
        return Err(AbiError::InvalidDescriptor {
            descriptor: "SfModelDesc",
            reason: "max_batch_slots must be > 0".to_string(),
        });
    }
    if model.max_seq_len == 0 {
        return Err(AbiError::InvalidDescriptor {
            descriptor: "SfModelDesc",
            reason: "max_seq_len must be > 0".to_string(),
        });
    }

    let caps = model.core_cap_flags;
    let ext_drafter = (caps & SF_CORE_CAP_EXT_DRAFTER) != 0;
    if ext_drafter && !library.has_drafter_hooks() {
        return Err(AbiError::CapabilityMismatch {
            capability: "SF_CORE_CAP_EXT_DRAFTER",
            detail: "flag advertised without draft_* vtable hooks",
        });
    }

    let vision_encode = (caps & SF_CORE_CAP_VISION_ENCODE) != 0;
    if vision_encode && !library.has_vision_hooks() {
        return Err(AbiError::CapabilityMismatch {
            capability: "SF_CORE_CAP_VISION_ENCODE",
            detail: "flag advertised without vision_* vtable hooks",
        });
    }

    let in_model_mtp = (caps & SF_CORE_CAP_IN_MODEL_MTP) != 0;
    if in_model_mtp && model.max_draft_width == 0 {
        return Err(AbiError::CapabilityMismatch {
            capability: "SF_CORE_CAP_IN_MODEL_MTP",
            detail: "flag advertised with max_draft_width == 0",
        });
    }

    Ok(ValidatedCoreFeatures {
        slot_cow: (caps & SF_CORE_CAP_SLOT_COW) != 0,
        slot_spill: (caps & SF_CORE_CAP_SLOT_SPILL) != 0,
        in_model_mtp,
        ext_drafter,
        vision_encode,
        logits_topk: (caps & SF_CORE_CAP_LOGITS_TOPK) != 0,
        batched_prefill: (caps & SF_CORE_CAP_BATCHED_PREFILL) != 0,
        deterministic: (caps & SF_CORE_CAP_DETERMINISTIC) != 0,
        recurrent_ssm: (model.state_flags & SF_STATE_RECURRENT_SSM) != 0,
        recurrent_replay: (model.state_flags & SF_STATE_RECURRENT_REPLAY) != 0,
        sampled_step: library.has_sampling_step_ext(),
        sampled_draft: library.has_sampled_draft_ext(),
        warmup: library.has_warmup_ext(),
        max_verify_tokens: None,
        max_logit_rows: None,
        max_prefill_tokens: None,
    })
}

/// Immutable startup metadata snapshot safe to share across HTTP/telemetry threads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreMetadata {
    pub isa: SfIsaCaps,
    pub device: SfDeviceCaps,
    pub model: SfModelDesc,
    pub capabilities_json: String,
    pub features: ValidatedCoreFeatures,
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
        (self.model.abi_version >> 16) == SF_ABI_VERSION_MAJOR
    }

    #[must_use]
    pub const fn supports_slot_cow(&self) -> bool {
        self.features.slot_cow
    }

    #[must_use]
    pub const fn supports_slot_spill(&self) -> bool {
        self.features.slot_spill
    }

    #[must_use]
    pub const fn supports_in_model_mtp(&self) -> bool {
        self.features.in_model_mtp
    }

    #[must_use]
    pub const fn supports_ext_drafter(&self) -> bool {
        self.features.ext_drafter
    }

    #[must_use]
    pub const fn supports_vision_encode(&self) -> bool {
        self.features.vision_encode
    }

    #[must_use]
    pub const fn supports_logits_topk(&self) -> bool {
        self.features.logits_topk
    }

    #[must_use]
    pub const fn supports_sampled_step(&self) -> bool {
        self.features.sampled_step
    }

    #[must_use]
    pub const fn supports_sampled_draft(&self) -> bool {
        self.features.sampled_draft
    }

    #[must_use]
    pub const fn supports_warmup(&self) -> bool {
        self.features.warmup
    }

    #[must_use]
    pub const fn max_verify_tokens(&self) -> Option<u32> {
        self.features.max_verify_tokens
    }

    #[must_use]
    pub const fn max_logit_rows(&self) -> Option<u32> {
        self.features.max_logit_rows
    }

    #[must_use]
    pub const fn max_prefill_tokens(&self) -> Option<u32> {
        self.features.max_prefill_tokens
    }

    #[must_use]
    pub const fn supports_deterministic(&self) -> bool {
        self.features.deterministic
    }
}

/// Safe owned configuration for `CoreHandle::create`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoreCreateConfig {
    pub device_index: u32,
    pub max_batch_slots: u32,
    pub max_seq_len: u32,
    pub flags: u32,
    pub topology: Option<TopologyConfig>,
    pub core_options_json: Option<String>,
}

impl CoreCreateConfig {
    /// Validate creation flags, optional topology invariants, and string fields before FFI.
    pub fn validate(&self) -> Result<(), AbiError> {
        if (self.flags & !SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0 {
            return Err(AbiError::InvalidConfig {
                field: "create.flags",
                reason: format!("unknown SfCoreCreateParams.flags bits: {:#x}", self.flags),
            });
        }
        if let Some(topo) = &self.topology {
            topo.validate()?;
        }
        if let Some(opts) = &self.core_options_json
            && opts.contains('\0')
        {
            return Err(AbiError::InteriorNul("core_options_json"));
        }
        Ok(())
    }
}

/// Safe owned multi-rank topology configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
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

impl TopologyConfig {
    /// Validate rank bounds, `tp * pp * ep == world_size`, transport, and KV group invariants.
    pub fn validate(&self) -> Result<(), AbiError> {
        if self.tp_size == 0 || self.pp_size == 0 || self.ep_size == 0 || self.world_size == 0 {
            return Err(AbiError::InvalidConfig {
                field: "topology.sizes",
                reason: format!(
                    "tp_size ({}), pp_size ({}), ep_size ({}), and world_size ({}) must all be >= 1",
                    self.tp_size, self.pp_size, self.ep_size, self.world_size
                ),
            });
        }
        let product = self
            .tp_size
            .checked_mul(self.pp_size)
            .and_then(|v| v.checked_mul(self.ep_size));
        if product != Some(self.world_size) {
            return Err(AbiError::InvalidConfig {
                field: "topology.world_size",
                reason: format!(
                    "tp_size ({}) * pp_size ({}) * ep_size ({}) must equal world_size ({})",
                    self.tp_size, self.pp_size, self.ep_size, self.world_size
                ),
            });
        }
        if self.tp_rank >= self.tp_size
            || self.pp_rank >= self.pp_size
            || self.ep_rank >= self.ep_size
            || self.global_rank >= self.world_size
        {
            return Err(AbiError::InvalidConfig {
                field: "topology.ranks",
                reason: format!(
                    "ranks (tp={}/{}, pp={}/{}, ep={}/{}, global={}/{}) must be strictly less than sizes",
                    self.tp_rank,
                    self.tp_size,
                    self.pp_rank,
                    self.pp_size,
                    self.ep_rank,
                    self.ep_size,
                    self.global_rank,
                    self.world_size
                ),
            });
        }
        if self.comm_transport > SF_COMM_ROCE_RELAY {
            return Err(AbiError::InvalidConfig {
                field: "topology.comm_transport",
                reason: format!("unknown comm_transport {}", self.comm_transport),
            });
        }
        if self.world_size > 1 && self.comm_transport == SF_COMM_NONE {
            return Err(AbiError::InvalidConfig {
                field: "topology.comm_transport",
                reason: "world_size > 1 requires a non-none comm_transport".to_string(),
            });
        }
        if let Some(addr) = &self.rendezvous_addr
            && addr.contains('\0')
        {
            return Err(AbiError::InteriorNul("rendezvous_addr"));
        }
        if matches!(
            self.comm_transport,
            SF_COMM_ROCE | SF_COMM_ROCE_MULTI | SF_COMM_ROCE_RELAY
        ) {
            let has_addr = self
                .rendezvous_addr
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty());
            if !has_addr || self.rendezvous_port == 0 {
                return Err(AbiError::InvalidConfig {
                    field: "topology.rendezvous",
                    reason:
                        "RoCE transports require non-empty rendezvous_addr and rendezvous_port > 0"
                            .to_string(),
                });
            }
        }
        if self.kv_group_mode > SF_KV_GROUP_UNEVEN_SPLIT {
            return Err(AbiError::InvalidConfig {
                field: "topology.kv_group_mode",
                reason: format!("unknown kv_group_mode {}", self.kv_group_mode),
            });
        }
        if self.kv_group_mode == SF_KV_GROUP_UNEVEN_SPLIT && self.kv_group_count == 0 {
            return Err(AbiError::InvalidConfig {
                field: "topology.kv_group_count",
                reason: "SF_KV_GROUP_UNEVEN_SPLIT requires kv_group_count >= 1".to_string(),
            });
        }
        Ok(())
    }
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeightLoadConfig {
    pub model_dir: String,
    pub aux_dir: Option<String>,
    pub spill_dir: Option<String>,
    pub flags: u32,
}

impl WeightLoadConfig {
    /// Validate weight-load paths and reserved flags before FFI.
    pub fn validate(&self) -> Result<(), AbiError> {
        if self.flags != 0 {
            return Err(AbiError::InvalidConfig {
                field: "weights.flags",
                reason: format!("reserved v1.0 flags must be 0, got {:#x}", self.flags),
            });
        }
        if self.model_dir.trim().is_empty() {
            return Err(AbiError::InvalidConfig {
                field: "weights.model_dir",
                reason: "model_dir must not be empty".to_string(),
            });
        }
        if self.model_dir.contains('\0') {
            return Err(AbiError::InteriorNul("model_dir"));
        }
        if let Some(dir) = &self.aux_dir
            && dir.contains('\0')
        {
            return Err(AbiError::InteriorNul("aux_dir"));
        }
        if let Some(dir) = &self.spill_dir
            && dir.contains('\0')
        {
            return Err(AbiError::InteriorNul("spill_dir"));
        }
        Ok(())
    }
}

/// Unified core launch configuration shared across `rk-abi`, `subframe`, `rk-scheduler`, and `rk-cli`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoreLaunchConfig {
    pub create: CoreCreateConfig,
    pub weights: WeightLoadConfig,
}

impl CoreLaunchConfig {
    /// Validate both creation and weight-loading parameters through one canonical path.
    pub fn validate(&self) -> Result<(), AbiError> {
        self.create.validate()?;
        self.weights.validate()?;
        Ok(())
    }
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
    pub phases: Option<&'a mut [SfPhaseSample]>,
}

impl<'a> StepTelemetryView<'a> {
    /// Create a zeroed telemetry view optionally backed by a caller-owned phase slice.
    #[must_use]
    pub fn new(phases: Option<&'a mut [SfPhaseSample]>) -> Self {
        Self {
            phases,
            ..Self::default()
        }
    }

    /// Slice of phase samples actually written by the core in the most recent `step`.
    #[must_use]
    pub fn written_phases(&self) -> &[SfPhaseSample] {
        match self.phases.as_deref() {
            Some(buf) => {
                let len = (self.phases_written as usize).min(buf.len());
                &buf[..len]
            }
            None => &[],
        }
    }
}
