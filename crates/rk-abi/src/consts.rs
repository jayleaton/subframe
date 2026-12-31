//! C11 ABI constants, status codes, flags, opaque types, and fixed-buffer string helpers.

use core::ffi::c_char;
use core::marker::{PhantomData, PhantomPinned};

pub const SF_ABI_VERSION_MAJOR: u32 = 1;
pub const SF_ABI_VERSION_MINOR: u32 = 0;
pub const SF_ABI_VERSION: u32 = (SF_ABI_VERSION_MAJOR << 16) | SF_ABI_VERSION_MINOR;

pub const SF_INVALID_SLOT_ID: u32 = u32::MAX;

/// Status code stored as `int32_t` across the C ABI boundary.
pub type SfStatus = i32;

pub const SF_OK: SfStatus = 0;
pub const SF_ERR_INVALID_ARG: SfStatus = -1;
pub const SF_ERR_ABI_MISMATCH: SfStatus = -2;
pub const SF_ERR_OUT_OF_MEMORY: SfStatus = -3;
pub const SF_ERR_NO_FREE_SLOTS: SfStatus = -4;
pub const SF_ERR_INVALID_SLOT: SfStatus = -5;
pub const SF_ERR_UNSUPPORTED: SfStatus = -6;
pub const SF_ERR_IO: SfStatus = -7;
pub const SF_ERR_BACKEND: SfStatus = -8;
pub const SF_ERR_WEIGHTS: SfStatus = -9;
pub const SF_ERR_STATE_NOT_REPLAYABLE: SfStatus = -10;
pub const SF_ERR_BUFFER_TOO_SMALL: SfStatus = -11;
pub const SF_ERR_INTERNAL: SfStatus = -12;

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

// Core creation flags (`SfCoreCreateParams.flags`)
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

// Warmup flags (`SfWarmupParamsV1.flags`, subframe.warmup.v1)
pub const SF_WARMUP_FLAG_DETERMINISTIC: u32 = 1u32 << 0;

// Vision tensor dtype (`enum SfTensorDtype`)
pub const SF_DTYPE_U8: u32 = 0;
pub const SF_DTYPE_FP16: u32 = 1;
pub const SF_DTYPE_BF16: u32 = 2;
pub const SF_DTYPE_FP32: u32 = 3;

/// Opaque core instance pointer target.
#[repr(C)]
pub struct SfCore {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque external drafter instance pointer target.
#[repr(C)]
pub struct SfDrafter {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque pre-encoded vision span pointer target.
#[repr(C)]
pub struct SfVisionSpan {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Canonical lowercase backend identifier matching `enum SfBackendKind`.
#[must_use]
pub const fn backend_kind_str(kind: u32) -> &'static str {
    match kind {
        SF_BACKEND_CPU_MOCK => "cpu_mock",
        SF_BACKEND_CUDA => "cuda",
        SF_BACKEND_HIP => "hip",
        SF_BACKEND_METAL => "metal",
        _ => "unknown",
    }
}

/// Canonical lowercase collective transport name matching `enum SfCommTransport`.
#[must_use]
pub const fn comm_transport_str(kind: u32) -> &'static str {
    match kind {
        SF_COMM_NONE => "none",
        SF_COMM_PCIE_P2P => "pcie_p2p",
        SF_COMM_NVLINK => "nvlink",
        SF_COMM_IPC => "ipc",
        SF_COMM_ROCE => "roce",
        SF_COMM_ROCE_MULTI => "roce_multi",
        SF_COMM_ROCE_RELAY => "roce_relay",
        _ => "unknown",
    }
}

/// Parse a collective transport string (`none`, `pcie_p2p`, `nvlink`, `ipc`, `roce`, `roce_multi`, `roce_relay`).
pub fn parse_comm_transport(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(SF_COMM_NONE),
        "pcie_p2p" => Ok(SF_COMM_PCIE_P2P),
        "nvlink" => Ok(SF_COMM_NVLINK),
        "ipc" => Ok(SF_COMM_IPC),
        "roce" => Ok(SF_COMM_ROCE),
        "roce_multi" => Ok(SF_COMM_ROCE_MULTI),
        "roce_relay" => Ok(SF_COMM_ROCE_RELAY),
        other => Err(format!(
            "invalid comm_transport `{other}` (expected none, pcie_p2p, nvlink, ipc, roce, roce_multi, or roce_relay)"
        )),
    }
}

/// Canonical lowercase KV group sharding name matching `enum SfKvGroupMode`.
#[must_use]
pub const fn kv_group_mode_str(mode: u32) -> &'static str {
    match mode {
        SF_KV_GROUP_EVEN_SHARD => "even_shard",
        SF_KV_GROUP_REPLICATED => "replicated",
        SF_KV_GROUP_UNEVEN_SPLIT => "uneven_split",
        _ => "unknown",
    }
}

/// Parse a KV group sharding mode string (`even_shard`, `replicated`, `uneven_split`).
pub fn parse_kv_group_mode(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "even_shard" => Ok(SF_KV_GROUP_EVEN_SHARD),
        "replicated" => Ok(SF_KV_GROUP_REPLICATED),
        "uneven_split" => Ok(SF_KV_GROUP_UNEVEN_SPLIT),
        other => Err(format!(
            "invalid kv_group_mode `{other}` (expected even_shard, replicated, or uneven_split)"
        )),
    }
}

fn decode_bitmask(bits: u64, table: &[(u64, &'static str)]) -> Vec<&'static str> {
    table
        .iter()
        .filter_map(|&(mask, name)| ((bits & mask) != 0).then_some(name))
        .collect()
}

/// Decode `SfIsaCaps.feature_flags` into canonical `SF_ISA_FEAT_*` short names.
#[must_use]
pub fn decode_isa_feature_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (SF_ISA_FEAT_FP16_MMA, "FP16_MMA"),
            (SF_ISA_FEAT_BF16_MMA, "BF16_MMA"),
            (SF_ISA_FEAT_FP8_MMA, "FP8_MMA"),
            (SF_ISA_FEAT_MXFP8, "MXFP8"),
            (SF_ISA_FEAT_FP4_MMA, "FP4_MMA"),
            (SF_ISA_FEAT_INT8_WMMA, "INT8_WMMA"),
            (SF_ISA_FEAT_TCGEN05, "TCGEN05"),
            (SF_ISA_FEAT_WMMA11, "WMMA11"),
            (SF_ISA_FEAT_WMMA12, "WMMA12"),
            (SF_ISA_FEAT_PDL, "PDL"),
            (SF_ISA_FEAT_METAL_TENSOR_UNIT, "METAL_TENSOR_UNIT"),
            (SF_ISA_FEAT_ASYNC_COPY, "ASYNC_COPY"),
            (SF_ISA_FEAT_WGMMA, "WGMMA"),
        ],
    )
}

/// Decode `SfDeviceCaps.runtime_flags` into canonical `SF_DEV_FLAG_*` short names.
#[must_use]
pub fn decode_dev_runtime_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (SF_DEV_FLAG_UNIFIED_MEMORY, "UNIFIED_MEMORY"),
            (SF_DEV_FLAG_P2P_SAME_HOST, "P2P_SAME_HOST"),
            (SF_DEV_FLAG_METAL4_QUEUES, "METAL4_QUEUES"),
            (SF_DEV_FLAG_ANE_AVAILABLE, "ANE_AVAILABLE"),
            (SF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED, "TENSOR_LAYOUT_VERIFIED"),
            (SF_DEV_FLAG_GRAPHS_SUPPORTED, "GRAPHS_SUPPORTED"),
            (SF_DEV_FLAG_NVME_DIRECT, "NVME_DIRECT"),
        ],
    )
}

/// Decode `SfModelDesc.state_flags` into canonical `SF_STATE_*` short names.
#[must_use]
pub fn decode_state_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (SF_STATE_PAGED_KV, "PAGED_KV"),
            (SF_STATE_RECURRENT_SSM, "RECURRENT_SSM"),
            (SF_STATE_RECURRENT_REPLAY, "RECURRENT_REPLAY"),
            (SF_STATE_MLA_LATENT, "MLA_LATENT"),
            (SF_STATE_CONV_RING, "CONV_RING"),
            (SF_STATE_AUX_EMBED_CONV, "AUX_EMBED_CONV"),
            (SF_STATE_LOOPED_STEPS, "LOOPED_STEPS"),
        ],
    )
}

/// Decode `SfModelDesc.core_cap_flags` into canonical `SF_CORE_CAP_*` short names.
#[must_use]
pub fn decode_core_cap_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (SF_CORE_CAP_SLOT_COW, "SLOT_COW"),
            (SF_CORE_CAP_SLOT_SPILL, "SLOT_SPILL"),
            (SF_CORE_CAP_IN_MODEL_MTP, "IN_MODEL_MTP"),
            (SF_CORE_CAP_EXT_DRAFTER, "EXT_DRAFTER"),
            (SF_CORE_CAP_VISION_ENCODE, "VISION_ENCODE"),
            (SF_CORE_CAP_LOGITS_TOPK, "LOGITS_TOPK"),
            (SF_CORE_CAP_BATCHED_PREFILL, "BATCHED_PREFILL"),
            (SF_CORE_CAP_DETERMINISTIC, "DETERMINISTIC"),
        ],
    )
}

/// Read a NUL-terminated UTF-8 string from a fixed-size C `char` buffer.
#[must_use]
pub fn fixed_c_str(buf: &[c_char]) -> &str {
    // SAFETY: `c_char` and `u8` have identical size and alignment (1 byte).
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..len]).unwrap_or("")
}

/// Write a UTF-8 string into a fixed-size C `char` buffer with guaranteed NUL termination.
pub fn write_fixed_c_str(dst: &mut [c_char], src: &str) {
    dst.fill(0);
    if dst.is_empty() {
        return;
    }
    let copy_len = src.len().min(dst.len() - 1);
    for (slot, &b) in dst.iter_mut().take(copy_len).zip(src.as_bytes().iter()) {
        *slot = b as c_char;
    }
    dst[copy_len] = 0;
}
