//! C11 ABI constants, status codes, flags, opaque types, and fixed-buffer string helpers.

use core::ffi::c_char;
use core::marker::{PhantomData, PhantomPinned};

pub const LMF_ABI_VERSION_MAJOR: u32 = 1;
pub const LMF_ABI_VERSION_MINOR: u32 = 0;
pub const LMF_ABI_VERSION: u32 = (LMF_ABI_VERSION_MAJOR << 16) | LMF_ABI_VERSION_MINOR;

pub const LMF_INVALID_SLOT_ID: u32 = u32::MAX;

/// Status code stored as `int32_t` across the C ABI boundary.
pub type LmfStatus = i32;

pub const LMF_OK: LmfStatus = 0;
pub const LMF_ERR_INVALID_ARG: LmfStatus = -1;
pub const LMF_ERR_ABI_MISMATCH: LmfStatus = -2;
pub const LMF_ERR_OUT_OF_MEMORY: LmfStatus = -3;
pub const LMF_ERR_NO_FREE_SLOTS: LmfStatus = -4;
pub const LMF_ERR_INVALID_SLOT: LmfStatus = -5;
pub const LMF_ERR_UNSUPPORTED: LmfStatus = -6;
pub const LMF_ERR_IO: LmfStatus = -7;
pub const LMF_ERR_BACKEND: LmfStatus = -8;
pub const LMF_ERR_WEIGHTS: LmfStatus = -9;
pub const LMF_ERR_STATE_NOT_REPLAYABLE: LmfStatus = -10;
pub const LMF_ERR_BUFFER_TOO_SMALL: LmfStatus = -11;
pub const LMF_ERR_INTERNAL: LmfStatus = -12;

// Backend kind (`enum LmfBackendKind`)
pub const LMF_BACKEND_CPU_MOCK: u32 = 0;
pub const LMF_BACKEND_CUDA: u32 = 1;
pub const LMF_BACKEND_HIP: u32 = 2;
pub const LMF_BACKEND_METAL: u32 = 3;

// ISA feature bits (`LmfIsaCaps.feature_flags`)
pub const LMF_ISA_FEAT_FP16_MMA: u64 = 1u64 << 0;
pub const LMF_ISA_FEAT_BF16_MMA: u64 = 1u64 << 1;
pub const LMF_ISA_FEAT_FP8_MMA: u64 = 1u64 << 2;
pub const LMF_ISA_FEAT_MXFP8: u64 = 1u64 << 3;
pub const LMF_ISA_FEAT_FP4_MMA: u64 = 1u64 << 4;
pub const LMF_ISA_FEAT_INT8_WMMA: u64 = 1u64 << 5;
pub const LMF_ISA_FEAT_TCGEN05: u64 = 1u64 << 6;
pub const LMF_ISA_FEAT_WMMA11: u64 = 1u64 << 7;
pub const LMF_ISA_FEAT_WMMA12: u64 = 1u64 << 8;
pub const LMF_ISA_FEAT_PDL: u64 = 1u64 << 9;
pub const LMF_ISA_FEAT_METAL_TENSOR_UNIT: u64 = 1u64 << 10;
pub const LMF_ISA_FEAT_ASYNC_COPY: u64 = 1u64 << 11;
pub const LMF_ISA_FEAT_WGMMA: u64 = 1u64 << 12;

// Device runtime feature bits (`LmfDeviceCaps.runtime_flags`)
pub const LMF_DEV_FLAG_UNIFIED_MEMORY: u64 = 1u64 << 0;
pub const LMF_DEV_FLAG_P2P_SAME_HOST: u64 = 1u64 << 1;
pub const LMF_DEV_FLAG_METAL4_QUEUES: u64 = 1u64 << 2;
pub const LMF_DEV_FLAG_ANE_AVAILABLE: u64 = 1u64 << 3;
pub const LMF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED: u64 = 1u64 << 4;
pub const LMF_DEV_FLAG_GRAPHS_SUPPORTED: u64 = 1u64 << 5;
pub const LMF_DEV_FLAG_NVME_DIRECT: u64 = 1u64 << 6;

// Collective transport (`enum LmfCommTransport`)
pub const LMF_COMM_NONE: u32 = 0;
pub const LMF_COMM_PCIE_P2P: u32 = 1;
pub const LMF_COMM_NVLINK: u32 = 2;
pub const LMF_COMM_IPC: u32 = 3;
pub const LMF_COMM_ROCE: u32 = 4;
pub const LMF_COMM_ROCE_MULTI: u32 = 5;
pub const LMF_COMM_ROCE_RELAY: u32 = 6;

// KV group sharding (`enum LmfKvGroupMode`)
pub const LMF_KV_GROUP_EVEN_SHARD: u32 = 0;
pub const LMF_KV_GROUP_REPLICATED: u32 = 1;
pub const LMF_KV_GROUP_UNEVEN_SPLIT: u32 = 2;

// Execution kind (`enum LmfExecutionKind`)
pub const LMF_EXEC_CAUSAL_LM: u32 = 0;
pub const LMF_EXEC_MULTIMODAL_LM: u32 = 1;
pub const LMF_EXEC_DIFFUSION: u32 = 2;
pub const LMF_EXEC_AUDIO_ENCODER: u32 = 3;
pub const LMF_EXEC_TTS_CODEC: u32 = 4;
pub const LMF_EXEC_DECISION_HEAD: u32 = 5;

// Weight format (`enum LmfWeightFormat`)
pub const LMF_FMT_UNKNOWN: u32 = 0;
pub const LMF_FMT_BF16: u32 = 1;
pub const LMF_FMT_FP16: u32 = 2;
pub const LMF_FMT_FP8_BLOCK128: u32 = 3;
pub const LMF_FMT_MXFP8: u32 = 4;
pub const LMF_FMT_NVFP4: u32 = 5;
pub const LMF_FMT_EXL3: u32 = 6;
pub const LMF_FMT_AWQ: u32 = 7;
pub const LMF_FMT_GGML: u32 = 8;
pub const LMF_FMT_MIXED: u32 = 9;
pub const LMF_FMT_CUSTOM: u32 = 255;

// Vision encoder placement (`enum LmfVisionPlacement`)
pub const LMF_VISION_NONE: u32 = 0;
pub const LMF_VISION_REPLICATED: u32 = 1;
pub const LMF_VISION_STAGE0: u32 = 2;
pub const LMF_VISION_LAST_RANK: u32 = 3;
pub const LMF_VISION_HOST_STAGED: u32 = 4;

// Hybrid state topology bits (`LmfModelDesc.state_flags`)
pub const LMF_STATE_PAGED_KV: u64 = 1u64 << 0;
pub const LMF_STATE_RECURRENT_SSM: u64 = 1u64 << 1;
pub const LMF_STATE_RECURRENT_REPLAY: u64 = 1u64 << 2;
pub const LMF_STATE_MLA_LATENT: u64 = 1u64 << 3;
pub const LMF_STATE_CONV_RING: u64 = 1u64 << 4;
pub const LMF_STATE_PLE_CONV: u64 = 1u64 << 5;
pub const LMF_STATE_LOOPED_STEPS: u64 = 1u64 << 6;

// Core capability bits (`LmfModelDesc.core_cap_flags`)
pub const LMF_CORE_CAP_SLOT_COW: u64 = 1u64 << 0;
pub const LMF_CORE_CAP_SLOT_SPILL: u64 = 1u64 << 1;
pub const LMF_CORE_CAP_IN_MODEL_MTP: u64 = 1u64 << 2;
pub const LMF_CORE_CAP_EXT_DRAFTER: u64 = 1u64 << 3;
pub const LMF_CORE_CAP_VISION_ENCODE: u64 = 1u64 << 4;
pub const LMF_CORE_CAP_LOGITS_TOPK: u64 = 1u64 << 5;
pub const LMF_CORE_CAP_BATCHED_PREFILL: u64 = 1u64 << 6;
pub const LMF_CORE_CAP_DETERMINISTIC: u64 = 1u64 << 7;

// Step mode (`enum LmfStepMode`)
pub const LMF_STEP_PREFILL: u32 = 0;
pub const LMF_STEP_DECODE: u32 = 1;
pub const LMF_STEP_VERIFY_REPLAY: u32 = 2;

// Step flags (`LmfStepInput.flags`)
pub const LMF_STEP_FLAG_DETERMINISTIC: u32 = 1u32 << 0;
pub const LMF_STEP_FLAG_USE_MTP: u32 = 1u32 << 1;
pub const LMF_STEP_FLAG_RETURN_TOPK: u32 = 1u32 << 2;
pub const LMF_STEP_FLAG_CAPTURE_PHASE: u32 = 1u32 << 3;
pub const LMF_STEP_FLAG_ALL_ROW_LOGITS: u32 = 1u32 << 4;
pub const LMF_STEP_FLAG_PREFILL_NO_LOGITS: u32 = 1u32 << 5;

// Drafter flags (`LmfDrafterDesc.drafter_flags`)
pub const LMF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB: u32 = 1u32 << 0;
pub const LMF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT: u32 = 1u32 << 1;
pub const LMF_DRAFTER_FLAG_EMITS_CONFIDENCES: u32 = 1u32 << 2;

// Vision tensor dtype (`enum LmfTensorDtype`)
pub const LMF_DTYPE_U8: u32 = 0;
pub const LMF_DTYPE_FP16: u32 = 1;
pub const LMF_DTYPE_BF16: u32 = 2;
pub const LMF_DTYPE_FP32: u32 = 3;

/// Opaque core instance pointer target.
#[repr(C)]
pub struct LmfCore {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque external drafter instance pointer target.
#[repr(C)]
pub struct LmfDrafter {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque pre-encoded vision span pointer target.
#[repr(C)]
pub struct LmfVisionSpan {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Canonical lowercase backend identifier matching `enum LmfBackendKind`.
#[must_use]
pub const fn backend_kind_str(kind: u32) -> &'static str {
    match kind {
        LMF_BACKEND_CPU_MOCK => "cpu_mock",
        LMF_BACKEND_CUDA => "cuda",
        LMF_BACKEND_HIP => "hip",
        LMF_BACKEND_METAL => "metal",
        _ => "unknown",
    }
}

/// Canonical lowercase collective transport name matching `enum LmfCommTransport`.
#[must_use]
pub const fn comm_transport_str(kind: u32) -> &'static str {
    match kind {
        LMF_COMM_NONE => "none",
        LMF_COMM_PCIE_P2P => "pcie_p2p",
        LMF_COMM_NVLINK => "nvlink",
        LMF_COMM_IPC => "ipc",
        LMF_COMM_ROCE => "roce",
        LMF_COMM_ROCE_MULTI => "roce_multi",
        LMF_COMM_ROCE_RELAY => "roce_relay",
        _ => "unknown",
    }
}

/// Parse a collective transport string (`none`, `pcie_p2p`, `nvlink`, `ipc`, `roce`, `roce_multi`, `roce_relay`).
pub fn parse_comm_transport(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(LMF_COMM_NONE),
        "pcie_p2p" => Ok(LMF_COMM_PCIE_P2P),
        "nvlink" => Ok(LMF_COMM_NVLINK),
        "ipc" => Ok(LMF_COMM_IPC),
        "roce" => Ok(LMF_COMM_ROCE),
        "roce_multi" => Ok(LMF_COMM_ROCE_MULTI),
        "roce_relay" => Ok(LMF_COMM_ROCE_RELAY),
        other => Err(format!(
            "invalid comm_transport `{other}` (expected none, pcie_p2p, nvlink, ipc, roce, roce_multi, or roce_relay)"
        )),
    }
}

/// Canonical lowercase KV group sharding name matching `enum LmfKvGroupMode`.
#[must_use]
pub const fn kv_group_mode_str(mode: u32) -> &'static str {
    match mode {
        LMF_KV_GROUP_EVEN_SHARD => "even_shard",
        LMF_KV_GROUP_REPLICATED => "replicated",
        LMF_KV_GROUP_UNEVEN_SPLIT => "uneven_split",
        _ => "unknown",
    }
}

/// Parse a KV group sharding mode string (`even_shard`, `replicated`, `uneven_split`).
pub fn parse_kv_group_mode(raw: &str) -> Result<u32, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "even_shard" => Ok(LMF_KV_GROUP_EVEN_SHARD),
        "replicated" => Ok(LMF_KV_GROUP_REPLICATED),
        "uneven_split" => Ok(LMF_KV_GROUP_UNEVEN_SPLIT),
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

/// Decode `LmfIsaCaps.feature_flags` into canonical `LMF_ISA_FEAT_*` short names.
#[must_use]
pub fn decode_isa_feature_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (LMF_ISA_FEAT_FP16_MMA, "FP16_MMA"),
            (LMF_ISA_FEAT_BF16_MMA, "BF16_MMA"),
            (LMF_ISA_FEAT_FP8_MMA, "FP8_MMA"),
            (LMF_ISA_FEAT_MXFP8, "MXFP8"),
            (LMF_ISA_FEAT_FP4_MMA, "FP4_MMA"),
            (LMF_ISA_FEAT_INT8_WMMA, "INT8_WMMA"),
            (LMF_ISA_FEAT_TCGEN05, "TCGEN05"),
            (LMF_ISA_FEAT_WMMA11, "WMMA11"),
            (LMF_ISA_FEAT_WMMA12, "WMMA12"),
            (LMF_ISA_FEAT_PDL, "PDL"),
            (LMF_ISA_FEAT_METAL_TENSOR_UNIT, "METAL_TENSOR_UNIT"),
            (LMF_ISA_FEAT_ASYNC_COPY, "ASYNC_COPY"),
            (LMF_ISA_FEAT_WGMMA, "WGMMA"),
        ],
    )
}

/// Decode `LmfDeviceCaps.runtime_flags` into canonical `LMF_DEV_FLAG_*` short names.
#[must_use]
pub fn decode_dev_runtime_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (LMF_DEV_FLAG_UNIFIED_MEMORY, "UNIFIED_MEMORY"),
            (LMF_DEV_FLAG_P2P_SAME_HOST, "P2P_SAME_HOST"),
            (LMF_DEV_FLAG_METAL4_QUEUES, "METAL4_QUEUES"),
            (LMF_DEV_FLAG_ANE_AVAILABLE, "ANE_AVAILABLE"),
            (
                LMF_DEV_FLAG_TENSOR_LAYOUT_VERIFIED,
                "TENSOR_LAYOUT_VERIFIED",
            ),
            (LMF_DEV_FLAG_GRAPHS_SUPPORTED, "GRAPHS_SUPPORTED"),
            (LMF_DEV_FLAG_NVME_DIRECT, "NVME_DIRECT"),
        ],
    )
}

/// Decode `LmfModelDesc.state_flags` into canonical `LMF_STATE_*` short names.
#[must_use]
pub fn decode_state_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (LMF_STATE_PAGED_KV, "PAGED_KV"),
            (LMF_STATE_RECURRENT_SSM, "RECURRENT_SSM"),
            (LMF_STATE_RECURRENT_REPLAY, "RECURRENT_REPLAY"),
            (LMF_STATE_MLA_LATENT, "MLA_LATENT"),
            (LMF_STATE_CONV_RING, "CONV_RING"),
            (LMF_STATE_PLE_CONV, "PLE_CONV"),
            (LMF_STATE_LOOPED_STEPS, "LOOPED_STEPS"),
        ],
    )
}

/// Decode `LmfModelDesc.core_cap_flags` into canonical `LMF_CORE_CAP_*` short names.
#[must_use]
pub fn decode_core_cap_flags(bits: u64) -> Vec<&'static str> {
    decode_bitmask(
        bits,
        &[
            (LMF_CORE_CAP_SLOT_COW, "SLOT_COW"),
            (LMF_CORE_CAP_SLOT_SPILL, "SLOT_SPILL"),
            (LMF_CORE_CAP_IN_MODEL_MTP, "IN_MODEL_MTP"),
            (LMF_CORE_CAP_EXT_DRAFTER, "EXT_DRAFTER"),
            (LMF_CORE_CAP_VISION_ENCODE, "VISION_ENCODE"),
            (LMF_CORE_CAP_LOGITS_TOPK, "LOGITS_TOPK"),
            (LMF_CORE_CAP_BATCHED_PREFILL, "BATCHED_PREFILL"),
            (LMF_CORE_CAP_DETERMINISTIC, "DETERMINISTIC"),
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
