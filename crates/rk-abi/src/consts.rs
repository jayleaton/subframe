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
