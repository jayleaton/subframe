//! Deterministic CPU reference state, synthetic logits, and zero-alloc slot pool.

use core::cell::RefCell;
use core::ffi::c_char;
use core::mem::size_of;
use rk_abi::{
    SF_ABI_VERSION_MAJOR, SF_ERR_ABI_MISMATCH, SF_ERR_INVALID_ARG, SfStatus, SfTopologyConfig,
    comm_transport_str, write_fixed_c_str,
};

pub const PP_NON_TERMINAL_SENTINEL_TOKEN: u32 = 0xFFFF_FF00;
pub const PP_NON_TERMINAL_SENTINEL_LOGIT: f32 = -9999.0;

pub const DEFAULT_MAX_BATCH_SLOTS: usize = 32;
pub const MAX_ALLOWED_BATCH_SLOTS: usize = 256;
pub const DEFAULT_MAX_SEQ_LEN: usize = 4096;
pub const MAX_ALLOWED_SEQ_LEN: usize = 65_536;
pub const DEFAULT_KV_PAGE_TOKENS: u32 = 16;
pub const MOCK_VOCAB_SIZE: u32 = 32_768; // power of two for bijective coprime stride
pub const MOCK_MAX_DRAFT_WIDTH: u32 = 14;
pub const MOCK_STEP1_WIDTH: u32 = 7;
pub const MAX_VERIFY_TOKENS: usize = (MOCK_MAX_DRAFT_WIDTH as usize) + 1;
pub const INIT_STATE: u64 = 0x517c_c1b7_2722_0a95;

const PEAK_COUNT: u32 = 64;
const BG_LOGIT: f32 = -8.0;

/// Fixed-size NUL-terminated error buffer (zero heap allocations on write).
pub struct ErrorBuf {
    bytes: [c_char; 256],
}

impl Default for ErrorBuf {
    fn default() -> Self {
        Self { bytes: [0; 256] }
    }
}

impl ErrorBuf {
    pub fn clear(&mut self) {
        self.bytes[0] = 0;
    }

    pub fn set(&mut self, msg: &str) {
        write_fixed_c_str(&mut self.bytes, msg);
    }

    pub fn as_ptr(&self) -> *const c_char {
        self.bytes.as_ptr()
    }
}

thread_local! {
    static THREAD_LAST_ERROR: RefCell<ErrorBuf> = RefCell::new(ErrorBuf::default());
}

pub fn clear_thread_error() {
    THREAD_LAST_ERROR.with(|cell| cell.borrow_mut().clear());
}

pub fn set_thread_error(msg: &str) {
    THREAD_LAST_ERROR.with(|cell| cell.borrow_mut().set(msg));
}

pub fn thread_error_ptr() -> *const c_char {
    THREAD_LAST_ERROR.with(|cell| cell.borrow().as_ptr())
}

/// Pure deterministic state transition for one token at sequence position `pos`.
#[inline]
#[must_use]
pub fn advance_state(prev: u64, pos: u32, token: u32, vision_mix: u64) -> u64 {
    let mut x = prev
        ^ u64::from(pos).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ u64::from(token).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ vision_mix;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic greedy argmax token in `0..MOCK_VOCAB_SIZE`.
#[inline]
#[must_use]
pub const fn argmax_token(state: u64) -> u32 {
    (state as u32) & (MOCK_VOCAB_SIZE - 1)
}

#[inline]
fn peak_logit(state: u64, rank: u32) -> f32 {
    let mix = state
        .wrapping_add(u64::from(rank).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let jitter = ((mix >> 56) as f32) * 0.0005;
    12.0 - 0.30 * (rank as f32) - jitter
}

/// Compute exact full-vocab `log_sum_exp` and write descending top-K IDs/logits with 0 allocs.
#[inline]
pub fn write_topk_row(
    state: u64,
    top_k: u32,
    out_ids: &mut [u32],
    out_logits: &mut [f32],
    out_lse: &mut f32,
) {
    let mask = MOCK_VOCAB_SIZE - 1;
    let base = argmax_token(state);
    // Odd stride guarantees gcd(stride, 32768) == 1 -> all top_k token IDs are strictly distinct.
    let stride = (((state >> 16) as u32) | 1) & mask;

    let max_logit = f64::from(peak_logit(state, 0));
    let mut sum_exp = 0.0f64;
    for r in 0..PEAK_COUNT {
        let l = f64::from(peak_logit(state, r));
        sum_exp += (l - max_logit).exp();
    }
    let bg_count = f64::from(MOCK_VOCAB_SIZE - PEAK_COUNT);
    sum_exp += bg_count * (f64::from(BG_LOGIT) - max_logit).exp();
    *out_lse = (max_logit + sum_exp.ln()) as f32;

    let k = (top_k.min(MOCK_VOCAB_SIZE)) as usize;
    for r in 0..k {
        let r_u32 = r as u32;
        out_ids[r] = base.wrapping_add(r_u32.wrapping_mul(stride)) & mask;
        out_logits[r] = if r_u32 < PEAK_COUNT {
            peak_logit(state, r_u32)
        } else {
            BG_LOGIT
        };
    }
}

/// Exact full-vocab logit for any token ID `v` given `state` (used in tests to verify `out_row_lse`).
#[must_use]
pub fn exact_vocab_logit(state: u64, token_id: u32) -> f32 {
    let mask = MOCK_VOCAB_SIZE - 1;
    let base = argmax_token(state);
    let stride = (((state >> 16) as u32) | 1) & mask;
    for r in 0..PEAK_COUNT {
        if (base.wrapping_add(r.wrapping_mul(stride)) & mask) == token_id {
            return peak_logit(state, r);
        }
    }
    BG_LOGIT
}

/// Pre-allocated per-slot state (zero heap allocations after `core_create`).
pub struct MockSlot {
    pub active: bool,
    pub spilled: bool,
    pub seq_len: usize,
    pub state_history: Vec<u64>,
    pub has_snapshot: bool,
    pub snapshot_len: usize,
    pub pending_verify: bool,
    pub pending_verify_base_len: usize,
    pub pending_verify_len: usize,
    pub pending_verify_states: [u64; MAX_VERIFY_TOKENS],
}

impl MockSlot {
    pub fn with_capacity(max_seq_len: usize) -> Self {
        let mut state_history = vec![0u64; max_seq_len + 1];
        state_history[0] = INIT_STATE;
        Self {
            active: false,
            spilled: false,
            seq_len: 0,
            state_history,
            has_snapshot: false,
            snapshot_len: 0,
            pending_verify: false,
            pending_verify_base_len: 0,
            pending_verify_len: 0,
            pending_verify_states: [0; MAX_VERIFY_TOKENS],
        }
    }

    #[inline]
    pub fn reset_contents(&mut self) {
        self.spilled = false;
        self.seq_len = 0;
        self.state_history[0] = INIT_STATE;
        self.has_snapshot = false;
        self.snapshot_len = 0;
        self.pending_verify = false;
        self.pending_verify_base_len = 0;
        self.pending_verify_len = 0;
    }

    #[inline]
    pub fn current_state(&self) -> u64 {
        self.state_history[self.seq_len]
    }
}

/// Topology metadata stored inside [`MockCoreState`] from `SfCoreCreateParams.topology`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MockTopology {
    pub tp_size: u32,
    pub pp_size: u32,
    pub ep_size: u32,
    pub tp_rank: u32,
    pub pp_rank: u32,
    pub ep_rank: u32,
    pub world_size: u32,
    pub global_rank: u32,
    pub comm_transport: u32,
}

impl Default for MockTopology {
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
        }
    }
}

impl MockTopology {
    /// Validate and copy an optional raw `SfTopologyConfig` pointer.
    ///
    /// # Safety
    /// If `ptr` is non-null it must point to a valid `SfTopologyConfig`.
    pub unsafe fn from_raw(ptr: *const SfTopologyConfig) -> Result<Self, (SfStatus, &'static str)> {
        if ptr.is_null() {
            return Ok(Self::default());
        }
        // SAFETY: Caller guarantees non-null `ptr` is readable.
        let t = unsafe { &*ptr };
        if (t.struct_size as usize) < size_of::<SfTopologyConfig>() {
            return Err((SF_ERR_INVALID_ARG, "invalid SfTopologyConfig struct_size"));
        }
        if (t.abi_version >> 16) != SF_ABI_VERSION_MAJOR {
            return Err((SF_ERR_ABI_MISMATCH, "invalid SfTopologyConfig abi_version"));
        }
        let product = t
            .tp_size
            .checked_mul(t.pp_size)
            .and_then(|v| v.checked_mul(t.ep_size));
        if t.tp_size == 0
            || t.pp_size == 0
            || t.ep_size == 0
            || product != Some(t.world_size)
            || t.tp_rank >= t.tp_size
            || t.pp_rank >= t.pp_size
            || t.ep_rank >= t.ep_size
            || t.global_rank >= t.world_size
        {
            return Err((
                SF_ERR_INVALID_ARG,
                "invalid SfTopologyConfig rank dimensions",
            ));
        }
        Ok(Self {
            tp_size: t.tp_size,
            pp_size: t.pp_size,
            ep_size: t.ep_size,
            tp_rank: t.tp_rank,
            pp_rank: t.pp_rank,
            ep_rank: t.ep_rank,
            world_size: t.world_size,
            global_rank: t.global_rank,
            comm_transport: t.comm_transport,
        })
    }

    #[inline]
    #[must_use]
    pub const fn is_non_terminal_pp_stage(&self) -> bool {
        self.pp_size > 1 && self.pp_rank + 1 < self.pp_size
    }

    #[inline]
    #[must_use]
    pub const fn sentinel_token(&self) -> u32 {
        PP_NON_TERMINAL_SENTINEL_TOKEN | (self.pp_rank & 0xff)
    }
}

/// Internal state behind opaque `SfCore*`.
pub struct MockCoreState {
    pub device_index: u32,
    pub max_batch_slots: usize,
    pub max_seq_len: usize,
    pub kv_page_tokens: u32,
    pub topology: MockTopology,
    pub weights_loaded: bool,
    pub warmup_calls: u32,
    pub warmup_had_drafter: bool,
    pub last_warmup_flags: u32,
    pub model_id: [c_char; 64],
    pub capabilities_json: String,
    pub slots: Vec<MockSlot>,
    pub last_err: ErrorBuf,
}

impl MockCoreState {
    pub fn new(
        device_index: u32,
        max_batch_slots: usize,
        max_seq_len: usize,
        topology: MockTopology,
    ) -> Self {
        let mut model_id = [0 as c_char; 64];
        write_fixed_c_str(&mut model_id, "mock/reference-core-v1");

        let mut slots = Vec::with_capacity(max_batch_slots);
        for _ in 0..max_batch_slots {
            slots.push(MockSlot::with_capacity(max_seq_len));
        }

        let mut state = Self {
            device_index,
            max_batch_slots,
            max_seq_len,
            kv_page_tokens: DEFAULT_KV_PAGE_TOKENS,
            topology,
            weights_loaded: false,
            warmup_calls: 0,
            warmup_had_drafter: false,
            last_warmup_flags: 0,
            model_id,
            capabilities_json: String::new(),
            slots,
            last_err: ErrorBuf::default(),
        };
        state.rebuild_capabilities_json();
        state
    }

    pub fn rebuild_capabilities_json(&mut self) {
        let is_pp_terminal = !self.topology.is_non_terminal_pp_stage();
        self.capabilities_json = format!(
            "{{\"backend\":\"cpu_mock\",\"model_id\":\"mock/reference-core-v1\",\"vocab_size\":{},\"max_batch_slots\":{},\"max_seq_len\":{},\"kv_page_tokens\":{},\"supports_ext_drafter\":true,\"supports_in_model_mtp\":true,\"supports_vision_encode\":true,\"supports_logits_topk\":true,\"supports_warmup\":true,\"warmup_calls\":{},\"warmup_had_drafter\":{},\"topology\":{{\"tp_size\":{},\"pp_size\":{},\"ep_size\":{},\"tp_rank\":{},\"pp_rank\":{},\"ep_rank\":{},\"world_size\":{},\"global_rank\":{},\"comm_transport\":\"{}\",\"is_pp_terminal\":{}}}}}",
            MOCK_VOCAB_SIZE,
            self.max_batch_slots,
            self.max_seq_len,
            self.kv_page_tokens,
            self.warmup_calls,
            self.warmup_had_drafter,
            self.topology.tp_size,
            self.topology.pp_size,
            self.topology.ep_size,
            self.topology.tp_rank,
            self.topology.pp_rank,
            self.topology.ep_rank,
            self.topology.world_size,
            self.topology.global_rank,
            comm_transport_str(self.topology.comm_transport),
            is_pp_terminal
        );
    }

    #[inline]
    pub fn kv_pages_used(&self) -> u32 {
        let page = self.kv_page_tokens as usize;
        self.slots
            .iter()
            .filter(|s| s.active && !s.spilled && s.seq_len > 0)
            .map(|s| s.seq_len.div_ceil(page) as u32)
            .sum()
    }

    #[inline]
    pub fn kv_pages_total(&self) -> u32 {
        let pages_per_slot = self.max_seq_len.div_ceil(self.kv_page_tokens as usize);
        (self.max_batch_slots * pages_per_slot) as u32
    }
}

/// Per-slot state inside the mock external drafter.
#[derive(Clone, Copy)]
pub struct DrafterSlot {
    pub spilled: bool,
    pub absorbed_state: u64,
    pub absorbed_len: usize,
    pub last_absorbed_count: u32,
}

impl Default for DrafterSlot {
    fn default() -> Self {
        Self {
            spilled: false,
            absorbed_state: INIT_STATE,
            absorbed_len: 0,
            last_absorbed_count: 0,
        }
    }
}

/// Internal state behind opaque `SfDrafter*`.
pub struct MockDrafterState {
    pub max_draft_width: u32,
    pub step1_width: u32,
    pub slots: Vec<DrafterSlot>,
}

/// Internal state behind opaque `SfVisionSpan*`.
pub struct MockVisionSpanState {
    pub insert_token_pos: u32,
    pub digest: u64,
}
