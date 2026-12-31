//! Opt-in `subframe.sampling_step.v1` extension for `rk-mock-core` (zero hot-path allocations).

use crate::ffi_core::{check_header, core_mut, fail_core};
use crate::ffi_step::{KNOWN_STEP_FLAGS, emit_topk_into, mock_step, write_step_telemetry};
use crate::ffi_warmup::{MOCK_CORE_LIMITS_EXT_V1, MOCK_WARMUP_EXT_V1};
use crate::state::{MOCK_VOCAB_SIZE, advance_state, argmax_token, write_topk_row};
use core::ffi::{CStr, c_char, c_void};
use core::mem::size_of;
use rk_abi::{
    SF_ABI_VERSION, SF_ERR_BUFFER_TOO_SMALL, SF_ERR_INVALID_ARG, SF_ERR_INVALID_SLOT,
    SF_ERR_UNSUPPORTED, SF_EXT_CORE_LIMITS_V1, SF_EXT_SAMPLING_STEP_V1, SF_EXT_WARMUP_V1, SF_OK,
    SF_STEP_DECODE, SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP, SfCore, SfExtensionHeader,
    SfSamplingStepExtV1, SfSlotSamplingParamsV1, SfStatus, SfStepInput, SfStepOutput,
    SfStepTelemetry,
};
use std::time::Instant;

const MOCK_SAMPLE_TOP_K: usize = 64;

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }
}

#[inline]
fn sample_token_from_state(
    state: u64,
    params: &SfSlotSamplingParamsV1,
    rng: &mut SplitMix64,
) -> u32 {
    if params.temperature <= 0.0 || !params.temperature.is_finite() {
        return argmax_token(state);
    }
    let eff_k = if params.top_k == 0 {
        MOCK_SAMPLE_TOP_K
    } else {
        (params.top_k as usize).clamp(1, MOCK_SAMPLE_TOP_K)
    };
    if eff_k == 1 {
        return argmax_token(state);
    }

    let mut ids = [0u32; MOCK_SAMPLE_TOP_K];
    let mut logits = [0.0f32; MOCK_SAMPLE_TOP_K];
    let mut probs = [0.0f64; MOCK_SAMPLE_TOP_K];
    let mut row_lse = 0.0f32;
    write_topk_row(
        state,
        eff_k as u32,
        &mut ids[..eff_k],
        &mut logits[..eff_k],
        &mut row_lse,
    );

    let lse = f64::from(row_lse);
    let temp = f64::from(params.temperature).max(1e-6);
    let log_p0 = f64::from(logits[0]) - lse;
    let min_p_threshold = if params.min_p > 0.0 && params.min_p.is_finite() {
        f64::from(params.min_p) * log_p0.exp()
    } else {
        0.0
    };

    let mut kept = 0usize;
    let mut weight_sum = 0.0f64;
    for i in 0..eff_k {
        let log_p = f64::from(logits[i]) - lse;
        if i > 0 && min_p_threshold > 0.0 && log_p.exp() < min_p_threshold {
            break;
        }
        let w = ((log_p - log_p0) / temp).exp();
        probs[i] = w;
        weight_sum += w;
        kept = i + 1;
    }
    if kept <= 1 || weight_sum <= 0.0 || !weight_sum.is_finite() {
        return ids[0];
    }

    let inv_sum = 1.0 / weight_sum;
    for w in &mut probs[..kept] {
        *w *= inv_sum;
    }

    let clamped_top_p = if params.top_p > 0.0 && params.top_p < 1.0 && params.top_p.is_finite() {
        f64::from(params.top_p)
    } else {
        1.0
    };
    let mut nucleus_len = 0usize;
    let mut nucleus_sum = 0.0f64;
    for &p in &probs[..kept] {
        nucleus_sum += p;
        nucleus_len += 1;
        if nucleus_sum >= clamped_top_p {
            break;
        }
    }

    let draw = rng.next_f64() * nucleus_sum;
    let mut acc = 0.0f64;
    for i in 0..nucleus_len {
        acc += probs[i];
        if draw < acc {
            return ids[i];
        }
    }
    ids[nucleus_len.saturating_sub(1)]
}

pub(crate) unsafe extern "C" fn mock_step_sampled(
    core: *mut SfCore,
    input: *const SfStepInput,
    slot_sampling: *const SfSlotSamplingParamsV1,
    output: *mut SfStepOutput,
    opt_tel: *mut SfStepTelemetry,
) -> SfStatus {
    let start = (!opt_tel.is_null()).then(Instant::now);
    let Some(c) = (unsafe { core_mut(core) }) else {
        return SF_ERR_INVALID_ARG;
    };
    c.last_err.clear();
    if input.is_null() || output.is_null() {
        return fail_core(
            c,
            SF_ERR_INVALID_ARG,
            "step_sampled input or output is NULL",
        );
    }
    // SAFETY: Non-null `input` and `output` pointers.
    let inp = unsafe { &*input };
    let out = unsafe { &mut *output };
    if let Err(code) = check_header(inp.struct_size, inp.abi_version, size_of::<SfStepInput>()) {
        return fail_core(c, code, "invalid SfStepInput header");
    }
    if let Err(code) = check_header(out.struct_size, out.abi_version, size_of::<SfStepOutput>()) {
        return fail_core(c, code, "invalid SfStepOutput header");
    }
    if !opt_tel.is_null() {
        // SAFETY: `opt_tel` is non-null.
        let tel = unsafe { &*opt_tel };
        if let Err(code) = check_header(
            tel.struct_size,
            tel.abi_version,
            size_of::<SfStepTelemetry>(),
        ) {
            return fail_core(c, code, "invalid SfStepTelemetry header");
        }
    }
    if (inp.flags & !KNOWN_STEP_FLAGS) != 0 {
        return fail_core(c, SF_ERR_UNSUPPORTED, "unknown SF_STEP_FLAG_* bit");
    }

    let n = inp.num_slots as usize;
    if n == 0 {
        return SF_OK;
    }
    if slot_sampling.is_null() {
        return fail_core(c, SF_ERR_INVALID_ARG, "slot_sampling is NULL");
    }
    if inp.mode != SF_STEP_DECODE {
        // SAFETY: Non-decode modes fall through to standard `mock_step`.
        return unsafe { mock_step(core, input, output, opt_tel) };
    }

    let total = inp.total_tokens as usize;
    if inp.slot_ids.is_null()
        || inp.pos_offsets.is_null()
        || inp.row_counts.is_null()
        || (total > 0 && inp.token_ids.is_null())
    {
        return fail_core(c, SF_ERR_INVALID_ARG, "step input array pointer is NULL");
    }
    // SAFETY: Caller guarantees arrays match `num_slots` / `total_tokens`.
    let slot_ids = unsafe { core::slice::from_raw_parts(inp.slot_ids, n) };
    let pos_offsets = unsafe { core::slice::from_raw_parts(inp.pos_offsets, n) };
    let row_counts = unsafe { core::slice::from_raw_parts(inp.row_counts, n) };
    let token_ids = if total == 0 {
        &[]
    } else {
        unsafe { core::slice::from_raw_parts(inp.token_ids, total) }
    };
    let sampling = unsafe { core::slice::from_raw_parts(slot_sampling, n) };

    let sum_rows: usize = row_counts.iter().map(|&r| r as usize).sum();
    if sum_rows != total {
        return fail_core(c, SF_ERR_INVALID_ARG, "sum(row_counts) != total_tokens");
    }

    let use_mtp = (inp.flags & SF_STEP_FLAG_USE_MTP) != 0;
    let return_topk = (inp.flags & SF_STEP_FLAG_RETURN_TOPK) != 0;
    if return_topk && (inp.top_k == 0 || inp.top_k > MOCK_VOCAB_SIZE) {
        return fail_core(c, SF_ERR_INVALID_ARG, "invalid top_k for RETURN_TOPK");
    }
    if use_mtp && out.out_accepted_counts.is_null() {
        return fail_core(
            c,
            SF_ERR_INVALID_ARG,
            "DECODE|USE_MTP requires out_accepted_counts",
        );
    }
    if out.out_tokens.is_null() || (out.out_tokens_cap as usize) < n {
        return fail_core(c, SF_ERR_BUFFER_TOO_SMALL, "decode out_tokens too small");
    }
    if return_topk && !use_mtp {
        if out.out_top_ids.is_null() || out.out_top_logits.is_null() || out.out_row_lse.is_null() {
            return fail_core(c, SF_ERR_INVALID_ARG, "decode RETURN_TOPK buffer is NULL");
        }
        if (out.out_topk_rows_cap as usize) < n {
            return fail_core(
                c,
                SF_ERR_BUFFER_TOO_SMALL,
                "decode topk rows buffer too small",
            );
        }
    }

    let mut total_planned_mtp = 0usize;
    for i in 0..n {
        if row_counts[i] != 1 {
            return fail_core(c, SF_ERR_INVALID_ARG, "decode requires row_counts[i] == 1");
        }
        let pos0 = pos_offsets[i] as usize;
        let Some(slot) = c.slots.get(slot_ids[i] as usize) else {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot_id out of range");
        };
        if !slot.active || slot.spilled {
            return fail_core(c, SF_ERR_INVALID_SLOT, "slot inactive or spilled");
        }
        if pos0 != slot.seq_len || pos0 + 1 > c.max_seq_len {
            return fail_core(c, SF_ERR_INVALID_ARG, "decode pos_offset out of bounds");
        }
        if use_mtp {
            let remaining_seq = c.max_seq_len - pos0;
            let desired = 1 + ((slot.state_history[pos0] >> 48) as usize % 4);
            total_planned_mtp += desired.min(remaining_seq);
        }
    }
    if use_mtp && (out.out_tokens_cap as usize) < total_planned_mtp {
        return fail_core(
            c,
            SF_ERR_BUFFER_TOO_SMALL,
            "MTP out_tokens_cap smaller than planned batch emission",
        );
    }

    let non_terminal_pp = c.topology.is_non_terminal_pp_stage();
    let sentinel_tok = c.topology.sentinel_token();
    let mut out_cursor = 0usize;
    let mut topk_cursor = 0usize;

    for i in 0..n {
        let pos0 = pos_offsets[i] as usize;
        let slot = &mut c.slots[slot_ids[i] as usize];
        let first_tok = token_ids[i];
        let mut rng = SplitMix64::new(sampling[i].seed);

        if !use_mtp {
            let next_state = advance_state(slot.state_history[pos0], pos0 as u32, first_tok, 0);
            slot.state_history[pos0 + 1] = next_state;
            slot.seq_len = pos0 + 1;
            let pred = sample_token_from_state(next_state, &sampling[i], &mut rng);
            // SAFETY: `out_tokens` has capacity `>= n`.
            unsafe {
                *out.out_tokens.add(i) = if non_terminal_pp { sentinel_tok } else { pred };
            }
            if return_topk {
                if let Err(code) = emit_topk_into(
                    next_state,
                    topk_cursor,
                    inp.top_k,
                    non_terminal_pp,
                    sentinel_tok,
                    out,
                ) {
                    return fail_core(c, code, "decode RETURN_TOPK buffer error");
                }
                topk_cursor += 1;
            }
        } else {
            let remaining_seq = c.max_seq_len - pos0;
            let desired = 1 + ((slot.state_history[pos0] >> 48) as usize % 4);
            let emitted = desired.min(remaining_seq);

            let mut cur_state = slot.state_history[pos0];
            let mut feed_tok = first_tok;
            for m in 0..emitted {
                cur_state = advance_state(cur_state, (pos0 + m) as u32, feed_tok, 0);
                slot.state_history[pos0 + 1 + m] = cur_state;
                let pred = sample_token_from_state(cur_state, &sampling[i], &mut rng);
                // SAFETY: Preflight verified `sum(emitted) <= out_tokens_cap`.
                unsafe {
                    *out.out_tokens.add(out_cursor + m) =
                        if non_terminal_pp { sentinel_tok } else { pred };
                }
                feed_tok = pred;
            }
            slot.seq_len = pos0 + emitted;
            out_cursor += emitted;
            // SAFETY: `out_accepted_counts` has length `>= n`.
            unsafe {
                *out.out_accepted_counts.add(i) = emitted as u32;
            }
        }
    }

    write_step_telemetry(c, inp.mode, inp.flags, start, opt_tel);
    SF_OK
}

/// Static `subframe.sampling_step.v1` extension table exported by `rk-mock-core`.
pub static MOCK_SAMPLING_STEP_EXT_V1: SfSamplingStepExtV1 = SfSamplingStepExtV1 {
    header: SfExtensionHeader {
        struct_size: size_of::<SfSamplingStepExtV1>() as u32,
        abi_version: SF_ABI_VERSION,
    },
    step_sampled: Some(mock_step_sampled),
};

/// Optional C ABI extension query symbol exported by `rk-mock-core`.
///
/// # Safety
/// `ext_id` must be NULL or a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_core_query_extension_v1(ext_id: *const c_char) -> *const c_void {
    if ext_id.is_null() {
        return core::ptr::null();
    }
    // SAFETY: Caller passed a NUL-terminated C string.
    let Ok(name) = unsafe { CStr::from_ptr(ext_id) }.to_str() else {
        return core::ptr::null();
    };
    match name {
        SF_EXT_SAMPLING_STEP_V1 => core::ptr::from_ref(&MOCK_SAMPLING_STEP_EXT_V1).cast::<c_void>(),
        SF_EXT_WARMUP_V1 => core::ptr::from_ref(&MOCK_WARMUP_EXT_V1).cast::<c_void>(),
        SF_EXT_CORE_LIMITS_V1 => core::ptr::from_ref(&MOCK_CORE_LIMITS_EXT_V1).cast::<c_void>(),
        _ => core::ptr::null(),
    }
}
