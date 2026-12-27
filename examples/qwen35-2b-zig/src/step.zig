const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kv = @import("kv.zig");
const layers = @import("layers.zig");

const SUPPORTED_STEP_FLAGS: u32 =
    abi.SF_STEP_FLAG_DETERMINISTIC |
    abi.SF_STEP_FLAG_RETURN_TOPK |
    abi.SF_STEP_FLAG_CAPTURE_PHASE |
    abi.SF_STEP_FLAG_ALL_ROW_LOGITS |
    abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;

pub fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

pub fn commitBatch(
    cfg: *const config.Config,
    mw: *const weights.ModelWeights,
    pool: *kv.SlotPool,
    sc: *layers.Scratch,
    ids: [*]const u32,
    acc: [*]const u32,
    num_slots: u32,
    last_error: []u8,
) abi.SfStatus {
    // Preflight-validate every entry before mutating any slot state.
    for (0..num_slots) |i| {
        const id = ids[i];
        const accepted = acc[i];
        if (!pool.isActive(id)) {
            return fail(last_error, abi.SF_ERR_INVALID_SLOT, "invalid slot_id in slot_commit_batch");
        }
        for (0..i) |j| {
            if (ids[j] == id) {
                return fail(last_error, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
            }
        }
        const s = &pool.slots[id];
        if (s.verify_rows == 0) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "slot_commit_batch requires pending VERIFY_REPLAY");
        }
        if (accepted > s.verify_rows) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "accepted_counts exceeds pending verify_rows");
        }
        if (s.snap_len > pool.max_seq_len or accepted > pool.max_seq_len - s.snap_len) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "slot_commit_batch exceeds max_seq_len");
        }
    }

    var dummy_phases: layers.PhaseTimings = .{};
    for (0..num_slots) |i| {
        const id = ids[i];
        const accepted = acc[i];
        const s = &pool.slots[id];
        if (accepted == 0) {
            pool.rollbackSlot(id);
        } else if (accepted < s.verify_rows) {
            const pos0 = s.verify_pos0;
            const toks: [kv.MAX_VERIFY_TOKENS]u32 = s.verify_tokens;
            pool.rollbackSlot(id);
            const replay_n: usize = @min(@as(usize, accepted), kv.MAX_VERIFY_TOKENS);
            for (0..replay_n) |r| {
                _ = layers.forwardTokenWithScratch(
                    cfg,
                    mw,
                    pool,
                    sc,
                    id,
                    pos0 + @as(u32, @intCast(r)),
                    toks[r],
                    false,
                    0,
                    null,
                    null,
                    false,
                    &dummy_phases,
                );
            }
            s.seq_len = s.snap_len + accepted;
            s.verify_rows = 0;
            pool.snapshotSlot(id);
        } else {
            s.seq_len = s.snap_len + accepted;
            s.verify_rows = 0;
            pool.snapshotSlot(id);
        }
    }
    return abi.SF_OK;
}

fn writePhaseSample(
    tel: *abi.SfStepTelemetry,
    idx: *u32,
    phase_id: u32,
    name: []const u8,
    launches: u32,
    duration_ns: u64,
) void {
    if (tel.phases == null or idx.* >= tel.phases_cap or launches == 0) return;
    var sample = std.mem.zeroes(abi.SfPhaseSample);
    sample.phase_id = phase_id;
    sample.launches = launches;
    sample.duration_ns = duration_ns;
    writeCStr(&sample.name, name);
    tel.phases[idx.*] = sample;
    idx.* += 1;
}

fn fail(last_error: []u8, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(last_error, msg);
    return code;
}

pub fn executeStep(
    cfg: *const config.Config,
    max_seq_len: u32,
    mw: *const weights.ModelWeights,
    pool: *kv.SlotPool,
    sc: *layers.Scratch,
    inp: *const abi.SfStepInput,
    out: *abi.SfStepOutput,
    opt_tel: ?*abi.SfStepTelemetry,
    last_error: []u8,
) abi.SfStatus {
    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput)) {
        return fail(last_error, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or
        (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR)
    {
        return fail(last_error, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        }
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
            return fail(last_error, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
        }
    }
    if (inp.mode != abi.SF_STEP_PREFILL and
        inp.mode != abi.SF_STEP_DECODE and
        inp.mode != abi.SF_STEP_VERIFY_REPLAY)
    {
        return fail(last_error, abi.SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }
    if ((inp.flags & ~SUPPORTED_STEP_FLAGS) != 0) {
        return fail(last_error, abi.SF_ERR_UNSUPPORTED, "unsupported or unknown SF_STEP_FLAG_* bit");
    }

    if (inp.num_slots == 0) {
        if (inp.total_tokens != 0) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel) |tel| {
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.kv_pages_used = pool.kvPagesUsed();
            tel.phases_written = 0;
            tel.core_host_ns = 0;
            tel.gpu_step_ns = 0;
        }
        return abi.SF_OK;
    }

    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) {
        return fail(last_error, abi.SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }

    var total_rows: u64 = 0;
    for (0..inp.num_slots) |i| {
        const sid = inp.slot_ids[i];
        const rc = inp.row_counts[i];
        const pos = inp.pos_offsets[i];
        if (!pool.isActive(sid)) {
            return fail(last_error, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) return fail(last_error, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
        } else if (rc == 0) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY and rc > kv.MAX_VERIFY_TOKENS) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "VERIFY_REPLAY row_count exceeds max_draft_width + 1");
        }
        if (pos >= max_seq_len or rc > max_seq_len - pos) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows += rc;
    }
    if (total_rows != inp.total_tokens) {
        return fail(last_error, abi.SF_ERR_INVALID_ARG, "sum(row_counts) must equal total_tokens");
    }
    if (inp.token_ids == null) {
        return fail(last_error, abi.SF_ERR_INVALID_ARG, "NULL token_ids with nonzero total_tokens");
    }

    const no_logits = (inp.flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;
    const want_topk = (inp.flags & abi.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_rows = (inp.flags & abi.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;

    const required_out: u64 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY)
        total_rows
    else if (inp.mode == abi.SF_STEP_DECODE or !no_logits)
        inp.num_slots
    else
        0;
    if (required_out > 0 and (out.out_tokens == null or out.out_tokens_cap < required_out)) {
        return fail(last_error, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    var effective_topk: u32 = 0;
    if (want_topk) {
        if (inp.top_k == 0 or inp.top_k > layers.MAX_TOP_K) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK top_k must be in 1..=256");
        }
        if (inp.top_k > cfg.vocab_size) {
            return fail(last_error, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK top_k exceeds vocab_size");
        }
        effective_topk = inp.top_k;
        const required_topk_rows: u64 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY)
            total_rows
        else if (inp.mode == abi.SF_STEP_DECODE)
            inp.num_slots
        else if (no_logits)
            0
        else if (all_rows)
            total_rows
        else
            inp.num_slots;

        if (required_topk_rows > 0) {
            if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) {
                return fail(last_error, abi.SF_ERR_INVALID_ARG, "RETURN_TOPK requires non-NULL output buffers");
            }
            if (out.out_topk_rows_cap < required_topk_rows) {
                return fail(last_error, abi.SF_ERR_BUFFER_TOO_SMALL, "out_topk_rows_cap too small");
            }
        }
    }

    last_error[0] = 0;
    const t_step0: u64 = if (opt_tel != null) layers.nowNs() else 0;
    const capture_phase = (inp.flags & abi.SF_STEP_FLAG_CAPTURE_PHASE) != 0 and opt_tel != null;
    var phases: layers.PhaseTimings = .{};

    var cursor: usize = 0;
    var topk_row: usize = 0;
    for (0..inp.num_slots) |i| {
        const sid = inp.slot_ids[i];
        const rc = inp.row_counts[i];
        const pos0 = inp.pos_offsets[i];

        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
            pool.snapshotSlot(sid);
            pool.slots[sid].verify_rows = rc;
            pool.slots[sid].verify_pos0 = pos0;
            for (0..rc) |r| {
                pool.slots[sid].verify_tokens[r] = inp.token_ids[cursor + r];
            }
        }

        for (0..rc) |r| {
            const tok = inp.token_ids[cursor + r];
            const is_last = (r + 1 == rc);
            const need_logits = switch (inp.mode) {
                abi.SF_STEP_VERIFY_REPLAY => true,
                abi.SF_STEP_DECODE => true,
                else => !no_logits and (is_last or (want_topk and all_rows)),
            };
            const emit_topk = want_topk and need_logits;
            const row_top_ids: ?[*]u32 = if (emit_topk)
                @as([*]u32, @ptrCast(out.out_top_ids)) + topk_row * @as(usize, effective_topk)
            else
                null;
            const row_top_logits: ?[*]f32 = if (emit_topk)
                @as([*]f32, @ptrCast(out.out_top_logits)) + topk_row * @as(usize, effective_topk)
            else
                null;

            const res = layers.forwardTokenWithScratch(
                cfg,
                mw,
                pool,
                sc,
                sid,
                pos0 + @as(u32, @intCast(r)),
                tok,
                need_logits,
                if (emit_topk) effective_topk else 0,
                row_top_ids,
                row_top_logits,
                capture_phase,
                &phases,
            );

            if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
                out.out_tokens[cursor + r] = res.argmax_token;
            } else if (need_logits and is_last and required_out > 0) {
                out.out_tokens[i] = res.argmax_token;
            }
            if (emit_topk) {
                out.out_row_lse[topk_row] = res.row_lse;
                topk_row += 1;
            }
        }
        pool.slots[sid].seq_len = pos0 + rc;
        cursor += rc;
    }

    if (opt_tel) |tel| {
        const t_step1 = layers.nowNs();
        tel.graphs_replayed = 0;
        tel.total_launches = @intCast(total_rows * (cfg.num_layers * 2 + 2));
        tel.kv_pages_used = pool.kvPagesUsed();
        tel.core_host_ns = t_step1 -| t_step0;
        tel.gpu_step_ns = 0;
        var written: u32 = 0;
        if (capture_phase) {
            writePhaseSample(tel, &written, 1, "embed", phases.embed_launches, phases.embed_ns);
            writePhaseSample(tel, &written, 2, "gdn_layers", phases.gdn_launches, phases.gdn_ns);
            writePhaseSample(tel, &written, 3, "attn_layers", phases.attn_launches, phases.attn_ns);
            writePhaseSample(tel, &written, 4, "mlp_layers", phases.mlp_launches, phases.mlp_ns);
            writePhaseSample(tel, &written, 5, "lm_head_topk", phases.lm_head_launches, phases.lm_head_ns);
        }
        tel.phases_written = written;
    }
    return abi.SF_OK;
}
