//! Prefill, decode, DFlash-2 MTP tree verify, and sampled step execution for the CUDA Model Core.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");
const draft = @import("subframe_core_draft.zig");
const state = @import("cuda_state.zig");
const prefill = @import("cuda_prefill.zig");

const cfg = mg_q.config;
const kern = mg_q.kernels;
const mdl = mg_q.model;
const Pick = cuda.tree_round.Pick;

const CoreState = state.CoreState;
const MAX_SLOTS = state.MAX_SLOTS;
const MAX_DRAFT_WIDTH = state.MAX_DRAFT_WIDTH;
const ROUND_ROWS = state.ROUND_ROWS;

fn parseSlotSampling(p: sf.SfSlotSamplingParamsV1) !?lanes.Sampling {
    if (std.math.isNan(p.temperature) or std.math.isInf(p.temperature) or p.temperature < 0.0) return error.InvalidSampling;
    if (std.math.isNan(p.top_p) or std.math.isInf(p.top_p) or p.top_p < 0.0 or p.top_p > 1.0) return error.InvalidSampling;
    if (std.math.isNan(p.min_p) or std.math.isInf(p.min_p) or p.min_p < 0.0 or p.min_p > 1.0) return error.InvalidSampling;
    if (p.temperature <= 0.0) return null;
    return .{
        .seed = p.seed,
        .temperature = @floatCast(p.temperature),
        .top_k = p.top_k,
        .top_p = if (p.top_p > 0.0) @floatCast(p.top_p) else 1.0,
        .min_p = @floatCast(p.min_p),
    };
}

pub fn stepFn(
    core_ptr: ?*sf.SfCore,
    in_opt: ?*const sf.SfStepInput,
    out_opt: ?*sf.SfStepOutput,
    tel_opt: ?*sf.SfStepTelemetry,
) callconv(.c) sf.SfStatus {
    return stepImpl(core_ptr, in_opt, null, out_opt, tel_opt);
}

pub fn stepSampledFn(
    core_ptr: ?*sf.SfCore,
    in_opt: ?*const sf.SfStepInput,
    slot_sampling_opt: ?[*]const sf.SfSlotSamplingParamsV1,
    out_opt: ?*sf.SfStepOutput,
    tel_opt: ?*sf.SfStepTelemetry,
) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_sampling_opt == null) {
        st.setErr("step_sampled: slot_sampling is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    return stepImpl(core_ptr, in_opt, slot_sampling_opt, out_opt, tel_opt);
}

fn stepImpl(
    core_ptr: ?*sf.SfCore,
    in_opt: ?*const sf.SfStepInput,
    slot_sampling_opt: ?[*]const sf.SfSlotSamplingParamsV1,
    out_opt: ?*sf.SfStepOutput,
    tel_opt: ?*sf.SfStepTelemetry,
) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (!st.loaded) {
        st.setErr("step: weights not loaded", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    const in = in_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (in.struct_size < @sizeOf(sf.SfStepInput) or out.struct_size < @sizeOf(sf.SfStepOutput)) {
        st.setErr("step: struct_size too small", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    if (!state.checkAbiVersion(in.abi_version) or !state.checkAbiVersion(out.abi_version)) {
        st.setErr("step: ABI major mismatch", .{});
        return sf.SF_ERR_ABI_MISMATCH;
    }
    if ((in.flags & ~state.KNOWN_STEP_FLAGS) != 0) {
        st.setErr("step: unsupported SF_STEP_FLAG bits 0x{x}", .{in.flags & ~state.KNOWN_STEP_FLAGS});
        return sf.SF_ERR_UNSUPPORTED;
    }

    const use_mtp = (in.flags & sf.SF_STEP_FLAG_USE_MTP) != 0;
    const return_topk = (in.flags & sf.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_row_logits = (in.flags & sf.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
    const no_logits = (in.flags & sf.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0;

    if (use_mtp and in.mode != sf.SF_STEP_DECODE) return sf.SF_ERR_UNSUPPORTED;
    if (use_mtp and return_topk) return sf.SF_ERR_UNSUPPORTED;
    if ((no_logits or all_row_logits) and in.mode != sf.SF_STEP_PREFILL) return sf.SF_ERR_UNSUPPORTED;
    if (no_logits and return_topk) return sf.SF_ERR_INVALID_ARG;
    if (in.mode > sf.SF_STEP_VERIFY_REPLAY) return sf.SF_ERR_INVALID_ARG;

    if (in.num_slots == 0 or in.num_slots > st.max_slots) return sf.SF_ERR_INVALID_ARG;
    const slot_ids_ptr = in.slot_ids orelse return sf.SF_ERR_INVALID_ARG;
    const pos_ptr = in.pos_offsets orelse return sf.SF_ERR_INVALID_ARG;
    const rows_ptr = in.row_counts orelse return sf.SF_ERR_INVALID_ARG;
    const toks_ptr = in.token_ids orelse return sf.SF_ERR_INVALID_ARG;

    const n: usize = in.num_slots;
    const slot_ids = slot_ids_ptr[0..n];
    const pos_offsets = pos_ptr[0..n];
    const row_counts = rows_ptr[0..n];

    var slot_samp: [MAX_SLOTS]?lanes.Sampling = @splat(null);
    var any_sampled = false;
    if (slot_sampling_opt) |sp_ptr| {
        const sp_slice = sp_ptr[0..n];
        for (0..n) |i| {
            slot_samp[i] = parseSlotSampling(sp_slice[i]) catch {
                st.setErr("step_sampled: invalid sampling params at slot index {d}", .{i});
                return sf.SF_ERR_INVALID_ARG;
            };
            if (slot_samp[i] != null) any_sampled = true;
        }
    }

    var seen: [MAX_SLOTS]bool = @splat(false);
    var sum_tokens: usize = 0;
    for (0..n) |i| {
        const sid = slot_ids[i];
        if (sid >= st.max_slots or !st.slots[sid].active) {
            st.setErr("step: invalid slot {d}", .{sid});
            return sf.SF_ERR_INVALID_SLOT;
        }
        if (seen[sid]) {
            st.setErr("step: duplicate slot {d}", .{sid});
            return sf.SF_ERR_INVALID_ARG;
        }
        seen[sid] = true;
        const rc = row_counts[i];
        if (rc == 0) {
            st.setErr("step: row_counts[{d}] == 0", .{i});
            return sf.SF_ERR_INVALID_ARG;
        }
        if (in.mode == sf.SF_STEP_DECODE and rc != 1) {
            st.setErr("step: DECODE requires row_counts == 1 (got {d})", .{rc});
            return sf.SF_ERR_INVALID_ARG;
        }
        if (in.mode == sf.SF_STEP_VERIFY_REPLAY and rc > MAX_DRAFT_WIDTH + 1) {
            st.setErr("step: VERIFY_REPLAY row_count {d} > {d}", .{ rc, MAX_DRAFT_WIDTH + 1 });
            return sf.SF_ERR_INVALID_ARG;
        }
        if (@as(u64, pos_offsets[i]) + @as(u64, rc) > st.max_seq_len) {
            st.setErr("step: pos {d} + rows {d} > max_seq_len {d}", .{ pos_offsets[i], rc, st.max_seq_len });
            return sf.SF_ERR_INVALID_ARG;
        }
        sum_tokens += rc;
    }
    if (sum_tokens != in.total_tokens) {
        st.setErr("step: sum(row_counts) {d} != total_tokens {d}", .{ sum_tokens, in.total_tokens });
        return sf.SF_ERR_INVALID_ARG;
    }
    if (in.mode != sf.SF_STEP_PREFILL and sum_tokens > ROUND_ROWS) {
        st.setErr("step: total_tokens {d} > round_rows {d}", .{ sum_tokens, ROUND_ROWS });
        return sf.SF_ERR_INVALID_ARG;
    }
    const token_ids = toks_ptr[0..sum_tokens];
    for (token_ids) |t| {
        if (t >= cfg.vocab) {
            st.setErr("step: token id {d} >= vocab {d}", .{ t, cfg.vocab });
            return sf.SF_ERR_INVALID_ARG;
        }
    }

    const req_out_tokens: usize = switch (in.mode) {
        sf.SF_STEP_PREFILL => if (no_logits) 0 else n,
        sf.SF_STEP_DECODE => if (use_mtp) n * (MAX_DRAFT_WIDTH + 1) else n,
        sf.SF_STEP_VERIFY_REPLAY => sum_tokens,
        else => unreachable,
    };
    if (req_out_tokens > 0) {
        if (out.out_tokens == null or out.out_tokens_cap < req_out_tokens) {
            st.setErr("step: out_tokens_cap {d} < required {d}", .{ out.out_tokens_cap, req_out_tokens });
            return sf.SF_ERR_BUFFER_TOO_SMALL;
        }
    }
    if (use_mtp and out.out_accepted_counts == null) {
        st.setErr("step: DECODE|USE_MTP requires out_accepted_counts", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    const expected_topk_rows: usize = if (!return_topk) 0 else switch (in.mode) {
        sf.SF_STEP_PREFILL => if (all_row_logits) sum_tokens else n,
        sf.SF_STEP_DECODE => n,
        sf.SF_STEP_VERIFY_REPLAY => sum_tokens,
        else => 0,
    };
    if (return_topk) {
        if (in.top_k == 0 or in.top_k > cfg.vocab) return sf.SF_ERR_INVALID_ARG;
        if (out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) return sf.SF_ERR_INVALID_ARG;
        if (out.out_topk_rows_cap < expected_topk_rows) {
            st.setErr("step: out_topk_rows_cap {d} < required {d}", .{ out.out_topk_rows_cap, expected_topk_rows });
            return sf.SF_ERR_BUFFER_TOO_SMALL;
        }
    }

    const t0 = h.nowNs();
    var graphed_replays: u32 = 0;

    if (in.mode == sf.SF_STEP_PREFILL) {
        const status = prefill.runPrefill(st, slot_ids, pos_offsets, row_counts, token_ids, no_logits, return_topk, all_row_logits, in.top_k, out);
        if (status != sf.SF_OK) return status;
    } else if (in.mode == sf.SF_STEP_DECODE and use_mtp and st.drafter != null) {
        const dr = st.drafter.?;
        var abs_sids: [MAX_SLOTS]u32 = undefined;
        var abs_starts: [MAX_SLOTS]u32 = undefined;
        var abs_rows: [MAX_SLOTS]u32 = undefined;
        var abs_prefill: [MAX_SLOTS]bool = undefined;
        var n_abs: usize = 0;
        for (0..n) |i| {
            const sid = slot_ids[i];
            const pos = pos_offsets[i];
            st.ensurePages(sid, @min(@as(usize, pos) + 16, st.max_seq_len)) catch |e| {
                st.setErr("step(mtp): ensurePages failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_OUT_OF_MEMORY;
            };
            var sl = &st.slots[sid];
            if (sl.absorbed_len < pos and sl.last_tap_rows > 0) {
                abs_sids[n_abs] = sid;
                abs_starts[n_abs] = sl.last_tap_start;
                abs_rows[n_abs] = sl.last_tap_rows;
                abs_prefill[n_abs] = sl.last_was_prefill;
                n_abs += 1;
                sl.absorbed_len = pos;
            }
        }
        if (n_abs > 0) {
            draft.absorbBatchPrefillRanges(dr, &st.model, &st.slot_streams, abs_sids[0..n_abs], abs_starts[0..n_abs], abs_rows[0..n_abs], abs_prefill[0..n_abs]) catch |e| {
                st.setErr("step(mtp): batched auto-absorb failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_BACKEND;
            };
        }
        var results: [MAX_SLOTS]draft.TreeSlotResult = undefined;
        const graphed = draft.runTreeMtpRound(
            dr,
            &st.shared_costs,
            &st.model,
            &st.kernels,
            st.stream,
            st.picks_dev.ptr,
            st.picks_host.slice(Pick),
            &st.slot_streams,
            slot_ids,
            pos_offsets,
            token_ids[0..n],
            st.max_seq_len,
            if (any_sampled) slot_samp[0..n] else null,
            if (any_sampled) st.drawBufs() else null,
            results[0..n],
        ) catch |e| {
            st.setErr("step(mtp): runTreeMtpRound failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };
        if (graphed) graphed_replays = 1;

        var out_cursor: usize = 0;
        for (0..n) |i| {
            const sid = slot_ids[i];
            const klen = results[i].keep_len;
            out.out_accepted_counts.?[i] = @intCast(klen);
            @memcpy(out.out_tokens.?[out_cursor .. out_cursor + klen], results[i].emitted[0..klen]);
            out_cursor += klen;
            var sl = &st.slots[sid];
            sl.len = pos_offsets[i] + @as(u32, @intCast(klen));
            sl.hi = @max(sl.hi, sl.len);
            sl.absorbed_len = sl.len;
            sl.pending_verify_rows = 0;
        }
    } else {
        const status = runDecodeOrVerify(st, in.mode, slot_ids, pos_offsets, row_counts, token_ids, sum_tokens, use_mtp, return_topk, any_sampled, slot_samp[0..n], in.top_k, out, &graphed_replays);
        if (status != sf.SF_OK) return status;
    }

    if (tel_opt) |tel| {
        if (tel.struct_size >= @sizeOf(sf.SfStepTelemetry)) {
            const elapsed = h.nowNs() -| t0;
            var pages_used: u32 = 0;
            for (0..st.max_slots) |i| if (st.slots[i].active) {
                pages_used += @intCast(st.slots[i].mapped_pages);
            };
            tel.abi_version = sf.SF_ABI_VERSION;
            tel.graphs_replayed = graphed_replays;
            tel.total_launches = if (graphed_replays > 0) 1 else 0;
            tel.kv_pages_used = pages_used;
            tel.phases_written = 0;
            tel.core_host_ns = elapsed;
            tel.gpu_step_ns = elapsed;
        }
    }
    return sf.SF_OK;
}

fn runDecodeOrVerify(
    st: *CoreState,
    mode: u32,
    slot_ids: []const u32,
    pos_offsets: []const u32,
    row_counts: []const u32,
    token_ids: []const u32,
    sum_tokens: usize,
    use_mtp: bool,
    return_topk: bool,
    any_sampled: bool,
    slot_samp: []const ?lanes.Sampling,
    top_k: u32,
    out: *sf.SfStepOutput,
    graphed_replays: *u32,
) sf.SfStatus {
    const n = slot_ids.len;
    var chains: [MAX_SLOTS]mdl.Chain = undefined;
    var tok_cursor: usize = 0;
    for (0..n) |i| {
        const sid = slot_ids[i];
        const p0 = pos_offsets[i];
        const cnt = row_counts[i];
        st.ensurePages(sid, @as(usize, p0) + @as(usize, cnt)) catch |e| {
            st.setErr("step(decode/verify): ensurePages failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_OUT_OF_MEMORY;
        };
        chains[i] = .{
            .slot = sid,
            .p0 = p0,
            .tokens = token_ids[tok_cursor .. tok_cursor + cnt],
        };
        tok_cursor += cnt;
    }

    if (return_topk) {
        mdl.forwardEx(&st.model, &st.kernels, st.stream, chains[0..n], false, 0, sum_tokens, false, 0) catch |e| {
            st.setErr("step(topk): forwardEx failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };
        var argmax_buf: [ROUND_ROWS]u32 = undefined;
        prefill.downloadTopKRows(
            st,
            sum_tokens,
            top_k,
            out.out_top_ids.?,
            out.out_top_logits.?,
            out.out_row_lse.?,
            argmax_buf[0..sum_tokens],
        ) catch |e| {
            st.setErr("step(topk): downloadTopKRows failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };
        @memcpy(out.out_tokens.?[0..sum_tokens], argmax_buf[0..sum_tokens]);
    } else if (any_sampled) {
        const db = st.drawBufs();
        const v = cfg.vocab;
        mdl.forwardEx(&st.model, &st.kernels, st.stream, chains[0..n], false, 0, sum_tokens, false, 0) catch |e| {
            st.setErr("step(decode,sampled): forwardEx failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };
        const picks = st.picks_host.slice(Pick);
        const slices = (v + cuda.sample.Draws.draw_slice - 1) / cuda.sample.Draws.draw_slice;
        var j_idx: usize = 0;
        var row_cur: usize = 0;
        while (j_idx < n) {
            const start = row_cur;
            if (slot_samp[j_idx] == null) {
                while (j_idx < n and slot_samp[j_idx] == null) : (j_idx += 1) {
                    row_cur += row_counts[j_idx];
                }
                const run_n = row_cur - start;
                st.kernels.round.argmax(st.stream, st.model.s.logits + start * v * 2, st.picks_dev.ptr + start * @sizeOf(Pick), run_n, v, v) catch |e| {
                    st.setErr("step(decode,sampled): argmax failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
                st.driver.check(st.driver.api.cuMemcpyDtoHAsync_v2(picks[start..].ptr, st.picks_dev.ptr + start * @sizeOf(Pick), run_n * @sizeOf(Pick), st.stream.handle), "cuMemcpyDtoHAsync(picks)") catch return sf.SF_ERR_BACKEND;
            } else {
                var all_sliced = true;
                while (j_idx < n and slot_samp[j_idx] != null) : (j_idx += 1) {
                    const rv = cuda.sample.rule(slot_samp[j_idx].?);
                    if (rv.top_k == 0 or rv.top_k > 32 or slices * rv.top_k > 1024) all_sliced = false;
                    const p0 = pos_offsets[j_idx];
                    for (0..row_counts[j_idx]) |r| {
                        db.meta_host[row_cur] = @intCast(p0 + @as(u32, @intCast(r)));
                        db.rules_host[row_cur] = rv;
                        row_cur += 1;
                    }
                }
                const run_n = row_cur - start;
                const mp = db.meta_dev + start * 4;
                const rp = db.rules_dev + start * @sizeOf(cuda.sample.Rule);
                const tp = db.toks_dev + start * 4;
                const sp: ?u64 = if (all_sliced) db.scratch_dev + start * cuda.sample.Draws.row_scratch else null;
                st.driver.check(st.driver.api.cuMemcpyHtoDAsync_v2(mp, db.meta_host[start..].ptr, run_n * 4, st.stream.handle), "cuMemcpyHtoDAsync(meta)") catch return sf.SF_ERR_BACKEND;
                st.driver.check(st.driver.api.cuMemcpyHtoDAsync_v2(rp, db.rules_host[start..].ptr, run_n * @sizeOf(cuda.sample.Rule), st.stream.handle), "cuMemcpyHtoDAsync(rules)") catch return sf.SF_ERR_BACKEND;
                st.kernels.draws.drawRows(st.stream, st.model.s.logits + start * v * 2, v, rp, mp, tp, run_n, sp) catch |e| {
                    st.setErr("step(decode,sampled): drawRows failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
                st.driver.check(st.driver.api.cuMemcpyDtoHAsync_v2(db.toks_host[start..].ptr, tp, run_n * 4, st.stream.handle), "cuMemcpyDtoHAsync(toks)") catch return sf.SF_ERR_BACKEND;
            }
        }
        st.stream.synchronize() catch return sf.SF_ERR_BACKEND;
        var out_r: usize = 0;
        for (0..n) |i| {
            const cnt = row_counts[i];
            if (slot_samp[i] == null) {
                for (0..cnt) |r| {
                    if (picks[out_r + r].nonfinite != 0) return sf.SF_ERR_INTERNAL;
                    out.out_tokens.?[out_r + r] = picks[out_r + r].token;
                }
            } else {
                for (0..cnt) |r| {
                    out.out_tokens.?[out_r + r] = db.toks_host[out_r + r];
                }
            }
            out_r += cnt;
        }
    } else {
        const fuse_head = st.kernels.mlp4 == .two and st.kernels.w4a4 != null and
            st.model.w.head == .nvfp4 and kern.W4a4.eligible2(st.model.w.head.nvfp4);
        if (n == 1 and sum_tokens <= 16 and fuse_head) graphed_replays.* = 1;
        mdl.forwardEx(&st.model, &st.kernels, st.stream, chains[0..n], false, 0, sum_tokens, true, if (fuse_head) st.picks_dev.ptr else 0) catch |e| {
            st.setErr("step(decode/verify): forwardEx failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };
        if (!fuse_head) {
            st.kernels.round.argmaxSoftcap(st.stream, st.model.s.logits, st.picks_dev.ptr, sum_tokens, cfg.vocab, cfg.vocab, st.model.w.config.final_logit_softcapping) catch |e| {
                st.setErr("step(decode/verify): argmaxSoftcap failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_BACKEND;
            };
        }
        const picks = st.picks_host.slice(Pick);
        st.driver.check(st.driver.api.cuMemcpyDtoHAsync_v2(picks.ptr, st.picks_dev.ptr, sum_tokens * @sizeOf(Pick), st.stream.handle), "cuMemcpyDtoHAsync") catch return sf.SF_ERR_BACKEND;
        st.stream.synchronize() catch return sf.SF_ERR_BACKEND;
        for (0..sum_tokens) |r| {
            if (picks[r].nonfinite != 0) return sf.SF_ERR_INTERNAL;
            out.out_tokens.?[r] = picks[r].token;
        }
    }

    if (use_mtp) {
        for (0..n) |i| out.out_accepted_counts.?[i] = 1;
    }
    for (0..n) |i| {
        const sid = slot_ids[i];
        const p0 = pos_offsets[i];
        const cnt = row_counts[i];
        var sl = &st.slots[sid];
        if (mode == sf.SF_STEP_VERIFY_REPLAY) {
            sl.verify_base = p0;
            sl.pending_verify_rows = cnt;
            sl.snap_len = p0;
            sl.has_snap = true;
        } else {
            sl.pending_verify_rows = 0;
        }
        sl.len = p0 + cnt;
        sl.hi = @max(sl.hi, sl.len);
        sl.last_tap_start = p0;
        sl.last_tap_rows = cnt;
        sl.last_was_prefill = false;
    }
    return sf.SF_OK;
}
