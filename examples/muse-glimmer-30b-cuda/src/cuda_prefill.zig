//! Prefill execution (batched multi-slot greedy, chunked top-K, and no-logits) for the CUDA Model Core.
const std = @import("std");
const cuda = @import("cuda");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");
const state = @import("cuda_state.zig");

const cfg = mg_q.config;
const kern = mg_q.kernels;
const mdl = mg_q.model;
const Pick = cuda.tree_round.Pick;

const CoreState = state.CoreState;
const MAX_SLOTS = state.MAX_SLOTS;
const ROUND_ROWS = state.ROUND_ROWS;

pub fn downloadTopKRows(
    st: *CoreState,
    n_rows: usize,
    top_k: usize,
    out_ids: [*]u32,
    out_logits: [*]f32,
    out_lse: [*]f32,
    out_argmax: []u32,
) !void {
    const needed = n_rows * cfg.vocab;
    if (st.logits_host.len < needed) {
        if (st.logits_host.len > 0) st.gpa.free(st.logits_host);
        st.logits_host = try st.gpa.alloc(u16, needed);
    }
    try st.stream.synchronize();
    try cuda.memory.download(&st.driver, st.model.s.logits, std.mem.sliceAsBytes(st.logits_host[0..needed]));
    for (0..n_rows) |r| {
        const row_slice = st.logits_host[r * cfg.vocab ..][0..cfg.vocab];
        const res = try h.extractTopKAndLse(
            row_slice,
            top_k,
            out_ids[r * top_k ..][0..top_k],
            out_logits[r * top_k ..][0..top_k],
        );
        out_lse[r] = res.lse;
        if (r < out_argmax.len) out_argmax[r] = res.argmax;
    }
}

pub fn runPrefill(
    st: *CoreState,
    slot_ids: []const u32,
    pos_offsets: []const u32,
    row_counts: []const u32,
    token_ids: []const u32,
    no_logits: bool,
    return_topk: bool,
    all_row_logits: bool,
    top_k: u32,
    out: *sf.SfStepOutput,
) sf.SfStatus {
    const n = slot_ids.len;
    const can_batch_prefill = n > 1 and !no_logits and !return_topk and blk: {
        for (0..n) |i| {
            if (row_counts[i] > mdl.prompt_rows) break :blk false;
        }
        break :blk true;
    };
    if (can_batch_prefill) {
        var slot_starts: [MAX_SLOTS]usize = undefined;
        var tok_cur: usize = 0;
        for (0..n) |i| {
            slot_starts[i] = tok_cur;
            tok_cur += row_counts[i];
            st.ensurePages(slot_ids[i], @as(usize, pos_offsets[i]) + @as(usize, row_counts[i])) catch |e| {
                st.setErr("step(prefill,batch): ensurePages failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_OUT_OF_MEMORY;
            };
        }
        const fuse_head = st.kernels.mlp4 == .two and st.kernels.w4a4 != null and
            st.model.w.head == .nvfp4 and kern.W4a4.eligible2(st.model.w.head.nvfp4);
        var at: usize = 0;
        while (at < n) {
            var chains_buf: [MAX_SLOTS]mdl.Chain = undefined;
            var b_rows: usize = 0;
            var b_cnt: usize = 0;
            while (at + b_cnt < n and b_rows + row_counts[at + b_cnt] <= mdl.prompt_rows) : (b_cnt += 1) {
                const idx = at + b_cnt;
                const c_len = row_counts[idx];
                chains_buf[b_cnt] = .{
                    .slot = slot_ids[idx],
                    .p0 = pos_offsets[idx],
                    .tokens = token_ids[slot_starts[idx] .. slot_starts[idx] + c_len],
                };
                b_rows += c_len;
            }
            const head0: usize = if (b_cnt == 1) chains_buf[0].tokens.len - 1 else 0;
            mdl.forwardEx(&st.model, &st.kernels, st.stream, chains_buf[0..b_cnt], true, head0, b_cnt, true, if (fuse_head) st.picks_dev.ptr else 0) catch |e| {
                st.setErr("step(prefill,batch): forwardEx failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_BACKEND;
            };
            if (!fuse_head) {
                st.kernels.round.argmaxSoftcap(st.stream, st.model.s.logits, st.picks_dev.ptr, b_cnt, cfg.vocab, cfg.vocab, st.model.w.config.final_logit_softcapping) catch |e| {
                    st.setErr("step(prefill,batch): argmaxSoftcap failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
            }
            const picks = st.picks_host.slice(Pick);
            st.driver.check(st.driver.api.cuMemcpyDtoHAsync_v2(picks.ptr, st.picks_dev.ptr, b_cnt * @sizeOf(Pick), st.stream.handle), "cuMemcpyDtoHAsync") catch return sf.SF_ERR_BACKEND;
            st.stream.synchronize() catch return sf.SF_ERR_BACKEND;
            for (0..b_cnt) |j| {
                if (picks[j].nonfinite != 0) return sf.SF_ERR_INTERNAL;
                const idx = at + j;
                out.out_tokens.?[idx] = picks[j].token;
                const sid = slot_ids[idx];
                const p0 = pos_offsets[idx];
                const cnt = row_counts[idx];
                var sl = &st.slots[sid];
                sl.len = p0 + cnt;
                sl.hi = @max(sl.hi, sl.len);
                sl.last_tap_start = p0;
                sl.last_tap_rows = cnt;
                sl.last_was_prefill = true;
                sl.pending_verify_rows = 0;
            }
            at += b_cnt;
        }
        return sf.SF_OK;
    }

    var tok_cursor: usize = 0;
    var topk_row_cursor: usize = 0;
    for (0..n) |i| {
        const sid = slot_ids[i];
        const p0 = pos_offsets[i];
        const cnt = row_counts[i];
        const slot_toks = token_ids[tok_cursor .. tok_cursor + cnt];
        tok_cursor += cnt;

        st.ensurePages(sid, @as(usize, p0) + @as(usize, cnt)) catch |e| {
            st.setErr("step(prefill): ensurePages failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_OUT_OF_MEMORY;
        };

        const chunk_limit: usize = if (return_topk and all_row_logits) ROUND_ROWS else mdl.prompt_rows;
        var off: usize = 0;
        while (off < cnt) {
            const take = @min(cnt - off, chunk_limit);
            const is_last = (off + take == cnt);
            var ch = [1]mdl.Chain{.{
                .slot = sid,
                .p0 = @as(usize, p0) + off,
                .tokens = slot_toks[off .. off + take],
            }};

            if (no_logits or (!is_last and !(return_topk and all_row_logits))) {
                mdl.forwardEx(&st.model, &st.kernels, st.stream, &ch, true, 0, 0, true, 0) catch |e| {
                    st.setErr("step(prefill): forwardEx(no_logits) failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
            } else if (return_topk) {
                const head0 = if (all_row_logits) 0 else take - 1;
                const heads = if (all_row_logits) take else 1;
                mdl.forwardEx(&st.model, &st.kernels, st.stream, &ch, true, head0, heads, false, 0) catch |e| {
                    st.setErr("step(prefill,topk): forwardEx failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
                var argmax_buf: [ROUND_ROWS]u32 = undefined;
                downloadTopKRows(
                    st,
                    heads,
                    top_k,
                    out.out_top_ids.? + topk_row_cursor * top_k,
                    out.out_top_logits.? + topk_row_cursor * top_k,
                    out.out_row_lse.? + topk_row_cursor,
                    argmax_buf[0..heads],
                ) catch |e| {
                    st.setErr("step(prefill,topk): downloadTopKRows failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
                if (is_last) out.out_tokens.?[i] = argmax_buf[heads - 1];
                topk_row_cursor += heads;
            } else {
                const fuse_head = st.kernels.mlp4 == .two and st.kernels.w4a4 != null and
                    st.model.w.head == .nvfp4 and kern.W4a4.eligible2(st.model.w.head.nvfp4);
                mdl.forwardEx(&st.model, &st.kernels, st.stream, &ch, true, take - 1, 1, true, if (fuse_head) st.picks_dev.ptr else 0) catch |e| {
                    st.setErr("step(prefill): forwardEx failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_BACKEND;
                };
                if (!fuse_head) {
                    st.kernels.round.argmaxSoftcap(st.stream, st.model.s.logits, st.picks_dev.ptr, 1, cfg.vocab, cfg.vocab, st.model.w.config.final_logit_softcapping) catch |e| {
                        st.setErr("step(prefill): argmaxSoftcap failed: {s}", .{@errorName(e)});
                        return sf.SF_ERR_BACKEND;
                    };
                }
                const picks = st.picks_host.slice(Pick);
                st.driver.check(st.driver.api.cuMemcpyDtoHAsync_v2(picks.ptr, st.picks_dev.ptr, @sizeOf(Pick), st.stream.handle), "cuMemcpyDtoHAsync") catch return sf.SF_ERR_BACKEND;
                st.stream.synchronize() catch return sf.SF_ERR_BACKEND;
                if (picks[0].nonfinite != 0) return sf.SF_ERR_INTERNAL;
                out.out_tokens.?[i] = picks[0].token;
            }
            off += take;
        }
        var sl = &st.slots[sid];
        const new_end = p0 + cnt;
        if (sl.last_was_prefill and sl.absorbed_len < sl.len and sl.last_tap_rows > 0 and p0 == sl.len) {
            const keep_from = new_end -| @as(u32, mdl.tap_rows);
            const start = @max(sl.last_tap_start, keep_from);
            sl.last_tap_start = start;
            sl.last_tap_rows = new_end - start;
        } else {
            sl.last_tap_start = p0;
            sl.last_tap_rows = cnt;
        }
        sl.len = new_end;
        sl.hi = @max(sl.hi, sl.len);
        sl.last_was_prefill = true;
        sl.pending_verify_rows = 0;
    }
    return sf.SF_OK;
}
