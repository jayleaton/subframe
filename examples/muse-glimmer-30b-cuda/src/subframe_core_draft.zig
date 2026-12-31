//! DFlash-2 external drafter hooks + in-core tree-verify (SF_STEP_DECODE | USE_MTP) for Muse-Glimmer SubFrame core.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");

const kern = mg_q.kernels;
const mdl = mg_q.model;
const dfl = mg_q.dflash2;
const dfl_run = mg_q.dflash2_run;
const dc = mg_q.dflash2_config;
const Pick = cuda.tree_round.Pick;

pub const MAX_SLOTS: usize = 16;
pub const MAX_DRAFT_WIDTH: u32 = 15; // block 16 = 1 anchor + 15 draft tokens

pub fn absorbSlotRange(
    dr: *dfl.Drafter,
    m: *const mdl.Model,
    stream_ptr: *lanes.Stream,
    slot_id: usize,
    start: u32,
    count: u32,
    is_prompt: bool,
    keep_rows: ?[]const u32,
) !void {
    if (count == 0) return;
    const tap_ring = m.tapRing(slot_id) orelse return error.NoTaps;
    const tap_row_bytes = m.tapRowBytes();
    stream_ptr.sampling = null;
    stream_ptr.prompt_len = @as(usize, start) + @as(usize, count);
    var item = [1]lanes.drafter.Absorb{.{
        .stream = stream_ptr,
        .start = start,
        .prompt = is_prompt,
        .offered = 0,
        .follow = &.{},
        .rows = keep_rows,
        .features = .{
            .space = .device,
            .dtype = .bf16,
            .buffer = tap_ring,
            .offset = start % mdl.tap_rows,
            .rows = @intCast(count),
            .row_bytes = @intCast(tap_row_bytes),
        },
    }};
    try dfl_run.absorbFn(dr, &item);
}

pub fn absorbBatchLinear(
    dr: *dfl.Drafter,
    m: *const mdl.Model,
    slot_streams: *[MAX_SLOTS]lanes.Stream,
    slot_ids: []const u32,
    starts: []const u32,
    counts: []const u32,
    is_prompts: []const bool,
) !void {
    const tap_row_bytes = m.tapRowBytes();
    var items: [MAX_SLOTS]lanes.drafter.Absorb = undefined;
    var n_items: usize = 0;
    for (slot_ids, starts, counts, is_prompts) |sid, st, cnt, is_p| {
        if (cnt == 0) continue;
        const tap_ring = m.tapRing(sid) orelse return error.NoTaps;
        slot_streams[sid].sampling = null;
        slot_streams[sid].prompt_len = @as(usize, st) + @as(usize, cnt);
        items[n_items] = .{
            .stream = &slot_streams[sid],
            .start = st,
            .prompt = is_p,
            .offered = 0,
            .follow = &.{},
            .rows = null,
            .features = .{
                .space = .device,
                .dtype = .bf16,
                .buffer = tap_ring,
                .offset = st % mdl.tap_rows,
                .rows = @intCast(cnt),
                .row_bytes = @intCast(tap_row_bytes),
            },
        };
        n_items += 1;
    }
    if (n_items > 0) try dfl_run.absorbFn(dr, items[0..n_items]);
}

/// Run batched DFlash-2 block forward (CUDA-graphed per S = 1..16) + async DtoH copy of top-16 & sel_edges.
pub fn absorbBatchPrefillRanges(
    dr: *dfl.Drafter,
    m: *const mdl.Model,
    slot_streams: *[MAX_SLOTS]lanes.Stream,
    sids: []const u32,
    starts: []const u32,
    rows_arr: []const u32,
    was_prefill: []const bool,
) !void {
    if (sids.len == 0) return;
    const tap_row_bytes = m.tapRowBytes();
    var items: [MAX_SLOTS]lanes.drafter.Absorb = undefined;
    var n_abs: usize = 0;
    for (0..sids.len) |i| {
        const sid = sids[i];
        const tap_ring = m.tapRing(sid) orelse continue;
        const rows = rows_arr[i];
        if (rows == 0) continue;
        const start = starts[i];
        slot_streams[sid].sampling = null;
        slot_streams[sid].prompt_len = @as(usize, start) + @as(usize, rows);
        items[n_abs] = .{
            .stream = &slot_streams[sid],
            .start = start,
            .prompt = was_prefill[i],
            .offered = 0,
            .follow = &.{},
            .rows = null,
            .features = .{
                .space = .device,
                .dtype = .bf16,
                .buffer = tap_ring,
                .offset = start % mdl.tap_rows,
                .rows = rows,
                .row_bytes = @intCast(tap_row_bytes),
            },
        };
        n_abs += 1;
    }
    if (n_abs > 0) {
        try dfl_run.absorbFn(dr, items[0..n_abs]);
    }
}

pub fn runDraftBlockAndDownload(
    dr: *dfl.Drafter,
    slot_streams: *[MAX_SLOTS]lanes.Stream,
    slot_ids: []const u32,
    anchors: []const u32,
    anchor_positions: []const u32,
) !void {
    const S = slot_ids.len;
    var ls: [MAX_SLOTS]*dc.Lane = undefined;
    var pos64: [MAX_SLOTS]u64 = undefined;
    for (slot_ids, anchor_positions, 0..) |sid, pos, j| {
        ls[j] = dr.lanes.get(&slot_streams[sid]) orelse return error.DraftStreamUnknown;
        pos64[j] = pos;
    }
    try dfl_run.runBlock(dr, ls[0..S], anchors, pos64[0..S]);

    const n1 = S * dc.draft_depth;
    try dr.d.check(dr.d.api.cuMemcpyDtoHAsync_v2(dr.h_vals[0 .. n1 * 16].ptr, dr.vals, n1 * 16 * 4, dr.s.handle), "cuMemcpyDtoHAsync");
    try dr.d.check(dr.d.api.cuMemcpyDtoHAsync_v2(dr.h_ids[0 .. n1 * 16].ptr, dr.top_ids, n1 * 16 * 4, dr.s.handle), "cuMemcpyDtoHAsync");
    if (dr.tree_nodes > 0) {
        try dr.d.check(dr.d.api.cuMemcpyDtoHAsync_v2(dr.h_edges[0 .. n1 * 256].ptr, dr.sel_edges, n1 * 256 * 4, dr.s.handle), "cuMemcpyDtoHAsync");
    } else {
        try dr.d.check(dr.d.api.cuMemcpyDtoHAsync_v2(dr.h_hid[0 .. n1 * 256].ptr, dr.hid, n1 * 256 * 2, dr.s.handle), "cuMemcpyDtoHAsync");
    }
    try dr.s.synchronize();
}

pub fn proposeLinearBatch(
    dr: *dfl.Drafter,
    slot_streams: *[MAX_SLOTS]lanes.Stream,
    slot_ids: []const u32,
    pos_offsets: []const u32,
    anchors: []const u32,
    target_widths: []const u32,
    out_tokens: []u32,
    out_widths: []u32,
    out_confs: ?[]f32,
) !void {
    const S = slot_ids.len;
    try runDraftBlockAndDownload(dr, slot_streams, slot_ids, anchors, pos_offsets);

    var cursor: usize = 0;
    for (0..S) |j| {
        const w: usize = @min(@as(usize, target_widths[j]), dc.draft_depth);
        if (w == 0) {
            out_widths[j] = 0;
            continue;
        }
        if (cursor + w > out_tokens.len) return error.BufferTooSmall;
        const off = j * dc.draft_depth;
        var probs: [dc.draft_depth]f64 = undefined;
        if (dr.tree_nodes > 0) {
            const cand: lanes.draft_tree.Candidates = .{
                .topk = dr.cfg.sel_top_k,
                .rank = dr.cfg.sel_rank,
                .predecessor = &.{},
                .successor = &.{},
                .sampling = null,
                .position = @as(u64, pos_offsets[j]) + 1,
                .apart = .{
                    .ids = dr.h_ids[off * 16 ..][0 .. dc.draft_depth * 16],
                    .logits = dr.h_vals[off * 16 ..][0 .. dc.draft_depth * 16],
                    .projected = &.{},
                },
                .edges = dr.h_edges[off * 256 ..][0 .. dc.draft_depth * 256],
            };
            try lanes.draft_tree.chainProbs(cand, anchors[j], out_tokens[cursor .. cursor + w], probs[0..w]);
        } else {
            var probs32: [dc.draft_depth]f32 = undefined;
            const got = dc.selWalk(
                dr.cfg.sel_top_k,
                dr.cfg.sel_rank,
                dr.cfg.vocab,
                dr.h_vals[off * 16 ..][0 .. dc.draft_depth * 16],
                dr.h_ids[off * 16 ..][0 .. dc.draft_depth * 16],
                dr.h_hid[off * 256 ..][0 .. dc.draft_depth * 256],
                dr.pred_cb,
                dr.succ_cb,
                anchors[j],
                out_tokens[cursor .. cursor + w],
                probs32[0..w],
            );
            if (got < w) return error.DraftNonfinite;
            for (0..w) |k| probs[k] = probs32[k];
        }
        if (out_confs) |confs| {
            for (0..w) |k| confs[cursor + k] = @floatCast(probs[k]);
        }
        out_widths[j] = @intCast(w);
        cursor += w;
    }
}

pub const TreeSlotResult = struct {
    keep_len: usize,
    keep_path: [dc.block]u32,
    emitted: [dc.block]u32,
};

pub const DrawBufs = struct {
    meta_dev: u64,
    rules_dev: u64,
    scratch_dev: u64,
    toks_dev: u64,
    meta_host: []i32,
    rules_host: []cuda.sample.Rule,
    toks_host: []u32,
};

/// Execute one full in-core DFlash-2 tree draft + target tree verify + GPU KV compaction + tap absorb round.
/// Supports mixed greedy and stochastic slots via GPU keyed Gumbel-max sampling (`slot_sampling`).
pub fn runTreeMtpRound(
    dr: *dfl.Drafter,
    shared_costs: *const lanes.table.Table,
    m: *mdl.Model,
    k: *const kern.Kernels,
    s: cuda.Stream,
    picks_dev: u64,
    picks_host: []Pick,
    slot_streams: *[MAX_SLOTS]lanes.Stream,
    slot_ids: []const u32,
    pos_offsets: []const u32,
    anchors: []const u32,
    max_seq_len: u32,
    slot_sampling: ?[]const ?lanes.Sampling,
    draw_bufs: ?DrawBufs,
    out_results: []TreeSlotResult,
) !bool {
    const S = slot_ids.len;
    var any_sampled = false;
    if (slot_sampling) |ss| {
        for (ss[0..S]) |sp| {
            if (sp != null) {
                any_sampled = true;
                break;
            }
        }
    }
    try runDraftBlockAndDownload(dr, slot_streams, slot_ids, anchors, pos_offsets);

    var chain_tokens: [MAX_SLOTS][dc.block]u32 = undefined;
    var chain_parents: [MAX_SLOTS][dc.block]i32 = undefined;
    var chain_depths: [MAX_SLOTS][dc.block]u32 = undefined;
    var grown_counts: [MAX_SLOTS]usize = @splat(0);
    var reach_probs: [MAX_SLOTS][dc.block]f64 = undefined;
    var chain_lens: [MAX_SLOTS]usize = undefined;
    var chains: [MAX_SLOTS]mdl.Chain = undefined;
    var total_rows: usize = 0;

    for (0..S) |j| {
        const pos = pos_offsets[j];
        const rem = max_seq_len -| pos;
        const max_nodes = @min(@as(usize, dr.tree_nodes), rem -| 1);
        const slot_samp: ?lanes.Sampling = if (slot_sampling) |ss| ss[j] else null;
        chain_tokens[j][0] = anchors[j];
        chain_parents[j][0] = -1;
        chain_depths[j][0] = 0;
        var n_nodes: usize = 0;

        if (max_nodes > 0 and dr.tree_nodes > 0) {
            const off = j * dc.draft_depth;
            const cand: lanes.draft_tree.Candidates = .{
                .topk = dr.cfg.sel_top_k,
                .rank = dr.cfg.sel_rank,
                .predecessor = &.{},
                .successor = &.{},
                .sampling = slot_samp,
                .position = @as(u64, pos) + 1,
                .apart = .{
                    .ids = dr.h_ids[off * 16 ..][0 .. dc.draft_depth * 16],
                    .logits = dr.h_vals[off * 16 ..][0 .. dc.draft_depth * 16],
                    .projected = &.{},
                },
                .edges = dr.h_edges[off * 256 ..][0 .. dc.draft_depth * 256],
            };
            const lane = dr.lanes.get(&slot_streams[slot_ids[j]]) orelse return error.DraftStreamUnknown;
            n_nodes = try lanes.draft_tree.grow(dc.block, cand, anchors[j], dc.draft_depth, max_nodes, &lane.held, &lane.parents, &lane.own);
            lane.grown = n_nodes;
            lane.held_len = n_nodes;
            for (0..n_nodes) |r| {
                chain_tokens[j][1 + r] = lane.held[r];
                const parent_row: i32 = if (lane.parents[r] < 0) 0 else lane.parents[r] + 1;
                chain_parents[j][1 + r] = parent_row;
                chain_depths[j][1 + r] = chain_depths[j][@intCast(parent_row)] + 1;
                const parent_reach: f64 = if (lane.parents[r] >= 0) reach_probs[j][@intCast(lane.parents[r])] else 1.0;
                reach_probs[j][r] = dr.landing.chance(slot_samp != null, lane.own[r]) * parent_reach;
            }
        } else if (dr.lanes.get(&slot_streams[slot_ids[j]])) |lane| {
            lane.grown = 0;
        }
        grown_counts[j] = n_nodes;
    }

    // Global-optimum cliff-aware renewal-reward tree prefix allocation over calibrated shared_costs:
    // Scans ALL total rows S..round_rows without early break so tile cliffs (e.g. 128->129, 192->193)
    // are crossed if and only if the full next tile improves expected tokens/ms!
    var keep_nodes: [MAX_SLOTS]usize = @splat(0);
    if (S == 1) {
        keep_nodes[0] = grown_counts[0];
    } else {
        var cur_counts: [MAX_SLOTS]usize = @splat(0);
        var cur_rows: usize = S;
        var exp_toks: f64 = @floatFromInt(S);
        const block_ms: f64 = if (S <= dc.max_batch and dr.block_ms_by_s[S] > 0.0)
            dr.block_ms_by_s[S]
        else if (dr.step_ms > 0.0)
            dr.step_ms * @as(f64, @floatFromInt(dc.draft_depth))
        else
            11.0;
        const overhead_ms: f64 = block_ms + 1.0;
        const has_table = !shared_costs.empty();
        var best_rate: f64 = blk: {
            const v_ms = if (has_table) (shared_costs.get(@intCast(cur_rows)) orelse 67.2) else 67.2;
            break :blk exp_toks / (v_ms + overhead_ms);
        };
        while (cur_rows < mdl.round_rows) {
            var pick_j: usize = MAX_SLOTS;
            var pick_p: f64 = -1.0;
            for (0..S) |j| {
                const k_idx = cur_counts[j];
                if (k_idx < grown_counts[j]) {
                    const p = reach_probs[j][k_idx];
                    if (p > pick_p) {
                        pick_p = p;
                        pick_j = j;
                    }
                }
            }
            if (pick_j == MAX_SLOTS or pick_p <= 0.0) break;
            cur_counts[pick_j] += 1;
            cur_rows += 1;
            exp_toks += pick_p;
            const v_ms = if (has_table)
                (shared_costs.get(@intCast(cur_rows)) orelse (67.2 + 0.12 * @as(f64, @floatFromInt(cur_rows -| 16))))
            else
                (67.2 + 0.12 * @as(f64, @floatFromInt(cur_rows -| 16)));
            const rate = exp_toks / (v_ms + overhead_ms);
            if (rate > best_rate) {
                best_rate = rate;
                keep_nodes = cur_counts;
            }
        }
    }

    for (0..S) |j| {
        const sid = slot_ids[j];
        const pos = pos_offsets[j];
        const n_nodes = keep_nodes[j];
        const row_len = 1 + n_nodes;
        chain_lens[j] = row_len;
        chains[j] = .{
            .slot = sid,
            .p0 = pos,
            .tokens = chain_tokens[j][0..row_len],
            .parents = if (n_nodes > 0) chain_parents[j][0..row_len] else null,
        };
        total_rows += row_len;
    }

    var graphed = false;
    if (!any_sampled) {
        const fuse_head = k.mlp4 == .two and k.w4a4 != null and m.w.head == .nvfp4 and kern.W4a4.eligible2(m.w.head.nvfp4);
        graphed = S == 1 and total_rows <= 16 and fuse_head;
        try mdl.forwardEx(m, k, s, chains[0..S], false, 0, total_rows, true, if (fuse_head) picks_dev else 0);
        if (!fuse_head) {
            try k.round.argmaxSoftcap(s, m.s.logits, picks_dev, total_rows, mg_q.config.vocab, mg_q.config.vocab, m.w.config.final_logit_softcapping);
        }
        try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(picks_host.ptr, picks_dev, total_rows * @sizeOf(Pick), s.handle), "cuMemcpyDtoHAsync");
        try s.synchronize();
    } else {
        const db = draw_bufs orelse return error.MissingDrawBufs;
        const v = mg_q.config.vocab;
        // skip_softcap = false so m.s.logits receives final_logit_softcapping before GPU sampling/argmax.
        try mdl.forwardEx(m, k, s, chains[0..S], false, 0, total_rows, false, 0);
        const ss = slot_sampling.?;
        const slices = (v + cuda.sample.Draws.draw_slice - 1) / cuda.sample.Draws.draw_slice;
        var j_idx: usize = 0;
        var row_cur: usize = 0;
        while (j_idx < S) {
            const start = row_cur;
            if (ss[j_idx] == null) {
                while (j_idx < S and ss[j_idx] == null) : (j_idx += 1) {
                    row_cur += chain_lens[j_idx];
                }
                const run_n = row_cur - start;
                try k.round.argmax(s, m.s.logits + start * v * 2, picks_dev + start * @sizeOf(Pick), run_n, v, v);
                try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(
                    picks_host[start..].ptr,
                    picks_dev + start * @sizeOf(Pick),
                    run_n * @sizeOf(Pick),
                    s.handle,
                ), "cuMemcpyDtoHAsync(picks)");
            } else {
                var all_sliced = true;
                while (j_idx < S and ss[j_idx] != null) : (j_idx += 1) {
                    const rv = cuda.sample.rule(ss[j_idx].?);
                    if (rv.top_k == 0 or rv.top_k > 32 or slices * rv.top_k > 1024) all_sliced = false;
                    const pos_base = pos_offsets[j_idx];
                    for (0..chain_lens[j_idx]) |r| {
                        db.meta_host[row_cur] = @intCast(pos_base + chain_depths[j_idx][r]);
                        db.rules_host[row_cur] = rv;
                        row_cur += 1;
                    }
                }
                const run_n = row_cur - start;
                const mp = db.meta_dev + start * 4;
                const rp = db.rules_dev + start * @sizeOf(cuda.sample.Rule);
                const tp = db.toks_dev + start * 4;
                const sp: ?u64 = if (all_sliced) db.scratch_dev + start * cuda.sample.Draws.row_scratch else null;
                try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(mp, db.meta_host[start..].ptr, run_n * 4, s.handle), "cuMemcpyHtoDAsync(meta)");
                try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(rp, db.rules_host[start..].ptr, run_n * @sizeOf(cuda.sample.Rule), s.handle), "cuMemcpyHtoDAsync(rules)");
                try k.draws.drawRows(s, m.s.logits + start * v * 2, v, rp, mp, tp, run_n, sp);
                try m.d.check(m.d.api.cuMemcpyDtoHAsync_v2(db.toks_host[start..].ptr, tp, run_n * 4, s.handle), "cuMemcpyDtoHAsync(toks)");
            }
        }
        try s.synchronize();
    }

    var swa_b: kern.Kernels.KeepSwaBatch = .{};
    var i8_b: kern.Kernels.KeepI8Batch = .{};
    var n_compact: usize = 0;
    var row_at: usize = 0;

    var absorb_items: [MAX_SLOTS]lanes.drafter.Absorb = undefined;
    var n_abs: usize = 0;
    const tap_row_bytes = m.tapRowBytes();

    for (0..S) |j| {
        const sid = slot_ids[j];
        const pos = pos_offsets[j];
        const row_len = chain_lens[j];
        const slot_samp: ?lanes.Sampling = if (slot_sampling) |ss| ss[j] else null;
        var slot_picks: [dc.block]u32 = undefined;
        if (slot_samp == null) {
            for (0..row_len) |r| {
                const p = picks_host[row_at + r];
                if (p.nonfinite != 0) return error.NonFiniteLogits;
                slot_picks[r] = p.token;
            }
        } else {
            const db = draw_bufs.?;
            for (0..row_len) |r| {
                slot_picks[r] = db.toks_host[row_at + r];
            }
        }
        row_at += row_len;

        const keep_len = h.walkGreedyTree(
            chain_tokens[j][0..row_len],
            chain_parents[j][0..row_len],
            slot_picks[0..row_len],
            &out_results[j].keep_path,
            &out_results[j].emitted,
        );
        out_results[j].keep_len = keep_len;

        var is_prefix = true;
        for (out_results[j].keep_path[0..keep_len], 0..) |idx, i| {
            if (idx != i) {
                is_prefix = false;
                break;
            }
        }
        if (!is_prefix) {
            swa_b.slot[n_compact] = @intCast(sid);
            swa_b.base[n_compact] = @intCast(pos);
            swa_b.keep_len[n_compact] = @intCast(keep_len);
            i8_b.pt[n_compact] = m.tableOf(sid);
            i8_b.base[n_compact] = @intCast(pos);
            i8_b.keep_len[n_compact] = @intCast(keep_len);
            for (out_results[j].keep_path[0..keep_len], 0..) |idx, i| {
                swa_b.r[n_compact][i] = @intCast(idx);
                i8_b.r[n_compact][i] = @intCast(idx);
            }
            n_compact += 1;
        }

        if (m.tapRing(sid)) |tap_ring| {
            slot_streams[sid].sampling = slot_samp;
            slot_streams[sid].prompt_len = @as(usize, pos) + keep_len;
            absorb_items[n_abs] = .{
                .stream = &slot_streams[sid],
                .start = pos,
                .prompt = false,
                .offered = @intCast(keep_nodes[j]),
                .follow = &.{},
                .rows = out_results[j].keep_path[0..keep_len],
                .features = .{
                    .space = .device,
                    .dtype = .bf16,
                    .buffer = tap_ring,
                    .offset = pos % mdl.tap_rows,
                    .rows = @intCast(row_len),
                    .row_bytes = @intCast(tap_row_bytes),
                },
            };
            n_abs += 1;
        }
    }

    if (n_compact > 0) {
        const i8_kv_h = if (m.kv_fmt == .fp8_wht) 0 else m.w.kv_heads;
        try k.keepSwaBatch(s, m.rings, m.slots, mdl.ring, m.w.kv_width, swa_b, n_compact, mdl.sliding_layers);
        try k.keepI8Batch(s, m.arena, m.pageBytes(), m.layerPageBytes(), kern.page, m.w.kv_width, i8_kv_h, i8_b, n_compact, mdl.full_layers);
    }

    if (n_abs > 0) {
        try dfl_run.absorbFn(dr, absorb_items[0..n_abs]);
        try dfl_run.flushAbsorb(dr);
    }
    return graphed;
}
