//! Final residual add, dual norm, lm_head top-16, selector projection, and edge scoring for DFlash-2.
const cuda = @import("cuda");
const kern = @import("kernels.zig");
const dc = @import("dflash2_config.zig");
const df = @import("dflash2.zig");
const run = @import("dflash2_run.zig");

const Drafter = df.Drafter;
const TopkArgs = dc.TopkArgs;
const block = dc.block;
const draft_depth = dc.draft_depth;
const int = dc.int;

pub fn finishDraftTail(
    self: *Drafter,
    S: usize,
    rows: usize,
    n1: usize,
    groups: usize,
    use_dfuse: bool,
    use_dfuse2: bool,
) !void {
    const cfg = self.cfg;
    const head_topk = n1 >= 30 and self.m.w.head == .nvfp4 and run.canW4a41(self, self.m.w.head.nvfp4, n1) and cfg.sel_top_k == 16;
    const head_topk2 = !head_topk and n1 > 0 and n1 <= 16 and self.m.w.head == .nvfp4 and run.canW4a4(self, self.m.w.head.nvfp4, n1) and cfg.sel_top_k == 16;
    if ((use_dfuse and head_topk) or (use_dfuse2 and head_topk2)) {
        const ms = self.m.s;
        const q4 = &self.tk.w4a4.?;
        if (head_topk) {
            try kern.W4a4.draft.tailDualNormQuant1(q4, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.norm_head_f32, self.tk_sel, S, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.rows1Topk16Pre(q4, self.s, self.m.w.head.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        } else {
            try kern.W4a4.draft.tailDualNormQuant2(q4, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.norm_head_f32, self.tk_sel, S, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, ms.q4_codes, ms.q4_scales, ms.q4_inv);
            try kern.W4a4.draft.rows2Topk16Pre(q4, self.s, self.m.w.head.nvfp4, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        }
    } else {
        if (use_dfuse) {
            try kern.W4a4.draft.convAddNormQuant1(&self.tk.w4a4.?, self.s, self.resid, self.y, self.dyn, self.layers[cfg.layers - 1].mconv.base, self.norm_bf16, self.x, rows, cfg.hidden, cfg.block_size, groups, 1, cfg.conv_k, cfg.eps, 0, 0, 0);
        } else {
            try run.launchConv(self, self.y, self.layers[cfg.layers - 1].mconv.base, self.yc, rows, 1);
            try run.launchAddNorm(self, self.resid, self.yc, self.norm_bf16, self.x, rows);
        }
        try self.tk.norms.rms(self.s, self.resid, .bf16, self.norm_head_f32, self.y, .bf16, rows, cfg.hidden, cfg.eps);
        const h_bytes = cfg.hidden * 2;
        const cp_sel: cuda.abi.Memcpy2D = .{ .src = self.x + h_bytes, .src_pitch = block * h_bytes, .dst = self.tk_sel, .dst_pitch = draft_depth * h_bytes, .width = draft_depth * h_bytes, .height = S };
        const cp_head: cuda.abi.Memcpy2D = .{ .src = self.y + h_bytes, .src_pitch = block * h_bytes, .dst = self.tk_head, .dst_pitch = draft_depth * h_bytes, .width = draft_depth * h_bytes, .height = S };
        try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_sel, self.s.handle), "cuMemcpy2DAsync");
        try self.d.check(self.d.api.cuMemcpy2DAsync_v2(&cp_head, self.s.handle), "cuMemcpy2DAsync");
        if (head_topk) {
            const ms = self.m.s;
            try kern.W4a4.draft.rows1Topk16(&self.tk.w4a4.?, self.s, self.m.w.head.nvfp4, self.tk_head, ms.q4_codes, ms.q4_scales, ms.q4_inv, cfg.softcap orelse 0.0, self.logits, self.vals, self.top_ids, n1);
        } else {
            if (n1 > 30) {
                try run.project1(self, self.m.w.head, self.tk_head, self.logits, n1);
            } else try run.project(self, self.m.w.head, self.tk_head, self.logits, n1, false);
            if (cfg.softcap) |cap| try self.tk.act.softcap(self.s, self.logits, self.logits, n1, cfg.vocab, cap);
            const ta: TopkArgs = .{ .rows = @intCast(n1), .vocab = @intCast(cfg.vocab), .k = @intCast(cfg.sel_top_k), .stride = @intCast(cfg.vocab) };
            var a: cuda.Args = .{};
            a.add(self.logits);
            a.add(ta);
            for ([_]u64{ self.topk_v, self.topk_i, self.topk_bad }) |v| a.add(v);
            try cuda.launch.launch(self.dk.topk_part, .{ .grid = .{ .x = @intCast(n1), .y = dc.topk_chunks }, .block = .{ .x = 256 } }, self.s, &a);
            var b: cuda.Args = .{};
            for ([_]u64{ self.topk_v, self.topk_i, self.topk_bad }) |v| b.add(v);
            b.add(ta);
            b.add(self.vals);
            b.add(self.top_ids);
            try cuda.launch.launch(self.dk.topk_merge, .{ .grid = .{ .x = @intCast(n1) }, .block = .{ .x = 256 } }, self.s, &b);
        }
    }
    const tail_pdl = self.tk.w4a4 != null and (head_topk or head_topk2);
    if (self.sel_proj_raw != 0 and n1 >= 64 and cfg.sel_rank % 64 == 0 and cfg.hidden % 64 == 0) {
        try self.dk.launchBf16MmSk(self.s, self.tk_sel, self.sel_proj_raw, self.part, self.hid, n1, cfg.sel_rank, cfg.hidden, 3, tail_pdl);
    } else try run.project(self, self.sel_proj, self.tk_sel, self.hid, n1, false);
    if (self.tree_nodes > 0) {
        var ea: cuda.Args = .{};
        for ([_]u64{ self.ids, self.top_ids, self.hid, self.pred_cb_d, self.succ_cb_d, self.sel_edges }) |v| ea.add(v);
        ea.add(int(draft_depth));
        ea.add(int(block));
        ea.add(int(cfg.vocab));
        try cuda.launch.launch(self.dk.sel_edges, .{ .grid = .{ .x = @intCast(S), .y = @intCast(draft_depth) }, .block = .{ .x = 256 }, .pdl = tail_pdl }, self.s, &ea);
    }
}
