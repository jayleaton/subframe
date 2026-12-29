//! Per-layer projection and attention dispatch helpers for Muse Glimmer 1.5 forward pass.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const wts = @import("weights.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const prompt_rows = mdl.prompt_rows;
const round_rows = mdl.round_rows;
const ring = mdl.ring;

pub const attn_q2_g: f32 = 64.0; // static two-term NVFP4 scale for o_proj input (2.8x headroom over max gated attn amax)

/// The MLP's three NVFP4 weights when they take the W4A4 prompt path.
pub fn mlpW4a4(l: wts.Layer) ?[3]cuda.qmmf.Weight {
    if (l.mlp_gate != .nvfp4 or l.mlp_up != .nvfp4 or l.mlp_down != .nvfp4) return null;
    const ws = [3]cuda.qmmf.Weight{ l.mlp_gate.nvfp4, l.mlp_up.nvfp4, l.mlp_down.nvfp4 };
    return if (kern.W4a4.eligible(ws[0], ws[1], ws[2])) ws else null;
}

pub const Pass = struct {
    m: *const Model,
    k: *const kern.Kernels,
    s: Stream,
    chains: []const Chain,
    rows: usize,
    prompt: bool,
    graphed: bool = false,
    has_tree: bool = false,

    pub fn project(p: Pass, w: wts.Proj, x: u64, out: u64, rows: usize) !void {
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        if (p.prompt and w == .nvfp4) return lin.prompt(p.s, w, in, out, rows);
        var at: usize = 0;
        while (at < rows) : (at += round_rows) {
            const n = @min(round_rows, rows - at);
            const slice: cuda.qlinear.Rows = .{ .x = x + at * w.inputs() * 2, .part = in.part };
            try lin.decode(p.s, w, slice, out + at * w.outputs() * 2, n);
        }
    }

    pub fn projectMany(p: Pass, ws: []const wts.Proj, x: u64, outs: []const u64, rows: usize) !void {
        if (p.prompt) {
            for (ws, outs) |w, out| try p.project(w, x, out, rows);
            return;
        }
        const lin = p.k.linear();
        const in: cuda.qlinear.Rows = .{ .x = x, .part = p.m.s.part };
        try lin.decodeMany(p.s, ws, in, outs, rows);
    }

    pub fn mlpW4a16(p: Pass, l: wts.Layer, mg: u64, mu: u64, rows: usize) !void {
        const x = p.m.s;
        const inter = p.m.w.inter;
        if (p.prompt and l.mlp_gate == .nvfp4 and l.mlp_up == .nvfp4 and cuda.nvfp4.Prompt.pairs(l.mlp_gate.nvfp4, l.mlp_up.nvfp4)) {
            try p.k.prompt16.swigluRows(p.s, x.x, c.hidden, rows, l.mlp_gate.nvfp4, l.mlp_up.nvfp4, x.y);
        } else {
            try p.projectMany(&.{ l.mlp_gate, l.mlp_up }, x.x, &.{ mg, mu }, rows);
            try p.k.act.swiglu(p.s, mg, inter, mu, inter, x.y, null, rows, inter);
        }
        try p.mlpDown(l, rows);
    }

    /// x.o = down(x.y): two-term W4A4 down runs on prompt and decode/verify (bit-identical); one-term prompt only.
    pub fn mlpDown(p: Pass, l: wts.Layer, rows: usize) !void {
        const x = p.m.s;
        if (p.k.down4 == .two and p.k.w4a4 != null and l.mlp_down == .nvfp4 and kern.W4a4.eligible2(l.mlp_down.nvfp4)) {
            return p.k.w4a4.?.rows2Sk(p.s, l.mlp_down.nvfp4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, x.q4_sk, rows);
        }
        const ws = if (p.prompt and p.k.down4 != .off and p.k.w4a4 != null) mlpW4a4(l) else null;
        if (ws) |w| {
            try p.k.w4a4.?.downRows(p.s, w[2], p.k.down4, x.y, x.q4_codes, x.q4_scales, x.q4_inv, x.o, rows);
        } else try p.project(l.mlp_down, x.y, x.o, rows);
    }

    /// A prompt attention projection (qkvg, else o) on two-term W4A4 rows as TF_MG_ATTN4 takes it, or project().
    pub fn attnProject(p: Pass, w: wts.Proj, qkvg: bool, x: u64, out: u64, rows: usize) !void {
        if (p.prompt and p.k.attn4.takes(qkvg) and w == .nvfp4 and kern.W4a4.eligible2(w.nvfp4)) {
            if (p.k.w4a4) |*q| return q.rows2Sk(p.s, w.nvfp4, x, p.m.s.q4_codes, p.m.s.q4_scales, p.m.s.q4_inv, out, p.m.s.q4_sk, rows);
        }
        return p.project(w, x, out, rows);
    }

    pub fn slidingAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize, want_q2: bool) !bool {
        const x = p.m.s;
        const m = p.m;
        const w: cuda.window_attention.Window = .{
            .h = m.w.q_heads,
            .hk = m.w.kv_heads,
            .d = c.head_dim,
            .win = c.sliding_window,
            .ring = ring,
            .scale = kern.scale,
            .gqa = true,
        };
        if (p.prompt) {
            const qb = m.w.q_width * 2;
            const have = (prompt_rows + 127) / 128 * 128 * m.w.inter;
            if (p.chains.len == 1) {
                const off = p.chains[0].slot * ring * m.w.kv_width * 2;
                const kr = m.ringOf(idx, false) + off;
                const vr = m.ringOf(idx, true) + off;
                if (m.kv_fmt == .fp8_wht) {
                    const need = @TypeOf(p.k.kv8).wattnScratchBytes(p.chains[0].p0, p.rows, c.sliding_window, m.w.kv_heads);
                    if (need <= have) {
                        if (gate) |g| {
                            if (want_q2 and p.k.kv8.hasQ2()) {
                                const rows_128 = (p.rows + 127) / 128 * 128;
                                try p.k.kv8.wattnGateFp8Q2(p.s, x.q, kr, vr, x.q4_codes, g, gate_ld, x.y, x.y + rows_128 * m.w.q_width, attn_q2_g, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring, 0);
                                return true;
                            }
                            try p.k.kv8.wattnGateFp8(p.s, x.q, kr, vr, x.q4_codes, g, gate_ld, x.y, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                            return false;
                        }
                        try p.k.kv8.wattnFp8(p.s, x.q, kr, vr, x.q4_codes, x.att, p.chains[0].p0, p.rows, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                        return false;
                    }
                }
                if (gate) |g| {
                    try p.k.win.promptGqaGate(p.s, x.q, kr, vr, g, gate_ld, x.y, p.chains[0].p0, p.rows, w);
                    return false;
                }
                try p.k.win.prompt(p.s, x.q, kr, vr, x.att, p.chains[0].p0, p.rows, w);
                return false;
            }
            const all_fit_q2 = blk: {
                if (!(want_q2 and p.k.kv8.hasQ2() and m.kv_fmt == .fp8_wht and gate != null)) break :blk false;
                for (p.chains) |ch| if (@TypeOf(p.k.kv8).wattnScratchBytes(ch.p0, ch.tokens.len, c.sliding_window, m.w.kv_heads) > have) break :blk false;
                break :blk true;
            };
            if (all_fit_q2) {
                const rows_128 = (p.rows + 127) / 128 * 128;
                const g = gate.?;
                var row: usize = 0;
                for (p.chains) |ch| {
                    const off = ch.slot * ring * m.w.kv_width * 2;
                    const kr = m.ringOf(idx, false) + off;
                    const vr = m.ringOf(idx, true) + off;
                    const n = ch.tokens.len;
                    try p.k.kv8.wattnGateFp8Q2(p.s, x.q + row * m.w.q_width, kr, vr, x.q4_codes, g + row * gate_ld * 2, gate_ld, x.y, x.y + rows_128 * m.w.q_width, attn_q2_g, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring, row);
                    row += n;
                }
                return true;
            }
            var row: usize = 0;
            for (p.chains) |ch| {
                const off = ch.slot * ring * m.w.kv_width * 2;
                const kr = m.ringOf(idx, false) + off;
                const vr = m.ringOf(idx, true) + off;
                const n = ch.tokens.len;
                if (m.kv_fmt == .fp8_wht and @TypeOf(p.k.kv8).wattnScratchBytes(ch.p0, n, c.sliding_window, m.w.kv_heads) <= have) {
                    if (gate) |g| {
                        try p.k.kv8.wattnGateFp8(p.s, x.q + row * qb, kr, vr, x.q4_codes, g + row * gate_ld * 2, gate_ld, x.y + row * qb, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                    } else try p.k.kv8.wattnFp8(p.s, x.q + row * qb, kr, vr, x.q4_codes, x.att + row * qb, ch.p0, n, m.w.q_heads, m.w.kv_heads, c.sliding_window, ring);
                } else if (gate) |g| {
                    try p.k.win.promptGqaGate(p.s, x.q + row * qb, kr, vr, g + row * gate_ld * 2, gate_ld, x.y + row * qb, ch.p0, n, w);
                } else try p.k.win.prompt(p.s, x.q + row * qb, kr, vr, x.att + row * qb, ch.p0, n, w);
                row += n;
            }
            return false;
        }
        var all_fit = true;
        for (p.chains) |ch| if (ch.tokens.len > cuda.window_attention.gqa_rows) {
            all_fit = false;
            break;
        };
        if (all_fit and (m.w.q_heads / m.w.kv_heads) % cuda.window_attention.gqa_heads == 0) {
            const max_s = cuda.window_attention.gqa_max_segs;
            var at: usize = 0;
            var row: usize = 0;
            while (at < p.chains.len) : (at += max_s) {
                const group = p.chains[at..@min(p.chains.len, at + max_s)];
                var sg = std.mem.zeroes(cuda.window_attention.WgqaSegs);
                for (group, 0..) |ch, j| {
                    sg.meta[j] = x.meta + (at + j) * 4;
                    sg.row0[j] = @intCast(row);
                    sg.rows[j] = @intCast(ch.tokens.len);
                    row += ch.tokens.len;
                }
                try p.k.win.decodeGqaSegs(p.s, sg, group.len, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.slot, if (p.has_tree) x.anc_mask else 0, if (p.has_tree) x.depth else 0, x.att, w);
            }
            return false;
        }
        if (p.has_tree) return error.ChainsOnly;
        try p.k.win.decode(p.s, x.q, m.ringOf(idx, false), m.ringOf(idx, true), x.att, x.pos, x.slot, w, 0, p.rows);
        return false;
    }

    pub fn fullAttn(p: Pass, idx: usize, gate: ?u64, gate_ld: usize, kv_only: bool) !void {
        const x = p.m.s;
        const m = p.m;
        const pe = m.pageElems();
        const kvw = m.w.kv_width;
        const qw = m.w.q_width;
        const kc = m.cache(idx, false);
        const vc = m.cache(idx, true);
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegs);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = kc;
                sg.vc[j] = vc;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pe);
            sg.n = @intCast(group.len);
            try p.k.kvWrite(p.s, sg, x.kv + row0 * 2 * kvw * 2, rows, kvw);
            if (!kv_only) {
                const qa = x.q + row0 * qw * 2;
                const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
                if (p.prompt) {
                    for (group, sg.row0[0..group.len]) |ch, first| {
                        const r: usize = @intCast(first);
                        const n = ch.tokens.len;
                        if (gate) |g| {
                            try p.k.promptGate(p.s, qa + r * qw * 2, kc, vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                        } else try p.k.prompt(p.s, qa + r * qw * 2, kc, vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pe);
                    }
                } else {
                    if (rows > mdl.attn_po_rows) return error.BadWindow;
                    const xa = x.xs + row0 * (qw / 64) * 4;
                    try p.k.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, xa, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                }
            }
            row0 += rows;
        }
    }

    pub fn fullAttnKv8(p: Pass, idx: usize, src: cuda.qk_rows.Src, gate: ?u64, gate_ld: usize, want_q2: bool, kv_only: bool) !bool {
        _ = want_q2;
        const x = p.m.s;
        const m = p.m;
        const pb = m.pageBytes();
        const qw = m.w.q_width;
        const pl = m.cacheI8(idx);
        const fp8 = m.kv_fmt == .fp8_wht;
        const use_gqa_decode = blk: {
            if (p.prompt or (m.w.q_heads / m.w.kv_heads) % kern.kv8_mod.pattn_heads != 0) break :blk false;
            for (p.chains) |ch| if (ch.tokens.len > kern.kv8_mod.pattn_rows) break :blk false;
            break :blk true;
        };
        var row0: usize = 0;
        var at: usize = 0;
        while (at < p.chains.len) : (at += kern.kv8_mod.max_segs) {
            const group = p.chains[at..@min(p.chains.len, at + kern.kv8_mod.max_segs)];
            var sg = std.mem.zeroes(kern.AttnSegsI8);
            var rows: usize = 0;
            for (group, 0..) |ch, j| {
                sg.kc[j] = pl.kc;
                sg.vc[j] = pl.vc;
                sg.ks[j] = pl.ks;
                sg.vs[j] = pl.vs;
                sg.meta[j] = x.meta + (at + j) * 4;
                sg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                sg.row0[j] = @intCast(rows);
                rows += ch.tokens.len;
            }
            sg.ps = @intCast(pb);
            sg.n = @intCast(group.len);
            const s_grp: cuda.qk_rows.Src = .{
                .q = src.q + row0 * @as(usize, @intCast(src.q_ld)) * 2,
                .q_ld = src.q_ld,
                .q_hs = src.q_hs,
                .k = src.k + row0 * @as(usize, @intCast(src.k_ld)) * 2,
                .k_ld = src.k_ld,
                .k_hs = src.k_hs,
                .v = src.v + row0 * @as(usize, @intCast(src.v_ld)) * 2,
                .v_ld = src.v_ld,
                .v_hs = src.v_hs,
            };
            const qa = x.q + row0 * qw * 2;
            const qh: usize = if (kv_only) 0 else m.w.q_heads;
            if (fp8) {
                try p.k.kv8.qkKvFp8(p.s, s_grp, m.w.qk_norms, sg, qa, rows, qh, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            } else {
                try p.k.kv8.qkKv(p.s, s_grp, m.w.qk_norms, sg, qa, rows, qh, m.w.kv_heads, m.w.config.rms_norm_eps, !p.prompt);
            }
            if (!kv_only) {
                const ya = (if (gate != null) x.y else x.att) + row0 * qw * 2;
                if (p.prompt) {
                    for (group, sg.row0[0..group.len]) |ch, first| {
                        const r: usize = @intCast(first);
                        const n = ch.tokens.len;
                        if (fp8) {
                            if (gate) |g| {
                                try p.k.kv8.promptGateFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                            } else try p.k.kv8.promptFp8(p.s, qa + r * qw * 2, pl.kc, pl.vc, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                        } else if (gate) |g| {
                            try p.k.kv8.promptGate(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, g + (row0 + r) * gate_ld * 2, gate_ld, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                        } else try p.k.kv8.prompt(p.s, qa + r * qw * 2, pl.kc, pl.vc, pl.ks, pl.vs, ya + r * qw * 2, ch.p0, n, m.w.q_heads, m.w.kv_heads, m.tableOf(ch.slot), pb);
                    }
                } else if (!use_gqa_decode) {
                    if (p.has_tree) return error.ChainsOnly;
                    if (rows > mdl.attn_po_rows) return error.BadWindow;
                    if (fp8) {
                        try p.k.kv8.attendFp8(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                    } else {
                        try p.k.kv8.attend(p.s, sg, qa, x.po, x.pm, x.pl, ya, rows, m.w.q_heads, m.w.kv_heads, m.chunks(), m.chunkBlocks());
                    }
                }
            }
            row0 += rows;
        }
        if (use_gqa_decode and !kv_only) {
            const max_s = kern.kv8_mod.gqa_max_segs;
            var ga: usize = 0;
            var rbase: usize = 0;
            while (ga < p.chains.len) : (ga += max_s) {
                const group = p.chains[ga..@min(p.chains.len, ga + max_s)];
                var gsg = std.mem.zeroes(kern.kv8_mod.GqaSegsI8);
                for (group, 0..) |ch, j| {
                    gsg.meta[j] = x.meta + (ga + j) * 4;
                    gsg.pt[j] = if (p.graphed) x.cur_pt else m.tableOf(ch.slot);
                    gsg.row0[j] = @intCast(rbase);
                    gsg.rows[j] = @intCast(ch.tokens.len);
                    rbase += ch.tokens.len;
                }
                if (fp8) {
                    try p.k.kv8.attendGqaFp8(p.s, gsg, group.len, x.q, pl.kc, pl.vc, if (p.has_tree) x.anc_mask else 0, x.att, m.w.q_heads, m.w.kv_heads, pb);
                } else {
                    try p.k.kv8.attendGqa(p.s, gsg, group.len, x.q, pl.kc, pl.vc, pl.ks, pl.vs, if (p.has_tree) x.anc_mask else 0, x.att, m.w.q_heads, m.w.kv_heads, pb);
                }
            }
        }
        return false;
    }
};
