//! Muse Glimmer 1.5 forward metadata upload and tap recording helpers.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const kern = @import("kernels.zig");
const mdl = @import("model.zig");

const Stream = cuda.Stream;
const Model = mdl.Model;
const Chain = mdl.Chain;
const round_rows = mdl.round_rows;
const tap_rows = mdl.tap_rows;

const MetaStage = extern struct {
    ids: [round_rows]i32,
    pos: [round_rows]i32,
    slot: [round_rows]i32,
    meta: [round_rows]i32,
    rpos: [round_rows]i32,
    amask: [round_rows]u16,
    depths: [round_rows]u8,
};

/// Upload token ids, physical positions, slots, segment starts, and (for trees) logical positions/masks/depths.
pub fn uploadMeta(m: *Model, s: Stream, chains: []const Chain, rows: usize, any_tree: bool) !void {
    const x = m.s;
    if (rows <= round_rows and chains.len <= round_rows) {
        const ring_i = m.meta_ring_idx & 3;
        m.meta_ring_idx +%= 1;
        if (m.meta_host[ring_i] == null) {
            m.meta_host[ring_i] = try cuda.HostBuffer.alloc(m.d, @sizeOf(MetaStage));
        }
        const st: *MetaStage = &m.meta_host[ring_i].?.slice(MetaStage)[0];
        var at: usize = 0;
        for (chains, 0..) |ch, j| {
            for (ch.tokens, 0..) |t, i| {
                st.ids[at + i] = @intCast(t);
                st.pos[at + i] = @intCast(ch.p0 + i);
                st.slot[at + i] = @intCast(ch.slot);
            }
            st.meta[j] = @intCast(ch.p0);
            at += ch.tokens.len;
        }
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.ids, &st.ids, rows * 4, s.handle), "cuMemcpyHtoDAsync");
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.pos, &st.pos, rows * 4, s.handle), "cuMemcpyHtoDAsync");
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.slot, &st.slot, rows * 4, s.handle), "cuMemcpyHtoDAsync");
        try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.meta, &st.meta, chains.len * 4, s.handle), "cuMemcpyHtoDAsync");
        if (any_tree) {
            at = 0;
            for (chains) |ch| {
                const n = ch.tokens.len;
                if (ch.parents) |ps| {
                    if (ps.len != n) return error.BadChain;
                    for (0..n) |i| {
                        if (i == 0) {
                            if (ps[0] != -1) return error.BadChain;
                            st.depths[at] = 0;
                            st.amask[at] = 1;
                        } else {
                            if (ps[i] < 0 or ps[i] >= @as(i32, @intCast(i))) return error.BadChain;
                            const pi: usize = @intCast(ps[i]);
                            st.depths[at + i] = st.depths[at + pi] + 1;
                            st.amask[at + i] = st.amask[at + pi] | (@as(u16, 1) << @intCast(i));
                        }
                        st.rpos[at + i] = @intCast(ch.p0 + st.depths[at + i]);
                    }
                } else {
                    for (0..n) |i| {
                        st.depths[at + i] = @intCast(i);
                        st.amask[at + i] = @intCast((@as(u32, 1) << @intCast(i + 1)) - 1);
                        st.rpos[at + i] = @intCast(ch.p0 + i);
                    }
                }
                at += n;
            }
            try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.rope_pos, &st.rpos, rows * 4, s.handle), "cuMemcpyHtoDAsync");
            try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.anc_mask, &st.amask, rows * 2, s.handle), "cuMemcpyHtoDAsync");
            try m.d.check(m.d.api.cuMemcpyHtoDAsync_v2(x.depth, &st.depths, rows, s.handle), "cuMemcpyHtoDAsync");
        }
        return;
    }
    const buf = try m.gpa.alloc(i32, 3 * rows + chains.len);
    defer m.gpa.free(buf);
    var at: usize = 0;
    for (chains, 0..) |ch, j| {
        for (ch.tokens, 0..) |t, i| {
            buf[at + i] = @intCast(t);
            buf[rows + at + i] = @intCast(ch.p0 + i);
            buf[2 * rows + at + i] = @intCast(ch.slot);
        }
        buf[3 * rows + j] = @intCast(ch.p0);
        at += ch.tokens.len;
    }
    try cuda.copy_source.enqueue(m.d, x.ids, std.mem.sliceAsBytes(buf[0..rows]), s);
    try cuda.copy_source.enqueue(m.d, x.pos, std.mem.sliceAsBytes(buf[rows .. 2 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.slot, std.mem.sliceAsBytes(buf[2 * rows .. 3 * rows]), s);
    try cuda.copy_source.enqueue(m.d, x.meta, std.mem.sliceAsBytes(buf[3 * rows .. 3 * rows + chains.len]), s);
}

/// Scatter tapped hidden states for all rows into their per-slot tap rings in one launch.
pub fn recordTap(m: *const Model, k: *const kern.Kernels, s: Stream, rows: usize, layer_idx: usize, h: u64, single_chain: bool) !void {
    const ti = std.mem.indexOfScalar(u32, m.taps[0..m.n_taps], @intCast(layer_idx)) orelse return;
    const tb = m.tap_buf orelse return error.NoTaps;
    const skip: usize = if (single_chain and rows > tap_rows) rows - tap_rows else 0;
    try k.tapScatter(s, h + skip * c.hidden * 2, m.s.slot + skip * 4, m.s.pos + skip * 4, tb.ptr, rows - skip, c.hidden, tap_rows, m.n_taps, ti);
}

/// Copy staged tap_out [rows, n_taps * hidden] into slot tapRing at positions [p0, p0 + rows).
pub fn scatterTaps(m: *const Model, s: Stream, ch: Chain) !void {
    if (m.n_taps == 0) return;
    const row_bytes = m.tapRowBytes();
    const ring_base = m.tapRing(ch.slot) orelse return error.NoTaps;
    var done: usize = 0;
    while (done < ch.tokens.len) {
        const at = (ch.p0 + done) % tap_rows;
        const n = @min(ch.tokens.len - done, tap_rows - at);
        try m.d.check(m.d.api.cuMemcpyDtoDAsync_v2(
            ring_base + at * row_bytes,
            m.s.tap_out + done * row_bytes,
            n * row_bytes,
            s.handle,
        ), "cuMemcpyDtoDAsync");
        done += n;
    }
}
