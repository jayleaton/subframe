//! Two-term W4A4 GEMM, FSK, QKVG, and fused norm-quant launches for Muse Glimmer 1.5.
const std = @import("std");
const cuda = @import("cuda");
const c = @import("config.zig");
const w4a4 = @import("w4a4.zig");

const Args = cuda.Args;
const Stream = cuda.Stream;
const W4a4 = w4a4.W4a4;

fn int(x: usize) c_int {
    return @intCast(x);
}

fn chooseBand(rows_t: usize, target: usize) usize {
    if (rows_t <= target) return rows_t;
    if (target > 2 and rows_t % target == 1) return target - 2;
    return target;
}

fn rows2PreFskChunk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize, pl: W4a4.FskPlan, defer_fixup: bool) !void {
    const use_cl64 = rows > 64 and rows <= 128;
    const bm_t: usize = if (rows <= 16) 16 else if (rows <= 128) 64 else W4a4.bm;
    const bn_t: usize = if (rows <= 64) 64 else 128;
    const thr: usize = if (rows <= 64) 128 else if (use_cl64) W4a4.threads else W4a4.threads2;
    const sm: u32 = if (rows <= 16) W4a4.smem2_d16n else if (rows <= 64) W4a4.smem2_d64n else if (use_cl64) W4a4.smem2_d64_fsk_cl else W4a4.smem2;
    const f = if (rows <= 16) q.gemm2_d16_fsk else if (rows <= 64) q.gemm2_d64_fsk else if (use_cl64) q.gemm2_d64_fsk_cl else q.gemm2_fsk;
    const rows_t = (rows + bm_t - 1) / bm_t;
    const c0 = pl.z_col / bn_t;
    const c1 = (w.n - pl.z_col + bn_t - 1) / bn_t;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(alpha);
    a.add(out);
    a.add(partials);
    for ([_]usize{ rows, w.n, w.k, pl.z_col, pl.splits }) |v| a.add(int(v));
    if (use_cl64) {
        try w4a4.goCl2(f, s, 2 * (c0 + c1 * pl.splits), thr, sm, &a, true);
    } else try w4a4.goDep(f, s, .{ rows_t * (c0 + c1 * pl.splits), 1, 1 }, thr, sm, &a, true);
    if (defer_fixup) return;
    const split_w = w.n - pl.z_col;
    var fa: Args = .{};
    for ([_]u64{ partials, inv }) |v| fa.add(v);
    fa.add(alpha);
    fa.add(out);
    for ([_]usize{ rows, w.n, pl.z_col, pl.splits }) |v| fa.add(int(v));
    try w4a4.goDep(q.fixup_fsk, s, .{ (rows * (split_w / 2) + 255) / 256, 1, 1 }, 256, 0, &fa, true);
}

pub fn rows2PreSkDefer(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize, defer_fixup: bool) !?W4a4.FskPending {
    if (partials != 0) if (W4a4.fskPlan(w, rows)) |pl| {
        if (defer_fixup and rows <= 256) {
            try rows2PreFskChunk(q, s, w, codes, sf, inv, alpha, out, partials, rows, pl, true);
            return .{ .partials = partials, .inv = inv, .alpha = alpha, .z_col = pl.z_col, .splits = pl.splits };
        }
        var r0: usize = 0;
        while (r0 < rows) : (r0 += 256) {
            const n = @min(256, rows - r0);
            const inv_r: u64 = if (inv != 0) inv + r0 * 4 else 0;
            try rows2PreFskChunk(q, s, w, codes + r0 * w.k, sf + r0 * (w.k / 8), inv_r, alpha, out + r0 * w.n * 2, partials, n, pl, false);
        }
        return null;
    };
    try rows2Pre(q, s, w, codes, sf, inv, alpha, out, rows);
    return null;
}

pub fn draftFskPlan(w: cuda.qmmf.Weight, rows: usize) ?W4a4.FskPlan {
    if (W4a4.fskPlan(w, rows)) |pl| return pl;
    if (rows <= 16) {
        if (w.n == 6656 and w.k == 4096) return .{ .z_col = 6144, .splits = 6 };
        if (w.n == 6656 and w.k == 33280) return .{ .z_col = 6144, .splits = 6 };
        if (w.n == 2048 and w.k == 6656) return .{ .z_col = 0, .splits = 3 };
    }
    return null;
}

pub fn rows2PreDraftSk(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, partials: u64, rows: usize) !void {
    if (partials != 0) if (draftFskPlan(w, rows)) |pl| {
        var r0: usize = 0;
        while (r0 < rows) : (r0 += 256) {
            const n = @min(256, rows - r0);
            const inv_r: u64 = if (inv != 0) inv + r0 * 4 else 0;
            try rows2PreFskChunk(q, s, w, codes + r0 * w.k, sf + r0 * (w.k / 8), inv_r, alpha, out + r0 * w.n * 2, partials, n, pl, false);
        }
        return;
    };
    try rows2Pre(q, s, w, codes, sf, inv, alpha, out, rows);
}

pub fn ropeCs(q: *const W4a4, s: Stream, inv: u64, cos_out: u64, sin_out: u64, p0: usize, rows: usize, pos_arr: u64) !void {
    if (rows == 0) return;
    var a: Args = .{};
    for ([_]u64{ inv, cos_out, sin_out }) |v| a.add(v);
    a.add(int(p0));
    a.add(int(rows));
    a.add(pos_arr);
    try w4a4.goDep(q.rope_cs, s, .{ (rows * 64 + 255) / 256, 1, 1 }, 256, 0, &a, false);
}

pub fn qkvg2Sliding(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, rope_cos: u64, rope_sin: u64, q_out: u64, gate_out: u64, kr: u64, vr: u64, p0: usize, ring_len: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool, pos_arr: u64, slot_arr: u64) !void {
    if (rows == 0) return;
    const rows_t = (rows + W4a4.bm - 1) / W4a4.bm;
    const nq = norms orelse 0;
    const nk = if (nq != 0) nq + c.head_dim * 4 else 0;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    for ([_]u64{ nq, nk, rope_cos, rope_sin, q_out, gate_out, kr, vr }) |v| a.add(v);
    for ([_]usize{ p0, ring_len, rows, h, hk, w.k }) |v| a.add(int(v));
    a.add(eps);
    a.add(int(chooseBand(rows_t, W4a4.band)));
    a.add(int(@intFromBool(q_fp8)));
    a.add(pos_arr);
    a.add(slot_arr);
    try w4a4.goDep(q.gemm2_qkvg_sliding, s, .{ rows_t * (w.n / 128), 1, 1 }, W4a4.threads2, W4a4.smem2, &a, false);
}

pub fn qkvg2Full(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, norms: ?u64, q_out: u64, gate_out: u64, kc: u64, vc: u64, pt: u64, page_bytes: usize, p0: usize, h: usize, hk: usize, eps: f32, rows: usize, q_fp8: bool, pos_arr: u64, slot_arr: u64, per_slot: usize) !void {
    if (rows == 0) return;
    const rows_t = (rows + W4a4.bm - 1) / W4a4.bm;
    const nq = norms orelse 0;
    const nk = if (nq != 0) nq + c.head_dim * 4 else 0;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(w.scale);
    for ([_]u64{ nq, nk, q_out, gate_out, kc, vc, pt }) |v| a.add(v);
    a.add(@as(i64, @intCast(page_bytes)));
    for ([_]usize{ p0, rows, h, hk, w.k }) |v| a.add(int(v));
    a.add(eps);
    a.add(int(chooseBand(rows_t, W4a4.band)));
    a.add(int(@intFromBool(q_fp8)));
    a.add(pos_arr);
    a.add(slot_arr);
    a.add(int(per_slot));
    try w4a4.goDep(q.gemm2_qkvg_full, s, .{ rows_t * (w.n / 128), 1, 1 }, W4a4.threads2, W4a4.smem2, &a, false);
}

pub fn rows2Pre(q: *const W4a4, s: Stream, w: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, alpha: f32, out: u64, rows: usize) !void {
    const k128 = w.k % 128 == 0;
    if (rows <= 16 and k128) {
        try W4a4.productTile(s, q.gemm2_d16, 16, 128, W4a4.smem2_d16n, 64, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 64) {
        try W4a4.productTile(s, q.gemm2_d64, 64, 128, W4a4.smem2_d64n, 64, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 128 and w.n <= 9216 and k128) {
        try W4a4.productTile(s, q.gemm2_d128_n64_ks2, W4a4.bm, W4a4.threads2, W4a4.smem2_d128_n64_ks2, 64, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 128 and w.n <= 9216) {
        try W4a4.productTile(s, q.gemm2_narrow, W4a4.bm, W4a4.threads, W4a4.smem2_narrow, 192, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 192 and (w.n <= 9216 or w.n > 16384) and k128) {
        const n_chunks: usize = @min((w.n + 127) / 128, 24);
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(out);
        for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
        try w4a4.goCl2(q.gemm2_d96, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_d96_pers, &a, true);
    } else if (rows <= 192 and w.n <= 9216) {
        try W4a4.productTile(s, q.gemm2_d192_n192, 192, 512, W4a4.smem2_d192_n192, 192, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 192 and w.n <= 16384) {
        try W4a4.productTile(s, q.gemm2_d64w, 64, W4a4.threads, W4a4.smem2_d64, 128, W4a4.band, codes, sf, inv, w, alpha, null, 0, out, rows, true);
    } else if (rows <= 256 and w.n <= 9216 and k128) {
        const n_chunks: usize = @min((w.n + 127) / 128, 24);
        var a: Args = .{};
        for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
        a.add(alpha);
        a.add(@as(u64, 0));
        a.add(@as(u64, 0));
        a.add(@as(f32, 0));
        a.add(out);
        for ([_]usize{ rows, w.n, w.k, n_chunks }) |v| a.add(int(v));
        try w4a4.goCl2(q.gemm2_ks2_pers_cl, s, 2 * n_chunks, W4a4.threads2, W4a4.smem2_ks2_pers, &a, true);
    } else {
        const b: usize = if (w.k > 8192) 4 else W4a4.band;
        try W4a4.productEx(s, q.gemm2, W4a4.threads2, W4a4.smem2, 128, b, codes, sf, inv, w, alpha, null, 0, out, rows, rows <= 256);
    }
}

pub fn gateUp2Rows(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
    if (rows <= 16 and gate.k % 128 == 0) {
        try W4a4.productTile(s, q.gemm2_swiglu_d16, 16, 128, W4a4.smem2_d16, 64, W4a4.band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
    } else if (rows <= 128) {
        try W4a4.productTile(s, q.gemm2_swiglu_d64, 64, W4a4.threads, W4a4.smem2_d64, 64, W4a4.band, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, true);
    } else {
        const grp: usize = if (rows <= 256) W4a4.band else 16;
        try W4a4.productEx(s, q.gemm2_swiglu, W4a4.threads2, W4a4.smem2, 64, grp, codes, sf, inv, gate, gate.scale, up, up.scale, y, rows, rows <= 256);
    }
}

pub fn gateUp2RowsQ2(q: *const W4a4, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, codes: u64, sf: u64, inv: u64, g_out: f32, codes_out: u64, sf_out: u64, rows: usize) !void {
    const k128 = gate.k % 128 == 0;
    const n_tiles = (gate.n + 63) / 64;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
    a.add(gate.scale);
    a.add(up.codes);
    a.add(up.scales);
    a.add(up.scale);
    a.add(g_out);
    for ([_]u64{ codes_out, sf_out }) |v| a.add(v);
    if (rows > 16 and rows <= 64 and k128) {
        const n_chunks: usize = @min(n_tiles, 48);
        for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
        a.add(q.silu_lut.ptr);
        try w4a4.goDep(q.gemm2_swiglu_d64_q2_pers, s, .{ n_chunks, 1, 1 }, W4a4.threads2, W4a4.smem2_d64_swi_q2, &a, true);
        return;
    } else if (rows > 64 and rows <= 192 and k128) {
        const n_chunks: usize = @min(n_tiles, 24);
        for ([_]usize{ rows, gate.n, gate.k, n_chunks }) |v| a.add(int(v));
        a.add(q.silu_lut.ptr);
        const f = if (rows <= 128) q.gemm2_swiglu_d64_q2_cl else q.gemm2_swiglu_d96_q2;
        const sm: u32 = if (rows <= 128) W4a4.smem2_d64_swi_cl else W4a4.smem2_d96_swi;
        try w4a4.goCl2(f, s, 2 * n_chunks, W4a4.threads2, sm, &a, true);
        return;
    }
    const use_d16 = rows <= 16 and k128;
    const use_d64 = !use_d16 and rows <= 128;
    const bm_t: usize = if (use_d16) 16 else if (use_d64) 64 else W4a4.bm;
    const rows_t = (rows + bm_t - 1) / bm_t;
    const grp: usize = if (rows <= 256) @min(rows_t, W4a4.band) else chooseBand(rows_t, 12);
    for ([_]usize{ rows, gate.n, gate.k, grp }) |v| a.add(int(v));
    const f = if (use_d16) q.gemm2_swiglu_d16_q2 else if (use_d64) q.gemm2_swiglu_d64_q2 else q.gemm2_swiglu_q2;
    const thr: usize = if (use_d16) 128 else if (use_d64) W4a4.threads else W4a4.threads2;
    const sm: u32 = if (use_d16) W4a4.smem2_d16 else if (use_d64) W4a4.smem2_d64 else W4a4.smem2;
    try w4a4.goDep(f, s, .{ rows_t * n_tiles, 1, 1 }, thr, sm, &a, rows <= 256);
}

pub fn gateUp2RowsAmax(q: *const W4a4, d: *const cuda.Driver, s: Stream, gate: cuda.qmmf.Weight, up: cuda.qmmf.Weight, y: u64, row_amax: u64, codes: u64, sf: u64, inv: u64, rows: usize) !void {
    try d.check(d.api.cuMemsetD32Async(row_amax, 0, rows, s.handle), "cuMemsetD32Async");
    const use_d64 = rows <= 128;
    const bm_t: usize = if (use_d64) 64 else W4a4.bm;
    const rows_t = (rows + bm_t - 1) / bm_t;
    const grp: usize = if (rows <= 256) W4a4.band else 16;
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, gate.codes, gate.scales }) |v| a.add(v);
    a.add(gate.scale);
    a.add(up.codes);
    a.add(up.scales);
    a.add(up.scale);
    a.add(y);
    for ([_]usize{ rows, gate.n, gate.k, @min(rows_t, grp) }) |v| a.add(int(v));
    a.add(row_amax);
    const f = if (use_d64) q.gemm2_swiglu_d64_amax else q.gemm2_swiglu_amax;
    try w4a4.goDep(f, s, .{ rows_t * ((gate.n + 63) / 64), 1, 1 }, if (use_d64) W4a4.threads else W4a4.threads2, if (use_d64) W4a4.smem2_d64 else W4a4.smem2, &a, rows <= 256);
}

pub fn addRmsQuant2(q: *const W4a4, s: Stream, x: u64, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    if (width % 64 != 0 or width > 8192) return error.RowShape;
    if (rows == 0) return;
    var a: Args = .{};
    for ([_]u64{ x, r, w, h, y orelse 0 }) |v| a.add(v);
    a.add(int(width));
    a.add(eps);
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(q.add_rms_quant2, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, true);
}

pub fn rmsAddRmsQuant2(q: *const W4a4, s: Stream, o: u64, wb: u64, eps_b: f32, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    if (width % 64 != 0 or width > 8192) return error.RowShape;
    if (rows == 0) return;
    var a: Args = .{};
    a.add(o);
    a.add(wb);
    a.add(eps_b);
    for ([_]u64{ r, w, h, y orelse 0 }) |v| a.add(v);
    a.add(int(width));
    a.add(eps);
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(q.rms_add_rms_quant2, s, .{ rows, 1, 1 }, 256, @intCast(width * 2), &a, true);
}

pub fn rows2PreRmsAddRmsQuant2(
    q: *const W4a4,
    s: Stream,
    w: cuda.qmmf.Weight,
    codes: u64,
    sf: u64,
    inv: u64,
    alpha: f32,
    o: u64,
    wb: u64,
    eps_b: f32,
    r: u64,
    w_next: u64,
    h: u64,
    rows: usize,
    eps_next: f32,
    codes_out: u64,
    scales_out: u64,
    inv_out: u64,
    row_state: u64,
) !void {
    if (w.n % 64 != 0 or w.n > 8192 or rows > 32768) return error.RowShape;
    if (rows == 0) return;
    const rows_t = (rows + W4a4.bm - 1) / W4a4.bm;
    const grp: usize = @min(rows_t, if (w.k > 8192) @as(usize, 4) else 2);
    const max_k: usize = if (q.sm_count < 12) 1 else @min(@as(usize, 24), (2 * q.sm_count - 16) / grp + 1);
    const k_early: usize = @min(max_k, if (w.k > 8192) @as(usize, 3) else 10);
    const k_mid: usize = @min(max_k, if (w.k > 8192) @as(usize, 4) else 12);
    const k_last: usize = @min(max_k, if (w.k > 8192) @as(usize, 20) else 24);
    var a: Args = .{};
    for ([_]u64{ codes, sf, inv, w.codes, w.scales }) |v| a.add(v);
    a.add(alpha);
    a.add(o);
    for ([_]usize{ rows, w.n, w.k, grp }) |v| a.add(int(v));
    a.add(wb);
    a.add(eps_b);
    for ([_]u64{ r, w_next, h }) |v| a.add(v);
    a.add(eps_next);
    for ([_]u64{ codes_out, scales_out, inv_out, row_state }) |v| a.add(v);
    for ([_]usize{ k_early, k_mid, k_last }) |v| a.add(int(v));
    try w4a4.goDep(q.gemm2_rms_add_rms_quant2, s, .{ rows_t * ((w.n + 127) / 128), 1, 1 }, W4a4.threads2, W4a4.smem2, &a, false);
}

pub fn rmsAddRmsQuant2Fsk(q: *const W4a4, s: Stream, o: u64, fsk: W4a4.FskPending, wb: u64, eps_b: f32, r: u64, w: u64, h: u64, y: ?u64, rows: usize, width: usize, eps: f32, codes: u64, sf: u64, inv: u64) !void {
    if (width % 64 != 0 or width > 8192) return error.RowShape;
    if (rows == 0) return;
    var a: Args = .{};
    a.add(o);
    a.add(fsk.partials);
    a.add(fsk.inv);
    a.add(fsk.alpha);
    a.add(int(fsk.z_col));
    a.add(int(fsk.splits));
    a.add(wb);
    a.add(eps_b);
    for ([_]u64{ r, w, h, y orelse 0 }) |v| a.add(v);
    a.add(int(width));
    a.add(eps);
    for ([_]u64{ codes, sf, inv }) |v| a.add(v);
    try w4a4.goDep(q.rms_add_rms_quant2_fsk, s, .{ rows, 1, 1 }, 512, @intCast(width * 2), &a, true);
}
