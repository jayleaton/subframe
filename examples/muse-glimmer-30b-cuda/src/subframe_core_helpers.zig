//! Helpers for SubFrame Muse-Glimmer Model Core: timing, error buffers, top-K + exact LSE, and greedy tree walk.
const std = @import("std");

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    const sec: u64 = if (ts.sec > 0) @intCast(ts.sec) else 0;
    const nsec: u64 = if (ts.nsec > 0) @intCast(ts.nsec) else 0;
    return sec * 1_000_000_000 + nsec;
}

pub fn copyCstr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    if (dst.len == 0) return;
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
    dst[n] = 0;
}

pub fn setErrBuf(buf: *[256]u8, comptime fmt: []const u8, args: anytype) void {
    const written = std.fmt.bufPrint(buf[0..255], fmt, args) catch buf[0..0];
    buf[written.len] = 0;
}

pub inline fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

pub const TopKResult = struct {
    argmax: u32,
    lse: f32,
};

/// Compute exact full-vocab FP32 log-sum-exp and descending top-K (tie-broken by token_id asc).
pub fn extractTopKAndLse(
    bf16_row: []const u16,
    top_k: usize,
    out_ids: []u32,
    out_logits: []f32,
) !TopKResult {
    const vocab = bf16_row.len;
    if (vocab == 0 or top_k == 0 or top_k > vocab) return error.InvalidTopK;

    // 1. Find max logit & exact argmax (first index on ties) and maintain top-K min-insertion array.
    // For typical top_k <= 64 (check-abi k=4, kl-eval k=64, sampling k=20..64), keeping a sorted
    // top-K buffer with fast threshold skip scans 200K vocab in < 0.15 ms on Neoverse V2.
    var max_val: f32 = -std.math.inf(f32);
    var argmax: u32 = 0;
    var k_len: usize = 0;
    var kth_val: f32 = -std.math.inf(f32);

    for (bf16_row, 0..) |bits, idx| {
        const v = bf16ToF32(bits);
        if (!std.math.isFinite(v)) return error.NonFiniteLogits;
        const tid: u32 = @intCast(idx);
        if (v > max_val) {
            max_val = v;
            argmax = tid;
        }
        if (k_len < top_k or v > kth_val) {
            // Insert into sorted descending (logit desc, tid asc).
            var pos = k_len;
            if (k_len < top_k) {
                k_len += 1;
            } else {
                pos = top_k - 1;
            }
            while (pos > 0) {
                const prev_v = out_logits[pos - 1];
                const prev_id = out_ids[pos - 1];
                if (v > prev_v or (v == prev_v and tid < prev_id)) {
                    out_logits[pos] = prev_v;
                    out_ids[pos] = prev_id;
                    pos -= 1;
                } else break;
            }
            out_logits[pos] = v;
            out_ids[pos] = tid;
            if (k_len == top_k) kth_val = out_logits[top_k - 1];
        }
    }

    // 2. Compute exact FP64 sum(exp(v - max_val)) for rock-solid KL evaluation.
    var sum_exp: f64 = 0.0;
    const max64: f64 = max_val;
    for (bf16_row) |bits| {
        const v: f64 = bf16ToF32(bits);
        sum_exp += @exp(v - max64);
    }
    const lse64: f64 = max64 + @log(sum_exp);
    const lse: f32 = @floatCast(lse64);
    if (!std.math.isFinite(lse)) return error.NonFiniteLogits;
    return .{ .argmax = argmax, .lse = lse };
}

/// Walk a greedy verified draft tree starting from root row 0 (`anchor`).
/// `tokens` has length `n_rows` (`tokens[0] = anchor`, `tokens[1..] = draft nodes`).
/// `parents` has length `n_rows` (`parents[0] = -1`, `parents[r] in 0..r-1`).
/// `picks` has length `n_rows` (target argmax output for each row).
/// Writes kept row indices into `out_keep_path` and emitted tokens into `out_emitted`, returning count `1..=n_rows`.
pub fn walkGreedyTree(
    tokens: []const u32,
    parents: []const i32,
    picks: []const u32,
    out_keep_path: []u32,
    out_emitted: []u32,
) usize {
    const n = tokens.len;
    var cur: usize = 0;
    var len: usize = 0;
    while (len < n) {
        out_keep_path[len] = @intCast(cur);
        const target_tok = picks[cur];
        out_emitted[len] = target_tok;
        len += 1;
        // Find child c of cur whose draft token equals target_tok.
        var next_child: ?usize = null;
        for (cur + 1..n) |c| {
            if (parents[c] == @as(i32, @intCast(cur)) and tokens[c] == target_tok) {
                next_child = c;
                break;
            }
        }
        cur = next_child orelse break;
    }
    return len;
}
