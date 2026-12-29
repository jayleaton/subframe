//! Rows as NVFP4 (e2m1 codes, an e4m3 scale per 16, an optional fp32 global scale), quantized on the host.
const std = @import("std");

pub const group = 16;
pub const max_code = 6.0; // e2m1's largest magnitude

pub fn e2m1(code: u8) f64 {
    const mags = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const v = mags[code & 7];
    return if ((code & 8) != 0) -v else v;
}

pub fn e4m3(code: u8) f64 {
    const sign: f64 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (code >> 3) & 0x0f;
    const man: u8 = code & 0x07;
    if (exp == 0x0f and man == 0x07) return std.math.nan(f64);
    if (exp == 0) return sign * std.math.ldexp(@as(f64, @floatFromInt(man)), -9);
    const mantissa = 1.0 + @as(f64, @floatFromInt(man)) / 8.0;
    return sign * std.math.ldexp(mantissa, @as(i32, exp) - 7);
}

pub fn e4m3FromF32(x: f32) u8 {
    if (std.math.isNan(x)) return 0x7f;
    const neg: u8 = if (std.math.signbit(x)) 0x80 else 0;
    const a: f64 = @abs(@as(f64, x));
    if (a >= 448.0) return neg | 0x7e;
    var best_code: u8 = 0;
    var best_err: f64 = std.math.inf(f64);
    for (0..0x7f) |c_u| {
        const c: u8 = @intCast(c_u);
        const v = e4m3(c);
        const err = @abs(a - v);
        if (err < best_err or (err == best_err and (c & 1) == 0 and (best_code & 1) == 1)) {
            best_err = err;
            best_code = c;
        }
    }
    return if (best_code == 0) 0 else (neg | best_code);
}

/// The e2m1 code nearest x (ties to the even code), saturating at +-6.
pub fn e2m1Code(x: f64) u8 {
    const mags = [8]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const a = @abs(x);
    if (a >= max_code) return 7 | @as(u8, if (x < 0) 8 else 0);
    var best: u8 = 0;
    for (mags, 0..) |m, i| {
        const d = @abs(a - m);
        const bd = @abs(a - mags[best]);
        if (d < bd or (d == bd and i % 2 == 0 and best % 2 == 1)) best = @intCast(i);
    }
    return best | @as(u8, if (x < 0 and best != 0) 8 else 0);
}

pub const NanRule = enum { reject, zero };
pub const max_scale = 448.0;
pub const Format = struct { global: ?f32 = null, min_scale: f32 = 0, nan: NanRule = .reject };

pub fn quantize(f: Format, x: []const f32, codes: []u8, scales: []u8) error{NaN}!void {
    std.debug.assert(x.len % group == 0 and codes.len == x.len / 2 and scales.len == x.len / group);
    const g: f64 = if (f.global) |v| v else 1;
    const top = max_code * max_scale * g;
    for (0..x.len / group) |b| {
        var v: [group]f64 = undefined;
        for (&v, x[b * group ..][0..group]) |*o, e| {
            if (std.math.isNan(e) and f.nan == .reject) return error.NaN;
            o.* = if (std.math.isNan(e)) 0 else std.math.clamp(@as(f64, e), -top, top);
        }
        var amax: f64 = 0;
        for (v) |e| amax = @max(amax, @abs(e));
        const code = e4m3FromF32(@floatCast(@max(amax / max_code / g, f.min_scale)));
        scales[b] = code;
        const s = e4m3(code) * g;
        for (v, 0..) |e, j| {
            const n = if (s == 0) 0 else e2m1Code(e / s);
            const at = b * group + j;
            if (at % 2 == 0) codes[at / 2] = n else codes[at / 2] |= n << 4;
        }
    }
}

pub fn dequantize(f: Format, codes: []const u8, scales: []const u8, out: []f64) void {
    const g: f64 = if (f.global) |v| v else 1;
    for (out, 0..) |*o, i| {
        const byte = codes[i / 2];
        const n: u8 = if (i % 2 == 0) byte & 0xF else byte >> 4;
        o.* = e2m1(n) * e4m3(scales[i / group]) * g;
    }
}
