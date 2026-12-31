//! Quantized linear projections (NVFP4 and BF16) behind one call for the Muse-Glimmer CUDA core.
const std = @import("std");
const stream_ = @import("stream.zig");
const qmmf = @import("qmmf.zig");
const nvfp4 = @import("nvfp4.zig");

const Stream = stream_.Stream;

pub const Affine4 = struct {
    w: u64,
    s: u64,
    b: u64,
    n: usize,
    k: usize,
    npad: usize,
};

pub const Weight = union(enum) {
    nvfp4: qmmf.Weight,
    bf16: qmmf.Weight,
    fp8g: qmmf.Weight,
    fp8: qmmf.Weight,
    mxfp8: qmmf.Weight,
    affine4: Affine4,

    pub fn outputs(w: Weight) usize {
        return switch (w) {
            .nvfp4, .bf16, .fp8g, .fp8, .mxfp8 => |q| q.n,
            .affine4 => |q| q.n,
        };
    }

    pub fn inputs(w: Weight) usize {
        return switch (w) {
            .nvfp4, .bf16, .fp8g, .fp8, .mxfp8 => |q| q.k,
            .affine4 => |q| q.k,
        };
    }
};

pub const Rows = struct { x: u64, ldx: usize = 0, sums: u64 = 0, part: u64 = 0 };

pub const Linear = struct {
    lane: ?*const qmmf.Lane = null,
    nvfp4_prompt: ?*const nvfp4.Prompt = null,

    pub fn decode(l: Linear, s: Stream, w: Weight, in: Rows, out: u64, rows: usize) !void {
        return switch (w) {
            .nvfp4 => |q| l.onLane(s, q, .fp4, in, out, rows),
            .bf16 => |q| l.onLane(s, q, .bf16, in, out, rows),
            .fp8g => |q| l.onLane(s, q, .fp8g, in, out, rows),
            .fp8 => |q| l.onLane(s, q, .fp8, in, out, rows),
            .mxfp8 => |q| l.onLane(s, q, .mxfp8, in, out, rows),
            .affine4 => error.FormatNotLoaded,
        };
    }

    pub fn decodeMany(l: Linear, s: Stream, ws: []const Weight, in: Rows, outs: []const u64, rows: usize) !void {
        if (ws.len != outs.len) return error.InvalidShape;
        if (ws.len == 0 or rows == 0) return;
        for (ws, outs) |w, out| try l.decode(s, w, in, out, rows);
    }

    pub fn prompt(l: Linear, s: Stream, w: Weight, in: Rows, out: u64, rows: usize) !void {
        return switch (w) {
            .nvfp4 => |q| l.onPrompt(s, q, .fp4, in, out, rows),
            .bf16 => |q| l.onLane(s, q, .bf16, in, out, rows),
            .fp8g => |q| l.onLane(s, q, .fp8g, in, out, rows),
            .fp8 => |q| l.onLane(s, q, .fp8, in, out, rows),
            .mxfp8 => |q| l.onLane(s, q, .mxfp8, in, out, rows),
            .affine4 => error.FormatNotLoaded,
        };
    }

    fn onPrompt(l: Linear, s: Stream, q: qmmf.Weight, mode: qmmf.Mode, in: Rows, out: u64, rows: usize) !void {
        const p = l.nvfp4_prompt orelse return error.FormatNotLoaded;
        if (q.mode != mode) return error.FormatMismatch;
        return p.matmulOut(s, in.x, if (in.ldx == 0) q.k else in.ldx, rows, q, out, .bf16);
    }

    fn onLane(l: Linear, s: Stream, q: qmmf.Weight, mode: qmmf.Mode, in: Rows, out: u64, rows: usize) !void {
        const lane = l.lane orelse return error.FormatNotLoaded;
        if (q.mode != mode) return error.FormatMismatch;
        return lane.matmulOut(s, in.x, if (in.ldx == 0) q.k else in.ldx, rows, q, out, .bf16, in.part);
    }
};
