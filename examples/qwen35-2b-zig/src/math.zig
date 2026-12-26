const std = @import("std");
const config = @import("config.zig");
const weights = @import("weights.zig");
const st = @import("safetensors.zig");

pub const Scratch = struct {
    allocator: std.mem.Allocator,
    x: []f32,
    normed: []f32,
    q_buf: []f32,
    k_buf: []f32,
    v_buf: []f32,
    attn_out: []f32,
    proj_out: []f32,
    qkv_buf: []f32,
    z_buf: []f32,
    a_buf: []f32,
    b_buf: []f32,
    gdn_out: []f32,
    gdn_q_head: []f32,
    gdn_k_head: []f32,
    gdn_y_head: []f32,
    mlp_gate: []f32,
    mlp_up: []f32,
    logits: []f32,
    total_bytes: u64,

    pub fn init(allocator: std.mem.Allocator, cfg: *const config.Config) !Scratch {
        const h: usize = cfg.hidden_size;
        const inter: usize = cfg.intermediate_size;
        const q_out = cfg.attnQProjOut();
        const kv_out = @as(usize, cfg.num_key_value_heads) * @as(usize, cfg.head_dim);
        const attn_dim = @as(usize, cfg.num_attention_heads) * @as(usize, cfg.head_dim);
        const conv_dim = cfg.linearConvDim();
        const val_dim = cfg.linearValueDim();
        const nv: usize = cfg.linear_num_value_heads;
        const dk: usize = cfg.linear_key_head_dim;
        const dv: usize = cfg.linear_value_head_dim;
        const vocab: usize = cfg.vocab_size;

        const x = try allocator.alloc(f32, h);
        errdefer allocator.free(x);
        const normed = try allocator.alloc(f32, h);
        errdefer allocator.free(normed);
        const q_buf = try allocator.alloc(f32, q_out);
        errdefer allocator.free(q_buf);
        const k_buf = try allocator.alloc(f32, kv_out);
        errdefer allocator.free(k_buf);
        const v_buf = try allocator.alloc(f32, kv_out);
        errdefer allocator.free(v_buf);
        const attn_out = try allocator.alloc(f32, attn_dim);
        errdefer allocator.free(attn_out);
        const proj_out = try allocator.alloc(f32, h);
        errdefer allocator.free(proj_out);
        const qkv_buf = try allocator.alloc(f32, conv_dim);
        errdefer allocator.free(qkv_buf);
        const z_buf = try allocator.alloc(f32, val_dim);
        errdefer allocator.free(z_buf);
        const a_buf = try allocator.alloc(f32, nv);
        errdefer allocator.free(a_buf);
        const b_buf = try allocator.alloc(f32, nv);
        errdefer allocator.free(b_buf);
        const gdn_out = try allocator.alloc(f32, val_dim);
        errdefer allocator.free(gdn_out);
        const gdn_q_head = try allocator.alloc(f32, dk);
        errdefer allocator.free(gdn_q_head);
        const gdn_k_head = try allocator.alloc(f32, dk);
        errdefer allocator.free(gdn_k_head);
        const gdn_y_head = try allocator.alloc(f32, dv);
        errdefer allocator.free(gdn_y_head);
        const mlp_gate = try allocator.alloc(f32, inter);
        errdefer allocator.free(mlp_gate);
        const mlp_up = try allocator.alloc(f32, inter);
        errdefer allocator.free(mlp_up);
        const logits = try allocator.alloc(f32, vocab);
        errdefer allocator.free(logits);

        const total_elems = h * 3 + q_out + kv_out * 2 + attn_dim + conv_dim +
            val_dim * 2 + nv * 2 + dk * 2 + dv + inter * 2 + vocab;

        return .{
            .allocator = allocator,
            .x = x,
            .normed = normed,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .attn_out = attn_out,
            .proj_out = proj_out,
            .qkv_buf = qkv_buf,
            .z_buf = z_buf,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .gdn_out = gdn_out,
            .gdn_q_head = gdn_q_head,
            .gdn_k_head = gdn_k_head,
            .gdn_y_head = gdn_y_head,
            .mlp_gate = mlp_gate,
            .mlp_up = mlp_up,
            .logits = logits,
            .total_bytes = @as(u64, total_elems) * @sizeOf(f32),
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.allocator.free(self.x);
        self.allocator.free(self.normed);
        self.allocator.free(self.q_buf);
        self.allocator.free(self.k_buf);
        self.allocator.free(self.v_buf);
        self.allocator.free(self.attn_out);
        self.allocator.free(self.proj_out);
        self.allocator.free(self.qkv_buf);
        self.allocator.free(self.z_buf);
        self.allocator.free(self.a_buf);
        self.allocator.free(self.b_buf);
        self.allocator.free(self.gdn_out);
        self.allocator.free(self.gdn_q_head);
        self.allocator.free(self.gdn_k_head);
        self.allocator.free(self.gdn_y_head);
        self.allocator.free(self.mlp_gate);
        self.allocator.free(self.mlp_up);
        self.allocator.free(self.logits);
        self.* = undefined;
    }
};

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

pub inline fn softplus(x: f32) f32 {
    if (x > 20.0) return x;
    return @log(1.0 + @exp(x));
}

inline fn readScalar(bytes: []const u8, dtype: st.DType, idx: usize) f32 {
    return switch (dtype) {
        .bf16 => weights.bf16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
        .f16 => weights.f16ToF32(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)),
        .f32 => @bitCast(std.mem.readInt(u32, bytes[idx * 4 ..][0..4], .little)),
        else => 0.0,
    };
}

pub fn rmsNorm(x: []const f32, w: []const f32, eps: f32, shift_one: bool, out: []f32) void {
    var ss: f32 = 0.0;
    for (x) |v| ss += v * v;
    const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(x.len)) + eps);
    if (shift_one) {
        for (out, x, w) |*o, xv, wv| o.* = (xv * inv) * (1.0 + wv);
    } else {
        for (out, x, w) |*o, xv, wv| o.* = (xv * inv) * wv;
    }
}

pub fn applyPartialRope(vec: []f32, pos: u32, rotary_dim: u32, theta: f32) void {
    const half: usize = rotary_dim / 2;
    const pos_f: f64 = @floatFromInt(pos);
    const rdim_f: f64 = @floatFromInt(rotary_dim);
    const theta_f: f64 = @floatCast(theta);
    for (0..half) |i| {
        const exp_arg = @as(f64, @floatFromInt(2 * i)) / rdim_f;
        const freq = 1.0 / std.math.pow(f64, theta_f, exp_arg);
        const ang = pos_f * freq;
        const c: f32 = @floatCast(@cos(ang));
        const s: f32 = @floatCast(@sin(ang));
        const x0 = vec[i];
        const x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

pub fn embedLookup(w: weights.LinearWeight, token_id: u32, out: []f32) void {
    const row: usize = if (token_id < w.rows()) token_id else 0;
    const cols = w.cols();
    switch (w) {
        .dense_f32 => |d| {
            const base = row * cols * 4;
            for (0..cols) |c| {
                out[c] = @bitCast(std.mem.readInt(u32, d.bytes[base + c * 4 ..][0..4], .little));
            }
        },
        .dense_bf16 => |d| {
            const base = row * cols * 2;
            for (0..cols) |c| {
                out[c] = weights.bf16ToF32(std.mem.readInt(u16, d.bytes[base + c * 2 ..][0..2], .little));
            }
        },
        .dense_f16 => |d| {
            const base = row * cols * 2;
            for (0..cols) |c| {
                out[c] = weights.f16ToF32(std.mem.readInt(u16, d.bytes[base + c * 2 ..][0..2], .little));
            }
        },
        .mlx_affine => |q| {
            const gsize: usize = q.group_size;
            const groups = cols / gsize;
            const elems_per_word: usize = 32 / @as(usize, q.bits);
            const words_per_row = cols / elems_per_word;
            const mask: u32 = (@as(u32, 1) << @intCast(q.bits)) - 1;
            const row_w_byte = row * words_per_row * 4;
            const row_g_idx = row * groups;

            var col: usize = 0;
            for (0..groups) |g| {
                const scale = readScalar(q.scales_bytes, q.scales_dtype, row_g_idx + g);
                const bias = readScalar(q.biases_bytes, q.biases_dtype, row_g_idx + g);
                const w_per_g = gsize / elems_per_word;
                const g_word_base = g * w_per_g;
                for (0..w_per_g) |wi| {
                    var word = std.mem.readInt(u32, q.weight_bytes[row_w_byte + (g_word_base + wi) * 4 ..][0..4], .little);
                    for (0..elems_per_word) |_| {
                        const qv: f32 = @floatFromInt(word & mask);
                        out[col] = scale * qv + bias;
                        col += 1;
                        word >>= @intCast(q.bits);
                    }
                }
            }
        },
    }
}

pub fn matvec(w: weights.LinearWeight, x: []const f32, out: []f32) void {
    switch (w) {
        .dense_f32 => |d| {
            const rows = d.rows;
            const cols = d.cols;
            if (@intFromPtr(d.bytes.ptr) % @alignOf(f32) == 0) {
                const wf: [*]const f32 = @ptrCast(@alignCast(d.bytes.ptr));
                for (0..rows) |r| {
                    const wr = wf[r * cols .. (r + 1) * cols];
                    var acc: f32 = 0.0;
                    var c: usize = 0;
                    while (c + 8 <= cols) : (c += 8) {
                        const xv: @Vector(8, f32) = x[c..][0..8].*;
                        const wv: @Vector(8, f32) = wr[c..][0..8].*;
                        acc += @reduce(.Add, xv * wv);
                    }
                    while (c < cols) : (c += 1) acc += x[c] * wr[c];
                    out[r] = acc;
                }
            } else {
                for (0..rows) |r| {
                    const base = r * cols * 4;
                    var acc: f32 = 0.0;
                    for (0..cols) |c| {
                        const wv: f32 = @bitCast(std.mem.readInt(u32, d.bytes[base + c * 4 ..][0..4], .little));
                        acc += x[c] * wv;
                    }
                    out[r] = acc;
                }
            }
        },
        .dense_bf16 => |d| {
            const rows = d.rows;
            const cols = d.cols;
            for (0..rows) |r| {
                const base = r * cols * 2;
                var acc: f32 = 0.0;
                for (0..cols) |c| {
                    const raw = std.mem.readInt(u16, d.bytes[base + c * 2 ..][0..2], .little);
                    acc += x[c] * weights.bf16ToF32(raw);
                }
                out[r] = acc;
            }
        },
        .dense_f16 => |d| {
            const rows = d.rows;
            const cols = d.cols;
            for (0..rows) |r| {
                const base = r * cols * 2;
                var acc: f32 = 0.0;
                for (0..cols) |c| {
                    const raw = std.mem.readInt(u16, d.bytes[base + c * 2 ..][0..2], .little);
                    acc += x[c] * weights.f16ToF32(raw);
                }
                out[r] = acc;
            }
        },
        .mlx_affine => |q| matvecMlxAffine(q, x, out),
    }
}

fn matvecMlxAffine(q: weights.MlxAffineTensor, x: []const f32, out: []f32) void {
    const rows = q.rows;
    const cols = q.cols;
    const gsize: usize = q.group_size;
    const groups = cols / gsize;

    if (q.bits == 4) {
        const words_per_row = cols / 8;
        const words_per_group = gsize / 8;
        for (0..rows) |r| {
            const row_w_byte = r * words_per_row * 4;
            const row_g_idx = r * groups;
            var acc: f32 = 0.0;
            for (0..groups) |g| {
                const scale = readScalar(q.scales_bytes, q.scales_dtype, row_g_idx + g);
                const bias = readScalar(q.biases_bytes, q.biases_dtype, row_g_idx + g);
                const x_off = g * gsize;
                const w_base = row_w_byte + g * words_per_group * 4;
                var dot_q: f32 = 0.0;
                var sum_x: f32 = 0.0;
                for (0..words_per_group) |wi| {
                    const word = std.mem.readInt(u32, q.weight_bytes[w_base + wi * 4 ..][0..4], .little);
                    const xb = x[x_off + wi * 8 ..][0..8];
                    const qv: @Vector(8, f32) = .{
                        @floatFromInt((word >> 0) & 0xF),
                        @floatFromInt((word >> 4) & 0xF),
                        @floatFromInt((word >> 8) & 0xF),
                        @floatFromInt((word >> 12) & 0xF),
                        @floatFromInt((word >> 16) & 0xF),
                        @floatFromInt((word >> 20) & 0xF),
                        @floatFromInt((word >> 24) & 0xF),
                        @floatFromInt((word >> 28) & 0xF),
                    };
                    const xv: @Vector(8, f32) = xb.*;
                    dot_q += @reduce(.Add, qv * xv);
                    sum_x += @reduce(.Add, xv);
                }
                acc += scale * dot_q + bias * sum_x;
            }
            out[r] = acc;
        }
    } else {
        const words_per_row = cols / 4;
        const words_per_group = gsize / 4;
        for (0..rows) |r| {
            const row_w_byte = r * words_per_row * 4;
            const row_g_idx = r * groups;
            var acc: f32 = 0.0;
            for (0..groups) |g| {
                const scale = readScalar(q.scales_bytes, q.scales_dtype, row_g_idx + g);
                const bias = readScalar(q.biases_bytes, q.biases_dtype, row_g_idx + g);
                const x_off = g * gsize;
                const w_base = row_w_byte + g * words_per_group * 4;
                var dot_q: f32 = 0.0;
                var sum_x: f32 = 0.0;
                for (0..words_per_group) |wi| {
                    const word = std.mem.readInt(u32, q.weight_bytes[w_base + wi * 4 ..][0..4], .little);
                    const xb = x[x_off + wi * 4 ..][0..4];
                    const qv: @Vector(4, f32) = .{
                        @floatFromInt((word >> 0) & 0xFF),
                        @floatFromInt((word >> 8) & 0xFF),
                        @floatFromInt((word >> 16) & 0xFF),
                        @floatFromInt((word >> 24) & 0xFF),
                    };
                    const xv: @Vector(4, f32) = xb.*;
                    dot_q += @reduce(.Add, qv * xv);
                    sum_x += @reduce(.Add, xv);
                }
                acc += scale * dot_q + bias * sum_x;
            }
            out[r] = acc;
        }
    }
}
