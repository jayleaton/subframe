const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const st = @import("safetensors.zig");

pub const LinearWeight = union(enum) {
    dense_f32: DenseTensor,
    dense_bf16: DenseTensor,
    dense_f16: DenseTensor,
    mlx_affine: MlxAffineTensor,

    pub fn rows(self: LinearWeight) usize {
        return switch (self) {
            .dense_f32, .dense_bf16, .dense_f16 => |d| d.rows,
            .mlx_affine => |q| q.rows,
        };
    }

    pub fn cols(self: LinearWeight) usize {
        return switch (self) {
            .dense_f32, .dense_bf16, .dense_f16 => |d| d.cols,
            .mlx_affine => |q| q.cols,
        };
    }
};

pub const DenseTensor = struct {
    rows: usize,
    cols: usize,
    bytes: []const u8,
};

pub const MlxAffineTensor = struct {
    rows: usize,
    cols: usize,
    bits: u8,
    group_size: u32,
    weight_bytes: []const u8,
    scales_bytes: []const u8,
    scales_dtype: st.DType,
    biases_bytes: []const u8,
    biases_dtype: st.DType,
};

pub const FullAttnWeights = struct {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    o_proj: LinearWeight,
    q_norm: []f32,
    k_norm: []f32,
};

pub const LinearAttnWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    out_proj: LinearWeight,
    conv1d_w: []f32,
    a_log: []f32,
    dt_bias: []f32,
    norm_w: []f32,
};

pub const LayerKindWeights = union(enum) {
    full: FullAttnWeights,
    linear: LinearAttnWeights,
};

pub const LayerWeights = struct {
    input_layernorm: []f32,
    post_attention_layernorm: []f32,
    attn: LayerKindWeights,
    mlp_gate: LinearWeight,
    mlp_up: LinearWeight,
    mlp_down: LinearWeight,
};

pub const MlxQuantKind = enum { none, affine_4bit, affine_8bit, affine_mixed };

pub const ModelWeights = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    store: ?st.ShardStore,
    embed_tokens: LinearWeight,
    lm_head: LinearWeight,
    final_norm: []f32,
    layers: []LayerWeights,
    weight_format: u32,
    weights_bytes: u64,
    is_synthetic: bool,
    mlx_quant: MlxQuantKind,

    pub fn deinit(self: *ModelWeights) void {
        if (self.store) |*s| s.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, cfg: *config.Config, model_dir: []const u8) !ModelWeights {
        var store = try st.ShardStore.openDir(allocator, model_dir);
        errdefer store.deinit();

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        const prefix = detectPrefix(&store) orelse return error.MissingRequiredTensor;

        var has_bf16 = false;
        var has_f16 = false;
        var has_f32 = false;
        var has_mlx_4bit = false;
        var has_mlx_8bit = false;

        const embed_name = try std.fmt.allocPrint(aa, "{s}embed_tokens", .{prefix});
        const embed_w = try resolveLinear(&store, embed_name, cfg.vocab_size, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
        trackFormat(embed_w, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);

        const lm_head_w = blk: {
            if (!cfg.tie_word_embeddings) {
                const candidates: []const []const u8 = if (std.mem.eql(u8, prefix, "language_model.model."))
                    &.{ "language_model.lm_head", "lm_head" }
                else if (std.mem.eql(u8, prefix, "model.language_model."))
                    &.{ "lm_head", "model.language_model.lm_head" }
                else
                    &.{"lm_head"};
                for (candidates) |lm_name| {
                    if (resolveLinear(&store, lm_name, cfg.vocab_size, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size)) |w| {
                        trackFormat(w, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                        break :blk w;
                    } else |_| {}
                }
            }
            break :blk embed_w;
        };

        const final_norm_name = try std.fmt.allocPrint(aa, "{s}norm.weight", .{prefix});
        const final_norm = try loadVecF32(aa, &store, final_norm_name, cfg.hidden_size);

        const layers = try aa.alloc(LayerWeights, cfg.num_layers);
        for (0..cfg.num_layers) |li| {
            const lp = try std.fmt.allocPrint(aa, "{s}layers.{d}", .{ prefix, li });
            const in_ln_name = try std.fmt.allocPrint(aa, "{s}.input_layernorm.weight", .{lp});
            const post_ln_name = try std.fmt.allocPrint(aa, "{s}.post_attention_layernorm.weight", .{lp});

            const mlp_gate_name = try std.fmt.allocPrint(aa, "{s}.mlp.gate_proj", .{lp});
            const mlp_up_name = try std.fmt.allocPrint(aa, "{s}.mlp.up_proj", .{lp});
            const mlp_down_name = try std.fmt.allocPrint(aa, "{s}.mlp.down_proj", .{lp});

            const mlp_gate = try resolveLinear(&store, mlp_gate_name, cfg.intermediate_size, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
            const mlp_up = try resolveLinear(&store, mlp_up_name, cfg.intermediate_size, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
            const mlp_down = try resolveLinear(&store, mlp_down_name, cfg.hidden_size, cfg.intermediate_size, cfg.quant_bits, cfg.quant_group_size);
            trackFormat(mlp_gate, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
            trackFormat(mlp_up, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
            trackFormat(mlp_down, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);

            const attn_w: LayerKindWeights = if (cfg.layer_is_full[li]) blk: {
                const q_out = cfg.attnQProjOut();
                const kv_out = @as(usize, cfg.num_key_value_heads) * @as(usize, cfg.head_dim);
                const attn_dim = @as(usize, cfg.num_attention_heads) * @as(usize, cfg.head_dim);

                const q_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.self_attn.q_proj", .{lp}), q_out, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const k_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.self_attn.k_proj", .{lp}), kv_out, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const v_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.self_attn.v_proj", .{lp}), kv_out, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const o_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.self_attn.o_proj", .{lp}), cfg.hidden_size, attn_dim, cfg.quant_bits, cfg.quant_group_size);
                trackFormat(q_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(k_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(v_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(o_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);

                const q_norm = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.self_attn.q_norm.weight", .{lp}), cfg.head_dim);
                const k_norm = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.self_attn.k_norm.weight", .{lp}), cfg.head_dim);
                break :blk .{ .full = .{
                    .q_proj = q_p,
                    .k_proj = k_p,
                    .v_proj = v_p,
                    .o_proj = o_p,
                    .q_norm = q_norm,
                    .k_norm = k_norm,
                } };
            } else blk: {
                const conv_dim = cfg.linearConvDim();
                const val_dim = cfg.linearValueDim();
                const nv = cfg.linear_num_value_heads;
                const dv = cfg.linear_value_head_dim;
                const kdim = cfg.linear_conv_kernel_dim;

                const qkv_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.linear_attn.in_proj_qkv", .{lp}), conv_dim, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const z_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.linear_attn.in_proj_z", .{lp}), val_dim, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const a_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.linear_attn.in_proj_a", .{lp}), nv, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const b_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.linear_attn.in_proj_b", .{lp}), nv, cfg.hidden_size, cfg.quant_bits, cfg.quant_group_size);
                const o_p = try resolveLinear(&store, try std.fmt.allocPrint(aa, "{s}.linear_attn.out_proj", .{lp}), cfg.hidden_size, val_dim, cfg.quant_bits, cfg.quant_group_size);
                trackFormat(qkv_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(z_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(a_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(b_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);
                trackFormat(o_p, &has_bf16, &has_f16, &has_f32, &has_mlx_4bit, &has_mlx_8bit);

                const conv1d_w = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.linear_attn.conv1d.weight", .{lp}), conv_dim * kdim);
                const a_log = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.linear_attn.A_log", .{lp}), nv);
                const dt_bias = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.linear_attn.dt_bias", .{lp}), nv);
                const norm_w = try loadVecF32(aa, &store, try std.fmt.allocPrint(aa, "{s}.linear_attn.norm.weight", .{lp}), dv);
                break :blk .{ .linear = .{
                    .in_proj_qkv = qkv_p,
                    .in_proj_z = z_p,
                    .in_proj_a = a_p,
                    .in_proj_b = b_p,
                    .out_proj = o_p,
                    .conv1d_w = conv1d_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .norm_w = norm_w,
                } };
            };

            layers[li] = .{
                .input_layernorm = try loadVecF32(aa, &store, in_ln_name, cfg.hidden_size),
                .post_attention_layernorm = try loadVecF32(aa, &store, post_ln_name, cfg.hidden_size),
                .attn = attn_w,
                .mlp_gate = mlp_gate,
                .mlp_up = mlp_up,
                .mlp_down = mlp_down,
            };
        }

        const mlx_quant: MlxQuantKind = if (has_mlx_4bit and has_mlx_8bit)
            .affine_mixed
        else if (has_mlx_4bit)
            .affine_4bit
        else if (has_mlx_8bit)
            .affine_8bit
        else
            .none;
        const has_mlx = mlx_quant != .none;

        // If MLX quantized tensors were detected, ensure norm_weight_shift is disabled.
        if (has_mlx) cfg.norm_weight_shift = false;

        const weight_fmt: u32 = if (has_mlx)
            abi.SF_FMT_CUSTOM
        else if (has_bf16 and !has_f16 and !has_f32)
            abi.SF_FMT_BF16
        else if (has_f16 and !has_bf16 and !has_f32)
            abi.SF_FMT_FP16
        else
            abi.SF_FMT_MIXED;

        const total = store.total_bytes;
        return .{
            .allocator = allocator,
            .arena = arena,
            .store = store,
            .embed_tokens = embed_w,
            .lm_head = lm_head_w,
            .final_norm = final_norm,
            .layers = layers,
            .weight_format = weight_fmt,
            .weights_bytes = total,
            .is_synthetic = false,
            .mlx_quant = mlx_quant,
        };
    }

    pub fn initSynthetic(allocator: std.mem.Allocator, cfg: *const config.Config) !ModelWeights {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const aa = arena.allocator();

        var rng: SplitMix64 = .{ .state = 0x5157_454E_3335_3242 };
        var bytes_total: u64 = 0;

        const embed_w = try allocSyntheticLinear(aa, &rng, cfg.vocab_size, cfg.hidden_size, &bytes_total);
        const final_norm = try allocOnes(aa, cfg.hidden_size, &bytes_total);
        const layers = try aa.alloc(LayerWeights, cfg.num_layers);

        for (0..cfg.num_layers) |li| {
            const in_ln = try allocOnes(aa, cfg.hidden_size, &bytes_total);
            const post_ln = try allocOnes(aa, cfg.hidden_size, &bytes_total);
            const mlp_gate = try allocSyntheticLinear(aa, &rng, cfg.intermediate_size, cfg.hidden_size, &bytes_total);
            const mlp_up = try allocSyntheticLinear(aa, &rng, cfg.intermediate_size, cfg.hidden_size, &bytes_total);
            const mlp_down = try allocSyntheticLinear(aa, &rng, cfg.hidden_size, cfg.intermediate_size, &bytes_total);

            const attn_w: LayerKindWeights = if (cfg.layer_is_full[li]) .{ .full = .{
                .q_proj = try allocSyntheticLinear(aa, &rng, cfg.attnQProjOut(), cfg.hidden_size, &bytes_total),
                .k_proj = try allocSyntheticLinear(aa, &rng, @as(usize, cfg.num_key_value_heads) * cfg.head_dim, cfg.hidden_size, &bytes_total),
                .v_proj = try allocSyntheticLinear(aa, &rng, @as(usize, cfg.num_key_value_heads) * cfg.head_dim, cfg.hidden_size, &bytes_total),
                .o_proj = try allocSyntheticLinear(aa, &rng, cfg.hidden_size, @as(usize, cfg.num_attention_heads) * cfg.head_dim, &bytes_total),
                .q_norm = try allocOnes(aa, cfg.head_dim, &bytes_total),
                .k_norm = try allocOnes(aa, cfg.head_dim, &bytes_total),
            } } else blk: {
                const conv_dim = cfg.linearConvDim();
                const val_dim = cfg.linearValueDim();
                const nv = cfg.linear_num_value_heads;
                const dv = cfg.linear_value_head_dim;
                const conv_w = try allocSyntheticVec(aa, &rng, conv_dim * cfg.linear_conv_kernel_dim, 0.25, &bytes_total);
                const a_log = try allocSyntheticVec(aa, &rng, nv, 0.2, &bytes_total);
                const dt_bias = try allocSyntheticVec(aa, &rng, nv, 0.1, &bytes_total);
                const norm_w = try allocOnes(aa, dv, &bytes_total);
                break :blk .{ .linear = .{
                    .in_proj_qkv = try allocSyntheticLinear(aa, &rng, conv_dim, cfg.hidden_size, &bytes_total),
                    .in_proj_z = try allocSyntheticLinear(aa, &rng, val_dim, cfg.hidden_size, &bytes_total),
                    .in_proj_a = try allocSyntheticLinear(aa, &rng, nv, cfg.hidden_size, &bytes_total),
                    .in_proj_b = try allocSyntheticLinear(aa, &rng, nv, cfg.hidden_size, &bytes_total),
                    .out_proj = try allocSyntheticLinear(aa, &rng, cfg.hidden_size, val_dim, &bytes_total),
                    .conv1d_w = conv_w,
                    .a_log = a_log,
                    .dt_bias = dt_bias,
                    .norm_w = norm_w,
                } };
            };

            layers[li] = .{
                .input_layernorm = in_ln,
                .post_attention_layernorm = post_ln,
                .attn = attn_w,
                .mlp_gate = mlp_gate,
                .mlp_up = mlp_up,
                .mlp_down = mlp_down,
            };
        }

        return .{
            .allocator = allocator,
            .arena = arena,
            .store = null,
            .embed_tokens = embed_w,
            .lm_head = embed_w,
            .final_norm = final_norm,
            .layers = layers,
            .weight_format = abi.SF_FMT_CUSTOM,
            .weights_bytes = bytes_total,
            .is_synthetic = true,
            .mlx_quant = .none,
        };
    }
};

pub fn detectPrefix(store: *const st.ShardStore) ?[]const u8 {
    if (store.get("language_model.model.embed_tokens.weight") != null) return "language_model.model.";
    if (store.get("model.language_model.embed_tokens.weight") != null) return "model.language_model.";
    if (store.get("model.embed_tokens.weight") != null) return "model.";
    return null;
}

pub fn resolveLinear(
    store: *const st.ShardStore,
    base: []const u8,
    rows: usize,
    cols: usize,
    cfg_bits: u8,
    cfg_group: u32,
) !LinearWeight {
    var w_buf: [256]u8 = undefined;
    var s_buf: [256]u8 = undefined;
    var b_buf: [256]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&w_buf, "{s}.weight", .{base});
    const w = store.get(w_name) orelse return error.MissingRequiredTensor;

    const s_name = try std.fmt.bufPrint(&s_buf, "{s}.scales", .{base});
    const b_name = try std.fmt.bufPrint(&b_buf, "{s}.biases", .{base});
    if (store.get(s_name)) |scales| {
        const biases = store.get(b_name) orelse return error.InvalidTensorShape;
        if (w.dtype != .u32 or w.rank != 2 or scales.rank != 2 or biases.rank != 2) {
            return error.InvalidTensorShape;
        }
        if ((scales.dtype != .bf16 and scales.dtype != .f16 and scales.dtype != .f32) or
            (biases.dtype != .bf16 and biases.dtype != .f16 and biases.dtype != .f32))
        {
            return error.UnsupportedDType;
        }
        if (w.shape[0] != rows or scales.shape[0] != rows or biases.shape[0] != rows) {
            return error.InvalidTensorShape;
        }
        if (scales.shape[1] != biases.shape[1] or scales.shape[1] == 0) return error.InvalidTensorShape;
        const groups = scales.shape[1];
        if (cols == 0 or cols % groups != 0) return error.InvalidTensorShape;
        const group_size_usize = cols / groups;
        if (group_size_usize == 0 or group_size_usize > std.math.maxInt(u32)) return error.InvalidTensorShape;
        const group_size: u32 = @intCast(group_size_usize);
        if (cfg_group != 0 and group_size != cfg_group) return error.InvalidTensorShape;

        const words = w.shape[1];
        const packed_bits = std.math.mul(usize, words, 32) catch return error.InvalidTensorShape;
        if (packed_bits % cols != 0) return error.InvalidTensorShape;
        const bits_usize = packed_bits / cols;
        if (bits_usize != 4 and bits_usize != 8) return error.UnsupportedQuantBits;
        const bits: u8 = @intCast(bits_usize);
        if (cfg_bits != 0 and bits != cfg_bits) return error.InvalidTensorShape;
        const vals_per_word: u32 = 32 / @as(u32, bits);
        if (group_size % vals_per_word != 0) return error.InvalidTensorShape;

        return .{ .mlx_affine = .{
            .rows = rows,
            .cols = cols,
            .bits = bits,
            .group_size = group_size,
            .weight_bytes = w.bytes,
            .scales_bytes = scales.bytes,
            .scales_dtype = scales.dtype,
            .biases_bytes = biases.bytes,
            .biases_dtype = biases.dtype,
        } };
    }

    if (w.rank != 2 or w.shape[0] != rows or w.shape[1] != cols) return error.InvalidTensorShape;
    const dense: DenseTensor = .{ .rows = rows, .cols = cols, .bytes = w.bytes };
    return switch (w.dtype) {
        .f32 => .{ .dense_f32 = dense },
        .bf16 => .{ .dense_bf16 = dense },
        .f16 => .{ .dense_f16 = dense },
        else => error.UnsupportedDType,
    };
}

fn loadVecF32(
    aa: std.mem.Allocator,
    store: *const st.ShardStore,
    name: []const u8,
    expected_elems: usize,
) ![]f32 {
    const tv = store.get(name) orelse return error.MissingRequiredTensor;
    if (tv.elemCount() != expected_elems) return error.InvalidTensorShape;
    const out = try aa.alloc(f32, expected_elems);
    switch (tv.dtype) {
        .f32 => {
            for (0..expected_elems) |i| {
                const raw = std.mem.readInt(u32, tv.bytes[i * 4 ..][0..4], .little);
                out[i] = @bitCast(raw);
            }
        },
        .bf16 => {
            for (0..expected_elems) |i| {
                const raw = std.mem.readInt(u16, tv.bytes[i * 2 ..][0..2], .little);
                out[i] = bf16ToF32(raw);
            }
        },
        .f16 => {
            for (0..expected_elems) |i| {
                const raw = std.mem.readInt(u16, tv.bytes[i * 2 ..][0..2], .little);
                out[i] = f16ToF32(raw);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn trackFormat(
    w: LinearWeight,
    has_bf16: *bool,
    has_f16: *bool,
    has_f32: *bool,
    has_mlx_4bit: *bool,
    has_mlx_8bit: *bool,
) void {
    switch (w) {
        .dense_bf16 => has_bf16.* = true,
        .dense_f16 => has_f16.* = true,
        .dense_f32 => has_f32.* = true,
        .mlx_affine => |q| {
            if (q.bits == 4) {
                has_mlx_4bit.* = true;
            } else if (q.bits == 8) {
                has_mlx_8bit.* = true;
            }
        },
    }
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    return @truncate(rounded >> 16);
}

pub inline fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

const SplitMix64 = struct {
    state: u64,

    fn nextU64(self: *SplitMix64) u64 {
        self.state +%= 0x9e3779b97f4a7c15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
        z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
        return z ^ (z >> 31);
    }

    fn nextSignedUnit(self: *SplitMix64) f32 {
        const u = self.nextU64() >> 40; // 24 bits
        const f = @as(f32, @floatFromInt(u)) / 8388608.0; // [0, 2)
        return f - 1.0; // [-1, 1)
    }
};

fn allocOnes(aa: std.mem.Allocator, len: usize, bytes_total: *u64) ![]f32 {
    const buf = try aa.alloc(f32, len);
    @memset(buf, 1.0);
    bytes_total.* += len * @sizeOf(f32);
    return buf;
}

fn allocSyntheticVec(aa: std.mem.Allocator, rng: *SplitMix64, len: usize, scale: f32, bytes_total: *u64) ![]f32 {
    const buf = try aa.alloc(f32, len);
    for (buf) |*v| v.* = rng.nextSignedUnit() * scale;
    bytes_total.* += len * @sizeOf(f32);
    return buf;
}

fn allocSyntheticLinear(
    aa: std.mem.Allocator,
    rng: *SplitMix64,
    rows: usize,
    cols: usize,
    bytes_total: *u64,
) !LinearWeight {
    const count = rows * cols;
    const buf = try aa.alloc(f32, count);
    const scale: f32 = 0.5 / @sqrt(@as(f32, @floatFromInt(cols)));
    for (buf) |*v| v.* = rng.nextSignedUnit() * scale;
    const raw_bytes = std.mem.sliceAsBytes(buf);
    bytes_total.* += raw_bytes.len;
    return .{ .dense_f32 = .{ .rows = rows, .cols = cols, .bytes = raw_bytes } };
}
