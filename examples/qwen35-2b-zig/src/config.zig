const std = @import("std");

pub const MAX_LAYERS: usize = 64;

pub const Config = struct {
    num_layers: u32,
    hidden_size: u32,
    intermediate_size: u32,
    vocab_size: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    linear_num_key_heads: u32,
    linear_num_value_heads: u32,
    linear_key_head_dim: u32,
    linear_value_head_dim: u32,
    linear_conv_kernel_dim: u32,
    max_position_embeddings: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    attn_output_gate: bool,
    tie_word_embeddings: bool,
    quant_bits: u8,
    quant_group_size: u32,
    norm_weight_shift: bool,
    layer_is_full: [MAX_LAYERS]bool,

    pub fn qwen35_2bDefaults() Config {
        var cfg: Config = .{
            .num_layers = 24,
            .hidden_size = 2048,
            .intermediate_size = 6144,
            .vocab_size = 248_320,
            .num_attention_heads = 8,
            .num_key_value_heads = 2,
            .head_dim = 256,
            .rotary_dim = 64,
            .linear_num_key_heads = 16,
            .linear_num_value_heads = 16,
            .linear_key_head_dim = 128,
            .linear_value_head_dim = 128,
            .linear_conv_kernel_dim = 4,
            .max_position_embeddings = 262_144,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .attn_output_gate = true,
            .tie_word_embeddings = true,
            .quant_bits = 0,
            .quant_group_size = 64,
            .norm_weight_shift = true,
            .layer_is_full = @splat(false),
        };
        for (0..cfg.num_layers) |i| {
            cfg.layer_is_full[i] = ((i + 1) % 4) == 0;
        }
        return cfg;
    }

    pub fn syntheticSmokeDefaults() Config {
        var cfg: Config = .{
            .num_layers = 4,
            .hidden_size = 64,
            .intermediate_size = 128,
            .vocab_size = 4096,
            .num_attention_heads = 4,
            .num_key_value_heads = 2,
            .head_dim = 16,
            .rotary_dim = 4,
            .linear_num_key_heads = 4,
            .linear_num_value_heads = 4,
            .linear_key_head_dim = 16,
            .linear_value_head_dim = 16,
            .linear_conv_kernel_dim = 4,
            .max_position_embeddings = 4096,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10_000_000.0,
            .attn_output_gate = true,
            .tie_word_embeddings = true,
            .quant_bits = 0,
            .quant_group_size = 64,
            .norm_weight_shift = false,
            .layer_is_full = @splat(false),
        };
        cfg.layer_is_full[3] = true;
        return cfg;
    }

    pub fn numFullLayers(self: *const Config) u32 {
        var n: u32 = 0;
        for (0..self.num_layers) |i| {
            if (self.layer_is_full[i]) n += 1;
        }
        return n;
    }

    pub fn numLinearLayers(self: *const Config) u32 {
        return self.num_layers - self.numFullLayers();
    }

    pub fn fullLayerIndex(self: *const Config, layer: usize) u32 {
        var idx: u32 = 0;
        for (0..layer) |i| {
            if (self.layer_is_full[i]) idx += 1;
        }
        return idx;
    }

    pub fn linearLayerIndex(self: *const Config, layer: usize) u32 {
        var idx: u32 = 0;
        for (0..layer) |i| {
            if (!self.layer_is_full[i]) idx += 1;
        }
        return idx;
    }

    pub fn linearKeyDim(self: *const Config) usize {
        return @as(usize, self.linear_num_key_heads) * @as(usize, self.linear_key_head_dim);
    }

    pub fn linearValueDim(self: *const Config) usize {
        return @as(usize, self.linear_num_value_heads) * @as(usize, self.linear_value_head_dim);
    }

    pub fn linearConvDim(self: *const Config) usize {
        return 2 * self.linearKeyDim() + self.linearValueDim();
    }

    pub fn attnQProjOut(self: *const Config) usize {
        const base = @as(usize, self.num_attention_heads) * @as(usize, self.head_dim);
        return if (self.attn_output_gate) base * 2 else base;
    }

    pub fn validate(self: *const Config) !void {
        if (self.num_layers == 0 or self.num_layers > MAX_LAYERS) return error.InvalidConfig;
        if (self.hidden_size == 0 or self.intermediate_size == 0 or self.vocab_size == 0) return error.InvalidConfig;
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or self.head_dim == 0) return error.InvalidConfig;
        if (self.num_attention_heads % self.num_key_value_heads != 0) return error.InvalidConfig;
        if (self.rotary_dim > self.head_dim or (self.rotary_dim % 2) != 0) return error.InvalidConfig;
        if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0) return error.InvalidConfig;
        if (self.linear_num_value_heads % self.linear_num_key_heads != 0) return error.InvalidConfig;
        if (self.linear_key_head_dim == 0 or self.linear_value_head_dim == 0) return error.InvalidConfig;
        if (self.linear_conv_kernel_dim < 2) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
    }

    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !Config {
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidConfig;

        const root = parsed.value.object;
        const scope = if (root.get("text_config")) |tc|
            (if (tc == .object) tc.object else root)
        else
            root;

        var cfg = qwen35_2bDefaults();
        if (readU32(scope, "num_hidden_layers")) |v| cfg.num_layers = v;
        if (cfg.num_layers == 0 or cfg.num_layers > MAX_LAYERS) return error.InvalidConfig;

        if (readU32(scope, "hidden_size")) |v| cfg.hidden_size = v;
        if (readU32(scope, "intermediate_size")) |v| cfg.intermediate_size = v;
        if (readU32(scope, "vocab_size")) |v| cfg.vocab_size = v;
        if (readU32(scope, "num_attention_heads")) |v| cfg.num_attention_heads = v;
        if (readU32(scope, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
        if (readU32(scope, "head_dim")) |v| cfg.head_dim = v;
        if (readU32(scope, "linear_num_key_heads")) |v| cfg.linear_num_key_heads = v;
        if (readU32(scope, "linear_num_value_heads")) |v| cfg.linear_num_value_heads = v;
        if (readU32(scope, "linear_key_head_dim")) |v| cfg.linear_key_head_dim = v;
        if (readU32(scope, "linear_value_head_dim")) |v| cfg.linear_value_head_dim = v;
        if (readU32(scope, "linear_conv_kernel_dim")) |v| cfg.linear_conv_kernel_dim = v;
        if (readU32(scope, "max_position_embeddings")) |v| cfg.max_position_embeddings = v;
        if (readF32(scope, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
        if (readBool(scope, "attn_output_gate")) |v| cfg.attn_output_gate = v;
        if (readBool(scope, "tie_word_embeddings") orelse readBool(root, "tie_word_embeddings")) |v| {
            cfg.tie_word_embeddings = v;
        }

        // RoPE parameters: rope_parameters > rope_scaling > top-level scope.
        var prf: f32 = 0.25;
        if (readF32(scope, "rope_theta")) |v| cfg.rope_theta = v;
        if (readF32(scope, "partial_rotary_factor")) |v| prf = v;
        const rope_obj = getObj(scope, "rope_parameters") orelse getObj(scope, "rope_scaling");
        if (rope_obj) |ro| {
            if (readF32(ro, "rope_theta")) |v| cfg.rope_theta = v;
            if (readF32(ro, "partial_rotary_factor")) |v| prf = v;
        }
        if (!std.math.isFinite(prf) or prf <= 0.0 or prf > 1.0) return error.InvalidConfig;
        const scaled_rotary = @round(@as(f64, @floatFromInt(cfg.head_dim)) * @as(f64, prf));
        const clamped_rotary = @min(scaled_rotary, @as(f64, @floatFromInt(cfg.head_dim)));
        const computed_rotary: u32 = @intFromFloat(clamped_rotary);
        cfg.rotary_dim = if (computed_rotary > 0 and computed_rotary <= cfg.head_dim) computed_rotary else cfg.head_dim;
        cfg.rotary_dim &= ~@as(u32, 1);

        // Quantization metadata (MLX affine 4-bit / 8-bit).
        const q_obj = getObj(root, "quantization") orelse getObj(root, "quantization_config") orelse
            getObj(scope, "quantization") orelse getObj(scope, "quantization_config");
        if (q_obj) |qo| {
            if (readU32(qo, "bits")) |b| {
                if (b <= 8) cfg.quant_bits = @intCast(b);
            }
            if (readU32(qo, "group_size")) |g| cfg.quant_group_size = g;
            // MLX checkpoints pre-shift Qwen3.5 RMSNorm weights by +1.0.
            if (cfg.quant_bits != 0) cfg.norm_weight_shift = false;
        }

        // Layer types (explicit array takes priority; fallback to full_attention_interval).
        cfg.layer_is_full = @splat(false);
        const interval = readU32(scope, "full_attention_interval") orelse 4;
        if (scope.get("layer_types")) |lt| {
            if (lt == .array and lt.array.items.len == cfg.num_layers) {
                for (lt.array.items, 0..) |item, i| {
                    if (item != .string) return error.InvalidConfig;
                    if (std.mem.eql(u8, item.string, "full_attention")) {
                        cfg.layer_is_full[i] = true;
                    } else if (std.mem.eql(u8, item.string, "linear_attention")) {
                        cfg.layer_is_full[i] = false;
                    } else {
                        return error.InvalidConfig;
                    }
                }
            } else if (lt != .null) {
                return error.InvalidConfig;
            } else {
                fillInterval(&cfg, interval);
            }
        } else {
            fillInterval(&cfg, interval);
        }

        try cfg.validate();
        return cfg;
    }

    pub fn loadFromDir(allocator: std.mem.Allocator, model_dir: []const u8) !Config {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{model_dir}, 0);
        defer allocator.free(path);
        const bytes = try readFileAlloc(allocator, path);
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }
};

fn fillInterval(cfg: *Config, interval: u32) void {
    const step = if (interval == 0) 4 else interval;
    for (0..cfg.num_layers) |i| {
        cfg.layer_is_full[i] = ((i + 1) % step) == 0;
    }
}

fn getObj(obj: std.json.ObjectMap, key: []const u8) ?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return if (v == .object) v.object else null;
}

fn readU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| std.math.cast(u32, i),
        .float => |f| if (f >= 0 and f <= @as(f64, @floatFromInt(std.math.maxInt(u32))) and f == @floor(f))
            @intFromFloat(f)
        else
            null,
        else => null,
    };
}

fn readF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn readBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

pub fn readFileAlloc(allocator: std.mem.Allocator, path_z: [*:0]const u8) ![]u8 {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);

    const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (end_off < 0) return error.IoError;
    if (std.c.lseek(fd, 0, std.c.SEEK.SET) < 0) return error.IoError;
    const len: usize = @intCast(end_off);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    var offset: usize = 0;
    while (offset < len) {
        const n = std.c.read(fd, buf[offset..].ptr, len - offset);
        if (n <= 0) return error.IoError;
        offset += @intCast(n);
    }
    return buf;
}
