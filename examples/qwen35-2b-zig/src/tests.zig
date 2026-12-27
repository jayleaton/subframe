const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const weights = @import("weights.zig");
const math = @import("math.zig");
const st = @import("safetensors.zig");
const core_mod = @import("core.zig");

const t = std.testing;

comptime {
    _ = @import("tests_regression.zig");
}

extern fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1;

test "config parses nested Qwen3.5-2B HF/MLX config.json" {
    const sample =
        \\{
        \\  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "num_hidden_layers": 24,
        \\    "hidden_size": 2048,
        \\    "intermediate_size": 6144,
        \\    "num_attention_heads": 8,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 16,
        \\    "linear_key_head_dim": 128,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "vocab_size": 248320,
        \\    "rms_norm_eps": 1e-6,
        \\    "full_attention_interval": 4,
        \\    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
        \\  }
        \\}
    ;
    const cfg = try config.Config.parseJson(t.allocator, sample);
    try t.expectEqual(@as(u32, 24), cfg.num_layers);
    try t.expectEqual(@as(u32, 6), cfg.numFullLayers());
    try t.expectEqual(@as(u32, 18), cfg.numLinearLayers());
    try t.expectEqual(@as(u32, 64), cfg.rotary_dim);
    try t.expectEqual(@as(u8, 4), cfg.quant_bits);
    try t.expectEqual(@as(u32, 64), cfg.quant_group_size);
    try t.expect(!cfg.norm_weight_shift);
    try t.expect(!cfg.layer_is_full[0]);
    try t.expect(cfg.layer_is_full[3]);
    try t.expect(cfg.layer_is_full[23]);
}

test "mlx affine 4-bit matvec matches exact float32 dequantized dot product" {
    // 2 rows, 16 cols, group_size=8, bits=4 -> 2 u32 words per row, 2 groups per row.
    const rows: usize = 2;
    const cols: usize = 16;
    const gsize: u32 = 8;

    const q_vals = [_]u4{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
    };
    var words: [rows * (cols / 8)]u32 = @splat(0);
    for (0..rows) |r| {
        for (0..cols / 8) |wi| {
            var w: u32 = 0;
            for (0..8) |ni| {
                const q: u32 = q_vals[r * cols + wi * 8 + ni];
                w |= q << @intCast(ni * 4);
            }
            words[r * (cols / 8) + wi] = std.mem.nativeToLittle(u32, w);
        }
    }

    const scales_f32 = [_]f32{ 0.25, 0.5, 0.125, 0.75 };
    const biases_f32 = [_]f32{ -1.0, 0.5, -0.25, 1.25 };
    var scales_bf16: [4]u16 = undefined;
    var biases_bf16: [4]u16 = undefined;
    for (0..4) |i| {
        scales_bf16[i] = std.mem.nativeToLittle(u16, weights.f32ToBf16(scales_f32[i]));
        biases_bf16[i] = std.mem.nativeToLittle(u16, weights.f32ToBf16(biases_f32[i]));
    }

    const lw: weights.LinearWeight = .{ .mlx_affine = .{
        .rows = rows,
        .cols = cols,
        .bits = 4,
        .group_size = gsize,
        .weight_bytes = std.mem.sliceAsBytes(&words),
        .scales_bytes = std.mem.sliceAsBytes(&scales_bf16),
        .scales_dtype = .bf16,
        .biases_bytes = std.mem.sliceAsBytes(&biases_bf16),
        .biases_dtype = .bf16,
    } };

    var x: [cols]f32 = undefined;
    for (0..cols) |c| x[c] = @as(f32, @floatFromInt(c)) * 0.1 - 0.7;

    var out: [rows]f32 = undefined;
    math.matvec(lw, &x, &out);

    for (0..rows) |r| {
        var expected: f32 = 0.0;
        for (0..cols) |c| {
            const g = c / gsize;
            const s = scales_f32[r * 2 + g];
            const b = biases_f32[r * 2 + g];
            const wf = s * @as(f32, @floatFromInt(q_vals[r * cols + c])) + b;
            expected += wf * x[c];
        }
        try t.expectApproxEqAbs(expected, out[r], 1e-4);
    }
}

pub const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

pub fn writeAllFd(fd: std.c.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const n = std.c.write(fd, data[off..].ptr, data.len - off);
        if (n <= 0) return error.IoError;
        off += @intCast(n);
    }
}

pub fn writeSafetensorsFile(allocator: std.mem.Allocator, path_z: [*:0]const u8, entries: []const TensorEntry) !void {
    var hdr: std.ArrayListUnmanaged(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var offset: usize = 0;
    for (entries, 0..) |e, idx| {
        if (idx > 0) try hdr.append(allocator, ',');
        const end = offset + e.data.len;
        const head_part = try std.fmt.allocPrint(allocator, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        defer allocator.free(head_part);
        try hdr.appendSlice(allocator, head_part);
        for (e.shape, 0..) |d, di| {
            if (di > 0) try hdr.append(allocator, ',');
            const ds = try std.fmt.allocPrint(allocator, "{d}", .{d});
            defer allocator.free(ds);
            try hdr.appendSlice(allocator, ds);
        }
        const tail_part = try std.fmt.allocPrint(allocator, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end });
        defer allocator.free(tail_part);
        try hdr.appendSlice(allocator, tail_part);
        offset = end;
    }
    try hdr.append(allocator, '}');

    const fd = std.c.open(path_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.IoError;
    defer _ = std.c.close(fd);
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, hdr.items.len, .little);
    try writeAllFd(fd, &hdr_len_bytes);
    try writeAllFd(fd, hdr.items);
    for (entries) |e| {
        if (e.data.len > 0) try writeAllFd(fd, e.data);
    }
}

pub fn appendBf16Vec(
    aa: std.mem.Allocator,
    list: *std.ArrayListUnmanaged(TensorEntry),
    name: []const u8,
    shape: []const usize,
    val: f32,
) !void {
    var count: usize = 1;
    for (shape) |d| count *= d;
    const raw = try aa.alloc(u16, count);
    const enc = std.mem.nativeToLittle(u16, weights.f32ToBf16(val));
    @memset(raw, enc);
    const shape_copy = try aa.dupe(usize, shape);
    try list.append(aa, .{
        .name = try aa.dupe(u8, name),
        .dtype = "BF16",
        .shape = shape_copy,
        .data = std.mem.sliceAsBytes(raw),
    });
}

fn appendMlx4Linear(
    aa: std.mem.Allocator,
    list: *std.ArrayListUnmanaged(TensorEntry),
    base: []const u8,
    rows: usize,
    cols: usize,
    group_size: usize,
    seed: u32,
) !void {
    const words_per_row = cols / 8;
    const groups = cols / group_size;

    const w_words = try aa.alloc(u32, rows * words_per_row);
    for (0..rows) |r| {
        for (0..words_per_row) |wi| {
            var word: u32 = 0;
            for (0..8) |ni| {
                const nib: u32 = @truncate((r * 7 + wi * 13 + ni * 3 + seed) % 16);
                word |= nib << @intCast(ni * 4);
            }
            w_words[r * words_per_row + wi] = std.mem.nativeToLittle(u32, word);
        }
    }
    const scales = try aa.alloc(u16, rows * groups);
    const biases = try aa.alloc(u16, rows * groups);
    @memset(scales, std.mem.nativeToLittle(u16, weights.f32ToBf16(0.05)));
    @memset(biases, std.mem.nativeToLittle(u16, weights.f32ToBf16(-0.35)));

    try list.append(aa, .{
        .name = try std.fmt.allocPrint(aa, "{s}.weight", .{base}),
        .dtype = "U32",
        .shape = try aa.dupe(usize, &.{ rows, words_per_row }),
        .data = std.mem.sliceAsBytes(w_words),
    });
    try list.append(aa, .{
        .name = try std.fmt.allocPrint(aa, "{s}.scales", .{base}),
        .dtype = "BF16",
        .shape = try aa.dupe(usize, &.{ rows, groups }),
        .data = std.mem.sliceAsBytes(scales),
    });
    try list.append(aa, .{
        .name = try std.fmt.allocPrint(aa, "{s}.biases", .{base}),
        .dtype = "BF16",
        .shape = try aa.dupe(usize, &.{ rows, groups }),
        .data = std.mem.sliceAsBytes(biases),
    });
}

pub fn removeDirTree(allocator: std.mem.Allocator, dir_path: []const u8) void {
    const cfg_p = std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{dir_path}, 0) catch return;
    defer allocator.free(cfg_p);
    _ = std.c.unlink(cfg_p);
    const st_p = std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0) catch return;
    defer allocator.free(st_p);
    _ = std.c.unlink(st_p);
    const dir_z = allocator.dupeSentinel(u8, dir_path, 0) catch return;
    defer allocator.free(dir_z);
    _ = std.c.rmdir(dir_z);
}

test "end-to-end real safetensors + config.json MLX 4-bit load and hybrid forward pass" {
    _ = core_mod;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    // Create a unique temporary directory and clean it up unconditionally on exit.
    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(aa, "/tmp/subframe_qwen35_st_test_{d}", .{pid});
    const tmp_dir_z = try aa.dupeSentinel(u8, tmp_dir, 0);
    _ = std.c.mkdir(tmp_dir_z, 0o755);
    defer removeDirTree(t.allocator, tmp_dir);

    const cfg_json =
        \\{
        \\  "quantization": {"group_size": 8, "bits": 4, "mode": "affine"},
        \\  "tie_word_embeddings": true,
        \\  "text_config": {
        \\    "num_hidden_layers": 2,
        \\    "hidden_size": 16,
        \\    "intermediate_size": 32,
        \\    "vocab_size": 64,
        \\    "num_attention_heads": 2,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 8,
        \\    "linear_num_key_heads": 2,
        \\    "linear_num_value_heads": 2,
        \\    "linear_key_head_dim": 8,
        \\    "linear_value_head_dim": 8,
        \\    "linear_conv_kernel_dim": 4,
        \\    "max_position_embeddings": 128,
        \\    "rms_norm_eps": 1e-6,
        \\    "attn_output_gate": true,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.5}
        \\  }
        \\}
    ;
    const cfg_path = try std.fmt.allocPrintSentinel(aa, "{s}/config.json", .{tmp_dir}, 0);
    {
        const fd = std.c.open(cfg_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);
        try writeAllFd(fd, cfg_json);
    }

    var entries: std.ArrayListUnmanaged(TensorEntry) = .empty;
    try appendMlx4Linear(aa, &entries, "language_model.model.embed_tokens", 64, 16, 8, 1);
    try appendBf16Vec(aa, &entries, "language_model.model.norm.weight", &.{16}, 1.0);

    // Layer 0: linear_attention (Gated DeltaNet).
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.input_layernorm.weight", &.{16}, 1.0);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.post_attention_layernorm.weight", &.{16}, 1.0);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_qkv", 48, 16, 8, 2);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_z", 16, 16, 8, 3);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_a", 2, 16, 8, 4);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_b", 2, 16, 8, 5);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.linear_attn.out_proj", 16, 16, 8, 6);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.conv1d.weight", &.{ 48, 1, 4 }, 0.25);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.A_log", &.{2}, 0.1);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.dt_bias", &.{2}, 0.05);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.norm.weight", &.{8}, 1.0);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.mlp.gate_proj", 32, 16, 8, 7);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.mlp.up_proj", 32, 16, 8, 8);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.0.mlp.down_proj", 16, 32, 8, 9);

    // Layer 1: full_attention (GQA with output gate + QK norms + partial RoPE).
    try appendBf16Vec(aa, &entries, "language_model.model.layers.1.input_layernorm.weight", &.{16}, 1.0);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.1.post_attention_layernorm.weight", &.{16}, 1.0);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.self_attn.q_proj", 32, 16, 8, 10);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.self_attn.k_proj", 8, 16, 8, 11);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.self_attn.v_proj", 8, 16, 8, 12);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.self_attn.o_proj", 16, 16, 8, 13);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.1.self_attn.q_norm.weight", &.{8}, 1.0);
    try appendBf16Vec(aa, &entries, "language_model.model.layers.1.self_attn.k_norm.weight", &.{8}, 1.0);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.mlp.gate_proj", 32, 16, 8, 14);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.mlp.up_proj", 32, 16, 8, 15);
    try appendMlx4Linear(aa, &entries, "language_model.model.layers.1.mlp.down_proj", 16, 32, 8, 16);

    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tmp_dir}, 0);
    try writeSafetensorsFile(aa, st_path, entries.items);

    // Exercise the real C ABI vtable against the generated checkpoint.
    const vt = sf_core_export_v1();
    var create_p = std.mem.zeroes(abi.SfCoreCreateParams);
    create_p.struct_size = @sizeOf(abi.SfCoreCreateParams);
    create_p.abi_version = abi.SF_ABI_VERSION;
    create_p.max_batch_slots = 4;
    create_p.max_seq_len = 64;

    var core_ptr: ?*abi.SfCore = null;
    try t.expectEqual(abi.SF_OK, vt.core_create.?(&create_p, &core_ptr));
    defer vt.core_destroy.?(core_ptr);

    var load_p = std.mem.zeroes(abi.SfWeightLoadParams);
    load_p.struct_size = @sizeOf(abi.SfWeightLoadParams);
    load_p.abi_version = abi.SF_ABI_VERSION;
    load_p.model_dir = tmp_dir_z;
    try t.expectEqual(abi.SF_OK, vt.core_load_weights.?(core_ptr, &load_p));

    var desc = std.mem.zeroes(abi.SfModelDesc);
    try t.expectEqual(abi.SF_OK, vt.core_describe.?(core_ptr, &desc));
    try t.expectEqual(@as(u32, 2), desc.physical_layers);
    try t.expectEqual(@as(u32, 64), desc.vocab_size);
    try t.expect(desc.weights_bytes > 0);

    var slot_id: u32 = 0;
    try t.expectEqual(abi.SF_OK, vt.slot_alloc.?(core_ptr, &slot_id));

    const prompt = [_]u32{ 3, 11, 27, 42 };
    const slot_arr = [_]u32{slot_id};
    const pos0_arr = [_]u32{0};
    const rc_arr = [_]u32{prompt.len};
    var prefill_tok = [_]u32{0};
    var top_ids: [4 * 4]u32 = @splat(0);
    var top_logits: [4 * 4]f32 = @splat(0);
    var row_lse: [4]f32 = @splat(0);
    var phases: [8]abi.SfPhaseSample = @splat(std.mem.zeroes(abi.SfPhaseSample));

    var step_in = std.mem.zeroes(abi.SfStepInput);
    step_in.struct_size = @sizeOf(abi.SfStepInput);
    step_in.abi_version = abi.SF_ABI_VERSION;
    step_in.mode = abi.SF_STEP_PREFILL;
    step_in.flags = abi.SF_STEP_FLAG_DETERMINISTIC | abi.SF_STEP_FLAG_RETURN_TOPK |
        abi.SF_STEP_FLAG_ALL_ROW_LOGITS | abi.SF_STEP_FLAG_CAPTURE_PHASE;
    step_in.num_slots = 1;
    step_in.total_tokens = prompt.len;
    step_in.top_k = 4;
    step_in.slot_ids = &slot_arr;
    step_in.pos_offsets = &pos0_arr;
    step_in.row_counts = &rc_arr;
    step_in.token_ids = &prompt;

    var step_out = std.mem.zeroes(abi.SfStepOutput);
    step_out.struct_size = @sizeOf(abi.SfStepOutput);
    step_out.abi_version = abi.SF_ABI_VERSION;
    step_out.out_tokens_cap = 1;
    step_out.out_topk_rows_cap = 4;
    step_out.out_tokens = &prefill_tok;
    step_out.out_top_ids = &top_ids;
    step_out.out_top_logits = &top_logits;
    step_out.out_row_lse = &row_lse;

    var tel = std.mem.zeroes(abi.SfStepTelemetry);
    tel.struct_size = @sizeOf(abi.SfStepTelemetry);
    tel.abi_version = abi.SF_ABI_VERSION;
    tel.phases_cap = phases.len;
    tel.phases = &phases;

    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &step_in, &step_out, &tel));
    try t.expectEqual(prefill_tok[0], top_ids[3 * 4]);
    try t.expect(tel.phases_written >= 4);
    try t.expect(std.math.isFinite(row_lse[3]) and row_lse[3] >= top_logits[3 * 4]);

    // COW clone at prefix=4 and verify identical decode output on source and clone.
    var cloned_id: u32 = 0;
    try t.expectEqual(abi.SF_OK, vt.slot_clone_cow.?(core_ptr, slot_id, 4, &cloned_id));
    try t.expect(cloned_id != slot_id);

    const dec_slots = [_]u32{ slot_id, cloned_id };
    const dec_pos = [_]u32{ 4, 4 };
    const dec_rc = [_]u32{ 1, 1 };
    const dec_toks = [_]u32{ prefill_tok[0], prefill_tok[0] };
    var dec_out = [_]u32{ 0, 0 };

    step_in.mode = abi.SF_STEP_DECODE;
    step_in.flags = abi.SF_STEP_FLAG_DETERMINISTIC;
    step_in.num_slots = 2;
    step_in.total_tokens = 2;
    step_in.top_k = 0;
    step_in.slot_ids = &dec_slots;
    step_in.pos_offsets = &dec_pos;
    step_in.row_counts = &dec_rc;
    step_in.token_ids = &dec_toks;

    step_out.out_tokens_cap = 2;
    step_out.out_topk_rows_cap = 0;
    step_out.out_tokens = &dec_out;
    step_out.out_top_ids = null;
    step_out.out_top_logits = null;
    step_out.out_row_lse = null;

    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &step_in, &step_out, null));
    try t.expectEqual(dec_out[0], dec_out[1]);

    // Verify partial commit vs plain decode parity on VERIFY_REPLAY!
    const v_toks = [_]u32{ dec_out[0], (dec_out[0] + 1) % 64 };
    var v_out = [_]u32{ 0, 0 };
    const v_slots = [_]u32{slot_id};
    const v_pos = [_]u32{5};
    const v_rc = [_]u32{2};
    step_in.mode = abi.SF_STEP_VERIFY_REPLAY;
    step_in.num_slots = 1;
    step_in.total_tokens = 2;
    step_in.slot_ids = &v_slots;
    step_in.pos_offsets = &v_pos;
    step_in.row_counts = &v_rc;
    step_in.token_ids = &v_toks;
    step_out.out_tokens_cap = 2;
    step_out.out_tokens = &v_out;

    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &step_in, &step_out, null));
    const acc = [_]u32{1};
    try t.expectEqual(abi.SF_OK, vt.slot_commit_batch.?(core_ptr, &v_slots, &acc, 1));

    // Advance cloned_id by the same single token via plain DECODE; next step must match!
    const p_slots = [_]u32{cloned_id};
    const p_pos = [_]u32{5};
    const p_rc = [_]u32{1};
    const p_tok = [_]u32{dec_out[0]};
    var p_out = [_]u32{0};
    step_in.mode = abi.SF_STEP_DECODE;
    step_in.num_slots = 1;
    step_in.total_tokens = 1;
    step_in.slot_ids = &p_slots;
    step_in.pos_offsets = &p_pos;
    step_in.row_counts = &p_rc;
    step_in.token_ids = &p_tok;
    step_out.out_tokens_cap = 1;
    step_out.out_tokens = &p_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &step_in, &step_out, null));
    try t.expectEqual(v_out[0], p_out[0]);

    // Step 6 on both slots must emit the exact same next token (proves GDN + KV partial commit parity).
    const next_pos = [_]u32{ 6, 6 };
    const next_toks = [_]u32{ p_out[0], p_out[0] };
    var next_out = [_]u32{ 0, 0 };
    step_in.num_slots = 2;
    step_in.total_tokens = 2;
    step_in.slot_ids = &dec_slots;
    step_in.pos_offsets = &next_pos;
    step_in.row_counts = &dec_rc;
    step_in.token_ids = &next_toks;
    step_out.out_tokens_cap = 2;
    step_out.out_tokens = &next_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &step_in, &step_out, null));
    try t.expectEqual(next_out[0], next_out[1]);

    try t.expectEqual(abi.SF_OK, vt.slot_free.?(core_ptr, cloned_id));
    try t.expectEqual(abi.SF_OK, vt.slot_free.?(core_ptr, slot_id));
}

pub fn appendBf16Mat(aa: std.mem.Allocator, list: *std.ArrayListUnmanaged(TensorEntry), name: []const u8, rows: usize, cols: usize, seed: u32) !void {
    const raw = try aa.alloc(u16, rows * cols);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const v: f32 = (@as(f32, @floatFromInt((r * 11 + c * 7 + seed) % 19)) - 9.0) * 0.03;
            raw[r * cols + c] = std.mem.nativeToLittle(u16, weights.f32ToBf16(v));
        }
    }
    try list.append(aa, .{ .name = try aa.dupe(u8, name), .dtype = "BF16", .shape = try aa.dupe(usize, &.{ rows, cols }), .data = std.mem.sliceAsBytes(raw) });
}

test "end-to-end HF BF16 untied safetensors load with model. prefix" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(aa, "/tmp/subframe_qwen35_bf16_test_{d}", .{pid});
    const tmp_dir_z = try aa.dupeSentinel(u8, tmp_dir, 0);
    _ = std.c.mkdir(tmp_dir_z, 0o755);
    defer removeDirTree(t.allocator, tmp_dir);

    const cfg_json =
        \\{"num_hidden_layers":2,"hidden_size":16,"intermediate_size":32,"vocab_size":32,
        \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        \\ "linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":8,
        \\ "linear_value_head_dim":8,"linear_conv_kernel_dim":4,"max_position_embeddings":64,
        \\ "tie_word_embeddings":false,"attn_output_gate":true,"full_attention_interval":2}
    ;
    const cfg_path = try std.fmt.allocPrintSentinel(aa, "{s}/config.json", .{tmp_dir}, 0);
    {
        const fd = std.c.open(cfg_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);
        try writeAllFd(fd, cfg_json);
    }

    var entries: std.ArrayListUnmanaged(TensorEntry) = .empty;
    try appendBf16Mat(aa, &entries, "model.embed_tokens.weight", 32, 16, 1);
    try appendBf16Mat(aa, &entries, "lm_head.weight", 32, 16, 2);
    try appendBf16Vec(aa, &entries, "model.norm.weight", &.{16}, 0.0);
    try appendBf16Vec(aa, &entries, "model.layers.0.input_layernorm.weight", &.{16}, 0.0);
    try appendBf16Vec(aa, &entries, "model.layers.0.post_attention_layernorm.weight", &.{16}, 0.0);
    try appendBf16Mat(aa, &entries, "model.layers.0.linear_attn.in_proj_qkv.weight", 48, 16, 3);
    try appendBf16Mat(aa, &entries, "model.layers.0.linear_attn.in_proj_z.weight", 16, 16, 4);
    try appendBf16Mat(aa, &entries, "model.layers.0.linear_attn.in_proj_a.weight", 2, 16, 5);
    try appendBf16Mat(aa, &entries, "model.layers.0.linear_attn.in_proj_b.weight", 2, 16, 6);
    try appendBf16Mat(aa, &entries, "model.layers.0.linear_attn.out_proj.weight", 16, 16, 7);
    try appendBf16Vec(aa, &entries, "model.layers.0.linear_attn.conv1d.weight", &.{ 48, 1, 4 }, 0.25);
    try appendBf16Vec(aa, &entries, "model.layers.0.linear_attn.A_log", &.{2}, 0.1);
    try appendBf16Vec(aa, &entries, "model.layers.0.linear_attn.dt_bias", &.{2}, 0.05);
    try appendBf16Vec(aa, &entries, "model.layers.0.linear_attn.norm.weight", &.{8}, 1.0);
    try appendBf16Mat(aa, &entries, "model.layers.0.mlp.gate_proj.weight", 32, 16, 8);
    try appendBf16Mat(aa, &entries, "model.layers.0.mlp.up_proj.weight", 32, 16, 9);
    try appendBf16Mat(aa, &entries, "model.layers.0.mlp.down_proj.weight", 16, 32, 10);

    try appendBf16Vec(aa, &entries, "model.layers.1.input_layernorm.weight", &.{16}, 0.0);
    try appendBf16Vec(aa, &entries, "model.layers.1.post_attention_layernorm.weight", &.{16}, 0.0);
    try appendBf16Mat(aa, &entries, "model.layers.1.self_attn.q_proj.weight", 32, 16, 11);
    try appendBf16Mat(aa, &entries, "model.layers.1.self_attn.k_proj.weight", 8, 16, 12);
    try appendBf16Mat(aa, &entries, "model.layers.1.self_attn.v_proj.weight", 8, 16, 13);
    try appendBf16Mat(aa, &entries, "model.layers.1.self_attn.o_proj.weight", 16, 16, 14);
    try appendBf16Vec(aa, &entries, "model.layers.1.self_attn.q_norm.weight", &.{8}, 0.0);
    try appendBf16Vec(aa, &entries, "model.layers.1.self_attn.k_norm.weight", &.{8}, 0.0);
    try appendBf16Mat(aa, &entries, "model.layers.1.mlp.gate_proj.weight", 32, 16, 15);
    try appendBf16Mat(aa, &entries, "model.layers.1.mlp.up_proj.weight", 32, 16, 16);
    try appendBf16Mat(aa, &entries, "model.layers.1.mlp.down_proj.weight", 16, 32, 17);

    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tmp_dir}, 0);
    try writeSafetensorsFile(aa, st_path, entries.items);

    const vt = sf_core_export_v1();
    var cp = std.mem.zeroes(abi.SfCoreCreateParams);
    cp.struct_size = @sizeOf(abi.SfCoreCreateParams);
    cp.abi_version = abi.SF_ABI_VERSION;
    cp.max_batch_slots = 2;
    cp.max_seq_len = 32;
    var core_ptr: ?*abi.SfCore = null;
    try t.expectEqual(abi.SF_OK, vt.core_create.?(&cp, &core_ptr));
    defer vt.core_destroy.?(core_ptr);

    var lp = std.mem.zeroes(abi.SfWeightLoadParams);
    lp.struct_size = @sizeOf(abi.SfWeightLoadParams);
    lp.abi_version = abi.SF_ABI_VERSION;
    lp.model_dir = tmp_dir_z;
    try t.expectEqual(abi.SF_OK, vt.core_load_weights.?(core_ptr, &lp));

    var desc = std.mem.zeroes(abi.SfModelDesc);
    try t.expectEqual(abi.SF_OK, vt.core_describe.?(core_ptr, &desc));
    try t.expectEqual(@as(u32, abi.SF_FMT_BF16), desc.weight_format);
    try t.expectEqual(@as(u32, 32), desc.vocab_size);
}
