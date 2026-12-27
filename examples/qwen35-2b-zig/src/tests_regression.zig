const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const weights = @import("weights.zig");
const st = @import("safetensors.zig");
const helpers = @import("tests.zig");

const t = std.testing;

extern fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1;

fn appendMlx8Linear(
    aa: std.mem.Allocator,
    list: *std.ArrayListUnmanaged(helpers.TensorEntry),
    base: []const u8,
    rows: usize,
    cols: usize,
    group_size: usize,
    seed: u32,
) !void {
    const words_per_row = cols / 4;
    const groups = cols / group_size;

    const w_words = try aa.alloc(u32, rows * words_per_row);
    for (0..rows) |r| {
        for (0..words_per_row) |wi| {
            var word: u32 = 0;
            for (0..4) |bi| {
                const byte_val: u32 = @truncate((r * 17 + wi * 11 + bi * 5 + seed) % 256);
                word |= byte_val << @intCast(bi * 8);
            }
            w_words[r * words_per_row + wi] = std.mem.nativeToLittle(u32, word);
        }
    }
    const scales = try aa.alloc(u16, rows * groups);
    const biases = try aa.alloc(u16, rows * groups);
    @memset(scales, std.mem.nativeToLittle(u16, weights.f32ToBf16(0.01)));
    @memset(biases, std.mem.nativeToLittle(u16, weights.f32ToBf16(-1.25)));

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

test "config rejects negative, zero, and oversized partial_rotary_factor" {
    const cases = [_][]const u8{
        \\{"head_dim": 64, "partial_rotary_factor": -0.25}
        ,
        \\{"head_dim": 64, "partial_rotary_factor": 0.0}
        ,
        \\{"head_dim": 64, "partial_rotary_factor": 1.5}
        ,
        \\{"head_dim": 64, "rope_parameters": {"partial_rotary_factor": 1e30}}
        ,
    };
    for (cases) |json| {
        try t.expectError(error.InvalidConfig, config.Config.parseJson(t.allocator, json));
    }
}

test "resolveLinear rejects bad MLX bit width, group alignment, and non-float scales/biases" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(aa, "/tmp/subframe_qwen35_badmlx_{d}", .{pid});
    const tmp_dir_z = try aa.dupeSentinel(u8, tmp_dir, 0);
    _ = std.c.mkdir(tmp_dir_z, 0o755);
    defer helpers.removeDirTree(t.allocator, tmp_dir);

    var entries: std.ArrayListUnmanaged(helpers.TensorEntry) = .empty;

    // 1. Oversized words => packed_bits / cols = 512 (> u8 max 255): must fail without @intCast panic.
    const big_words = try aa.alloc(u32, 2 * 128);
    @memset(big_words, 0);
    const ok_sb = try aa.alloc(u16, 2);
    @memset(ok_sb, 0);
    try entries.append(aa, .{ .name = "huge_bits.weight", .dtype = "U32", .shape = &.{ 2, 128 }, .data = std.mem.sliceAsBytes(big_words) });
    try entries.append(aa, .{ .name = "huge_bits.scales", .dtype = "BF16", .shape = &.{ 2, 1 }, .data = std.mem.sliceAsBytes(ok_sb) });
    try entries.append(aa, .{ .name = "huge_bits.biases", .dtype = "BF16", .shape = &.{ 2, 1 }, .data = std.mem.sliceAsBytes(ok_sb) });

    // 2. Misaligned group_size: bits=4 (8 vals/word), cols=16, groups=4 => group_size=4 (4 % 8 != 0).
    const align_w = try aa.alloc(u32, 2 * 2);
    @memset(align_w, 0);
    const align_sb = try aa.alloc(u16, 2 * 4);
    @memset(align_sb, 0);
    try entries.append(aa, .{ .name = "bad_group.weight", .dtype = "U32", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(align_w) });
    try entries.append(aa, .{ .name = "bad_group.scales", .dtype = "BF16", .shape = &.{ 2, 4 }, .data = std.mem.sliceAsBytes(align_sb) });
    try entries.append(aa, .{ .name = "bad_group.biases", .dtype = "BF16", .shape = &.{ 2, 4 }, .data = std.mem.sliceAsBytes(align_sb) });

    // 3. Non-float scales dtype (U32).
    const u32_scales = try aa.alloc(u32, 2 * 2);
    @memset(u32_scales, 0);
    const bf16_biases = try aa.alloc(u16, 2 * 2);
    @memset(bf16_biases, 0);
    try entries.append(aa, .{ .name = "bad_scales.weight", .dtype = "U32", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(align_w) });
    try entries.append(aa, .{ .name = "bad_scales.scales", .dtype = "U32", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(u32_scales) });
    try entries.append(aa, .{ .name = "bad_scales.biases", .dtype = "BF16", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(bf16_biases) });

    // 4. Non-float biases dtype (U32).
    try entries.append(aa, .{ .name = "bad_biases.weight", .dtype = "U32", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(align_w) });
    try entries.append(aa, .{ .name = "bad_biases.scales", .dtype = "BF16", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(bf16_biases) });
    try entries.append(aa, .{ .name = "bad_biases.biases", .dtype = "U32", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(u32_scales) });

    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tmp_dir}, 0);
    try helpers.writeSafetensorsFile(aa, st_path, entries.items);

    var store = try st.ShardStore.openDir(t.allocator, tmp_dir);
    defer store.deinit();

    try t.expectError(error.UnsupportedQuantBits, weights.resolveLinear(&store, "huge_bits", 2, 8, 0, 0));
    try t.expectError(error.InvalidTensorShape, weights.resolveLinear(&store, "bad_group", 2, 16, 4, 0));
    try t.expectError(error.UnsupportedDType, weights.resolveLinear(&store, "bad_scales", 2, 16, 4, 8));
    try t.expectError(error.UnsupportedDType, weights.resolveLinear(&store, "bad_biases", 2, 16, 4, 8));
}

test "commitBatch preflight validation and post-commit snapshot freshness" {
    const vt = sf_core_export_v1();
    var cp = std.mem.zeroes(abi.SfCoreCreateParams);
    cp.struct_size = @sizeOf(abi.SfCoreCreateParams);
    cp.abi_version = abi.SF_ABI_VERSION;
    cp.max_batch_slots = 4;
    cp.max_seq_len = 16;
    var core_ptr: ?*abi.SfCore = null;
    try t.expectEqual(abi.SF_OK, vt.core_create.?(&cp, &core_ptr));
    defer vt.core_destroy.?(core_ptr);

    var lp = std.mem.zeroes(abi.SfWeightLoadParams);
    lp.struct_size = @sizeOf(abi.SfWeightLoadParams);
    lp.abi_version = abi.SF_ABI_VERSION;
    lp.model_dir = "mock";
    try t.expectEqual(abi.SF_OK, vt.core_load_weights.?(core_ptr, &lp));

    var slot_a: u32 = 0;
    try t.expectEqual(abi.SF_OK, vt.slot_alloc.?(core_ptr, &slot_a));

    // Preflight must reject commit without pending VERIFY_REPLAY.
    const c_one_id = [_]u32{slot_a};
    const c_one_acc = [_]u32{0};
    try t.expectEqual(abi.SF_ERR_INVALID_ARG, vt.slot_commit_batch.?(core_ptr, &c_one_id, &c_one_acc, 1));

    // Prefill 4 tokens on slot_a, then COW-clone to slot_b.
    const pf_slots = [_]u32{slot_a};
    const pf_pos = [_]u32{0};
    const pf_rc = [_]u32{4};
    const pf_toks = [_]u32{ 5, 11, 23, 37 };
    var pf_out = [_]u32{0};
    var sin = std.mem.zeroes(abi.SfStepInput);
    sin.struct_size = @sizeOf(abi.SfStepInput);
    sin.abi_version = abi.SF_ABI_VERSION;
    sin.mode = abi.SF_STEP_PREFILL;
    sin.num_slots = 1;
    sin.total_tokens = 4;
    sin.slot_ids = &pf_slots;
    sin.pos_offsets = &pf_pos;
    sin.row_counts = &pf_rc;
    sin.token_ids = &pf_toks;
    var sout = std.mem.zeroes(abi.SfStepOutput);
    sout.struct_size = @sizeOf(abi.SfStepOutput);
    sout.abi_version = abi.SF_ABI_VERSION;
    sout.out_tokens_cap = 1;
    sout.out_tokens = &pf_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));

    var slot_b: u32 = 0;
    try t.expectEqual(abi.SF_OK, vt.slot_clone_cow.?(core_ptr, slot_a, 4, &slot_b));

    // VERIFY_REPLAY 3 tokens on slot_a.
    const v_pos = [_]u32{4};
    const v_rc = [_]u32{3};
    const v_toks = [_]u32{ pf_out[0], 41, 42 };
    var v_out = [_]u32{ 0, 0, 0 };
    sin.mode = abi.SF_STEP_VERIFY_REPLAY;
    sin.total_tokens = 3;
    sin.pos_offsets = &v_pos;
    sin.row_counts = &v_rc;
    sin.token_ids = &v_toks;
    sout.out_tokens_cap = 3;
    sout.out_tokens = &v_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));

    // Preflight checks: accepted > verify_rows, duplicate slot_id, and second slot invalid without mutating slot_a.
    const bad_acc = [_]u32{4};
    try t.expectEqual(abi.SF_ERR_INVALID_ARG, vt.slot_commit_batch.?(core_ptr, &c_one_id, &bad_acc, 1));
    const dup_ids = [_]u32{ slot_a, slot_a };
    const dup_acc = [_]u32{ 1, 1 };
    try t.expectEqual(abi.SF_ERR_INVALID_ARG, vt.slot_commit_batch.?(core_ptr, &dup_ids, &dup_acc, 2));
    const mix_ids = [_]u32{ slot_a, slot_b };
    const mix_acc = [_]u32{ 2, 1 };
    try t.expectEqual(abi.SF_ERR_INVALID_ARG, vt.slot_commit_batch.?(core_ptr, &mix_ids, &mix_acc, 2));

    // Partial accept (2 of 3) on slot_a, followed immediately by slot_rollback(slot_a).
    // Snapshot MUST have been refreshed at post-commit (pos 6), so rollback preserves GDN/conv1d state!
    const ok_acc = [_]u32{2};
    try t.expectEqual(abi.SF_OK, vt.slot_commit_batch.?(core_ptr, &c_one_id, &ok_acc, 1));
    try t.expectEqual(abi.SF_OK, vt.slot_rollback.?(core_ptr, slot_a));

    // Advance slot_b by the exact same 2 tokens via plain DECODE.
    const b_slots = [_]u32{slot_b};
    const b_rc = [_]u32{1};
    var b_out = [_]u32{0};
    sin.mode = abi.SF_STEP_DECODE;
    sin.num_slots = 1;
    sin.total_tokens = 1;
    sin.slot_ids = &b_slots;
    sin.row_counts = &b_rc;
    sout.out_tokens_cap = 1;
    sout.out_tokens = &b_out;
    for (0..2) |k| {
        const p = [_]u32{4 + @as(u32, @intCast(k))};
        const tok = [_]u32{v_toks[k]};
        sin.pos_offsets = &p;
        sin.token_ids = &tok;
        try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    }

    // Position 6 decode on slot_a (post-commit + rollback) and slot_b (plain decode) must match identically.
    const both_slots = [_]u32{ slot_a, slot_b };
    const both_pos = [_]u32{ 6, 6 };
    const both_rc = [_]u32{ 1, 1 };
    const both_toks = [_]u32{ b_out[0], b_out[0] };
    var both_out = [_]u32{ 0, 0 };
    sin.num_slots = 2;
    sin.total_tokens = 2;
    sin.slot_ids = &both_slots;
    sin.pos_offsets = &both_pos;
    sin.row_counts = &both_rc;
    sin.token_ids = &both_toks;
    sout.out_tokens_cap = 2;
    sout.out_tokens = &both_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    try t.expectEqual(both_out[0], both_out[1]);

    // Now verify full-accept commit followed by rollback also preserves GDN/conv1d state!
    const v2_pos = [_]u32{7};
    const v2_rc = [_]u32{2};
    const v2_toks = [_]u32{ both_out[0], 19 };
    var v2_out = [_]u32{ 0, 0 };
    sin.mode = abi.SF_STEP_VERIFY_REPLAY;
    sin.num_slots = 1;
    sin.total_tokens = 2;
    sin.slot_ids = &pf_slots;
    sin.pos_offsets = &v2_pos;
    sin.row_counts = &v2_rc;
    sin.token_ids = &v2_toks;
    sout.out_tokens_cap = 2;
    sout.out_tokens = &v2_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    try t.expectEqual(abi.SF_OK, vt.slot_commit_batch.?(core_ptr, &c_one_id, &ok_acc, 1));
    try t.expectEqual(abi.SF_OK, vt.slot_rollback.?(core_ptr, slot_a));

    sin.mode = abi.SF_STEP_DECODE;
    sin.total_tokens = 1;
    sin.slot_ids = &b_slots;
    sin.row_counts = &b_rc;
    sout.out_tokens_cap = 1;
    sout.out_tokens = &b_out;
    for (0..2) |k| {
        const p = [_]u32{7 + @as(u32, @intCast(k))};
        const tok = [_]u32{v2_toks[k]};
        sin.pos_offsets = &p;
        sin.token_ids = &tok;
        try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    }

    const p9 = [_]u32{ 9, 9 };
    const t9 = [_]u32{ b_out[0], b_out[0] };
    sin.num_slots = 2;
    sin.total_tokens = 2;
    sin.slot_ids = &both_slots;
    sin.pos_offsets = &p9;
    sin.row_counts = &both_rc;
    sin.token_ids = &t9;
    sout.out_tokens_cap = 2;
    sout.out_tokens = &both_out;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    try t.expectEqual(both_out[0], both_out[1]);
}

test "MLX 8-bit capabilities report mlx_affine_8bit and RETURN_TOPK rejects top_k > vocab_size" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(aa, "/tmp/subframe_qwen35_mlx8_test_{d}", .{pid});
    const tmp_dir_z = try aa.dupeSentinel(u8, tmp_dir, 0);
    _ = std.c.mkdir(tmp_dir_z, 0o755);
    defer helpers.removeDirTree(t.allocator, tmp_dir);

    const cfg_json =
        \\{"quantization":{"group_size":8,"bits":8,"mode":"affine"},"tie_word_embeddings":true,
        \\ "text_config":{"num_hidden_layers":2,"hidden_size":16,"intermediate_size":32,"vocab_size":32,
        \\  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        \\  "linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":8,
        \\  "linear_value_head_dim":8,"linear_conv_kernel_dim":4,"max_position_embeddings":64,
        \\  "attn_output_gate":true,"full_attention_interval":2}}
    ;
    const cfg_path = try std.fmt.allocPrintSentinel(aa, "{s}/config.json", .{tmp_dir}, 0);
    {
        const fd = std.c.open(cfg_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);
        try helpers.writeAllFd(fd, cfg_json);
    }

    var entries: std.ArrayListUnmanaged(helpers.TensorEntry) = .empty;
    try appendMlx8Linear(aa, &entries, "language_model.model.embed_tokens", 32, 16, 8, 1);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.norm.weight", &.{16}, 1.0);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.input_layernorm.weight", &.{16}, 1.0);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.post_attention_layernorm.weight", &.{16}, 1.0);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_qkv", 48, 16, 8, 2);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_z", 16, 16, 8, 3);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_a", 2, 16, 8, 4);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.linear_attn.in_proj_b", 2, 16, 8, 5);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.linear_attn.out_proj", 16, 16, 8, 6);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.conv1d.weight", &.{ 48, 1, 4 }, 0.25);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.A_log", &.{2}, 0.1);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.dt_bias", &.{2}, 0.05);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.0.linear_attn.norm.weight", &.{8}, 1.0);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.mlp.gate_proj", 32, 16, 8, 7);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.mlp.up_proj", 32, 16, 8, 8);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.0.mlp.down_proj", 16, 32, 8, 9);

    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.1.input_layernorm.weight", &.{16}, 1.0);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.1.post_attention_layernorm.weight", &.{16}, 1.0);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.self_attn.q_proj", 32, 16, 8, 10);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.self_attn.k_proj", 8, 16, 8, 11);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.self_attn.v_proj", 8, 16, 8, 12);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.self_attn.o_proj", 16, 16, 8, 13);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.1.self_attn.q_norm.weight", &.{8}, 1.0);
    try helpers.appendBf16Vec(aa, &entries, "language_model.model.layers.1.self_attn.k_norm.weight", &.{8}, 1.0);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.mlp.gate_proj", 32, 16, 8, 14);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.mlp.up_proj", 32, 16, 8, 15);
    try appendMlx8Linear(aa, &entries, "language_model.model.layers.1.mlp.down_proj", 16, 32, 8, 16);

    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tmp_dir}, 0);
    try helpers.writeSafetensorsFile(aa, st_path, entries.items);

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

    // Verify capabilities JSON reports mlx_affine_8bit (not hardcoded 4bit).
    var cap_buf: [512]u8 = undefined;
    var cap_len: usize = 0;
    try t.expectEqual(abi.SF_OK, vt.core_capabilities_json.?(core_ptr, &cap_buf, cap_buf.len, &cap_len));
    try t.expect(std.mem.indexOf(u8, cap_buf[0..cap_len], "\"quantization\":\"mlx_affine_8bit\"") != null);

    // Verify RETURN_TOPK rejects top_k > vocab_size (64 > 32) with SF_ERR_INVALID_ARG.
    var slot_id: u32 = 0;
    try t.expectEqual(abi.SF_OK, vt.slot_alloc.?(core_ptr, &slot_id));
    const s_ids = [_]u32{slot_id};
    const pos = [_]u32{0};
    const rc = [_]u32{2};
    const toks = [_]u32{ 1, 2 };
    var out_tok = [_]u32{0};
    var top_ids: [128]u32 = undefined;
    var top_logits: [128]f32 = undefined;
    var row_lse: [2]f32 = undefined;

    var sin = std.mem.zeroes(abi.SfStepInput);
    sin.struct_size = @sizeOf(abi.SfStepInput);
    sin.abi_version = abi.SF_ABI_VERSION;
    sin.mode = abi.SF_STEP_PREFILL;
    sin.flags = abi.SF_STEP_FLAG_RETURN_TOPK | abi.SF_STEP_FLAG_ALL_ROW_LOGITS;
    sin.top_k = 64; // > vocab_size (32)
    sin.num_slots = 1;
    sin.total_tokens = 2;
    sin.slot_ids = &s_ids;
    sin.pos_offsets = &pos;
    sin.row_counts = &rc;
    sin.token_ids = &toks;

    var sout = std.mem.zeroes(abi.SfStepOutput);
    sout.struct_size = @sizeOf(abi.SfStepOutput);
    sout.abi_version = abi.SF_ABI_VERSION;
    sout.out_tokens_cap = 1;
    sout.out_tokens = &out_tok;
    sout.out_topk_rows_cap = 2;
    sout.out_top_ids = &top_ids;
    sout.out_top_logits = &top_logits;
    sout.out_row_lse = &row_lse;

    try t.expectEqual(abi.SF_ERR_INVALID_ARG, vt.step.?(core_ptr, &sin, &sout, null));

    // With valid top_k = 32 == vocab_size, the exact same step succeeds and produces finite LSE.
    sin.top_k = 32;
    try t.expectEqual(abi.SF_OK, vt.step.?(core_ptr, &sin, &sout, null));
    try t.expect(out_tok[0] < 32);
    try t.expectEqual(out_tok[0], top_ids[32]);
    try t.expect(std.math.isFinite(row_lse[0]) and std.math.isFinite(row_lse[1]));
}

test "detectPrefix recognizes model.language_model. and loads HF BF16 untied model.language_model.lm_head" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const pid = std.c.getpid();
    const tmp_dir = try std.fmt.allocPrint(aa, "/tmp/subframe_qwen35_hf_mlm_test_{d}", .{pid});
    const tmp_dir_z = try aa.dupeSentinel(u8, tmp_dir, 0);
    _ = std.c.mkdir(tmp_dir_z, 0o755);
    defer helpers.removeDirTree(t.allocator, tmp_dir);

    const cfg_json =
        \\{"tie_word_embeddings":false,
        \\ "text_config":{"num_hidden_layers":2,"hidden_size":16,"intermediate_size":32,"vocab_size":32,
        \\  "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,
        \\  "linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":8,
        \\  "linear_value_head_dim":8,"linear_conv_kernel_dim":4,"max_position_embeddings":64,
        \\  "attn_output_gate":true,"full_attention_interval":2}}
    ;
    const cfg_path = try std.fmt.allocPrintSentinel(aa, "{s}/config.json", .{tmp_dir}, 0);
    {
        const fd = std.c.open(cfg_path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.IoError;
        defer _ = std.c.close(fd);
        try helpers.writeAllFd(fd, cfg_json);
    }

    var entries: std.ArrayListUnmanaged(helpers.TensorEntry) = .empty;
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.embed_tokens.weight", 32, 16, 1);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.lm_head.weight", 32, 16, 99);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.norm.weight", &.{16}, 0.0);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.input_layernorm.weight", &.{16}, 0.0);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.post_attention_layernorm.weight", &.{16}, 0.0);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 48, 16, 3);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.linear_attn.in_proj_z.weight", 16, 16, 4);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.linear_attn.in_proj_a.weight", 2, 16, 5);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.linear_attn.in_proj_b.weight", 2, 16, 6);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.linear_attn.out_proj.weight", 16, 16, 7);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.linear_attn.conv1d.weight", &.{ 48, 1, 4 }, 0.25);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.linear_attn.A_log", &.{2}, 0.1);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.linear_attn.dt_bias", &.{2}, 0.05);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.0.linear_attn.norm.weight", &.{8}, 1.0);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.mlp.gate_proj.weight", 32, 16, 8);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.mlp.up_proj.weight", 32, 16, 9);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.0.mlp.down_proj.weight", 16, 32, 10);

    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.1.input_layernorm.weight", &.{16}, 0.0);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.1.post_attention_layernorm.weight", &.{16}, 0.0);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.self_attn.q_proj.weight", 32, 16, 11);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.self_attn.k_proj.weight", 8, 16, 12);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.self_attn.v_proj.weight", 8, 16, 13);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.self_attn.o_proj.weight", 16, 16, 14);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.1.self_attn.q_norm.weight", &.{8}, 0.0);
    try helpers.appendBf16Vec(aa, &entries, "model.language_model.layers.1.self_attn.k_norm.weight", &.{8}, 0.0);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.mlp.gate_proj.weight", 32, 16, 15);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.mlp.up_proj.weight", 32, 16, 16);
    try helpers.appendBf16Mat(aa, &entries, "model.language_model.layers.1.mlp.down_proj.weight", 16, 32, 17);

    const st_path = try std.fmt.allocPrintSentinel(aa, "{s}/model.safetensors", .{tmp_dir}, 0);
    try helpers.writeSafetensorsFile(aa, st_path, entries.items);

    var store = try st.ShardStore.openDir(t.allocator, tmp_dir);
    defer store.deinit();
    const detected = weights.detectPrefix(&store) orelse return error.TestUnexpectedResult;
    try t.expectEqualStrings("model.language_model.", detected);

    var cfg = try config.Config.loadFromDir(t.allocator, tmp_dir);
    var mw = try weights.ModelWeights.loadFromDir(t.allocator, &cfg, tmp_dir);
    defer mw.deinit();
    try t.expectEqual(@as(u32, abi.SF_FMT_BF16), mw.weight_format);
    try t.expect(cfg.norm_weight_shift);
    try t.expect(mw.embed_tokens.dense_bf16.bytes.ptr != mw.lm_head.dense_bf16.bytes.ptr);
}
