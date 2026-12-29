//! Unit tests for the Muse-Glimmer-30B-CUDA ABI layout, shared helpers, and CPU smoke core.
const std = @import("std");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");
const cpu = @import("cpu_smoke.zig");

test "ABI struct sizes match SubFrame v1.0-candidate contract" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(sf.SfIsaCaps));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(sf.SfDeviceCaps));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(sf.SfModelDesc));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(sf.SfSlotStats));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(sf.SfStepInput));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(sf.SfStepOutput));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(sf.SfStepTelemetry));
    try std.testing.expectEqual(@as(usize, 216), @sizeOf(sf.SfCoreVtableV1));
}

fn f32ToBf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

test "extractTopKAndLse returns descending logits and accurate FP64 LSE" {
    const logits = [_]u16{ f32ToBf16(1.0), f32ToBf16(4.0), f32ToBf16(-2.0), f32ToBf16(4.0), f32ToBf16(2.5) };
    var ids: [3]u32 = undefined;
    var vals: [3]f32 = undefined;
    const res = try h.extractTopKAndLse(&logits, 3, &ids, &vals);
    try std.testing.expectEqual(@as(u32, 1), res.argmax);
    try std.testing.expectEqual(@as(u32, 1), ids[0]);
    try std.testing.expectEqual(@as(u32, 3), ids[1]);
    try std.testing.expectEqual(@as(u32, 4), ids[2]);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), vals[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), vals[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), vals[2], 1e-6);
    try std.testing.expect(std.math.isFinite(res.lse));
    try std.testing.expect(res.lse > 4.6 and res.lse < 5.0);
}

test "walkGreedyTree follows matching child branch and emits bonus token" {
    const nodes = [_]u32{ 5, 10, 20, 30, 40 };
    const parents = [_]i32{ -1, 0, 0, 2, 3 };
    const picks = [_]u32{ 20, 99, 30, 40, 77 };
    var keep: [5]u32 = undefined;
    var out: [5]u32 = undefined;
    const walked = h.walkGreedyTree(&nodes, &parents, &picks, &keep, &out);
    try std.testing.expectEqual(@as(usize, 4), walked);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3, 4 }, keep[0..walked]);
    try std.testing.expectEqualSlices(u32, &.{ 20, 30, 40, 77 }, out[0..walked]);
}

test "CPU smoke core lifecycle, COW isolation, MTP parity, and sampling extension" {
    const vt = cpu.sf_core_export_v1();
    try std.testing.expectEqual(@as(u32, sf.SF_ABI_VERSION), vt.abi_version);
    try std.testing.expect(cpu.sf_core_query_extension_v1(sf.SF_EXT_SAMPLING_STEP_V1.ptr) != null);

    var isa: sf.SfIsaCaps = undefined;
    var dev: sf.SfDeviceCaps = undefined;
    try std.testing.expectEqual(sf.SF_OK, vt.probe_caps(0, &isa, &dev));
    try std.testing.expectEqual(sf.SF_BACKEND_CPU_MOCK, isa.backend_kind);

    var core: ?*sf.SfCore = null;
    const cparams = sf.SfCoreCreateParams{
        .struct_size = @sizeOf(sf.SfCoreCreateParams),
        .abi_version = sf.SF_ABI_VERSION,
        .device_index = 0,
        .max_batch_slots = 4,
        .max_seq_len = 256,
        .flags = 0,
        .topology = null,
        .core_options_json = null,
    };
    try std.testing.expectEqual(sf.SF_OK, vt.core_create(&cparams, &core));
    defer vt.core_destroy(core);

    const wparams = sf.SfWeightLoadParams{
        .struct_size = @sizeOf(sf.SfWeightLoadParams),
        .abi_version = sf.SF_ABI_VERSION,
        .flags = 0,
        ._pad0 = 0,
        .model_dir = "mock/weights",
        .aux_dir = null,
        .spill_dir = null,
    };
    try std.testing.expectEqual(sf.SF_OK, vt.core_load_weights(core, &wparams));

    var s0: u32 = sf.SF_INVALID_SLOT_ID;
    try std.testing.expectEqual(sf.SF_OK, vt.slot_alloc(core, &s0));

    const prompt = [_]u32{ 1, 2, 3, 4 };
    var p_tok = [_]u32{0};
    const p_in = sf.SfStepInput{
        .struct_size = @sizeOf(sf.SfStepInput),
        .abi_version = sf.SF_ABI_VERSION,
        .mode = sf.SF_STEP_PREFILL,
        .flags = sf.SF_STEP_FLAG_DETERMINISTIC,
        .num_slots = 1,
        .total_tokens = prompt.len,
        .top_k = 0,
        ._pad0 = 0,
        .slot_ids = &[_]u32{s0},
        .pos_offsets = &[_]u32{0},
        .row_counts = &[_]u32{prompt.len},
        .token_ids = &prompt,
        .vision_span_counts = null,
        .vision_spans = null,
    };
    var p_out = sf.SfStepOutput{
        .struct_size = @sizeOf(sf.SfStepOutput),
        .abi_version = sf.SF_ABI_VERSION,
        .out_tokens_cap = 1,
        .out_topk_rows_cap = 0,
        .out_tokens = &p_tok,
        .out_accepted_counts = null,
        .out_top_ids = null,
        .out_top_logits = null,
        .out_row_lse = null,
    };
    try std.testing.expectEqual(sf.SF_OK, vt.step(core, &p_in, &p_out, null));

    var s1: u32 = sf.SF_INVALID_SLOT_ID;
    try std.testing.expectEqual(sf.SF_OK, vt.slot_clone_cow(core, s0, 4, &s1));

    var mtp_toks = [_]u32{ 0, 0, 0, 0 };
    var mtp_acc = [_]u32{0};
    const m_in = sf.SfStepInput{
        .struct_size = @sizeOf(sf.SfStepInput),
        .abi_version = sf.SF_ABI_VERSION,
        .mode = sf.SF_STEP_DECODE,
        .flags = sf.SF_STEP_FLAG_DETERMINISTIC | sf.SF_STEP_FLAG_USE_MTP,
        .num_slots = 1,
        .total_tokens = 1,
        .top_k = 0,
        ._pad0 = 0,
        .slot_ids = &[_]u32{s0},
        .pos_offsets = &[_]u32{4},
        .row_counts = &[_]u32{1},
        .token_ids = &p_tok,
        .vision_span_counts = null,
        .vision_spans = null,
    };
    var m_out = sf.SfStepOutput{
        .struct_size = @sizeOf(sf.SfStepOutput),
        .abi_version = sf.SF_ABI_VERSION,
        .out_tokens_cap = mtp_toks.len,
        .out_topk_rows_cap = 0,
        .out_tokens = &mtp_toks,
        .out_accepted_counts = &mtp_acc,
        .out_top_ids = null,
        .out_top_logits = null,
        .out_row_lse = null,
    };
    try std.testing.expectEqual(sf.SF_OK, vt.step(core, &m_in, &m_out, null));
    try std.testing.expect(mtp_acc[0] >= 1 and mtp_acc[0] <= 3);

    var feed = p_tok[0];
    var pos: u32 = 4;
    for (0..mtp_acc[0]) |i| {
        var plain_tok = [_]u32{0};
        const d_in = sf.SfStepInput{
            .struct_size = @sizeOf(sf.SfStepInput),
            .abi_version = sf.SF_ABI_VERSION,
            .mode = sf.SF_STEP_DECODE,
            .flags = sf.SF_STEP_FLAG_DETERMINISTIC,
            .num_slots = 1,
            .total_tokens = 1,
            .top_k = 0,
            ._pad0 = 0,
            .slot_ids = &[_]u32{s1},
            .pos_offsets = &[_]u32{pos},
            .row_counts = &[_]u32{1},
            .token_ids = &[_]u32{feed},
            .vision_span_counts = null,
            .vision_spans = null,
        };
        var d_out = sf.SfStepOutput{
            .struct_size = @sizeOf(sf.SfStepOutput),
            .abi_version = sf.SF_ABI_VERSION,
            .out_tokens_cap = 1,
            .out_topk_rows_cap = 0,
            .out_tokens = &plain_tok,
            .out_accepted_counts = null,
            .out_top_ids = null,
            .out_top_logits = null,
            .out_row_lse = null,
        };
        try std.testing.expectEqual(sf.SF_OK, vt.step(core, &d_in, &d_out, null));
        try std.testing.expectEqual(mtp_toks[i], plain_tok[0]);
        feed = plain_tok[0];
        pos += 1;
    }
}
