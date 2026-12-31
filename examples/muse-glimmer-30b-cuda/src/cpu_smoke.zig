//! Deterministic CPU smoke core for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2.
//! Implements the full SubFrame v1.0-candidate C11 Model Core ABI + sampling_step extension
//! with synthetic weights so CPU-only CI can run `subframe check-abi` and `subframe kl-eval`.
const std = @import("std");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");

const MAX_SLOTS: u32 = 32;
const DEFAULT_SLOTS: u32 = 8;
const DEFAULT_SEQ_LEN: u32 = 4096;
const VOCAB: u32 = 256;
const KV_PAGE_TOKENS: u32 = 16;
const MAX_DRAFT_WIDTH: u32 = 15;
const LAYERS: u32 = 4;
const SOFTCAP: f32 = 20.0;

const Slot = struct {
    active: bool = false,
    tokens: []u32 = &.{},
    len: u32 = 0,
    snap_len: u32 = 0,
    has_snap: bool = false,
    verify_base: u32 = 0,
    pending_verify_rows: u32 = 0,
    draft_len: u32 = 0,
};

const DrafterState = struct { max_width: u32 = MAX_DRAFT_WIDTH };

const CoreState = struct {
    gpa: std.mem.Allocator,
    max_slots: u32,
    max_seq_len: u32,
    loaded: bool = false,
    slots: [MAX_SLOTS]Slot = @splat(.{}),
    drafter: ?*DrafterState = null,
    last_err: [256]u8 = @splat(0),

    fn deinitSlots(self: *CoreState) void {
        for (&self.slots) |*sl| {
            if (sl.tokens.len > 0) self.gpa.free(sl.tokens);
            sl.* = .{};
        }
    }
};

threadlocal var g_last_err: [256]u8 = @splat(0);

fn asState(core: ?*sf.SfCore) ?*CoreState {
    return if (core) |p| @ptrCast(@alignCast(p)) else null;
}
fn asConstState(core: ?*const sf.SfCore) ?*const CoreState {
    return if (core) |p| @ptrCast(@alignCast(p)) else null;
}

fn mix64(x_in: u64) u64 {
    var x = x_in +% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

fn f32ToBf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

fn synthLogits(prefix_tokens: []const u32, out_bf16: *[VOCAB]u16) u32 {
    var base: u64 = 0x517cc1b727220a95;
    for (prefix_tokens, 0..) |tok, i| {
        base = mix64(base ^ (@as(u64, tok) +% @as(u64, @intCast(i)) *% 0x100000001b3));
    }
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..VOCAB) |v| {
        const z = mix64(base ^ (@as(u64, @intCast(v)) *% 0x9e3779b97f4a7c15));
        const u: f64 = @as(f64, @floatFromInt(z >> 11)) * (1.0 / 9007199254740992.0);
        const raw: f32 = @floatCast((u - 0.5) * 16.0);
        const bits = f32ToBf16(SOFTCAP * std.math.tanh(raw / SOFTCAP));
        const logit = h.bf16ToF32(bits);
        out_bf16[v] = bits;
        if (logit > best_val) {
            best_val = logit;
            best_id = @intCast(v);
        }
    }
    return best_id;
}

fn sampleLogits(bf16_row: *const [VOCAB]u16, sp: sf.SfSlotSamplingParamsV1, pos: u32) u32 {
    if (sp.temperature <= 0.0) {
        var best: u32 = 0;
        var bv: f32 = -std.math.inf(f32);
        for (bf16_row, 0..) |bits, i| {
            const v = h.bf16ToF32(bits);
            if (v > bv) {
                bv = v;
                best = @intCast(i);
            }
        }
        return best;
    }
    const inv_t: f64 = 1.0 / @as(f64, @floatCast(sp.temperature));
    var max_v: f64 = -std.math.inf(f64);
    for (bf16_row) |bits| max_v = @max(max_v, @as(f64, h.bf16ToF32(bits)) * inv_t);
    var probs: [VOCAB]f64 = undefined;
    var sum: f64 = 0.0;
    for (bf16_row, 0..) |bits, i| {
        const e = @exp(@as(f64, h.bf16ToF32(bits)) * inv_t - max_v);
        probs[i] = e;
        sum += e;
    }
    const r_bits = mix64(sp.seed ^ (@as(u64, pos) *% 0x9e3779b97f4a7c15));
    const u = (@as(f64, @floatFromInt(r_bits >> 11)) * (1.0 / 9007199254740992.0)) * sum;
    var acc: f64 = 0.0;
    for (probs, 0..) |p, i| {
        acc += p;
        if (acc >= u) return @intCast(i);
    }
    return VOCAB - 1;
}

fn probeCapsFn(device_index: u32, out_isa: ?*sf.SfIsaCaps, out_dev: ?*sf.SfDeviceCaps) callconv(.c) sf.SfStatus {
    g_last_err[0] = 0;
    const isa = out_isa orelse return sf.SF_ERR_INVALID_ARG;
    const dev = out_dev orelse return sf.SF_ERR_INVALID_ARG;
    if (device_index != 0) {
        h.copyCstr(&g_last_err, "CPU smoke core only supports device_index 0");
        return sf.SF_ERR_INVALID_ARG;
    }
    isa.* = .{ .struct_size = @sizeOf(sf.SfIsaCaps), .abi_version = sf.SF_ABI_VERSION, .backend_kind = sf.SF_BACKEND_CPU_MOCK, .arch_id = 0, .arch_variant = 0, .wave_size = 1, .feature_flags = 0 };
    dev.* = std.mem.zeroes(sf.SfDeviceCaps);
    dev.struct_size = @sizeOf(sf.SfDeviceCaps);
    dev.abi_version = sf.SF_ABI_VERSION;
    dev.sm_or_cu_count = 1;
    dev.vram_bytes = 512 * 1024 * 1024;
    h.copyCstr(&dev.device_name, "muse-glimmer-30b-cuda-cpu-smoke");
    return sf.SF_OK;
}

fn coreCreateFn(params_opt: ?*const sf.SfCoreCreateParams, out_core: ?*?*sf.SfCore) callconv(.c) sf.SfStatus {
    g_last_err[0] = 0;
    const p = params_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_core orelse return sf.SF_ERR_INVALID_ARG;
    if (p.struct_size < @sizeOf(sf.SfCoreCreateParams)) return sf.SF_ERR_INVALID_ARG;
    if ((p.abi_version >> 16) != sf.SF_ABI_VERSION_MAJOR) return sf.SF_ERR_ABI_MISMATCH;
    if (p.device_index != 0) return sf.SF_ERR_INVALID_ARG;

    const gpa = std.heap.c_allocator;
    const st = gpa.create(CoreState) catch return sf.SF_ERR_OUT_OF_MEMORY;
    const max_slots: u32 = if (p.max_batch_slots == 0) DEFAULT_SLOTS else @min(p.max_batch_slots, MAX_SLOTS);
    const max_seq: u32 = if (p.max_seq_len == 0) DEFAULT_SEQ_LEN else p.max_seq_len;
    st.* = .{ .gpa = gpa, .max_slots = max_slots, .max_seq_len = max_seq };
    out.* = @ptrCast(st);
    return sf.SF_OK;
}

fn coreLoadWeightsFn(core: ?*sf.SfCore, params_opt: ?*const sf.SfWeightLoadParams) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const p = params_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (p.struct_size < @sizeOf(sf.SfWeightLoadParams)) return sf.SF_ERR_INVALID_ARG;
    if ((p.abi_version >> 16) != sf.SF_ABI_VERSION_MAJOR) return sf.SF_ERR_ABI_MISMATCH;
    st.deinitSlots();
    st.loaded = true;
    return sf.SF_OK;
}

fn coreDescribeFn(core: ?*const sf.SfCore, out_desc: ?*sf.SfModelDesc) callconv(.c) sf.SfStatus {
    const st = asConstState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const d = out_desc orelse return sf.SF_ERR_INVALID_ARG;
    d.* = .{
        .struct_size = @sizeOf(sf.SfModelDesc), .abi_version = sf.SF_ABI_VERSION,
        .execution_kind = sf.SF_EXEC_CAUSAL_LM, .weight_format = sf.SF_FMT_NVFP4,
        .physical_layers = LAYERS, .execution_steps = LAYERS, .vocab_size = VOCAB,
        .max_seq_len = st.max_seq_len, .kv_page_tokens = KV_PAGE_TOKENS,
        .max_batch_slots = st.max_slots, .max_draft_width = MAX_DRAFT_WIDTH,
        .vision_placement = sf.SF_VISION_NONE, .state_flags = sf.SF_STATE_PAGED_KV,
        .core_cap_flags = sf.SF_CORE_CAP_SLOT_COW | sf.SF_CORE_CAP_IN_MODEL_MTP | sf.SF_CORE_CAP_EXT_DRAFTER | sf.SF_CORE_CAP_LOGITS_TOPK | sf.SF_CORE_CAP_BATCHED_PREFILL | sf.SF_CORE_CAP_DETERMINISTIC,
        .weights_bytes = 64 * 1024, .kv_pool_bytes = @as(u64, st.max_slots) * @as(u64, st.max_seq_len) * 4,
        .recurrent_pool_bytes = 0, .scratch_arena_bytes = 0, .model_id = @splat(0),
    };
    h.copyCstr(&d.model_id, "muse-glimmer-30b-cuda");
    return sf.SF_OK;
}

fn coreCapabilitiesJsonFn(core: ?*const sf.SfCore, buf: ?[*]u8, buf_cap: usize, out_len: ?*usize) callconv(.c) sf.SfStatus {
    const st = asConstState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return sf.SF_ERR_INVALID_ARG;
    var tmp: [512]u8 = undefined;
    const json = std.fmt.bufPrint(
        &tmp,
        "{{\"core\":\"muse-glimmer-30b-cuda\",\"backend\":\"cpu_smoke\",\"quant\":\"modelopt-nvfp4\",\"max_slots\":{d},\"max_seq_len\":{d},\"dflash2_tree_mtp\":true}}",
        .{ st.max_slots, st.max_seq_len },
    ) catch return sf.SF_ERR_INTERNAL;
    len_out.* = json.len;
    const dst = buf orelse return sf.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < json.len + 1) return sf.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..json.len], json);
    dst[json.len] = 0;
    return sf.SF_OK;
}

fn coreDestroyFn(core: ?*sf.SfCore) callconv(.c) void {
    const st = asState(core) orelse return;
    if (st.drafter) |dr| st.gpa.destroy(dr);
    st.deinitSlots();
    st.gpa.destroy(st);
}

fn coreLastErrorFn(core: ?*const sf.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |st| return @ptrCast(&st.last_err);
    return @ptrCast(&g_last_err);
}

fn slotAllocFn(core: ?*sf.SfCore, out_slot_id: ?*u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return sf.SF_ERR_INVALID_ARG;
    if (!st.loaded) return sf.SF_ERR_INTERNAL;
    for (0..st.max_slots) |i| {
        if (!st.slots[i].active) {
            const buf = st.gpa.alloc(u32, st.max_seq_len) catch return sf.SF_ERR_OUT_OF_MEMORY;
            st.slots[i] = .{ .active = true, .tokens = buf, .len = 0 };
            out.* = @intCast(i);
            return sf.SF_OK;
        }
    }
    return sf.SF_ERR_NO_FREE_SLOTS;
}

fn slotFreeFn(core: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    if (st.slots[slot_id].tokens.len > 0) st.gpa.free(st.slots[slot_id].tokens);
    st.slots[slot_id] = .{};
    return sf.SF_OK;
}

fn slotResetFn(core: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.slots[slot_id].len = 0;
    st.slots[slot_id].snap_len = 0;
    st.slots[slot_id].has_snap = false;
    st.slots[slot_id].verify_base = 0;
    st.slots[slot_id].pending_verify_rows = 0;
    st.slots[slot_id].draft_len = 0;
    return sf.SF_OK;
}

fn slotCloneCowFn(core: ?*sf.SfCore, src_id: u32, prefix_tokens: u32, out_dst: ?*u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_dst orelse return sf.SF_ERR_INVALID_ARG;
    if (src_id >= st.max_slots or !st.slots[src_id].active) return sf.SF_ERR_INVALID_SLOT;
    if (prefix_tokens > st.slots[src_id].len) return sf.SF_ERR_INVALID_ARG;
    var dst_id: u32 = 0;
    const rc = slotAllocFn(core, &dst_id);
    if (rc != sf.SF_OK) return rc;
    @memcpy(st.slots[dst_id].tokens[0..prefix_tokens], st.slots[src_id].tokens[0..prefix_tokens]);
    st.slots[dst_id].len = prefix_tokens;
    st.slots[dst_id].draft_len = prefix_tokens;
    out.* = dst_id;
    return sf.SF_OK;
}

fn slotSnapshotFn(core: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.slots[slot_id].snap_len = st.slots[slot_id].len;
    st.slots[slot_id].has_snap = true;
    return sf.SF_OK;
}

fn slotCommitBatchFn(core: ?*sf.SfCore, slot_ids_opt: ?[*]const u32, acc_opt: ?[*]const u32, num_slots: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return sf.SF_OK;
    const sids = slot_ids_opt orelse return sf.SF_ERR_INVALID_ARG;
    const acc = acc_opt orelse return sf.SF_ERR_INVALID_ARG;
    var seen: [MAX_SLOTS]bool = @splat(false);
    for (0..num_slots) |i| {
        const sid = sids[i];
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
        if (seen[sid]) return sf.SF_ERR_INVALID_ARG;
        seen[sid] = true;
        const sl = &st.slots[sid];
        if (sl.pending_verify_rows == 0 or acc[i] > sl.pending_verify_rows) return sf.SF_ERR_INVALID_ARG;
    }
    for (0..num_slots) |i| {
        const sl = &st.slots[sids[i]];
        sl.len = sl.verify_base + acc[i];
        sl.pending_verify_rows = 0;
        sl.has_snap = false;
    }
    return sf.SF_OK;
}

fn slotRollbackFn(core: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    const sl = &st.slots[slot_id];
    if (sl.pending_verify_rows > 0) {
        sl.len = sl.verify_base;
        sl.pending_verify_rows = 0;
    } else if (sl.has_snap) {
        sl.len = sl.snap_len;
        sl.has_snap = false;
    }
    return sf.SF_OK;
}

fn slotSpillFn(core: ?*sf.SfCore, _: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    h.copyCstr(&st.last_err, "slot_spill unsupported");
    return sf.SF_ERR_UNSUPPORTED;
}

fn slotRestoreFn(core: ?*sf.SfCore, _: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    h.copyCstr(&st.last_err, "slot_restore unsupported");
    return sf.SF_ERR_UNSUPPORTED;
}

fn slotStatsFn(core: ?*const sf.SfCore, out_stats: ?*sf.SfSlotStats) callconv(.c) sf.SfStatus {
    const st = asConstState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const s = out_stats orelse return sf.SF_ERR_INVALID_ARG;
    var active: u32 = 0;
    var pages_used: u32 = 0;
    for (0..st.max_slots) |i| {
        if (st.slots[i].active) {
            active += 1;
            pages_used += (st.slots[i].len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
        }
    }
    s.* = .{
        .struct_size = @sizeOf(sf.SfSlotStats),
        .abi_version = sf.SF_ABI_VERSION,
        .active_slots = active,
        .free_slots = st.max_slots - active,
        .kv_pages_used = pages_used,
        .kv_pages_total = st.max_slots * ((st.max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS),
        .spilled_slots = 0,
        ._pad0 = 0,
    };
    return sf.SF_OK;
}

fn stepImpl(
    core: ?*sf.SfCore,
    in_opt: ?*const sf.SfStepInput,
    samp_opt: ?[*]const sf.SfSlotSamplingParamsV1,
    out_opt: ?*sf.SfStepOutput,
    tel_opt: ?*sf.SfStepTelemetry,
) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const inp = in_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (!st.loaded) return sf.SF_ERR_INTERNAL;
    if (inp.struct_size < @sizeOf(sf.SfStepInput) or out.struct_size < @sizeOf(sf.SfStepOutput)) return sf.SF_ERR_INVALID_ARG;
    if ((inp.abi_version >> 16) != sf.SF_ABI_VERSION_MAJOR or (out.abi_version >> 16) != sf.SF_ABI_VERSION_MAJOR) return sf.SF_ERR_ABI_MISMATCH;
    if (inp.num_slots == 0 or inp.num_slots > st.max_slots) return sf.SF_ERR_INVALID_ARG;

    const slot_ids = inp.slot_ids orelse return sf.SF_ERR_INVALID_ARG;
    const pos_offsets = inp.pos_offsets orelse return sf.SF_ERR_INVALID_ARG;
    const row_counts = inp.row_counts orelse return sf.SF_ERR_INVALID_ARG;
    const token_ids = inp.token_ids orelse return sf.SF_ERR_INVALID_ARG;

    const KNOWN_FLAGS: u32 = sf.SF_STEP_FLAG_DETERMINISTIC | sf.SF_STEP_FLAG_USE_MTP | sf.SF_STEP_FLAG_RETURN_TOPK | sf.SF_STEP_FLAG_CAPTURE_PHASE | sf.SF_STEP_FLAG_ALL_ROW_LOGITS | sf.SF_STEP_FLAG_PREFILL_NO_LOGITS;
    if ((inp.flags & ~KNOWN_FLAGS) != 0) return sf.SF_ERR_UNSUPPORTED;
    const use_mtp = (inp.flags & sf.SF_STEP_FLAG_USE_MTP) != 0 and inp.mode == sf.SF_STEP_DECODE;
    const want_topk = (inp.flags & sf.SF_STEP_FLAG_RETURN_TOPK) != 0;
    const all_rows = (inp.flags & sf.SF_STEP_FLAG_ALL_ROW_LOGITS) != 0;
    const no_logits = (inp.flags & sf.SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0 and inp.mode == sf.SF_STEP_PREFILL;

    if (inp.mode > sf.SF_STEP_VERIFY_REPLAY) return sf.SF_ERR_INVALID_ARG;
    var seen: [MAX_SLOTS]bool = @splat(false);
    var sum_rows: u32 = 0;
    for (0..inp.num_slots) |j| {
        const sid = slot_ids[j];
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
        if (seen[sid]) return sf.SF_ERR_INVALID_ARG;
        seen[sid] = true;
        const rc = row_counts[j];
        if (rc == 0 or pos_offsets[j] + rc > st.max_seq_len) return sf.SF_ERR_INVALID_ARG;
        if (inp.mode == sf.SF_STEP_DECODE and rc != 1) return sf.SF_ERR_INVALID_ARG;
        sum_rows += rc;
    }
    if (sum_rows != inp.total_tokens) return sf.SF_ERR_INVALID_ARG;

    const mtp_emit: u32 = 3;
    const need_tokens: u32 = if (no_logits) 0 else if (use_mtp) inp.num_slots * mtp_emit else if (inp.mode == sf.SF_STEP_VERIFY_REPLAY) sum_rows else inp.num_slots;
    if (need_tokens > 0 and (out.out_tokens == null or out.out_tokens_cap < need_tokens)) return sf.SF_ERR_BUFFER_TOO_SMALL;
    if (use_mtp and out.out_accepted_counts == null) return sf.SF_ERR_INVALID_ARG;

    const need_topk: u32 = if (!want_topk or no_logits) 0 else if (inp.mode == sf.SF_STEP_VERIFY_REPLAY or all_rows) sum_rows else inp.num_slots;
    if (need_topk > 0) {
        if (inp.top_k == 0 or inp.top_k > VOCAB) return sf.SF_ERR_INVALID_ARG;
        if (out.out_topk_rows_cap < need_topk or out.out_top_ids == null or out.out_top_logits == null or out.out_row_lse == null) {
            return sf.SF_ERR_BUFFER_TOO_SMALL;
        }
    }

    var tok_cursor: usize = 0;
    var out_tok_cursor: usize = 0;
    var out_topk_cursor: usize = 0;
    var logits_bf16: [VOCAB]u16 = undefined;

    for (0..inp.num_slots) |j| {
        const sl = &st.slots[slot_ids[j]];
        var cur_pos = pos_offsets[j];
        const rc = row_counts[j];
        if (inp.mode == sf.SF_STEP_VERIFY_REPLAY) {
            sl.verify_base = cur_pos;
            sl.pending_verify_rows = rc;
        } else {
            sl.pending_verify_rows = 0;
        }
        const emit_tok_each = (inp.mode == sf.SF_STEP_VERIFY_REPLAY);
        const emit_topk_each = (inp.mode == sf.SF_STEP_VERIFY_REPLAY or all_rows);
        for (0..rc) |r| {
            sl.tokens[cur_pos] = token_ids[tok_cursor + r] % VOCAB;
            cur_pos += 1;
            sl.len = cur_pos;
            const is_last = (r + 1 == rc);
            if (!no_logits and (emit_tok_each or emit_topk_each or is_last)) {
                const greedy = synthLogits(sl.tokens[0..sl.len], &logits_bf16);
                const chosen = if (samp_opt) |sp| sampleLogits(&logits_bf16, sp[j], cur_pos) else greedy;
                if (emit_tok_each or is_last) {
                    out.out_tokens.?[out_tok_cursor] = chosen;
                    out_tok_cursor += 1;
                }
                if (want_topk and (emit_topk_each or is_last)) {
                    const k = inp.top_k;
                    const res = h.extractTopKAndLse(&logits_bf16, k, out.out_top_ids.?[out_topk_cursor * k ..][0..k], out.out_top_logits.?[out_topk_cursor * k ..][0..k]) catch return sf.SF_ERR_INTERNAL;
                    out.out_row_lse.?[out_topk_cursor] = res.lse;
                    out_topk_cursor += 1;
                }
                if (use_mtp and is_last) {
                    var emitted: u32 = 1;
                    var prev = chosen;
                    while (emitted < mtp_emit and sl.len < st.max_seq_len) : (emitted += 1) {
                        sl.tokens[sl.len] = prev;
                        sl.len += 1;
                        const ng = synthLogits(sl.tokens[0..sl.len], &logits_bf16);
                        const nt = if (samp_opt) |sp| sampleLogits(&logits_bf16, sp[j], sl.len) else ng;
                        out.out_tokens.?[out_tok_cursor] = nt;
                        out_tok_cursor += 1;
                        prev = nt;
                    }
                    out.out_accepted_counts.?[j] = emitted;
                }
            }
        }
        tok_cursor += rc;
    }

    if (tel_opt) |tel| if (tel.struct_size >= @sizeOf(sf.SfStepTelemetry)) {
        tel.graphs_replayed = 0;
        tel.total_launches = LAYERS;
        tel.kv_pages_used = 0;
        tel.phases_written = 0;
        tel.core_host_ns = 1000;
        tel.gpu_step_ns = 0;
    };
    return sf.SF_OK;
}

fn stepFn(core: ?*sf.SfCore, in_opt: ?*const sf.SfStepInput, out_opt: ?*sf.SfStepOutput, tel_opt: ?*sf.SfStepTelemetry) callconv(.c) sf.SfStatus {
    return stepImpl(core, in_opt, null, out_opt, tel_opt);
}

fn stepSampledFn(core: ?*sf.SfCore, in_opt: ?*const sf.SfStepInput, samp_opt: ?[*]const sf.SfSlotSamplingParamsV1, out_opt: ?*sf.SfStepOutput, tel_opt: ?*sf.SfStepTelemetry) callconv(.c) sf.SfStatus {
    return stepImpl(core, in_opt, samp_opt, out_opt, tel_opt);
}

fn draftLoadFn(core: ?*sf.SfCore, params_opt: ?*const sf.SfDraftLoadParams, out_dr: ?*?*sf.SfDrafter, out_desc: ?*sf.SfDrafterDesc) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const p = params_opt orelse return sf.SF_ERR_INVALID_ARG;
    const dr_out = out_dr orelse return sf.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return sf.SF_ERR_INVALID_ARG;
    if (p.struct_size < @sizeOf(sf.SfDraftLoadParams)) return sf.SF_ERR_INVALID_ARG;
    if (st.drafter) |old| st.gpa.destroy(old);
    const dr = st.gpa.create(DrafterState) catch return sf.SF_ERR_OUT_OF_MEMORY;
    const w = if (p.max_draft_width == 0) MAX_DRAFT_WIDTH else @min(p.max_draft_width, MAX_DRAFT_WIDTH);
    dr.* = .{ .max_width = w };
    st.drafter = dr;
    dr_out.* = @ptrCast(dr);
    desc.* = .{
        .struct_size = @sizeOf(sf.SfDrafterDesc),
        .abi_version = sf.SF_ABI_VERSION,
        .max_draft_width = w,
        .step1_width = w,
        .est_draft_us = 250,
        .drafter_flags = sf.SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB | sf.SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT | sf.SF_DRAFTER_FLAG_EMITS_CONFIDENCES,
    };
    return sf.SF_OK;
}

fn draftDestroyFn(core: ?*sf.SfCore, dr_opt: ?*sf.SfDrafter) callconv(.c) void {
    const st = asState(core) orelse return;
    if (dr_opt != null) if (st.drafter) |dr| {
        st.gpa.destroy(dr);
        st.drafter = null;
    };
}
fn draftResetSlotFn(core: ?*sf.SfCore, _: ?*sf.SfDrafter, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.slots[slot_id].draft_len = 0;
    return sf.SF_OK;
}
fn draftCloneSlotFn(core: ?*sf.SfCore, _: ?*sf.SfDrafter, src_id: u32, dst_id: u32, prefix_tokens: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (src_id >= st.max_slots or !st.slots[src_id].active) return sf.SF_ERR_INVALID_SLOT;
    if (dst_id >= st.max_slots or !st.slots[dst_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.slots[dst_id].draft_len = prefix_tokens;
    return sf.SF_OK;
}
fn draftAbsorbFn(core: ?*sf.SfCore, _: ?*sf.SfDrafter, slot_ids_opt: ?[*]const u32, acc_opt: ?[*]const u32, num_slots: u32) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return sf.SF_OK;
    const sids = slot_ids_opt orelse return sf.SF_ERR_INVALID_ARG;
    const acc = acc_opt orelse return sf.SF_ERR_INVALID_ARG;
    for (0..num_slots) |j| {
        const sid = sids[j];
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
        st.slots[sid].draft_len += acc[j];
    }
    return sf.SF_OK;
}

fn draftProposeFn(core: ?*sf.SfCore, _: ?*sf.SfDrafter, in_opt: ?*const sf.SfDraftProposeInput, out_opt: ?*sf.SfDraftProposeOutput) callconv(.c) sf.SfStatus {
    const st = asState(core) orelse return sf.SF_ERR_INVALID_ARG;
    const inp = in_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_opt orelse return sf.SF_ERR_INVALID_ARG;
    const sids = inp.slot_ids orelse return sf.SF_ERR_INVALID_ARG;
    const anchors = inp.anchor_tokens orelse return sf.SF_ERR_INVALID_ARG;
    const widths = inp.target_widths orelse return sf.SF_ERR_INVALID_ARG;
    const out_toks = out.out_draft_tokens orelse return sf.SF_ERR_INVALID_ARG;
    const out_w = out.out_widths orelse return sf.SF_ERR_INVALID_ARG;

    var cursor: u32 = 0;
    var tmp_toks: [MAX_DRAFT_WIDTH + 1]u32 = undefined;
    var logits_bf16: [VOCAB]u16 = undefined;
    for (0..inp.num_slots) |j| {
        const sid = sids[j];
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
        const w = @min(widths[j], MAX_DRAFT_WIDTH);
        if (cursor + w > out.out_tokens_cap) return sf.SF_ERR_BUFFER_TOO_SMALL;
        const sl = &st.slots[sid];
        var cur = anchors[j] % VOCAB;
        for (0..w) |k| {
            tmp_toks[k] = cur;
            const n = @min(sl.len, 16);
            var hbuf: [32]u32 = undefined;
            @memcpy(hbuf[0..n], sl.tokens[sl.len - n .. sl.len]);
            @memcpy(hbuf[n .. n + k + 1], tmp_toks[0 .. k + 1]);
            cur = synthLogits(hbuf[0 .. n + k + 1], &logits_bf16);
            out_toks[cursor + k] = cur;
            if (out.out_confidences) |confs| confs[cursor + k] = 0.85;
        }
        out_w[j] = w;
        cursor += w;
    }
    return sf.SF_OK;
}

fn draftSpillFn(core: ?*sf.SfCore, dr: ?*sf.SfDrafter, _: u32) callconv(.c) sf.SfStatus {
    if (asState(core) == null or dr == null) return sf.SF_ERR_INVALID_ARG;
    return sf.SF_ERR_UNSUPPORTED;
}
fn draftRestoreFn(core: ?*sf.SfCore, dr: ?*sf.SfDrafter, _: u32) callconv(.c) sf.SfStatus {
    if (asState(core) == null or dr == null) return sf.SF_ERR_INVALID_ARG;
    return sf.SF_ERR_UNSUPPORTED;
}

const VTABLE: sf.SfCoreVtableV1 = .{
    .struct_size = @sizeOf(sf.SfCoreVtableV1), .abi_version = sf.SF_ABI_VERSION,
    .probe_caps = probeCapsFn, .core_create = coreCreateFn, .core_load_weights = coreLoadWeightsFn,
    .core_describe = coreDescribeFn, .core_capabilities_json = coreCapabilitiesJsonFn,
    .core_destroy = coreDestroyFn, .core_last_error = coreLastErrorFn,
    .slot_alloc = slotAllocFn, .slot_free = slotFreeFn, .slot_reset = slotResetFn,
    .slot_clone_cow = slotCloneCowFn, .slot_snapshot = slotSnapshotFn,
    .slot_commit_batch = slotCommitBatchFn, .slot_rollback = slotRollbackFn,
    .slot_spill = slotSpillFn, .slot_restore = slotRestoreFn, .slot_stats = slotStatsFn,
    .step = stepFn, .draft_load = draftLoadFn, .draft_destroy = draftDestroyFn,
    .draft_reset_slot = draftResetSlotFn, .draft_clone_slot = draftCloneSlotFn,
    .draft_absorb = draftAbsorbFn, .draft_propose = draftProposeFn,
    .draft_spill = draftSpillFn, .draft_restore = draftRestoreFn,
    .vision_encode = null, .vision_span_free = null,
};
pub export fn sf_core_export_v1() callconv(.c) *const sf.SfCoreVtableV1 { return &VTABLE; }

const SAMPLING_STEP_EXT: sf.SfSamplingStepExtV1 = .{
    .header = .{ .struct_size = @sizeOf(sf.SfSamplingStepExtV1), .abi_version = sf.SF_ABI_VERSION },
    .step_sampled = stepSampledFn,
};
pub export fn sf_core_query_extension_v1(ext_id_opt: ?[*:0]const u8) callconv(.c) ?*const anyopaque {
    const ext_id = ext_id_opt orelse return null;
    return if (std.mem.eql(u8, std.mem.span(ext_id), sf.SF_EXT_SAMPLING_STEP_V1)) @ptrCast(&SAMPLING_STEP_EXT) else null;
}
