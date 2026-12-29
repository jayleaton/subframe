const std = @import("std");
const abi = @import("subframe_abi");

const MAX_SLOTS: usize = 16;
const VOCAB_SIZE: u32 = 32_768;
const MAX_SEQ_LEN: u32 = 4096;
const SUPPORTED_STEP_FLAGS: u32 =
    abi.SF_STEP_FLAG_DETERMINISTIC | abi.SF_STEP_FLAG_CAPTURE_PHASE | abi.SF_STEP_FLAG_PREFILL_NO_LOGITS;
const SELECTED_BACKEND: []const u8 = "{{BACKEND}}";

const BACKEND_KIND: u32 = if (std.mem.eql(u8, SELECTED_BACKEND, "cuda"))
    abi.SF_BACKEND_CUDA
else if (std.mem.eql(u8, SELECTED_BACKEND, "hip"))
    abi.SF_BACKEND_HIP
else if (std.mem.eql(u8, SELECTED_BACKEND, "metal"))
    abi.SF_BACKEND_METAL
else
    abi.SF_BACKEND_CPU_MOCK;

const BACKEND_NAME: []const u8 = if (std.mem.eql(u8, SELECTED_BACKEND, "cuda"))
    "cuda"
else if (std.mem.eql(u8, SELECTED_BACKEND, "hip"))
    "hip"
else if (std.mem.eql(u8, SELECTED_BACKEND, "metal"))
    "metal"
else
    "cpu_mock";

const WAVE_SIZE: u32 = if (std.mem.eql(u8, SELECTED_BACKEND, "cuda") or
    std.mem.eql(u8, SELECTED_BACKEND, "hip") or
    std.mem.eql(u8, SELECTED_BACKEND, "metal"))
    32
else
    1;

const DEVICE_NAME: []const u8 = BACKEND_NAME ++ "-zig-template-device";
const CAPABILITIES_JSON: []const u8 = "{\"backend\":\"" ++ BACKEND_NAME ++ "\",\"lang\":\"zig\",\"model_id\":\"{{NAME}}\"}";

comptime {
    if (@sizeOf(abi.SfIsaCaps) != 32) @compileError("SfIsaCaps size mismatch");
    if (@sizeOf(abi.SfDeviceCaps) != 128) @compileError("SfDeviceCaps size mismatch");
    if (@sizeOf(abi.SfModelDesc) != 160) @compileError("SfModelDesc size mismatch");
    if (@sizeOf(abi.SfStepInput) != 80) @compileError("SfStepInput size mismatch");
    if (@sizeOf(abi.SfStepOutput) != 56) @compileError("SfStepOutput size mismatch");
    if (@sizeOf(abi.SfCoreVtableV1) != 232) @compileError("SfCoreVtableV1 size mismatch");
}

const CoreState = struct {
    max_slots: u32,
    active_mask: u32,
    seq_lens: [MAX_SLOTS]u32,
    snap_lens: [MAX_SLOTS]u32,
    verified_counts: [MAX_SLOTS]u32,
    last_error: [128]u8,
};

threadlocal var g_thread_err: [128]u8 = @splat(0);

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn asState(core: ?*abi.SfCore) ?*CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstState(core: ?*const abi.SfCore) ?*const CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn failCore(state: *CoreState, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    writeCStr(&state.last_error, msg);
    return code;
}

fn checkOutHeader(struct_size: u32, abi_version: u32, min_size: usize) abi.SfStatus {
    if (struct_size < min_size) return abi.SF_ERR_INVALID_ARG;
    if (abi_version != 0 and (abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) return abi.SF_ERR_ABI_MISMATCH;
    return abi.SF_OK;
}

fn probeCaps(
    device_index: u32,
    out_isa: ?*abi.SfIsaCaps,
    out_dev: ?*abi.SfDeviceCaps,
) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_isa");
        return abi.SF_ERR_INVALID_ARG;
    };
    const dev = out_dev orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_dev");
        return abi.SF_ERR_INVALID_ARG;
    };
    const st_isa = checkOutHeader(isa.struct_size, isa.abi_version, @sizeOf(abi.SfIsaCaps));
    if (st_isa != abi.SF_OK) {
        writeCStr(&g_thread_err, "invalid SfIsaCaps header");
        return st_isa;
    }
    const st_dev = checkOutHeader(dev.struct_size, dev.abi_version, @sizeOf(abi.SfDeviceCaps));
    if (st_dev != abi.SF_OK) {
        writeCStr(&g_thread_err, "invalid SfDeviceCaps header");
        return st_dev;
    }
    if (device_index != 0) {
        writeCStr(&g_thread_err, "template core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }
    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = BACKEND_KIND;
    isa.wave_size = WAVE_SIZE;

    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = 1;
    writeCStr(&dev.device_name, DEVICE_NAME);
    return abi.SF_OK;
}

fn coreCreate(
    params: ?*const abi.SfCoreCreateParams,
    out_core: ?*?*abi.SfCore,
) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const p = params orelse {
        writeCStr(&g_thread_err, "core_create received NULL params");
        return abi.SF_ERR_INVALID_ARG;
    };
    const out = out_core orelse {
        writeCStr(&g_thread_err, "core_create received NULL out_core");
        return abi.SF_ERR_INVALID_ARG;
    };
    if (p.struct_size < @sizeOf(abi.SfCoreCreateParams)) {
        writeCStr(&g_thread_err, "SfCoreCreateParams.struct_size too small");
        return abi.SF_ERR_INVALID_ARG;
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        writeCStr(&g_thread_err, "ABI major version mismatch");
        return abi.SF_ERR_ABI_MISMATCH;
    }
    const raw = std.c.calloc(1, @sizeOf(CoreState)) orelse {
        writeCStr(&g_thread_err, "out of memory allocating SfCore");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    const state: *CoreState = @ptrCast(@alignCast(raw));
    const req = p.max_batch_slots;
    state.max_slots = if (req == 0 or req > MAX_SLOTS) MAX_SLOTS else req;
    out.* = @ptrCast(state);
    return abi.SF_OK;
}

fn coreLoadWeights(
    core: ?*abi.SfCore,
    params: ?*const abi.SfWeightLoadParams,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return abi.SF_ERR_INVALID_ARG;
    if (p.model_dir == null) return abi.SF_ERR_INVALID_ARG;
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }
    state.last_error[0] = 0;
    return abi.SF_OK;
}

fn coreDescribe(
    core: ?*const abi.SfCore,
    out_desc: ?*abi.SfModelDesc,
) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(desc.struct_size, desc.abi_version, @sizeOf(abi.SfModelDesc));
    if (st != abi.SF_OK) return st;
    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.SF_FMT_CUSTOM;
    desc.physical_layers = 1;
    desc.execution_steps = 1;
    desc.vocab_size = VOCAB_SIZE;
    desc.max_seq_len = MAX_SEQ_LEN;
    desc.kv_page_tokens = 16;
    desc.max_batch_slots = state.max_slots;
    desc.core_cap_flags = abi.SF_CORE_CAP_DETERMINISTIC;
    writeCStr(&desc.model_id, "{{NAME}}");
    return abi.SF_OK;
}

fn coreCapabilitiesJson(
    core: ?*const abi.SfCore,
    buf: ?[*]u8,
    buf_cap: usize,
    out_len: ?*usize,
) callconv(.c) abi.SfStatus {
    _ = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.SF_ERR_INVALID_ARG;
    len_out.* = CAPABILITIES_JSON.len;
    const dst = buf orelse return abi.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < CAPABILITIES_JSON.len + 1) return abi.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..CAPABILITIES_JSON.len], CAPABILITIES_JSON);
    dst[CAPABILITIES_JSON.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core: ?*abi.SfCore) callconv(.c) void {
    const state = asState(core) orelse return;
    std.c.free(state);
}

fn coreLastError(core: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| {
        return @ptrCast(&state.last_error);
    }
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return abi.SF_ERR_INVALID_ARG;
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((state.active_mask & bit) == 0) {
            state.active_mask |= bit;
            state.seq_lens[i] = 0;
            state.snap_lens[i] = 0;
            state.verified_counts[i] = 0;
            out.* = i;
            return abi.SF_OK;
        }
    }
    return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
}

fn slotFree(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    const bit: u32 = @as(u32, 1) << @intCast(slot_id);
    state.active_mask &= ~bit;
    state.seq_lens[slot_id] = 0;
    state.snap_lens[slot_id] = 0;
    state.verified_counts[slot_id] = 0;
    return abi.SF_OK;
}

fn slotReset(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    state.seq_lens[slot_id] = 0;
    state.snap_lens[slot_id] = 0;
    state.verified_counts[slot_id] = 0;
    return abi.SF_OK;
}

fn slotCloneCow(
    core: ?*abi.SfCore,
    _: u32,
    _: u32,
    _: ?*u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

fn slotSnapshot(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    state.snap_lens[slot_id] = state.seq_lens[slot_id];
    return abi.SF_OK;
}

fn slotCommitBatch(
    core: ?*abi.SfCore,
    slot_ids: ?[*]const u32,
    accepted_tokens: ?[*]const u32,
    num_slots: u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return abi.SF_OK;
    const ids = slot_ids orelse return abi.SF_ERR_INVALID_ARG;
    const acc = accepted_tokens orelse return abi.SF_ERR_INVALID_ARG;
    // Preflight all entries before mutating any slot so failures leave state untouched.
    var i: usize = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        const a = acc[i];
        if (id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(id))) == 0) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        var j: usize = 0;
        while (j < i) : (j += 1) {
            if (ids[j] == id) {
                return failCore(state, abi.SF_ERR_INVALID_ARG, "duplicate slot_id in slot_commit_batch");
            }
        }
        if (state.verified_counts[id] == 0) {
            return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "slot_commit_batch without pending verify");
        }
        if (a > state.verified_counts[id]) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "accepted_tokens exceeds verified count");
        }
        if (state.snap_lens[id] > MAX_SEQ_LEN or a > MAX_SEQ_LEN - state.snap_lens[id]) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "commit exceeds max_seq_len");
        }
    }
    i = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        state.seq_lens[id] = state.snap_lens[id] + acc[i];
        state.verified_counts[id] = 0;
    }
    return abi.SF_OK;
}

fn slotRollback(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(slot_id))) == 0) {
        return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    }
    state.seq_lens[slot_id] = state.snap_lens[slot_id];
    state.verified_counts[slot_id] = 0;
    return abi.SF_OK;
}

fn slotSpill(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

fn slotRestore(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

fn slotStats(core: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.SF_ERR_INVALID_ARG;
    const st = checkOutHeader(stats.struct_size, stats.abi_version, @sizeOf(abi.SfSlotStats));
    if (st != abi.SF_OK) return st;
    const active: u32 = @popCount(state.active_mask);
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots -| active;
    return abi.SF_OK;
}

fn step(
    core: ?*abi.SfCore,
    in_ptr: ?*const abi.SfStepInput,
    out_ptr: ?*abi.SfStepOutput,
    opt_tel: ?*abi.SfStepTelemetry,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_ptr orelse return abi.SF_ERR_INVALID_ARG;

    if (inp.struct_size < @sizeOf(abi.SfStepInput) or out.struct_size < @sizeOf(abi.SfStepOutput)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR or
        (out.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR)
    {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.SfStepTelemetry)) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "SfStepTelemetry.struct_size too small");
        }
        if ((tel.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
            return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfStepTelemetry ABI major mismatch");
        }
    }

    if ((inp.flags & ~SUPPORTED_STEP_FLAGS) != 0) {
        return failCore(
            state,
            abi.SF_ERR_UNSUPPORTED,
            "unsupported or unknown SF_STEP_FLAG_* bit in starter core",
        );
    }
    if (inp.mode != abi.SF_STEP_PREFILL and
        inp.mode != abi.SF_STEP_DECODE and
        inp.mode != abi.SF_STEP_VERIFY_REPLAY)
    {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "unknown SfStepMode");
    }

    if (inp.num_slots == 0) {
        if (inp.total_tokens != 0) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel) |tel| {
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.phases_written = 0;
        }
        return abi.SF_OK;
    }

    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
    }
    const slot_ids = inp.slot_ids;
    const pos_offsets = inp.pos_offsets;
    const row_counts = inp.row_counts;

    // Preflight all slots, row counts, bounds, and output capacities before mutating state.
    var total_rows: u64 = 0;
    for (0..inp.num_slots) |i| {
        const id = slot_ids[i];
        const rc = row_counts[i];
        const pos = pos_offsets[i];
        if (id >= state.max_slots or (state.active_mask & (@as(u32, 1) << @intCast(id))) == 0) {
            return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (inp.mode == abi.SF_STEP_DECODE) {
            if (rc != 1) {
                return failCore(state, abi.SF_ERR_INVALID_ARG, "SF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > MAX_SEQ_LEN or rc > MAX_SEQ_LEN - pos) {
            return failCore(state, abi.SF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows +|= rc;
    }
    if (total_rows != inp.total_tokens) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0 and inp.token_ids == null) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    const required_out: u64 = if (inp.mode == abi.SF_STEP_VERIFY_REPLAY)
        total_rows
    else if (inp.mode == abi.SF_STEP_DECODE or (inp.flags & abi.SF_STEP_FLAG_PREFILL_NO_LOGITS) == 0)
        inp.num_slots
    else
        0;
    if (required_out > 0 and (out.out_tokens == null or out.out_tokens_cap < required_out)) {
        return failCore(state, abi.SF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    var cursor: usize = 0;
    for (0..inp.num_slots) |i| {
        const id = slot_ids[i];
        const rc = row_counts[i];
        if (inp.mode == abi.SF_STEP_VERIFY_REPLAY) {
            state.snap_lens[id] = state.seq_lens[id];
            state.verified_counts[id] = rc;
            for (0..rc) |r| {
                const idx = cursor +% r;
                out.out_tokens[idx] = (inp.token_ids[idx] +% 1) % VOCAB_SIZE;
            }
        } else {
            state.verified_counts[id] = 0;
            if (required_out > 0) {
                const last_tok = inp.token_ids[cursor +% (rc - 1)];
                out.out_tokens[i] = (last_tok +% 1) % VOCAB_SIZE;
            }
        }
        state.seq_lens[id] = pos_offsets[i] +| rc;
        cursor +|= rc;
    }

    if (opt_tel) |tel| {
        tel.graphs_replayed = 0;
        tel.total_launches = 1;
        tel.phases_written = 0;
    }
    return abi.SF_OK;
}

const CORE_VTABLE_V1: abi.SfCoreVtableV1 = .{
    .struct_size = @sizeOf(abi.SfCoreVtableV1),
    .abi_version = abi.SF_ABI_VERSION,
    .probe_caps = probeCaps,
    .core_create = coreCreate,
    .core_load_weights = coreLoadWeights,
    .core_describe = coreDescribe,
    .core_capabilities_json = coreCapabilitiesJson,
    .core_destroy = coreDestroy,
    .core_last_error = coreLastError,
    .slot_alloc = slotAlloc,
    .slot_free = slotFree,
    .slot_reset = slotReset,
    .slot_clone_cow = slotCloneCow,
    .slot_snapshot = slotSnapshot,
    .slot_commit_batch = slotCommitBatch,
    .slot_rollback = slotRollback,
    .slot_spill = slotSpill,
    .slot_restore = slotRestore,
    .slot_stats = slotStats,
    .step = step,
    .draft_load = null,
    .draft_destroy = null,
    .draft_reset_slot = null,
    .draft_clone_slot = null,
    .draft_absorb = null,
    .draft_propose = null,
    .draft_spill = null,
    .draft_restore = null,
    .vision_encode = null,
    .vision_span_free = null,
};

export fn sf_core_export_v1() callconv(.c) *const abi.SfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}
