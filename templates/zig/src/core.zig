const std = @import("std");
const abi = @import("lmframe_abi");

const MAX_SLOTS: usize = 16;
const VOCAB_SIZE: u32 = 32_768;
const MAX_SEQ_LEN: u32 = 4096;
const SELECTED_BACKEND: []const u8 = "{{BACKEND}}";

const BACKEND_KIND: u32 = if (std.mem.eql(u8, SELECTED_BACKEND, "cuda"))
    abi.LMF_BACKEND_CUDA
else if (std.mem.eql(u8, SELECTED_BACKEND, "hip"))
    abi.LMF_BACKEND_HIP
else if (std.mem.eql(u8, SELECTED_BACKEND, "metal"))
    abi.LMF_BACKEND_METAL
else
    abi.LMF_BACKEND_CPU_MOCK;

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
    if (@sizeOf(abi.LmfIsaCaps) != 32) @compileError("LmfIsaCaps size mismatch");
    if (@sizeOf(abi.LmfDeviceCaps) != 128) @compileError("LmfDeviceCaps size mismatch");
    if (@sizeOf(abi.LmfModelDesc) != 160) @compileError("LmfModelDesc size mismatch");
    if (@sizeOf(abi.LmfStepInput) != 80) @compileError("LmfStepInput size mismatch");
    if (@sizeOf(abi.LmfStepOutput) != 56) @compileError("LmfStepOutput size mismatch");
    if (@sizeOf(abi.LmfCoreVtableV1) != 216) @compileError("LmfCoreVtableV1 size mismatch");
}

const CoreState = struct {
    max_slots: u32,
    active_mask: u32,
    seq_lens: [MAX_SLOTS]u32,
    snap_lens: [MAX_SLOTS]u32,
    last_error: [128]u8,
};

threadlocal var g_thread_err: [128]u8 = @splat(0);

fn writeCStr(dst: []u8, src: []const u8) void {
    @memset(dst, 0);
    const n = @min(src.len, dst.len - 1);
    @memcpy(dst[0..n], src[0..n]);
}

fn asState(core: ?*abi.LmfCore) ?*CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstState(core: ?*const abi.LmfCore) ?*const CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn failCore(state: *CoreState, code: abi.LmfStatus, msg: []const u8) abi.LmfStatus {
    writeCStr(&state.last_error, msg);
    return code;
}

fn probeCaps(
    device_index: u32,
    out_isa: ?*abi.LmfIsaCaps,
    out_dev: ?*abi.LmfDeviceCaps,
) callconv(.c) abi.LmfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_isa");
        return abi.LMF_ERR_INVALID_ARG;
    };
    const dev = out_dev orelse {
        writeCStr(&g_thread_err, "probe_caps received NULL out_dev");
        return abi.LMF_ERR_INVALID_ARG;
    };
    if (device_index != 0) {
        writeCStr(&g_thread_err, "template core only exposes device 0");
        return abi.LMF_ERR_INVALID_ARG;
    }
    isa.* = std.mem.zeroes(abi.LmfIsaCaps);
    isa.struct_size = @sizeOf(abi.LmfIsaCaps);
    isa.abi_version = abi.LMF_ABI_VERSION;
    isa.backend_kind = BACKEND_KIND;
    isa.wave_size = WAVE_SIZE;

    dev.* = std.mem.zeroes(abi.LmfDeviceCaps);
    dev.struct_size = @sizeOf(abi.LmfDeviceCaps);
    dev.abi_version = abi.LMF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = 1;
    writeCStr(&dev.device_name, DEVICE_NAME);
    return abi.LMF_OK;
}

fn coreCreate(
    params: ?*const abi.LmfCoreCreateParams,
    out_core: ?*?*abi.LmfCore,
) callconv(.c) abi.LmfStatus {
    g_thread_err[0] = 0;
    const p = params orelse {
        writeCStr(&g_thread_err, "core_create received NULL params");
        return abi.LMF_ERR_INVALID_ARG;
    };
    const out = out_core orelse {
        writeCStr(&g_thread_err, "core_create received NULL out_core");
        return abi.LMF_ERR_INVALID_ARG;
    };
    if (p.struct_size < @sizeOf(abi.LmfCoreCreateParams)) {
        writeCStr(&g_thread_err, "LmfCoreCreateParams.struct_size too small");
        return abi.LMF_ERR_INVALID_ARG;
    }
    if ((p.abi_version >> 16) != abi.LMF_ABI_VERSION_MAJOR) {
        writeCStr(&g_thread_err, "ABI major version mismatch");
        return abi.LMF_ERR_ABI_MISMATCH;
    }
    const raw = std.c.calloc(1, @sizeOf(CoreState)) orelse {
        writeCStr(&g_thread_err, "out of memory allocating LmfCore");
        return abi.LMF_ERR_OUT_OF_MEMORY;
    };
    const state: *CoreState = @ptrCast(@alignCast(raw));
    const req = p.max_batch_slots;
    state.max_slots = if (req == 0 or req > MAX_SLOTS) MAX_SLOTS else req;
    out.* = @ptrCast(state);
    return abi.LMF_OK;
}

fn coreLoadWeights(
    core: ?*abi.LmfCore,
    params: ?*const abi.LmfWeightLoadParams,
) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const p = params orelse return abi.LMF_ERR_INVALID_ARG;
    if (p.model_dir == null) return abi.LMF_ERR_INVALID_ARG;
    if (p.struct_size < @sizeOf(abi.LmfWeightLoadParams)) {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "LmfWeightLoadParams.struct_size too small");
    }
    if ((p.abi_version >> 16) != abi.LMF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.LMF_ERR_ABI_MISMATCH, "LmfWeightLoadParams ABI major mismatch");
    }
    state.last_error[0] = 0;
    return abi.LMF_OK;
}

fn coreDescribe(
    core: ?*const abi.LmfCore,
    out_desc: ?*abi.LmfModelDesc,
) callconv(.c) abi.LmfStatus {
    const state = asConstState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.LMF_ERR_INVALID_ARG;
    desc.* = std.mem.zeroes(abi.LmfModelDesc);
    desc.struct_size = @sizeOf(abi.LmfModelDesc);
    desc.abi_version = abi.LMF_ABI_VERSION;
    desc.execution_kind = abi.LMF_EXEC_CAUSAL_LM;
    desc.weight_format = abi.LMF_FMT_CUSTOM;
    desc.physical_layers = 1;
    desc.execution_steps = 1;
    desc.vocab_size = VOCAB_SIZE;
    desc.max_seq_len = MAX_SEQ_LEN;
    desc.kv_page_tokens = 16;
    desc.max_batch_slots = state.max_slots;
    desc.core_cap_flags = abi.LMF_CORE_CAP_DETERMINISTIC;
    writeCStr(&desc.model_id, "{{NAME}}");
    return abi.LMF_OK;
}

fn coreCapabilitiesJson(
    core: ?*const abi.LmfCore,
    buf: ?[*]u8,
    buf_cap: usize,
    out_len: ?*usize,
) callconv(.c) abi.LmfStatus {
    _ = asConstState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.LMF_ERR_INVALID_ARG;
    len_out.* = CAPABILITIES_JSON.len;
    const dst = buf orelse return abi.LMF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < CAPABILITIES_JSON.len + 1) return abi.LMF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..CAPABILITIES_JSON.len], CAPABILITIES_JSON);
    dst[CAPABILITIES_JSON.len] = 0;
    return abi.LMF_OK;
}

fn coreDestroy(core: ?*abi.LmfCore) callconv(.c) void {
    const state = asState(core) orelse return;
    std.c.free(state);
}

fn coreLastError(core: ?*const abi.LmfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| {
        return @ptrCast(&state.last_error);
    }
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core: ?*abi.LmfCore, out_slot_id: ?*u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return abi.LMF_ERR_INVALID_ARG;
    var i: u32 = 0;
    while (i < state.max_slots) : (i += 1) {
        const bit: u32 = @as(u32, 1) << @intCast(i);
        if ((state.active_mask & bit) == 0) {
            state.active_mask |= bit;
            state.seq_lens[i] = 0;
            state.snap_lens[i] = 0;
            out.* = i;
            return abi.LMF_OK;
        }
    }
    return failCore(state, abi.LMF_ERR_NO_FREE_SLOTS, "no free slots");
}

fn slotFree(core: ?*abi.LmfCore, slot_id: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots) return abi.LMF_ERR_INVALID_SLOT;
    const bit: u32 = @as(u32, 1) << @intCast(slot_id);
    state.active_mask &= ~bit;
    state.seq_lens[slot_id] = 0;
    state.snap_lens[slot_id] = 0;
    return abi.LMF_OK;
}

fn slotReset(core: ?*abi.LmfCore, slot_id: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots) return abi.LMF_ERR_INVALID_SLOT;
    state.seq_lens[slot_id] = 0;
    state.snap_lens[slot_id] = 0;
    return abi.LMF_OK;
}

fn slotCloneCow(
    core: ?*abi.LmfCore,
    _: u32,
    _: u32,
    _: ?*u32,
) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    return failCore(state, abi.LMF_ERR_UNSUPPORTED, "slot_clone_cow not implemented in starter core");
}

fn slotSnapshot(core: ?*abi.LmfCore, slot_id: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots) return abi.LMF_ERR_INVALID_SLOT;
    state.snap_lens[slot_id] = state.seq_lens[slot_id];
    return abi.LMF_OK;
}

fn slotCommitBatch(
    core: ?*abi.LmfCore,
    slot_ids: ?[*]const u32,
    accepted_tokens: ?[*]const u32,
    num_slots: u32,
) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    if (num_slots == 0) return abi.LMF_OK;
    const ids = slot_ids orelse return abi.LMF_ERR_INVALID_ARG;
    const acc = accepted_tokens orelse return abi.LMF_ERR_INVALID_ARG;
    var i: usize = 0;
    while (i < num_slots) : (i += 1) {
        const id = ids[i];
        if (id >= state.max_slots) return abi.LMF_ERR_INVALID_SLOT;
        state.seq_lens[id] = state.snap_lens[id] +| acc[i];
    }
    return abi.LMF_OK;
}

fn slotRollback(core: ?*abi.LmfCore, slot_id: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    if (slot_id >= state.max_slots) return abi.LMF_ERR_INVALID_SLOT;
    state.seq_lens[slot_id] = state.snap_lens[slot_id];
    return abi.LMF_OK;
}

fn slotSpill(core: ?*abi.LmfCore, _: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    return failCore(state, abi.LMF_ERR_UNSUPPORTED, "slot_spill not implemented in starter core");
}

fn slotRestore(core: ?*abi.LmfCore, _: u32) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    return failCore(state, abi.LMF_ERR_UNSUPPORTED, "slot_restore not implemented in starter core");
}

fn slotStats(core: ?*const abi.LmfCore, out_stats: ?*abi.LmfSlotStats) callconv(.c) abi.LmfStatus {
    const state = asConstState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.LMF_ERR_INVALID_ARG;
    const active: u32 = @popCount(state.active_mask);
    stats.* = std.mem.zeroes(abi.LmfSlotStats);
    stats.struct_size = @sizeOf(abi.LmfSlotStats);
    stats.abi_version = abi.LMF_ABI_VERSION;
    stats.active_slots = active;
    stats.free_slots = state.max_slots -| active;
    return abi.LMF_OK;
}

fn step(
    core: ?*abi.LmfCore,
    in_ptr: ?*const abi.LmfStepInput,
    out_ptr: ?*abi.LmfStepOutput,
    opt_tel: ?*abi.LmfStepTelemetry,
) callconv(.c) abi.LmfStatus {
    const state = asState(core) orelse return abi.LMF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return abi.LMF_ERR_INVALID_ARG;
    const out = out_ptr orelse return abi.LMF_ERR_INVALID_ARG;

    if (inp.struct_size < @sizeOf(abi.LmfStepInput) or out.struct_size < @sizeOf(abi.LmfStepOutput)) {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "step input/output struct_size too small");
    }
    if ((inp.abi_version >> 16) != abi.LMF_ABI_VERSION_MAJOR or
        (out.abi_version >> 16) != abi.LMF_ABI_VERSION_MAJOR)
    {
        return failCore(state, abi.LMF_ERR_ABI_MISMATCH, "step input/output ABI major mismatch");
    }
    if (opt_tel) |tel| {
        if (tel.struct_size < @sizeOf(abi.LmfStepTelemetry)) {
            return failCore(state, abi.LMF_ERR_INVALID_ARG, "LmfStepTelemetry.struct_size too small");
        }
        if ((tel.abi_version >> 16) != abi.LMF_ABI_VERSION_MAJOR) {
            return failCore(state, abi.LMF_ERR_ABI_MISMATCH, "LmfStepTelemetry ABI major mismatch");
        }
    }

    if ((inp.flags & (abi.LMF_STEP_FLAG_RETURN_TOPK | abi.LMF_STEP_FLAG_USE_MTP)) != 0) {
        return failCore(
            state,
            abi.LMF_ERR_UNSUPPORTED,
            "LMF_STEP_FLAG_RETURN_TOPK and LMF_STEP_FLAG_USE_MTP are not implemented in starter core",
        );
    }
    if (inp.mode != abi.LMF_STEP_PREFILL and
        inp.mode != abi.LMF_STEP_DECODE and
        inp.mode != abi.LMF_STEP_VERIFY_REPLAY)
    {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "unknown LmfStepMode");
    }

    if (inp.num_slots == 0) {
        if (inp.total_tokens != 0) {
            return failCore(state, abi.LMF_ERR_INVALID_ARG, "total_tokens must be 0 when num_slots == 0");
        }
        if (opt_tel) |tel| {
            tel.graphs_replayed = 0;
            tel.total_launches = 0;
            tel.phases_written = 0;
        }
        return abi.LMF_OK;
    }

    if (inp.slot_ids == null or inp.pos_offsets == null or inp.row_counts == null) {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "NULL input slice with num_slots > 0");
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
            return failCore(state, abi.LMF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
        }
        if (inp.mode == abi.LMF_STEP_DECODE) {
            if (rc != 1) {
                return failCore(state, abi.LMF_ERR_INVALID_ARG, "LMF_STEP_DECODE requires row_counts[i] == 1");
            }
        } else if (rc == 0) {
            return failCore(state, abi.LMF_ERR_INVALID_ARG, "row_counts[i] must be >= 1");
        }
        if (pos > MAX_SEQ_LEN or rc > MAX_SEQ_LEN - pos) {
            return failCore(state, abi.LMF_ERR_INVALID_ARG, "pos_offset + row_count exceeds max_seq_len");
        }
        total_rows +|= rc;
    }
    if (total_rows != inp.total_tokens) {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "sum of row_counts must equal total_tokens");
    }
    if (total_rows > 0 and inp.token_ids == null) {
        return failCore(state, abi.LMF_ERR_INVALID_ARG, "token_ids is NULL with nonzero row_counts");
    }

    const required_out: u64 = if (inp.mode == abi.LMF_STEP_VERIFY_REPLAY)
        total_rows
    else if (inp.mode == abi.LMF_STEP_DECODE or (inp.flags & abi.LMF_STEP_FLAG_PREFILL_NO_LOGITS) == 0)
        inp.num_slots
    else
        0;
    if (required_out > 0 and (out.out_tokens == null or out.out_tokens_cap < required_out)) {
        return failCore(state, abi.LMF_ERR_BUFFER_TOO_SMALL, "out_tokens buffer too small");
    }

    var cursor: usize = 0;
    for (0..inp.num_slots) |i| {
        const id = slot_ids[i];
        const rc = row_counts[i];
        if (inp.mode == abi.LMF_STEP_VERIFY_REPLAY) {
            state.snap_lens[id] = state.seq_lens[id];
            for (0..rc) |r| {
                const idx = cursor +% r;
                out.out_tokens[idx] = (inp.token_ids[idx] +% 1) % VOCAB_SIZE;
            }
        } else if (required_out > 0) {
            const last_tok = inp.token_ids[cursor +% (rc - 1)];
            out.out_tokens[i] = (last_tok +% 1) % VOCAB_SIZE;
        }
        state.seq_lens[id] = pos_offsets[i] +| rc;
        cursor +|= rc;
    }

    if (opt_tel) |tel| {
        tel.graphs_replayed = 0;
        tel.total_launches = 1;
        tel.phases_written = 0;
    }
    return abi.LMF_OK;
}

const CORE_VTABLE_V1: abi.LmfCoreVtableV1 = .{
    .struct_size = @sizeOf(abi.LmfCoreVtableV1),
    .abi_version = abi.LMF_ABI_VERSION,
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
    .vision_encode = null,
    .vision_span_free = null,
};

export fn lmf_core_export_v1() callconv(.c) *const abi.LmfCoreVtableV1 {
    return &CORE_VTABLE_V1;
}
