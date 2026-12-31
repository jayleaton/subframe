const std = @import("std");
const abi = @import("subframe_abi");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kv = @import("kv.zig");
const layers = @import("layers.zig");
const step_mod = @import("step.zig");

const DEVICE_NAME: []const u8 = "qwen35-2b-zig-cpu";
const MODEL_ID: []const u8 = "qwen35-2b-zig";

comptime {
    if (@sizeOf(abi.SfIsaCaps) != 32) @compileError("SfIsaCaps size mismatch");
    if (@sizeOf(abi.SfDeviceCaps) != 128) @compileError("SfDeviceCaps size mismatch");
    if (@sizeOf(abi.SfModelDesc) != 160) @compileError("SfModelDesc size mismatch");
    if (@sizeOf(abi.SfSlotStats) != 32) @compileError("SfSlotStats size mismatch");
    if (@sizeOf(abi.SfPhaseSample) != 40) @compileError("SfPhaseSample size mismatch");
    if (@sizeOf(abi.SfStepInput) != 80) @compileError("SfStepInput size mismatch");
    if (@sizeOf(abi.SfStepOutput) != 56) @compileError("SfStepOutput size mismatch");
    if (@sizeOf(abi.SfStepTelemetry) != 56) @compileError("SfStepTelemetry size mismatch");
    if (@sizeOf(abi.SfCoreVtableV1) != 232) @compileError("SfCoreVtableV1 size mismatch");
}

const CoreState = struct {
    allocator: std.mem.Allocator,
    device_index: u32,
    max_slots: u32,
    max_seq_len: u32,
    cfg: config.Config,
    loaded: bool,
    mw: ?weights.ModelWeights,
    pool: ?kv.SlotPool,
    scratch: ?layers.Scratch,
    last_error: [256]u8,

    fn deinitLoaded(self: *CoreState) void {
        if (self.scratch) |*sc| sc.deinit();
        if (self.pool) |*p| p.deinit();
        if (self.mw) |*m| m.deinit();
        self.scratch = null;
        self.pool = null;
        self.mw = null;
        self.loaded = false;
    }
};

threadlocal var g_thread_err: [256]u8 = @splat(0);

fn asState(core: ?*abi.SfCore) ?*CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn asConstState(core: ?*const abi.SfCore) ?*const CoreState {
    const ptr = core orelse return null;
    return @ptrCast(@alignCast(ptr));
}

fn failCore(state: *CoreState, code: abi.SfStatus, msg: []const u8) abi.SfStatus {
    step_mod.writeCStr(&state.last_error, msg);
    return code;
}

fn isSyntheticModelDir(model_dir: []const u8) bool {
    return model_dir.len == 0 or
        std.mem.eql(u8, model_dir, "mock") or
        std.mem.eql(u8, model_dir, "mock/weights");
}

fn probeCaps(
    device_index: u32,
    out_isa: ?*abi.SfIsaCaps,
    out_dev: ?*abi.SfDeviceCaps,
) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const isa = out_isa orelse {
        step_mod.writeCStr(&g_thread_err, "probe_caps received NULL out_isa");
        return abi.SF_ERR_INVALID_ARG;
    };
    const dev = out_dev orelse {
        step_mod.writeCStr(&g_thread_err, "probe_caps received NULL out_dev");
        return abi.SF_ERR_INVALID_ARG;
    };
    if (device_index != 0) {
        step_mod.writeCStr(&g_thread_err, "qwen35-2b-zig CPU core only exposes device 0");
        return abi.SF_ERR_INVALID_ARG;
    }

    isa.* = std.mem.zeroes(abi.SfIsaCaps);
    isa.struct_size = @sizeOf(abi.SfIsaCaps);
    isa.abi_version = abi.SF_ABI_VERSION;
    isa.backend_kind = abi.SF_BACKEND_CPU_MOCK;
    isa.wave_size = 1;

    dev.* = std.mem.zeroes(abi.SfDeviceCaps);
    dev.struct_size = @sizeOf(abi.SfDeviceCaps);
    dev.abi_version = abi.SF_ABI_VERSION;
    dev.device_index = 0;
    dev.sm_or_cu_count = 1;
    dev.vram_bytes = 512 * 1024 * 1024;
    step_mod.writeCStr(&dev.device_name, DEVICE_NAME);
    return abi.SF_OK;
}

fn coreCreate(
    params: ?*const abi.SfCoreCreateParams,
    out_core: ?*?*abi.SfCore,
) callconv(.c) abi.SfStatus {
    g_thread_err[0] = 0;
    const p = params orelse {
        step_mod.writeCStr(&g_thread_err, "core_create received NULL params");
        return abi.SF_ERR_INVALID_ARG;
    };
    const out = out_core orelse {
        step_mod.writeCStr(&g_thread_err, "core_create received NULL out_core");
        return abi.SF_ERR_INVALID_ARG;
    };
    if (p.struct_size < @sizeOf(abi.SfCoreCreateParams)) {
        step_mod.writeCStr(&g_thread_err, "SfCoreCreateParams.struct_size too small");
        return abi.SF_ERR_INVALID_ARG;
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        step_mod.writeCStr(&g_thread_err, "ABI major version mismatch");
        return abi.SF_ERR_ABI_MISMATCH;
    }
    if (p.device_index != 0) {
        step_mod.writeCStr(&g_thread_err, "qwen35-2b-zig CPU core only supports device_index 0");
        return abi.SF_ERR_INVALID_ARG;
    }

    const allocator = std.heap.c_allocator;
    const state = allocator.create(CoreState) catch {
        step_mod.writeCStr(&g_thread_err, "out of memory allocating SfCore");
        return abi.SF_ERR_OUT_OF_MEMORY;
    };
    const req_slots = p.max_batch_slots;
    const clamped_slots: u32 = if (req_slots == 0 or req_slots > kv.MAX_SLOTS) 8 else req_slots;
    const req_seq = p.max_seq_len;
    const clamped_seq: u32 = if (req_seq == 0) 4096 else req_seq;

    state.* = .{
        .allocator = allocator,
        .device_index = p.device_index,
        .max_slots = clamped_slots,
        .max_seq_len = clamped_seq,
        .cfg = config.Config.syntheticSmokeDefaults(),
        .loaded = false,
        .mw = null,
        .pool = null,
        .scratch = null,
        .last_error = @splat(0),
    };
    out.* = @ptrCast(state);
    return abi.SF_OK;
}

fn coreLoadWeights(
    core: ?*abi.SfCore,
    params: ?*const abi.SfWeightLoadParams,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const p = params orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "core_load_weights received NULL params");
    if (p.struct_size < @sizeOf(abi.SfWeightLoadParams)) {
        return failCore(state, abi.SF_ERR_INVALID_ARG, "SfWeightLoadParams.struct_size too small");
    }
    if ((p.abi_version >> 16) != abi.SF_ABI_VERSION_MAJOR) {
        return failCore(state, abi.SF_ERR_ABI_MISMATCH, "SfWeightLoadParams ABI major mismatch");
    }

    state.last_error[0] = 0;
    state.deinitLoaded();

    const model_dir: []const u8 = if (p.model_dir) |md| std.mem.span(md) else "";

    var cfg: config.Config = undefined;
    var mw: weights.ModelWeights = undefined;
    if (isSyntheticModelDir(model_dir)) {
        cfg = config.Config.syntheticSmokeDefaults();
        mw = weights.ModelWeights.initSynthetic(state.allocator, &cfg) catch {
            return failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "failed to allocate synthetic smoke weights");
        };
    } else {
        cfg = config.Config.loadFromDir(state.allocator, model_dir) catch |err| {
            return switch (err) {
                error.FileNotFound, error.IoError => failCore(state, abi.SF_ERR_IO, "failed to read config.json from model_dir"),
                else => failCore(state, abi.SF_ERR_WEIGHTS, "invalid Qwen3.5 config.json"),
            };
        };
        mw = weights.ModelWeights.loadFromDir(state.allocator, &cfg, model_dir) catch |err| {
            return switch (err) {
                error.FileNotFound, error.IoError, error.NoSafetensorsFound => failCore(state, abi.SF_ERR_IO, "failed to open safetensors shard(s) in model_dir"),
                error.OutOfMemory => failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory loading safetensors weights"),
                else => failCore(state, abi.SF_ERR_WEIGHTS, "invalid or incomplete Qwen3.5 safetensors checkpoint"),
            };
        };
    }
    errdefer mw.deinit();

    const eff_seq = @min(state.max_seq_len, cfg.max_position_embeddings);
    var pool = kv.SlotPool.init(state.allocator, &cfg, state.max_slots, eff_seq) catch {
        mw.deinit();
        return failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating hybrid KV/SSM slot pool");
    };
    errdefer pool.deinit();

    const scratch = layers.Scratch.init(state.allocator, &cfg) catch {
        pool.deinit();
        mw.deinit();
        return failCore(state, abi.SF_ERR_OUT_OF_MEMORY, "out of memory allocating forward scratch arena");
    };

    state.cfg = cfg;
    state.max_seq_len = eff_seq;
    state.mw = mw;
    state.pool = pool;
    state.scratch = scratch;
    state.loaded = true;
    return abi.SF_OK;
}

fn coreDescribe(
    core: ?*const abi.SfCore,
    out_desc: ?*abi.SfModelDesc,
) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const desc = out_desc orelse return abi.SF_ERR_INVALID_ARG;

    desc.* = std.mem.zeroes(abi.SfModelDesc);
    desc.struct_size = @sizeOf(abi.SfModelDesc);
    desc.abi_version = abi.SF_ABI_VERSION;
    desc.execution_kind = abi.SF_EXEC_CAUSAL_LM;
    desc.weight_format = if (state.mw) |m| m.weight_format else abi.SF_FMT_CUSTOM;
    desc.physical_layers = state.cfg.num_layers;
    desc.execution_steps = state.cfg.num_layers;
    desc.vocab_size = state.cfg.vocab_size;
    desc.max_seq_len = state.max_seq_len;
    desc.kv_page_tokens = kv.KV_PAGE_TOKENS;
    desc.max_batch_slots = state.max_slots;
    desc.max_draft_width = kv.MAX_DRAFT_WIDTH;
    desc.vision_placement = abi.SF_VISION_NONE;
    desc.state_flags = abi.SF_STATE_PAGED_KV |
        abi.SF_STATE_RECURRENT_SSM |
        abi.SF_STATE_RECURRENT_REPLAY |
        abi.SF_STATE_CONV_RING;
    desc.core_cap_flags = abi.SF_CORE_CAP_SLOT_COW |
        abi.SF_CORE_CAP_LOGITS_TOPK |
        abi.SF_CORE_CAP_DETERMINISTIC;
    desc.weights_bytes = if (state.mw) |m| m.weights_bytes else 0;
    desc.kv_pool_bytes = if (state.pool) |p| p.kv_pool_bytes else 0;
    desc.recurrent_pool_bytes = if (state.pool) |p| p.recurrent_pool_bytes else 0;
    desc.scratch_arena_bytes = if (state.scratch) |sc| sc.total_bytes else 0;
    step_mod.writeCStr(&desc.model_id, MODEL_ID);
    return abi.SF_OK;
}

fn coreCapabilitiesJson(
    core: ?*const abi.SfCore,
    buf: ?[*]u8,
    buf_cap: usize,
    out_len: ?*usize,
) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const len_out = out_len orelse return abi.SF_ERR_INVALID_ARG;

    const mode_str: []const u8 = if (state.mw) |m|
        (if (m.is_synthetic) "synthetic_smoke" else "safetensors")
    else
        "unloaded";
    const quant_str: []const u8 = if (state.mw) |m| switch (m.mlx_quant) {
        .affine_4bit => "mlx_affine_4bit",
        .affine_8bit => "mlx_affine_8bit",
        .affine_mixed => "mlx_affine_mixed",
        .none => "dense",
    } else "none";

    var tmp: [512]u8 = undefined;
    const json = std.fmt.bufPrint(
        &tmp,
        "{{\"backend\":\"cpu_mock\",\"lang\":\"zig\",\"arch\":\"qwen3_5_2b\",\"mode\":\"{s}\"," ++
            "\"quantization\":\"{s}\",\"layers\":{d},\"linear_layers\":{d},\"full_layers\":{d}," ++
            "\"max_slots\":{d},\"logits_topk\":true,\"slot_cow\":true,\"recurrent_replay\":true}}",
        .{
            mode_str,
            quant_str,
            state.cfg.num_layers,
            state.cfg.numLinearLayers(),
            state.cfg.numFullLayers(),
            state.max_slots,
        },
    ) catch return abi.SF_ERR_INTERNAL;

    len_out.* = json.len;
    const dst = buf orelse return abi.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < json.len + 1) return abi.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(dst[0..json.len], json);
    dst[json.len] = 0;
    return abi.SF_OK;
}

fn coreDestroy(core: ?*abi.SfCore) callconv(.c) void {
    const state = asState(core) orelse return;
    state.deinitLoaded();
    state.allocator.destroy(state);
}

fn coreLastError(core: ?*const abi.SfCore) callconv(.c) [*:0]const u8 {
    if (asConstState(core)) |state| return @ptrCast(&state.last_error);
    return @ptrCast(&g_thread_err);
}

fn slotAlloc(core: ?*abi.SfCore, out_slot_id: ?*u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_alloc received NULL out_slot_id");
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    const id = pool.allocSlot() orelse return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
    out.* = id;
    return abi.SF_OK;
}

fn slotFree(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    if (!pool.freeSlot(slot_id)) return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid slot_id");
    return abi.SF_OK;
}

fn slotReset(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    if (!pool.isActive(slot_id)) return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    pool.resetSlot(slot_id);
    return abi.SF_OK;
}

fn slotCloneCow(
    core: ?*abi.SfCore,
    src_slot_id: u32,
    prefix_tokens: u32,
    out_dst_slot_id: ?*u32,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const out = out_dst_slot_id orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_clone_cow received NULL dst");
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));

    switch (pool.cloneCow(src_slot_id, prefix_tokens)) {
        .invalid_slot => return failCore(state, abi.SF_ERR_INVALID_SLOT, "invalid source slot for slot_clone_cow"),
        .not_replayable => return failCore(state, abi.SF_ERR_STATE_NOT_REPLAYABLE, "hybrid SSM slot_clone_cow requires exact prefix match"),
        .no_free_slots => return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots for slot_clone_cow"),
        .ok => {},
    }
    const dst = pool.allocSlot() orelse return failCore(state, abi.SF_ERR_NO_FREE_SLOTS, "no free slots");
    pool.copySlotState(src_slot_id, dst, prefix_tokens);
    out.* = dst;
    return abi.SF_OK;
}

fn slotSnapshot(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    if (!pool.isActive(slot_id)) return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    pool.snapshotSlot(slot_id);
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
    const ids = slot_ids orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_commit_batch NULL slot_ids");
    const acc = accepted_tokens orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "slot_commit_batch NULL accepted_tokens");
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    const mw = &(state.mw orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    const sc = &(state.scratch orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    return step_mod.commitBatch(&state.cfg, mw, pool, sc, ids, acc, num_slots, &state.last_error);
}

fn slotRollback(core: ?*abi.SfCore, slot_id: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    if (!pool.isActive(slot_id)) return failCore(state, abi.SF_ERR_INVALID_SLOT, "slot_id out of range or inactive");
    pool.rollbackSlot(slot_id);
    return abi.SF_OK;
}

fn slotSpill(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_spill is not enabled in qwen35-2b-zig");
}

fn slotRestore(core: ?*abi.SfCore, _: u32) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    return failCore(state, abi.SF_ERR_UNSUPPORTED, "slot_restore is not enabled in qwen35-2b-zig");
}

fn slotStats(core: ?*const abi.SfCore, out_stats: ?*abi.SfSlotStats) callconv(.c) abi.SfStatus {
    const state = asConstState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const stats = out_stats orelse return abi.SF_ERR_INVALID_ARG;
    stats.* = std.mem.zeroes(abi.SfSlotStats);
    stats.struct_size = @sizeOf(abi.SfSlotStats);
    stats.abi_version = abi.SF_ABI_VERSION;
    if (state.pool) |*pool| {
        stats.active_slots = pool.activeCount();
        stats.free_slots = pool.freeCount();
        stats.kv_pages_used = pool.kvPagesUsed();
        stats.kv_pages_total = pool.kvPagesTotal();
    } else {
        stats.free_slots = state.max_slots;
    }
    return abi.SF_OK;
}

fn step(
    core: ?*abi.SfCore,
    in_ptr: ?*const abi.SfStepInput,
    out_ptr: ?*abi.SfStepOutput,
    opt_tel: ?*abi.SfStepTelemetry,
) callconv(.c) abi.SfStatus {
    const state = asState(core) orelse return abi.SF_ERR_INVALID_ARG;
    const inp = in_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step received NULL input");
    const out = out_ptr orelse return failCore(state, abi.SF_ERR_INVALID_ARG, "step received NULL output");
    const pool = &(state.pool orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    const mw = &(state.mw orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    const sc = &(state.scratch orelse return failCore(state, abi.SF_ERR_INTERNAL, "weights not loaded"));
    return step_mod.executeStep(&state.cfg, state.max_seq_len, mw, pool, sc, inp, out, opt_tel, &state.last_error);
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
