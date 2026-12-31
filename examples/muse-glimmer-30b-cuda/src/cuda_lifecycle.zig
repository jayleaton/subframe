//! Lifecycle ABI entrypoints (probe_caps, create, load_weights, describe, capabilities_json, destroy, last_error).
const std = @import("std");
const cuda = @import("cuda");
const core_mod = @import("core");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");
const state = @import("cuda_state.zig");

const kv = core_mod.kv_pool;
const cfg = mg_q.config;
const kern = mg_q.kernels;
const wts = mg_q.weights;
const mdl = mg_q.model;
const dfl = mg_q.dflash2;
const dc = mg_q.dflash2_config;
const Pick = cuda.tree_round.Pick;

const CoreState = state.CoreState;

pub fn probeCapsFn(device_index: u32, out_isa: ?*sf.SfIsaCaps, out_dev: ?*sf.SfDeviceCaps) callconv(.c) sf.SfStatus {
    state.tls_last_err[0] = 0;
    const isa = out_isa orelse {
        h.setErrBuf(&state.tls_last_err, "probe_caps: out_isa is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    const dev = out_dev orelse {
        h.setErrBuf(&state.tls_last_err, "probe_caps: out_dev is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    if (isa.struct_size < @sizeOf(sf.SfIsaCaps) or dev.struct_size < @sizeOf(sf.SfDeviceCaps)) {
        h.setErrBuf(&state.tls_last_err, "probe_caps: output struct_size too small", .{});
        return sf.SF_ERR_BUFFER_TOO_SMALL;
    }

    var driver = cuda.Driver.open() catch |e| {
        h.setErrBuf(&state.tls_last_err, "probe_caps: cuda.Driver.open failed: {s}", .{@errorName(e)});
        return sf.SF_ERR_BACKEND;
    };
    defer driver.close();

    var count: c_int = 0;
    if (driver.api.cuDeviceGetCount(&count) != cuda.abi.success or device_index >= @as(u32, @intCast(@max(count, 0)))) {
        h.setErrBuf(&state.tls_last_err, "probe_caps: invalid CUDA device index {d} (count={d})", .{ device_index, count });
        return sf.SF_ERR_INVALID_ARG;
    }
    var cu_dev: cuda.abi.Device = 0;
    if (driver.api.cuDeviceGet(&cu_dev, @intCast(device_index)) != cuda.abi.success) {
        h.setErrBuf(&state.tls_last_err, "probe_caps: cuDeviceGet failed", .{});
        return sf.SF_ERR_BACKEND;
    }

    var major: c_int = 0;
    var minor: c_int = 0;
    var sms: c_int = 0;
    var warp: c_int = 32;
    var l2: c_int = 0;
    var integrated: c_int = 0;
    var total_mem: usize = 0;
    _ = driver.api.cuDeviceGetAttribute(&major, .compute_capability_major, cu_dev);
    _ = driver.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, cu_dev);
    _ = driver.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, cu_dev);
    _ = driver.api.cuDeviceGetAttribute(&warp, .warp_size, cu_dev);
    _ = driver.api.cuDeviceGetAttribute(&l2, .l2_cache_size, cu_dev);
    _ = driver.api.cuDeviceGetAttribute(&integrated, .integrated, cu_dev);
    _ = driver.api.cuDeviceTotalMem_v2(&total_mem, cu_dev);

    var name_buf: [64]u8 = @splat(0);
    _ = driver.api.cuDeviceGetName(&name_buf, 63, cu_dev);
    name_buf[63] = 0;

    const sm_id: u32 = @intCast(@max(major, 0) * 10 + @max(minor, 0));
    var feats: u64 = sf.SF_ISA_FEAT_FP16_MMA | sf.SF_ISA_FEAT_BF16_MMA | sf.SF_ISA_FEAT_ASYNC_COPY;
    if (sm_id >= 89) feats |= sf.SF_ISA_FEAT_FP8_MMA;
    if (sm_id >= 90) feats |= sf.SF_ISA_FEAT_PDL;
    if (sm_id >= 100) feats |= sf.SF_ISA_FEAT_MXFP8 | sf.SF_ISA_FEAT_FP4_MMA;
    if (sm_id == 100 or sm_id == 103) feats |= sf.SF_ISA_FEAT_TCGEN05;

    isa.* = .{
        .struct_size = @sizeOf(sf.SfIsaCaps),
        .abi_version = sf.SF_ABI_VERSION,
        .backend_kind = sf.SF_BACKEND_CUDA,
        .arch_id = sm_id,
        .arch_variant = if (sm_id >= 90) 1 else 0,
        .wave_size = @intCast(@max(warp, 32)),
        .feature_flags = feats,
    };
    var rt_flags: u64 = sf.SF_DEV_FLAG_GRAPHS_SUPPORTED;
    if (integrated != 0) rt_flags |= sf.SF_DEV_FLAG_UNIFIED_MEMORY;
    dev.* = .{
        .struct_size = @sizeOf(sf.SfDeviceCaps),
        .abi_version = sf.SF_ABI_VERSION,
        .device_index = device_index,
        .sm_or_cu_count = @intCast(@max(sms, 0)),
        .os_major = 6,
        .os_minor = 0,
        .vram_bytes = total_mem,
        .uma_carveout_bytes = if (integrated != 0) total_mem else 0,
        .l2_bytes = @intCast(@max(l2, 0)),
        .mem_bw_gbps_x10 = 0,
        .runtime_flags = rt_flags,
        .device_name = name_buf,
    };
    return sf.SF_OK;
}

const CreateErr = error{ OutOfMemory, Backend };

fn coreCreateImpl(params: *const sf.SfCoreCreateParams) CreateErr!*CoreState {
    const gpa = std.heap.c_allocator;
    const st = gpa.create(CoreState) catch {
        h.setErrBuf(&state.tls_last_err, "core_create: OOM", .{});
        return error.OutOfMemory;
    };
    errdefer gpa.destroy(st);

    var driver = cuda.Driver.open() catch |e| {
        h.setErrBuf(&state.tls_last_err, "core_create: cuda.Driver.open: {s}", .{@errorName(e)});
        return error.Backend;
    };
    errdefer driver.close();

    cuda.Context.setSchedule(&driver, @intCast(params.device_index), .spin) catch {};

    var ctx = cuda.Context.init(&driver, @intCast(params.device_index)) catch |e| {
        h.setErrBuf(&state.tls_last_err, "core_create: cuda.Context.init: {s}", .{@errorName(e)});
        return error.Backend;
    };
    errdefer ctx.deinit();

    var stream = cuda.Stream.init(&driver, true) catch |e| {
        h.setErrBuf(&state.tls_last_err, "core_create: cuda.Stream.init: {s}", .{@errorName(e)});
        return error.Backend;
    };
    errdefer stream.deinit();

    const req_slots: u32 = if (params.max_batch_slots == 0) state.MAX_SLOTS else @min(params.max_batch_slots, state.MAX_SLOTS);
    const req_seq: u32 = if (params.max_seq_len == 0) state.DEFAULT_CONTEXT else @min(params.max_seq_len, state.MAX_CONTEXT);

    var emits_conf = false;
    if (params.core_options_json) |json_cstr| {
        const s = std.mem.span(json_cstr);
        if (std.mem.indexOf(u8, s, "\"emits_confidences\":true") != null or
            std.mem.indexOf(u8, s, "\"emits_confidences\": true") != null)
        {
            emits_conf = true;
        }
    }

    st.* = .{
        .gpa = gpa,
        .io = std.Io.Threaded.global_single_threaded.io(),
        .device_index = params.device_index,
        .max_slots = req_slots,
        .max_seq_len = req_seq,
        .emits_confidences = emits_conf,
        .driver = driver,
        .ctx = ctx,
        .stream = stream,
        .slot_streams = @splat(std.mem.zeroes(lanes.Stream)),
    };
    st.ctx.d = &st.driver;
    st.stream.d = &st.driver;
    h.copyCstr(&st.model_id, "muse-glimmer-1.5-30b-nvfp4");
    return st;
}

pub fn coreCreateFn(params_opt: ?*const sf.SfCoreCreateParams, out_core_opt: ?*?*sf.SfCore) callconv(.c) sf.SfStatus {
    state.tls_last_err[0] = 0;
    const params = params_opt orelse {
        h.setErrBuf(&state.tls_last_err, "core_create: params is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    const out_core = out_core_opt orelse {
        h.setErrBuf(&state.tls_last_err, "core_create: out_core is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    if (params.struct_size < @sizeOf(sf.SfCoreCreateParams)) {
        h.setErrBuf(&state.tls_last_err, "core_create: struct_size too small", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    if (!state.checkAbiVersion(params.abi_version)) {
        h.setErrBuf(&state.tls_last_err, "core_create: ABI major mismatch", .{});
        return sf.SF_ERR_ABI_MISMATCH;
    }
    if ((params.flags & ~sf.SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0) {
        h.setErrBuf(&state.tls_last_err, "core_create: unknown create flags", .{});
        return sf.SF_ERR_UNSUPPORTED;
    }
    if (params.topology) |top| {
        if (top.world_size > 1 or top.tp_size > 1 or top.pp_size > 1) {
            h.setErrBuf(&state.tls_last_err, "core_create: multi-rank topology unsupported on single-GPU core", .{});
            return sf.SF_ERR_UNSUPPORTED;
        }
    }

    const st = coreCreateImpl(params) catch |e| return switch (e) {
        error.OutOfMemory => sf.SF_ERR_OUT_OF_MEMORY,
        error.Backend => sf.SF_ERR_BACKEND,
    };
    out_core.* = @ptrCast(st);
    return sf.SF_OK;
}

const LoadErr = error{ Backend, Weights, OutOfMemory };

fn coreLoadWeightsImpl(st: *CoreState, dir: []const u8, aux_opt: ?[]const u8) LoadErr!void {
    st.kernels = kern.Kernels.load(&st.ctx, null) catch |e| {
        st.setErr("core_load_weights: Kernels.load failed: {s}", .{@errorName(e)});
        return error.Backend;
    };
    errdefer st.kernels.deinit();

    st.weights = wts.load(st.gpa, st.io, &st.driver, st.stream, &st.kernels, dir, null) catch |e| {
        st.setErr("core_load_weights: weights.load({s}) failed: {s}", .{ dir, @errorName(e) });
        return error.Weights;
    };
    errdefer st.weights.deinit();

    const context: usize = @max(@as(usize, st.max_seq_len) + 16, 512);
    st.model = mdl.Model.init(st.gpa, &st.driver, st.stream, &st.weights, &st.kernels, context, 1, true) catch |e| {
        st.setErr("core_load_weights: Model.init failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.model.deinit();

    const pages_per_slot = (context + kern.page - 1) / kern.page;
    const raw_pages = @as(usize, st.max_slots) * pages_per_slot;
    const pool_pages: usize = @max(@min(raw_pages, 4096), pages_per_slot);
    st.pool = kv.Pool.init(st.gpa, @intCast(pool_pages), st.model.pageBytes()) catch |e| {
        st.setErr("core_load_weights: kv.Pool.init failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.pool.deinit();

    st.model.attach(st.stream, st.max_slots - 1, pool_pages) catch |e| {
        st.setErr("core_load_weights: Model.attach(slots={d}, pages={d}) failed: {s}", .{ st.max_slots, pool_pages, @errorName(e) });
        return error.OutOfMemory;
    };
    st.pool_pages = pool_pages;
    errdefer st.pool_pages = 0;

    const rr = state.ROUND_ROWS;
    st.picks_dev = cuda.DeviceBuffer.alloc(&st.driver, rr * @sizeOf(Pick)) catch |e| {
        st.setErr("core_load_weights: picks_dev alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.picks_dev.free();

    st.picks_host = cuda.HostBuffer.alloc(&st.driver, rr * @sizeOf(Pick)) catch |e| {
        st.setErr("core_load_weights: picks_host alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.picks_host.free();

    st.draw_meta_dev = cuda.DeviceBuffer.alloc(&st.driver, rr * @sizeOf(i32)) catch |e| {
        st.setErr("core_load_weights: draw_meta_dev alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_meta_dev.free();

    st.draw_rules_dev = cuda.DeviceBuffer.alloc(&st.driver, rr * @sizeOf(cuda.sample.Rule)) catch |e| {
        st.setErr("core_load_weights: draw_rules_dev alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_rules_dev.free();

    st.draw_scratch_dev = cuda.DeviceBuffer.alloc(&st.driver, rr * cuda.sample.Draws.row_scratch) catch |e| {
        st.setErr("core_load_weights: draw_scratch_dev alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_scratch_dev.free();

    st.draw_toks_dev = cuda.DeviceBuffer.alloc(&st.driver, rr * @sizeOf(u32)) catch |e| {
        st.setErr("core_load_weights: draw_toks_dev alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_toks_dev.free();

    st.draw_meta_host = cuda.HostBuffer.alloc(&st.driver, rr * @sizeOf(i32)) catch |e| {
        st.setErr("core_load_weights: draw_meta_host alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_meta_host.free();

    st.draw_rules_host = cuda.HostBuffer.alloc(&st.driver, rr * @sizeOf(cuda.sample.Rule)) catch |e| {
        st.setErr("core_load_weights: draw_rules_host alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_rules_host.free();

    st.draw_toks_host = cuda.HostBuffer.alloc(&st.driver, rr * @sizeOf(u32)) catch |e| {
        st.setErr("core_load_weights: draw_toks_host alloc failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };
    errdefer st.draw_toks_host.free();

    if (aux_opt) |aux| {
        const dr = dfl.Drafter.open(st.gpa, st.io, &st.driver, &st.model, &st.kernels, st.stream, aux) catch |e| {
            st.setErr("core_load_weights: aux_dir drafter open failed: {s}", .{@errorName(e)});
            return error.Weights;
        };
        errdefer dr.deinit();

        st.model.setTaps(st.stream, &dr.cfg.taps) catch |e| {
            st.setErr("core_load_weights: setTaps failed: {s}", .{@errorName(e)});
            return error.Backend;
        };
        dr.reserve(st.max_slots) catch |e| {
            st.setErr("core_load_weights: drafter.reserve failed: {s}", .{@errorName(e)});
            return error.OutOfMemory;
        };
        _ = dr.calibrate() catch |e| {
            st.setErr("core_load_weights: drafter.calibrate failed: {s}", .{@errorName(e)});
            return error.Backend;
        };
        var timed: [dc.windows + dc.shared_widths.len]lanes.allocate.Cost = undefined;
        var n_timed: usize = 0;
        for (dr.costs[0..dr.n_costs]) |cc| {
            timed[n_timed] = .{ .width = cc.width, .ms = cc.ms };
            n_timed += 1;
        }
        for (dr.shared[0..dr.n_shared]) |cc| {
            timed[n_timed] = .{ .width = cc.width, .ms = cc.ms };
            n_timed += 1;
        }
        if (n_timed > 0) {
            st.shared_costs = lanes.allocate.extendCosts(st.gpa, timed[0..n_timed], rr) catch |e| {
                st.setErr("core_load_weights: extendCosts failed: {s}", .{@errorName(e)});
                return error.OutOfMemory;
            };
        }
        st.drafter = dr;
    }

    const base = std.fs.path.basename(dir);
    if (base.len > 0) h.copyCstr(&st.model_id, base);
    st.loaded = true;
}

pub fn coreLoadWeightsFn(core_ptr: ?*sf.SfCore, params_opt: ?*const sf.SfWeightLoadParams) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    const params = params_opt orelse {
        st.setErr("core_load_weights: params is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    if (params.struct_size < @sizeOf(sf.SfWeightLoadParams) or !state.checkAbiVersion(params.abi_version)) {
        st.setErr("core_load_weights: invalid struct_size or abi_version", .{});
        return sf.SF_ERR_ABI_MISMATCH;
    }
    if (params.flags != 0) {
        st.setErr("core_load_weights: reserved flags must be 0", .{});
        return sf.SF_ERR_UNSUPPORTED;
    }
    const dir_c = params.model_dir orelse {
        st.setErr("core_load_weights: model_dir is null", .{});
        return sf.SF_ERR_INVALID_ARG;
    };
    const dir = std.mem.span(dir_c);
    if (st.loaded) {
        st.setErr("core_load_weights: weights already loaded", .{});
        return sf.SF_ERR_INVALID_ARG;
    }
    const aux_opt: ?[]const u8 = if (params.aux_dir) |aux_c| blk: {
        const s = std.mem.span(aux_c);
        break :blk if (s.len > 0) s else null;
    } else null;

    coreLoadWeightsImpl(st, dir, aux_opt) catch |e| return switch (e) {
        error.Backend => sf.SF_ERR_BACKEND,
        error.Weights => sf.SF_ERR_WEIGHTS,
        error.OutOfMemory => sf.SF_ERR_OUT_OF_MEMORY,
    };
    return sf.SF_OK;
}

pub fn coreDescribeFn(core_ptr: ?*const sf.SfCore, out_desc_opt: ?*sf.SfModelDesc) callconv(.c) sf.SfStatus {
    const st = state.fromCoreConst(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const desc = out_desc_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (desc.struct_size < @sizeOf(sf.SfModelDesc)) return sf.SF_ERR_BUFFER_TOO_SMALL;
    if (!st.loaded) return sf.SF_ERR_INVALID_ARG;

    desc.* = .{
        .struct_size = @sizeOf(sf.SfModelDesc),
        .abi_version = sf.SF_ABI_VERSION,
        .execution_kind = sf.SF_EXEC_CAUSAL_LM,
        .weight_format = sf.SF_FMT_NVFP4,
        .physical_layers = cfg.layers,
        .execution_steps = cfg.layers,
        .vocab_size = cfg.vocab,
        .max_seq_len = st.max_seq_len,
        .kv_page_tokens = kern.page,
        .max_batch_slots = st.max_slots,
        .max_draft_width = state.MAX_DRAFT_WIDTH,
        .vision_placement = sf.SF_VISION_NONE,
        .state_flags = sf.SF_STATE_PAGED_KV | sf.SF_STATE_RECURRENT_REPLAY,
        .core_cap_flags = sf.SF_CORE_CAP_SLOT_COW |
            sf.SF_CORE_CAP_EXT_DRAFTER |
            sf.SF_CORE_CAP_IN_MODEL_MTP |
            sf.SF_CORE_CAP_LOGITS_TOPK |
            sf.SF_CORE_CAP_BATCHED_PREFILL |
            sf.SF_CORE_CAP_DETERMINISTIC,
        .weights_bytes = st.weights.bytes,
        .kv_pool_bytes = @as(u64, st.pool_pages) * @as(u64, st.model.pageBytes()),
        .recurrent_pool_bytes = 0,
        .scratch_arena_bytes = 0,
        .model_id = st.model_id,
    };
    return sf.SF_OK;
}

pub fn coreCapabilitiesJsonFn(core_ptr: ?*const sf.SfCore, buf_opt: ?[*]u8, buf_cap: usize, out_len_opt: ?*usize) callconv(.c) sf.SfStatus {
    const st = state.fromCoreConst(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const out_len = out_len_opt orelse return sf.SF_ERR_INVALID_ARG;
    var tmp: [512]u8 = undefined;
    const kv_name: []const u8 = if (st.loaded) @tagName(st.model.kv_fmt) else "fp8_wht";
    const json_str = std.fmt.bufPrint(
        &tmp,
        "{{\"core\":\"muse_glimmer_cuda_q\",\"quant\":\"modelopt-nvfp4\",\"kv_fmt\":\"{s}\",\"w4a4_prompt\":true,\"cuda_graphs\":true,\"dflash2_tree_mtp\":true,\"max_slots\":{d},\"max_seq_len\":{d},\"emits_confidences\":{}}}",
        .{ kv_name, st.max_slots, st.max_seq_len, st.emits_confidences },
    ) catch return sf.SF_ERR_INTERNAL;
    out_len.* = json_str.len;
    const buf = buf_opt orelse return sf.SF_ERR_BUFFER_TOO_SMALL;
    if (buf_cap < json_str.len + 1) return sf.SF_ERR_BUFFER_TOO_SMALL;
    @memcpy(buf[0..json_str.len], json_str);
    buf[json_str.len] = 0;
    return sf.SF_OK;
}

pub fn coreDestroyFn(core_ptr: ?*sf.SfCore) callconv(.c) void {
    const st = state.fromCore(core_ptr) orelse return;
    if (st.loaded) {
        for (0..st.max_slots) |i| {
            if (st.slots[i].active) {
                if (st.drafter) |dr| dr.drafter().release(&st.slot_streams[i]);
                st.releasePages(i);
                st.slots[i].active = false;
            }
        }
        st.shared_costs.deinit(st.gpa);
        if (st.drafter) |dr| dr.deinit();
        if (st.logits_host.len > 0) st.gpa.free(st.logits_host);
        st.draw_toks_host.free();
        st.draw_rules_host.free();
        st.draw_meta_host.free();
        st.draw_toks_dev.free();
        st.draw_scratch_dev.free();
        st.draw_rules_dev.free();
        st.draw_meta_dev.free();
        st.picks_host.free();
        st.picks_dev.free();
        st.pool.deinit();
        st.model.deinit();
        st.weights.deinit();
        st.kernels.deinit();
    }
    st.stream.deinit();
    st.ctx.deinit();
    st.driver.close();
    st.gpa.destroy(st);
}

pub fn coreLastErrorFn(core_ptr: ?*const sf.SfCore) callconv(.c) [*:0]const u8 {
    if (state.fromCoreConst(core_ptr)) |st| return @ptrCast(&st.last_err);
    return @ptrCast(&state.tls_last_err);
}
