//! Core state, slot bookkeeping, KV page leasing, and DFlash-2 lane cloning for the CUDA Model Core.
const std = @import("std");
const cuda = @import("cuda");
const core_mod = @import("core");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const h = @import("subframe_core_helpers.zig");
const draft = @import("subframe_core_draft.zig");

const kv = core_mod.kv_pool;
const kern = mg_q.kernels;
const wts = mg_q.weights;
const mdl = mg_q.model;
const dfl = mg_q.dflash2;

pub const MAX_SLOTS: usize = draft.MAX_SLOTS;
pub const MAX_DRAFT_WIDTH: u32 = draft.MAX_DRAFT_WIDTH;
pub const DEFAULT_CONTEXT: u32 = 65536;
pub const MAX_CONTEXT: u32 = 460800;
pub const ROUND_ROWS: usize = mdl.round_rows; // 256
pub const KNOWN_STEP_FLAGS: u32 = sf.SF_STEP_FLAG_DETERMINISTIC |
    sf.SF_STEP_FLAG_USE_MTP |
    sf.SF_STEP_FLAG_RETURN_TOPK |
    sf.SF_STEP_FLAG_CAPTURE_PHASE |
    sf.SF_STEP_FLAG_ALL_ROW_LOGITS |
    sf.SF_STEP_FLAG_PREFILL_NO_LOGITS;

pub threadlocal var tls_last_err: [256]u8 = @splat(0);

pub const SlotState = struct {
    active: bool = false,
    len: u32 = 0,
    hi: u32 = 0,
    snap_len: u32 = 0,
    has_snap: bool = false,
    verify_base: u32 = 0,
    pending_verify_rows: u32 = 0,
    last_tap_start: u32 = 0,
    last_tap_rows: u32 = 0,
    last_was_prefill: bool = false,
    last_committed_base: u32 = 0,
    last_committed_count: u32 = 0,
    absorbed_len: u32 = 0,
    lease: kv.Lease = .{},
    mapped_pages: usize = 0,
};

const MapCtx = struct { core: *CoreState, slot: usize };

pub const CoreState = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    device_index: u32,
    max_slots: u32,
    max_seq_len: u32,
    emits_confidences: bool = false,
    driver: cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    loaded: bool = false,
    kernels: kern.Kernels = undefined,
    weights: wts.Weights = undefined,
    model: mdl.Model = undefined,
    pool: kv.Pool = undefined,
    pool_pages: usize = 0,
    picks_dev: cuda.DeviceBuffer = undefined,
    picks_host: cuda.HostBuffer = undefined,
    draw_meta_dev: cuda.DeviceBuffer = undefined,
    draw_rules_dev: cuda.DeviceBuffer = undefined,
    draw_scratch_dev: cuda.DeviceBuffer = undefined,
    draw_toks_dev: cuda.DeviceBuffer = undefined,
    draw_meta_host: cuda.HostBuffer = undefined,
    draw_rules_host: cuda.HostBuffer = undefined,
    draw_toks_host: cuda.HostBuffer = undefined,
    logits_host: []u16 = &.{},
    drafter: ?*dfl.Drafter = null,
    shared_costs: lanes.table.Table = .{},
    slots: [MAX_SLOTS]SlotState = @splat(.{}),
    slot_streams: [MAX_SLOTS]lanes.Stream = undefined,
    model_id: [64]u8 = @splat(0),
    last_err: [256]u8 = @splat(0),

    pub fn setErr(self: *CoreState, comptime fmt: []const u8, args: anytype) void {
        h.setErrBuf(&self.last_err, fmt, args);
    }

    pub fn clearErr(self: *CoreState) void {
        self.last_err[0] = 0;
    }

    fn mapWrite(ctx_ptr: *anyopaque, ids: []const u32, from: usize) anyerror!void {
        const mc: *const MapCtx = @ptrCast(@alignCast(ctx_ptr));
        try mc.core.model.mapPages(mc.core.stream, mc.slot, ids[from..], from);
    }

    pub fn ensurePages(self: *CoreState, slot_idx: usize, needed_tokens: usize) !void {
        const pages_needed = (needed_tokens + 16 + kern.page - 1) / kern.page;
        var sl = &self.slots[slot_idx];
        if (pages_needed <= sl.mapped_pages) return;
        const delta = pages_needed - sl.mapped_pages;
        try self.pool.promise(&sl.lease, delta);
        var mc: MapCtx = .{ .core = self, .slot = slot_idx };
        try self.pool.cover(&sl.lease, pages_needed, .{ .ctx = &mc, .write = mapWrite });
        sl.mapped_pages = pages_needed;
    }

    pub fn releasePages(self: *CoreState, slot_idx: usize) void {
        var sl = &self.slots[slot_idx];
        if (sl.mapped_pages > 0 or sl.lease.ids.items.len > 0 or sl.lease.promised > 0) {
            self.model.unmapPages(self.stream, slot_idx);
            self.pool.finish(&sl.lease);
            sl.mapped_pages = 0;
        }
    }

    pub fn resetDrafterLane(self: *CoreState, slot_idx: usize) !void {
        if (self.drafter) |dr| {
            const d_vt = dr.drafter();
            d_vt.release(&self.slot_streams[slot_idx]);
            self.slot_streams[slot_idx] = std.mem.zeroes(lanes.Stream);
            try d_vt.open(&self.slot_streams[slot_idx]);
        }
        self.slots[slot_idx].absorbed_len = 0;
    }

    pub fn cloneDrafterLane(self: *CoreState, src_slot: u32, dst_slot: u32, prefix_tokens: u32) !void {
        const dr = self.drafter orelse {
            self.slots[dst_slot].absorbed_len = 0;
            return;
        };
        if (prefix_tokens == 0) {
            self.slots[dst_slot].absorbed_len = 0;
            return;
        }
        var src_sl = &self.slots[src_slot];
        if (src_sl.absorbed_len < src_sl.len and src_sl.last_tap_rows > 0) {
            const sids = [1]u32{src_slot};
            const starts = [1]u32{src_sl.last_tap_start};
            const rows = [1]u32{src_sl.last_tap_rows};
            const prefs = [1]bool{src_sl.last_was_prefill};
            try draft.absorbBatchPrefillRanges(dr, &self.model, &self.slot_streams, &sids, &starts, &rows, &prefs);
            src_sl.absorbed_len = src_sl.len;
            src_sl.last_tap_rows = 0;
        }
        const src_lane = dr.lanes.get(&self.slot_streams[src_slot]) orelse return error.DraftStreamUnknown;
        const dst_lane = dr.lanes.get(&self.slot_streams[dst_slot]) orelse return error.DraftStreamUnknown;
        const ring_rows: u64 = dr.cfg.ringRows();
        const valid_from: u64 = @max(src_lane.from, src_lane.end -| ring_rows);
        const clamped_end: u64 = @min(src_lane.end, @as(u64, prefix_tokens));
        if (clamped_end > valid_from) {
            if (dst_lane.from == valid_from and dst_lane.end == clamped_end) return;
            try self.driver.check(
                self.driver.api.cuMemcpyDtoDAsync_v2(dst_lane.ring.ptr, src_lane.ring.ptr, src_lane.ring.len, self.stream.handle),
                "cuMemcpyDtoDAsync(drafter_lane)",
            );
            dst_lane.from = valid_from;
            dst_lane.end = clamped_end;
        } else {
            dst_lane.from = 0;
            dst_lane.end = 0;
        }
        dst_lane.held_len = 0;
        dst_lane.grown = 0;
        dst_lane.greedy = false;
        self.slot_streams[dst_slot].prompt_len = @intCast(dst_lane.end);
        self.slots[dst_slot].absorbed_len = @intCast(dst_lane.end);
    }

    pub fn drawBufs(self: *CoreState) draft.DrawBufs {
        return .{
            .meta_dev = self.draw_meta_dev.ptr,
            .rules_dev = self.draw_rules_dev.ptr,
            .scratch_dev = self.draw_scratch_dev.ptr,
            .toks_dev = self.draw_toks_dev.ptr,
            .meta_host = self.draw_meta_host.slice(i32),
            .rules_host = self.draw_rules_host.slice(cuda.sample.Rule),
            .toks_host = self.draw_toks_host.slice(u32),
        };
    }
};

pub fn fromCore(p: ?*sf.SfCore) ?*CoreState {
    const ptr = p orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub fn fromCoreConst(p: ?*const sf.SfCore) ?*const CoreState {
    const ptr = p orelse return null;
    return @ptrCast(@alignCast(ptr));
}

pub fn checkAbiVersion(v: u32) bool {
    return (v >> 16) == sf.SF_ABI_VERSION_MAJOR;
}
