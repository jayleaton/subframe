//! Slot allocation, reset, COW clone, snapshot/rollback, atomic batch commit, and stats for the CUDA Model Core.
const std = @import("std");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const state = @import("cuda_state.zig");

const cfg = mg_q.config;
const kern = mg_q.kernels;
const mdl = mg_q.model;

pub fn slotAllocFn(core_ptr: ?*sf.SfCore, out_slot_id_opt: ?*u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const out_id = out_slot_id_opt orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (!st.loaded) return sf.SF_ERR_INVALID_ARG;
    for (0..st.max_slots) |i| {
        if (!st.slots[i].active) {
            st.slots[i] = .{ .active = true };
            st.slot_streams[i] = std.mem.zeroes(lanes.Stream);
            if (st.drafter) |dr| {
                dr.drafter().open(&st.slot_streams[i]) catch |e| {
                    st.slots[i].active = false;
                    st.setErr("slot_alloc: drafter open failed: {s}", .{@errorName(e)});
                    return sf.SF_ERR_OUT_OF_MEMORY;
                };
            }
            out_id.* = @intCast(i);
            return sf.SF_OK;
        }
    }
    st.setErr("slot_alloc: all {d} slots active", .{st.max_slots});
    return sf.SF_ERR_NO_FREE_SLOTS;
}

pub fn slotFreeFn(core_ptr: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) {
        st.setErr("slot_free: invalid slot {d}", .{slot_id});
        return sf.SF_ERR_INVALID_SLOT;
    }
    if (st.drafter) |dr| dr.drafter().release(&st.slot_streams[slot_id]);
    st.releasePages(slot_id);
    st.slots[slot_id] = .{};
    return sf.SF_OK;
}

pub fn slotResetFn(core_ptr: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) {
        st.setErr("slot_reset: invalid slot {d}", .{slot_id});
        return sf.SF_ERR_INVALID_SLOT;
    }
    st.releasePages(slot_id);
    st.slots[slot_id] = .{ .active = true };
    st.resetDrafterLane(slot_id) catch |e| {
        st.setErr("slot_reset: resetDrafterLane failed: {s}", .{@errorName(e)});
        return sf.SF_ERR_BACKEND;
    };
    return sf.SF_OK;
}

pub fn slotCloneCowFn(core_ptr: ?*sf.SfCore, src_slot: u32, prefix_tokens: u32, out_dst_opt: ?*u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const out_dst = out_dst_opt orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (!st.loaded) return sf.SF_ERR_INVALID_ARG;
    if (src_slot >= st.max_slots or !st.slots[src_slot].active) {
        st.setErr("slot_clone_cow: invalid src slot {d}", .{src_slot});
        return sf.SF_ERR_INVALID_SLOT;
    }
    const src_sl = &st.slots[src_slot];
    if (prefix_tokens > src_sl.len) {
        st.setErr("slot_clone_cow: prefix_tokens {d} > src.len {d}", .{ prefix_tokens, src_sl.len });
        return sf.SF_ERR_INVALID_ARG;
    }
    if (prefix_tokens > 0) {
        const win_start: usize = @as(usize, prefix_tokens) -| cfg.sliding_window;
        if (@as(usize, src_sl.hi) > win_start + mdl.ring) {
            st.setErr("slot_clone_cow: sliding window overwritten (hi={d}, prefix={d})", .{ src_sl.hi, prefix_tokens });
            return sf.SF_ERR_STATE_NOT_REPLAYABLE;
        }
    }

    var dst_opt: ?usize = null;
    for (0..st.max_slots) |i| {
        if (!st.slots[i].active) {
            dst_opt = i;
            break;
        }
    }
    const dst = dst_opt orelse {
        st.setErr("slot_clone_cow: all {d} slots active", .{st.max_slots});
        return sf.SF_ERR_NO_FREE_SLOTS;
    };

    st.slots[dst] = .{ .active = true };
    st.slot_streams[dst] = std.mem.zeroes(lanes.Stream);
    if (st.drafter) |dr| {
        dr.drafter().open(&st.slot_streams[dst]) catch |e| {
            st.slots[dst] = .{};
            st.setErr("slot_clone_cow: drafter open failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_OUT_OF_MEMORY;
        };
    }

    var ok = false;
    defer if (!ok) {
        if (st.drafter) |dr| dr.drafter().release(&st.slot_streams[dst]);
        st.releasePages(dst);
        st.slots[dst] = .{};
    };

    if (prefix_tokens > 0) {
        st.ensurePages(dst, prefix_tokens) catch |e| {
            st.setErr("slot_clone_cow: ensurePages({d}) failed: {s}", .{ prefix_tokens, @errorName(e) });
            return sf.SF_ERR_OUT_OF_MEMORY;
        };

        const full_pages = (@as(usize, prefix_tokens) + kern.page - 1) / kern.page;
        if (full_pages > st.slots[src_slot].mapped_pages or full_pages > st.slots[dst].mapped_pages) {
            st.setErr("slot_clone_cow: mapped pages insufficient ({d})", .{full_pages});
            return sf.SF_ERR_INTERNAL;
        }
        const per = st.model.perSlot();
        const page_bytes = st.model.pageBytes();
        for (0..full_pages) |pg| {
            const src_pid = st.model.ids[@as(usize, src_slot) * per + pg];
            const dst_pid = st.model.ids[dst * per + pg];
            st.driver.check(
                st.driver.api.cuMemcpyDtoDAsync_v2(
                    st.model.arena + @as(u64, dst_pid) * page_bytes,
                    st.model.arena + @as(u64, src_pid) * page_bytes,
                    page_bytes,
                    st.stream.handle,
                ),
                "cuMemcpyDtoDAsync(kv_page)",
            ) catch |e| {
                st.setErr("slot_clone_cow: page copy failed: {s}", .{@errorName(e)});
                return sf.SF_ERR_BACKEND;
            };
        }

        const tail: usize = @min(@as(usize, prefix_tokens), cfg.sliding_window);
        const rb: usize = st.model.w.kv_width * 2;
        for (0..mdl.sliding_layers) |l| {
            for ([_]bool{ false, true }) |val| {
                const ring_base = st.model.ringOf(l, val);
                const src_ring = ring_base + @as(u64, src_slot) * mdl.ring * rb;
                const dst_ring = ring_base + @as(u64, dst) * mdl.ring * rb;
                var p: usize = @as(usize, prefix_tokens) - tail;
                while (p < prefix_tokens) {
                    const row = p % mdl.ring;
                    const run = @min(@as(usize, prefix_tokens) - p, mdl.ring - row);
                    st.driver.check(
                        st.driver.api.cuMemcpyDtoDAsync_v2(
                            dst_ring + row * rb,
                            src_ring + row * rb,
                            run * rb,
                            st.stream.handle,
                        ),
                        "cuMemcpyDtoDAsync(sliding_ring)",
                    ) catch |e| {
                        st.setErr("slot_clone_cow: ring copy failed: {s}", .{@errorName(e)});
                        return sf.SF_ERR_BACKEND;
                    };
                    p += run;
                }
            }
        }

        st.cloneDrafterLane(src_slot, @intCast(dst), prefix_tokens) catch |e| {
            st.setErr("slot_clone_cow: cloneDrafterLane failed: {s}", .{@errorName(e)});
            return sf.SF_ERR_BACKEND;
        };

        st.slots[dst].len = prefix_tokens;
        st.slots[dst].hi = prefix_tokens;
        st.slots[dst].last_tap_start = prefix_tokens;
        st.slots[dst].last_tap_rows = 0;
        st.slots[dst].last_was_prefill = false;
    }

    ok = true;
    out_dst.* = @intCast(dst);
    return sf.SF_OK;
}

pub fn slotSnapshotFn(core_ptr: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.slots[slot_id].snap_len = st.slots[slot_id].len;
    st.slots[slot_id].has_snap = true;
    return sf.SF_OK;
}

pub fn slotRollbackFn(core_ptr: ?*sf.SfCore, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    var sl = &st.slots[slot_id];
    if (sl.pending_verify_rows > 0) {
        sl.len = sl.verify_base;
        sl.pending_verify_rows = 0;
        return sf.SF_OK;
    }
    if (sl.has_snap) {
        sl.len = sl.snap_len;
        sl.has_snap = false;
        return sf.SF_OK;
    }
    return sf.SF_OK;
}

pub fn slotCommitBatchFn(core_ptr: ?*sf.SfCore, slot_ids_opt: ?[*]const u32, accepted_opt: ?[*]const u32, num_slots: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (num_slots == 0) return sf.SF_OK;
    const slot_ids = slot_ids_opt orelse return sf.SF_ERR_INVALID_ARG;
    const accepted = accepted_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (num_slots > st.max_slots) return sf.SF_ERR_INVALID_ARG;

    var seen: [state.MAX_SLOTS]bool = @splat(false);
    for (0..num_slots) |i| {
        const sid = slot_ids[i];
        if (sid >= st.max_slots or !st.slots[sid].active) {
            st.setErr("slot_commit_batch: invalid slot {d}", .{sid});
            return sf.SF_ERR_INVALID_SLOT;
        }
        if (seen[sid]) {
            st.setErr("slot_commit_batch: duplicate slot {d}", .{sid});
            return sf.SF_ERR_INVALID_ARG;
        }
        seen[sid] = true;
        const sl = &st.slots[sid];
        if (sl.pending_verify_rows == 0) {
            st.setErr("slot_commit_batch: slot {d} has no pending verify", .{sid});
            return sf.SF_ERR_INVALID_ARG;
        }
        if (accepted[i] > sl.pending_verify_rows) {
            st.setErr("slot_commit_batch: accepted {d} > verified {d}", .{ accepted[i], sl.pending_verify_rows });
            return sf.SF_ERR_INVALID_ARG;
        }
    }

    for (0..num_slots) |i| {
        const sid = slot_ids[i];
        const acc = accepted[i];
        var sl = &st.slots[sid];
        sl.len = sl.verify_base + acc;
        sl.last_committed_base = sl.verify_base;
        sl.last_committed_count = acc;
        sl.pending_verify_rows = 0;
        sl.has_snap = false;
    }
    return sf.SF_OK;
}

pub fn slotSpillFn(core_ptr: ?*sf.SfCore, _: u32) callconv(.c) sf.SfStatus {
    if (state.fromCore(core_ptr)) |st| st.setErr("slot_spill: unsupported", .{});
    return sf.SF_ERR_UNSUPPORTED;
}

pub fn slotRestoreFn(core_ptr: ?*sf.SfCore, _: u32) callconv(.c) sf.SfStatus {
    if (state.fromCore(core_ptr)) |st| st.setErr("slot_restore: unsupported", .{});
    return sf.SF_ERR_UNSUPPORTED;
}

pub fn slotStatsFn(core_ptr: ?*const sf.SfCore, out_stats_opt: ?*sf.SfSlotStats) callconv(.c) sf.SfStatus {
    const st = state.fromCoreConst(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const stats = out_stats_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (stats.struct_size < @sizeOf(sf.SfSlotStats)) return sf.SF_ERR_BUFFER_TOO_SMALL;
    var active: u32 = 0;
    var pages_used: u32 = 0;
    for (0..st.max_slots) |i| {
        if (st.slots[i].active) {
            active += 1;
            pages_used += @intCast(st.slots[i].mapped_pages);
        }
    }
    stats.* = .{
        .struct_size = @sizeOf(sf.SfSlotStats),
        .abi_version = sf.SF_ABI_VERSION,
        .active_slots = active,
        .free_slots = st.max_slots - active,
        .kv_pages_used = pages_used,
        .kv_pages_total = @intCast(st.pool_pages),
        .spilled_slots = 0,
        ._pad0 = 0,
    };
    return sf.SF_OK;
}
