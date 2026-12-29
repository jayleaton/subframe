//! External DFlash-2 drafter ABI hooks (load, destroy, reset_slot, clone_slot, absorb, propose).
const std = @import("std");
const lanes = @import("lanes");
const mg_q = @import("mg_q");
const sf = @import("sf_abi.zig");
const draft = @import("subframe_core_draft.zig");
const state = @import("cuda_state.zig");

const dfl = mg_q.dflash2;
const MAX_SLOTS = state.MAX_SLOTS;
const MAX_DRAFT_WIDTH = state.MAX_DRAFT_WIDTH;

const DraftLoadErr = error{ Weights, Backend, OutOfMemory };

fn draftLoadImpl(st: *state.CoreState, dir: []const u8) DraftLoadErr!*dfl.Drafter {
    const dr = dfl.Drafter.open(st.gpa, st.io, &st.driver, &st.model, &st.kernels, st.stream, dir) catch |e| {
        st.setErr("draft_load: Drafter.open({s}) failed: {s}", .{ dir, @errorName(e) });
        return error.Weights;
    };
    errdefer dr.deinit();

    st.model.setTaps(st.stream, &dr.cfg.taps) catch |e| {
        st.setErr("draft_load: setTaps failed: {s}", .{@errorName(e)});
        return error.Backend;
    };
    dr.reserve(st.max_slots) catch |e| {
        st.setErr("draft_load: drafter.reserve failed: {s}", .{@errorName(e)});
        return error.OutOfMemory;
    };

    var opened: [MAX_SLOTS]bool = @splat(false);
    errdefer for (0..st.max_slots) |j| {
        if (opened[j]) dr.drafter().release(&st.slot_streams[j]);
    };
    for (0..st.max_slots) |i| {
        if (st.slots[i].active) {
            st.slot_streams[i] = std.mem.zeroes(lanes.Stream);
            dr.drafter().open(&st.slot_streams[i]) catch |e| {
                st.setErr("draft_load: drafter.open(slot={d}) failed: {s}", .{ i, @errorName(e) });
                return error.OutOfMemory;
            };
            opened[i] = true;
        }
    }
    return dr;
}

pub fn draftLoadFn(
    core_ptr: ?*sf.SfCore,
    params_opt: ?*const sf.SfDraftLoadParams,
    out_dr_opt: ?*?*sf.SfDrafter,
    out_desc_opt: ?*sf.SfDrafterDesc,
) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    const params = params_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out_dr = out_dr_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out_desc = out_desc_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (!st.loaded) return sf.SF_ERR_INVALID_ARG;
    if (params.struct_size < @sizeOf(sf.SfDraftLoadParams) or out_desc.struct_size < @sizeOf(sf.SfDrafterDesc)) {
        return sf.SF_ERR_BUFFER_TOO_SMALL;
    }
    const dir_c = params.drafter_dir orelse return sf.SF_ERR_INVALID_ARG;
    const dir = std.mem.span(dir_c);

    if (st.drafter) |existing| {
        for (0..st.max_slots) |i| {
            if (st.slots[i].active) existing.drafter().release(&st.slot_streams[i]);
        }
        existing.deinit();
        st.drafter = null;
    }

    const dr = draftLoadImpl(st, dir) catch |e| return switch (e) {
        error.Weights => sf.SF_ERR_WEIGHTS,
        error.Backend => sf.SF_ERR_BACKEND,
        error.OutOfMemory => sf.SF_ERR_OUT_OF_MEMORY,
    };
    st.drafter = dr;
    out_dr.* = @ptrCast(dr);

    var d_flags: u32 = sf.SF_DRAFTER_FLAG_REQUIRES_PREFILL_ABSORB | sf.SF_DRAFTER_FLAG_SUPPORTS_CLONE_SLOT;
    if (st.emits_confidences) d_flags |= sf.SF_DRAFTER_FLAG_EMITS_CONFIDENCES;
    const w = if (params.max_draft_width > 0) @min(params.max_draft_width, MAX_DRAFT_WIDTH) else MAX_DRAFT_WIDTH;
    out_desc.* = .{
        .struct_size = @sizeOf(sf.SfDrafterDesc),
        .abi_version = sf.SF_ABI_VERSION,
        .max_draft_width = w,
        .step1_width = w,
        .est_draft_us = 3500,
        .drafter_flags = d_flags,
    };
    return sf.SF_OK;
}

pub fn draftDestroyFn(core_ptr: ?*sf.SfCore, dr_ptr: ?*sf.SfDrafter) callconv(.c) void {
    const st = state.fromCore(core_ptr) orelse return;
    if (dr_ptr == null) return;
    if (st.drafter) |dr| {
        for (0..st.max_slots) |i| {
            if (st.slots[i].active) dr.drafter().release(&st.slot_streams[i]);
        }
        dr.deinit();
        st.drafter = null;
    }
}

pub fn draftResetSlotFn(core_ptr: ?*sf.SfCore, _: ?*sf.SfDrafter, slot_id: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    if (slot_id >= st.max_slots or !st.slots[slot_id].active) return sf.SF_ERR_INVALID_SLOT;
    st.resetDrafterLane(slot_id) catch return sf.SF_ERR_BACKEND;
    return sf.SF_OK;
}

pub fn draftCloneSlotFn(core_ptr: ?*sf.SfCore, _: ?*sf.SfDrafter, src_slot: u32, dst_slot: u32, prefix_tokens: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    st.clearErr();
    if (st.drafter == null) return sf.SF_ERR_INVALID_ARG;
    if (src_slot >= st.max_slots or !st.slots[src_slot].active) return sf.SF_ERR_INVALID_SLOT;
    if (dst_slot >= st.max_slots or !st.slots[dst_slot].active) return sf.SF_ERR_INVALID_SLOT;
    st.cloneDrafterLane(src_slot, dst_slot, prefix_tokens) catch |e| {
        st.setErr("draft_clone_slot: cloneDrafterLane failed: {s}", .{@errorName(e)});
        return sf.SF_ERR_BACKEND;
    };
    return sf.SF_OK;
}

pub fn draftAbsorbFn(
    core_ptr: ?*sf.SfCore,
    _: ?*sf.SfDrafter,
    slot_ids_opt: ?[*]const u32,
    accepted_opt: ?[*]const u32,
    num_slots: u32,
) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const dr = st.drafter orelse return sf.SF_ERR_INVALID_ARG;
    if (num_slots == 0) return sf.SF_OK;
    const slot_ids = slot_ids_opt orelse return sf.SF_ERR_INVALID_ARG;
    const accepted = accepted_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (num_slots > st.max_slots) return sf.SF_ERR_INVALID_ARG;

    const n: usize = num_slots;
    var starts: [MAX_SLOTS]u32 = undefined;
    var counts: [MAX_SLOTS]u32 = undefined;
    var is_prompts: [MAX_SLOTS]bool = undefined;
    for (0..n) |i| {
        const sid = slot_ids[i];
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
        const sl = &st.slots[sid];
        starts[i] = if (sl.last_was_prefill) sl.last_tap_start else sl.last_committed_base;
        counts[i] = accepted[i];
        is_prompts[i] = sl.last_was_prefill;
    }

    draft.absorbBatchLinear(dr, &st.model, &st.slot_streams, slot_ids[0..n], starts[0..n], counts[0..n], is_prompts[0..n]) catch |e| {
        st.setErr("draft_absorb: absorbBatchLinear failed: {s}", .{@errorName(e)});
        return sf.SF_ERR_BACKEND;
    };
    for (0..n) |i| {
        const sid = slot_ids[i];
        st.slots[sid].absorbed_len = starts[i] + counts[i];
    }
    return sf.SF_OK;
}

pub fn draftProposeFn(
    core_ptr: ?*sf.SfCore,
    _: ?*sf.SfDrafter,
    in_opt: ?*const sf.SfDraftProposeInput,
    out_opt: ?*sf.SfDraftProposeOutput,
) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    const dr = st.drafter orelse return sf.SF_ERR_INVALID_ARG;
    const in = in_opt orelse return sf.SF_ERR_INVALID_ARG;
    const out = out_opt orelse return sf.SF_ERR_INVALID_ARG;
    if (in.num_slots == 0) return sf.SF_OK;
    if (in.num_slots > st.max_slots) return sf.SF_ERR_INVALID_ARG;

    const n: usize = in.num_slots;
    const slot_ids = (in.slot_ids orelse return sf.SF_ERR_INVALID_ARG)[0..n];
    const pos_offsets = (in.pos_offsets orelse return sf.SF_ERR_INVALID_ARG)[0..n];
    const anchors = (in.anchor_tokens orelse return sf.SF_ERR_INVALID_ARG)[0..n];
    const target_widths = (in.target_widths orelse return sf.SF_ERR_INVALID_ARG)[0..n];
    const out_toks = (out.out_draft_tokens orelse return sf.SF_ERR_INVALID_ARG)[0..out.out_tokens_cap];
    const out_widths = (out.out_widths orelse return sf.SF_ERR_INVALID_ARG)[0..n];
    const out_confs: ?[]f32 = if (out.out_confidences) |p| p[0..out.out_tokens_cap] else null;

    for (slot_ids) |sid| {
        if (sid >= st.max_slots or !st.slots[sid].active) return sf.SF_ERR_INVALID_SLOT;
    }

    draft.proposeLinearBatch(dr, &st.slot_streams, slot_ids, pos_offsets, anchors, target_widths, out_toks, out_widths, out_confs) catch |e| {
        st.setErr("draft_propose: proposeLinearBatch failed: {s}", .{@errorName(e)});
        if (e == error.BufferTooSmall) return sf.SF_ERR_BUFFER_TOO_SMALL;
        return sf.SF_ERR_BACKEND;
    };
    return sf.SF_OK;
}

pub fn draftSpillFn(core_ptr: ?*sf.SfCore, drafter_ptr: ?*sf.SfDrafter, _: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    if (drafter_ptr == null or st.drafter == null) return sf.SF_ERR_INVALID_ARG;
    return sf.SF_ERR_UNSUPPORTED;
}

pub fn draftRestoreFn(core_ptr: ?*sf.SfCore, drafter_ptr: ?*sf.SfDrafter, _: u32) callconv(.c) sf.SfStatus {
    const st = state.fromCore(core_ptr) orelse return sf.SF_ERR_INVALID_ARG;
    if (drafter_ptr == null or st.drafter == null) return sf.SF_ERR_INVALID_ARG;
    return sf.SF_ERR_UNSUPPORTED;
}
