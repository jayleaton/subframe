const std = @import("std");
const config = @import("config.zig");

pub const KV_PAGE_TOKENS: u32 = 16;
pub const MAX_SLOTS: usize = 16;
pub const MAX_DRAFT_WIDTH: u32 = 8;
pub const MAX_VERIFY_TOKENS: usize = MAX_DRAFT_WIDTH + 1;

pub const SlotState = struct {
    active: bool = false,
    seq_len: u32 = 0,
    snap_len: u32 = 0,
    verify_rows: u32 = 0,
    verify_pos0: u32 = 0,
    verify_tokens: [MAX_VERIFY_TOKENS]u32 = @splat(0),

    // Per-slot KV cache for full-attention layers (stored as BF16 u16).
    // Layout: [num_full_layers][num_kv_heads][max_seq_len][head_dim]
    kv_k: []u16 = &.{},
    kv_v: []u16 = &.{},

    // Per-slot Gated DeltaNet FP32 recurrent state.
    // Layout: [num_linear_layers][num_v_heads][dk * dv]
    ssm: []f32 = &.{},
    snap_ssm: []f32 = &.{},

    // Per-slot Gated DeltaNet causal conv1d ring/tail state.
    // Layout: [num_linear_layers][(conv_kernel - 1) * conv_dim]
    conv: []f32 = &.{},
    snap_conv: []f32 = &.{},
};

pub const SlotPool = struct {
    allocator: std.mem.Allocator,
    max_slots: u32,
    max_seq_len: u32,
    num_full_layers: u32,
    num_linear_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    linear_num_v_heads: u32,
    linear_dk: u32,
    linear_dv: u32,
    conv_tail_len: u32,
    conv_dim: usize,

    kv_per_slot_elems: usize,
    ssm_per_slot_elems: usize,
    conv_per_slot_elems: usize,

    kv_k_backing: []u16,
    kv_v_backing: []u16,
    ssm_backing: []f32,
    snap_ssm_backing: []f32,
    conv_backing: []f32,
    snap_conv_backing: []f32,

    slots: [MAX_SLOTS]SlotState,
    kv_pool_bytes: u64,
    recurrent_pool_bytes: u64,

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: *const config.Config,
        max_slots: u32,
        max_seq_len: u32,
    ) !SlotPool {
        const clamped_slots = @min(max_slots, MAX_SLOTS);
        const n_full = cfg.numFullLayers();
        const n_lin = cfg.numLinearLayers();
        const conv_tail = cfg.linear_conv_kernel_dim - 1;
        const conv_dim = cfg.linearConvDim();

        const kv_per_slot = @as(usize, n_full) * @as(usize, cfg.num_key_value_heads) *
            @as(usize, max_seq_len) * @as(usize, cfg.head_dim);
        const ssm_per_slot = @as(usize, n_lin) * @as(usize, cfg.linear_num_value_heads) *
            @as(usize, cfg.linear_key_head_dim) * @as(usize, cfg.linear_value_head_dim);
        const conv_per_slot = @as(usize, n_lin) * @as(usize, conv_tail) * conv_dim;

        const kv_k_backing = try allocator.alloc(u16, kv_per_slot * clamped_slots);
        errdefer allocator.free(kv_k_backing);
        const kv_v_backing = try allocator.alloc(u16, kv_per_slot * clamped_slots);
        errdefer allocator.free(kv_v_backing);
        const ssm_backing = try allocator.alloc(f32, ssm_per_slot * clamped_slots);
        errdefer allocator.free(ssm_backing);
        const snap_ssm_backing = try allocator.alloc(f32, ssm_per_slot * clamped_slots);
        errdefer allocator.free(snap_ssm_backing);
        const conv_backing = try allocator.alloc(f32, conv_per_slot * clamped_slots);
        errdefer allocator.free(conv_backing);
        const snap_conv_backing = try allocator.alloc(f32, conv_per_slot * clamped_slots);
        errdefer allocator.free(snap_conv_backing);

        @memset(kv_k_backing, 0);
        @memset(kv_v_backing, 0);
        @memset(ssm_backing, 0);
        @memset(snap_ssm_backing, 0);
        @memset(conv_backing, 0);
        @memset(snap_conv_backing, 0);

        var slots: [MAX_SLOTS]SlotState = @splat(.{});
        for (0..clamped_slots) |s| {
            slots[s] = .{
                .active = false,
                .seq_len = 0,
                .snap_len = 0,
                .kv_k = kv_k_backing[s * kv_per_slot .. (s + 1) * kv_per_slot],
                .kv_v = kv_v_backing[s * kv_per_slot .. (s + 1) * kv_per_slot],
                .ssm = ssm_backing[s * ssm_per_slot .. (s + 1) * ssm_per_slot],
                .snap_ssm = snap_ssm_backing[s * ssm_per_slot .. (s + 1) * ssm_per_slot],
                .conv = conv_backing[s * conv_per_slot .. (s + 1) * conv_per_slot],
                .snap_conv = snap_conv_backing[s * conv_per_slot .. (s + 1) * conv_per_slot],
            };
        }

        const kv_bytes = @as(u64, kv_k_backing.len + kv_v_backing.len) * @sizeOf(u16);
        const rec_bytes = @as(u64, ssm_backing.len + snap_ssm_backing.len + conv_backing.len + snap_conv_backing.len) * @sizeOf(f32);

        return .{
            .allocator = allocator,
            .max_slots = clamped_slots,
            .max_seq_len = max_seq_len,
            .num_full_layers = n_full,
            .num_linear_layers = n_lin,
            .num_kv_heads = cfg.num_key_value_heads,
            .head_dim = cfg.head_dim,
            .linear_num_v_heads = cfg.linear_num_value_heads,
            .linear_dk = cfg.linear_key_head_dim,
            .linear_dv = cfg.linear_value_head_dim,
            .conv_tail_len = conv_tail,
            .conv_dim = conv_dim,
            .kv_per_slot_elems = kv_per_slot,
            .ssm_per_slot_elems = ssm_per_slot,
            .conv_per_slot_elems = conv_per_slot,
            .kv_k_backing = kv_k_backing,
            .kv_v_backing = kv_v_backing,
            .ssm_backing = ssm_backing,
            .snap_ssm_backing = snap_ssm_backing,
            .conv_backing = conv_backing,
            .snap_conv_backing = snap_conv_backing,
            .slots = slots,
            .kv_pool_bytes = kv_bytes,
            .recurrent_pool_bytes = rec_bytes,
        };
    }

    pub fn deinit(self: *SlotPool) void {
        self.allocator.free(self.kv_k_backing);
        self.allocator.free(self.kv_v_backing);
        self.allocator.free(self.ssm_backing);
        self.allocator.free(self.snap_ssm_backing);
        self.allocator.free(self.conv_backing);
        self.allocator.free(self.snap_conv_backing);
        self.* = undefined;
    }

    pub fn isActive(self: *const SlotPool, slot_id: u32) bool {
        return slot_id < self.max_slots and self.slots[slot_id].active;
    }

    pub fn allocSlot(self: *SlotPool) ?u32 {
        for (0..self.max_slots) |i| {
            if (!self.slots[i].active) {
                self.slots[i].active = true;
                self.resetSlot(@intCast(i));
                return @intCast(i);
            }
        }
        return null;
    }

    pub fn freeSlot(self: *SlotPool, slot_id: u32) bool {
        if (slot_id >= self.max_slots) return false;
        self.resetSlot(slot_id);
        self.slots[slot_id].active = false;
        return true;
    }

    pub fn resetSlot(self: *SlotPool, slot_id: u32) void {
        const s = &self.slots[slot_id];
        s.seq_len = 0;
        s.snap_len = 0;
        s.verify_rows = 0;
        s.verify_pos0 = 0;
        @memset(s.ssm, 0);
        @memset(s.snap_ssm, 0);
        @memset(s.conv, 0);
        @memset(s.snap_conv, 0);
    }

    pub fn snapshotSlot(self: *SlotPool, slot_id: u32) void {
        const s = &self.slots[slot_id];
        s.snap_len = s.seq_len;
        @memcpy(s.snap_ssm, s.ssm);
        @memcpy(s.snap_conv, s.conv);
    }

    pub fn rollbackSlot(self: *SlotPool, slot_id: u32) void {
        const s = &self.slots[slot_id];
        s.seq_len = s.snap_len;
        s.verify_rows = 0;
        @memcpy(s.ssm, s.snap_ssm);
        @memcpy(s.conv, s.snap_conv);
    }

    pub fn cloneCow(self: *SlotPool, src_id: u32, prefix_tokens: u32) enum { ok, invalid_slot, not_replayable, no_free_slots } {
        if (!self.isActive(src_id)) return .invalid_slot;
        const src = &self.slots[src_id];
        if (prefix_tokens != src.seq_len) return .not_replayable;
        if (self.freeCount() == 0) return .no_free_slots;
        return .ok;
    }

    pub fn copySlotState(self: *SlotPool, src_id: u32, dst_id: u32, prefix_tokens: u32) void {
        const src = &self.slots[src_id];
        const dst = &self.slots[dst_id];
        dst.seq_len = prefix_tokens;
        dst.snap_len = prefix_tokens;
        dst.verify_rows = 0;

        // Copy only the active prefix slice [0..prefix_tokens) per full-attention layer & KV head.
        const hd = @as(usize, self.head_dim);
        const max_seq = @as(usize, self.max_seq_len);
        const copy_elems = @as(usize, prefix_tokens) * hd;
        for (0..self.num_full_layers) |fl| {
            for (0..self.num_kv_heads) |kh| {
                const base = (fl * @as(usize, self.num_kv_heads) + kh) * max_seq * hd;
                @memcpy(dst.kv_k[base .. base + copy_elems], src.kv_k[base .. base + copy_elems]);
                @memcpy(dst.kv_v[base .. base + copy_elems], src.kv_v[base .. base + copy_elems]);
            }
        }
        @memcpy(dst.ssm, src.ssm);
        @memcpy(dst.snap_ssm, src.ssm);
        @memcpy(dst.conv, src.conv);
        @memcpy(dst.snap_conv, src.conv);
    }

    pub fn kvHeadBase(self: *const SlotPool, full_layer_idx: u32, kv_head: u32) usize {
        return (@as(usize, full_layer_idx) * @as(usize, self.num_kv_heads) + @as(usize, kv_head)) *
            @as(usize, self.max_seq_len) * @as(usize, self.head_dim);
    }

    pub fn ssmHeadSlice(self: *SlotPool, slot_id: u32, lin_layer_idx: u32, v_head: u32) []f32 {
        const mat_elems = @as(usize, self.linear_dk) * @as(usize, self.linear_dv);
        const idx = @as(usize, lin_layer_idx) * @as(usize, self.linear_num_v_heads) + @as(usize, v_head);
        return self.slots[slot_id].ssm[idx * mat_elems .. (idx + 1) * mat_elems];
    }

    pub fn convLayerSlice(self: *SlotPool, slot_id: u32, lin_layer_idx: u32) []f32 {
        const layer_elems = @as(usize, self.conv_tail_len) * self.conv_dim;
        const base = @as(usize, lin_layer_idx) * layer_elems;
        return self.slots[slot_id].conv[base .. base + layer_elems];
    }

    pub fn activeCount(self: *const SlotPool) u32 {
        var n: u32 = 0;
        for (0..self.max_slots) |i| {
            if (self.slots[i].active) n += 1;
        }
        return n;
    }

    pub fn freeCount(self: *const SlotPool) u32 {
        return self.max_slots - self.activeCount();
    }

    pub fn kvPagesUsed(self: *const SlotPool) u32 {
        var pages: u32 = 0;
        for (0..self.max_slots) |i| {
            if (self.slots[i].active and self.slots[i].seq_len > 0) {
                pages += (self.slots[i].seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS;
            }
        }
        return pages;
    }

    pub fn kvPagesTotal(self: *const SlotPool) u32 {
        return self.max_slots * ((self.max_seq_len + KV_PAGE_TOKENS - 1) / KV_PAGE_TOKENS);
    }
};
