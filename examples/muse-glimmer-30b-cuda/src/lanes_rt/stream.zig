//! Minimal stream handle and held-tree metadata for the DFlash-2 speculative drafter.
const Sampling = @import("sampling.zig").Sampling;

pub const Stream = struct {
    prompt_len: u64 = 0,
    sampling: ?Sampling = null,
};

pub const Held = struct {
    count: u32 = 0,
    tokens: []u32 = &.{},
    parents: []i32 = &.{},
};
