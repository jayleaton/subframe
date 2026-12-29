//! Timing cost entry and draft KV metadata shared with the drafter vtable.
pub const Cost = struct {
    width: u32,
    ms: f64,
};

pub const DraftKv = struct {
    window: u32 = 0,
    layers: u32 = 0,
};
