//! Minimal proposal-head stubs referenced by the drafter vtable.
pub const Plan = struct {};

pub const Service = struct {
    mode: enum { legacy, planned } = .legacy,
};
