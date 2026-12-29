//! Device feature view passed from target tapped layers into the DFlash-2 drafter.
pub const Space = enum { host, device };
pub const DType = enum { f32, f16, bf16 };

pub const Features = struct {
    space: Space = .device,
    dtype: DType = .bf16,
    buffer: u64 = 0,
    offset: usize = 0,
    rows: usize = 0,
    row_bytes: usize = 0,
};
