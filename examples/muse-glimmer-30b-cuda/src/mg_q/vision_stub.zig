//! Text-only vision splice stub (vision tower is not loaded by the text Model Core).
pub const splice = struct {
    pub const Copy = struct {
        src_row: u32 = 0,
        dst_row: u32 = 0,
        count: u32 = 0,
    };
};

pub fn spliceRows(_: anytype, _: anytype, _: u64, _: u64, _: usize, _: []const splice.Copy) !void {}
