//! A destination or parent CUDA object is freed only once its stream, else its context, proves completion; else exit.
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;

pub fn drain(d: *const Driver, s: Stream, why: []const u8) void {
    if (s.synchronize()) |_| return else |_| {}
    if (d.synchronize()) |_| return else |_| {}
    std.log.err("CUDA drain failed ({s}): exiting to avoid device use-after-free", .{why});
    std.c._exit(1);
}

pub fn drainContext(d: *const Driver, why: []const u8) void {
    if (d.synchronize()) |_| return else |_| {}
    std.log.err("CUDA context drain failed ({s}): exiting to avoid device use-after-free", .{why});
    std.c._exit(1);
}
