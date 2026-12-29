//! Minimal POSIX/Linux platform facade for the self-contained CUDA runtime.
const std = @import("std");

pub const c = std.c;
pub const cuda_driver: []const u8 = "libcuda.so.1";

pub const optional_libraries = struct {
    pub const Failure = error{ LibraryUnavailable, OptionalLibraryUnavailable };

    pub fn unavailable(_: []const u8, _: anyerror) Failure {
        return error.LibraryUnavailable;
    }
};

pub const DynLib = struct {
    handle: *anyopaque,

    pub fn open(path: []const u8) !DynLib {
        var buf: [512]u8 = undefined;
        if (path.len >= buf.len) return error.NameTooLong;
        @memcpy(buf[0..path.len], path);
        buf[path.len] = 0;
        const h = std.c.dlopen(@ptrCast(&buf), .{ .LAZY = true }) orelse return error.FileNotFound;
        return .{ .handle = h };
    }

    pub fn close(self: *DynLib) void {
        _ = std.c.dlclose(self.handle);
    }

    pub fn lookup(self: *DynLib, comptime T: type, name: [:0]const u8) ?T {
        const ptr = std.c.dlsym(self.handle, name.ptr) orelse return null;
        return @ptrCast(@alignCast(ptr));
    }
};

/// No hidden tuning environment variables in shipped SubFrame profiles: always return the compiled default.
pub const environment = struct {
    pub fn read(comptime T: type, _: []const u8, default: T) !T {
        return default;
    }
};

pub const env = struct {
    pub fn setenv(_: [*:0]const u8, _: [*:0]const u8, _: c_int) c_int {
        return 0;
    }
    pub fn unsetenv(_: [*:0]const u8) c_int {
        return 0;
    }
};
