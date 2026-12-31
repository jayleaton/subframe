//! Validate untrusted safetensors index structure and portable shard names before filesystem operations.
const std = @import("std");

pub const max_bytes = 64 << 20;

fn isWindowsDevice(stem: []const u8) bool {
    const devices = [_][]const u8{
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    };
    for (devices) |d| {
        if (std.ascii.eqlIgnoreCase(stem, d)) return true;
    }
    return false;
}

pub fn plainName(name: []const u8) bool {
    if (name.len == 0) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    const last = name[name.len - 1];
    if (last == ' ' or last == '.') return false;
    for (name) |b| {
        if (b < 0x20 or b == 0x7f) return false;
        switch (b) {
            '/', '\\', ':', '*', '?', '"', '<', '>', '|' => return false,
            else => {},
        }
    }
    const stem = if (std.mem.indexOfScalar(u8, name, '.')) |dot| name[0..dot] else name;
    if (isWindowsDevice(stem)) return false;
    return true;
}

pub fn shardName(name: []const u8) bool {
    if (name.len == 0 or name[0] == '/' or name[name.len - 1] == '/') return false;
    var it = std.mem.splitScalar(u8, name, '/');
    while (it.next()) |part| {
        if (part.len == 0 or part[0] == '.') return false;
        if (!plainName(part)) return false;
    }
    return true;
}

pub fn weightMap(v: std.json.Value) !std.json.ObjectMap {
    if (v != .object) return error.BadIndex;
    const wm = v.object.get("weight_map") orelse return error.BadIndex;
    if (wm != .object) return error.BadIndex;
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string or !shardName(e.value_ptr.string)) return error.BadIndex;
    }
    return wm.object;
}

pub fn plainWeightMap(v: std.json.Value) !std.json.ObjectMap {
    if (v != .object) return error.BadIndex;
    const wm = v.object.get("weight_map") orelse return error.BadIndex;
    if (wm != .object) return error.BadIndex;
    var it = wm.object.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .string or !plainName(e.value_ptr.string)) return error.BadIndex;
    }
    return wm.object;
}
