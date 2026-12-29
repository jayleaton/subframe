//! Read-only safetensors checkpoint loader (single-file or sharded index) for model and drafter weights.
const std = @import("std");
const safetensors = @import("safetensors.zig");
const index = @import("checkpoint_index.zig");

pub const Checkpoint = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    files: []safetensors.File,
    map: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn openModel(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Checkpoint {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();

        const idx_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (std.Io.Dir.cwd().openFile(io, idx_path, .{})) |idx_file| {
            defer idx_file.close(io);
            const raw_len = try idx_file.length(io);
            if (raw_len > index.max_bytes) return error.BadIndex;
            const len: usize = @intCast(raw_len);
            const text = try a.alloc(u8, len);
            if (try idx_file.readPositionalAll(io, text, 0) != len) return error.BadIndex;
            const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
            const wm = try index.weightMap(parsed);

            var shard_ids: std.StringHashMapUnmanaged(usize) = .empty;
            var shard_names: std.ArrayList([]const u8) = .empty;
            var it = wm.iterator();
            while (it.next()) |e| {
                const shard = e.value_ptr.string;
                if (!shard_ids.contains(shard)) {
                    try shard_ids.put(a, shard, shard_names.items.len);
                    try shard_names.append(a, shard);
                }
            }

            const files = try gpa.alloc(safetensors.File, shard_names.items.len);
            var opened: usize = 0;
            errdefer {
                for (files[0..opened]) |*f| f.close(io);
                gpa.free(files);
            }
            for (shard_names.items, 0..) |shard, i| {
                const sp = try std.fs.path.join(a, &.{ dir, shard });
                files[i] = try safetensors.File.open(gpa, io, sp);
                opened += 1;
            }

            var map: std.StringHashMapUnmanaged(usize) = .empty;
            try map.ensureTotalCapacity(a, @intCast(wm.count()));
            var mit = wm.iterator();
            while (mit.next()) |e| {
                const sid = shard_ids.get(e.value_ptr.string).?;
                map.putAssumeCapacity(e.key_ptr.*, sid);
            }
            return .{ .gpa = gpa, .io = io, .arena = arena, .files = files, .map = map };
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

        const single_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
        const files = try gpa.alloc(safetensors.File, 1);
        errdefer gpa.free(files);
        files[0] = try safetensors.File.open(gpa, io, single_path);
        errdefer files[0].close(io);

        var map: std.StringHashMapUnmanaged(usize) = .empty;
        try map.ensureTotalCapacity(a, @intCast(files[0].names.count()));
        for (files[0].names.keys()) |k| {
            map.putAssumeCapacity(k, 0);
        }
        return .{ .gpa = gpa, .io = io, .arena = arena, .files = files, .map = map };
    }

    pub fn close(self: *Checkpoint) void {
        for (self.files) |*f| f.close(self.io);
        self.gpa.free(self.files);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn has(self: *const Checkpoint, name: []const u8) bool {
        return self.map.contains(name);
    }

    pub fn get(self: *Checkpoint, name: []const u8) !safetensors.Tensor {
        const idx = self.map.get(name) orelse return error.MissingTensor;
        return (try self.files[idx].tensor(name)) orelse error.MissingTensor;
    }

    pub fn expect(self: *Checkpoint, name: []const u8, dtype: safetensors.DType, shape: []const usize) !safetensors.Tensor {
        const t = try self.get(name);
        if (!t.is(dtype, shape)) return error.UnexpectedTensorShape;
        return t;
    }
};
