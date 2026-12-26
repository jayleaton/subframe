const std = @import("std");
const config = @import("config.zig");

pub const MAX_RANK: usize = 5;
const MAX_HEADER_BYTES: usize = 100 * 1024 * 1024;

pub const DType = enum {
    f32,
    f16,
    bf16,
    u32,
    i32,
    u8,
    i8,
    u16,
    i16,
    u64,
    i64,
    f64,
    bool_,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool_, .u8, .i8 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    pub fn parse(name: []const u8) ?DType {
        const map = .{
            .{ "F32", DType.f32 },
            .{ "F16", DType.f16 },
            .{ "BF16", DType.bf16 },
            .{ "U32", DType.u32 },
            .{ "I32", DType.i32 },
            .{ "U8", DType.u8 },
            .{ "I8", DType.i8 },
            .{ "U16", DType.u16 },
            .{ "I16", DType.i16 },
            .{ "U64", DType.u64 },
            .{ "I64", DType.i64 },
            .{ "F64", DType.f64 },
            .{ "BOOL", DType.bool_ },
        };
        inline for (map) |entry| {
            if (std.mem.eql(u8, name, entry[0])) return entry[1];
        }
        return null;
    }
};

pub const TensorView = struct {
    dtype: DType,
    rank: u8,
    shape: [MAX_RANK]usize,
    bytes: []const u8,

    pub fn elemCount(self: TensorView) usize {
        var n: usize = 1;
        for (0..self.rank) |i| n *= self.shape[i];
        return n;
    }
};

const MappedShard = struct {
    mapping: []align(std.heap.page_size_min) const u8,
};

pub const ShardStore = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    shards: std.ArrayListUnmanaged(MappedShard),
    tensors: std.StringHashMapUnmanaged(TensorView),
    total_bytes: u64,

    pub fn init(allocator: std.mem.Allocator) ShardStore {
        return .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .shards = .empty,
            .tensors = .empty,
            .total_bytes = 0,
        };
    }

    pub fn deinit(self: *ShardStore) void {
        for (self.shards.items) |shard| {
            _ = std.c.munmap(@constCast(shard.mapping.ptr), shard.mapping.len);
        }
        self.shards.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.arena.deinit();
    }

    pub fn get(self: *const ShardStore, name: []const u8) ?TensorView {
        return self.tensors.get(name);
    }

    pub fn openDir(allocator: std.mem.Allocator, model_dir: []const u8) !ShardStore {
        var store = ShardStore.init(allocator);
        errdefer store.deinit();

        // 1. Check for sharded model.safetensors.index.json.
        const idx_path = try std.fmt.allocPrintSentinel(
            allocator,
            "{s}/model.safetensors.index.json",
            .{model_dir},
            0,
        );
        defer allocator.free(idx_path);
        if (config.readFileAlloc(allocator, idx_path)) |idx_bytes| {
            defer allocator.free(idx_bytes);
            try store.openFromIndex(model_dir, idx_bytes);
            return store;
        } else |_| {}

        // 2. Check for single model.safetensors.
        const single_path = try std.fmt.allocPrintSentinel(
            allocator,
            "{s}/model.safetensors",
            .{model_dir},
            0,
        );
        defer allocator.free(single_path);
        if (fileExists(single_path)) {
            try store.addShardFile(single_path);
            return store;
        }

        // 3. Fallback: scan directory for *.safetensors files.
        try store.openAllInDir(model_dir);
        if (store.shards.items.len == 0) return error.NoSafetensorsFound;
        return store;
    }

    fn openFromIndex(self: *ShardStore, model_dir: []const u8, idx_bytes: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, idx_bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadSafetensors;
        const wmap = parsed.value.object.get("weight_map") orelse return error.BadSafetensors;
        if (wmap != .object) return error.BadSafetensors;

        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(self.allocator);

        var it = wmap.object.iterator();
        while (it.next()) |kv| {
            if (kv.value_ptr.* != .string) continue;
            const rel = kv.value_ptr.string;
            if (seen.contains(rel)) continue;
            try seen.put(self.allocator, rel, {});
            const shard_path = try std.fmt.allocPrintSentinel(
                self.allocator,
                "{s}/{s}",
                .{ model_dir, rel },
                0,
            );
            defer self.allocator.free(shard_path);
            try self.addShardFile(shard_path);
        }
        if (self.shards.items.len == 0) return error.NoSafetensorsFound;
    }

    fn openAllInDir(self: *ShardStore, model_dir: []const u8) !void {
        const dir_z = try self.allocator.dupeSentinel(u8, model_dir, 0);
        defer self.allocator.free(dir_z);
        const dir = std.c.opendir(dir_z) orelse return error.FileNotFound;
        defer _ = std.c.closedir(dir);

        while (std.c.readdir(dir)) |ent| {
            const name_ptr: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(name_ptr);
            if (!std.mem.endsWith(u8, name, ".safetensors")) continue;
            const shard_path = try std.fmt.allocPrintSentinel(
                self.allocator,
                "{s}/{s}",
                .{ model_dir, name },
                0,
            );
            defer self.allocator.free(shard_path);
            try self.addShardFile(shard_path);
        }
    }

    pub fn addShardFile(self: *ShardStore, path_z: [*:0]const u8) !void {
        const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);

        const end_off = std.c.lseek(fd, 0, std.c.SEEK.END);
        if (end_off < 8) return error.BadSafetensors;
        const file_size: usize = @intCast(end_off);

        const mapped_raw = std.c.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        );
        if (mapped_raw == std.c.MAP_FAILED) return error.IoError;
        const mapping: []align(std.heap.page_size_min) const u8 =
            @as([*]align(std.heap.page_size_min) const u8, @ptrCast(@alignCast(mapped_raw)))[0..file_size];
        errdefer _ = std.c.munmap(@constCast(mapping.ptr), mapping.len);

        const header_len_u64 = std.mem.readInt(u64, mapping[0..8], .little);
        if (header_len_u64 > MAX_HEADER_BYTES or header_len_u64 > file_size - 8) {
            return error.BadSafetensors;
        }
        const header_len: usize = @intCast(header_len_u64);
        const data_start: usize = 8 + header_len;
        const data_bytes = mapping[data_start..];

        try self.parseHeaderInto(mapping[8..data_start], data_bytes);
        try self.shards.append(self.allocator, .{ .mapping = mapping });
        self.total_bytes += file_size;
    }

    fn parseHeaderInto(self: *ShardStore, header_json: []const u8, data_bytes: []const u8) !void {
        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.BadSafetensors;

        const arena_alloc = self.arena.allocator();
        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.BadSafetensors;
            const obj = kv.value_ptr.object;

            const dtype_val = obj.get("dtype") orelse return error.BadSafetensors;
            if (dtype_val != .string) return error.BadSafetensors;
            const dtype = DType.parse(dtype_val.string) orelse continue;

            const shape_val = obj.get("shape") orelse return error.BadSafetensors;
            if (shape_val != .array or shape_val.array.items.len > MAX_RANK) continue;

            var shape: [MAX_RANK]usize = @splat(1);
            var expected_bytes: usize = dtype.byteSize();
            for (shape_val.array.items, 0..) |dim_val, i| {
                if (dim_val != .integer or dim_val.integer < 0) return error.BadSafetensors;
                const d: usize = @intCast(dim_val.integer);
                shape[i] = d;
                expected_bytes = std.math.mul(usize, expected_bytes, d) catch return error.BadSafetensors;
            }

            const offs_val = obj.get("data_offsets") orelse return error.BadSafetensors;
            if (offs_val != .array or offs_val.array.items.len != 2) return error.BadSafetensors;
            const begin_v = offs_val.array.items[0];
            const end_v = offs_val.array.items[1];
            if (begin_v != .integer or end_v != .integer) return error.BadSafetensors;
            if (begin_v.integer < 0 or end_v.integer < begin_v.integer) return error.BadSafetensors;
            const begin: usize = @intCast(begin_v.integer);
            const end: usize = @intCast(end_v.integer);
            if (end > data_bytes.len or (end - begin) != expected_bytes) return error.BadSafetensors;

            const owned_key = try arena_alloc.dupe(u8, key);
            try self.tensors.put(self.allocator, owned_key, .{
                .dtype = dtype,
                .rank = @intCast(shape_val.array.items.len),
                .shape = shape,
                .bytes = data_bytes[begin..end],
            });
        }
    }
};

fn fileExists(path_z: [*:0]const u8) bool {
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY });
    if (fd < 0) return false;
    _ = std.c.close(fd);
    return true;
}
