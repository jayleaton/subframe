const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });

    const mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = c_abi.createModule() },
        },
    });

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "{{LIB_NAME}}",
        .root_module = mod,
    });
    b.installArtifact(lib);
}
