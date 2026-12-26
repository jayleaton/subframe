const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const c_abi = b.addTranslateC(.{
        .root_source_file = b.path("../../include/subframe_core.h"),
        .target = target,
        .optimize = optimize,
    });
    const abi_mod = c_abi.createModule();

    const core_mod = b.createModule(.{
        .root_source_file = b.path("src/core.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = abi_mod },
        },
    });

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "qwen35_2b_zig",
        .root_module = core_mod,
    });
    b.installArtifact(lib);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "subframe_abi", .module = abi_mod },
        },
    });
    const unit_tests = b.addTest(.{
        .root_module = test_mod,
    });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run Qwen3.5-2B Zig unit and safetensors integration tests");
    test_step.dependOn(&run_tests.step);
}
