const std = @import("std");

const Backend = enum { cpu, cuda };

const KernelSpec = struct {
    name: []const u8,
    src: ?[]const u8 = null,
    glue: bool = false,
    no_fmad: bool = false,
    no_ftz: bool = false,
    frag: bool = false,
    arch_specific: bool = false,
    min_sm: u32 = 80,
};

const KERNELS = [_]KernelSpec{
    .{ .name = "act_rows" },
    .{ .name = "embed_rows" },
    .{ .name = "flashnext_dflash2", .glue = true },
    .{ .name = "modelopt_pack" },
    .{ .name = "muse_glimmer", .glue = true },
    .{ .name = "muse_glimmer_draft", .min_sm = 80 },
    .{ .name = "muse_glimmer_kv8", .no_fmad = true, .min_sm = 80 },
    .{ .name = "muse_glimmer_kv8_q2", .no_fmad = true, .arch_specific = true, .min_sm = 120 },
    .{ .name = "muse_glimmer_w4a4", .arch_specific = true, .min_sm = 120 },
    .{ .name = "muse_glimmer_w4a4_frag", .src = "muse_glimmer_w4a4", .frag = true, .arch_specific = true, .min_sm = 120 },
    .{ .name = "nemotron_attention", .glue = true },
    .{ .name = "norms" },
    .{ .name = "prefill_attention", .no_fmad = true, .min_sm = 80 },
    .{ .name = "prompt16", .min_sm = 80 },
    .{ .name = "prompt16_frag", .src = "prompt16", .frag = true, .min_sm = 120 },
    .{ .name = "qk_rows" },
    .{ .name = "qmmf", .min_sm = 80 },
    .{ .name = "qmmf_frag", .src = "qmmf", .frag = true, .min_sm = 120 },
    .{ .name = "ricursive_dflash2", .glue = true, .min_sm = 80 },
    .{ .name = "ricursive_dflash2_attn", .glue = true, .min_sm = 80 },
    .{ .name = "sample", .no_fmad = true, .no_ftz = true },
    .{ .name = "tree_round" },
    .{ .name = "window_attention", .min_sm = 80 },
    .{ .name = "window_rows", .min_sm = 80 },
};

const TORCH_FLAGS = [_][]const u8{
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-std=c++20",
};

fn addFatbin(
    b: *std.Build,
    cuda_mod: *std.Build.Module,
    nvcc: []const u8,
    sm: u32,
    spec: KernelSpec,
    empty_file: std.Build.LazyPath,
) void {
    const imp_name = b.fmt("fatbin_{s}", .{spec.name});
    if (sm < spec.min_sm) {
        cuda_mod.addAnonymousImport(imp_name, .{ .root_source_file = empty_file });
        return;
    }

    const cmd = b.addSystemCommand(&.{nvcc});
    cmd.addArgs(&TORCH_FLAGS);
    cmd.addArg("--fatbin");
    cmd.addArg("-O3");
    if (spec.glue) {
        cmd.addArgs(&.{ "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" });
    } else {
        if (spec.no_fmad) cmd.addArg("--fmad=false");
        if (spec.no_ftz) cmd.addArg("--ftz=false");
    }
    if (spec.frag) cmd.addArg("-DTF_QMM_FRAG=1");

    const suffix = if (spec.arch_specific and sm >= 120) "a" else "";
    cmd.addArg(b.fmt("-gencode=arch=compute_{d}{s},code=sm_{d}{s}", .{ sm, suffix, sm, suffix }));
    cmd.addPrefixedDirectoryArg("-I", b.path("kernels/cuda"));

    const src_stem = spec.src orelse spec.name;
    cmd.addFileArg(b.path(b.fmt("kernels/cuda/{s}.cu", .{src_stem})));
    cmd.addArg("-o");
    const out = cmd.addOutputFileArg(b.fmt("{s}.fatbin", .{spec.name}));
    cuda_mod.addAnonymousImport(imp_name, .{ .root_source_file = out });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const backend = b.option(Backend, "backend", "Core backend: cpu (smoke) or cuda (full NVFP4 + DFlash-2)") orelse .cpu;
    const sm = b.option(u32, "sm", "Target CUDA SM architecture (e.g. 121 for Blackwell)") orelse 121;
    const nvcc = b.option([]const u8, "nvcc", "Path to nvcc compiler") orelse "nvcc";
    const with_kernels = b.option(bool, "with-kernels", "Compile and embed CUDA fatbins via nvcc") orelse (backend == .cuda);

    const build_opts = b.addOptions();
    build_opts.addOption(bool, "with_kernels", with_kernels);
    build_opts.addOption(u32, "sm", sm);
    const build_opts_mod = build_opts.createModule();

    const sys_mod = b.createModule(.{
        .root_source_file = b.path("src/core_rt/sys_min.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const core_rt_mod = b.createModule(.{
        .root_source_file = b.path("src/core_rt/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
        },
    });

    const lanes_mod = b.createModule(.{
        .root_source_file = b.path("src/lanes_rt/lanes.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
        },
    });

    const cuda_mod = b.createModule(.{
        .root_source_file = b.path("src/cuda_rt/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
            .{ .name = "core", .module = core_rt_mod },
            .{ .name = "build_options", .module = build_opts_mod },
        },
    });

    if (backend == .cuda and with_kernels) {
        const wf = b.addWriteFiles();
        const empty_file = wf.add("empty.fatbin", "");
        for (KERNELS) |spec| {
            addFatbin(b, cuda_mod, nvcc, sm, spec, empty_file);
        }
    }

    const vision_mod = b.createModule(.{
        .root_source_file = b.path("src/mg_q/vision_stub.zig"),
        .target = target,
        .optimize = optimize,
    });

    const mg_q_mod = b.createModule(.{
        .root_source_file = b.path("src/mg_q/muse_glimmer.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
            .{ .name = "core", .module = core_rt_mod },
            .{ .name = "cuda", .module = cuda_mod },
            .{ .name = "lanes", .module = lanes_mod },
            .{ .name = "muse_glimmer_vision", .module = vision_mod },
        },
    });

    const root_mod = switch (backend) {
        .cpu => b.createModule(.{
            .root_source_file = b.path("src/cpu_smoke.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
        .cuda => b.createModule(.{
            .root_source_file = b.path("src/cuda_core.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "sys", .module = sys_mod },
                .{ .name = "core", .module = core_rt_mod },
                .{ .name = "cuda", .module = cuda_mod },
                .{ .name = "lanes", .module = lanes_mod },
                .{ .name = "mg_q", .module = mg_q_mod },
            },
        }),
    };

    const lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "muse_glimmer_30b_cuda",
        .root_module = root_mod,
    });
    b.installArtifact(lib);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "sys", .module = sys_mod },
            .{ .name = "core", .module = core_rt_mod },
            .{ .name = "lanes", .module = lanes_mod },
        },
    });
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run Muse-Glimmer-30B-CUDA ABI, helper, and CPU smoke tests");
    test_step.dependOn(&run_tests.step);
}
