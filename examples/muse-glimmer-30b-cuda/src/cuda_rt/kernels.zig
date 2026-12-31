//! Embedded CUDA fatbin registry for the 24 Muse-Glimmer-1.5 + DFlash-2 kernels.
const opts = @import("build_options");

pub const available: bool = opts.with_kernels;
pub const built_sm: ?u32 = if (opts.sm > 0) opts.sm else null;
pub const target_sms: []const u32 = if (opts.sm > 0) &.{opts.sm} else &.{121};

fn fatbin(comptime name: []const u8) []align(8) const u8 {
    if (!opts.with_kernels) return &.{};
    const S = struct {
        const bytes: [@embedFile(name).len]u8 align(8) = @embedFile(name).*;
    };
    return &S.bytes;
}

pub const act_rows = fatbin("fatbin_act_rows");
pub const embed_rows = fatbin("fatbin_embed_rows");
pub const flashnext_dflash2 = fatbin("fatbin_flashnext_dflash2");
pub const modelopt_pack = fatbin("fatbin_modelopt_pack");
pub const muse_glimmer = fatbin("fatbin_muse_glimmer");
pub const muse_glimmer_draft = fatbin("fatbin_muse_glimmer_draft");
pub const muse_glimmer_kv8 = fatbin("fatbin_muse_glimmer_kv8");
pub const muse_glimmer_kv8_q2 = fatbin("fatbin_muse_glimmer_kv8_q2");
pub const muse_glimmer_w4a4 = fatbin("fatbin_muse_glimmer_w4a4");
pub const muse_glimmer_w4a4_frag = fatbin("fatbin_muse_glimmer_w4a4_frag");
pub const nemotron_attention = fatbin("fatbin_nemotron_attention");
pub const norms = fatbin("fatbin_norms");
pub const prefill_attention = fatbin("fatbin_prefill_attention");
pub const prompt16 = fatbin("fatbin_prompt16");
pub const prompt16_frag = fatbin("fatbin_prompt16_frag");
pub const qk_rows = fatbin("fatbin_qk_rows");
pub const qmmf = fatbin("fatbin_qmmf");
pub const qmmf_frag = fatbin("fatbin_qmmf_frag");
pub const ricursive_dflash2 = fatbin("fatbin_ricursive_dflash2");
pub const ricursive_dflash2_attn = fatbin("fatbin_ricursive_dflash2_attn");
pub const sample = fatbin("fatbin_sample");
pub const tree_round = fatbin("fatbin_tree_round");
pub const window_attention = fatbin("fatbin_window_attention");
pub const window_rows = fatbin("fatbin_window_rows");
