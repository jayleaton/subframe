const std = @import("std");
const config = @import("config.zig");
const weights = @import("weights.zig");
const kv = @import("kv.zig");
const math = @import("math.zig");

pub const MAX_TOP_K: usize = 256;
pub const Scratch = math.Scratch;
pub const nowNs = math.nowNs;

pub const PhaseTimings = struct {
    embed_ns: u64 = 0,
    gdn_ns: u64 = 0,
    attn_ns: u64 = 0,
    mlp_ns: u64 = 0,
    lm_head_ns: u64 = 0,
    embed_launches: u32 = 0,
    gdn_launches: u32 = 0,
    attn_launches: u32 = 0,
    mlp_launches: u32 = 0,
    lm_head_launches: u32 = 0,
};

pub const TokenResult = struct {
    argmax_token: u32,
    row_lse: f32,
};

fn forwardFullAttention(
    cfg: *const config.Config,
    w: *const weights.FullAttnWeights,
    pool: *kv.SlotPool,
    slot_id: u32,
    full_layer_idx: u32,
    pos: u32,
    s: *Scratch,
) void {
    math.matvec(w.q_proj, s.normed, s.q_buf);
    math.matvec(w.k_proj, s.normed, s.k_buf);
    math.matvec(w.v_proj, s.normed, s.v_buf);

    const n_qh: usize = cfg.num_attention_heads;
    const n_kvh: usize = cfg.num_key_value_heads;
    const hd: usize = cfg.head_dim;
    const q_stride: usize = if (cfg.attn_output_gate) hd * 2 else hd;
    const slot = &pool.slots[slot_id];

    for (0..n_qh) |h| {
        const q_slice = s.q_buf[h * q_stride .. h * q_stride + hd];
        math.rmsNorm(q_slice, w.q_norm, cfg.rms_norm_eps, cfg.norm_weight_shift, q_slice);
        math.applyPartialRope(q_slice, pos, cfg.rotary_dim, cfg.rope_theta);
    }

    for (0..n_kvh) |kh| {
        const k_slice = s.k_buf[kh * hd .. (kh + 1) * hd];
        const v_slice = s.v_buf[kh * hd .. (kh + 1) * hd];
        math.rmsNorm(k_slice, w.k_norm, cfg.rms_norm_eps, cfg.norm_weight_shift, k_slice);
        math.applyPartialRope(k_slice, pos, cfg.rotary_dim, cfg.rope_theta);

        const base = pool.kvHeadBase(full_layer_idx, @intCast(kh)) + @as(usize, pos) * hd;
        for (0..hd) |d| {
            slot.kv_k[base + d] = weights.f32ToBf16(k_slice[d]);
            slot.kv_v[base + d] = weights.f32ToBf16(v_slice[d]);
        }
    }

    const heads_per_kv = n_qh / n_kvh;
    const inv_sqrt_hd: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const seq_len: usize = @as(usize, pos) + 1;

    for (0..n_qh) |qh| {
        const kh: u32 = @intCast(qh / heads_per_kv);
        const q_vec = s.q_buf[qh * q_stride .. qh * q_stride + hd];
        const o_vec = s.attn_out[qh * hd .. (qh + 1) * hd];
        @memset(o_vec, 0.0);

        const kv_base = pool.kvHeadBase(full_layer_idx, kh);
        var max_score: f32 = -std.math.inf(f32);
        var sum_exp: f32 = 0.0;

        for (0..seq_len) |t| {
            const off = kv_base + t * hd;
            var dot: f32 = 0.0;
            for (0..hd) |d| {
                dot += q_vec[d] * weights.bf16ToF32(slot.kv_k[off + d]);
            }
            const score = dot * inv_sqrt_hd;
            if (score > max_score) {
                const rescale = if (sum_exp > 0.0) @exp(max_score - score) else 0.0;
                sum_exp = sum_exp * rescale + 1.0;
                for (0..hd) |d| {
                    o_vec[d] = o_vec[d] * rescale + weights.bf16ToF32(slot.kv_v[off + d]);
                }
                max_score = score;
            } else {
                const p = @exp(score - max_score);
                sum_exp += p;
                for (0..hd) |d| {
                    o_vec[d] += p * weights.bf16ToF32(slot.kv_v[off + d]);
                }
            }
        }

        const inv_sum = 1.0 / sum_exp;
        if (cfg.attn_output_gate) {
            const gate_vec = s.q_buf[qh * q_stride + hd .. qh * q_stride + 2 * hd];
            for (0..hd) |d| {
                o_vec[d] = (o_vec[d] * inv_sum) * math.sigmoid(gate_vec[d]);
            }
        } else {
            for (0..hd) |d| o_vec[d] *= inv_sum;
        }
    }

    math.matvec(w.o_proj, s.attn_out, s.proj_out);
    for (s.x, s.proj_out) |*xv, pv| xv.* += pv;
}

fn forwardLinearAttention(
    cfg: *const config.Config,
    w: *const weights.LinearAttnWeights,
    pool: *kv.SlotPool,
    slot_id: u32,
    lin_layer_idx: u32,
    s: *Scratch,
) void {
    math.matvec(w.in_proj_qkv, s.normed, s.qkv_buf);
    math.matvec(w.in_proj_z, s.normed, s.z_buf);
    math.matvec(w.in_proj_a, s.normed, s.a_buf);
    math.matvec(w.in_proj_b, s.normed, s.b_buf);

    const conv_dim = cfg.linearConvDim();
    const k_len: usize = cfg.linear_conv_kernel_dim;
    const tail: usize = k_len - 1;
    const conv_state = pool.convLayerSlice(slot_id, lin_layer_idx);

    for (0..conv_dim) |c| {
        const x_cur = s.qkv_buf[c];
        const w_row = w.conv1d_w[c * k_len .. (c + 1) * k_len];
        var acc: f32 = x_cur * w_row[tail];
        for (0..tail) |t| {
            acc += conv_state[t * conv_dim + c] * w_row[t];
        }
        if (tail > 1) {
            for (0..tail - 1) |t| {
                conv_state[t * conv_dim + c] = conv_state[(t + 1) * conv_dim + c];
            }
        }
        conv_state[(tail - 1) * conv_dim + c] = x_cur;
        s.qkv_buf[c] = math.silu(acc);
    }

    const nk: usize = cfg.linear_num_key_heads;
    const nv: usize = cfg.linear_num_value_heads;
    const dk: usize = cfg.linear_key_head_dim;
    const dv: usize = cfg.linear_value_head_dim;
    const key_dim = cfg.linearKeyDim();
    const ratio = nv / nk;
    const dk_f: f32 = @floatFromInt(dk);

    for (0..nv) |hv| {
        const hk = hv / ratio;
        const q_raw = s.qkv_buf[hk * dk .. (hk + 1) * dk];
        const k_raw = s.qkv_buf[key_dim + hk * dk .. key_dim + (hk + 1) * dk];
        const v_vec = s.qkv_buf[2 * key_dim + hv * dv .. 2 * key_dim + (hv + 1) * dv];

        var q_ss: f32 = 0.0;
        var k_ss: f32 = 0.0;
        for (0..dk) |j| {
            q_ss += q_raw[j] * q_raw[j];
            k_ss += k_raw[j] * k_raw[j];
        }
        const q_scale = (1.0 / @sqrt(q_ss / dk_f + cfg.rms_norm_eps / dk_f)) / dk_f;
        const k_scale = (1.0 / @sqrt(k_ss / dk_f + cfg.rms_norm_eps / dk_f)) / @sqrt(dk_f);
        for (0..dk) |j| {
            s.gdn_q_head[j] = q_raw[j] * q_scale;
            s.gdn_k_head[j] = k_raw[j] * k_scale;
        }

        const decay = @exp(-@exp(w.a_log[hv]) * math.softplus(s.a_buf[hv] + w.dt_bias[hv]));
        const beta = math.sigmoid(s.b_buf[hv]);
        const state = pool.ssmHeadSlice(slot_id, lin_layer_idx, @intCast(hv));

        for (0..dv) |vi| {
            var kv_mem: f32 = 0.0;
            for (0..dk) |ki| {
                const idx = ki * dv + vi;
                const decayed = state[idx] * decay;
                state[idx] = decayed;
                kv_mem += decayed * s.gdn_k_head[ki];
            }
            const delta = (v_vec[vi] - kv_mem) * beta;
            var out_v: f32 = 0.0;
            for (0..dk) |ki| {
                const idx = ki * dv + vi;
                const updated = state[idx] + s.gdn_k_head[ki] * delta;
                state[idx] = updated;
                out_v += updated * s.gdn_q_head[ki];
            }
            s.gdn_y_head[vi] = out_v;
        }

        var y_ss: f32 = 0.0;
        for (0..dv) |vi| y_ss += s.gdn_y_head[vi] * s.gdn_y_head[vi];
        const y_inv = 1.0 / @sqrt(y_ss / @as(f32, @floatFromInt(dv)) + cfg.rms_norm_eps);
        const z_head = s.z_buf[hv * dv .. (hv + 1) * dv];
        const out_head = s.gdn_out[hv * dv .. (hv + 1) * dv];
        for (0..dv) |vi| {
            out_head[vi] = math.silu(z_head[vi]) * (w.norm_w[vi] * (s.gdn_y_head[vi] * y_inv));
        }
    }

    math.matvec(w.out_proj, s.gdn_out, s.proj_out);
    for (s.x, s.proj_out) |*xv, pv| xv.* += pv;
}

fn forwardMlp(w: *const weights.LayerWeights, s: *Scratch) void {
    math.matvec(w.mlp_gate, s.normed, s.mlp_gate);
    math.matvec(w.mlp_up, s.normed, s.mlp_up);
    for (s.mlp_gate, s.mlp_up) |*g, u| g.* = math.silu(g.*) * u;
    math.matvec(w.mlp_down, s.mlp_gate, s.proj_out);
    for (s.x, s.proj_out) |*xv, pv| xv.* += pv;
}

pub fn forwardTokenWithScratch(
    cfg: *const config.Config,
    mw: *const weights.ModelWeights,
    pool: *kv.SlotPool,
    s: *Scratch,
    slot_id: u32,
    pos: u32,
    token_id: u32,
    compute_logits: bool,
    top_k: u32,
    out_top_ids: ?[*]u32,
    out_top_logits: ?[*]f32,
    capture_phase: bool,
    phases: *PhaseTimings,
) TokenResult {
    const t_emb0: u64 = if (capture_phase) nowNs() else 0;
    math.embedLookup(mw.embed_tokens, token_id, s.x);
    if (capture_phase) {
        phases.embed_ns += nowNs() -| t_emb0;
        phases.embed_launches += 1;
    }

    var full_idx: u32 = 0;
    var lin_idx: u32 = 0;
    for (0..cfg.num_layers) |li| {
        const lw = &mw.layers[li];
        math.rmsNorm(s.x, lw.input_layernorm, cfg.rms_norm_eps, cfg.norm_weight_shift, s.normed);
        switch (lw.attn) {
            .full => |*fw| {
                const t0: u64 = if (capture_phase) nowNs() else 0;
                forwardFullAttention(cfg, fw, pool, slot_id, full_idx, pos, s);
                if (capture_phase) {
                    phases.attn_ns += nowNs() -| t0;
                    phases.attn_launches += 1;
                }
                full_idx += 1;
            },
            .linear => |*linw| {
                const t0: u64 = if (capture_phase) nowNs() else 0;
                forwardLinearAttention(cfg, linw, pool, slot_id, lin_idx, s);
                if (capture_phase) {
                    phases.gdn_ns += nowNs() -| t0;
                    phases.gdn_launches += 1;
                }
                lin_idx += 1;
            },
        }

        const t_mlp0: u64 = if (capture_phase) nowNs() else 0;
        math.rmsNorm(s.x, lw.post_attention_layernorm, cfg.rms_norm_eps, cfg.norm_weight_shift, s.normed);
        forwardMlp(lw, s);
        if (capture_phase) {
            phases.mlp_ns += nowNs() -| t_mlp0;
            phases.mlp_launches += 1;
        }
    }

    if (!compute_logits) return .{ .argmax_token = 0, .row_lse = 0.0 };

    const t_lm0: u64 = if (capture_phase) nowNs() else 0;
    math.rmsNorm(s.x, mw.final_norm, cfg.rms_norm_eps, cfg.norm_weight_shift, s.normed);
    math.matvec(mw.lm_head, s.normed, s.logits);

    const vocab: usize = cfg.vocab_size;
    var best_id: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);

    if (top_k > 0 and out_top_ids != null and out_top_logits != null) {
        const k: usize = @min(@as(usize, top_k), @min(vocab, MAX_TOP_K));
        var k_ids: [MAX_TOP_K]u32 = @splat(0);
        var k_vals: [MAX_TOP_K]f32 = @splat(-std.math.inf(f32));

        for (0..vocab) |vid| {
            const v = s.logits[vid];
            if (v > best_val) {
                best_val = v;
                best_id = @intCast(vid);
            }
            if (v > k_vals[k - 1]) {
                var pos_k: usize = k - 1;
                while (pos_k > 0 and v > k_vals[pos_k - 1]) : (pos_k -= 1) {
                    k_vals[pos_k] = k_vals[pos_k - 1];
                    k_ids[pos_k] = k_ids[pos_k - 1];
                }
                k_vals[pos_k] = v;
                k_ids[pos_k] = @intCast(vid);
            }
        }

        const dst_ids = out_top_ids.?;
        const dst_logits = out_top_logits.?;
        for (0..k) |j| {
            dst_ids[j] = k_ids[j];
            dst_logits[j] = k_vals[j];
        }

        const max_f64: f64 = @floatCast(best_val);
        var sum_exp: f64 = 0.0;
        for (0..vocab) |vid| {
            sum_exp += @exp(@as(f64, @floatCast(s.logits[vid])) - max_f64);
        }
        const lse: f32 = @floatCast(max_f64 + @log(sum_exp));
        if (capture_phase) {
            phases.lm_head_ns += nowNs() -| t_lm0;
            phases.lm_head_launches += 1;
        }
        return .{ .argmax_token = best_id, .row_lse = lse };
    }

    for (0..vocab) |vid| {
        const v = s.logits[vid];
        if (v > best_val) {
            best_val = v;
            best_id = @intCast(vid);
        }
    }
    if (capture_phase) {
        phases.lm_head_ns += nowNs() -| t_lm0;
        phases.lm_head_launches += 1;
    }
    return .{ .argmax_token = best_id, .row_lse = 0.0 };
}
