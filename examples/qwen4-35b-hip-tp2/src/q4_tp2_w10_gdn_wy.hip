/*
 * q4_tp2_w10_gdn_wy.hip — TP=2 tuned Wave 10 GFX12 WMMA Chunk-64 WY GDN Prefill wrapper.
 * With TP=2 sharded heads (key_heads=8, value_heads=16), a full 2048-token chunk uses only ~25 MiB
 * (well inside the 64 MiB MALL), cutting 3 sub-passes (9 launches) to 1 pass (3 launches) per layer.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "recurrence/gdn_wy_kernels.hpp"
#include "q4_tp2_gdn_wy_dv32.hpp"
#include "q4_tp2_p6_pf_gdn.hpp"

static inline size_t q4_wy_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

void q4_tp2_w10_gdn_wy_prefill_q(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    int8_t *out_xq, float *out_xsc,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u) return;
    constexpr uint32_t kBt = (uint32_t)tf::rocm::kWyBt;
    constexpr uint32_t kD  = (uint32_t)tf::rocm::kWyD;
    const int use_dv32 = (value_heads == 16u && key_heads == 8u) ? 1 : 0;
    const uint32_t ch = (2u * key_heads + value_heads) * kD;
    const uint32_t n_conv = 3u * ch;
    const uint32_t total_heads = 2u * key_heads + value_heads;
    const uint32_t wgs_h = (total_heads + 3u) / 4u;
    const uint32_t vw = value_heads * kD;
    const uint16_t *qkv16 = static_cast<const uint16_t *>(qkv_bf16);
    const uint16_t *a16   = static_cast<const uint16_t *>(a_bf16);
    const uint16_t *b16   = static_cast<const uint16_t *>(b_bf16);
    const uint16_t *z16   = static_cast<const uint16_t *>(z_bf16);
    uint16_t *out16       = static_cast<uint16_t *>(out_bf16);

    /* Fast double-buffered Q2/Q1 pipelined path: 1024-row sub-chunks for rows>4096 keep prep+rec
     * waves well-filled, while 512-row sub-chunks for 2048<rows<=4096 halve exposed head+tail. */
    const uint32_t kPipeSub = (rows > 4096u) ? 1024u : 512u;
    const uint32_t kPipeChunks = kPipeSub / kBt;
    const size_t vb_b = q4_wy_align256((size_t)kPipeChunks * value_heads * kBt * kD * sizeof(uint16_t));
    const size_t q_b  = q4_wy_align256((size_t)kPipeChunks * key_heads * kBt * kD * sizeof(uint16_t));
    const size_t k_b  = q4_wy_align256((size_t)kPipeChunks * key_heads * kBt * kD * sizeof(uint16_t));
    const size_t g_b  = q4_wy_align256((size_t)kPipeChunks * value_heads * kBt * sizeof(float));
    const size_t lw_b = q4_wy_align256((size_t)kPipeChunks * value_heads * (size_t)tf::rocm::kWyLwStride * sizeof(uint16_t));
    const size_t slot_b = vb_b + q_b + k_b + 3u * g_b + lw_b;
    const size_t oo_b = q4_wy_align256((size_t)kPipeSub * value_heads * kD * sizeof(float));
    const size_t ps_b = q4_wy_align256((size_t)kPipeSub * value_heads * 8u * sizeof(float));
    const size_t pipe_need = 2u * slot_b + oo_b + ps_b;

    const bool can_pipe = (use_dv32 != 0) && (rows > 2560u) && (sc != nullptr)
        && (sc->aux_stream != nullptr) && (sc->aux_stream != stream)
        && (sc->wy_ready[0] != nullptr) && (sc->wy_ready[1] != nullptr)
        && (sc->wy_free[0] != nullptr) && (sc->wy_free[1] != nullptr)
        && (pipe_need <= sc->arena_bytes);

    if (can_pipe) {
        struct PipeSlot {
            uint16_t *vb, *q, *k_kt, *lw;
            float *g2, *b, *bg;
        } sl[2];
        size_t off = 0u;
        for (int s = 0; s < 2; ++s) {
            sl[s].vb   = (uint16_t *)(sc->arena + off); off += vb_b;
            sl[s].q    = (uint16_t *)(sc->arena + off); off += q_b;
            sl[s].k_kt = (uint16_t *)(sc->arena + off); off += k_b;
            sl[s].g2   = (float *)(sc->arena + off);    off += g_b;
            sl[s].b    = (float *)(sc->arena + off);    off += g_b;
            sl[s].bg   = (float *)(sc->arena + off);    off += g_b;
            sl[s].lw   = (uint16_t *)(sc->arena + off); off += lw_b;
        }
        float *oo_f32  = (float *)(sc->arena + off); off += oo_b;
        float *part_ss = (float *)(sc->arena + off);

        const uint32_t n_sub = (rows + kPipeSub - 1u) / kPipeSub;
        auto launch_prep_stage = [&](uint32_t si, uint32_t slot_idx) {
            const uint32_t sub_off = si * kPipeSub;
            const uint32_t sub_len = (rows - sub_off < kPipeSub) ? (rows - sub_off) : kPipeSub;
            const uint32_t chunks = (sub_len + kBt - 1u) / kBt;
            /* Direct conv_state_bf16 write on last sub-chunk (strictly after si==0 read on aux_stream). */
            const bool write_nst = (si == n_sub - 1u);
            Q4Tp2P6WyConvArgs ca{};
            ca.qkv = qkv16; ca.cw = conv_w; ca.cst_bf16 = conv_state_bf16;
            ca.nst_bf16 = write_nst ? conv_state_bf16 : nullptr;
            ca.a_in = a16; ca.b_in = b16; ca.a_log = a_log; ca.dt_bias = dt_bias;
            ca.q_sub = sl[slot_idx].q; ca.k_sub = sl[slot_idx].k_kt; ca.vb_sub = sl[slot_idx].vb;
            ca.g2_sub = sl[slot_idx].g2; ca.b_sub = sl[slot_idx].b; ca.bg_sub = sl[slot_idx].bg;
            ca.qk_eps = eps * (1.0f / 128.0f);
            ca.sub_off = (int)sub_off; ca.sub_len = (int)sub_len; ca.total_len = (int)rows;
            ca.key_heads = (int)key_heads; ca.value_heads = (int)value_heads;
            const uint32_t n_main = chunks * 2u * wgs_h;
            const uint32_t n_g = (chunks * value_heads + 1u) / 2u;
            const uint32_t n_st = write_nst ? ((n_conv + 63u) / 64u) : 0u;
            q4_tp2_p6_gdn_wy_conv_k<true><<<n_main + n_g + n_st, 64u, 0, sc->aux_stream>>>(ca);
            tf_gdn_wy_prep<<<dim3(chunks, key_heads, 1u), 256u, 0, sc->aux_stream>>>(
                sl[slot_idx].q, sl[slot_idx].k_kt, sl[slot_idx].vb,
                sl[slot_idx].g2, sl[slot_idx].b, sl[slot_idx].bg, sl[slot_idx].lw,
                (int)sub_len, (int)key_heads, (int)value_heads
            );
            (void)hipEventRecord(sc->wy_ready[slot_idx], sc->aux_stream);
        };

        (void)hipEventRecord(sc->wy_free[0], stream);
        (void)hipStreamWaitEvent(sc->aux_stream, sc->wy_free[0], 0);
        launch_prep_stage(0u, 0u);

        for (uint32_t si = 0u; si < n_sub; ++si) {
            const uint32_t b = si & 1u;
            const uint32_t sub_off = si * kPipeSub;
            const uint32_t sub_len = (rows - sub_off < kPipeSub) ? (rows - sub_off) : kPipeSub;

            (void)hipStreamWaitEvent(stream, sc->wy_ready[b], 0);
            if (si + 1u < n_sub) {
                const uint32_t nb = (si + 1u) & 1u;
                if (si >= 1u) (void)hipStreamWaitEvent(sc->aux_stream, sc->wy_free[nb], 0);
                launch_prep_stage(si + 1u, nb);
            }

            Q4Tp2WyRecDv32Args da{};
            da.q_sub = sl[b].q; da.kt_sub = sl[b].k_kt; da.lw_buf = sl[b].lw; da.g2_sub = sl[b].g2;
            da.state = ssm_state_f32; da.oo_f32 = oo_f32; da.part_ss = part_ss;
            da.sub_len = (int)sub_len; da.key_heads = (int)key_heads; da.value_heads = (int)value_heads;
            q4_tp2_gdn_wy_rec_dv32_k<<<dim3(value_heads, 4u, 1u), 256u, 0, stream>>>(da);
            if (si + 2u < n_sub) (void)hipEventRecord(sc->wy_free[b], stream);
            if (out_xq != nullptr) {
                q4_tp2_gdn_gnorm_quant_w128_1w_k<true><<<(sub_len + 7u) >> 3u, 256u, 0, stream>>>(
                    oo_f32, part_ss, norm_w, z16 + (size_t)sub_off * vw,
                    out_xq + (size_t)sub_off * vw, out_xsc + sub_off,
                    sub_len, sigmoid_gate, eps
                );
            } else {
                q4_tp2_gdn_gnorm_quant_w128_k<<<sub_len, 256u, 0, stream>>>(
                    oo_f32, part_ss, norm_w, z16 + (size_t)sub_off * vw,
                    out16 ? (out16 + (size_t)sub_off * vw) : nullptr,
                    nullptr, nullptr, sigmoid_gate, eps
                );
            }
        }
        return;
    }

    const uint32_t kSubMax = (value_heads <= 16u) ? 2560u : 768u;
    const uint32_t sub_cap = (rows < kSubMax) ? rows : kSubMax;
    const uint32_t chunks_cap = (sub_cap + kBt - 1u) / kBt;

    size_t off = 0u;
    uint16_t *nst_bf16 = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)n_conv * sizeof(uint16_t));
    uint16_t *vb_sub = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * kD * sizeof(uint16_t));
    uint16_t *q_sub = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * key_heads * kBt * kD * sizeof(uint16_t));
    uint16_t *k_kt_sub = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * key_heads * kBt * kD * sizeof(uint16_t));
    float *g2_sub = (float *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
    float *b_sub = (float *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
    float *bg_sub = (float *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
    uint16_t *lw_buf = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * (size_t)tf::rocm::kWyLwStride * sizeof(uint16_t));
    float *oo_f32 = nullptr, *part_ss = nullptr;
    if (use_dv32) {
        oo_f32 = (float *)(sc->arena + off);
        off += q4_wy_align256((size_t)sub_cap * value_heads * kD * sizeof(float));
        part_ss = (float *)(sc->arena + off);
        off += q4_wy_align256((size_t)sub_cap * value_heads * 8u * sizeof(float));
    }

    for (uint32_t sub_off = 0u; sub_off < rows; sub_off += sub_cap) {
        const uint32_t sub_len = (rows - sub_off < sub_cap) ? (rows - sub_off) : sub_cap;
        const uint32_t chunks = (sub_len + kBt - 1u) / kBt;
        const bool write_nst = (sub_off == 0u);

        Q4Tp2P6WyConvArgs ca{};
        ca.qkv = qkv16; ca.cw = conv_w; ca.cst_bf16 = conv_state_bf16;
        ca.nst_bf16 = write_nst ? nst_bf16 : nullptr;
        ca.a_in = a16; ca.b_in = b16; ca.a_log = a_log; ca.dt_bias = dt_bias;
        ca.q_sub = q_sub; ca.k_sub = k_kt_sub; ca.vb_sub = vb_sub;
        ca.g2_sub = g2_sub; ca.b_sub = b_sub; ca.bg_sub = bg_sub;
        ca.qk_eps = eps * (1.0f / 128.0f);
        ca.sub_off = (int)sub_off; ca.sub_len = (int)sub_len; ca.total_len = (int)rows;
        ca.key_heads = (int)key_heads; ca.value_heads = (int)value_heads;

        const uint32_t n_main = chunks * 2u * wgs_h;
        const uint32_t n_g = (chunks * value_heads + 1u) / 2u;
        const uint32_t n_st = write_nst ? ((n_conv + 63u) / 64u) : 0u;
        if (rows <= 2560u) q4_tp2_p6_gdn_wy_conv_k<false><<<n_main + n_g + n_st, 64u, 0, stream>>>(ca);
        else               q4_tp2_p6_gdn_wy_conv_k<true><<<n_main + n_g + n_st, 64u, 0, stream>>>(ca);

        tf_gdn_wy_prep<<<dim3(chunks, key_heads, 1u), 256u, 0, stream>>>(
            q_sub, k_kt_sub, vb_sub, g2_sub, b_sub, bg_sub, lw_buf,
            (int)sub_len, (int)key_heads, (int)value_heads
        );

        if (use_dv32) {
            Q4Tp2WyRecDv32Args da{};
            da.q_sub = q_sub; da.kt_sub = k_kt_sub; da.lw_buf = lw_buf; da.g2_sub = g2_sub;
            da.state = ssm_state_f32; da.oo_f32 = oo_f32; da.part_ss = part_ss;
            da.sub_len = (int)sub_len; da.key_heads = (int)key_heads; da.value_heads = (int)value_heads;
            q4_tp2_gdn_wy_rec_dv32_k<<<dim3(value_heads, 4u, 1u), 256u, 0, stream>>>(da);
            if (out_xq != nullptr) {
                if (rows <= 2560u) {
                    q4_tp2_gdn_gnorm_quant_w128_1w_k<false><<<(sub_len + 7u) >> 3u, 256u, 0, stream>>>(
                        oo_f32, part_ss, norm_w, z16 + (size_t)sub_off * vw,
                        out_xq + (size_t)sub_off * vw, out_xsc + sub_off,
                        sub_len, sigmoid_gate, eps
                    );
                } else {
                    q4_tp2_gdn_gnorm_quant_w128_1w_k<true><<<(sub_len + 7u) >> 3u, 256u, 0, stream>>>(
                        oo_f32, part_ss, norm_w, z16 + (size_t)sub_off * vw,
                        out_xq + (size_t)sub_off * vw, out_xsc + sub_off,
                        sub_len, sigmoid_gate, eps
                    );
                }
            } else {
                q4_tp2_gdn_gnorm_quant_w128_k<<<sub_len, 256u, 0, stream>>>(
                    oo_f32, part_ss, norm_w, z16 + (size_t)sub_off * vw,
                    out16 ? (out16 + (size_t)sub_off * vw) : nullptr,
                    nullptr, nullptr, sigmoid_gate, eps
                );
            }
        } else {
            tf::rocm::WyRecArgs ra{};
            ra.q_sub = q_sub; ra.kt_sub = k_kt_sub; ra.lw_buf = lw_buf; ra.g2_sub = g2_sub;
            ra.state = ssm_state_f32; ra.norm_w = norm_w;
            ra.z = z16 + (size_t)sub_off * vw;
            ra.out = out16 + (size_t)sub_off * vw;
            ra.suh = nullptr; ra.norm_eps = eps; ra.kind = 2;
            ra.sigmoid_gate = sigmoid_gate;
            ra.sub_len = (int)sub_len; ra.key_heads = (int)key_heads; ra.value_heads = (int)value_heads;
            tf_gdn_wy_rec<<<value_heads, 512u, 0, stream>>>(ra);
        }
    }

    (void)hipMemcpyAsync(conv_state_bf16, nst_bf16, (size_t)n_conv * sizeof(uint16_t), hipMemcpyDeviceToDevice, stream);
}

void q4_tp2_w10_gdn_wy_prefill(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream,
    hipStream_t aux_stream, hipEvent_t wy_ready[2], hipEvent_t wy_free[2]
) {
    (void)aux_stream; (void)wy_ready; (void)wy_free;
    q4_tp2_w10_gdn_wy_prefill_q(qkv_bf16, conv_w, conv_state_bf16, a_bf16, b_bf16, a_log, dt_bias,
        ssm_state_f32, norm_w, z_bf16, out_bf16, nullptr, nullptr,
        rows, key_heads, value_heads, sigmoid_gate, eps, sc, stream);
}

void q4_w10_gdn_wy_prefill(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream
) {
    q4_tp2_w10_gdn_wy_prefill(qkv_bf16, conv_w, conv_state_bf16, a_bf16, b_bf16, a_log, dt_bias,
        ssm_state_f32, norm_w, z_bf16, out_bf16, rows, key_heads, value_heads,
        sigmoid_gate, eps, sc, stream, nullptr, nullptr, nullptr);
}

/* Vectorized 64T (2 waves/WG) GDN gated RMSNorm: 64 WGs at M=8 (vs 16 WGs), 4x fewer memory ops. */
__global__ void __launch_bounds__(64) q4_tp2_gdn_gnorm_out_k(
    const float    *__restrict__ y_f32,
    const float    *__restrict__ norm_w,
    const uint16_t *__restrict__ z_bf16,
    uint16_t       *__restrict__ out_bf16,
    uint32_t        total_heads,
    uint32_t        use_silu,
    float           eps
) {
    const int lane = (int)(threadIdx.x & 31u);
    const int wave = (int)(threadIdx.x >> 5u);
    const uint32_t g = blockIdx.x * 2u + (uint32_t)wave;
    if (g >= total_heads) return;

    const size_t base = (size_t)g * 128u;
    const float4 yv = reinterpret_cast<const float4 *>(y_f32 + base)[lane];
    const float4 nw = reinterpret_cast<const float4 *>(norm_w)[lane];
    const uint2  zv = reinterpret_cast<const uint2 *>(z_bf16 + base)[lane];

    float ss = fmaf(yv.w, yv.w, fmaf(yv.z, yv.z, fmaf(yv.y, yv.y, yv.x * yv.x)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    const float rinv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    auto apply = [&](float y, float w, uint16_t zb) -> uint16_t {
        const float z = __uint_as_float((uint32_t)zb << 16u);
        const float sig = 1.0f / (1.0f + __expf(-z));
        const float gate = use_silu ? (z * sig) : sig;
        const float v = (y * rinv * w) * gate;
        uint32_t u = __float_as_uint(v);
        u += 0x7FFFu + ((u >> 16u) & 1u);
        return (uint16_t)(u >> 16u);
    };
    const uint16_t o0 = apply(yv.x, nw.x, (uint16_t)(zv.x & 0xFFFFu));
    const uint16_t o1 = apply(yv.y, nw.y, (uint16_t)(zv.x >> 16u));
    const uint16_t o2 = apply(yv.z, nw.z, (uint16_t)(zv.y & 0xFFFFu));
    const uint16_t o3 = apply(yv.w, nw.w, (uint16_t)(zv.y >> 16u));
    uint2 ov;
    ov.x = (uint32_t)o0 | ((uint32_t)o1 << 16u);
    ov.y = (uint32_t)o2 | ((uint32_t)o3 << 16u);
    reinterpret_cast<uint2 *>(out_bf16 + base)[lane] = ov;
}

void q4_tp2_gdn_gnorm_out(
    const float *y_f32, const float *norm_w, const uint16_t *z_bf16, uint16_t *out_bf16,
    uint32_t total_heads, uint32_t use_silu, float eps, hipStream_t stream
) {
    if (total_heads == 0u) return;
    q4_tp2_gdn_gnorm_out_k<<<(total_heads + 1u) >> 1u, 64u, 0, stream>>>(
        y_f32, norm_w, z_bf16, out_bf16, total_heads, use_silu, eps
    );
}
