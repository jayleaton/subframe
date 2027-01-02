/*
 * q4_w10_gdn_wy.hip — Wave 10 GFX12 WMMA Chunk-64 WY GDN Prefill wrapper.
 * Fuses conv4 + QK L2-norm + log2 decay + WY chunk64 WMMA + gated RMSNorm in 3 launches
 * per 768-token MALL-resident sub-pass, using sc->arena for zero persistent scratch VRAM.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "recurrence/gdn_wy_kernels.hpp"

static inline size_t q4_wy_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

__global__ void __launch_bounds__(256) q4_wy_prep_state_k(
    const uint16_t *__restrict__ conv_bf16,
    float          *__restrict__ conv_f32,
    float          *__restrict__ qw_out,
    float          *__restrict__ kw_out,
    uint32_t        n_conv
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_conv) {
        conv_f32[i] = tf::rocm::wy_bf16_to_f(conv_bf16[i]);
    }
    if (blockIdx.x == 0u && threadIdx.x < 128u) {
        /* tf_gdn_wy_conv computes v * nw * rsqrt(sq/128 + qk_eps).
         * With qk_eps = eps/128: rsqrt(sq/128 + eps/128) = sqrt(128) * rsqrt(sq + eps).
         * So qw = 1/128 gives 1/sqrt(128) * rsqrt(sq+eps), kw = 1/sqrt(128) gives rsqrt(sq+eps). */
        qw_out[threadIdx.x] = 1.0f / 128.0f;
        kw_out[threadIdx.x] = 0.08838834764831845f; /* 1 / sqrt(128) */
    }
}

__global__ void __launch_bounds__(256) q4_wy_store_conv_k(
    const float *__restrict__ conv_f32,
    uint16_t    *__restrict__ conv_bf16,
    uint32_t     n_conv
) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n_conv) conv_bf16[i] = tf::rocm::wy_f_to_bf16(conv_f32[i]);
}

void q4_w10_gdn_wy_prefill(
    const void *qkv_bf16, const float *conv_w, uint16_t *conv_state_bf16,
    const void *a_bf16, const void *b_bf16, const float *a_log, const float *dt_bias,
    float *ssm_state_f32, const float *norm_w, const void *z_bf16, void *out_bf16,
    uint32_t rows, uint32_t key_heads, uint32_t value_heads,
    int sigmoid_gate, float eps, Q4W10Scratch *sc, hipStream_t stream
) {
    if (rows == 0u) return;
    constexpr uint32_t kBt = (uint32_t)tf::rocm::kWyBt;
    constexpr uint32_t kD  = (uint32_t)tf::rocm::kWyD;
    constexpr uint32_t kSubMax = 1024u; /* 8 exact passes at 8K inside 64 MiB MALL */

    const uint32_t ch = (2u * key_heads + value_heads) * kD;
    const uint32_t n_conv = 3u * ch;
    const uint32_t sub_cap = (rows < kSubMax) ? rows : kSubMax;
    const uint32_t chunks_cap = (sub_cap + kBt - 1u) / kBt;
    const int use_overlap = (rows > kSubMax && sc->aux_stream != nullptr
                             && sc->arena_bytes >= 64u * 1024u * 1024u) ? 1 : 0;
    const uint32_t n_slots = use_overlap ? 2u : 1u;

    size_t off = 0u;
    float *cst_f32 = (float *)(sc->arena + off);
    off += q4_wy_align256((size_t)n_conv * sizeof(float));
    float *nst_f32 = (float *)(sc->arena + off);
    off += q4_wy_align256((size_t)n_conv * sizeof(float));
    float *qw_f32 = (float *)(sc->arena + off);
    off += 512u;
    float *kw_f32 = (float *)(sc->arena + off);
    off += 512u;
    uint16_t *vb_sub = (uint16_t *)(sc->arena + off);
    off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * kD * sizeof(uint16_t));

    uint16_t *q_sub[2] = {nullptr, nullptr};
    uint16_t *k_kt_sub[2] = {nullptr, nullptr};
    float    *g2_sub[2] = {nullptr, nullptr};
    float    *b_sub[2] = {nullptr, nullptr};
    float    *bg_sub[2] = {nullptr, nullptr};
    uint16_t *lw_buf[2] = {nullptr, nullptr};
    for (uint32_t s = 0u; s < n_slots; ++s) {
        q_sub[s] = (uint16_t *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * key_heads * kBt * kD * sizeof(uint16_t));
        k_kt_sub[s] = (uint16_t *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * key_heads * kBt * kD * sizeof(uint16_t));
        g2_sub[s] = (float *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
        b_sub[s] = (float *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
        bg_sub[s] = (float *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * value_heads * kBt * sizeof(float));
        lw_buf[s] = (uint16_t *)(sc->arena + off);
        off += q4_wy_align256((size_t)chunks_cap * value_heads * (size_t)tf::rocm::kWyLwStride * sizeof(uint16_t));
    }

    q4_wy_prep_state_k<<<(n_conv + 255u) / 256u, 256u, 0, stream>>>(
        conv_state_bf16, cst_f32, qw_f32, kw_f32, n_conv
    );

    const uint32_t total_heads = 2u * key_heads + value_heads;
    const uint32_t wgs_h = (total_heads + 3u) / 4u;
    const uint32_t vw = value_heads * kD;
    const uint16_t *z16 = (const uint16_t *)z_bf16;
    uint16_t *out16 = (uint16_t *)out_bf16;

    uint32_t pass = 0u;
    for (uint32_t sub_off = 0u; sub_off < rows; sub_off += sub_cap, ++pass) {
        const uint32_t sub_len = (rows - sub_off < sub_cap) ? (rows - sub_off) : sub_cap;
        const uint32_t chunks = (sub_len + kBt - 1u) / kBt;
        const int write_nst = (sub_off == 0u) ? 1 : 0;
        const uint32_t b = use_overlap ? (pass & 1u) : 0u;

        if (use_overlap && pass >= 2u) {
            (void)hipStreamWaitEvent(stream, sc->wy_free[b], 0);
        }

        tf::rocm::WyConvArgs ca{};
        ca.qkv = qkv_bf16;
        ca.cw = conv_w;
        ca.cst = cst_f32;
        ca.nst = write_nst ? nst_f32 : nullptr;
        ca.qw = qw_f32;
        ca.kw_w = kw_f32;
        ca.qk_eps = eps * (1.0f / 128.0f);
        ca.a_in = a_bf16;
        ca.b_in = b_bf16;
        ca.a_log = a_log;
        ca.dt_bias = dt_bias;
        ca.q_sub = q_sub[b];
        ca.k_sub = k_kt_sub[b];
        ca.vb_sub = vb_sub;
        ca.g2_sub = g2_sub[b];
        ca.b_sub = b_sub[b];
        ca.bg_sub = bg_sub[b];
        ca.kind = 2; /* BF16 */
        ca.sub_off = (int)sub_off;
        ca.sub_len = (int)sub_len;
        ca.total_len = (int)rows;
        ca.key_heads = (int)key_heads;
        ca.value_heads = (int)value_heads;

        const uint32_t n_main = chunks * wgs_h;
        const uint32_t n_g = (chunks * value_heads + 1u) / 2u;
        const uint32_t n_st = write_nst ? ((n_conv + 63u) / 64u) : 0u;
        tf_gdn_wy_conv<<<n_main + n_g + n_st, 64u, 0, stream>>>(ca);

        tf_gdn_wy_prep<<<dim3(chunks, key_heads, 1u), 256u, 0, stream>>>(
            q_sub[b], k_kt_sub[b], vb_sub, g2_sub[b], b_sub[b], bg_sub[b], lw_buf[b],
            (int)sub_len, (int)key_heads, (int)value_heads
        );

        hipStream_t rec_s = stream;
        if (use_overlap) {
            (void)hipEventRecord(sc->wy_ready[b], stream);
            (void)hipStreamWaitEvent(sc->aux_stream, sc->wy_ready[b], 0);
            rec_s = sc->aux_stream;
        }

        tf::rocm::WyRecArgs ra{};
        ra.q_sub = q_sub[b];
        ra.kt_sub = k_kt_sub[b];
        ra.lw_buf = lw_buf[b];
        ra.g2_sub = g2_sub[b];
        ra.state = ssm_state_f32;
        ra.norm_w = norm_w;
        ra.z = z16 + (size_t)sub_off * vw;
        ra.out = out16 + (size_t)sub_off * vw;
        ra.suh = nullptr;
        ra.norm_eps = eps;
        ra.kind = 2; /* BF16 */
        ra.sigmoid_gate = sigmoid_gate;
        ra.sub_len = (int)sub_len;
        ra.key_heads = (int)key_heads;
        ra.value_heads = (int)value_heads;
        tf_gdn_wy_rec<<<value_heads, 512u, 0, rec_s>>>(ra);

        if (use_overlap) {
            (void)hipEventRecord(sc->wy_free[b], sc->aux_stream);
        }
    }

    if (use_overlap && pass > 0u) {
        (void)hipStreamWaitEvent(stream, sc->wy_free[(pass - 1u) & 1u], 0);
    }
    q4_wy_store_conv_k<<<(n_conv + 255u) / 256u, 256u, 0, stream>>>(nst_f32, conv_state_bf16, n_conv);
}
