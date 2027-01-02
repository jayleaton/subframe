/*
 * q4_w10_hc_f16.hip — Wave 10 GFX12 Native FP16 WMMA Hyper-Connection kernels (lossless TP=1):
 *   - M=1: 1-launch fused norm+gates+mix (`tf_exl3_hc_norm_gates_mix_f16_m1_b`)
 *   - M=2..64: 1-launch 64-WG fused FP16 WMMA + inline DFlash2 tap (`plain_hc_f16_batch.hpp`)
 *   - M>64 planar prefill: 2048-row MALL-striped FP16 WMMA (`plain_hc_f16_planar.hpp`)
 *   - Non-planar fallback: `q4_w10_hc_gates_mix_f16_wmma`
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/plain.hpp"
#include "exl3/plain_hc_f16_m1.hpp"
#include "exl3/plain_hc_f16_batch.hpp"
#include "exl3/plain_hc_f16_planar.hpp"

void q4_w10_hc_norm_gates_mix_f16_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
) {
    tf_exl3::HcF16M1Args a{};
    a.h_in = h_in;
    a.branch = branch;
    a.inj_in = inj_in;
    a.h_out = h_out;
    a.x_out = x_out;
    a.scale = scale;
    a.dn_f16 = w->dn_f16;
    a.up_f16 = w->up_f16;
    a.act = act;
    a.inj_out = inj_out;
    a.mixed = mixed;
    a.work = hc_work;
    a.eps = eps;
    a.n_down = (int)w->n_down;
    tf_exl3_hc_norm_gates_mix_f16_m1_b<<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(a);
}

int q4_w10_hc_norm_gates_mix_f16_ext(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    void *x_f16, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps,
    uint16_t *const *tap_slot_rings, const uint32_t *tap_pos,
    int tap_slot, uint32_t tap_n_taps, uint32_t tap_ring_rows,
    hipStream_t stream
) {
    if (rows == 0u || rows > 64u) return 0;
    tf_exl3::Hc1LaunchF16Args a{};
    a.h = static_cast<uint16_t *>(h_cur);
    a.branch = static_cast<const uint16_t *>(branch);
    a.inj_in = static_cast<const uint16_t *>(inj_in);
    a.x_out = static_cast<uint16_t *>(x_out);
    a.x_f16 = static_cast<uint16_t *>(x_f16);
    a.scale = scale;
    a.dn_f16 = w->dn_f16;
    a.up_f16 = w->up_f16;
    a.act = static_cast<uint16_t *>(act);
    a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed);
    a.work = hc_work;
    a.eps = eps;
    a.rows = (int)rows;
    a.n_down = (int)w->n_down;
    a.tap_slot_rings = tap_slot_rings;
    a.tap_pos = tap_pos;
    a.tap_slot = tap_slot;
    a.tap_n_taps = tap_n_taps;
    a.tap_ring_rows = tap_ring_rows;

    if (rows <= 8u) {
        tf_exl3_hc_1launch_f16_wmma_m8_b<<<64u, 512u, 0, stream>>>(a);
    } else if (rows <= 16u) {
        tf_exl3_hc_1launch_f16_wmma_mt1_b<<<64u, 512u, 0, stream>>>(a);
    } else if (rows <= 32u) {
        tf_exl3_hc_1launch_f16_wmma_mt2_b<<<64u, 512u, 0, stream>>>(a);
    } else {
        tf_exl3_hc_1launch_f16_wmma_m64_b<<<64u, 512u, 0, stream>>>(a);
    }
    return (tap_slot >= 0 && tap_slot_rings != nullptr) ? 2 : 0;
}

void q4_w10_hc_gates_mix_f16_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, hipStream_t stream
) {
    if (rows == 0u) return;
    tf_exl3::q4_w10_hc_gates_f16_xnorm_b<<<dim3(1u, (rows + 15u) >> 4u, 1u), 256u, 0, stream>>>(
        static_cast<const uint16_t *>(x_norm), w->dn_f16,
        static_cast<uint16_t *>(act), static_cast<uint16_t *>(inj_out),
        (int)rows, (int)w->n_down
    );
    tf_exl3::q4_w10_hc_mix_f16_xnorm_b<<<dim3(16u, (rows + 31u) >> 5u, 1u), 256u, 0, stream>>>(
        static_cast<const uint16_t *>(act), w->up_f16,
        static_cast<const uint16_t *>(x_norm), static_cast<uint16_t *>(mixed), (int)rows
    );
}

void q4_w10_hc_gates_mix_f16_planar(
    const void *h_planar, const float *part_sq, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, uint32_t h_row_stride, uint32_t h_stream_stride,
    float eps, hipStream_t stream, uint32_t row_start
) {
    const uint32_t total = rows * 4u;
    q4_w10_f16_part_sq_to_rinv_k<<<(total + 255u) / 256u, 256u, 0, stream>>>(
        part_sq + (size_t)row_start * 64u, rinv + (size_t)row_start * 4u, total, eps
    );
    constexpr uint32_t kStripe = 2048u;
    uint16_t *act_f16 = static_cast<uint16_t *>(act);
    const uint32_t row_end = row_start + rows;
    for (uint32_t m0 = row_start; m0 < row_end; m0 += kStripe) {
        const uint32_t cur = (row_end - m0 < kStripe) ? (row_end - m0) : kStripe;
        if (cur <= 1024u) {
            q4_w10_hc_gates_f16_planar_b<1><<<dim3(1u, (cur + 15u) >> 4u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_f16, act_f16, inj_out,
                (int)m0, (int)cur, (int)w->n_down, (int)h_row_stride, (long long)h_stream_stride
            );
        } else {
            q4_w10_hc_gates_f16_planar_b<2><<<dim3(1u, (cur + 31u) >> 5u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_f16, act_f16, inj_out,
                (int)m0, (int)cur, (int)w->n_down, (int)h_row_stride, (long long)h_stream_stride
            );
        }
        const uint32_t n_by = (cur + 31u) >> 5u;
        const uint32_t gy = (n_by < 16u) ? n_by : 16u;
        q4_w10_hc_mix_f16_planar_b<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
            act_f16, w->up_f16, h_planar, rinv, hc_norm, mixed,
            (int)m0, (int)cur, (int)h_row_stride, (long long)h_stream_stride
        );
    }
}
