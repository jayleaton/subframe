/*
 * q4_w10_hc.hip — Wave 10 GFX12 WMMA INT8 Hyper-Connection kernels:
 *   - M=1: 1-launch fused norm+gates+mix (`tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b`)
 *   - M=2..64: fused iu8/wmma decode & verify (`plain_hc_wmma_iu8.hpp`, `plain_hc_norm_wmma_i8.hpp`)
 *   - Planar prefill: 2048-row MALL-striped planar-H (`plain_hc_planar_prefill.hpp`)
 *   - Interleaved prefill (TP=2): `plain_hc_interleaved_prefill.hpp`
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/plain_hc_norm_i8.hpp"
#include "exl3/plain_hc_norm_wmma_i8.hpp"
#include "exl3/plain_hc_wmma_iu8.hpp"
#include "exl3/plain_hc_planar_prefill.hpp"
#include "exl3/plain_hc_interleaved_prefill.hpp"

void q4_w10_hc_norm_gates_mix_m1(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, float eps, hipStream_t stream
) {
    tf_exl3::HcNormGatesMixArgs a{};
    a.h_in = h_in;
    a.branch = branch;
    a.inj_in = inj_in;
    a.h_out = h_out;
    a.x_out = x_out;
    a.scale = scale;
    a.dn_q = w->dn_q;
    a.dn_sc = w->dn_sc;
    a.up_q = w->up_q;
    a.up_sc = w->up_sc;
    a.act = act;
    a.inj_out = inj_out;
    a.mixed = mixed;
    a.work = hc_work;
    a.eps = eps;
    a.n_down = (int)w->n_down;
    tf_exl3_hc_norm_gates_mix_i8_wmma_m1_b<<<dim3(16u, 2u, 1u), 1024u, 0, stream>>>(a);
}

void q4_w10_hc_prefill_fused(
    void *h_cur, const void *branch, const void *inj_in, const float *scale,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    float *rinv_scratch, uint32_t rows, float eps,
    const Q4W10HcTp2Peer *tp2_peer, const float *part_sq, hipStream_t stream
) {
    uint16_t *h16 = (uint16_t *)h_cur;
    const uint16_t *b16 = (const uint16_t *)branch;
    const uint16_t *i16 = (const uint16_t *)inj_in;
    uint16_t *a16 = (uint16_t *)act;
    uint16_t *io16 = (uint16_t *)inj_out;
    uint16_t *m16 = (uint16_t *)mixed;
    const uint8_t *peer_base = (tp2_peer != nullptr) ? (const uint8_t *)tp2_peer->local_recv : nullptr;
    const uint32_t *peer_ep  = (tp2_peer != nullptr) ? tp2_peer->dev_epoch : nullptr;
    const size_t peer_slot   = (tp2_peer != nullptr) ? tp2_peer->slot_bytes : 0u;
    const size_t peer_sc     = (tp2_peer != nullptr) ? tp2_peer->sc_off_bytes : 0u;
    const uint32_t peer_rank = (tp2_peer != nullptr) ? tp2_peer->rank : 0u;
    constexpr uint32_t kStripe = 2048u;
    for (uint32_t m0 = 0u; m0 < rows; m0 += kStripe) {
        const uint32_t cnt = (rows - m0 < kStripe) ? (rows - m0) : kStripe;
        uint16_t *hs = h16 + (size_t)m0 * 8192u;
        const uint16_t *bs = (b16 != nullptr) ? (b16 + (size_t)m0 * 2048u) : nullptr;
        const uint16_t *is = (i16 != nullptr) ? (i16 + (size_t)m0 * 4u) : nullptr;
        uint16_t *as = a16 + (size_t)m0 * 256u;
        uint16_t *ios = (io16 != nullptr) ? (io16 + (size_t)m0 * 4u) : nullptr;
        uint16_t *ms = m16 + (size_t)m0 * 2048u;
        if (part_sq != nullptr) {
            const uint32_t nrs = cnt * 4u;
            q4_w10_part_sq_to_rinv_k<<<(nrs + 255u) / 256u, 256u, 0, stream>>>(
                part_sq + (size_t)m0 * 64u, rinv_scratch, nrs, eps
            );
        } else {
            q4_w10_hc_inject_rinv_b<<<dim3(4u, cnt, 1u), 256u, 0, stream>>>(
                hs, bs, is, rinv_scratch, eps, peer_base, peer_ep, peer_slot, peer_sc, peer_rank, (size_t)m0
            );
        }
        q4_w10_hc_gates_prefill_b<1><<<dim3(1u, (cnt + 15u) >> 4u, 1u), 256u, 0, stream>>>(
            hs, rinv_scratch, scale, w->dn_q, w->dn_sc, as, ios, (int)cnt, (int)w->n_down
        );
        q4_w10_hc_mix_prefill_b<<<dim3(16u, (cnt + 31u) >> 5u, 1u), 256u, 0, stream>>>(
            as, w->up_q, w->up_sc, hs, rinv_scratch, scale, ms, (int)cnt
        );
    }
}

void q4_w10_hc_norm_gates_mix_wmma(
    const void *h_in, const void *branch, const void *inj_in, void *h_out, void *x_out,
    const float *scale, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, float eps, hipStream_t stream
) {
    tf_exl3::HcNormGatesWmmaArgs ga{};
    ga.h_in = h_in; ga.branch = branch; ga.inj_in = inj_in; ga.h_out = h_out; ga.x_out = x_out;
    ga.scale = scale; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
    ga.act = act; ga.inj_out = inj_out; ga.work = hc_work; ga.eps = eps;
    ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    if (rows <= 8u) {
        tf_exl3_hc_norm_gates_i8_wmma_m8_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_iu8_wmma_m8_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else if (rows <= 16u) {
        tf_exl3_hc_norm_gates_i8_wmma_mt1_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_iu8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else if (rows <= 32u) {
        tf_exl3_hc_norm_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else {
        const uint32_t mz = (rows + 31u) >> 5u;
        tf_exl3_hc_norm_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, mz), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, mz, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    }
}

void q4_w10_hc_gates_mix_wmma(
    const void *x_norm, const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    void *hc_work, uint32_t rows, hipStream_t stream
) {
    const uint16_t *x16 = (const uint16_t *)x_norm;
    uint16_t *act16 = (uint16_t *)act;
    uint16_t *inj16 = (uint16_t *)inj_out;
    uint16_t *mix16 = (uint16_t *)mixed;
    for (uint32_t m0 = 0u; m0 < rows; m0 += 64u) {
        const uint32_t cnt = (rows - m0 < 64u) ? (rows - m0) : 64u;
        tf_exl3::HcGatesWmmaArgs ga{};
        ga.x = x16 + (size_t)m0 * 8192u; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
        ga.act = act16 + (size_t)m0 * 256u;
        ga.inj_out = (inj16 != nullptr) ? (inj16 + (size_t)m0 * 4u) : nullptr;
        ga.work = hc_work; ga.rows = (int)cnt; ga.n_down = (int)w->n_down;
        if (cnt <= 16u) {
            tf_exl3_hc_gates_i8_wmma_mt1_b<<<dim3(16u, 4u, 1u), 256u, 0, stream>>>(ga);
            tf_exl3_hc_mix_i8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(
                ga.act, w->up_q, w->up_sc, ga.x, mix16 + (size_t)m0 * 2048u, (int)cnt);
        } else {
            const uint32_t mz = (cnt + 31u) >> 5u;
            tf_exl3_hc_gates_i8_wmma_mt2_b<<<dim3(16u, 4u, mz), 256u, 0, stream>>>(ga);
            tf_exl3_hc_mix_i8_wmma_mt2_b<<<dim3(64u, mz, 1u), 256u, 0, stream>>>(
                ga.act, w->up_q, w->up_sc, ga.x, mix16 + (size_t)m0 * 2048u, (int)cnt);
        }
    }
}

void q4_w10_hc_gates_mix_planar(
    const void *h_planar, const float *part_sq, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, void *act, void *inj_out, void *mixed,
    uint32_t rows, uint32_t h_row_stride, uint32_t h_stream_stride,
    float eps, hipStream_t stream, uint32_t row_start
) {
    const uint32_t total = rows * 4u;
    q4_w10_part_sq_to_rinv_k<<<(total + 255u) / 256u, 256u, 0, stream>>>(
        part_sq + (size_t)row_start * 64u, rinv + (size_t)row_start * 4u, total, eps
    );
    /* Stripe in 2048-row slices (~35.6 MiB h_planar + 4 MiB weights < 64 MiB MALL) with 2 WGs/CU on mix. */
    constexpr uint32_t kStripe = 2048u;
    int8_t *act_q = static_cast<int8_t *>(act);
    const uint32_t row_end = row_start + rows;
    for (uint32_t m0 = row_start; m0 < row_end; m0 += kStripe) {
        const uint32_t cur = (row_end - m0 < kStripe) ? (row_end - m0) : kStripe;
        const size_t sc_off = ((size_t)cur * 256u + 255u) & ~size_t(255u);
        float *act_sc = reinterpret_cast<float *>(static_cast<uint8_t *>(act) + sc_off);
        if (cur <= 1024u) {
            q4_w10_hc_gates_i8_planar_b<1><<<dim3(1u, (cur + 15u) >> 4u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                (int)m0, (int)cur, (int)w->n_down, (int)h_row_stride, (long long)h_stream_stride
            );
        } else {
            q4_w10_hc_gates_i8_planar_b<2><<<dim3(1u, (cur + 31u) >> 5u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                (int)m0, (int)cur, (int)w->n_down, (int)h_row_stride, (long long)h_stream_stride
            );
        }
        const uint32_t n_by = (cur + 63u) >> 6u;
        const uint32_t gy = (n_by < 8u) ? n_by : 8u;
        q4_w10_hc_mix_i8_planar_b<<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
            act_q, act_sc, w->up_q, w->up_sc, h_planar, rinv, hc_norm, mixed,
            (int)m0, (int)cur, (int)h_row_stride, (long long)h_stream_stride
        );
    }
}
