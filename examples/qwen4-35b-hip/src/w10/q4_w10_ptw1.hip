/*
 * q4_w10_ptw1.hip — Wave 10 GFX12 256x128 & 256x256 prepacked-B W4A8 dense prefill kernels.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/exl3_w4a8_ptw1_kernels.hpp"
#include "exl3/exl3_moe_router_bf16.hpp"
#include "exl3/exl3_moe_router_f16.hpp"

static inline size_t q4_ptw1_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline void q4_launch_ptw1_dense(
    uint32_t k2, const tf::exl3::Exl3W4A8DenseArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_ptw1_dense_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_ptw1_dense_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_ptw1_dense_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_ptw1_dense_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_ptw1_dense_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_ptw1_dense_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_ptw1_dense_group(
    uint32_t k2, const tf::exl3::Exl3W4A8DenseGroupArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_ptw1_dense_group_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_ptw1_dense_group_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_ptw1_dense_group_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_ptw1_dense_group_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_ptw1_dense_group_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_ptw1_dense_group_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_prepack_nb_group(
    uint32_t k2, const tf::exl3::Exl3W4A8PrepackGroupArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_prepack_nb_group_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_prepack_nb_group_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_prepack_nb_group_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_prepack_nb_group_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_prepack_nb_group_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_prepack_nb_group_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_ptw1_dense_hc(
    uint32_t k2, const tf::exl3::Exl3W4A8DenseHcArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_ptw1_dense_hc_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_ptw1_dense_hc_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_ptw1_dense_hc_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_ptw1_dense_hc_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_ptw1_dense_hc_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_ptw1_dense_hc_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

int q4_w10_ptw1_dense_hc(
    uint32_t halves,
    const int8_t *xq, const float *x_scale, const float *x_sum,
    const void *t, const void *svh,
    void *h, const void *inject, float *part_sq,
    uint32_t M, uint32_t K, uint32_t N,
    uint32_t streams, uint32_t h_row_stride, uint32_t h_stream_stride,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
) {
    if (M < 128u || (K & 127u) != 0u || (N & 127u) != 0u) return 0;
    if (halves != 4u && halves != 6u && halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;

    const uint32_t nb_n = N >> 7u;
    const uint32_t pairs = (nb_n + 1u) >> 1u;
    const uint32_t my = (M + (uint32_t)tf::exl3::kPtwBM - 1u) / (uint32_t)tf::exl3::kPtwBM;
    const size_t need_pre = q4_ptw1_align256((size_t)N * K);

    tf::exl3::Exl3W4A8DenseHcArgs ha{};
    ha.xq = xq; ha.x_scale = x_scale; ha.x_sum = x_sum;
    ha.stride_k = (long long)((N / 4u) * halves);
    ha.stride_nb = (long long)(32u * halves);
    ha.svh = (const __half *)svh;
    ha.h = h; ha.inject = inject; ha.part_sq = part_sq;
    ha.kind = 2; ha.M = (int)M; ha.K = (int)K; ha.N = (int)N;
    ha.streams = (int)streams; ha.m0 = 0; ha.m_count = (int)M; ha.nb0 = 0;
    ha.h_row_stride = (int)h_row_stride; ha.h_stream_stride = (int)h_stream_stride;

    if (M >= 512u && prepack_buf != nullptr && need_pre <= prepack_bytes) {
        uint32_t *qb = reinterpret_cast<uint32_t *>(prepack_buf);
        tf::exl3::Exl3W4A8PrepackGroupArgs pga{};
        pga.n_k32 = (int)(K >> 5u);
        pga.count = 1;
        pga.t[0] = (const uint32_t *)t;
        pga.q[0] = qb;
        pga.stride_k[0] = ha.stride_k;
        pga.n_nb[0] = (int)nb_n;
        q4_launch_prepack_nb_group(halves, pga, dim3(K >> 5u, nb_n, 1u), stream);
        ha.T = qb;
        ha.stride_k = 1024;
        ha.stride_nb = (long long)(K >> 5u) * 1024;
        tf_exl3_w4a8_ptw1_dense_hc_wide<<<dim3(pairs, my, 1u), 512u, 0, stream>>>(ha);
        return 1;
    }

    ha.T = (const uint32_t *)t;
    q4_launch_ptw1_dense_hc(halves, ha, dim3(nb_n, my, 1u), stream);
    return 1;
}

void q4_w10_moe_router_prefill(
    const void *x_bf16, const void *router257_w, int w_is_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
) {
    if (M == 0u) return;
    tf::exl3::Exl3Router16Args a{};
    a.x = x_bf16;
    a.rows16 = (const uint16_t *)router257_w;
    a.pick = top_ids;
    a.wts = top_w;
    a.sh_raw = sh_raw;
    a.M = (int)M; a.K = (int)K; a.experts = (int)experts;
    a.top_k = (int)top_k; a.wts_stride = (int)wts_stride;
    const dim3 grid(1u, (M + (uint32_t)tf::exl3::kRtBM - 1u) / (uint32_t)tf::exl3::kRtBM, 1u);
    if (w_is_f16) tf_exl3_router16_f16_1term<<<grid, 256u, 0, stream>>>(a);
    else          tf_exl3_router16_bf16<<<grid, 256u, 0, stream>>>(a);
}

int q4_w10_ptw1_dense_group(
    uint32_t halves, int count,
    const int8_t *const *xqs, const float *const *xscs, const float *const *xsms,
    const void *const *ts, const void *const *svhs,
    void *const *ys, const int *y_kinds, const uint32_t *ns,
    uint32_t M, uint32_t K,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
) {
    if (count < 1 || count > tf::exl3::kW8MaxGroup || M < 128u || (K & 127u) != 0u) return 0;
    if (halves != 4u && halves != 6u && halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;

    uint32_t tot_nb = 0u, tot_pairs = 0u;
    size_t need_pre = 0u;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        const uint32_t nbi = ns[i] >> 7u;
        tot_nb += nbi;
        tot_pairs += (nbi + 1u) >> 1u;
        need_pre += q4_ptw1_align256((size_t)ns[i] * K);
    }

    const uint32_t my = (M + (uint32_t)tf::exl3::kPtwBM - 1u) / (uint32_t)tf::exl3::kPtwBM;
    tf::exl3::Exl3W4A8DenseGroupArgs dga{};
    dga.count = count; dga.M = (int)M; dga.K = (int)K; dga.m0 = 0; dga.m_count = (int)M; dga.nb0 = 0;

    const bool use_2wg = (K <= 512u);
    if (M >= 512u && prepack_buf != nullptr && need_pre <= prepack_bytes) {
        tf::exl3::Exl3W4A8PrepackGroupArgs pga{};
        pga.n_k32 = (int)(K >> 5u);
        pga.count = count;
        size_t off = 0u;
        for (int i = 0; i < count; ++i) {
            uint32_t *qb = reinterpret_cast<uint32_t *>(prepack_buf + off);
            off += q4_ptw1_align256((size_t)ns[i] * K);
            pga.t[i] = (const uint32_t *)ts[i];
            pga.q[i] = qb;
            pga.stride_k[i] = (long long)((ns[i] / 4u) * halves);
            pga.n_nb[i] = (int)(ns[i] >> 7u);
            dga.mats[i] = { xqs[i], xscs[i], xsms[i], qb,
                            1024, (long long)(K >> 5u) * 1024,
                            (const __half *)svhs[i], ys[i], y_kinds[i], (int)ns[i] };
        }
        q4_launch_prepack_nb_group(halves, pga, dim3(K >> 5u, tot_nb, 1u), stream);
        if (use_2wg) {
            if (count == 1) {
                tf::exl3::Exl3W4A8DenseArgs da{};
                da.mat = dga.mats[0]; da.M = (int)M; da.K = (int)K; da.m0 = 0; da.m_count = (int)M; da.nb0 = 0;
                tf_exl3_w4a8_ptw1_dense_nb128<<<dim3(tot_nb, my, 1u), 256u, 0, stream>>>(da);
            } else {
                tf_exl3_w4a8_ptw1_dense_group_nb128<<<dim3(tot_nb, my, 1u), 256u, 0, stream>>>(dga);
            }
        } else if (count == 1) {
            tf::exl3::Exl3W4A8DenseArgs da{};
            da.mat = dga.mats[0]; da.M = (int)M; da.K = (int)K; da.m0 = 0; da.m_count = (int)M; da.nb0 = 0;
            tf_exl3_w4a8_ptw1_dense_wide<<<dim3(tot_pairs, my, 1u), 512u, 0, stream>>>(da);
        } else {
            tf_exl3_w4a8_ptw1_dense_group_wide<<<dim3(tot_pairs, my, 1u), 512u, 0, stream>>>(dga);
        }
        return 1;
    }

    for (int i = 0; i < count; ++i) {
        dga.mats[i] = { xqs[i], xscs[i], xsms[i], (const uint32_t *)ts[i],
                        (long long)((ns[i] / 4u) * halves), (long long)(32u * halves),
                        (const __half *)svhs[i], ys[i], y_kinds[i], (int)ns[i] };
    }
    if (count == 1) {
        tf::exl3::Exl3W4A8DenseArgs da{};
        da.mat = dga.mats[0]; da.M = (int)M; da.K = (int)K; da.m0 = 0; da.m_count = (int)M; da.nb0 = 0;
        q4_launch_ptw1_dense(halves, da, dim3(tot_nb, my, 1u), stream);
    } else {
        q4_launch_ptw1_dense_group(halves, dga, dim3(tot_nb, my, 1u), stream);
    }
    return 1;
}
