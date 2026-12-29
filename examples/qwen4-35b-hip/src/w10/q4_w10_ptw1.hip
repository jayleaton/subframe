/*
 * q4_w10_ptw1.hip — Wave 10 GFX12 256x128 & 256x256 prepacked-B W4A8 dense prefill kernels.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/exl3_w4a8_ptw1_kernels.hpp"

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

static inline void q4_launch_prepack_k(
    uint32_t k2, const uint32_t *t, uint32_t *q, long long tiles, hipStream_t s
) {
    const uint32_t blocks = (uint32_t)((tiles + 7) >> 3);
    switch (k2) {
        case 4u:  tf_exl3_w4a8_prepack_k4<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        case 6u:  tf_exl3_w4a8_prepack_k6<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        case 8u:  tf_exl3_w4a8_prepack_k8<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        case 10u: tf_exl3_w4a8_prepack_k10<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        case 12u: tf_exl3_w4a8_prepack_k12<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        case 16u: tf_exl3_w4a8_prepack_k16<<<blocks, 256u, 0, s>>>(t, q, tiles); break;
        default: break;
    }
}

int q4_w10_ptw1_dense_hc(
    uint32_t halves, const int8_t *xq, const float *xsc, const float *xsm,
    const void *t_ptr, const void *svh_ptr,
    void *h_cur, const void *inj_in, float *part_sq,
    uint32_t M, uint32_t K, uint32_t N,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
) {
    if (M < 512u || (K & 63u) != 0u || (N & 127u) != 0u || prepack_buf == nullptr) return 0;
    if (halves != 4u && halves != 6u && halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    const size_t need_pre = q4_ptw1_align256((size_t)N * K);
    if (need_pre > prepack_bytes) return 0;

    uint32_t *qb = reinterpret_cast<uint32_t *>(prepack_buf);
    const long long tiles = (long long)(K >> 4u) * (long long)(N >> 4u);
    q4_launch_prepack_k(halves, (const uint32_t *)t_ptr, qb, tiles, stream);

    tf::exl3::Exl3W4A8DenseHcArgs ha{};
    ha.xq = xq; ha.x_scale = xsc; ha.x_sum = xsm;
    ha.T = qb;
    ha.stride_k = (long long)((N >> 4u) * 64u);
    ha.stride_nb = 512;
    ha.svh = (const __half *)svh_ptr;
    ha.h = h_cur; ha.inject = inj_in; ha.part_sq = part_sq;
    ha.kind = 2; ha.streams = 4;
    ha.M = (int)M; ha.K = (int)K; ha.N = (int)N;
    ha.m0 = 0; ha.m_count = (int)M; ha.nb0 = 0;
    ha.h_row_stride = (int)(4u * N);
    ha.h_stream_stride = (int)N;
    const uint32_t my = (M + (uint32_t)tf::exl3::kPtwBM - 1u) / (uint32_t)tf::exl3::kPtwBM;
    tf_exl3_w4a8_ptw1_dense_hc_pre<<<dim3(N >> 7u, my, 1u), 256u, 0, stream>>>(ha);
    return 1;
}

int q4_w10_ptw1_dense_group(
    uint32_t halves, int count,
    const int8_t *const *xqs, const float *const *xscs, const float *const *xsms,
    const void *const *ts, const void *const *svhs,
    void *const *ys, const int *y_kinds, const uint32_t *ns,
    uint32_t M, uint32_t K,
    uint8_t *prepack_buf, size_t prepack_bytes, hipStream_t stream
) {
    if (count < 1 || count > tf::exl3::kW8MaxGroup || M < 96u || (K & 127u) != 0u) return 0;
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
                            pga.stride_k[i], (long long)(32u * halves),
                            (const __half *)svhs[i], ys[i], y_kinds[i], (int)ns[i] };
        }
        q4_launch_prepack_nb_group(halves, pga, dim3(K >> 5u, tot_nb, 1u), stream);
        if (count == 1) {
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
