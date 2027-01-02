/*
 * q4_w10_dense.hip — Wave 10 GFX12 small/mid-M (M=1..64) native EXL3 WMMA dense projections.
 *   - M <= 16 & narrow (tot_nb <= 128): fused-rot mm16_body (1 launch).
 *   - M = 17..64 OR wide (tot_nb > 128, e.g. lm_head): pre-rotated FP16 mm_pr_body<K2, MT=1/2/4>
 *     (1x FWHT128 into L2-resident xh, 4 KiB LDS, ZERO K-loop barriers, 1x weight read across all rows).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/mm_pr_prefill.hpp"

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k12_w4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm16_body<12, true, 4>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k16_w4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm16_body<16, true, 4>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_rot_f16_group(const tf_exl3::Exl3PrRotArgs a) {
    tf_exl3::mm_rot_f16_group_body(a);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt1(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 1>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt1(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 1>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt2(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 2>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt2(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 2>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k12_mt4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 4>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_k16_mt4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 4>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k12_mt1(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 1, true>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k16_mt1(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 1, true>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k12_mt2(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 2, true>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k16_mt2(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 2, true>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k12_mt4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<12, 4, true>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_blk_k16_mt4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm_pr_body<16, 4, true>(a, (int)blockIdx.x);
}

int q4_w10_mm16_dense(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, int y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || M > 64u || count < 1 || count > 4 || (K & 127u) != 0u) return 0;
    if (halves != 12u && halves != 16u) return 0;
    if (sc == nullptr || sc->arena == nullptr || sc->exl3_flags == nullptr) return 0;

    tf_exl3::Exl3MmArgs a{};
    a.nb_prefix[0] = 0;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        a.x[i] = x_bf16;
        a.suh[i] = (const __half *)suh_ptrs[i];
        a.T[i] = (const uint32_t *)t_ptrs[i];
        a.stride_k[i] = (long long)((ns[i] / 4u) * halves);
        a.stride_nb[i] = (long long)(32u * halves);
        a.svh[i] = (const __half *)svh_ptrs[i];
        a.y[i] = y_ptrs[i];
        a.N[i] = (int)ns[i];
        a.nb_prefix[i + 1] = a.nb_prefix[i] + (int)(ns[i] >> 7u);
    }
    const uint32_t tot_nb = (uint32_t)a.nb_prefix[count];
    if (tot_nb == 0u || tot_nb > 16384u) return 0;

    const bool use_pr = (M >= 17u) || (tot_nb > 128u);
    const size_t xh_one = ((size_t)M * K * sizeof(uint16_t) + 255u) & ~size_t(255u);
    const size_t rot_bytes = use_pr ? (xh_one * (size_t)count) : 0u;
    if (rot_bytes > sc->arena_bytes) return 0;
    const size_t z_avail = sc->arena_bytes - rot_bytes;

    /* Pick R9700 optimal split-K to saturate all 64 CUs (>= 2 WGs/CU on narrow TP=1 & TP=2 projections). */
    uint32_t sk = 1u;
    if (tot_nb <= 32u && K >= 2048u && (K % 1024u) == 0u) {
        sk = 8u;
    } else if (tot_nb <= 64u && K >= 2048u && (K % 512u) == 0u) {
        sk = 4u;
    } else if (tot_nb <= 128u) {
        if (K >= 4096u && (K % 512u) == 0u) sk = 4u;
        else if (K >= 2048u && (K % 256u) == 0u) sk = 2u;
    }
    const uint32_t kslice_mask = use_pr ? 127u : 63u;
    while (sk > 1u) {
        const size_t z_bytes = (size_t)sk * M * tot_nb * 128u * sizeof(float);
        if (z_bytes <= z_avail && ((K / sk) & kslice_mask) == 0u && (K / sk) >= 128u) break;
        sk >>= 1u;
    }

    a.z = (float *)sc->arena;
    a.flags = sc->exl3_flags;
    a.x_kind = 2; /* BF16 */
    a.y_kind = y_is_f32 ? 0 : 2;
    a.M = (int)M;
    a.K = (int)K;
    a.SK = (int)sk;
    a.count = count;

    dim3 grid(tot_nb, sk, 1u);
    if (!use_pr) {
        if (halves == 12u) tf_exl3_mm16_rot_k12_w4<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm16_rot_k16_w4<<<grid, 256u, 0, stream>>>(a);
        return 1;
    }

    uint8_t *xh_base = (uint8_t *)sc->arena + z_avail;
    tf_exl3::Exl3PrRotArgs ra{};
    ra.x = x_bf16;
    ra.count = count;
    ra.x_kind = 2;
    ra.M = (int)M;
    ra.K = (int)K;
    for (int i = 0; i < count; ++i) {
        ra.suh[i] = (const __half *)suh_ptrs[i];
        ra.xh[i] = (__half *)(xh_base + (size_t)i * xh_one);
        a.x[i] = ra.xh[i];
    }
    tf_exl3_mm_rot_f16_group<<<dim3(K >> 7u, (M + 7u) >> 3u, (uint32_t)count), 256u, 0, stream>>>(ra);

    if (M <= 16u) {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt1<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt1<<<grid, 256u, 0, stream>>>(a);
    } else if (M <= 32u) {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt2<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt2<<<grid, 256u, 0, stream>>>(a);
    } else {
        if (halves == 12u) tf_exl3_mm_pr_k12_mt4<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_k16_mt4<<<grid, 256u, 0, stream>>>(a);
    }
    return 1;
}

int q4_w10_mm_pr_logits(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, float **out_bmax, uint32_t **out_bidx, double **out_bsum,
    int want_lse, int skip_y_store,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || M > 64u || (K & 127u) != 0u || (N & 127u) != 0u) return 0;
    if (halves != 12u && halves != 16u) return 0;
    if (sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t nb = N >> 7u;
    if (nb == 0u || nb > 2048u) return 0;

    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t xh_b = al256((size_t)M * K * sizeof(uint16_t));
    const size_t bm_b = al256((size_t)M * nb * sizeof(float));
    const size_t bi_b = al256((size_t)M * nb * sizeof(uint32_t));
    const size_t bs_b = want_lse ? al256((size_t)M * nb * sizeof(double)) : 0u;
    if (xh_b + bm_b + bi_b + bs_b > sc->arena_bytes) return 0;

    uint8_t *base = sc->arena;
    __half *xh = (__half *)base;
    float *bmax = (float *)(base + xh_b);
    uint32_t *bidx = (uint32_t *)(base + xh_b + bm_b);
    double *bsum = want_lse ? (double *)(base + xh_b + bm_b + bi_b) : nullptr;

    tf_exl3::Exl3PrRotArgs ra{};
    ra.x = x_bf16;
    ra.suh[0] = (const __half *)suh_ptr;
    ra.xh[0] = xh;
    ra.count = 1;
    ra.x_kind = 2;
    ra.M = (int)M;
    ra.K = (int)K;
    tf_exl3_mm_rot_f16_group<<<dim3(K >> 7u, (M + 7u) >> 3u, 1u), 256u, 0, stream>>>(ra);

    tf_exl3::Exl3MmArgs a{};
    a.x[0] = xh;
    a.suh[0] = (const __half *)suh_ptr;
    a.T[0] = (const uint32_t *)t_ptr;
    a.stride_k[0] = (long long)((N / 4u) * halves);
    a.stride_nb[0] = (long long)(32u * halves);
    a.svh[0] = (const __half *)svh_ptr;
    a.y[0] = y_f32;
    a.bmax_out = bmax;
    a.bidx_out = bidx;
    a.bsum_out = bsum;
    a.skip_y_store = skip_y_store;
    a.N[0] = (int)N;
    a.nb_prefix[0] = 0;
    a.nb_prefix[1] = (int)nb;
    a.x_kind = 2;
    a.y_kind = 0;
    a.M = (int)M;
    a.K = (int)K;
    a.SK = 1;
    a.count = 1;

    dim3 grid(nb, 1u, 1u);
    if (M <= 16u) {
        if (halves == 12u) tf_exl3_mm_pr_blk_k12_mt1<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_blk_k16_mt1<<<grid, 256u, 0, stream>>>(a);
    } else if (M <= 32u) {
        if (halves == 12u) tf_exl3_mm_pr_blk_k12_mt2<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_blk_k16_mt2<<<grid, 256u, 0, stream>>>(a);
    } else {
        if (halves == 12u) tf_exl3_mm_pr_blk_k12_mt4<<<grid, 256u, 0, stream>>>(a);
        else               tf_exl3_mm_pr_blk_k16_mt4<<<grid, 256u, 0, stream>>>(a);
    }
    *out_bmax = bmax;
    *out_bidx = bidx;
    *out_bsum = bsum;
    return 1;
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_k8(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<8, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_k10(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<10, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_k12(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<12, false>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_k16(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<16, false>(a); }

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_hc_k8(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<8, true>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_hc_k10(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<10, true>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_hc_k12(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<12, true>(a); }
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm_pr_prefill_hc_k16(const tf_exl3::Exl3PrefillArgs a) { tf_exl3::mm_pr_prefill_body<16, true>(a); }

static inline void q4_launch_mm_pr_prefill_k(
    uint32_t halves, int hc_fuse, dim3 grid, const tf_exl3::Exl3PrefillArgs &a, hipStream_t stream
) {
    if (hc_fuse) {
        if (halves == 8u)       tf_exl3_mm_pr_prefill_hc_k8<<<grid, 256u, 0, stream>>>(a);
        else if (halves == 10u) tf_exl3_mm_pr_prefill_hc_k10<<<grid, 256u, 0, stream>>>(a);
        else if (halves == 12u) tf_exl3_mm_pr_prefill_hc_k12<<<grid, 256u, 0, stream>>>(a);
        else                    tf_exl3_mm_pr_prefill_hc_k16<<<grid, 256u, 0, stream>>>(a);
    } else {
        if (halves == 8u)       tf_exl3_mm_pr_prefill_k8<<<grid, 256u, 0, stream>>>(a);
        else if (halves == 10u) tf_exl3_mm_pr_prefill_k10<<<grid, 256u, 0, stream>>>(a);
        else if (halves == 12u) tf_exl3_mm_pr_prefill_k12<<<grid, 256u, 0, stream>>>(a);
        else                    tf_exl3_mm_pr_prefill_k16<<<grid, 256u, 0, stream>>>(a);
    }
}

int q4_w10_mm_pr_prefill_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    uint8_t *scratch_ptr, size_t scratch_bytes, hipStream_t stream
) {
    if (M == 0u || count < 1 || count > 4 || (K & 127u) != 0u || scratch_ptr == nullptr) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    uint32_t tot_nb = 0u;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        tot_nb += ns[i] >> 7u;
    }
    if (tot_nb == 0u) return 0;

    const size_t per_row = (size_t)count * K * sizeof(uint16_t);
    uint32_t max_chunk = (uint32_t)(scratch_bytes / (per_row + 256u));
    if (max_chunk > M) max_chunk = M;
    if (max_chunk > 64u) max_chunk &= ~63u;
    if (max_chunk == 0u) return 0;

    for (uint32_t m0 = 0u; m0 < M; m0 += max_chunk) {
        const uint32_t Mc = (M - m0 < max_chunk) ? (M - m0) : max_chunk;
        const size_t xh_one = ((size_t)Mc * K * sizeof(uint16_t) + 255u) & ~size_t(255u);
        if (xh_one * (size_t)count > scratch_bytes) return 0;

        tf_exl3::Exl3PrRotArgs ra{};
        ra.x = static_cast<const uint16_t *>(x_bf16) + (size_t)m0 * K;
        ra.count = count;
        ra.x_kind = 2;
        ra.M = (int)Mc;
        ra.K = (int)K;

        tf_exl3::Exl3PrefillArgs a{};
        a.nb_prefix[0] = 0;
        a.M = (int)Mc;
        a.K = (int)K;
        a.count = count;
        for (int i = 0; i < count; ++i) {
            ra.suh[i] = static_cast<const __half *>(suh_ptrs[i]);
            ra.xh[i] = reinterpret_cast<__half *>(scratch_ptr + (size_t)i * xh_one);
            a.xh[i] = ra.xh[i];
            a.T[i] = static_cast<const uint32_t *>(t_ptrs[i]);
            a.stride_k[i] = (long long)((ns[i] / 4u) * halves);
            a.stride_nb[i] = (long long)(32u * halves);
            a.svh[i] = static_cast<const __half *>(svh_ptrs[i]);
            a.y_kind[i] = y_is_f32[i] ? 0 : 2;
            a.y[i] = y_is_f32[i]
                ? (void *)(static_cast<float *>(y_ptrs[i]) + (size_t)m0 * ns[i])
                : (void *)(static_cast<uint16_t *>(y_ptrs[i]) + (size_t)m0 * ns[i]);
            a.N[i] = (int)ns[i];
            a.nb_prefix[i + 1] = a.nb_prefix[i] + (int)(ns[i] >> 7u);
        }
        tf_exl3_mm_rot_f16_group<<<dim3(K >> 7u, (Mc + 7u) >> 3u, (uint32_t)count), 256u, 0, stream>>>(ra);
        q4_launch_mm_pr_prefill_k(halves, 0, dim3(tot_nb, (Mc + 63u) >> 6u, 1u), a, stream);
    }
    return 1;
}

int q4_w10_mm_pr_prefill_hc(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || (K & 127u) != 0u || (N & 127u) != 0u || sc == nullptr || sc->arena == nullptr) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    const uint32_t nb = N >> 7u;
    if (nb == 0u) return 0;

    const size_t per_row = (size_t)K * sizeof(uint16_t);
    uint32_t max_chunk = (uint32_t)(sc->arena_bytes / (per_row + 256u));
    if (max_chunk > M) max_chunk = M;
    if (max_chunk > 64u) max_chunk &= ~63u;
    if (max_chunk == 0u) return 0;

    for (uint32_t m0 = 0u; m0 < M; m0 += max_chunk) {
        const uint32_t Mc = (M - m0 < max_chunk) ? (M - m0) : max_chunk;
        tf_exl3::Exl3PrRotArgs ra{};
        ra.x = static_cast<const uint16_t *>(x_bf16) + (size_t)m0 * K;
        ra.suh[0] = static_cast<const __half *>(suh_ptr);
        ra.xh[0] = reinterpret_cast<__half *>(sc->arena);
        ra.count = 1;
        ra.x_kind = 2;
        ra.M = (int)Mc;
        ra.K = (int)K;
        tf_exl3_mm_rot_f16_group<<<dim3(K >> 7u, (Mc + 7u) >> 3u, 1u), 256u, 0, stream>>>(ra);

        tf_exl3::Exl3PrefillArgs a{};
        a.xh[0] = ra.xh[0];
        a.T[0] = static_cast<const uint32_t *>(t_ptr);
        a.stride_k[0] = (long long)((N / 4u) * halves);
        a.stride_nb[0] = (long long)(32u * halves);
        a.svh[0] = static_cast<const __half *>(svh_ptr);
        a.N[0] = (int)N;
        a.nb_prefix[0] = 0;
        a.nb_prefix[1] = (int)nb;
        a.M = (int)Mc;
        a.K = (int)K;
        a.count = 1;
        a.hc_h = static_cast<uint16_t *>(hc_h);
        a.hc_inj = static_cast<const uint16_t *>(hc_inj);
        a.hc_part_sq = hc_part_sq;
        a.hc_row_off = (int)m0;
        a.hc_h_rs = (int)h_row_stride;
        a.hc_h_ss = (long long)h_stream_stride;
        q4_launch_mm_pr_prefill_k(halves, 1, dim3(nb, (Mc + 63u) >> 6u, 1u), a, stream);
    }
    return 1;
}
