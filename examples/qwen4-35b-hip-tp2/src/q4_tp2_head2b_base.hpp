/*
 * q4_tp2_head2b_base.hpp — TP=2 Wave 10 GFX12 2-bit lm_head screen base builders & runners.
 */
#ifndef Q4_TP2_HEAD2B_BASE_HPP
#define Q4_TP2_HEAD2B_BASE_HPP

#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/mm16.hpp"

namespace tf_exl3 {
[[maybe_unused]] constexpr int kScreenMaxK = 4096;
#if TF_DEVICE_WMMA_GFX12
typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* cu32p;
#endif
}  // namespace tf_exl3

#include "exl3/head_screen_draft2b.hpp"

namespace {

__global__ void __launch_bounds__(256)
q4_w10_fill_eye16_k(__half *__restrict__ eye, uint32_t K, uint32_t col_start) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= 16u * K) return;
    const uint32_t r = idx / K;
    const uint32_t c = idx % K;
    eye[idx] = __float2half_rn((c == col_start + r) ? 1.0f : 0.0f);
}

__global__ void __launch_bounds__(32)
q4_w10_rot_in_f16_k(
    const void *__restrict__ x_bf16, const __half *__restrict__ suh,
    __half *__restrict__ xh, uint32_t K, uint32_t rows
) {
    const uint32_t g = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    if (r >= rows || g >= (K >> 7u)) return;
    const long long col = (long long)g * 128 + 4 * lane;
    float v[4], s[4];
    tf_exl3::load4_x(x_bf16, 2, (long long)r * K + col, v);
    tf_exl3::load4_h(suh, col, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    tf_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= tf_exl3::kHadScale;
    tf_exl3::store4_h(xh, (long long)r * K + col, v);
}

__global__ void __launch_bounds__(256)
q4_w10_mm16_norot_k8(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<8, false, 4>(a, (int)blockIdx.x); }
__global__ void __launch_bounds__(256)
q4_w10_mm16_norot_k10(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<10, false, 4>(a, (int)blockIdx.x); }
__global__ void __launch_bounds__(256)
q4_w10_mm16_norot_k12(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<12, false, 4>(a, (int)blockIdx.x); }
__global__ void __launch_bounds__(256)
q4_w10_mm16_norot_k16(const tf_exl3::Exl3MmArgs a) { tf_exl3::mm16_body<16, false, 4>(a, (int)blockIdx.x); }

static inline void q4_launch_mm16_norot(uint32_t k2, const tf_exl3::Exl3MmArgs &a, dim3 grid, hipStream_t s) {
    switch (k2) {
        case 8u:  q4_w10_mm16_norot_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: q4_w10_mm16_norot_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: q4_w10_mm16_norot_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: q4_w10_mm16_norot_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

}  // namespace

void q4_w10_head2b_free(Q4W10Head2b *h) {
    if (h == nullptr) return;
    if (h->codes)  (void)hipFree(h->codes);
    if (h->scales) (void)hipFree(h->scales);
    if (h->bmax)   (void)hipFree(h->bmax);
    if (h->xh)     (void)hipFree(h->xh);
    memset(h, 0, sizeof(*h));
}

int q4_w10_head2b_build(
    const void *trellis, const void *suh, const void *svh,
    uint32_t halves, uint32_t K, uint32_t N, uint32_t max_rows,
    Q4W10Head2b *out, size_t *vram_bytes, hipStream_t stream
) {
    memset(out, 0, sizeof(*out));
    if (trellis == nullptr || suh == nullptr || svh == nullptr) return 0;
    if ((K & 127u) != 0u || (N & 127u) != 0u || K == 0u || K > 4096u || N == 0u) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;

    const size_t codes_b  = (size_t)(K >> 6u) * N * 16u;
    const size_t scales_b = (size_t)(K >> 7u) * N * 2u;
    const size_t bmax_b   = (size_t)8u * (N >> 7u) * sizeof(float);
    const size_t xh_b     = (size_t)max_rows * K * 2u;
    const size_t eye_b    = (size_t)16u * K * 2u;
    const size_t w_b      = (size_t)128u * N * sizeof(float);

    __half *d_eye = nullptr;
    float *d_w = nullptr;
    if (hipMalloc(&out->codes, codes_b) != hipSuccess
        || hipMalloc(&out->scales, scales_b) != hipSuccess
        || hipMalloc(&out->bmax, bmax_b) != hipSuccess
        || hipMalloc(&out->xh, xh_b) != hipSuccess
        || hipMalloc((void **)&d_eye, eye_b) != hipSuccess
        || hipMalloc((void **)&d_w, w_b) != hipSuccess) {
        if (d_eye) (void)hipFree(d_eye);
        if (d_w) (void)hipFree(d_w);
        q4_w10_head2b_free(out);
        return 0;
    }

    const uint32_t nb = N >> 7u;
    const uint32_t G = K >> 7u;
    for (uint32_t g = 0u; g < G; ++g) {
        for (uint32_t r0 = 0u; r0 < 128u; r0 += 16u) {
            q4_w10_fill_eye16_k<<<(16u * K + 255u) / 256u, 256u, 0, stream>>>(d_eye, K, g * 128u + r0);
            tf_exl3::Exl3MmArgs ma{};
            ma.x[0] = d_eye;
            ma.suh[0] = nullptr;
            ma.T[0] = (const uint32_t *)trellis;
            ma.stride_k[0] = (long long)((N / 4u) * halves);
            ma.stride_nb[0] = (long long)(32u * halves);
            ma.svh[0] = (const __half *)svh;
            ma.y[0] = d_w + (size_t)r0 * N;
            ma.N[0] = (int)N;
            ma.nb_prefix[0] = 0;
            ma.nb_prefix[1] = (int)nb;
            ma.x_kind = 1; /* FP16 */
            ma.y_kind = 0; /* FP32 */
            ma.M = 16;
            ma.K = (int)K;
            ma.SK = 1;
            ma.count = 1;
            q4_launch_mm16_norot(halves, ma, dim3(nb, 1u, 1u), stream);
        }
        tf_exl3_head_screen_2b_pack<<<nb, 128u, 0, stream>>>(
            d_w, (tf_exl3::u32x4 *)out->codes, (__half *)out->scales, (int)g, (int)N
        );
    }
    const hipError_t e = hipStreamSynchronize(stream);
    (void)hipFree(d_eye);
    (void)hipFree(d_w);
    if (e != hipSuccess) {
        q4_w10_head2b_free(out);
        return 0;
    }
    out->suh = suh;
    out->K = K;
    out->N = N;
    out->max_rows = max_rows;
    out->ready = 1u;
    if (vram_bytes != nullptr) *vram_bytes += codes_b + scales_b + bmax_b + xh_b;
    return 1;
}

int q4_w10_head2b_run(
    const Q4W10Head2b *h, const void *x_bf16, float *out_f32, uint32_t rows, hipStream_t stream
) {
    if (h == nullptr || !h->ready || rows == 0u || rows > h->max_rows) return 0;
    const uint32_t K = h->K, N = h->N;
    q4_w10_rot_in_f16_k<<<dim3(K >> 7u, rows, 1u), 32u, 0, stream>>>(
        x_bf16, (const __half *)h->suh, (__half *)h->xh, K, rows
    );
    const uint32_t nb = N >> 7u;
    for (uint32_t r0 = 0u; r0 < rows; r0 += 8u) {
        const uint32_t cnt = (rows - r0 < 8u) ? (rows - r0) : 8u;
        tf_exl3::HeadScreen2bArgs a{};
        a.xh = (const __half *)h->xh + (size_t)r0 * K;
        a.codes = (const tf_exl3::u32x4 *)h->codes;
        a.scales = (const __half *)h->scales;
        a.y = out_f32 + (size_t)r0 * N;
        a.bmax = (float *)h->bmax;
        a.y_kind = 0; /* FP32 */
        a.M = (int)cnt;
        a.K = (int)K;
        a.N = (int)N;
        if (cnt == 1u)      tf_exl3_head_screen_2b_m1<<<nb, 128u, 0, stream>>>(a);
        else if (cnt <= 4u) tf_exl3_head_screen_2b_m4<<<nb, 128u, 0, stream>>>(a);
        else                tf_exl3_head_screen_2b_m8<<<nb, 128u, 0, stream>>>(a);
    }
    return 1;
}

#endif /* Q4_TP2_HEAD2B_BASE_HPP */
