/*
 * q4_w10_dense.hip — Wave 10 GFX12 small-M (M=1..16) native EXL3 WMMA dense projections.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/mm16.hpp"

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k12_w4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm16_body<12, true, 4>(a, (int)blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_mm16_rot_k16_w4(const tf_exl3::Exl3MmArgs a) {
    tf_exl3::mm16_body<16, true, 4>(a, (int)blockIdx.x);
}

int q4_w10_mm16_dense(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, int y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || M > 16u || count < 1 || count > 4 || (K & 127u) != 0u) return 0;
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

    /* Pick R9700 optimal split-K: 4 for K>=4096, 2 for K>=2048 when tot_nb <= 128, else 1. */
    uint32_t sk = 1u;
    if (tot_nb <= 128u) {
        if (K >= 4096u && (K % 512u) == 0u) sk = 4u;
        else if (K >= 2048u && (K % 256u) == 0u) sk = 2u;
    }
    while (sk > 1u) {
        const size_t z_bytes = (size_t)sk * M * tot_nb * 128u * sizeof(float);
        if (z_bytes <= sc->arena_bytes && ((K / sk) & 63u) == 0u && (K / sk) >= 128u) break;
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
    if (halves == 12u) {
        tf_exl3_mm16_rot_k12_w4<<<grid, 256u, 0, stream>>>(a);
    } else {
        tf_exl3_mm16_rot_k16_w4<<<grid, 256u, 0, stream>>>(a);
    }
    return 1;
}
