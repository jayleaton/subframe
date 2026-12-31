/*
 * q4_tp2_p6_pf_qsa_aux.hpp — Pass-6 GFX12 WMMA12 Zero-Extra-LDS 128-bit NT-Store
 * Indexer GEMM (kBQ=64, kBK=64, 16 KiB LDS, 9 waves/SIMD, 0 VGPR spills, 0 RFO reads).
 * Included by q4_tp2_w10_qsa.hip after flashnext/sparse_pair_wmma12.hpp.
 */
#ifndef Q4_TP2_P6_PF_QSA_AUX_HPP
#define Q4_TP2_P6_PF_QSA_AUX_HPP

namespace {

template <bool UseNtStore>
__global__ void __launch_bounds__(256)
q4_tp2_p6_idx_keys_wmma12_bf16_k(
    const void *__restrict__ q, const void *__restrict__ pooled,
    const int *__restrict__ complete, uint16_t *__restrict__ scores,
    long long stride, int rows, int top, int seg_blocks
) {
#if TF_DEVICE_WMMA_GFX12
    using T = FnIdxWmmaTraits<2>;
    using frag_t = typename T::frag_t;
    constexpr int kNQ = 2, kBQ = 64, kHeads = 4, kDims = 128, kBK = 64;

    __shared__ __attribute__((aligned(16))) tf_fn_u32x4 sK[kBK * 16];
    uint16_t (*sOut)[8][64] = reinterpret_cast<uint16_t (*)[8][64]>(sK);

    const int r0 = (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * kBQ;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int l_id = lane & 15, l_hi = lane >> 4;
    auto live_nb = [&](int r) __attribute__((always_inline)) {
        const int nb = r < rows ? complete[r] : 0;
        return nb > top ? nb : 0;
    };

    int mx = 0;
    for (int i = lane; i < kBQ; i += 32) mx = max(mx, live_nb(r0 + i));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor(mx, o, 32));
    const int tile_nb = __builtin_amdgcn_readfirstlane(mx);
    const int seg_lo = static_cast<int>(blockIdx.y) * seg_blocks;
    const int hi = min(tile_nb, seg_lo + seg_blocks);
    if (seg_lo >= hi) return;

    frag_t qf[kNQ][8];
    uint16_t *out_r[kNQ];
    int nb_r[kNQ];
    const int st_r = lane >> 3, st_c8 = (lane & 7) * 8;
#pragma unroll
    for (int t = 0; t < kNQ; ++t) {
        const int rt = r0 + 4 * (wave * kNQ + t);
        const int rq = rt + (l_id >> 2);
        const bool q_live = live_nb(rq) != 0;
        const uint16_t *q16 = static_cast<const uint16_t *>(q)
            + (static_cast<long long>(q_live ? rq : 0) * kHeads + (l_id & 3)) * kDims + 8 * l_hi;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            qf[t][ks] = __builtin_bit_cast(frag_t, q_live ? *fn_gl<tf_fn_u32x4>(q16 + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
        nb_r[t] = live_nb(rt + st_r);
        out_r[t] = (nb_r[t] != 0) ? (scores + static_cast<long long>(rt + st_r) * stride) : nullptr;
    }

    const uint16_t *p16 = static_cast<const uint16_t *>(pooled);
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(kDims));
    const int ld_b = tid >> 4, ld_c = tid & 15;
    auto fetch_k = [&](int b0, tf_fn_u32x4 dst[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int b = b0 + 16 * it + ld_b;
            dst[it] = (b < tile_nb) ? *fn_gl<tf_fn_u32x4>(p16 + static_cast<long long>(b) * kDims + 8 * ld_c)
                                    : tf_fn_u32x4{0, 0, 0, 0};
        }
    };

    tf_fn_u32x4 kbuf[4];
    fetch_k(seg_lo, kbuf);
    for (int b0 = seg_lo; b0 < hi; b0 += kBK) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kk = 16 * it + ld_b;
            sK[kk * 16 + (ld_c ^ (kk & 7))] = kbuf[it];
        }
        fn_lds_sync();
        if (b0 + kBK < hi) fetch_k(b0 + kBK, kbuf);

        uint32_t res_pk[kNQ][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            tf_fn_f32x8 acc[kNQ];
#pragma unroll
            for (int t = 0; t < kNQ; ++t) acc[t] = tf_fn_f32x8{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int dc = 2 * ks + l_hi;
                const frag_t kf = __builtin_bit_cast(frag_t, sK[(16 * kt + l_id) * 16 + (dc ^ (l_id & 7))]);
#pragma unroll
                for (int t = 0; t < kNQ; ++t) acc[t] = T::mma(qf[t][ks], kf, acc[t]);
            }
#pragma unroll
            for (int t = 0; t < kNQ; ++t) {
                const tf_fn_f32x8 a = acc[t];
                const float s0 = (fmaxf(a[0], 0.f) + fmaxf(a[1], 0.f)) + (fmaxf(a[2], 0.f) + fmaxf(a[3], 0.f));
                const float s1 = (fmaxf(a[4], 0.f) + fmaxf(a[5], 0.f)) + (fmaxf(a[6], 0.f) + fmaxf(a[7], 0.f));
                res_pk[t][kt] = static_cast<uint32_t>(fn_idx_fp16_order(s0 * inv_sqrt_d))
                              | (static_cast<uint32_t>(fn_idx_fp16_order(s1 * inv_sqrt_d)) << 16);
            }
        }

        fn_lds_sync();
#pragma unroll
        for (int t = 0; t < kNQ; ++t) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                sOut[wave][4 * t + 2 * l_hi + 0][16 * kt + l_id] = static_cast<uint16_t>(res_pk[t][kt] & 0xffffu);
                sOut[wave][4 * t + 2 * l_hi + 1][16 * kt + l_id] = static_cast<uint16_t>(res_pk[t][kt] >> 16);
            }
        }
        __builtin_amdgcn_wave_barrier();
#pragma unroll
        for (int t = 0; t < kNQ; ++t) {
            uint16_t *dst = out_r[t];
            if (dst != nullptr) {
                const int b = b0 + st_c8;
                if (b + 8 <= nb_r[t]) {
                    const tf_fn_u32x4 v = *reinterpret_cast<const tf_fn_u32x4 *>(&sOut[wave][4 * t + st_r][st_c8]);
                    if constexpr (UseNtStore) __builtin_nontemporal_store(v, reinterpret_cast<tf_fn_u32x4 *>(dst + b));
                    else                      *reinterpret_cast<tf_fn_u32x4 *>(dst + b) = v;
                } else {
                    for (int j = 0; j < 8 && b + j < nb_r[t]; ++j) dst[b + j] = sOut[wave][4 * t + st_r][st_c8 + j];
                }
            }
        }
        if (b0 + kBK < hi) fn_lds_sync();
    }
#else
    (void)q; (void)pooled; (void)complete; (void)scores; (void)stride; (void)rows; (void)top; (void)seg_blocks;
    __builtin_trap();
#endif
}

} /* anonymous namespace */

#endif /* Q4_TP2_P6_PF_QSA_AUX_HPP */
