// Trailing lm_head argmax and B1 baseline entrypoints included at the end of muse_glimmer_w4a4.cu.
#pragma once

// Fused Pair2/persistent/cluster lm_head + softcap + argmax (bit-exact to Pair2 + argmaxSoftcap) and tile merge.
#define TF_MG4_LM_ARGMAX(name, fn, G, B, CL_ATTR)                                                                    \
    extern "C" __global__ void CL_ATTR __launch_bounds__(tf_mg4::G::THREADS, B)                                      \
        name(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, const float* __restrict__ inv,       \
             const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws, float alpha, float cap,                 \
             tf_mg4::TilePick* __restrict__ tp, int M, int N, int K, int n_chunks) {                                 \
        fn(codes, xs, inv, w, ws, alpha, cap, tp, M, N, K, n_chunks);                                                \
    }
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc, tf_mg4::gemm2_argmax_sc, Pair2, 2, )
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d64, (tf_mg4::gemm2_argmax_sc_d64<false, false>), Geo64SwiKs2, 1, )
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d64_cl, (tf_mg4::gemm2_argmax_sc_d64<false, true>), Geo64SwiKs2, 1, __cluster_dims__(2, 1, 1))
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_d96, tf_mg4::gemm2_argmax_sc_d96_cl, Geo96Swi, 1, __cluster_dims__(2, 1, 1))
TF_MG4_LM_ARGMAX(tf_mg4_gemm2_argmax_sc_p2_cl, tf_mg4::gemm2_argmax_sc_p2_cl, Pair2Ks2Keep, 1, __cluster_dims__(2, 1, 1))

extern "C" __global__ void __launch_bounds__(256)
    tf_mg4_argmax_merge(const tf_mg4::TilePick* __restrict__ tp, uint32_t* __restrict__ picks, int n_tiles) {
    tf_mg4::argmax_merge(tp, picks, n_tiles);
}

// The gate-3 baselines: the same GEMMs with B fragments by frag_b1; the contract wants every output byte equal.
#define TF_MG4_B1(name, G, OUT, B)                                                              \
    extern "C" __global__ void __launch_bounds__(tf_mg4::G::THREADS, B) name(TF_MG4_ARGS) { \
        tf_mg4::gemm<tf_mg4::G, tf_mg4::OUT, true>(TF_MG4_PASS);                                \
    }
TF_MG4_B1(tf_mg4_gemm_b1, Wide, BF16, 1)
TF_MG4_B1(tf_mg4_gemm_narrow_b1, Narrow, BF16, 1)
TF_MG4_B1(tf_mg4_gemm_swiglu_b1, Wide, SWIGLU, 1)
TF_MG4_B1(tf_mg4_gemm2_b1, Pair2Snake, BF16, 2)
TF_MG4_B1(tf_mg4_gemm2_narrow_b1, Narrow2, BF16, 1)
TF_MG4_B1(tf_mg4_gemm2_swiglu_b1, Pair2Snake, SWIGLU, 2)
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2)
    tf_mg4_gemm2_swiglu_amax_b1(TF_MG4_ARGS, uint32_t* __restrict__ row_amax) {
    tf_mg4::gemm<tf_mg4::Pair2Snake, tf_mg4::SWIGLU, true, true>(TF_MG4_PASS, row_amax);
}
extern "C" __global__ void __launch_bounds__(tf_mg4::Pair2Snake::THREADS, 2) tf_mg4_gemm2_swiglu_q2_b1(TF_MG4_Q2_ARGS) {
    tf_mg4::gemm_pair2_swiglu_q2<tf_mg4::Pair2Snake, true>(TF_MG4_Q2_PASS);
}
