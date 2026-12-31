// Sliding-window FP8 E4M3 WHT-128 prefill GQA entrypoints included from muse_glimmer_kv8.cu.
#pragma once

// Pack bf16 sliding-window ring K/V into contiguous FP8 E4M3 WHT tiles + pre-regrouped VT + V-NaN masks (sm_89+).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_wattn_prep_kv_fp8(const __nv_bfloat16* __restrict__ kr, const __nv_bfloat16* __restrict__ vr,
                        uint8_t* __restrict__ kv_buf, int k0, int k_min, int k_end, int n_tiles, int HK, int ring) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    tf_mg_kv8::prep_wattn_kv_fp8_body(kr, vr, kv_buf, k0, k_min, k_end, n_tiles, HK, ring);
#else
    (void)kr;
    (void)vr;
    (void)kv_buf;
    (void)k0;
    (void)k_min;
    (void)k_end;
    (void)n_tiles;
    (void)HK;
    (void)ring;
    __trap();
#endif
}

// 3-CTA/SM sliding-window FP8 E4M3 WHT-128 prefill GQA attention (sm_89+).
extern "C" __global__ void __launch_bounds__(128, 3)
tf_mg_wattn_gqa_128_fp8_wht(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kv_buf,
                            __nv_bfloat16* __restrict__ out, int p0, int W, int H, int HK, int G, float scale, int win,
                            int k0_base, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    tf_mg_kv8::wattn_rows_fp8_wht<false>(q, kv_buf, out, p0, W, H, HK, G, scale, win, k0_base, n_tiles);
#else
    (void)q;
    (void)kv_buf;
    (void)out;
    (void)p0;
    (void)W;
    (void)H;
    (void)HK;
    (void)G;
    (void)scale;
    (void)win;
    (void)k0_base;
    (void)n_tiles;
    __trap();
#endif
}

// 3-CTA/SM sliding-window FP8 E4M3 WHT-128 prefill GQA attention with fused sigmoid output gate (sm_89+).
extern "C" __global__ void __launch_bounds__(128, 3)
tf_mg_wattn_gqa_128_fp8_wht_gate(const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ kv_buf,
                                 const __nv_bfloat16* __restrict__ gate, int gate_ld, __nv_bfloat16* __restrict__ out,
                                 int p0, int W, int H, int HK, int G, float scale, int win, int k0_base, int n_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    tf_mg_kv8::wattn_rows_fp8_wht<true>(q, kv_buf, out, p0, W, H, HK, G, scale, win, k0_base, n_tiles, gate, gate_ld);
#else
    (void)q;
    (void)kv_buf;
    (void)gate;
    (void)gate_ld;
    (void)out;
    (void)p0;
    (void)W;
    (void)H;
    (void)HK;
    (void)G;
    (void)scale;
    (void)win;
    (void)k0_base;
    (void)n_tiles;
    __trap();
#endif
}
