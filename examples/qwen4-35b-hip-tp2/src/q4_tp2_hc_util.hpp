/*
 * q4_tp2_hc_util.hpp — Shared GFX12 BF16/INT8 HC WMMA device helpers (header-only, zero globals).
 */
#ifndef Q4_TP2_HC_UTIL_HPP
#define Q4_TP2_HC_UTIL_HPP

#include "exl3/plain.hpp"

namespace q4_tp2_hc {

struct HcGatesArgs {
    const void   *x;
    const int8_t *dn_q;
    const float  *dn_sc;
    void         *act;
    void         *inj_out;
    void         *work;
    int           rows;
    int           n_down;
};

#if TF_DEVICE_WMMA_GFX12
using hc_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using hc_f32x8  = float  __attribute__((ext_vector_type(8)));

template <int Kind>
__device__ __forceinline__ float round_k(float v) {
    if constexpr (Kind == 2) return bf16_to_float(float_to_bf16(v));
    return __half2float(__float2half_rn(v));
}

template <int Kind>
__device__ __forceinline__ void hc_fuse_unpack8(tf_exl3::u32x4 v, float (&out)[8]) {
    if constexpr (Kind == 2) tf_exl3::unpack_bf16x8(v, out);
    else tf_exl3::unpack_f16x8(v, out);
}

template <int Kind>
__device__ __forceinline__ tf_exl3::u32x4 hc_fuse_pack8(const float (&v)[8]) {
    tf_exl3::u32x4 po;
    if constexpr (Kind == 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = static_cast<uint32_t>(float_to_bf16(v[2 * j]))
                  | (static_cast<uint32_t>(float_to_bf16(v[2 * j + 1])) << 16);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            po[j] = __builtin_bit_cast(uint32_t, __float22half2_rn(make_float2(v[2 * j], v[2 * j + 1])));
        }
    }
    return po;
}

template <int Kind>
__device__ __forceinline__ float hc_fuse_from_u16(uint16_t b) {
    if constexpr (Kind == 2) return bf16_to_float(b);
    return __half2float(__builtin_bit_cast(__half, b));
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_to_u16(float v) {
    if constexpr (Kind == 2) return float_to_bf16(v);
    return __builtin_bit_cast(uint16_t, __float2half_rn(v));
}

template <int Kind>
__device__ __forceinline__ uint16_t hc_fuse_mix_one(
    float g0, float g1, float g2, float g3, uint16_t x0, uint16_t x1, uint16_t x2, uint16_t x3
) {
    auto term = [](float gv, uint16_t xb) -> float {
        const float g_r = round_k<Kind>(gv);
        const float gate = round_k<Kind>(sigmoid(g_r));
        return round_k<Kind>(gate * hc_fuse_from_u16<Kind>(xb));
    };
    float total = 0.f;
    total += term(g0, x0);
    total += term(g1, x1);
    total += term(g2, x2);
    total += term(g3, x3);
    return hc_fuse_to_u16<Kind>(total * 0.25f);
}

__device__ __forceinline__ hc_bf16x8 hc_i8x8_to_bf16x8(uint2 w) {
    uint32_t out[4];
    const uint32_t words[2] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u};
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const hc_bf16x8 *>(out);
}

__device__ __forceinline__ int hc_swiz64(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }

__device__ __forceinline__ float q4_hc_dot_i8x16_bf16(
    tf_exl3::u32x4 w, tf_exl3::u32x4 x_lo, tf_exl3::u32x4 x_hi
) {
    float x[8];
    auto d4 = [](uint32_t ww, float a, float b, float c, float d) -> float {
        return fmaf((float)(int8_t)(ww & 0xFFu), a,
               fmaf((float)(int8_t)((ww >> 8u) & 0xFFu), b,
               fmaf((float)(int8_t)((ww >> 16u) & 0xFFu), c,
                    (float)(int8_t)(ww >> 24u) * d)));
    };
    hc_fuse_unpack8<2>(x_lo, x);
    float s = d4(w[0], x[0], x[1], x[2], x[3]) + d4(w[1], x[4], x[5], x[6], x[7]);
    hc_fuse_unpack8<2>(x_hi, x);
    s += d4(w[2], x[0], x[1], x[2], x[3]) + d4(w[3], x[4], x[5], x[6], x[7]);
    return s;
}

/* Post-Phase-3 inj_out epilogue (all 64 WGs -> 16 WGs/c, 0 barriers, 0 atomics, L2-hot x_out). */
__device__ __forceinline__ void q4_hc_epilogue_inj_out(
    const void *x_out, const int8_t *dn_q, const float *dn_sc, void *inj_out,
    float *sm_sq, int wg_id, int tid, int wave, int lane, int R, int n_down
) {
    using namespace tf_exl3;
    constexpr int STREAMS = 4, LOW = 256, K = 8192, N_KB = 64;
    if (n_down <= LOW || inj_out == nullptr) return;
    const int c = wg_id & 3;
    const int rg = wg_id >> 2; /* 0..15 across all 64 WGs -> 1 iter for R<=16, 2 for 32, 4 for 64 */
    if (rg >= R || (LOW + c) >= n_down) return;
    __syncthreads();
    const int k0 = tid * 32;
    const int8_t *wp = dn_q + (long long)(LOW + c) * K + k0;
    const u32x4 w0 = *gl(reinterpret_cast<const u32x4 *>(wp));
    const u32x4 w1 = *gl(reinterpret_cast<const u32x4 *>(wp + 16));
    const float sc = dn_sc[(long long)(LOW + c) * N_KB + (tid >> 2)];
    for (int r = rg; r < R; r += 16) {
        const uint16_t *xp = static_cast<const uint16_t *>(x_out) + (long long)r * K + k0;
        const u32x4 x0 = *gl(reinterpret_cast<const u32x4 *>(xp));
        const u32x4 x1 = *gl(reinterpret_cast<const u32x4 *>(xp + 8));
        const u32x4 x2 = *gl(reinterpret_cast<const u32x4 *>(xp + 16));
        const u32x4 x3 = *gl(reinterpret_cast<const u32x4 *>(xp + 24));
        float acc = (q4_hc_dot_i8x16_bf16(w0, x0, x1) + q4_hc_dot_i8x16_bf16(w1, x2, x3)) * sc;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
        if (lane == 0) sm_sq[wave] = acc;
        __syncthreads();
        if (tid == 0) {
            const float sum = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3])
                            + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
            const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
            static_cast<uint16_t *>(inj_out)[(long long)r * STREAMS + c] =
                float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
        }
        if (r + 16 < R) __syncthreads();
    }
}
#endif

} /* namespace q4_tp2_hc */

#endif /* Q4_TP2_HC_UTIL_HPP */
