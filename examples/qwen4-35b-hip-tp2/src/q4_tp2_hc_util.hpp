/*
 * q4_tp2_hc_util.hpp — Shared GFX12 FP16/BF16 HC WMMA device helpers (header-only, lossless).
 */
#ifndef Q4_TP2_HC_UTIL_HPP
#define Q4_TP2_HC_UTIL_HPP

#include "exl3/plain.hpp"

namespace q4_tp2_hc {

#if TF_DEVICE_WMMA_GFX12
using hc_bf16x8 = __bf16   __attribute__((ext_vector_type(8)));
using hc_f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using hc_f32x8  = float    __attribute__((ext_vector_type(8)));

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

__device__ __forceinline__ tf_exl3::u32x4 hc_f32x8_to_f16_u4(const float (&v)[8]) {
    tf_exl3::u32x4 po;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 h = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
        po[j] = *reinterpret_cast<const uint32_t *>(&h);
    }
    return po;
}

__device__ __forceinline__ tf_exl3::u32x4 hc_bf16_u4_to_f16_u4(tf_exl3::u32x4 v) {
    tf_exl3::u32x4 po;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float f0 = __uint_as_float((v[j] & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(v[j] & 0xFFFF0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        po[j] = *reinterpret_cast<const uint32_t *>(&h);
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
        return sigmoid(gv) * hc_fuse_from_u16<Kind>(xb);
    };
    float total = 0.f;
    total += term(g0, x0);
    total += term(g1, x1);
    total += term(g2, x2);
    total += term(g3, x3);
    return hc_fuse_to_u16<Kind>(total * 0.25f);
}

__device__ __forceinline__ float4 hc_fuse_add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__device__ __forceinline__ int hc_swiz64_f16(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int hc_swiz256_f16(int r, int u8) { return r * 256 + ((u8 ^ (r & 15)) << 3); }
#endif

} /* namespace q4_tp2_hc */

#endif /* Q4_TP2_HC_UTIL_HPP */
