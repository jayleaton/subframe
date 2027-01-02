/*
 * q4_hip_sh_w128.hpp — Non-destructive W128 Shared Expert Prefill (256x256 iu8 WMMA)
 * and Barrier-Free Fused SwiGLU + Per-Row INT8 Quantizer for RDNA4 (gfx1201).
 */
#ifndef Q4_HIP_SH_W128_HPP
#define Q4_HIP_SH_W128_HPP

#include "q4_hip_tiled_i8_w128_prefill.hpp"
#include <vector>

static inline SfStatus q4_build_tiled_i8_w128_copy(
    const Q4DevProj *src, Q4DevProj *dst, float **d_wtmp_cache, size_t *d_wtmp_cap,
    size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap,
    std::vector<void *> *defer_free = nullptr
) {
    memset(dst, 0, sizeof(*dst));
    if (src == nullptr || src->kind != Q4_PROJ_EXL3 || src->k_bits != 8u
        || (src->N & 127u) != 0u || (src->K & 127u) != 0u) {
        return SF_OK;
    }
    const uint32_t nkb = src->K >> 7u;
    const uint32_t chunk_n = (src->N < 4096u) ? src->N : 4096u;
    const size_t need = (size_t)chunk_n * src->K;
    if (*d_wtmp_cap < need) {
        if (*d_wtmp_cache != nullptr) {
            if (defer_free != nullptr) defer_free->push_back(*d_wtmp_cache);
            else (void)hipFree(*d_wtmp_cache);
        }
        Q4_HIP_CK(hipMalloc((void **)d_wtmp_cache, need * sizeof(float)), err, err_cap);
        *d_wtmp_cap = need;
    }
    void *nw = nullptr, *ns = nullptr;
    const size_t w_bytes = (size_t)src->N * src->K;
    const size_t s_bytes = (size_t)src->N * 2u;
    Q4_HIP_CK(hipMalloc(&nw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ns, s_bytes), err, err_cap);
    for (uint32_t n_base = 0u; n_base < src->N; n_base += chunk_n) {
        const uint32_t cur_n = ((src->N - n_base) < chunk_n) ? (src->N - n_base) : chunk_n;
        q4_exl3_k8_fwht_k_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            (const uint32_t *)src->w, (const uint16_t *)src->suh, *d_wtmp_cache, n_base, src->N, src->K
        );
        q4_fwht_n_inplace_kernel<<<dim3(cur_n >> 7u, src->K >> 5u), 128, 0, stream>>>(
            *d_wtmp_cache, (const uint16_t *)src->svh, n_base, src->K
        );
        q4_row_amax_f32_to_f16_kernel<<<cur_n, 256, 0, stream>>>(
            *d_wtmp_cache, (uint16_t *)ns, n_base, src->K
        );
        q4_pack_f32_to_tiled_i8_w128_kernel<<<dim3(cur_n >> 4u, nkb), 128, 0, stream>>>(
            *d_wtmp_cache, (uint4 *)nw, (const uint16_t *)ns, n_base, src->K
        );
    }
    if (total_bytes != nullptr) *total_bytes += w_bytes + s_bytes;
    dst->kind = Q4_PROJ_INT8_W128_TILED;
    dst->K = src->K;
    dst->N = src->N;
    dst->w = nw;
    dst->suh = ns;
    return SF_OK;
}

static __device__ __forceinline__ void q4_sh_swiglu8(uint4 g, uint4 u, float (&out)[8], float &amax) {
    const float gv[8] = {
        __uint_as_float(g.x << 16u), __uint_as_float(g.x & 0xFFFF0000u),
        __uint_as_float(g.y << 16u), __uint_as_float(g.y & 0xFFFF0000u),
        __uint_as_float(g.z << 16u), __uint_as_float(g.z & 0xFFFF0000u),
        __uint_as_float(g.w << 16u), __uint_as_float(g.w & 0xFFFF0000u)
    };
    const float uv[8] = {
        __uint_as_float(u.x << 16u), __uint_as_float(u.x & 0xFFFF0000u),
        __uint_as_float(u.y << 16u), __uint_as_float(u.y & 0xFFFF0000u),
        __uint_as_float(u.z << 16u), __uint_as_float(u.z & 0xFFFF0000u),
        __uint_as_float(u.w << 16u), __uint_as_float(u.w & 0xFFFF0000u)
    };
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float y = q4_round_bf16(q4_round_bf16(q4_silu(gv[j])) * uv[j]);
        out[j] = y;
        amax = fmaxf(amax, fabsf(y));
    }
}

/* Barrier-free wave-per-row fused SwiGLU(gate, up) -> row-major INT8 quantizer for K = 256*ITERS. */
template <int ITERS>
__global__ void __launch_bounds__(128) q4_swiglu_quant_i8_perrow_w32_kernel(
    const uint16_t *__restrict__ g_bf16,
    const uint16_t *__restrict__ u_bf16,
    int8_t         *__restrict__ x_q,
    float          *__restrict__ x_sc,
    uint32_t        M
) {
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u, r = blockIdx.x * 4u + wave;
    if (r >= M) return;
    constexpr uint32_t K = (uint32_t)ITERS * 256u;
    const uint16_t *gr = g_bf16 + (size_t)r * K;
    const uint16_t *ur = u_bf16 + (size_t)r * K;
    int8_t *qr = x_q + (size_t)r * K;
    float y[ITERS][8];
    float amax = 0.0f;
#pragma unroll
    for (int g = 0; g < ITERS; ++g) {
        const size_t off = (size_t)((uint32_t)g * 32u + lane) * 8u;
        q4_sh_swiglu8(*reinterpret_cast<const uint4 *>(gr + off),
                      *reinterpret_cast<const uint4 *>(ur + off), y[g], amax);
    }
    amax = q4_wave_max(amax);
    if (lane == 0u) x_sc[r] = amax * (1.0f / 127.0f);
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
#pragma unroll
    for (int g = 0; g < ITERS; ++g) {
        const size_t off = (size_t)((uint32_t)g * 32u + lane) * 8u;
        *reinterpret_cast<uint2 *>(qr + off) = make_uint2(
            q4_p128_pack4(y[g][0], y[g][1], y[g][2], y[g][3], inv),
            q4_p128_pack4(y[g][4], y[g][5], y[g][6], y[g][7], inv));
    }
}

__global__ void __launch_bounds__(256) q4_swiglu_quant_i8_perrow_kernel(
    const uint16_t *__restrict__ g_bf16,
    const uint16_t *__restrict__ u_bf16,
    int8_t         *__restrict__ x_q,
    float          *__restrict__ x_sc,
    uint32_t        K
) {
    const uint32_t r = blockIdx.x, tid = threadIdx.x, n8 = K >> 3u;
    const uint16_t *gr = g_bf16 + (size_t)r * K;
    const uint16_t *ur = u_bf16 + (size_t)r * K;
    int8_t *qr = x_q + (size_t)r * K;
    float amax = 0.0f;
    for (uint32_t i = tid; i < n8; i += 256u) {
        float y[8];
        q4_sh_swiglu8(*reinterpret_cast<const uint4 *>(gr + (size_t)i * 8u),
                      *reinterpret_cast<const uint4 *>(ur + (size_t)i * 8u), y, amax);
    }
    amax = q4_wave_max(amax);
    __shared__ float sm[8];
    if ((tid & 31u) == 0u) sm[tid >> 5u] = amax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        sm[0] = m; x_sc[r] = m * (1.0f / 127.0f);
    }
    __syncthreads();
    const float inv = (sm[0] > 1e-12f) ? (127.0f / sm[0]) : 0.0f;
    for (uint32_t i = tid; i < n8; i += 256u) {
        float y[8], dummy = 0.0f;
        q4_sh_swiglu8(*reinterpret_cast<const uint4 *>(gr + (size_t)i * 8u),
                      *reinterpret_cast<const uint4 *>(ur + (size_t)i * 8u), y, dummy);
        *reinterpret_cast<uint2 *>(qr + (size_t)i * 8u) = make_uint2(
            q4_p128_pack4(y[0], y[1], y[2], y[3], inv),
            q4_p128_pack4(y[4], y[5], y[6], y[7], inv));
    }
}

static inline void q4_w128_shared_expert_prefill_cb(
    const void *x_bf16, const void *ctx, uint16_t *y_shared,
    uint8_t *scratch, size_t scratch_bytes,
    uint32_t M, uint32_t D, uint32_t inter_local, hipStream_t stream
) {
    const Q4DevMoe *moe = static_cast<const Q4DevMoe *>(ctx);
    auto al256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    size_t off = 0u;
    int8_t *sh_x_q = reinterpret_cast<int8_t *>(scratch + off); off += al256((size_t)M * D);
    float *sh_x_sc = reinterpret_cast<float *>(scratch + off); off += al256((size_t)M * sizeof(float));
    uint16_t *sh_g_out = reinterpret_cast<uint16_t *>(scratch + off); off += al256((size_t)M * inter_local * 2u);
    uint16_t *sh_u_out = reinterpret_cast<uint16_t *>(scratch + off); off += al256((size_t)M * inter_local * 2u);
    int8_t *sh_xd_q = reinterpret_cast<int8_t *>(scratch + off); off += al256((size_t)M * inter_local);
    float *sh_xd_sc = reinterpret_cast<float *>(scratch + off); off += al256((size_t)M * sizeof(float));
    if (off > scratch_bytes) return;

    q4_launch_quant_x_i8_perrow(static_cast<const uint16_t *>(x_bf16), sh_x_q, sh_x_sc, M, D, stream);

    const uint32_t my = (M + 255u) >> 8u;
    const uint32_t nb_gu = inter_local >> 7u;
    const uint32_t pr_gu = (nb_gu + 1u) >> 1u;
    Q4W128PrefillGroupArgs gu{};
    gu.count = 2u;
    gu.w[0] = (const uint4 *)moe->sh_gate_w128.w; gu.sc[0] = (const uint16_t *)moe->sh_gate_w128.suh;
    gu.y[0] = sh_g_out; gu.N[0] = inter_local; gu.nb_off[0] = 0u; gu.pair_off[0] = 0u;
    gu.w[1] = (const uint4 *)moe->sh_up_w128.w;   gu.sc[1] = (const uint16_t *)moe->sh_up_w128.suh;
    gu.y[1] = sh_u_out; gu.N[1] = inter_local; gu.nb_off[1] = nb_gu; gu.pair_off[1] = pr_gu;
    gu.nb_off[2] = 2u * nb_gu; gu.pair_off[2] = 2u * pr_gu;
    if (M >= 512u && gu.pair_off[2] * my >= 64u)
        q4_w128_group_256x256_kernel<0><<<dim3(gu.pair_off[2], my), 512, 0, stream>>>(sh_x_q, sh_x_sc, gu, M, D);
    else
        q4_w128_group_256x128_kernel<0><<<dim3(gu.nb_off[2], my), 256, 0, stream>>>(sh_x_q, sh_x_sc, gu, M, D);

    if (inter_local == 512u)
        q4_swiglu_quant_i8_perrow_w32_kernel<2><<<(M + 3u) >> 2u, 128, 0, stream>>>(sh_g_out, sh_u_out, sh_xd_q, sh_xd_sc, M);
    else
        q4_swiglu_quant_i8_perrow_kernel<<<M, 256, 0, stream>>>(sh_g_out, sh_u_out, sh_xd_q, sh_xd_sc, inter_local);

    const uint32_t nb_dn = D >> 7u;
    const uint32_t pr_dn = (nb_dn + 1u) >> 1u;
    Q4W128PrefillGroupArgs dn{};
    dn.count = 1u;
    dn.w[0] = (const uint4 *)moe->sh_down_w128.w; dn.sc[0] = (const uint16_t *)moe->sh_down_w128.suh;
    dn.y[0] = y_shared; dn.N[0] = D; dn.nb_off[0] = 0u; dn.pair_off[0] = 0u;
    dn.nb_off[1] = nb_dn; dn.pair_off[1] = pr_dn;
    if (M >= 512u && pr_dn * my >= 64u)
        q4_w128_group_256x256_kernel<0><<<dim3(pr_dn, my), 512, 0, stream>>>(sh_xd_q, sh_xd_sc, dn, M, inter_local);
    else
        q4_w128_group_256x128_kernel<0><<<dim3(nb_dn, my), 256, 0, stream>>>(sh_xd_q, sh_xd_sc, dn, M, inter_local);
}

#endif /* Q4_HIP_SH_W128_HPP */
