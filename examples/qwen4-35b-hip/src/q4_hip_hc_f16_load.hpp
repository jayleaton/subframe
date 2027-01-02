/*
 * q4_hip_hc_f16_load.hpp — Native FP16 Hyper-Connection weight packing (GPU + host fallback)
 * in GFX12 WMMA12 512B coalesced wave-burst layout (zero INT8 quantization, zero scales).
 *
 * Layouts (all uint16_t IEEE FP16):
 *   - dn_f16: [n_down, 8192]
 *       rows 0..255: [p=0..15][kt=0..511][lane=0..31][8 f16]
 *         where wm_c = lane & 15 (row = p*16 + wm_c), wm_h = lane >> 4 (k = kt*16 + wm_h*8 + j)
 *       rows 256..n_down-1 (inject): row-major at dn_f16 + 256*8192
 *   - up_f16: [8192, 256]
 *       [q=0..1][p=0..15][s=0..3][dp=0..31][ab=0..1][lane=0..31][8 f16]
 *         where row = s*2048 + q*1024 + dp*32 + ab*16 + (lane & 15)
 *               k   = p*16 + (lane >> 4)*8 + j
 */
#ifndef Q4_HIP_HC_F16_LOAD_HPP
#define Q4_HIP_HC_F16_LOAD_HPP

#include "q4_hip_fast_load.hpp"

static __device__ __forceinline__ uint16_t q4_raw_elem_to_f16_u16(
    const uint8_t *raw, uint32_t dtype, size_t idx
) {
    if (dtype == Q4_DTYPE_F16) {
        return reinterpret_cast<const uint16_t *>(raw)[idx];
    }
    const float fv = (dtype == Q4_DTYPE_BF16)
        ? q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(raw)[idx])
        : reinterpret_cast<const float *>(raw)[idx];
    const float cl = fminf(fmaxf(fv, -65504.0f), 65504.0f);
    return __builtin_bit_cast(uint16_t, __float2half_rn(cl));
}

/* Grid: dim3(64, n_down), Block: 32 (1 wave = 128 cols = 8 K-tiles of 16). */
__global__ void __launch_bounds__(32) q4_w10_hc_pack_dn_f16_kernel(
    const uint8_t *__restrict__ raw_dn,
    uint32_t       dn_dtype,
    const uint8_t *__restrict__ raw_inj,
    uint32_t       inj_dtype,
    uint64_t      *__restrict__ dst_f16_u64,
    uint32_t       n_down
) {
    const uint32_t kb = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (kb >= 64u || row >= n_down) return;

    const uint8_t *src = (row < 256u) ? raw_dn : raw_inj;
    const uint32_t dt = (row < 256u) ? dn_dtype : inj_dtype;
    const size_t base = (size_t)((row < 256u) ? row : (row - 256u)) * 8192u
                      + (size_t)kb * 128u + (size_t)lane * 4u;

    uint16_t h[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) h[j] = q4_raw_elem_to_f16_u16(src, dt, base + j);
    const uint64_t pk = (uint64_t)h[0] | ((uint64_t)h[1] << 16u)
                      | ((uint64_t)h[2] << 32u) | ((uint64_t)h[3] << 48u);

    if (row < 256u) {
        const uint32_t p = row >> 4u;
        const uint32_t wm_c = row & 15u;
        const uint32_t kt = kb * 8u + (lane >> 2u);
        const uint32_t sub4 = lane & 3u;
        const uint32_t wm_h = sub4 >> 1u;
        const uint32_t lo_hi = sub4 & 1u; /* 0 = elems 0..3, 1 = elems 4..7 */
        const size_t out_u64 = (((size_t)p * 512u + kt) * 32u + (wm_h * 16u + wm_c)) * 2u + lo_hi;
        dst_f16_u64[out_u64] = pk;
    } else {
        const size_t out_u64 = ((size_t)row * 8192u + (size_t)kb * 128u + (size_t)lane * 4u) >> 2u;
        dst_f16_u64[out_u64] = pk;
    }
}

/* Grid: dim3(2, 2048), Block: 128 (4 waves = 4 rows/WG, kb=0..1 -> 128 cols each). */
__global__ void __launch_bounds__(128) q4_w10_hc_pack_up_f16_kernel(
    const uint8_t *__restrict__ raw_up,
    uint32_t       up_dtype,
    uint64_t      *__restrict__ dst_f16_u64
) {
    const uint32_t kb = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 4u + wave;
    if (kb >= 2u || row >= 8192u) return;

    const size_t base = (size_t)row * 256u + (size_t)kb * 128u + (size_t)lane * 4u;
    uint16_t h[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) h[j] = q4_raw_elem_to_f16_u16(raw_up, up_dtype, base + j);
    const uint64_t pk = (uint64_t)h[0] | ((uint64_t)h[1] << 16u)
                      | ((uint64_t)h[2] << 32u) | ((uint64_t)h[3] << 48u);

    const uint32_t s = row >> 11u;
    const uint32_t dl = row & 2047u;
    const uint32_t q = dl >> 10u;
    const uint32_t dp = (dl & 1023u) >> 5u;
    const uint32_t ab = (dl >> 4u) & 1u;
    const uint32_t wm_c = dl & 15u;
    const uint32_t p = kb * 8u + (lane >> 2u);
    const uint32_t sub4 = lane & 3u;
    const uint32_t wm_h = sub4 >> 1u;
    const uint32_t lo_hi = sub4 & 1u;
    const size_t out_u64 = (((((size_t)(q * 16u + p) * 4u + s) * 32u + dp) * 2u + ab) * 32u
                         + (wm_h * 16u + wm_c)) * 2u + lo_hi;
    dst_f16_u64[out_u64] = pk;
}

static inline uint16_t q4_host_f32_to_f16_u16(float x) {
    if (x > 65504.0f) x = 65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    const _Float16 h = (_Float16)x;
    uint16_t bits = 0u;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

static inline SfStatus q4_w10_load_hc_f16_weights_gpu(
    const Q4StIndex *st, const char *prefix, int has_inject,
    Q4W10HcWeights *w, Q4FastLoadCtx *ctx, hipStream_t stream,
    size_t *bytes, char *err, size_t err_cap
) {
    memset(w, 0, sizeof(*w));
    char key[256];
    Q4TensorView tv_dn{}, tv_up{}, tv_inj{};
    snprintf(key, sizeof(key), "%s.input_mix_weight_down.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_dn) || tv_dn.ndim != 2u
        || tv_dn.shape[0] != 256u || tv_dn.shape[1] != 8192u) return SF_OK;
    snprintf(key, sizeof(key), "%s.input_mix_weight_up.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_up) || tv_up.ndim != 2u
        || tv_up.shape[0] != 8192u || tv_up.shape[1] != 256u) return SF_OK;
    if (has_inject) {
        snprintf(key, sizeof(key), "%s.block_inject_weight.weight", prefix);
        if (!q4_st_find_lm(st, key, &tv_inj) || tv_inj.ndim != 2u
            || tv_inj.shape[0] != 4u || tv_inj.shape[1] != 8192u) return SF_OK;
    }
    auto ok_dt = [](uint32_t dt) { return dt == Q4_DTYPE_BF16 || dt == Q4_DTYPE_F16 || dt == Q4_DTYPE_F32; };
    if (!ok_dt(tv_dn.dtype) || !ok_dt(tv_up.dtype) || (has_inject && !ok_dt(tv_inj.dtype))) return SF_OK;

    const size_t n_down = has_inject ? 260u : 256u;
    const size_t dn_off = 0u;
    const size_t inj_off = (tv_dn.nbytes + 255u) & ~size_t(255u);
    const size_t up_off = (inj_off + (has_inject ? tv_inj.nbytes : 0u) + 255u) & ~size_t(255u);
    const size_t raw_tot = up_off + tv_up.nbytes;

    SfStatus s = ctx->ensure_dev(raw_tot, err, err_cap);
    if (s != SF_OK) return s;

    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t b_dn = n_down * 8192u * sizeof(uint16_t);
    const size_t b_up = 8192u * 256u * sizeof(uint16_t);
    const size_t o_up = al256(b_dn);
    const size_t slab_bytes = o_up + al256(b_up);
    Q4_HIP_CK(hipMalloc((void **)&w->slab, slab_bytes), err, err_cap);
    w->dn_f16 = reinterpret_cast<uint16_t *>(w->slab);
    w->up_f16 = reinterpret_cast<uint16_t *>(w->slab + o_up);
    w->n_down = (uint32_t)n_down;
    if (bytes != nullptr) *bytes += slab_bytes;

    if ((s = ctx->stage_tv_parallel_to_dev_async(&tv_dn, ctx->d_raw + dn_off, stream, err, err_cap)) != SF_OK) return s;
    if (has_inject) {
        if ((s = ctx->stage_tv_parallel_to_dev_async(&tv_inj, ctx->d_raw + inj_off, stream, err, err_cap)) != SF_OK) return s;
    }
    q4_w10_hc_pack_dn_f16_kernel<<<dim3(64u, (uint32_t)n_down), 32u, 0, stream>>>(
        ctx->d_raw + dn_off, tv_dn.dtype,
        has_inject ? (ctx->d_raw + inj_off) : ctx->d_raw,
        has_inject ? tv_inj.dtype : tv_dn.dtype,
        reinterpret_cast<uint64_t *>(w->dn_f16), (uint32_t)n_down
    );
    if ((s = ctx->stage_tv_parallel_to_dev_async(&tv_up, ctx->d_raw + up_off, stream, err, err_cap)) != SF_OK) return s;
    q4_w10_hc_pack_up_f16_kernel<<<dim3(2u, 2048u), 128u, 0, stream>>>(
        ctx->d_raw + up_off, tv_up.dtype, reinterpret_cast<uint64_t *>(w->up_f16)
    );
    return SF_OK;
}

static inline SfStatus q4_w10_load_hc_f16_weights(
    const Q4StIndex *st, const char *prefix, int has_inject,
    Q4W10HcWeights *w, size_t *bytes, char *err, size_t err_cap
) {
    memset(w, 0, sizeof(*w));
    char key[256];
    Q4TensorView tv_dn{}, tv_up{}, tv_inj{};
    snprintf(key, sizeof(key), "%s.input_mix_weight_down.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_dn) || tv_dn.ndim != 2u
        || tv_dn.shape[0] != 256u || tv_dn.shape[1] != 8192u) return SF_OK;
    snprintf(key, sizeof(key), "%s.input_mix_weight_up.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_up) || tv_up.ndim != 2u
        || tv_up.shape[0] != 8192u || tv_up.shape[1] != 256u) return SF_OK;
    if (has_inject) {
        snprintf(key, sizeof(key), "%s.block_inject_weight.weight", prefix);
        if (!q4_st_find_lm(st, key, &tv_inj) || tv_inj.ndim != 2u
            || tv_inj.shape[0] != 4u || tv_inj.shape[1] != 8192u) return SF_OK;
    }

    const size_t n_down = has_inject ? 260u : 256u;
    std::vector<uint16_t> dn_raw(n_down * 8192u), dn_pk(n_down * 8192u);
    auto read_f16 = [](const Q4TensorView *tv, uint16_t *dst, size_t n) -> SfStatus {
        if (tv->dtype == Q4_DTYPE_F16) {
            memcpy(dst, tv->data, n * sizeof(uint16_t));
            return SF_OK;
        }
        std::vector<float> tmp(n);
        SfStatus s = q4_st_read_f32(tv, tmp.data(), n, 0);
        if (s != SF_OK) return s;
        for (size_t i = 0u; i < n; ++i) dst[i] = q4_host_f32_to_f16_u16(tmp[i]);
        return SF_OK;
    };
    SfStatus s = read_f16(&tv_dn, dn_raw.data(), 256u * 8192u);
    if (s != SF_OK) return s;
    if (has_inject && (s = read_f16(&tv_inj, dn_raw.data() + 256u * 8192u, 4u * 8192u)) != SF_OK) return s;

    for (size_t p = 0u; p < 16u; ++p) {
        for (size_t kt = 0u; kt < 512u; ++kt) {
            for (size_t lane = 0u; lane < 32u; ++lane) {
                const size_t wm_c = lane & 15u, wm_h = lane >> 4u;
                const size_t out = ((p * 512u + kt) * 32u + lane) * 8u;
                const size_t in0 = (p * 16u + wm_c) * 8192u + kt * 16u + wm_h * 8u;
                memcpy(dn_pk.data() + out, dn_raw.data() + in0, 8u * sizeof(uint16_t));
            }
        }
    }
    if (n_down > 256u) {
        memcpy(dn_pk.data() + 256u * 8192u, dn_raw.data() + 256u * 8192u, (n_down - 256u) * 8192u * sizeof(uint16_t));
    }

    std::vector<uint16_t> up_raw(8192u * 256u), up_pk(8192u * 256u);
    if ((s = read_f16(&tv_up, up_raw.data(), 8192u * 256u)) != SF_OK) return s;
    for (size_t q = 0u; q < 2u; ++q) {
        for (size_t p = 0u; p < 16u; ++p) {
            for (size_t st_i = 0u; st_i < 4u; ++st_i) {
                for (size_t dp = 0u; dp < 32u; ++dp) {
                    for (size_t ab = 0u; ab < 2u; ++ab) {
                        for (size_t lane = 0u; lane < 32u; ++lane) {
                            const size_t wm_c = lane & 15u, wm_h = lane >> 4u;
                            const size_t out = (((((q * 16u + p) * 4u + st_i) * 32u + dp) * 2u + ab) * 32u + lane) * 8u;
                            const size_t row = st_i * 2048u + q * 1024u + dp * 32u + ab * 16u + wm_c;
                            const size_t in0 = row * 256u + p * 16u + wm_h * 8u;
                            memcpy(up_pk.data() + out, up_raw.data() + in0, 8u * sizeof(uint16_t));
                        }
                    }
                }
            }
        }
    }

    const size_t dn_bytes = dn_pk.size() * sizeof(uint16_t);
    const size_t up_bytes = up_pk.size() * sizeof(uint16_t);
    void *p0 = nullptr, *p1 = nullptr;
    Q4_HIP_CK(hipMalloc(&p0, dn_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&p1, up_bytes), err, err_cap);
    Q4_HIP_CK(hipMemcpy(p0, dn_pk.data(), dn_bytes, hipMemcpyHostToDevice), err, err_cap);
    Q4_HIP_CK(hipMemcpy(p1, up_pk.data(), up_bytes, hipMemcpyHostToDevice), err, err_cap);
    if (bytes != nullptr) *bytes += dn_bytes + up_bytes;
    w->dn_f16 = (uint16_t *)p0;
    w->up_f16 = (uint16_t *)p1;
    w->n_down = (uint32_t)n_down;
    return SF_OK;
}

#endif /* Q4_HIP_HC_F16_LOAD_HPP */
