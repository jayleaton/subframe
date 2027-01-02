/*
 * q4_hip_fast_load.hpp — High-throughput cold-start weight loading:
 *   1. Double-buffered pinned-host + multi-threaded async MoE expert loader.
 *   2. GPU-side per-128 INT8 quant + W12 packing for Hyper-Connection weights.
 *   3. GPU-side BF16 -> AFFINE4_W32_TILED / INT8_W32_TILED quant+pack for DFlash2.
 */
#ifndef Q4_HIP_FAST_LOAD_HPP
#define Q4_HIP_FAST_LOAD_HPP

#include "q4_hip_common.hpp"
#include "q4_hip_load_pool.hpp"
#include "q4_safetensors.h"
#include "q4_w10_api.hpp"

#include <atomic>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

static inline void q4_tv_copy_bytes(const Q4TensorView *tv, size_t off, size_t len, void *dst) {
#if defined(__linux__) && !defined(Q4_ENABLE_TP2)
    if (tv != nullptr && tv->fd >= 0) {
        uint8_t *p = (uint8_t *)dst;
        size_t done = 0u;
        while (done < len) {
            ssize_t n = pread(tv->fd, p + done, len - done, (off_t)(tv->file_offset + off + done));
            if (n <= 0) break;
            done += (size_t)n;
        }
        if (done == len) return;
    }
#endif
    memcpy(dst, tv->data + off, len);
}

struct Q4FastLoadCtx {
    uint8_t *h_pin[2], *h_stage[2], *d_raw;
    size_t pin_cap[2], stage_cap[2], stage_off, d_raw_cap;
    hipEvent_t pin_ev[2], stage_ev[2];
    uint8_t pin_armed[2], stage_armed[2], pin_borrowed[2];
    uint32_t next_bi, stage_bi, pool_threads;
    size_t stage_min_bytes;
    Q4LoadPool *pool;
    std::atomic<uint64_t> *read_bytes;

    void init(size_t stage_min = 4u * 1024u * 1024u, uint32_t n_thr = 16u) {
        memset(this, 0, sizeof(*this));
        stage_min_bytes = stage_min;
        pool_threads = n_thr;
    }
    void borrow_pin(void *p0, void *p1, size_t cap) {
        if (p0 && p1 && cap > 0u) {
            h_pin[0] = (uint8_t *)p0; h_pin[1] = (uint8_t *)p1;
            pin_cap[0] = pin_cap[1] = cap;
            pin_borrowed[0] = pin_borrowed[1] = 1u;
        }
    }
    Q4LoadPool *get_pool() {
        if (!pool) { pool = new Q4LoadPool(); pool->init(pool_threads ? pool_threads : 16u); }
        return pool;
    }
    void destroy(hipStream_t stream) {
        if (stream != nullptr) (void)hipStreamSynchronize(stream);
        for (int i = 0; i < 2; ++i) {
            if (pin_ev[i]) (void)hipEventDestroy(pin_ev[i]);
            if (h_pin[i] && !pin_borrowed[i]) (void)hipHostFree(h_pin[i]);
            if (stage_ev[i]) (void)hipEventDestroy(stage_ev[i]);
            if (h_stage[i]) (void)hipHostFree(h_stage[i]);
        }
        if (d_raw) (void)hipFree(d_raw);
        delete pool;
        memset(this, 0, sizeof(*this));
    }
    SfStatus ensure_pin(uint32_t bi, size_t need, char *err, size_t err_cap) {
        if (!pin_ev[bi]) Q4_HIP_CK(hipEventCreateWithFlags(&pin_ev[bi], hipEventDisableTiming), err, err_cap);
        if (pin_armed[bi]) { Q4_HIP_CK(hipEventSynchronize(pin_ev[bi]), err, err_cap); pin_armed[bi] = 0u; }
        if (pin_cap[bi] < need) {
            if (h_pin[bi] && !pin_borrowed[bi]) (void)hipHostFree(h_pin[bi]);
            h_pin[bi] = nullptr; pin_cap[bi] = 0u; pin_borrowed[bi] = 0u;
            const size_t alloc_b = (need < 32u * 1024u * 1024u) ? (32u * 1024u * 1024u) : need;
            Q4_HIP_CK(hipHostMalloc((void **)&h_pin[bi], alloc_b, hipHostMallocNonCoherent), err, err_cap);
            pin_cap[bi] = alloc_b;
        }
        return SF_OK;
    }
    SfStatus ensure_dev(size_t need, char *err, size_t err_cap) {
        if (d_raw_cap < need) {
            if (d_raw) { (void)hipFree(d_raw); d_raw = nullptr; d_raw_cap = 0u; }
            Q4_HIP_CK(hipMalloc((void **)&d_raw, need), err, err_cap);
            d_raw_cap = need;
        }
        return SF_OK;
    }
    SfStatus reserve_stage(size_t nbytes, uint8_t **out_dst, hipStream_t stream, char *err, size_t err_cap) {
        const size_t al = (nbytes + 255u) & ~size_t(255u);
        if (stage_cap[stage_bi] > 0u && stage_off + al > stage_cap[stage_bi]) {
            if (!stage_ev[stage_bi]) Q4_HIP_CK(hipEventCreateWithFlags(&stage_ev[stage_bi], hipEventDisableTiming), err, err_cap);
            Q4_HIP_CK(hipEventRecord(stage_ev[stage_bi], stream), err, err_cap);
            stage_armed[stage_bi] = 1u; stage_bi ^= 1u; stage_off = 0u;
            if (stage_armed[stage_bi]) { Q4_HIP_CK(hipEventSynchronize(stage_ev[stage_bi]), err, err_cap); stage_armed[stage_bi] = 0u; }
        }
        if (stage_cap[stage_bi] < al) {
            if (h_stage[stage_bi]) { Q4_HIP_CK(hipStreamSynchronize(stream), err, err_cap); (void)hipHostFree(h_stage[stage_bi]); h_stage[stage_bi] = nullptr; stage_cap[stage_bi] = 0u; }
            const size_t min_b = stage_min_bytes ? stage_min_bytes : (64u * 1024u * 1024u);
            const size_t alloc_b = (al > min_b) ? al : min_b;
            Q4_HIP_CK(hipHostMalloc((void **)&h_stage[stage_bi], alloc_b, hipHostMallocNonCoherent), err, err_cap);
            stage_cap[stage_bi] = alloc_b; stage_off = 0u;
        }
        *out_dst = h_stage[stage_bi] + stage_off; stage_off += al;
        return SF_OK;
    }
    SfStatus stage_to_dev_async(const void *src, size_t nbytes, void *d_dst, hipStream_t stream, char *err, size_t err_cap) {
        uint8_t *dst_h = nullptr;
        SfStatus s = reserve_stage(nbytes, &dst_h, stream, err, err_cap);
        if (s != SF_OK) return s;
        memcpy(dst_h, src, nbytes);
        Q4_HIP_CK(hipMemcpyAsync(d_dst, dst_h, nbytes, hipMemcpyHostToDevice, stream), err, err_cap);
        return SF_OK;
    }
    SfStatus stage_tv_to_dev_async(const Q4TensorView *tv, void *d_dst, hipStream_t stream, char *err, size_t err_cap) {
        uint8_t *dst_h = nullptr;
        SfStatus s = reserve_stage(tv->nbytes, &dst_h, stream, err, err_cap);
        if (s != SF_OK) return s;
        q4_tv_copy_bytes(tv, 0u, tv->nbytes, dst_h);
        if (read_bytes != nullptr) read_bytes->fetch_add((uint64_t)tv->nbytes, std::memory_order_release);
        Q4_HIP_CK(hipMemcpyAsync(d_dst, dst_h, tv->nbytes, hipMemcpyHostToDevice, stream), err, err_cap);
        return SF_OK;
    }
    SfStatus upload_small_async(const void *src, size_t nbytes, void **out_dev, hipStream_t stream, size_t *bytes, char *err, size_t err_cap) {
        void *d = nullptr; Q4_HIP_CK(hipMalloc(&d, nbytes), err, err_cap);
        SfStatus s = stage_to_dev_async(src, nbytes, d, stream, err, err_cap);
        if (s != SF_OK) { (void)hipFree(d); return s; }
        *out_dev = d; if (bytes) *bytes += nbytes;
        return SF_OK;
    }
    SfStatus stage_tv_parallel_to_dev_async(const Q4TensorView *tv, void *d_dst, hipStream_t stream, char *err, size_t err_cap) {
        const size_t nbytes = tv->nbytes;
        if (nbytes <= 1u * 1024u * 1024u) return stage_tv_to_dev_async(tv, d_dst, stream, err, err_cap);
        constexpr size_t kChunk = 32u * 1024u * 1024u;
        Q4LoadPool *lp = get_pool();
        for (size_t off = 0u; off < nbytes; off += kChunk) {
            const size_t clen = (nbytes - off < kChunk) ? (nbytes - off) : kChunk;
            const uint32_t bi = next_bi & 1u; next_bi ^= 1u;
            SfStatus s = ensure_pin(bi, clen, err, err_cap);
            if (s != SF_OK) return s;
            uint8_t *dp = h_pin[bi];
            lp->run(lp->n_threads, [=](uint32_t t, uint32_t nt) {
                const size_t b0 = (clen * t) / nt, b1 = (clen * (t + 1u)) / nt;
                q4_tv_copy_bytes(tv, off + b0, b1 - b0, dp + b0);
            });
            if (read_bytes != nullptr) read_bytes->fetch_add((uint64_t)clen, std::memory_order_release);
            Q4_HIP_CK(hipMemcpyAsync((uint8_t *)d_dst + off, dp, clen, hipMemcpyHostToDevice, stream), err, err_cap);
            Q4_HIP_CK(hipEventRecord(pin_ev[bi], stream), err, err_cap);
            pin_armed[bi] = 1u;
        }
        return SF_OK;
    }
    SfStatus upload_tv_parallel_async(const Q4TensorView *tv, void **out_dev, hipStream_t stream, size_t *bytes, char *err, size_t err_cap) {
        void *d = nullptr; Q4_HIP_CK(hipMalloc(&d, tv->nbytes), err, err_cap);
        SfStatus s = stage_tv_parallel_to_dev_async(tv, d, stream, err, err_cap);
        if (s != SF_OK) { (void)hipFree(d); return s; }
        *out_dev = d; if (bytes) *bytes += tv->nbytes;
        return SF_OK;
    }
    SfStatus upload_parallel_async(const void *src, size_t nbytes, void **out_dev, hipStream_t stream, size_t *bytes, char *err, size_t err_cap) {
        Q4TensorView tv{}; tv.data = (const uint8_t *)src; tv.nbytes = nbytes; tv.fd = -1;
        return upload_tv_parallel_async(&tv, out_dev, stream, bytes, err, err_cap);
    }
};

static inline void q4_fast_load_madvise(const Q4StIndex *st) {
#ifdef __linux__
    if (!st) return;
    for (uint32_t i = 0u; i < st->num_shards; ++i) {
        const SfMmapFile *mf = &st->shards[i].mmap;
        if (mf->data && mf->size > 0u) (void)madvise((void *)mf->data, mf->size, MADV_SEQUENTIAL);
    }
#else
    (void)st;
#endif
}

/* ========================================================================= */
/* 1. GPU HC Weight Per-128 INT8 Quant + W12 Pack (Bit-Identical to Host)    */
/* ========================================================================= */

static __device__ __forceinline__ float q4_raw_elem_to_f32(const uint8_t *raw, uint32_t dtype, size_t idx) {
    if (dtype == Q4_DTYPE_BF16) {
        return q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(raw)[idx]);
    }
    if (dtype == Q4_DTYPE_F16) {
        return q4_f16_to_f32(reinterpret_cast<const uint16_t *>(raw)[idx]);
    }
    return reinterpret_cast<const float *>(raw)[idx];
}

static __device__ __forceinline__ uint32_t q4_pack_i8x4_clamped(float v0, float v1, float v2, float v3, float inv) {
    auto qi = [&](float x) -> uint32_t {
        int q = __float2int_rn(x * inv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        return (uint32_t)(uint8_t)(int8_t)q;
    };
    return qi(v0) | (qi(v1) << 8u) | (qi(v2) << 16u) | (qi(v3) << 24u);
}

/* Grid: dim3(64, n_down), 32 threads (1 wave per (row, kb=0..63), K=8192). */
__global__ void __launch_bounds__(32) q4_w10_hc_quant_pack_dn_kernel(
    const uint8_t *__restrict__ raw_dn,
    uint32_t       dn_dtype,
    const uint8_t *__restrict__ raw_inj,
    uint32_t       inj_dtype,
    uint32_t      *__restrict__ dst_q_u32,
    float         *__restrict__ dst_sc,
    uint32_t       n_down
) {
    const uint32_t kb = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    if (kb >= 64u || row >= n_down) return;

    const uint8_t *src = (row < 256u) ? raw_dn : raw_inj;
    const uint32_t dt = (row < 256u) ? dn_dtype : inj_dtype;
    const size_t base = (size_t)((row < 256u) ? row : (row - 256u)) * 8192u + (size_t)kb * 128u + (size_t)lane * 4u;

    const float v0 = q4_raw_elem_to_f32(src, dt, base + 0u);
    const float v1 = q4_raw_elem_to_f32(src, dt, base + 1u);
    const float v2 = q4_raw_elem_to_f32(src, dt, base + 2u);
    const float v3 = q4_raw_elem_to_f32(src, dt, base + 3u);

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = q4_wave_max(mx);
    const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) dst_sc[(size_t)row * 64u + kb] = sc;

    const uint32_t pk = q4_pack_i8x4_clamped(v0, v1, v2, v3, inv);
    if (row < 256u) {
        const uint32_t p = row >> 4u;
        const uint32_t wm_c = row & 15u;
        const uint32_t k32 = kb * 4u + (lane >> 3u);
        const uint32_t sub8 = lane & 7u;
        const uint32_t wm_h = (sub8 >> 1u) & 1u;
        const uint32_t byte_off = ((sub8 >> 2u) * 8u) + ((sub8 & 1u) * 4u);
        const size_t out_b = (size_t)p * (8192u * 16u) + ((size_t)k32 * 32u + wm_h * 16u + wm_c) * 16u + byte_off;
        dst_q_u32[out_b >> 2u] = pk;
    } else {
        const size_t out_b = (size_t)row * 8192u + (size_t)kb * 128u + (size_t)lane * 4u;
        dst_q_u32[out_b >> 2u] = pk;
    }
}

/* Grid: dim3(2, 2048), 128 threads (4 waves = 4 rows per WG, kb=0..1, K=256). */
__global__ void __launch_bounds__(128) q4_w10_hc_quant_pack_up_kernel(
    const uint8_t *__restrict__ raw_up,
    uint32_t       up_dtype,
    uint32_t      *__restrict__ dst_q_u32,
    float         *__restrict__ dst_sc
) {
    const uint32_t kb = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y * 4u + wave;
    if (kb >= 2u || row >= 8192u) return;

    const size_t base = (size_t)row * 256u + (size_t)kb * 128u + (size_t)lane * 4u;
    const float v0 = q4_raw_elem_to_f32(raw_up, up_dtype, base + 0u);
    const float v1 = q4_raw_elem_to_f32(raw_up, up_dtype, base + 1u);
    const float v2 = q4_raw_elem_to_f32(raw_up, up_dtype, base + 2u);
    const float v3 = q4_raw_elem_to_f32(raw_up, up_dtype, base + 3u);

    float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    mx = q4_wave_max(mx);
    const float sc = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) dst_sc[(size_t)row * 2u + kb] = sc;

    const uint32_t pk = q4_pack_i8x4_clamped(v0, v1, v2, v3, inv);
    const uint32_t s = row >> 11u;
    const uint32_t dl = row & 2047u;
    const uint32_t q = dl >> 10u;
    const uint32_t dp = (dl & 1023u) >> 5u;
    const uint32_t half16 = (dl >> 4u) & 1u;
    const uint32_t wm_c = dl & 15u;
    const uint32_t p = kb * 8u + (lane >> 2u);
    const uint32_t sub4 = lane & 3u;
    const uint32_t wm_h = sub4 >> 1u;
    const uint32_t byte_off = half16 * 8u + (sub4 & 1u) * 4u;
    const size_t out_b = (size_t)(q * 16u + p) * 65536u
                       + (size_t)(s * 32u + dp) * 512u
                       + (size_t)(wm_h * 16u + wm_c) * 16u + byte_off;
    dst_q_u32[out_b >> 2u] = pk;
}

[[maybe_unused]] static SfStatus q4_w10_load_hc_weights_gpu(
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
    const size_t b0 = n_down * 8192u, b1 = n_down * 64u * sizeof(float);
    const size_t b2 = 8192u * 256u, b3 = 8192u * 2u * sizeof(float);
    const size_t o1 = al256(b0), o2 = o1 + al256(b1), o3 = o2 + al256(b2), tot_b = o3 + al256(b3);
    uint8_t *slab = nullptr;
    Q4_HIP_CK(hipMalloc((void **)&slab, tot_b), err, err_cap);
    void *p0 = slab, *p1 = slab + o1, *p2 = slab + o2, *p3 = slab + o3;

    if ((s = ctx->stage_tv_parallel_to_dev_async(&tv_dn, ctx->d_raw + dn_off, stream, err, err_cap)) != SF_OK) { (void)hipFree(slab); return s; }
    if (has_inject) {
        if ((s = ctx->stage_tv_to_dev_async(&tv_inj, ctx->d_raw + inj_off, stream, err, err_cap)) != SF_OK) { (void)hipFree(slab); return s; }
    }
    if ((s = ctx->stage_tv_parallel_to_dev_async(&tv_up, ctx->d_raw + up_off, stream, err, err_cap)) != SF_OK) { (void)hipFree(slab); return s; }

    q4_w10_hc_quant_pack_dn_kernel<<<dim3(64u, (uint32_t)n_down), 32u, 0, stream>>>(
        ctx->d_raw + dn_off, tv_dn.dtype,
        has_inject ? (ctx->d_raw + inj_off) : nullptr, has_inject ? tv_inj.dtype : 0u,
        (uint32_t *)p0, (float *)p1, (uint32_t)n_down
    );
    q4_w10_hc_quant_pack_up_kernel<<<dim3(2u, 2048u), 128u, 0, stream>>>(
        ctx->d_raw + up_off, tv_up.dtype, (uint32_t *)p2, (float *)p3
    );

    w->slab = slab;
    w->dn_q = (int8_t *)p0; w->dn_sc = (float *)p1;
    w->up_q = (int8_t *)p2; w->up_sc = (float *)p3;
    w->n_down = (uint32_t)n_down;
    if (bytes != nullptr) *bytes += tot_b;
    return SF_OK;
}

/* ========================================================================= */
/* 2. Multi-Threaded Double-Buffered Pinned Async MoE Expert Loader          */
/* ========================================================================= */

static SfStatus q4_load_moe_experts_fast(
    const Q4StIndex *st, uint32_t layer_id, uint32_t e_count, uint32_t tp_size, uint32_t tp_rank,
    Q4DevMoe *moe, Q4FastLoadCtx *ctx, hipStream_t stream, size_t *bytes, char *err, size_t err_cap
) {
    char key[256];
    Q4TensorView g0{}, d0{};
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.gate_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &g0)) { snprintf(err, err_cap, "missing %s", key); return SF_ERR_WEIGHTS; }
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.down_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &d0)) { snprintf(err, err_cap, "missing %s", key); return SF_ERR_WEIGHTS; }

    const uint32_t kt_gu = (uint32_t)g0.shape[0];
    const uint32_t nt_gu_full = (uint32_t)g0.shape[1];
    const uint32_t nt_gu_loc = nt_gu_full / tp_size;
    const size_t gu_tb = (size_t)g0.shape[2] * 2u;
    const size_t gu_stride = g0.nbytes / tp_size;
    const size_t dn_stride = d0.nbytes / tp_size;
    const size_t k_f16 = 2048u * 2u;
    const size_t i_full = (size_t)nt_gu_full * 16u;
    const size_t i_loc = i_full / tp_size;
    const size_t i_f16 = i_loc * 2u;

    moe->expert_start = 0u;
    moe->expert_count = e_count;
    moe->gu_k_bits = (uint32_t)(g0.shape[2] / 16u);
    moe->dn_k_bits = (uint32_t)(d0.shape[2] / 16u);
    moe->gu_trellis_stride = gu_stride;
    moe->dn_trellis_stride = dn_stride;

    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t sz_gt = gu_stride * e_count, sz_ut = gu_stride * e_count, sz_dt = dn_stride * e_count;
    const size_t sz_gs = k_f16 * e_count, sz_gv = i_f16 * e_count;
    const size_t sz_us = k_f16 * e_count, sz_uv = i_f16 * e_count;
    const size_t sz_ds = i_f16 * e_count, sz_dv = k_f16 * e_count;
    const size_t off_gt = 0u;
    const size_t off_ut = off_gt + al256(sz_gt);
    const size_t off_dt = off_ut + al256(sz_ut);
    const size_t off_gs = off_dt + al256(sz_dt);
    const size_t off_gv = off_gs + al256(sz_gs);
    const size_t off_us = off_gv + al256(sz_gv);
    const size_t off_uv = off_us + al256(sz_us);
    const size_t off_ds = off_uv + al256(sz_uv);
    const size_t off_dv = off_ds + al256(sz_ds);
    const size_t tot_pin = off_dv + al256(sz_dv);

    uint8_t *d_slab = nullptr;
    Q4_HIP_CK(hipMalloc((void **)&d_slab, tot_pin), err, err_cap);
    if (bytes != nullptr) *bytes += tot_pin;
    moe->exp_slab         = d_slab;
    moe->exp_gate_trellis = d_slab + off_gt; moe->exp_gate_suh = d_slab + off_gs; moe->exp_gate_svh = d_slab + off_gv;
    moe->exp_up_trellis   = d_slab + off_ut; moe->exp_up_suh   = d_slab + off_us; moe->exp_up_svh   = d_slab + off_uv;
    moe->exp_dn_trellis   = d_slab + off_dt; moe->exp_dn_suh   = d_slab + off_ds; moe->exp_dn_svh   = d_slab + off_dv;

    char epfx[128];
    const int epfx_len = snprintf(epfx, sizeof(epfx), "%slayers.%u.mlp.experts.", st->lm_prefix, layer_id);
    Q4LoadPool *lp = ctx->get_pool();
    const size_t per_e = gu_stride * 2u + dn_stride + k_f16 * 3u + i_f16 * 3u + 256u;
    uint32_t kExpBlk = (uint32_t)((32u * 1024u * 1024u - 4096u) / per_e);
    if (kExpBlk < 1u) kExpBlk = 1u;
    if (kExpBlk > 16u) kExpBlk = 16u;
    for (uint32_t c0 = 0u; c0 < e_count; c0 += kExpBlk) {
        const uint32_t c_cnt = (e_count - c0 < kExpBlk) ? (e_count - c0) : kExpBlk;
        const size_t c_gt = gu_stride * c_cnt, c_ut = gu_stride * c_cnt, c_dt = dn_stride * c_cnt;
        const size_t c_gs = k_f16 * c_cnt, c_gv = i_f16 * c_cnt, c_us = k_f16 * c_cnt;
        const size_t c_uv = i_f16 * c_cnt, c_ds = i_f16 * c_cnt, c_dv = k_f16 * c_cnt;
        const size_t co_gt = 0u, co_ut = co_gt + al256(c_gt), co_dt = co_ut + al256(c_ut);
        const size_t co_gs = co_dt + al256(c_dt), co_gv = co_gs + al256(c_gs), co_us = co_gv + al256(c_gv);
        const size_t co_uv = co_us + al256(c_us), co_ds = co_uv + al256(c_uv), co_dv = co_ds + al256(c_ds);
        const size_t c_tot = co_dv + al256(c_dv);
        const uint32_t bi = ctx->next_bi & 1u; ctx->next_bi ^= 1u;
        SfStatus s = ctx->ensure_pin(bi, c_tot, err, err_cap);
        if (s != SF_OK) return s;
        uint8_t *base = ctx->h_pin[bi];
        uint8_t *gt = base + co_gt, *ut = base + co_ut, *dt = base + co_dt;
        uint8_t *gs = base + co_gs, *gv = base + co_gv, *us = base + co_us;
        uint8_t *uv = base + co_uv, *ds = base + co_ds, *dv = base + co_dv;
        std::atomic<int> fail_flag{ 0 };
        uint32_t n_thr = (lp->n_threads < c_cnt) ? lp->n_threads : c_cnt;
        lp->run(n_thr, [&](uint32_t t, uint32_t nt) {
            const uint32_t le0 = (c_cnt * t) / nt, le1 = (c_cnt * (t + 1u)) / nt;
            char lkey[256]; memcpy(lkey, epfx, (size_t)epfx_len);
            for (uint32_t le = le0; le < le1; ++le) {
                if (fail_flag.load(std::memory_order_relaxed)) return;
                Q4TensorView tv{};
                const int mid = epfx_len + snprintf(lkey + epfx_len, sizeof(lkey) - (size_t)epfx_len, "%u.", c0 + le);
                auto cp_gu = [&](const char *proj, uint8_t *dst) -> bool {
                    snprintf(lkey + mid, sizeof(lkey) - (size_t)mid, "%s.trellis", proj);
                    if (!q4_st_find(st, lkey, &tv) || tv.nbytes != g0.nbytes) return false;
                    if (tp_size == 1u) { q4_tv_copy_bytes(&tv, 0u, gu_stride, dst); }
                    else {
                        const size_t row_b = (size_t)nt_gu_loc * gu_tb, full_row_b = (size_t)nt_gu_full * gu_tb;
                        const uint8_t *src = tv.data + (size_t)tp_rank * row_b;
                        for (uint32_t k = 0u; k < kt_gu; ++k) memcpy(dst + (size_t)k * row_b, src + (size_t)k * full_row_b, row_b);
                    }
                    return true;
                };
                auto cp_vec = [&](const char *proj, const char *part, size_t expect, size_t off, size_t len, uint8_t *dst) -> bool {
                    snprintf(lkey + mid, sizeof(lkey) - (size_t)mid, "%s.%s", proj, part);
                    if (!q4_st_find(st, lkey, &tv) || tv.nbytes != expect) return false;
                    q4_tv_copy_bytes(&tv, off, len, dst);
                    return true;
                };
                if (!cp_gu("gate_proj", gt + (size_t)le * gu_stride) || !cp_vec("gate_proj", "suh", k_f16, 0u, k_f16, gs + (size_t)le * k_f16)
                    || !cp_vec("gate_proj", "svh", i_full * 2u, tp_rank * i_f16, i_f16, gv + (size_t)le * i_f16)
                    || !cp_gu("up_proj", ut + (size_t)le * gu_stride) || !cp_vec("up_proj", "suh", k_f16, 0u, k_f16, us + (size_t)le * k_f16)
                    || !cp_vec("up_proj", "svh", i_full * 2u, tp_rank * i_f16, i_f16, uv + (size_t)le * i_f16)
                    || !cp_vec("down_proj", "trellis", d0.nbytes, tp_rank * dn_stride, dn_stride, dt + (size_t)le * dn_stride)
                    || !cp_vec("down_proj", "suh", i_full * 2u, tp_rank * i_f16, i_f16, ds + (size_t)le * i_f16)
                    || !cp_vec("down_proj", "svh", k_f16, 0u, k_f16, dv + (size_t)le * k_f16)) {
                    fail_flag.store(1, std::memory_order_relaxed); return;
                }
            }
        });
        if (fail_flag.load(std::memory_order_relaxed)) { snprintf(err, err_cap, "missing/size-mismatch MoE expert tensor in layer %u", layer_id); return SF_ERR_WEIGHTS; }
        if (ctx->read_bytes != nullptr) {
            ctx->read_bytes->fetch_add((uint64_t)(c_gt + c_ut + c_dt + c_gs + c_gv + c_us + c_uv + c_ds + c_dv), std::memory_order_release);
        }
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_gt + (size_t)c0 * gu_stride, gt, c_gt, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_ut + (size_t)c0 * gu_stride, ut, c_ut, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_dt + (size_t)c0 * dn_stride, dt, c_dt, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_gs + (size_t)c0 * k_f16, gs, c_gs, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_gv + (size_t)c0 * i_f16, gv, c_gv, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_us + (size_t)c0 * k_f16, us, c_us, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_uv + (size_t)c0 * i_f16, uv, c_uv, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_ds + (size_t)c0 * i_f16, ds, c_ds, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d_slab + off_dv + (size_t)c0 * k_f16, dv, c_dv, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipEventRecord(ctx->pin_ev[bi], stream), err, err_cap);
        ctx->pin_armed[bi] = 1u;
    }
    return SF_OK;
}

/* 3. GPU DFlash2 BF16 -> AFFINE4_W32_TILED / INT8_W32_TILED Quant+Pack */
__global__ void __launch_bounds__(32) q4_df_quant_affine4_kernel(
    const uint16_t *__restrict__ src_bf16, uint32_t *__restrict__ dst_w, uint32_t *__restrict__ dst_sc, uint32_t K, uint32_t ng
) {
    const uint32_t nt = blockIdx.x, kg = blockIdx.y, lane16 = threadIdx.x & 15u, sub = threadIdx.x >> 4u;
    const uint16_t *sr = src_bf16 + (size_t)(nt * 16u + lane16) * K + (size_t)kg * 32u + (size_t)sub * 16u;
    float vals[16], vmin = 1e30f, vmax = -1e30f;
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float fv = q4_bf16_to_f32(sr[j]); vals[j] = fv; vmin = fminf(vmin, fv); vmax = fmaxf(vmax, fv);
    }
    vmin = fminf(vmin, __shfl_xor(vmin, 16, 32)); vmax = fmaxf(vmax, __shfl_xor(vmax, 16, 32));
    const __half h_bi = __float2half(vmin); const float bi_f = __half2float(h_bi);
    const __half h_sc = __float2half((vmax > bi_f) ? ((vmax - bi_f) / 15.0f) : 0.0f);
    const float sc_f = __half2float(h_sc), inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    const size_t tg = (size_t)nt * ng + kg;
    if (sub == 0u) dst_sc[tg * 16u + lane16] = (uint32_t)__builtin_bit_cast(uint16_t, h_sc) | ((uint32_t)__builtin_bit_cast(uint16_t, h_bi) << 16u);
    uint8_t q[16];
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        int qi = __float2int_rn((vals[j] - bi_f) * inv); q[j] = (uint8_t)((qi < 0) ? 0 : ((qi > 15) ? 15 : qi));
    }
#pragma unroll
    for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
        const uint8_t *qp = q + khalf * 8u; uint32_t p = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) p |= ((uint32_t)qp[b] | ((uint32_t)qp[b + 4u] << 4u)) << (b * 8u);
        dst_w[(tg * 2u + sub) * 32u + khalf * 16u + lane16] = p;
    }
}

__global__ void __launch_bounds__(32) q4_df_quant_i8_tiled_kernel(
    const uint16_t *__restrict__ src_bf16, uint64_t *__restrict__ dst_w, uint16_t *__restrict__ dst_sc, uint32_t K, uint32_t ng
) {
    const uint32_t nt = blockIdx.x, kg = blockIdx.y, lane16 = threadIdx.x & 15u, sub = threadIdx.x >> 4u;
    const uint16_t *sr = src_bf16 + (size_t)(nt * 16u + lane16) * K + (size_t)kg * 32u + (size_t)sub * 16u;
    float vals[16], amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) { const float fv = q4_bf16_to_f32(sr[j]); vals[j] = fv; amax = fmaxf(amax, fabsf(fv)); }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    const __half hs = __float2half((amax > 0.0f) ? (amax / 127.0f) : 1.0f);
    const float inv = (amax > 0.0f) ? (1.0f / __half2float(hs)) : 0.0f;
    const size_t tg = (size_t)nt * ng + kg;
    if (sub == 0u) dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);
#pragma unroll
    for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
        uint64_t pack = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            int qi = __float2int_rn(vals[khalf * 8u + b] * inv);
            qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            pack |= ((uint64_t)(uint8_t)(int8_t)qi) << (b * 8u);
        }
        dst_w[(tg * 2u + sub) * 32u + khalf * 16u + lane16] = pack;
    }
}

static inline SfStatus q4_df_upload_quant_gpu(
    const Q4StIndex *st, const char *name, int is_affine4, Q4DevProj *out_p,
    Q4FastLoadCtx *ctx, hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16) {
        snprintf(err, err_cap, "DFlash2 missing/invalid BF16 tensor: %s", name);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N = (uint32_t)tv.shape[0], K = (uint32_t)tv.shape[1];
    if ((N & 15u) != 0u || (K & 31u) != 0u) return SF_ERR_UNSUPPORTED;
    const uint32_t nt_cnt = N >> 4u, ng = K >> 5u;
    const size_t wb = is_affine4 ? ((size_t)nt_cnt * ng * 64u * 4u) : ((size_t)N * K);
    const size_t sb = is_affine4 ? ((size_t)nt_cnt * ng * 16u * 4u) : ((size_t)N * ng * 2u);
    SfStatus s = ctx->ensure_dev(tv.nbytes, err, err_cap);
    if (s != SF_OK) return s;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, wb), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sb), err, err_cap);
    if ((s = ctx->stage_tv_parallel_to_dev_async(&tv, ctx->d_raw, stream, err, err_cap)) != SF_OK) return s;
    if (is_affine4) {
        q4_df_quant_affine4_kernel<<<dim3(nt_cnt, ng), 32u, 0, stream>>>((const uint16_t *)ctx->d_raw, (uint32_t *)dw, (uint32_t *)ds, K, ng);
        out_p->kind = Q4_PROJ_AFFINE4_W32_TILED;
    } else {
        q4_df_quant_i8_tiled_kernel<<<dim3(nt_cnt, ng), 32u, 0, stream>>>((const uint16_t *)ctx->d_raw, (uint64_t *)dw, (uint16_t *)ds, K, ng);
        out_p->kind = Q4_PROJ_INT8_W32_TILED;
    }
    out_p->K = K; out_p->N = N; out_p->w = dw; out_p->suh = ds;
    if (total_bytes != nullptr) *total_bytes += wb + sb;
    return SF_OK;
}

static inline SfStatus q4_df_upload_affine4_gpu(const Q4StIndex *st, const char *name, Q4DevProj *out_p, Q4FastLoadCtx *ctx, hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap)
{ return q4_df_upload_quant_gpu(st, name, 1, out_p, ctx, stream, total_bytes, err, err_cap); }
static inline SfStatus q4_df_upload_int8_tiled_gpu(const Q4StIndex *st, const char *name, Q4DevProj *out_p, Q4FastLoadCtx *ctx, hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap)
{ return q4_df_upload_quant_gpu(st, name, 0, out_p, ctx, stream, total_bytes, err, err_cap); }

#endif /* Q4_HIP_FAST_LOAD_HPP */
