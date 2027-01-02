#pragma once
/*
 * q4_tp2_hc_load.hpp — Lossless GPU HC FP16 WMMA-pack kernels and double-buffered pinned-DMA
 * async staging helpers for zero-stall TP=2 weight loading.
 */

#include <atomic>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint32_t Q4_TP2_LD_THREADS = 8u;
static constexpr size_t   Q4_TP2_HC_BUF_BYTES = 9u * 1024u * 1024u;
static constexpr size_t   Q4_TP2_TBL_BUF_BYTES = 2u * 1024u * 1024u;
static constexpr size_t   Q4_TP2_PROJ_BUF_BYTES = 16u * 1024u * 1024u;

struct Q4Tp2LoadPool {
    pthread_t        threads[Q4_TP2_LD_THREADS];
    uint32_t         started, gen, active, n_items;
    int              stop;
    pthread_mutex_t  mu;
    pthread_cond_t   cv_work, cv_done;
    void           (*fn)(void *, uint32_t, uint32_t);
    void            *ctx;
    std::atomic<uint32_t> next_item;

    static void *worker(void *arg) {
        Q4Tp2LoadPool *p = static_cast<Q4Tp2LoadPool *>(arg);
        uint32_t seen = 0u;
        for (;;) {
            pthread_mutex_lock(&p->mu);
            while (!p->stop && p->gen == seen) pthread_cond_wait(&p->cv_work, &p->mu);
            if (p->stop) { pthread_mutex_unlock(&p->mu); return nullptr; }
            seen = p->gen;
            auto f = p->fn; void *c = p->ctx; uint32_t n = p->n_items;
            pthread_mutex_unlock(&p->mu);
            for (;;) {
                uint32_t i = p->next_item.fetch_add(1u, std::memory_order_relaxed);
                if (i >= n) break;
                f(c, i, n);
            }
            pthread_mutex_lock(&p->mu);
            if (--p->active == 0u) pthread_cond_signal(&p->cv_done);
            pthread_mutex_unlock(&p->mu);
        }
    }

    void init() {
        memset(this, 0, sizeof(*this));
        pthread_mutex_init(&mu, nullptr);
        pthread_cond_init(&cv_work, nullptr);
        pthread_cond_init(&cv_done, nullptr);
        for (uint32_t i = 0u; i < Q4_TP2_LD_THREADS; ++i) {
            if (pthread_create(&threads[i], nullptr, worker, this) != 0) break;
            ++started;
        }
    }

    void run(uint32_t n, void (*f)(void *, uint32_t, uint32_t), void *c) {
        if (n == 0u) return;
        if (started == 0u || n == 1u) {
            for (uint32_t i = 0u; i < n; ++i) f(c, i, n);
            return;
        }
        pthread_mutex_lock(&mu);
        fn = f; ctx = c; n_items = n;
        next_item.store(0u, std::memory_order_relaxed);
        active = started; ++gen;
        pthread_cond_broadcast(&cv_work);
        while (active > 0u) pthread_cond_wait(&cv_done, &mu);
        pthread_mutex_unlock(&mu);
    }

    void destroy() {
        if (started > 0u) {
            pthread_mutex_lock(&mu);
            stop = 1; pthread_cond_broadcast(&cv_work);
            pthread_mutex_unlock(&mu);
            for (uint32_t i = 0u; i < started; ++i) pthread_join(threads[i], nullptr);
            started = 0u;
        }
        pthread_cond_destroy(&cv_done);
        pthread_cond_destroy(&cv_work);
        pthread_mutex_destroy(&mu);
    }
};

static __device__ __forceinline__ uint4 q4_tp2_bf16_u4_to_f16_u4(uint4 raw) {
    auto cvt2 = [](uint32_t p) -> uint32_t {
        const float f0 = __uint_as_float((p & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(p & 0xFFFF0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        return *reinterpret_cast<const uint32_t *>(&h);
    };
    return make_uint4(cvt2(raw.x), cvt2(raw.y), cvt2(raw.z), cvt2(raw.w));
}

/*
 * Lossless GPU HC down [n_down, 8192] BF16/F16 -> GFX12 FP16 WMMA 16x16x16 packed layout.
 *   Rows 0..255: [p=0..15][k16=0..511][lane_out=0..31] x 8 FP16 (512B coalesced per k16 step).
 *   Rows 256..n_down-1 (inject): flat row-major FP16 at row*8192*2B.
 */
__global__ void __launch_bounds__(256) q4_tp2_hc_pack_down_f16_k(
    const uint16_t *__restrict__ src, uint16_t *__restrict__ dn_f16_pk,
    uint32_t n_down, int is_f16
) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = tid >> 10u, k8 = tid & 1023u;
    if (row >= n_down) return;
    const uint4 raw = reinterpret_cast<const uint4 *>(src)[tid];
    const uint4 out = is_f16 ? raw : q4_tp2_bf16_u4_to_f16_u4(raw);
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(dn_f16_pk);
    if (row < 256u) {
        const uint32_t p = row >> 4u, wm_c = row & 15u;
        const uint32_t k16 = k8 >> 1u, khalf = k8 & 1u;
        const uint32_t lane_out = (khalf << 4u) | wm_c;
        dst[((size_t)p * 512u + k16) * 32u + lane_out] = out;
    } else {
        dst[tid] = out;
    }
}

/*
 * Lossless GPU HC up [8192, 256] BF16/F16 -> GFX12 FP16 WMMA 16x16x16 packed layout.
 *   [q*16 + p][s*32 + dp][b_half=0..1][lane_out=0..31] x 8 FP16 (1024B coalesced per (q,p,s,dp)).
 */
__global__ void __launch_bounds__(256) q4_tp2_hc_pack_up_f16_k(
    const uint16_t *__restrict__ src, uint16_t *__restrict__ up_f16_pk, int is_f16
) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = tid >> 5u, k8 = tid & 31u;
    if (row >= 8192u) return;
    const uint4 raw = reinterpret_cast<const uint4 *>(src)[tid];
    const uint4 out = is_f16 ? raw : q4_tp2_bf16_u4_to_f16_u4(raw);
    const uint32_t s = row >> 11u, dl = row & 2047u;
    const uint32_t q = dl >> 10u, dp = (dl >> 5u) & 31u, b_half = (dl >> 4u) & 1u, wm_c = dl & 15u;
    const uint32_t p = k8 >> 1u, khalf = k8 & 1u, lane_out = (khalf << 4u) | wm_c;
    const size_t idx = ((size_t)(q * 16u + p) * 128u + (size_t)(s * 32u + dp)) * 64u
                     + (size_t)b_half * 32u + lane_out;
    reinterpret_cast<uint4 *>(up_f16_pk)[idx] = out;
}

struct Q4Tp2PinnedSlab {
    uint8_t   *buf[2];
    size_t     cap, used;
    hipEvent_t ev[2];
    uint8_t    armed[2];
    uint32_t   cur;

    SfStatus init(size_t bytes, char *err, size_t err_cap) {
        memset(this, 0, sizeof(*this));
        cap = bytes;
        for (int b = 0; b < 2; ++b) {
            Q4_HIP_CK(hipHostMalloc((void **)&buf[b], bytes, 0), err, err_cap);
            Q4_HIP_CK(hipEventCreateWithFlags(&ev[b], hipEventDisableTiming), err, err_cap);
        }
        return SF_OK;
    }

    SfStatus acquire(size_t nb, hipStream_t stream, uint8_t **out_ptr, char *err, size_t err_cap) {
        const size_t al = (nb + 63u) & ~size_t(63u);
        if (al > cap) { snprintf(err, err_cap, "pinned slab %zu > cap %zu", al, cap); return SF_ERR_OUT_OF_MEMORY; }
        if (used + al > cap) {
            Q4_HIP_CK(hipEventRecord(ev[cur], stream), err, err_cap);
            armed[cur] = 1u;
            cur ^= 1u;
            if (armed[cur]) { Q4_HIP_CK(hipEventSynchronize(ev[cur]), err, err_cap); armed[cur] = 0u; }
            used = 0u;
        }
        *out_ptr = buf[cur] + used;
        used += al;
        return SF_OK;
    }

    void destroy() {
        for (int b = 0; b < 2; ++b) {
            if (armed[b]) (void)hipEventSynchronize(ev[b]);
            if (ev[b] != nullptr) (void)hipEventDestroy(ev[b]);
            if (buf[b] != nullptr) (void)hipHostFree(buf[b]);
        }
        memset(this, 0, sizeof(*this));
    }
};

struct Q4Tp2HcScratch {
    uint8_t       *bf16_buf[2];
    uint16_t      *d_bf16_tmp;
    hipEvent_t     ev[2];
    uint8_t        armed[2];
    uint32_t       cur;
    Q4Tp2PinnedSlab tbl;
    Q4Tp2PinnedSlab proj;

    SfStatus init(char *err, size_t err_cap) {
        memset(this, 0, sizeof(*this));
        for (int b = 0; b < 2; ++b) {
            Q4_HIP_CK(hipHostMalloc((void **)&bf16_buf[b], Q4_TP2_HC_BUF_BYTES, 0), err, err_cap);
            Q4_HIP_CK(hipEventCreateWithFlags(&ev[b], hipEventDisableTiming), err, err_cap);
        }
        Q4_HIP_CK(hipMalloc((void **)&d_bf16_tmp, Q4_TP2_HC_BUF_BYTES), err, err_cap);
        SfStatus s = tbl.init(Q4_TP2_TBL_BUF_BYTES, err, err_cap);
        if (s != SF_OK) return s;
        return proj.init(Q4_TP2_PROJ_BUF_BYTES, err, err_cap);
    }

    void destroy() {
        for (int b = 0; b < 2; ++b) {
            if (armed[b]) (void)hipEventSynchronize(ev[b]);
            if (ev[b] != nullptr) (void)hipEventDestroy(ev[b]);
            if (bf16_buf[b] != nullptr) (void)hipHostFree(bf16_buf[b]);
        }
        if (d_bf16_tmp != nullptr) (void)hipFree(d_bf16_tmp);
        tbl.destroy();
        proj.destroy();
        memset(this, 0, sizeof(*this));
    }
};

static SfStatus q4_tp2_fast_upload_async(
    const void *src, size_t nbytes, void **out_dev, size_t *total_bytes,
    hipStream_t stream, char *err, size_t err_cap
) {
    void *d = nullptr;
    Q4_HIP_CK(hipMalloc(&d, nbytes), err, err_cap);
    Q4_HIP_CK(hipMemcpyAsync(d, src, nbytes, hipMemcpyHostToDevice, stream), err, err_cap);
    *out_dev = d;
    if (total_bytes != nullptr) *total_bytes += nbytes;
    return SF_OK;
}

static SfStatus q4_tp2_fast_upload_raw_chunked(
    Q4Tp2LoadPool *pool, Q4Tp2PinnedSlab *slab, const uint8_t *src, size_t nbytes,
    void **out_dev, size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    void *d = nullptr;
    Q4_HIP_CK(hipMalloc(&d, nbytes), err, err_cap);
    const size_t max_ch = slab->cap >> 1u;
    size_t off = 0u;
    while (off < nbytes) {
        const size_t take = ((nbytes - off) < max_ch) ? (nbytes - off) : max_ch;
        uint8_t *stg = nullptr;
        SfStatus s = slab->acquire(take, stream, &stg, err, err_cap);
        if (s != SF_OK) { (void)hipFree(d); return s; }
        if (take >= 262144u && pool != nullptr) {
            struct CpJob { const uint8_t *s; uint8_t *d; size_t n; } cj{ src + off, stg, take };
            pool->run(8u, [](void *c, uint32_t i, uint32_t n) {
                CpJob *j = static_cast<CpJob *>(c);
                const size_t b0 = (j->n * i) / n, b1 = (j->n * (i + 1u)) / n;
                if (b1 > b0) memcpy(j->d + b0, j->s + b0, b1 - b0);
            }, &cj);
        } else {
            memcpy(stg, src + off, take);
        }
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)d + off, stg, take, hipMemcpyHostToDevice, stream), err, err_cap);
        off += take;
    }
    *out_dev = d;
    if (total_bytes != nullptr) *total_bytes += nbytes;
    return SF_OK;
}

static SfStatus q4_tp2_fast_upload_f32_vec(
    Q4Tp2PinnedSlab *slab, const Q4StIndex *st, const char *suffix, uint32_t offset, uint32_t count,
    int centred_norm, float **out_dev, size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    Q4TensorView tv{};
    if (!q4_st_find_lm(st, suffix, &tv)) { snprintf(err, err_cap, "missing tensor: %s", suffix); return SF_ERR_WEIGHTS; }
    size_t full_n = 1u;
    for (uint32_t i = 0u; i < tv.ndim; ++i) full_n *= (size_t)tv.shape[i];
    if ((size_t)offset + count > full_n) { snprintf(err, err_cap, "tensor %s slice OOB", suffix); return SF_ERR_WEIGHTS; }
    const int add_one = (centred_norm && st->norms_around_one == 0u) ? 1 : 0;
    const size_t out_b = (size_t)count * sizeof(float);
    uint8_t *stg = nullptr;
    SfStatus s = slab->acquire(out_b, stream, &stg, err, err_cap);
    if (s != SF_OK) return s;
    if (offset == 0u && count == full_n) {
        if ((s = q4_st_read_f32(&tv, reinterpret_cast<float *>(stg), full_n, add_one)) != SF_OK) return s;
    } else {
        std::vector<float> tmp(full_n);
        if ((s = q4_st_read_f32(&tv, tmp.data(), full_n, add_one)) != SF_OK) return s;
        memcpy(stg, tmp.data() + offset, out_b);
    }
    void *dev = nullptr;
    if ((s = q4_tp2_fast_upload_async(stg, out_b, &dev, total_bytes, stream, err, err_cap)) != SF_OK) return s;
    *out_dev = (float *)dev;
    return SF_OK;
}

static SfStatus q4_tp2_fast_load_hc(
    Q4Tp2LoadPool *pool, Q4Tp2HcScratch *hs, const Q4StIndex *st, const char *prefix,
    int has_inject, Q4DevHc *hc, size_t *bytes, hipStream_t stream, char *err, size_t err_cap
) {
    char key[256];
    memset(&hc->w10, 0, sizeof(hc->w10));
    hc->has_inject = (uint32_t)has_inject;
    snprintf(key, sizeof(key), "%s.hc_norm.weight", prefix);
    SfStatus s = q4_tp2_fast_upload_f32_vec(&hs->tbl, st, key, 0u, 8192u, 1, &hc->hc_norm, bytes, stream, err, err_cap);
    if (s != SF_OK) return s;

    Q4TensorView tv_dn{}, tv_up{}, tv_inj{};
    snprintf(key, sizeof(key), "%s.input_mix_weight_down.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_dn) || tv_dn.ndim != 2u || tv_dn.shape[0] != 256u || tv_dn.shape[1] != 8192u) {
        snprintf(err, err_cap, "missing/invalid HC down tensor: %s", key); return SF_ERR_WEIGHTS;
    }
    snprintf(key, sizeof(key), "%s.input_mix_weight_up.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_up) || tv_up.ndim != 2u || tv_up.shape[0] != 8192u || tv_up.shape[1] != 256u) {
        snprintf(err, err_cap, "missing/invalid HC up tensor: %s", key); return SF_ERR_WEIGHTS;
    }
    if (has_inject) {
        snprintf(key, sizeof(key), "%s.block_inject_weight.weight", prefix);
        if (!q4_st_find_lm(st, key, &tv_inj) || tv_inj.ndim != 2u || tv_inj.shape[0] != 4u || tv_inj.shape[1] != 8192u) {
            snprintf(err, err_cap, "missing/invalid HC inject tensor: %s", key); return SF_ERR_WEIGHTS;
        }
    }
    const bool ok_dt = (tv_dn.dtype == Q4_DTYPE_BF16 || tv_dn.dtype == Q4_DTYPE_F16)
                    && tv_up.dtype == tv_dn.dtype && (!has_inject || tv_inj.dtype == tv_dn.dtype);
    if (!ok_dt) { snprintf(err, err_cap, "unsupported HC dtype for %s", prefix); return SF_ERR_WEIGHTS; }

    const uint32_t sl = hs->cur; hs->cur ^= 1u;
    if (hs->armed[sl]) { Q4_HIP_CK(hipEventSynchronize(hs->ev[sl]), err, err_cap); hs->armed[sl] = 0u; }
    const uint32_t n_down = has_inject ? 260u : 256u;
    const size_t dn_b = (size_t)n_down * 8192u * 2u, up_b = 8192u * 256u * 2u;
    uint8_t *hb = hs->bf16_buf[sl];
    struct HcCopyJob { const uint8_t *dn, *inj, *up; uint8_t *dst; int has_inj; size_t dn_b; } cj{
        tv_dn.data, tv_inj.data, tv_up.data, hb, has_inject, dn_b
    };
    pool->run(8u, [](void *c, uint32_t i, uint32_t) {
        HcCopyJob *j = static_cast<HcCopyJob *>(c);
        if (i < 4u) {
            const size_t ch = (256u * 8192u * 2u) / 4u;
            memcpy(j->dst + i * ch, j->dn + i * ch, ch);
            if (i == 3u && j->has_inj) memcpy(j->dst + 256u * 8192u * 2u, j->inj, 4u * 8192u * 2u);
        } else {
            const size_t ch = (8192u * 256u * 2u) / 4u;
            memcpy(j->dst + j->dn_b + (i - 4u) * ch, j->up + (i - 4u) * ch, ch);
        }
    }, &cj);

    void *p0 = nullptr, *p2 = nullptr;
    Q4_HIP_CK(hipMalloc(&p0, dn_b), err, err_cap);
    Q4_HIP_CK(hipMalloc(&p2, up_b), err, err_cap);
    Q4_HIP_CK(hipMemcpyAsync(hs->d_bf16_tmp, hb, dn_b + up_b, hipMemcpyHostToDevice, stream), err, err_cap);
    Q4_HIP_CK(hipEventRecord(hs->ev[sl], stream), err, err_cap);
    hs->armed[sl] = 1u;

    const int is_f16 = (tv_dn.dtype == Q4_DTYPE_F16) ? 1 : 0;
    q4_tp2_hc_pack_down_f16_k<<<n_down * 4u, 256u, 0, stream>>>(
        hs->d_bf16_tmp, (uint16_t *)p0, n_down, is_f16);
    q4_tp2_hc_pack_up_f16_k<<<1024u, 256u, 0, stream>>>(
        hs->d_bf16_tmp + (size_t)n_down * 8192u, (uint16_t *)p2, is_f16);

    if (bytes != nullptr) *bytes += dn_b + up_b;
    hc->w10.dn_q = (int8_t *)p0; hc->w10.dn_sc = nullptr;
    hc->w10.up_q = (int8_t *)p2; hc->w10.up_sc = nullptr;
    hc->w10.n_down = n_down;
    return SF_OK;
}

static SfStatus q4_tp2_fast_upload_proj(
    Q4Tp2LoadPool *pool, Q4Tp2PinnedSlab *slab, const Q4StIndex *st,
    const char *base_suffix, int is_lm_prefixed,
    const Q4SliceSpan *col_spans, uint32_t num_col_spans,
    uint32_t row_start, uint32_t row_count,
    Q4DevProj *out_p, size_t *total_bytes, hipStream_t stream, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    auto find_sub = [&](const char *ext, Q4TensorView *v) -> int {
        char key[256];
        snprintf(key, sizeof(key), "%s.%s", base_suffix, ext);
        return is_lm_prefixed ? q4_st_find_lm(st, key, v) : q4_st_find(st, key, v);
    };

    Q4TensorView tv_tr{}, tv_suh{}, tv_svh{};
    if (find_sub("trellis", &tv_tr) && find_sub("suh", &tv_suh) && find_sub("svh", &tv_svh)) {
        if (tv_tr.ndim != 3u) { snprintf(err, err_cap, "unexpected EXL3 ndim=%u for %s", tv_tr.ndim, base_suffix); return SF_ERR_WEIGHTS; }
        const uint32_t kt_full = (uint32_t)tv_tr.shape[0], nt_full = (uint32_t)tv_tr.shape[1];
        const uint32_t k_bits = (uint32_t)(tv_tr.shape[2] / 16u);
        const uint32_t K_full = kt_full * 16u, N_full = nt_full * 16u;
        const size_t tile_bytes = (size_t)tv_tr.shape[2] * 2u;
        const uint32_t k0 = (row_count > 0u) ? row_start : 0u, K_out = (row_count > 0u) ? row_count : K_full;
        const uint32_t kt0 = k0 / 16u, kt_out = K_out / 16u;
        Q4SliceSpan full_col = { 0u, N_full };
        if (col_spans == nullptr || num_col_spans == 0u) { col_spans = &full_col; num_col_spans = 1u; }
        uint32_t N_out = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) N_out += col_spans[s].count;
        const uint32_t nt_out = N_out / 16u;
        out_p->kind = Q4_PROJ_EXL3; out_p->K = K_out; out_p->N = N_out;
        out_p->k_bits = k_bits; out_p->mul1_code = 0x83DCD12Du;

        SfStatus st_u = SF_OK;
        if (kt0 == 0u && kt_out == kt_full && num_col_spans == 1u
            && col_spans[0].start == 0u && col_spans[0].count == N_full) {
            st_u = q4_tp2_fast_upload_raw_chunked(pool, slab, tv_tr.data, tv_tr.nbytes, &out_p->w, total_bytes, stream, err, err_cap);
        } else {
            const size_t row_b = (size_t)nt_out * tile_bytes, out_b = (size_t)kt_out * row_b;
            void *dw = nullptr;
            Q4_HIP_CK(hipMalloc(&dw, out_b), err, err_cap);
            const size_t max_ch = slab->cap >> 1u;
            uint32_t kt_ch = (row_b > 0u && max_ch >= row_b) ? (uint32_t)(max_ch / row_b) : 1u;
            if (kt_ch == 0u) kt_ch = 1u;
            for (uint32_t kb = 0u; kb < kt_out; kb += kt_ch) {
                const uint32_t cur_kt = ((kt_out - kb) < kt_ch) ? (kt_out - kb) : kt_ch;
                const size_t ch_b = (size_t)cur_kt * row_b;
                uint8_t *stg = nullptr;
                if ((st_u = slab->acquire(ch_b, stream, &stg, err, err_cap)) != SF_OK) { (void)hipFree(dw); return st_u; }
                struct TrJob {
                    const uint8_t *src; uint8_t *dst; const Q4SliceSpan *sp;
                    uint32_t nsp, kt0, kb, nt_full, nt_out; size_t tb, row_b;
                } tj{ tv_tr.data, stg, col_spans, num_col_spans, kt0, kb, nt_full, nt_out, tile_bytes, row_b };
                auto do_row = [](void *c, uint32_t i, uint32_t) {
                    TrJob *j = static_cast<TrJob *>(c);
                    const uint8_t *sr = j->src + (size_t)(j->kt0 + j->kb + i) * j->nt_full * j->tb;
                    uint8_t *dr = j->dst + (size_t)i * j->row_b;
                    size_t doff = 0u;
                    for (uint32_t s = 0u; s < j->nsp; ++s) {
                        const size_t nb = (size_t)(j->sp[s].count / 16u) * j->tb;
                        memcpy(dr + doff, sr + (size_t)(j->sp[s].start / 16u) * j->tb, nb);
                        doff += nb;
                    }
                };
                if (ch_b >= 262144u && pool != nullptr && cur_kt > 1u) pool->run(cur_kt, do_row, &tj);
                else for (uint32_t i = 0u; i < cur_kt; ++i) do_row(&tj, i, cur_kt);
                Q4_HIP_CK(hipMemcpyAsync((uint8_t *)dw + (size_t)kb * row_b, stg, ch_b, hipMemcpyHostToDevice, stream), err, err_cap);
            }
            out_p->w = dw;
            if (total_bytes != nullptr) *total_bytes += out_b;
        }
        if (st_u != SF_OK) return st_u;
        uint8_t *stg = nullptr;
        const size_t suh_b = (size_t)K_out * 2u, svh_b = (size_t)N_out * 2u;
        if ((st_u = slab->acquire(suh_b, stream, &stg, err, err_cap)) != SF_OK) return st_u;
        memcpy(stg, tv_suh.data + (size_t)k0 * 2u, suh_b);
        if ((st_u = q4_tp2_fast_upload_async(stg, suh_b, &out_p->suh, total_bytes, stream, err, err_cap)) != SF_OK) return st_u;
        if ((st_u = slab->acquire(svh_b, stream, &stg, err, err_cap)) != SF_OK) return st_u;
        size_t off_n = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) {
            const size_t nb = (size_t)col_spans[s].count * 2u;
            memcpy(stg + off_n, tv_svh.data + (size_t)col_spans[s].start * 2u, nb);
            off_n += nb;
        }
        return q4_tp2_fast_upload_async(stg, svh_b, &out_p->svh, total_bytes, stream, err, err_cap);
    }

    Q4TensorView tv_w{};
    if (find_sub("weight", &tv_w) && tv_w.ndim == 2u) {
        const uint32_t N_full = (uint32_t)tv_w.shape[0], K_full = (uint32_t)tv_w.shape[1];
        const uint32_t k0 = (row_count > 0u) ? row_start : 0u, K_out = (row_count > 0u) ? row_count : K_full;
        Q4SliceSpan full_col = { 0u, N_full };
        if (col_spans == nullptr || num_col_spans == 0u) { col_spans = &full_col; num_col_spans = 1u; }
        uint32_t N_out = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) N_out += col_spans[s].count;
        out_p->kind = (tv_w.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
        out_p->K = K_out; out_p->N = N_out;
        const size_t out_b = (size_t)N_out * K_out * 2u;
        if (k0 == 0u && K_out == K_full && num_col_spans == 1u) {
            return q4_tp2_fast_upload_raw_chunked(pool, slab, tv_w.data + (size_t)col_spans[0].start * K_full * 2u,
                                                  out_b, &out_p->w, total_bytes, stream, err, err_cap);
        }
        if (out_b <= (slab->cap >> 1u)) {
            uint8_t *stg = nullptr;
            SfStatus s = slab->acquire(out_b, stream, &stg, err, err_cap);
            if (s != SF_OK) return s;
            uint32_t dr = 0u;
            for (uint32_t sp = 0u; sp < num_col_spans; ++sp) {
                for (uint32_t r = 0u; r < col_spans[sp].count; ++r)
                    memcpy(stg + (size_t)(dr + r) * K_out * 2u,
                           tv_w.data + ((size_t)(col_spans[sp].start + r) * K_full + k0) * 2u, (size_t)K_out * 2u);
                dr += col_spans[sp].count;
            }
            return q4_tp2_fast_upload_async(stg, out_b, &out_p->w, total_bytes, stream, err, err_cap);
        }
    }
    return q4_upload_proj(st, base_suffix, is_lm_prefixed, col_spans, num_col_spans, row_start, row_count, out_p, total_bytes, err, err_cap);
}

static inline SfStatus q4_tp2_mock_step(
    Q4Backend *be, const SfStepInput *in, SfStepOutput *out,
    SfStepTelemetry *opt_tel, uint64_t t0, uint64_t (*now_ns)(void)
) {
    const int want_topk = (in->flags & SF_STEP_FLAG_RETURN_TOPK) != 0u;
    const int all_rows = (in->flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0u;
    const int no_logits = (in->flags & SF_STEP_FLAG_PREFILL_NO_LOGITS) != 0u;
    const int is_verify = (in->mode == SF_STEP_VERIFY_REPLAY);
    uint32_t ro = 0u, tr = 0u;
    for (uint32_t b = 0u; b < in->num_slots; ++b) {
        uint32_t rc = in->row_counts[b], last_tok = 0u;
        for (uint32_t r = 0u; r < rc; ++r) {
            uint32_t tok = (in->token_ids[ro + r] * 2654435761u + in->pos_offsets[b] + r) % be->cfg.vocab_size;
            last_tok = tok;
            if (is_verify) out->out_tokens[ro + r] = tok;
            if (want_topk && (is_verify || all_rows || r + 1u == rc)) {
                for (uint32_t k = 0u; k < in->top_k; ++k) {
                    out->out_top_ids[(size_t)tr * in->top_k + k] = (tok + k) % be->cfg.vocab_size;
                    out->out_top_logits[(size_t)tr * in->top_k + k] = 10.0f - (float)k;
                }
                out->out_row_lse[tr++] = 10.45f;
            }
        }
        if (!is_verify) {
            be->slots[in->slot_ids[b]].seq_len = in->pos_offsets[b] + rc;
            be->slots[in->slot_ids[b]].prefill_no_logits = (uint8_t)no_logits;
            if (!no_logits) out->out_tokens[b] = last_tok;
        }
        ro += rc;
    }
    if (opt_tel != nullptr) { opt_tel->core_host_ns = now_ns() - t0; opt_tel->total_launches = 1u; }
    return SF_OK;
}
