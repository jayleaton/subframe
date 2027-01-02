/*
 * q4_tp2_df_stage.hpp — Double-buffered pinned staging + parallel pread page-cache
 * prefetcher (zero mmap_lock contention with hipHostMalloc) + parallel H2D uploader for DFlash2.
 */
#ifndef Q4_TP2_DF_STAGE_HPP
#define Q4_TP2_DF_STAGE_HPP

#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

/* Double-buffered pinned staging + parallel pread prefetcher + 4-thread H2D copy. */
struct Q4Tp2DfStage {
    static constexpr size_t kSlabCap = 4u * 1024u * 1024u;
    static constexpr size_t kPfChunk = 1u * 1024u * 1024u;
    uint8_t   *buf[2];
    hipEvent_t ev[2];
    uint8_t    armed[2];
    uint32_t   cur;
    size_t     used;
    uint16_t  *d_tmp;
    size_t     d_tmp_cap;
    pthread_t  pf_thr[8];
    uint32_t   pf_started;
    char       pf_path[1024];
    size_t     pf_size;
    uint64_t   pf_chunks;
    uint32_t   pf_stride;
    std::atomic<uint64_t> pf_next;
    std::atomic<int>      pf_stop;
    pthread_t  cp_thr[4];
    uint32_t   cp_started, cp_gen, cp_active;
    int        cp_stop;
    pthread_mutex_t cp_mu;
    pthread_cond_t  cp_go, cp_done;
    const uint8_t  *cp_src;
    uint8_t        *cp_dst;
    size_t          cp_n;
    std::atomic<uint32_t> cp_idx;

    static void *pf_worker(void *arg) {
        Q4Tp2DfStage *s = static_cast<Q4Tp2DfStage *>(arg);
        const int fd = open(s->pf_path, O_RDONLY);
        if (fd < 0) return nullptr;
#ifdef POSIX_FADV_SEQUENTIAL
        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        void *tmp = malloc(kPfChunk);
        if (tmp == nullptr) { close(fd); return nullptr; }
        for (;;) {
            if (s->pf_stop.load(std::memory_order_relaxed) != 0) break;
            const uint64_t c = s->pf_next.fetch_add((uint64_t)s->pf_stride, std::memory_order_relaxed);
            if (c >= s->pf_chunks) break;
            const size_t off = (size_t)(c * kPfChunk);
            const size_t take = (s->pf_size - off > kPfChunk) ? kPfChunk : (s->pf_size - off);
            size_t done = 0u;
            while (done < take && s->pf_stop.load(std::memory_order_relaxed) == 0) {
                ssize_t r = pread(fd, tmp, take - done, (off_t)(off + done));
                if (r <= 0) break;
                done += (size_t)r;
            }
        }
        free(tmp);
        close(fd);
        return nullptr;
    }

    static void *cp_worker(void *arg) {
        Q4Tp2DfStage *s = static_cast<Q4Tp2DfStage *>(arg);
        uint32_t seen = 0u;
        for (;;) {
            pthread_mutex_lock(&s->cp_mu);
            while (!s->cp_stop && s->cp_gen == seen) pthread_cond_wait(&s->cp_go, &s->cp_mu);
            if (s->cp_stop) { pthread_mutex_unlock(&s->cp_mu); return nullptr; }
            seen = s->cp_gen;
            const uint8_t *src = s->cp_src; uint8_t *dst = s->cp_dst; const size_t nb = s->cp_n;
            pthread_mutex_unlock(&s->cp_mu);
            const uint32_t i = s->cp_idx.fetch_add(1u, std::memory_order_relaxed);
            if (i < s->cp_started) {
                const size_t b0 = (nb * i) / s->cp_started, b1 = (nb * (i + 1u)) / s->cp_started;
                if (b1 > b0) memcpy(dst + b0, src + b0, b1 - b0);
            }
            pthread_mutex_lock(&s->cp_mu);
            if (--s->cp_active == 0u) pthread_cond_signal(&s->cp_done);
            pthread_mutex_unlock(&s->cp_mu);
        }
    }

    SfStatus init(const char *dir, const Q4StIndex *st, uint32_t tp_rank, uint32_t tp_size, char *err, size_t err_cap) {
        buf[0] = buf[1] = nullptr; ev[0] = ev[1] = nullptr; armed[0] = armed[1] = 0u;
        cur = 0u; used = 0u; d_tmp = nullptr; d_tmp_cap = 0u; pf_started = 0u;
        pf_path[0] = '\0'; pf_size = 0u; pf_chunks = 0u; pf_stride = 1u;
        pf_next.store(0u, std::memory_order_relaxed); pf_stop.store(0, std::memory_order_relaxed);
        cp_started = 0u; cp_gen = 0u; cp_active = 0u; cp_stop = 0;
        pthread_mutex_init(&cp_mu, nullptr); pthread_cond_init(&cp_go, nullptr); pthread_cond_init(&cp_done, nullptr);
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (pthread_create(&cp_thr[i], nullptr, cp_worker, this) != 0) break;
            ++cp_started;
        }
        size_t max_bf16 = 0u;
        if (st != nullptr) {
            for (uint32_t e = 0u; e < st->num_entries; ++e)
                if (st->entries[e].dtype == Q4_DTYPE_BF16 && st->entries[e].nbytes > max_bf16)
                    max_bf16 = st->entries[e].nbytes;
            if (dir != nullptr && st->num_shards > 0u && st->shards[0].filename != nullptr && st->shards[0].mmap.size > 0u) {
                int n = snprintf(pf_path, sizeof(pf_path), "%s/%s", dir, st->shards[0].filename);
                if (n > 0 && (size_t)n < sizeof(pf_path)) {
                    pf_size = st->shards[0].mmap.size;
                    pf_chunks = (pf_size + kPfChunk - 1u) / kPfChunk;
                    pf_stride = (tp_size > 1u) ? tp_size : 1u;
                    pf_next.store((uint64_t)(tp_rank % pf_stride), std::memory_order_relaxed);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (pthread_create(&pf_thr[i], nullptr, pf_worker, this) != 0) break;
                        ++pf_started;
                    }
                }
            }
        }
        if (max_bf16 > 0u) {
            Q4_HIP_CK(hipMalloc((void **)&d_tmp, max_bf16), err, err_cap);
            d_tmp_cap = max_bf16;
        }
        for (int b = 0; b < 2; ++b) {
            Q4_HIP_CK(hipHostMalloc((void **)&buf[b], kSlabCap, 0), err, err_cap);
            Q4_HIP_CK(hipEventCreateWithFlags(&ev[b], hipEventDisableTiming), err, err_cap);
        }
        return SF_OK;
    }

    SfStatus acquire(size_t nb, hipStream_t stream, uint8_t **out_ptr, char *err, size_t err_cap) {
        const size_t al = (nb + 63u) & ~size_t(63u);
        if (al > kSlabCap) return SF_ERR_OUT_OF_MEMORY;
        if (used + al > kSlabCap) {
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

    SfStatus stage_h2d(const void *src, size_t nb, void *dst_dev, hipStream_t stream, char *err, size_t err_cap) {
        for (size_t off = 0u; off < nb; ) {
            const size_t tk = ((nb - off) < kSlabCap) ? (nb - off) : kSlabCap;
            uint8_t *stg = nullptr;
            SfStatus s = acquire(tk, stream, &stg, err, err_cap);
            if (s != SF_OK) return s;
            if (tk >= 524288u && cp_started > 1u) {
                pthread_mutex_lock(&cp_mu);
                cp_src = (const uint8_t *)src + off; cp_dst = stg; cp_n = tk;
                cp_idx.store(0u, std::memory_order_relaxed);
                cp_active = cp_started; ++cp_gen;
                pthread_cond_broadcast(&cp_go);
                while (cp_active > 0u) pthread_cond_wait(&cp_done, &cp_mu);
                pthread_mutex_unlock(&cp_mu);
            } else {
                memcpy(stg, (const uint8_t *)src + off, tk);
            }
            Q4_HIP_CK(hipMemcpyAsync((uint8_t *)dst_dev + off, stg, tk, hipMemcpyHostToDevice, stream), err, err_cap);
            off += tk;
        }
        return SF_OK;
    }

    SfStatus upload_raw(const void *src, size_t nb, void **out_dev, size_t *vb, hipStream_t stream, char *err, size_t err_cap) {
        void *d = nullptr;
        Q4_HIP_CK(hipMalloc(&d, nb), err, err_cap);
        SfStatus s = stage_h2d(src, nb, d, stream, err, err_cap);
        if (s != SF_OK) { (void)hipFree(d); return s; }
        *out_dev = d;
        if (vb != nullptr) *vb += nb;
        return SF_OK;
    }

    SfStatus upload_norm(const Q4StIndex *st, const char *name, uint32_t n, float **out_dev, size_t *vb, hipStream_t stream, char *err, size_t err_cap) {
        Q4TensorView tv{};
        if (!q4_st_find(st, name, &tv)) { snprintf(err, err_cap, "DFlash2 missing norm: %s", name); return SF_ERR_WEIGHTS; }
        const size_t nb = (size_t)n * sizeof(float);
        uint8_t *stg = nullptr;
        SfStatus s = acquire(nb, stream, &stg, err, err_cap);
        if (s != SF_OK) return s;
        s = q4_st_read_f32(&tv, reinterpret_cast<float *>(stg), n, 0);
        if (s != SF_OK) return s;
        void *d = nullptr;
        Q4_HIP_CK(hipMalloc(&d, nb), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d, stg, nb, hipMemcpyHostToDevice, stream), err, err_cap);
        *out_dev = (float *)d;
        if (vb != nullptr) *vb += nb;
        return SF_OK;
    }

    SfStatus ensure_dtmp(size_t nb, hipStream_t stream, char *err, size_t err_cap) {
        if (d_tmp_cap >= nb) return SF_OK;
        if (d_tmp != nullptr) { (void)hipStreamSynchronize(stream); (void)hipFree(d_tmp); d_tmp = nullptr; }
        Q4_HIP_CK(hipMalloc((void **)&d_tmp, nb), err, err_cap);
        d_tmp_cap = nb;
        return SF_OK;
    }

    void destroy(hipStream_t stream) {
        pf_stop.store(1, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < pf_started; ++i) pthread_join(pf_thr[i], nullptr);
        pf_started = 0u;
        if (cp_started > 0u) {
            pthread_mutex_lock(&cp_mu); cp_stop = 1; pthread_cond_broadcast(&cp_go); pthread_mutex_unlock(&cp_mu);
            for (uint32_t i = 0u; i < cp_started; ++i) pthread_join(cp_thr[i], nullptr);
            cp_started = 0u;
        }
        pthread_cond_destroy(&cp_done); pthread_cond_destroy(&cp_go); pthread_mutex_destroy(&cp_mu);
        if (stream != nullptr) (void)hipStreamSynchronize(stream);
        if (d_tmp != nullptr) { (void)hipFree(d_tmp); d_tmp = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (ev[b] != nullptr) { (void)hipEventDestroy(ev[b]); ev[b] = nullptr; }
            if (buf[b] != nullptr) { (void)hipHostFree(buf[b]); buf[b] = nullptr; }
            armed[b] = 0u;
        }
    }
};

#endif /* Q4_TP2_DF_STAGE_HPP */
