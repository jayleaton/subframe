#pragma once
/*
 * q4_tp2_shard_prefetch.hpp — Sliding-window multi-threaded NVMe shard prefetcher
 * and async progressive byte-range page-cache evictor (POSIX_FADV_DONTNEED + MADV_DONTNEED)
 * so cold-start boot loads at full NVMe bandwidth without evicting warm PLE from RAM.
 */

#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

#include "q4_safetensors.h"

static constexpr uint32_t Q4_TP2_SHARD_PF_THREADS = 24u;
static constexpr size_t   Q4_TP2_SHARD_PF_CHUNK   = 2u * 1024u * 1024u;
static constexpr uint64_t Q4_TP2_SHARD_PF_WIN     = 2048ull; /* 4.0 GiB sliding prefetch window */

struct Q4Tp2ShardPfState {
    const Q4StIndex      *st;
    const char           *model_dir;
    uint64_t             *shard_chunks;
    uint64_t             *shard_base_chunk;
    uint64_t              total_chunks;
    std::atomic<uint64_t> next_chunk;
    std::atomic<uint64_t> chunk_limit;
    std::atomic<int>      stop;
    pthread_t             threads[Q4_TP2_SHARD_PF_THREADS];
    uint32_t              started;
    pthread_t             evict_thr;
    uint32_t              evict_started;
    int                   is_rank0;
    pthread_mutex_t       mu;
    pthread_cond_t        cv_pf;
    pthread_cond_t        cv_ev;
    uint32_t              evict_req;
    int                   sync_init;
    int                  *evict_fds;
    uint64_t             *evicted_off;
    uint32_t              num_layers;
    std::vector<uint64_t> after_min;     /* [si * num_layers + lid] */
    std::vector<uint64_t> layer_pf_end;  /* [lid] global chunk end for layer lid */
};

static void *q4_tp2_shard_pf_worker(void *arg) {
    Q4Tp2ShardPfState *pf = static_cast<Q4Tp2ShardPfState *>(arg);
    const uint32_t ns = pf->st->num_shards;
    int *fds = (int *)malloc((size_t)ns * sizeof(int));
    void *buf = malloc(Q4_TP2_SHARD_PF_CHUNK);
    if (fds == nullptr || buf == nullptr) { free(fds); free(buf); return nullptr; }
    for (uint32_t i = 0u; i < ns; ++i) {
        fds[i] = -1;
        if (pf->st->shards[i].filename != nullptr) {
            char spath[1024];
            int n = snprintf(spath, sizeof(spath), "%s/%s", pf->model_dir, pf->st->shards[i].filename);
            if (n > 0 && (size_t)n < sizeof(spath)) {
                fds[i] = open(spath, O_RDONLY);
#ifdef POSIX_FADV_SEQUENTIAL
                if (fds[i] >= 0) (void)posix_fadvise(fds[i], 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
            }
        }
    }
    for (;;) {
        if (pf->stop.load(std::memory_order_relaxed) != 0) break;
        const uint64_t cur = pf->next_chunk.load(std::memory_order_relaxed);
        if (cur >= pf->total_chunks) break;
        if (cur >= pf->chunk_limit.load(std::memory_order_acquire)) {
            pthread_mutex_lock(&pf->mu);
            while (pf->stop.load(std::memory_order_relaxed) == 0
                   && pf->next_chunk.load(std::memory_order_relaxed) >= pf->chunk_limit.load(std::memory_order_acquire)
                   && pf->next_chunk.load(std::memory_order_relaxed) < pf->total_chunks) {
                pthread_cond_wait(&pf->cv_pf, &pf->mu);
            }
            pthread_mutex_unlock(&pf->mu);
            continue;
        }
        const uint64_t c = pf->next_chunk.fetch_add(1ull, std::memory_order_relaxed);
        if (c >= pf->total_chunks) break;
        if (c >= pf->chunk_limit.load(std::memory_order_acquire)) {
            pthread_mutex_lock(&pf->mu);
            while (pf->stop.load(std::memory_order_relaxed) == 0
                   && c >= pf->chunk_limit.load(std::memory_order_acquire)) {
                pthread_cond_wait(&pf->cv_pf, &pf->mu);
            }
            pthread_mutex_unlock(&pf->mu);
            if (pf->stop.load(std::memory_order_relaxed) != 0) break;
        }
        uint64_t rem = c;
        uint32_t si = 0u;
        while (si < ns && rem >= pf->shard_chunks[si]) { rem -= pf->shard_chunks[si]; ++si; }
        if (si >= ns || fds[si] < 0) continue;
        const size_t fsz = pf->st->shards[si].mmap.size;
        const uint64_t off = rem * (uint64_t)Q4_TP2_SHARD_PF_CHUNK;
        if (off >= fsz) continue;
        const size_t take = (fsz - (size_t)off > Q4_TP2_SHARD_PF_CHUNK) ? Q4_TP2_SHARD_PF_CHUNK : (fsz - (size_t)off);
        size_t done = 0u;
        while (done < take && pf->stop.load(std::memory_order_relaxed) == 0) {
            ssize_t r = pread(fds[si], buf, take - done, (off_t)(off + done));
            if (r <= 0) break;
            done += (size_t)r;
        }
    }
    for (uint32_t i = 0u; i < ns; ++i) if (fds[i] >= 0) close(fds[i]);
    free(fds);
    free(buf);
    return nullptr;
}

static void *q4_tp2_shard_evict_worker(void *arg) {
    Q4Tp2ShardPfState *pf = static_cast<Q4Tp2ShardPfState *>(arg);
    const uint32_t ns = pf->st->num_shards;
    uint32_t done_l = 0u;
    for (;;) {
        pthread_mutex_lock(&pf->mu);
        while (pf->stop.load(std::memory_order_relaxed) == 0 && pf->evict_req <= done_l)
            pthread_cond_wait(&pf->cv_ev, &pf->mu);
        const uint32_t req = pf->evict_req;
        const int stopping = pf->stop.load(std::memory_order_relaxed);
        pthread_mutex_unlock(&pf->mu);
        if (req > done_l) {
            const uint32_t ev_l = req - 1u;
            for (uint32_t si = 0u; si < ns; ++si) {
                if (pf->shard_chunks[si] == 0ull || pf->st->shards[si].mmap.data == nullptr) continue;
                const uint64_t safe_end = pf->after_min[(size_t)si * pf->num_layers + ev_l] & ~4095ull;
                const uint64_t prev = pf->evicted_off[si];
                if (safe_end > prev + (64ull << 20)) {
                    const size_t len = (size_t)(safe_end - prev);
                    (void)madvise((void *)(pf->st->shards[si].mmap.data + prev), len, MADV_DONTNEED);
#ifdef POSIX_FADV_DONTNEED
                    if (pf->is_rank0 && pf->evict_fds != nullptr && pf->evict_fds[si] >= 0)
                        (void)posix_fadvise(pf->evict_fds[si], (off_t)prev, (off_t)len, POSIX_FADV_DONTNEED);
#endif
                    pf->evicted_off[si] = safe_end;
                }
            }
            done_l = req;
        }
        if (stopping != 0) break;
    }
    return nullptr;
}

static inline void q4_tp2_shard_pf_start(
    Q4Tp2ShardPfState *pf, const Q4StIndex *st, const char *model_dir, uint32_t num_layers, int is_rank0
) {
    pf->st = st; pf->model_dir = model_dir; pf->shard_chunks = nullptr; pf->shard_base_chunk = nullptr;
    pf->evict_fds = nullptr; pf->evicted_off = nullptr; pf->num_layers = num_layers;
    pf->total_chunks = 0ull; pf->next_chunk.store(0ull, std::memory_order_relaxed);
    pf->chunk_limit.store(Q4_TP2_SHARD_PF_WIN, std::memory_order_relaxed);
    pf->stop.store(0, std::memory_order_relaxed); pf->started = 0u;
    pf->evict_started = 0u; pf->is_rank0 = is_rank0; pf->evict_req = 0u; pf->sync_init = 0;
    if (st == nullptr || st->num_shards == 0u || num_layers == 0u) return;

    const uint32_t ns = st->num_shards;
    pf->shard_chunks = (uint64_t *)calloc(ns, sizeof(uint64_t));
    pf->shard_base_chunk = (uint64_t *)calloc(ns, sizeof(uint64_t));
    pf->evicted_off = (uint64_t *)calloc(ns, sizeof(uint64_t));
    pf->evict_fds = (int *)malloc((size_t)ns * sizeof(int));
    if (pf->shard_chunks == nullptr || pf->shard_base_chunk == nullptr
        || pf->evicted_off == nullptr || pf->evict_fds == nullptr) return;
    pthread_mutex_init(&pf->mu, nullptr);
    pthread_cond_init(&pf->cv_pf, nullptr);
    pthread_cond_init(&pf->cv_ev, nullptr);
    pf->sync_init = 1;

    for (uint32_t i = 0u; i < ns; ++i) {
        pf->evict_fds[i] = -1;
        if (st->shards[i].filename != nullptr && strstr(st->shards[i].filename, "vision") != nullptr) continue;
        if (st->shards[i].mmap.data != nullptr && st->shards[i].mmap.size > 0u)
            (void)madvise((void *)st->shards[i].mmap.data, st->shards[i].mmap.size, MADV_SEQUENTIAL);
        pf->shard_base_chunk[i] = pf->total_chunks;
        const uint64_t nc = (st->shards[i].mmap.size + Q4_TP2_SHARD_PF_CHUNK - 1u) / Q4_TP2_SHARD_PF_CHUNK;
        pf->shard_chunks[i] = nc;
        pf->total_chunks += nc;
        if (is_rank0 && model_dir != nullptr && st->shards[i].filename != nullptr) {
            char spath[1024];
            int n = snprintf(spath, sizeof(spath), "%s/%s", model_dir, st->shards[i].filename);
            if (n > 0 && (size_t)n < sizeof(spath)) pf->evict_fds[i] = open(spath, O_RDONLY);
        }
    }

    pf->after_min.assign((size_t)ns * num_layers, 0ull);
    std::vector<uint64_t> lmin((size_t)ns * num_layers, UINT64_MAX);
    std::vector<uint64_t> fmin(ns, UINT64_MAX);
    std::vector<uint64_t> dom_bytes((size_t)ns * num_layers, 0ull);
    std::vector<uint64_t> dom_end((size_t)ns * num_layers, 0ull);
    for (uint32_t e = 0u; e < st->num_entries; ++e) {
        const uint32_t si = st->entries[e].shard_idx;
        if (si >= ns || pf->shard_chunks[si] == 0ull) continue;
        const uint64_t o0 = (uint64_t)st->entries[e].data_offset;
        const uint64_t o1 = o0 + (uint64_t)st->entries[e].nbytes;
        const char *nm = st->entries[e].name;
        const char *lp = strstr(nm, "layers.");
        if (lp != nullptr) {
            const uint32_t lid = (uint32_t)atoi(lp + 7);
            if (lid < num_layers) {
                const size_t idx = (size_t)si * num_layers + lid;
                if (o0 < lmin[idx]) lmin[idx] = o0;
                dom_bytes[idx] += (uint64_t)st->entries[e].nbytes;
                if (o1 > dom_end[idx]) dom_end[idx] = o1;
            }
        } else if (strstr(nm, "lm_head") != nullptr || strstr(nm, "hyper_connection_mixer") != nullptr) {
            if (o0 < fmin[si]) fmin[si] = o0;
        }
    }
    for (uint32_t si = 0u; si < ns; ++si) {
        uint64_t suf = (fmin[si] < (uint64_t)st->shards[si].mmap.size) ? fmin[si] : (uint64_t)st->shards[si].mmap.size;
        for (int lid = (int)num_layers - 1; lid >= 0; --lid) {
            pf->after_min[(size_t)si * num_layers + (uint32_t)lid] = suf;
            const uint64_t cur_min = lmin[(size_t)si * num_layers + (uint32_t)lid];
            if (cur_min < suf) suf = cur_min;
        }
    }
    pf->layer_pf_end.assign(num_layers, Q4_TP2_SHARD_PF_WIN);
    uint64_t run_end = 0ull;
    for (uint32_t lid = 0u; lid < num_layers; ++lid) {
        uint32_t best_si = 0u; uint64_t best_b = 0ull;
        for (uint32_t si = 0u; si < ns; ++si) {
            const uint64_t b = dom_bytes[(size_t)si * num_layers + lid];
            if (b > best_b) { best_b = b; best_si = si; }
        }
        if (best_b > 0ull) {
            const uint64_t end_c = pf->shard_base_chunk[best_si]
                + ((dom_end[(size_t)best_si * num_layers + lid] + Q4_TP2_SHARD_PF_CHUNK - 1u) / Q4_TP2_SHARD_PF_CHUNK);
            if (end_c > run_end) run_end = end_c;
        }
        pf->layer_pf_end[lid] = run_end;
    }

    if (pthread_create(&pf->evict_thr, nullptr, q4_tp2_shard_evict_worker, pf) == 0) pf->evict_started = 1u;
    if (!is_rank0 || model_dir == nullptr || pf->total_chunks == 0ull) return;
    const uint64_t init_lim = (num_layers > 8u && pf->layer_pf_end[8] > Q4_TP2_SHARD_PF_WIN)
        ? pf->layer_pf_end[8] : Q4_TP2_SHARD_PF_WIN;
    pf->chunk_limit.store(init_lim, std::memory_order_release);
    for (uint32_t t = 0u; t < Q4_TP2_SHARD_PF_THREADS; ++t) {
        if (pthread_create(&pf->threads[t], nullptr, q4_tp2_shard_pf_worker, pf) != 0) break;
        pf->started += 1u;
    }
}

static inline void q4_tp2_shard_pf_step(Q4Tp2ShardPfState *pf, uint32_t layer_done, int is_rank0) {
    if (pf == nullptr || pf->st == nullptr || pf->evicted_off == nullptr || pf->after_min.empty()) return;
    uint64_t new_lim = 0ull;
    if (is_rank0 && !pf->layer_pf_end.empty()) {
        uint64_t target = (layer_done + 9u >= pf->num_layers)
            ? pf->total_chunks : (pf->layer_pf_end[layer_done + 8u] + 128ull);
        if (target > pf->total_chunks) target = pf->total_chunks;
        if (target > pf->chunk_limit.load(std::memory_order_relaxed)) {
            pf->chunk_limit.store(target, std::memory_order_release);
            new_lim = target;
        }
    }
    const uint32_t ev_req = (layer_done >= 2u) ? (layer_done - 1u) : 0u;
    if (pf->sync_init && (new_lim > 0ull || ev_req > 0u)) {
        pthread_mutex_lock(&pf->mu);
        if (ev_req > pf->evict_req) { pf->evict_req = ev_req; pthread_cond_signal(&pf->cv_ev); }
        if (new_lim > 0ull) pthread_cond_broadcast(&pf->cv_pf);
        pthread_mutex_unlock(&pf->mu);
    }
}

static inline void q4_tp2_shard_pf_stop(Q4Tp2ShardPfState *pf) {
    if (pf->sync_init) {
        pthread_mutex_lock(&pf->mu);
        pf->stop.store(1, std::memory_order_relaxed);
        pthread_cond_broadcast(&pf->cv_pf);
        pthread_cond_broadcast(&pf->cv_ev);
        pthread_mutex_unlock(&pf->mu);
    } else {
        pf->stop.store(1, std::memory_order_relaxed);
    }
    for (uint32_t t = 0u; t < pf->started; ++t) (void)pthread_join(pf->threads[t], nullptr);
    pf->started = 0u;
    if (pf->evict_started) { (void)pthread_join(pf->evict_thr, nullptr); pf->evict_started = 0u; }
    if (pf->sync_init) {
        pthread_cond_destroy(&pf->cv_ev);
        pthread_cond_destroy(&pf->cv_pf);
        pthread_mutex_destroy(&pf->mu);
        pf->sync_init = 0;
    }
    if (pf->evict_fds != nullptr && pf->st != nullptr) {
        for (uint32_t i = 0u; i < pf->st->num_shards; ++i)
            if (pf->evict_fds[i] >= 0) close(pf->evict_fds[i]);
    }
    free(pf->evict_fds); pf->evict_fds = nullptr;
    free(pf->evicted_off); pf->evicted_off = nullptr;
    free(pf->shard_base_chunk); pf->shard_base_chunk = nullptr;
    free(pf->shard_chunks); pf->shard_chunks = nullptr;
    pf->after_min.clear();
    pf->layer_pf_end.clear();
}
