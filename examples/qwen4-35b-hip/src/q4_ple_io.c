/*
 * q4_ple_io.c — Parallel mmap (MADV_RANDOM, pread fallback), background page-cache
 * prefetcher, and async PLE n-gram gather.
 *
 * Uses MAP_SHARED + MADV_RANDOM so cached pages copy at host RAM bandwidth (~100 GB/s,
 * zero syscall overhead) without triggering 128 KB Linux readahead thrashing on misses.
 * At load time, spawns cancelable background readers (bounded by MemAvailable - 4 GiB)
 * walking tail-to-head so long-ngram shards are page-cache warm before prefill requests.
 */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define Q4_PLE_WORKERS   16u
#define Q4_PLE_BLOCK     64u
#define Q4_PLE_PF_THREADS 4u
#define Q4_PLE_PF_CHUNK  (2ull * 1024ull * 1024ull)
#define Q4_PLE_HEADROOM  (4ull * 1024ull * 1024ull * 1024ull)

typedef struct Q4PlePool {
    pthread_t       threads[Q4_PLE_WORKERS];
    pthread_t       pf_threads[Q4_PLE_PF_THREADS];
    uint32_t        pf_started;
    _Atomic int     pf_stop;
    _Atomic int     pf_busy;
    _Atomic uint64_t pf_next_chunk;
    uint64_t        pf_start_off;
    uint64_t        pf_end_off;
    uint64_t        pf_total_chunks;
    const uint8_t  *pf_mmap;
    uint64_t        pf_file_size;
    int             pf_fd;
    char          **evict_paths;
    uint32_t        evict_count;
    _Atomic int     evict_claimed;
    _Atomic int     evict_done;
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    uint32_t        gen;
    uint32_t        active_workers;
    int             stop;
    int             in_flight;
    /* Current batch parameters (read-only by workers during active gen) */
    const Q4StIndex *idx;
    const uint32_t  *row_ids;
    uint16_t        *dst_bf16;
    uint32_t         total_heads;
    _Atomic uint32_t next_item;
} Q4PlePool;

static uint64_t q4_read_mem_available_bytes(void) {
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp == NULL) return 0ull;
    char line[256];
    uint64_t avail_kb = 0ull;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            const char *p = line + 13;
            while (*p == ' ' || *p == '\t') ++p;
            avail_kb = strtoull(p, NULL, 10);
            break;
        }
    }
    fclose(fp);
    return avail_kb * 1024ull;
}

static void q4_evict_shard_paths(char **paths, uint32_t count) {
#ifdef POSIX_FADV_DONTNEED
    for (uint32_t i = 0u; i < count; ++i) {
        if (paths[i] == NULL) continue;
        int fd = open(paths[i], O_RDONLY);
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }
#else
    (void)paths;
    (void)count;
#endif
}

static void *q4_ple_prefetch_main(void *arg) {
    Q4PlePool *p = (Q4PlePool *)arg;
    /* Defer shard eviction & PLE warming while draft_load / warmup / PLE gather owns NVMe. */
    while (atomic_load_explicit(&p->pf_busy, memory_order_acquire)
           && !atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
        usleep(2000);
    }
    if (atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) return NULL;
    /* Evict GPU weight shards asynchronously before warming PLE so cold boot doesn't stall. */
    if (p->evict_count > 0u) {
        if (atomic_exchange_explicit(&p->evict_claimed, 1, memory_order_acq_rel) == 0) {
            q4_evict_shard_paths(p->evict_paths, p->evict_count);
            atomic_store_explicit(&p->evict_done, 1, memory_order_release);
        } else {
            while (!atomic_load_explicit(&p->evict_done, memory_order_acquire)
                   && !atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
                usleep(2000);
            }
        }
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)Q4_PLE_PF_CHUNK);
    if (buf == NULL) return NULL;
    const long pg = sysconf(_SC_PAGESIZE);
    const size_t max_pgs = (pg > 0) ? (((size_t)Q4_PLE_PF_CHUNK + (size_t)pg - 1u) / (size_t)pg + 1u) : 0u;
    unsigned char *mc_vec = (p->pf_mmap != NULL && max_pgs > 0u) ? (unsigned char *)malloc(max_pgs) : NULL;
    const uint64_t total_chunks = p->pf_total_chunks;
    const uint64_t end_off = p->pf_end_off;
    const uint64_t start_off = p->pf_start_off;
    for (;;) {
        if (atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) break;
        if (atomic_load_explicit(&p->pf_busy, memory_order_relaxed)) {
            usleep(2000);
            continue;
        }
        uint64_t ci = atomic_fetch_add_explicit(&p->pf_next_chunk, 1ull, memory_order_relaxed);
        if (ci >= total_chunks) break;
        /* Walk tail-to-head so longest n-gram heads (most random) warm first. */
        uint64_t dist = (ci + 1ull) * Q4_PLE_PF_CHUNK;
        uint64_t off = (dist < end_off - start_off) ? (end_off - dist) : start_off;
        uint64_t hi = end_off - ci * Q4_PLE_PF_CHUNK;
        size_t len = (hi > off) ? (size_t)(hi - off) : 0u;
        if (len > (size_t)Q4_PLE_PF_CHUNK) len = (size_t)Q4_PLE_PF_CHUNK;
        /* Skip chunks already resident in OS page cache (avoids 25 GB warm-start copy overhead). */
        if (mc_vec != NULL && len > 0u && off + (uint64_t)len <= p->pf_file_size) {
            uint64_t aligned_off = off & ~((uint64_t)pg - 1ull);
            size_t aligned_len = (size_t)((off + (uint64_t)len) - aligned_off);
            size_t npg = (aligned_len + (size_t)pg - 1u) / (size_t)pg;
            if (npg <= max_pgs && mincore((void *)(p->pf_mmap + aligned_off), aligned_len, (void *)mc_vec) == 0) {
                int all_in = 1;
                for (size_t k = 0u; k < npg; ++k) {
                    if ((mc_vec[k] & 1u) == 0u) { all_in = 0; break; }
                }
                if (all_in) continue;
            }
        }
        size_t done = 0u;
        while (done < len && !atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
            size_t want = len - done;
            if (want > (size_t)Q4_PLE_PF_CHUNK) want = (size_t)Q4_PLE_PF_CHUNK;
            ssize_t n = pread(p->pf_fd, buf + done, want, (off_t)(off + done));
            if (n <= 0) break;
            done += (size_t)n;
        }
    }
    free(mc_vec);
    free(buf);
    return NULL;
}

static inline uint64_t q4_ple_row_offset(const Q4StIndex *idx, uint64_t row, uint64_t row_bytes) {
    const uint32_t ns = idx->ple_num_shards;
    uint32_t sid = 0u;
    if (ns > 1u) {
        uint32_t lo = 0u, hi = ns - 1u;
        while (lo < hi) {
            uint32_t mid = (lo + hi + 1u) >> 1u;
            if (row >= idx->ple_shards[mid].row_start) lo = mid;
            else hi = mid - 1u;
        }
        sid = lo;
    }
    const uint64_t local = row - idx->ple_shards[sid].row_start;
    if (local < idx->ple_shards[sid].num_rows) {
        return idx->ple_shards[sid].file_offset + local * row_bytes;
    }
    return UINT64_MAX;
}

static inline void q4_ple_read_one(
    const Q4StIndex *idx, uint64_t row, uint32_t dim, uint16_t *dst
) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    const uint64_t off = q4_ple_row_offset(idx, row, (uint64_t)row_bytes);
    if (off != UINT64_MAX) {
        if (idx->ple_mmap != NULL && off + (uint64_t)row_bytes <= idx->ple_file_size) {
            memcpy(dst, idx->ple_mmap + off, row_bytes);
            return;
        }
        if (idx->ple_fd >= 0) {
            size_t done = 0u;
            uint8_t *out = (uint8_t *)dst;
            while (done < row_bytes) {
                ssize_t n = pread(idx->ple_fd, out + done, row_bytes - done, (off_t)(off + done));
                if (n <= 0) {
                    memset(out + done, 0, row_bytes - done);
                    break;
                }
                done += (size_t)n;
            }
            return;
        }
    }
    memset(dst, 0, row_bytes);
}

static inline void q4_ple_read_range(
    const Q4StIndex *idx, const uint32_t *row_ids, uint32_t i0, uint32_t i1,
    uint32_t dim, uint16_t *dst
) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    if (idx->ple_mmap != NULL) {
        const uint8_t *base = idx->ple_mmap;
        const uint64_t fsz = idx->ple_file_size;
        const uint32_t pf_dist = 8u;
        for (uint32_t i = i0; i < i1; ++i) {
            if (i + pf_dist < i1) {
                const uint64_t poff = q4_ple_row_offset(idx, (uint64_t)row_ids[i + pf_dist], (uint64_t)row_bytes);
                if (poff != UINT64_MAX && poff + (uint64_t)row_bytes <= fsz) {
                    __builtin_prefetch(base + poff, 0, 0);
                    __builtin_prefetch(base + poff + 128u, 0, 0);
                }
            }
            const uint64_t off = q4_ple_row_offset(idx, (uint64_t)row_ids[i], (uint64_t)row_bytes);
            if (off != UINT64_MAX && off + (uint64_t)row_bytes <= fsz) {
                memcpy(dst + (size_t)i * dim, base + off, row_bytes);
            } else {
                memset(dst + (size_t)i * dim, 0, row_bytes);
            }
        }
        return;
    }
    for (uint32_t i = i0; i < i1; ++i) {
        q4_ple_read_one(idx, (uint64_t)row_ids[i], dim, dst + (size_t)i * dim);
    }
}

static void *q4_ple_worker_main(void *arg) {
    Q4PlePool *p = (Q4PlePool *)arg;
    uint32_t seen_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == seen_gen) {
            pthread_cond_wait(&p->cv_work, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        seen_gen = p->gen;
        const Q4StIndex *idx = p->idx;
        const uint32_t *row_ids = p->row_ids;
        uint16_t *dst = p->dst_bf16;
        uint32_t total = p->total_heads;
        uint32_t dim = (idx->ple_dim > 0u) ? idx->ple_dim : 128u;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            uint32_t i0 = atomic_fetch_add_explicit(&p->next_item, Q4_PLE_BLOCK, memory_order_relaxed);
            if (i0 >= total) break;
            uint32_t i1 = i0 + Q4_PLE_BLOCK;
            if (i1 > total) i1 = total;
            q4_ple_read_range(idx, row_ids, i0, i1, dim, dst);
        }

        pthread_mutex_lock(&p->mu);
        p->active_workers -= 1u;
        if (p->active_workers == 0u) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
}

SfStatus q4_ple_pool_init(Q4StIndex *idx) {
    if (idx == NULL || idx->ple_fd < 0 || idx->ple_num_shards == 0u) return SF_OK;
    if (idx->ple_file_size > 0ull) {
        void *m = mmap(NULL, (size_t)idx->ple_file_size, PROT_READ, MAP_SHARED, idx->ple_fd, 0);
        if (m != MAP_FAILED) {
#ifdef MADV_RANDOM
            (void)madvise(m, (size_t)idx->ple_file_size, MADV_RANDOM);
#endif
            idx->ple_mmap = (const uint8_t *)m;
        }
    }
    Q4PlePool *p = (Q4PlePool *)calloc(1u, sizeof(Q4PlePool));
    if (p == NULL) return SF_ERR_OUT_OF_MEMORY;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    uint32_t started = 0u;
    for (uint32_t i = 0u; i < Q4_PLE_WORKERS; ++i) {
        if (pthread_create(&p->threads[i], NULL, q4_ple_worker_main, p) != 0) break;
        ++started;
    }
    if (started < Q4_PLE_WORKERS) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < started; ++i) pthread_join(p->threads[i], NULL);
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        free(p);
        return SF_ERR_INTERNAL;
    }

    idx->ple_pool = p;
    return SF_OK;
}

void q4_ple_prefetch_start(Q4StIndex *idx) {
    if (idx == NULL || idx->ple_pool == NULL || idx->ple_mmap == NULL
        || idx->ple_file_size == 0ull || idx->ple_fd < 0) {
        return;
    }
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p->pf_started > 0u) return;
    /* Warm OS page cache in background (tail-to-head) after GPU weight shards are released. */
    uint64_t avail = q4_read_mem_available_bytes();
    if (avail <= Q4_PLE_HEADROOM) return;
    uint64_t budget = avail - Q4_PLE_HEADROOM;
    if (budget > idx->ple_file_size) budget = idx->ple_file_size;
    p->pf_fd = idx->ple_fd;
    p->pf_mmap = idx->ple_mmap;
    p->pf_file_size = idx->ple_file_size;
    p->pf_end_off = idx->ple_file_size;
    p->pf_start_off = idx->ple_file_size - budget;
    p->pf_total_chunks = (budget + Q4_PLE_PF_CHUNK - 1ull) / Q4_PLE_PF_CHUNK;
    atomic_store_explicit(&p->pf_stop, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_next_chunk, 0ull, memory_order_relaxed);
    for (uint32_t i = 0u; i < Q4_PLE_PF_THREADS; ++i) {
        if (pthread_create(&p->pf_threads[i], NULL, q4_ple_prefetch_main, p) != 0) break;
        p->pf_started += 1u;
    }
}

void q4_ple_prefetch_pause(const Q4StIndex *idx, int pause) {
    if (idx == NULL || idx->ple_pool == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    atomic_store_explicit(&p->pf_busy, pause ? 1 : 0, memory_order_release);
}

void q4_st_release_weight_shards(Q4StIndex *idx, const char *model_dir) {
    if (idx == NULL) return;
#ifdef Q4_ENABLE_TP2
    for (uint32_t i = 0u; i < idx->num_entries; ++i) free(idx->entries[i].name);
#endif
    free(idx->entries);
    idx->entries = NULL;
    idx->num_entries = 0u;
    idx->cap_entries = 0u;
    free(idx->buckets);
    idx->buckets = NULL;
    idx->bucket_mask = 0u;
    Q4PlePool *pool = (Q4PlePool *)idx->ple_pool;
    char **deferred = NULL;
    uint32_t def_n = 0u;
    if (pool != NULL && model_dir != NULL && idx->num_shards > 0u) {
        deferred = (char **)calloc(idx->num_shards, sizeof(char *));
    }
    for (uint32_t i = 0u; i < idx->num_shards; ++i) {
        sf_mmap_close(&idx->shards[i].mmap);
#ifndef Q4_ENABLE_TP2
        if (idx->shards[i].fd >= 0) { close(idx->shards[i].fd); idx->shards[i].fd = -1; }
        free(idx->shards[i].name_arena);
        idx->shards[i].name_arena = NULL;
#endif
#ifdef POSIX_FADV_DONTNEED
        if (model_dir != NULL && idx->shards[i].filename != NULL) {
            char spath[1024];
            int n = snprintf(spath, sizeof(spath), "%s/%s", model_dir, idx->shards[i].filename);
            if (n > 0 && (size_t)n < sizeof(spath)) {
                if (deferred != NULL) {
                    char *dup = (char *)malloc((size_t)n + 1u);
                    if (dup != NULL) {
                        memcpy(dup, spath, (size_t)n + 1u);
                        deferred[def_n++] = dup;
                    }
                } else {
                    int fd = open(spath, O_RDONLY);
                    if (fd >= 0) {
                        (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                        close(fd);
                    }
                }
            }
        }
#else
        (void)model_dir;
#endif
        free(idx->shards[i].filename);
    }
    if (deferred != NULL) {
        if (def_n > 0u) {
            pool->evict_paths = deferred;
            pool->evict_count = def_n;
            atomic_store_explicit(&pool->evict_claimed, 0, memory_order_relaxed);
            atomic_store_explicit(&pool->evict_done, 0, memory_order_relaxed);
        } else {
            free(deferred);
        }
    }
    free(idx->shards);
    idx->shards = NULL;
    idx->num_shards = 0u;
}

void q4_ple_pool_destroy(Q4StIndex *idx) {
    if (idx == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p != NULL) {
        atomic_store_explicit(&p->pf_stop, 1, memory_order_relaxed);
        for (uint32_t i = 0u; i < p->pf_started; ++i) {
            pthread_join(p->pf_threads[i], NULL);
        }
        if (p->evict_paths != NULL) {
            for (uint32_t i = 0u; i < p->evict_count; ++i) free(p->evict_paths[i]);
            free(p->evict_paths);
            p->evict_paths = NULL;
            p->evict_count = 0u;
        }
        q4_st_gather_ple_wait(idx);
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < Q4_PLE_WORKERS; ++i) {
            pthread_join(p->threads[i], NULL);
        }
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        free(p);
        idx->ple_pool = NULL;
    }
    if (idx->ple_mmap != NULL) {
        (void)munmap((void *)idx->ple_mmap, (size_t)idx->ple_file_size);
        idx->ple_mmap = NULL;
        idx->ple_file_size = 0ull;
    }
    if (idx->ple_fd >= 0) {
        close(idx->ple_fd);
        idx->ple_fd = -1;
    }
}

void q4_st_gather_ple_start(
    const Q4StIndex *idx,
    const uint32_t *row_ids,
    uint32_t total_heads,
    uint16_t *dst_bf16
) {
    uint32_t dim = (idx != NULL && idx->ple_dim > 0u) ? idx->ple_dim : 128u;
    if (idx == NULL || idx->ple_num_shards == 0u || idx->ple_shards == NULL
        || (idx->ple_mmap == NULL && idx->ple_fd < 0)) {
        memset(dst_bf16, 0, (size_t)total_heads * dim * sizeof(uint16_t));
        return;
    }
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p == NULL || total_heads <= 128u) {
        q4_ple_read_range(idx, row_ids, 0u, total_heads, dim, dst_bf16);
        return;
    }
    pthread_mutex_lock(&p->mu);
    while (p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    atomic_store_explicit(&p->pf_busy, 1, memory_order_relaxed);
    p->idx = idx;
    p->row_ids = row_ids;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = Q4_PLE_WORKERS;
    p->in_flight = 1;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
}

void q4_st_gather_ple_wait(const Q4StIndex *idx) {
    if (idx == NULL || idx->ple_pool == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    pthread_mutex_lock(&p->mu);
    while (p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    p->in_flight = 0;
    atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
    pthread_mutex_unlock(&p->mu);
}

void q4_st_gather_ple_bf16(
    const Q4StIndex *idx,
    const uint32_t *row_ids,
    uint32_t total_heads,
    uint16_t *dst_bf16
) {
    q4_st_gather_ple_start(idx, row_ids, total_heads, dst_bf16);
    q4_st_gather_ple_wait(idx);
}
