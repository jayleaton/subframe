/*
 * q4_tp2_ple_io.c — TP=2 parallel mmap (MADV_RANDOM, pread fallback) PLE n-gram reader,
 * weight-shard mmap release + OS page-cache eviction (POSIX_FADV_DONTNEED), and mincore-guarded
 * background PLE page-cache prefetcher (rank 0) so ngram_embedding stays 100% RAM-resident.
 */
#define _DEFAULT_SOURCE
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define Q4_TP2_PLE_WORKERS    16u
#define Q4_TP2_PLE_BLOCK      64u
#define Q4_TP2_PLE_PF_THREADS 4u
#define Q4_TP2_PLE_PF_CHUNK   (1024ull * 1024ull)
#define Q4_TP2_PLE_HEADROOM   (3ull * 1024ull * 1024ull * 1024ull)
#if defined(__linux__) && !defined(MADV_POPULATE_READ)
#define MADV_POPULATE_READ 22
#endif

typedef struct Q4PlePool {
    pthread_t        threads[Q4_TP2_PLE_WORKERS];
    pthread_t        pf_threads[Q4_TP2_PLE_PF_THREADS];
    uint32_t         pf_started;
    _Atomic uint32_t pf_target;
    _Atomic int      pf_stop;
    _Atomic int      pf_busy;
    _Atomic uint64_t pf_p1_next;
    _Atomic uint32_t pf_p1_done;
    _Atomic uint64_t pf_p2_next;
    _Atomic uint64_t pf_done_chunks;
    _Atomic uint8_t *pf_pte_ready;
    uint64_t         pf_num_chunks;
    uint64_t         pf_total_chunks;
    const uint8_t   *ple_mmap;
    uint64_t         ple_file_size;
    int              pf_fd;
    pthread_mutex_t  mu;
    pthread_cond_t   cv_work;
    pthread_cond_t   cv_done;
    uint32_t         gen;
    uint32_t         active_workers;
    int              stop;
    const Q4StIndex *idx;
    const uint32_t  *row_ids;
    uint16_t        *dst_bf16;
    uint32_t         total_heads;
    uint32_t         block_sz;
    uint32_t         hot_fast;
    _Atomic uint32_t next_item;
} Q4PlePool;

static uint64_t q4_tp2_read_mem_available_bytes(void) {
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

static inline int q4_tp2_ple_populate_chunk(Q4PlePool *p, uint64_t ci, long pg) {
    const uint64_t off = ci * Q4_TP2_PLE_PF_CHUNK;
    if (off >= p->ple_file_size) return 0;
    uint64_t rem = p->ple_file_size - off;
    size_t len = (rem > Q4_TP2_PLE_PF_CHUNK) ? (size_t)Q4_TP2_PLE_PF_CHUNK : (size_t)rem;
#if defined(__linux__) && defined(MADV_POPULATE_READ)
    if (p->ple_mmap != NULL && pg > 0 && len > 0u) {
        uint64_t aligned_off = off & ~((uint64_t)pg - 1ull);
        size_t aligned_len = (size_t)((off + (uint64_t)len) - aligned_off);
        if (madvise((void *)(uintptr_t)(p->ple_mmap + aligned_off), aligned_len, MADV_POPULATE_READ) == 0) {
            if (p->pf_pte_ready != NULL && ci < p->pf_num_chunks)
                atomic_store_explicit(&p->pf_pte_ready[ci], 1u, memory_order_release);
            return 1;
        }
    }
#else
    (void)p; (void)ci; (void)pg; (void)len;
#endif
    return 0;
}

static void *q4_tp2_ple_prefetch_main(void *arg) {
    Q4PlePool *p = (Q4PlePool *)arg;
#if defined(__linux__)
    const long pg = sysconf(_SC_PAGESIZE);
    const size_t max_pgs = (pg > 0) ? ((size_t)Q4_TP2_PLE_PF_CHUNK + (size_t)pg - 1u) / (size_t)pg : 256u;
    unsigned char *mc_vec = (unsigned char *)malloc(max_pgs);
#else
    const long pg = 4096;
    unsigned char *mc_vec = NULL;
#endif
    const uint64_t total_chunks = p->pf_total_chunks;

    /* Pass 1: Zero-I/O mincore scan -> mark already-resident chunks ready in ~50ms (no MADV_POPULATE_READ burn). */
    for (;;) {
        if (atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) break;
        if (atomic_load_explicit(&p->pf_busy, memory_order_relaxed)) {
            struct timespec ts = { 0, 500000L };
            nanosleep(&ts, NULL);
            continue;
        }
        uint64_t ci = atomic_fetch_add_explicit(&p->pf_p1_next, 1ull, memory_order_relaxed);
        if (ci >= total_chunks) break;
        const uint64_t off = ci * Q4_TP2_PLE_PF_CHUNK;
        uint64_t rem = (off < p->ple_file_size) ? (p->ple_file_size - off) : 0ull;
        size_t len = (rem > Q4_TP2_PLE_PF_CHUNK) ? (size_t)Q4_TP2_PLE_PF_CHUNK : (size_t)rem;
#if defined(__linux__)
        if (mc_vec != NULL && p->ple_mmap != NULL && pg > 0 && len > 0u) {
            size_t npg = (len + (size_t)pg - 1u) / (size_t)pg;
            if (npg <= max_pgs && mincore((void *)(uintptr_t)(p->ple_mmap + off), len, mc_vec) == 0) {
                int all_res = 1;
                for (size_t k = 0u; k < npg; ++k) {
                    if ((mc_vec[k] & 1u) == 0u) { all_res = 0; break; }
                }
                if (all_res) {
                    if (p->pf_pte_ready != NULL && ci < p->pf_num_chunks)
                        atomic_store_explicit(&p->pf_pte_ready[ci], 1u, memory_order_release);
                    atomic_fetch_add_explicit(&p->pf_done_chunks, 1ull, memory_order_release);
                }
            }
        }
#endif
    }
    free(mc_vec);

    atomic_fetch_add_explicit(&p->pf_p1_done, 1u, memory_order_release);
    while (!atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
        uint32_t target = atomic_load_explicit(&p->pf_target, memory_order_acquire);
        if (target > 0u && atomic_load_explicit(&p->pf_p1_done, memory_order_acquire) >= target) {
            break;
        }
        struct timespec ts = { 0, 500000L };
        nanosleep(&ts, NULL);
    }

    /* Pass 2: Pull remaining cold chunks forward from GiB 0 (hot low-ID n-grams first), yielding to active steps. */
    uint32_t cold_since_mem = 0u;
    uint32_t low_mem_waits = 0u;
    for (;;) {
        if (atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) break;
        if (atomic_load_explicit(&p->pf_busy, memory_order_relaxed)) {
            struct timespec ts = { 0, 500000L };
            nanosleep(&ts, NULL);
            continue;
        }
        uint64_t ci = atomic_fetch_add_explicit(&p->pf_p2_next, 1ull, memory_order_relaxed);
        if (ci >= total_chunks) break;
        if (p->pf_pte_ready != NULL && ci < p->pf_num_chunks
            && atomic_load_explicit(&p->pf_pte_ready[ci], memory_order_acquire) != 0u) {
            continue;
        }
        if ((cold_since_mem++ & 63u) == 0u) {
            uint64_t avail = q4_tp2_read_mem_available_bytes();
            while (avail > 0ull && avail < Q4_TP2_PLE_HEADROOM && low_mem_waits < 40u
                   && !atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
                struct timespec ts = { 0, 50000000L };
                nanosleep(&ts, NULL);
                ++low_mem_waits;
                avail = q4_tp2_read_mem_available_bytes();
            }
            if (avail > 0ull && avail < Q4_TP2_PLE_HEADROOM) break;
        }
        if (q4_tp2_ple_populate_chunk(p, ci, pg)) {
            atomic_fetch_add_explicit(&p->pf_done_chunks, 1ull, memory_order_release);
        }
    }
    return NULL;
}

static inline uint64_t q4_ple_row_offset(const Q4StIndex *idx, uint64_t row, uint32_t dim, int *ok) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    uint64_t per_shard = idx->ple_shards[0].num_rows;
    uint32_t sid = (per_shard > 0ull) ? (uint32_t)(row / per_shard) : 0u;
    if (sid >= idx->ple_num_shards) sid = idx->ple_num_shards - 1u;
    while (sid > 0u && row < idx->ple_shards[sid].row_start) --sid;
    while (sid + 1u < idx->ple_num_shards
           && row >= idx->ple_shards[sid].row_start + idx->ple_shards[sid].num_rows) {
        ++sid;
    }
    uint64_t local = row - idx->ple_shards[sid].row_start;
    if (local < idx->ple_shards[sid].num_rows) {
        *ok = 1;
        return idx->ple_shards[sid].file_offset + local * (uint64_t)row_bytes;
    }
    *ok = 0;
    return 0ull;
}

static inline void q4_ple_read_one(
    const Q4StIndex *idx, const Q4PlePool *pool, uint64_t row, uint32_t dim, uint16_t *dst
) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    uint64_t per_shard = idx->ple_shards[0].num_rows;
    uint32_t sid = (per_shard > 0ull) ? (uint32_t)(row / per_shard) : 0u;
    if (sid >= idx->ple_num_shards) sid = idx->ple_num_shards - 1u;
    while (sid > 0u && row < idx->ple_shards[sid].row_start) --sid;
    while (sid + 1u < idx->ple_num_shards
           && row >= idx->ple_shards[sid].row_start + idx->ple_shards[sid].num_rows) {
        ++sid;
    }
    uint64_t local = row - idx->ple_shards[sid].row_start;
    if (local < idx->ple_shards[sid].num_rows) {
        uint64_t off = idx->ple_shards[sid].file_offset + local * (uint64_t)row_bytes;
        if (pool != NULL && pool->ple_mmap != NULL && off + (uint64_t)row_bytes <= pool->ple_file_size) {
            memcpy(dst, pool->ple_mmap + off, row_bytes);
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

static inline void q4_ple_read_hot_range(
    const Q4StIndex *idx, const Q4PlePool *pool, const uint32_t *row_ids,
    uint32_t start, uint32_t end, uint32_t dim, uint16_t *dst
) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    const uint8_t *base = pool->ple_mmap;
    const uint64_t fsize = pool->ple_file_size;
    const uint32_t pf_dist = 8u;
    const uint32_t pf_init = (start + pf_dist < end) ? (start + pf_dist) : end;
    for (uint32_t i = start; i < pf_init; ++i) {
        int ok = 0;
        uint64_t off = q4_ple_row_offset(idx, (uint64_t)row_ids[i], dim, &ok);
        if (ok && off + (uint64_t)row_bytes <= fsize) {
            __builtin_prefetch(base + off, 0, 0);
            if (row_bytes > 64u) __builtin_prefetch(base + off + 64u, 0, 0);
            if (row_bytes > 128u) __builtin_prefetch(base + off + 128u, 0, 0);
            if (row_bytes > 192u) __builtin_prefetch(base + off + 192u, 0, 0);
        }
    }
    for (uint32_t i = start; i < end; ++i) {
        if (i + pf_dist < end) {
            int ok_p = 0;
            uint64_t off_p = q4_ple_row_offset(idx, (uint64_t)row_ids[i + pf_dist], dim, &ok_p);
            if (ok_p && off_p + (uint64_t)row_bytes <= fsize) {
                __builtin_prefetch(base + off_p, 0, 0);
                if (row_bytes > 64u) __builtin_prefetch(base + off_p + 64u, 0, 0);
                if (row_bytes > 128u) __builtin_prefetch(base + off_p + 128u, 0, 0);
                if (row_bytes > 192u) __builtin_prefetch(base + off_p + 192u, 0, 0);
            }
        }
        int ok = 0;
        uint64_t off = q4_ple_row_offset(idx, (uint64_t)row_ids[i], dim, &ok);
        if (ok && off + (uint64_t)row_bytes <= fsize) memcpy(dst + (size_t)i * dim, base + off, row_bytes);
        else memset(dst + (size_t)i * dim, 0, row_bytes);
    }
}

static inline void q4_ple_pread_range(
    const Q4StIndex *idx, const uint32_t *row_ids,
    uint32_t start, uint32_t end, uint32_t dim, uint16_t *dst
) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    const int fd = idx->ple_fd;
    for (uint32_t i = start; i < end; ++i) {
        int ok = 0;
        uint64_t off = q4_ple_row_offset(idx, (uint64_t)row_ids[i], dim, &ok);
        uint8_t *out = (uint8_t *)(dst + (size_t)i * dim);
        if (ok && fd >= 0) {
            size_t done = 0u;
            while (done < row_bytes) {
                ssize_t n = pread(fd, out + done, row_bytes - done, (off_t)(off + done));
                if (n <= 0) { memset(out + done, 0, row_bytes - done); break; }
                done += (size_t)n;
            }
        } else {
            memset(out, 0, row_bytes);
        }
    }
}

static void *q4_ple_worker_main(void *arg) {
    Q4PlePool *p = (Q4PlePool *)arg;
    uint32_t seen_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == seen_gen) pthread_cond_wait(&p->cv_work, &p->mu);
        if (p->stop) { pthread_mutex_unlock(&p->mu); return NULL; }
        seen_gen = p->gen;
        const Q4StIndex *idx = p->idx;
        const uint32_t *row_ids = p->row_ids;
        uint16_t *dst = p->dst_bf16;
        uint32_t total = p->total_heads;
        uint32_t bsz = (p->block_sz > 0u) ? p->block_sz : Q4_TP2_PLE_BLOCK;
        uint32_t hot_fast = p->hot_fast;
        uint32_t dim = (idx->ple_dim > 0u) ? idx->ple_dim : 128u;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            uint32_t start = atomic_fetch_add_explicit(&p->next_item, bsz, memory_order_relaxed);
            if (start >= total) break;
            uint32_t end = start + bsz;
            if (end > total) end = total;
            if (hot_fast == 2u) {
                q4_ple_pread_range(idx, row_ids, start, end, dim, dst);
            } else if (hot_fast == 1u) {
                q4_ple_read_hot_range(idx, p, row_ids, start, end, dim, dst);
            } else {
                for (uint32_t i = start; i < end; ++i) {
                    q4_ple_read_one(idx, p, (uint64_t)row_ids[i], dim, dst + (size_t)i * dim);
                }
            }
        }

        pthread_mutex_lock(&p->mu);
        p->active_workers -= 1u;
        if (p->active_workers == 0u) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
}

SfStatus q4_ple_pool_init(Q4StIndex *idx) {
    if (idx == NULL || idx->ple_fd < 0 || idx->ple_num_shards == 0u) return SF_OK;
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(idx->ple_fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    Q4PlePool *p = (Q4PlePool *)calloc(1u, sizeof(Q4PlePool));
    if (p == NULL) return SF_ERR_OUT_OF_MEMORY;
    struct stat st_buf;
    if (fstat(idx->ple_fd, &st_buf) == 0 && st_buf.st_size > 0) {
        uint64_t fsize = (uint64_t)st_buf.st_size;
        void *m = mmap(NULL, (size_t)fsize, PROT_READ, MAP_SHARED, idx->ple_fd, 0);
        if (m != MAP_FAILED) {
#ifdef MADV_RANDOM
            (void)madvise(m, (size_t)fsize, MADV_RANDOM);
#endif
            p->ple_mmap = (const uint8_t *)m;
            p->ple_file_size = fsize;
            p->pf_num_chunks = (fsize + Q4_TP2_PLE_PF_CHUNK - 1ull) / Q4_TP2_PLE_PF_CHUNK;
            p->pf_pte_ready = (_Atomic uint8_t *)calloc((size_t)p->pf_num_chunks, 1u);
        }
    }
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    uint32_t started = 0u;
    for (uint32_t i = 0u; i < Q4_TP2_PLE_WORKERS; ++i) {
        if (pthread_create(&p->threads[i], NULL, q4_ple_worker_main, p) != 0) break;
        ++started;
    }
    if (started < Q4_TP2_PLE_WORKERS) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < started; ++i) pthread_join(p->threads[i], NULL);
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        if (p->ple_mmap != NULL) (void)munmap((void *)(uintptr_t)p->ple_mmap, (size_t)p->ple_file_size);
        free(p->pf_pte_ready);
        free(p);
        return SF_ERR_INTERNAL;
    }
    idx->ple_pool = p;
    return SF_OK;
}

void q4_ple_pool_destroy(Q4StIndex *idx) {
    if (idx == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p != NULL) {
        atomic_store_explicit(&p->pf_stop, 1, memory_order_relaxed);
        for (uint32_t i = 0u; i < p->pf_started; ++i) pthread_join(p->pf_threads[i], NULL);
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < Q4_TP2_PLE_WORKERS; ++i) pthread_join(p->threads[i], NULL);
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
        if (p->ple_mmap != NULL) (void)munmap((void *)(uintptr_t)p->ple_mmap, (size_t)p->ple_file_size);
        free(p->pf_pte_ready);
        free(p);
        idx->ple_pool = NULL;
    }
    if (idx->ple_fd >= 0) {
        close(idx->ple_fd);
        idx->ple_fd = -1;
    }
}

void q4_st_gather_ple_bf16(
    const Q4StIndex *idx,
    const uint32_t *row_ids,
    uint32_t total_heads,
    uint16_t *dst_bf16
) {
    uint32_t dim = (idx != NULL && idx->ple_dim > 0u) ? idx->ple_dim : 128u;
    if (idx == NULL || idx->ple_num_shards == 0u || idx->ple_shards == NULL || idx->ple_fd < 0) {
        memset(dst_bf16, 0, (size_t)total_heads * dim * sizeof(uint16_t));
        return;
    }
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    const int has_mmap = (p != NULL && p->ple_mmap != NULL);
    const int pf_warming = (p != NULL && atomic_load_explicit(&p->pf_target, memory_order_acquire) > 0u
        && atomic_load_explicit(&p->pf_done_chunks, memory_order_relaxed) < p->pf_total_chunks);
    /* Direct pread avoids cold-PTE faults on small decode steps; large prefill uses zero-syscall mmap. */
    if (total_heads <= 128u || p == NULL) {
        if (pf_warming) atomic_store_explicit(&p->pf_busy, 1, memory_order_relaxed);
        q4_ple_pread_range(idx, row_ids, 0u, total_heads, dim, dst_bf16);
        if (pf_warming) atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
        return;
    }
    pthread_mutex_lock(&p->mu);
    if (pf_warming) atomic_store_explicit(&p->pf_busy, 1, memory_order_relaxed);
    p->idx = idx;
    p->row_ids = row_ids;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    p->hot_fast = has_mmap ? 1u : 2u;
    p->block_sz = (total_heads <= 256u) ? 16u : ((total_heads <= 1024u) ? 32u : Q4_TP2_PLE_BLOCK);
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = Q4_TP2_PLE_WORKERS;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    while (p->active_workers > 0u) pthread_cond_wait(&p->cv_done, &p->mu);
    if (pf_warming) atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
    pthread_mutex_unlock(&p->mu);
}

void q4_st_gather_ple_start(
    const Q4StIndex *idx, const uint32_t *row_ids, uint32_t total_heads, uint16_t *dst_bf16
) {
    q4_st_gather_ple_bf16(idx, row_ids, total_heads, dst_bf16);
}

void q4_st_gather_ple_wait(const Q4StIndex *idx) {
    (void)idx;
}

void q4_tp2_evict_shard_file(const char *model_dir, const char *filename) {
#ifdef POSIX_FADV_DONTNEED
    if (model_dir == NULL || filename == NULL) return;
    char spath[1024];
    int n = snprintf(spath, sizeof(spath), "%s/%s", model_dir, filename);
    if (n > 0 && (size_t)n < sizeof(spath)) {
        int fd = open(spath, O_RDONLY);
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }
#else
    (void)model_dir; (void)filename;
#endif
}

void q4_tp2_start_ple_prefetch(Q4StIndex *idx) {
    if (idx == NULL || idx->ple_fd < 0) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p == NULL || p->pf_started > 0u || p->ple_mmap == NULL || p->ple_file_size == 0ull) return;
    p->pf_fd = idx->ple_fd;
    p->pf_total_chunks = p->pf_num_chunks;
    atomic_store_explicit(&p->pf_target, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->pf_stop, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_p1_next, 0ull, memory_order_relaxed);
    atomic_store_explicit(&p->pf_p1_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->pf_p2_next, 0ull, memory_order_relaxed);
    atomic_store_explicit(&p->pf_done_chunks, 0ull, memory_order_relaxed);
    for (uint32_t i = 0u; i < Q4_TP2_PLE_PF_THREADS; ++i) {
        if (pthread_create(&p->pf_threads[i], NULL, q4_tp2_ple_prefetch_main, p) != 0) break;
        p->pf_started += 1u;
    }
    atomic_store_explicit(&p->pf_target, p->pf_started, memory_order_release);
}

void q4_tp2_release_weight_shards(Q4StIndex *idx, const char *model_dir, int start_ple_prefetch) {
    if (idx == NULL) return;
    for (uint32_t i = 0u; i < idx->num_entries; ++i) free(idx->entries[i].name);
    free(idx->entries);
    idx->entries = NULL;
    idx->num_entries = 0u;
    idx->cap_entries = 0u;
    free(idx->buckets);
    idx->buckets = NULL;
    idx->bucket_mask = 0u;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    int need_evict = (p != NULL && p->ple_file_size > 0ull) ? 1 : 0;
    for (uint32_t i = 0u; i < idx->num_shards; ++i) {
        sf_mmap_close(&idx->shards[i].mmap);
        if (need_evict && model_dir != NULL && idx->shards[i].filename != NULL)
            q4_tp2_evict_shard_file(model_dir, idx->shards[i].filename);
        free(idx->shards[i].filename);
    }
    free(idx->shards);
    idx->shards = NULL;
    idx->num_shards = 0u;

    if (start_ple_prefetch) q4_tp2_start_ple_prefetch(idx);
}
