/*
 * q4_tp2_ple_io.c — TP=2 parallel mmap (MADV_RANDOM, pread fallback) PLE n-gram reader,
 * weight-shard mmap release + OS page-cache eviction (POSIX_FADV_DONTNEED), and mincore-guarded
 * background PLE page-cache prefetcher (rank 0) so ngram_embedding stays 100% RAM-resident.
 */
#define _DEFAULT_SOURCE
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
#define Q4_TP2_PLE_PF_CHUNK   (512ull * 1024ull)
#define Q4_TP2_PLE_HEADROOM   (4ull * 1024ull * 1024ull * 1024ull)

typedef struct Q4PlePool {
    pthread_t        threads[Q4_TP2_PLE_WORKERS];
    pthread_t        pf_threads[Q4_TP2_PLE_PF_THREADS];
    uint32_t         pf_started;
    _Atomic int      pf_stop;
    _Atomic int      pf_busy;
    _Atomic uint64_t pf_next_chunk;
    uint64_t         pf_start_off;
    uint64_t         pf_end_off;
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

static void *q4_tp2_ple_prefetch_main(void *arg) {
    Q4PlePool *p = (Q4PlePool *)arg;
    uint8_t *buf = (uint8_t *)malloc((size_t)Q4_TP2_PLE_PF_CHUNK);
    if (buf == NULL) return NULL;
#if defined(__linux__)
    const long pg = sysconf(_SC_PAGESIZE);
    const size_t max_pgs = (pg > 0) ? (((size_t)Q4_TP2_PLE_PF_CHUNK + (size_t)pg - 1u) / (size_t)pg + 1u) : 0u;
    unsigned char *mc_vec = (p->ple_mmap != NULL && max_pgs > 0u) ? (unsigned char *)malloc(max_pgs) : NULL;
#endif
    const uint64_t total_chunks = p->pf_total_chunks;
    const uint64_t end_off = p->pf_end_off;
    const uint64_t start_off = p->pf_start_off;
    for (;;) {
        if (atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) break;
        if (atomic_load_explicit(&p->pf_busy, memory_order_relaxed)) {
            struct timespec ts = { 0, 2000000L };
            nanosleep(&ts, NULL);
            continue;
        }
        uint64_t ci = atomic_fetch_add_explicit(&p->pf_next_chunk, 1ull, memory_order_relaxed);
        if (ci >= total_chunks) break;
        uint64_t dist = (ci + 1ull) * Q4_TP2_PLE_PF_CHUNK;
        uint64_t off = (dist < end_off - start_off) ? (end_off - dist) : start_off;
        uint64_t hi = end_off - ci * Q4_TP2_PLE_PF_CHUNK;
        size_t len = (hi > off) ? (size_t)(hi - off) : 0u;
        if (len > (size_t)Q4_TP2_PLE_PF_CHUNK) len = (size_t)Q4_TP2_PLE_PF_CHUNK;
#if defined(__linux__)
        if (mc_vec != NULL && len > 0u && off + (uint64_t)len <= p->ple_file_size) {
            uint64_t aligned_off = off & ~((uint64_t)pg - 1ull);
            size_t aligned_len = (size_t)((off + (uint64_t)len) - aligned_off);
            size_t npg = (aligned_len + (size_t)pg - 1u) / (size_t)pg;
            if (npg <= max_pgs
                && mincore((void *)(uintptr_t)(p->ple_mmap + aligned_off), aligned_len, mc_vec) == 0) {
                int all_in = 1;
                for (size_t k = 0u; k < npg; ++k) {
                    if ((mc_vec[k] & 1u) == 0u) { all_in = 0; break; }
                }
                if (all_in) continue;
            }
        }
#endif
        size_t done = 0u;
        while (done < len && !atomic_load_explicit(&p->pf_stop, memory_order_relaxed)) {
            size_t want = len - done;
            if (want > (size_t)Q4_TP2_PLE_PF_CHUNK) want = (size_t)Q4_TP2_PLE_PF_CHUNK;
            ssize_t n = pread(p->pf_fd, buf + done, want, (off_t)(off + done));
            if (n <= 0) break;
            done += (size_t)n;
        }
    }
#if defined(__linux__)
    free(mc_vec);
#endif
    free(buf);
    return NULL;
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
        uint32_t dim = (idx->ple_dim > 0u) ? idx->ple_dim : 128u;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            uint32_t start = atomic_fetch_add_explicit(&p->next_item, bsz, memory_order_relaxed);
            if (start >= total) break;
            uint32_t end = start + bsz;
            if (end > total) end = total;
            for (uint32_t i = start; i < end; ++i) {
                q4_ple_read_one(idx, p, (uint64_t)row_ids[i], dim, dst + (size_t)i * dim);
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
    int pf_warming = (p != NULL && p->pf_started > 0u
        && atomic_load_explicit(&p->pf_next_chunk, memory_order_relaxed) < p->pf_total_chunks);
    if (p == NULL || total_heads < 8u
        || (!pf_warming && (total_heads < 16u || (p->ple_mmap != NULL && total_heads <= 1024u)))) {
        if (pf_warming) atomic_store_explicit(&p->pf_busy, 1, memory_order_relaxed);
        for (uint32_t i = 0u; i < total_heads; ++i) {
            q4_ple_read_one(idx, p, (uint64_t)row_ids[i], dim, dst_bf16 + (size_t)i * dim);
        }
        if (pf_warming) atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
        return;
    }
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->pf_busy, 1, memory_order_relaxed);
    p->idx = idx;
    p->row_ids = row_ids;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    p->block_sz = (total_heads <= 128u) ? 1u : Q4_TP2_PLE_BLOCK;
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = Q4_TP2_PLE_WORKERS;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    while (p->active_workers > 0u) pthread_cond_wait(&p->cv_done, &p->mu);
    atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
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
    int need_evict = 0;
#ifdef POSIX_FADV_DONTNEED
    if (start_ple_prefetch && p != NULL && p->ple_file_size > 0ull) {
        uint64_t shard_bytes = 0ull;
        for (uint32_t i = 0u; i < idx->num_shards; ++i) shard_bytes += idx->shards[i].mmap.size;
        uint64_t avail0 = q4_tp2_read_mem_available_bytes();
        if (avail0 < p->ple_file_size + shard_bytes + Q4_TP2_PLE_HEADROOM) need_evict = 1;
    }
#endif
    for (uint32_t i = 0u; i < idx->num_shards; ++i) {
        sf_mmap_close(&idx->shards[i].mmap);
#ifdef POSIX_FADV_DONTNEED
        if (need_evict && model_dir != NULL && idx->shards[i].filename != NULL) {
            char spath[1024];
            int n = snprintf(spath, sizeof(spath), "%s/%s", model_dir, idx->shards[i].filename);
            if (n > 0 && (size_t)n < sizeof(spath)) {
                int fd = open(spath, O_RDONLY);
                if (fd >= 0) {
                    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                    close(fd);
                }
            }
        }
#else
        (void)model_dir;
        (void)need_evict;
#endif
        free(idx->shards[i].filename);
    }
    free(idx->shards);
    idx->shards = NULL;
    idx->num_shards = 0u;

    if (!start_ple_prefetch || p == NULL || idx->ple_fd < 0) return;
    if (p->pf_started > 0u || p->ple_mmap == NULL || p->ple_file_size == 0ull) return;
    uint64_t avail = q4_tp2_read_mem_available_bytes();
    if (avail <= Q4_TP2_PLE_HEADROOM) return;
    uint64_t budget = avail - Q4_TP2_PLE_HEADROOM;
    if (budget > p->ple_file_size) budget = p->ple_file_size;
    p->pf_fd = idx->ple_fd;
    p->pf_end_off = p->ple_file_size;
    p->pf_start_off = p->ple_file_size - budget;
    p->pf_total_chunks = (budget + Q4_TP2_PLE_PF_CHUNK - 1ull) / Q4_TP2_PLE_PF_CHUNK;
    atomic_store_explicit(&p->pf_stop, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_busy, 0, memory_order_relaxed);
    atomic_store_explicit(&p->pf_next_chunk, 0ull, memory_order_relaxed);
    for (uint32_t i = 0u; i < Q4_TP2_PLE_PF_THREADS; ++i) {
        if (pthread_create(&p->pf_threads[i], NULL, q4_tp2_ple_prefetch_main, p) != 0) break;
        p->pf_started += 1u;
    }
}
