/*
 * q4_tp2_ple_io.c — TP=2 tuned parallel POSIX pread() PLE n-gram table reader.
 * Uses 32 workers (matching NVMe random-4K peak queue depth) and batched atomic
 * work stealing (8 heads/grab on prefill chunks) to cut cold-prompt PLE latency.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define Q4_TP2_PLE_BASE_WORKERS 16u
#define Q4_TP2_PLE_WORKERS 32u

typedef struct Q4PlePool {
    pthread_t        threads[Q4_TP2_PLE_WORKERS];
    pthread_mutex_t  mu;
    pthread_cond_t   cv_work;
    pthread_cond_t   cv_extra;
    pthread_cond_t   cv_done;
    uint32_t         gen;
    uint32_t         extra_gen;
    uint32_t         active_workers;
    int              stop;
    const Q4StIndex *idx;
    const uint32_t  *row_ids;
    uint16_t        *dst_bf16;
    uint32_t         total_heads;
    uint32_t         chunk_step;
    _Atomic uint32_t next_item;
} Q4PlePool;

typedef struct Q4PleWorkerArg {
    Q4PlePool *pool;
    int        is_extra;
} Q4PleWorkerArg;

static void q4_ple_read_one(
    const Q4StIndex *idx, uint64_t row, uint32_t dim, uint16_t *dst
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
    if (local < idx->ple_shards[sid].num_rows && idx->ple_fd >= 0) {
        off_t off = (off_t)(idx->ple_shards[sid].file_offset + local * (uint64_t)row_bytes);
        size_t done = 0u;
        uint8_t *out = (uint8_t *)dst;
        while (done < row_bytes) {
            ssize_t n = pread(idx->ple_fd, out + done, row_bytes - done, off + (off_t)done);
            if (n <= 0) {
                memset(out + done, 0, row_bytes - done);
                break;
            }
            done += (size_t)n;
        }
    } else {
        memset(dst, 0, row_bytes);
    }
}

static void *q4_ple_worker_main(void *arg) {
    Q4PleWorkerArg *wa = (Q4PleWorkerArg *)arg;
    Q4PlePool *p = wa->pool;
    const int is_extra = wa->is_extra;
    free(wa);
    uint32_t seen_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        if (is_extra) {
            while (!p->stop && p->extra_gen == seen_gen) pthread_cond_wait(&p->cv_extra, &p->mu);
            if (p->stop) { pthread_mutex_unlock(&p->mu); return NULL; }
            seen_gen = p->extra_gen;
        } else {
            while (!p->stop && p->gen == seen_gen) pthread_cond_wait(&p->cv_work, &p->mu);
            if (p->stop) { pthread_mutex_unlock(&p->mu); return NULL; }
            seen_gen = p->gen;
        }
        const Q4StIndex *idx = p->idx;
        const uint32_t *row_ids = p->row_ids;
        uint16_t *dst = p->dst_bf16;
        uint32_t total = p->total_heads;
        uint32_t step = p->chunk_step;
        uint32_t dim = (idx->ple_dim > 0u) ? idx->ple_dim : 128u;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            uint32_t start = atomic_fetch_add_explicit(&p->next_item, step, memory_order_relaxed);
            if (start >= total) break;
            uint32_t end = start + step;
            if (end > total) end = total;
            for (uint32_t i = start; i < end; ++i) {
                q4_ple_read_one(idx, (uint64_t)row_ids[i], dim, dst + (size_t)i * dim);
            }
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
    Q4PlePool *p = (Q4PlePool *)calloc(1u, sizeof(Q4PlePool));
    if (p == NULL) return SF_ERR_OUT_OF_MEMORY;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_extra, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    uint32_t started = 0u;
    for (uint32_t i = 0u; i < Q4_TP2_PLE_WORKERS; ++i) {
        Q4PleWorkerArg *wa = (Q4PleWorkerArg *)malloc(sizeof(Q4PleWorkerArg));
        if (wa == NULL) break;
        wa->pool = p;
        wa->is_extra = (i >= Q4_TP2_PLE_BASE_WORKERS) ? 1 : 0;
        if (pthread_create(&p->threads[i], NULL, q4_ple_worker_main, wa) != 0) {
            free(wa);
            break;
        }
        ++started;
    }
    if (started < Q4_TP2_PLE_WORKERS) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_cond_broadcast(&p->cv_extra);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < started; ++i) pthread_join(p->threads[i], NULL);
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_extra);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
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
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_work);
        pthread_cond_broadcast(&p->cv_extra);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0u; i < Q4_TP2_PLE_WORKERS; ++i) {
            pthread_join(p->threads[i], NULL);
        }
        pthread_cond_destroy(&p->cv_done);
        pthread_cond_destroy(&p->cv_extra);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->mu);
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
    if (p == NULL || total_heads < 4u) {
        for (uint32_t i = 0u; i < total_heads; ++i) {
            q4_ple_read_one(idx, (uint64_t)row_ids[i], dim, dst_bf16 + (size_t)i * dim);
        }
        return;
    }
    const int use_extra = (total_heads >= 512u) ? 1 : 0;
    pthread_mutex_lock(&p->mu);
    p->idx = idx;
    p->row_ids = row_ids;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    p->chunk_step = use_extra ? 8u : 1u;
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = use_extra ? Q4_TP2_PLE_WORKERS : Q4_TP2_PLE_BASE_WORKERS;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    if (use_extra) {
        p->extra_gen += 1u;
        pthread_cond_broadcast(&p->cv_extra);
    }
    while (p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

void q4_tp2_drop_weight_cache(const Q4StIndex *idx, const char *model_dir) {
    if (idx == NULL || idx->shards == NULL || model_dir == NULL) return;
    for (uint32_t i = 0u; i < idx->num_shards; ++i) {
        if (idx->shards[i].filename == NULL) continue;
        char path[1024];
        int n = snprintf(path, sizeof(path), "%s/%s", model_dir, idx->shards[i].filename);
        if (n <= 0 || (size_t)n >= sizeof(path)) continue;
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    }
}
