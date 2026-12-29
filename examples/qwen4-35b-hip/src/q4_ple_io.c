/*
 * q4_ple_io.c — Parallel POSIX pread() + POSIX_FADV_RANDOM PLE n-gram table reader.
 *
 * Avoids Linux default mmap 128 KB readahead & single-threaded page-fault stalls on
 * 39 GiB ngram_embedding.safetensors by using a persistent zero-alloc 16-worker pool
 * issuing concurrent random 256-byte pread() calls at NVMe queue depth 16.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define Q4_PLE_WORKERS 16u

typedef struct Q4PlePool {
    pthread_t       threads[Q4_PLE_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    uint32_t        gen;
    uint32_t        active_workers;
    int             stop;
    /* Current batch parameters (read-only by workers during active gen) */
    const Q4StIndex *idx;
    const uint32_t  *row_ids;
    uint16_t        *dst_bf16;
    uint32_t         total_heads;
    _Atomic uint32_t next_item;
} Q4PlePool;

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
            uint32_t i = atomic_fetch_add_explicit(&p->next_item, 1u, memory_order_relaxed);
            if (i >= total) break;
            q4_ple_read_one(idx, (uint64_t)row_ids[i], dim, dst + (size_t)i * dim);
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

void q4_ple_pool_destroy(Q4StIndex *idx) {
    if (idx == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    if (p != NULL) {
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
    pthread_mutex_lock(&p->mu);
    p->idx = idx;
    p->row_ids = row_ids;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = Q4_PLE_WORKERS;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    while (p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}
