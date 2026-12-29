/*
 * q4_ple_io.c — Parallel POSIX pread() + LBA offset-sorted async PLE n-gram table reader.
 *
 * Uses a persistent 32-worker pool with LBA sorting for large prefill batches (>= 256 heads)
 * and async start/wait hooks so chunk PLE I/O overlaps with GPU compute.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define Q4_PLE_WORKERS 32u

typedef struct Q4PleItem {
    uint64_t file_offset;
    uint32_t out_idx;
    uint32_t valid;
} Q4PleItem;

typedef struct Q4PlePool {
    pthread_t       threads[Q4_PLE_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    uint32_t        gen;
    uint32_t        active_workers;
    int             in_flight;
    int             stop;
    /* Current batch parameters (owned by pool during active gen) */
    const Q4StIndex *idx;
    uint16_t        *dst_bf16;
    Q4PleItem       *items;
    uint32_t         items_cap;
    uint32_t         total_heads;
    uint32_t         chunk_step;
    _Atomic uint32_t next_item;
} Q4PlePool;

static int q4_ple_item_cmp(const void *a, const void *b) {
    uint64_t oa = ((const Q4PleItem *)a)->file_offset;
    uint64_t ob = ((const Q4PleItem *)b)->file_offset;
    return (oa > ob) - (oa < ob);
}

static Q4PleItem q4_ple_resolve_item(
    const Q4StIndex *idx, uint64_t row, uint32_t dim, uint32_t out_idx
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
    Q4PleItem it;
    it.out_idx = out_idx;
    if (local < idx->ple_shards[sid].num_rows && idx->ple_fd >= 0) {
        it.file_offset = idx->ple_shards[sid].file_offset + local * (uint64_t)row_bytes;
        it.valid = 1u;
    } else {
        it.file_offset = 0ull;
        it.valid = 0u;
    }
    return it;
}

static void q4_ple_read_item(int fd, const Q4PleItem *it, uint32_t dim, uint16_t *dst_base) {
    const size_t row_bytes = (size_t)dim * sizeof(uint16_t);
    uint8_t *out = (uint8_t *)(dst_base + (size_t)it->out_idx * dim);
    if (!it->valid || fd < 0) {
        memset(out, 0, row_bytes);
        return;
    }
    off_t off = (off_t)it->file_offset;
    size_t done = 0u;
    while (done < row_bytes) {
        ssize_t n = pread(fd, out + done, row_bytes - done, off + (off_t)done);
        if (n <= 0) {
            memset(out + done, 0, row_bytes - done);
            break;
        }
        done += (size_t)n;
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
        const int fd = p->idx->ple_fd;
        const Q4PleItem *items = p->items;
        uint16_t *dst = p->dst_bf16;
        const uint32_t total = p->total_heads;
        const uint32_t step = p->chunk_step;
        const uint32_t dim = (p->idx->ple_dim > 0u) ? p->idx->ple_dim : 128u;
        pthread_mutex_unlock(&p->mu);

        for (;;) {
            uint32_t base = atomic_fetch_add_explicit(&p->next_item, step, memory_order_relaxed);
            if (base >= total) break;
            uint32_t end = (base + step < total) ? (base + step) : total;
            for (uint32_t i = base; i < end; ++i) {
                q4_ple_read_item(fd, &items[i], dim, dst);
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
        q4_st_gather_ple_bf16_wait(idx);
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
        free(p->items);
        free(p);
        idx->ple_pool = NULL;
    }
    if (idx->ple_fd >= 0) {
        close(idx->ple_fd);
        idx->ple_fd = -1;
    }
}

void q4_st_gather_ple_bf16_wait(const Q4StIndex *idx) {
    if (idx == NULL || idx->ple_pool == NULL) return;
    Q4PlePool *p = (Q4PlePool *)idx->ple_pool;
    pthread_mutex_lock(&p->mu);
    while (p->in_flight && p->active_workers > 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    p->in_flight = 0;
    pthread_mutex_unlock(&p->mu);
}

void q4_st_gather_ple_bf16_start(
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
            Q4PleItem it = q4_ple_resolve_item(idx, (uint64_t)row_ids[i], dim, i);
            q4_ple_read_item(idx->ple_fd, &it, dim, dst_bf16);
        }
        return;
    }
    q4_st_gather_ple_bf16_wait(idx);
    if (total_heads > p->items_cap) {
        Q4PleItem *ni = (Q4PleItem *)realloc(p->items, (size_t)total_heads * sizeof(Q4PleItem));
        if (ni == NULL) {
            for (uint32_t i = 0u; i < total_heads; ++i) {
                Q4PleItem it = q4_ple_resolve_item(idx, (uint64_t)row_ids[i], dim, i);
                q4_ple_read_item(idx->ple_fd, &it, dim, dst_bf16);
            }
            return;
        }
        p->items = ni;
        p->items_cap = total_heads;
    }
    for (uint32_t i = 0u; i < total_heads; ++i) {
        p->items[i] = q4_ple_resolve_item(idx, (uint64_t)row_ids[i], dim, i);
    }
    if (total_heads >= 256u) {
        qsort(p->items, total_heads, sizeof(Q4PleItem), q4_ple_item_cmp);
    }

    pthread_mutex_lock(&p->mu);
    p->idx = idx;
    p->dst_bf16 = dst_bf16;
    p->total_heads = total_heads;
    p->chunk_step = (total_heads >= 256u) ? 8u : 1u;
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    p->active_workers = Q4_PLE_WORKERS;
    p->in_flight = 1;
    p->gen += 1u;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
}

void q4_st_gather_ple_bf16(
    const Q4StIndex *idx,
    const uint32_t *row_ids,
    uint32_t total_heads,
    uint16_t *dst_bf16
) {
    q4_st_gather_ple_bf16_start(idx, row_ids, total_heads, dst_bf16);
    q4_st_gather_ple_bf16_wait(idx);
}
