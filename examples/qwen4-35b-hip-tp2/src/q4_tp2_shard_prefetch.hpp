#pragma once
/*
 * q4_tp2_shard_prefetch.hpp — Multi-threaded sequential NVMe page-cache warmer
 * overlapped with TP=2 weight sharding/upload to cut cold-start boot latency.
 */

#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "q4_safetensors.h"

static constexpr uint32_t Q4_TP2_SHARD_PF_THREADS = 4u;
static constexpr size_t   Q4_TP2_SHARD_PF_CHUNK   = 4u * 1024u * 1024u;

struct Q4Tp2ShardPfState {
    const Q4StIndex  *st;
    const char       *model_dir;
    uint64_t         *shard_chunks;
    uint64_t          total_chunks;
    std::atomic<uint64_t> next_chunk;
    std::atomic<int>      stop;
    pthread_t         threads[Q4_TP2_SHARD_PF_THREADS];
    uint32_t          started;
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
        const uint64_t c = pf->next_chunk.fetch_add(1ull, std::memory_order_relaxed);
        if (c >= pf->total_chunks) break;
        uint64_t rem = c;
        uint32_t si = 0u;
        while (si < ns && rem >= pf->shard_chunks[si]) { rem -= pf->shard_chunks[si]; ++si; }
        if (si >= ns || fds[si] < 0) continue;
        const size_t fsz = pf->st->shards[si].mmap.size;
        const uint64_t off = rem * (uint64_t)Q4_TP2_SHARD_PF_CHUNK;
        if (off >= fsz) continue;
        size_t take = (fsz - (size_t)off > Q4_TP2_SHARD_PF_CHUNK) ? Q4_TP2_SHARD_PF_CHUNK : (fsz - (size_t)off);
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

static inline void q4_tp2_shard_pf_start(
    Q4Tp2ShardPfState *pf, const Q4StIndex *st, const char *model_dir, int spawn_readers
) {
    pf->st = st; pf->model_dir = model_dir; pf->shard_chunks = nullptr;
    pf->total_chunks = 0ull; pf->next_chunk.store(0ull, std::memory_order_relaxed);
    pf->stop.store(0, std::memory_order_relaxed); pf->started = 0u;
    if (st == nullptr || st->num_shards == 0u) return;
    for (uint32_t i = 0u; i < st->num_shards; ++i) {
        if (st->shards[i].mmap.data != nullptr && st->shards[i].mmap.size > 0u)
            (void)madvise((void *)st->shards[i].mmap.data, st->shards[i].mmap.size, MADV_SEQUENTIAL);
    }
    if (!spawn_readers || model_dir == nullptr) return;
    pf->shard_chunks = (uint64_t *)calloc(st->num_shards, sizeof(uint64_t));
    if (pf->shard_chunks == nullptr) return;
    for (uint32_t i = 0u; i < st->num_shards; ++i) {
        uint64_t nc = (st->shards[i].mmap.size + Q4_TP2_SHARD_PF_CHUNK - 1u) / Q4_TP2_SHARD_PF_CHUNK;
        pf->shard_chunks[i] = nc;
        pf->total_chunks += nc;
    }
    if (pf->total_chunks == 0ull) return;
    for (uint32_t t = 0u; t < Q4_TP2_SHARD_PF_THREADS; ++t) {
        if (pthread_create(&pf->threads[t], nullptr, q4_tp2_shard_pf_worker, pf) != 0) break;
        pf->started += 1u;
    }
}

static inline void q4_tp2_shard_pf_stop(Q4Tp2ShardPfState *pf) {
    pf->stop.store(1, std::memory_order_relaxed);
    for (uint32_t t = 0u; t < pf->started; ++t) (void)pthread_join(pf->threads[t], nullptr);
    pf->started = 0u;
    free(pf->shard_chunks);
    pf->shard_chunks = nullptr;
}
