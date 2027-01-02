/*
 * q4_safetensors.h — Sharded safetensors mmap index & PLE n-gram table reader.
 */
#ifndef Q4_SAFETENSORS_H
#define Q4_SAFETENSORS_H

#include "q4_types.h"
#include "sf_mmap_weights.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_ST_MAX_DIMS 4u

typedef struct Q4TensorView {
    const uint8_t *data;
    size_t         nbytes;
    uint32_t       dtype;        /* enum Q4Dtype */
    uint32_t       ndim;
    uint64_t       shape[Q4_ST_MAX_DIMS];
    int            fd;
    uint64_t       file_offset;
} Q4TensorView;

typedef struct Q4StEntry {
    char          *name;
    uint64_t       hash;
    uint32_t       shard_idx;
    uint32_t       dtype;
    uint32_t       ndim;
    uint32_t       _pad0;
    uint64_t       shape[Q4_ST_MAX_DIMS];
    uint64_t       data_offset;  /* absolute byte offset in mapped shard */
    uint64_t       nbytes;
} Q4StEntry;

typedef struct Q4StShard {
    SfMmapFile mmap;
    char      *filename;
#ifndef Q4_ENABLE_TP2
    int        fd;
    char      *name_arena;
#endif
} Q4StShard;

typedef struct Q4PleShardView {
    uint64_t        file_offset; /* absolute byte offset in ngram_embedding.safetensors */
    uint64_t        num_rows;
    uint64_t        row_start;   /* global row offset */
} Q4PleShardView;

struct Q4StIndex {
    Q4StShard      *shards;
    uint32_t        num_shards;
    Q4StEntry      *entries;
    uint32_t        num_entries;
    uint32_t        cap_entries;
    uint32_t       *buckets;     /* open-addressed hash table (1-based entry index) */
    uint32_t        bucket_mask;
    uint32_t        has_exl3;
    uint32_t        has_int8_w32;
    uint32_t        norms_around_one;
    char            lm_prefix[64]; /* e.g. "model.language_model." or "model." */
    /* Optional 128-shard PLE n-gram embedding table (mmap + MADV_RANDOM, pread fallback) */
    int             ple_fd;
    uint64_t        ple_file_size;
    const uint8_t  *ple_mmap;
    uint32_t        ple_num_shards;
    Q4PleShardView *ple_shards;
    void           *ple_pool;
    uint64_t        ple_total_rows;
    uint32_t        ple_dim;       /* 128 per head */
};

SfStatus q4_st_open(const char *dir, Q4StIndex **out_idx, char *err, size_t err_cap);
SfStatus q4_st_open_ple(Q4StIndex *idx, const char *model_dir, char *err, size_t err_cap);
void     q4_st_release_weight_shards(Q4StIndex *idx, const char *model_dir);
void     q4_st_close(Q4StIndex *idx);
SfStatus q4_ple_pool_init(Q4StIndex *idx);
void     q4_ple_prefetch_start(Q4StIndex *idx);
#ifndef Q4_ENABLE_TP2
void     q4_ple_prefetch_pause(const Q4StIndex *idx, int pause);
#else
static inline void q4_ple_prefetch_pause(const Q4StIndex *idx, int pause) { (void)idx; (void)pause; }
#endif
void     q4_ple_pool_destroy(Q4StIndex *idx);

int      q4_st_find(const Q4StIndex *idx, const char *name, Q4TensorView *out_view);
int      q4_st_find_lm(const Q4StIndex *idx, const char *suffix, Q4TensorView *out_view);

/* Convert a 1D tensor view (F32/F16/BF16) into caller-allocated float array. */
SfStatus q4_st_read_f32(const Q4TensorView *view, float *dst, size_t count, int add_one);

/* Gather PLE BF16 rows [count * 16] from the 128-shard host-mmap table into dst_bf16 [count, 2048]. */
void     q4_st_gather_ple_bf16(const Q4StIndex *idx, const uint32_t *row_ids,
                               uint32_t total_heads, uint16_t *dst_bf16);
/* Non-blocking async PLE gather: caller must keep row_ids and dst_bf16 live until wait() returns. */
void     q4_st_gather_ple_start(const Q4StIndex *idx, const uint32_t *row_ids,
                                uint32_t total_heads, uint16_t *dst_bf16);
void     q4_st_gather_ple_wait(const Q4StIndex *idx);

#ifdef __cplusplus
}
#endif

#endif /* Q4_SAFETENSORS_H */
