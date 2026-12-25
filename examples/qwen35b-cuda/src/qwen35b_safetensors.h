/*
 * qwen35b_safetensors.h — Zero-dependency config.json & sharded safetensors
 * loader built on primitives/common/lmf_mmap_weights.h, plus host PLE gather.
 */
#ifndef QWEN35B_SAFETENSORS_H
#define QWEN35B_SAFETENSORS_H

#include "qwen35b_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void qwen_config_init_defaults(QwenConfig *cfg);

/* Internal shared helpers implemented in qwen35b_config.c. */
char *qwen_read_text_file(const char *path, size_t *out_len);
const char *qwen_find_json_key(const char *hay, const char *key);

/* Returns LMF_OK; sets *out_found=1 if config.json was loaded, 0 if missing. */
LmfStatus qwen_config_load(
    const char *model_dir,
    QwenConfig *cfg,
    int *out_found,
    char *err,
    size_t err_cap
);

/* Open sharded or single-file safetensors in model_dir via lmf_mmap_weights.h. */
LmfStatus qwen_st_open(
    const char *model_dir,
    const QwenConfig *cfg,
    QwenStIndex *out_idx,
    char *err,
    size_t err_cap
);

const QwenStTensor *qwen_st_find(const QwenStIndex *idx, const char *name);
const void *qwen_st_data(const QwenStIndex *idx, const QwenStTensor *t);
void qwen_st_close(QwenStIndex *idx);

/* Compute BF16 PLE n-gram embeddings [count, ple_embed_dim] directly from mmap shards. */
void qwen_ple_gather_host(
    const QwenStIndex *idx,
    const QwenConfig *cfg,
    const int64_t prev_ctx[2],
    const uint32_t *tokens,
    uint32_t count,
    int64_t next_ctx[2],
    uint16_t *out_bf16
);

#ifdef __cplusplus
}
#endif

#endif /* QWEN35B_SAFETENSORS_H */
