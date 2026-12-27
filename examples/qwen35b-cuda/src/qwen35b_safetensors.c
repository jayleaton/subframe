/*
 * qwen35b_safetensors.c — Zero-dependency sharded safetensors mmap index
 * (via primitives/common/sf_mmap_weights.h) and host PLE n-gram gather.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen35b_safetensors.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QWEN_ST_MAX_HEADER_BYTES (128ull * 1024ull * 1024ull)

static void set_st_err(char *err, size_t cap, const char *msg) {
    if (err == NULL || cap == 0u) return;
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1u;
    memcpy(err, msg, n);
    err[n] = '\0';
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ull;
    for (; *s != '\0'; ++s) h = (h ^ (uint64_t)(unsigned char)(*s)) * 1099511628211ull;
    return h;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return (uint16_t)(u >> 16u);
}

static float fp8_e4m3_to_f32(uint8_t b) {
    uint32_t sign = (uint32_t)(b >> 7u), exp = (uint32_t)((b >> 3u) & 0xFu), mant = (uint32_t)(b & 0x7u);
    if (exp == 0xFu && mant == 0x7u) return 0.0f;
    float val = (exp == 0u)
        ? ((float)mant / 8.0f) * (1.0f / 64.0f)
        : (1.0f + (float)mant / 8.0f) * ldexpf(1.0f, (int)exp - 7);
    return (sign != 0u) ? -val : val;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && isspace((unsigned char)*p)) ++p;
    return p;
}

static int parse_u64_bounded(const char **pp, const char *end, uint64_t *out) {
    const char *p = skip_ws(*pp, end);
    if (p >= end || !isdigit((unsigned char)*p)) return 0;
    uint64_t val = 0u;
    while (p < end && isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - d) / 10u) return 0;
        val = val * 10u + d;
        ++p;
    }
    *pp = p;
    *out = val;
    return 1;
}

static const char *parse_str_raw(const char *p, const char *end, const char **out_s, size_t *out_len) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    *out_s = ++p;
    while (p < end && *p != '"') {
        if (*p == '\\') {
            if (p + 1 >= end) return NULL;
            p += 2;
        } else {
            ++p;
        }
    }
    if (p >= end) return NULL;
    *out_len = (size_t)(p - *out_s);
    return p + 1;
}

static const char *skip_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') {
        const char *s = NULL;
        size_t sl = 0u;
        return parse_str_raw(p, end, &s, &sl);
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p, close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        ++p;
        while (p < end && depth > 0) {
            if (*p == '"') {
                const char *s = NULL;
                size_t sl = 0u;
                p = parse_str_raw(p, end, &s, &sl);
                if (p == NULL) return NULL;
                continue;
            }
            if (*p == open_c) ++depth;
            else if (*p == close_c) --depth;
            ++p;
        }
        return (depth == 0) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) ++p;
    return p;
}

static uint32_t parse_dtype_tag(const char *s, size_t len) {
    if (len == 4u && memcmp(s, "BF16", 4u) == 0) return QWEN_DTYPE_BF16;
    if (len == 3u && memcmp(s, "F32", 3u) == 0) return QWEN_DTYPE_F32;
    if (len == 7u && memcmp(s, "F8_E4M3", 7u) == 0) return QWEN_DTYPE_F8_E4M3;
    if (len == 3u && memcmp(s, "I64", 3u) == 0) return QWEN_DTYPE_I64;
    if (len == 3u && memcmp(s, "F16", 3u) == 0) return QWEN_DTYPE_F16;
    return QWEN_DTYPE_UNKNOWN;
}

static uint64_t dtype_elem_bytes(uint32_t dtype) {
    if (dtype == QWEN_DTYPE_F8_E4M3) return 1u;
    if (dtype == QWEN_DTYPE_BF16 || dtype == QWEN_DTYPE_F16) return 2u;
    if (dtype == QWEN_DTYPE_F32) return 4u;
    return (dtype == QWEN_DTYPE_I64) ? 8u : 0u;
}

static int tensor_wanted(const char *s, size_t len) {
    if (len >= 13u && memcmp(s, "model.visual.", 13u) == 0) return 0;
    if (len >= 4u && memcmp(s, "mtp.", 4u) == 0) return 0;
    return !(len == 12u && memcmp(s, "__metadata__", 12u) == 0);
}

static int parse_tensor_obj(const char **pp, const char *end, uint64_t data_base, uint64_t file_size, QwenStTensor *t) {
    const char *p = skip_ws(*pp, end);
    if (p >= end || *p != '{') return 0;
    ++p;
    uint64_t off0 = 0u, off1 = 0u;
    int has_dtype = 0, has_shape = 0, has_offsets = 0, closed = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return 0;
        if (*p == '}') { ++p; closed = 1; break; }
        const char *fk = NULL;
        size_t fklen = 0u;
        p = parse_str_raw(p, end, &fk, &fklen);
        if (p == NULL) return 0;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return 0;
        p = skip_ws(p + 1, end);
        if (fklen == 5u && memcmp(fk, "dtype", 5u) == 0) {
            const char *dv = NULL;
            size_t dlen = 0u;
            p = parse_str_raw(p, end, &dv, &dlen);
            if (p == NULL) return 0;
            t->dtype = parse_dtype_tag(dv, dlen);
            has_dtype = 1;
        } else if (fklen == 5u && memcmp(fk, "shape", 5u) == 0 && p < end && *p == '[') {
            p = skip_ws(p + 1, end);
            t->rank = 0u;
            if (p < end && *p != ']') {
                for (;;) {
                    uint64_t d = 0u;
                    if (!parse_u64_bounded(&p, end, &d) || t->rank >= 4u) return 0;
                    t->shape[t->rank++] = d;
                    p = skip_ws(p, end);
                    if (p < end && *p == ',') { ++p; continue; }
                    break;
                }
            }
            if (p >= end || *p != ']') return 0;
            ++p;
            has_shape = 1;
        } else if (fklen == 12u && memcmp(fk, "data_offsets", 12u) == 0 && p < end && *p == '[') {
            ++p;
            if (!parse_u64_bounded(&p, end, &off0)) return 0;
            p = skip_ws(p, end);
            if (p >= end || *p != ',') return 0;
            ++p;
            if (!parse_u64_bounded(&p, end, &off1)) return 0;
            p = skip_ws(p, end);
            if (p >= end || *p != ']') return 0;
            ++p;
            has_offsets = 1;
        } else {
            p = skip_val(p, end);
            if (p == NULL) return 0;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (!closed || !has_dtype || !has_shape || !has_offsets) return 0;
    if (data_base > file_size || off1 < off0 || off1 > file_size - data_base) return 0;
    uint64_t bytes = off1 - off0, elem_bytes = dtype_elem_bytes(t->dtype);
    if (elem_bytes > 0u) {
        uint64_t elems = 1u;
        for (uint32_t r = 0u; r < t->rank; ++r) {
            if (t->shape[r] > 0u && elems > UINT64_MAX / t->shape[r]) return 0;
            elems *= t->shape[r];
        }
        if (elems > UINT64_MAX / elem_bytes || elems * elem_bytes != bytes) return 0;
    }
    t->data_offset = data_base + off0;
    t->data_bytes = bytes;
    *pp = p;
    return 1;
}

static int parse_shard_header(const SfMmapFile *mf, uint32_t shard_idx, QwenStTensor **arr, uint32_t *count, uint32_t *cap) {
    if (mf->size < 8u || mf->data == NULL) return 0;
    uint64_t hdr_len = 0u;
    memcpy(&hdr_len, mf->data, 8u);
    if (hdr_len == 0u || hdr_len > mf->size - 8u || hdr_len > QWEN_ST_MAX_HEADER_BYTES) return 0;
    const char *p = (const char *)(mf->data + 8u), *end = p + hdr_len;
    uint64_t data_base = 8u + hdr_len;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return 0;
    ++p;
    int closed = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) return 0;
        if (*p == '}') { closed = 1; break; }
        const char *k = NULL;
        size_t klen = 0u;
        p = parse_str_raw(p, end, &k, &klen);
        if (p == NULL) return 0;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return 0;
        ++p;
        if (!tensor_wanted(k, klen)) {
            p = skip_val(p, end);
            if (p == NULL) return 0;
        } else {
            QwenStTensor t;
            memset(&t, 0, sizeof(t));
            t.shard_idx = shard_idx;
            if (!parse_tensor_obj(&p, end, data_base, mf->size, &t)) return 0;
            t.name = (char *)malloc(klen + 1u);
            if (t.name == NULL) return 0;
            memcpy(t.name, k, klen);
            t.name[klen] = '\0';
            if (*count == *cap) {
                if (*cap > (1u << 28u)) { free(t.name); return 0; }
                uint32_t ncap = (*cap == 0u) ? 2048u : (*cap * 2u);
                QwenStTensor *narr = (QwenStTensor *)realloc(*arr, (size_t)ncap * sizeof(QwenStTensor));
                if (narr == NULL) { free(t.name); return 0; }
                *arr = narr;
                *cap = ncap;
            }
            (*arr)[(*count)++] = t;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    return closed;
}

static void free_shard_names(char **names, uint32_t from, uint32_t n) {
    if (names == NULL) return;
    for (uint32_t i = from; i < n; ++i) free(names[i]);
    free(names);
}

static int valid_shard_filename(const char *s, size_t len) {
    if (len == 0u || len >= 256u) return 0;
    if ((len == 1u && s[0] == '.') || (len == 2u && s[0] == '.' && s[1] == '.')) return 0;
    for (size_t i = 0u; i < len; ++i) {
        if (s[i] == '/' || s[i] == '\\' || s[i] == '\0') return 0;
        if (i + 1u < len && s[i] == '.' && s[i + 1u] == '.') return 0;
    }
    return 1;
}

static int collect_shard_names(const char *idx_text, char ***out_names, uint32_t *out_n) {
    const char *wm = qwen_find_json_key(idx_text, "weight_map");
    if (wm == NULL || *wm != '{') return 0;
    const char *p = wm + 1, *end = idx_text + strlen(idx_text);
    char **names = NULL;
    uint32_t n = 0u, cap = 0u;
    int closed = 0;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end) break;
        if (*p == '}') { closed = 1; break; }
        const char *k = NULL, *v = NULL;
        size_t klen = 0u, vlen = 0u;
        p = parse_str_raw(p, end, &k, &klen);
        if (p == NULL) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        p = parse_str_raw(p + 1, end, &v, &vlen);
        if (p == NULL || !valid_shard_filename(v, vlen)) break;
        int seen = 0;
        for (uint32_t i = 0u; i < n; ++i) {
            if (strlen(names[i]) == vlen && memcmp(names[i], v, vlen) == 0) { seen = 1; break; }
        }
        if (!seen) {
            if (n == cap) {
                uint32_t ncap = (cap == 0u) ? 64u : (cap * 2u);
                char **nn = (char **)realloc(names, (size_t)ncap * sizeof(char *));
                if (nn == NULL) { closed = 0; break; }
                names = nn;
                cap = ncap;
            }
            names[n] = (char *)malloc(vlen + 1u);
            if (names[n] == NULL) { closed = 0; break; }
            memcpy(names[n], v, vlen);
            names[n][vlen] = '\0';
            ++n;
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (!closed || n == 0u) { free_shard_names(names, 0u, n); return 0; }
    *out_names = names;
    *out_n = n;
    return 1;
}

static int bind_ple_table(QwenStIndex *idx, const QwenConfig *cfg) {
    if (cfg->ple_layer_idx == UINT32_MAX) return 1;
    char key[256];
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.layer_multipliers", cfg->ple_layer_idx);
    const QwenStTensor *tm = qwen_st_find(idx, key);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.ngram_heads_offsets", cfg->ple_layer_idx);
    const QwenStTensor *to = qwen_st_find(idx, key);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.ngram_heads_vocab_sizes", cfg->ple_layer_idx);
    const QwenStTensor *tv = qwen_st_find(idx, key);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.ngram_embedding.shard_0.weight", cfg->ple_layer_idx);
    const QwenStTensor *s0 = qwen_st_find(idx, key);
    if (tm == NULL && to == NULL && tv == NULL && s0 == NULL) return 1;
    if (tm == NULL || to == NULL || tv == NULL || s0 == NULL) return 0;
    if (tm->dtype != QWEN_DTYPE_I64 || to->dtype != QWEN_DTYPE_I64 || tv->dtype != QWEN_DTYPE_I64) return 0;
    const void *pm = qwen_st_data(idx, tm), *po = qwen_st_data(idx, to), *pv = qwen_st_data(idx, tv);
    if (pm == NULL || po == NULL || pv == NULL) return 0;
    if (tm->data_bytes < sizeof(idx->ple_multipliers) || to->data_bytes < sizeof(idx->ple_head_offsets)
        || tv->data_bytes < sizeof(idx->ple_head_vocab_sizes)) return 0;
    memcpy(idx->ple_multipliers, pm, sizeof(idx->ple_multipliers));
    memcpy(idx->ple_head_offsets, po, sizeof(idx->ple_head_offsets));
    memcpy(idx->ple_head_vocab_sizes, pv, sizeof(idx->ple_head_vocab_sizes));
    for (uint32_t h = 0u; h < QWEN_PLE_HEADS; ++h) {
        if (idx->ple_head_offsets[h] < 0 || idx->ple_head_vocab_sizes[h] <= 0) return 0;
    }

    idx->ple_weight_scale = 1.0f;
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.ngram_embedding.weight_scale", cfg->ple_layer_idx);
    const QwenStTensor *ts = qwen_st_find(idx, key);
    if (ts != NULL) {
        const void *ps = qwen_st_data(idx, ts);
        if (ps == NULL) return 0;
        if (ts->dtype == QWEN_DTYPE_BF16 && ts->data_bytes >= 2u) {
            uint16_t bits = 0u;
            memcpy(&bits, ps, 2u);
            idx->ple_weight_scale = bf16_bits_to_f32(bits);
        } else if (ts->dtype == QWEN_DTYPE_F32 && ts->data_bytes >= 4u) {
            memcpy(&idx->ple_weight_scale, ps, 4u);
        } else {
            return 0;
        }
    }
    if (cfg->ple_split_parts == 0u || cfg->ple_split_parts > QWEN_PLE_SHARDS) return 0;
    uint32_t parts = cfg->ple_split_parts;
    uint64_t total_rows = 0u;
    for (uint32_t s = 0u; s < parts; ++s) {
        snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.ple_embedding.ngram_embedding.shard_%u.weight", cfg->ple_layer_idx, s);
        const QwenStTensor *sh = qwen_st_find(idx, key);
        if (sh == NULL || sh->rank != 2u || sh->shape[0] == 0u || sh->shape[1] == 0u) return 0;
        if (sh->dtype != QWEN_DTYPE_F8_E4M3 && sh->dtype != QWEN_DTYPE_BF16) return 0;
        uint64_t elem_b = (sh->dtype == QWEN_DTYPE_F8_E4M3) ? 1u : 2u;
        if (s == 0u) {
            if (sh->shape[1] > (uint64_t)UINT32_MAX || (uint64_t)QWEN_PLE_HEADS * sh->shape[1] > (uint64_t)cfg->ple_embed_dim) return 0;
            idx->ple_is_fp8 = (sh->dtype == QWEN_DTYPE_F8_E4M3) ? 1u : 0u;
            idx->ple_shard_rows = sh->shape[0];
            idx->ple_head_dim = (uint32_t)sh->shape[1];
        } else {
            uint32_t is_fp8 = (sh->dtype == QWEN_DTYPE_F8_E4M3) ? 1u : 0u;
            if (is_fp8 != idx->ple_is_fp8 || sh->shape[1] != (uint64_t)idx->ple_head_dim) return 0;
            if ((s + 1u < parts && sh->shape[0] != idx->ple_shard_rows) || sh->shape[0] > idx->ple_shard_rows) return 0;
        }
        uint64_t row_bytes = (uint64_t)idx->ple_head_dim * elem_b;
        if (sh->shape[0] > UINT64_MAX / row_bytes || sh->data_bytes < sh->shape[0] * row_bytes) return 0;
        const uint8_t *sp = (const uint8_t *)qwen_st_data(idx, sh);
        if (sp == NULL || total_rows > UINT64_MAX - sh->shape[0]) return 0;
        idx->ple_shards[s] = sp;
        idx->ple_shard_row_counts[s] = sh->shape[0];
        total_rows += sh->shape[0];
    }
    for (uint32_t h = 0u; h < QWEN_PLE_HEADS; ++h) {
        uint64_t off = (uint64_t)idx->ple_head_offsets[h], vsz = (uint64_t)idx->ple_head_vocab_sizes[h];
        if (off > total_rows || vsz > total_rows - off) return 0;
    }
    idx->ple_num_shards = parts;
    for (uint32_t b = 0u; b < 256u; ++b) {
        idx->ple_fp8_to_bf16_lut[b] = f32_to_bf16_rne(fp8_e4m3_to_f32((uint8_t)b) * idx->ple_weight_scale);
    }
    idx->ple_ready = 1u;
    return 1;
}

SfStatus qwen_st_open(const char *model_dir, const QwenConfig *cfg, QwenStIndex *out_idx, char *err, size_t err_cap) {
    memset(out_idx, 0, sizeof(*out_idx));
    char idx_path[1024];
    int pn = snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_dir);
    if (pn <= 0 || (size_t)pn >= sizeof(idx_path)) {
        set_st_err(err, err_cap, "model_dir path too long");
        return SF_ERR_INVALID_ARG;
    }
    char **shard_names = NULL;
    uint32_t n_shards = 0u;
    char *idx_text = qwen_read_text_file(idx_path, NULL);
    if (idx_text != NULL) {
        int ok = collect_shard_names(idx_text, &shard_names, &n_shards);
        free(idx_text);
        if (!ok) { set_st_err(err, err_cap, "failed to parse model.safetensors.index.json"); return SF_ERR_WEIGHTS; }
    } else {
        shard_names = (char **)malloc(sizeof(char *));
        if (shard_names == NULL) return SF_ERR_OUT_OF_MEMORY;
        shard_names[0] = (char *)malloc(20u);
        if (shard_names[0] == NULL) { free(shard_names); return SF_ERR_OUT_OF_MEMORY; }
        memcpy(shard_names[0], "model.safetensors", 18u);
        n_shards = 1u;
    }

    out_idx->shards = (SfMmapFile *)calloc(n_shards, sizeof(SfMmapFile));
    if (out_idx->shards == NULL) { free_shard_names(shard_names, 0u, n_shards); return SF_ERR_OUT_OF_MEMORY; }
    out_idx->num_shards = n_shards;

    uint32_t tcap = 0u;
    for (uint32_t i = 0u; i < n_shards; ++i) {
        char spath[1024];
        int sn = snprintf(spath, sizeof(spath), "%s/%s", model_dir, shard_names[i]);
        free(shard_names[i]);
        if (sn <= 0 || (size_t)sn >= sizeof(spath)) {
            free_shard_names(shard_names, i + 1u, n_shards);
            qwen_st_close(out_idx);
            set_st_err(err, err_cap, "safetensors shard path too long");
            return SF_ERR_INVALID_ARG;
        }
        if (sf_mmap_open(spath, &out_idx->shards[i]) != SF_OK) {
            free_shard_names(shard_names, i + 1u, n_shards);
            qwen_st_close(out_idx);
            set_st_err(err, err_cap, "failed to mmap safetensors shard");
            return SF_ERR_IO;
        }
        if (!parse_shard_header(&out_idx->shards[i], i, &out_idx->tensors, &out_idx->num_tensors, &tcap)) {
            free_shard_names(shard_names, i + 1u, n_shards);
            qwen_st_close(out_idx);
            set_st_err(err, err_cap, "failed to parse safetensors shard header");
            return SF_ERR_WEIGHTS;
        }
    }
    free(shard_names);

    if (out_idx->num_tensors > (1u << 28u)) {
        qwen_st_close(out_idx);
        set_st_err(err, err_cap, "too many tensors in checkpoint");
        return SF_ERR_WEIGHTS;
    }
    uint32_t hcap = 4096u;
    while (hcap < out_idx->num_tensors * 2u) hcap <<= 1u;
    out_idx->hash_slots = (uint32_t *)calloc(hcap, sizeof(uint32_t));
    if (out_idx->hash_slots == NULL) { qwen_st_close(out_idx); return SF_ERR_OUT_OF_MEMORY; }
    out_idx->hash_cap = hcap;
    uint32_t mask = hcap - 1u;
    for (uint32_t i = 0u; i < out_idx->num_tensors; ++i) {
        uint32_t slot = (uint32_t)(fnv1a_str(out_idx->tensors[i].name) & mask);
        while (out_idx->hash_slots[slot] != 0u) slot = (slot + 1u) & mask;
        out_idx->hash_slots[slot] = i + 1u;
    }
    const QwenStTensor *fp8_probe = qwen_st_find(out_idx, "model.language_model.layers.0.mlp.experts.0.gate_proj.weight");
    out_idx->has_fp8_experts = (fp8_probe != NULL && fp8_probe->dtype == QWEN_DTYPE_F8_E4M3) ? 1u : 0u;
    if (!bind_ple_table(out_idx, cfg)) {
        qwen_st_close(out_idx);
        set_st_err(err, err_cap, "malformed PLE embedding tensors in checkpoint");
        return SF_ERR_WEIGHTS;
    }
    return SF_OK;
}

const QwenStTensor *qwen_st_find(const QwenStIndex *idx, const char *name) {
    if (idx == NULL || idx->hash_slots == NULL || idx->hash_cap == 0u || name == NULL) return NULL;
    uint32_t mask = idx->hash_cap - 1u, slot = (uint32_t)(fnv1a_str(name) & mask);
    while (idx->hash_slots[slot] != 0u) {
        const QwenStTensor *t = &idx->tensors[idx->hash_slots[slot] - 1u];
        if (strcmp(t->name, name) == 0) return t;
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

const void *qwen_st_data(const QwenStIndex *idx, const QwenStTensor *t) {
    if (idx == NULL || t == NULL || t->shard_idx >= idx->num_shards) return NULL;
    const void *ptr = NULL;
    return (sf_mmap_slice(&idx->shards[t->shard_idx], t->data_offset, t->data_bytes, &ptr) == SF_OK) ? ptr : NULL;
}

void qwen_st_close(QwenStIndex *idx) {
    if (idx == NULL) return;
    for (uint32_t i = 0u; i < idx->num_tensors; ++i) free(idx->tensors[i].name);
    free(idx->tensors);
    free(idx->hash_slots);
    for (uint32_t i = 0u; i < idx->num_shards; ++i) sf_mmap_close(&idx->shards[i]);
    free(idx->shards);
    memset(idx, 0, sizeof(*idx));
}

void qwen_ple_gather_host(
    const QwenStIndex *idx, const QwenConfig *cfg, const int64_t prev_ctx[2],
    const uint32_t *tokens, uint32_t count, int64_t next_ctx[2], uint16_t *out_bf16
) {
    int64_t eos = (int64_t)cfg->eos_token_id, h0 = prev_ctx[0], h1 = prev_ctx[1];
    uint32_t hdim = idx->ple_head_dim, embed_dim = cfg->ple_embed_dim;
    int valid_geom = (idx->ple_ready != 0u && idx->ple_shard_rows > 0u && hdim > 0u
                      && (uint64_t)QWEN_PLE_HEADS * (uint64_t)hdim <= (uint64_t)embed_dim);
    for (uint32_t i = 0u; i < count; ++i) {
        int64_t t0 = (int64_t)tokens[i], t1 = (h1 != eos) ? h1 : eos;
        int64_t t2 = (h1 != eos && h0 != eos) ? h0 : eos;
        uint16_t *row_out = out_bf16 + (size_t)i * embed_dim;
        memset(row_out, 0, (size_t)embed_dim * 2u);
        if (valid_geom) {
            uint64_t m0 = (uint64_t)t0 * (uint64_t)idx->ple_multipliers[0];
            uint64_t m1 = (uint64_t)t1 * (uint64_t)idx->ple_multipliers[1];
            uint64_t m2 = (uint64_t)t2 * (uint64_t)idx->ple_multipliers[2];
            uint64_t mix2 = m0 ^ m1, mix3 = mix2 ^ m2;
            for (uint32_t h = 0u; h < QWEN_PLE_HEADS; ++h) {
                uint64_t row = (((h < 8u) ? mix2 : mix3) % (uint64_t)idx->ple_head_vocab_sizes[h])
                             + (uint64_t)idx->ple_head_offsets[h];
                uint64_t shard = row / idx->ple_shard_rows, local = row % idx->ple_shard_rows;
                uint16_t *dst = row_out + (size_t)h * hdim;
                if (shard < idx->ple_num_shards && local < idx->ple_shard_row_counts[shard] && idx->ple_shards[shard] != NULL) {
                    if (idx->ple_is_fp8 != 0u) {
                        const uint8_t *src = idx->ple_shards[shard] + local * hdim;
                        for (uint32_t d = 0u; d < hdim; ++d) dst[d] = idx->ple_fp8_to_bf16_lut[src[d]];
                    } else {
                        memcpy(dst, idx->ple_shards[shard] + local * hdim * 2u, (size_t)hdim * 2u);
                    }
                }
            }
        }
        h0 = h1;
        h1 = t0;
    }
    next_ctx[0] = h0;
    next_ctx[1] = h1;
}
