/*
 * q4_safetensors.c — Sharded safetensors mmap index & PLE n-gram host gather.
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_safetensors.h"

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void set_err(char *err, size_t cap, const char *msg) {
    if (err == NULL || cap == 0u) return;
    size_t n = (msg != NULL) ? strlen(msg) : 0u;
    if (n >= cap) n = cap - 1u;
    if (n > 0u) memcpy(err, msg, n);
    err[n] = '\0';
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ull;
    while (*s != '\0') {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 1099511628211ull;
    }
    return h;
}

static uint32_t parse_dtype(const char *s, size_t len) {
    if (len == 3u && memcmp(s, "F32", 3) == 0) return Q4_DTYPE_F32;
    if (len == 3u && memcmp(s, "F16", 3) == 0) return Q4_DTYPE_F16;
    if (len == 4u && memcmp(s, "BF16", 4) == 0) return Q4_DTYPE_BF16;
    if (len == 2u && memcmp(s, "I8", 2) == 0) return Q4_DTYPE_I8;
    if (len == 3u && memcmp(s, "I16", 3) == 0) return Q4_DTYPE_I16;
    if (len == 2u && memcmp(s, "U8", 2) == 0) return Q4_DTYPE_U8;
    if (len == 3u && memcmp(s, "I32", 3) == 0) return Q4_DTYPE_I32;
    return Q4_DTYPE_UNKNOWN;
}

static float f16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15u) << 31u, exp = (uint32_t)((h >> 10u) & 0x1Fu), mant = (uint32_t)(h & 0x3FFu), f = 0u;
    if (exp == 0u) {
        if (mant == 0u) f = sign;
        else { exp = 113u; while ((mant & 0x400u) == 0u) { mant <<= 1u; exp -= 1u; } f = sign | (exp << 23u) | ((mant & 0x3FFu) << 13u); }
    } else if (exp == 31u) f = sign | (0xFFu << 23u) | (mant << 13u);
    else f = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f; memcpy(&out, &f, sizeof(out)); return out;
}

static float bf16_to_f32_host(uint16_t b) {
    uint32_t f = ((uint32_t)b) << 16u; float out = 0.0f; memcpy(&out, &f, sizeof(out)); return out;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && ((unsigned char)*p <= ' ')) ++p;
    return p;
}

static const char *parse_u64(const char *p, const char *end, uint64_t *out) {
    uint64_t v = 0ull;
    while (p < end && (unsigned char)(*p - '0') <= 9u) {
        v = v * 10ull + (uint64_t)(*p - '0');
        ++p;
    }
    *out = v;
    return p;
}

static int is_unused_tensor(const char *k, size_t kl) {
    if (kl >= 13u && memcmp(k, "model.visual.", 13) == 0) return 1;
    if (kl >= 4u && memcmp(k, "mtp.", 4) == 0) return 1;
    if (kl >= 8u) {
        for (size_t i = 0u; i + 8u <= kl; ++i) {
            if (k[i] == '.' && memcmp(k + i, ".visual.", 8) == 0) return 1;
        }
    }
    return 0;
}

static const char *parse_jstr(const char *p, const char *end, const char **out_s, size_t *out_len) {
    p = skip_ws(p, end);
    if (p >= end || *p != '"') return NULL;
    ++p;
    const char *start = p;
    while (p < end && *p != '"') {
        if (*p == '\\' && (p + 1) < end) p += 2;
        else ++p;
    }
    if (p >= end) return NULL;
    *out_s = start;
    *out_len = (size_t)(p - start);
    return p + 1;
}

static const char *skip_jval(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') { const char *s = NULL; size_t l = 0u; return parse_jstr(p, end, &s, &l); }
    if (*p == '{' || *p == '[') {
        char open = *p++, close = (open == '{') ? '}' : ']';
        for (int depth = 1; p < end && depth > 0; ) {
            if (*p == '"') { const char *s = NULL; size_t l = 0u; if ((p = parse_jstr(p, end, &s, &l)) == NULL) return NULL; continue; }
            if (*p == open) ++depth; else if (*p == close) --depth;
            ++p;
        }
        return (p <= end) ? p : NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && (unsigned char)*p > ' ') ++p;
    return p;
}

static SfStatus add_entry(Q4StIndex *idx, const Q4StEntry *ent) {
    if (idx->num_entries >= idx->cap_entries) {
        uint32_t ncap = (idx->cap_entries == 0u) ? 65536u : (idx->cap_entries * 2u);
        Q4StEntry *ne = (Q4StEntry *)realloc(idx->entries, (size_t)ncap * sizeof(Q4StEntry));
        if (ne == NULL) return SF_ERR_OUT_OF_MEMORY;
        idx->entries = ne;
        idx->cap_entries = ncap;
    }
    idx->entries[idx->num_entries++] = *ent;
    return SF_OK;
}

static SfStatus parse_shard_header(Q4StIndex *idx, uint32_t shard_idx, char *err, size_t err_cap) {
    const SfMmapFile *mf = &idx->shards[shard_idx].mmap;
    if (mf->size < 8u) { set_err(err, err_cap, "safetensors shard smaller than 8 bytes"); return SF_ERR_WEIGHTS; }
    uint64_t hlen = 0ull;
    memcpy(&hlen, mf->data, 8u);
    if (hlen == 0ull || (8ull + hlen) > mf->size) {
        set_err(err, err_cap, "safetensors header length exceeds file size");
        return SF_ERR_WEIGHTS;
    }
#ifndef Q4_ENABLE_TP2
    char *arena = (char *)malloc((size_t)hlen + 1u);
    if (arena == NULL) return SF_ERR_OUT_OF_MEMORY;
    idx->shards[shard_idx].name_arena = arena;
    size_t arena_off = 0u;
#endif
    uint64_t data_base = 8ull + hlen;
    const char *p = (const char *)mf->data + 8u;
    const char *end = p + hlen;
    p = skip_ws(p, end);
    if (p >= end || *p != '{') return SF_ERR_WEIGHTS;
    ++p;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k = NULL; size_t klen = 0u;
        p = parse_jstr(p, end, &k, &klen);
        if (p == NULL) return SF_ERR_WEIGHTS;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') return SF_ERR_WEIGHTS;
        ++p;
        if ((klen == 12u && memcmp(k, "__metadata__", 12) == 0) || is_unused_tensor(k, klen)) {
            p = skip_jval(p, end);
            if (p == NULL) return SF_ERR_WEIGHTS;
        } else {
            p = skip_ws(p, end);
            if (p >= end || *p != '{') return SF_ERR_WEIGHTS;
            ++p;
            Q4StEntry ent;
            memset(&ent, 0, sizeof(ent));
            ent.shard_idx = shard_idx;
            uint64_t off0 = 0ull, off1 = 0ull;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == '}') { if (p < end) ++p; break; }
                const char *fk = NULL; size_t flen = 0u;
                p = parse_jstr(p, end, &fk, &flen);
                if (p == NULL) return SF_ERR_WEIGHTS;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') return SF_ERR_WEIGHTS;
                ++p;
                p = skip_ws(p, end);
                if (flen == 5u && memcmp(fk, "dtype", 5) == 0) {
                    const char *ds = NULL; size_t dlen = 0u;
                    p = parse_jstr(p, end, &ds, &dlen);
                    if (p == NULL) return SF_ERR_WEIGHTS;
                    ent.dtype = parse_dtype(ds, dlen);
                } else if (flen == 5u && memcmp(fk, "shape", 5) == 0) {
                    if (p >= end || *p != '[') return SF_ERR_WEIGHTS;
                    ++p;
                    while (p < end && *p != ']') {
                        p = skip_ws(p, end);
                        if (p < end && (unsigned char)(*p - '0') <= 9u) {
                            uint64_t d = 0ull;
                            p = parse_u64(p, end, &d);
                            if (ent.ndim < Q4_ST_MAX_DIMS) ent.shape[ent.ndim++] = d;
                        }
                        p = skip_ws(p, end);
                        if (p < end && *p == ',') ++p;
                    }
                    if (p < end && *p == ']') ++p;
                } else if (flen == 12u && memcmp(fk, "data_offsets", 12) == 0) {
                    if (p >= end || *p != '[') return SF_ERR_WEIGHTS;
                    ++p;
                    p = skip_ws(p, end); p = parse_u64(p, end, &off0);
                    p = skip_ws(p, end); if (p < end && *p == ',') ++p;
                    p = skip_ws(p, end); p = parse_u64(p, end, &off1);
                    p = skip_ws(p, end); if (p < end && *p == ']') ++p;
                } else {
                    p = skip_jval(p, end);
                    if (p == NULL) return SF_ERR_WEIGHTS;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
            if (off1 < off0 || (data_base + off1) > mf->size) {
                set_err(err, err_cap, "safetensors tensor offset out of bounds");
                return SF_ERR_WEIGHTS;
            }
#ifndef Q4_ENABLE_TP2
            ent.name = arena + arena_off;
            memcpy(ent.name, k, klen);
            ent.name[klen] = '\0';
            arena_off += klen + 1u;
#else
            ent.name = (char *)malloc(klen + 1u);
            if (ent.name == NULL) return SF_ERR_OUT_OF_MEMORY;
            memcpy(ent.name, k, klen);
            ent.name[klen] = '\0';
#endif
            ent.hash = fnv1a_str(ent.name);
            ent.data_offset = data_base + off0;
            ent.nbytes = off1 - off0;
            if (klen > 8u && memcmp(ent.name + klen - 8u, ".trellis", 8) == 0) idx->has_exl3 = 1u;
            if (klen > 9u && memcmp(ent.name + klen - 9u, ".int8_w32", 9) == 0) idx->has_int8_w32 = 1u;
            SfStatus st = add_entry(idx, &ent);
            if (st != SF_OK) {
#ifdef Q4_ENABLE_TP2
                free(ent.name);
#endif
                return st;
            }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    return SF_OK;
}

static SfStatus build_hash_table(Q4StIndex *idx) {
    uint32_t sz = 1024u;
    while (sz < idx->num_entries * 2u) sz <<= 1u;
    idx->buckets = (uint32_t *)calloc((size_t)sz, sizeof(uint32_t));
    if (idx->buckets == NULL) return SF_ERR_OUT_OF_MEMORY;
    idx->bucket_mask = sz - 1u;
    for (uint32_t i = 0u; i < idx->num_entries; ++i) {
        uint32_t slot = (uint32_t)idx->entries[i].hash & idx->bucket_mask;
        while (idx->buckets[slot] != 0u) slot = (slot + 1u) & idx->bucket_mask;
        idx->buckets[slot] = i + 1u;
    }
    return SF_OK;
}

static int add_unique_shard_name(char ***list, uint32_t *count, const char *s, size_t len) {
    for (uint32_t i = 0u; i < *count; ++i) {
        if (strlen((*list)[i]) == len && memcmp((*list)[i], s, len) == 0) return 0;
    }
    char **nl = (char **)realloc(*list, (size_t)(*count + 1u) * sizeof(char *));
    if (nl == NULL) return -1;
    *list = nl;
    char *cp = (char *)malloc(len + 1u);
    if (cp == NULL) return -1;
    memcpy(cp, s, len);
    cp[len] = '\0';
    (*list)[(*count)++] = cp;
    return 0;
}

static void detect_prefix_and_norms(Q4StIndex *idx) {
    Q4TensorView tv;
    if (q4_st_find(idx, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", &tv)) {
        strcpy(idx->lm_prefix, "model.language_model.");
    } else if (q4_st_find(idx, "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight", &tv)) {
        strcpy(idx->lm_prefix, "language_model.model.");
    } else {
        strcpy(idx->lm_prefix, "model.");
    }
    /* Detect centred norm storage (mean ~0 -> add 1.0, mean ~1 -> use directly). */
    idx->norms_around_one = 0u;
    if (q4_st_find_lm(idx, "layers.0.attn_hyper_connection.hc_norm.weight", &tv) && tv.ndim >= 1u) {
        size_t n = (size_t)tv.shape[0];
        if (n > 8192u) n = 8192u;
        float *tmp = (float *)malloc(n * sizeof(float));
        if (tmp != NULL) {
            if (q4_st_read_f32(&tv, tmp, n, 0) == SF_OK) {
                double sum = 0.0;
                for (size_t i = 0u; i < n; ++i) sum += (double)tmp[i];
                if ((sum / (double)n) > 0.5) idx->norms_around_one = 1u;
            }
            free(tmp);
        }
    }
}

SfStatus q4_st_open(const char *dir, Q4StIndex **out_idx, char *err, size_t err_cap) {
    if (dir == NULL || out_idx == NULL) return SF_ERR_INVALID_ARG;
    Q4StIndex *idx = (Q4StIndex *)calloc(1u, sizeof(Q4StIndex));
    if (idx == NULL) return SF_ERR_OUT_OF_MEMORY;
    idx->ple_fd = -1;

    char **shard_names = NULL;
    uint32_t nshards = 0u;
    char ipath[1024];
    snprintf(ipath, sizeof(ipath), "%s/model.safetensors.index.json", dir);
    FILE *f = fopen(ipath, "rb");
    if (f != NULL) {
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *buf = (sz > 0) ? (char *)malloc((size_t)sz + 1u) : NULL;
        if (buf == NULL) { fclose(f); q4_st_close(idx); return SF_ERR_OUT_OF_MEMORY; }
        size_t nr = fread(buf, 1u, (size_t)sz, f);
        fclose(f);
        buf[nr] = '\0';
        const char *wm = strstr(buf, "\"weight_map\"");
        const char *p = (wm != NULL) ? strchr(wm, '{') : NULL;
        const char *end = buf + nr;
        if (p != NULL) {
            ++p;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == '}') break;
                const char *k = NULL, *v = NULL; size_t kl = 0u, vl = 0u;
                p = parse_jstr(p, end, &k, &kl);
                if (p == NULL) break;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') break;
                ++p;
                p = parse_jstr(p, end, &v, &vl);
                if (p == NULL) break;
                if (!is_unused_tensor(k, kl) && add_unique_shard_name(&shard_names, &nshards, v, vl) != 0) {
                    free(buf); q4_st_close(idx); return SF_ERR_OUT_OF_MEMORY;
                }
                p = skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
        }
        free(buf);
    } else {
        if (add_unique_shard_name(&shard_names, &nshards, "model.safetensors", 17u) != 0) {
            q4_st_close(idx); return SF_ERR_OUT_OF_MEMORY;
        }
    }
    if (nshards == 0u) {
        q4_st_close(idx);
        set_err(err, err_cap, "no safetensors shards found in model_dir");
        return SF_ERR_IO;
    }

    idx->shards = (Q4StShard *)calloc((size_t)nshards, sizeof(Q4StShard));
    if (idx->shards == NULL) {
        for (uint32_t i = 0u; i < nshards; ++i) free(shard_names[i]);
        free(shard_names);
        q4_st_close(idx);
        return SF_ERR_OUT_OF_MEMORY;
    }
    idx->num_shards = nshards;

    for (uint32_t i = 0u; i < nshards; ++i) {
        idx->shards[i].filename = shard_names[i];
#ifndef Q4_ENABLE_TP2
        idx->shards[i].fd = -1;
#endif
        char spath[1024];
        snprintf(spath, sizeof(spath), "%s/%s", dir, shard_names[i]);
        SfStatus st = sf_mmap_open(spath, &idx->shards[i].mmap);
        if (st != SF_OK) {
            free(shard_names);
            q4_st_close(idx);
            set_err(err, err_cap, "failed to mmap safetensors shard");
            return st;
        }
#ifndef Q4_ENABLE_TP2
        idx->shards[i].fd = open(spath, O_RDONLY);
#ifdef POSIX_FADV_WILLNEED
        if (i == 0u && idx->shards[i].fd >= 0) {
            (void)posix_fadvise(idx->shards[i].fd, 0, (off_t)(128ull * 1024ull * 1024ull), POSIX_FADV_WILLNEED);
        }
#endif
#endif
        st = parse_shard_header(idx, i, err, err_cap);
        if (st != SF_OK) {
            free(shard_names);
            q4_st_close(idx);
            return st;
        }
    }
    free(shard_names);

    SfStatus st = build_hash_table(idx);
    if (st != SF_OK) { q4_st_close(idx); return st; }
    detect_prefix_and_norms(idx);
    *out_idx = idx;
    return SF_OK;
}

SfStatus q4_st_open_ple(Q4StIndex *idx, const char *model_dir, char *err, size_t err_cap) {
    if (idx == NULL || model_dir == NULL) return SF_ERR_INVALID_ARG;
    char ppath[1024];
    snprintf(ppath, sizeof(ppath), "%s/ngram_embedding.safetensors", model_dir);
    int fd = open(ppath, O_RDONLY);
    if (fd < 0) return SF_OK; /* optional if not present */
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    struct stat st_buf;
    if (fstat(fd, &st_buf) != 0 || st_buf.st_size < 8) { close(fd); return SF_ERR_WEIGHTS; }
    uint64_t fsize = (uint64_t)st_buf.st_size;
    uint64_t hlen = 0ull;
    if (pread(fd, &hlen, 8u, 0) != 8 || 8ull + hlen > fsize || hlen > (64ull << 20u)) {
        close(fd);
        return SF_ERR_WEIGHTS;
    }
    char *hbuf = (char *)malloc((size_t)hlen + 1u);
    if (hbuf == NULL) { close(fd); return SF_ERR_OUT_OF_MEMORY; }
    size_t hread = 0u;
    while (hread < (size_t)hlen) {
        ssize_t n = pread(fd, hbuf + hread, (size_t)hlen - hread, (off_t)(8ull + hread));
        if (n <= 0) { free(hbuf); close(fd); return SF_ERR_IO; }
        hread += (size_t)n;
    }
    hbuf[hlen] = '\0';
    uint64_t base = 8ull + hlen;
    idx->ple_fd = fd;
    idx->ple_file_size = fsize;

    idx->ple_shards = (Q4PleShardView *)calloc(256u, sizeof(Q4PleShardView));
    if (idx->ple_shards == NULL) { free(hbuf); return SF_ERR_OUT_OF_MEMORY; }

    const char *p = hbuf;
    const char *end = p + hlen;
    uint32_t max_id = 0u;
    uint32_t found_cnt = 0u;
    p = skip_ws(p, end);
    if (p < end && *p == '{') ++p;
    while (p < end) {
        p = skip_ws(p, end);
        if (p >= end || *p == '}') break;
        const char *k = NULL; size_t kl = 0u;
        p = parse_jstr(p, end, &k, &kl);
        if (p == NULL) break;
        p = skip_ws(p, end);
        if (p >= end || *p != ':') break;
        ++p;
        if (kl == 12u && memcmp(k, "__metadata__", 12) == 0) {
            p = skip_jval(p, end);
        } else {
            uint32_t sid = 0u;
            int has_sid = 0;
            for (size_t i = 0u; i + 7u < kl; ++i) {
                if (i + 6u < kl && memcmp(k + i, "shard_", 6u) == 0 && isdigit((unsigned char)k[i + 6u])) {
                    sid = (uint32_t)strtoul(k + i + 6u, NULL, 10);
                    has_sid = 1;
                    break;
                }
                if (i + 11u < kl && memcmp(k + i, "embeddings.", 11u) == 0 && isdigit((unsigned char)k[i + 11u])) {
                    sid = (uint32_t)strtoul(k + i + 11u, NULL, 10);
                    has_sid = 1;
                    break;
                }
            }
            p = skip_ws(p, end);
            if (p >= end || *p != '{') break;
            ++p;
            uint64_t s0 = 0ull, s1 = 0ull, o0 = 0ull, o1 = 0ull;
            while (p < end) {
                p = skip_ws(p, end);
                if (p >= end || *p == '}') { if (p < end) ++p; break; }
                const char *fk = NULL; size_t fl = 0u;
                p = parse_jstr(p, end, &fk, &fl);
                if (p == NULL) break;
                p = skip_ws(p, end);
                if (p >= end || *p != ':') break;
                ++p;
                p = skip_ws(p, end);
                if (fl == 5u && memcmp(fk, "shape", 5) == 0 && p < end && *p == '[') {
                    ++p; p = skip_ws(p, end); p = parse_u64(p, end, &s0);
                    p = skip_ws(p, end); if (p < end && *p == ',') ++p;
                    p = skip_ws(p, end); p = parse_u64(p, end, &s1);
                    while (p < end && *p != ']') ++p;
                    if (p < end) ++p;
                } else if (fl == 12u && memcmp(fk, "data_offsets", 12) == 0 && p < end && *p == '[') {
                    ++p; p = skip_ws(p, end); p = parse_u64(p, end, &o0);
                    p = skip_ws(p, end); if (p < end && *p == ',') ++p;
                    p = skip_ws(p, end); p = parse_u64(p, end, &o1);
                    while (p < end && *p != ']') ++p;
                    if (p < end) ++p;
                } else { p = skip_jval(p, end); }
                p = skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
            if (has_sid && sid < 256u && o1 > o0 && (base + o1) <= fsize) {
                idx->ple_shards[sid].file_offset = base + o0;
                idx->ple_shards[sid].num_rows = s0;
                idx->ple_dim = (uint32_t)s1;
                if (sid + 1u > max_id) max_id = sid + 1u;
                found_cnt += 1u;
            }
        }
        p = skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    free(hbuf);
    if (found_cnt == 0u) {
        set_err(err, err_cap, "no ngram_embeddings shards parsed from ngram_embedding.safetensors");
        return SF_ERR_WEIGHTS;
    }
    idx->ple_num_shards = max_id;
    uint64_t cum = 0ull;
    for (uint32_t i = 0u; i < idx->ple_num_shards; ++i) {
        idx->ple_shards[i].row_start = cum;
        cum += idx->ple_shards[i].num_rows;
    }
    idx->ple_total_rows = cum;
    return q4_ple_pool_init(idx);
}

void q4_st_close(Q4StIndex *idx) {
    if (idx == NULL) return;
#ifdef Q4_ENABLE_TP2
    for (uint32_t i = 0u; i < idx->num_entries; ++i) free(idx->entries[i].name);
#endif
    free(idx->entries);
    free(idx->buckets);
    for (uint32_t i = 0u; i < idx->num_shards; ++i) {
        sf_mmap_close(&idx->shards[i].mmap);
#ifndef Q4_ENABLE_TP2
        if (idx->shards[i].fd >= 0) close(idx->shards[i].fd);
        free(idx->shards[i].name_arena);
#endif
        free(idx->shards[i].filename);
    }
    free(idx->shards);
    q4_ple_pool_destroy(idx);
    free(idx->ple_shards);
    free(idx);
}

int q4_st_find(const Q4StIndex *idx, const char *name, Q4TensorView *out_view) {
    if (idx == NULL || name == NULL || idx->buckets == NULL) return 0;
    uint64_t h = fnv1a_str(name);
    uint32_t slot = (uint32_t)h & idx->bucket_mask;
    while (idx->buckets[slot] != 0u) {
        const Q4StEntry *e = &idx->entries[idx->buckets[slot] - 1u];
        if (e->hash == h && strcmp(e->name, name) == 0) {
            if (out_view != NULL) {
                out_view->data = idx->shards[e->shard_idx].mmap.data + e->data_offset;
                out_view->nbytes = (size_t)e->nbytes;
                out_view->dtype = e->dtype;
                out_view->ndim = e->ndim;
                memcpy(out_view->shape, e->shape, sizeof(out_view->shape));
#ifndef Q4_ENABLE_TP2
                out_view->fd = idx->shards[e->shard_idx].fd;
                out_view->file_offset = e->data_offset;
#else
                out_view->fd = -1;
                out_view->file_offset = 0ull;
#endif
            }
            return 1;
        }
        slot = (slot + 1u) & idx->bucket_mask;
    }
    return 0;
}

int q4_st_find_lm(const Q4StIndex *idx, const char *suffix, Q4TensorView *out_view) {
    char full[256];
    int n = snprintf(full, sizeof(full), "%s%s", idx->lm_prefix, suffix);
    if (n <= 0 || (size_t)n >= sizeof(full)) return 0;
    return q4_st_find(idx, full, out_view);
}

SfStatus q4_st_read_f32(const Q4TensorView *view, float *dst, size_t count, int add_one) {
    if (view == NULL || dst == NULL) return SF_ERR_INVALID_ARG;
    float bias = add_one ? 1.0f : 0.0f;
    if (view->dtype == Q4_DTYPE_F32) {
        if (view->nbytes < count * 4u) return SF_ERR_WEIGHTS;
        const float *src = (const float *)view->data;
        for (size_t i = 0u; i < count; ++i) dst[i] = src[i] + bias;
        return SF_OK;
    }
    if (view->dtype == Q4_DTYPE_F16 || view->dtype == Q4_DTYPE_BF16) {
        if (view->nbytes < count * 2u) return SF_ERR_WEIGHTS;
        const uint16_t *src = (const uint16_t *)view->data;
        if (view->dtype == Q4_DTYPE_F16) for (size_t i = 0u; i < count; ++i) dst[i] = f16_to_f32_host(src[i]) + bias;
        else for (size_t i = 0u; i < count; ++i) dst[i] = bf16_to_f32_host(src[i]) + bias;
        return SF_OK;
    }
    return SF_ERR_WEIGHTS;
}
