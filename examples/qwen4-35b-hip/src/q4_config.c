/*
 * q4_config.c — Qwen4-35B-A3B & DFlash2 JSON config parser + PLE n-gram hashing.
 */
#include "q4_types.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, size_t cap, const char *msg) {
    if (err == NULL || cap == 0u) return;
    size_t n = (msg != NULL) ? strlen(msg) : 0u;
    if (n >= cap) n = cap - 1u;
    if (n > 0u) memcpy(err, msg, n);
    err[n] = '\0';
}

static char *read_file_text(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 16L * 1024L * 1024L) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (buf == NULL) { fclose(f); return NULL; }
    size_t n = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[n] = '\0';
    if (out_len != NULL) *out_len = n;
    return buf;
}

/* Locate top-level `"key":` inside the JSON object starting at `json` (respecting `{}`/`[]` depth). */
static const char *json_find_val(const char *json, const char *key) {
    if (json == NULL || key == NULL) return NULL;
    size_t klen = strlen(key);
    const char *p = json;
    while (*p && isspace((unsigned char)*p)) ++p;
    if (*p != '{') return NULL;
    ++p;
    int depth = 1;
    while (*p && depth > 0) {
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '{' || *p == '[') { ++depth; ++p; continue; }
        if (*p == '}' || *p == ']') { --depth; ++p; continue; }
        if (*p == '"') {
            const char *s = p + 1;
            ++p;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) ++p;
                ++p;
            }
            size_t slen = (size_t)(p - s);
            if (*p == '"') ++p;
            if (depth == 1) {
                const char *q = p;
                while (*q && isspace((unsigned char)*q)) ++q;
                if (*q == ':') {
                    ++q;
                    while (*q && isspace((unsigned char)*q)) ++q;
                    if (slen == klen && memcmp(s, key, klen) == 0) {
                        return q;
                    }
                    p = q;
                    continue;
                }
            }
            continue;
        }
        ++p;
    }
    return NULL;
}

static int json_get_u64(const char *json, const char *key, uint64_t *out) {
    const char *v = json_find_val(json, key);
    if (v == NULL) return 0;
    if (*v == '[') {
        ++v;
        while (*v && isspace((unsigned char)*v)) ++v;
    }
    if (!isdigit((unsigned char)*v)) return 0;
    char *end = NULL;
    unsigned long long val = strtoull(v, &end, 10);
    if (end == v) return 0;
    *out = (uint64_t)val;
    return 1;
}

static int json_get_u32(const char *json, const char *key, uint32_t *out) {
    uint64_t v = 0u;
    if (!json_get_u64(json, key, &v)) return 0;
    *out = (uint32_t)v;
    return 1;
}

static int json_get_f32(const char *json, const char *key, float *out) {
    const char *v = json_find_val(json, key);
    if (v == NULL) return 0;
    if (*v != '-' && *v != '+' && !isdigit((unsigned char)*v) && *v != '.') return 0;
    char *end = NULL;
    double val = strtod(v, &end);
    if (end == v) return 0;
    *out = (float)val;
    return 1;
}

static int json_get_bool(const char *json, const char *key, uint32_t *out) {
    const char *v = json_find_val(json, key);
    if (v == NULL) return 0;
    if (strncmp(v, "true", 4) == 0) { *out = 1u; return 1; }
    if (strncmp(v, "false", 5) == 0) { *out = 0u; return 1; }
    return 0;
}

static uint64_t splitmix64(uint64_t value) {
    uint64_t v = value + 0x9E3779B97F4A7C15ull;
    v = (v ^ (v >> 30u)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27u)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31u);
}

static int is_prime_u64(uint64_t n) {
    if (n < 2ull) return 0;
    if ((n % 2ull) == 0ull) return n == 2ull;
    for (uint64_t d = 3ull; d * d <= n; d += 2ull) {
        if ((n % d) == 0ull) return 0;
    }
    return 1;
}

static uint64_t nth_prime_after(uint64_t start, uint64_t count) {
    uint64_t p = start;
    while (count > 0ull) {
        ++p;
        while (!is_prime_u64(p)) ++p;
        --count;
    }
    return p;
}

void q4_ple_init_tables(Q4PleParams *ple, uint32_t vocab_size) {
    const uint64_t golden = 0x9E3779B97F4A7C15ull;
    uint64_t total = 0ull;
    uint64_t base = (ple->vocab_base > 0ull) ? ple->vocab_base : 10000000ull;
    for (uint32_t h = 0u; h < Q4_NGRAM_HEADS; ++h) {
        uint64_t sz = nth_prime_after(base - 1ull, (uint64_t)(h + 1u));
        ple->table_sizes[h] = (int64_t)sz;
        ple->table_offsets[h] = (int64_t)total;
        total += sz;
    }
    ple->total_rows = total;
    uint64_t v = (vocab_size > 0u) ? (uint64_t)vocab_size : 1ull;
    uint64_t half = (((1ull << 63u) - 1ull) / v) / 2ull;
    if (half < 1ull) half = 1ull;
    for (uint32_t i = 0u; i < Q4_NGRAM_N; ++i) {
        uint64_t m = 2ull * (splitmix64(ple->seed + golden * (uint64_t)(i + 1u)) % half) + 1ull;
        ple->multipliers[i] = (int64_t)m;
    }
}

void q4_ple_hash_ids(
    const Q4PleParams *ple,
    const int64_t history[Q4_NGRAM_CTX],
    const uint32_t *tokens,
    uint32_t count,
    uint32_t *out_ids,
    int64_t out_next_history[Q4_NGRAM_CTX]
) {
    int64_t seq[Q4_NGRAM_CTX + 1u];
    seq[0] = history[0];
    seq[1] = history[1];
    uint32_t run = 0u;
    for (uint32_t i = 0u; i < Q4_NGRAM_CTX; ++i) {
        if (seq[i] == ple->eos_token_id) {
            run = 0u;
        } else if (run < Q4_NGRAM_CTX) {
            run += 1u;
        }
    }
    uint32_t per = (ple->heads_per_ngram > 0u) ? ple->heads_per_ngram : 8u;
    for (uint32_t r = 0u; r < count; ++r) {
        int64_t tok = (int64_t)tokens[r];
        seq[Q4_NGRAM_CTX] = tok;
        uint32_t *row = out_ids + (size_t)r * Q4_NGRAM_HEADS;
        for (uint32_t h = 0u; h < Q4_NGRAM_HEADS; ++h) {
            uint32_t span = 2u + (h / per);
            uint64_t mixed = 0ull;
            for (uint32_t q = 0u; q < span; ++q) {
                int64_t t = (run >= q) ? seq[Q4_NGRAM_CTX - q] : ple->eos_token_id;
                uint64_t term = (uint64_t)t * (uint64_t)ple->multipliers[q];
                mixed = (q == 0u) ? term : (mixed ^ term);
            }
            int64_t sm = (int64_t)mixed;
            int64_t sz = ple->table_sizes[h];
            int64_t mod = sm % sz;
            if (mod < 0) mod += sz;
            row[h] = (uint32_t)(mod + ple->table_offsets[h]);
        }
        if (tok == ple->eos_token_id) {
            run = 0u;
        } else if (run < Q4_NGRAM_CTX) {
            run += 1u;
        }
        seq[0] = seq[1];
        seq[1] = tok;
    }
    if (out_next_history != NULL) {
        out_next_history[0] = seq[0];
        out_next_history[1] = seq[1];
    }
}

void q4_config_init_defaults(Q4Config *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers = 40u;
    cfg->hidden_size = 2048u;
    cfg->vocab_size = 248320u;
    cfg->max_position_embeddings = 1048576u;
    cfg->hc_count = 4u;
    cfg->hc_lowrank = 256u;
    cfg->num_attention_heads = 16u;
    cfg->num_key_value_heads = 2u;
    cfg->head_dim = 256u;
    cfg->rotary_dim = 64u;
    cfg->rope_theta = 10000000.0f;
    cfg->rms_norm_eps = 1e-6f;
    cfg->indexer_budget = 2048u;
    cfg->indexer_compress_ratio = 4u;
    cfg->indexer_head_dim = 128u;
    cfg->indexer_n_heads = 4u;
    cfg->indexer_kv_heads = 1u;
    cfg->linear_conv_kernel = 4u;
    cfg->linear_key_heads = 16u;
    cfg->linear_key_dim = 128u;
    cfg->linear_value_heads = 32u;
    cfg->linear_value_dim = 128u;
    cfg->gdn_gate_silu = 0u; /* output_gate_type = sigmoid in Qwen4 */
    cfg->num_experts = 256u;
    cfg->num_experts_per_tok = 8u;
    cfg->moe_intermediate_size = 512u;
    cfg->shared_intermediate_size = 512u;
    cfg->eos_token_id = 248044u;
    cfg->bos_token_id = 248044u;
    for (uint32_t i = 0u; i < cfg->num_layers; ++i) {
        cfg->layer_types[i] = ((i % 4u) == 3u) ? Q4_LAYER_FULL_QSA : Q4_LAYER_LINEAR_GDN;
    }
    cfg->ple.layer_id = 1u;
    cfg->ple.embed_dim = 2048u;
    cfg->ple.conv_kernel = 4u;
    cfg->ple.ngram_n = 3u;
    cfg->ple.heads_per_ngram = 8u;
    cfg->ple.split_parts = 128u;
    cfg->ple.vocab_base = 10000000ull;
    cfg->ple.vocab_divisible = 512ull;
    cfg->ple.seed = 1234ull;
    cfg->ple.eos_token_id = (int64_t)cfg->eos_token_id;
    q4_ple_init_tables(&cfg->ple, cfg->vocab_size);
}

void q4_dflash_config_init_defaults(Q4DflashConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers = 5u;
    cfg->hidden_size = 2048u;
    cfg->intermediate_size = 6144u;
    cfg->vocab_size = 248320u;
    cfg->num_attention_heads = 16u;
    cfg->num_key_value_heads = 2u;
    cfg->head_dim = 128u;
    cfg->sliding_window = 2048u;
    cfg->block_size = 8u;
    cfg->mask_token_id = 248077u;
    cfg->conv_kernel_size = 2u;
    cfg->conv_group_size = 16u;
    cfg->selector_rank = 256u;
    cfg->selector_top_k = 16u;
    cfg->is_causal = 1u;
    cfg->num_target_layers = 5u;
    cfg->target_layer_ids[0] = 19u;
    cfg->target_layer_ids[1] = 23u;
    cfg->target_layer_ids[2] = 27u;
    cfg->target_layer_ids[3] = 31u;
    cfg->target_layer_ids[4] = 35u;
    cfg->rope_theta = 10000000.0f;
    cfg->rms_norm_eps = 1e-6f;
}

SfStatus q4_config_load(
    const char *model_dir,
    Q4Config *cfg,
    int *out_found,
    char *err,
    size_t err_cap
) {
    q4_config_init_defaults(cfg);
    if (out_found != NULL) *out_found = 0;
    if (model_dir == NULL || model_dir[0] == '\0') return SF_OK;

    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/config.json", model_dir);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        set_err(err, err_cap, "model_dir path too long");
        return SF_ERR_INVALID_ARG;
    }
    char *text = read_file_text(path, NULL);
    if (text == NULL) return SF_OK;
    if (out_found != NULL) *out_found = 1;

    const char *scope = json_find_val(text, "text_config");
    if (scope == NULL) scope = text;

    (void)json_get_u32(scope, "num_hidden_layers", &cfg->num_layers);
    (void)json_get_u32(scope, "hidden_size", &cfg->hidden_size);
    (void)json_get_u32(scope, "vocab_size", &cfg->vocab_size);
    (void)json_get_u32(scope, "max_position_embeddings", &cfg->max_position_embeddings);
    (void)json_get_u32(scope, "hc_count", &cfg->hc_count);
    (void)json_get_u32(scope, "hc_lowrank", &cfg->hc_lowrank);
    (void)json_get_u32(scope, "num_attention_heads", &cfg->num_attention_heads);
    (void)json_get_u32(scope, "num_key_value_heads", &cfg->num_key_value_heads);
    (void)json_get_u32(scope, "head_dim", &cfg->head_dim);
    (void)json_get_f32(scope, "rope_theta", &cfg->rope_theta);
    (void)json_get_f32(scope, "rms_norm_eps", &cfg->rms_norm_eps);
    const char *rp = json_find_val(scope, "rope_parameters");
    if (rp == NULL) rp = json_find_val(scope, "rope_scaling");
    if (rp != NULL) {
        (void)json_get_f32(rp, "rope_theta", &cfg->rope_theta);
    }
    float prf = 0.25f;
    if ((json_get_f32(scope, "partial_rotary_factor", &prf)
         || (rp != NULL && json_get_f32(rp, "partial_rotary_factor", &prf)))
        && prf > 0.0f && prf <= 1.0f) {
        cfg->rotary_dim = (uint32_t)(cfg->head_dim * prf + 0.5f);
    }
    (void)json_get_u32(scope, "indexer_budget", &cfg->indexer_budget);
    (void)json_get_u32(scope, "indexer_compress_ratio", &cfg->indexer_compress_ratio);
    (void)json_get_u32(scope, "indexer_head_dim", &cfg->indexer_head_dim);
    (void)json_get_u32(scope, "indexer_n_heads", &cfg->indexer_n_heads);
    (void)json_get_u32(scope, "indexer_kv_heads", &cfg->indexer_kv_heads);
    (void)json_get_u32(scope, "linear_conv_kernel_dim", &cfg->linear_conv_kernel);
    (void)json_get_u32(scope, "linear_num_key_heads", &cfg->linear_key_heads);
    (void)json_get_u32(scope, "linear_key_head_dim", &cfg->linear_key_dim);
    (void)json_get_u32(scope, "linear_num_value_heads", &cfg->linear_value_heads);
    (void)json_get_u32(scope, "linear_value_head_dim", &cfg->linear_value_dim);
    (void)json_get_u32(scope, "num_experts", &cfg->num_experts);
    (void)json_get_u32(scope, "num_experts_per_tok", &cfg->num_experts_per_tok);
    (void)json_get_u32(scope, "moe_intermediate_size", &cfg->moe_intermediate_size);
    (void)json_get_u32(scope, "shared_expert_intermediate_size", &cfg->shared_intermediate_size);
    (void)json_get_u32(scope, "eos_token_id", &cfg->eos_token_id);
    (void)json_get_u32(scope, "bos_token_id", &cfg->bos_token_id);
    const char *og = json_find_val(scope, "output_gate_type");
    if (og != NULL && strncmp(og, "\"silu\"", 6) == 0) {
        cfg->gdn_gate_silu = 1u;
    } else if (og != NULL && strncmp(og, "\"sigmoid\"", 9) == 0) {
        cfg->gdn_gate_silu = 0u;
    }

    uint32_t raw_ple_id = 0u;
    if (json_get_u32(scope, "ple_layer_ids", &raw_ple_id)) {
        cfg->ple.layer_id = (raw_ple_id > 0u) ? (raw_ple_id - 1u) : 0u;
    }
    (void)json_get_u32(scope, "ple_embed_dim", &cfg->ple.embed_dim);
    (void)json_get_u32(scope, "ple_conv_kernel_size", &cfg->ple.conv_kernel);
    (void)json_get_u32(scope, "ngram_size", &cfg->ple.ngram_n);
    (void)json_get_u32(scope, "heads_per_ngram", &cfg->ple.heads_per_ngram);
    (void)json_get_u32(scope, "split_ngram_parts", &cfg->ple.split_parts);
    (void)json_get_u64(scope, "ngram_vocab_size_base", &cfg->ple.vocab_base);
    (void)json_get_u64(scope, "make_ngram_vocab_size_divisible_by", &cfg->ple.vocab_divisible);
    (void)json_get_u64(scope, "seed", &cfg->ple.seed);
    cfg->ple.eos_token_id = (int64_t)cfg->eos_token_id;

    if (cfg->num_layers == 0u || cfg->num_layers > Q4_MAX_LAYERS) {
        free(text);
        set_err(err, err_cap, "num_hidden_layers out of supported range");
        return SF_ERR_WEIGHTS;
    }

    /* Parse explicit layer_types array if present. */
    const char *lt = json_find_val(scope, "layer_types");
    if (lt != NULL && *lt == '[') {
        uint32_t idx = 0u;
        const char *p = lt + 1;
        while (*p && *p != ']' && idx < cfg->num_layers) {
            if (*p == '"') {
                ++p;
                if (strncmp(p, "full_attention", 14) == 0) {
                    cfg->layer_types[idx++] = Q4_LAYER_FULL_QSA;
                } else {
                    cfg->layer_types[idx++] = Q4_LAYER_LINEAR_GDN;
                }
                while (*p && *p != '"') ++p;
                if (*p == '"') ++p;
            } else {
                ++p;
            }
        }
    } else {
        for (uint32_t i = 0u; i < cfg->num_layers; ++i) {
            cfg->layer_types[i] = ((i % 4u) == 3u) ? Q4_LAYER_FULL_QSA : Q4_LAYER_LINEAR_GDN;
        }
    }

    q4_ple_init_tables(&cfg->ple, cfg->vocab_size);
    free(text);
    return SF_OK;
}

SfStatus q4_dflash_config_load(
    const char *drafter_dir,
    Q4DflashConfig *cfg,
    int *out_found,
    char *err,
    size_t err_cap
) {
    q4_dflash_config_init_defaults(cfg);
    if (out_found != NULL) *out_found = 0;
    if (drafter_dir == NULL || drafter_dir[0] == '\0') return SF_OK;

    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/config.json", drafter_dir);
    if (n <= 0 || (size_t)n >= sizeof(path)) {
        set_err(err, err_cap, "drafter_dir path too long");
        return SF_ERR_INVALID_ARG;
    }
    char *text = read_file_text(path, NULL);
    if (text == NULL) return SF_OK;
    if (out_found != NULL) *out_found = 1;

    (void)json_get_u32(text, "num_hidden_layers", &cfg->num_layers);
    (void)json_get_u32(text, "hidden_size", &cfg->hidden_size);
    (void)json_get_u32(text, "intermediate_size", &cfg->intermediate_size);
    (void)json_get_u32(text, "vocab_size", &cfg->vocab_size);
    (void)json_get_u32(text, "num_attention_heads", &cfg->num_attention_heads);
    (void)json_get_u32(text, "num_key_value_heads", &cfg->num_key_value_heads);
    (void)json_get_u32(text, "head_dim", &cfg->head_dim);
    (void)json_get_u32(text, "sliding_window", &cfg->sliding_window);
    (void)json_get_u32(text, "block_size", &cfg->block_size);
    (void)json_get_f32(text, "rope_theta", &cfg->rope_theta);
    (void)json_get_f32(text, "rms_norm_eps", &cfg->rms_norm_eps);
    (void)json_get_bool(text, "is_causal", &cfg->is_causal);

    const char *dc = json_find_val(text, "dflash_config");
    if (dc != NULL) {
        (void)json_get_bool(dc, "is_causal", &cfg->is_causal);
        (void)json_get_u32(dc, "block_size", &cfg->block_size);
        (void)json_get_u32(dc, "mask_token_id", &cfg->mask_token_id);
        (void)json_get_u32(dc, "conv_kernel_size", &cfg->conv_kernel_size);
        (void)json_get_u32(dc, "conv_group_size", &cfg->conv_group_size);
        (void)json_get_u32(dc, "selector_rank", &cfg->selector_rank);
        (void)json_get_u32(dc, "selector_top_k", &cfg->selector_top_k);
        const char *tids = json_find_val(dc, "target_layer_ids");
        if (tids != NULL && *tids == '[') {
            uint32_t cnt = 0u;
            const char *p = tids + 1;
            while (*p && *p != ']' && cnt < Q4_DFLASH_TAPS) {
                while (*p && !isdigit((unsigned char)*p) && *p != ']') ++p;
                if (!isdigit((unsigned char)*p)) break;
                char *end = NULL;
                cfg->target_layer_ids[cnt++] = (uint32_t)strtoul(p, &end, 10);
                p = end;
            }
            if (cnt > 0u) cfg->num_target_layers = cnt;
        }
    }
    free(text);
    return SF_OK;
}
