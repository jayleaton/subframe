/*
 * qwen35b_config.c — Zero-dependency Qwen3.5-35B-A3B config.json loader.
 */
#include "qwen35b_safetensors.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_cfg_err(char *err, size_t cap, const char *msg) {
    if (err == NULL || cap == 0u) return;
    size_t n = strlen(msg);
    if (n >= cap) n = cap - 1u;
    memcpy(err, msg, n);
    err[n] = '\0';
}

char *qwen_read_text_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (fp == NULL) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) {
        (void)fclose(fp);
        return NULL;
    }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (buf == NULL) {
        (void)fclose(fp);
        return NULL;
    }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    (void)fclose(fp);
    buf[got] = '\0';
    if (out_len != NULL) *out_len = got;
    return buf;
}

const char *qwen_find_json_key(const char *hay, const char *key) {
    char pat[128];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
    const char *p = hay;
    while ((p = strstr(p, pat)) != NULL) {
        p += (size_t)n;
        while (*p != '\0' && isspace((unsigned char)*p)) ++p;
        if (*p == ':') {
            ++p;
            while (*p != '\0' && isspace((unsigned char)*p)) ++p;
            return p;
        }
    }
    return NULL;
}

static const char *find_json_key_shallow(const char *obj, const char *key) {
    if (obj == NULL) return NULL;
    size_t klen = strlen(key);
    const char *p = obj;
    while (*p != '\0' && isspace((unsigned char)*p)) ++p;
    if (*p != '{') return qwen_find_json_key(obj, key);
    ++p;
    int depth = 0;
    while (*p != '\0') {
        while (*p != '\0' && isspace((unsigned char)*p)) ++p;
        if (*p == '\0') break;
        if (*p == '"') {
            ++p;
            const char *s = p;
            while (*p != '\0' && *p != '"') {
                p += (*p == '\\' && p[1] != '\0') ? 2 : 1;
            }
            size_t slen = (size_t)(p - s);
            if (*p == '"') ++p;
            if (depth == 0) {
                const char *q = p;
                while (*q != '\0' && isspace((unsigned char)*q)) ++q;
                if (*q == ':') {
                    ++q;
                    while (*q != '\0' && isspace((unsigned char)*q)) ++q;
                    if (slen == klen && memcmp(s, key, klen) == 0) return q;
                    p = q;
                    continue;
                }
            }
            continue;
        }
        if (*p == '{' || *p == '[') {
            ++depth;
        } else if (*p == '}' || *p == ']') {
            if (depth == 0) break;
            --depth;
        }
        ++p;
    }
    return NULL;
}

static void parse_json_u32(const char *scope, const char *key, uint32_t *dst) {
    const char *v = find_json_key_shallow(scope, key);
    if (v != NULL && isdigit((unsigned char)*v)) {
        *dst = (uint32_t)strtoul(v, NULL, 10);
    }
}

static void parse_json_f32(const char *scope, const char *key, float *dst) {
    const char *v = find_json_key_shallow(scope, key);
    if (v != NULL && (isdigit((unsigned char)*v) || *v == '-' || *v == '.')) {
        *dst = strtof(v, NULL);
    }
}

void qwen_config_init_defaults(QwenConfig *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers = 40u;
    cfg->hidden_size = 2048u;
    cfg->vocab_size = 248320u;
    cfg->hc_count = 4u;
    cfg->hc_lowrank = 256u;
    cfg->head_dim = 256u;
    cfg->num_attention_heads = 16u;
    cfg->num_key_value_heads = 2u;
    cfg->rotary_dim = 64u;
    cfg->linear_num_key_heads = 16u;
    cfg->linear_num_value_heads = 32u;
    cfg->linear_key_head_dim = 128u;
    cfg->linear_value_head_dim = 128u;
    cfg->linear_conv_kernel = 4u;
    cfg->num_experts = 256u;
    cfg->num_experts_per_tok = 8u;
    cfg->moe_intermediate_size = 512u;
    cfg->shared_expert_intermediate_size = 512u;
    cfg->ple_layer_idx = 1u;
    cfg->ple_embed_dim = 2048u;
    cfg->ple_conv_kernel = 4u;
    cfg->ple_ngram_size = 3u;
    cfg->ple_heads_per_ngram = 8u;
    cfg->ple_split_parts = 128u;
    cfg->eos_token_id = 248044u;
    cfg->indexer_budget = 2048u;
    cfg->indexer_compress_ratio = 4u;
    cfg->indexer_n_heads = 4u;
    cfg->indexer_kv_heads = 1u;
    cfg->indexer_head_dim = 128u;
    cfg->norm_topk_prob = 1u;
    cfg->max_position_embeddings = 32768u;
    cfg->rms_norm_eps = 1e-6f;
    cfg->rope_theta = 10000000.0f;
    for (uint32_t i = 0u; i < cfg->num_layers; ++i) {
        cfg->layer_is_full[i] = ((i % 4u) == 3u) ? 1u : 0u;
    }
}

SfStatus qwen_config_load(
    const char *model_dir,
    QwenConfig *cfg,
    int *out_found,
    char *err,
    size_t err_cap
) {
    qwen_config_init_defaults(cfg);
    if (out_found != NULL) *out_found = 0;
    if (model_dir == NULL || model_dir[0] == '\0') return SF_OK;

    char path[1024];
    int pn = snprintf(path, sizeof(path), "%s/config.json", model_dir);
    if (pn <= 0 || (size_t)pn >= sizeof(path)) {
        set_cfg_err(err, err_cap, "model_dir path too long");
        return SF_ERR_INVALID_ARG;
    }
    char *text = qwen_read_text_file(path, NULL);
    if (text == NULL) return SF_OK;
    if (out_found != NULL) *out_found = 1;

    const char *scope = qwen_find_json_key(text, "text_config");
    if (scope == NULL) scope = text;

    parse_json_u32(scope, "num_hidden_layers", &cfg->num_layers);
    if (cfg->num_layers > QWEN_MAX_LAYERS) cfg->num_layers = QWEN_MAX_LAYERS;
    parse_json_u32(scope, "hidden_size", &cfg->hidden_size);
    parse_json_u32(scope, "vocab_size", &cfg->vocab_size);
    parse_json_u32(scope, "hc_count", &cfg->hc_count);
    parse_json_u32(scope, "hc_lowrank", &cfg->hc_lowrank);
    parse_json_u32(scope, "head_dim", &cfg->head_dim);
    parse_json_u32(scope, "num_attention_heads", &cfg->num_attention_heads);
    parse_json_u32(scope, "num_key_value_heads", &cfg->num_key_value_heads);
    parse_json_u32(scope, "linear_num_key_heads", &cfg->linear_num_key_heads);
    parse_json_u32(scope, "linear_num_value_heads", &cfg->linear_num_value_heads);
    parse_json_u32(scope, "linear_key_head_dim", &cfg->linear_key_head_dim);
    parse_json_u32(scope, "linear_value_head_dim", &cfg->linear_value_head_dim);
    parse_json_u32(scope, "linear_conv_kernel_dim", &cfg->linear_conv_kernel);
    parse_json_u32(scope, "num_experts", &cfg->num_experts);
    parse_json_u32(scope, "num_experts_per_tok", &cfg->num_experts_per_tok);
    parse_json_u32(scope, "moe_intermediate_size", &cfg->moe_intermediate_size);
    parse_json_u32(scope, "shared_expert_intermediate_size", &cfg->shared_expert_intermediate_size);
    parse_json_u32(scope, "ple_embed_dim", &cfg->ple_embed_dim);
    parse_json_u32(scope, "ple_conv_kernel_size", &cfg->ple_conv_kernel);
    parse_json_u32(scope, "ngram_size", &cfg->ple_ngram_size);
    parse_json_u32(scope, "heads_per_ngram", &cfg->ple_heads_per_ngram);
    parse_json_u32(scope, "split_ngram_parts", &cfg->ple_split_parts);
    parse_json_u32(scope, "eos_token_id", &cfg->eos_token_id);
    parse_json_u32(scope, "indexer_budget", &cfg->indexer_budget);
    parse_json_u32(scope, "indexer_compress_ratio", &cfg->indexer_compress_ratio);
    parse_json_u32(scope, "indexer_n_heads", &cfg->indexer_n_heads);
    parse_json_u32(scope, "indexer_kv_heads", &cfg->indexer_kv_heads);
    parse_json_u32(scope, "indexer_head_dim", &cfg->indexer_head_dim);
    parse_json_f32(scope, "rms_norm_eps", &cfg->rms_norm_eps);
    parse_json_f32(scope, "rope_theta", &cfg->rope_theta);

    float prf = 0.25f;
    parse_json_f32(scope, "partial_rotary_factor", &prf);
    cfg->rotary_dim = (uint32_t)((float)cfg->head_dim * prf + 0.5f);

    const char *ple_arr = find_json_key_shallow(scope, "ple_layer_ids");
    if (ple_arr != NULL && *ple_arr == '[') {
        ++ple_arr;
        while (*ple_arr != '\0' && isspace((unsigned char)*ple_arr)) ++ple_arr;
        if (isdigit((unsigned char)*ple_arr)) {
            uint32_t lid = (uint32_t)strtoul(ple_arr, NULL, 10);
            cfg->ple_layer_idx = (lid > 0u) ? (lid - 1u) : 0u;
        } else {
            cfg->ple_layer_idx = UINT32_MAX;
        }
    }

    const char *lt = find_json_key_shallow(scope, "layer_types");
    if (lt != NULL && *lt == '[') {
        uint32_t idx = 0u;
        const char *p = lt + 1;
        while (*p != '\0' && *p != ']' && idx < cfg->num_layers) {
            if (*p == '"') {
                ++p;
                const char *s = p;
                while (*p != '\0' && *p != '"') ++p;
                size_t slen = (size_t)(p - s);
                cfg->layer_is_full[idx++] =
                    (slen == 14u && memcmp(s, "full_attention", 14u) == 0) ? 1u : 0u;
            }
            if (*p != '\0') ++p;
        }
    }
    free(text);
    if (cfg->vocab_size == 0u || cfg->num_layers == 0u || cfg->hidden_size == 0u || cfg->ple_embed_dim == 0u) {
        set_cfg_err(err, err_cap, "config.json contains zero vocab_size, num_layers, hidden_size, or ple_embed_dim");
        return SF_ERR_WEIGHTS;
    }
    return SF_OK;
}
