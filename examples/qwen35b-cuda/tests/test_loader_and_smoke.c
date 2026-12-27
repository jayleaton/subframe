/*
 * test_loader_and_smoke.c — Host unit tests for Qwen3.5-35B safetensors loader
 * hardening (P1-X1) and CPU smoke partial-accept replay semantics (P1-X2).
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "qwen35b_safetensors.h"
#include "qwen35b_types.h"
#include "subframe_core.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void write_file(const char *dir, const char *name, const void *buf, size_t len) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    assert(n > 0 && (size_t)n < sizeof(path));
    FILE *fp = fopen(path, "wb");
    assert(fp != NULL);
    if (len > 0u) assert(fwrite(buf, 1u, len, fp) == len);
    assert(fclose(fp) == 0);
}

static void write_safetensors(const char *dir, const char *name, const char *hdr_json, const void *data, size_t data_len) {
    uint64_t hlen = (uint64_t)strlen(hdr_json);
    size_t total = 8u + (size_t)hlen + data_len;
    uint8_t *buf = (uint8_t *)malloc(total);
    assert(buf != NULL);
    memcpy(buf, &hlen, 8u);
    memcpy(buf + 8u, hdr_json, (size_t)hlen);
    if (data_len > 0u) memcpy(buf + 8u + (size_t)hlen, data, data_len);
    write_file(dir, name, buf, total);
    free(buf);
}

static void remove_file(const char *dir, const char *name) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", dir, name);
    if (n > 0 && (size_t)n < sizeof(path)) (void)unlink(path);
}

static void test_crafted_safetensors_and_config(void) {
    char tmpl[] = "/tmp/sf_qwen_test_XXXXXX";
    char *dir = mkdtemp(tmpl);
    assert(dir != NULL);

    QwenConfig cfg;
    qwen_config_init_defaults(&cfg);
    QwenStIndex idx;
    char err[256];

    /* 1. Wrapped hdr_len overflow (UINT64_MAX - 3) */
    uint8_t bad_hdr[16];
    uint64_t huge = UINT64_MAX - 3ull;
    memcpy(bad_hdr, &huge, 8u);
    memset(bad_hdr + 8u, ' ', 8u);
    write_file(dir, "model.safetensors", bad_hdr, sizeof(bad_hdr));
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 2. Inverted data_offsets [16, 8] */
    uint8_t payload[32];
    memset(payload, 0, sizeof(payload));
    write_safetensors(
        dir, "model.safetensors",
        "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[16,8]}}",
        payload, sizeof(payload)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 3. Out-of-bounds data_offsets [0, 99999] */
    write_safetensors(
        dir, "model.safetensors",
        "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[0,99999]}}",
        payload, sizeof(payload)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 4. Shape vs byte length mismatch (4*4*2=32 != 8) */
    write_safetensors(
        dir, "model.safetensors",
        "{\"w\":{\"dtype\":\"BF16\",\"shape\":[4,4],\"data_offsets\":[0,8]}}",
        payload, sizeof(payload)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 5. Path traversal shard filename in index.json */
    const char *bad_index = "{\"weight_map\":{\"w\":\"../escape.safetensors\"}}";
    write_file(dir, "model.safetensors.index.json", bad_index, strlen(bad_index));
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);
    remove_file(dir, "model.safetensors.index.json");

    /* 6. Truncated/malformed PLE weight_scale (1 byte F8_E4M3 or short scale) */
    cfg.ple_layer_idx = 1u;
    cfg.ple_split_parts = 1u;
    cfg.ple_embed_dim = 64u;
    uint8_t ple_data[512];
    memset(ple_data, 0, sizeof(ple_data));
    int64_t mult[3] = {3, 5, 7};
    int64_t offs[16] = {0};
    int64_t vszs[16];
    for (int h = 0; h < 16; ++h) vszs[h] = 2;
    memcpy(ple_data + 0, mult, sizeof(mult));             /* 0..24 */
    memcpy(ple_data + 24, offs, sizeof(offs));            /* 24..152 */
    memcpy(ple_data + 152, vszs, sizeof(vszs));           /* 152..280 */
    ple_data[280] = 0x38;                                 /* 1 byte scale */
    memset(ple_data + 281, 0x38, 16);                     /* shard_0: [4,4] F8 */
    write_safetensors(
        dir, "model.safetensors",
        "{"
        "\"model.language_model.layers.1.ple.ple_embedding.layer_multipliers\":{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[0,24]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[24,152]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[152,280]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"F8_E4M3\",\"shape\":[1],\"data_offsets\":[280,281]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,4],\"data_offsets\":[281,297]}"
        "}",
        ple_data, sizeof(ple_data)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 7. PLE geometry overflow: 16 * hdim(8) = 128 > ple_embed_dim(64) */
    uint16_t bf16_one = 0x3F80u;
    memcpy(ple_data + 280, &bf16_one, 2u);
    memset(ple_data + 282, 0x38, 32);
    write_safetensors(
        dir, "model.safetensors",
        "{"
        "\"model.language_model.layers.1.ple.ple_embedding.layer_multipliers\":{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[0,24]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[24,152]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[152,280]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[280,282]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,8],\"data_offsets\":[282,314]}"
        "}",
        ple_data, sizeof(ple_data)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_ERR_WEIGHTS);

    /* 8. Valid 2-shard PLE checkpoint with shorter final shard & host gather */
    cfg.ple_split_parts = 2u;
    cfg.ple_embed_dim = 64u;
    for (int h = 0; h < 16; ++h) {
        offs[h] = (h % 2 == 0) ? 0 : 4;
        vszs[h] = (h % 2 == 0) ? 4 : 2;
    }
    memcpy(ple_data + 24, offs, sizeof(offs));
    memcpy(ple_data + 152, vszs, sizeof(vszs));
    memcpy(ple_data + 280, &bf16_one, 2u);
    memset(ple_data + 282, 0x38, 16); /* shard_0: [4,4] F8 = 16 bytes (282..298) */
    memset(ple_data + 298, 0x40, 8);  /* shard_1: [2,4] F8 = 8 bytes  (298..306) */
    write_safetensors(
        dir, "model.safetensors",
        "{"
        "\"model.language_model.layers.1.ple.ple_embedding.layer_multipliers\":{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[0,24]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[24,152]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes\":{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[152,280]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[280,282]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[4,4],\"data_offsets\":[282,298]},"
        "\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[2,4],\"data_offsets\":[298,306]}"
        "}",
        ple_data, sizeof(ple_data)
    );
    assert(qwen_st_open(dir, &cfg, &idx, err, sizeof(err)) == SF_OK);
    assert(idx.ple_ready == 1u);
    assert(idx.ple_shard_row_counts[0] == 4u && idx.ple_shard_row_counts[1] == 2u);
    int64_t prev_ctx[2] = {10, 20}, next_ctx[2] = {0, 0};
    uint32_t toks[2] = {30, 40};
    uint16_t out_bf16[128];
    qwen_ple_gather_host(&idx, &cfg, prev_ctx, toks, 2u, next_ctx, out_bf16);
    assert(next_ctx[0] == 30 && next_ctx[1] == 40);
    assert(out_bf16[0] != 0u && out_bf16[4] != 0u);
    qwen_st_close(&idx);

    /* 9. Config validation rejects zero vocab_size */
    const char *bad_cfg = "{\"vocab_size\": 0, \"num_hidden_layers\": 4}";
    write_file(dir, "config.json", bad_cfg, strlen(bad_cfg));
    int found = 0;
    assert(qwen_config_load(dir, &cfg, &found, err, sizeof(err)) == SF_ERR_WEIGHTS);

    remove_file(dir, "config.json");
    remove_file(dir, "model.safetensors");
    assert(rmdir(dir) == 0);
}

typedef struct StepResult {
    uint32_t token;
    uint32_t top_ids[4];
    float    top_logits[4];
    float    row_lse;
} StepResult;

static StepResult run_single_step(
    const SfCoreVtableV1 *vt,
    SfCore *core,
    uint32_t mode,
    uint32_t slot,
    uint32_t pos,
    const uint32_t *toks,
    uint32_t n_toks
) {
    uint32_t out_toks[8] = {0};
    uint32_t top_ids[32] = {0};
    float top_logits[32] = {0.0f};
    float row_lse[8] = {0.0f};
    SfStepInput in;
    memset(&in, 0, sizeof(in));
    in.struct_size = (uint32_t)sizeof(in);
    in.abi_version = SF_ABI_VERSION;
    in.mode = mode;
    in.flags = SF_STEP_FLAG_DETERMINISTIC | SF_STEP_FLAG_RETURN_TOPK;
    in.top_k = 4u;
    in.num_slots = 1u;
    in.total_tokens = n_toks;
    in.slot_ids = &slot;
    in.pos_offsets = &pos;
    in.row_counts = &n_toks;
    in.token_ids = toks;
    SfStepOutput out;
    memset(&out, 0, sizeof(out));
    out.struct_size = (uint32_t)sizeof(out);
    out.abi_version = SF_ABI_VERSION;
    out.out_tokens = out_toks;
    out.out_tokens_cap = 8u;
    out.out_top_ids = top_ids;
    out.out_top_logits = top_logits;
    out.out_row_lse = row_lse;
    out.out_topk_rows_cap = 8u;
    assert(vt->step(core, &in, &out, NULL) == SF_OK);

    StepResult r;
    r.token = out_toks[0];
    memcpy(r.top_ids, top_ids, sizeof(r.top_ids));
    memcpy(r.top_logits, top_logits, sizeof(r.top_logits));
    r.row_lse = row_lse[0];
    return r;
}

static void assert_same_step(StepResult a, StepResult b) {
    assert(a.token == b.token);
    assert(memcmp(a.top_ids, b.top_ids, sizeof(a.top_ids)) == 0);
    assert(memcmp(a.top_logits, b.top_logits, sizeof(a.top_logits)) == 0);
    assert(a.row_lse == b.row_lse);
}

static void test_partial_accept_replay_and_abi_guards(void) {
    const SfCoreVtableV1 *vt = sf_core_export_v1();
    assert(vt != NULL);

    SfCoreCreateParams cp;
    memset(&cp, 0, sizeof(cp));
    cp.struct_size = (uint32_t)sizeof(cp);
    cp.abi_version = SF_ABI_VERSION;
    cp.max_batch_slots = 4u;
    cp.max_seq_len = 256u;
    SfCore *core = NULL;
    assert(vt->core_create(&cp, &core) == SF_OK);

    /* Validate SfWeightLoadParams guards */
    SfWeightLoadParams wp;
    memset(&wp, 0, sizeof(wp));
    wp.struct_size = 4u;
    wp.abi_version = SF_ABI_VERSION;
    wp.model_dir = "mock/weights";
    assert(vt->core_load_weights(core, &wp) == SF_ERR_INVALID_ARG);
    wp.struct_size = (uint32_t)sizeof(wp);
    wp.abi_version = ((SF_ABI_VERSION_MAJOR + 1u) << 16u);
    assert(vt->core_load_weights(core, &wp) == SF_ERR_ABI_MISMATCH);
    wp.abi_version = SF_ABI_VERSION;
    assert(vt->core_load_weights(core, &wp) == SF_OK);

    uint32_t s_spec = 0u, s_ref = 0u;
    assert(vt->slot_alloc(core, &s_spec) == SF_OK);
    assert(vt->slot_alloc(core, &s_ref) == SF_OK);

    const uint32_t prefix[2] = {11u, 12u};
    const uint32_t verify3[3] = {13u, 99u, 98u};
    const uint32_t probe = 42u;

    /* Partial accept (accepted = 1 of 3): rejected tokens 99, 98 must not pollute state_hash */
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_spec, 0u, prefix, 2u);
    (void)run_single_step(vt, core, SF_STEP_VERIFY_REPLAY, s_spec, 2u, verify3, 3u);
    /* Atomic batch validation: invalid second slot must not commit first slot */
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_ref, 0u, prefix, 2u);
    (void)run_single_step(vt, core, SF_STEP_VERIFY_REPLAY, s_ref, 2u, verify3, 3u);
    uint32_t batch_ids[2] = {s_spec, s_ref};
    uint32_t bad_acc[2] = {1u, 4u};
    assert(vt->slot_commit_batch(core, batch_ids, bad_acc, 2u) == SF_ERR_INVALID_ARG);
    /* Now commit valid accepted=1 on s_spec */
    uint32_t acc1 = 1u;
    assert(vt->slot_commit_batch(core, &s_spec, &acc1, 1u) == SF_OK);
    StepResult got1 = run_single_step(vt, core, SF_STEP_DECODE, s_spec, 3u, &probe, 1u);

    assert(vt->slot_reset(core, s_ref) == SF_OK);
    const uint32_t ref1_prefix[3] = {11u, 12u, 13u};
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_ref, 0u, ref1_prefix, 3u);
    StepResult exp1 = run_single_step(vt, core, SF_STEP_DECODE, s_ref, 3u, &probe, 1u);
    assert_same_step(got1, exp1);

    /* Zero accept (accepted = 0 of 3) */
    assert(vt->slot_reset(core, s_spec) == SF_OK);
    assert(vt->slot_reset(core, s_ref) == SF_OK);
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_spec, 0u, prefix, 2u);
    (void)run_single_step(vt, core, SF_STEP_VERIFY_REPLAY, s_spec, 2u, verify3, 3u);
    uint32_t acc0 = 0u;
    assert(vt->slot_commit_batch(core, &s_spec, &acc0, 1u) == SF_OK);
    StepResult got0 = run_single_step(vt, core, SF_STEP_DECODE, s_spec, 2u, &probe, 1u);

    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_ref, 0u, prefix, 2u);
    StepResult exp0 = run_single_step(vt, core, SF_STEP_DECODE, s_ref, 2u, &probe, 1u);
    assert_same_step(got0, exp0);

    /* Full accept (accepted = 3 of 3) */
    assert(vt->slot_reset(core, s_spec) == SF_OK);
    assert(vt->slot_reset(core, s_ref) == SF_OK);
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_spec, 0u, prefix, 2u);
    (void)run_single_step(vt, core, SF_STEP_VERIFY_REPLAY, s_spec, 2u, verify3, 3u);
    uint32_t acc3 = 3u;
    assert(vt->slot_commit_batch(core, &s_spec, &acc3, 1u) == SF_OK);
    StepResult got3 = run_single_step(vt, core, SF_STEP_DECODE, s_spec, 5u, &probe, 1u);

    const uint32_t ref3_prefix[5] = {11u, 12u, 13u, 99u, 98u};
    (void)run_single_step(vt, core, SF_STEP_PREFILL, s_ref, 0u, ref3_prefix, 5u);
    StepResult exp3 = run_single_step(vt, core, SF_STEP_DECODE, s_ref, 5u, &probe, 1u);
    assert_same_step(got3, exp3);

    vt->core_destroy(core);
}

int main(void) {
    test_crafted_safetensors_and_config();
    test_partial_accept_replay_and_abi_guards();
    puts("test_loader_and_smoke: PASS");
    return 0;
}
