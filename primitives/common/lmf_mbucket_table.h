/*
 * lmf_mbucket_table.h — Strictly opt-in fixed-capacity M-bucket dispatch table.
 *
 * Properties:
 *   - Bound once at model load time; zero heap allocations after init.
 *   - O(1) direct LUT lookup for M in [0..LMF_MBUCKET_DIRECT_MAX] (covers 1,2,4,8,16,32,64).
 *   - Exact match and ceiling (smallest registered bucket >= M) dispatch without
 *     virtual interfaces or dynamic op registries.
 */
#ifndef LMF_MBUCKET_TABLE_H
#define LMF_MBUCKET_TABLE_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_MBUCKET_MAX_ENTRIES  64u
#define LMF_MBUCKET_DIRECT_SLOTS 72u /* multiple of 8 for zero implicit padding */
#define LMF_MBUCKET_DIRECT_MAX   (LMF_MBUCKET_DIRECT_SLOTS - 1u)
#define LMF_MBUCKET_INVALID_IDX  UINT8_MAX

typedef void (*LmfMBucketFn)(void *user_ctx, uint32_t m_value);

typedef struct LmfMBucketEntry {
    uint32_t    m_value;
    uint32_t    tag;
    LmfMBucketFn fn;
    void       *handle;
    void       *user_ctx;
} LmfMBucketEntry;

typedef struct LmfMBucketTable {
    uint32_t       count;
    uint32_t       _pad0;
    LmfMBucketEntry entries[LMF_MBUCKET_MAX_ENTRIES];
    uint8_t        exact_lut[LMF_MBUCKET_DIRECT_SLOTS];
    uint8_t        ceil_lut[LMF_MBUCKET_DIRECT_SLOTS];
} LmfMBucketTable;

LMF_STATIC_ASSERT(sizeof(LmfMBucketEntry) == 32u, "LmfMBucketEntry size");

static inline void lmf_mbucket_rebuild_luts(LmfMBucketTable *table) {
    memset(table->exact_lut, LMF_MBUCKET_INVALID_IDX, sizeof(table->exact_lut));
    memset(table->ceil_lut, LMF_MBUCKET_INVALID_IDX, sizeof(table->ceil_lut));

    for (uint32_t i = 0u; i < table->count; ++i) {
        uint32_t m = table->entries[i].m_value;
        if (m <= LMF_MBUCKET_DIRECT_MAX) {
            table->exact_lut[m] = (uint8_t)i;
        }
    }

    uint32_t e = 0u;
    for (uint32_t m = 0u; m <= LMF_MBUCKET_DIRECT_MAX; ++m) {
        while (e < table->count && table->entries[e].m_value < m) {
            ++e;
        }
        if (e < table->count) {
            table->ceil_lut[m] = (uint8_t)e;
        }
    }
}

static inline void lmf_mbucket_init(LmfMBucketTable *table) {
    if (table == NULL) {
        return;
    }
    memset(table, 0, sizeof(*table));
    lmf_mbucket_rebuild_luts(table);
}

/*
 * Bind or update an M-bucket entry in sorted order and refresh O(1) LUTs.
 * Intended for cold model-load initialization.
 */
static inline LmfStatus lmf_mbucket_bind(
    LmfMBucketTable *table,
    uint32_t m_value,
    uint32_t tag,
    LmfMBucketFn fn,
    void *handle,
    void *user_ctx
) {
    if (table == NULL || m_value == 0u) {
        return LMF_ERR_INVALID_ARG;
    }

    /* Update existing bucket if m_value is already present. */
    for (uint32_t i = 0u; i < table->count; ++i) {
        if (table->entries[i].m_value == m_value) {
            table->entries[i].tag = tag;
            table->entries[i].fn = fn;
            table->entries[i].handle = handle;
            table->entries[i].user_ctx = user_ctx;
            lmf_mbucket_rebuild_luts(table);
            return LMF_OK;
        }
    }

    if (table->count >= LMF_MBUCKET_MAX_ENTRIES) {
        return LMF_ERR_NO_FREE_SLOTS;
    }

    uint32_t pos = table->count;
    while (pos > 0u && table->entries[pos - 1u].m_value > m_value) {
        table->entries[pos] = table->entries[pos - 1u];
        --pos;
    }

    table->entries[pos].m_value = m_value;
    table->entries[pos].tag = tag;
    table->entries[pos].fn = fn;
    table->entries[pos].handle = handle;
    table->entries[pos].user_ctx = user_ctx;
    table->count += 1u;

    lmf_mbucket_rebuild_luts(table);
    return LMF_OK;
}

/* Hot-path O(1) exact lookup for m <= LMF_MBUCKET_DIRECT_MAX; binary search above. */
static inline const LmfMBucketEntry *lmf_mbucket_lookup_exact(
    const LmfMBucketTable *table,
    uint32_t m_value
) {
    if (table == NULL || table->count == 0u) {
        return NULL;
    }
    if (m_value <= LMF_MBUCKET_DIRECT_MAX) {
        uint8_t idx = table->exact_lut[m_value];
        return (idx != LMF_MBUCKET_INVALID_IDX) ? &table->entries[idx] : NULL;
    }

    uint32_t lo = 0u;
    uint32_t hi = table->count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        uint32_t mv = table->entries[mid].m_value;
        if (mv == m_value) {
            return &table->entries[mid];
        }
        if (mv < m_value) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return NULL;
}

/* Hot-path O(1) smallest registered bucket >= m_value (for padded M dispatch). */
static inline const LmfMBucketEntry *lmf_mbucket_lookup_ceil(
    const LmfMBucketTable *table,
    uint32_t m_value
) {
    if (table == NULL || table->count == 0u) {
        return NULL;
    }
    if (m_value <= LMF_MBUCKET_DIRECT_MAX) {
        uint8_t idx = table->ceil_lut[m_value];
        return (idx != LMF_MBUCKET_INVALID_IDX) ? &table->entries[idx] : NULL;
    }

    uint32_t lo = 0u;
    uint32_t hi = table->count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1u);
        if (table->entries[mid].m_value < m_value) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return (lo < table->count) ? &table->entries[lo] : NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_MBUCKET_TABLE_H */
