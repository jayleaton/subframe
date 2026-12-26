/*
 * sf_mbucket_table.h — Strictly opt-in fixed-capacity M-bucket dispatch table.
 *
 * Properties:
 *   - Bound once at model load time; zero heap allocations after init.
 *   - O(1) direct LUT lookup for M in [0..SF_MBUCKET_DIRECT_MAX] (covers 1,2,4,8,16,32,64).
 *   - Exact match and ceiling (smallest registered bucket >= M) dispatch without
 *     virtual interfaces or dynamic op registries.
 */
#ifndef SF_MBUCKET_TABLE_H
#define SF_MBUCKET_TABLE_H

#include "subframe_core.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_MBUCKET_MAX_ENTRIES  64u
#define SF_MBUCKET_DIRECT_SLOTS 72u /* multiple of 8 for zero implicit padding */
#define SF_MBUCKET_DIRECT_MAX   (SF_MBUCKET_DIRECT_SLOTS - 1u)
#define SF_MBUCKET_INVALID_IDX  UINT8_MAX

typedef void (*SfMBucketFn)(void *user_ctx, uint32_t m_value);

typedef struct SfMBucketEntry {
    uint32_t    m_value;
    uint32_t    tag;
    SfMBucketFn fn;
    void       *handle;
    void       *user_ctx;
} SfMBucketEntry;

typedef struct SfMBucketTable {
    uint32_t       count;
    uint32_t       _pad0;
    SfMBucketEntry entries[SF_MBUCKET_MAX_ENTRIES];
    uint8_t        exact_lut[SF_MBUCKET_DIRECT_SLOTS];
    uint8_t        ceil_lut[SF_MBUCKET_DIRECT_SLOTS];
} SfMBucketTable;

SF_STATIC_ASSERT(sizeof(SfMBucketEntry) == 32u, "SfMBucketEntry size");

static inline void sf_mbucket_rebuild_luts(SfMBucketTable *table) {
    memset(table->exact_lut, SF_MBUCKET_INVALID_IDX, sizeof(table->exact_lut));
    memset(table->ceil_lut, SF_MBUCKET_INVALID_IDX, sizeof(table->ceil_lut));

    for (uint32_t i = 0u; i < table->count; ++i) {
        uint32_t m = table->entries[i].m_value;
        if (m <= SF_MBUCKET_DIRECT_MAX) {
            table->exact_lut[m] = (uint8_t)i;
        }
    }

    uint32_t e = 0u;
    for (uint32_t m = 0u; m <= SF_MBUCKET_DIRECT_MAX; ++m) {
        while (e < table->count && table->entries[e].m_value < m) {
            ++e;
        }
        if (e < table->count) {
            table->ceil_lut[m] = (uint8_t)e;
        }
    }
}

static inline void sf_mbucket_init(SfMBucketTable *table) {
    if (table == NULL) {
        return;
    }
    memset(table, 0, sizeof(*table));
    sf_mbucket_rebuild_luts(table);
}

/*
 * Bind or update an M-bucket entry in sorted order and refresh O(1) LUTs.
 * Intended for cold model-load initialization.
 */
static inline SfStatus sf_mbucket_bind(
    SfMBucketTable *table,
    uint32_t m_value,
    uint32_t tag,
    SfMBucketFn fn,
    void *handle,
    void *user_ctx
) {
    if (table == NULL || m_value == 0u) {
        return SF_ERR_INVALID_ARG;
    }

    /* Update existing bucket if m_value is already present. */
    for (uint32_t i = 0u; i < table->count; ++i) {
        if (table->entries[i].m_value == m_value) {
            table->entries[i].tag = tag;
            table->entries[i].fn = fn;
            table->entries[i].handle = handle;
            table->entries[i].user_ctx = user_ctx;
            sf_mbucket_rebuild_luts(table);
            return SF_OK;
        }
    }

    if (table->count >= SF_MBUCKET_MAX_ENTRIES) {
        return SF_ERR_NO_FREE_SLOTS;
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

    sf_mbucket_rebuild_luts(table);
    return SF_OK;
}

/* Hot-path O(1) exact lookup for m <= SF_MBUCKET_DIRECT_MAX; binary search above. */
static inline const SfMBucketEntry *sf_mbucket_lookup_exact(
    const SfMBucketTable *table,
    uint32_t m_value
) {
    if (table == NULL || table->count == 0u) {
        return NULL;
    }
    if (m_value <= SF_MBUCKET_DIRECT_MAX) {
        uint8_t idx = table->exact_lut[m_value];
        return (idx != SF_MBUCKET_INVALID_IDX) ? &table->entries[idx] : NULL;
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
static inline const SfMBucketEntry *sf_mbucket_lookup_ceil(
    const SfMBucketTable *table,
    uint32_t m_value
) {
    if (table == NULL || table->count == 0u) {
        return NULL;
    }
    if (m_value <= SF_MBUCKET_DIRECT_MAX) {
        uint8_t idx = table->ceil_lut[m_value];
        return (idx != SF_MBUCKET_INVALID_IDX) ? &table->entries[idx] : NULL;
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

#endif /* SF_MBUCKET_TABLE_H */
