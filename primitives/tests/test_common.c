/*
 * test_common.c — C11 host unit tests for primitives/common/.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "lmf_arena.h"
#include "lmf_mbucket_table.h"
#include "lmf_mmap_weights.h"
#include "lmf_phase_timer.h"
#include "lmf_pinned_ring.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_tests_run = 0;

#define LMF_ASSERT(cond)                                                     \
    do {                                                                    \
        if (!(cond)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

typedef struct MockPinnedAllocState {
    uint32_t alloc_calls;
    uint32_t free_calls;
    size_t   last_bytes;
    size_t   last_align;
} MockPinnedAllocState;

static void *mock_pinned_alloc(size_t bytes, size_t alignment, void *ctx) {
    MockPinnedAllocState *st = (MockPinnedAllocState *)ctx;
    st->alloc_calls += 1u;
    st->last_bytes = bytes;
    st->last_align = alignment;
    size_t padded = (bytes + alignment - 1u) & ~(alignment - 1u);
    return aligned_alloc(alignment, padded);
}

static void mock_pinned_free(void *ptr, size_t bytes, void *ctx) {
    MockPinnedAllocState *st = (MockPinnedAllocState *)ctx;
    st->free_calls += 1u;
    (void)bytes;
    free(ptr);
}

static void test_arena(void) {
    uint8_t backing[4096];
    LmfArena arena;
    /* Intentionally start from an unaligned address (+3 bytes) to verify alignment math. */
    LMF_ASSERT(lmf_arena_init(&arena, backing + 3u, 1024u) == LMF_OK);

    void *p64 = NULL;
    void *p128 = NULL;
    void *p256 = NULL;
    LMF_ASSERT(lmf_arena_alloc_aligned(&arena, 17u, LMF_ARENA_ALIGN_64, &p64) == LMF_OK);
    LMF_ASSERT(((uintptr_t)p64 % 64u) == 0u);

    LmfArenaMark mark = lmf_arena_mark(&arena);
    LMF_ASSERT(lmf_arena_alloc_aligned(&arena, 33u, LMF_ARENA_ALIGN_128, &p128) == LMF_OK);
    LMF_ASSERT(((uintptr_t)p128 % 128u) == 0u);

    p256 = lmf_arena_alloc(&arena, 64u);
    LMF_ASSERT(p256 != NULL);
    LMF_ASSERT(((uintptr_t)p256 % 256u) == 0u);

    size_t hw_before = arena.high_water;
    size_t used_before_overflow = lmf_arena_used(&arena);

    /* Capacity overflow and integer overflow must fail without mutating offset. */
    void *bad = NULL;
    LMF_ASSERT(lmf_arena_alloc_aligned(&arena, 2048u, 256u, &bad) == LMF_ERR_OUT_OF_MEMORY);
    LMF_ASSERT(bad == NULL);
    LMF_ASSERT(lmf_arena_alloc_aligned(&arena, SIZE_MAX - 16u, 64u, &bad) == LMF_ERR_OUT_OF_MEMORY);
    LMF_ASSERT(lmf_arena_used(&arena) == used_before_overflow);
    LMF_ASSERT(arena.overflow_count == 2u);

    /* Invalid non-power-of-two alignment rejected. */
    LMF_ASSERT(lmf_arena_alloc_aligned(&arena, 16u, 48u, &bad) == LMF_ERR_INVALID_ARG);

    /* Rewind restores exact offset while retaining high_water. */
    LMF_ASSERT(lmf_arena_rewind(&arena, mark) == LMF_OK);
    LMF_ASSERT(lmf_arena_used(&arena) == mark.offset);
    LMF_ASSERT(arena.high_water == hw_before);

    /* Forward rewind past current offset rejected. */
    LmfArenaMark future_mark;
    future_mark.offset = mark.offset + 16u;
    LMF_ASSERT(lmf_arena_rewind(&arena, future_mark) == LMF_ERR_INVALID_ARG);

    /* Full reset zeroes offset while retaining high-water mark. */
    lmf_arena_reset(&arena);
    LMF_ASSERT(lmf_arena_used(&arena) == 0u);
    LMF_ASSERT(lmf_arena_remaining(&arena) == 1024u);
    LMF_ASSERT(arena.high_water == hw_before);

    /* Opaque device-address arena offset allocation. */
    LmfArena dev_arena;
    LMF_ASSERT(lmf_arena_init_addr(&dev_arena, (uintptr_t)0x700000000010ull, 4096u) == LMF_OK);
    size_t off = 0u;
    uintptr_t dev_ptr = 0u;
    LMF_ASSERT(lmf_arena_alloc_offset(&dev_arena, 512u, 256u, &off, &dev_ptr) == LMF_OK);
    LMF_ASSERT((dev_ptr % 256u) == 0u);
    LMF_ASSERT(dev_ptr == (uintptr_t)0x700000000100ull);
    LMF_ASSERT(off == 240u);

    g_tests_run += 1;
}

static void test_pinned_ring(void) {
    MockPinnedAllocState alloc_state;
    memset(&alloc_state, 0, sizeof(alloc_state));
    LmfPinnedAllocator custom;
    custom.alloc_fn = mock_pinned_alloc;
    custom.free_fn = mock_pinned_free;
    custom.user_ctx = &alloc_state;

    LmfPinnedRing ring;
    LMF_ASSERT(lmf_pinned_ring_init(&ring, 512u, 64u, &custom) == LMF_OK);
    LMF_ASSERT(alloc_state.alloc_calls == 1u);
    LMF_ASSERT(alloc_state.last_bytes == 512u);
    LMF_ASSERT(alloc_state.last_align == 64u);

    /* Empty peek fails cleanly. */
    LmfPinnedSlice peek_sl;
    LMF_ASSERT(lmf_pinned_ring_peek(&ring, &peek_sl) == LMF_ERR_NO_FREE_SLOTS);

    /* Push and consume across multiple wrap-arounds with varying payload sizes. */
    uint32_t wrapped_seen = 0u;
    for (uint32_t iter = 0u; iter < 64u; ++iter) {
        uint32_t len = 20u + (iter % 5u) * 37u; /* 20..168 bytes */
        uint8_t tx[200];
        for (uint32_t i = 0u; i < len; ++i) {
            tx[i] = (uint8_t)((iter * 31u + i) & 0xFFu);
        }
        LmfPinnedSlice prod;
        LMF_ASSERT(lmf_pinned_ring_reserve(&ring, len, &prod) == LMF_OK);
        if (prod.wrapped != 0u) {
            wrapped_seen += 1u;
        }
        memcpy(prod.ptr, tx, len);
        LMF_ASSERT(lmf_pinned_ring_commit(&ring, &prod) == LMF_OK);

        LmfPinnedSlice cons;
        LMF_ASSERT(lmf_pinned_ring_peek(&ring, &cons) == LMF_OK);
        LMF_ASSERT(cons.payload_bytes == len);
        LMF_ASSERT(memcmp(cons.ptr, tx, len) == 0);
        LMF_ASSERT(lmf_pinned_ring_consume(&ring, &cons) == LMF_OK);
        LMF_ASSERT(lmf_pinned_ring_used(&ring) == 0u);
    }
    LMF_ASSERT(wrapped_seen >= 8u);

    /* Fill ring until backpressure returns LMF_ERR_NO_FREE_SLOTS. */
    uint8_t msg[100];
    memset(msg, 0xA5, sizeof(msg));
    uint32_t pushed = 0u;
    for (;;) {
        LmfStatus st = lmf_pinned_ring_push(&ring, msg, sizeof(msg), NULL);
        if (st == LMF_ERR_NO_FREE_SLOTS) {
            break;
        }
        LMF_ASSERT(st == LMF_OK);
        pushed += 1u;
        LMF_ASSERT(pushed <= 8u);
    }
    LMF_ASSERT(pushed >= 3u);

    /* Consuming one item frees space for another push. */
    LMF_ASSERT(lmf_pinned_ring_peek(&ring, &peek_sl) == LMF_OK);
    LMF_ASSERT(lmf_pinned_ring_consume(&ring, &peek_sl) == LMF_OK);
    LMF_ASSERT(lmf_pinned_ring_push(&ring, msg, sizeof(msg), NULL) == LMF_OK);

    /* Oversized payload rejected. */
    LmfPinnedSlice oversized;
    LMF_ASSERT(lmf_pinned_ring_reserve(&ring, 512u, &oversized) == LMF_ERR_INVALID_ARG);

    lmf_pinned_ring_destroy(&ring);
    LMF_ASSERT(alloc_state.free_calls == 1u);

    /* Oversized capacity (> UINT32_MAX) rejected cleanly without allocating. */
    if (sizeof(size_t) > sizeof(uint32_t)) {
        size_t huge_cap = (size_t)1u << 32u;
        LMF_ASSERT(lmf_pinned_ring_init(&ring, huge_cap, 64u, &custom) == LMF_ERR_INVALID_ARG);
        LMF_ASSERT(alloc_state.alloc_calls == 1u);
    }

    /* Default POSIX aligned_alloc path smoke test. */
    LMF_ASSERT(lmf_pinned_ring_init(&ring, 1024u, 64u, NULL) == LMF_OK);
    void *staged = NULL;
    LMF_ASSERT(lmf_pinned_ring_push(&ring, msg, 32u, &staged) == LMF_OK);
    LMF_ASSERT(staged != NULL);
    lmf_pinned_ring_reset(&ring);
    LMF_ASSERT(lmf_pinned_ring_used(&ring) == 0u);
    lmf_pinned_ring_destroy(&ring);

    g_tests_run += 1;
}

static void test_mmap_weights(void) {
    char tmpl[] = "/tmp/lmf_mmap_test_XXXXXX";
    int fd = mkstemp(tmpl);
    LMF_ASSERT(fd >= 0);

    uint8_t data[12288];
    uint64_t expected_sum = 0u;
    for (size_t i = 0u; i < sizeof(data); ++i) {
        data[i] = (uint8_t)((i * 7u + 13u) & 0xFFu);
    }
    ssize_t wrote = write(fd, data, sizeof(data));
    LMF_ASSERT(wrote == (ssize_t)sizeof(data));
    LMF_ASSERT(close(fd) == 0);

    LmfMmapFile mf;
    LMF_ASSERT(lmf_mmap_open(tmpl, &mf) == LMF_OK);
    LMF_ASSERT(mf.size == sizeof(data));
    LMF_ASSERT(mf.data != NULL);

    /* Valid slice checks. */
    const void *slice = NULL;
    LMF_ASSERT(lmf_mmap_slice(&mf, 4096u, 512u, &slice) == LMF_OK);
    LMF_ASSERT(slice != NULL);
    LMF_ASSERT(memcmp(slice, data + 4096u, 512u) == 0);

    /* Out-of-bounds and overflow slices rejected. */
    LMF_ASSERT(lmf_mmap_slice(&mf, sizeof(data) - 8u, 16u, &slice) == LMF_ERR_BUFFER_TOO_SMALL);
    LMF_ASSERT(slice == NULL);
    LMF_ASSERT(lmf_mmap_slice(&mf, UINT64_MAX - 4u, 16u, &slice) == LMF_ERR_BUFFER_TOO_SMALL);

    /* Advise and prewarm. */
    LMF_ASSERT(lmf_mmap_advise(&mf, 0u, mf.size, LMF_MMAP_ADV_SEQUENTIAL) == LMF_OK);
    LMF_ASSERT(lmf_mmap_advise(&mf, 128u, 4096u, LMF_MMAP_ADV_RANDOM) == LMF_OK);
    LMF_ASSERT(lmf_mmap_advise(&mf, 0u, mf.size, 99u) == LMF_ERR_INVALID_ARG);

    uint64_t ps = mf.page_size;
    for (uint64_t pos = 0u; pos < mf.size; pos += ps) {
        expected_sum += data[pos];
    }
    expected_sum += data[mf.size - 1u];

    uint64_t prewarm_sum = 0u;
    LMF_ASSERT(lmf_mmap_prewarm(&mf, 0u, mf.size, &prewarm_sum) == LMF_OK);
    LMF_ASSERT(prewarm_sum == expected_sum);

    lmf_mmap_close(&mf);
    LMF_ASSERT(mf.data == NULL && mf.size == 0u);
    LMF_ASSERT(unlink(tmpl) == 0);

    /* Missing file returns LMF_ERR_IO. */
    LMF_ASSERT(lmf_mmap_open("/tmp/lmf_nonexistent_weight_file_99999", &mf) == LMF_ERR_IO);

    /* Empty file opens and closes cleanly. */
    char empty_tmpl[] = "/tmp/lmf_mmap_empty_XXXXXX";
    int efd = mkstemp(empty_tmpl);
    LMF_ASSERT(efd >= 0);
    LMF_ASSERT(close(efd) == 0);
    LMF_ASSERT(lmf_mmap_open(empty_tmpl, &mf) == LMF_OK);
    LMF_ASSERT(mf.size == 0u);
    LMF_ASSERT(lmf_mmap_slice(&mf, 0u, 0u, &slice) == LMF_OK);
    LMF_ASSERT(lmf_mmap_slice(&mf, 0u, 1u, &slice) == LMF_ERR_BUFFER_TOO_SMALL);
    lmf_mmap_close(&mf);
    LMF_ASSERT(unlink(empty_tmpl) == 0);

    g_tests_run += 1;
}

static void mbucket_test_kernel(void *user_ctx, uint32_t m_value) {
    uint32_t *acc = (uint32_t *)user_ctx;
    *acc += m_value;
}

static void test_mbucket_table(void) {
    LmfMBucketTable tbl;
    lmf_mbucket_init(&tbl);

    uint32_t call_acc = 0u;
    const uint32_t buckets[] = {64u, 1u, 16u, 4u, 8u, 2u, 32u, 128u, 256u};
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        LMF_ASSERT(lmf_mbucket_bind(&tbl, m, m * 10u, mbucket_test_kernel, (void *)(uintptr_t)m, &call_acc) == LMF_OK);
    }
    LMF_ASSERT(tbl.count == 9u);

    /* Verify exact lookup on O(1) LUT and binary-search range. */
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        const LmfMBucketEntry *e = lmf_mbucket_lookup_exact(&tbl, m);
        LMF_ASSERT(e != NULL);
        LMF_ASSERT(e->m_value == m);
        LMF_ASSERT(e->tag == m * 10u);
        e->fn(e->user_ctx, e->m_value);
    }
    LMF_ASSERT(call_acc == (1u + 2u + 4u + 8u + 16u + 32u + 64u + 128u + 256u));
    LMF_ASSERT(lmf_mbucket_lookup_exact(&tbl, 3u) == NULL);
    LMF_ASSERT(lmf_mbucket_lookup_exact(&tbl, 100u) == NULL);

    /* Verify ceiling lookup (padded bucket dispatch). */
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 3u)->m_value == 4u);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 5u)->m_value == 8u);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 17u)->m_value == 32u);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 65u)->m_value == 128u);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 129u)->m_value == 256u);
    LMF_ASSERT(lmf_mbucket_lookup_ceil(&tbl, 257u) == NULL);

    /* Updating an existing bucket does not increase count. */
    LMF_ASSERT(lmf_mbucket_bind(&tbl, 8u, 999u, mbucket_test_kernel, NULL, &call_acc) == LMF_OK);
    LMF_ASSERT(tbl.count == 9u);
    LMF_ASSERT(lmf_mbucket_lookup_exact(&tbl, 8u)->tag == 999u);
    LMF_ASSERT(lmf_mbucket_bind(&tbl, 0u, 0u, NULL, NULL, NULL) == LMF_ERR_INVALID_ARG);

    g_tests_run += 1;
}

static void test_phase_timer_enabled(void) {
    LmfPhaseSample samples[2];
    memset(samples, 0, sizeof(samples));
    LmfStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(LmfStepTelemetry);
    tel.abi_version = LMF_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    /* Flag cleared -> zero samples recorded. */
    LmfPhaseTimer timer;
    LMF_PHASE_TIMER_INIT(&timer, 0u, &tel);
    LMF_PHASE_BEGIN(&timer, 1u, "embed");
    LMF_PHASE_END(&timer, 1u);
    LMF_PHASE_RECORD_NS(&timer, 2u, "attn", 4u, 12345u);
    LMF_ASSERT(tel.phases_written == 0u);

    /* Flag set -> records accurately, truncates long names safely, caps at phases_cap. */
    LMF_PHASE_TIMER_INIT(&timer, LMF_STEP_FLAG_CAPTURE_PHASE, &tel);
    LMF_PHASE_BEGIN(&timer, 10u, "very_long_phase_name_exceeding_24_chars");
    volatile uint32_t spin = 0u;
    for (uint32_t i = 0u; i < 1000u; ++i) {
        spin += i;
    }
    (void)spin;
    LMF_PHASE_END(&timer, 3u);

    LMF_PHASE_RECORD_NS(&timer, 20u, "lm_head", 2u, 987654u);
    /* Third sample exceeds phases_cap=2 and must be ignored safely. */
    LMF_PHASE_RECORD_NS(&timer, 30u, "overflow", 1u, 111u);

    LMF_ASSERT(tel.phases_written == 2u);
    LMF_ASSERT(samples[0].phase_id == 10u);
    LMF_ASSERT(samples[0].launches == 3u);
    LMF_ASSERT(samples[0].name[23] == '\0');
    LMF_ASSERT(strlen(samples[0].name) == 23u);
    LMF_ASSERT(samples[1].phase_id == 20u);
    LMF_ASSERT(samples[1].launches == 2u);
    LMF_ASSERT(samples[1].duration_ns == 987654u);
    LMF_ASSERT(strcmp(samples[1].name, "lm_head") == 0);

    g_tests_run += 1;
}

int main(void) {
    test_arena();
    test_pinned_ring();
    test_mmap_weights();
    test_mbucket_table();
    test_phase_timer_enabled();
    printf("test_common: PASS (%d test groups)\n", g_tests_run);
    return 0;
}
