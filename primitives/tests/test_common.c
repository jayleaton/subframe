/*
 * test_common.c — C11 host unit tests for primitives/common/.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "rk_arena.h"
#include "rk_mbucket_table.h"
#include "rk_mmap_weights.h"
#include "rk_phase_timer.h"
#include "rk_pinned_ring.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_tests_run = 0;

#define RK_ASSERT(cond)                                                     \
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
    RkArena arena;
    /* Intentionally start from an unaligned address (+3 bytes) to verify alignment math. */
    RK_ASSERT(rk_arena_init(&arena, backing + 3u, 1024u) == RK_OK);

    void *p64 = NULL;
    void *p128 = NULL;
    void *p256 = NULL;
    RK_ASSERT(rk_arena_alloc_aligned(&arena, 17u, RK_ARENA_ALIGN_64, &p64) == RK_OK);
    RK_ASSERT(((uintptr_t)p64 % 64u) == 0u);

    RkArenaMark mark = rk_arena_mark(&arena);
    RK_ASSERT(rk_arena_alloc_aligned(&arena, 33u, RK_ARENA_ALIGN_128, &p128) == RK_OK);
    RK_ASSERT(((uintptr_t)p128 % 128u) == 0u);

    p256 = rk_arena_alloc(&arena, 64u);
    RK_ASSERT(p256 != NULL);
    RK_ASSERT(((uintptr_t)p256 % 256u) == 0u);

    size_t hw_before = arena.high_water;
    size_t used_before_overflow = rk_arena_used(&arena);

    /* Capacity overflow and integer overflow must fail without mutating offset. */
    void *bad = NULL;
    RK_ASSERT(rk_arena_alloc_aligned(&arena, 2048u, 256u, &bad) == RK_ERR_OUT_OF_MEMORY);
    RK_ASSERT(bad == NULL);
    RK_ASSERT(rk_arena_alloc_aligned(&arena, SIZE_MAX - 16u, 64u, &bad) == RK_ERR_OUT_OF_MEMORY);
    RK_ASSERT(rk_arena_used(&arena) == used_before_overflow);
    RK_ASSERT(arena.overflow_count == 2u);

    /* Invalid non-power-of-two alignment rejected. */
    RK_ASSERT(rk_arena_alloc_aligned(&arena, 16u, 48u, &bad) == RK_ERR_INVALID_ARG);

    /* Rewind restores exact offset while retaining high_water. */
    RK_ASSERT(rk_arena_rewind(&arena, mark) == RK_OK);
    RK_ASSERT(rk_arena_used(&arena) == mark.offset);
    RK_ASSERT(arena.high_water == hw_before);

    /* Forward rewind past current offset rejected. */
    RkArenaMark future_mark;
    future_mark.offset = mark.offset + 16u;
    RK_ASSERT(rk_arena_rewind(&arena, future_mark) == RK_ERR_INVALID_ARG);

    /* Full reset zeroes offset while retaining high-water mark. */
    rk_arena_reset(&arena);
    RK_ASSERT(rk_arena_used(&arena) == 0u);
    RK_ASSERT(rk_arena_remaining(&arena) == 1024u);
    RK_ASSERT(arena.high_water == hw_before);

    /* Opaque device-address arena offset allocation. */
    RkArena dev_arena;
    RK_ASSERT(rk_arena_init_addr(&dev_arena, (uintptr_t)0x700000000010ull, 4096u) == RK_OK);
    size_t off = 0u;
    uintptr_t dev_ptr = 0u;
    RK_ASSERT(rk_arena_alloc_offset(&dev_arena, 512u, 256u, &off, &dev_ptr) == RK_OK);
    RK_ASSERT((dev_ptr % 256u) == 0u);
    RK_ASSERT(dev_ptr == (uintptr_t)0x700000000100ull);
    RK_ASSERT(off == 240u);

    g_tests_run += 1;
}

static void test_pinned_ring(void) {
    MockPinnedAllocState alloc_state;
    memset(&alloc_state, 0, sizeof(alloc_state));
    RkPinnedAllocator custom;
    custom.alloc_fn = mock_pinned_alloc;
    custom.free_fn = mock_pinned_free;
    custom.user_ctx = &alloc_state;

    RkPinnedRing ring;
    RK_ASSERT(rk_pinned_ring_init(&ring, 512u, 64u, &custom) == RK_OK);
    RK_ASSERT(alloc_state.alloc_calls == 1u);
    RK_ASSERT(alloc_state.last_bytes == 512u);
    RK_ASSERT(alloc_state.last_align == 64u);

    /* Empty peek fails cleanly. */
    RkPinnedSlice peek_sl;
    RK_ASSERT(rk_pinned_ring_peek(&ring, &peek_sl) == RK_ERR_NO_FREE_SLOTS);

    /* Push and consume across multiple wrap-arounds with varying payload sizes. */
    uint32_t wrapped_seen = 0u;
    for (uint32_t iter = 0u; iter < 64u; ++iter) {
        uint32_t len = 20u + (iter % 5u) * 37u; /* 20..168 bytes */
        uint8_t tx[200];
        for (uint32_t i = 0u; i < len; ++i) {
            tx[i] = (uint8_t)((iter * 31u + i) & 0xFFu);
        }
        RkPinnedSlice prod;
        RK_ASSERT(rk_pinned_ring_reserve(&ring, len, &prod) == RK_OK);
        if (prod.wrapped != 0u) {
            wrapped_seen += 1u;
        }
        memcpy(prod.ptr, tx, len);
        RK_ASSERT(rk_pinned_ring_commit(&ring, &prod) == RK_OK);

        RkPinnedSlice cons;
        RK_ASSERT(rk_pinned_ring_peek(&ring, &cons) == RK_OK);
        RK_ASSERT(cons.payload_bytes == len);
        RK_ASSERT(memcmp(cons.ptr, tx, len) == 0);
        RK_ASSERT(rk_pinned_ring_consume(&ring, &cons) == RK_OK);
        RK_ASSERT(rk_pinned_ring_used(&ring) == 0u);
    }
    RK_ASSERT(wrapped_seen >= 8u);

    /* Fill ring until backpressure returns RK_ERR_NO_FREE_SLOTS. */
    uint8_t msg[100];
    memset(msg, 0xA5, sizeof(msg));
    uint32_t pushed = 0u;
    for (;;) {
        RkStatus st = rk_pinned_ring_push(&ring, msg, sizeof(msg), NULL);
        if (st == RK_ERR_NO_FREE_SLOTS) {
            break;
        }
        RK_ASSERT(st == RK_OK);
        pushed += 1u;
        RK_ASSERT(pushed <= 8u);
    }
    RK_ASSERT(pushed >= 3u);

    /* Consuming one item frees space for another push. */
    RK_ASSERT(rk_pinned_ring_peek(&ring, &peek_sl) == RK_OK);
    RK_ASSERT(rk_pinned_ring_consume(&ring, &peek_sl) == RK_OK);
    RK_ASSERT(rk_pinned_ring_push(&ring, msg, sizeof(msg), NULL) == RK_OK);

    /* Oversized payload rejected. */
    RkPinnedSlice oversized;
    RK_ASSERT(rk_pinned_ring_reserve(&ring, 512u, &oversized) == RK_ERR_INVALID_ARG);

    rk_pinned_ring_destroy(&ring);
    RK_ASSERT(alloc_state.free_calls == 1u);

    /* Oversized capacity (> UINT32_MAX) rejected cleanly without allocating. */
    if (sizeof(size_t) > sizeof(uint32_t)) {
        size_t huge_cap = (size_t)1u << 32u;
        RK_ASSERT(rk_pinned_ring_init(&ring, huge_cap, 64u, &custom) == RK_ERR_INVALID_ARG);
        RK_ASSERT(alloc_state.alloc_calls == 1u);
    }

    /* Default POSIX aligned_alloc path smoke test. */
    RK_ASSERT(rk_pinned_ring_init(&ring, 1024u, 64u, NULL) == RK_OK);
    void *staged = NULL;
    RK_ASSERT(rk_pinned_ring_push(&ring, msg, 32u, &staged) == RK_OK);
    RK_ASSERT(staged != NULL);
    rk_pinned_ring_reset(&ring);
    RK_ASSERT(rk_pinned_ring_used(&ring) == 0u);
    rk_pinned_ring_destroy(&ring);

    g_tests_run += 1;
}

static void test_mmap_weights(void) {
    char tmpl[] = "/tmp/rk_mmap_test_XXXXXX";
    int fd = mkstemp(tmpl);
    RK_ASSERT(fd >= 0);

    uint8_t data[12288];
    uint64_t expected_sum = 0u;
    for (size_t i = 0u; i < sizeof(data); ++i) {
        data[i] = (uint8_t)((i * 7u + 13u) & 0xFFu);
    }
    ssize_t wrote = write(fd, data, sizeof(data));
    RK_ASSERT(wrote == (ssize_t)sizeof(data));
    RK_ASSERT(close(fd) == 0);

    RkMmapFile mf;
    RK_ASSERT(rk_mmap_open(tmpl, &mf) == RK_OK);
    RK_ASSERT(mf.size == sizeof(data));
    RK_ASSERT(mf.data != NULL);

    /* Valid slice checks. */
    const void *slice = NULL;
    RK_ASSERT(rk_mmap_slice(&mf, 4096u, 512u, &slice) == RK_OK);
    RK_ASSERT(slice != NULL);
    RK_ASSERT(memcmp(slice, data + 4096u, 512u) == 0);

    /* Out-of-bounds and overflow slices rejected. */
    RK_ASSERT(rk_mmap_slice(&mf, sizeof(data) - 8u, 16u, &slice) == RK_ERR_BUFFER_TOO_SMALL);
    RK_ASSERT(slice == NULL);
    RK_ASSERT(rk_mmap_slice(&mf, UINT64_MAX - 4u, 16u, &slice) == RK_ERR_BUFFER_TOO_SMALL);

    /* Advise and prewarm. */
    RK_ASSERT(rk_mmap_advise(&mf, 0u, mf.size, RK_MMAP_ADV_SEQUENTIAL) == RK_OK);
    RK_ASSERT(rk_mmap_advise(&mf, 128u, 4096u, RK_MMAP_ADV_RANDOM) == RK_OK);
    RK_ASSERT(rk_mmap_advise(&mf, 0u, mf.size, 99u) == RK_ERR_INVALID_ARG);

    uint64_t ps = mf.page_size;
    for (uint64_t pos = 0u; pos < mf.size; pos += ps) {
        expected_sum += data[pos];
    }
    expected_sum += data[mf.size - 1u];

    uint64_t prewarm_sum = 0u;
    RK_ASSERT(rk_mmap_prewarm(&mf, 0u, mf.size, &prewarm_sum) == RK_OK);
    RK_ASSERT(prewarm_sum == expected_sum);

    rk_mmap_close(&mf);
    RK_ASSERT(mf.data == NULL && mf.size == 0u);
    RK_ASSERT(unlink(tmpl) == 0);

    /* Missing file returns RK_ERR_IO. */
    RK_ASSERT(rk_mmap_open("/tmp/rk_nonexistent_weight_file_99999", &mf) == RK_ERR_IO);

    /* Empty file opens and closes cleanly. */
    char empty_tmpl[] = "/tmp/rk_mmap_empty_XXXXXX";
    int efd = mkstemp(empty_tmpl);
    RK_ASSERT(efd >= 0);
    RK_ASSERT(close(efd) == 0);
    RK_ASSERT(rk_mmap_open(empty_tmpl, &mf) == RK_OK);
    RK_ASSERT(mf.size == 0u);
    RK_ASSERT(rk_mmap_slice(&mf, 0u, 0u, &slice) == RK_OK);
    RK_ASSERT(rk_mmap_slice(&mf, 0u, 1u, &slice) == RK_ERR_BUFFER_TOO_SMALL);
    rk_mmap_close(&mf);
    RK_ASSERT(unlink(empty_tmpl) == 0);

    g_tests_run += 1;
}

static void mbucket_test_kernel(void *user_ctx, uint32_t m_value) {
    uint32_t *acc = (uint32_t *)user_ctx;
    *acc += m_value;
}

static void test_mbucket_table(void) {
    RkMBucketTable tbl;
    rk_mbucket_init(&tbl);

    uint32_t call_acc = 0u;
    const uint32_t buckets[] = {64u, 1u, 16u, 4u, 8u, 2u, 32u, 128u, 256u};
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        RK_ASSERT(rk_mbucket_bind(&tbl, m, m * 10u, mbucket_test_kernel, (void *)(uintptr_t)m, &call_acc) == RK_OK);
    }
    RK_ASSERT(tbl.count == 9u);

    /* Verify exact lookup on O(1) LUT and binary-search range. */
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        const RkMBucketEntry *e = rk_mbucket_lookup_exact(&tbl, m);
        RK_ASSERT(e != NULL);
        RK_ASSERT(e->m_value == m);
        RK_ASSERT(e->tag == m * 10u);
        e->fn(e->user_ctx, e->m_value);
    }
    RK_ASSERT(call_acc == (1u + 2u + 4u + 8u + 16u + 32u + 64u + 128u + 256u));
    RK_ASSERT(rk_mbucket_lookup_exact(&tbl, 3u) == NULL);
    RK_ASSERT(rk_mbucket_lookup_exact(&tbl, 100u) == NULL);

    /* Verify ceiling lookup (padded bucket dispatch). */
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 3u)->m_value == 4u);
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 5u)->m_value == 8u);
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 17u)->m_value == 32u);
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 65u)->m_value == 128u);
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 129u)->m_value == 256u);
    RK_ASSERT(rk_mbucket_lookup_ceil(&tbl, 257u) == NULL);

    /* Updating an existing bucket does not increase count. */
    RK_ASSERT(rk_mbucket_bind(&tbl, 8u, 999u, mbucket_test_kernel, NULL, &call_acc) == RK_OK);
    RK_ASSERT(tbl.count == 9u);
    RK_ASSERT(rk_mbucket_lookup_exact(&tbl, 8u)->tag == 999u);
    RK_ASSERT(rk_mbucket_bind(&tbl, 0u, 0u, NULL, NULL, NULL) == RK_ERR_INVALID_ARG);

    g_tests_run += 1;
}

static void test_phase_timer_enabled(void) {
    RkPhaseSample samples[2];
    memset(samples, 0, sizeof(samples));
    RkStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(RkStepTelemetry);
    tel.abi_version = RK_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    /* Flag cleared -> zero samples recorded. */
    RkPhaseTimer timer;
    RK_PHASE_TIMER_INIT(&timer, 0u, &tel);
    RK_PHASE_BEGIN(&timer, 1u, "embed");
    RK_PHASE_END(&timer, 1u);
    RK_PHASE_RECORD_NS(&timer, 2u, "attn", 4u, 12345u);
    RK_ASSERT(tel.phases_written == 0u);

    /* Flag set -> records accurately, truncates long names safely, caps at phases_cap. */
    RK_PHASE_TIMER_INIT(&timer, RK_STEP_FLAG_CAPTURE_PHASE, &tel);
    RK_PHASE_BEGIN(&timer, 10u, "very_long_phase_name_exceeding_24_chars");
    volatile uint32_t spin = 0u;
    for (uint32_t i = 0u; i < 1000u; ++i) {
        spin += i;
    }
    (void)spin;
    RK_PHASE_END(&timer, 3u);

    RK_PHASE_RECORD_NS(&timer, 20u, "lm_head", 2u, 987654u);
    /* Third sample exceeds phases_cap=2 and must be ignored safely. */
    RK_PHASE_RECORD_NS(&timer, 30u, "overflow", 1u, 111u);

    RK_ASSERT(tel.phases_written == 2u);
    RK_ASSERT(samples[0].phase_id == 10u);
    RK_ASSERT(samples[0].launches == 3u);
    RK_ASSERT(samples[0].name[23] == '\0');
    RK_ASSERT(strlen(samples[0].name) == 23u);
    RK_ASSERT(samples[1].phase_id == 20u);
    RK_ASSERT(samples[1].launches == 2u);
    RK_ASSERT(samples[1].duration_ns == 987654u);
    RK_ASSERT(strcmp(samples[1].name, "lm_head") == 0);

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
