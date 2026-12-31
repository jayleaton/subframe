/*
 * test_common.c — C11 host unit tests for primitives/common/.
 */
#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "sf_arena.h"
#include "sf_ipc_exchange.h"
#include "sf_mbucket_table.h"
#include "sf_mmap_weights.h"
#include "sf_phase_timer.h"
#include "sf_pinned_ring.h"

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_tests_run = 0;

#define SF_ASSERT(cond)                                                     \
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
    SfArena arena;
    /* Intentionally start from an unaligned address (+3 bytes) to verify alignment math. */
    SF_ASSERT(sf_arena_init(&arena, backing + 3u, 1024u) == SF_OK);

    void *p64 = NULL;
    void *p128 = NULL;
    void *p256 = NULL;
    SF_ASSERT(sf_arena_alloc_aligned(&arena, 17u, SF_ARENA_ALIGN_64, &p64) == SF_OK);
    SF_ASSERT(((uintptr_t)p64 % 64u) == 0u);

    SfArenaMark mark = sf_arena_mark(&arena);
    SF_ASSERT(sf_arena_alloc_aligned(&arena, 33u, SF_ARENA_ALIGN_128, &p128) == SF_OK);
    SF_ASSERT(((uintptr_t)p128 % 128u) == 0u);

    p256 = sf_arena_alloc(&arena, 64u);
    SF_ASSERT(p256 != NULL);
    SF_ASSERT(((uintptr_t)p256 % 256u) == 0u);

    size_t hw_before = arena.high_water;
    size_t used_before_overflow = sf_arena_used(&arena);

    /* Capacity overflow and integer overflow must fail without mutating offset. */
    void *bad = NULL;
    SF_ASSERT(sf_arena_alloc_aligned(&arena, 2048u, 256u, &bad) == SF_ERR_OUT_OF_MEMORY);
    SF_ASSERT(bad == NULL);
    SF_ASSERT(sf_arena_alloc_aligned(&arena, SIZE_MAX - 16u, 64u, &bad) == SF_ERR_OUT_OF_MEMORY);
    SF_ASSERT(sf_arena_used(&arena) == used_before_overflow);
    SF_ASSERT(arena.overflow_count == 2u);

    /* Invalid non-power-of-two alignment rejected. */
    SF_ASSERT(sf_arena_alloc_aligned(&arena, 16u, 48u, &bad) == SF_ERR_INVALID_ARG);

    /* Rewind restores exact offset while retaining high_water. */
    SF_ASSERT(sf_arena_rewind(&arena, mark) == SF_OK);
    SF_ASSERT(sf_arena_used(&arena) == mark.offset);
    SF_ASSERT(arena.high_water == hw_before);

    /* Forward rewind past current offset rejected. */
    SfArenaMark future_mark;
    future_mark.offset = mark.offset + 16u;
    SF_ASSERT(sf_arena_rewind(&arena, future_mark) == SF_ERR_INVALID_ARG);

    /* Full reset zeroes offset while retaining high-water mark. */
    sf_arena_reset(&arena);
    SF_ASSERT(sf_arena_used(&arena) == 0u);
    SF_ASSERT(sf_arena_remaining(&arena) == 1024u);
    SF_ASSERT(arena.high_water == hw_before);

    /* Opaque device-address arena offset allocation. */
    SfArena dev_arena;
    SF_ASSERT(sf_arena_init_addr(&dev_arena, (uintptr_t)0x700000000010ull, 4096u) == SF_OK);
    size_t off = 0u;
    uintptr_t dev_ptr = 0u;
    SF_ASSERT(sf_arena_alloc_offset(&dev_arena, 512u, 256u, &off, &dev_ptr) == SF_OK);
    SF_ASSERT((dev_ptr % 256u) == 0u);
    SF_ASSERT(dev_ptr == (uintptr_t)0x700000000100ull);
    SF_ASSERT(off == 240u);

    g_tests_run += 1;
}

static void test_pinned_ring(void) {
    MockPinnedAllocState alloc_state;
    memset(&alloc_state, 0, sizeof(alloc_state));
    SfPinnedAllocator custom;
    custom.alloc_fn = mock_pinned_alloc;
    custom.free_fn = mock_pinned_free;
    custom.user_ctx = &alloc_state;

    SfPinnedRing ring;
    SF_ASSERT(sf_pinned_ring_init(&ring, 512u, 64u, &custom) == SF_OK);
    SF_ASSERT(alloc_state.alloc_calls == 1u);
    SF_ASSERT(alloc_state.last_bytes == 512u);
    SF_ASSERT(alloc_state.last_align == 64u);

    /* Empty peek fails cleanly. */
    SfPinnedSlice peek_sl;
    SF_ASSERT(sf_pinned_ring_peek(&ring, &peek_sl) == SF_ERR_NO_FREE_SLOTS);

    /* Push and consume across multiple wrap-arounds with varying payload sizes. */
    uint32_t wrapped_seen = 0u;
    for (uint32_t iter = 0u; iter < 64u; ++iter) {
        uint32_t len = 20u + (iter % 5u) * 37u; /* 20..168 bytes */
        uint8_t tx[200];
        for (uint32_t i = 0u; i < len; ++i) {
            tx[i] = (uint8_t)((iter * 31u + i) & 0xFFu);
        }
        SfPinnedSlice prod;
        SF_ASSERT(sf_pinned_ring_reserve(&ring, len, &prod) == SF_OK);
        if (prod.wrapped != 0u) {
            wrapped_seen += 1u;
        }
        memcpy(prod.ptr, tx, len);
        SF_ASSERT(sf_pinned_ring_commit(&ring, &prod) == SF_OK);

        SfPinnedSlice cons;
        SF_ASSERT(sf_pinned_ring_peek(&ring, &cons) == SF_OK);
        SF_ASSERT(cons.payload_bytes == len);
        SF_ASSERT(memcmp(cons.ptr, tx, len) == 0);
        SF_ASSERT(sf_pinned_ring_consume(&ring, &cons) == SF_OK);
        SF_ASSERT(sf_pinned_ring_used(&ring) == 0u);
    }
    SF_ASSERT(wrapped_seen >= 8u);

    /* Fill ring until backpressure returns SF_ERR_NO_FREE_SLOTS. */
    uint8_t msg[100];
    memset(msg, 0xA5, sizeof(msg));
    uint32_t pushed = 0u;
    for (;;) {
        SfStatus st = sf_pinned_ring_push(&ring, msg, sizeof(msg), NULL);
        if (st == SF_ERR_NO_FREE_SLOTS) {
            break;
        }
        SF_ASSERT(st == SF_OK);
        pushed += 1u;
        SF_ASSERT(pushed <= 8u);
    }
    SF_ASSERT(pushed >= 3u);

    /* Consuming one item frees space for another push. */
    SF_ASSERT(sf_pinned_ring_peek(&ring, &peek_sl) == SF_OK);
    SF_ASSERT(sf_pinned_ring_consume(&ring, &peek_sl) == SF_OK);
    SF_ASSERT(sf_pinned_ring_push(&ring, msg, sizeof(msg), NULL) == SF_OK);

    /* Oversized payload rejected. */
    SfPinnedSlice oversized;
    SF_ASSERT(sf_pinned_ring_reserve(&ring, 512u, &oversized) == SF_ERR_INVALID_ARG);

    sf_pinned_ring_destroy(&ring);
    SF_ASSERT(alloc_state.free_calls == 1u);

    /* Oversized capacity (> UINT32_MAX) rejected cleanly without allocating. */
    if (sizeof(size_t) > sizeof(uint32_t)) {
        size_t huge_cap = (size_t)1u << 32u;
        SF_ASSERT(sf_pinned_ring_init(&ring, huge_cap, 64u, &custom) == SF_ERR_INVALID_ARG);
        SF_ASSERT(alloc_state.alloc_calls == 1u);
    }

    /* Default POSIX aligned_alloc path smoke test. */
    SF_ASSERT(sf_pinned_ring_init(&ring, 1024u, 64u, NULL) == SF_OK);
    void *staged = NULL;
    SF_ASSERT(sf_pinned_ring_push(&ring, msg, 32u, &staged) == SF_OK);
    SF_ASSERT(staged != NULL);
    sf_pinned_ring_reset(&ring);
    SF_ASSERT(sf_pinned_ring_used(&ring) == 0u);
    sf_pinned_ring_destroy(&ring);

    g_tests_run += 1;
}

static void test_mmap_weights(void) {
    char tmpl[] = "/tmp/sf_mmap_test_XXXXXX";
    int fd = mkstemp(tmpl);
    SF_ASSERT(fd >= 0);

    uint8_t data[12288];
    uint64_t expected_sum = 0u;
    for (size_t i = 0u; i < sizeof(data); ++i) {
        data[i] = (uint8_t)((i * 7u + 13u) & 0xFFu);
    }
    ssize_t wrote = write(fd, data, sizeof(data));
    SF_ASSERT(wrote == (ssize_t)sizeof(data));
    SF_ASSERT(close(fd) == 0);

    SfMmapFile mf;
    SF_ASSERT(sf_mmap_open(tmpl, &mf) == SF_OK);
    SF_ASSERT(mf.size == sizeof(data));
    SF_ASSERT(mf.data != NULL);

    /* Valid slice checks. */
    const void *slice = NULL;
    SF_ASSERT(sf_mmap_slice(&mf, 4096u, 512u, &slice) == SF_OK);
    SF_ASSERT(slice != NULL);
    SF_ASSERT(memcmp(slice, data + 4096u, 512u) == 0);

    /* Out-of-bounds and overflow slices rejected. */
    SF_ASSERT(sf_mmap_slice(&mf, sizeof(data) - 8u, 16u, &slice) == SF_ERR_BUFFER_TOO_SMALL);
    SF_ASSERT(slice == NULL);
    SF_ASSERT(sf_mmap_slice(&mf, UINT64_MAX - 4u, 16u, &slice) == SF_ERR_BUFFER_TOO_SMALL);

    /* Advise and prewarm. */
    SF_ASSERT(sf_mmap_advise(&mf, 0u, mf.size, SF_MMAP_ADV_SEQUENTIAL) == SF_OK);
    SF_ASSERT(sf_mmap_advise(&mf, 128u, 4096u, SF_MMAP_ADV_RANDOM) == SF_OK);
    SF_ASSERT(sf_mmap_advise(&mf, 0u, mf.size, 99u) == SF_ERR_INVALID_ARG);

    uint64_t ps = mf.page_size;
    for (uint64_t pos = 0u; pos < mf.size; pos += ps) {
        expected_sum += data[pos];
    }
    expected_sum += data[mf.size - 1u];

    uint64_t prewarm_sum = 0u;
    SF_ASSERT(sf_mmap_prewarm(&mf, 0u, mf.size, &prewarm_sum) == SF_OK);
    SF_ASSERT(prewarm_sum == expected_sum);

    sf_mmap_close(&mf);
    SF_ASSERT(mf.data == NULL && mf.size == 0u);
    SF_ASSERT(unlink(tmpl) == 0);

    /* Missing file returns SF_ERR_IO. */
    SF_ASSERT(sf_mmap_open("/tmp/sf_nonexistent_weight_file_99999", &mf) == SF_ERR_IO);

    /* Empty file opens and closes cleanly. */
    char empty_tmpl[] = "/tmp/sf_mmap_empty_XXXXXX";
    int efd = mkstemp(empty_tmpl);
    SF_ASSERT(efd >= 0);
    SF_ASSERT(close(efd) == 0);
    SF_ASSERT(sf_mmap_open(empty_tmpl, &mf) == SF_OK);
    SF_ASSERT(mf.size == 0u);
    SF_ASSERT(sf_mmap_slice(&mf, 0u, 0u, &slice) == SF_OK);
    SF_ASSERT(sf_mmap_slice(&mf, 0u, 1u, &slice) == SF_ERR_BUFFER_TOO_SMALL);
    sf_mmap_close(&mf);
    SF_ASSERT(unlink(empty_tmpl) == 0);

    g_tests_run += 1;
}

static void mbucket_test_kernel(void *user_ctx, uint32_t m_value) {
    uint32_t *acc = (uint32_t *)user_ctx;
    *acc += m_value;
}

static void test_mbucket_table(void) {
    SfMBucketTable tbl;
    sf_mbucket_init(&tbl);

    uint32_t call_acc = 0u;
    const uint32_t buckets[] = {64u, 1u, 16u, 4u, 8u, 2u, 32u, 128u, 256u};
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        SF_ASSERT(sf_mbucket_bind(&tbl, m, m * 10u, mbucket_test_kernel, (void *)(uintptr_t)m, &call_acc) == SF_OK);
    }
    SF_ASSERT(tbl.count == 9u);

    /* Verify exact lookup on O(1) LUT and binary-search range. */
    for (size_t i = 0u; i < sizeof(buckets) / sizeof(buckets[0]); ++i) {
        uint32_t m = buckets[i];
        const SfMBucketEntry *e = sf_mbucket_lookup_exact(&tbl, m);
        SF_ASSERT(e != NULL);
        SF_ASSERT(e->m_value == m);
        SF_ASSERT(e->tag == m * 10u);
        e->fn(e->user_ctx, e->m_value);
    }
    SF_ASSERT(call_acc == (1u + 2u + 4u + 8u + 16u + 32u + 64u + 128u + 256u));
    SF_ASSERT(sf_mbucket_lookup_exact(&tbl, 3u) == NULL);
    SF_ASSERT(sf_mbucket_lookup_exact(&tbl, 100u) == NULL);

    /* Verify ceiling lookup (padded bucket dispatch). */
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 3u)->m_value == 4u);
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 5u)->m_value == 8u);
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 17u)->m_value == 32u);
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 65u)->m_value == 128u);
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 129u)->m_value == 256u);
    SF_ASSERT(sf_mbucket_lookup_ceil(&tbl, 257u) == NULL);

    /* Updating an existing bucket does not increase count. */
    SF_ASSERT(sf_mbucket_bind(&tbl, 8u, 999u, mbucket_test_kernel, NULL, &call_acc) == SF_OK);
    SF_ASSERT(tbl.count == 9u);
    SF_ASSERT(sf_mbucket_lookup_exact(&tbl, 8u)->tag == 999u);
    SF_ASSERT(sf_mbucket_bind(&tbl, 0u, 0u, NULL, NULL, NULL) == SF_ERR_INVALID_ARG);

    g_tests_run += 1;
}

static void test_phase_timer_enabled(void) {
    SfPhaseSample samples[2];
    memset(samples, 0, sizeof(samples));
    SfStepTelemetry tel;
    memset(&tel, 0, sizeof(tel));
    tel.struct_size = (uint32_t)sizeof(SfStepTelemetry);
    tel.abi_version = SF_ABI_VERSION;
    tel.phases_cap = 2u;
    tel.phases = samples;

    /* Flag cleared -> zero samples recorded. */
    SfPhaseTimer timer;
    SF_PHASE_TIMER_INIT(&timer, 0u, &tel);
    SF_PHASE_BEGIN(&timer, 1u, "embed");
    SF_PHASE_END(&timer, 1u);
    SF_PHASE_RECORD_NS(&timer, 2u, "attn", 4u, 12345u);
    SF_ASSERT(tel.phases_written == 0u);

    /* Flag set -> records accurately, truncates long names safely, caps at phases_cap. */
    SF_PHASE_TIMER_INIT(&timer, SF_STEP_FLAG_CAPTURE_PHASE, &tel);
    SF_PHASE_BEGIN(&timer, 10u, "very_long_phase_name_exceeding_24_chars");
    volatile uint32_t spin = 0u;
    for (uint32_t i = 0u; i < 1000u; ++i) {
        spin += i;
    }
    (void)spin;
    SF_PHASE_END(&timer, 3u);

    SF_PHASE_RECORD_NS(&timer, 20u, "lm_head", 2u, 987654u);
    /* Third sample exceeds phases_cap=2 and must be ignored safely. */
    SF_PHASE_RECORD_NS(&timer, 30u, "overflow", 1u, 111u);

    SF_ASSERT(tel.phases_written == 2u);
    SF_ASSERT(samples[0].phase_id == 10u);
    SF_ASSERT(samples[0].launches == 3u);
    SF_ASSERT(samples[0].name[23] == '\0');
    SF_ASSERT(strlen(samples[0].name) == 23u);
    SF_ASSERT(samples[1].phase_id == 20u);
    SF_ASSERT(samples[1].launches == 2u);
    SF_ASSERT(samples[1].duration_ns == 987654u);
    SF_ASSERT(strcmp(samples[1].name, "lm_head") == 0);

    g_tests_run += 1;
}

static void run_ipc_allgather_case(uint32_t world_size, uint32_t port, const char *tag, uint32_t flags) {
    uint8_t local_blob[64];
    uint8_t gathered[4 * 64];
    memset(gathered, 0, sizeof(gathered));

    pid_t pids[4];
    for (uint32_t r = 1u; r < world_size; ++r) {
        pid_t pid = fork();
        SF_ASSERT(pid >= 0);
        if (pid == 0) {
            uint8_t child_local[64];
            uint8_t child_out[4 * 64];
            memset(child_out, 0, sizeof(child_out));
            for (size_t i = 0u; i < sizeof(child_local); ++i) {
                child_local[i] = (uint8_t)((r * 37u + i) & 0xffu);
            }
            SfStatus st = sf_ipc_allgather_blobs_ex(
                world_size, r, port, tag, child_local, sizeof(child_local), child_out, 5000u, flags
            );
            if (st != SF_OK) {
                _exit(2);
            }
            for (uint32_t p = 0u; p < world_size; ++p) {
                for (size_t i = 0u; i < sizeof(child_local); ++i) {
                    if (child_out[p * sizeof(child_local) + i] != (uint8_t)((p * 37u + i) & 0xffu)) {
                        _exit(3);
                    }
                }
            }
            _exit(0);
        }
        pids[r] = pid;
    }

    for (size_t i = 0u; i < sizeof(local_blob); ++i) {
        local_blob[i] = (uint8_t)(i & 0xffu);
    }
    SfStatus st0 = sf_ipc_allgather_blobs_ex(
        world_size, 0u, port, tag, local_blob, sizeof(local_blob), gathered, 5000u, flags
    );
    SF_ASSERT(st0 == SF_OK);

    for (uint32_t p = 0u; p < world_size; ++p) {
        for (size_t i = 0u; i < sizeof(local_blob); ++i) {
            SF_ASSERT(gathered[p * sizeof(local_blob) + i] == (uint8_t)((p * 37u + i) & 0xffu));
        }
    }

    for (uint32_t r = 1u; r < world_size; ++r) {
        int wstatus = 0;
        SF_ASSERT(waitpid(pids[r], &wstatus, 0) == pids[r]);
        SF_ASSERT(WIFEXITED(wstatus) && WEXITSTATUS(wstatus) == 0);
    }
}

static void test_ipc_exchange(void) {
    /* World size 1 fast path (zero sockets, port=0 allowed). */
    uint8_t in1[16];
    uint8_t out1[16];
    for (size_t i = 0u; i < sizeof(in1); ++i) {
        in1[i] = (uint8_t)(0xa0u + i);
    }
    memset(out1, 0, sizeof(out1));
    SfTopologyConfig topo1;
    memset(&topo1, 0, sizeof(topo1));
    topo1.struct_size = (uint32_t)sizeof(topo1);
    topo1.abi_version = SF_ABI_VERSION;
    topo1.world_size = 1u;
    topo1.global_rank = 0u;
    topo1.rendezvous_port = 0u;
    SF_ASSERT(sf_ipc_allgather_blobs_topo(&topo1, "single", in1, sizeof(in1), out1, 100u) == SF_OK);
    SF_ASSERT(memcmp(in1, out1, sizeof(in1)) == 0);

    /* Alias-safe in-place world_size == 1 fast path (all_blobs_out == local_blob). */
    SF_ASSERT(sf_ipc_allgather_blobs_topo(&topo1, "single_inplace", in1, sizeof(in1), in1, 100u) == SF_OK);
    SF_ASSERT(memcmp(in1, out1, sizeof(in1)) == 0);

    /* Validation checks. */
    SF_ASSERT(sf_ipc_allgather_blobs(0u, 0u, 40000u, "bad", in1, sizeof(in1), out1, 100u) == SF_ERR_INVALID_ARG);
    SF_ASSERT(sf_ipc_allgather_blobs(2u, 2u, 40000u, "bad", in1, sizeof(in1), out1, 100u) == SF_ERR_INVALID_ARG);
    SF_ASSERT(sf_ipc_allgather_blobs(2u, 0u, 0u, "bad", in1, sizeof(in1), out1, 100u) == SF_ERR_INVALID_ARG);
    SF_ASSERT(sf_ipc_allgather_blobs(2u, 0u, 40000u, "../bad", in1, sizeof(in1), out1, 100u) == SF_ERR_INVALID_ARG);
    SF_ASSERT(sf_ipc_allgather_blobs_ex(2u, 0u, 40000u, "bad", in1, sizeof(in1), out1, 100u, 0x80u) == SF_ERR_INVALID_ARG);

    uint32_t base_port = 30000u + (uint32_t)((unsigned long)getpid() % 20000u);

    /* 2-rank & 4-rank abstract namespace (Linux default) + 2-rank filesystem socket fallback. */
    run_ipc_allgather_case(2u, base_port, "p2p_mem", 0u);
    run_ipc_allgather_case(4u, base_port + 1u, "p2p_4rank", 0u);
    run_ipc_allgather_case(2u, base_port + 2u, "p2p_fs", SF_IPC_EXCHANGE_FLAG_FILESYSTEM_SOCKET);

    /* Timeout test: rank 0 with missing peer fails cleanly within timeout instead of hanging. */
    uint8_t timeout_out[2 * 16];
    SF_ASSERT(
        sf_ipc_allgather_blobs(2u, 0u, base_port + 3u, "timeout_r0", in1, sizeof(in1), timeout_out, 50u)
        == SF_ERR_IO
    );
    SF_ASSERT(
        sf_ipc_allgather_blobs(2u, 1u, base_port + 4u, "timeout_r1", in1, sizeof(in1), timeout_out, 50u)
        == SF_ERR_IO
    );

    /* Half-open / stalled peer test: non-blocking recv must honor deadline_ms even after partial write. */
    uint32_t stall_port = base_port + 5u;
    const char *stall_tag = "stalled_peer";
    pid_t stall_pid = fork();
    SF_ASSERT(stall_pid >= 0);
    if (stall_pid == 0) {
        struct sockaddr_un addr;
        socklen_t addr_len = 0;
        char unlink_path[sizeof(addr.sun_path)];
        if (sf_ipc_build_addr_(stall_port, stall_tag, 0u, &addr, &addr_len, unlink_path, sizeof(unlink_path)) != SF_OK) {
            _exit(2);
        }
        int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (sfd < 0) {
            _exit(3);
        }
        for (int tries = 0; tries < 200; ++tries) {
            if (connect(sfd, (const struct sockaddr *)&addr, addr_len) == 0) {
                uint8_t partial[4] = {0x50u, 0x49u, 0x46u, 0x53u};
                (void)send(sfd, partial, sizeof(partial), 0);
                struct timespec ts = {2, 0};
                (void)nanosleep(&ts, NULL);
                close(sfd);
                _exit(0);
            }
            struct timespec ts = {0, 2000000L};
            (void)nanosleep(&ts, NULL);
        }
        close(sfd);
        _exit(4);
    }
    uint64_t stall_t0 = sf_ipc_now_ms_();
    SfStatus stall_st = sf_ipc_allgather_blobs(
        2u, 0u, stall_port, stall_tag, in1, sizeof(in1), timeout_out, 80u
    );
    uint64_t stall_elapsed = sf_ipc_now_ms_() - stall_t0;
    (void)kill(stall_pid, SIGKILL);
    int stall_ws = 0;
    SF_ASSERT(waitpid(stall_pid, &stall_ws, 0) == stall_pid);
    SF_ASSERT(stall_st == SF_ERR_IO);
    SF_ASSERT(stall_elapsed < 1000u);

    g_tests_run += 1;
}

int main(void) {
    test_arena();
    test_pinned_ring();
    test_mmap_weights();
    test_mbucket_table();
    test_phase_timer_enabled();
    test_ipc_exchange();
    printf("test_common: PASS (%d test groups)\n", g_tests_run);
    return 0;
}
