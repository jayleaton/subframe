/*
 * lmf_mmap_weights.h — Strictly opt-in POSIX read-only mmap + madvise weight helper.
 *
 * Properties:
 *   - Read-only MAP_PRIVATE mapping with immediate descriptor close (no FD leak).
 *   - Overflow-safe, bounds-checked byte-slice lookups.
 *   - Portable posix_madvise / madvise hints and explicit page-touch prewarm.
 */
#ifndef LMF_MMAP_WEIGHTS_H
#define LMF_MMAP_WEIGHTS_H

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "lmframe_core.h"

#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

enum LmfMmapAdvice {
    LMF_MMAP_ADV_NORMAL     = 0u,
    LMF_MMAP_ADV_SEQUENTIAL = 1u,
    LMF_MMAP_ADV_RANDOM     = 2u,
    LMF_MMAP_ADV_WILLNEED   = 3u,
    LMF_MMAP_ADV_DONTNEED   = 4u
};

typedef struct LmfMmapFile {
    const uint8_t *data;
    uint64_t       size;
    uint64_t       page_size;
} LmfMmapFile;

static inline uint64_t lmf_mmap_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (uint64_t)ps : 4096u;
}

static inline LmfStatus lmf_mmap_open(const char *path, LmfMmapFile *out_file) {
    if (path == NULL || out_file == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    memset(out_file, 0, sizeof(*out_file));

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return LMF_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)close(fd);
        return LMF_ERR_IO;
    }

    uint64_t fsize = (uint64_t)st.st_size;
    out_file->page_size = lmf_mmap_page_size();
    out_file->size = fsize;

    if (fsize == 0u) {
        (void)close(fd);
        out_file->data = NULL;
        return LMF_OK;
    }

    void *mapped = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    (void)close(fd);
    if (mapped == MAP_FAILED) {
        memset(out_file, 0, sizeof(*out_file));
        return LMF_ERR_IO;
    }

    out_file->data = (const uint8_t *)mapped;
    return LMF_OK;
}

static inline void lmf_mmap_close(LmfMmapFile *file) {
    if (file == NULL) {
        return;
    }
    if (file->data != NULL && file->size > 0u) {
        /* POSIX munmap takes non-const void*; mapping itself is PROT_READ. */
        (void)munmap((void *)(uintptr_t)file->data, (size_t)file->size);
    }
    memset(file, 0, sizeof(*file));
}

static inline LmfStatus lmf_mmap_slice(
    const LmfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    const void **out_ptr
) {
    if (file == NULL || out_ptr == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    *out_ptr = NULL;
    if (offset > file->size || len > file->size - offset) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u) {
        *out_ptr = (file->data != NULL) ? (const void *)(file->data + offset) : NULL;
        return LMF_OK;
    }
    if (file->data == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    *out_ptr = (const void *)(file->data + offset);
    return LMF_OK;
}

static inline LmfStatus lmf_mmap_advise(
    const LmfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    uint32_t advice
) {
    if (file == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (offset > file->size || len > file->size - offset) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u || file->data == NULL) {
        return LMF_OK;
    }

    uint64_t ps = (file->page_size != 0u) ? file->page_size : 4096u;
    uint64_t aligned_off = offset & ~(ps - 1u);
    uint64_t adj_len = len + (offset - aligned_off);
    void *addr = (void *)(uintptr_t)(file->data + aligned_off);

#if defined(POSIX_MADV_WILLNEED)
    int padv = POSIX_MADV_NORMAL;
    switch (advice) {
        case LMF_MMAP_ADV_NORMAL:     padv = POSIX_MADV_NORMAL; break;
        case LMF_MMAP_ADV_SEQUENTIAL: padv = POSIX_MADV_SEQUENTIAL; break;
        case LMF_MMAP_ADV_RANDOM:     padv = POSIX_MADV_RANDOM; break;
        case LMF_MMAP_ADV_WILLNEED:   padv = POSIX_MADV_WILLNEED; break;
        case LMF_MMAP_ADV_DONTNEED:   padv = POSIX_MADV_DONTNEED; break;
        default:                     return LMF_ERR_INVALID_ARG;
    }
    return (posix_madvise(addr, (size_t)adj_len, padv) == 0) ? LMF_OK : LMF_ERR_IO;
#elif defined(MADV_WILLNEED)
    int madv = MADV_NORMAL;
    switch (advice) {
        case LMF_MMAP_ADV_NORMAL:     madv = MADV_NORMAL; break;
        case LMF_MMAP_ADV_SEQUENTIAL: madv = MADV_SEQUENTIAL; break;
        case LMF_MMAP_ADV_RANDOM:     madv = MADV_RANDOM; break;
        case LMF_MMAP_ADV_WILLNEED:   madv = MADV_WILLNEED; break;
        case LMF_MMAP_ADV_DONTNEED:   madv = MADV_DONTNEED; break;
        default:                     return LMF_ERR_INVALID_ARG;
    }
    return (madvise(addr, (size_t)adj_len, madv) == 0) ? LMF_OK : LMF_ERR_IO;
#else
    (void)addr;
    (void)adj_len;
    if (advice > LMF_MMAP_ADV_DONTNEED) {
        return LMF_ERR_INVALID_ARG;
    }
    return LMF_OK;
#endif
}

/*
 * Issue WILLNEED and touch one byte per page across [offset, offset + len) so
 * large host-resident tables fault into RAM predictably before serving starts.
 */
static inline LmfStatus lmf_mmap_prewarm(
    const LmfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    uint64_t *opt_checksum
) {
    if (file == NULL) {
        return LMF_ERR_INVALID_ARG;
    }
    if (offset > file->size || len > file->size - offset) {
        return LMF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u || file->data == NULL) {
        if (opt_checksum != NULL) {
            *opt_checksum = 0u;
        }
        return LMF_OK;
    }
    LmfStatus st = lmf_mmap_advise(file, offset, len, LMF_MMAP_ADV_WILLNEED);
    if (st != LMF_OK) {
        return st;
    }
    uint64_t ps = (file->page_size != 0u) ? file->page_size : 4096u;
    uint64_t end = offset + len;
    uint64_t sum = 0u;
    const volatile uint8_t *vdata = (const volatile uint8_t *)file->data;
    for (uint64_t pos = offset; pos < end; pos += ps) {
        sum += (uint64_t)vdata[pos];
    }
    sum += (uint64_t)vdata[end - 1u];
    if (opt_checksum != NULL) {
        *opt_checksum = sum;
    }
    return LMF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_MMAP_WEIGHTS_H */
