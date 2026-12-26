/*
 * sf_mmap_weights.h — Strictly opt-in POSIX read-only mmap + madvise weight helper.
 *
 * Properties:
 *   - Read-only MAP_PRIVATE mapping with immediate descriptor close (no FD leak).
 *   - Overflow-safe, bounds-checked byte-slice lookups.
 *   - Portable posix_madvise / madvise hints and explicit page-touch prewarm.
 */
#ifndef SF_MMAP_WEIGHTS_H
#define SF_MMAP_WEIGHTS_H

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "subframe_core.h"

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

enum SfMmapAdvice {
    SF_MMAP_ADV_NORMAL     = 0u,
    SF_MMAP_ADV_SEQUENTIAL = 1u,
    SF_MMAP_ADV_RANDOM     = 2u,
    SF_MMAP_ADV_WILLNEED   = 3u,
    SF_MMAP_ADV_DONTNEED   = 4u
};

typedef struct SfMmapFile {
    const uint8_t *data;
    uint64_t       size;
    uint64_t       page_size;
} SfMmapFile;

static inline uint64_t sf_mmap_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return (ps > 0) ? (uint64_t)ps : 4096u;
}

static inline SfStatus sf_mmap_open(const char *path, SfMmapFile *out_file) {
    if (path == NULL || out_file == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_file, 0, sizeof(*out_file));

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return SF_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        (void)close(fd);
        return SF_ERR_IO;
    }

    uint64_t fsize = (uint64_t)st.st_size;
    out_file->page_size = sf_mmap_page_size();
    out_file->size = fsize;

    if (fsize == 0u) {
        (void)close(fd);
        out_file->data = NULL;
        return SF_OK;
    }

    void *mapped = mmap(NULL, (size_t)fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    (void)close(fd);
    if (mapped == MAP_FAILED) {
        memset(out_file, 0, sizeof(*out_file));
        return SF_ERR_IO;
    }

    out_file->data = (const uint8_t *)mapped;
    return SF_OK;
}

static inline void sf_mmap_close(SfMmapFile *file) {
    if (file == NULL) {
        return;
    }
    if (file->data != NULL && file->size > 0u) {
        /* POSIX munmap takes non-const void*; mapping itself is PROT_READ. */
        (void)munmap((void *)(uintptr_t)file->data, (size_t)file->size);
    }
    memset(file, 0, sizeof(*file));
}

static inline SfStatus sf_mmap_slice(
    const SfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    const void **out_ptr
) {
    if (file == NULL || out_ptr == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    *out_ptr = NULL;
    if (offset > file->size || len > file->size - offset) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u) {
        *out_ptr = (file->data != NULL) ? (const void *)(file->data + offset) : NULL;
        return SF_OK;
    }
    if (file->data == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    *out_ptr = (const void *)(file->data + offset);
    return SF_OK;
}

static inline SfStatus sf_mmap_advise(
    const SfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    uint32_t advice
) {
    if (file == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (offset > file->size || len > file->size - offset) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u || file->data == NULL) {
        return SF_OK;
    }

    uint64_t ps = (file->page_size != 0u) ? file->page_size : 4096u;
    uint64_t aligned_off = offset & ~(ps - 1u);
    uint64_t adj_len = len + (offset - aligned_off);
    void *addr = (void *)(uintptr_t)(file->data + aligned_off);

#if defined(POSIX_MADV_WILLNEED)
    int padv = POSIX_MADV_NORMAL;
    switch (advice) {
        case SF_MMAP_ADV_NORMAL:     padv = POSIX_MADV_NORMAL; break;
        case SF_MMAP_ADV_SEQUENTIAL: padv = POSIX_MADV_SEQUENTIAL; break;
        case SF_MMAP_ADV_RANDOM:     padv = POSIX_MADV_RANDOM; break;
        case SF_MMAP_ADV_WILLNEED:   padv = POSIX_MADV_WILLNEED; break;
        case SF_MMAP_ADV_DONTNEED:   padv = POSIX_MADV_DONTNEED; break;
        default:                     return SF_ERR_INVALID_ARG;
    }
    return (posix_madvise(addr, (size_t)adj_len, padv) == 0) ? SF_OK : SF_ERR_IO;
#elif defined(MADV_WILLNEED)
    int madv = MADV_NORMAL;
    switch (advice) {
        case SF_MMAP_ADV_NORMAL:     madv = MADV_NORMAL; break;
        case SF_MMAP_ADV_SEQUENTIAL: madv = MADV_SEQUENTIAL; break;
        case SF_MMAP_ADV_RANDOM:     madv = MADV_RANDOM; break;
        case SF_MMAP_ADV_WILLNEED:   madv = MADV_WILLNEED; break;
        case SF_MMAP_ADV_DONTNEED:   madv = MADV_DONTNEED; break;
        default:                     return SF_ERR_INVALID_ARG;
    }
    return (madvise(addr, (size_t)adj_len, madv) == 0) ? SF_OK : SF_ERR_IO;
#else
    (void)addr;
    (void)adj_len;
    if (advice > SF_MMAP_ADV_DONTNEED) {
        return SF_ERR_INVALID_ARG;
    }
    return SF_OK;
#endif
}

/*
 * Issue WILLNEED and touch one byte per page across [offset, offset + len) so
 * large host-resident tables fault into RAM predictably before serving starts.
 */
static inline SfStatus sf_mmap_prewarm(
    const SfMmapFile *file,
    uint64_t offset,
    uint64_t len,
    uint64_t *opt_checksum
) {
    if (file == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    if (offset > file->size || len > file->size - offset) {
        return SF_ERR_BUFFER_TOO_SMALL;
    }
    if (len == 0u || file->data == NULL) {
        if (opt_checksum != NULL) {
            *opt_checksum = 0u;
        }
        return SF_OK;
    }
    SfStatus st = sf_mmap_advise(file, offset, len, SF_MMAP_ADV_WILLNEED);
    if (st != SF_OK) {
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
    return SF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* SF_MMAP_WEIGHTS_H */
