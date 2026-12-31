/*
 * sf_ipc_exchange.h — Strictly opt-in POSIX AF_UNIX multi-rank IPC blob allgather.
 *
 * Designed for same-host multi-GPU cores that need to exchange fixed-size IPC
 * handles (e.g. hipIpcMemHandle_t, cudaIpcMemHandle_t, event/signal handles)
 * during core_load_weights() or core_warmup() without pulling in any GPU SDK,
 * RCCL/NCCL, MPI, or external networking dependency.
 *
 * Properties:
 *   - Header-only C11 / C++17, pure POSIX sockets (zero GPU SDK dependency).
 *   - Seeded deterministically from SfTopologyConfig::rendezvous_port + tag.
 *   - Uses Linux abstract namespace sockets by default (no leftover files on
 *     crash) and supports portable filesystem sockets via flag or on non-Linux.
 *   - Bounded by non-blocking sockets + monotonic poll() timeout so stalled peers never hang.
 *   - World size 1 is an alias-safe memmove fast path (zero syscalls).
 */
#ifndef SF_IPC_EXCHANGE_H
#define SF_IPC_EXCHANGE_H

#if !defined(_POSIX_C_SOURCE) && !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include "subframe_core.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_IPC_EXCHANGE_MAX_RANKS          16u
#define SF_IPC_EXCHANGE_MAX_BLOB_BYTES     4096u
#define SF_IPC_EXCHANGE_DEFAULT_TIMEOUT_MS 15000u
#define SF_IPC_EXCHANGE_MAGIC              0x53464950u /* "SFIP" */
#define SF_IPC_EXCHANGE_VERSION            1u

/* Force portable filesystem socket (/tmp/sf_ipc_<uid>_<port>_<tag>.sock) even on Linux. */
#define SF_IPC_EXCHANGE_FLAG_FILESYSTEM_SOCKET (1u << 0)

typedef struct SfIpcExchangeMsgHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t world_size;
    uint32_t rank;
    uint32_t blob_bytes;
    uint32_t reserved;
} SfIpcExchangeMsgHeader;

SF_STATIC_ASSERT(sizeof(SfIpcExchangeMsgHeader) == 24u, "SfIpcExchangeMsgHeader size");

static inline uint64_t sf_ipc_now_ms_(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0u;
    }
    return (uint64_t)ts.tv_sec * 1000u + (uint64_t)(ts.tv_nsec / 1000000L);
}

static inline int sf_ipc_remaining_ms_(uint64_t deadline_ms) {
    uint64_t now = sf_ipc_now_ms_();
    if (now >= deadline_ms) {
        return 0;
    }
    uint64_t diff = deadline_ms - now;
    return (diff > 2147483647u) ? 2147483647 : (int)diff;
}

static inline int sf_ipc_tag_valid_(const char *tag) {
    if (tag == NULL || tag[0] == '\0') {
        return 0;
    }
    size_t len = 0u;
    for (const char *p = tag; *p != '\0'; ++p) {
        char c = *p;
        int ok = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
                  || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.');
        if (!ok) {
            return 0;
        }
        len += 1u;
        if (len > 48u) {
            return 0;
        }
    }
    if (strstr(tag, "..") != NULL) {
        return 0;
    }
    return 1;
}

static inline SfStatus sf_ipc_build_addr_(
    uint32_t rendezvous_port,
    const char *tag,
    uint32_t flags,
    struct sockaddr_un *out_addr,
    socklen_t *out_len,
    char *out_unlink_path,
    size_t unlink_path_cap
) {
    if (!sf_ipc_tag_valid_(tag) || out_addr == NULL || out_len == NULL) {
        return SF_ERR_INVALID_ARG;
    }
    memset(out_addr, 0, sizeof(*out_addr));
    out_addr->sun_family = AF_UNIX;
    if (out_unlink_path != NULL && unlink_path_cap > 0u) {
        out_unlink_path[0] = '\0';
    }

    unsigned long uid = (unsigned long)getuid();
    int use_fs = ((flags & SF_IPC_EXCHANGE_FLAG_FILESYSTEM_SOCKET) != 0u) ? 1 : 0;
#if !defined(__linux__)
    use_fs = 1;
#endif

    if (use_fs == 0) {
        /* Linux abstract namespace socket: leading NUL byte, no filesystem entry. */
        size_t max_name = sizeof(out_addr->sun_path) - 1u;
        int n = snprintf(
            out_addr->sun_path + 1,
            max_name,
            "sf_ipc_%lu_%u_%s",
            uid,
            rendezvous_port,
            tag
        );
        if (n <= 0 || (size_t)n >= max_name) {
            return SF_ERR_INVALID_ARG;
        }
        out_addr->sun_path[0] = '\0';
        *out_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1u + (size_t)n);
        return SF_OK;
    }

    size_t max_path = sizeof(out_addr->sun_path);
    int n = snprintf(
        out_addr->sun_path,
        max_path,
        "/tmp/sf_ipc_%lu_%u_%s.sock",
        uid,
        rendezvous_port,
        tag
    );
    if (n <= 0 || (size_t)n >= max_path) {
        return SF_ERR_INVALID_ARG;
    }
    if (out_unlink_path != NULL && unlink_path_cap > (size_t)n) {
        memcpy(out_unlink_path, out_addr->sun_path, (size_t)n + 1u);
    }
    *out_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + (size_t)n + 1u);
    return SF_OK;
}

static inline SfStatus sf_ipc_configure_socket_(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl < 0 || fcntl(fd, F_SETFL, fl | O_NONBLOCK) != 0) {
        return SF_ERR_IO;
    }
#if defined(SO_NOSIGPIPE)
    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, (socklen_t)sizeof(one));
#endif
    return SF_OK;
}

static inline SfStatus sf_ipc_wait_fd_(int fd, short events, uint64_t deadline_ms) {
    for (;;) {
        int rem = sf_ipc_remaining_ms_(deadline_ms);
        if (rem <= 0) {
            return SF_ERR_IO;
        }
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, rem);
        if (rc > 0) {
            if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) {
                return SF_ERR_IO;
            }
            if ((pfd.revents & (events | POLLHUP)) != 0) {
                return SF_OK;
            }
            return SF_ERR_IO;
        }
        if (rc == 0) {
            return SF_ERR_IO;
        }
        if (errno != EINTR) {
            return SF_ERR_IO;
        }
    }
}

static inline SfStatus sf_ipc_send_all_(int fd, const void *buf, size_t len, uint64_t deadline_ms) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    int send_flags = 0;
#ifdef MSG_NOSIGNAL
    send_flags = MSG_NOSIGNAL;
#endif
    while (off < len) {
        SfStatus st = sf_ipc_wait_fd_(fd, POLLOUT, deadline_ms);
        if (st != SF_OK) {
            return st;
        }
        ssize_t n = send(fd, p + off, len - off, send_flags);
        if (n > 0) {
            off += (size_t)n;
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return SF_ERR_IO;
        }
    }
    return SF_OK;
}

static inline SfStatus sf_ipc_recv_all_(int fd, void *buf, size_t len, uint64_t deadline_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t off = 0u;
    while (off < len) {
        SfStatus st = sf_ipc_wait_fd_(fd, POLLIN, deadline_ms);
        if (st != SF_OK) {
            return st;
        }
        ssize_t n = recv(fd, p + off, len - off, 0);
        if (n > 0) {
            off += (size_t)n;
        } else if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
        } else {
            return SF_ERR_IO;
        }
    }
    return SF_OK;
}

static inline SfStatus sf_ipc_allgather_rank0_(
    uint32_t world_size,
    const struct sockaddr_un *addr,
    socklen_t addr_len,
    const char *unlink_path,
    const void *local_blob,
    size_t blob_bytes,
    void *all_blobs_out,
    uint64_t deadline_ms
) {
    int peer_fds[SF_IPC_EXCHANGE_MAX_RANKS];
    for (uint32_t i = 0u; i < SF_IPC_EXCHANGE_MAX_RANKS; ++i) {
        peer_fds[i] = -1;
    }

    if (unlink_path[0] != '\0') {
        (void)unlink(unlink_path);
    }

    int listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        return SF_ERR_IO;
    }

    SfStatus result = SF_ERR_IO;
    uint8_t *out_bytes = (uint8_t *)all_blobs_out;
    uint32_t received = 1u;
    size_t total_bytes = (size_t)world_size * blob_bytes;
    SfIpcExchangeMsgHeader bcast;
    memset(&bcast, 0, sizeof(bcast));

    if (sf_ipc_configure_socket_(listen_fd) != SF_OK) {
        goto cleanup;
    }
    if (bind(listen_fd, (const struct sockaddr *)addr, addr_len) != 0) {
        goto cleanup;
    }
    if (listen(listen_fd, (int)SF_IPC_EXCHANGE_MAX_RANKS) != 0) {
        goto cleanup;
    }

    memmove(out_bytes, local_blob, blob_bytes);

    while (received < world_size) {
        SfStatus wst = sf_ipc_wait_fd_(listen_fd, POLLIN, deadline_ms);
        if (wst != SF_OK) {
            result = wst;
            goto cleanup;
        }
        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            result = SF_ERR_IO;
            goto cleanup;
        }
        if (sf_ipc_configure_socket_(cfd) != SF_OK) {
            close(cfd);
            result = SF_ERR_IO;
            goto cleanup;
        }

        SfIpcExchangeMsgHeader hdr;
        memset(&hdr, 0, sizeof(hdr));
        SfStatus rst = sf_ipc_recv_all_(cfd, &hdr, sizeof(hdr), deadline_ms);
        if (rst != SF_OK
            || hdr.magic != SF_IPC_EXCHANGE_MAGIC
            || hdr.version != SF_IPC_EXCHANGE_VERSION
            || hdr.world_size != world_size
            || hdr.blob_bytes != (uint32_t)blob_bytes
            || hdr.rank == 0u
            || hdr.rank >= world_size
            || peer_fds[hdr.rank] >= 0) {
            close(cfd);
            result = SF_ERR_IO;
            goto cleanup;
        }

        rst = sf_ipc_recv_all_(
            cfd,
            out_bytes + (size_t)hdr.rank * blob_bytes,
            blob_bytes,
            deadline_ms
        );
        if (rst != SF_OK) {
            close(cfd);
            result = rst;
            goto cleanup;
        }
        peer_fds[hdr.rank] = cfd;
        received += 1u;
    }

    bcast.magic = SF_IPC_EXCHANGE_MAGIC;
    bcast.version = SF_IPC_EXCHANGE_VERSION;
    bcast.world_size = world_size;
    bcast.rank = 0u;
    bcast.blob_bytes = (uint32_t)blob_bytes;

    for (uint32_t r = 1u; r < world_size; ++r) {
        SfStatus sst = sf_ipc_send_all_(peer_fds[r], &bcast, sizeof(bcast), deadline_ms);
        if (sst == SF_OK) {
            sst = sf_ipc_send_all_(peer_fds[r], out_bytes, total_bytes, deadline_ms);
        }
        if (sst != SF_OK) {
            result = sst;
            goto cleanup;
        }
    }

    result = SF_OK;

cleanup:
    for (uint32_t r = 1u; r < world_size; ++r) {
        if (peer_fds[r] >= 0) {
            close(peer_fds[r]);
        }
    }
    close(listen_fd);
    if (unlink_path[0] != '\0') {
        (void)unlink(unlink_path);
    }
    return result;
}

static inline SfStatus sf_ipc_allgather_follower_(
    uint32_t world_size,
    uint32_t rank,
    const struct sockaddr_un *addr,
    socklen_t addr_len,
    const void *local_blob,
    size_t blob_bytes,
    void *all_blobs_out,
    uint64_t deadline_ms
) {
    int fd = -1;
    for (;;) {
        fd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            return SF_ERR_IO;
        }
        if (sf_ipc_configure_socket_(fd) != SF_OK) {
            close(fd);
            return SF_ERR_IO;
        }
        if (connect(fd, (const struct sockaddr *)addr, addr_len) == 0) {
            break;
        }
        int err = errno;
        if (err == EINPROGRESS) {
            SfStatus wst = sf_ipc_wait_fd_(fd, POLLOUT, deadline_ms);
            int so_err = 0;
            socklen_t so_len = (socklen_t)sizeof(so_err);
            if (wst == SF_OK
                && getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0
                && so_err == 0) {
                break;
            }
            if (wst != SF_OK && sf_ipc_remaining_ms_(deadline_ms) <= 0) {
                close(fd);
                return SF_ERR_IO;
            }
            if (so_err == 0) {
                (void)getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len);
            }
            err = (so_err != 0) ? so_err : ECONNREFUSED;
        }
        close(fd);
        fd = -1;

        if (err != ENOENT && err != ECONNREFUSED && err != EAGAIN
            && err != EWOULDBLOCK && err != EINTR) {
            return SF_ERR_IO;
        }
        int rem = sf_ipc_remaining_ms_(deadline_ms);
        if (rem <= 0) {
            return SF_ERR_IO;
        }
        int sleep_ms = (rem < 5) ? rem : 5;
        struct timespec req;
        req.tv_sec = 0;
        req.tv_nsec = (long)sleep_ms * 1000000L;
        (void)nanosleep(&req, NULL);
    }

    SfIpcExchangeMsgHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = SF_IPC_EXCHANGE_MAGIC;
    hdr.version = SF_IPC_EXCHANGE_VERSION;
    hdr.world_size = world_size;
    hdr.rank = rank;
    hdr.blob_bytes = (uint32_t)blob_bytes;

    SfStatus st = sf_ipc_send_all_(fd, &hdr, sizeof(hdr), deadline_ms);
    if (st == SF_OK) {
        st = sf_ipc_send_all_(fd, local_blob, blob_bytes, deadline_ms);
    }

    SfIpcExchangeMsgHeader reply;
    memset(&reply, 0, sizeof(reply));
    if (st == SF_OK) {
        st = sf_ipc_recv_all_(fd, &reply, sizeof(reply), deadline_ms);
    }
    if (st == SF_OK) {
        if (reply.magic != SF_IPC_EXCHANGE_MAGIC
            || reply.version != SF_IPC_EXCHANGE_VERSION
            || reply.world_size != world_size
            || reply.rank != 0u
            || reply.blob_bytes != (uint32_t)blob_bytes) {
            st = SF_ERR_IO;
        }
    }
    if (st == SF_OK) {
        st = sf_ipc_recv_all_(fd, all_blobs_out, (size_t)world_size * blob_bytes, deadline_ms);
    }
    close(fd);
    return st;
}

/*
 * Allgather a fixed-size opaque blob across `world_size` local ranks over AF_UNIX.
 *
 * `all_blobs_out` must point to caller-owned storage of at least
 * `world_size * blob_bytes` bytes. On SF_OK, rank r's blob resides at
 * `(uint8_t *)all_blobs_out + r * blob_bytes`.
 *
 * `timeout_ms == 0` uses SF_IPC_EXCHANGE_DEFAULT_TIMEOUT_MS.
 */
static inline SfStatus sf_ipc_allgather_blobs_ex(
    uint32_t world_size,
    uint32_t rank,
    uint32_t rendezvous_port,
    const char *tag,
    const void *local_blob,
    size_t blob_bytes,
    void *all_blobs_out,
    uint32_t timeout_ms,
    uint32_t flags
) {
    if (world_size == 0u || world_size > SF_IPC_EXCHANGE_MAX_RANKS || rank >= world_size
        || local_blob == NULL || all_blobs_out == NULL
        || blob_bytes == 0u || blob_bytes > SF_IPC_EXCHANGE_MAX_BLOB_BYTES
        || (flags & ~SF_IPC_EXCHANGE_FLAG_FILESYSTEM_SOCKET) != 0u) {
        return SF_ERR_INVALID_ARG;
    }

    if (world_size == 1u) {
        memmove(all_blobs_out, local_blob, blob_bytes);
        return SF_OK;
    }

    if (rendezvous_port == 0u) {
        return SF_ERR_INVALID_ARG;
    }

    struct sockaddr_un addr;
    socklen_t addr_len = 0;
    char unlink_path[sizeof(addr.sun_path)];
    unlink_path[0] = '\0';

    SfStatus st = sf_ipc_build_addr_(
        rendezvous_port, tag, flags, &addr, &addr_len, unlink_path, sizeof(unlink_path)
    );
    if (st != SF_OK) {
        return st;
    }

    uint32_t eff_timeout = (timeout_ms == 0u) ? SF_IPC_EXCHANGE_DEFAULT_TIMEOUT_MS : timeout_ms;
    uint64_t deadline_ms = sf_ipc_now_ms_() + (uint64_t)eff_timeout;

    if (rank == 0u) {
        return sf_ipc_allgather_rank0_(
            world_size, &addr, addr_len, unlink_path, local_blob, blob_bytes, all_blobs_out,
            deadline_ms
        );
    }
    return sf_ipc_allgather_follower_(
        world_size, rank, &addr, addr_len, local_blob, blob_bytes, all_blobs_out, deadline_ms
    );
}

static inline SfStatus sf_ipc_allgather_blobs(
    uint32_t world_size, uint32_t rank, uint32_t rendezvous_port, const char *tag,
    const void *local_blob, size_t blob_bytes, void *all_blobs_out, uint32_t timeout_ms
) {
    return sf_ipc_allgather_blobs_ex(
        world_size, rank, rendezvous_port, tag, local_blob, blob_bytes, all_blobs_out,
        timeout_ms, 0u
    );
}

/* Convenience wrapper seeded directly from SfTopologyConfig. */
static inline SfStatus sf_ipc_allgather_blobs_topo(
    const SfTopologyConfig *topo, const char *tag, const void *local_blob,
    size_t blob_bytes, void *all_blobs_out, uint32_t timeout_ms
) {
    if (topo == NULL || topo->struct_size < (uint32_t)sizeof(SfTopologyConfig)) {
        return SF_ERR_INVALID_ARG;
    }
    return sf_ipc_allgather_blobs(
        topo->world_size, topo->global_rank, topo->rendezvous_port, tag,
        local_blob, blob_bytes, all_blobs_out, timeout_ms
    );
}

#ifdef __cplusplus
}
#endif

#endif /* SF_IPC_EXCHANGE_H */
