/*
 * q4_hip_pp2.hpp — Zero-RCCL HIP P2P IPC activation handoff for 2-stage
 * pipeline parallelism (PP=2, 20+20 layer split) over double-buffered
 * finegrained VRAM slots + uncached cache-line-strided ready/free flags.
 */
#ifndef Q4_HIP_PP2_HPP
#define Q4_HIP_PP2_HPP

#include "q4_hip_common.hpp"
#include "sf_comm_topo.h"
#include "sf_hip_comm.h"

#ifndef Q4_ENABLE_TP2
#include <errno.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

struct Q4Pp2Comm {
    uint32_t             enabled;
    uint32_t             pp_rank;
    uint32_t             device_index;
    uint32_t             num_slots;
    size_t               slot_bytes;
    SfHipPpStageRingDesc ring;
    void                *data_buf;     /* 2 * slot_bytes finegrained (owned by Stage 1) */
    uint32_t            *ready_flags;  /* uncached Stage 0 -> Stage 1 (owned by Stage 1) */
    uint32_t            *free_flags;   /* uncached Stage 1 -> Stage 0 (owned by Stage 0) */
    uint32_t            *dev_epoch;    /* local device monotonic handoff seq counter */
};

static inline uint32_t q4_pp2_microbatch_cap(uint32_t rem_tokens) {
    return (rem_tokens <= 2560u) ? 512u : 1024u;
}

static inline void q4_pp_stage_range_init(
    const Q4Config *cfg, const Q4Topo *topo,
    uint32_t *layer_start, uint32_t *layer_end,
    uint32_t *local_gdn, uint32_t *local_qsa, int *has_lm_head
) {
    const uint32_t pps = (topo->pp_size > 1u) ? topo->pp_size : 1u;
    const uint32_t ppr = (topo->pp_size > 1u) ? topo->pp_rank : 0u;
    SfTopoLayerRange lr{};
    if (sf_topo_pp_layer_range(cfg->num_layers, pps, ppr, &lr) != SF_OK) {
        lr.layer_start = 0u; lr.layer_end = cfg->num_layers;
    }
    uint32_t ng = 0u, nq = 0u;
    for (uint32_t i = lr.layer_start; i < lr.layer_end; ++i) {
        if (cfg->layer_types[i] == Q4_LAYER_FULL_QSA) ++nq; else ++ng;
    }
    *layer_start = lr.layer_start; *layer_end = lr.layer_end;
    *local_gdn = ng; *local_qsa = nq;
    *has_lm_head = (ppr + 1u >= pps) ? 1 : 0;
}

#ifdef Q4_ENABLE_TP2

static inline SfStatus q4_pp2_comm_init(
    Q4Pp2Comm *pp, uint32_t device_index, const Q4Topo *topo,
    size_t slot_bytes, char *err, size_t err_cap
) {
    (void)device_index; (void)topo; (void)slot_bytes; (void)err; (void)err_cap;
    memset(pp, 0, sizeof(*pp));
    return SF_OK;
}

static inline void q4_pp2_comm_destroy(Q4Pp2Comm *pp) {
    if (pp != nullptr) memset(pp, 0, sizeof(*pp));
}

static inline void q4_pp2_send_decode(
    const Q4Pp2Comm *, const uint16_t *, const uint16_t *, const uint16_t *,
    uint32_t, uint32_t, hipStream_t
) {}
static inline void q4_pp2_recv_decode(
    const Q4Pp2Comm *, uint16_t *, uint16_t *, uint16_t *,
    uint32_t, uint32_t, hipStream_t
) {}
static inline void q4_pp2_send_planar(
    const Q4Pp2Comm *, const uint16_t *, const float *,
    uint32_t, uint32_t, uint32_t, uint32_t, hipStream_t
) {}
static inline void q4_pp2_recv_planar(
    const Q4Pp2Comm *, uint16_t *, float *,
    uint32_t, uint32_t, uint32_t, uint32_t, hipStream_t
) {}

#else /* !Q4_ENABLE_TP2 */

struct Q4Pp2IpcMsg {
    hipIpcMemHandle_t data_handle;
    hipIpcMemHandle_t flag_handle;
    uint32_t          pp_rank;
    uint32_t          device_index;
};

static SfStatus q4_pp2_sock_write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0u;
    while (done < n) {
        ssize_t r = write(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return SF_ERR_IO;
        }
        if (r == 0) return SF_ERR_IO;
        done += (size_t)r;
    }
    return SF_OK;
}

static SfStatus q4_pp2_sock_read_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0u;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return SF_ERR_IO;
        }
        if (r == 0) return SF_ERR_IO;
        done += (size_t)r;
    }
    return SF_OK;
}

static SfStatus q4_pp2_comm_init(
    Q4Pp2Comm *pp, uint32_t device_index, const Q4Topo *topo,
    size_t slot_bytes, char *err, size_t err_cap
) {
    memset(pp, 0, sizeof(*pp));
    if (topo == nullptr || topo->pp_size <= 1u) return SF_OK;
    if (topo->pp_size != 2u || topo->tp_size != 1u) {
        snprintf(err, err_cap, "q4_hip_pp2 supports pp_size=2, tp_size=1");
        return SF_ERR_UNSUPPORTED;
    }
    pp->enabled = 1u;
    pp->pp_rank = topo->pp_rank;
    pp->device_index = device_index;
    pp->num_slots = 2u;
    size_t aligned = (slot_bytes + 4095u) & ~(size_t)4095u;
    if (aligned < (36u * 1024u * 1024u)) aligned = 36u * 1024u * 1024u;
    pp->slot_bytes = aligned;

    Q4_HIP_CK(hipMalloc((void **)&pp->dev_epoch, 4096u), err, err_cap);
    Q4_HIP_CK(hipMemset(pp->dev_epoch, 0, 4096u), err, err_cap);

    Q4Pp2IpcMsg my_msg{}, peer_msg{};
    my_msg.pp_rank = topo->pp_rank;
    my_msg.device_index = device_index;
    if (topo->pp_rank == 0u) {
        Q4_HIP_CK(hipExtMallocWithFlags((void **)&pp->free_flags, 8192u,
                                        hipDeviceMallocUncached), err, err_cap);
        Q4_HIP_CK(hipMemset(pp->free_flags, 0, 8192u), err, err_cap);
        Q4_HIP_CK(hipDeviceSynchronize(), err, err_cap);
        Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.flag_handle, pp->free_flags), err, err_cap);
    } else {
        Q4_HIP_CK(hipExtMallocWithFlags(&pp->data_buf, 2u * pp->slot_bytes,
                                        hipDeviceMallocFinegrained), err, err_cap);
        Q4_HIP_CK(hipExtMallocWithFlags((void **)&pp->ready_flags, 8192u,
                                        hipDeviceMallocUncached), err, err_cap);
        Q4_HIP_CK(hipMemset(pp->ready_flags, 0, 8192u), err, err_cap);
        Q4_HIP_CK(hipDeviceSynchronize(), err, err_cap);
        Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.data_handle, pp->data_buf), err, err_cap);
        Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.flag_handle, pp->ready_flags), err, err_cap);
    }

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    char key[96];
    int klen = snprintf(key, sizeof(key), "sf_q4_pp2_ipc_%u", topo->rendezvous_port);
    addr.sun_path[0] = '\0';
    memcpy(addr.sun_path + 1, key, (size_t)klen);
    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + klen);

    int conn_fd = -1;
    if (topo->pp_rank == 0u) {
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (lfd < 0) { snprintf(err, err_cap, "PP2 UNIX socket() failed"); return SF_ERR_IO; }
        if (bind(lfd, (struct sockaddr *)&addr, addr_len) != 0 || listen(lfd, 1) != 0) {
            close(lfd);
            snprintf(err, err_cap, "PP2 UNIX bind/listen failed for %s (errno=%d)", key, errno);
            return SF_ERR_IO;
        }
        struct timeval tv{};
        tv.tv_sec = 30;
        setsockopt(lfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        conn_fd = accept(lfd, nullptr, nullptr);
        close(lfd);
        if (conn_fd < 0) {
            snprintf(err, err_cap, "PP2 stage 0 timed out waiting for stage 1 IPC handshake");
            return SF_ERR_IO;
        }
        SfStatus st = q4_pp2_sock_write_all(conn_fd, &my_msg, sizeof(my_msg));
        if (st == SF_OK) st = q4_pp2_sock_read_all(conn_fd, &peer_msg, sizeof(peer_msg));
        close(conn_fd);
        if (st != SF_OK) { snprintf(err, err_cap, "PP2 stage 0 IPC exchange failed"); return st; }
    } else {
        for (int attempt = 0; attempt < 300; ++attempt) {
            int cfd = socket(AF_UNIX, SOCK_STREAM, 0);
            if (cfd < 0) { snprintf(err, err_cap, "PP2 UNIX socket() failed"); return SF_ERR_IO; }
            if (connect(cfd, (struct sockaddr *)&addr, addr_len) == 0) {
                conn_fd = cfd;
                break;
            }
            close(cfd);
            usleep(100000);
        }
        if (conn_fd < 0) {
            snprintf(err, err_cap, "PP2 stage 1 failed to connect to stage 0 IPC %s", key);
            return SF_ERR_IO;
        }
        SfStatus st = q4_pp2_sock_read_all(conn_fd, &peer_msg, sizeof(peer_msg));
        if (st == SF_OK) st = q4_pp2_sock_write_all(conn_fd, &my_msg, sizeof(my_msg));
        close(conn_fd);
        if (st != SF_OK) { snprintf(err, err_cap, "PP2 stage 1 IPC exchange failed"); return st; }
    }

    if (peer_msg.device_index != device_index) {
        int can_p2p = 0;
        Q4_HIP_CK(hipDeviceCanAccessPeer(&can_p2p, (int)device_index, (int)peer_msg.device_index), err, err_cap);
        if (can_p2p) {
            hipError_t pe = hipDeviceEnablePeerAccess((int)peer_msg.device_index, 0);
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) Q4_HIP_CK(pe, err, err_cap);
        }
    }

    if (topo->pp_rank == 0u) {
        Q4_HIP_CK(hipIpcOpenMemHandle(&pp->data_buf, peer_msg.data_handle,
                                      hipIpcMemLazyEnablePeerAccess), err, err_cap);
        Q4_HIP_CK(hipIpcOpenMemHandle((void **)&pp->ready_flags, peer_msg.flag_handle,
                                      hipIpcMemLazyEnablePeerAccess), err, err_cap);
    } else {
        Q4_HIP_CK(hipIpcOpenMemHandle((void **)&pp->free_flags, peer_msg.flag_handle,
                                      hipIpcMemLazyEnablePeerAccess), err, err_cap);
    }

    const uint32_t prev_r = (topo->pp_rank > 0u) ? (topo->pp_rank - 1u) : SF_HIP_PP_NO_PEER;
    const uint32_t next_r = (topo->pp_rank + 1u < topo->pp_size) ? (topo->pp_rank + 1u) : SF_HIP_PP_NO_PEER;
    (void)sf_hip_pp_stage_ring_init(&pp->ring, topo->pp_size, topo->pp_rank, prev_r, next_r,
                                    topo->comm_transport, 2u, (uint64_t)pp->slot_bytes);
    for (uint32_t s = 0u; s < 2u; ++s) {
        uint64_t dp = (uint64_t)(uintptr_t)((uint8_t *)pp->data_buf + (size_t)s * pp->slot_bytes);
        uint64_t rp = (uint64_t)(uintptr_t)(pp->ready_flags + (size_t)s * 64u);
        uint64_t fp = (uint64_t)(uintptr_t)(pp->free_flags + (size_t)s * 64u);
        if (topo->pp_rank == 0u) {
            pp->ring.send_slot_ptrs[s] = dp;
            pp->ring.send_signal_ptrs[s] = rp;
            pp->ring.recv_signal_ptrs[s] = fp;
        } else {
            pp->ring.recv_slot_ptrs[s] = dp;
            pp->ring.recv_signal_ptrs[s] = rp;
            pp->ring.send_signal_ptrs[s] = fp;
        }
    }
    return SF_OK;
}

static void q4_pp2_comm_destroy(Q4Pp2Comm *pp) {
    if (pp == nullptr || !pp->enabled) return;
    if (pp->pp_rank == 0u) {
        if (pp->data_buf != nullptr) (void)hipIpcCloseMemHandle(pp->data_buf);
        if (pp->ready_flags != nullptr) (void)hipIpcCloseMemHandle(pp->ready_flags);
        if (pp->free_flags != nullptr) (void)hipFree(pp->free_flags);
    } else {
        if (pp->free_flags != nullptr) (void)hipIpcCloseMemHandle(pp->free_flags);
        if (pp->data_buf != nullptr) (void)hipFree(pp->data_buf);
        if (pp->ready_flags != nullptr) (void)hipFree(pp->ready_flags);
    }
    if (pp->dev_epoch != nullptr) (void)hipFree(pp->dev_epoch);
    memset(pp, 0, sizeof(*pp));
}

/* Single-block HIP-graph-capturable decode/verify Stage 0 -> Stage 1 handoff. */
__global__ void __launch_bounds__(512) q4_pp2_send_decode_kernel(
    const uint16_t *__restrict__ h_cur,
    const uint16_t *__restrict__ branch,
    const uint16_t *__restrict__ inj_cur,
    uint8_t        *__restrict__ data_buf,
    uint32_t       *__restrict__ ready_flags,
    const uint32_t *__restrict__ free_flags,
    uint32_t       *__restrict__ dev_epoch,
    size_t          slot_bytes,
    uint32_t        M,
    uint32_t        D
) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0u) {
        const uint32_t seq = (*dev_epoch) + 1u;
        *dev_epoch = seq;
        s_seq = seq;
        if (seq > 2u) {
            const uint32_t slot = (seq - 1u) & 1u;
            const uint32_t need = seq - 2u;
            while (__atomic_load_n(free_flags + (size_t)slot * 64u, __ATOMIC_ACQUIRE) < need) {}
        }
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(data_buf + (size_t)slot * slot_bytes);
    const size_t h_u4 = ((size_t)M * 4u * D) >> 3u;
    const size_t br_u4 = ((size_t)M * D) >> 3u;
    const uint4 *__restrict__ hs = reinterpret_cast<const uint4 *>(h_cur);
    const uint4 *__restrict__ bs = reinterpret_cast<const uint4 *>(branch);
    for (size_t i = threadIdx.x; i < h_u4; i += blockDim.x) dst[i] = hs[i];
    for (size_t i = threadIdx.x; i < br_u4; i += blockDim.x) dst[h_u4 + i] = bs[i];
    uint64_t *__restrict__ idst = reinterpret_cast<uint64_t *>(dst + h_u4 + br_u4);
    const uint64_t *__restrict__ isrc = reinterpret_cast<const uint64_t *>(inj_cur);
    for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) idst[i] = isrc[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        __atomic_store_n(ready_flags + (size_t)slot * 64u, seq, __ATOMIC_RELEASE);
    }
}

__global__ void __launch_bounds__(512) q4_pp2_recv_decode_kernel(
    const uint8_t  *__restrict__ data_buf,
    const uint32_t *__restrict__ ready_flags,
    uint32_t       *__restrict__ free_flags,
    uint32_t       *__restrict__ dev_epoch,
    uint16_t       *__restrict__ h_cur,
    uint16_t       *__restrict__ branch,
    uint16_t       *__restrict__ inj_cur,
    size_t          slot_bytes,
    uint32_t        M,
    uint32_t        D
) {
    __shared__ uint32_t s_seq;
    if (threadIdx.x == 0u) {
        const uint32_t seq = (*dev_epoch) + 1u;
        *dev_epoch = seq;
        s_seq = seq;
        const uint32_t slot = (seq - 1u) & 1u;
        while (__atomic_load_n(ready_flags + (size_t)slot * 64u, __ATOMIC_ACQUIRE) < seq) {}
        __threadfence_system();
    }
    __syncthreads();
    const uint32_t seq = s_seq;
    const uint32_t slot = (seq - 1u) & 1u;
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(data_buf + (size_t)slot * slot_bytes);
    const size_t h_u4 = ((size_t)M * 4u * D) >> 3u;
    const size_t br_u4 = ((size_t)M * D) >> 3u;
    uint4 *__restrict__ hd = reinterpret_cast<uint4 *>(h_cur);
    uint4 *__restrict__ bd = reinterpret_cast<uint4 *>(branch);
    for (size_t i = threadIdx.x; i < h_u4; i += blockDim.x) hd[i] = src[i];
    for (size_t i = threadIdx.x; i < br_u4; i += blockDim.x) bd[i] = src[h_u4 + i];
    const uint64_t *__restrict__ isrc = reinterpret_cast<const uint64_t *>(src + h_u4 + br_u4);
    uint64_t *__restrict__ idst = reinterpret_cast<uint64_t *>(inj_cur);
    for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) idst[i] = isrc[i];
    __syncthreads();
    __threadfence_system();
    if (threadIdx.x == 0u) {
        __atomic_store_n(free_flags + (size_t)slot * 64u, seq, __ATOMIC_RELEASE);
    }
}

/* Multi-block pipelined planar prefill handoff (64 blocks saturating PCIe P2P). */
__global__ void q4_pp2_wait_free_kernel(const uint32_t *__restrict__ free_flags, const uint32_t *__restrict__ dev_epoch) {
    const uint32_t seq = (*dev_epoch) + 1u;
    if (seq > 2u) {
        const uint32_t slot = (seq - 1u) & 1u;
        const uint32_t need = seq - 2u;
        while (__atomic_load_n(free_flags + (size_t)slot * 64u, __ATOMIC_ACQUIRE) < need) {}
    }
}

__global__ void q4_pp2_signal_ready_kernel(uint32_t *__restrict__ ready_flags, uint32_t *__restrict__ dev_epoch) {
    __threadfence_system();
    const uint32_t seq = (*dev_epoch) + 1u;
    *dev_epoch = seq;
    const uint32_t slot = (seq - 1u) & 1u;
    __atomic_store_n(ready_flags + (size_t)slot * 64u, seq, __ATOMIC_RELEASE);
}

__global__ void q4_pp2_wait_ready_kernel(const uint32_t *__restrict__ ready_flags, const uint32_t *__restrict__ dev_epoch) {
    const uint32_t seq = (*dev_epoch) + 1u;
    const uint32_t slot = (seq - 1u) & 1u;
    while (__atomic_load_n(ready_flags + (size_t)slot * 64u, __ATOMIC_ACQUIRE) < seq) {}
    __threadfence_system();
}

__global__ void q4_pp2_signal_free_kernel(uint32_t *__restrict__ free_flags, uint32_t *__restrict__ dev_epoch) {
    __threadfence_system();
    const uint32_t seq = (*dev_epoch) + 1u;
    *dev_epoch = seq;
    const uint32_t slot = (seq - 1u) & 1u;
    __atomic_store_n(free_flags + (size_t)slot * 64u, seq, __ATOMIC_RELEASE);
}

__global__ void __launch_bounds__(256) q4_pp2_send_planar_copy_kernel(
    const uint16_t *__restrict__ h_cur,
    const float    *__restrict__ part_sq,
    uint8_t        *__restrict__ data_buf,
    const uint32_t *__restrict__ dev_epoch,
    size_t          slot_bytes,
    uint32_t        M,
    uint32_t        D,
    uint32_t        h_rs,
    uint32_t        h_ss
) {
    const uint32_t slot = (*dev_epoch) & 1u; /* seq = *dev_epoch + 1 -> (seq - 1) & 1 */
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(data_buf + (size_t)slot * slot_bytes);
    const uint32_t d_u4 = D >> 3u;
    const size_t total_h = (size_t)4u * M * d_u4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_h; idx += stride) {
        const uint32_t col = (uint32_t)(idx % d_u4);
        const size_t sr = idx / d_u4;
        const uint32_t s = (uint32_t)(sr / M);
        const uint32_t r = (uint32_t)(sr % M);
        const uint4 *src_row = reinterpret_cast<const uint4 *>(h_cur + (size_t)s * h_ss + (size_t)r * h_rs);
        dst[idx] = src_row[col];
    }
    uint4 *__restrict__ ps_dst = dst + total_h;
    const uint4 *__restrict__ ps_src = reinterpret_cast<const uint4 *>(part_sq);
    const size_t ps_u4 = (size_t)M * 16u; /* M * 64 floats */
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < ps_u4; idx += stride) {
        ps_dst[idx] = ps_src[idx];
    }
}

__global__ void __launch_bounds__(256) q4_pp2_recv_planar_copy_kernel(
    const uint8_t  *__restrict__ data_buf,
    const uint32_t *__restrict__ dev_epoch,
    uint16_t       *__restrict__ h_cur,
    float          *__restrict__ part_sq,
    size_t          slot_bytes,
    uint32_t        M,
    uint32_t        D,
    uint32_t        h_rs,
    uint32_t        h_ss
) {
    const uint32_t slot = (*dev_epoch) & 1u;
    const uint4 *__restrict__ src = reinterpret_cast<const uint4 *>(data_buf + (size_t)slot * slot_bytes);
    const uint32_t d_u4 = D >> 3u;
    const size_t total_h = (size_t)4u * M * d_u4;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_h; idx += stride) {
        const uint32_t col = (uint32_t)(idx % d_u4);
        const size_t sr = idx / d_u4;
        const uint32_t s = (uint32_t)(sr / M);
        const uint32_t r = (uint32_t)(sr % M);
        uint4 *dst_row = reinterpret_cast<uint4 *>(h_cur + (size_t)s * h_ss + (size_t)r * h_rs);
        dst_row[col] = src[idx];
    }
    const uint4 *__restrict__ ps_src = src + total_h;
    uint4 *__restrict__ ps_dst = reinterpret_cast<uint4 *>(part_sq);
    const size_t ps_u4 = (size_t)M * 16u;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < ps_u4; idx += stride) {
        ps_dst[idx] = ps_src[idx];
    }
}

static inline void q4_pp2_send_decode(
    const Q4Pp2Comm *pp, const uint16_t *h_cur, const uint16_t *branch, const uint16_t *inj_cur,
    uint32_t M, uint32_t D, hipStream_t stream
) {
    q4_pp2_send_decode_kernel<<<1u, 512u, 0, stream>>>(
        h_cur, branch, inj_cur, (uint8_t *)pp->data_buf, pp->ready_flags,
        pp->free_flags, pp->dev_epoch, pp->slot_bytes, M, D);
}

static inline void q4_pp2_recv_decode(
    const Q4Pp2Comm *pp, uint16_t *h_cur, uint16_t *branch, uint16_t *inj_cur,
    uint32_t M, uint32_t D, hipStream_t stream
) {
    q4_pp2_recv_decode_kernel<<<1u, 512u, 0, stream>>>(
        (const uint8_t *)pp->data_buf, pp->ready_flags, pp->free_flags,
        pp->dev_epoch, h_cur, branch, inj_cur, pp->slot_bytes, M, D);
}

static inline void q4_pp2_send_planar(
    const Q4Pp2Comm *pp, const uint16_t *h_cur, const float *part_sq,
    uint32_t M, uint32_t D, uint32_t h_rs, uint32_t h_ss, hipStream_t stream
) {
    q4_pp2_wait_free_kernel<<<1u, 1u, 0, stream>>>(pp->free_flags, pp->dev_epoch);
    q4_pp2_send_planar_copy_kernel<<<64u, 256u, 0, stream>>>(
        h_cur, part_sq, (uint8_t *)pp->data_buf, pp->dev_epoch, pp->slot_bytes, M, D, h_rs, h_ss);
    q4_pp2_signal_ready_kernel<<<1u, 1u, 0, stream>>>(pp->ready_flags, pp->dev_epoch);
}

static inline void q4_pp2_recv_planar(
    const Q4Pp2Comm *pp, uint16_t *h_cur, float *part_sq,
    uint32_t M, uint32_t D, uint32_t h_rs, uint32_t h_ss, hipStream_t stream
) {
    q4_pp2_wait_ready_kernel<<<1u, 1u, 0, stream>>>(pp->ready_flags, pp->dev_epoch);
    q4_pp2_recv_planar_copy_kernel<<<64u, 256u, 0, stream>>>(
        (const uint8_t *)pp->data_buf, pp->dev_epoch, h_cur, part_sq, pp->slot_bytes, M, D, h_rs, h_ss);
    q4_pp2_signal_free_kernel<<<1u, 1u, 0, stream>>>(pp->free_flags, pp->dev_epoch);
}

#endif /* Q4_ENABLE_TP2 */
#endif /* Q4_HIP_PP2_HPP */
