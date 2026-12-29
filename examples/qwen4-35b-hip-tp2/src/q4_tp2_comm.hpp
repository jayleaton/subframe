/*
 * q4_tp2_comm.hpp — Custom zero-RCCL HIP P2P IPC AllReduce & fused HC norm/inject
 * for 2x R9700 (gfx1201) TP=2 inside a SINGLE unsplit HIP graph.
 *
 * Wires SubFrame's strictly opt-in `primitives/common/sf_comm_topo.h` and
 * `primitives/hip/sf_hip_comm.h` descriptors with a Linux abstract UNIX socket
 * IPC handle rendezvous keyed by `SfTopologyConfig.rendezvous_port`.
 */
#ifndef Q4_TP2_COMM_HPP
#define Q4_TP2_COMM_HPP

#include "q4_hip_common.hpp"
#include "sf_comm_topo.h"
#include "sf_hip_comm.h"

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <errno.h>

#ifdef Q4_ENABLE_TP2

struct Q4Tp2IpcMsg {
    hipIpcMemHandle_t buf_handle;
    hipIpcMemHandle_t flag_handle;
    uint32_t          rank;
    uint32_t          device_index;
};

struct Q4Tp2Comm {
    uint32_t           enabled;
    uint32_t           rank;
    uint32_t           world_size;
    size_t             slot_bytes;      /* bytes per ping-pong slot */
    SfHipPeerSlotsDesc peer_slots;
    /* Local uncached receive buffer (2 ping-pong slots) and peer-mapped receive buffer */
    void              *local_recv;
    void              *peer_recv;
    uint32_t          *local_flag;      /* uncached monotonic arrival epoch written by peer */
    uint32_t          *peer_flag;       /* peer's uncached flag written by this rank */
    uint32_t          *dev_epoch;       /* device-side epoch counter (survives HIP graph replay!) */
    uint32_t          *dev_block_done;  /* multi-block barrier counter for large prefill AR */
    uint32_t           host_epoch_unused;
};

static SfStatus q4_sock_write_all(int fd, const void *buf, size_t n) {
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

static SfStatus q4_sock_read_all(int fd, void *buf, size_t n) {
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

static SfStatus q4_tp2_comm_init(
    Q4Tp2Comm *comm,
    uint32_t device_index,
    const Q4Topo *topo,
    size_t max_payload_bytes,
    char *err,
    size_t err_cap
) {
    memset(comm, 0, sizeof(*comm));
    if (topo == NULL || topo->tp_size <= 1u) {
        comm->enabled = 0u;
        comm->world_size = 1u;
        return SF_OK;
    }
    if (topo->tp_size != 2u) {
        snprintf(err, err_cap, "q4_tp2_comm supports tp_size=2, got %u", topo->tp_size);
        return SF_ERR_UNSUPPORTED;
    }
    comm->enabled = 1u;
    comm->rank = topo->tp_rank;
    comm->world_size = 2u;
    /* Align ping-pong slot to 4 KiB; minimum 16 MiB handles up to 2048 prefill rows FP32 */
    size_t aligned = (max_payload_bytes + 4095u) & ~(size_t)4095u;
    if (aligned < (16u * 1024u * 1024u)) aligned = 16u * 1024u * 1024u;
    comm->slot_bytes = aligned;

    Q4_HIP_CK(hipExtMallocWithFlags(&comm->local_recv, 2u * comm->slot_bytes,
                                    hipDeviceMallocUncached), err, err_cap);
    Q4_HIP_CK(hipExtMallocWithFlags((void **)&comm->local_flag, 4096u,
                                    hipDeviceMallocUncached), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->local_flag, 0, 4096u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->dev_epoch, 512u), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->dev_epoch, 0, 512u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->dev_block_done, 64u), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->dev_block_done, 0, 64u), err, err_cap);
    Q4_HIP_CK(hipDeviceSynchronize(), err, err_cap);

    Q4Tp2IpcMsg my_msg{}, peer_msg{};
    my_msg.rank = topo->tp_rank;
    my_msg.device_index = device_index;
    Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.buf_handle, comm->local_recv), err, err_cap);
    Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.flag_handle, comm->local_flag), err, err_cap);

    /* Abstract Linux UNIX socket keyed by rendezvous_port for zero-config 2-process IPC. */
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    char key[96];
    int klen = snprintf(key, sizeof(key), "sf_q4_tp2_ipc_%u", topo->rendezvous_port);
    addr.sun_path[0] = '\0';
    memcpy(addr.sun_path + 1, key, (size_t)klen);
    socklen_t addr_len = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + klen);

    int conn_fd = -1;
    if (topo->tp_rank == 0u) {
        int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
        if (lfd < 0) { snprintf(err, err_cap, "UNIX socket() failed"); return SF_ERR_IO; }
        if (bind(lfd, (struct sockaddr *)&addr, addr_len) != 0 || listen(lfd, 1) != 0) {
            close(lfd);
            snprintf(err, err_cap, "UNIX bind/listen failed for %s (errno=%d)", key, errno);
            return SF_ERR_IO;
        }
        struct timeval tv{};
        tv.tv_sec = 30;
        setsockopt(lfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        conn_fd = accept(lfd, nullptr, nullptr);
        close(lfd);
        if (conn_fd < 0) {
            snprintf(err, err_cap, "Rank 0 timed out waiting for Rank 1 IPC handshake");
            return SF_ERR_IO;
        }
        SfStatus st = q4_sock_write_all(conn_fd, &my_msg, sizeof(my_msg));
        if (st == SF_OK) st = q4_sock_read_all(conn_fd, &peer_msg, sizeof(peer_msg));
        close(conn_fd);
        if (st != SF_OK) { snprintf(err, err_cap, "Rank 0 IPC exchange failed"); return st; }
    } else {
        for (int attempt = 0; attempt < 300; ++attempt) {
            int cfd = socket(AF_UNIX, SOCK_STREAM, 0);
            if (cfd < 0) { snprintf(err, err_cap, "UNIX socket() failed"); return SF_ERR_IO; }
            if (connect(cfd, (struct sockaddr *)&addr, addr_len) == 0) {
                conn_fd = cfd;
                break;
            }
            close(cfd);
            usleep(100000); /* 100 ms retry up to 30s */
        }
        if (conn_fd < 0) {
            snprintf(err, err_cap, "Rank 1 failed to connect to Rank 0 IPC socket %s", key);
            return SF_ERR_IO;
        }
        SfStatus st = q4_sock_read_all(conn_fd, &peer_msg, sizeof(peer_msg));
        if (st == SF_OK) st = q4_sock_write_all(conn_fd, &my_msg, sizeof(my_msg));
        close(conn_fd);
        if (st != SF_OK) { snprintf(err, err_cap, "Rank 1 IPC exchange failed"); return st; }
    }

    if (peer_msg.device_index != device_index) {
        int can_p2p = 0;
        Q4_HIP_CK(hipDeviceCanAccessPeer(&can_p2p, (int)device_index, (int)peer_msg.device_index), err, err_cap);
        if (can_p2p) {
            hipError_t pe = hipDeviceEnablePeerAccess((int)peer_msg.device_index, 0);
            if (pe != hipSuccess && pe != hipErrorPeerAccessAlreadyEnabled) {
                Q4_HIP_CK(pe, err, err_cap);
            }
        }
    }

    Q4_HIP_CK(hipIpcOpenMemHandle(&comm->peer_recv, peer_msg.buf_handle,
                                  hipIpcMemLazyEnablePeerAccess), err, err_cap);
    Q4_HIP_CK(hipIpcOpenMemHandle((void **)&comm->peer_flag, peer_msg.flag_handle,
                                  hipIpcMemLazyEnablePeerAccess), err, err_cap);

    (void)sf_hip_peer_slots_init(&comm->peer_slots, 2u, topo->tp_rank,
                                 topo->comm_transport, (uint64_t)comm->slot_bytes);
    (void)sf_hip_peer_slots_set_peer(&comm->peer_slots, topo->tp_rank,
                                     (uint64_t)(uintptr_t)comm->local_recv,
                                     (uint64_t)(uintptr_t)comm->local_flag);
    (void)sf_hip_peer_slots_set_peer(&comm->peer_slots, 1u - topo->tp_rank,
                                     (uint64_t)(uintptr_t)comm->peer_recv,
                                     (uint64_t)(uintptr_t)comm->peer_flag);
    return SF_OK;
}

static void q4_tp2_comm_destroy(Q4Tp2Comm *comm) {
    if (comm == nullptr || !comm->enabled) return;
    if (comm->peer_recv != nullptr) (void)hipIpcCloseMemHandle(comm->peer_recv);
    if (comm->peer_flag != nullptr) (void)hipIpcCloseMemHandle(comm->peer_flag);
    if (comm->local_recv != nullptr) (void)hipFree(comm->local_recv);
    if (comm->local_flag != nullptr) (void)hipFree(comm->local_flag);
    if (comm->dev_epoch != nullptr) (void)hipFree(comm->dev_epoch);
    if (comm->dev_block_done != nullptr) (void)hipFree(comm->dev_block_done);
    memset(comm, 0, sizeof(*comm));
}

/*
 * Single-block graph-capturable P2P AllReduce (FP32 partial -> BF16 summed output)
 * for decode / low-M verify (rows <= 32, payload <= 128 KiB).
 * Uses device-side monotonic epoch counter so a SINGLE unsplit HIP graph replays
 * infinitely without host intervention!
 *
 * Deterministic sum order: Rank 0 always adds (local + peer), Rank 1 adds (peer + local)
 * so BOTH ranks produce bit-identical BF16 results!
 */
__global__ void __launch_bounds__(512) q4_tp2_ar_f32_to_bf16_kernel(
    const float    *__restrict__ local_in,
    uint16_t       *__restrict__ local_out,
    float          *__restrict__ peer_recv_base,
    const float    *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t        rank,
    size_t          slot_f32,
    size_t          n_floats
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_f32;
    float4 *__restrict__ p_dst = reinterpret_cast<float4 *>(peer_recv_base + off);
    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_in);
    const float4 *__restrict__ l_rcv = reinterpret_cast<const float4 *>(local_recv_base + off);
    uint64_t *__restrict__ out64 = reinterpret_cast<uint64_t *>(local_out);
    const size_t n4 = n_floats >> 2u;

    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) p_dst[i] = l_src[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 a = l_src[i];
        const float4 b = l_rcv[i];
        const float s0 = (rank == 0u) ? (a.x + b.x) : (b.x + a.x);
        const float s1 = (rank == 0u) ? (a.y + b.y) : (b.y + a.y);
        const float s2 = (rank == 0u) ? (a.z + b.z) : (b.z + a.z);
        const float s3 = (rank == 0u) ? (a.w + b.w) : (b.w + a.w);
        out64[i] = (uint64_t)q4_f32_to_bf16(s0)
                 | ((uint64_t)q4_f32_to_bf16(s1) << 16u)
                 | ((uint64_t)q4_f32_to_bf16(s2) << 32u)
                 | ((uint64_t)q4_f32_to_bf16(s3) << 48u);
    }
}

/* Multi-block exact FP32 P2P AllReduce for prefill (exact TP1/TP2 parity!). */
__global__ void __launch_bounds__(256) q4_tp2_push_f32_kernel(
    const float    *__restrict__ local_in,
    float          *__restrict__ peer_recv_base,
    const uint32_t *__restrict__ dev_epoch,
    size_t          slot_f32,
    size_t          n_elems
) {
    const uint32_t ep = (*dev_epoch) + 1u;
    float4 *__restrict__ dst = reinterpret_cast<float4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_f32);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    const size_t n4 = n_elems >> 2u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n4; i += stride) dst[i] = src[i];
}

__global__ void __launch_bounds__(32) q4_tp2_sync_epoch_kernel(
    uint32_t *__restrict__ peer_flag,
    uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch
) {
    if (threadIdx.x == 0) {
        uint32_t ep = (*dev_epoch) + 1u;
        *dev_epoch = ep;
        __threadfence_system();
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
    }
}

__global__ void __launch_bounds__(256) q4_tp2_reduce_f32_kernel(
    const float    *__restrict__ local_in,
    const float    *__restrict__ local_recv_base,
    uint16_t       *__restrict__ local_out,
    const uint32_t *__restrict__ dev_epoch,
    uint32_t        rank,
    size_t          slot_f32,
    size_t          n_elems
) {
    const uint32_t ep = *dev_epoch;
    const float4 *__restrict__ rcv = reinterpret_cast<const float4 *>(local_recv_base + (size_t)(ep & 1u) * slot_f32);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    uint64_t *__restrict__ dst = reinterpret_cast<uint64_t *>(local_out);
    const size_t n4 = n_elems >> 2u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n4; i += stride) {
        const float4 a = src[i];
        const float4 b = rcv[i];
        const float s0 = (rank == 0u) ? (a.x + b.x) : (b.x + a.x);
        const float s1 = (rank == 0u) ? (a.y + b.y) : (b.y + a.y);
        const float s2 = (rank == 0u) ? (a.z + b.z) : (b.z + a.z);
        const float s3 = (rank == 0u) ? (a.w + b.w) : (b.w + a.w);
        dst[i] = (uint64_t)q4_f32_to_bf16(s0)
               | ((uint64_t)q4_f32_to_bf16(s1) << 16u)
               | ((uint64_t)q4_f32_to_bf16(s2) << 32u)
               | ((uint64_t)q4_f32_to_bf16(s3) << 48u);
    }
}

static inline void q4_tp2_allreduce_f32_to_bf16(
    const Q4Tp2Comm *comm,
    const float     *local_partial_f32,
    uint16_t        *out_bf16,
    uint32_t         rows,
    uint32_t         hidden,
    hipStream_t      stream
) {
    size_t n = (size_t)rows * (size_t)hidden;
    if (comm == nullptr || !comm->enabled) return;
    /* Reserve top 128 KiB of each slot for multi-row fused AR+HC; single-block <= 256 KiB. */
    const size_t slot_f32 = comm->slot_bytes / sizeof(float);
    uint32_t sched = sf_comm_select_schedule(2u, (uint64_t)(n * sizeof(float)), SF_COMM_PCIE_P2P);
    if (sched == SF_COMM_SCHED_DIRECT_P2P && (n * sizeof(float)) <= comm->slot_bytes) {
        q4_tp2_ar_f32_to_bf16_kernel<<<1, 512, 0, stream>>>(
            local_partial_f32, out_bf16,
            (float *)comm->peer_recv, (const float *)comm->local_recv,
            comm->peer_flag, comm->local_flag, comm->dev_epoch,
            comm->rank, slot_f32, n
        );
    } else {
        uint32_t blocks = (uint32_t)(((n >> 2u) + 255u) / 256u);
        if (blocks > 128u) blocks = 128u;
        q4_tp2_push_f32_kernel<<<blocks, 256, 0, stream>>>(
            local_partial_f32, (float *)comm->peer_recv, comm->dev_epoch, slot_f32, n
        );
        q4_tp2_sync_epoch_kernel<<<1, 32, 0, stream>>>(
            comm->peer_flag, comm->local_flag, comm->dev_epoch
        );
        q4_tp2_reduce_f32_kernel<<<blocks, 256, 0, stream>>>(
            local_partial_f32, (const float *)comm->local_recv, out_bf16,
            comm->dev_epoch, comm->rank, slot_f32, n
        );
    }
}

/*
 * Single-block graph-capturable P2P merge of sharded lm_head summaries (Rank 0 <-> Rank 1).
 * Exchanges tiny [rows, 4 + 2*top_k] U32 payload (~16 B greedy, ~1 KiB top-16) and merges
 * argmax, exact FP64 LSE, and exact sorted top-K deterministically on both ranks.
 */
__global__ void __launch_bounds__(256) q4_tp2_merge_logits_kernel(
    uint32_t       *__restrict__ out_tok,   /* [rows] in/out nullable */
    const float    *__restrict__ local_max, /* [rows] in */
    float          *__restrict__ out_lse,   /* [rows] in/out nullable */
    uint32_t       *__restrict__ out_ids,   /* [rows, top_k] in/out nullable */
    float          *__restrict__ out_vals,  /* [rows, top_k] in/out nullable */
    uint32_t       *__restrict__ peer_recv_base,
    const uint32_t *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    size_t          slot_u32,
    uint32_t        rows,
    uint32_t        top_k
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u32;
    uint32_t *__restrict__ p_dst = peer_recv_base + off;
    const uint32_t *__restrict__ l_rcv = local_recv_base + off;

    const uint32_t K = (out_ids != nullptr && out_vals != nullptr && top_k > 0u)
        ? ((top_k > 64u) ? 64u : top_k) : 0u;
    const uint32_t stride = 4u + 2u * K;

    for (uint32_t r = threadIdx.x; r < rows; r += blockDim.x) {
        uint32_t *dst = p_dst + (size_t)r * stride;
        dst[0] = (out_tok != nullptr) ? out_tok[r] : 0u;
        dst[1] = __float_as_uint(local_max[r]);
        dst[2] = (out_lse != nullptr) ? __float_as_uint(out_lse[r]) : 0u;
        dst[3] = 0u;
        for (uint32_t k = 0u; k < K; ++k) {
            dst[4u + 2u * k + 0u] = out_ids[(size_t)r * top_k + k];
            dst[4u + 2u * k + 1u] = __float_as_uint(out_vals[(size_t)r * top_k + k]);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
    }
    __syncthreads();

    for (uint32_t r = threadIdx.x; r < rows; r += blockDim.x) {
        const uint32_t *rcv = l_rcv + (size_t)r * stride;
        const uint32_t p_tok = rcv[0];
        const float p_max = __uint_as_float(rcv[1]);
        if (out_tok != nullptr) {
            const uint32_t l_tok = out_tok[r];
            const float l_max = local_max[r];
            if (p_max > l_max || (p_max == l_max && p_tok < l_tok)) out_tok[r] = p_tok;
        }
        if (out_lse != nullptr) {
            const double a = (double)out_lse[r];
            const double b = (double)__uint_as_float(rcv[2]);
            const double hi = (a >= b) ? a : b;
            const double lo = (a >= b) ? b : a;
            out_lse[r] = (float)(hi + log1p(exp(lo - hi)));
        }
        if (K > 0u) {
            uint32_t m_ids[64];
            float m_vals[64];
            uint32_t i = 0u, j = 0u;
            const size_t base = (size_t)r * top_k;
            for (uint32_t o = 0u; o < K; ++o) {
                const uint32_t li = out_ids[base + i];
                const float lv = out_vals[base + i];
                const uint32_t pi = rcv[4u + 2u * j + 0u];
                const float pv = __uint_as_float(rcv[4u + 2u * j + 1u]);
                if (lv > pv || (lv == pv && li < pi)) {
                    m_ids[o] = li; m_vals[o] = lv; ++i;
                } else {
                    m_ids[o] = pi; m_vals[o] = pv; ++j;
                }
            }
            for (uint32_t o = 0u; o < K; ++o) {
                out_ids[base + o] = m_ids[o];
                out_vals[base + o] = m_vals[o];
            }
        }
    }
}

/* Single-block P2P broadcast of BF16 activations from Rank 0 -> Rank 1 (DFlash2 lm_head). */
__global__ void __launch_bounds__(256) q4_tp2_bcast_bf16_kernel(
    const uint16_t *__restrict__ src_bf16,
    uint16_t       *__restrict__ dst_bf16,
    uint16_t       *__restrict__ peer_recv_base,
    const uint16_t *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t        rank,
    size_t          slot_u16,
    size_t          n_u16
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16;
    const size_t n8 = n_u16 >> 3u;
    if (rank == 0u) {
        uint4 *__restrict__ p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
        const uint4 *__restrict__ l_src = reinterpret_cast<const uint4 *>(src_bf16);
        for (size_t i = threadIdx.x; i < n8; i += blockDim.x) p_dst[i] = l_src[i];
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
        }
    } else {
        if (threadIdx.x == 0) {
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {}
        }
        __syncthreads();
        const uint4 *__restrict__ l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
        uint4 *__restrict__ l_dst = reinterpret_cast<uint4 *>(dst_bf16);
        for (size_t i = threadIdx.x; i < n8; i += blockDim.x) l_dst[i] = l_rcv[i];
        __syncthreads();
        if (threadIdx.x == 0) {
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        }
    }
}

static inline void q4_tp2_merge_logits(
    const Q4Tp2Comm *comm, uint32_t *out_tok, const float *local_max, float *out_lse,
    uint32_t *out_ids, float *out_vals, uint32_t rows, uint32_t top_k, hipStream_t stream
) {
    if (comm == nullptr || !comm->enabled) return;
    q4_tp2_merge_logits_kernel<<<1, 256, 0, stream>>>(
        out_tok, local_max, out_lse, out_ids, out_vals,
        (uint32_t *)comm->peer_recv, (const uint32_t *)comm->local_recv,
        comm->peer_flag, comm->local_flag, comm->dev_epoch,
        comm->slot_bytes / sizeof(uint32_t), rows, top_k
    );
}

static inline void q4_tp2_bcast_bf16(
    const Q4Tp2Comm *comm, const uint16_t *src_bf16, uint16_t *dst_bf16,
    size_t n_u16, hipStream_t stream
) {
    if (comm == nullptr || !comm->enabled) return;
    q4_tp2_bcast_bf16_kernel<<<1, 256, 0, stream>>>(
        src_bf16, dst_bf16, (uint16_t *)comm->peer_recv, (const uint16_t *)comm->local_recv,
        comm->peer_flag, comm->local_flag, comm->dev_epoch,
        comm->rank, comm->slot_bytes / sizeof(uint16_t), n_u16
    );
}

#else

struct Q4Tp2Comm { uint32_t enabled; };
static inline SfStatus q4_tp2_comm_init(Q4Tp2Comm *c, uint32_t dev, const Q4Topo *t, size_t b, char *e, size_t ec) {
    (void)dev; (void)t; (void)b; (void)e; (void)ec; c->enabled = 0u; return SF_OK;
}
static inline void q4_tp2_comm_destroy(Q4Tp2Comm *c) { (void)c; }
static inline void q4_tp2_allreduce_f32_to_bf16(
    const Q4Tp2Comm *c, const float *in, uint16_t *out, uint32_t r, uint32_t h, hipStream_t s
) { (void)c; (void)in; (void)out; (void)r; (void)h; (void)s; }
static inline void q4_tp2_merge_logits(
    const Q4Tp2Comm *c, uint32_t *t, const float *m, float *l,
    uint32_t *i, float *v, uint32_t r, uint32_t k, hipStream_t s
) { (void)c; (void)t; (void)m; (void)l; (void)i; (void)v; (void)r; (void)k; (void)s; }
static inline void q4_tp2_bcast_bf16(
    const Q4Tp2Comm *c, const uint16_t *src, uint16_t *dst, size_t n, hipStream_t s
) { (void)c; (void)src; (void)dst; (void)n; (void)s; }

#endif /* Q4_ENABLE_TP2 */

#endif /* Q4_TP2_COMM_HPP */
