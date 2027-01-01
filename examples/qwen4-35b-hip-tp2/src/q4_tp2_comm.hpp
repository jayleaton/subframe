/*
 * q4_tp2_comm.hpp — Custom zero-RCCL HIP P2P IPC AllReduce, Broadcast, and Logits Merge
 * for 2x R9700 (gfx1201) TP=2 inside a SINGLE unsplit HIP graph.
 *
 * Uses coherent finegrained peer receive buffers (25-28 GB/s/dir on PCIe Gen 5 x16),
 * uncached cache-line-strided arrival flags, and BF16 payloads to halve PCIe traffic.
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
    hipIpcMemHandle_t mixed_handle;
    uint32_t          rank;
    uint32_t          device_index;
};

struct Q4Tp2Comm {
    uint32_t           enabled;
    uint32_t           rank;
    uint32_t           world_size;
    size_t             slot_bytes;      /* bytes per ping-pong slot */
    size_t             mixed_slot_u16;  /* uint16_t elements per ping-pong d_mixed slot (2048*2048) */
    SfHipPeerSlotsDesc peer_slots;
    /* Coherent finegrained local receive buffer (2 ping-pong slots) and peer-mapped buffer */
    void              *local_recv;
    void              *peer_recv;
    uint16_t          *local_mixed;     /* 2 ping-pong finegrained d_mixed slots for zero-copy SP AG */
    uint16_t          *peer_mixed;      /* peer-mapped finegrained d_mixed slots */
    uint8_t           *ag_tmp;          /* fixed SP planar AG unpack scratch (7 MiB, half_M <= 4096) */
    uint32_t          *local_flag;      /* uncached cache-line-strided arrival flags (8 KiB) */
    uint32_t          *peer_flag;       /* peer's uncached arrival flags written by this rank */
    uint32_t          *dev_epoch;       /* device-side per-channel epoch counters (4 KiB) */
    uint32_t          *dev_block_done;  /* multi-block barrier counters (64 B = 16 u32) */
    int8_t            *hc_x_q;          /* 1-launch iu8 HC quantized x [64, 8192] */
    float             *hc_x_sc;         /* 1-launch iu8 HC per-128 scales [64, 64] */
    uint32_t          *gdn_qk_flags;    /* fused GDN QK/gnorm barrier flags [512] */
    float             *gdn_part_ss;     /* fused GDN partial sum-of-squares [8, 32, 8, 4] */
    hipStream_t        aux_stream;      /* 2-stream overlapped GDN WY prefill stream */
    hipEvent_t         wy_ready[2];     /* GDN WY conv+prep -> rec handoff events */
    hipEvent_t         wy_free[2];      /* GDN WY rec -> conv+prep reuse events */
    void              *step_host_8k;    /* pinned Q4Tp2StepHostBuf sized for 8192-row prefill */
    void              *tp2_graphs_256;  /* 256-entry TP=2 verify graph cache */
    void              *df_abs_graphs_64;/* 64-entry direct-indexed DFlash2 absorb graph cache */
    void              *p4_state; void (*p4_cleanup)(void *); /* Pass-4 W128 shared expert & coalesced IO */
};

static SfStatus q4_sock_write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t done = 0u; done < n; ) {
        ssize_t r = write(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return SF_ERR_IO; }
        if (r == 0) return SF_ERR_IO;
        done += (size_t)r;
    }
    return SF_OK;
}

static SfStatus q4_sock_read_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    for (size_t done = 0u; done < n; ) {
        ssize_t r = read(fd, p + done, n - done);
        if (r < 0) { if (errno == EINTR) continue; return SF_ERR_IO; }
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
    if (topo == NULL || topo->tp_size <= 1u) { comm->enabled = 0u; comm->world_size = 1u; return SF_OK; }
    if (topo->tp_size != 2u) {
        snprintf(err, err_cap, "q4_tp2_comm supports tp_size=2, got %u", topo->tp_size);
        return SF_ERR_UNSUPPORTED;
    }
    comm->enabled = 1u;
    comm->rank = topo->tp_rank;
    comm->world_size = 2u;
    size_t aligned = (max_payload_bytes + 4095u) & ~(size_t)4095u;
    if (aligned < (36u * 1024u * 1024u)) aligned = 36u * 1024u * 1024u;
    comm->slot_bytes = aligned;

    /* Coherent finegrained buffers give ~28 GB/s/dir PCIe Gen5 + L2-cacheable local reads. */
    comm->mixed_slot_u16 = (size_t)8192u * 2048u;
    Q4_HIP_CK(hipExtMallocWithFlags(&comm->local_recv, 2u * comm->slot_bytes,
                                    hipDeviceMallocFinegrained), err, err_cap);
    Q4_HIP_CK(hipExtMallocWithFlags((void **)&comm->local_mixed, 2u * comm->mixed_slot_u16 * sizeof(uint16_t),
                                    hipDeviceMallocFinegrained), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->ag_tmp, 7u * 1024u * 1024u), err, err_cap);
    Q4_HIP_CK(hipExtMallocWithFlags((void **)&comm->local_flag, 8192u,
                                    hipDeviceMallocUncached), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->local_flag, 0, 8192u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->dev_epoch, 4096u), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->dev_epoch, 0, 4096u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->dev_block_done, 64u), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->dev_block_done, 0, 64u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->hc_x_q, 64u * 8192u), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->hc_x_sc, 64u * 64u * sizeof(float)), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->gdn_qk_flags, 1024u * sizeof(uint32_t)), err, err_cap);
    Q4_HIP_CK(hipMemset(comm->gdn_qk_flags, 0, 1024u * sizeof(uint32_t)), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&comm->gdn_part_ss, 16u * 32u * 8u * 4u * sizeof(float)), err, err_cap);
    Q4_HIP_CK(hipStreamCreateWithFlags(&comm->aux_stream, hipStreamNonBlocking), err, err_cap);
    for (int i = 0; i < 2; ++i) {
        Q4_HIP_CK(hipEventCreateWithFlags(&comm->wy_ready[i], hipEventDisableTiming), err, err_cap);
        Q4_HIP_CK(hipEventCreateWithFlags(&comm->wy_free[i], hipEventDisableTiming), err, err_cap);
    }
    Q4_HIP_CK(hipDeviceSynchronize(), err, err_cap);

    Q4Tp2IpcMsg my_msg{}, peer_msg{};
    my_msg.rank = topo->tp_rank;
    my_msg.device_index = device_index;
    Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.buf_handle, comm->local_recv), err, err_cap);
    Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.flag_handle, comm->local_flag), err, err_cap);
    Q4_HIP_CK(hipIpcGetMemHandle(&my_msg.mixed_handle, comm->local_mixed), err, err_cap);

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
            usleep(100000);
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
    Q4_HIP_CK(hipIpcOpenMemHandle((void **)&comm->peer_mixed, peer_msg.mixed_handle,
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
    if (comm->peer_mixed != nullptr) (void)hipIpcCloseMemHandle(comm->peer_mixed);
    if (comm->peer_recv != nullptr) (void)hipIpcCloseMemHandle(comm->peer_recv);
    if (comm->peer_flag != nullptr) (void)hipIpcCloseMemHandle(comm->peer_flag);
    if (comm->local_mixed != nullptr) (void)hipFree(comm->local_mixed);
    if (comm->ag_tmp != nullptr) (void)hipFree(comm->ag_tmp);
    if (comm->local_recv != nullptr) (void)hipFree(comm->local_recv);
    if (comm->local_flag != nullptr) (void)hipFree(comm->local_flag);
    if (comm->dev_epoch != nullptr) (void)hipFree(comm->dev_epoch);
    if (comm->dev_block_done != nullptr) (void)hipFree(comm->dev_block_done);
    if (comm->hc_x_q != nullptr) (void)hipFree(comm->hc_x_q);
    if (comm->hc_x_sc != nullptr) (void)hipFree(comm->hc_x_sc);
    if (comm->gdn_qk_flags != nullptr) (void)hipFree(comm->gdn_qk_flags);
    if (comm->gdn_part_ss != nullptr) (void)hipFree(comm->gdn_part_ss);
    for (int i = 0; i < 2; ++i) {
        if (comm->wy_ready[i] != nullptr) (void)hipEventDestroy(comm->wy_ready[i]);
        if (comm->wy_free[i] != nullptr) (void)hipEventDestroy(comm->wy_free[i]);
    }
    if (comm->aux_stream != nullptr) (void)hipStreamDestroy(comm->aux_stream);
    if (comm->step_host_8k != nullptr) (void)hipHostFree(comm->step_host_8k);
    if (comm->p4_state != nullptr && comm->p4_cleanup != nullptr) comm->p4_cleanup(comm->p4_state);
    memset(comm, 0, sizeof(*comm));
}

static __device__ __forceinline__ uint4 q4_pack_f32x8_to_f16_u4(float4 a, float4 b) {
    const __half2 h0 = __floats2half2_rn(a.x, a.y);
    const __half2 h1 = __floats2half2_rn(a.z, a.w);
    const __half2 h2 = __floats2half2_rn(b.x, b.y);
    const __half2 h3 = __floats2half2_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<const uint32_t *>(&h0),
                      *reinterpret_cast<const uint32_t *>(&h1),
                      *reinterpret_cast<const uint32_t *>(&h2),
                      *reinterpret_cast<const uint32_t *>(&h3));
}

static __device__ __forceinline__ uint4 q4_pack_f32x8_to_bf16_u4(float4 a, float4 b) {
    uint32_t w0 = (uint32_t)q4_f32_to_bf16(a.x) | ((uint32_t)q4_f32_to_bf16(a.y) << 16u);
    uint32_t w1 = (uint32_t)q4_f32_to_bf16(a.z) | ((uint32_t)q4_f32_to_bf16(a.w) << 16u);
    uint32_t w2 = (uint32_t)q4_f32_to_bf16(b.x) | ((uint32_t)q4_f32_to_bf16(b.y) << 16u);
    uint32_t w3 = (uint32_t)q4_f32_to_bf16(b.z) | ((uint32_t)q4_f32_to_bf16(b.w) << 16u);
    return make_uint4(w0, w1, w2, w3);
}

static __device__ __forceinline__ void q4_unpack_f16_u4(uint4 u, float (&v)[8]) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    v[4] = f2.x; v[5] = f2.y; v[6] = f3.x; v[7] = f3.y;
}

/* Single-block graph-capturable FP16-wire P2P AllReduce (FP32 partial -> FP16 P2P -> BF16 out). */
__global__ void __launch_bounds__(512) q4_tp2_ar_f32_to_bf16_kernel(
    const float    *__restrict__ local_in,
    uint16_t       *__restrict__ local_out,
    uint16_t       *__restrict__ peer_recv_base,
    const uint16_t *__restrict__ local_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t        rank,
    size_t          slot_u16,
    size_t          n_elems
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16;
    uint4 *__restrict__ p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
    const float4 *__restrict__ l_src = reinterpret_cast<const float4 *>(local_in);
    const uint4 *__restrict__ l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
    uint4 *__restrict__ out16 = reinterpret_cast<uint4 *>(local_out);
    const size_t n8 = n_elems >> 3u;

    for (size_t i = threadIdx.x; i < n8; i += blockDim.x) {
        p_dst[i] = q4_pack_f32x8_to_f16_u4(l_src[2u * i], l_src[2u * i + 1u]);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < n8; i += blockDim.x) {
        float lv[8], pv[8];
        q4_unpack_f16_u4(q4_pack_f32x8_to_f16_u4(l_src[2u * i], l_src[2u * i + 1u]), lv);
        q4_unpack_f16_u4(l_rcv[i], pv);
        float4 s0, s1;
        if (rank == 0u) {
            s0 = make_float4(lv[0] + pv[0], lv[1] + pv[1], lv[2] + pv[2], lv[3] + pv[3]);
            s1 = make_float4(lv[4] + pv[4], lv[5] + pv[5], lv[6] + pv[6], lv[7] + pv[7]);
        } else {
            s0 = make_float4(pv[0] + lv[0], pv[1] + lv[1], pv[2] + lv[2], pv[3] + lv[3]);
            s1 = make_float4(pv[4] + lv[4], pv[5] + lv[5], pv[6] + lv[6], pv[7] + lv[7]);
        }
        out16[i] = q4_pack_f32x8_to_bf16_u4(s0, s1);
    }
}

/* Multi-block FP16-wire P2P push/sync/reduce (10-bit mantissa, halves PCIe bytes). */
__global__ void __launch_bounds__(256) q4_tp2_push_bf16_kernel(
    const float    *__restrict__ local_in,
    uint16_t       *__restrict__ peer_recv_base,
    const uint32_t *__restrict__ dev_epoch,
    size_t          slot_u16,
    size_t          n_elems
) {
    const uint32_t ep = (*dev_epoch) + 1u;
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    const size_t n8 = n_elems >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) {
        dst[i] = q4_pack_f32x8_to_f16_u4(src[2u * i], src[2u * i + 1u]);
    }
}

__global__ void __launch_bounds__(32) q4_tp2_sync_epoch_kernel(
    uint32_t *__restrict__ peer_flag,
    uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch
) {
    if (threadIdx.x == 0) {
        uint32_t ep = (*dev_epoch) + 1u;
        *dev_epoch = ep;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
}

__global__ void __launch_bounds__(256) q4_tp2_reduce_bf16_kernel(
    const float    *__restrict__ local_in,
    const uint16_t *__restrict__ local_recv_base,
    uint16_t       *__restrict__ local_out,
    const uint32_t *__restrict__ dev_epoch,
    uint32_t        rank,
    size_t          slot_u16,
    size_t          n_elems
) {
    const uint32_t ep = *dev_epoch;
    const uint4 *__restrict__ rcv = reinterpret_cast<const uint4 *>(local_recv_base + (size_t)(ep & 1u) * slot_u16);
    const float4 *__restrict__ src = reinterpret_cast<const float4 *>(local_in);
    uint4 *__restrict__ dst = reinterpret_cast<uint4 *>(local_out);
    const size_t n8 = n_elems >> 3u;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) {
        float lv[8], pv[8];
        q4_unpack_f16_u4(q4_pack_f32x8_to_f16_u4(src[2u * i], src[2u * i + 1u]), lv);
        q4_unpack_f16_u4(rcv[i], pv);
        float4 s0, s1;
        if (rank == 0u) {
            s0 = make_float4(lv[0] + pv[0], lv[1] + pv[1], lv[2] + pv[2], lv[3] + pv[3]);
            s1 = make_float4(lv[4] + pv[4], lv[5] + pv[5], lv[6] + pv[6], lv[7] + pv[7]);
        } else {
            s0 = make_float4(pv[0] + lv[0], pv[1] + lv[1], pv[2] + lv[2], pv[3] + lv[3]);
            s1 = make_float4(pv[4] + lv[4], pv[5] + lv[5], pv[6] + lv[6], pv[7] + lv[7]);
        }
        dst[i] = q4_pack_f32x8_to_bf16_u4(s0, s1);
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
    const size_t slot_u16 = comm->slot_bytes / sizeof(uint16_t);
    const size_t usable_bytes = comm->slot_bytes - (1024u * 1024u);
    uint32_t sched = sf_comm_select_schedule(2u, (uint64_t)(n * sizeof(uint16_t)), SF_COMM_PCIE_P2P);
    if (sched == SF_COMM_SCHED_DIRECT_P2P && (n * sizeof(uint16_t)) <= usable_bytes) {
        q4_tp2_ar_f32_to_bf16_kernel<<<1, 512, 0, stream>>>(
            local_partial_f32, out_bf16,
            (uint16_t *)comm->peer_recv, (const uint16_t *)comm->local_recv,
            comm->peer_flag, comm->local_flag, comm->dev_epoch,
            comm->rank, slot_u16, n
        );
    } else {
        uint32_t blocks = (uint32_t)(((n >> 3u) + 255u) / 256u);
        if (blocks > 64u) blocks = 64u;
        q4_tp2_push_bf16_kernel<<<blocks, 256, 0, stream>>>(
            local_partial_f32, (uint16_t *)comm->peer_recv, comm->dev_epoch, slot_u16, n
        );
        q4_tp2_sync_epoch_kernel<<<1, 32, 0, stream>>>(
            comm->peer_flag, comm->local_flag, comm->dev_epoch
        );
        q4_tp2_reduce_bf16_kernel<<<blocks, 256, 0, stream>>>(
            local_partial_f32, (const uint16_t *)comm->local_recv, out_bf16,
            comm->dev_epoch, comm->rank, slot_u16, n
        );
    }
}

/* Single-block graph-capturable P2P merge of sharded lm_head summaries (Rank 0 <-> Rank 1). */
__global__ void __launch_bounds__(256) q4_tp2_merge_logits_kernel(
    uint32_t *__restrict__ out_tok, const float *__restrict__ local_max, float *__restrict__ out_lse,
    uint32_t *__restrict__ out_ids, float *__restrict__ out_vals,
    uint32_t *__restrict__ peer_recv_base, const uint32_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag, uint32_t *__restrict__ dev_epoch,
    size_t slot_u32, uint32_t rows, uint32_t top_k, const uint32_t *__restrict__ d_top_k, uint32_t in_stride,
    uint32_t *__restrict__ dst_tok = nullptr, float *__restrict__ dst_lse = nullptr,
    uint32_t *__restrict__ dst_ids = nullptr, float *__restrict__ dst_vals = nullptr
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) { s_ep = (*dev_epoch) + 1u; *dev_epoch = s_ep; }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u32;
    uint32_t *__restrict__ p_dst = peer_recv_base + off;
    const uint32_t *__restrict__ l_rcv = local_recv_base + off;

    const uint32_t eff_k = (d_top_k != nullptr) ? *d_top_k : top_k;
    const uint32_t K = (out_ids != nullptr && out_vals != nullptr && eff_k > 0u)
        ? ((eff_k > 64u) ? 64u : eff_k) : 0u;
    const uint32_t rd_s = (in_stride > 0u) ? in_stride : eff_k;
    const uint32_t stride = 4u + 2u * K;

    __shared__ uint32_t s_ids[64][64];
    __shared__ float s_vals[64][64];
    for (uint32_t idx = threadIdx.x; idx < rows * (2u + K); idx += blockDim.x) {
        const uint32_t r = idx / (2u + K), w = idx % (2u + K);
        uint2 *dst2 = reinterpret_cast<uint2 *>(p_dst + (size_t)r * stride);
        if (w == 0u) dst2[0] = make_uint2((out_tok != nullptr) ? out_tok[r] : 0u, __float_as_uint(local_max[r]));
        else if (w == 1u) dst2[1] = make_uint2((out_lse != nullptr) ? __float_as_uint(out_lse[r]) : 0u, 0u);
        else {
            const uint32_t k = w - 2u;
            dst2[w] = make_uint2(out_ids[(size_t)r * rd_s + k], __float_as_uint(out_vals[(size_t)r * rd_s + k]));
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
        while (__atomic_load_n(local_flag, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
    __syncthreads();

    for (uint32_t r0 = 0u; r0 < rows; r0 += 64u) {
        const uint32_t r = r0 + threadIdx.x;
        if (threadIdx.x < 64u && r < rows) {
            const uint32_t *rcv = l_rcv + (size_t)r * stride;
            const uint32_t p_tok = rcv[0];
            const float p_max = __uint_as_float(rcv[1]);
            if (out_tok != nullptr) {
                const uint32_t l_tok = out_tok[r];
                const float l_max = local_max[r];
                const bool pn = !(p_max == p_max), ln = !(l_max == l_max);
                const bool p_wins = (pn || ln) ? (pn && (!ln || p_tok < l_tok))
                                               : (p_max > l_max || (p_max == l_max && p_tok < l_tok));
                if (dst_tok != nullptr) dst_tok[r] = p_wins ? p_tok : l_tok;
                else if (p_wins) out_tok[r] = p_tok;
            }
            if (out_lse != nullptr && (d_top_k == nullptr || eff_k > 0u)) {
                const double a = (double)out_lse[r], b = (double)__uint_as_float(rcv[2]);
                const double hi = (a >= b) ? a : b, lo = (a >= b) ? b : a;
                ((dst_lse != nullptr) ? dst_lse : out_lse)[r] = (float)(hi + log1p(exp(lo - hi)));
            }
            if (K > 0u) {
                uint32_t i = 0u, j = 0u;
                const size_t rbase = (size_t)r * rd_s;
                for (uint32_t o = 0u; o < K; ++o) {
                    const uint32_t li = out_ids[rbase + i]; const float lv = out_vals[rbase + i];
                    const uint32_t pi = rcv[4u + 2u * j + 0u]; const float pv = __uint_as_float(rcv[4u + 2u * j + 1u]);
                    if (lv > pv || (lv == pv && li < pi)) { s_ids[threadIdx.x][o] = li; s_vals[threadIdx.x][o] = lv; ++i; }
                    else { s_ids[threadIdx.x][o] = pi; s_vals[threadIdx.x][o] = pv; ++j; }
                }
            }
        }
        if (K > 0u) {
            __syncthreads();
            if (threadIdx.x < 64u && r < rows) {
                const size_t wbase = (size_t)r * eff_k;
                uint32_t *w_ids = (dst_ids != nullptr) ? dst_ids : out_ids;
                float *w_vals = (dst_vals != nullptr) ? dst_vals : out_vals;
                for (uint32_t o = 0u; o < K; ++o) {
                    w_ids[wbase + o] = s_ids[threadIdx.x][o];
                    w_vals[wbase + o] = s_vals[threadIdx.x][o];
                }
            }
        }
        if (r0 + 64u < rows) __syncthreads();
    }
    if (dst_tok != nullptr || dst_lse != nullptr || dst_ids != nullptr || dst_vals != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) __atomic_thread_fence(__ATOMIC_RELEASE);
    }
}

/* One-way fire-and-forget P2P broadcast of BF16 activations (from src_rank to peer). */
__global__ void __launch_bounds__(256) q4_tp2_bcast_bf16_kernel(
    const uint16_t *__restrict__ src_bf16, uint16_t *__restrict__ dst_bf16,
    uint16_t *__restrict__ peer_recv_base, const uint16_t *__restrict__ local_recv_base,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ local_flag,
    uint32_t *__restrict__ dev_epoch, uint32_t rank, uint32_t src_rank, size_t slot_u16, size_t n_u16
) {
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0) { s_ep = (*dev_epoch) + 1u; *dev_epoch = s_ep; }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = (size_t)(ep & 1u) * slot_u16, n8 = n_u16 >> 3u;
    if (rank == src_rank) {
        uint4 *__restrict__ p_dst = reinterpret_cast<uint4 *>(peer_recv_base + off);
        uint4 *__restrict__ l_dst = (dst_bf16 != nullptr && dst_bf16 != src_bf16) ? reinterpret_cast<uint4 *>(dst_bf16) : nullptr;
        const uint4 *__restrict__ l_src = reinterpret_cast<const uint4 *>(src_bf16);
        for (size_t i = threadIdx.x; i < n8; i += blockDim.x) { const uint4 v = l_src[i]; p_dst[i] = v; if (l_dst) l_dst[i] = v; }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (threadIdx.x == 0) { __atomic_thread_fence(__ATOMIC_RELEASE); __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE); }
    } else {
        if (threadIdx.x == 0) {
            while (__atomic_load_n(local_flag, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
        }
        __syncthreads();
        const uint4 *__restrict__ l_rcv = reinterpret_cast<const uint4 *>(local_recv_base + off);
        uint4 *__restrict__ l_dst = reinterpret_cast<uint4 *>(dst_bf16);
        for (size_t i = threadIdx.x; i < n8; i += blockDim.x) l_dst[i] = l_rcv[i];
    }
}

static inline void q4_tp2_merge_logits(
    const Q4Tp2Comm *comm, uint32_t *out_tok, const float *local_max, float *out_lse,
    uint32_t *out_ids, float *out_vals, uint32_t rows, uint32_t top_k, hipStream_t stream,
    const uint32_t *d_top_k = nullptr, uint32_t in_stride = 0u,
    uint32_t *dst_tok = nullptr, float *dst_lse = nullptr, uint32_t *dst_ids = nullptr, float *dst_vals = nullptr
) {
    if (comm == nullptr || !comm->enabled) return;
    q4_tp2_merge_logits_kernel<<<1, 256, 0, stream>>>(
        out_tok, local_max, out_lse, out_ids, out_vals, (uint32_t *)comm->peer_recv, (const uint32_t *)comm->local_recv,
        comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->slot_bytes / sizeof(uint32_t), rows, top_k, d_top_k, in_stride,
        dst_tok, dst_lse, dst_ids, dst_vals);
}

static inline void q4_tp2_bcast_bf16(const Q4Tp2Comm *comm, const uint16_t *src_bf16, uint16_t *dst_bf16, size_t n_u16, hipStream_t stream, uint32_t src_rank = 0u) {
    if (comm == nullptr || !comm->enabled) return;
    q4_tp2_bcast_bf16_kernel<<<1, 256, 0, stream>>>(src_bf16, dst_bf16, (uint16_t *)comm->peer_recv, (const uint16_t *)comm->local_recv,
        comm->peer_flag, comm->local_flag, comm->dev_epoch, comm->rank, src_rank, comm->slot_bytes / sizeof(uint16_t), n_u16);
}

#else

struct Q4Tp2Comm { uint32_t enabled; uint32_t *gdn_qk_flags; float *gdn_part_ss; };
static inline SfStatus q4_tp2_comm_init(Q4Tp2Comm *c, uint32_t dev, const Q4Topo *t, size_t b, char *e, size_t ec) {
    (void)dev; (void)t; (void)b; (void)e; (void)ec; memset(c, 0, sizeof(*c)); return SF_OK;
}
static inline void q4_tp2_comm_destroy(Q4Tp2Comm *c) { (void)c; }
static inline void q4_tp2_allreduce_f32_to_bf16(
    const Q4Tp2Comm *c, const float *in, uint16_t *out, uint32_t r, uint32_t h, hipStream_t s
) { (void)c; (void)in; (void)out; (void)r; (void)h; (void)s; }
static inline void q4_tp2_merge_logits(
    const Q4Tp2Comm *c, uint32_t *t, const float *m, float *l, uint32_t *i, float *v, uint32_t r, uint32_t k,
    hipStream_t s, const uint32_t *dk = nullptr, uint32_t is = 0u, uint32_t *dt = nullptr, float *dl = nullptr,
    uint32_t *di = nullptr, float *dv = nullptr
) { (void)c; (void)t; (void)m; (void)l; (void)i; (void)v; (void)r; (void)k; (void)s; (void)dk; (void)is; (void)dt; (void)dl; (void)di; (void)dv; }
static inline void q4_tp2_bcast_bf16(
    const Q4Tp2Comm *c, const uint16_t *src, uint16_t *dst, size_t n, hipStream_t s, uint32_t sr = 0u
) { (void)c; (void)src; (void)dst; (void)n; (void)s; (void)sr; }

#endif /* Q4_ENABLE_TP2 */

#endif /* Q4_TP2_COMM_HPP */
