/*
 * q4_tp2_df_r1hi.hpp — Load-time P2P mirror of Rank 0's active-vocab upper half [384..768)
 * plus Rank 1's 3 tail blocks [967..970) onto Rank 1 for 50/50 load-balanced DFlash2 shortlist.
 */
#ifndef Q4_TP2_DF_R1HI_HPP
#define Q4_TP2_DF_R1HI_HPP

#include "q4_tp2_p4_state.hpp"
#include "q4_w10_api.hpp"

#ifdef Q4_ENABLE_TP2
namespace {

__global__ void __launch_bounds__(256)
q4_tp2_df_copy2d_u4_k(
    const uint4 *__restrict__ src, uint4 *__restrict__ dst,
    uint32_t rows, uint32_t copy_u4, uint32_t src_stride_u4, uint32_t src_col0_u4,
    uint32_t dst_stride_u4, uint32_t dst_col0_u4
) {
    const size_t total = (size_t)rows * copy_u4;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = tid; idx < total; idx += step) {
        const uint32_t r = (uint32_t)(idx / copy_u4);
        const uint32_t c = (uint32_t)(idx % copy_u4);
        dst[(size_t)r * dst_stride_u4 + dst_col0_u4 + c] =
            src[(size_t)r * src_stride_u4 + src_col0_u4 + c];
    }
}

__global__ void __launch_bounds__(32)
q4_tp2_df_p2p_signal_k(uint32_t *__restrict__ peer_flag, uint32_t ep) {
    if (threadIdx.x == 0u) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(peer_flag + 100u, ep, __ATOMIC_RELEASE);
    }
}

__global__ void __launch_bounds__(32)
q4_tp2_df_p2p_wait_k(const uint32_t *__restrict__ local_flag, uint32_t ep) {
    if (threadIdx.x == 0u) {
        while (__atomic_load_n(local_flag + 100u, __ATOMIC_RELAXED) < ep) __builtin_amdgcn_s_sleep(1);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
    }
}

} /* anonymous namespace */

extern "C" int q4_tp2_df_build_r1_hi(
    const Q4W10HeadScreen *h, Q4Tp2DfR1Hi *out,
    void *peer_recv, const void *local_recv, uint32_t *peer_flag, const uint32_t *local_flag,
    size_t slot_bytes, uint32_t rank, size_t *vram_bytes, hipStream_t stream
) {
    if (h == nullptr || !h->ready || out == nullptr || peer_recv == nullptr || local_recv == nullptr) return 0;
    if (h->N != 124160u || h->K != 2048u || h->halves != 16u || slot_bytes < (28u * 1024u * 1024u)) return 0;

    constexpr uint32_t kNHi = 49152u;     /* 384 blocks */
    constexpr uint32_t kNR1 = 49536u;     /* 384 + 3 tail blocks */
    constexpr uint32_t kSrcRowU4 = 124160u;
    constexpr uint32_t kHiRowU4  = 49152u;
    constexpr uint32_t kR1RowU4  = 49536u;

    const size_t c2b_bytes = (size_t)32u * kNHi * 16u;           /* 25,165,824 B */
    const size_t s2b_bytes = (size_t)16u * kNHi * 2u;            /* 1,572,864 B  */
    const size_t tr_bytes  = (size_t)128u * kR1RowU4 * 16u;      /* 101,449,728 B */
    const size_t svh_bytes = (size_t)kNR1 * 2u;                  /* 99,072 B     */

    if (rank == 1u) {
        if (hipMalloc(&out->codes2b, c2b_bytes) != hipSuccess
            || hipMalloc(&out->scales2b, s2b_bytes) != hipSuccess
            || hipMalloc(&out->trellis, tr_bytes) != hipSuccess
            || hipMalloc(&out->svh, svh_bytes) != hipSuccess) {
            if (out->codes2b)  (void)hipFree(out->codes2b);
            if (out->scales2b) (void)hipFree(out->scales2b);
            if (out->trellis)  (void)hipFree(out->trellis);
            if (out->svh)      (void)hipFree(out->svh);
            memset(out, 0, sizeof(*out));
            return 0;
        }
        if (vram_bytes != nullptr) *vram_bytes += c2b_bytes + s2b_bytes + tr_bytes + svh_bytes;
    }

    auto launch_copy = [&](const void *src, void *dst, uint32_t rows, uint32_t copy_u4,
                           uint32_t s_str, uint32_t s_c0, uint32_t d_str, uint32_t d_c0) {
        uint32_t blks = (uint32_t)(((size_t)rows * copy_u4 + 255u) / 256u);
        if (blks > 256u) blks = 256u;
        q4_tp2_df_copy2d_u4_k<<<blks, 256u, 0, stream>>>(
            static_cast<const uint4 *>(src), static_cast<uint4 *>(dst),
            rows, copy_u4, s_str, s_c0, d_str, d_c0);
    };

    /* Chunk 0 (ep=1): codes2b + scales2b + svh[49152..98304) in one 25.6 MiB P2P transfer. */
    uint8_t *p0 = static_cast<uint8_t *>(peer_recv);
    const uint8_t *l0 = static_cast<const uint8_t *>(local_recv);
    if (rank == 0u) {
        launch_copy(h->codes2b, p0, 32u, kHiRowU4, kSrcRowU4, kHiRowU4, kHiRowU4, 0u);
        launch_copy(h->scales2b, p0 + c2b_bytes, 16u, kNHi >> 3u, h->N >> 3u, kNHi >> 3u, kNHi >> 3u, 0u);
        launch_copy(h->svh, p0 + c2b_bytes + s2b_bytes, 1u, kNHi >> 3u, h->N >> 3u, kNHi >> 3u, kNHi >> 3u, 0u);
        q4_tp2_df_p2p_signal_k<<<1u, 32u, 0, stream>>>(peer_flag, 1u);
        q4_tp2_df_p2p_wait_k<<<1u, 32u, 0, stream>>>(local_flag, 1u);
    } else {
        q4_tp2_df_p2p_wait_k<<<1u, 32u, 0, stream>>>(local_flag, 1u);
        launch_copy(l0, out->codes2b, 32u, kHiRowU4, kHiRowU4, 0u, kHiRowU4, 0u);
        launch_copy(l0 + c2b_bytes, out->scales2b, 16u, kNHi >> 3u, kNHi >> 3u, 0u, kNHi >> 3u, 0u);
        launch_copy(l0 + c2b_bytes + s2b_bytes, out->svh, 1u, kNHi >> 3u, kNHi >> 3u, 0u, kNR1 >> 3u, 0u);
        q4_tp2_df_p2p_signal_k<<<1u, 32u, 0, stream>>>(peer_flag, 1u);
    }

    /* Chunks 1..4 (ep=2..5): trellis [128 k-tiles, 384 blocks] in 4 x 24 MiB P2P transfers. */
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t ep = 2u + c;
        const uint32_t kt0 = c * 32u;
        uint8_t *p_sl = static_cast<uint8_t *>(peer_recv) + (size_t)(ep & 1u) * slot_bytes;
        const uint8_t *l_sl = static_cast<const uint8_t *>(local_recv) + (size_t)(ep & 1u) * slot_bytes;
        if (rank == 0u) {
            const uint4 *src_kt = static_cast<const uint4 *>(h->trellis) + (size_t)kt0 * kSrcRowU4;
            launch_copy(src_kt, p_sl, 32u, kHiRowU4, kSrcRowU4, kHiRowU4, kHiRowU4, 0u);
            q4_tp2_df_p2p_signal_k<<<1u, 32u, 0, stream>>>(peer_flag, ep);
            q4_tp2_df_p2p_wait_k<<<1u, 32u, 0, stream>>>(local_flag, ep);
        } else {
            uint4 *dst_kt = static_cast<uint4 *>(out->trellis) + (size_t)kt0 * kR1RowU4;
            q4_tp2_df_p2p_wait_k<<<1u, 32u, 0, stream>>>(local_flag, ep);
            launch_copy(l_sl, dst_kt, 32u, kHiRowU4, kHiRowU4, 0u, kR1RowU4, 0u);
            q4_tp2_df_p2p_signal_k<<<1u, 32u, 0, stream>>>(peer_flag, ep);
        }
    }

    /* Append Rank 1's own 3 tail blocks [967..970) into blocks [384..387) of r1_hi.trellis & svh. */
    if (rank == 1u) {
        launch_copy(h->trellis, out->trellis, 128u, 384u, kSrcRowU4, 967u * 128u, kR1RowU4, kHiRowU4);
        launch_copy(h->svh, out->svh, 1u, 48u, h->N >> 3u, (967u * 128u) >> 3u, kNR1 >> 3u, kNHi >> 3u);
    }

    if (hipStreamSynchronize(stream) != hipSuccess) return 0;
    out->ready = 1u;
    return 1;
}
#endif /* Q4_ENABLE_TP2 */

#endif /* Q4_TP2_DF_R1HI_HPP */
