/*
 * q4_tp2_p4_state.hpp — Pass-4 TP=2 shared runtime state (W128 shared-expert clones +
 * coalesced M<=64 step I/O and DFlash2 output buffers for minimal PCIe hipMemcpyAsync).
 */
#ifndef Q4_TP2_P4_STATE_HPP
#define Q4_TP2_P4_STATE_HPP

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include "q4_slot_meta.h"

#ifdef Q4_ENABLE_TP2
struct Q4Tp2StepIn64 {
    uint32_t       tokens[64];
    uint32_t       pos[64];
    uint16_t      *rings[64];
    Q4SlotExecMeta slot_meta;
    uint32_t       req_top_k;
    uint32_t       snap_mask;
    uint16_t      *gdn_conv_snap[16];
    uint16_t      *ple_tail_snap[16];
    uint32_t       ple_epoch;
    uint32_t       actual_M;
    uint16_t       ple_emb[64u * 2048u];
};

struct Q4Tp2StepOut64 {
    uint32_t out_tokens[64];
    float    out_lse[64];
    uint32_t out_top_ids[64u * 64u];
    float    out_top_vals[64u * 64u];
};

struct Q4Tp2DfOut64 {
    uint32_t tokens[64];
    float    confs[64];
};

struct Q4Tp2DfR1Hi {
    void    *codes2b;  /* [32, 49152] u32x4 */
    void    *scales2b; /* [16, 49152] f16 */
    void    *trellis;  /* [128, 387, 512] u32 */
    void    *svh;      /* [49536] f16 */
    uint32_t ready;
};

struct Q4Tp2P4State {
    uint32_t        num_layers;
    uint32_t        pending_snap_mask;
    const void     *sh_w128[64][6]; /* [layer][g_w, g_sc, u_w, u_sc, d_w, d_sc] */
    Q4Tp2StepIn64  *d_in64;
    Q4Tp2StepIn64  *h_in64;
    Q4Tp2StepIn64  *d_in64_map;
    void           *d_prop_map;
    void           *d_abs_map;
    uint32_t        r0_abs_idle;
    Q4Tp2StepOut64 *d_out64;
    Q4Tp2StepOut64 *h_out64;
    Q4Tp2StepOut64 *d_out64_map;
    Q4Tp2DfOut64   *d_df_out;
    Q4Tp2DfOut64   *h_df_out;
    Q4Tp2DfOut64   *d_df_out_map;
    uint32_t       *h_ple_ready;
    uint32_t       *d_ple_ready;
    uint16_t       *h_ple_mapped;
    uint16_t       *d_ple_mapped;
    uint32_t        ple_ep_host;
    void           *h_in64_r1_ring;
    void           *h_cm_r1_ring;
    void           *h_prop_r1_ring;
    void           *h_abs_r1_ring;
    uint32_t        r1_in_idx;
    uint32_t        r1_cm_idx;
    uint32_t        r1_df_idx;
    uint32_t        r1_abs_idx;
    uint32_t        r1_async_pending;
    int8_t         *w128_xq;      /* [16, 2048] L2-hot per-32/64 prequant activations */
    float          *w128_xsc;     /* [64, 16] transposed scales [kg*16 + r] */
    float          *d_router_part;/* [16, 64, 16, 16] + [64, 16] L2-hot Phase-3 router partials */
    uint16_t       *router_w_packed[64]; /* [layer] 100% coalesced wave-tiled FP16 router257 weights */
    Q4Tp2DfR1Hi     df_r1_hi;
};

static inline void q4_tp2_p4_state_destroy(void *ptr) {
    if (ptr == nullptr) return;
    Q4Tp2P4State *st = static_cast<Q4Tp2P4State *>(ptr);
    for (uint32_t i = 0u; i < st->num_layers && i < 64u; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (st->sh_w128[i][j] != nullptr) (void)hipFree(const_cast<void *>(st->sh_w128[i][j]));
        }
        if (st->router_w_packed[i] != nullptr) (void)hipFree(st->router_w_packed[i]);
    }
    if (st->d_in64 != nullptr) (void)hipFree(st->d_in64);
    if (st->h_in64 != nullptr) (void)hipHostFree(st->h_in64);
    if (st->d_out64 != nullptr) (void)hipFree(st->d_out64);
    if (st->h_out64 != nullptr) (void)hipHostFree(st->h_out64);
    if (st->d_df_out != nullptr) (void)hipFree(st->d_df_out);
    if (st->h_df_out != nullptr) (void)hipHostFree(st->h_df_out);
    if (st->h_ple_ready != nullptr) (void)hipHostFree(st->h_ple_ready);
    if (st->h_ple_mapped != nullptr) (void)hipHostFree(st->h_ple_mapped);
    if (st->h_in64_r1_ring != nullptr) (void)hipHostFree(st->h_in64_r1_ring);
    if (st->h_cm_r1_ring != nullptr) (void)hipHostFree(st->h_cm_r1_ring);
    if (st->h_prop_r1_ring != nullptr) (void)hipHostFree(st->h_prop_r1_ring);
    if (st->h_abs_r1_ring != nullptr) (void)hipHostFree(st->h_abs_r1_ring);
    if (st->w128_xq != nullptr) (void)hipFree(st->w128_xq);
    if (st->w128_xsc != nullptr) (void)hipFree(st->w128_xsc);
    if (st->d_router_part != nullptr) (void)hipFree(st->d_router_part);
    if (st->df_r1_hi.codes2b != nullptr) (void)hipFree(st->df_r1_hi.codes2b);
    if (st->df_r1_hi.scales2b != nullptr) (void)hipFree(st->df_r1_hi.scales2b);
    if (st->df_r1_hi.trellis != nullptr) (void)hipFree(st->df_r1_hi.trellis);
    if (st->df_r1_hi.svh != nullptr) (void)hipFree(st->df_r1_hi.svh);
    free(st);
}

/* Pack [257, 2048] FP16 router weights into 4-KS x 16-NT coalesced wave tiles: [64_wg, 16_wave, 2_u4, 32_lane] + row 256. */
static __global__ void __launch_bounds__(32) q4_tp2_pack_router_w_k(
    const uint16_t *__restrict__ src_f16, uint16_t *__restrict__ dst_packed
) {
    const uint32_t wg = blockIdx.x, wave = blockIdx.y, lane = threadIdx.x;
    const uint32_t ks = wg >> 4u, nt = wg & 15u;
    const uint32_t lane16 = lane & 15u, khalf = lane >> 4u;
    const uint32_t k0 = ks * 512u + wave * 32u;
    const uint16_t *src = src_f16 + (size_t)(nt * 16u + lane16) * 2048u + (size_t)(k0 + khalf * 8u);
    uint4 *dst = reinterpret_cast<uint4 *>(dst_packed) + (size_t)(wg * 16u + wave) * 64u;
    dst[lane] = *reinterpret_cast<const uint4 *>(src);
    dst[32u + lane] = *reinterpret_cast<const uint4 *>(src + 16u);
    if (nt == 0u) {
        dst_packed[(size_t)256u * 2048u + (size_t)(k0 + lane)] =
            src_f16[(size_t)256u * 2048u + (size_t)(k0 + lane)];
    }
}

/* Sub-microsecond user-space stream sync for decode/draft (avoids KFD futex wakeup latency/p99 jitter). */
static inline hipError_t q4_tp2_fast_stream_sync(hipStream_t stream) {
    for (int i = 0; i < 200000; ++i) {
        const hipError_t e = hipStreamQuery(stream);
        if (e == hipSuccess) return hipSuccess;
        if (e != hipErrorNotReady) return e;
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    return hipStreamSynchronize(stream);
}
#else
static inline hipError_t q4_tp2_fast_stream_sync(hipStream_t stream) { return hipStreamSynchronize(stream); }
#endif

#endif /* Q4_TP2_P4_STATE_HPP */
