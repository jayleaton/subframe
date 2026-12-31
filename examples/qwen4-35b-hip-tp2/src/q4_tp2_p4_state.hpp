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
    uint16_t      *gdn_conv_snap[8];
    uint16_t      *ple_tail_snap[8];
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
    Q4Tp2StepOut64 *d_out64;
    Q4Tp2StepOut64 *h_out64;
    Q4Tp2DfOut64   *d_df_out;
    Q4Tp2DfOut64   *h_df_out;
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
    Q4Tp2DfR1Hi     df_r1_hi;
};

static inline void q4_tp2_p4_state_destroy(void *ptr) {
    if (ptr == nullptr) return;
    Q4Tp2P4State *st = static_cast<Q4Tp2P4State *>(ptr);
    for (uint32_t i = 0u; i < st->num_layers && i < 64u; ++i) {
        for (int j = 0; j < 6; ++j) {
            if (st->sh_w128[i][j] != nullptr) (void)hipFree(const_cast<void *>(st->sh_w128[i][j]));
        }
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
    if (st->df_r1_hi.codes2b != nullptr) (void)hipFree(st->df_r1_hi.codes2b);
    if (st->df_r1_hi.scales2b != nullptr) (void)hipFree(st->df_r1_hi.scales2b);
    if (st->df_r1_hi.trellis != nullptr) (void)hipFree(st->df_r1_hi.trellis);
    if (st->df_r1_hi.svh != nullptr) (void)hipFree(st->df_r1_hi.svh);
    free(st);
}
#endif

#endif /* Q4_TP2_P4_STATE_HPP */
