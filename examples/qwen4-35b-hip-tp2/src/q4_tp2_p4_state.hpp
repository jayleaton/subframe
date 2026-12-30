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

struct Q4Tp2P4State {
    uint32_t        num_layers;
    const void     *sh_w128[64][6]; /* [layer][g_w, g_sc, u_w, u_sc, d_w, d_sc] */
    Q4Tp2StepIn64  *d_in64;
    Q4Tp2StepIn64  *h_in64;
    Q4Tp2StepOut64 *d_out64;
    Q4Tp2StepOut64 *h_out64;
    Q4Tp2DfOut64   *d_df_out;
    Q4Tp2DfOut64   *h_df_out;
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
    free(st);
}
#endif

#endif /* Q4_TP2_P4_STATE_HPP */
