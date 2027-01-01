/*
 * q4_tp2_gdn_hc_api.hpp — Host/device interface for single-launch fused GDN + out_proj + P2P + HC + router257 (M<=8).
 */
#ifndef Q4_TP2_GDN_HC_API_HPP
#define Q4_TP2_GDN_HC_API_HPP

#include <hip/hip_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include "q4_slot_meta.h"
#include "q4_w10_api.hpp"

struct Q4Tp2GdnPhaseArgs {
    const uint16_t       *qkv_in;
    const float          *conv_w;
    const uint16_t       *x_mixed;
    const uint16_t       *wa;
    const uint16_t       *wb;
    const float          *a_log;
    const float          *dt_bias;
    const Q4SlotExecMeta *meta;
    size_t                conv_l;
    size_t                ssm_l;
    size_t                qkv_rep_l;
    uint32_t              max_verify;
    float                *y_out;
    uint32_t             *qk_flags;
    const float          *norm_w;
    const uint16_t       *z_in;
    uint16_t             *attn_out;
    float                *part_ss;
    int8_t               *attn_xq;
    float                *attn_xsc;
    uint32_t             *gdn_done;
    float                 eps;
    uint32_t              use_silu;
};

extern void q4_tp2_hc_gdn_out_router_m8(
    const Q4Tp2GdnPhaseArgs *gdn,
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, const uint32_t *d_actual_M,
    const uint16_t *w_router_packed, float *router_part, float *router_y_out, Q4W10Scratch *sc,
    const void *out_w, const uint16_t *out_sc, hipStream_t stream);

#endif /* Q4_TP2_GDN_HC_API_HPP */
