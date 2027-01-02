/*
 * q4_tp2_prefill_hc_pipe.hpp — 2-Stripe Q1+Q2 Overlapped Sequence-Parallel Planar HC
 * Launcher for RDNA4 (gfx1201). Reuses Q4W10Scratch::aux_stream (Q2) to overlap Stripe 0
 * hc_mix_ag PCIe AllGather push with Stripe 1 rs_inject + hc_gates on Q1.
 * Included by q4_tp2_w10_hc_sp.hip.
 */
#ifndef Q4_TP2_PREFILL_HC_PIPE_HPP
#define Q4_TP2_PREFILL_HC_PIPE_HPP

namespace {

struct Q4Tp2HcAuxSlot {
    hipStream_t stream;
    hipEvent_t ev_ready[2];
    hipEvent_t ev_free[2];
};
static Q4Tp2HcAuxSlot g_q4_hc_aux[16] = {};

} /* anonymous namespace */

void q4_tp2_sp_bind_aux(const Q4W10Scratch *sc) {
    int dev = -1;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return;
    Q4Tp2HcAuxSlot &s = g_q4_hc_aux[dev];
    if (sc == nullptr || sc->aux_stream == nullptr) { s.stream = nullptr; return; }
    s.stream = sc->aux_stream;
    s.ev_ready[0] = sc->wy_ready[0]; s.ev_ready[1] = sc->wy_ready[1];
    s.ev_free[0]  = sc->wy_free[0];  s.ev_free[1]  = sc->wy_free[1];
}

void q4_tp2_sp_hc_planar_init(
    const uint16_t *h_interleaved, uint16_t *h_planar, float *rinv,
    uint32_t half_M, float eps, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    q4_tp2_interleaved_to_planar_rinv_k<<<dim3(4u, half_M, 1u), 256u, 0, stream>>>(
        h_interleaved, h_planar, rinv, half_M, h_ss, eps
    );
}

void q4_tp2_sp_hc_planar_1row_final(
    const float *local_last_f32, const uint16_t *local_recv_base, const uint32_t *dev_epoch,
    size_t slot_u16, uint32_t lr, uint32_t half_M, const uint16_t *h_planar, const uint16_t *inj_sp,
    const float *scale, uint16_t *x_out, uint32_t rank, float eps, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    q4_tp2_rs_inject_planar_1row_to_xnorm_k<<<dim3(4u, 1u, 1u), 256u, 0, stream>>>(
        local_last_f32, local_recv_base, dev_epoch, slot_u16, lr,
        h_planar, inj_sp, scale, x_out, rank, h_ss, eps
    );
}

void q4_tp2_sp_hc_planar_step(
    const float *local_my_half, const uint16_t *local_recv_base,
    uint16_t *h_planar, float *rinv, const float *hc_norm,
    const Q4W10HcWeights *w, const uint16_t *inj_in, void *inj_out,
    int8_t *act_q, float *act_sc,
    uint16_t *local_mixed, uint16_t *peer_mixed, uint8_t *ag_tmp,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t half_M, float eps, int do_inject, hipStream_t stream
) {
    const long long h_ss = (long long)half_M * Q4_TP2_HCP_RS + 256;
    constexpr uint32_t kStripe = 2048u;
    int dev = -1;
    const Q4Tp2HcAuxSlot *aux = nullptr;
    if (peer_mixed != nullptr && half_M > kStripe && half_M <= 4096u
        && hipGetDevice(&dev) == hipSuccess && dev >= 0 && dev < 16) {
        const Q4Tp2HcAuxSlot &c = g_q4_hc_aux[dev];
        if (c.stream != nullptr && c.stream != stream && c.ev_ready[0] != nullptr && c.ev_free[0] != nullptr
            && c.ev_ready[1] != nullptr && c.ev_free[1] != nullptr) {
            aux = &c;
        }
    }
    if (aux != nullptr) {
        /* Balance Stripe 0 hc_mix_ag (256-aligned = exact persistent waves) vs Stripe 1 rs+gates. */
        const uint32_t mc0 = (half_M <= 3072u)
            ? (((half_M - 1024u) + 31u) & ~31u)
            : (((half_M * 5u) / 8u + 31u) & ~31u);
        const uint32_t mc1 = half_M - mc0;
        int8_t *aq1 = act_q + (size_t)mc0 * 256u;
        float *asc1 = act_sc + (size_t)mc0 * 2u;

        if (do_inject) {
            q4_tp2_p13_rs_inject_planar_rinv_k<true><<<dim3(1u, mc0, 1u), 256u, 0, stream>>>(
                local_my_half, local_recv_base, dev_epoch, slot_u16,
                h_planar, inj_in, rinv, rank, 0u, mc0, h_ss, eps);
        }
        q4_tp2_p13_hc_gates_i8_planar_bm32_k<<<dim3(1u, (mc0 + 31u) >> 5u, 1u), 256u, 0, stream>>>(
            h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
            0, (int)mc0, (int)w->n_down, h_ss);

        uint32_t gy0 = (mc0 + 63u) >> 6u;
        if (gy0 > 4u) gy0 = 4u;
        (void)hipEventRecord(aux->ev_ready[0], stream);
        (void)hipStreamWaitEvent(aux->stream, aux->ev_ready[0], 0);
        q4_tp2_p13_hc_mix_ag_planar_k<1><<<dim3(16u, gy0, 1u), 256u, 0, aux->stream>>>(
            act_q, act_sc, w->up_q, w->up_sc, h_planar, rinv, hc_norm,
            local_mixed, peer_mixed, peer_flag, local_flag, dev_epoch, dev_block_done,
            0, (int)mc0, half_M, h_ss, 16u * gy0, 0);
        (void)hipEventRecord(aux->ev_free[0], aux->stream);

        if (do_inject) {
            q4_tp2_p13_rs_inject_planar_rinv_k<true><<<dim3(1u, mc1, 1u), 256u, 0, stream>>>(
                local_my_half, local_recv_base, dev_epoch, slot_u16,
                h_planar, inj_in, rinv, rank, mc0, mc1, h_ss, eps);
        }
        if (mc1 <= 1024u) {
            q4_tp2_hc_gates_i8_planar_k<1><<<dim3(1u, (mc1 + 15u) >> 4u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, aq1, asc1, inj_out,
                (int)mc0, (int)mc1, (int)w->n_down, h_ss);
        } else {
            q4_tp2_p13_hc_gates_i8_planar_bm32_k<<<dim3(1u, (mc1 + 31u) >> 5u, 1u), 256u, 0, stream>>>(
                h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, aq1, asc1, inj_out,
                (int)mc0, (int)mc1, (int)w->n_down, h_ss);
        }
        (void)hipStreamWaitEvent(stream, aux->ev_free[0], 0);
        uint32_t gy1 = (mc1 + 63u) >> 6u;
        if (gy1 > 4u) gy1 = 4u;
        q4_tp2_p13_hc_mix_ag_planar_k<1><<<dim3(16u, gy1, 1u), 256u, 0, stream>>>(
            aq1, asc1, w->up_q, w->up_sc, h_planar, rinv, hc_norm,
            local_mixed, peer_mixed, peer_flag, local_flag, dev_epoch, dev_block_done,
            (int)mc0, (int)mc1, half_M, h_ss, 16u * gy1, 1);
    } else {
        for (uint32_t m0 = 0u; m0 < half_M; m0 += kStripe) {
            const uint32_t mc = (half_M - m0 < kStripe) ? (half_M - m0) : kStripe;
            const int is_last = (m0 + mc >= half_M) ? 1 : 0;
            if (do_inject) {
                if (half_M <= 1280u) {
                    q4_tp2_p13_rs_inject_planar_rinv_k<false><<<dim3(1u, mc, 1u), 256u, 0, stream>>>(
                        local_my_half, local_recv_base, dev_epoch, slot_u16,
                        h_planar, inj_in, rinv, rank, m0, mc, h_ss, eps);
                } else {
                    q4_tp2_p13_rs_inject_planar_rinv_k<true><<<dim3(1u, mc, 1u), 256u, 0, stream>>>(
                        local_my_half, local_recv_base, dev_epoch, slot_u16,
                        h_planar, inj_in, rinv, rank, m0, mc, h_ss, eps);
                }
            }
            if (mc <= 1024u) {
                q4_tp2_hc_gates_i8_planar_k<1><<<dim3(1u, (mc + 15u) >> 4u, 1u), 256u, 0, stream>>>(
                    h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                    (int)m0, (int)mc, (int)w->n_down, h_ss);
            } else {
                q4_tp2_p13_hc_gates_i8_planar_bm32_k<<<dim3(1u, (mc + 31u) >> 5u, 1u), 256u, 0, stream>>>(
                    h_planar, rinv, hc_norm, w->dn_q, w->dn_sc, act_q, act_sc, inj_out,
                    (int)m0, (int)mc, (int)w->n_down, h_ss);
            }
            uint32_t gy = (mc + 63u) >> 6u;
            const uint32_t gy_cap = (half_M <= 2048u) ? 4u : 8u;
            if (gy > gy_cap) gy = gy_cap;
            if (half_M <= 2048u) {
                q4_tp2_p13_hc_mix_ag_planar_k<0><<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
                    act_q, act_sc, w->up_q, w->up_sc, h_planar, rinv, hc_norm,
                    local_mixed, peer_mixed, peer_flag, local_flag, dev_epoch, dev_block_done,
                    (int)m0, (int)mc, half_M, h_ss, 16u * gy, is_last);
            } else {
                q4_tp2_p13_hc_mix_ag_planar_k<1><<<dim3(16u, gy, 1u), 256u, 0, stream>>>(
                    act_q, act_sc, w->up_q, w->up_sc, h_planar, rinv, hc_norm,
                    local_mixed, peer_mixed, peer_flag, local_flag, dev_epoch, dev_block_done,
                    (int)m0, (int)mc, half_M, h_ss, 16u * gy, is_last);
            }
        }
    }
    if (peer_mixed != nullptr && ag_tmp != nullptr && half_M > 0u && half_M <= 4096u) {
        const uint32_t r_split = (half_M * 9u + 15u) >> 4u;
        uint16_t *peer_buf = (rank == 0u) ? (local_mixed + (size_t)half_M * 2048u)
                                          : (local_mixed - (size_t)half_M * 2048u);
        q4_tp2_ag_unpack_hi_save_lo_k<<<dim3(1u, half_M, 1u), 256u, 0, stream>>>(peer_buf, ag_tmp, half_M, r_split);
        q4_tp2_ag_unpack_lo_k<<<dim3(1u, r_split, 1u), 256u, 0, stream>>>(peer_buf, ag_tmp, r_split);
    }
}

#endif /* Q4_TP2_PREFILL_HC_PIPE_HPP */
