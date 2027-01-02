/*
 * q4_tp2_prefill_moe_sp.hpp — Lossless EXL3 W4A16/W5A16 Routed + EXL3 W8A16 Shared MoE Prefill
 * (`q4_tp2_moe_prefill_lossless`) for RDNA4 (gfx1201), supporting BOTH Sequence-Parallel exact-FP32
 * Reduce-Scatter AND direct non-SP output (M > 64) with zero INT8 activation quantization.
 * Included by q4_tp2_w10_hc_sp.hip.
 */
#ifndef Q4_TP2_PREFILL_MOE_SP_HPP
#define Q4_TP2_PREFILL_MOE_SP_HPP

#include "q4_tp2_exl3_api.hpp"
#include "q4_tp2_p6_pf_moe_route.hpp"
#include "q4_tp2_moe_pf_f16.hpp"

extern void q4_tp2_moe_router_f16_wmma(
    const void *x_bf16, const void *router257_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
);

namespace {

static inline size_t q4_tp2_moe_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

int q4_tp2_moe_prefill_lossless(
    const void *x_bf16, const void *router257_f16, uint32_t *top_ids, float *top_w, float *sh_gate,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    void *out_buf, int out_is_f32, int do_rs,
    float *peer_recv_f32, uint32_t *peer_flag, uint32_t *local_flag,
    uint32_t *dev_epoch, uint32_t *dev_block_done, uint32_t rank, size_t slot_f32,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if ((gu_halves != 8u && gu_halves != 10u) || (dn_halves != 8u && dn_halves != 10u)) return 0;
    if (M == 0u || experts == 0u || experts > 256u || sc == nullptr || sc->arena == nullptr
        || D != 2048u || (inter_local & 127u) != 0u) return 0;
    if (do_rs && (!out_is_f32 || peer_recv_f32 == nullptr || static_cast<size_t>((M + 1u) >> 1u) * D > slot_f32)) {
        return 0;
    }

    hipStream_t aux_stream = sc->aux_stream;
    hipEvent_t *ev_ready = sc->wy_ready;
    hipEvent_t *ev_free = sc->wy_free;
    const int has_aux = (aux_stream != nullptr && ev_ready != nullptr && ev_free != nullptr) ? 1 : 0;

    const uint32_t pairs = M * 8u;
    const uint32_t moe_bm = static_cast<uint32_t>(kTp2MoePfBM);
    const uint32_t max_items = experts + (pairs + moe_bm - 1u) / moe_bm + 32u;

    /* Persistent prefix: route metadata + FP16 xd_h (~33 MiB at M=8192, inter=256). */
    size_t off = 0u;
    int *seg_cnt = reinterpret_cast<int *>(sc->arena + off);
    off += q4_tp2_moe_align256(static_cast<size_t>(tf::exl3::kW8RouteSegs) * experts * sizeof(int));
    int *items = reinterpret_cast<int *>(sc->arena + off);
    off += q4_tp2_moe_align256(static_cast<size_t>(max_items) * 3u * sizeof(int));
    int *item_count = reinterpret_cast<int *>(sc->arena + off); off += 256u;
    int *members = reinterpret_cast<int *>(sc->arena + off); off += q4_tp2_moe_align256(static_cast<size_t>(pairs) * sizeof(int));
    int *inv_pos = reinterpret_cast<int *>(sc->arena + off); off += q4_tp2_moe_align256(static_cast<size_t>(pairs) * sizeof(int));
    __half *xd_h = reinterpret_cast<__half *>(sc->arena + off);
    off += q4_tp2_moe_align256(static_cast<size_t>(pairs) * inter_local * sizeof(uint16_t));
    const size_t after_xd = off;

    /* Phase 1 ephemeral routed gate/up BF16 outputs (zero xg_h/xu_h needed!). */
    uint16_t *g_out = reinterpret_cast<uint16_t *>(sc->arena + off);
    off += q4_tp2_moe_align256(static_cast<size_t>(pairs) * inter_local * sizeof(uint16_t));
    uint16_t *u_out = reinterpret_cast<uint16_t *>(sc->arena + off);
    off += q4_tp2_moe_align256(static_cast<size_t>(pairs) * inter_local * sizeof(uint16_t));
    const size_t after_p1 = off;

    /* Down y_exp non-atomic BF16 slabs (overlapped ping-pong on Q2 when 2 slabs fit). */
    const uint32_t nb_d = D >> 7u; /* 16 */
    const uint32_t nb_slice = (M <= 2560u) ? 4u : 2u;
    const uint32_t num_slices = (nb_d + nb_slice - 1u) / nb_slice;
    const size_t slab_b = q4_tp2_moe_align256(static_cast<size_t>(nb_slice) * pairs * 128u * sizeof(uint16_t));

    /* Shared expert region: y_shared + sh_g/sh_u + EXL3 FP16 wide scratch. */
    const size_t sh_ys_b = q4_tp2_moe_align256(static_cast<size_t>(M) * D * sizeof(uint16_t));
    const size_t sh_gu_b = q4_tp2_moe_align256(static_cast<size_t>(M) * inter_local * sizeof(uint16_t));
    const size_t sh_work_min = 2u * q4_tp2_moe_align256(static_cast<size_t>(256u) * D * sizeof(uint16_t))
                             + 4u * q4_tp2_moe_align256(static_cast<size_t>(128u) * D * sizeof(uint16_t));
    const size_t sh_need = sh_ys_b + 2u * sh_gu_b + sh_work_min;

    const size_t slab_end_2 = after_xd + 2u * slab_b;
    const size_t p1_or_s2 = (after_p1 > slab_end_2) ? after_p1 : slab_end_2;
    const uint32_t n_slabs = (has_aux && num_slices >= 2u && p1_or_s2 + sh_need <= sc->arena_bytes) ? 2u : 1u;
    const size_t slab_end = after_xd + static_cast<size_t>(n_slabs) * slab_b;
    const size_t sh_base = (after_p1 > slab_end) ? after_p1 : slab_end;
    if (sh_base + sh_need > sc->arena_bytes) return 0;

    uint16_t *y_shared = reinterpret_cast<uint16_t *>(sc->arena + sh_base);
    auto launch_shared = [&](hipStream_t sh_s) -> int {
        size_t so = sh_base + sh_ys_b;
        uint16_t *sh_g_out = reinterpret_cast<uint16_t *>(sc->arena + so); so += sh_gu_b;
        uint16_t *sh_u_out = reinterpret_cast<uint16_t *>(sc->arena + so); so += sh_gu_b;
        uint8_t *sh_sc = sc->arena + so;
        const size_t sh_rem = sc->arena_bytes - so;

        const void *gu_ts[2] = { sh_g_tr, sh_u_tr };
        const void *gu_suh[2] = { sh_g_suh, sh_u_suh };
        const void *gu_svh[2] = { sh_g_svh, sh_u_svh };
        void *gu_ys[2] = { sh_g_out, sh_u_out };
        const uint32_t gu_ns[2] = { inter_local, inter_local };
        const int gu_f32[2] = { 0, 0 };
        if (!q4_tp2_exl3_prefill_dense_group(
                x_bf16, 2, gu_ts, gu_suh, gu_svh, gu_ys, gu_ns, gu_f32,
                sh_gu_halves, M, D, sh_sc, sh_rem, sh_s)) {
            return 0;
        }
        const size_t n_mid = static_cast<size_t>(M) * inter_local;
        q4_tp2_sh_swiglu_bf16_k<<<static_cast<uint32_t>(((n_mid >> 2u) + 255u) / 256u), 256u, 0, sh_s>>>(
            sh_g_out, sh_u_out, sh_g_out, n_mid);

        const void *dn_ts[1] = { sh_d_tr };
        const void *dn_suh[1] = { sh_d_suh };
        const void *dn_svh[1] = { sh_d_svh };
        void *dn_ys[1] = { y_shared };
        const uint32_t dn_ns[1] = { D };
        const int dn_f32[1] = { 0 };
        return q4_tp2_exl3_prefill_dense_group(
            sh_g_out, 1, dn_ts, dn_suh, dn_svh, dn_ys, dn_ns, dn_f32,
            sh_dn_halves, M, inter_local, sh_sc, sh_rem, sh_s);
    };

    /* 1. Launch lossless EXL3-8bit shared expert early on aux_stream alongside router + routing. */
    static hipEvent_t g_sh_ev[16] = {};
    int dev_id = 0;
    (void)hipGetDevice(&dev_id);
    if (dev_id < 0 || dev_id >= 16) dev_id = 0;
    if (has_aux && g_sh_ev[dev_id] == nullptr) {
        (void)hipEventCreateWithFlags(&g_sh_ev[dev_id], hipEventDisableTiming);
    }
    const int sh_early = (has_aux && g_sh_ev[dev_id] != nullptr) ? 1 : 0;
    if (sh_early) {
        (void)hipEventRecord(g_sh_ev[dev_id], stream);
        (void)hipStreamWaitEvent(aux_stream, g_sh_ev[dev_id], 0);
        if (!launch_shared(aux_stream)) return 0;
    } else {
        if (!launch_shared(stream)) return 0;
    }

    if (router257_f16 != nullptr) {
        q4_tp2_moe_router_f16_wmma(x_bf16, router257_f16, top_ids, top_w, sh_gate, M, D, experts, 8u, 8u, stream);
    }

    /* 2. Exact integer 3-pass routing (members + inv_pos). */
    const int *pick = reinterpret_cast<const int *>(top_ids);
    q4_tp2_p6_route_hist_k<<<kP6RouteSegs, 256u, static_cast<size_t>(experts) * sizeof(int), stream>>>(
        pick, static_cast<int>(pairs), static_cast<int>(experts), seg_cnt);
    q4_tp2_p6_route_scan_k<<<1u, 256u, 0u, stream>>>(
        seg_cnt, static_cast<int>(experts), static_cast<int>(moe_bm), items, item_count, static_cast<int>(max_items));
    q4_tp2_p6_route_scatter_k<true><<<kP6RouteSegs, 256u, static_cast<size_t>(experts) * sizeof(int), stream>>>(
        pick, static_cast<int>(pairs), static_cast<int>(experts), seg_cnt, members, inv_pos);

    /* 3. Fused on-the-fly rot_in + EXL3 FP16 Gate/Up + exact SwiGLU->xd_h. */
    Q4Tp2MoeGuF16Args gua{};
    gua.x_bf16 = static_cast<const uint16_t *>(x_bf16);
    gua.members = members; gua.items = items; gua.item_count = item_count;
    gua.tg_base = static_cast<const uint32_t *>(exp_g_tr);
    gua.tu_base = static_cast<const uint32_t *>(exp_u_tr);
    gua.suh_g = static_cast<const __half *>(exp_g_suh);
    gua.suh_u = static_cast<const __half *>(exp_u_suh);
    gua.svh_g = static_cast<const __half *>(exp_g_svh);
    gua.svh_u = static_cast<const __half *>(exp_u_svh);
    gua.g_out = g_out; gua.u_out = u_out;
    gua.stride_e = static_cast<long long>(gu_stride_bytes / 4u);
    gua.stride_k = static_cast<long long>((inter_local / 4u) * gu_halves);
    gua.stride_nb = static_cast<long long>(32u * gu_halves);
    gua.K = static_cast<int>(D); gua.N = static_cast<int>(inter_local);

    const uint32_t n_gu_pairs = ((inter_local >> 7u) + 1u) >> 1u;
    const dim3 gu_grid(2u * n_gu_pairs, max_items, 1u);
    if (gu_halves == 8u) q4_tp2_moe_gu_f16_k8<<<gu_grid, 256u, 0, stream>>>(gua);
    else                 q4_tp2_moe_gu_f16_k10<<<gu_grid, 256u, 0, stream>>>(gua);

    q4_tp2_moe_silu_rot_f16_k<<<dim3(moe_bm / 8u, max_items, 1u), 256u, 0, stream>>>(
        g_out, u_out, items, item_count, static_cast<const __half *>(exp_d_suh), xd_h, static_cast<int>(inter_local));

    /* 4. Sliced EXL3 FP16 Down -> non-atomic BF16 y_exp + exact FP32 gather-combine (+ optional RS). */
    const int use_pipe = (has_aux && n_slabs >= 2u && num_slices >= 2u) ? 1 : 0;
    uint16_t *yexp_p[2] = {
        reinterpret_cast<uint16_t *>(sc->arena + after_xd),
        use_pipe ? reinterpret_cast<uint16_t *>(sc->arena + after_xd + slab_b) : nullptr
    };

    if (sh_early && !use_pipe) {
        (void)hipEventRecord(ev_free[0], aux_stream);
        (void)hipStreamWaitEvent(stream, ev_free[0], 0);
    }

    Q4Tp2MoeDnF16Args da{};
    da.xd_h = xd_h; da.items = items; da.item_count = item_count;
    da.td_base = static_cast<const uint32_t *>(exp_d_tr);
    da.svh_d = static_cast<const __half *>(exp_d_svh);
    da.stride_e = static_cast<long long>(dn_stride_bytes / 4u);
    da.stride_k = static_cast<long long>((D / 4u) * dn_halves);
    da.stride_nb = static_cast<long long>(32u * dn_halves);
    da.K = static_cast<int>(inter_local); da.D = static_cast<int>(D); da.pairs = static_cast<int>(pairs);

    const uint32_t rows_comb = do_rs ? ((M + 1u) >> 1u) : M;
    const uint32_t wgs_max = (rows_comb + 7u) >> 3u;
    const uint32_t wgs_pipe = (wgs_max < 32u) ? wgs_max : 32u;
    const uint32_t wgs_last = (wgs_max < 64u) ? wgs_max : 64u;
    const uint32_t wgs_seq  = (wgs_max < 48u) ? wgs_max : 48u;

    for (uint32_t sidx = 0u, nb0 = 0u; sidx < num_slices; ++sidx, nb0 += nb_slice) {
        const uint32_t cur_nb = (nb_d - nb0 < nb_slice) ? (nb_d - nb0) : nb_slice;
        const uint32_t b = use_pipe ? (sidx & 1u) : 0u;
        const int is_last = (sidx + 1u == num_slices) ? 1 : 0;

        if (use_pipe && sidx >= n_slabs) {
            (void)hipStreamWaitEvent(stream, ev_free[b], 0);
        }
        da.y_exp = yexp_p[b]; da.nb0 = static_cast<int>(nb0);
        const dim3 dgrid((cur_nb + 1u) >> 1u, max_items, 1u);
        if (dn_halves == 8u) q4_tp2_moe_down_yexp_f16_k8<<<dgrid, 256u, 0, stream>>>(da);
        else                 q4_tp2_moe_down_yexp_f16_k10<<<dgrid, 256u, 0, stream>>>(da);

        auto launch_combine = [&](uint32_t wgs, hipStream_t cs, int last_flag) {
            if (do_rs) {
                q4_tp2_moe_gather_combine_f32_k<true, true><<<wgs, 256u, 0, cs>>>(
                    yexp_p[b], inv_pos, top_w, y_shared, sh_gate, out_buf,
                    peer_recv_f32, peer_flag, local_flag, dev_epoch, dev_block_done,
                    rank, slot_f32, M, D, pairs, nb0, cur_nb, last_flag);
            } else if (out_is_f32) {
                q4_tp2_moe_gather_combine_f32_k<false, true><<<wgs, 256u, 0, cs>>>(
                    yexp_p[b], inv_pos, top_w, y_shared, sh_gate, out_buf,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    0u, 0u, M, D, pairs, nb0, cur_nb, 0);
            } else {
                q4_tp2_moe_gather_combine_f32_k<false, false><<<wgs, 256u, 0, cs>>>(
                    yexp_p[b], inv_pos, top_w, y_shared, sh_gate, out_buf,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    0u, 0u, M, D, pairs, nb0, cur_nb, 0);
            }
        };

        if (use_pipe) {
            if (!is_last) {
                (void)hipEventRecord(ev_ready[b], stream);
                (void)hipStreamWaitEvent(aux_stream, ev_ready[b], 0);
                launch_combine(wgs_pipe, aux_stream, 0);
                (void)hipEventRecord(ev_free[b], aux_stream);
            } else {
                (void)hipStreamWaitEvent(stream, ev_free[(sidx - 1u) & 1u], 0);
                launch_combine(wgs_last, stream, 1);
            }
        } else {
            launch_combine(wgs_seq, stream, is_last);
        }
    }
    return 1;
}

#endif /* Q4_TP2_PREFILL_MOE_SP_HPP */
