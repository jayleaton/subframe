/*
 * q4_tp2_prefill_moe_sp.hpp — Fused INT8-g16 BF16-scale Sequence-Parallel Reduce-Scatter
 * MoE Prefill (`q4_tp2_moe_prefill_sp_rs_i8g16`) for RDNA4 (gfx1201) with early aux-stream
 * Shared Expert overlap and ping-pong dual-stream slice-pipelined Down+Combine+RS push.
 * Included by q4_tp2_w10_hc_sp.hip.
 */
#ifndef Q4_TP2_PREFILL_MOE_SP_HPP
#define Q4_TP2_PREFILL_MOE_SP_HPP

#include "exl3/exl3_w4a8_moe_acc.hpp"
#include "q4_tp2_p5_pf_moe.hpp"
#include "q4_tp2_p6_pf_moe_route.hpp"
#include "q4_tp2_p13_pf_moe2k.hpp"
#include "q4_tp2_p13_pf_moe_down.hpp"
#include "q4_tp2_p13_pf_moe_gu.hpp"

extern void q4_tp2_w128_shared_expert_prefill(
    const void *x_bf16, const void *const sh_w128[6],
    uint16_t *y_shared, uint8_t *scratch, size_t scratch_bytes,
    uint32_t M, uint32_t D, uint32_t inter_local, hipStream_t stream
);
extern void q4_tp2_moe_router_f16_wmma(
    const void *x_bf16, const void *router257_f16,
    uint32_t *top_ids, float *top_w, float *sh_raw,
    uint32_t M, uint32_t K, uint32_t experts, uint32_t top_k, uint32_t wts_stride,
    hipStream_t stream
);

namespace {

static inline size_t q4_tp2_moe_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

/* Local TU kernel wrappers for EXL3 W4A8 MoE K2 in {8, 10}. */
__global__ void __launch_bounds__(256)
q4_tp2_sp_route_hist_k(const int *__restrict__ pick, int pairs, int experts, int *__restrict__ seg_cnt) {
    extern __shared__ int cnt[];
    const int s = blockIdx.x, t = threadIdx.x;
    for (int e = t; e < experts; e += 256) cnt[e] = 0;
    tf::exl3::lds_barrier();
    const int span = (pairs + tf::exl3::kW8RouteSegs - 1) / tf::exl3::kW8RouteSegs;
    const int p0 = s * span, p1 = min(pairs, p0 + span);
    for (int p = p0 + t; p < p1; p += 256) {
        const int e = pick[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(experts)) atomicAdd(&cnt[e], 1);
    }
    tf::exl3::lds_barrier();
    for (int e = t; e < experts; e += 256) seg_cnt[s * experts + e] = cnt[e];
}

__global__ void __launch_bounds__(256)
q4_tp2_sp_route_scan_k(int *__restrict__ seg_cnt, int experts, int tile, int *__restrict__ items,
                       int *__restrict__ item_count, int max_items) {
    extern __shared__ int sh[];
    tf::exl3::route_scan_body(seg_cnt, experts, tile, items, item_count, max_items, sh);
}

__global__ void __launch_bounds__(256)
q4_tp2_sp_route_scatter_k(const int *__restrict__ pick, int pairs, int experts, const int *__restrict__ seg_off,
                          int *__restrict__ members, int *__restrict__ inv_pos) {
    extern __shared__ int sh[];
    tf::exl3::route_scatter_body(pick, pairs, experts, seg_off, members, inv_pos, sh);
}

__global__ void __launch_bounds__(64)
q4_tp2_sp_moe_rot_in_tok_k(const tf::exl3::Exl3W4A8MoeRotInTokArgs a) {
    tf::exl3::moe_rot_in_tok_body(a);
}

__global__ void __launch_bounds__(256)
q4_tp2_sp_rot_in_group_k(const tf::exl3::Exl3W4A8RotGroupArgs a) {
    __shared__ float s_max[2][8];
    __shared__ int s_sum[2][8];
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    if (row >= a.M) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long off = static_cast<long long>(row) * a.K;
    if (a.count == 2 && a.K <= 4096) {
        tf::exl3::rot_quant_pair_8w(a.x, a.x_kind, off, a.suh[0], a.suh[1], a.xq[0], a.xq[1],
                                    a.x_scale[0], a.x_sum[0], a.x_scale[1], a.x_sum[1], row, a.K,
                                    wave, lane, s_max, s_sum);
        return;
    }
    for (int m = 0; m < tf::exl3::kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        tf::exl3::rot_quant_row_8w(a.x, a.x_kind, off, a.suh[m], 0, a.xq[m], off, a.x_scale[m],
                                   a.x_sum[m], row, a.K, wave, lane, s_max[0], s_sum[0]);
    }
}

__global__ void __launch_bounds__(256)
q4_tp2_sp_silu_rot_in_k(const void *__restrict__ gate, const void *__restrict__ up, int src_kind,
                        const __half *__restrict__ suh, int8_t *__restrict__ dst_q,
                        float *__restrict__ dst_scale, float *__restrict__ dst_sum, int rows, int N) {
    tf::exl3::silu_rot_in_body(gate, up, src_kind, suh, dst_q, dst_scale, dst_sum, rows, N);
}

__global__ void __launch_bounds__(256)
q4_tp2_sp_moe_silu_rot_in_k(const tf::exl3::Exl3W4A8MoeSiluRotArgs a) {
    tf::exl3::moe_silu_rot_in_body(a);
}

#if TF_DEVICE_WMMA_GFX12
#define Q4_TP2_SP_W8_LB256_6 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
#define Q4_TP2_SP_W8_LB256_8 __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_TP2_SP_W8_LB256_6 __launch_bounds__(256)
#define Q4_TP2_SP_W8_LB256_8 __launch_bounds__(256)
#endif

template <int K2>
static __device__ __forceinline__ void q4_tp2_sp_moe_gu_split_body(
    const tf::exl3::Exl3W4A8MoeGateUpSplitArgs &a
) {
    const int nb_tot = a.N >> 7, bx = static_cast<int>(blockIdx.x);
    const int mat = bx >= nb_tot ? 1 : 0, nb = bx - mat * nb_tot;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= tf::exl3::uniform_i32(a.item_count[0])) return;
    const int e = tf::exl3::uniform_i32(a.items[3 * item]);
    const int first = tf::exl3::uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(tf::exl3::kW8MoeBM, tf::exl3::uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;
    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const uint64_t *tptrs = mat ? a.tu_ptrs : a.tg_ptrs;
    const uint32_t *tbase = mat ? a.tu_base : a.tg_base;
    const uint32_t *tw = tf::exl3::uniform_ptr(
        (tptrs ? reinterpret_cast<const uint32_t *>(tptrs[e])
               : tbase + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    void *yout = mat ? a.u_out : a.g_out;
    tf::exl3::w4a8_moe_mirror_core<tf::exl3::WmmaI8, K2, true, false, 1>(
        use_u ? a.xu_q : a.xg_q, use_u ? a.xu_scale : a.xg_scale,
        use_u ? a.xu_sum : a.xg_sum, tw, a.stride_k,
        (mat ? a.svh_u : a.svh_g) + static_cast<long long>(e) * a.N,
        nullptr, yout, 1, a.N, first, cnt, a.K, nb);
}

__global__ void Q4_TP2_SP_W8_LB256_8
q4_tp2_sp_moe_gu_split_k8(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_sp_moe_gu_split_body<8>(a);
}
__global__ void Q4_TP2_SP_W8_LB256_6
q4_tp2_sp_moe_gu_split_k10(const tf::exl3::Exl3W4A8MoeGateUpSplitArgs a) {
    q4_tp2_sp_moe_gu_split_body<10>(a);
}

} /* anonymous namespace */

int q4_tp2_moe_prefill_sp_rs_i8g16(
    const void *x_bf16, const void *router257_f16, uint32_t *top_ids, float *top_w, float *sh_gate,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves, const void *const *sh_w128,
    float *local_out_f32, uint16_t *peer_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if ((gu_halves != 8u && gu_halves != 10u) || (dn_halves != 8u && dn_halves != 10u)) return 0;
    if (M < 128u || sc == nullptr || sc->arena == nullptr || D != 2048u || (inter_local & 127u) != 0u) return 0;
    /* Reuse sc->aux_stream (Q2) so we stay strictly within RDNA4's 2-queue fast-dispatch limit! */
    hipStream_t aux_stream = sc->aux_stream;
    hipEvent_t *ev_ready = sc->wy_ready;
    hipEvent_t *ev_free = sc->wy_free;

    const uint32_t pairs = M * 8u;
    const bool use_bm128 = (M <= 2560u);
    const bool use_gu256 = (use_bm128 && inter_local == 256u);
    const uint32_t moe_bm = use_bm128 ? (uint32_t)kP13MoeBM : (uint32_t)tf::exl3::kW8MoeBM;
    const uint32_t max_items = experts + (pairs + moe_bm - 1u) / moe_bm + 32u;

    /* Persistent prefix: route metadata + xd_q/sc/sm (~17.2 MiB at M=8192, inter=256). */
    size_t off = 0u;
    int *seg_cnt = (int *)(sc->arena + off);
    off += q4_tp2_moe_align256((size_t)tf::exl3::kW8RouteSegs * experts * sizeof(int));
    int *items = (int *)(sc->arena + off);
    off += q4_tp2_moe_align256((size_t)max_items * 3u * sizeof(int));
    int *item_count = (int *)(sc->arena + off); off += 256u;
    int *members = (int *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(int));
    int *inv_pos = (int *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(int));
    int8_t *xd_q = (int8_t *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * inter_local);
    float *xd_sc = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    float *xd_sm = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    const size_t after_xd = off;

    /* Phase 1 ephemeral routed buffers: xg_q/xu_q/g_out/u_out. */
    int8_t *xg_q = (int8_t *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * D);
    float *xg_sc = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    float *xg_sm = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    int8_t *xu_q = (int8_t *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * D);
    float *xu_sc = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    float *xu_sm = (float *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * sizeof(float));
    uint16_t *g_out = (uint16_t *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * inter_local * sizeof(uint16_t));
    uint16_t *u_out = (uint16_t *)(sc->arena + off); off += q4_tp2_moe_align256((size_t)pairs * inter_local * sizeof(uint16_t));
    const size_t after_p1 = off;

    const uint32_t nb_d = D >> 7u; /* 16 */
    /* Adaptive MALL-hot MoE Down slabs (both 16 MiB/slab -> 32 MiB ping-pong inside 64 MiB MALL):
     *   M <= 2560 (BM=128): non-atomic BF16 y_exp[4][pairs][128] + exact-FP32 gather_combine_rs (0 memset).
     *   M >  2560 (BM=256): 16-barrier XOR int32 acc[4][M][128] + combine_rs (4x smaller than y_exp @ 8K!). */
    const uint32_t nb_slice = 4u;
    const uint32_t num_slices = (nb_d + nb_slice - 1u) / nb_slice;
    const size_t acc_b = q4_tp2_moe_align256((size_t)nb_slice * M * 128u * sizeof(int));
    const size_t row_b = q4_tp2_moe_align256((size_t)nb_slice * M * sizeof(uint8_t));
    const size_t cnt_b = q4_tp2_moe_align256((size_t)num_slices * sizeof(unsigned int));
    const size_t zero_b = acc_b + row_b + cnt_b;
    const size_t ovf_b = q4_tp2_moe_align256((size_t)tf::exl3::kW8OvfCap * sizeof(tf::exl3::W8OvfEntry));
    const size_t slab_b = use_bm128
        ? q4_tp2_moe_align256((size_t)nb_slice * pairs * 128u * sizeof(uint16_t))
        : (zero_b + ovf_b);

    const size_t sh_need = q4_tp2_moe_align256((size_t)M * D * sizeof(uint16_t))
                         + 2u * q4_tp2_moe_align256((size_t)M * D)
                         + 6u * q4_tp2_moe_align256((size_t)M * sizeof(float))
                         + 2u * q4_tp2_moe_align256((size_t)M * inter_local * sizeof(uint16_t))
                         + q4_tp2_moe_align256((size_t)M * inter_local)
                         + 4u * 1024u * 1024u;
    const int has_aux = (aux_stream != nullptr && ev_ready != nullptr && ev_free != nullptr) ? 1 : 0;
    const size_t slab_start = (!use_bm128 && (after_p1 + 2u * slab_b + sh_need <= sc->arena_bytes))
                            ? after_p1 : after_xd;
    const size_t slab_end_2 = slab_start + 2u * slab_b;
    const size_t p1_or_s2 = (after_p1 > slab_end_2) ? after_p1 : slab_end_2;
    const uint32_t n_slabs = (has_aux && num_slices >= 2u && p1_or_s2 + sh_need <= sc->arena_bytes) ? 2u : 1u;
    const size_t slab_end = slab_start + (size_t)n_slabs * slab_b;
    const size_t sh_after = (after_p1 > slab_end) ? after_p1 : slab_end;
    const int sh_early = (has_aux && (sh_after + sh_need <= sc->arena_bytes)) ? 1 : 0;
    const size_t sh_base = sh_after;
    if (sh_base + sh_need > sc->arena_bytes) return 0;

    uint16_t *y_shared = nullptr;
    auto launch_shared = [&](size_t sh_off, hipStream_t sh_s) {
        y_shared = (uint16_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * D * sizeof(uint16_t));
        if (sh_w128 != nullptr && sh_w128[0] != nullptr && sh_w128[4] != nullptr) {
            q4_tp2_w128_shared_expert_prefill(
                x_bf16, sh_w128, y_shared, sc->arena + sh_off, sc->arena_bytes - sh_off,
                M, D, inter_local, sh_s);
            return;
        }
        int8_t *sh_xg_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * D);
        int8_t *sh_xu_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * D);
        float *sh_xg_sc = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        float *sh_xg_sm = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        float *sh_xu_sc = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        float *sh_xu_sm = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        uint16_t *sh_g_out = (uint16_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * inter_local * sizeof(uint16_t));
        uint16_t *sh_u_out = (uint16_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * inter_local * sizeof(uint16_t));
        int8_t *sh_xd_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * inter_local);
        float *sh_xd_sc = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        float *sh_xd_sm = (float *)(sc->arena + sh_off); sh_off += q4_tp2_moe_align256((size_t)M * sizeof(float));
        uint8_t *prepack_tail = (sh_off < sc->arena_bytes) ? (sc->arena + sh_off) : nullptr;
        const size_t prepack_rem = (sh_off < sc->arena_bytes) ? (sc->arena_bytes - sh_off) : 0u;

        tf::exl3::Exl3W4A8RotGroupArgs rga{};
        rga.x = x_bf16; rga.x_kind = 2;
        rga.suh[0] = (const __half *)sh_g_suh; rga.suh[1] = (const __half *)sh_u_suh;
        rga.xq[0] = sh_xg_q; rga.xq[1] = sh_xu_q;
        rga.x_scale[0] = sh_xg_sc; rga.x_scale[1] = sh_xu_sc;
        rga.x_sum[0] = sh_xg_sm; rga.x_sum[1] = sh_xu_sm;
        rga.count = 2; rga.M = (int)M; rga.K = (int)D; rga.m0 = 0;
        q4_tp2_sp_rot_in_group_k<<<M, 256u, 0, sh_s>>>(rga);

        const int8_t *sh_xqs[2] = { sh_xg_q, sh_xu_q };
        const float *sh_xscs[2] = { sh_xg_sc, sh_xu_sc };
        const float *sh_xsms[2] = { sh_xg_sm, sh_xu_sm };
        const void *sh_ts[2] = { sh_g_tr, sh_u_tr };
        const void *sh_svhs[2] = { sh_g_svh, sh_u_svh };
        void *sh_ys[2] = { sh_g_out, sh_u_out };
        const int sh_yk[2] = { 2, 2 };
        const uint32_t sh_ns[2] = { inter_local, inter_local };
        (void)q4_w10_ptw1_dense_group(
            sh_gu_halves, 2, sh_xqs, sh_xscs, sh_xsms, sh_ts, sh_svhs, sh_ys, sh_yk, sh_ns,
            M, D, prepack_tail, prepack_rem, sh_s);

        q4_tp2_sp_silu_rot_in_k<<<(M + 7u) / 8u, 256u, 0, sh_s>>>(
            sh_g_out, sh_u_out, 2, (const __half *)sh_d_suh, sh_xd_q, sh_xd_sc, sh_xd_sm, (int)M, (int)inter_local);

        const int8_t *sd_xqs[1] = { sh_xd_q };
        const float *sd_xscs[1] = { sh_xd_sc };
        const float *sd_xsms[1] = { sh_xd_sm };
        const void *sd_ts[1] = { sh_d_tr };
        const void *sd_svhs[1] = { sh_d_svh };
        void *sd_ys[1] = { y_shared };
        const int sd_yk[1] = { 2 };
        const uint32_t sd_ns[1] = { D };
        (void)q4_w10_ptw1_dense_group(
            sh_dn_halves, 1, sd_xqs, sd_xscs, sd_xsms, sd_ts, sd_svhs, sd_ys, sd_yk, sd_ns,
            M, inter_local, prepack_tail, prepack_rem, sh_s);
    };

    /* 1. Launch Shared Expert early on Q2 alongside router + route (fills 32-63 idle CUs during
     *    route_scan/hist/scatter and avoids contending with full-GPU 512T gu_256x256!). */
    if (sh_early) {
        (void)hipEventRecord(ev_ready[0], stream);
        (void)hipStreamWaitEvent(aux_stream, ev_ready[0], 0);
        launch_shared(sh_base, aux_stream);
    }
    if (router257_f16 != nullptr) {
        q4_tp2_moe_router_f16_wmma(x_bf16, router257_f16, top_ids, top_w, sh_gate, M, D, experts, 8u, 8u, stream);
    }

    /* 2. Parallel 3-pass route (fast 32-seg parallel-atomic route for M>=1024 & experts<=256). */
    const int *pick = reinterpret_cast<const int *>(top_ids);
    const bool use_rot1w = (M >= 1024u);
    if (M >= 1024u && experts <= 256u) {
        q4_tp2_p6_route_hist_k<<<kP6RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
            pick, (int)pairs, (int)experts, seg_cnt);
        q4_tp2_p6_route_scan_k<<<1u, 256u, 0u, stream>>>(
            seg_cnt, (int)experts, (int)moe_bm, items, item_count, (int)max_items);
        if (use_bm128) {
            q4_tp2_p6_route_scatter_k<true><<<kP6RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
                pick, (int)pairs, (int)experts, seg_cnt, members, inv_pos);
        } else {
            q4_tp2_p6_route_scatter_k<false><<<kP6RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
                pick, (int)pairs, (int)experts, seg_cnt, members, nullptr);
        }
    } else {
        q4_tp2_sp_route_hist_k<<<tf::exl3::kW8RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
            pick, (int)pairs, (int)experts, seg_cnt);
        q4_tp2_sp_route_scan_k<<<1u, 256u, (size_t)3u * experts * sizeof(int), stream>>>(
            seg_cnt, (int)experts, (int)moe_bm, items, item_count, (int)max_items);
        q4_tp2_sp_route_scatter_k<<<tf::exl3::kW8RouteSegs, 256u, (size_t)(experts + 512u) * sizeof(int), stream>>>(
            pick, (int)pairs, (int)experts, seg_cnt, members, inv_pos);
    }

    /* 3 & 4. Single-load rot_in_1w + 512T BN=256 Gate/Up (1x xg_q/xu_q read!) + SwiGLU silu_rot_in. */
    const int use_pipe = (has_aux && n_slabs >= 2u && num_slices >= 2u) ? 1 : 0;
    const uint32_t active_slabs = use_pipe ? n_slabs : 1u;
    uint16_t *yexp_p[2] = {nullptr, nullptr};
    int *acc_p[2] = {nullptr, nullptr};
    uint8_t *ovf_row_p[2] = {nullptr, nullptr};
    unsigned int *ovf_cnt_p[2] = {nullptr, nullptr};
    tf::exl3::W8OvfEntry *ovf_log_p[2] = {nullptr, nullptr};
    for (uint32_t b = 0u; b < active_slabs; ++b) {
        if (use_bm128) {
            yexp_p[b] = (uint16_t *)(sc->arena + slab_start + (size_t)b * slab_b);
        } else {
            const size_t zbase = slab_start + (size_t)b * zero_b;
            acc_p[b] = (int *)(sc->arena + zbase);
            ovf_row_p[b] = (uint8_t *)(sc->arena + zbase + acc_b);
            ovf_cnt_p[b] = (unsigned int *)(sc->arena + zbase + acc_b + row_b);
            ovf_log_p[b] = (tf::exl3::W8OvfEntry *)(sc->arena + slab_start + (size_t)active_slabs * zero_b + (size_t)b * ovf_b);
        }
    }
    const int overlap_zero = (!use_bm128 && sh_early && has_aux
                              && (slab_start >= after_p1 || (slab_start + (size_t)active_slabs * zero_b <= (size_t)((uint8_t *)g_out - sc->arena)))) ? 1 : 0;

    if (!use_rot1w) {
        tf::exl3::Exl3W4A8MoeRotInTokArgs ria{};
        ria.x = x_bf16; ria.pick = pick; ria.inv_pos = inv_pos;
        ria.suh_g = (const __half *)exp_g_suh; ria.suh_u = (const __half *)exp_u_suh;
        ria.xg_q = xg_q; ria.xg_scale = xg_sc; ria.xg_sum = xg_sm;
        ria.xu_q = xu_q; ria.xu_scale = xu_sc; ria.xu_sum = xu_sm;
        ria.M = (int)M; ria.K = (int)D; ria.experts = (int)experts;
        ria.pick_stride = 8; ria.top_k = 8; ria.m0 = 0;
        q4_tp2_sp_moe_rot_in_tok_k<<<M, 64u, 0, stream>>>(ria);
    } else {
        Q4Tp2P5MoeRotIn1wArgs ria{};
        ria.x_bf16 = x_bf16; ria.members = members; ria.items = items; ria.item_count = item_count;
        ria.suh_g = (const __half *)exp_g_suh; ria.suh_u = (const __half *)exp_u_suh;
        ria.xg_q = xg_q; ria.xg_scale = xg_sc; ria.xg_sum = xg_sm;
        ria.xu_q = xu_q; ria.xu_scale = xu_sc; ria.xu_sum = xu_sm;
        ria.K = (int)D; ria.item_start = 0;
        const uint32_t rot_gx = use_bm128 ? 1u : 2u;
        q4_tp2_p5_moe_rot_in_1w_k<<<dim3(rot_gx, max_items, 1u), 256u, 0, stream>>>(ria);
    }
    if (overlap_zero && slab_start >= after_p1) {
        (void)hipMemsetAsync(sc->arena + slab_start, 0, (size_t)active_slabs * zero_b, aux_stream);
        (void)hipEventRecord(ev_free[1], aux_stream);
    }
    tf::exl3::Exl3W4A8MoeGateUpSplitArgs gua{};
    gua.xg_q = xg_q; gua.xg_scale = xg_sc; gua.xg_sum = xg_sm;
    gua.xu_q = xu_q; gua.xu_scale = xu_sc; gua.xu_sum = xu_sm;
    gua.tg_base = (const uint32_t *)exp_g_tr; gua.tu_base = (const uint32_t *)exp_u_tr;
    gua.stride_e = (long long)(gu_stride_bytes / 4u);
    gua.stride_k = (long long)((inter_local / 4u) * gu_halves);
    gua.stride_nb = (long long)(32u * gu_halves);
    gua.items = items; gua.item_count = item_count;
    gua.svh_g = (const __half *)exp_g_svh; gua.svh_u = (const __half *)exp_u_svh;
    gua.g_out = g_out; gua.u_out = u_out;
    gua.K = (int)D; gua.N = (int)inter_local; gua.item_start = 0;
    if (use_gu256) {
        const dim3 gu_grid(2u, max_items, 1u);
        if (gu_halves == 8u) q4_tp2_p13_moe_gu_128x256_nt_k8<<<gu_grid, 256u, 0, stream>>>(gua);
        else                 q4_tp2_p13_moe_gu_128x256_nt_k10<<<gu_grid, 256u, 0, stream>>>(gua);
    } else {
        const dim3 gu_grid(2u * (inter_local / 128u), max_items, 1u);
        if (use_bm128) {
            if (gu_halves == 8u) q4_tp2_p13_moe_gu_split_bm128_k8<<<gu_grid, 256u, 0, stream>>>(gua);
            else                 q4_tp2_p13_moe_gu_split_bm128_k10<<<gu_grid, 256u, 0, stream>>>(gua);
        } else {
            if (gu_halves == 8u) q4_tp2_sp_moe_gu_split_k8<<<gu_grid, 256u, 0, stream>>>(gua);
            else                 q4_tp2_sp_moe_gu_split_k10<<<gu_grid, 256u, 0, stream>>>(gua);
        }
    }
    if (overlap_zero && slab_start < after_p1) {
        (void)hipEventRecord(ev_ready[1], stream);
        (void)hipStreamWaitEvent(aux_stream, ev_ready[1], 0);
        (void)hipMemsetAsync(sc->arena + slab_start, 0, (size_t)active_slabs * zero_b, aux_stream);
        (void)hipEventRecord(ev_free[1], aux_stream);
    }

    tf::exl3::Exl3W4A8MoeSiluRotArgs sra{};
    sra.g_in = g_out; sra.u_in = u_out; sra.items = items; sra.item_count = item_count;
    sra.suh_d = (const __half *)exp_d_suh;
    sra.dst_q = xd_q; sra.dst_scale = xd_sc; sra.dst_sum = xd_sm;
    sra.N = (int)inter_local; sra.limit = 0.0f; sra.act_mode = 3; sra.item_start = 0;
    q4_tp2_sp_moe_silu_rot_in_k<<<dim3(moe_bm / 8u, max_items, 1u), 256u, 0, stream>>>(sra);

    if (overlap_zero) {
        (void)hipStreamWaitEvent(stream, ev_free[1], 0);
    } else if (!use_bm128) {
        (void)hipMemsetAsync(sc->arena + slab_start, 0, (size_t)active_slabs * zero_b, stream);
        if (sh_early && has_aux) {
            (void)hipEventRecord(ev_free[1], aux_stream);
            (void)hipStreamWaitEvent(stream, ev_free[1], 0);
        }
    } else if (sh_early && has_aux && !use_pipe) {
        (void)hipEventRecord(ev_free[1], aux_stream);
        (void)hipStreamWaitEvent(stream, ev_free[1], 0);
    }
    if (!sh_early) {
        if (has_aux) {
            (void)hipEventRecord(ev_ready[0], stream);
            (void)hipStreamWaitEvent(aux_stream, ev_ready[0], 0);
            launch_shared(sh_base, aux_stream);
        } else {
            launch_shared(sh_base, stream);
        }
    }

    Q4Tp2P13MoeDownYexpArgs dy{};
    dy.xd_q = xd_q; dy.xd_scale = xd_sc; dy.xd_sum = xd_sm;
    dy.td_base = (const uint32_t *)exp_d_tr;
    dy.stride_e = (long long)(dn_stride_bytes / 4u);
    dy.stride_k = (long long)((D / 4u) * dn_halves);
    dy.stride_nb = (long long)(32u * dn_halves);
    dy.items = items; dy.item_count = item_count;
    dy.svh_d = (const __half *)exp_d_svh;
    dy.K = (int)inter_local; dy.D = (int)D; dy.pairs = (int)pairs; dy.item_start = 0;

    Q4Tp2P5MoeDownAccI32Args da{};
    da.xd_q = xd_q; da.xd_scale = xd_sc; da.xd_sum = xd_sm;
    da.td_base = (const uint32_t *)exp_d_tr;
    da.stride_e = (long long)(dn_stride_bytes / 4u);
    da.stride_k = (long long)((D / 4u) * dn_halves);
    da.stride_nb = (long long)(32u * dn_halves);
    da.items = items; da.item_count = item_count;
    da.members = members; da.wts = top_w;
    da.svh_d = (const __half *)exp_d_svh;
    da.K = (int)inter_local; da.D = (int)D; da.M = (int)M; da.item_start = 0;

    const uint32_t half_M = (M + 1u) >> 1u;
    const uint32_t wgs_max = use_bm128 ? ((half_M + 7u) >> 3u) : half_M;
    const uint32_t pipe_cap = use_bm128 ? 32u : 24u;
    const uint32_t rs_wgs_pipe = (wgs_max < pipe_cap) ? wgs_max : pipe_cap;
    const uint32_t rs_wgs_last = (wgs_max < 64u) ? wgs_max : 64u;
    const uint32_t rs_wgs_seq  = (wgs_max < 32u) ? wgs_max : 32u;

    for (uint32_t sidx = 0u, nb0 = 0u; sidx < num_slices; ++sidx, nb0 += nb_slice) {
        const uint32_t cur_nb = (nb_d - nb0 < nb_slice) ? (nb_d - nb0) : nb_slice;
        const uint32_t b = use_pipe ? (sidx & 1u) : 0u;
        const int is_last = (sidx + 1u == num_slices) ? 1 : 0;
        const uint32_t zero_nb = (sidx + active_slabs < num_slices) ? cur_nb : 0u;

        if (use_pipe && sidx >= n_slabs) {
            (void)hipStreamWaitEvent(stream, ev_free[b], 0);
        }
        if (use_bm128) {
            dy.y_exp = yexp_p[b]; dy.nb0 = (int)nb0;
            const dim3 dgrid(cur_nb, max_items, 1u);
            if (dn_halves == 8u) q4_tp2_p13_moe_down_yexp_bm128_k8<<<dgrid, 256u, 0, stream>>>(dy);
            else                 q4_tp2_p13_moe_down_yexp_bm128_k10<<<dgrid, 256u, 0, stream>>>(dy);
        } else {
            da.acc = acc_p[b]; da.ovf_log = ovf_log_p[b];
            da.ovf_row = ovf_row_p[b]; da.ovf_count = ovf_cnt_p[b];
            da.nb0 = (int)nb0; da.slice_idx = (int)sidx;
            const dim3 dgrid(cur_nb >> 1u, max_items, 1u);
            if (dn_halves == 8u) q4_tp2_p5_moe_down_acc_i32_256x256_k8<<<dgrid, 512u, 0, stream>>>(da);
            else                 q4_tp2_p5_moe_down_acc_i32_256x256_k10<<<dgrid, 512u, 0, stream>>>(da);
        }

        auto launch_combine = [&](uint32_t wgs, hipStream_t cs, int last_flag) {
            if (use_bm128) {
                q4_tp2_p13_moe_gather_combine_rs_k<false, true><<<wgs, 256u, 0, cs>>>(
                    yexp_p[b], inv_pos, top_w, y_shared, sh_gate,
                    local_out_f32, peer_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done,
                    rank, slot_u16, M, D, pairs, nb0, cur_nb, last_flag
                );
            } else {
                q4_tp2_p5_moe_combine_rs_i8g16_k<true, true><<<wgs, 256u, 0, cs>>>(
                    acc_p[b], ovf_log_p[b], ovf_row_p[b], ovf_cnt_p[b], y_shared, sh_gate,
                    local_out_f32, peer_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done,
                    rank, slot_u16, M, D, nb0, cur_nb, sidx, zero_nb, last_flag
                );
            }
        };
        if (use_pipe) {
            if (!is_last) {
                (void)hipEventRecord(ev_ready[b], stream);
                (void)hipStreamWaitEvent(aux_stream, ev_ready[b], 0);
                launch_combine(rs_wgs_pipe, aux_stream, 0);
                (void)hipEventRecord(ev_free[b], aux_stream);
            } else {
                (void)hipStreamWaitEvent(stream, ev_free[(sidx - 1u) & 1u], 0);
                launch_combine(rs_wgs_last, stream, 1);
            }
        } else {
            if (has_aux && sidx == 0u) {
                (void)hipEventRecord(ev_free[0], aux_stream);
                (void)hipStreamWaitEvent(stream, ev_free[0], 0);
            }
            launch_combine(rs_wgs_seq, stream, is_last);
        }
    }
    return 1;
}

#endif /* Q4_TP2_PREFILL_MOE_SP_HPP */
