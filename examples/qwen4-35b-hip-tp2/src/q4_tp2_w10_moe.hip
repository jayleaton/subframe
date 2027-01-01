/*
 * q4_tp2_w10_moe.hip — TP=2 Wave 10 EXL3 MoE Decode (M=1, 2 launches) & Low-VGPR GFX12 WMMA Verify (M=2..64).
 *   - Compact 3-bucket router worklist (shared first, heavy routed next, single-row routed last, chunk=16).
 *   - Specialized per-(K2_routed, K2_shared) WN=8/WK=1/NT=1 kernels: zero spills, 16 waves/SIMD.
 *   - Adaptive SK split gate/up (SK=4 for M<=24, SK=2 for M<=48, SK=1 split for M>48; z_gu L2-resident) +
 *     1x-weight-read 257-WG router257 GEMM.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include <cstdio>
#include <cstdlib>
#include "q4_w10_api.hpp"
#include "exl3/experts_m1.hpp"
#include "exl3/experts_fused_m5.hpp"
#include "q4_tp2_moe_verify_bodies.hpp"
#include "q4_tp2_moe_fused.hpp"
#include "q4_tp2_moe_router.hpp"

extern void q4_tp2_dense_f16_wmma(
    const uint16_t *x_bf16, const uint16_t *w_f16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream);

void q4_tp2_moe_router257_f16(
    const uint16_t *x_bf16, const uint16_t *w_f16, float *y_f32,
    uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
) {
    if (K == 2048u && M <= 64u) {
        const uint32_t gx = (N + 15u) / 16u;
        const uint32_t gy = (M + 15u) / 16u;
        q4_tp2_moe::q4_tp2_router257_k2048_f16_k<1><<<dim3(gx, gy, 1u), 256u, 0, stream>>>(x_bf16, w_f16, y_f32, M, N);
        return;
    }
    q4_tp2_dense_f16_wmma(x_bf16, w_f16, y_f32, 1, M, K, N, stream);
}

template <int THREADS, int NWORDS>
__global__ void __launch_bounds__(THREADS)
q4_tp2_moe_select_compact_k(
    const float *__restrict__ logits, float *__restrict__ wts,
    int *__restrict__ members, uint32_t *__restrict__ work_items, int *__restrict__ work_meta,
    int M, int E, int top_k, int include_shared, int chunk
) {
    __shared__ q4_tp2_moe::RouterCompactSm<NWORDS> sm;
    q4_tp2_moe::router_select_group_compact<THREADS, NWORDS>(
        sm, logits, wts, members, work_items, work_meta, M, E, top_k, include_shared, chunk);
}

extern "C" __global__ void __launch_bounds__(256)
q4_w10_moe_gateup_fused_m1_k(tf_exl3::Exl3FusedGateUpM1Args a) {
    tf_exl3::moe_gateup_fused_m1_body(a);
}

extern "C" __global__ void __launch_bounds__(128)
q4_w10_moe_down_sk2_combine_m1_k(tf_exl3::Exl3DownSk2CombineM1Args a) {
    tf_exl3::moe_down_sk2_combine_m1_body(a);
}

#if TF_DEVICE_WMMA_GFX12
#define Q4_MOE_GFX12_OR_TRAP(call_) call_
#else
#define Q4_MOE_GFX12_OR_TRAP(call_) do { (void)a; __builtin_trap(); } while (0)
#endif

#define Q4_DEF_MOE_VER_PAIR(KR_, KS_) \
    extern "C" __global__ void __launch_bounds__(256) \
    q4_tp2_moe_gu_sk_k##KR_##_##KS_(q4_tp2_moe::GateUpVerifyArgs a) { \
        Q4_MOE_GFX12_OR_TRAP((q4_tp2_moe::gateup_sk_split_body<KR_, KS_>(a))); \
    } \
    extern "C" __global__ void __launch_bounds__(512) \
    q4_tp2_moe_gu_f1_k##KR_##_##KS_(q4_tp2_moe::GateUpVerifyArgs a) { \
        Q4_MOE_GFX12_OR_TRAP((q4_tp2_moe::gateup_fused_sk1_body<KR_, KS_>(a))); \
    } \
    extern "C" __global__ void __launch_bounds__(512) \
    q4_tp2_moe_dn_v2_k##KR_##_##KS_(q4_tp2_moe::DownVerifyArgs a) { \
        Q4_MOE_GFX12_OR_TRAP((q4_tp2_moe::down_verify_body_v2<KR_, KS_>(a))); \
    } \
    extern "C" __global__ void __launch_bounds__(256) \
    q4_tp2_moe_fused_m8_k##KR_##_##KS_(q4_tp2_moe::FusedMoeM8Args a) { \
        Q4_MOE_GFX12_OR_TRAP((q4_tp2_moe::moe_fused_m8_body<KR_, KS_, 4>(a))); \
    }

Q4_DEF_MOE_VER_PAIR(8, 16)
Q4_DEF_MOE_VER_PAIR(10, 16)
Q4_DEF_MOE_VER_PAIR(8, 12)
Q4_DEF_MOE_VER_PAIR(10, 12)
Q4_DEF_MOE_VER_PAIR(8, 8)
#undef Q4_DEF_MOE_VER_PAIR
#undef Q4_MOE_GFX12_OR_TRAP

static inline size_t q4_w10_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline uint32_t q4_w10_pick_sk(uint32_t k, uint32_t max_slice) {
    const uint32_t cands[4] = { 4u, 2u, 1u, 8u };
    for (int i = 0; i < 4; ++i) {
        uint32_t sk = cands[i];
        if ((k % (sk * 128u)) == 0u && (k / sk) <= max_slice) return sk;
    }
    return 1u;
}

void q4_w10_moe_decode_m1(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    const uint32_t inter = tbl->inter_local;
    const uint32_t slots = top_k + 1u;
    const uint32_t sk_gu = q4_w10_pick_sk(d, 2048u);

    size_t off = 0u;
    int *pick = (int *)(sc->arena + off); off += q4_w10_align256(slots * sizeof(int));
    float *wts = (float *)(sc->arena + off); off += q4_w10_align256(slots * sizeof(float));
    float *z_gu = (float *)(sc->arena + off); off += q4_w10_align256((size_t)2u * sk_gu * slots * inter * sizeof(float));
    __half *xd = (__half *)(sc->arena + off); off += q4_w10_align256((size_t)slots * inter * sizeof(__half));
    float *z_down = (float *)(sc->arena + off);

    tf_exl3::Exl3FusedGateUpM1Args ga{};
    ga.logits = logits257;
    ga.x = x_bf16;
    ga.suh_g = (const __half *)tbl->suh_g;
    ga.suh_u = (const __half *)tbl->suh_u;
    ga.tp_g = tbl->tp_g;
    ga.tp_u = tbl->tp_u;
    ga.k2_g = tbl->k2_g;
    ga.k2_u = tbl->k2_u;
    ga.pick = pick;
    ga.wts = wts;
    ga.z_gu = z_gu;
    ga.svh_g = (const __half *)tbl->svh_g;
    ga.svh_u = (const __half *)tbl->svh_u;
    ga.suh_d = (const __half *)tbl->suh_d;
    ga.xd = xd;
    ga.flags = sc->exl3_flags;
    ga.x_kind = 2; /* BF16 */
    ga.E = (int)experts;
    ga.top_k = (int)top_k;
    ga.include_shared = 1;
    ga.K = (int)d;
    ga.N = (int)inter;
    ga.SK = (int)sk_gu;
    ga.strips = 0;
    ga.limit = 0.0f;
    q4_w10_moe_gateup_fused_m1_k<<<dim3(inter / 128u, slots, sk_gu * 2u), 256u, 0, stream>>>(ga);

    tf_exl3::Exl3DownSk2CombineM1Args da{};
    da.xd = xd;
    da.tp_d = tbl->tp_d;
    da.k2_d = tbl->k2_d;
    da.svh_d = (const __half *)tbl->svh_d;
    da.pick = pick;
    da.wts = wts;
    da.z_down = z_down;
    da.flags = sc->exl3_flags;
    da.out = out;
    da.y_kind = out_is_f32 ? 0 : 2;
    da.I = (int)inter;
    da.D = (int)d;
    da.slots = (int)slots;
    da.strips = 0;
    q4_w10_moe_down_sk2_combine_m1_k<<<dim3(d / 128u, slots, 2u), 128u, 0, stream>>>(da);
}

static void q4_tp2_moe_decode_verify_impl(
    const float *logits257, const uint16_t *w_router_f16, float *router_out_f32,
    const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc,
    uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch,
    uint32_t *p2p_block_done, size_t p2p_slot_u16, const uint32_t *d_actual_M,
    int router_already_done, hipStream_t stream
) {
    const uint32_t inter = tbl->inter_local;
    const uint32_t slots = top_k + 1u;
    const uint32_t pairs = rows * slots;
    const uint32_t e_tot = experts + 1u;
    const uint32_t max_u = (e_tot < pairs) ? e_tot : pairs;
    const uint32_t chunk = (rows > 16u) ? 16u : 0u;
    const uint32_t xcap = (chunk != 0u) ? (pairs / chunk + 8u) : 0u;
    const uint32_t max_no_chunk = (e_tot < 1u + rows * top_k) ? e_tot : (1u + rows * top_k);
    const uint32_t grid_y = (chunk != 0u) ? (max_u + xcap) : max_no_chunk;
    const uint32_t kr_gu = tbl->gu_halves, ks_gu = tbl->sh_gu_halves;
    const uint32_t kr_dn = tbl->dn_halves, ks_dn = tbl->sh_dn_halves;
    const bool use_fused_m8 = (rows <= 8u && out_is_f32 != 0 && inter == 256u && d == 2048u && top_k == 8u
        && kr_gu == kr_dn && ks_gu == ks_dn && sc->exl3_flags != nullptr);
    const bool use_gu_f1 = false;
    uint32_t sk_gu = 4u;
    while (sk_gu > 1u && (d % (sk_gu * 128u)) != 0u) sk_gu >>= 1u;

    size_t off = 0u;
    float *wts = (float *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(float));
    int *members = (int *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(int));
    uint32_t *work_items = (uint32_t *)(sc->arena + off); off += q4_w10_align256(grid_y * sizeof(uint32_t));
    int *work_meta = (int *)(sc->arena + off); off += q4_w10_align256(sizeof(int));
    float *z_gu = (float *)(sc->arena + off); off += q4_w10_align256((size_t)2u * sk_gu * pairs * inter * sizeof(float));
    __half *xd = (__half *)(sc->arena + off); off += q4_w10_align256((size_t)pairs * inter * sizeof(__half));
    __half *y_out = (__half *)(sc->arena + off);

    if (router_already_done) {
        /* Fused into preceding MoE HC kernel (wts, members, work_items, work_meta ready). */
    } else if (w_router_f16 != nullptr && router_out_f32 != nullptr && d == 2048u && rows <= 64u
        && experts == 256u && top_k == 8u && inter >= 128u && sc->exl3_flags != nullptr) {
        const uint32_t gx = (experts + 1u + 15u) / 16u;
        unsigned int *rf = &sc->exl3_flags[16383u];
        const uint16_t *xb = static_cast<const uint16_t *>(x_bf16);
        if (rows <= 8u) {
            q4_tp2_moe::q4_tp2_router257_select_k<1024, 1, 2><<<dim3(gx, 1u, 1u), 1024u, 0, stream>>>(
                xb, w_router_f16, router_out_f32, wts, members, work_items, work_meta, rf, rows, experts, top_k, (int)chunk, d_actual_M);
        } else if (rows <= 16u) {
            q4_tp2_moe::q4_tp2_router257_select_k<1024, 1, 4><<<dim3(gx, 1u, 1u), 1024u, 0, stream>>>(
                xb, w_router_f16, router_out_f32, wts, members, work_items, work_meta, rf, rows, experts, top_k, (int)chunk, d_actual_M);
        } else if (rows <= 32u) {
            q4_tp2_moe::q4_tp2_router257_select_k<1024, 2, 8><<<dim3(gx, 1u, 1u), 1024u, 0, stream>>>(
                xb, w_router_f16, router_out_f32, wts, members, work_items, work_meta, rf, rows, experts, top_k, (int)chunk, d_actual_M);
        } else {
            q4_tp2_moe::q4_tp2_router257_select_k<1024, 2, 16><<<dim3(gx, 2u, 1u), 1024u, 0, stream>>>(
                xb, w_router_f16, router_out_f32, wts, members, work_items, work_meta, rf, rows, experts, top_k, (int)chunk, d_actual_M);
        }
    } else {
        if (w_router_f16 != nullptr && router_out_f32 != nullptr) {
            q4_tp2_moe_router257_f16(static_cast<const uint16_t *>(x_bf16), w_router_f16, router_out_f32, rows, d, experts + 1u, stream);
        }
        const uint32_t r_bits = (top_k == 8u) ? (rows * 8u) : pairs;
        if (r_bits <= 64u) {
            q4_tp2_moe_select_compact_k<512, 2><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
                logits257, wts, members, work_items, work_meta,
                (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        } else if (r_bits <= 128u) {
            q4_tp2_moe_select_compact_k<512, 4><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
                logits257, wts, members, work_items, work_meta,
                (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        } else if (r_bits <= 256u) {
            q4_tp2_moe_select_compact_k<1024, 8><<<dim3(1u, 1u, 1u), 1024u, 0, stream>>>(
                logits257, wts, members, work_items, work_meta,
                (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        } else if (r_bits <= 512u) {
            q4_tp2_moe_select_compact_k<1024, 16><<<dim3(1u, 1u, 1u), 1024u, 0, stream>>>(
                logits257, wts, members, work_items, work_meta,
                (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        } else {
            q4_tp2_moe_select_compact_k<1024, 18><<<dim3(1u, 1u, 1u), 1024u, 0, stream>>>(
                logits257, wts, members, work_items, work_meta,
                (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        }
    }

    if (use_fused_m8) {
        q4_tp2_moe::FusedMoeM8Args fa{};
        fa.x = x_bf16;
        fa.suh_g = (const __half *)tbl->suh_g; fa.suh_u = (const __half *)tbl->suh_u;
        fa.svh_g = (const __half *)tbl->svh_g; fa.svh_u = (const __half *)tbl->svh_u;
        fa.suh_d = (const __half *)tbl->suh_d; fa.svh_d = (const __half *)tbl->svh_d;
        fa.tp_g = tbl->tp_g; fa.tp_u = tbl->tp_u; fa.tp_d = tbl->tp_d;
        fa.members = members; fa.work_items = work_items; fa.work_meta = work_meta;
        fa.z_gu = z_gu; fa.xd = xd; fa.y_out = y_out; fa.out = out; fa.comb_wts = wts;
        fa.flags = sc->exl3_flags;
        fa.p2p_peer_recv = p2p_peer_recv; fa.p2p_peer_flag = p2p_peer_flag;
        fa.p2p_dev_epoch = p2p_dev_epoch; fa.p2p_block_done = p2p_block_done;
        fa.p2p_slot_u16 = p2p_slot_u16; fa.d_p2p_rows = d_actual_M;
        fa.P = (int)pairs; fa.p2p_rows = (int)rows;
        if (kr_gu == 8u && ks_gu == 16u)       q4_tp2_moe_fused_m8_k8_16<<<256u, 256u, 0, stream>>>(fa);
        else if (kr_gu == 10u && ks_gu == 16u) q4_tp2_moe_fused_m8_k10_16<<<256u, 256u, 0, stream>>>(fa);
        else if (kr_gu == 8u && ks_gu == 12u)  q4_tp2_moe_fused_m8_k8_12<<<256u, 256u, 0, stream>>>(fa);
        else if (kr_gu == 10u && ks_gu == 12u) q4_tp2_moe_fused_m8_k10_12<<<256u, 256u, 0, stream>>>(fa);
        else if (kr_gu == 8u && ks_gu == 8u)   q4_tp2_moe_fused_m8_k8_8<<<256u, 256u, 0, stream>>>(fa);
        else { std::fprintf(stderr, "q4_tp2_moe_verify: unsupported fused halves (%u, %u)\n", kr_gu, ks_gu); std::abort(); }
        return;
    }

    q4_tp2_moe::GateUpVerifyArgs ga{};
    ga.x = x_bf16;
    ga.suh_g = (const __half *)tbl->suh_g;
    ga.suh_u = (const __half *)tbl->suh_u;
    ga.tp_g = tbl->tp_g;
    ga.tp_u = tbl->tp_u;
    ga.k2_g = tbl->k2_g;
    ga.k2_u = tbl->k2_u;
    ga.members = members;
    ga.work_items = work_items;
    ga.work_meta = work_meta;
    ga.z_gu = z_gu;
    ga.x_kind = 2;
    ga.K = (int)d;
    ga.N = (int)inter;
    ga.P = (int)pairs;
    ga.SK = (int)sk_gu;
    ga.slots = (int)slots;
    ga.top_k = (int)top_k;
    ga.svh_g = (const __half *)tbl->svh_g;
    ga.svh_u = (const __half *)tbl->svh_u;
    ga.suh_d = (const __half *)tbl->suh_d;
    ga.xd = xd;
    ga.flags = sc->exl3_flags;
    ga.limit = 0.0f;

    q4_tp2_moe::DownVerifyArgs da{};
    da.tp_d = tbl->tp_d;
    da.k2_d = tbl->k2_d;
    da.svh_d = (const __half *)tbl->svh_d;
    da.members = members;
    da.work_items = work_items;
    da.work_meta = work_meta;
    da.y_out = y_out;
    da.I = (int)inter;
    da.D = (int)d;
    da.P = (int)pairs;
    da.slots = (int)slots;
    da.top_k = (int)top_k;
    da.xd = xd;
    da.out = out;
    da.flags = sc->exl3_flags;
    da.comb_wts = wts;
    da.out_kind = out_is_f32 ? 0 : 2;
    da.p2p_peer_recv = p2p_peer_recv;
    da.p2p_peer_flag = p2p_peer_flag;
    da.p2p_dev_epoch = p2p_dev_epoch;
    da.p2p_block_done = p2p_block_done;
    da.p2p_slot_u16 = p2p_slot_u16;
    da.p2p_rows = (int)rows;
    da.d_p2p_rows = d_actual_M;

    if (inter != 256u || (d & 255u) != 0u) {
        std::fprintf(stderr, "q4_tp2_moe_verify: unsupported inter=%u d=%u\n", inter, d);
        std::abort();
    }
    const dim3 gu_grid = use_gu_f1 ? dim3(1u, grid_y, 1u) : dim3(inter / 128u, grid_y, sk_gu * 2u);
    const dim3 dn_grid(d / 256u, grid_y, 1u);

#define Q4_LAUNCH_GU(KR_, KS_) \
    do { \
        if (use_gu_f1) q4_tp2_moe_gu_f1_k##KR_##_##KS_<<<gu_grid, 512u, 0, stream>>>(ga); \
        else q4_tp2_moe_gu_sk_k##KR_##_##KS_<<<gu_grid, 256u, 0, stream>>>(ga); \
    } while (0)
#define Q4_LAUNCH_DN(KR_, KS_) \
    q4_tp2_moe_dn_v2_k##KR_##_##KS_<<<dn_grid, 512u, 0, stream>>>(da)

    if (kr_gu == 8u && ks_gu == 16u)       Q4_LAUNCH_GU(8, 16);
    else if (kr_gu == 10u && ks_gu == 16u) Q4_LAUNCH_GU(10, 16);
    else if (kr_gu == 8u && ks_gu == 12u)  Q4_LAUNCH_GU(8, 12);
    else if (kr_gu == 10u && ks_gu == 12u) Q4_LAUNCH_GU(10, 12);
    else if (kr_gu == 8u && ks_gu == 8u)   Q4_LAUNCH_GU(8, 8);
    else { std::fprintf(stderr, "q4_tp2_moe_verify: unsupported gu halves (%u, %u)\n", kr_gu, ks_gu); std::abort(); }

    if (kr_dn == 8u && ks_dn == 16u)       Q4_LAUNCH_DN(8, 16);
    else if (kr_dn == 10u && ks_dn == 16u) Q4_LAUNCH_DN(10, 16);
    else if (kr_dn == 8u && ks_dn == 12u)  Q4_LAUNCH_DN(8, 12);
    else if (kr_dn == 10u && ks_dn == 12u) Q4_LAUNCH_DN(10, 12);
    else if (kr_dn == 8u && ks_dn == 8u)   Q4_LAUNCH_DN(8, 8);
    else { std::fprintf(stderr, "q4_tp2_moe_verify: unsupported dn halves (%u, %u)\n", kr_dn, ks_dn); std::abort(); }

#undef Q4_LAUNCH_GU
#undef Q4_LAUNCH_DN
}

void q4_w10_moe_decode_verify(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    q4_tp2_moe_decode_verify_impl(
        logits257, nullptr, nullptr, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc,
        nullptr, nullptr, nullptr, nullptr, 0u, nullptr, 0, stream);
}

void q4_tp2_w10_moe_decode_verify_p2p(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc,
    uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch,
    uint32_t *p2p_block_done, size_t p2p_slot_u16, hipStream_t stream
) {
    q4_tp2_moe_decode_verify_impl(
        logits257, nullptr, nullptr, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc,
        p2p_peer_recv, p2p_peer_flag, p2p_dev_epoch, p2p_block_done, p2p_slot_u16, nullptr, 0, stream);
}

void q4_tp2_w10_moe_router_verify(
    const uint16_t *w_router_f16, float *router_out_f32, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc,
    uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch,
    uint32_t *p2p_block_done, size_t p2p_slot_u16, const uint32_t *d_actual_M, hipStream_t stream
) {
    q4_tp2_moe_decode_verify_impl(
        router_out_f32, w_router_f16, router_out_f32, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc,
        p2p_peer_recv, p2p_peer_flag, p2p_dev_epoch, p2p_block_done, p2p_slot_u16, d_actual_M, 0, stream);
}

void q4_tp2_w10_moe_verify_routed(
    const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc,
    uint16_t *p2p_peer_recv, uint32_t *p2p_peer_flag, uint32_t *p2p_dev_epoch,
    uint32_t *p2p_block_done, size_t p2p_slot_u16, const uint32_t *d_actual_M, hipStream_t stream
) {
    q4_tp2_moe_decode_verify_impl(
        nullptr, nullptr, nullptr, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc,
        p2p_peer_recv, p2p_peer_flag, p2p_dev_epoch, p2p_block_done, p2p_slot_u16, d_actual_M, 1, stream);
}
