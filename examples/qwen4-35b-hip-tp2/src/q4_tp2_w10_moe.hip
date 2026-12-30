/*
 * q4_tp2_w10_moe.hip — TP=2 Wave 10 EXL3 MoE Decode (M=1, 2 launches) & Chunked Verify (M=2..64, 3 launches).
 * Splits heavy experts (especially shared expert with 32/64 rows at c=4/c=8) into 8-row xitems chunks
 * across gridDim.y using the fast 256T m4 kernel so all 64 CUs stay busy without stranding 1 WG.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/experts_m1.hpp"
#include "exl3/experts_fused_m5.hpp"
#include "q4_tp2_moe_verify.hpp"

template <int NWORDS>
__global__ void __launch_bounds__(512)
q4_tp2_moe_select_group_k(
    const float *__restrict__ logits, int *__restrict__ pick, float *__restrict__ wts,
    int *__restrict__ uids, int *__restrict__ ucount, int *__restrict__ members,
    int M, int E, int top_k, int include_shared, int maxm, int *__restrict__ xitems, int chunk
) {
    __shared__ q4_tp2_moe::RouterChunkSm<NWORDS> sm;
    q4_tp2_moe::router_select_group_chunked<512, NWORDS>(
        sm, logits, pick, wts, uids, ucount, members, M, E, top_k, include_shared, maxm, xitems, chunk);
}

extern "C" __global__ void __launch_bounds__(256)
q4_w10_moe_gateup_fused_m1_k(tf_exl3::Exl3FusedGateUpM1Args a) {
    tf_exl3::moe_gateup_fused_m1_body(a);
}

extern "C" __global__ void __launch_bounds__(128)
q4_w10_moe_down_sk2_combine_m1_k(tf_exl3::Exl3DownSk2CombineM1Args a) {
    tf_exl3::moe_down_sk2_combine_m1_body(a);
}

#if defined(__GFX11__) || defined(__GFX12__)
#define Q4_W10_MOE_V_LB(T_) __launch_bounds__(T_) __attribute__((amdgpu_waves_per_eu(8)))
#else
#define Q4_W10_MOE_V_LB(T_) __launch_bounds__(T_)
#endif

extern "C" __global__ void Q4_W10_MOE_V_LB(256)
q4_tp2_moe_gateup_fused_m4_k(q4_tp2_moe::GateUpVerifyArgs a) {
    q4_tp2_moe::gateup_verify_body<2, 8, 4>(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(256)
q4_tp2_moe_down_fused_m4_k(q4_tp2_moe::DownVerifyArgs a) {
    q4_tp2_moe::down_verify_body<2, 8, 4>(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(512)
q4_tp2_moe_gateup_fused_m16_k(q4_tp2_moe::GateUpVerifyArgs a) {
    q4_tp2_moe::gateup_verify_body<4, 16, 8>(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(512)
q4_tp2_moe_down_fused_m16_k(q4_tp2_moe::DownVerifyArgs a) {
    q4_tp2_moe::down_verify_body<4, 16, 8>(a);
}
#undef Q4_W10_MOE_V_LB

static inline size_t q4_w10_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

static inline uint32_t q4_w10_pick_sk(uint32_t k, uint32_t max_slice) {
    const uint32_t cands[4] = { 4u, 2u, 1u, 8u };
    for (int i = 0; i < 4; ++i) {
        uint32_t sk = cands[i];
        if ((k % (sk * 128u)) == 0u && (k / sk) <= max_slice) return sk;
    }
    return 1u;
}

static inline uint32_t q4_w10_verify_lds(uint32_t slice, uint32_t maxm, uint32_t max_grp, uint32_t max_red) {
    uint32_t g = 8192u / slice;
    if (maxm < g) g = maxm;
    if (max_grp < g) g = max_grp;
    if (g < 1u) g = 1u;
    uint32_t a = g * slice * 2u;
    uint32_t mr = (max_red < maxm) ? max_red : maxm;
    uint32_t b = 4u * mr * 128u * 4u;
    return (a > b) ? a : b;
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

void q4_w10_moe_decode_verify(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    const uint32_t inter = tbl->inter_local;
    const uint32_t slots = top_k + 1u;
    const uint32_t pairs = rows * slots;
    const uint32_t e_tot = experts + 1u;
    const uint32_t max_u = (e_tot < pairs) ? e_tot : pairs;
    const uint32_t chunk = (rows > 8u) ? 8u : 0u;
    const uint32_t xcap = (chunk != 0u) ? (pairs / chunk + 1u) : 0u;
    const uint32_t grid_y = max_u + xcap;
    const uint32_t eff_rows = (chunk != 0u && chunk < rows) ? chunk : rows;
    const uint32_t sk_gu = (rows >= 32u && (d % 256u) == 0u && (d / 2u) <= 1024u)
        ? 2u : q4_w10_pick_sk(d, (eff_rows <= 8u) ? 2048u : 1024u);

    size_t off = 0u;
    int *pick = (int *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(int));
    float *wts = (float *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(float));
    int *uids = (int *)(sc->arena + off); off += q4_w10_align256(e_tot * sizeof(int));
    int *ucount = (int *)(sc->arena + off); off += q4_w10_align256(sizeof(int));
    int *members = (int *)(sc->arena + off); off += q4_w10_align256((size_t)e_tot * rows * sizeof(int));
    int *xitems = nullptr;
    if (xcap != 0u) {
        xitems = (int *)(sc->arena + off);
        off += q4_w10_align256((size_t)(xcap + 1u) * sizeof(int));
    }
    float *z_gu = (float *)(sc->arena + off); off += q4_w10_align256((size_t)2u * sk_gu * pairs * inter * sizeof(float));
    __half *xd = (__half *)(sc->arena + off); off += q4_w10_align256((size_t)pairs * inter * sizeof(__half));
    float *y_out = (float *)(sc->arena + off);

    if (pairs <= 64u) {
        q4_tp2_moe_select_group_k<2><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else if (pairs <= 160u) {
        q4_tp2_moe_select_group_k<5><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else if (pairs <= 320u) {
        q4_tp2_moe_select_group_k<10><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else {
        q4_tp2_moe_select_group_k<18><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    }

    q4_tp2_moe::GateUpVerifyArgs ga{};
    ga.x = x_bf16;
    ga.suh_g = (const __half *)tbl->suh_g;
    ga.suh_u = (const __half *)tbl->suh_u;
    ga.tp_g = tbl->tp_g;
    ga.tp_u = tbl->tp_u;
    ga.k2_g = tbl->k2_g;
    ga.k2_u = tbl->k2_u;
    ga.uids = uids;
    ga.ucount = ucount;
    ga.members = members;
    ga.z_gu = z_gu;
    ga.x_kind = 2;
    ga.K = (int)d;
    ga.N = (int)inter;
    ga.P = (int)pairs;
    ga.SK = (int)sk_gu;
    ga.maxm = (int)rows;
    ga.slots = (int)slots;
    ga.strips = 0;
    ga.svh_g = (const __half *)tbl->svh_g;
    ga.svh_u = (const __half *)tbl->svh_u;
    ga.suh_d = (const __half *)tbl->suh_d;
    ga.xd = xd;
    ga.flags = sc->exl3_flags;
    ga.limit = 0.0f;
    ga.xitems = xitems;
    ga.xcap = (int)xcap;
    ga.chunk = (int)chunk;

    q4_tp2_moe::DownVerifyArgs da{};
    da.z_gu = z_gu;
    da.svh_g = (const __half *)tbl->svh_g;
    da.svh_u = (const __half *)tbl->svh_u;
    da.suh_d = (const __half *)tbl->suh_d;
    da.tp_d = tbl->tp_d;
    da.k2_d = tbl->k2_d;
    da.svh_d = (const __half *)tbl->svh_d;
    da.wts = nullptr;
    da.uids = uids;
    da.ucount = ucount;
    da.members = members;
    da.y_out = y_out;
    da.I = (int)inter;
    da.D = (int)d;
    da.P = (int)pairs;
    da.SK_gu = (int)sk_gu;
    da.maxm = (int)rows;
    da.strips = 0;
    da.limit = 0.0f;
    da.xd = xd;
    da.out = out;
    da.flags = sc->exl3_flags;
    da.comb_wts = wts;
    da.out_kind = out_is_f32 ? 0 : 2;
    da.slots = (int)slots;
    da.xitems = xitems;
    da.xcap = (int)xcap;
    da.chunk = (int)chunk;

    if (eff_rows <= 8u) {
        const uint32_t lds_gu = q4_w10_verify_lds(d / sk_gu, eff_rows, 8u, 4u);
        const uint32_t lds_dn = q4_w10_verify_lds(inter, eff_rows, 8u, 4u);
        q4_tp2_moe_gateup_fused_m4_k<<<dim3(inter / 128u, grid_y, sk_gu * 2u), 256u, lds_gu, stream>>>(ga);
        q4_tp2_moe_down_fused_m4_k<<<dim3(d / 128u, grid_y, 1u), 256u, lds_dn, stream>>>(da);
    } else {
        const uint32_t lds_gu = q4_w10_verify_lds(d / sk_gu, rows, 16u, 8u);
        const uint32_t lds_dn = q4_w10_verify_lds(inter, rows, 16u, 8u);
        q4_tp2_moe_gateup_fused_m16_k<<<dim3(inter / 128u, grid_y, sk_gu * 2u), 512u, lds_gu, stream>>>(ga);
        q4_tp2_moe_down_fused_m16_k<<<dim3(d / 128u, grid_y, 1u), 512u, lds_dn, stream>>>(da);
    }
}
