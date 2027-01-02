/*
 * q4_w10_moe.hip — Wave 10 EXL3 MoE Decode (M=1, 2 launches) & Verify (M=2..16, 3 launches).
 * Routed experts [0..E) and shared expert [E] run fused in the same table (`strips=0`).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/experts_m1.hpp"
#include "exl3/experts_fused_m5.hpp"
#include "exl3/experts_verify.hpp"
#include "exl3/router_select.hpp"
#include "exl3/moe_verify_bodies.hpp"

template <int THREADS, int NWORDS>
__global__ void __launch_bounds__(THREADS)
q4_w10_moe_select_compact_k(
    const float *__restrict__ logits, float *__restrict__ wts,
    int *__restrict__ members, uint32_t *__restrict__ work_items, int *__restrict__ work_meta,
    int M, int E, int top_k, int include_shared, int chunk
) {
    __shared__ tf_exl3::RouterCompactSm<NWORDS> sm;
    tf_exl3::router_select_group_compact<THREADS, NWORDS>(
        sm, logits, wts, members, work_items, work_meta, M, E, top_k, include_shared, chunk);
}

#if TF_DEVICE_WMMA_GFX12
#define Q4_MOE_V2_OR_TRAP(call_) call_
#else
#define Q4_MOE_V2_OR_TRAP(call_) do { (void)a; __builtin_trap(); } while (0)
#endif

#define Q4_DEF_MOE_V2_PAIR(KR_, KS_) \
    extern "C" __global__ void __launch_bounds__(256) \
    q4_w10_moe_gu_sk_k##KR_##_##KS_(tf_exl3::GateUpVerifyArgs a) { \
        Q4_MOE_V2_OR_TRAP((tf_exl3::gateup_sk_split_body<KR_, KS_>(a))); \
    } \
    extern "C" __global__ void __launch_bounds__(256) \
    q4_w10_moe_gu_f1_k##KR_##_##KS_(tf_exl3::GateUpVerifyArgs a) { \
        Q4_MOE_V2_OR_TRAP((tf_exl3::gateup_fused_sk1_body<KR_, KS_>(a))); \
    } \
    extern "C" __global__ void __launch_bounds__(256) \
    q4_w10_moe_dn_v2_k##KR_##_##KS_(tf_exl3::DownVerifyArgs a) { \
        Q4_MOE_V2_OR_TRAP((tf_exl3::down_verify_body_v2<KR_, KS_>(a))); \
    }

Q4_DEF_MOE_V2_PAIR(8, 16)
Q4_DEF_MOE_V2_PAIR(10, 16)
Q4_DEF_MOE_V2_PAIR(8, 12)
Q4_DEF_MOE_V2_PAIR(10, 12)
Q4_DEF_MOE_V2_PAIR(8, 8)
#undef Q4_DEF_MOE_V2_PAIR
#undef Q4_MOE_V2_OR_TRAP

template <int NWORDS>
__global__ void __launch_bounds__(512)
q4_w10_moe_select_group_k(
    const float *__restrict__ logits, int *__restrict__ pick, float *__restrict__ wts,
    int *__restrict__ uids, int *__restrict__ ucount, int *__restrict__ members,
    int M, int E, int top_k, int include_shared, int maxm,
    int *__restrict__ xitems, int chunk
) {
    __shared__ tf_exl3::RouterSelectSm<NWORDS> sm;
    tf_exl3::router_select_group_fast<512, NWORDS>(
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
q4_w10_moe_gateup_fused_m4_k(tf_exl3::Exl3FusedGateUpVerifyArgs a) {
    tf_exl3::moe_gateup_fused_m4_body(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(256)
q4_w10_moe_down_fused_m4_k(tf_exl3::Exl3FusedDownVerifyArgs a) {
    tf_exl3::moe_down_fused_m4_body(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(512)
q4_w10_moe_gateup_fused_m16_k(tf_exl3::Exl3FusedGateUpVerifyArgs a) {
    tf_exl3::moe_gateup_fused_m16_body(a);
}

extern "C" __global__ void Q4_W10_MOE_V_LB(512)
q4_w10_moe_down_fused_m16_k(tf_exl3::Exl3FusedDownVerifyArgs a) {
    tf_exl3::moe_down_fused_m16_body(a);
}
#undef Q4_W10_MOE_V_LB

namespace {

typedef __bf16   r257_bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 r257_f16x8  __attribute__((ext_vector_type(8)));
typedef float    r257_f32x8  __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ r257_f16x8 r257_bf16x8_to_f16x8(const uint4 raw) {
    auto pk = [](uint32_t w) -> uint32_t {
        const float f0 = __builtin_bit_cast(float, w << 16u);
        const float f1 = __builtin_bit_cast(float, w & 0xFFFF0000u);
        return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(f0, f1));
    };
    const uint4 out = { pk(raw.x), pk(raw.y), pk(raw.z), pk(raw.w) };
    return __builtin_bit_cast(r257_f16x8, out);
}
#endif

template <int IS_F16, int MT, int SK>
__global__ void __launch_bounds__(128)
q4_w10_router257_wmma_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_272,
    float          *__restrict__ part_buf,
    uint32_t       *__restrict__ flags,
    float          *__restrict__ out_257,
    uint32_t        M,
    uint32_t        D
) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = MT * 16;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int lane16 = lane & 15;
    const int khalf = lane >> 4;
    const uint32_t nt = blockIdx.x;
    const uint32_t sk = blockIdx.y;
    const uint32_t m0 = blockIdx.z * (uint32_t)BM;
    const uint32_t col = (nt << 4u) + (uint32_t)lane16;

    const uint32_t k_part = D / (uint32_t)SK;
    const uint32_t k_wave = k_part >> 2u;
    const uint32_t k_beg = sk * k_part + (uint32_t)wave * k_wave;
    const uint32_t k_end = k_beg + k_wave;
    const uint16_t *wr = w_272 + (size_t)col * D;

    r257_f32x8 acc[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = r257_f32x8{0, 0, 0, 0, 0, 0, 0, 0};

    uint4 rw_cur = *reinterpret_cast<const uint4 *>(wr + k_beg + (uint32_t)(khalf * 8));
    for (uint32_t k = k_beg; k < k_end; k += 16u) {
        uint4 rw_nxt = rw_cur;
        if (k + 16u < k_end) {
            rw_nxt = *reinterpret_cast<const uint4 *>(wr + k + 16u + (uint32_t)(khalf * 8));
        }
        if constexpr (IS_F16) {
            const r257_f16x8 bv = __builtin_bit_cast(r257_f16x8, rw_cur);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t gr = m0 + (uint32_t)(mt * 16 + lane16);
                const r257_f16x8 av = (gr < M)
                    ? r257_bf16x8_to_f16x8(*reinterpret_cast<const uint4 *>(x_bf16 + (size_t)gr * D + k + (uint32_t)(khalf * 8)))
                    : r257_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[mt]);
            }
        } else {
            const r257_bf16x8 bv = __builtin_bit_cast(r257_bf16x8, rw_cur);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t gr = m0 + (uint32_t)(mt * 16 + lane16);
                const r257_bf16x8 av = (gr < M)
                    ? __builtin_bit_cast(r257_bf16x8, *reinterpret_cast<const uint4 *>(x_bf16 + (size_t)gr * D + k + (uint32_t)(khalf * 8)))
                    : r257_bf16x8{0, 0, 0, 0, 0, 0, 0, 0};
                acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc[mt]);
            }
        }
        rw_cur = rw_nxt;
    }

    __shared__ float s_red[4][BM][16];
    __shared__ int sh_last;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][mt * 16 + khalf * 8 + e][lane16] = acc[mt][e];
        }
    }
    tf_exl3::lds_barrier();

    if constexpr (SK == 1) {
        if (col < 257u) {
            for (int r = wave; r < BM; r += 4) {
                const uint32_t gr = m0 + (uint32_t)r;
                if (gr < M && khalf == 0) {
                    const float tot = (s_red[0][r][lane16] + s_red[1][r][lane16])
                                    + (s_red[2][r][lane16] + s_red[3][r][lane16]);
                    out_257[(size_t)gr * 257u + col] = tot;
                }
            }
        }
    } else {
        const size_t tile_stride = (size_t)BM * 16u;
        float *dst_p = part_buf + ((size_t)nt * SK + sk) * tile_stride;
        for (int idx = tid; idx < BM * 16; idx += 128) {
            const int rr = idx >> 4, cc = idx & 15;
            dst_p[idx] = (s_red[0][rr][cc] + s_red[1][rr][cc]) + (s_red[2][rr][cc] + s_red[3][rr][cc]);
        }
        tf_exl3::lds_barrier();
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const uint32_t prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev == (uint32_t)(SK - 1)) ? 1 : 0;
            if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        tf_exl3::lds_barrier();
        if (!sh_last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        const float *base_p = part_buf + (size_t)nt * SK * tile_stride;
        for (int idx = tid; idx < BM * 16; idx += 128) {
            const int rr = idx >> 4, cc = idx & 15;
            const uint32_t gr = m0 + (uint32_t)rr;
            const uint32_t gc = (nt << 4u) + (uint32_t)cc;
            if (gr < M && gc < 257u) {
                float tot = 0.0f;
#pragma unroll
                for (int s = 0; s < SK; ++s) tot += base_p[(size_t)s * tile_stride + idx];
                out_257[(size_t)gr * 257u + gc] = tot;
            }
        }
    }
#else
    (void)x_bf16; (void)w_272; (void)part_buf; (void)flags; (void)out_257; (void)M; (void)D;
    __builtin_trap();
#endif
}

/* Low-VGPR 16x16 GFX12 FP16 WMMA router257 GEMM (M=2..64, K=2048): 8 waves split K=2048, ~32 VGPRs. */
__global__ void __launch_bounds__(256)
q4_w10_router257_k2048_f16_k(
    const uint16_t *__restrict__ x_bf16,
    const uint16_t *__restrict__ w_f16,
    float          *__restrict__ out_257,
    uint32_t        M
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ float s_red[8][16][16];
    tf_exl3::router257_k2048_f16_body(s_red, x_bf16, w_f16, out_257, M);
#else
    (void)x_bf16; (void)w_f16; (void)out_257; (void)M;
    __builtin_trap();
#endif
}

template <int NWORDS>
__global__ void __launch_bounds__(256)
q4_w10_router257_select_compact_k(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ w_f16,
    float *__restrict__ out_257, uint32_t *__restrict__ flags,
    float *__restrict__ wts, int *__restrict__ members,
    uint32_t *__restrict__ work_items, int *__restrict__ work_meta,
    uint32_t M, int E, int top_k, int include_shared, int chunk
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ union { float s_red[8][16][16]; tf_exl3::RouterCompactSm<NWORDS> sm; } u;
    __shared__ int is_last;
    tf_exl3::router257_k2048_f16_body(u.s_red, x_bf16, w_f16, out_257, M);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    tf_exl3::lds_barrier();
    if (threadIdx.x == 0u) {
        const uint32_t total_wgs = 17u * ((M + 15u) >> 4u);
        const uint32_t prev = __scoped_atomic_fetch_add(flags, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (prev == total_wgs - 1u) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(flags, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    tf_exl3::lds_barrier();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    tf_exl3::router_select_group_compact<256, NWORDS>(
        u.sm, out_257, wts, members, work_items, work_meta, (int)M, E, top_k, include_shared, chunk);
#else
    (void)x_bf16; (void)w_f16; (void)out_257; (void)flags; (void)wts; (void)members;
    (void)work_items; (void)work_meta; (void)M; (void)E; (void)top_k; (void)include_shared; (void)chunk;
    __builtin_trap();
#endif
}

}  // namespace

void q4_w10_router257_wmma(
    const void *x_bf16, const void *w_272, int w_is_f16, float *out_257,
    uint32_t M, uint32_t D, Q4W10Scratch *sc, hipStream_t stream
) {
    const uint16_t *x16 = (const uint16_t *)x_bf16;
    const uint16_t *w16 = (const uint16_t *)w_272;
    if (w_is_f16 && D == 2048u && M >= 2u && M <= 64u) {
        q4_w10_router257_k2048_f16_k<<<dim3(17u, (M + 15u) >> 4u, 1u), 256u, 0, stream>>>(x16, w16, out_257, M);
        return;
    }
    float *part = (float *)sc->arena;
    if (M <= 16u) {
        if (w_is_f16) q4_w10_router257_wmma_k<1, 1, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
        else          q4_w10_router257_wmma_k<0, 1, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
    } else if (M <= 32u) {
        if (w_is_f16) q4_w10_router257_wmma_k<1, 2, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
        else          q4_w10_router257_wmma_k<0, 2, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
    } else if (M <= 64u) {
        if (w_is_f16) q4_w10_router257_wmma_k<1, 4, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
        else          q4_w10_router257_wmma_k<0, 4, 4><<<dim3(17u, 4u, 1u), 128u, 0, stream>>>(x16, w16, part, sc->exl3_flags, out_257, M, D);
    } else {
        const uint32_t gz = (M + 63u) >> 6u;
        if (w_is_f16) q4_w10_router257_wmma_k<1, 4, 1><<<dim3(17u, 1u, gz), 128u, 0, stream>>>(x16, w16, nullptr, nullptr, out_257, M, D);
        else          q4_w10_router257_wmma_k<0, 4, 1><<<dim3(17u, 1u, gz), 128u, 0, stream>>>(x16, w16, nullptr, nullptr, out_257, M, D);
    }
}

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
    ga.logits = logits257; ga.x = x_bf16;
    ga.suh_g = (const __half *)tbl->suh_g; ga.suh_u = (const __half *)tbl->suh_u;
    ga.tp_g = tbl->tp_g; ga.tp_u = tbl->tp_u; ga.k2_g = tbl->k2_g; ga.k2_u = tbl->k2_u;
    ga.pick = pick; ga.wts = wts; ga.z_gu = z_gu;
    ga.svh_g = (const __half *)tbl->svh_g; ga.svh_u = (const __half *)tbl->svh_u;
    ga.suh_d = (const __half *)tbl->suh_d; ga.xd = xd; ga.flags = sc->exl3_flags;
    ga.x_kind = 2; ga.E = (int)experts; ga.top_k = (int)top_k; ga.include_shared = 1;
    ga.K = (int)d; ga.N = (int)inter; ga.SK = (int)sk_gu; ga.strips = 0; ga.limit = 0.0f;
    q4_w10_moe_gateup_fused_m1_k<<<dim3(inter / 128u, slots, sk_gu * 2u), 256u, 0, stream>>>(ga);

    tf_exl3::Exl3DownSk2CombineM1Args da{};
    da.xd = xd; da.tp_d = tbl->tp_d; da.k2_d = tbl->k2_d; da.svh_d = (const __half *)tbl->svh_d;
    da.pick = pick; da.wts = wts; da.z_down = z_down; da.flags = sc->exl3_flags;
    da.out = out; da.y_kind = out_is_f32 ? 0 : 2;
    da.I = (int)inter; da.D = (int)d; da.slots = (int)slots; da.strips = 0;
    q4_w10_moe_down_sk2_combine_m1_k<<<dim3(d / 128u, slots, 2u), 128u, 0, stream>>>(da);
}

static inline bool q4_moe_v2_pair_ok(uint32_t kr, uint32_t ks) {
    return (kr == 8u && ks == 16u) || (kr == 10u && ks == 16u)
        || (kr == 8u && ks == 12u) || (kr == 10u && ks == 12u)
        || (kr == 8u && ks == 8u);
}

static void q4_w10_moe_verify_impl(
    const void *router257_w, int router_is_f16, float *logits257_mut, const float *logits257_in,
    const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    const float *logits257 = (router257_w != nullptr) ? logits257_mut : logits257_in;
    const uint32_t inter = tbl->inter_local;
    const uint32_t slots = top_k + 1u;
    const uint32_t pairs = rows * slots;
    const uint32_t e_tot = experts + 1u;
    const uint32_t max_u = (e_tot < pairs) ? e_tot : pairs;

    const uint32_t kr_gu = tbl->gu_halves, ks_gu = tbl->sh_gu_halves;
    const uint32_t kr_dn = tbl->dn_halves, ks_dn = tbl->sh_dn_halves;
    if (rows <= 64u && pairs <= 576u && (inter == 256u || inter == 512u)
        && q4_moe_v2_pair_ok(kr_gu, ks_gu) && q4_moe_v2_pair_ok(kr_dn, ks_dn)) {
        const uint32_t chunk = (rows > 16u) ? 16u : 0u;
        const uint32_t xcap = (chunk != 0u) ? (pairs / chunk + 1u) : 0u;
        const uint32_t grid_y = max_u + xcap;
        const bool fused_gu = (rows >= 16u);
        uint32_t sk_gu = fused_gu ? 1u : 2u;
        while (sk_gu > 1u && (d % (sk_gu * 128u)) != 0u) sk_gu >>= 1u;

        size_t off = 0u;
        float *wts = (float *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(float));
        int *members = (int *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(int));
        uint32_t *work_items = (uint32_t *)(sc->arena + off); off += q4_w10_align256(grid_y * sizeof(uint32_t));
        int *work_meta = (int *)(sc->arena + off); off += q4_w10_align256(sizeof(int));
        float *z_gu = fused_gu ? nullptr : (float *)(sc->arena + off);
        if (!fused_gu) off += q4_w10_align256((size_t)2u * sk_gu * pairs * inter * sizeof(float));
        __half *xd = (__half *)(sc->arena + off); off += q4_w10_align256((size_t)pairs * inter * sizeof(__half));
        float *y_out = (float *)(sc->arena + off);

        if (router257_w != nullptr && router_is_f16 && d == 2048u && rows >= 2u && rows <= 16u) {
            const dim3 rg(17u, (rows + 15u) >> 4u, 1u);
            const uint16_t *x16 = (const uint16_t *)x_bf16, *w16 = (const uint16_t *)router257_w;
            if (pairs <= 64u)       q4_w10_router257_select_compact_k<2><<<rg, 256u, 0, stream>>>(x16, w16, logits257_mut, sc->exl3_flags, wts, members, work_items, work_meta, rows, (int)experts, (int)top_k, 1, (int)chunk);
            else if (pairs <= 160u) q4_w10_router257_select_compact_k<5><<<rg, 256u, 0, stream>>>(x16, w16, logits257_mut, sc->exl3_flags, wts, members, work_items, work_meta, rows, (int)experts, (int)top_k, 1, (int)chunk);
            else if (pairs <= 320u) q4_w10_router257_select_compact_k<10><<<rg, 256u, 0, stream>>>(x16, w16, logits257_mut, sc->exl3_flags, wts, members, work_items, work_meta, rows, (int)experts, (int)top_k, 1, (int)chunk);
            else                    q4_w10_router257_select_compact_k<18><<<rg, 256u, 0, stream>>>(x16, w16, logits257_mut, sc->exl3_flags, wts, members, work_items, work_meta, rows, (int)experts, (int)top_k, 1, (int)chunk);
        } else {
            if (router257_w != nullptr) q4_w10_router257_wmma(x_bf16, router257_w, router_is_f16, logits257_mut, rows, d, sc, stream);
            if (pairs <= 64u)       q4_w10_moe_select_compact_k<512, 2><<<1u, 512u, 0, stream>>>(logits257, wts, members, work_items, work_meta, (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
            else if (pairs <= 160u) q4_w10_moe_select_compact_k<512, 5><<<1u, 512u, 0, stream>>>(logits257, wts, members, work_items, work_meta, (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
            else if (pairs <= 320u) q4_w10_moe_select_compact_k<1024, 10><<<1u, 1024u, 0, stream>>>(logits257, wts, members, work_items, work_meta, (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
            else                    q4_w10_moe_select_compact_k<1024, 18><<<1u, 1024u, 0, stream>>>(logits257, wts, members, work_items, work_meta, (int)rows, (int)experts, (int)top_k, 1, (int)chunk);
        }

        tf_exl3::GateUpVerifyArgs ga{};
        ga.x = x_bf16; ga.suh_g = (const __half *)tbl->suh_g; ga.suh_u = (const __half *)tbl->suh_u;
        ga.tp_g = tbl->tp_g; ga.tp_u = tbl->tp_u; ga.k2_g = tbl->k2_g; ga.k2_u = tbl->k2_u;
        ga.members = members; ga.work_items = work_items; ga.work_meta = work_meta; ga.z_gu = z_gu;
        ga.x_kind = 2; ga.K = (int)d; ga.N = (int)inter; ga.P = (int)pairs;
        ga.SK = (int)sk_gu; ga.slots = (int)slots; ga.top_k = (int)top_k;
        ga.svh_g = (const __half *)tbl->svh_g; ga.svh_u = (const __half *)tbl->svh_u;
        ga.suh_d = (const __half *)tbl->suh_d; ga.xd = xd; ga.flags = sc->exl3_flags; ga.limit = 0.0f;

        tf_exl3::DownVerifyArgs da{};
        da.tp_d = tbl->tp_d; da.k2_d = tbl->k2_d; da.svh_d = (const __half *)tbl->svh_d;
        da.members = members; da.work_items = work_items; da.work_meta = work_meta; da.y_out = y_out;
        da.I = (int)inter; da.D = (int)d; da.P = (int)pairs; da.slots = (int)slots; da.top_k = (int)top_k;
        da.xd = xd; da.out = out; da.flags = sc->exl3_flags; da.comb_wts = wts;
        da.out_kind = out_is_f32 ? 0 : 2;

        const dim3 gu_grid(inter / 128u, grid_y, fused_gu ? 1u : (sk_gu * 2u));
        const dim3 dn_grid(d / 128u, grid_y, 1u);
#define Q4_V2_GU(KR_, KS_) \
    do { if (fused_gu) q4_w10_moe_gu_f1_k##KR_##_##KS_<<<gu_grid, 256u, 0, stream>>>(ga); \
         else q4_w10_moe_gu_sk_k##KR_##_##KS_<<<gu_grid, 256u, 0, stream>>>(ga); } while (0)
#define Q4_V2_DN(KR_, KS_) q4_w10_moe_dn_v2_k##KR_##_##KS_<<<dn_grid, 256u, 0, stream>>>(da)
        if (kr_gu == 8u && ks_gu == 16u)       Q4_V2_GU(8, 16);
        else if (kr_gu == 10u && ks_gu == 16u) Q4_V2_GU(10, 16);
        else if (kr_gu == 8u && ks_gu == 12u)  Q4_V2_GU(8, 12);
        else if (kr_gu == 10u && ks_gu == 12u) Q4_V2_GU(10, 12);
        else                                   Q4_V2_GU(8, 8);

        if (kr_dn == 8u && ks_dn == 16u)       Q4_V2_DN(8, 16);
        else if (kr_dn == 10u && ks_dn == 16u) Q4_V2_DN(10, 16);
        else if (kr_dn == 8u && ks_dn == 12u)  Q4_V2_DN(8, 12);
        else if (kr_dn == 10u && ks_dn == 12u) Q4_V2_DN(10, 12);
        else                                   Q4_V2_DN(8, 8);
#undef Q4_V2_GU
#undef Q4_V2_DN
        return;
    }

    if (router257_w != nullptr) {
        q4_w10_router257_wmma(x_bf16, router257_w, router_is_f16, logits257_mut, rows, d, sc, stream);
    }
    const uint32_t chunk = (rows > 8u) ? 8u : 0u;
    const uint32_t xcap = (chunk != 0u) ? (pairs / chunk + 1u) : 0u;
    const uint32_t sk_gu = (rows <= 8u)
        ? q4_w10_pick_sk(d, 2048u)
        : (((d & 255u) == 0u && d >= 1024u) ? 2u : q4_w10_pick_sk(d, 1024u));

    size_t off = 0u;
    int *pick = (int *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(int));
    float *wts = (float *)(sc->arena + off); off += q4_w10_align256(pairs * sizeof(float));
    int *uids = (int *)(sc->arena + off); off += q4_w10_align256(e_tot * sizeof(int));
    int *ucount = (int *)(sc->arena + off); off += q4_w10_align256(sizeof(int));
    int *members = (int *)(sc->arena + off); off += q4_w10_align256((size_t)e_tot * rows * sizeof(int));
    int *xitems = nullptr;
    if (chunk != 0u) {
        xitems = (int *)(sc->arena + off);
        off += q4_w10_align256((size_t)(1u + xcap) * sizeof(int));
    }
    float *z_gu = (float *)(sc->arena + off); off += q4_w10_align256((size_t)2u * sk_gu * pairs * inter * sizeof(float));
    __half *xd = (__half *)(sc->arena + off); off += q4_w10_align256((size_t)pairs * inter * sizeof(__half));
    float *y_out = (float *)(sc->arena + off);

    if (pairs <= 64u) {
        q4_w10_moe_select_group_k<2><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else if (pairs <= 160u) {
        q4_w10_moe_select_group_k<5><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else if (pairs <= 320u) {
        q4_w10_moe_select_group_k<10><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    } else {
        q4_w10_moe_select_group_k<18><<<dim3(1u, 1u, 1u), 512u, 0, stream>>>(
            logits257, pick, wts, uids, ucount, members,
            (int)rows, (int)experts, (int)top_k, 1, (int)rows, xitems, (int)chunk);
    }

    tf_exl3::Exl3FusedGateUpVerifyArgs ga{};
    ga.x = x_bf16; ga.suh_g = (const __half *)tbl->suh_g; ga.suh_u = (const __half *)tbl->suh_u;
    ga.tp_g = tbl->tp_g; ga.tp_u = tbl->tp_u; ga.k2_g = tbl->k2_g; ga.k2_u = tbl->k2_u;
    ga.uids = uids; ga.ucount = ucount; ga.members = members; ga.z_gu = z_gu;
    ga.x_kind = 2; ga.K = (int)d; ga.N = (int)inter; ga.P = (int)pairs;
    ga.SK = (int)sk_gu; ga.maxm = (int)rows; ga.slots = (int)slots; ga.strips = 0;
    ga.svh_g = (const __half *)tbl->svh_g; ga.svh_u = (const __half *)tbl->svh_u;
    ga.suh_d = (const __half *)tbl->suh_d; ga.xd = xd; ga.flags = sc->exl3_flags;
    ga.limit = 0.0f; ga.xitems = xitems; ga.xcap = (int)xcap; ga.chunk = (int)chunk;

    tf_exl3::Exl3FusedDownVerifyArgs da{};
    da.z_gu = z_gu; da.svh_g = (const __half *)tbl->svh_g; da.svh_u = (const __half *)tbl->svh_u;
    da.suh_d = (const __half *)tbl->suh_d; da.tp_d = tbl->tp_d; da.k2_d = tbl->k2_d;
    da.svh_d = (const __half *)tbl->svh_d; da.wts = nullptr; da.uids = uids;
    da.ucount = ucount; da.members = members; da.y_out = y_out;
    da.I = (int)inter; da.D = (int)d; da.P = (int)pairs; da.SK_gu = (int)sk_gu;
    da.maxm = (int)rows; da.strips = 0; da.limit = 0.0f; da.xd = xd; da.out = out;
    da.flags = sc->exl3_flags; da.comb_wts = wts; da.out_kind = out_is_f32 ? 0 : 2;
    da.slots = (int)slots; da.xitems = xitems; da.xcap = (int)xcap; da.chunk = (int)chunk;

    const uint32_t grid_y = max_u + xcap;
    if (rows <= 8u || chunk != 0u) {
        const uint32_t lds_gu = q4_w10_verify_lds(d / sk_gu, rows, 8u, 4u);
        const uint32_t lds_dn = q4_w10_verify_lds(inter, rows, 8u, 4u);
        q4_w10_moe_gateup_fused_m4_k<<<dim3(inter / 128u, grid_y, sk_gu * 2u), 256u, lds_gu, stream>>>(ga);
        q4_w10_moe_down_fused_m4_k<<<dim3(d / 128u, grid_y, 1u), 256u, lds_dn, stream>>>(da);
    } else {
        const uint32_t lds_gu = q4_w10_verify_lds(d / sk_gu, rows, 16u, 8u);
        const uint32_t lds_dn = q4_w10_verify_lds(inter, rows, 16u, 8u);
        q4_w10_moe_gateup_fused_m16_k<<<dim3(inter / 128u, grid_y, sk_gu * 2u), 512u, lds_gu, stream>>>(ga);
        q4_w10_moe_down_fused_m16_k<<<dim3(d / 128u, grid_y, 1u), 512u, lds_dn, stream>>>(da);
    }
}

void q4_w10_moe_decode_verify(
    const float *logits257, const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    q4_w10_moe_verify_impl(nullptr, 0, nullptr, logits257, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc, stream);
}

void q4_w10_moe_router_verify(
    const void *router257_w, int router_is_f16, float *logits257,
    const void *x_bf16, const Q4W10MoeTable *tbl,
    void *out, int out_is_f32, uint32_t rows, uint32_t d, uint32_t experts, uint32_t top_k,
    Q4W10Scratch *sc, hipStream_t stream
) {
    q4_w10_moe_verify_impl(router257_w, router_is_f16, logits257, logits257, x_bf16, tbl, out, out_is_f32, rows, d, experts, top_k, sc, stream);
}
