/*
 * q4_tp2_w10_w4a8_sk.hip — TP=2 Split-K Small-BM (BM=32 / BM=64) W4A8 EXL3 Dense Kernel for
 * M=17..64 (c=4/8 verify): eliminates 4-8x wasted WMMAs of BM=256 AND saturates all 64 CUs on
 * narrow projections (out_proj/o_proj tot_nb=16 -> SK=4=64 WGs, in_qkv+z/qsa -> SK=2=82-96 WGs)
 * with exact int32 split-K accumulation (zero extra reduction launch, 12 KiB LDS = 4 WGs/CU).
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_w10_api.hpp"
#include "exl3/exl3_w4a8_down_fused.hpp"

namespace {

using namespace tf::exl3;

struct Q4Tp2W4A8SkGroupArgs {
    Exl3W4A8DenseMat mats[kW8MaxGroup];
    int32_t         *z_part;
    unsigned int    *flags;
    int              count;
    int              M;
    int              K;
    int              SK;
    int              tot_nb;
    int              m_tiles;
};

__global__ void __launch_bounds__(256)
q4_tp2_w4a8_sk_rot_in_group_k(const Exl3W4A8RotGroupArgs a) {
    __shared__ float s_max[2][8];
    __shared__ int   s_sum[2][8];
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    if (row >= a.M) return;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long off = static_cast<long long>(row) * a.K;
    if (a.count == 2 && a.K <= 4096) {
        rot_quant_pair_8w(a.x, a.x_kind, off, a.suh[0], a.suh[1], a.xq[0], a.xq[1], a.x_scale[0], a.x_sum[0],
                          a.x_scale[1], a.x_sum[1], row, a.K, wave, lane, s_max, s_sum);
        return;
    }
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        rot_quant_row_8w(a.x, a.x_kind, off, a.suh[m], 0, a.xq[m], off, a.x_scale[m], a.x_sum[m], row, a.K,
                         wave, lane, s_max[0], s_sum[0]);
    }
}

template <int K2, int MT>
__device__ __forceinline__ void q4_tp2_w4a8_sk_body(const Q4Tp2W4A8SkGroupArgs &a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BM = MT * 16;
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    constexpr int kW32Vec4 = kW32Words / 4;

    const int gnb = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int m_tile = static_cast<int>(blockIdx.z);
    const int m0 = m_tile * BM;
    const int cnt = min(BM, a.M - m0);
    if (cnt <= 0) return;
    int nb = gnb;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int blocks = a.mats[m].N >> 7;
        if (sel < 0 && nb < blocks) sel = m;
        else if (sel < 0) nb -= blocks;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];

    const int K = a.K;
    const int SK = a.SK;
    const int k32_tot = K >> 5;
    const int k32_slice = k32_tot / SK;
    const int k32_0 = sp * k32_slice;
    const int k32_1 = k32_0 + k32_slice;

    union StageMem {
        struct {
            int8_t   xs[2][BM * 32];
            uint32_t ws[2][kW32Words];
        } k;
        struct {
            float epi[2][kW8EpiRows][kW8LDE];
            float sc[BM];
            float sm[BM];
        } e;
        struct {
            int32_t epi_i[2][kW8EpiRows][kW8LDE];
            float   sc[BM];
            float   sm[BM];
        } ei;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;

    const int xc = tid & 1;
    const int xr = tid >> 1;
    const bool x_ok = (tid < BM * 2);
    const int r_s = m0 + min(x_ok ? xr : 0, cnt - 1);
    const int8_t *x_p = mat.xq + static_cast<long long>(r_s) * K + xc * 16;

    const bool w_ok = (tid < kW32Vec4);
    const int w_idx = min(tid, kW32Vec4 - 1);
    const int wk_t = w_idx / (2 * TW);
    const int wo_t = (w_idx - wk_t * (2 * TW)) * 4;
    const uint32_t *t_base = mat.T + static_cast<long long>(nb) * mat.stride_nb;
    const uint32_t *w_p = t_base + static_cast<long long>(wk_t) * mat.stride_k + wo_t;
    const CompactWin<K2> win(lane);

    u32x4 rx{}, rw{};
    auto fetch_step = [&](int k32) {
        if (x_ok) rx = *gl(reinterpret_cast<const u32x4 *>(x_p + static_cast<long long>(k32) * 32));
        rw = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4 *>(
            w_p + static_cast<long long>(k32) * (2 * mat.stride_k))));
    };
    auto stash_step = [&](int buf) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        if (x_ok) store_x32_swiz(sm.k.xs[buf], xr, xc, rx);
        if constexpr (kW32Vec4 == 256) {
            *reinterpret_cast<u32x4 *>(sm.k.ws[buf] + tid * 4) = rw;
        } else if (w_ok) {
            *reinterpret_cast<u32x4 *>(sm.k.ws[buf] + tid * 4) = rw;
        }
    };

    fetch_step(k32_0);
    WmmaI8::Acc dot[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) dot[i] = WmmaI8::Acc{};
    stash_step(0);
    lds_barrier();

    for (int k32 = k32_0; k32 < k32_1; k32 += 2) {
        fetch_step(k32 + 1);
        w4a8_step32_tn1<WmmaI8, K2, MT>(sm.k.xs[0], 0, sm.k.ws[0] + wave * TW, win, dot, lane);
        w4a8_step32_tn1<WmmaI8, K2, MT>(sm.k.xs[0], 1, sm.k.ws[0] + kW16Words + wave * TW, win, dot, lane);
        stash_step(1);
        lds_barrier();

        if (k32 + 2 < k32_1) fetch_step(k32 + 2);
        w4a8_step32_tn1<WmmaI8, K2, MT>(sm.k.xs[1], 0, sm.k.ws[1] + wave * TW, win, dot, lane);
        w4a8_step32_tn1<WmmaI8, K2, MT>(sm.k.xs[1], 1, sm.k.ws[1] + kW16Words + wave * TW, win, dot, lane);
        if (k32 + 2 < k32_1) {
            stash_step(0);
            lds_barrier();
        }
    }
    lds_barrier();

    const int h = lane >> 4, col = wave * 16 + (lane & 15), col_base = nb * 128 + 4 * lane;

    if (SK == 1) {
        if (tid < BM) {
            sm.e.sc[tid] = (tid < cnt) ? (kW8Scale * mat.x_scale[m0 + tid]) : 0.f;
            sm.e.sm[tid] = (tid < cnt) ? (kW8Bias * mat.x_sum[m0 + tid]) : 0.f;
        }
        lds_barrier();
        float sv[4];
        load4_f16(mat.svh, col_base, sv);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            if (16 * i >= cnt) break;
            const int eb = i & 1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 16 * i + 8 * h + r;
                sm.e.epi[eb][8 * h + r][col] = __builtin_fmaf(sm.e.sc[rr], static_cast<float>(dot[i][r]), sm.e.sm[rr]);
            }
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + 8 * p, row = 16 * i + rloc;
                if (row < cnt)
                    w4a8_had_store4(sm.e.epi[eb][rloc], sv, mat.y, mat.y_kind,
                                    static_cast<long long>(m0 + row) * mat.N + col_base, lane);
            }
        }
        return;
    }

    /* Split-K > 1: exact int32 partial write -> atomic last-split combine + FWHT + svh -> mat.y. */
    const int slot_id = m_tile * a.tot_nb + gnb;
    const int total_slots = a.m_tiles * a.tot_nb;
    const long long z_strip = static_cast<long long>(BM) * 128;
    const long long z_split_stride = static_cast<long long>(total_slots) * z_strip;
    int32_t *z_my = a.z_part + static_cast<long long>(sp) * z_split_stride + static_cast<long long>(slot_id) * z_strip;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            sm.ei.epi_i[eb][8 * h + r][col] = dot[i][r];
        }
        lds_barrier();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p, row = 16 * i + rloc;
            if (row < cnt) {
                const int4 v4 = *reinterpret_cast<const int4 *>(&sm.ei.epi_i[eb][rloc][4 * lane]);
                *reinterpret_cast<int4 *>(z_my + static_cast<long long>(row) * 128 + 4 * lane) = v4;
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    __shared__ int s_is_last;
    if (tid == 0) {
        const unsigned int prev = __scoped_atomic_fetch_add(
            &a.flags[slot_id], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_is_last = (static_cast<int>(prev) == SK - 1) ? 1 : 0;
        if (s_is_last) __scoped_atomic_store_n(&a.flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!s_is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    if (tid < BM) {
        sm.ei.sc[tid] = (tid < cnt) ? (kW8Scale * mat.x_scale[m0 + tid]) : 0.f;
        sm.ei.sm[tid] = (tid < cnt) ? (kW8Bias * mat.x_sum[m0 + tid]) : 0.f;
    }
    lds_barrier();

    float sv[4];
    load4_f16(mat.svh, col_base, sv);
    const int32_t *z_base = a.z_part + static_cast<long long>(slot_id) * z_strip;
    for (int row = wave; row < cnt; row += 8) {
        int32_t acc[4] = { 0, 0, 0, 0 };
        const long long roff = static_cast<long long>(row) * 128 + 4 * lane;
        for (int s = 0; s < SK; ++s) {
            const int4 q = *reinterpret_cast<const int4 *>(z_base + static_cast<long long>(s) * z_split_stride + roff);
            acc[0] += q.x; acc[1] += q.y; acc[2] += q.z; acc[3] += q.w;
        }
        const float sc_r = sm.ei.sc[row], sm_r = sm.ei.sm[row];
        float v[4] = {
            __builtin_fmaf(sc_r, static_cast<float>(acc[0]), sm_r),
            __builtin_fmaf(sc_r, static_cast<float>(acc[1]), sm_r),
            __builtin_fmaf(sc_r, static_cast<float>(acc[2]), sm_r),
            __builtin_fmaf(sc_r, static_cast<float>(acc[3]), sm_r),
        };
        fwht128(v, lane);
        float o4[4] = {
            v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
            v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3],
        };
        store4_out(mat.y, mat.y_kind, static_cast<long long>(m0 + row) * mat.N + col_base, o4);
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

#define Q4_TP2_SK_INST(K2_)                                                                             \
    __global__ void __launch_bounds__(256) q4_tp2_w4a8_sk_m32_k##K2_(const Q4Tp2W4A8SkGroupArgs a) {     \
        q4_tp2_w4a8_sk_body<K2_, 2>(a);                                                                 \
    }                                                                                                   \
    __global__ void __launch_bounds__(256) q4_tp2_w4a8_sk_m64_k##K2_(const Q4Tp2W4A8SkGroupArgs a) {     \
        q4_tp2_w4a8_sk_body<K2_, 4>(a);                                                                 \
    }

Q4_TP2_SK_INST(4)
Q4_TP2_SK_INST(6)
Q4_TP2_SK_INST(8)
Q4_TP2_SK_INST(10)
Q4_TP2_SK_INST(12)
Q4_TP2_SK_INST(16)
#undef Q4_TP2_SK_INST

static inline size_t q4_sk_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} /* anonymous namespace */

int q4_tp2_w4a8_dense_m64_sk(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (count < 1 || count > kW8MaxGroup || M == 0u || M > 255u || (K & 127u) != 0u) return 0;
    if (sc == nullptr || sc->arena == nullptr || sc->exl3_flags == nullptr) return 0;
    if (halves != 4u && halves != 6u && halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;

    uint32_t tot_nb = 0u;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        tot_nb += ns[i] >> 7u;
    }
    if (tot_nb == 0u) return 0;

    const uint32_t bm = (M <= 32u) ? 32u : 64u;
    const uint32_t m_tiles = (M + bm - 1u) / bm;
    const uint32_t base_wgs = tot_nb * m_tiles;
    uint32_t sk = 1u;
    if (base_wgs <= 24u && (K % 256u) == 0u) sk = 4u;
    else if (base_wgs <= 48u && (K % 128u) == 0u) sk = 2u;
    if (sk > 1u && base_wgs > 16384u) sk = 1u;

    size_t off = 0u;
    Exl3W4A8RotGroupArgs rga{};
    rga.x = x_bf16; rga.x_kind = 2;
    rga.count = count; rga.M = (int)M; rga.K = (int)K; rga.m0 = 0;

    Q4Tp2W4A8SkGroupArgs dga{};
    dga.count = count; dga.M = (int)M; dga.K = (int)K; dga.SK = (int)sk;
    dga.tot_nb = (int)tot_nb; dga.m_tiles = (int)m_tiles;
    dga.flags = sc->exl3_flags;

    for (int i = 0; i < count; ++i) {
        int8_t *xq = (int8_t *)(sc->arena + off); off += q4_sk_align256((size_t)M * K);
        float *xsc = (float *)(sc->arena + off); off += q4_sk_align256((size_t)M * sizeof(float));
        float *xsm = (float *)(sc->arena + off); off += q4_sk_align256((size_t)M * sizeof(float));
        rga.suh[i] = (const __half *)suh_ptrs[i];
        rga.xq[i] = xq; rga.x_scale[i] = xsc; rga.x_sum[i] = xsm;
        dga.mats[i] = { xq, xsc, xsm, (const uint32_t *)t_ptrs[i],
                        (long long)((ns[i] / 4u) * halves), (long long)(32u * halves),
                        (const __half *)svh_ptrs[i], y_ptrs[i], y_is_f32[i] ? 0 : 2, (int)ns[i] };
    }
    const size_t z_bytes = (sk > 1u) ? q4_sk_align256((size_t)sk * base_wgs * bm * 128u * sizeof(int32_t)) : 0u;
    if (off + z_bytes > sc->arena_bytes) return 0;
    dga.z_part = (sk > 1u) ? (int32_t *)(sc->arena + off) : nullptr;

    q4_tp2_w4a8_sk_rot_in_group_k<<<M, 256u, 0, stream>>>(rga);
    const dim3 grid(tot_nb, sk, m_tiles);
    if (M <= 32u) {
        switch (halves) {
            case 4u:  q4_tp2_w4a8_sk_m32_k4<<<grid, 256u, 0, stream>>>(dga); break;
            case 6u:  q4_tp2_w4a8_sk_m32_k6<<<grid, 256u, 0, stream>>>(dga); break;
            case 8u:  q4_tp2_w4a8_sk_m32_k8<<<grid, 256u, 0, stream>>>(dga); break;
            case 10u: q4_tp2_w4a8_sk_m32_k10<<<grid, 256u, 0, stream>>>(dga); break;
            case 12u: q4_tp2_w4a8_sk_m32_k12<<<grid, 256u, 0, stream>>>(dga); break;
            case 16u: q4_tp2_w4a8_sk_m32_k16<<<grid, 256u, 0, stream>>>(dga); break;
            default: return 0;
        }
    } else {
        switch (halves) {
            case 4u:  q4_tp2_w4a8_sk_m64_k4<<<grid, 256u, 0, stream>>>(dga); break;
            case 6u:  q4_tp2_w4a8_sk_m64_k6<<<grid, 256u, 0, stream>>>(dga); break;
            case 8u:  q4_tp2_w4a8_sk_m64_k8<<<grid, 256u, 0, stream>>>(dga); break;
            case 10u: q4_tp2_w4a8_sk_m64_k10<<<grid, 256u, 0, stream>>>(dga); break;
            case 12u: q4_tp2_w4a8_sk_m64_k12<<<grid, 256u, 0, stream>>>(dga); break;
            case 16u: q4_tp2_w4a8_sk_m64_k16<<<grid, 256u, 0, stream>>>(dga); break;
            default: return 0;
        }
    }
    return 1;
}
