/*
 * q4_tp2_exl3_prefill.hip — Lossless TP=2 EXL3 FP16 Prepacked-B Wide GEMM (256x256 BK=32 512T),
 * fused exact-FP32 Reduce-Scatter, exact-FP32 M<=64 P2P push, native BF16 WMMA, and paired FP16 WMMA.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_tp2_exl3_api.hpp"
#include "exl3/exl3_f16_wide.hpp"

namespace {

static inline size_t q4_pf_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

struct Q4Tp2F16RotArgs {
    const uint16_t *x_bf16;
    const __half   *suh[4];
    __half         *xh[4];
    int             count, m0, m_cnt, K;
};

struct Q4Tp2F16WideChunkArgs {
    const __half   *xh[4];
    const uint32_t *B[4];
    const __half   *svh[4];
    void           *y[4];
    int             y_is_f32[4];
    int             N[4];
    int             nb_base[4];
    int             n_nb[4];
    int             pair_prefix[5];
    int             count, m0, m_cnt, K;
};

__global__ void __launch_bounds__(256)
q4_tp2_f16_rot_group_k(const Q4Tp2F16RotArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int kb = static_cast<int>(blockIdx.x);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int rl = static_cast<int>(blockIdx.y) * 8 + wave;
    const int mi = static_cast<int>(blockIdx.z);
    if (rl >= a.m_cnt || mi >= a.count) return;
    const int kbase = kb * 128;
    const long long x_off = static_cast<long long>(a.m0 + rl) * a.K + kbase + 4 * lane;
    const uint2 raw = *gl(reinterpret_cast<const uint2 *>(a.x_bf16 + x_off));
    float vx[4] = {
        __uint_as_float((raw.x & 0xFFFFu) << 16u),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16u),
        __uint_as_float(raw.y & 0xFFFF0000u)
    };
    float vs[4];
    load4_f16(a.suh[mi], kbase + 4 * lane, vs);
    float v[4] = { vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3] };
    fwht128(v, lane);
    const __half2 h0 = __floats2half2_rn(v[0] * kHadScale, v[1] * kHadScale);
    const __half2 h1 = __floats2half2_rn(v[2] * kHadScale, v[3] * kHadScale);
    const long long dst_off = static_cast<long long>(rl) * a.K + kbase + 4 * lane;
    *reinterpret_cast<u32x2 *>(a.xh[mi] + dst_off) =
        u32x2{ __builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1) };
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
q4_tp2_f16_prepack_k8(const tf::exl3::Exl3F16PrepackGroupArgs a)  { tf::exl3::prepack_f16_nb_group_body<8>(a); }
__global__ void __launch_bounds__(256)
q4_tp2_f16_prepack_k10(const tf::exl3::Exl3F16PrepackGroupArgs a) { tf::exl3::prepack_f16_nb_group_body<10>(a); }
__global__ void __launch_bounds__(256)
q4_tp2_f16_prepack_k12(const tf::exl3::Exl3F16PrepackGroupArgs a) { tf::exl3::prepack_f16_nb_group_body<12>(a); }
__global__ void __launch_bounds__(256)
q4_tp2_f16_prepack_k16(const tf::exl3::Exl3F16PrepackGroupArgs a) { tf::exl3::prepack_f16_nb_group_body<16>(a); }

static inline void launch_f16_prepack(
    uint32_t halves, const tf::exl3::Exl3F16PrepackGroupArgs &a, uint32_t tot_nb, hipStream_t stream
) {
    const dim3 grid((uint32_t)a.n_k16, tot_nb, 1u);
    if (halves == 8u)       q4_tp2_f16_prepack_k8<<<grid, 256u, 0, stream>>>(a);
    else if (halves == 10u) q4_tp2_f16_prepack_k10<<<grid, 256u, 0, stream>>>(a);
    else if (halves == 12u) q4_tp2_f16_prepack_k12<<<grid, 256u, 0, stream>>>(a);
    else                    q4_tp2_f16_prepack_k16<<<grid, 256u, 0, stream>>>(a);
}

__global__ void __launch_bounds__(512)
q4_tp2_f16_wide_chunk_k(const Q4Tp2F16WideChunkArgs a) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int gpair = static_cast<int>(blockIdx.x);
    int mat = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gpair >= a.pair_prefix[i]) mat = i;
    }
    const int lpair = gpair - a.pair_prefix[mat];
    const int nb0 = lpair * 2;
    const int nb1 = (nb0 + 1 < a.n_nb[mat]) ? (nb0 + 1) : nb0;
    const bool has_nb1 = (nb0 + 1 < a.n_nb[mat]);
    const int rl0 = static_cast<int>(blockIdx.y) * 256;
    const int cnt = min(256, a.m_cnt - rl0);
    if (cnt <= 0) return;

    const int y_kind = a.y_is_f32[mat] ? 0 : 2;
    const int N = a.N[mat];
    const int col_off = a.nb_base[mat] * 128;
    const __half *svh_sub = a.svh[mat] + col_off;
    void *y_dst = a.y[mat];
    f16_wide_tile_256x256_bk32(
        a.xh[mat], a.B[mat], svh_sub, rl0, cnt, nb0, nb1, has_nb1, a.K,
        [&](long long rl, int col_base, const float (&o4)[4], int) {
            const long long g_row = static_cast<long long>(a.m0) + rl;
            ptw1_store4_nt(y_dst, y_kind, g_row * N + col_off + col_base, o4);
        }
    );
#else
    (void)a; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(512)
q4_tp2_f16_wide_rs_k(
    const __half *__restrict__ xh, const uint32_t *__restrict__ B, const __half *__restrict__ svh,
    float *__restrict__ y_f32, int M, int K, int N, Q4Tp2Exl3Rs rs
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const uint32_t ep = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(rs.dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u);
    const int n_nb = N >> 7;
    const int nb0 = static_cast<int>(blockIdx.x) * 2;
    const int nb1 = (nb0 + 1 < n_nb) ? (nb0 + 1) : nb0;
    const bool has_nb1 = (nb0 + 1 < n_nb);
    const int row0 = static_cast<int>(blockIdx.y) * 256;
    const int cnt = min(256, M - row0);
    const int half_M = M >> 1;
    const int my_r0 = static_cast<int>(rs.rank) * half_M;
    const int peer_r0 = (1 - static_cast<int>(rs.rank)) * half_M;
    float *__restrict__ peer_dst = rs.peer_recv + static_cast<size_t>(ep & 1u) * rs.slot_f32;

    if (cnt > 0) {
        f16_wide_tile_256x256_bk32(
            xh, B, svh, row0, cnt, nb0, nb1, has_nb1, K,
            [&](long long g_row, int col_base, const float (&o4)[4], int) {
                const float4 v = make_float4(o4[0], o4[1], o4[2], o4[3]);
                if (g_row >= my_r0 && g_row < my_r0 + half_M) {
                    *reinterpret_cast<float4 *>(y_f32 + g_row * N + col_base) = v;
                } else {
                    const long long pr = g_row - peer_r0;
                    *reinterpret_cast<float4 *>(peer_dst + pr * N + col_base) = v;
                }
            }
        );
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint32_t total_wgs = gridDim.x * gridDim.y;
        const uint32_t prev = __scoped_atomic_fetch_add(
            rs.dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == total_wgs - 1u) {
            __scoped_atomic_store_n(rs.dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(rs.dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(rs.peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(rs.local_flag, __ATOMIC_ACQUIRE) < ep) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
#else
    (void)xh; (void)B; (void)svh; (void)y_f32; (void)M; (void)K; (void)N; (void)rs; __builtin_trap();
#endif
}

__global__ void __launch_bounds__(256)
q4_tp2_dense_push_p2p_f32_k(
    const float *__restrict__ local_f32, float *__restrict__ peer_recv_f32,
    uint32_t *__restrict__ peer_flag, uint32_t *__restrict__ dev_epoch,
    uint32_t *__restrict__ dev_block_done, size_t slot_f32,
    uint32_t rows, uint32_t N, const uint32_t *__restrict__ d_actual_M
) {
    __shared__ uint32_t sh_ep;
    const uint32_t tid = threadIdx.x;
    const uint32_t r = blockIdx.x;
    if (tid == 0u) {
        sh_ep = __scoped_atomic_load_n(dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = sh_ep;
    uint32_t act_r = rows;
    if (d_actual_M != nullptr) {
        const uint32_t am = *d_actual_M;
        if (am > 0u && am < act_r) act_r = am;
    }
    if (r < act_r) {
        const size_t p2p_off_f32 = static_cast<size_t>(ep & 1u) * slot_f32 + (slot_f32 - 131072u);
        const float4 *src = reinterpret_cast<const float4 *>(local_f32 + static_cast<size_t>(r) * N);
        float4 *dst = reinterpret_cast<float4 *>(peer_recv_f32 + p2p_off_f32 + static_cast<size_t>(r) * N);
        const uint32_t n4 = N >> 2u;
        for (uint32_t i = tid; i < n4; i += 256u) dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(
            dev_block_done + 4u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == rows - 1u) {
            __scoped_atomic_store_n(dev_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            __atomic_store_n(peer_flag + 64u, ep, __ATOMIC_RELEASE);
        }
    }
}

#if TF_DEVICE_WMMA_GFX12
using q4_bf16x8 = short __attribute__((ext_vector_type(8)));
using q4_f16x8  = _Float16 __attribute__((ext_vector_type(8)));
using q4_f32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint16_t q4_pf_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

__device__ __forceinline__ q4_f16x8 q4_pf_load_bf16x8_as_f16x8(const uint16_t *p) {
    const tf::exl3::u32x4 raw = *tf::exl3::gl(reinterpret_cast<const tf::exl3::u32x4 *>(p));
    tf::exl3::u32x4 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float f0 = __uint_as_float((raw[i] & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(raw[i] & 0xFFFF0000u);
        const __half2 h = __floats2half2_rn(f0, f1);
        out[i] = __builtin_bit_cast(uint32_t, h);
    }
    return __builtin_bit_cast(q4_f16x8, out);
}
#endif

/* Coalesced-LDS GFX12 native BF16 WMMA GEMM (64x64x32, 20 KiB LDS) for BF16 weights (e.g. PLE kv_proj). */
template <int OUT_F32>
__global__ void __launch_bounds__(256)
q4_tp2_bf16_wmma_64x64_k(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ w_bf16,
    void *__restrict__ y_out, uint32_t M, uint32_t K, uint32_t N
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    constexpr int LD = 40;
    __shared__ __attribute__((aligned(16))) uint16_t xs[2][64][LD];
    __shared__ __attribute__((aligned(16))) uint16_t ws[2][64][LD];

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wm = wave >> 2, wn = wave & 3;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int row_l = tid >> 2, col_l = (tid & 3) * 8;
    const bool x_ok = (m0 + row_l) < static_cast<int>(M);
    const bool w_ok = (n0 + row_l) < static_cast<int>(N);
    const uint16_t *xr = x_bf16 + static_cast<size_t>(x_ok ? (m0 + row_l) : 0) * K + col_l;
    const uint16_t *wr = w_bf16 + static_cast<size_t>(w_ok ? (n0 + row_l) : 0) * K + col_l;

    const int lane16 = lane & 15, khalf = lane >> 4;
    q4_f32x8 acc[2] = { q4_f32x8{}, q4_f32x8{} };
    u32x4 rx{}, rw{};
    auto load_tile = [&](int k0) {
        rx = x_ok ? *gl(reinterpret_cast<const u32x4 *>(xr + k0)) : u32x4{};
        rw = w_ok ? *gl(reinterpret_cast<const u32x4 *>(wr + k0)) : u32x4{};
    };
    auto store_tile = [&](int buf) {
        *reinterpret_cast<u32x4 *>(&xs[buf][row_l][col_l]) = rx;
        *reinterpret_cast<u32x4 *>(&ws[buf][row_l][col_l]) = rw;
    };

    load_tile(0);
    store_tile(0);
    __syncthreads();
    const int n_steps = static_cast<int>(K >> 5u);
#pragma clang loop unroll(disable)
    for (int s = 0; s < n_steps; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        if (s + 1 < n_steps) load_tile((s + 1) * 32);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int koff = kk * 16 + khalf * 8;
            const q4_bf16x8 b  = *reinterpret_cast<const q4_bf16x8 *>(&ws[cur][wn * 16 + lane16][koff]);
            const q4_bf16x8 a0 = *reinterpret_cast<const q4_bf16x8 *>(&xs[cur][wm * 32 + lane16][koff]);
            const q4_bf16x8 a1 = *reinterpret_cast<const q4_bf16x8 *>(&xs[cur][wm * 32 + 16 + lane16][koff]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b, acc[1]);
        }
        if (s + 1 < n_steps) { store_tile(nxt); __syncthreads(); }
    }

    const int col = n0 + wn * 16 + lane16;
    if (col < static_cast<int>(N)) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r0 = m0 + wm * 32 + mt * 16 + khalf * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r0 + e;
                if (r < static_cast<int>(M)) {
                    const size_t idx = static_cast<size_t>(r) * N + static_cast<size_t>(col);
                    if constexpr (OUT_F32) static_cast<float *>(y_out)[idx] = acc[mt][e];
                    else static_cast<uint16_t *>(y_out)[idx] = q4_pf_f32_to_bf16(acc[mt][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)w_bf16; (void)y_out; (void)M; (void)K; (void)N; __builtin_trap();
#endif
}

/* Fused paired FP16 WMMA projection (N_a == N_b <= 32, e.g. GDN in_a + in_b): 1x X read, 1 launch. */
__global__ void __launch_bounds__(128)
q4_tp2_dense_f16_pair_wmma_k(
    const uint16_t *__restrict__ x_bf16, const uint16_t *__restrict__ wa, const uint16_t *__restrict__ wb,
    uint16_t *__restrict__ ya_bf16, uint16_t *__restrict__ yb_bf16, uint32_t M, uint32_t K, uint32_t N
) {
#if TF_DEVICE_WMMA_GFX12
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, wm = wave >> 1, wn = wave & 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t m0 = blockIdx.y * 64u + static_cast<uint32_t>(wm * 16);
    const uint16_t *w_sel = wn ? wb : wa;
    uint16_t *y_sel = wn ? yb_bf16 : ya_bf16;
    q4_f32x8 acc[2][2] = { { q4_f32x8{}, q4_f32x8{} }, { q4_f32x8{}, q4_f32x8{} } };
    for (uint32_t k0 = 0u; k0 < K; k0 += 16u) {
        const uint32_t koff = k0 + static_cast<uint32_t>(khalf * 8);
        q4_f16x8 av[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const uint32_t mr = m0 + static_cast<uint32_t>(mt * 32 + lane16);
            av[mt] = (mr < M) ? q4_pf_load_bf16x8_as_f16x8(x_bf16 + static_cast<size_t>(mr) * K + koff)
                              : q4_f16x8{};
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = static_cast<uint32_t>(t * 16 + lane16);
            const q4_f16x8 bv = (col < N)
                ? *reinterpret_cast<const q4_f16x8 *>(w_sel + static_cast<size_t>(col) * K + koff)
                : q4_f16x8{};
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                acc[mt][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[mt], bv, acc[mt][t]);
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const uint32_t out_r0 = m0 + static_cast<uint32_t>(mt * 32 + khalf * 8);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t col = static_cast<uint32_t>(t * 16 + lane16);
            if (col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const uint32_t r = out_r0 + static_cast<uint32_t>(e);
                    if (r < M) y_sel[static_cast<size_t>(r) * N + col] = q4_pf_f32_to_bf16(acc[mt][t][e]);
                }
            }
        }
    }
#else
    (void)x_bf16; (void)wa; (void)wb; (void)ya_bf16; (void)yb_bf16; (void)M; (void)K; (void)N; __builtin_trap();
#endif
}

} /* anonymous namespace */

int q4_tp2_exl3_prefill_dense_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    uint8_t *scratch, size_t scratch_bytes, hipStream_t stream
) {
    if (M == 0u || count < 1 || count > 4 || (K & 127u) != 0u || scratch == nullptr) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    uint32_t tot_nb = 0u;
    for (int i = 0; i < count; ++i) {
        if (ns[i] == 0u || (ns[i] & 127u) != 0u) return 0;
        tot_nb += ns[i] >> 7u;
    }
    const size_t nb_bytes = static_cast<size_t>(128u) * K * sizeof(uint16_t);
    const size_t min_b_bytes = 2u * nb_bytes;
    if (scratch_bytes < min_b_bytes + q4_pf_align256(static_cast<size_t>(256u) * K * 2u) * static_cast<size_t>(count)) {
        return 0;
    }

    uint32_t m_chunk = M;
    while (m_chunk > 256u) {
        const size_t xh_need = q4_pf_align256(static_cast<size_t>(m_chunk) * K * 2u) * static_cast<size_t>(count);
        if (xh_need + min_b_bytes <= scratch_bytes) break;
        m_chunk = (m_chunk >> 1u) & ~255u;
        if (m_chunk < 256u) m_chunk = 256u;
    }
    const size_t xh_one = q4_pf_align256(static_cast<size_t>(m_chunk) * K * sizeof(uint16_t));
    const size_t xh_tot = xh_one * static_cast<size_t>(count);
    if (xh_tot + min_b_bytes > scratch_bytes) return 0;
    uint8_t *b_arena = scratch + xh_tot;
    const size_t b_avail = scratch_bytes - xh_tot;

    const bool all_b_fit = (static_cast<size_t>(tot_nb) * nb_bytes <= b_avail);
    uint32_t *b_ptrs[4] = {};
    if (all_b_fit) {
        tf::exl3::Exl3F16PrepackGroupArgs pa{};
        pa.n_k16 = static_cast<int>(K >> 4u);
        pa.count = count;
        size_t boff = 0u;
        for (int i = 0; i < count; ++i) {
            const uint32_t nbi = ns[i] >> 7u;
            b_ptrs[i] = reinterpret_cast<uint32_t *>(b_arena + boff);
            boff += q4_pf_align256(static_cast<size_t>(nbi) * nb_bytes);
            pa.t[i] = static_cast<const uint32_t *>(t_ptrs[i]);
            pa.b[i] = b_ptrs[i];
            pa.stride_k[i] = static_cast<long long>((ns[i] / 4u) * halves);
            pa.n_nb[i] = static_cast<int>(nbi);
        }
        launch_f16_prepack(halves, pa, tot_nb, stream);
    }

    for (uint32_t m0 = 0u; m0 < M; m0 += m_chunk) {
        const uint32_t mc = (M - m0 < m_chunk) ? (M - m0) : m_chunk;
        Q4Tp2F16RotArgs ra{};
        ra.x_bf16 = static_cast<const uint16_t *>(x_bf16);
        ra.count = count; ra.m0 = static_cast<int>(m0); ra.m_cnt = static_cast<int>(mc); ra.K = static_cast<int>(K);
        for (int i = 0; i < count; ++i) {
            ra.suh[i] = static_cast<const __half *>(suh_ptrs[i]);
            ra.xh[i] = reinterpret_cast<__half *>(scratch + static_cast<size_t>(i) * xh_one);
        }
        q4_tp2_f16_rot_group_k<<<dim3(K >> 7u, (mc + 7u) >> 3u, static_cast<uint32_t>(count)), 256u, 0, stream>>>(ra);

        if (all_b_fit) {
            Q4Tp2F16WideChunkArgs wa{};
            wa.count = count; wa.m0 = static_cast<int>(m0); wa.m_cnt = static_cast<int>(mc); wa.K = static_cast<int>(K);
            wa.pair_prefix[0] = 0;
            for (int i = 0; i < count; ++i) {
                const int nbi = static_cast<int>(ns[i] >> 7u);
                wa.xh[i] = ra.xh[i]; wa.B[i] = b_ptrs[i];
                wa.svh[i] = static_cast<const __half *>(svh_ptrs[i]);
                wa.y[i] = y_ptrs[i]; wa.y_is_f32[i] = y_is_f32[i];
                wa.N[i] = static_cast<int>(ns[i]); wa.nb_base[i] = 0; wa.n_nb[i] = nbi;
                wa.pair_prefix[i + 1] = wa.pair_prefix[i] + ((nbi + 1) >> 1);
            }
            const dim3 grid(static_cast<uint32_t>(wa.pair_prefix[count]), (mc + 255u) >> 8u, 1u);
            q4_tp2_f16_wide_chunk_k<<<grid, 512u, 0, stream>>>(wa);
        } else {
            uint32_t max_nb_chunk = static_cast<uint32_t>(b_avail / nb_bytes) & ~1u;
            if (max_nb_chunk < 2u) max_nb_chunk = 2u;
            for (int i = 0; i < count; ++i) {
                const uint32_t nbi = ns[i] >> 7u;
                const long long stride_k = static_cast<long long>((ns[i] / 4u) * halves);
                const long long stride_nb = static_cast<long long>(32u * halves);
                for (uint32_t nb0 = 0u; nb0 < nbi; nb0 += max_nb_chunk) {
                    const uint32_t cur_nb = (nbi - nb0 < max_nb_chunk) ? (nbi - nb0) : max_nb_chunk;
                    tf::exl3::Exl3F16PrepackGroupArgs pa{};
                    pa.t[0] = static_cast<const uint32_t *>(t_ptrs[i]) + static_cast<long long>(nb0) * stride_nb;
                    pa.b[0] = reinterpret_cast<uint32_t *>(b_arena);
                    pa.stride_k[0] = stride_k;
                    pa.n_nb[0] = static_cast<int>(cur_nb);
                    pa.n_k16 = static_cast<int>(K >> 4u);
                    pa.count = 1;
                    launch_f16_prepack(halves, pa, cur_nb, stream);

                    Q4Tp2F16WideChunkArgs wa{};
                    wa.count = 1; wa.m0 = static_cast<int>(m0); wa.m_cnt = static_cast<int>(mc); wa.K = static_cast<int>(K);
                    wa.xh[0] = ra.xh[i]; wa.B[0] = pa.b[0];
                    wa.svh[0] = static_cast<const __half *>(svh_ptrs[i]);
                    wa.y[0] = y_ptrs[i]; wa.y_is_f32[0] = y_is_f32[i];
                    wa.N[0] = static_cast<int>(ns[i]);
                    wa.nb_base[0] = static_cast<int>(nb0);
                    wa.n_nb[0] = static_cast<int>(cur_nb);
                    wa.pair_prefix[0] = 0;
                    wa.pair_prefix[1] = static_cast<int>((cur_nb + 1u) >> 1u);
                    const dim3 grid(static_cast<uint32_t>(wa.pair_prefix[1]), (mc + 255u) >> 8u, 1u);
                    q4_tp2_f16_wide_chunk_k<<<grid, 512u, 0, stream>>>(wa);
                }
            }
        }
    }
    return 1;
}

int q4_tp2_exl3_prefill_dense_rs(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4Tp2Exl3Rs rs, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || (M & 1u) != 0u || (K & 127u) != 0u || (N & 127u) != 0u) return 0;
    if (halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    if (sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t n_nb = N >> 7u;
    const size_t xh_bytes = q4_pf_align256(static_cast<size_t>(M) * K * sizeof(uint16_t));
    const size_t b_bytes = q4_pf_align256(static_cast<size_t>(N) * K * sizeof(uint16_t));
    if (xh_bytes + b_bytes > sc->arena_bytes) return 0;
    if (static_cast<size_t>(M >> 1u) * N > rs.slot_f32) return 0;

    __half *xh = reinterpret_cast<__half *>(sc->arena);
    uint32_t *B = reinterpret_cast<uint32_t *>(sc->arena + xh_bytes);

    Q4Tp2F16RotArgs ra{};
    ra.x_bf16 = static_cast<const uint16_t *>(x_bf16);
    ra.suh[0] = static_cast<const __half *>(suh_ptr);
    ra.xh[0] = xh;
    ra.count = 1; ra.m0 = 0; ra.m_cnt = static_cast<int>(M); ra.K = static_cast<int>(K);
    q4_tp2_f16_rot_group_k<<<dim3(K >> 7u, (M + 7u) >> 3u, 1u), 256u, 0, stream>>>(ra);

    tf::exl3::Exl3F16PrepackGroupArgs pa{};
    pa.t[0] = static_cast<const uint32_t *>(t_ptr);
    pa.b[0] = B;
    pa.stride_k[0] = static_cast<long long>((N / 4u) * halves);
    pa.n_nb[0] = static_cast<int>(n_nb);
    pa.n_k16 = static_cast<int>(K >> 4u);
    pa.count = 1;
    launch_f16_prepack(halves, pa, n_nb, stream);

    const dim3 grid((n_nb + 1u) >> 1u, (M + 255u) >> 8u, 1u);
    q4_tp2_f16_wide_rs_k<<<grid, 512u, 0, stream>>>(
        xh, B, static_cast<const __half *>(svh_ptr), y_f32,
        static_cast<int>(M), static_cast<int>(K), static_cast<int>(N), rs);
    return 1;
}

int q4_tp2_mm16_dense_p2p(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4W10Scratch *sc, Q4Tp2Exl3P2p p2p, const uint32_t *d_actual_M, hipStream_t stream
) {
    if (M == 0u || M > 64u || (N & 3u) != 0u || p2p.peer_recv == nullptr) return 0;
    void *y_ptr = y_f32;
    if (!q4_w10_mm16_dense(x_bf16, 1, &t_ptr, &suh_ptr, &svh_ptr, &y_ptr, &N, 1, halves, M, K, sc, stream)) {
        return 0;
    }
    q4_tp2_dense_push_p2p_f32_k<<<M, 256u, 0, stream>>>(
        y_f32, p2p.peer_recv, p2p.peer_flag, p2p.dev_epoch, p2p.dev_block_done,
        p2p.slot_f32, M, N, d_actual_M);
    return 1;
}

void q4_tp2_dense_bf16_wmma(
    const uint16_t *x_bf16, const uint16_t *w_bf16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
) {
    if (M == 0u || N == 0u || (K & 31u) != 0u) return;
    const dim3 g((N + 63u) >> 6u, (M + 63u) >> 6u, 1u);
    if (out_is_f32) q4_tp2_bf16_wmma_64x64_k<1><<<g, 256u, 0, stream>>>(x_bf16, w_bf16, y_out, M, K, N);
    else            q4_tp2_bf16_wmma_64x64_k<0><<<g, 256u, 0, stream>>>(x_bf16, w_bf16, y_out, M, K, N);
}

void q4_tp2_dense_f16_pair_wmma(
    const uint16_t *x_bf16, const uint16_t *wa, const uint16_t *wb,
    uint16_t *ya_bf16, uint16_t *yb_bf16, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
) {
    if (M == 0u || N == 0u || N > 32u || (K & 15u) != 0u) return;
    q4_tp2_dense_f16_pair_wmma_k<<<dim3(1u, (M + 63u) >> 6u), 128u, 0, stream>>>(
        x_bf16, wa, wb, ya_bf16, yb_bf16, M, K, N);
}

/* Lossless redirect for shared TP=1 fallback declaration in q4_w10_api.hpp. */
int q4_w10_w4a8_dense_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K, Q4W10Scratch *sc, hipStream_t stream
) {
    if (sc == nullptr || sc->arena == nullptr) return 0;
    return q4_tp2_exl3_prefill_dense_group(
        x_bf16, count, t_ptrs, suh_ptrs, svh_ptrs, y_ptrs, ns, y_is_f32,
        halves, M, K, sc->arena, sc->arena_bytes, stream);
}
