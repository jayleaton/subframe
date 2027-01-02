#pragma once

// Single-pass BN=256 INT8 WMMA Planar HC prefill kernels (gfx1201, 2 WGs/CU):
//   - Consumes existing packed INT8 dn_q/dn_sc & up_q/up_sc directly in native WMMA lane order
//     (zero weight repacking, zero i8->bf16 unpack, 2x INT8 WMMA throughput).
//   - Single-pass BN=256 down+gates reads h_planar ONCE per stripe and emits per-128 INT8 act_q/act_sc.
//   - Striped in 2048-row slices (35.6 MiB h_planar < 64 MiB MALL) so up+mix reads h_planar from MALL.

namespace {

typedef short q4_hcp_i16x8 __attribute__((ext_vector_type(8)));
typedef int   q4_hcp_i32x2 __attribute__((ext_vector_type(2)));
typedef int   q4_hcp_i32x8 __attribute__((ext_vector_type(8)));

__global__ void __launch_bounds__(256)
q4_w10_part_sq_to_rinv_k(
    const float *__restrict__ part_sq,
    float       *__restrict__ rinv,
    uint32_t total,
    float    eps
) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx >= total) return;
    const float4 *p = reinterpret_cast<const float4 *>(part_sq + (size_t)idx * 16u);
    const float4 a = p[0], b = p[1], c = p[2], d = p[3];
    const float sum = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w))
                    + ((c.x + c.y) + (c.z + c.w)) + ((d.x + d.y) + (d.z + d.w));
    rinv[idx] = rsqrtf(sum * (1.0f / 2048.0f) + eps);
}

#if TF_DEVICE_WMMA_GFX12
static __device__ __forceinline__ float q4_hcp_fast_sig(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}
static __device__ __forceinline__ float q4_hcp_fast_silu(float x) {
    return x * q4_hcp_fast_sig(x);
}
static __device__ __forceinline__ int q4_hcp_i8_off128(int r, int u) {
    return r * 128 + ((u ^ (r & 15)) << 3);
}
static __device__ __forceinline__ int q4_hcp_i8_off256(int r, int u) {
    return r * 256 + ((u ^ (r & 15)) << 3);
}
static __device__ __forceinline__ float q4_hcp_max_xor16(float am) {
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0xb1, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(am), 0x4e, 0xf, 0xf, true)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(am), __float_as_uint(am), 0x32107654u, 0xba98fedcu, false, false)));
    am = fmaxf(am, __uint_as_float(__builtin_amdgcn_permlane16(__float_as_uint(am), __float_as_uint(am), 0xfedcba98u, 0x76543210u, false, false)));
    return am;
}
static __device__ __forceinline__ uint32_t q4_hcp_q4(float v0, float v1, float v2, float v3, float inv) {
    const int i0 = max(-127, min(127, __float2int_rn(v0 * inv)));
    const int i1 = max(-127, min(127, __float2int_rn(v1 * inv)));
    const int i2 = max(-127, min(127, __float2int_rn(v2 * inv)));
    const int i3 = max(-127, min(127, __float2int_rn(v3 * inv)));
    return ((uint32_t)(uint8_t)(int8_t)i0)
         | ((uint32_t)(uint8_t)(int8_t)i1 << 8u)
         | ((uint32_t)(uint8_t)(int8_t)i2 << 16u)
         | ((uint32_t)(uint8_t)(int8_t)i3 << 24u);
}
static __device__ __forceinline__ uint2 q4_hcp_quant8_128(const float (&v)[8], float &out_sc) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = fmaxf(am, fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    am = q4_hcp_max_xor16(am);
    out_sc = (am > 0.f) ? (am * (1.f / 127.f)) : 0.f;
    const float inv = (am > 0.f) ? (127.f / am) : 0.f;
    return make_uint2(q4_hcp_q4(v[0], v[1], v[2], v[3], inv), q4_hcp_q4(v[4], v[5], v[6], v[7], inv));
}
static __device__ __forceinline__ void q4_hcp_unpack_bf16_norm8(
    tf_exl3::u32x4 hv, float4 n0, float4 n1, float (&v)[8]
) {
    const float ns[8] = { n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i]     = __uint_as_float((hv[i] & 0xFFFFu) << 16u) * ns[2 * i];
        v[2 * i + 1] = __uint_as_float(hv[i] & 0xFFFF0000u)      * ns[2 * i + 1];
    }
}
static __device__ __forceinline__ void q4_hcp_deq_fma(
    float4 sa, float4 sb, float wsc, q4_hcp_i32x8 dv, tf_exl3::hc_f32x8 &acc
) {
    const float sc[8] = { sa.x * wsc, sa.y * wsc, sa.z * wsc, sa.w * wsc,
                          sb.x * wsc, sb.y * wsc, sb.z * wsc, sb.w * wsc };
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = fmaf(sc[e], (float)dv[e], acc[e]);
}
#endif

#define Q4_HCP_LB256_8 __launch_bounds__(256)

/* Single-pass BM=16*BM_TILES, BN=256, BK=128 INT8 WMMA HC down+gates (256T, <=16.75 KiB LDS -> 2 WGs/CU). */
template <int BM_TILES>
__global__ void Q4_HCP_LB256_8
q4_w10_hc_gates_i8_planar_b(
    const void   *__restrict__ h_planar,
    const float  *__restrict__ rinv,
    const float  *__restrict__ hc_norm,
    const int8_t *__restrict__ dn_q,
    const float  *__restrict__ dn_sc,
    int8_t       *__restrict__ act_q,
    float        *__restrict__ act_sc,
    void         *__restrict__ inj_out,
    int m0, int m_count, int n_down, int h_rs, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    static_assert(BM_TILES == 1 || BM_TILES == 2, "BM_TILES must be 1 or 2");
    using namespace tf_exl3;
    constexpr int STREAMS = 4, DIMS = 2048, LOW = 256, K = 8192, N_KB = 64;
    constexpr int BM = BM_TILES * 16;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;

    const int loc_m0 = blockIdx.y * BM;
    const int g_m0 = m0 + loc_m0;
    const int R = min(BM, m_count - loc_m0);
    if (R <= 0) return;

    const int nt0 = wave * 2;
    const int nt1 = nt0 + 1;
    const int col0 = nt0 * 16;
    const int col1 = nt1 * 16;
    const bool do_inj = (n_down > LOW);
    const bool has_inj = do_inj && (wave < BM_TILES);

    union HcDownSm {
        struct {
            int8_t xs[2][BM * 128];
            int8_t inj[2][4 * 128];
            float  x_sc[2][BM];
        } k;
        float epi[16][LOW + 4];
    };
    __shared__ __attribute__((aligned(16))) HcDownSm sm;
    __shared__ float s_rinv[BM][4];

    if (tid < BM * 4) {
        const int rr = tid >> 2, ss = tid & 3;
        s_rinv[rr][ss] = rinv[(long long)(g_m0 + min(rr, R - 1)) * 4 + ss];
    }
    lds_barrier();

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int xr0 = tid >> 4, xc8 = tid & 15;
    const int r0_c = min(xr0, R - 1);
    const int r1_c = (BM_TILES == 2) ? min(xr0 + 16, R - 1) : 0;
    const int mr0 = g_m0 + r0_c, mr1 = g_m0 + r1_c;
    const uint16_t *h16 = static_cast<const uint16_t *>(h_planar);
    const u32x4 *dn_p0 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt0 * K * 16);
    const u32x4 *dn_p1 = reinterpret_cast<const u32x4 *>(dn_q + (long long)nt1 * K * 16);

    const int ir = tid >> 3, ik = (tid & 7) * 16;
    const bool load_inj = (do_inj && tid < 32);

    u32x4 hv0{}, hv1{}, iv{};
    int cur_kb = 0;

    auto fetch128 = [&](int kb) {
        const int s = kb >> 4;
        const int d_off = (kb & 15) * 128 + xc8 * 8;
        cur_kb = kb;
        const uint16_t *hs = h16 + (long long)s * h_ss + d_off;
        hv0 = *gl(reinterpret_cast<const u32x4 *>(hs + (long long)mr0 * h_rs));
        if constexpr (BM_TILES == 2) {
            hv1 = *gl(reinterpret_cast<const u32x4 *>(hs + (long long)mr1 * h_rs));
        }
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(
                dn_q + (long long)(LOW + ir) * K + kb * 128 + ik));
        }
    };
    auto stash128 = [&](int buf) {
        const int s = cur_kb >> 4;
        const int d_off = (cur_kb & 15) * 128 + xc8 * 8;
        const float *np = hc_norm + (long long)s * DIMS + d_off;
        const float4 nw0 = *gl(reinterpret_cast<const float4 *>(np));
        const float4 nw1 = *gl(reinterpret_cast<const float4 *>(np + 4));
        float v0[8], sc0 = 0.f;
        q4_hcp_unpack_bf16_norm8(hv0, nw0, nw1, v0);
        *reinterpret_cast<uint2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(xr0, xc8)]) = q4_hcp_quant8_128(v0, sc0);
        if constexpr (BM_TILES == 2) {
            float v1[8], sc1 = 0.f;
            q4_hcp_unpack_bf16_norm8(hv1, nw0, nw1, v1);
            *reinterpret_cast<uint2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(xr0 + 16, xc8)]) = q4_hcp_quant8_128(v1, sc1);
            if (xc8 == 0) sm.k.x_sc[buf][xr0 + 16] = s_rinv[r1_c][s] * sc1;
        }
        if (xc8 == 0) sm.k.x_sc[buf][xr0] = s_rinv[r0_c][s] * sc0;
        if (load_inj) *reinterpret_cast<u32x4 *>(&sm.k.inj[buf][ir * 128 + ik]) = iv;
    };

    hc_f32x8 acc0[BM_TILES], acc1[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) { acc0[mt] = hc_f32x8{}; acc1[mt] = hc_f32x8{}; }
    hc_f32x8 inj_acc = hc_f32x8{};

    auto compute128 = [&](int buf, int kb) {
        q4_hcp_i32x8 d0[BM_TILES], d1[BM_TILES];
#pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) { d0[mt] = q4_hcp_i32x8{}; d1[mt] = q4_hcp_i32x8{}; }
        const int k32_base = kb * 4;
        const u32x4 *p0_cur = dn_p0 + k32_base * 32 + lane;
        const u32x4 *p1_cur = dn_p1 + k32_base * 32 + lane;
        u32x4 w0 = *gl(p0_cur);
        u32x4 w1 = *gl(p1_cur);
#pragma unroll
        for (int c32 = 0; c32 < 4; ++c32) {
            u32x4 w0_n{}, w1_n{};
            if (c32 + 1 < 4) {
                w0_n = *gl(p0_cur + (c32 + 1) * 32);
                w1_n = *gl(p1_cur + (c32 + 1) * 32);
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int u = c32 * 4 + kk * 2 + wm_h;
                const q4_hcp_i32x2 xa0 = *reinterpret_cast<const q4_hcp_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(wm_m, u)]);
                const q4_hcp_i32x2 wb0 = {(int)w0[2 * kk], (int)w0[2 * kk + 1]};
                const q4_hcp_i32x2 wb1 = {(int)w1[2 * kk], (int)w1[2 * kk + 1]};
                d0[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb0, d0[0], false);
                d1[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa0, true, wb1, d1[0], false);
                if constexpr (BM_TILES == 2) {
                    const q4_hcp_i32x2 xa1 = *reinterpret_cast<const q4_hcp_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(16 + wm_m, u)]);
                    d0[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb0, d0[1], false);
                    d1[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa1, true, wb1, d1[1], false);
                }
            }
            w0 = w0_n;
            w1 = w1_n;
        }
        const float wsc0 = dn_sc[(long long)(col0 + wm_c) * N_KB + kb];
        const float wsc1 = dn_sc[(long long)(col1 + wm_c) * N_KB + kb];
        const float4 s0a = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][8 * wm_h]);
        const float4 s0b = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][8 * wm_h + 4]);
        q4_hcp_deq_fma(s0a, s0b, wsc0, d0[0], acc0[0]);
        q4_hcp_deq_fma(s0a, s0b, wsc1, d1[0], acc1[0]);
        float4 s1a{}, s1b{};
        if constexpr (BM_TILES == 2) {
            s1a = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][16 + 8 * wm_h]);
            s1b = *reinterpret_cast<const float4 *>(&sm.k.x_sc[buf][16 + 8 * wm_h + 4]);
            q4_hcp_deq_fma(s1a, s1b, wsc0, d0[1], acc0[1]);
            q4_hcp_deq_fma(s1a, s1b, wsc1, d1[1], acc1[1]);
        }
        if (has_inj) {
            q4_hcp_i32x8 d_inj = q4_hcp_i32x8{};
            const int row_base = wave * 16 + wm_m;
#pragma unroll
            for (int u = 0; u < 16; u += 2) {
                const int uu = u + wm_h;
                const q4_hcp_i32x2 xai = *reinterpret_cast<const q4_hcp_i32x2 *>(&sm.k.xs[buf][q4_hcp_i8_off128(row_base, uu)]);
                const q4_hcp_i32x2 bi = (wm_c < STREAMS)
                    ? *reinterpret_cast<const q4_hcp_i32x2 *>(&sm.k.inj[buf][wm_c * 128 + uu * 8])
                    : q4_hcp_i32x2{0, 0};
                d_inj = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xai, true, bi, d_inj, false);
            }
            if (wm_c < STREAMS) {
                const float isc = dn_sc[(long long)(LOW + wm_c) * N_KB + kb];
                if (wave == 0) q4_hcp_deq_fma(s0a, s0b, isc, d_inj, inj_acc);
                else if constexpr (BM_TILES == 2) q4_hcp_deq_fma(s1a, s1b, isc, d_inj, inj_acc);
            }
        }
    };

    fetch128(0);
    stash128(0);
    lds_barrier();

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < N_KB; kb += 2) {
        fetch128(kb + 1);
        compute128(0, kb);
        stash128(1);
        lds_barrier();

        if (kb + 2 < N_KB) fetch128(kb + 2);
        compute128(1, kb + 1);
        if (kb + 2 < N_KB) {
            stash128(0);
            lds_barrier();
        }
    }

#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        const int r_off = mt * 16;
        if (r_off >= R) break;
        lds_barrier();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.epi[8 * wm_h + e][col0 + wm_c] = q4_hcp_fast_silu(acc0[mt][e] * 0.25f);
            sm.epi[8 * wm_h + e][col1 + wm_c] = q4_hcp_fast_silu(acc1[mt][e] * 0.25f);
        }
        lds_barrier();
        if (r_off + xr0 < R) {
            const long long lrow = loc_m0 + r_off + xr0;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
                const float4 a4 = *reinterpret_cast<const float4 *>(&sm.epi[xr0][hh * 128 + xc8 * 8]);
                const float4 b4 = *reinterpret_cast<const float4 *>(&sm.epi[xr0][hh * 128 + xc8 * 8 + 4]);
                const float v[8] = { a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w };
                float sc = 0.f;
                *reinterpret_cast<uint2 *>(act_q + lrow * LOW + hh * 128 + xc8 * 8) = q4_hcp_quant8_128(v, sc);
                if (xc8 == 0) act_sc[lrow * 2 + hh] = sc;
            }
        }
    }
    if (has_inj && wm_c < STREAMS && inj_out != nullptr) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = wave * 16 + 8 * wm_h + e;
            if (r < R) {
                static_cast<uint16_t *>(inj_out)[(long long)(g_m0 + r) * STREAMS + wm_c] =
                    float_to_bf16(2.0f * q4_hcp_fast_sig(inj_acc[e] * 0.25f));
            }
        }
    }
#else
    (void)h_planar; (void)rinv; (void)hc_norm; (void)dn_q; (void)dn_sc;
    (void)act_q; (void)act_sc; (void)inj_out; (void)m0; (void)m_count;
    (void)n_down; (void)h_rs; (void)h_ss;
    __builtin_trap();
#endif
}

/* Persistent BM=64, BN=128 INT8 WMMA HC up+mix (256T, 17.5 KiB LDS -> 2 WGs/CU, coalesced uint4 stores). */
__global__ void Q4_HCP_LB256_8
q4_w10_hc_mix_i8_planar_b(
    const int8_t *__restrict__ act_q,
    const float  *__restrict__ act_sc,
    const int8_t *__restrict__ up_q,
    const float  *__restrict__ up_sc,
    const void   *__restrict__ h_planar,
    const float  *__restrict__ rinv,
    const float  *__restrict__ hc_norm,
    void         *__restrict__ mixed,
    int m0, int m_count, int h_rs, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, N_KB = 2;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int n_by = (m_count + 63) >> 6;

    union HcMixSm {
        struct {
            int8_t act_s[64 * LOW];
            float  act_sc_s[64][2];
            float  s_rinv[64][4];
        } in;
        uint16_t out_s[64][128];
    };
    __shared__ __attribute__((aligned(16))) HcMixSm sm;

    const int q = bx >> 3, dp_loc = wave & 3, mh = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc;
    const int d0_w = bx * 128 + dp_loc * 32;
    const int r_base = mh * 32;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const int a_r0 = tid >> 5, a_u = tid & 31;
    const int st_r0 = tid >> 4, st_c8 = (tid & 15) * 8;

    for (int by = blockIdx.y; by < n_by; by += gridDim.y) {
        const int loc_m0 = by * 64;
        const int g_m0 = m0 + loc_m0;
        const int R = min(64, m_count - loc_m0);
        if (R <= 0) break;

        {
            const int rr = tid >> 2, ss = tid & 3;
            sm.in.s_rinv[rr][ss] = (rr < R) ? rinv[(long long)(g_m0 + rr) * 4 + ss] : 0.f;
        }
        if (tid < 128) {
            const int rr = tid >> 1, kb = tid & 1;
            sm.in.act_sc_s[rr][kb] = (rr < R) ? act_sc[(long long)(loc_m0 + rr) * 2 + kb] : 0.f;
        }
        for (int r = a_r0; r < R; r += 8) {
            const uint2 v = *gl(reinterpret_cast<const uint2 *>(act_q + (long long)(loc_m0 + r) * LOW + a_u * 8));
            *reinterpret_cast<uint2 *>(&sm.in.act_s[q4_hcp_i8_off256(r, a_u)]) = v;
        }
        lds_barrier();

        hc_f32x8 pair_a[2] = {hc_f32x8{}, hc_f32x8{}};
        hc_f32x8 pair_b[2] = {hc_f32x8{}, hc_f32x8{}};

#pragma clang loop unroll(disable)
        for (int s_i = 0; s_i < STREAMS; ++s_i) {
            const int s = s_i ^ (by & 3);
            hc_f32x8 ga[2] = {hc_f32x8{}, hc_f32x8{}};
            hc_f32x8 gb[2] = {hc_f32x8{}, hc_f32x8{}};
            const long long s_base = ((long long)q * 16 * 65536) + ((long long)s * 32 + d_pair) * 512;
            const uint16_t *h_s = static_cast<const uint16_t *>(h_planar) + (long long)s * h_ss + d0_w;
            q4_hcp_i16x8 xta[2], xtb[2];
#pragma unroll
            for (int kb = 0; kb < N_KB; ++kb) {
                q4_hcp_i32x8 da[2] = {q4_hcp_i32x8{}, q4_hcp_i32x8{}};
                q4_hcp_i32x8 db[2] = {q4_hcp_i32x8{}, q4_hcp_i32x8{}};
                const int p0 = kb * 8;
                const u32x4 *up_p = reinterpret_cast<const u32x4 *>(up_q + s_base + (long long)p0 * 65536) + lane;
#pragma unroll 4
                for (int pp = 0; pp < 8; ++pp) {
                    const u32x4 u = *gl(up_p + (long long)pp * 4096);
                    const q4_hcp_i32x2 wa = {(int)u[0], (int)u[1]};
                    const q4_hcp_i32x2 wb = {(int)u[2], (int)u[3]};
                    const int u8 = (p0 + pp) * 2 + wm_h;
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rm = r_base + mt * 16 + wm_m;
                        const int mr = (rm < R) ? rm : 0;
                        const q4_hcp_i32x2 xa = *reinterpret_cast<const q4_hcp_i32x2 *>(&sm.in.act_s[q4_hcp_i8_off256(mr, u8)]);
                        da[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da[mt], false);
                        db[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db[mt], false);
                    }
                }
                if (kb == 1) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rloc_tr = min(r_base + mt * 16 + 8 * wm_h + vj, R - 1);
                        const uint16_t *hr = h_s + (long long)(g_m0 + rloc_tr) * h_rs + 8 * cg;
                        xta[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                            (__attribute__((address_space(1))) q4_hcp_i16x8 *)(uintptr_t)hr);
                        xtb[mt] = __builtin_amdgcn_global_load_tr_b128_v8i16(
                            (__attribute__((address_space(1))) q4_hcp_i16x8 *)(uintptr_t)(hr + 16));
                    }
                }
                const float sc_a = up_sc[((long long)s * DIMS + d0_w + wm_c) * N_KB + kb];
                const float sc_b = up_sc[((long long)s * DIMS + d0_w + 16 + wm_c) * N_KB + kb];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rloc = r_base + mt * 16 + 8 * wm_h + e;
                        const float asc = (rloc < R) ? sm.in.act_sc_s[rloc][kb] : 0.f;
                        ga[mt][e] = fmaf(sc_a * asc, (float)da[mt][e], ga[mt][e]);
                        gb[mt][e] = fmaf(sc_b * asc, (float)db[mt][e], gb[mt][e]);
                    }
                }
            }
            const float sc_na = hc_norm[(long long)s * DIMS + d0_w + wm_c];
            const float sc_nb = hc_norm[(long long)s * DIMS + d0_w + 16 + wm_c];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = r_base + mt * 16 + 8 * wm_h + e;
                    const float rv = (rloc < R) ? sm.in.s_rinv[rloc][s] : 0.f;
                    const float xa = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xta[mt][e])) * rv) * sc_na;
                    const float xb = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb[mt][e])) * rv) * sc_nb;
                    pair_a[mt][e] = fmaf(q4_hcp_fast_sig(ga[mt][e]), xa, pair_a[mt][e]);
                    pair_b[mt][e] = fmaf(q4_hcp_fast_sig(gb[mt][e]), xb, pair_b[mt][e]);
                }
            }
        }

        lds_barrier();
        const int col_l = dp_loc * 32 + wm_c;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = r_base + mt * 16 + 8 * wm_h + e;
                sm.out_s[r][col_l]      = hc_fuse_to_u16<2>(pair_a[mt][e] * 0.25f);
                sm.out_s[r][col_l + 16] = hc_fuse_to_u16<2>(pair_b[mt][e] * 0.25f);
            }
        }
        lds_barrier();
        for (int r = st_r0; r < R; r += 16) {
            uint16_t *mr = static_cast<uint16_t *>(mixed) + (long long)(g_m0 + r) * DIMS + bx * 128 + st_c8;
            *reinterpret_cast<uint4 *>(mr) = *reinterpret_cast<const uint4 *>(&sm.out_s[r][st_c8]);
        }
        if (by + (int)gridDim.y < n_by) lds_barrier();
    }
#else
    (void)act_q; (void)act_sc; (void)up_q; (void)up_sc; (void)h_planar;
    (void)rinv; (void)hc_norm; (void)mixed; (void)m0; (void)m_count; (void)h_rs; (void)h_ss;
    __builtin_trap();
#endif
}
#undef Q4_HCP_LB256_8

}  // namespace
