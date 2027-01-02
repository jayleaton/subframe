#pragma once

// Single-pass BN=256 Native FP16 WMMA Planar HC prefill kernels (gfx1201, >= 2 WGs/CU):
//   - Consumes packed native FP16 dn_f16 & up_f16 directly in WMMA12 512B coalesced wave bursts.
//   - Zero INT8 weight or activation quantization, zero scales.
//   - Striped in 2048-row slices (35.6 MiB h_planar < 64 MiB MALL) so up+mix reads h_planar from MALL.

namespace {

typedef short q4_hcf_i16x8 __attribute__((ext_vector_type(8)));

__global__ void __launch_bounds__(256)
q4_w10_f16_part_sq_to_rinv_k(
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
static __device__ __forceinline__ float q4_hcf_sig(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}
static __device__ __forceinline__ float q4_hcf_silu(float x) {
    return x * q4_hcf_sig(x);
}
static __device__ __forceinline__ int q4_hcf_off64(int r, int u) {
    return r * 64 + ((u ^ (r & 7)) << 3);
}
static __device__ __forceinline__ int q4_hcf_off256(int r, int u) {
    return r * 256 + ((u ^ (r & 7)) << 3);
}
static __device__ __forceinline__ tf_exl3::u32x4 q4_hcf_bf16_norm_to_f16x8(
    tf_exl3::u32x4 hv, float4 n0, float4 n1, float rv
) {
    const float ns[8] = { n0.x * rv, n0.y * rv, n0.z * rv, n0.w * rv,
                          n1.x * rv, n1.y * rv, n1.z * rv, n1.w * rv };
    float vf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vf[2 * i]     = __uint_as_float((hv[i] & 0xFFFFu) << 16u) * ns[2 * i];
        vf[2 * i + 1] = __uint_as_float(hv[i] & 0xFFFF0000u)      * ns[2 * i + 1];
    }
    return tf_exl3::hc_pack8_f16(vf);
}
#endif

/* Single-pass BM=16*BM_TILES, BN=256, BK=64 Native FP16 WMMA HC down+gates (256T, <=10 KiB LDS -> >=2 WGs/CU). */
template <int BM_TILES>
__global__ void __launch_bounds__(256)
q4_w10_hc_gates_f16_planar_b(
    const void     *__restrict__ h_planar,
    const float    *__restrict__ rinv,
    const float    *__restrict__ hc_norm,
    const uint16_t *__restrict__ dn_f16,
    uint16_t       *__restrict__ act_f16,
    void           *__restrict__ inj_out,
    int m0, int m_count, int n_down, int h_rs, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    static_assert(BM_TILES == 1 || BM_TILES == 2, "BM_TILES must be 1 or 2");
    using namespace tf_exl3;
    constexpr int STREAMS = 4, DIMS = 2048, LOW = 256, K = 8192, N_K64 = 128;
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

    union HcF16DownSm {
        struct {
            uint16_t xs[2][BM * 64]; // <= 8 KiB
            uint16_t inj[2][4 * 64]; // 1 KiB
        } k;
        uint16_t epi[16][LOW + 8];   // 8.25 KiB
    };
    __shared__ __attribute__((aligned(16))) HcF16DownSm sm;
    __shared__ float s_rinv[BM][4];

    if (tid < BM * 4) {
        const int rr = tid >> 2, ss = tid & 3;
        s_rinv[rr][ss] = rinv[(long long)(g_m0 + min(rr, R - 1)) * 4 + ss];
    }
    lds_barrier();

    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int xr0 = tid >> 3, xc8 = tid & 7; // 32 rows x 8 chunks of 8 = 64 elems!
    const bool x_active = (BM_TILES == 2) || (xr0 < 16);
    const int r_c = min(xr0, R - 1);
    const int mr = g_m0 + r_c;
    const uint16_t *h16 = static_cast<const uint16_t *>(h_planar);
    const u32x4 *dn_p0 = reinterpret_cast<const u32x4 *>(dn_f16) + (long long)nt0 * 512 * 32;
    const u32x4 *dn_p1 = reinterpret_cast<const u32x4 *>(dn_f16) + (long long)nt1 * 512 * 32;

    const int ir = tid >> 3, ik = (tid & 7) * 8;
    const bool load_inj = (do_inj && tid < 32);

    u32x4 hv{}, iv{};
    int cur_k64 = 0;

    auto fetch64 = [&](int k64) {
        const int s = k64 >> 5;
        const int d_off = (k64 & 31) * 64 + xc8 * 8;
        cur_k64 = k64;
        if (x_active) {
            const uint16_t *hs = h16 + (long long)s * h_ss + (long long)mr * h_rs + d_off;
            hv = *gl(reinterpret_cast<const u32x4 *>(hs));
        }
        if (load_inj) {
            iv = *gl(reinterpret_cast<const u32x4 *>(dn_f16 + (long long)(LOW + ir) * K + k64 * 64 + ik));
        }
    };
    auto stash64 = [&](int buf) {
        const int s = cur_k64 >> 5;
        const int d_off = (cur_k64 & 31) * 64 + xc8 * 8;
        if (x_active) {
            const float *np = hc_norm + (long long)s * DIMS + d_off;
            const float4 nw0 = *gl(reinterpret_cast<const float4 *>(np));
            const float4 nw1 = *gl(reinterpret_cast<const float4 *>(np + 4));
            *reinterpret_cast<u32x4 *>(&sm.k.xs[buf][q4_hcf_off64(xr0, xc8)]) =
                q4_hcf_bf16_norm_to_f16x8(hv, nw0, nw1, s_rinv[r_c][s]);
        }
        if (load_inj) *reinterpret_cast<u32x4 *>(&sm.k.inj[buf][ir * 64 + ik]) = iv;
    };

    hc_f32x8 acc0[BM_TILES], acc1[BM_TILES];
#pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) { acc0[mt] = hc_f32x8{}; acc1[mt] = hc_f32x8{}; }
    hc_f32x8 inj_acc = hc_f32x8{};

    auto compute64 = [&](int buf, int k64) {
        const int kt_base = k64 * 4;
        const u32x4 *p0_cur = dn_p0 + (long long)kt_base * 32 + lane;
        const u32x4 *p1_cur = dn_p1 + (long long)kt_base * 32 + lane;
        u32x4 w0 = *gl(p0_cur);
        u32x4 w1 = *gl(p1_cur);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            u32x4 w0_n{}, w1_n{};
            if (s + 1 < 4) {
                w0_n = *gl(p0_cur + (s + 1) * 32);
                w1_n = *gl(p1_cur + (s + 1) * 32);
            }
            const int u = s * 2 + wm_h;
            const hc_f16x8 xa0 = *reinterpret_cast<const hc_f16x8 *>(&sm.k.xs[buf][q4_hcf_off64(wm_m, u)]);
            const hc_f16x8 wb0 = __builtin_bit_cast(hc_f16x8, w0);
            const hc_f16x8 wb1 = __builtin_bit_cast(hc_f16x8, w1);
            acc0[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb0, acc0[0]);
            acc1[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa0, wb1, acc1[0]);
            if constexpr (BM_TILES == 2) {
                const hc_f16x8 xa1 = *reinterpret_cast<const hc_f16x8 *>(&sm.k.xs[buf][q4_hcf_off64(16 + wm_m, u)]);
                acc0[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb0, acc0[1]);
                acc1[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa1, wb1, acc1[1]);
            }
            if (has_inj) {
                const hc_f16x8 xai = (wave == 0)
                    ? xa0
                    : *reinterpret_cast<const hc_f16x8 *>(&sm.k.xs[buf][q4_hcf_off64(wave * 16 + wm_m, u)]);
                const hc_f16x8 bi = (wm_c < STREAMS)
                    ? *reinterpret_cast<const hc_f16x8 *>(&sm.k.inj[buf][wm_c * 64 + u * 8])
                    : hc_f16x8{0, 0, 0, 0, 0, 0, 0, 0};
                inj_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xai, bi, inj_acc);
            }
            w0 = w0_n;
            w1 = w1_n;
        }
    };

    fetch64(0);
    stash64(0);
    lds_barrier();

#pragma clang loop unroll(disable)
    for (int k64 = 0; k64 < N_K64; k64 += 2) {
        fetch64(k64 + 1);
        compute64(0, k64);
        stash64(1);
        lds_barrier();

        if (k64 + 2 < N_K64) fetch64(k64 + 2);
        compute64(1, k64 + 1);
        if (k64 + 2 < N_K64) {
            stash64(0);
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
            sm.epi[8 * wm_h + e][col0 + wm_c] = hc_f32_to_f16_clamped(q4_hcf_silu(acc0[mt][e] * 0.25f));
            sm.epi[8 * wm_h + e][col1 + wm_c] = hc_f32_to_f16_clamped(q4_hcf_silu(acc1[mt][e] * 0.25f));
        }
        lds_barrier();
        const int er = tid >> 4;
        const int ec = (tid & 15) * 16; // 16 FP16s = 32B -> 2 x u32x4 per thread!
        if (r_off + er < R) {
            const long long lrow = loc_m0 + r_off + er;
            *reinterpret_cast<u32x4 *>(act_f16 + lrow * LOW + ec + 0) = *reinterpret_cast<const u32x4 *>(&sm.epi[er][ec + 0]);
            *reinterpret_cast<u32x4 *>(act_f16 + lrow * LOW + ec + 8) = *reinterpret_cast<const u32x4 *>(&sm.epi[er][ec + 8]);
        }
    }
    if (has_inj && wm_c < STREAMS && inj_out != nullptr) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = wave * 16 + 8 * wm_h + e;
            if (r < R) {
                static_cast<uint16_t *>(inj_out)[(long long)(g_m0 + r) * STREAMS + wm_c] =
                    float_to_bf16(2.0f * q4_hcf_sig(inj_acc[e] * 0.25f));
            }
        }
    }
#else
    (void)h_planar; (void)rinv; (void)hc_norm; (void)dn_f16;
    (void)act_f16; (void)inj_out; (void)m0; (void)m_count;
    (void)n_down; (void)h_rs; (void)h_ss;
    __builtin_trap();
#endif
}

/* Persistent BM=32, BN=128 Native FP16 WMMA HC up+mix (256T, 16.5 KiB LDS -> 3 WGs/CU, 0 spills). */
__global__ void __launch_bounds__(256)
q4_w10_hc_mix_f16_planar_b(
    const uint16_t *__restrict__ act_f16,
    const uint16_t *__restrict__ up_f16,
    const void     *__restrict__ h_planar,
    const float    *__restrict__ rinv,
    const float    *__restrict__ hc_norm,
    void           *__restrict__ mixed,
    int m0, int m_count, int h_rs, long long h_ss
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf_exl3;
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int n_by = (m_count + 31) >> 5;

    union HcF16MixSm {
        struct {
            uint16_t act_s[32 * LOW]; // 16 KiB
            float    s_rinv[32][4];   // 0.5 KiB
        } in;
        uint16_t out_s[32][128];      // 8 KiB
    };
    __shared__ __attribute__((aligned(16))) HcF16MixSm sm;

    const int q = bx >> 3, dp_loc = wave & 3, mt = wave >> 2;
    const int d_pair = (bx & 7) * 4 + dp_loc;
    const int d0_w = bx * 128 + dp_loc * 32;
    const int r_base = mt * 16;
    const int wm_m = lane & 15, wm_c = lane & 15, wm_h = lane >> 4;
    const int cg = (lane >> 3) & 1, vj = lane & 7;
    const int a_r0 = tid >> 5, a_u = tid & 31;
    const int st_r0 = tid >> 4, st_c8 = (tid & 15) * 8;

    for (int by = blockIdx.y; by < n_by; by += gridDim.y) {
        const int loc_m0 = by * 32;
        const int g_m0 = m0 + loc_m0;
        const int R = min(32, m_count - loc_m0);
        if (R <= 0) break;

        if (tid < 128) {
            const int rr = tid >> 2, ss = tid & 3;
            sm.in.s_rinv[rr][ss] = (rr < R) ? rinv[(long long)(g_m0 + rr) * 4 + ss] : 0.f;
        }
        for (int r = a_r0; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4 *>(act_f16 + (long long)(loc_m0 + r) * LOW + a_u * 8));
            *reinterpret_cast<u32x4 *>(&sm.in.act_s[q4_hcf_off256(r, a_u)]) = v;
        }
        lds_barrier();

        hc_f32x8 pair_a = hc_f32x8{}, pair_b = hc_f32x8{};
        const int mr = (r_base + wm_m < R) ? (r_base + wm_m) : 0;

#pragma clang loop unroll(disable)
        for (int s_i = 0; s_i < STREAMS; ++s_i) {
            const int s = s_i ^ (by & 3);
            hc_f32x8 ga = hc_f32x8{}, gb = hc_f32x8{};
            const u32x4 *up_s = reinterpret_cast<const u32x4 *>(up_f16)
                              + (long long)q * 16 * 8192 + ((long long)s * 32 + d_pair) * 64;
            const uint16_t *h_s = static_cast<const uint16_t *>(h_planar) + (long long)s * h_ss + d0_w;
            q4_hcf_i16x8 xta{}, xtb{};

            u32x4 wa_r = *gl(up_s + 0 * 32 + lane);
            u32x4 wb_r = *gl(up_s + 1 * 32 + lane);
#pragma unroll 4
            for (int pp = 0; pp < 16; ++pp) {
                const hc_f16x8 wa = __builtin_bit_cast(hc_f16x8, wa_r);
                const hc_f16x8 wb = __builtin_bit_cast(hc_f16x8, wb_r);
                if (pp + 1 < 16) {
                    const u32x4 *np = up_s + (long long)(pp + 1) * 8192;
                    wa_r = *gl(np + 0 * 32 + lane);
                    wb_r = *gl(np + 1 * 32 + lane);
                } else {
                    const int rloc_tr = min(r_base + 8 * wm_h + vj, R - 1);
                    const uint16_t *hr = h_s + (long long)(g_m0 + rloc_tr) * h_rs + 8 * cg;
                    xta = __builtin_amdgcn_global_load_tr_b128_v8i16(
                        (__attribute__((address_space(1))) q4_hcf_i16x8 *)(uintptr_t)hr);
                    xtb = __builtin_amdgcn_global_load_tr_b128_v8i16(
                        (__attribute__((address_space(1))) q4_hcf_i16x8 *)(uintptr_t)(hr + 16));
                }
                const int u8 = pp * 2 + wm_h;
                const hc_f16x8 xa = *reinterpret_cast<const hc_f16x8 *>(&sm.in.act_s[q4_hcf_off256(mr, u8)]);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wa, ga);
                gb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, wb, gb);
            }
            const float sc_na = hc_norm[(long long)s * DIMS + d0_w + wm_c];
            const float sc_nb = hc_norm[(long long)s * DIMS + d0_w + 16 + wm_c];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rloc = r_base + 8 * wm_h + e;
                const float rv = (rloc < R) ? sm.in.s_rinv[rloc][s] : 0.f;
                const float xa = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xta[e])) * rv) * sc_na;
                const float xb = (hc_fuse_from_u16<2>(static_cast<uint16_t>(xtb[e])) * rv) * sc_nb;
                pair_a[e] = fmaf(q4_hcf_sig(ga[e]), xa, pair_a[e]);
                pair_b[e] = fmaf(q4_hcf_sig(gb[e]), xb, pair_b[e]);
            }
        }

        lds_barrier();
        const int col_l = dp_loc * 32 + wm_c;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = r_base + 8 * wm_h + e;
            sm.out_s[r][col_l]      = hc_fuse_to_u16<2>(pair_a[e] * 0.25f);
            sm.out_s[r][col_l + 16] = hc_fuse_to_u16<2>(pair_b[e] * 0.25f);
        }
        lds_barrier();
        for (int r = st_r0; r < R; r += 16) {
            uint16_t *mr_p = static_cast<uint16_t *>(mixed) + (long long)(g_m0 + r) * DIMS + bx * 128 + st_c8;
            *reinterpret_cast<uint4 *>(mr_p) = *reinterpret_cast<const uint4 *>(&sm.out_s[r][st_c8]);
        }
        if (by + (int)gridDim.y < n_by) lds_barrier();
    }
#else
    (void)act_f16; (void)up_f16; (void)h_planar; (void)rinv; (void)hc_norm;
    (void)mixed; (void)m0; (void)m_count; (void)h_rs; (void)h_ss;
    __builtin_trap();
#endif
}

}  // namespace
