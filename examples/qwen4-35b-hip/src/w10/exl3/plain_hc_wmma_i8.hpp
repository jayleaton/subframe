// GFX12 BF16 WMMA decode/verify HC glue kernels (dims=2048, streams=4, low=256, n_down=256|260):
//   - tf_exl3_hc_gates_i8_wmma_mt{1,2}_b: packed W_down + gates for M=1..64 (tiled by MT*16 rows in blockIdx.z)
//   - tf_exl3_hc_mix_i8_wmma_mt{1,2}_b: packed W_up + sigmoid mix for any M (Grid (64, cdiv(rows,MT*16), 1), 32 dims/WG)
// Packed layouts (0 extra VRAM, 100% 512B coalesced wave bursts, zero LDS weight staging):
//   - W_down rows 0..255: [p=0..15][k32=0..255][lane=0..31] x 16B (v[0..1]=k0..15, v[2..3]=k16..31);
//     rows 256..259 (if n_down==260): contiguous row-major tail at offset 256*8192.
//   - W_up: [q=0..1][p=0..15][s=0..3][d_pair=0..31][lane=0..31] x 16B (v[0..1]=dims 0..15, v[2..3]=dims 16..31).
// Zero spin-waits: cross-WG stream reductions use non-blocking self-clearing atomic counters.

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct HcGatesWmmaArgs {
    const void* x;
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    int rows;
    int n_down;
};

#if TF_DEVICE_WMMA_GFX12

using hc_bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using hc_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ hc_bf16x8 hc_i8x8_to_bf16x8(uint2 w) {
    uint32_t out[4];
    const uint32_t words[2] = {w.x ^ 0x80808080u, w.y ^ 0x80808080u};
    constexpr uint32_t BIAS_HI = 0x00004b00u;
    constexpr float SUB = -8388736.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t u = words[j];
        const float f0 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040600u)) + SUB;
        const float f1 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040601u)) + SUB;
        const float f2 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040602u)) + SUB;
        const float f3 = __uint_as_float(__builtin_amdgcn_perm(BIAS_HI, u, 0x05040603u)) + SUB;
        out[2 * j + 0] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
        out[2 * j + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
    }
    return *reinterpret_cast<const hc_bf16x8*>(out);
}

__device__ __forceinline__ int hc_swiz64(int r, int u8) { return r * 64 + ((u8 ^ (r & 7)) << 3); }

// Packed W_down + gates BF16 WMMA: 64 WGs exact (Grid (16, 4, cdiv(rows, MT*16)) x 256T) with 2-deep c64 prefetch!
// Folds inject column (LOW + nt) into nt=0..3 to eliminate the 68-WG tail wave and reads dn_q ONCE per MT*16 rows.
template <int DIMS, int STREAMS, int LOW, int MT>
__device__ __forceinline__ void hc_gates_i8_wmma_body(const HcGatesWmmaArgs& a) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = K >> 7;
    constexpr int kTileStride = 272; /* 16*16 normal + 16 inject */
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int nt = blockIdx.x;
    const int s = blockIdx.y;
    const int m_tile = blockIdx.z;
    const int m0 = m_tile * (MT * 16);
    const int col0 = nt * 16;
    const int R = min(MT * 16, a.rows - m0);
    if (R <= 0) return;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_global0 = k_wave >> 7;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[8][MT * 16 * 64];
        __attribute__((aligned(16))) float red[8][16][17];
    } sm;
    __shared__ int sh_last;

    const int x_r0 = lane >> 3;
    const int x_u = lane & 7;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1];
    const float isc0 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0] : 0.f;
    const float isc1 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0 + 1] : 0.f;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)(s * 8 + wave) * 4096);

    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    hc_f32x8 acc[MT], acc_inj[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt] = hc_f32x8{};
        acc_inj[mt] = hc_f32x8{};
    }

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk[MT], d_inj[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            d_blk[mt] = hc_f32x8{};
            d_inj[mt] = hc_f32x8{};
        }
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            for (int r = x_r0; r < R; r += 4) {
                const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(
                    static_cast<const uint16_t*>(a.x) + (long long)(m0 + r) * K + koff + x_u * 8));
                *reinterpret_cast<u32x4*>(&sm.xs[wave][hc_swiz64(r, x_u)]) = xv;
            }
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
            __builtin_amdgcn_wave_barrier();
            const uint2 wb[4] = {
                make_uint2(cur0[0], cur0[1]), make_uint2(cur0[2], cur0[3]),
                make_uint2(cur1[0], cur1[1]), make_uint2(cur1[2], cur1[3]),
            };
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const hc_bf16x8 b = hc_i8x8_to_bf16x8(wb[kk]);
                hc_bf16x8 bi{};
                if (do_inj) {
                    uint2 ib = make_uint2(0u, 0u);
                    if (wm_c == 0) {
                        ib = *gl(reinterpret_cast<const uint2*>(
                            a.dn_q + (long long)(LOW + nt) * K + koff + kk * 16 + 8 * wm_h));
                    }
                    bi = hc_i8x8_to_bf16x8(ib);
                }
                const int u = 2 * kk + wm_h;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int rr = mt * 16 + wm_m;
                    const int mr = (rr < R) ? rr : 0;
                    const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.xs[wave][hc_swiz64(mr, u)]);
                    d_blk[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, b, d_blk[mt]);
                    if (do_inj) d_inj[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, bi, d_inj[mt]);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
        const float isc = (kb == 0) ? isc0 : isc1;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                acc[mt][e] = fmaf(d_blk[mt][e], wsc, acc[mt][e]);
                if (do_inj && wm_c == 0) acc_inj[mt][e] = fmaf(d_inj[mt][e], isc, acc_inj[mt][e]);
            }
        }
    }

    const int slot = m_tile * 16 + nt;
    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);
    float* dst_p = part + ((long long)slot * 4 + s) * (MT * kTileStride);
    const int rr = tid >> 4;
    const int cc = tid & 15;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = 8 * wm_h + e;
            if (r_base + r < R) {
                sm.red[wave][r][wm_c] = acc[mt][e];
                if (do_inj && wm_c == 0) sm.red[wave][r][16] = acc_inj[mt][e];
            }
        }
        __syncthreads();
        if (r_base + rr < R) {
            const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
            const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
            const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
            const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
            dst_p[mt * kTileStride + tid] = (w01 + w23) + (w45 + w67);
        }
        if (do_inj && tid < 16 && r_base + tid < R) {
            const float w01 = sm.red[0][tid][16] + sm.red[1][tid][16];
            const float w23 = sm.red[2][tid][16] + sm.red[3][tid][16];
            const float w45 = sm.red[4][tid][16] + sm.red[5][tid][16];
            const float w67 = sm.red[6][tid][16] + sm.red[7][tid][16];
            dst_p[mt * kTileStride + 256 + tid] = (w01 + w23) + (w45 + w67);
        }
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (prev == 3u) ? 1 : 0;
        if (sh_last) __scoped_atomic_store_n(flags + slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int s_stride = MT * kTileStride;
    const float* base_p = part + (long long)slot * 4 * s_stride;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        if (r_base + rr < R) {
            const int idx = mt * kTileStride + tid;
            const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                            + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
            const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
            static_cast<uint16_t*>(a.act)[(long long)(m0 + r_base + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
        }
        if (do_inj && a.inj_out != nullptr && tid < 16 && r_base + tid < R) {
            const int idx = mt * kTileStride + 256 + tid;
            const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                            + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
            const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
            static_cast<uint16_t*>(a.inj_out)[(long long)(m0 + r_base + tid) * STREAMS + nt] =
                float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
        }
    }
}

// Packed W_up + sigmoid mix BF16 WMMA: Grid (64, cdiv(rows, MT*16), 1) x 256T, 32 dims/WG, low VGPRs/LDS.
// 2-deep HBM prefetch over pp=0..7.
template <int DIMS, int STREAMS, int LOW, int MT>
__device__ __forceinline__ void hc_mix_i8_wmma_body(const void* act, const int8_t* up_q, const float* up_sc,
                                                    const void* x_streams, void* mixed, int rows) {
    constexpr int K = DIMS * STREAMS;
    constexpr int N_KB = LOW >> 7;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * (MT * 16);
    const int q = bx >> 5;
    const int d_pair = bx & 31;
    const int d0 = bx * 32;
    const int R = min(MT * 16, rows - m0);
    if (R <= 0) return;

    __shared__ union {
        __attribute__((aligned(16))) uint16_t act_s[MT * 16][LOW];
        __attribute__((aligned(16))) float g[STREAMS][2][16][32];
    } sm;

    const int u32 = lane; /* 0..31: 8 BF16 each = 256 BF16/row */
    for (int r = wave; r < R; r += 8) {
        const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
            static_cast<const uint16_t*>(act) + (long long)(m0 + r) * LOW + u32 * 8));
        *reinterpret_cast<u32x4*>(&sm.act_s[r][(u32 ^ (r & 7)) * 8]) = v;
    }
    __syncthreads();

    const int s = wave >> 1;
    const int kb = wave & 1;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int p0 = kb * 8;

    hc_f32x8 da[MT], db[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        da[mt] = hc_f32x8{};
        db[mt] = hc_f32x8{};
    }
    const long long up_s_off = ((long long)s * 32 + d_pair) * 512;
    const long long off0 = ((long long)q * 16 + p0) * 65536 + up_s_off;
    u32x4 u_cur = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(up_q + off0) + lane));
#pragma unroll 2
    for (int pp = 0; pp < 8; ++pp) {
        const int p = p0 + pp;
        u32x4 u_nxt = u_cur;
        if (pp + 1 < 8) {
            const long long offn = ((long long)q * 16 + p + 1) * 65536 + up_s_off;
            u_nxt = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(up_q + offn) + lane));
        }
        const hc_bf16x8 b0 = hc_i8x8_to_bf16x8(make_uint2(u_cur[0], u_cur[1]));
        const hc_bf16x8 b1 = hc_i8x8_to_bf16x8(make_uint2(u_cur[2], u_cur[3]));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int rr = mt * 16 + wm_m;
            const int mr = (rr < R) ? rr : 0;
            const int u_sw = (p * 2 + wm_h) ^ (mr & 7);
            const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.act_s[mr][u_sw * 8]);
            da[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, b0, da[mt]);
            db[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, b1, db[mt]);
        }
        u_cur = u_nxt;
    }

    const float sc_a = up_sc[((long long)s * DIMS + d0 + wm_c) * N_KB + kb];
    const float sc_b = up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * N_KB + kb];
    const int d = tid & 31;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        __syncthreads();
        if (r_base + 8 * wm_h < R) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * wm_h + e;
                if (r_base + r < R) {
                    sm.g[s][kb][r][wm_c] = da[mt][e] * sc_a;
                    sm.g[s][kb][r][16 + wm_c] = db[mt][e] * sc_b;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int lr = rr * 8 + (tid >> 5);
            const int r = r_base + lr;
            if (r < R) {
                const uint16_t* xr = static_cast<const uint16_t*>(x_streams) + (long long)(m0 + r) * K + d0 + d;
                const float g0 = sm.g[0][0][lr][d] + sm.g[0][1][lr][d];
                const float g1 = sm.g[1][0][lr][d] + sm.g[1][1][lr][d];
                const float g2 = sm.g[2][0][lr][d] + sm.g[2][1][lr][d];
                const float g3 = sm.g[3][0][lr][d] + sm.g[3][1][lr][d];
                static_cast<uint16_t*>(mixed)[(long long)(m0 + r) * DIMS + d0 + d] =
                    hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_i8_wmma_mt1_b(const tf_exl3::HcGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_i8_wmma_body<2048, 4, 256, 1>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_i8_wmma_mt2_b(const tf_exl3::HcGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_i8_wmma_body<2048, 4, 256, 2>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_wmma_mt1_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                             const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                             void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_i8_wmma_body<2048, 4, 256, 1>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_i8_wmma_mt2_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                             const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                             void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_i8_wmma_body<2048, 4, 256, 2>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows; __builtin_trap();
#endif
}
