// GFX12 Native INT8 WMMA (wmma_i32_16x16x16_iu8) decode/verify HC kernels (M=2..64):
//   - q4_hc_norm_inject_q8_b: fused residual inject + RMSNorm + per-128 dynamic INT8 quantization
//   - tf_exl3_hc_gates_iu8_wmma_{m8,mt1,mt2}_b: zero-dequant packed W_down + gates (128 WGs, 2-4 KB LDS)
//   - tf_exl3_hc_mix_iu8_wmma_{m8,mt1,mt2}_b: zero-dequant packed W_up + sigmoid mix (8-16 KB LDS)

#pragma once

#include <cstdint>

namespace tf_exl3 {

using hc_iu8_i32x2 = int __attribute__((ext_vector_type(2)));
using hc_iu8_i32x8 = int __attribute__((ext_vector_type(8)));

struct HcGatesIu8Args {
    const int8_t* x_q;
    const float* x_sc;
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    int rows;
    int n_down;
};

__device__ __forceinline__ uint32_t hc_iu8_pack4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xff);
    const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xff);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

__global__ void __launch_bounds__(256)
q4_hc_norm_inject_q8_b(
    uint16_t* __restrict__ h, const uint16_t* __restrict__ branch,
    const uint16_t* __restrict__ inject, uint16_t* __restrict__ x_out,
    int8_t* __restrict__ x_q, float* __restrict__ x_sc,
    const float* __restrict__ scale, float eps
) {
    __shared__ float sm[8];
    const int s = blockIdx.x;
    const int r = blockIdx.y;
    const int tid = threadIdx.x;
    const int d0 = tid * 8;
    const long long base = ((long long)r * 4 + s) * 2048 + d0;
    const u32x4 rh = *gl(reinterpret_cast<const u32x4*>(h + base));
    float vals[8];
    unpack_bf16x8(rh, vals);
    if (branch != nullptr) {
        const float inj = bf16_to_float(inject[(long long)r * 4 + s]);
        const u32x4 rb = *gl(reinterpret_cast<const u32x4*>(branch + (long long)r * 2048 + d0));
        float bf[8];
        unpack_bf16x8(rb, bf);
        u32x4 ho;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v0 = round_k<2>(vals[2 * j] + round_k<2>(bf[2 * j] * inj));
            const float v1 = round_k<2>(vals[2 * j + 1] + round_k<2>(bf[2 * j + 1] * inj));
            vals[2 * j] = v0;
            vals[2 * j + 1] = v1;
            ho[j] = (uint32_t)float_to_bf16(v0) | ((uint32_t)float_to_bf16(v1) << 16u);
        }
        *reinterpret_cast<u32x4*>(h + base) = ho;
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(vals[j], vals[j], sum);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sum;
    __syncthreads();
    const float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    const float4 sc0 = *gl(reinterpret_cast<const float4*>(scale + (long long)s * 2048 + d0));
    const float4 sc1 = *gl(reinterpret_cast<const float4*>(scale + (long long)s * 2048 + d0 + 4));
    const float sc[8] = { sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w };
    float yf[8];
    float amax = 0.0f;
    u32x4 xo;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y0 = round_k<2>((vals[2 * j] * rinv) * sc[2 * j]);
        const float y1 = round_k<2>((vals[2 * j + 1] * rinv) * sc[2 * j + 1]);
        yf[2 * j] = y0;
        yf[2 * j + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        xo[j] = (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u);
    }
    *reinterpret_cast<u32x4*>(x_out + base) = xo;

    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if ((tid & 15) == 0) x_sc[(long long)r * 64 + s * 16 + (tid >> 4)] = amax * (1.0f / 127.0f);
    const uint2 qv = make_uint2(
        hc_iu8_pack4(yf[0], yf[1], yf[2], yf[3], inv),
        hc_iu8_pack4(yf[4], yf[5], yf[6], yf[7], inv)
    );
    *reinterpret_cast<uint2*>(x_q + base) = qv;
}

#if TF_DEVICE_WMMA_GFX12

template <int MT, int M8, int KS>
__device__ __forceinline__ void hc_gates_iu8_wmma_body(const HcGatesIu8Args& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS, N_KB = 64;
    constexpr int NW = 32 / KS;
    constexpr int M_CAP = (MT == 1 && M8) ? 8 : (MT * 16);
    constexpr int kTileStride = 272;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int nt = blockIdx.x;
    const int ks = blockIdx.y;
    const int m_tile = blockIdx.z;
    const int m0 = m_tile * (MT * 16);
    const int col0 = nt * 16;
    const int R = min(MT * 16, a.rows - m0);
    if (R <= 0) return;

    const int w_glob = ks * NW + wave;
    const int k_wave = w_glob * 256;
    const int kb_global0 = w_glob * 2;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);

    __shared__ union {
        __attribute__((aligned(16))) int8_t xs_q[NW][M_CAP * 64];
        __attribute__((aligned(16))) float red[NW][(MT == 1 && M8) ? 8 : 16][17];
    } sm;
    __shared__ int sh_last;

    const int x_r0 = lane >> 2;
    const int x_u4 = lane & 3;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;

    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1];
    const float isc0 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0] : 0.f;
    const float isc1 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0 + 1] : 0.f;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)w_glob * 4096);

    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    hc_f32x8 acc[MT], acc_inj[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { acc[mt] = hc_f32x8{}; acc_inj[mt] = hc_f32x8{}; }

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_iu8_i32x8 d_blk[MT], d_inj[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { d_blk[mt] = hc_iu8_i32x8{}; d_inj[mt] = hc_iu8_i32x8{}; }
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            for (int r = x_r0; r < R; r += 8) {
                const u32x4 xv = *gl(reinterpret_cast<const u32x4*>(
                    a.x_q + (long long)(m0 + r) * K + koff + x_u4 * 16));
                *reinterpret_cast<uint2*>(&sm.xs_q[wave][r * 64 + (((x_u4 * 2 + 0) ^ (r & 7)) * 8)]) = make_uint2(xv[0], xv[1]);
                *reinterpret_cast<uint2*>(&sm.xs_q[wave][r * 64 + (((x_u4 * 2 + 1) ^ (r & 7)) * 8)]) = make_uint2(xv[2], xv[3]);
            }
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
            __builtin_amdgcn_wave_barrier();
            const hc_iu8_i32x2 wb[4] = {
                {(int)cur0[0], (int)cur0[1]}, {(int)cur0[2], (int)cur0[3]},
                {(int)cur1[0], (int)cur1[1]}, {(int)cur1[2], (int)cur1[3]},
            };
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                hc_iu8_i32x2 bi{0, 0};
                if (do_inj && wm_c == 0) {
                    const uint2 ib = *gl(reinterpret_cast<const uint2*>(
                        a.dn_q + (long long)(LOW + nt) * K + koff + kk * 16 + 8 * wm_h));
                    bi = {(int)ib.x, (int)ib.y};
                }
                const int u = 2 * kk + wm_h;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int rr = mt * 16 + wm_m;
                    const int mr = (rr < R) ? rr : 0;
                    const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2*>(
                        &sm.xs_q[wave][mr * 64 + ((u ^ (mr & 7)) * 8)]);
                    d_blk[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb[kk], d_blk[mt], false);
                    if (do_inj) d_inj[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, bi, d_inj[mt], false);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
        const float isc = (kb == 0) ? isc0 : isc1;
        const int kb_g = kb_global0 + kb;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!(MT == 1 && M8 && wm_h != 0)) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = mt * 16 + 8 * wm_h + e;
                    if (r < R) {
                        const float xs_r = a.x_sc[(long long)(m0 + r) * N_KB + kb_g];
                        acc[mt][e] = fmaf((float)d_blk[mt][e] * xs_r, wsc, acc[mt][e]);
                        if (do_inj && wm_c == 0) acc_inj[mt][e] = fmaf((float)d_inj[mt][e] * xs_r, isc, acc_inj[mt][e]);
                    }
                }
            }
        }
    }

    const int slot = m_tile * 16 + nt;
    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);
    float* dst_p = part + ((long long)slot * KS + ks) * (MT * kTileStride);
    const int rr0 = tid >> 4;
    const int cc = tid & 15;
    constexpr int R_STEP = (NW * 32) >> 4;
    constexpr int R_LIM = (MT == 1 && M8) ? 8 : 16;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        __syncthreads();
        if (!(MT == 1 && M8 && wm_h != 0)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * wm_h + e;
                if (r_base + r < R) {
                    sm.red[wave][r][wm_c] = acc[mt][e];
                    if (do_inj && wm_c == 0) sm.red[wave][r][16] = acc_inj[mt][e];
                }
            }
        }
        __syncthreads();
        for (int rr = rr0; rr < R_LIM; rr += R_STEP) {
            if (r_base + rr < R) {
                float s_tot = sm.red[0][rr][cc] + sm.red[1][rr][cc] + sm.red[2][rr][cc] + sm.red[3][rr][cc];
                if constexpr (NW == 8) s_tot += sm.red[4][rr][cc] + sm.red[5][rr][cc] + sm.red[6][rr][cc] + sm.red[7][rr][cc];
                dst_p[mt * kTileStride + rr * 16 + cc] = s_tot;
            }
        }
        if (do_inj && tid < R_LIM && r_base + tid < R) {
            float s_tot = sm.red[0][tid][16] + sm.red[1][tid][16] + sm.red[2][tid][16] + sm.red[3][tid][16];
            if constexpr (NW == 8) s_tot += sm.red[4][tid][16] + sm.red[5][tid][16] + sm.red[6][tid][16] + sm.red[7][tid][16];
            dst_p[mt * kTileStride + 256 + tid] = s_tot;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + slot, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (prev == (unsigned int)(KS - 1)) ? 1 : 0;
        if (sh_last) __scoped_atomic_store_n(flags + slot, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int s_stride = MT * kTileStride;
    const float* base_p = part + (long long)slot * KS * s_stride;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        for (int rr = rr0; rr < R_LIM; rr += R_STEP) {
            if (r_base + rr < R) {
                const int idx = mt * kTileStride + rr * 16 + cc;
                float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                          + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                if constexpr (KS == 8) {
                    sum += (base_p[4 * s_stride + idx] + base_p[5 * s_stride + idx])
                         + (base_p[6 * s_stride + idx] + base_p[7 * s_stride + idx]);
                }
                const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                static_cast<uint16_t*>(a.act)[(long long)(m0 + r_base + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
            }
        }
        if (do_inj && a.inj_out != nullptr && tid < R_LIM && r_base + tid < R) {
            const int idx = mt * kTileStride + 256 + tid;
            float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                      + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
            if constexpr (KS == 8) {
                sum += (base_p[4 * s_stride + idx] + base_p[5 * s_stride + idx])
                     + (base_p[6 * s_stride + idx] + base_p[7 * s_stride + idx]);
            }
            const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
            static_cast<uint16_t*>(a.inj_out)[(long long)(m0 + r_base + tid) * STREAMS + nt] =
                float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
        }
    }
}

template <int MT, int M8>
__device__ __forceinline__ void hc_mix_iu8_wmma_body(
    const void* act, const int8_t* up_q, const float* up_sc,
    const void* x_streams, void* mixed, int rows
) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS, N_KB = 2;
    constexpr int M_CAP = (MT == 1 && M8) ? 8 : (MT * 16);
    constexpr int M_G = (MT == 1 && M8) ? 8 : 16;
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
        struct {
            __attribute__((aligned(16))) int8_t act_q[M_CAP][LOW];
            float act_sc[M_CAP][2];
        } q;
        __attribute__((aligned(16))) float g[STREAMS][2][M_G][32];
    } sm;

    {
        const int kb_q = lane >> 4;
        const int u16 = lane & 15;
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
                static_cast<const uint16_t*>(act) + (long long)(m0 + r) * LOW + kb_q * 128 + u16 * 8));
            float af[8];
            unpack_bf16x8(v, af);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(af[j]));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if (u16 == 0) sm.q.act_sc[r][kb_q] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                hc_iu8_pack4(af[0], af[1], af[2], af[3], inv),
                hc_iu8_pack4(af[4], af[5], af[6], af[7], inv)
            );
            *reinterpret_cast<uint2*>(&sm.q.act_q[r][kb_q * 128 + ((u16 ^ (r & 15)) * 8)]) = qv;
        }
    }
    __syncthreads();

    const int s = wave >> 1;
    const int kb = wave & 1;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const int p0 = kb * 8;

    hc_iu8_i32x8 da[MT], db[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { da[mt] = hc_iu8_i32x8{}; db[mt] = hc_iu8_i32x8{}; }
    const long long up_s_off = ((long long)s * 32 + d_pair) * 512;
    u32x4 u_cur = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
        up_q + ((long long)q * 16 + p0) * 65536 + up_s_off) + lane));
#pragma unroll 2
    for (int pp = 0; pp < 8; ++pp) {
        u32x4 u_nxt = u_cur;
        if (pp + 1 < 8) {
            u_nxt = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
                up_q + ((long long)q * 16 + p0 + pp + 1) * 65536 + up_s_off) + lane));
        }
        const hc_iu8_i32x2 wa = {(int)u_cur[0], (int)u_cur[1]};
        const hc_iu8_i32x2 wb = {(int)u_cur[2], (int)u_cur[3]};
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int rr = mt * 16 + wm_m;
            const int mr = (rr < R) ? rr : 0;
            const int u_sw = (pp * 2 + wm_h) ^ (mr & 15);
            const hc_iu8_i32x2 xa = *reinterpret_cast<const hc_iu8_i32x2*>(&sm.q.act_q[mr][kb * 128 + u_sw * 8]);
            da[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wa, da[mt], false);
            db[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, wb, db[mt], false);
        }
        u_cur = u_nxt;
    }

    const float sc_a = up_sc[((long long)s * DIMS + d0 + wm_c) * N_KB + kb];
    const float sc_b = up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * N_KB + kb];
    float asc[MT][8];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (!(MT == 1 && M8 && wm_h != 0)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = mt * 16 + 8 * wm_h + e;
                asc[mt][e] = (r < R) ? sm.q.act_sc[r][kb] : 0.0f;
            }
        }
    }
    const int d = tid & 31;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r_base = mt * 16;
        __syncthreads();
        if (!(MT == 1 && M8 && wm_h != 0) && r_base + 8 * wm_h < R) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = 8 * wm_h + e;
                if (r_base + r < R) {
                    const float sf = asc[mt][e];
                    sm.g[s][kb][r][wm_c] = (float)da[mt][e] * (sf * sc_a);
                    sm.g[s][kb][r][16 + wm_c] = (float)db[mt][e] * (sf * sc_b);
                }
            }
        }
        __syncthreads();
        constexpr int RR_CNT = (MT == 1 && M8) ? 1 : 2;
#pragma unroll
        for (int rr = 0; rr < RR_CNT; ++rr) {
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

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_iu8_wmma_m8_b(const tf_exl3::HcGatesIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_iu8_wmma_body<1, 1, 8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_gates_iu8_wmma_mt1_b(const tf_exl3::HcGatesIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_iu8_wmma_body<1, 0, 8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_gates_iu8_wmma_mt2_b(const tf_exl3::HcGatesIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_gates_iu8_wmma_body<2, 0, 4>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_iu8_wmma_m8_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                             const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                             void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_iu8_wmma_body<1, 1>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_iu8_wmma_mt1_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                              const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                              void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_iu8_wmma_body<1, 0>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_mix_iu8_wmma_mt2_b(const void* __restrict__ act, const int8_t* __restrict__ up_q,
                              const float* __restrict__ up_sc, const void* __restrict__ x_streams,
                              void* __restrict__ mixed, int rows) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_mix_iu8_wmma_body<2, 0>(act, up_q, up_sc, x_streams, mixed, rows);
#else
    (void)act; (void)up_q; (void)up_sc; (void)x_streams; (void)mixed; (void)rows; __builtin_trap();
#endif
}

#include "plain_hc_1launch_iu8.hpp"

static inline int q4_hc_1launch_max_wgs(const void *fn, int bucket) {
    static int s_cap[16][4] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return 0;
    int &slot = s_cap[dev][bucket];
    if (slot == 0) {
        int mp = 0, bpm = 0;
        if (hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess
            && hipOccupancyMaxActiveBlocksPerMultiprocessor(&bpm, fn, 512, 0) == hipSuccess
            && mp > 0 && bpm > 0) {
            slot = mp * bpm;
        } else {
            slot = -1;
        }
    }
    return slot;
}

int q4_w10_hc_norm_gates_mix_iu8_ext(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps,
    uint16_t *const *tap_slot_rings, const uint32_t *tap_pos,
    int tap_slot, uint32_t tap_n_taps, uint32_t tap_ring_rows, hipStream_t stream
) {
    if (rows <= 64u) {
        const int bkt = (rows <= 8u) ? 0 : ((rows <= 16u) ? 1 : ((rows <= 32u) ? 2 : 3));
        const void *fn = (bkt == 0) ? (const void *)tf_exl3_hc_1launch_iu8_wmma_m8_b
                       : (bkt == 1) ? (const void *)tf_exl3_hc_1launch_iu8_wmma_mt1_b
                       : (bkt == 2) ? (const void *)tf_exl3_hc_1launch_iu8_wmma_mt2_b
                                    : (const void *)tf_exl3_hc_1launch_iu8_wmma_m64_b;
        if (q4_hc_1launch_max_wgs(fn, bkt) >= 64) {
            tf_exl3::Hc1LaunchIu8Args a{};
            a.h = static_cast<uint16_t *>(h_cur); a.branch = static_cast<const uint16_t *>(branch);
            a.inj_in = static_cast<const uint16_t *>(inj_in); a.x_out = static_cast<uint16_t *>(x_out);
            a.x_q = x_q; a.x_sc = x_sc; a.scale = scale;
            a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
            a.act = static_cast<uint16_t *>(act); a.inj_out = static_cast<uint16_t *>(inj_out);
            a.mixed = static_cast<uint16_t *>(mixed); a.work = hc_work; a.eps = eps;
            a.rows = (int)rows; a.n_down = (int)w->n_down;
            a.tap_slot_rings = tap_slot_rings; a.tap_pos = tap_pos;
            a.tap_slot = tap_slot; a.tap_n_taps = tap_n_taps; a.tap_ring_rows = tap_ring_rows;
            if (bkt == 0)      tf_exl3_hc_1launch_iu8_wmma_m8_b<<<64u, 512u, 0, stream>>>(a);
            else if (bkt == 1) tf_exl3_hc_1launch_iu8_wmma_mt1_b<<<64u, 512u, 0, stream>>>(a);
            else if (bkt == 2) tf_exl3_hc_1launch_iu8_wmma_mt2_b<<<64u, 512u, 0, stream>>>(a);
            else               tf_exl3_hc_1launch_iu8_wmma_m64_b<<<64u, 512u, 0, stream>>>(a);
            return (tap_slot >= 0 && tap_slot_rings != nullptr) ? 2 : 0;
        }
    }
    tf_exl3::q4_hc_norm_inject_q8_b<<<dim3(4u, rows, 1u), 256u, 0, stream>>>(
        static_cast<uint16_t *>(h_cur), static_cast<const uint16_t *>(branch),
        static_cast<const uint16_t *>(inj_in), static_cast<uint16_t *>(x_out), x_q, x_sc, scale, eps);
    tf_exl3::HcGatesIu8Args ga{};
    ga.x_q = x_q; ga.x_sc = x_sc; ga.dn_q = w->dn_q; ga.dn_sc = w->dn_sc;
    ga.act = act; ga.inj_out = inj_out; ga.work = hc_work; ga.rows = (int)rows; ga.n_down = (int)w->n_down;
    if (rows <= 8u) {
        tf_exl3_hc_gates_iu8_wmma_m8_b<<<dim3(16u, 8u, 1u), 128u, 0, stream>>>(ga);
        tf_exl3_hc_mix_iu8_wmma_m8_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else if (rows <= 16u) {
        tf_exl3_hc_gates_iu8_wmma_mt1_b<<<dim3(16u, 8u, 1u), 128u, 0, stream>>>(ga);
        tf_exl3_hc_mix_iu8_wmma_mt1_b<<<dim3(64u, 1u, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    } else {
        const uint32_t mz = (rows + 31u) >> 5u;
        tf_exl3_hc_gates_iu8_wmma_mt2_b<<<dim3(16u, 4u, mz), 256u, 0, stream>>>(ga);
        tf_exl3_hc_mix_iu8_wmma_mt2_b<<<dim3(64u, mz, 1u), 256u, 0, stream>>>(act, w->up_q, w->up_sc, x_out, mixed, (int)rows);
    }
    return 0;
}

void q4_w10_hc_norm_gates_mix_iu8(
    void *h_cur, const void *branch, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work,
    uint32_t rows, float eps, hipStream_t stream
) {
    (void)q4_w10_hc_norm_gates_mix_iu8_ext(h_cur, branch, inj_in, x_out, x_q, x_sc, scale, w, act, inj_out, mixed, hc_work, rows, eps, nullptr, nullptr, -1, 0u, 0u, stream);
}
