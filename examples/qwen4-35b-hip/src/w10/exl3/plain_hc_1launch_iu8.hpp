// GFX12 1-Launch 64-WG Fused INT8 WMMA HC kernel (M = 2..32):
//   Phase 0 (wg < min(4*M, 64)): fused residual inject + RMSNorm + per-128 INT8 quantize
//   Phase 1 (64 WGs = 16 nt x 4 ks): zero-dequant iu8 WMMA W_down + SiLU/sigmoid gates -> act, inj_out
//   Phase 2 (64 WGs): zero-dequant iu8 WMMA W_up + sigmoid mix -> mixed
// Eliminates 2 kernel launches + full GPU drains per HC (162 launches/step saved!).

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct Hc1LaunchIu8Args {
    uint16_t* h;
    const uint16_t* branch;
    const uint16_t* inj_in;
    uint16_t* x_out;
    int8_t* x_q;
    float* x_sc;
    const float* scale;
    const int8_t* dn_q;
    const float* dn_sc;
    const int8_t* up_q;
    const float* up_sc;
    uint16_t* act;
    uint16_t* inj_out;
    uint16_t* mixed;
    void* work;
    float eps;
    int rows;
    int n_down;
};

#if TF_DEVICE_WMMA_GFX12

template <int M_CAP>
__device__ __forceinline__ void hc_1launch_iu8_wmma_body(const Hc1LaunchIu8Args& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS;
    constexpr int N_KB = 64, KS = 4, NW = 8, kTileStride = 272;
    constexpr int MT = (M_CAP == 32) ? 2 : 1;
    constexpr int M_G = (M_CAP == 8) ? 8 : 16;
    constexpr int s_stride = MT * kTileStride;

    const int wg = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int R = a.rows;

    __shared__ union {
        float norm[8];
        __attribute__((aligned(16))) int8_t xs_q[NW][M_CAP * 64];
        __attribute__((aligned(16))) float red[NW][M_G][17];
        struct {
            __attribute__((aligned(16))) int8_t act_q[M_CAP][LOW];
            float act_sc[M_CAP][2];
        } q;
        __attribute__((aligned(16))) float g[STREAMS][2][M_G][32];
    } sm;
    __shared__ int sh_last;

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);

    // ===== Phase 0: fused residual inject + RMSNorm + per-128 INT8 quantize =====
    const int n_norm = R * STREAMS;
    const int n_norm_wgs = (n_norm < 64) ? n_norm : 64;
    if (wg < n_norm_wgs) {
        for (int wi = wg; wi < n_norm; wi += 64) {
            const int r = wi >> 2;
            const int s = wi & 3;
            const int d0 = tid * 8;
            const long long base = ((long long)r * 4 + s) * 2048 + d0;
            const u32x4 rh = *gl(reinterpret_cast<const u32x4*>(a.h + base));
            float vals[8];
            unpack_bf16x8(rh, vals);
            if (a.branch != nullptr) {
                const float inj = bf16_to_float(a.inj_in[(long long)r * 4 + s]);
                const u32x4 rb = *gl(reinterpret_cast<const u32x4*>(a.branch + (long long)r * 2048 + d0));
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
                *reinterpret_cast<u32x4*>(a.h + base) = ho;
            }
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum = fmaf(vals[j], vals[j], sum);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
            if (lane == 0) sm.norm[wave] = sum;
            __syncthreads();
            const float tot = (sm.norm[0] + sm.norm[1]) + (sm.norm[2] + sm.norm[3])
                            + (sm.norm[4] + sm.norm[5]) + (sm.norm[6] + sm.norm[7]);
            const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
            const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * 2048 + d0));
            const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * 2048 + d0 + 4));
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
            *reinterpret_cast<u32x4*>(a.x_out + base) = xo;

            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            if ((tid & 15) == 0) a.x_sc[(long long)r * 64 + s * 16 + (tid >> 4)] = amax * (1.0f / 127.0f);
            const uint2 qv = make_uint2(
                hc_iu8_pack4(yf[0], yf[1], yf[2], yf[3], inv),
                hc_iu8_pack4(yf[4], yf[5], yf[6], yf[7], inv)
            );
            *reinterpret_cast<uint2*>(a.x_q + base) = qv;
            __syncthreads();
        }
        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            __scoped_atomic_fetch_add(flags + 16, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }
    if (tid == 0) {
        while (__scoped_atomic_load_n(flags + 16, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)n_norm_wgs) {
            __builtin_amdgcn_s_sleep(1);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();

    // ===== Phase 1: zero-dequant iu8 WMMA W_down + gates (16 nt x 4 ks) =====
    {
        const int nt = wg & 15;
        const int ks = wg >> 4;
        const int col0 = nt * 16;
        const int w_glob = ks * NW + wave;
        const int k_wave = w_glob * 256;
        const int kb_global0 = w_glob * 2;
        const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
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
                        a.x_q + (long long)r * K + koff + x_u4 * 16));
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
            const float xs_lane = (lane < R) ? a.x_sc[(long long)lane * N_KB + kb_g] : 0.0f;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = mt * 16 + 8 * wm_h + e;
                    const float xs_r = __shfl(xs_lane, (r < R) ? r : 0, 32);
                    if (!(M_CAP == 8 && wm_h != 0) && r < R) {
                        acc[mt][e] = fmaf((float)d_blk[mt][e] * xs_r, wsc, acc[mt][e]);
                        if (do_inj && wm_c == 0) acc_inj[mt][e] = fmaf((float)d_inj[mt][e] * xs_r, isc, acc_inj[mt][e]);
                    }
                }
            }
        }

        float* dst_p = part + ((long long)nt * KS + ks) * s_stride;
        const int rr = tid >> 4;
        const int cc = tid & 15;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int r_base = mt * 16;
            __syncthreads();
            if (!(M_CAP == 8 && wm_h != 0)) {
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
            if (rr < M_G && r_base + rr < R) {
                dst_p[mt * kTileStride + rr * 16 + cc] =
                    (sm.red[0][rr][cc] + sm.red[1][rr][cc] + sm.red[2][rr][cc] + sm.red[3][rr][cc])
                  + (sm.red[4][rr][cc] + sm.red[5][rr][cc] + sm.red[6][rr][cc] + sm.red[7][rr][cc]);
            }
            if (do_inj && tid < M_G && r_base + tid < R) {
                dst_p[mt * kTileStride + 256 + tid] =
                    (sm.red[0][tid][16] + sm.red[1][tid][16] + sm.red[2][tid][16] + sm.red[3][tid][16])
                  + (sm.red[4][tid][16] + sm.red[5][tid][16] + sm.red[6][tid][16] + sm.red[7][tid][16]);
            }
        }
        __syncthreads();

        if (tid == 0) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            const unsigned int prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev == (unsigned int)(KS - 1)) ? 1 : 0;
            if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        if (sh_last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            const float* base_p = part + (long long)nt * KS * s_stride;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r_base = mt * 16;
                if (rr < M_G && r_base + rr < R) {
                    const int idx = mt * kTileStride + rr * 16 + cc;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.act[(long long)(r_base + rr) * LOW + col0 + cc] = float_to_bf16(silu(v_out));
                }
                if (do_inj && a.inj_out != nullptr && tid < M_G && r_base + tid < R) {
                    const int idx = mt * kTileStride + 256 + tid;
                    const float sum = (base_p[0 * s_stride + idx] + base_p[1 * s_stride + idx])
                                    + (base_p[2 * s_stride + idx] + base_p[3 * s_stride + idx]);
                    const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
                    a.inj_out[(long long)(r_base + tid) * STREAMS + nt] = float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
                }
            }
            __syncthreads();
            if (tid == 0) {
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                __scoped_atomic_fetch_add(flags + 17, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        if (tid == 0) {
            while (__scoped_atomic_load_n(flags + 17, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 16u) {
                __builtin_amdgcn_s_sleep(1);
            }
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if (__scoped_atomic_fetch_add(flags + 18, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 63u) {
                __scoped_atomic_store_n(flags + 16, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 17, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(flags + 18, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        __syncthreads();
    }

    // ===== Phase 2: zero-dequant iu8 WMMA W_up + sigmoid mix (64 WGs) =====
    {
        const int q = wg >> 5;
        const int d_pair = wg & 31;
        const int d0 = wg * 32;
        const int kb_q = lane >> 4;
        const int u16 = lane & 15;
        for (int r = wave; r < R; r += 8) {
            const u32x4 v = *gl(reinterpret_cast<const u32x4*>(
                a.act + (long long)r * LOW + kb_q * 128 + u16 * 8));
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
            a.up_q + ((long long)q * 16 + p0) * 65536 + up_s_off) + lane));
#pragma unroll 2
        for (int pp = 0; pp < 8; ++pp) {
            u32x4 u_nxt = u_cur;
            if (pp + 1 < 8) {
                u_nxt = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
                    a.up_q + ((long long)q * 16 + p0 + pp + 1) * 65536 + up_s_off) + lane));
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

        const float sc_a = a.up_sc[((long long)s * DIMS + d0 + wm_c) * 2 + kb];
        const float sc_b = a.up_sc[((long long)s * DIMS + d0 + 16 + wm_c) * 2 + kb];
        float asc[MT][8];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if (!(M_CAP == 8 && wm_h != 0)) {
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
            if (!(M_CAP == 8 && wm_h != 0) && r_base + 8 * wm_h < R) {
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
            constexpr int RR_CNT = (M_CAP == 8) ? 1 : 2;
#pragma unroll
            for (int rr = 0; rr < RR_CNT; ++rr) {
                const int lr = rr * 8 + wave;
                const int r = r_base + lr;
                if (r < R) {
                    const uint16_t* xr = a.x_out + (long long)r * K + d0 + d;
                    const float g0 = sm.g[0][0][lr][d] + sm.g[0][1][lr][d];
                    const float g1 = sm.g[1][0][lr][d] + sm.g[1][1][lr][d];
                    const float g2 = sm.g[2][0][lr][d] + sm.g[2][1][lr][d];
                    const float g3 = sm.g[3][0][lr][d] + sm.g[3][1][lr][d];
                    a.mixed[(long long)r * DIMS + d0 + d] =
                        hc_fuse_mix_one<2>(g0, g1, g2, g3, xr[0 * DIMS], xr[1 * DIMS], xr[2 * DIMS], xr[3 * DIMS]);
                }
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_1launch_iu8_wmma_m8_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<8>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_1launch_iu8_wmma_mt1_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<16>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_1launch_iu8_wmma_mt2_b(const tf_exl3::Hc1LaunchIu8Args a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_1launch_iu8_wmma_body<32>(a);
#else
    (void)a; __builtin_trap();
#endif
}
