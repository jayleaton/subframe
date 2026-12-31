// Fused hc_norm_inject + packed W_down + gates GFX12 BF16 WMMA for M=2..64 (dims=2048, streams=4, low=256).
// Eliminates standalone q4_hc_norm_inject_kernel (81 launches/step) while overlapping norm with dn_q HBM prefetch.
// For M<=8 (1x8 verify), caches swizzled x_norm per wave in 32 KB LDS (zero global x_norm reads in hc_gates!).
// Only nt == 0 writes h_out (ping-ponged with h_in when branch != nullptr) and x_out (for hc_mix).

#pragma once

#include <cstdint>

namespace tf_exl3 {

struct HcNormGatesWmmaArgs {
    const void* h_in;
    const void* branch;
    const void* inj_in;
    void* h_out;
    void* x_out;
    const float* scale;
    const int8_t* dn_q;
    const float* dn_sc;
    void* act;
    void* inj_out;
    void* work;
    float eps;
    int rows;
    int n_down;
};

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ u32x4 hc_pack_bf16x8(const float (&v)[8]) {
    u32x4 o;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o[j] = static_cast<uint32_t>(float_to_bf16(v[2 * j])) |
               (static_cast<uint32_t>(float_to_bf16(v[2 * j + 1])) << 16u);
    }
    return o;
}

__device__ __forceinline__ void hc_norm_gates_i8_wmma_m8_body(const HcNormGatesWmmaArgs& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS, N_KB = K >> 7;
    constexpr int kTileStride = 272;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int nt = blockIdx.x;
    const int s = blockIdx.y;
    const int R = min(8, a.rows);
    if (R <= 0) return;

    const int col0 = nt * 16;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_global0 = k_wave >> 7;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const bool write_hx = (nt == 0);
    const bool has_b = (a.branch != nullptr);

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs4[8][4][8 * 64];
        __attribute__((aligned(16))) float red[8][16][17];
    } sm;
    __shared__ float s_sq[2][8];
    __shared__ int sh_last;

    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)(s * 8 + wave) * 4096);

    // Issue HBM weight prefetch BEFORE the norm loop so norm hides weight latency!
    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1];
    const float isc0 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0] : 0.f;
    const float isc1 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0 + 1] : 0.f;

    const int d0 = tid * 8;
    const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d0));
    const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d0 + 4));
    const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
    const int c64_t = lane >> 3;
    const int u8_t = lane & 7;

    for (int r = 0; r < R; ++r) {
        const long long h_off = ((long long)r * STREAMS + s) * DIMS + d0;
        const u32x4 rh = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + h_off));
        float v[8];
        unpack_bf16x8(rh, v);
        if (has_b) {
            const float inj = bf16_to_float(static_cast<const uint16_t*>(a.inj_in)[(long long)r * STREAMS + s]);
            const u32x4 rb = *gl(reinterpret_cast<const u32x4*>(
                static_cast<const uint16_t*>(a.branch) + (long long)r * DIMS + d0));
            float bv[8];
            unpack_bf16x8(rb, bv);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<2>(v[j] + round_k<2>(bv[j] * inj));
            if (write_hx && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + h_off) = hc_pack_bf16x8(v);
            }
        }
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(v[j], v[j], ss);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        const int sb = r & 1;
        if (lane == 0) s_sq[sb][wave] = ss;
        __syncthreads();
        const float tot = (s_sq[sb][0] + s_sq[sb][1]) + (s_sq[sb][2] + s_sq[sb][3])
                        + (s_sq[sb][4] + s_sq[sb][5]) + (s_sq[sb][6] + s_sq[sb][7]);
        const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
        float xn[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) xn[j] = (v[j] * rinv) * sc[j];
        const u32x4 xo = hc_pack_bf16x8(xn);
        if (write_hx) *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + h_off) = xo;
        *reinterpret_cast<u32x4*>(&sm.xs4[wave][c64_t][hc_swiz64(r, u8_t)]) = xo;
    }
    __builtin_amdgcn_wave_barrier();

    hc_f32x8 acc = hc_f32x8{}, acc_inj = hc_f32x8{};
    const int mr = (wm_m < R) ? wm_m : 0;

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk = hc_f32x8{}, d_inj = hc_f32x8{};
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int koff = k_wave + c64 * 64;
            const u32x4 cur0 = pw0, cur1 = pw1;
            if (c64 + 1 < 4) {
                pw0 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 0) * 32 + lane));
                pw1 = __builtin_nontemporal_load(gl(dn_wave + ((c64 + 1) * 2 + 1) * 32 + lane));
            }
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
                const hc_bf16x8 xa = *reinterpret_cast<const hc_bf16x8*>(&sm.xs4[wave][c64][hc_swiz64(mr, u)]);
                d_blk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, b, d_blk);
                if (do_inj) d_inj = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(xa, bi, d_inj);
            }
        }
        const float wsc = (kb == 0) ? wsc0 : wsc1;
        const float isc = (kb == 0) ? isc0 : isc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[e] = fmaf(d_blk[e], wsc, acc[e]);
            if (do_inj && wm_c == 0) acc_inj[e] = fmaf(d_inj[e], isc, acc_inj[e]);
        }
    }

    unsigned int* flags = static_cast<unsigned int*>(a.work);
    float* part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.work) + 512);
    float* dst_p = part + ((long long)nt * 4 + s) * kTileStride;
    const int rr = tid >> 4;
    const int cc = tid & 15;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = 8 * wm_h + e;
        if (r < R) {
            sm.red[wave][r][wm_c] = acc[e];
            if (do_inj && wm_c == 0) sm.red[wave][r][16] = acc_inj[e];
        }
    }
    __syncthreads();
    if (rr < R) {
        const float w01 = sm.red[0][rr][cc] + sm.red[1][rr][cc];
        const float w23 = sm.red[2][rr][cc] + sm.red[3][rr][cc];
        const float w45 = sm.red[4][rr][cc] + sm.red[5][rr][cc];
        const float w67 = sm.red[6][rr][cc] + sm.red[7][rr][cc];
        dst_p[tid] = (w01 + w23) + (w45 + w67);
    }
    if (do_inj && tid < R) {
        const float w01 = sm.red[0][tid][16] + sm.red[1][tid][16];
        const float w23 = sm.red[2][tid][16] + sm.red[3][tid][16];
        const float w45 = sm.red[4][tid][16] + sm.red[5][tid][16];
        const float w67 = sm.red[6][tid][16] + sm.red[7][tid][16];
        dst_p[256 + tid] = (w01 + w23) + (w45 + w67);
    }
    __syncthreads();
    if (tid == 0) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        const unsigned int prev = __scoped_atomic_fetch_add(flags + nt, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_last = (prev == 3u) ? 1 : 0;
        if (sh_last) __scoped_atomic_store_n(flags + nt, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const float* base_p = part + (long long)nt * 4 * kTileStride;
    if (rr < R) {
        const float sum = (base_p[0 * kTileStride + tid] + base_p[1 * kTileStride + tid])
                        + (base_p[2 * kTileStride + tid] + base_p[3 * kTileStride + tid]);
        const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
        static_cast<uint16_t*>(a.act)[(long long)rr * LOW + col0 + cc] = float_to_bf16(silu(v_out));
    }
    if (do_inj && a.inj_out != nullptr && tid < R) {
        const int idx = 256 + tid;
        const float sum = (base_p[0 * kTileStride + idx] + base_p[1 * kTileStride + idx])
                        + (base_p[2 * kTileStride + idx] + base_p[3 * kTileStride + idx]);
        const float v_out = round_k<2>(round_k<2>(sum) * 0.25f);
        static_cast<uint16_t*>(a.inj_out)[(long long)tid * STREAMS + nt] =
            float_to_bf16(2.f * round_k<2>(sigmoid(v_out)));
    }
}

template <int MT>
__device__ __forceinline__ void hc_norm_gates_i8_wmma_mt_body(const HcNormGatesWmmaArgs& a) {
    constexpr int DIMS = 2048, STREAMS = 4, LOW = 256, K = DIMS * STREAMS, N_KB = K >> 7;
    constexpr int kTileStride = 272;
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int nt = blockIdx.x;
    const int s = blockIdx.y;
    const int m_tile = blockIdx.z;
    const int m0 = m_tile * (MT * 16);
    const int R = min(MT * 16, a.rows - m0);
    if (R <= 0) return;

    const int col0 = nt * 16;
    const int k_wave = s * DIMS + wave * 256;
    const int kb_global0 = k_wave >> 7;
    const bool do_inj = (a.n_down > LOW) && (nt < STREAMS);
    const bool write_hx = (nt == 0);
    const bool has_b = (a.branch != nullptr);

    __shared__ union {
        __attribute__((aligned(16))) uint16_t xs[8][MT * 16 * 64];
        __attribute__((aligned(16))) float red[8][16][17];
    } sm;
    __shared__ float s_sq[2][8];
    __shared__ float s_rinv[MT * 16];
    __shared__ float s_inj[MT * 16];
    __shared__ int sh_last;

    const int x_r0 = lane >> 3;
    const int x_u = lane & 7;
    const int wm_m = lane & 15;
    const int wm_c = lane & 15;
    const int wm_h = lane >> 4;
    const u32x4* dn_wave = reinterpret_cast<const u32x4*>(
        a.dn_q + ((long long)nt * K * 16) + (long long)(s * 8 + wave) * 4096);

    u32x4 pw0 = __builtin_nontemporal_load(gl(dn_wave + 0 * 32 + lane));
    u32x4 pw1 = __builtin_nontemporal_load(gl(dn_wave + 1 * 32 + lane));

    const float wsc0 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0];
    const float wsc1 = a.dn_sc[(long long)(col0 + wm_c) * N_KB + kb_global0 + 1];
    const float isc0 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0] : 0.f;
    const float isc1 = (do_inj && wm_c == 0) ? a.dn_sc[(long long)(LOW + nt) * N_KB + kb_global0 + 1] : 0.f;

    const int d0 = tid * 8;
    float sc_w[8];
    if (write_hx) {
        const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d0));
        const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d0 + 4));
        sc_w[0] = sc0.x; sc_w[1] = sc0.y; sc_w[2] = sc0.z; sc_w[3] = sc0.w;
        sc_w[4] = sc1.x; sc_w[5] = sc1.y; sc_w[6] = sc1.z; sc_w[7] = sc1.w;
    }

    for (int r = 0; r < R; ++r) {
        const int mr = m0 + r;
        const long long h_off = ((long long)mr * STREAMS + s) * DIMS + d0;
        const u32x4 rh = *gl(reinterpret_cast<const u32x4*>(static_cast<const uint16_t*>(a.h_in) + h_off));
        float v[8];
        unpack_bf16x8(rh, v);
        if (has_b) {
            const float inj = bf16_to_float(static_cast<const uint16_t*>(a.inj_in)[(long long)mr * STREAMS + s]);
            if (tid == 0) s_inj[r] = inj;
            const u32x4 rb = *gl(reinterpret_cast<const u32x4*>(
                static_cast<const uint16_t*>(a.branch) + (long long)mr * DIMS + d0));
            float bv[8];
            unpack_bf16x8(rb, bv);
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = round_k<2>(v[j] + round_k<2>(bv[j] * inj));
            if (write_hx && a.h_out != nullptr) {
                *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.h_out) + h_off) = hc_pack_bf16x8(v);
            }
        }
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(v[j], v[j], ss);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
        const int sb = r & 1;
        if (lane == 0) s_sq[sb][wave] = ss;
        __syncthreads();
        const float tot = (s_sq[sb][0] + s_sq[sb][1]) + (s_sq[sb][2] + s_sq[sb][3])
                        + (s_sq[sb][4] + s_sq[sb][5]) + (s_sq[sb][6] + s_sq[sb][7]);
        const float rinv = rsqrtf(tot * (1.0f / 2048.0f) + a.eps);
        if (tid == 0) s_rinv[r] = rinv;
        if (write_hx) {
            float xn[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xn[j] = (v[j] * rinv) * sc_w[j];
            *reinterpret_cast<u32x4*>(static_cast<uint16_t*>(a.x_out) + h_off) = hc_pack_bf16x8(xn);
        }
    }
    __syncthreads();

    hc_f32x8 acc[MT], acc_inj[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { acc[mt] = hc_f32x8{}; acc_inj[mt] = hc_f32x8{}; }

#pragma clang loop unroll(disable)
    for (int kb = 0; kb < 2; ++kb) {
        hc_f32x8 d_blk[MT], d_inj[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { d_blk[mt] = hc_f32x8{}; d_inj[mt] = hc_f32x8{}; }
#pragma clang loop unroll(disable)
        for (int hh = 0; hh < 2; ++hh) {
            const int c64 = kb * 2 + hh;
            const int d_c64 = wave * 256 + c64 * 64 + x_u * 8;
            const int koff = s * DIMS + d_c64;
            const float4 sc0 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d_c64));
            const float4 sc1 = *gl(reinterpret_cast<const float4*>(a.scale + (long long)s * DIMS + d_c64 + 4));
            const float sc[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
            for (int r = x_r0; r < R; r += 4) {
                const int mr = m0 + r;
                const u32x4 rh = *gl(reinterpret_cast<const u32x4*>(
                    static_cast<const uint16_t*>(a.h_in) + (long long)mr * K + koff));
                float v[8];
                unpack_bf16x8(rh, v);
                if (has_b) {
                    const float inj = s_inj[r];
                    const u32x4 rb = *gl(reinterpret_cast<const u32x4*>(
                        static_cast<const uint16_t*>(a.branch) + (long long)mr * DIMS + d_c64));
                    float bv[8];
                    unpack_bf16x8(rb, bv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = round_k<2>(v[j] + round_k<2>(bv[j] * inj));
                }
                const float rinv = s_rinv[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = (v[j] * rinv) * sc[j];
                *reinterpret_cast<u32x4*>(&sm.xs[wave][hc_swiz64(r, x_u)]) = hc_pack_bf16x8(v);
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
                            a.dn_q + (long long)(LOW + nt) * K + k_wave + c64 * 64 + kk * 16 + 8 * wm_h));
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

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_i8_wmma_m8_b(const tf_exl3::HcNormGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_i8_wmma_m8_body(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_i8_wmma_mt1_b(const tf_exl3::HcNormGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_i8_wmma_mt_body<1>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_exl3_hc_norm_gates_i8_wmma_mt2_b(const tf_exl3::HcNormGatesWmmaArgs a) {
#if TF_DEVICE_WMMA_GFX12
    tf_exl3::hc_norm_gates_i8_wmma_mt_body<2>(a);
#else
    (void)a; __builtin_trap();
#endif
}
