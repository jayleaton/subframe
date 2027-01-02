/*
 * q4_tp2_w10_gdn_hc.hip — Single-launch 64-WG x 512T fused GDN + out_proj + P2P + HC + router257 (M<=8, c=1).
 * Eliminates 30x 3.72 us AQL barrier gaps between gdn_fused and out_hc_router, overlaps out_w HBM prefetch
 * with gdn_done barrier, and shares 16 KiB LDS union between GDN Phase 00 and HC Phases 0..3.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "q4_tp2_gdn_hc_api.hpp"
#include "q4_tp2_hc_body.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

using gdn_f32x4 = float __attribute__((ext_vector_type(4)));
using gdn_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

struct GdnPhase00Sm {
    __attribute__((aligned(16))) float sk[8][128];
    __attribute__((aligned(16))) float sq[8][128];
    __attribute__((aligned(16))) float sv[8][32];
    float sg[8];
    float sb[8];
    float sab_a[8][8];
    float sab_b[8][8];
    int s_qk_last;
    int s_gn_last;
};

__device__ __forceinline__ float gdn_silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }
__device__ __forceinline__ float gdn_sigmoid(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16u); }
__device__ __forceinline__ uint16_t gdn_f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
__device__ __forceinline__ float gdn_round_bf16(float f) { return gdn_bf16_to_f32(gdn_f32_to_bf16(f)); }
__device__ __forceinline__ float gdn_fdot2(uint32_t a, uint32_t b, float acc) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(gdn_f16x2, a), __builtin_bit_cast(gdn_f16x2, b), acc, false);
}

__device__ __forceinline__ float gdn_wave_sum(float v) {
    auto step = [&](auto xchg) { v += __uint_as_float(xchg(__float_as_uint(v))); };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
    return v;
}

__device__ __forceinline__ void gdn_wave_sum2(float &a, float &b) {
    auto step = [&](auto xchg) {
        const float oa = __uint_as_float(xchg(__float_as_uint(a)));
        const float ob = __uint_as_float(xchg(__float_as_uint(b)));
        a += oa; b += ob;
    };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
}

/* GDN Phase 00: exact verify F16 single-slot (k_heads=8, v_heads=16, D=2048, rc<=8) fused onto 64 WGs x 512T. */
__device__ __forceinline__ void q4_tp2_gdn_phase00_m8(
    const Q4Tp2GdnPhaseArgs &g, GdnPhase00Sm &sm, uint32_t gslot
) {
    constexpr int WAVES = 16, RPW = 2;
    constexpr uint32_t D = 2048u, k_heads = 8u, v_heads = 16u, ratio = 2u;
    constexpr uint32_t kw = k_heads * 128u, vw = v_heads * 128u, ch = 2u * kw + vw;
    constexpr size_t step_f = (size_t)(kw + vw + 2u * v_heads);

    const uint32_t wg = blockIdx.x;
    const uint32_t bx = wg & 3u;
    const uint32_t vh = wg >> 2u;
    const uint32_t tid = threadIdx.x;
    const int wave = (int)(tid >> 5u);
    const int lane = (int)(tid & 31u);
    const uint32_t row_base = bx * 32u;
    const uint32_t kh = vh >> 1u;

    const uint32_t ro = g.meta->row_off[0];
    const uint32_t rc = g.meta->row_cnt[0];
    if (rc == 0u || rc > 8u) {
        if (bx == 0u && tid == 0u)
            __scoped_atomic_fetch_add(g.gdn_done + gslot, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        return;
    }

    float *state = g.meta->gdn_ssm[0] + g.ssm_l;
    uint16_t *conv_state = g.meta->gdn_conv[0] + g.conv_l;
    uint16_t *conv_replay = g.meta->gdn_conv_rep[0] + g.conv_l * g.max_verify;
    float *qkv_replay_layer = g.meta->gdn_qkv_rep[0] + g.qkv_rep_l;

    const uint32_t d0 = (uint32_t)lane * 4u;
    gdn_f32x4 s[RPW];
#pragma unroll
    for (int p = 0; p < RPW; ++p) {
        const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
        s[p] = __builtin_nontemporal_load(reinterpret_cast<const gdn_f32x4 *>(state + sr + d0));
    }

    /* Phase 1: W0=Q, W1=K, W2=V, W4..11=in_a+in_b (overlapped with state HBM load). */
    if (wave < 2) {
        const bool is_q = (wave == 0);
        const uint32_t base_ch = (is_q ? 0u : kw) + kh * 128u;
        const uint32_t c0 = base_ch + d0;
        const float inv_dk = is_q ? rsqrtf(128.0f) : 1.0f;
        auto unpack4 = [](uint2 u, float (&out)[4]) {
            out[0] = __uint_as_float((u.x & 0xFFFFu) << 16u);
            out[1] = __uint_as_float(u.x & 0xFFFF0000u);
            out[2] = __uint_as_float((u.y & 0xFFFFu) << 16u);
            out[3] = __uint_as_float(u.y & 0xFFFF0000u);
        };
        float h0[4], h1[4], h2[4];
        float4 tw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tw[j] = *reinterpret_cast<const float4 *>(g.conv_w + (size_t)(c0 + (uint32_t)j) * 4u);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 0u * ch + c0), h0);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 1u * ch + c0), h1);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 2u * ch + c0), h2);
        for (uint32_t r = 0u; r < rc; ++r) {
            float xv[4], yv[4];
            unpack4(*reinterpret_cast<const uint2 *>(g.qkv_in + (size_t)(ro + r) * ch + c0), xv);
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = gdn_silu(h0[j] * tw[j].x + h1[j] * tw[j].y + h2[j] * tw[j].z + xv[j] * tw[j].w);
                yv[j] = y;
                ss = fmaf(y, y, ss);
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
            }
            const float inv = rsqrtf(gdn_wave_sum(ss) + g.eps) * inv_dk;
            const float4 out4 = make_float4(yv[0] * inv, yv[1] * inv, yv[2] * inv, yv[3] * inv);
            if (is_q) *reinterpret_cast<float4 *>(&sm.sq[r][d0]) = out4;
            else *reinterpret_cast<float4 *>(&sm.sk[r][d0]) = out4;
        }
    } else if (wave == 2) {
        const uint32_t c_v = 2u * kw + vh * 128u + row_base + (uint32_t)lane;
        const float4 tw = *reinterpret_cast<const float4 *>(g.conv_w + (size_t)c_v * 4u);
        uint16_t u0 = conv_state[0u * ch + c_v];
        uint16_t u1 = conv_state[1u * ch + c_v];
        uint16_t u2 = conv_state[2u * ch + c_v];
        float h0 = gdn_bf16_to_f32(u0), h1 = gdn_bf16_to_f32(u1), h2 = gdn_bf16_to_f32(u2);
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint16_t xu = g.qkv_in[(size_t)(ro + r) * ch + c_v];
            const float x = gdn_bf16_to_f32(xu);
            const float vy = gdn_silu(h0 * tw.x + h1 * tw.y + h2 * tw.z + x * tw.w);
            sm.sv[r][lane] = vy;
            qkv_replay_layer[(size_t)r * step_f + kw + (size_t)vh * 128u + row_base + (uint32_t)lane] = vy;
            u0 = u1; u1 = u2; u2 = xu;
            h0 = h1; h1 = h2; h2 = x;
            uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
            rs[0u * ch + c_v] = u0; rs[1u * ch + c_v] = u1; rs[2u * ch + c_v] = u2;
        }
        conv_state[0u * ch + c_v] = u0;
        conv_state[1u * ch + c_v] = u1;
        conv_state[2u * ch + c_v] = u2;
    } else if (wave >= 4 && wave < 12) {
        const int lw = wave - 4;
        const uint32_t k = (uint32_t)(lw * 32 + lane) * 8u;
        const uint4 au = *reinterpret_cast<const uint4 *>(g.wa + (size_t)vh * D + k);
        const uint4 bu = *reinterpret_cast<const uint4 *>(g.wb + (size_t)vh * D + k);
        float aa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float ab[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (uint32_t r = 0u; r < rc; ++r) {
            const tf::exl3::f16x8 xv = q4_tp2_hc::hc_load_bf16x8_as_f16x8(g.x_mixed + (size_t)(ro + r) * D + k);
            const uint4 xu = __builtin_bit_cast(uint4, xv);
            aa[r] = gdn_fdot2(au.w, xu.w, gdn_fdot2(au.z, xu.z, gdn_fdot2(au.y, xu.y, gdn_fdot2(au.x, xu.x, aa[r]))));
            ab[r] = gdn_fdot2(bu.w, xu.w, gdn_fdot2(bu.z, xu.z, gdn_fdot2(bu.y, xu.y, gdn_fdot2(bu.x, xu.x, ab[r]))));
        }
        for (uint32_t r = 0u; r < rc; ++r) {
            const float sa = gdn_wave_sum(aa[r]);
            const float sbf = gdn_wave_sum(ab[r]);
            if (lane == 0) { sm.sab_a[lw][r] = sa; sm.sab_b[lw][r] = sbf; }
        }
    }
    __syncthreads();

    if (tid < rc) {
        const float ta = ((sm.sab_a[0][tid] + sm.sab_a[1][tid]) + (sm.sab_a[2][tid] + sm.sab_a[3][tid]))
                       + ((sm.sab_a[4][tid] + sm.sab_a[5][tid]) + (sm.sab_a[6][tid] + sm.sab_a[7][tid]));
        const float tb = ((sm.sab_b[0][tid] + sm.sab_b[1][tid]) + (sm.sab_b[2][tid] + sm.sab_b[3][tid]))
                       + ((sm.sab_b[4][tid] + sm.sab_b[5][tid]) + (sm.sab_b[6][tid] + sm.sab_b[7][tid]));
        const float bt = gdn_sigmoid(gdn_round_bf16(tb));
        const float xa = gdn_round_bf16(ta) + g.dt_bias[vh];
        const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
        const float gv = expf(-expf(g.a_log[vh]) * sp);
        sm.sg[tid] = gv;
        sm.sb[tid] = bt;
        if (bx == 0u) {
            float *rp = qkv_replay_layer + (size_t)tid * step_f;
            rp[kw + vw + vh] = gv;
            rp[kw + vw + v_heads + vh] = bt;
        }
    }
    if (tid == 0u) {
        const uint32_t prev = __scoped_atomic_fetch_add(g.qk_flags + kh, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm.s_qk_last = (prev == 4u * ratio - 1u) ? 1 : 0;
        if (sm.s_qk_last) __scoped_atomic_store_n(g.qk_flags + kh, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    /* Phase 0b: Fused lazy GDN commit from prev_rp. */
    const uint32_t prev_acc = g.meta->prev_gdn_acc[0];
    if (prev_acc > 0u) {
        const float *prev_rp_layer = g.meta->prev_gdn_qkv_rep[0] + g.qkv_rep_l;
        for (uint32_t t = 0u; t < prev_acc; ++t) {
            const float *rp = prev_rp_layer + (size_t)t * step_f;
            const float gv = rp[kw + vw + vh];
            const float bt = rp[kw + vw + v_heads + vh];
            const float4 h4 = *reinterpret_cast<const float4 *>(rp + (size_t)kh * 128u + d0);
            const float held[4] = { h4.x, h4.y, h4.z, h4.w };
            float rem[RPW], pv[RPW];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                pv[p] = rp[kw + (size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)];
                rem[p] = 0.0f;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float hi = held[i];
#pragma unroll
                for (int p = 0; p < RPW; ++p) {
                    s[p][i] *= gv;
                    rem[p] = fmaf(s[p][i], hi, rem[p]);
                }
            }
            gdn_wave_sum2(rem[0], rem[1]);
            float dlt[RPW];
#pragma unroll
            for (int p = 0; p < RPW; ++p) dlt[p] = (pv[p] - rem[p]) * bt;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float hi = held[i];
#pragma unroll
                for (int p = 0; p < RPW; ++p) s[p][i] = fmaf(hi, dlt[p], s[p][i]);
            }
        }
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
            __builtin_nontemporal_store(s[p], reinterpret_cast<gdn_f32x4 *>(state + sr + d0));
        }
    }

    /* Phase 2: 2-row/wave interleaved recurrence. */
    for (uint32_t t = 0u; t < rc; ++t) {
        const float gv = sm.sg[t], bt = sm.sb[t];
        const float4 k4 = *reinterpret_cast<const float4 *>(&sm.sk[t][d0]);
        const float4 q4 = *reinterpret_cast<const float4 *>(&sm.sq[t][d0]);
        const float kv[4] = { k4.x, k4.y, k4.z, k4.w };
        const float qv[4] = { q4.x, q4.y, q4.z, q4.w };
        float rem[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) rem[p] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = kv[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                s[p][i] *= gv;
                rem[p] = fmaf(s[p][i], hi, rem[p]);
            }
        }
        gdn_wave_sum2(rem[0], rem[1]);
        float dlt[RPW], ro_v[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            dlt[p] = (sm.sv[t][p * WAVES + wave] - rem[p]) * bt;
            ro_v[p] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float hi = kv[i], qi = qv[i];
#pragma unroll
            for (int p = 0; p < RPW; ++p) {
                s[p][i] = fmaf(hi, dlt[p], s[p][i]);
                ro_v[p] = fmaf(s[p][i], qi, ro_v[p]);
            }
        }
        gdn_wave_sum2(ro_v[0], ro_v[1]);
        if (lane == 0) {
#pragma unroll
            for (int p = 0; p < RPW; ++p) sm.sv[t][p * WAVES + wave] = ro_v[p];
        }
    }

    __syncthreads();
    if (tid < rc * 32u) {
        const uint32_t t = tid >> 5u;
        const uint32_t d_loc = tid & 31u;
        g.y_out[((size_t)(ro + t) * v_heads + vh) * 128u + row_base + d_loc] = sm.sv[t][d_loc];
    }

    /* Phase 3: Fused gated RMSNorm + per-64 int8 prequant -> signal gdn_done[gslot]! */
    if ((uint32_t)wave < rc) {
        const float yv = sm.sv[wave][lane];
        const float ps = gdn_wave_sum(yv * yv);
        if (lane == 0) g.part_ss[((size_t)vh * 8u + (uint32_t)wave) * 4u + bx] = ps;
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const uint32_t gidx = 256u + vh;
        const uint32_t prev = __scoped_atomic_fetch_add(g.qk_flags + gidx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sm.s_gn_last = (prev == 3u) ? 1 : 0;
        if (sm.s_gn_last) __scoped_atomic_store_n(g.qk_flags + gidx, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (sm.s_gn_last) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        if ((uint32_t)wave < rc) {
            const uint32_t gr = ro + (uint32_t)wave;
            const float4 p4 = *reinterpret_cast<const float4 *>(g.part_ss + ((size_t)vh * 8u + (uint32_t)wave) * 4u);
            const float ss = (p4.x + p4.y) + (p4.z + p4.w);
            const float rinv = rsqrtf(ss * (1.0f / 128.0f) + g.eps);
            const size_t base = ((size_t)gr * v_heads + vh) * 128u;
            const float4 y4 = *reinterpret_cast<const float4 *>(g.y_out + base + d0);
            const float4 nw4 = *reinterpret_cast<const float4 *>(g.norm_w + d0);
            const uint2 z2 = *reinterpret_cast<const uint2 *>(g.z_in + base + d0);
            const float zf[4] = {
                __uint_as_float(z2.x << 16u), __uint_as_float(z2.x & 0xFFFF0000u),
                __uint_as_float(z2.y << 16u), __uint_as_float(z2.y & 0xFFFF0000u)
            };
            const float yf[4] = { y4.x, y4.y, y4.z, y4.w };
            const float nf[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
            float of[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gate = g.use_silu ? gdn_silu(zf[j]) : gdn_sigmoid(zf[j]);
                of[j] = (yf[j] * rinv * nf[j]) * gate;
            }
            const uint2 ob = make_uint2(
                (uint32_t)gdn_f32_to_bf16(of[0]) | ((uint32_t)gdn_f32_to_bf16(of[1]) << 16u),
                (uint32_t)gdn_f32_to_bf16(of[2]) | ((uint32_t)gdn_f32_to_bf16(of[3]) << 16u));
            *reinterpret_cast<uint2 *>(g.attn_out + base + d0) = ob;
            float amax = fmaxf(fmaxf(fabsf(of[0]), fabsf(of[1])), fmaxf(fabsf(of[2]), fabsf(of[3])));
            amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
            amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
            const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
            const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(of[0] * inv, -127.0f), 127.0f)) & 0xFF);
            const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(of[1] * inv, -127.0f), 127.0f)) & 0xFF);
            const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(of[2] * inv, -127.0f), 127.0f)) & 0xFF);
            const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(of[3] * inv, -127.0f), 127.0f)) & 0xFF);
            *reinterpret_cast<uint32_t *>(g.attn_xq + base + d0) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            if ((lane & 15) == 0) g.attn_xsc[(size_t)(vh * 2u + (uint32_t)(lane >> 4)) * 16u + gr] = amax * (1.0f / 127.0f);
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0u) {
            __scoped_atomic_fetch_add(g.gdn_done + gslot, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
    }

    /* Phase 4: Zero-WAR commit of Q/K conv_state, conv_replay, and K replay. */
    if (sm.s_qk_last && tid < 256u) {
        const bool is_q = (tid < 128u);
        const uint32_t d = tid & 127u;
        const uint32_t c = (is_q ? 0u : kw) + kh * 128u + d;
        uint16_t u0 = conv_state[0u * ch + c];
        uint16_t u1 = conv_state[1u * ch + c];
        uint16_t u2 = conv_state[2u * ch + c];
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint16_t xu = g.qkv_in[(size_t)(ro + r) * ch + c];
            u0 = u1; u1 = u2; u2 = xu;
            uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
            rs[0u * ch + c] = u0; rs[1u * ch + c] = u1; rs[2u * ch + c] = u2;
        }
        conv_state[0u * ch + c] = u0;
        conv_state[1u * ch + c] = u1;
        conv_state[2u * ch + c] = u2;
        if (!is_q) {
            for (uint32_t r = 0u; r < rc; ++r) {
                qkv_replay_layer[(size_t)r * step_f + (size_t)kh * 128u + d] = sm.sk[r][d];
            }
        }
    }
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* anonymous namespace */

extern "C" __global__ void __launch_bounds__(512) q4_tp2_gdn_out_hc_router_m8_k(
    const Q4Tp2GdnPhaseArgs g, const q4_tp2_hc::Tp2HcWaitIu8Args a
) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ union {
        GdnPhase00Sm gdn;
        q4_tp2_hc::Tp2HcWaitSm<8> hc;
    } sm;
    __shared__ uint32_t sh_gslot;
    if (threadIdx.x == 0u) {
        sh_gslot = __scoped_atomic_load_n(g.gdn_done + 2u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) & 1u;
    }
    __syncthreads();
    const uint32_t gslot = sh_gslot;
    q4_tp2_gdn_phase00_m8(g, sm.gdn, gslot);
    __syncthreads();
    q4_tp2_hc::tp2_hc_wait_iu8_body_sm<8, false, true, true, true>(a, sm.hc, gslot);
#else
    (void)g; (void)a; __builtin_trap();
#endif
}

static inline size_t q4_gh_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

void q4_tp2_hc_gdn_out_router_m8(
    const Q4Tp2GdnPhaseArgs *gdn,
    void *h_inout, const float *local_branch_f32, const void *inj_in, void *x_out,
    int8_t *x_q, float *x_sc, const float *scale, const Q4W10HcWeights *w,
    void *act, void *inj_out, void *mixed, void *hc_work, float eps,
    uint16_t *peer_recv_base, const uint16_t *local_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t rows, const uint32_t *d_actual_M,
    const uint16_t *w_router_packed, float *router_part, float *router_y_out, Q4W10Scratch *sc,
    const void *out_w, const uint16_t *out_sc, hipStream_t stream
) {
    const uint32_t pairs = rows * 9u;
    const uint32_t grid_y = (257u < 1u + rows * 8u) ? 257u : (1u + rows * 8u);
    size_t off = 0u;
    q4_tp2_hc::Tp2HcWaitIu8Args a{};
    a.h = static_cast<uint16_t *>(h_inout);
    a.local_branch_f32 = local_branch_f32;
    a.inj_in = static_cast<const uint16_t *>(inj_in);
    a.x_out = static_cast<uint16_t *>(x_out);
    a.x_q = x_q; a.x_sc = x_sc; a.scale = scale;
    a.dn_q = w->dn_q; a.dn_sc = w->dn_sc; a.up_q = w->up_q; a.up_sc = w->up_sc;
    a.act = static_cast<uint16_t *>(act); a.inj_out = static_cast<uint16_t *>(inj_out);
    a.mixed = static_cast<uint16_t *>(mixed); a.work = hc_work;
    a.local_recv_base = local_recv_base; a.local_flag = local_flag; a.dev_epoch = dev_epoch;
    a.d_actual_M = d_actual_M; a.rank = rank; a.slot_u16 = slot_u16; a.eps = eps;
    a.rows = (int)rows; a.n_down = (int)w->n_down;
    a.w_router_packed = w_router_packed; a.router_part = router_part; a.router_y_out = router_y_out;
    a.router_wts = reinterpret_cast<float *>(sc->arena + off); off += q4_gh_align256(pairs * sizeof(float));
    a.router_members = reinterpret_cast<int *>(sc->arena + off); off += q4_gh_align256(pairs * sizeof(int));
    a.router_work_items = reinterpret_cast<uint32_t *>(sc->arena + off); off += q4_gh_align256(grid_y * sizeof(uint32_t));
    a.router_work_meta = reinterpret_cast<int *>(sc->arena + off);
    a.router_done = &sc->exl3_flags[16320u];
    a.out_x_q = gdn->attn_xq; a.out_x_sc = gdn->attn_xsc; a.out_w = out_w; a.out_sc = out_sc;
    a.out_branch_f32 = const_cast<float *>(local_branch_f32);
    a.peer_recv_base = peer_recv_base; a.peer_flag = peer_flag; a.dev_block_done = dev_block_done;
    a.gdn_done = gdn->gdn_done;
    q4_tp2_gdn_out_hc_router_m8_k<<<64u, 512u, 0, stream>>>(*gdn, a);
}
