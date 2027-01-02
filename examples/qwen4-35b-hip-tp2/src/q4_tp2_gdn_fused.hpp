/*
 * q4_tp2_gdn_fused.hpp — Single-Launch Fused GDN (in_a/in_b + conv1d + Q/K L2 norm +
 * 4-row/wave interleaved recurrence + fused gated RMSNorm + zero-WAR conv/replay commit).
 * Cuts 120 GDN launches/step -> 30 launches/step and removes intermediate Q/K/V/gate/beta traffic.
 * Uses exact base [max_verify, 3, ch] conv_replay layout for bit-exact verify rollback parity.
 */
#ifndef Q4_TP2_GDN_FUSED_HPP
#define Q4_TP2_GDN_FUSED_HPP

#include "q4_hip_batch_verify.hpp"

static __device__ __forceinline__ void q4_tp2_wave_sum2(float &a, float &b) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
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
#else
    a = q4_wave_sum(a); b = q4_wave_sum(b);
#endif
}

/* Grid = (4, v_heads, num_slots), block = 512 (16 waves, 2 rows/wave = 32 rows/WG, 2x occupancy + overlapped state load). */
template <int IS_VERIFY, int IS_F16>
__global__ void __launch_bounds__(512) q4_tp2_gdn_fused_meta_kernel(
    const uint16_t       *__restrict__ qkv_in,
    const float          *__restrict__ conv_w,
    const uint16_t       *__restrict__ x_mixed,
    const uint16_t       *__restrict__ wa,
    const uint16_t       *__restrict__ wb,
    const float          *__restrict__ a_log,
    const float          *__restrict__ dt_bias,
    const Q4SlotExecMeta *__restrict__ meta,
    size_t                conv_l,
    size_t                ssm_l,
    size_t                qkv_rep_l,
    uint32_t              max_verify,
    float                *__restrict__ y_out,
    uint32_t             *__restrict__ qk_flags,
    uint32_t              D,
    uint32_t              k_heads,
    uint32_t              v_heads,
    float                 eps,
    const float          *__restrict__ norm_w,
    const uint16_t       *__restrict__ z_in,
    uint16_t             *__restrict__ attn_out,
    float                *__restrict__ part_ss,
    uint32_t              use_silu,
    int8_t               *__restrict__ attn_xq = nullptr,
    float                *__restrict__ attn_xsc = nullptr
) {
    constexpr int WAVES = 16;
    constexpr int RPW = 2;
    const uint32_t bx = blockIdx.x;
    const uint32_t vh = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (bx >= 4u || vh >= v_heads || b >= meta->num_slots) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u || rc > 8u) return;

    const uint32_t tid = threadIdx.x;
    const int wave = (int)(tid >> 5u);
    const int lane = (int)(tid & 31u);
    const uint32_t row_base = bx * 32u;
    const uint32_t ratio = v_heads / k_heads;
    const uint32_t kh = vh / ratio;
    const uint32_t kw = k_heads * 128u;
    const uint32_t vw = v_heads * 128u;
    const uint32_t ch = 2u * kw + vw;
    const size_t step_f = (size_t)(kw + vw + 2u * v_heads);

    float *state = meta->gdn_ssm[b] + ssm_l;
    uint16_t *conv_state = meta->gdn_conv[b] + conv_l;
    uint16_t *conv_replay = IS_VERIFY ? (meta->gdn_conv_rep[b] + conv_l * max_verify) : nullptr;
    float *qkv_replay_layer = IS_VERIFY ? (meta->gdn_qkv_rep[b] + qkv_rep_l) : nullptr;

    /* OVERLAP: Pre-issue 1.0 MiB HBM state loads (only 8 VGPRs!) before Phase 1 conv1d + in_a/in_b! */
    using gdn_f32x4 = float __attribute__((ext_vector_type(4)));
    const uint32_t d0_s = (uint32_t)lane * 4u;
    gdn_f32x4 s[RPW];
#pragma unroll
    for (int p = 0; p < RPW; ++p) {
        const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
        s[p] = __builtin_nontemporal_load(reinterpret_cast<const gdn_f32x4 *>(state + sr + d0_s));
    }

    __shared__ __attribute__((aligned(16))) float sk[8][128];
    __shared__ __attribute__((aligned(16))) float sq[8][128];
    __shared__ __attribute__((aligned(16))) float sv[8][32];
    __shared__ float sg[8];
    __shared__ float sb[8];
    __shared__ float sab_a[8][8];
    __shared__ float sab_b[8][8];
    __shared__ int s_qk_last;
    __shared__ int s_gn_last;

    /* Phase 1: W0=Q, W1=K, W2=V, W4..11 (8 waves, 1 iter for D=2048!)=in_a+in_b (overlapped with state HBM load!). */
    if (wave < 2) {
        const bool is_q = (wave == 0);
        const uint32_t base_ch = (is_q ? 0u : kw) + kh * 128u;
        const uint32_t d0 = (uint32_t)lane * 4u;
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
        for (int j = 0; j < 4; ++j) tw[j] = *reinterpret_cast<const float4 *>(conv_w + (size_t)(c0 + (uint32_t)j) * 4u);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 0u * ch + c0), h0);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 1u * ch + c0), h1);
        unpack4(*reinterpret_cast<const uint2 *>(conv_state + 2u * ch + c0), h2);
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint32_t gr = ro + r;
            float xv[4], yv[4];
            unpack4(*reinterpret_cast<const uint2 *>(qkv_in + (size_t)gr * ch + c0), xv);
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = q4_silu(h0[j] * tw[j].x + h1[j] * tw[j].y + h2[j] * tw[j].z + xv[j] * tw[j].w);
                yv[j] = y;
                ss = fmaf(y, y, ss);
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
            }
            const float inv = rsqrtf(q4_wave_sum(ss) + eps) * inv_dk;
            const float4 out4 = make_float4(yv[0] * inv, yv[1] * inv, yv[2] * inv, yv[3] * inv);
            if (is_q) *reinterpret_cast<float4 *>(&sq[r][d0]) = out4;
            else *reinterpret_cast<float4 *>(&sk[r][d0]) = out4;
        }
    } else if (wave == 2) {
        const uint32_t c_v = 2u * kw + vh * 128u + row_base + (uint32_t)lane;
        const float4 tw = *reinterpret_cast<const float4 *>(conv_w + (size_t)c_v * 4u);
        uint16_t u0 = conv_state[0u * ch + c_v];
        uint16_t u1 = conv_state[1u * ch + c_v];
        uint16_t u2 = conv_state[2u * ch + c_v];
        float h0 = q4_bf16_to_f32(u0), h1 = q4_bf16_to_f32(u1), h2 = q4_bf16_to_f32(u2);
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint16_t xu = qkv_in[(size_t)(ro + r) * ch + c_v];
            const float x = q4_bf16_to_f32(xu);
            const float vy = q4_silu(h0 * tw.x + h1 * tw.y + h2 * tw.z + x * tw.w);
            sv[r][lane] = vy;
            if constexpr (IS_VERIFY) {
                qkv_replay_layer[(size_t)r * step_f + kw + (size_t)vh * 128u + row_base + (uint32_t)lane] = vy;
            }
            u0 = u1; u1 = u2; u2 = xu;
            h0 = h1; h1 = h2; h2 = x;
            if constexpr (IS_VERIFY) {
                uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
                rs[0u * ch + c_v] = u0;
                rs[1u * ch + c_v] = u1;
                rs[2u * ch + c_v] = u2;
            }
        }
        conv_state[0u * ch + c_v] = u0;
        conv_state[1u * ch + c_v] = u1;
        conv_state[2u * ch + c_v] = u2;
    } else if (wave >= 4 && wave < 12) {
        const int lw = wave - 4;
        const uint32_t ltid = (uint32_t)(lw * 32 + lane);
        const uint16_t *wra = wa + (size_t)vh * D;
        const uint16_t *wrb = wb + (size_t)vh * D;
        float aa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float ab[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        using q4_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        for (uint32_t k = ltid * 8u; k < D; k += 2048u) {
            const q4_u32x4 ra = *reinterpret_cast<const q4_u32x4 *>(wra + k);
            const q4_u32x4 rb = *reinterpret_cast<const q4_u32x4 *>(wrb + k);
            q4_dense_f16x8 wa8, wb8;
            if constexpr (IS_F16) {
                wa8 = __builtin_bit_cast(q4_dense_f16x8, ra);
                wb8 = __builtin_bit_cast(q4_dense_f16x8, rb);
            } else {
                wa8 = q4_load_bf16x8_as_f16x8(reinterpret_cast<const uint16_t *>(&ra));
                wb8 = q4_load_bf16x8_as_f16x8(reinterpret_cast<const uint16_t *>(&rb));
            }
            const uint4 au = __builtin_bit_cast(uint4, wa8);
            const uint4 bu = __builtin_bit_cast(uint4, wb8);
            for (uint32_t r = 0u; r < rc; ++r) {
                const q4_dense_f16x8 xv = q4_load_bf16x8_as_f16x8(x_mixed + (size_t)(ro + r) * D + k);
                const uint4 xu = __builtin_bit_cast(uint4, xv);
                aa[r] = q4_fdot2(au.w, xu.w, q4_fdot2(au.z, xu.z, q4_fdot2(au.y, xu.y, q4_fdot2(au.x, xu.x, aa[r]))));
                ab[r] = q4_fdot2(bu.w, xu.w, q4_fdot2(bu.z, xu.z, q4_fdot2(bu.y, xu.y, q4_fdot2(bu.x, xu.x, ab[r]))));
            }
        }
        for (uint32_t r = 0u; r < rc; ++r) {
            const float sa = q4_wave_sum(aa[r]);
            const float sbf = q4_wave_sum(ab[r]);
            if (lane == 0) { sab_a[lw][r] = sa; sab_b[lw][r] = sbf; }
        }
    }
    __syncthreads();

    if (tid < rc) {
        const float ta = ((sab_a[0][tid] + sab_a[1][tid]) + (sab_a[2][tid] + sab_a[3][tid]))
                       + ((sab_a[4][tid] + sab_a[5][tid]) + (sab_a[6][tid] + sab_a[7][tid]));
        const float tb = ((sab_b[0][tid] + sab_b[1][tid]) + (sab_b[2][tid] + sab_b[3][tid]))
                       + ((sab_b[4][tid] + sab_b[5][tid]) + (sab_b[6][tid] + sab_b[7][tid]));
        const float bt = q4_sigmoid(q4_round_bf16(tb));
        const float xa = q4_round_bf16(ta) + dt_bias[vh];
        const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
        const float gv = expf(-expf(a_log[vh]) * sp);
        sg[tid] = gv;
        sb[tid] = bt;
        if constexpr (IS_VERIFY) {
            if (bx == 0u) {
                float *rp = qkv_replay_layer + (size_t)tid * step_f;
                rp[kw + vw + vh] = gv;
                rp[kw + vw + v_heads + vh] = bt;
            }
        }
    }
    if (tid == 0u) {
        const uint32_t fidx = b * k_heads + kh;
        const uint32_t total_qk_wgs = 4u * ratio;
        const uint32_t prev = __scoped_atomic_fetch_add(qk_flags + fidx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_qk_last = (prev == total_qk_wgs - 1u) ? 1 : 0;
        if (s_qk_last) __scoped_atomic_store_n(qk_flags + fidx, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();

    /* Phase 0b: Fused lazy GDN commit from prev_rp (immediate nontemporal HBM store -> <=64 VGPRs!). */
    const uint32_t d0 = d0_s;

    if constexpr (IS_VERIFY) {
        const uint32_t prev_acc = meta->prev_gdn_acc[b];
        if (prev_acc > 0u) {
            const float *prev_rp_layer = meta->prev_gdn_qkv_rep[b] + qkv_rep_l;
            for (uint32_t t = 0u; t < prev_acc; ++t) {
                const float *rp = prev_rp_layer + (size_t)t * step_f;
                const float g = rp[kw + vw + vh];
                const float bt = rp[kw + vw + v_heads + vh];
                const float *rk = rp + (size_t)kh * 128u + d0;
                const float4 h4 = ((step_f & 3u) == 0u)
                    ? *reinterpret_cast<const float4 *>(rk)
                    : make_float4(rk[0], rk[1], rk[2], rk[3]);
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
                        s[p][i] *= g;
                        rem[p] = fmaf(s[p][i], hi, rem[p]);
                    }
                }
                q4_tp2_wave_sum2(rem[0], rem[1]);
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
    }

    /* Phase 2: 2-row/wave interleaved recurrence with 128-bit LDS reads; stash outputs into sv[]. */
    for (uint32_t t = 0u; t < rc; ++t) {
        const float g = sg[t], bt = sb[t];
        const float4 k4 = *reinterpret_cast<const float4 *>(&sk[t][d0]);
        const float4 q4 = *reinterpret_cast<const float4 *>(&sq[t][d0]);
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
                s[p][i] *= g;
                rem[p] = fmaf(s[p][i], hi, rem[p]);
            }
        }
        q4_tp2_wave_sum2(rem[0], rem[1]);
        float dlt[RPW], ro_v[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            dlt[p] = (sv[t][p * WAVES + wave] - rem[p]) * bt;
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
        q4_tp2_wave_sum2(ro_v[0], ro_v[1]);
        if (lane == 0) {
#pragma unroll
            for (int p = 0; p < RPW; ++p) sv[t][p * WAVES + wave] = ro_v[p];
        }
    }

    if constexpr (!IS_VERIFY) {
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
            __builtin_nontemporal_store(s[p], reinterpret_cast<gdn_f32x4 *>(state + sr + d0));
        }
    }

    __syncthreads();
    const uint32_t tot_y = rc * 32u;
    if (tid < tot_y) {
        const uint32_t t = tid >> 5u;
        const uint32_t d_loc = tid & 31u;
        y_out[((size_t)(ro + t) * v_heads + vh) * 128u + row_base + d_loc] = sv[t][d_loc];
    }

    /* Phase 3: Fused gated RMSNorm across 4 bx WGs via part_ss + qk_flags[256..]. */
    if (attn_out != nullptr) {
        if ((uint32_t)wave < rc) {
            const float yv = sv[wave][lane];
            const float ps = q4_wave_sum(yv * yv);
            if (lane == 0) part_ss[((size_t)(b * v_heads + vh) * 8u + (uint32_t)wave) * 4u + bx] = ps;
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0u) {
            const uint32_t gidx = 256u + b * v_heads + vh;
            const uint32_t prev = __scoped_atomic_fetch_add(qk_flags + gidx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            s_gn_last = (prev == 3u) ? 1 : 0;
            if (s_gn_last) __scoped_atomic_store_n(qk_flags + gidx, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        if (s_gn_last) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            if ((uint32_t)wave < rc) {
                const uint32_t gr = ro + (uint32_t)wave;
                const float4 p4 = *reinterpret_cast<const float4 *>(part_ss + ((size_t)(b * v_heads + vh) * 8u + (uint32_t)wave) * 4u);
                const float ss = (p4.x + p4.y) + (p4.z + p4.w);
                const float rinv = rsqrtf(ss * (1.0f / 128.0f) + eps);
                const size_t base = ((size_t)gr * v_heads + vh) * 128u;
                const uint32_t d0 = (uint32_t)lane * 4u;
                const float4 y4 = *reinterpret_cast<const float4 *>(y_out + base + d0);
                const float4 nw4 = *reinterpret_cast<const float4 *>(norm_w + d0);
                const uint2 z2 = *reinterpret_cast<const uint2 *>(z_in + base + d0);
                const float zf[4] = {
                    __uint_as_float(z2.x << 16u), __uint_as_float(z2.x & 0xFFFF0000u),
                    __uint_as_float(z2.y << 16u), __uint_as_float(z2.y & 0xFFFF0000u)
                };
                const float yf[4] = { y4.x, y4.y, y4.z, y4.w };
                const float nf[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                float of[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gate = use_silu ? q4_silu(zf[j]) : q4_sigmoid(zf[j]);
                    of[j] = (yf[j] * rinv * nf[j]) * gate;
                }
                const uint2 ob = make_uint2(
                    (uint32_t)q4_f32_to_bf16(of[0]) | ((uint32_t)q4_f32_to_bf16(of[1]) << 16u),
                    (uint32_t)q4_f32_to_bf16(of[2]) | ((uint32_t)q4_f32_to_bf16(of[3]) << 16u)
                );
                *reinterpret_cast<uint2 *>(attn_out + base + d0) = ob;
                if (attn_xq != nullptr && gr < 16u) {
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
                    *reinterpret_cast<uint32_t *>(attn_xq + base + d0) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                    if ((lane & 15) == 0) attn_xsc[(size_t)(vh * 2u + (uint32_t)(lane >> 4)) * 16u + gr] = amax * (1.0f / 127.0f);
                }
            }
        }
    }

    /* Phase 4: Zero-WAR commit of Q/K conv_state, base [r, 3, ch] conv_replay, and K replay. */
    if (s_qk_last && tid < 256u) {
        const bool is_q = (tid < 128u);
        const uint32_t d = tid & 127u;
        const uint32_t c = (is_q ? 0u : kw) + kh * 128u + d;
        uint16_t u0 = conv_state[0u * ch + c];
        uint16_t u1 = conv_state[1u * ch + c];
        uint16_t u2 = conv_state[2u * ch + c];
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint16_t xu = qkv_in[(size_t)(ro + r) * ch + c];
            u0 = u1; u1 = u2; u2 = xu;
            if constexpr (IS_VERIFY) {
                uint16_t *rs = conv_replay + (size_t)r * 3u * ch;
                rs[0u * ch + c] = u0;
                rs[1u * ch + c] = u1;
                rs[2u * ch + c] = u2;
            }
        }
        conv_state[0u * ch + c] = u0;
        conv_state[1u * ch + c] = u1;
        conv_state[2u * ch + c] = u2;
        if constexpr (IS_VERIFY) {
            if (!is_q) {
                for (uint32_t r = 0u; r < rc; ++r) {
                    qkv_replay_layer[(size_t)r * step_f + (size_t)kh * 128u + d] = sk[r][d];
                }
            }
        }
    }
}

static inline void q4_tp2_launch_gdn_fused_meta(
    const uint16_t *qkv_in, const float *conv_w, const uint16_t *x_mixed,
    const uint16_t *wa, const uint16_t *wb, int is_f16,
    const float *a_log, const float *dt_bias, const Q4SlotExecMeta *meta,
    size_t conv_l, size_t ssm_l, size_t qkv_rep_l, uint32_t max_verify,
    float *y_out, uint32_t *qk_flags, uint32_t num_slots,
    uint32_t D, uint32_t k_heads, uint32_t v_heads, float eps,
    const float *norm_w, const uint16_t *z_in, uint16_t *attn_out, float *part_ss, uint32_t use_silu,
    int is_verify, hipStream_t stream, int8_t *attn_xq = nullptr, float *attn_xsc = nullptr
) {
    dim3 g(4u, v_heads, num_slots);
    if (is_verify) {
        if (is_f16) q4_tp2_gdn_fused_meta_kernel<1, 1><<<g, 512, 0, stream>>>(
            qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l,
            max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, attn_xq, attn_xsc);
        else q4_tp2_gdn_fused_meta_kernel<1, 0><<<g, 512, 0, stream>>>(
            qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l,
            max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, attn_xq, attn_xsc);
    } else {
        if (is_f16) q4_tp2_gdn_fused_meta_kernel<0, 1><<<g, 512, 0, stream>>>(
            qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l,
            max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, attn_xq, attn_xsc);
        else q4_tp2_gdn_fused_meta_kernel<0, 0><<<g, 512, 0, stream>>>(
            qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l,
            max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, attn_xq, attn_xsc);
    }
}

#endif /* Q4_TP2_GDN_FUSED_HPP */
