/*
 * q4_hip_gdn_fused.hpp — Single-Launch Fused GDN (in_a/in_b + conv1d + Q/K L2 norm +
 * lazy SSM commit + 4-row/wave interleaved recurrence + zero-WAR conv/replay commit).
 * Eliminates 60 launches/step (ab_gate_beta + conv_qknorm) and all d_q/d_k/d_v/d_gate/d_beta VRAM traffic.
 */
#ifndef Q4_HIP_GDN_FUSED_HPP
#define Q4_HIP_GDN_FUSED_HPP

#include "q4_hip_batch_verify.hpp"

typedef float q4_gdn_f32x4 __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ void q4_gdn_nt_load4(const float *p, float (&dst)[4]) {
    const q4_gdn_f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const q4_gdn_f32x4 *>(p));
    dst[0] = v[0]; dst[1] = v[1]; dst[2] = v[2]; dst[3] = v[3];
}

static __device__ __forceinline__ void q4_gdn_nt_store4(float *p, const float (&src)[4]) {
    const q4_gdn_f32x4 v = { src[0], src[1], src[2], src[3] };
    __builtin_nontemporal_store(v, reinterpret_cast<q4_gdn_f32x4 *>(p));
}

static __device__ __forceinline__ void q4_gdn_unpack_bf16x4(uint2 u, float (&dst)[4]) {
    dst[0] = __uint_as_float(u.x << 16u);
    dst[1] = __uint_as_float(u.x & 0xFFFF0000u);
    dst[2] = __uint_as_float(u.y << 16u);
    dst[3] = __uint_as_float(u.y & 0xFFFF0000u);
}

/* Interleaved 4-way wave sum in exact DPP/permlane butterfly order (0 ds_bpermute on gfx12). */
static __device__ __forceinline__ void q4_wave_sum4(float &a, float &b, float &c, float &d) {
#if defined(__GFX11__) || defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    auto step = [&](auto xchg) {
        const float oa = __uint_as_float(xchg(__float_as_uint(a)));
        const float ob = __uint_as_float(xchg(__float_as_uint(b)));
        const float oc = __uint_as_float(xchg(__float_as_uint(c)));
        const float od = __uint_as_float(xchg(__float_as_uint(d)));
        a += oa; b += ob; c += oc; d += od;
    };
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0x32107654u, 0xba98fedcu, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false); });
    step([](uint32_t u) { return (uint32_t)__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false); });
#else
    a = q4_wave_sum(a); b = q4_wave_sum(b); c = q4_wave_sum(c); d = q4_wave_sum(d);
#endif
}

/* Grid = (BX_N, v_heads, num_slots), block = 256 (8 waves, 128/(BX_N*8) rows/wave = 128/BX_N rows/WG). */
template <int IS_VERIFY, int IS_F16, int BX_N = 4>
__global__ void __launch_bounds__(256) q4_gdn_fused_conv_ab_recur_meta_kernel(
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
    uint32_t             *__restrict__ out_q_u32 = nullptr,
    float                *__restrict__ out_q_sc = nullptr
) {
    static_assert(BX_N == 1 || BX_N == 2 || BX_N == 4, "BX_N must be 1, 2, or 4");
    constexpr int WAVES = 8;
    constexpr int ROWS_WG = 128 / BX_N;
    constexpr int RPW = ROWS_WG / WAVES;
    const uint32_t bx = blockIdx.x;
    const uint32_t vh = blockIdx.y;
    const uint32_t b = blockIdx.z;
    if (bx >= (uint32_t)BX_N || vh >= v_heads || b >= meta->num_slots) return;

    const uint32_t ro = meta->row_off[b];
    const uint32_t rc = meta->row_cnt[b];
    if (rc == 0u || rc > 8u) return;

    const uint32_t tid = threadIdx.x;
    const int wave = (int)(tid >> 5u);
    const int lane = (int)(tid & 31u);
    const uint32_t row_base = bx * (uint32_t)ROWS_WG;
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

    __shared__ __attribute__((aligned(16))) float sk[8][128];
    __shared__ __attribute__((aligned(16))) float sq[8][128];
    __shared__ __attribute__((aligned(16))) float sv[8][ROWS_WG];
    __shared__ float sg[8];
    __shared__ float sb[8];
    __shared__ float sab_a[4][8];
    __shared__ float sab_b[4][8];
    __shared__ int s_qk_last;
    __shared__ int s_gn_last;

    /* Phase 1 FIRST (zero state VGPRs live -> <=64 VGPRs / 2x occupancy!): W0=Q, W1=K, W2=V, W4..7=in_a+in_b! */
    if (wave < 2) {
        const bool is_q = (wave == 0);
        const uint32_t base_ch = (is_q ? 0u : kw) + kh * 128u;
        const uint32_t c0 = base_ch + (uint32_t)lane * 4u;
        const float inv_dk = is_q ? rsqrtf(128.0f) : 1.0f;
        float h0[4], h1[4], h2[4];
        float4 tw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) tw[j] = *reinterpret_cast<const float4 *>(conv_w + (size_t)(c0 + (uint32_t)j) * 4u);
        q4_gdn_unpack_bf16x4(*reinterpret_cast<const uint2 *>(conv_state + 0u * ch + c0), h0);
        q4_gdn_unpack_bf16x4(*reinterpret_cast<const uint2 *>(conv_state + 1u * ch + c0), h1);
        q4_gdn_unpack_bf16x4(*reinterpret_cast<const uint2 *>(conv_state + 2u * ch + c0), h2);
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint32_t gr = ro + r;
            float xv[4], yv[4];
            q4_gdn_unpack_bf16x4(*reinterpret_cast<const uint2 *>(qkv_in + (size_t)gr * ch + c0), xv);
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = q4_silu(h0[j] * tw[j].x + h1[j] * tw[j].y + h2[j] * tw[j].z + xv[j] * tw[j].w);
                yv[j] = y;
                ss = fmaf(y, y, ss);
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
            }
            const float inv = rsqrtf(q4_wave_sum(ss) + eps) * inv_dk;
            const float4 y4 = make_float4(yv[0] * inv, yv[1] * inv, yv[2] * inv, yv[3] * inv);
            if (is_q) *reinterpret_cast<float4 *>(&sq[r][lane * 4]) = y4;
            else      *reinterpret_cast<float4 *>(&sk[r][lane * 4]) = y4;
        }
    } else if (wave == 2 || (BX_N < 4 && wave == 3)) {
        const uint32_t v_half = (BX_N < 4) ? ((uint32_t)(wave - 2) * (uint32_t)(ROWS_WG / 2)) : 0u;
        const uint32_t v_end = (BX_N < 4) ? (v_half + (uint32_t)(ROWS_WG / 2)) : (uint32_t)ROWS_WG;
#pragma unroll
        for (uint32_t vi = v_half; vi < v_end; vi += 32u) {
            const uint32_t c_v = 2u * kw + vh * 128u + row_base + vi + (uint32_t)lane;
            const float4 tw = *reinterpret_cast<const float4 *>(conv_w + (size_t)c_v * 4u);
            uint16_t u0 = conv_state[0u * ch + c_v];
            uint16_t u1 = conv_state[1u * ch + c_v];
            uint16_t u2 = conv_state[2u * ch + c_v];
            if constexpr (IS_VERIFY) {
                conv_replay[0u * ch + c_v] = u0;
                conv_replay[1u * ch + c_v] = u1;
                conv_replay[2u * ch + c_v] = u2;
            }
            float h0 = q4_bf16_to_f32(u0), h1 = q4_bf16_to_f32(u1), h2 = q4_bf16_to_f32(u2);
            for (uint32_t r = 0u; r < rc; ++r) {
                const uint16_t xu = qkv_in[(size_t)(ro + r) * ch + c_v];
                if constexpr (IS_VERIFY) conv_replay[(size_t)(3u + r) * ch + c_v] = xu;
                const float x = q4_bf16_to_f32(xu);
                const float vy = q4_silu(h0 * tw.x + h1 * tw.y + h2 * tw.z + x * tw.w);
                sv[r][vi + (uint32_t)lane] = vy;
                if constexpr (IS_VERIFY) {
                    qkv_replay_layer[(size_t)r * step_f + kw + (size_t)vh * 128u + row_base + vi + (uint32_t)lane] = vy;
                }
                u0 = u1; u1 = u2; u2 = xu;
                h0 = h1; h1 = h2; h2 = x;
            }
            conv_state[0u * ch + c_v] = u0;
            conv_state[1u * ch + c_v] = u1;
            conv_state[2u * ch + c_v] = u2;
        }
    } else if (wave >= 4) {
        const int lw = wave - 4;
        const uint32_t ltid = (uint32_t)(lw * 32 + lane);
        const uint16_t *wra = wa + (size_t)vh * D;
        const uint16_t *wrb = wb + (size_t)vh * D;
        float aa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float ab[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        using q4_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        for (uint32_t k = ltid * 8u; k < D; k += 1024u) {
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
    q4_lds_barrier();

    /* Issue 128-bit NT state loads BEFORE gate/beta math & barrier so HBM latency overlaps! */
    float s[RPW][4];
#pragma unroll
    for (int p = 0; p < RPW; ++p) {
        const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
        q4_gdn_nt_load4(state + sr + (uint32_t)lane * 4u, s[p]);
    }
    if (tid < rc) {
        const float ta = (sab_a[0][tid] + sab_a[1][tid]) + (sab_a[2][tid] + sab_a[3][tid]);
        const float tb = (sab_b[0][tid] + sab_b[1][tid]) + (sab_b[2][tid] + sab_b[3][tid]);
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
        const uint32_t total_qk_wgs = (uint32_t)BX_N * ratio;
        const uint32_t prev = __scoped_atomic_fetch_add(qk_flags + fidx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        s_qk_last = (prev == total_qk_wgs - 1u) ? 1 : 0;
        if (s_qk_last) __scoped_atomic_store_n(qk_flags + fidx, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    q4_lds_barrier();

    if constexpr (IS_VERIFY) {
        const uint32_t prev_acc = meta->prev_gdn_acc[b];
        if (prev_acc > 0u) {
            const float *prev_rp_layer = meta->prev_gdn_qkv_rep[b] + qkv_rep_l;
            for (uint32_t t = 0u; t < prev_acc; ++t) {
                const float *rp = prev_rp_layer + (size_t)t * step_f;
                const float g = rp[kw + vw + vh];
                const float bt = rp[kw + vw + v_heads + vh];
                const float4 h4 = *reinterpret_cast<const float4 *>(rp + (size_t)kh * 128u + (uint32_t)lane * 4u);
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
                q4_wave_sum4(rem[0], rem[1], rem[2], rem[3]);
                if constexpr (RPW >= 8) q4_wave_sum4(rem[4], rem[5], rem[6], rem[7]);
                if constexpr (RPW == 16) {
                    q4_wave_sum4(rem[8], rem[9], rem[10], rem[11]);
                    q4_wave_sum4(rem[12], rem[13], rem[14], rem[15]);
                }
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
                q4_gdn_nt_store4(state + sr + (uint32_t)lane * 4u, s[p]);
            }
        }
    }

    /* Phase 2C: RPW-row/wave interleaved recurrence; stash outputs into sv[] for coalesced store! */
    for (uint32_t t = 0u; t < rc; ++t) {
        const float g = sg[t], bt = sb[t];
        const float4 k4 = *reinterpret_cast<const float4 *>(&sk[t][lane * 4]);
        const float4 q4 = *reinterpret_cast<const float4 *>(&sq[t][lane * 4]);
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
        q4_wave_sum4(rem[0], rem[1], rem[2], rem[3]);
        if constexpr (RPW >= 8) q4_wave_sum4(rem[4], rem[5], rem[6], rem[7]);
        if constexpr (RPW == 16) {
            q4_wave_sum4(rem[8], rem[9], rem[10], rem[11]);
            q4_wave_sum4(rem[12], rem[13], rem[14], rem[15]);
        }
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
        q4_wave_sum4(ro_v[0], ro_v[1], ro_v[2], ro_v[3]);
        if constexpr (RPW >= 8) q4_wave_sum4(ro_v[4], ro_v[5], ro_v[6], ro_v[7]);
        if constexpr (RPW == 16) {
            q4_wave_sum4(ro_v[8], ro_v[9], ro_v[10], ro_v[11]);
            q4_wave_sum4(ro_v[12], ro_v[13], ro_v[14], ro_v[15]);
        }
        if (lane == 0) {
#pragma unroll
            for (int p = 0; p < RPW; ++p) sv[t][p * WAVES + wave] = ro_v[p];
        }
    }

    if constexpr (!IS_VERIFY) {
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const size_t sr = ((size_t)vh * 128u + row_base + (uint32_t)(p * WAVES + wave)) * 128u;
            q4_gdn_nt_store4(state + sr + (uint32_t)lane * 4u, s[p]);
        }
    }

    q4_lds_barrier();
    if constexpr (BX_N == 1) {
        if (attn_out != nullptr) {
            if ((uint32_t)wave < rc) {
                const uint32_t gr = ro + (uint32_t)wave;
                const size_t base = ((size_t)gr * v_heads + vh) * 128u;
                const uint32_t d0 = (uint32_t)lane * 4u;
                const float4 y4 = *reinterpret_cast<const float4 *>(&sv[wave][d0]);
                const float4 nw4 = *reinterpret_cast<const float4 *>(norm_w + d0);
                const uint2 z2 = *reinterpret_cast<const uint2 *>(z_in + base + d0);
                const float ss = q4_wave_sum(fmaf(y4.x, y4.x, fmaf(y4.y, y4.y, fmaf(y4.z, y4.z, y4.w * y4.w))));
                const float rinv = rsqrtf(ss * (1.0f / 128.0f) + eps);
                const float zf[4] = {
                    __uint_as_float(z2.x << 16u), __uint_as_float(z2.x & 0xFFFF0000u),
                    __uint_as_float(z2.y << 16u), __uint_as_float(z2.y & 0xFFFF0000u)
                };
                const float yf[4] = { y4.x, y4.y, y4.z, y4.w };
                const float nf[4] = { nw4.x, nw4.y, nw4.z, nw4.w };
                float of[4], amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gate = use_silu ? q4_silu(zf[j]) : q4_sigmoid(zf[j]);
                    const float v = (yf[j] * rinv * nf[j]) * gate;
                    of[j] = v; amax = fmaxf(amax, fabsf(v));
                }
                *reinterpret_cast<uint2 *>(attn_out + base + d0) = make_uint2(
                    (uint32_t)q4_f32_to_bf16(of[0]) | ((uint32_t)q4_f32_to_bf16(of[1]) << 16u),
                    (uint32_t)q4_f32_to_bf16(of[2]) | ((uint32_t)q4_f32_to_bf16(of[3]) << 16u));
                if (out_q_u32 != nullptr) {
                    amax = q4_wave_max(amax);
                    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    if (lane == 0) out_q_sc[(size_t)gr * v_heads + vh] = amax * (1.0f / 127.0f);
                    const uint32_t ng = v_heads * 4u, kg = vh * 4u + ((uint32_t)lane >> 3u);
                    const uint32_t sub = ((uint32_t)lane >> 2u) & 1u, khalf = ((uint32_t)lane >> 1u) & 1u, w4 = (uint32_t)lane & 1u;
                    out_q_u32[((((size_t)gr * ng + kg) * 2u + khalf) * 2u + sub) * 2u + w4] =
                        q4_iu8_pack_i8x4(of[0], of[1], of[2], of[3], inv);
                }
            }
        } else {
            const uint32_t tot_y = rc * 128u;
            for (uint32_t idx = tid; idx < tot_y; idx += 256u) {
                y_out[((size_t)(ro + (idx >> 7u)) * v_heads + vh) * 128u + (idx & 127u)] = sv[idx >> 7u][idx & 127u];
            }
        }
    } else {
    const uint32_t tot_y = rc * (uint32_t)ROWS_WG;
    for (uint32_t idx = tid; idx < tot_y; idx += 256u) {
        const uint32_t t = (BX_N == 2) ? (idx >> 6u) : (idx >> 5u);
        const uint32_t d_loc = idx & (uint32_t)(ROWS_WG - 1);
        y_out[((size_t)(ro + t) * v_heads + vh) * 128u + row_base + d_loc] = sv[t][d_loc];
    }
    if (attn_out != nullptr) {
        if ((uint32_t)wave < rc) {
            float ss_l = 0.0f;
#pragma unroll
            for (uint32_t vi = 0u; vi < (uint32_t)ROWS_WG; vi += 32u) {
                const float yv = sv[wave][vi + (uint32_t)lane];
                ss_l = fmaf(yv, yv, ss_l);
            }
            const float ps = q4_wave_sum(ss_l);
            if (lane == 0) part_ss[((size_t)(b * v_heads + vh) * 8u + (uint32_t)wave) * 4u + bx] = ps;
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (tid == 0u) {
            const uint32_t gidx = 256u + b * v_heads + vh;
            const uint32_t prev = __scoped_atomic_fetch_add(qk_flags + gidx, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            s_gn_last = (prev == (uint32_t)(BX_N - 1)) ? 1 : 0;
            if (s_gn_last) __scoped_atomic_store_n(qk_flags + gidx, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        if (s_gn_last) {
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            if ((uint32_t)wave < rc) {
                const uint32_t gr = ro + (uint32_t)wave;
                const size_t pbase = ((size_t)(b * v_heads + vh) * 8u + (uint32_t)wave) * 4u;
                float ss = part_ss[pbase + 0u] + part_ss[pbase + 1u];
                if constexpr (BX_N == 4) ss += part_ss[pbase + 2u] + part_ss[pbase + 3u];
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
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gate = use_silu ? q4_silu(zf[j]) : q4_sigmoid(zf[j]);
                    const float v = (yf[j] * rinv * nf[j]) * gate;
                    of[j] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
                const uint2 ob = make_uint2(
                    (uint32_t)q4_f32_to_bf16(of[0]) | ((uint32_t)q4_f32_to_bf16(of[1]) << 16u),
                    (uint32_t)q4_f32_to_bf16(of[2]) | ((uint32_t)q4_f32_to_bf16(of[3]) << 16u)
                );
                *reinterpret_cast<uint2 *>(attn_out + base + d0) = ob;
                if (out_q_u32 != nullptr) {
                    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                    const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                    if (lane == 0) out_q_sc[(size_t)gr * v_heads + vh] = amax * (1.0f / 127.0f);
                    const uint32_t ng = v_heads * 4u;
                    const uint32_t kg = vh * 4u + ((uint32_t)lane >> 3u);
                    const uint32_t sub = ((uint32_t)lane >> 2u) & 1u;
                    const uint32_t khalf = ((uint32_t)lane >> 1u) & 1u;
                    const uint32_t w4 = (uint32_t)lane & 1u;
                    out_q_u32[((((size_t)gr * ng + kg) * 2u + khalf) * 2u + sub) * 2u + w4] =
                        q4_iu8_pack_i8x4(of[0], of[1], of[2], of[3], inv);
                }
            }
        }
    }
    }

    /* Phase 2D: Zero-WAR-race commit of Q/K conv_state, conv_replay, and K replay by last arriving WG. */
    if (s_qk_last) {
        const bool is_q = (tid < 128u);
        const uint32_t d = tid & 127u;
        const uint32_t c = (is_q ? 0u : kw) + kh * 128u + d;
        uint16_t u0 = conv_state[0u * ch + c];
        uint16_t u1 = conv_state[1u * ch + c];
        uint16_t u2 = conv_state[2u * ch + c];
        if constexpr (IS_VERIFY) {
            conv_replay[0u * ch + c] = u0;
            conv_replay[1u * ch + c] = u1;
            conv_replay[2u * ch + c] = u2;
        }
        for (uint32_t r = 0u; r < rc; ++r) {
            const uint16_t xu = qkv_in[(size_t)(ro + r) * ch + c];
            if constexpr (IS_VERIFY) conv_replay[(size_t)(3u + r) * ch + c] = xu;
            u0 = u1; u1 = u2; u2 = xu;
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

static inline void q4_launch_gdn_fused_meta(
    const uint16_t *qkv_in, const float *conv_w, const uint16_t *x_mixed,
    const uint16_t *wa, const uint16_t *wb, int is_f16,
    const float *a_log, const float *dt_bias, const Q4SlotExecMeta *meta,
    size_t conv_l, size_t ssm_l, size_t qkv_rep_l, uint32_t max_verify,
    float *y_out, uint32_t *qk_flags, uint32_t num_slots,
    uint32_t D, uint32_t k_heads, uint32_t v_heads, float eps,
    const float *norm_w, const uint16_t *z_in, uint16_t *attn_out, float *part_ss, uint32_t use_silu,
    int is_verify, hipStream_t stream, uint32_t *out_q_u32 = nullptr, float *out_q_sc = nullptr
) {
    if (is_verify || num_slots >= 2u) {
        dim3 g(2u, v_heads, num_slots);
        if (is_verify) {
            if (is_f16) q4_gdn_fused_conv_ab_recur_meta_kernel<1, 1, 2><<<g, 256, 0, stream>>>(
                qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
            else q4_gdn_fused_conv_ab_recur_meta_kernel<1, 0, 2><<<g, 256, 0, stream>>>(
                qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
        } else {
            if (is_f16) q4_gdn_fused_conv_ab_recur_meta_kernel<0, 1, 2><<<g, 256, 0, stream>>>(
                qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
            else q4_gdn_fused_conv_ab_recur_meta_kernel<0, 0, 2><<<g, 256, 0, stream>>>(
                qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
        }
        return;
    }
    dim3 g(4u, v_heads, num_slots);
    if (is_f16) q4_gdn_fused_conv_ab_recur_meta_kernel<0, 1, 4><<<g, 256, 0, stream>>>(
        qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
    else q4_gdn_fused_conv_ab_recur_meta_kernel<0, 0, 4><<<g, 256, 0, stream>>>(
        qkv_in, conv_w, x_mixed, wa, wb, a_log, dt_bias, meta, conv_l, ssm_l, qkv_rep_l, max_verify, y_out, qk_flags, D, k_heads, v_heads, eps, norm_w, z_in, attn_out, part_ss, use_silu, out_q_u32, out_q_sc);
}

#endif /* Q4_HIP_GDN_FUSED_HPP */
