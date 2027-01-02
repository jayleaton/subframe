/*
 * q4_tp2_qsa_vreg1_fused.hpp — TP=2 16.5 KiB LDS (3x CU occupancy) QSA vreg1 gated attention:
 *   1. Fuses Q/K RMSNorm+RoPE (exp2f+__sincosf), V store, idx_raw/idx_pool, and dense vreg1_gate
 *      into a single launch for !do_idx_q && kv_heads==1 && heads==8 && rotary==64 && M<=16
 *      (eliminates 10 qsa_prep launches/step; self-resetting exit-counted barrier, 100% graph-safe).
 *   2. Emits per-32 int8 prequant (`attn_xq`, transposed `attn_xsc[kg*16+r]`) in epilogue for o_proj iu8_pq.
 */
#ifndef Q4_TP2_QSA_VREG1_FUSED_HPP
#define Q4_TP2_QSA_VREG1_FUSED_HPP

struct Q4Tp2QsaFusedArgs {
    const uint16_t *q_in;
    const uint16_t *k_in;
    const uint16_t *v_in;
    const uint16_t *idx_qkv;
    const float *q_norm;
    const float *k_norm;
    const float *ik_norm;
    const uint32_t *pos;
    const float *q_f32;
    const int *ids;
    long long id_stride;
    const int *count;
    const int *sparse;
    float *parts_o;
    float *parts_ms;
    void *out;
    int8_t *attn_xq;
    float *attn_xsc;
    unsigned int *flags;
    const Q4SlotExecMeta *meta;
    size_t kv_l;
    size_t idx_rl;
    size_t idx_pl;
    int M;
    int heads;
    int kv_heads;
    int idx_heads;
    long long cap;
    float scale;
    float neg_log2_theta_over_32;
    float eps;
    int parts;
};

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)

static __device__ __forceinline__ uint32_t q4_qsa_pack_i8x4(float a, float b, float c, float d, float inv) {
    const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
    const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

static __device__ __forceinline__ void q4_qsa_wave_rmsnorm_rope8(
    const uint16_t *src_row, const float *norm_w, uint32_t p, float neg_log2_theta_over_32,
    float eps, int lane, float (&yo)[8]
) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(src_row + lane * 8);
    const uint32_t uw[4] = { raw.x, raw.y, raw.z, raw.w };
    float xv[8], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        xv[2 * j + 0] = __uint_as_float((uw[j] & 0xFFFFu) << 16u);
        xv[2 * j + 1] = __uint_as_float(uw[j] & 0xFFFF0000u);
        ss = fmaf(xv[2 * j + 0], xv[2 * j + 0], fmaf(xv[2 * j + 1], xv[2 * j + 1], ss));
    }
    const float rinv = rsqrtf(fn_wave_sum_dpp(ss) * (1.0f / 256.0f) + eps);
    const float4 w0 = *reinterpret_cast<const float4 *>(norm_w + lane * 8);
    const float4 w1 = *reinterpret_cast<const float4 *>(norm_w + lane * 8 + 4);
    const float wv[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    float nv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        nv[j] = bf16_to_float(float_to_bf16((xv[j] * rinv) * wv[j]));
        yo[j] = nv[j];
    }
    /* Lanes 0..3 hold d=0..31, lanes 4..7 hold d=32..63; lane^4 swaps exact RoPE halves! */
    float pv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) pv[j] = __shfl_xor(nv[j], 4, 32);
    if (lane < 8) {
        const bool lo_half = (lane < 4);
        const int f0 = (lane & 3) * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float ang = (float)p * exp2f(neg_log2_theta_over_32 * (float)(f0 + j));
            float s, c;
            __sincosf(ang, &s, &c);
            yo[j] = lo_half ? (nv[j] * c - pv[j] * s) : (pv[j] * s + nv[j] * c);
        }
    }
}

template <bool FUSE_PREP>
__device__ __forceinline__ void q4_tp2_qsa_vreg1_body(const Q4Tp2QsaFusedArgs &a) {
    constexpr int kDim = 256, kGqa = 8, kNks = 16, kW = 8;
    constexpr int kPassDt = 4, kPassDim = kPassDt * 16; /* 16 KiB LDS -> 3 WGs/CU (192 concurrent WGs!) */
    constexpr float kGrow = 14.0f;

    const int tid = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int vg = lane >> 3;
    const int vj = lane & 7;
    const int g = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int part = (int)blockIdx.z;

    const uint8_t sb = a.meta->slot_of_row[r];
    const bool valid_slot = (sb < a.meta->num_slots);

    __shared__ union {
        uint32_t qf[kNks][4][32];     /* 8 KiB */
        float o[kW][kGqa][kPassDim];  /* 16 KiB */
    } sm;
    __shared__ float sm_m[kW][kGqa];
    __shared__ float sm_l[kW][kGqa];
    __shared__ int is_last_s;

    const int total_wgs = a.M * a.parts;
    auto exit_barrier = [&]() __attribute__((always_inline)) {
        if constexpr (FUSE_PREP) {
            __syncthreads();
            if (tid == 0) {
                const unsigned int prev = __scoped_atomic_fetch_add(
                    &a.flags[257], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (static_cast<int>(prev) == total_wgs - 1) {
                    __scoped_atomic_store_n(&a.flags[256], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(&a.flags[257], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    };

    const uint32_t p = valid_slot ? a.pos[r] : 0u;
    if constexpr (FUSE_PREP) {
        /* Phase 0: part == 0 writes K (W0), V (W1), idx_raw + idx_pool (W2) in parallel. */
        if (part == 0) {
            if (valid_slot) {
                if (wave == 0) {
                    float ky[8];
                    q4_qsa_wave_rmsnorm_rope8(a.k_in + (size_t)r * 256u, a.k_norm, p, a.neg_log2_theta_over_32, a.eps, lane, ky);
                    uint32_t pk[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        pk[j] = (uint32_t)float_to_bf16(ky[2 * j]) | ((uint32_t)float_to_bf16(ky[2 * j + 1]) << 16u);
                    *reinterpret_cast<uint4 *>((a.meta->qsa_k[sb] + a.kv_l) + (size_t)p * 256u + lane * 8) =
                        make_uint4(pk[0], pk[1], pk[2], pk[3]);
                } else if (wave == 1) {
                    const uint4 vv = *reinterpret_cast<const uint4 *>(a.v_in + (size_t)r * 256u + lane * 8);
                    *reinterpret_cast<uint4 *>((a.meta->qsa_v[sb] + a.kv_l) + (size_t)p * 256u + lane * 8) = vv;
                } else if (wave == 2) {
                    const uint32_t width = (uint32_t)(a.idx_heads + 1) * 128u;
                    const size_t k_off = (size_t)a.idx_heads * 128u + (size_t)lane * 4u;
                    uint16_t *raw_cache = a.meta->qsa_idx_raw[sb] + a.idx_rl;
                    const uint2 cur_raw = *reinterpret_cast<const uint2 *>(a.idx_qkv + (size_t)r * width + k_off);
                    *reinterpret_cast<uint2 *>(raw_cache + (size_t)(p & 2047u) * 128u + (size_t)lane * 4u) = cur_raw;
                    if ((p & 3u) == 3u) {
                        const uint32_t pb = p >> 2u;
                        const uint32_t lr = a.meta->local_r_of_row[r];
                        float mean[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            const uint32_t delta = 3u - k;
                            const uint2 u = (delta <= lr)
                                ? *reinterpret_cast<const uint2 *>(a.idx_qkv + (size_t)(r - (int)delta) * width + k_off)
                                : *reinterpret_cast<const uint2 *>(raw_cache + (size_t)((p - delta) & 2047u) * 128u + (size_t)lane * 4u);
                            mean[0] += __uint_as_float((u.x & 0xFFFFu) << 16u);
                            mean[1] += __uint_as_float(u.x & 0xFFFF0000u);
                            mean[2] += __uint_as_float((u.y & 0xFFFFu) << 16u);
                            mean[3] += __uint_as_float(u.y & 0xFFFF0000u);
                        }
                        float xv[4], ss = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            xv[j] = bf16_to_float(float_to_bf16(mean[j] * 0.25f));
                            ss = fmaf(xv[j], xv[j], ss);
                        }
                        const float rinv = rsqrtf(fn_wave_sum_dpp(ss) * (1.0f / 128.0f) + a.eps);
                        const float4 nw = *reinterpret_cast<const float4 *>(a.ik_norm + (size_t)lane * 4u);
                        const float wv[4] = { nw.x, nw.y, nw.z, nw.w };
                        float nv[4], pv[4], yo[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            nv[j] = bf16_to_float(float_to_bf16((xv[j] * rinv) * wv[j]));
                            yo[j] = nv[j];
                        }
                        /* Lanes 0..7 hold d=0..31, lanes 8..15 hold d=32..63; lane^8 swaps exact halves! */
#pragma unroll
                        for (int j = 0; j < 4; ++j) pv[j] = __shfl_xor(nv[j], 8, 32);
                        if (lane < 16) {
                            const bool lo_half = (lane < 8);
                            const int f0 = (lane & 7) * 4;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float ang = (float)(pb * 4u) * exp2f(a.neg_log2_theta_over_32 * (float)(f0 + j));
                                float s, c;
                                __sincosf(ang, &s, &c);
                                yo[j] = lo_half ? (nv[j] * c - pv[j] * s) : (pv[j] * s + nv[j] * c);
                            }
                        }
                        const uint32_t p0 = (uint32_t)float_to_bf16(yo[0]) | ((uint32_t)float_to_bf16(yo[1]) << 16u);
                        const uint32_t p1 = (uint32_t)float_to_bf16(yo[2]) | ((uint32_t)float_to_bf16(yo[3]) << 16u);
                        *reinterpret_cast<uint2 *>((a.meta->qsa_idx_pool[sb] + a.idx_pl) + (size_t)pb * 128u + (size_t)lane * 4u) =
                            make_uint2(p0, p1);
                    }
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __syncthreads();
            if (tid == 0) __scoped_atomic_fetch_add(&a.flags[256], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }

    if (!valid_slot) { exit_barrier(); return; }
    const int n = FUSE_PREP ? (int)(p + 1u) : a.count[r];
    if (n <= 0) {
        if (part == 0) {
            const long long row_head = static_cast<long long>(r) * a.heads + g * kGqa + wave;
            *reinterpret_cast<uint4 *>(static_cast<uint16_t *>(a.out) + row_head * kDim + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (a.attn_xq != nullptr && r < 16) {
                *reinterpret_cast<uint2 *>(a.attn_xq + row_head * kDim + lane * 8) = make_uint2(0u, 0u);
                if ((lane & 7) == 0) a.attn_xsc[(size_t)((g * kGqa + wave) * 4 + (lane >> 3)) * 16u + (size_t)r] = 0.0f;
            }
        }
        exit_barrier();
        return;
    }

    const int n_tiles = (n + 15) >> 4;
    int eff_parts = (n <= 128) ? 1 : ((n_tiles + 7) >> 3);
    if (eff_parts < 1) eff_parts = 1;
    if (eff_parts > a.parts) eff_parts = a.parts;
    if (part >= eff_parts) { exit_barrier(); return; }

    /* Phase 1: Compute Q -> sm.qf (FUSE_PREP: RMSNorm+RoPE directly from q_in in registers, 0 global Q writes!) */
    const float mul = a.scale * 1.44269504089f;
    if constexpr (FUSE_PREP) {
        float qy[8];
        q4_qsa_wave_rmsnorm_rope8(a.q_in + ((size_t)r * (size_t)a.heads + (size_t)wave) * 512u,
            a.q_norm, p, a.neg_log2_theta_over_32, a.eps, lane, qy);
        const uint32_t pk0 = vreg_pk_f16(bf16_to_float(float_to_bf16(qy[0])) * mul, bf16_to_float(float_to_bf16(qy[1])) * mul);
        const uint32_t pk1 = vreg_pk_f16(bf16_to_float(float_to_bf16(qy[2])) * mul, bf16_to_float(float_to_bf16(qy[3])) * mul);
        const uint32_t pk2 = vreg_pk_f16(bf16_to_float(float_to_bf16(qy[4])) * mul, bf16_to_float(float_to_bf16(qy[5])) * mul);
        const uint32_t pk3 = vreg_pk_f16(bf16_to_float(float_to_bf16(qy[6])) * mul, bf16_to_float(float_to_bf16(qy[7])) * mul);
        const int t = lane >> 1;
        const int hb = lane & 1;
        sm.qf[t][0][hb * 16 + wave] = pk0;
        sm.qf[t][1][hb * 16 + wave] = pk1;
        sm.qf[t][2][hb * 16 + wave] = pk2;
        sm.qf[t][3][hb * 16 + wave] = pk3;
        if (wave == 7) {
#pragma unroll
            for (int c2 = 8; c2 < 16; ++c2) {
                sm.qf[t][0][hb * 16 + c2] = pk0;
                sm.qf[t][1][hb * 16 + c2] = pk1;
                sm.qf[t][2][hb * 16 + c2] = pk2;
                sm.qf[t][3][hb * 16 + c2] = pk3;
            }
        }
        /* Wait until all M rows have finished writing K/V before reading K/V cache! */
        if (tid == 0) {
            while (__scoped_atomic_load_n(&a.flags[256], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < (unsigned int)a.M)
                __builtin_amdgcn_s_sleep(1);
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    } else {
        const float *qp = a.q_f32 + (static_cast<long long>(r) * a.heads + g * kGqa + min(c, kGqa - 1)) * kDim;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int t = wave * 2 + k;
            const float4 lo4 = *reinterpret_cast<const float4 *>(qp + 16 * t + 8 * h);
            const float4 hi4 = *reinterpret_cast<const float4 *>(qp + 16 * t + 8 * h + 4);
            sm.qf[t][0][lane] = vreg_pk_f16(lo4.x * mul, lo4.y * mul);
            sm.qf[t][1][lane] = vreg_pk_f16(lo4.z * mul, lo4.w * mul);
            sm.qf[t][2][lane] = vreg_pk_f16(hi4.x * mul, hi4.y * mul);
            sm.qf[t][3][lane] = vreg_pk_f16(hi4.z * mul, hi4.w * mul);
        }
        __syncthreads();
    }

    /* Phase 2: Tile-aligned sub-split across eff_parts * 8 waves */
    const int total_sub = eff_parts * kW;
    const int sub = part * kW + wave;
    const int t_lo = static_cast<int>(static_cast<long long>(sub) * n_tiles / total_sub);
    const int t_hi = static_cast<int>(static_cast<long long>(sub + 1) * n_tiles / total_sub);
    const int lo = t_lo << 4;
    const int hi = min(n, t_hi << 4);
    const bool listed = (!FUSE_PREP) && (a.ids != nullptr && a.sparse != nullptr && a.sparse[r] != 0);

    vreg_v8f acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = vreg_v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -INFINITY, lrow = 0.f;

    if (lo < hi) {
        const long long head_base = static_cast<long long>(g) * a.cap * kDim;
        const uint16_t *k16 = a.meta->qsa_k[sb] + a.kv_l;
        const uint16_t *v16 = a.meta->qsa_v[sb] + a.kv_l;
        m_ref = -3.0e38f;
        float off = 3.0e38f, l_i = 0.f;
        typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

        for (int t0 = lo; t0 < hi; t0 += 16) {
            const int tn = min(16, hi - t0);
            const int jk = min(c, tn - 1);
            const long long tok_k = listed ? a.ids[r * a.id_stride + t0 + jk] : (t0 + jk);
            const uint16_t *k_row = k16 + head_base + tok_k * kDim;

            const int j0 = min(vj, tn - 1), j1 = min(8 + vj, tn - 1);
            const long long tok0 = listed ? a.ids[r * a.id_stride + t0 + j0] : (t0 + j0);
            const long long tok1 = listed ? a.ids[r * a.id_stride + t0 + j1] : (t0 + j1);
            const uint16_t *vp0 = v16 + head_base + tok0 * kDim + vg * 8;
            const uint16_t *vp1 = v16 + head_base + tok1 * kDim + vg * 8;

            uint4 v0 = vreg_load_tr_b128(vp0);
            uint4 v1 = vreg_load_tr_b128(vp1);

            vreg_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kg = 0; kg < kNks; kg += 2) {
                vreg_v8hf kb[2], qv[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const u32x4 r4 = __builtin_nontemporal_load(
                        (const __attribute__((address_space(1))) u32x4 *)(k_row + 16 * (kg + j) + 8 * h));
                    kb[j] = vreg_mk(make_uint2(vreg_from_cache<2>(r4[0]), vreg_from_cache<2>(r4[1])),
                                    make_uint2(vreg_from_cache<2>(r4[2]), vreg_from_cache<2>(r4[3])));
                    const int kt = kg + j;
                    qv[j] = vreg_mk(make_uint2(sm.qf[kt][0][lane], sm.qf[kt][1][lane]),
                                    make_uint2(sm.qf[kt][2][lane], sm.qf[kt][3][lane]));
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < 2; ++j) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kb[j], qv[j], s);
            }

            float sc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = (8 * h + e < tn) ? s[e] : -INFINITY;
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
                const float rmax = fmaxf(smax, vreg_swap16(smax));
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = vreg_ex2(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off = -mnew;
            }

            uint32_t pw[4];
            const vreg_v2hf one = {static_cast<__fp16>(1.0f), static_cast<__fp16>(1.0f)};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                pw[e] = vreg_pk_f16(vreg_ex2(sc[2 * e] + off), vreg_ex2(sc[2 * e + 1] + off));
                l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(vreg_v2hf, pw[e]), one, l_i, false);
            }
            const vreg_v8hf p16 = vreg_mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

#pragma unroll
            for (int dg = 0; dg < kDim / 32; ++dg) {
                uint4 nv0, nv1;
                if (dg + 1 < kDim / 32) {
                    nv0 = vreg_load_tr_b128(vp0 + (dg + 1) * 32);
                    nv1 = vreg_load_tr_b128(vp1 + (dg + 1) * 32);
                }
                const uint2 s_lo = vreg_swap16_u2(h == 0 ? make_uint2(v1.x, v1.y) : make_uint2(v0.x, v0.y));
                const uint2 s_hi = vreg_swap16_u2(h == 0 ? make_uint2(v1.z, v1.w) : make_uint2(v0.z, v0.w));
                const uint2 a0 = (h == 0) ? make_uint2(v0.x, v0.y) : s_lo;
                const uint2 a1 = (h == 0) ? make_uint2(v0.z, v0.w) : s_hi;
                const uint2 b0 = (h == 0) ? s_lo : make_uint2(v1.x, v1.y);
                const uint2 b1 = (h == 0) ? s_hi : make_uint2(v1.z, v1.w);
                const vreg_v8hf vb0 = vreg_mk(make_uint2(vreg_from_cache<2>(a0.x), vreg_from_cache<2>(a0.y)),
                                              make_uint2(vreg_from_cache<2>(a1.x), vreg_from_cache<2>(a1.y)));
                const vreg_v8hf vb1 = vreg_mk(make_uint2(vreg_from_cache<2>(b0.x), vreg_from_cache<2>(b0.y)),
                                              make_uint2(vreg_from_cache<2>(b1.x), vreg_from_cache<2>(b1.y)));
                __builtin_amdgcn_sched_barrier(0);
                acc[2 * dg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb0, p16, acc[2 * dg]);
                acc[2 * dg + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb1, p16, acc[2 * dg + 1]);
                if (dg + 1 < kDim / 32) { v0 = nv0; v1 = nv1; }
            }
        }
        lrow = l_i + vreg_swap16_fi(l_i);
    }

    /* Phase 3: 4-pass 16 KiB LDS in-WG reduction (+ direct gated epilogue & per-32 int8 prequant if eff_parts==1) */
    if (c < kGqa && h == 0) {
        sm_m[wave][c] = m_ref;
        sm_l[wave][c] = lrow;
    }
    __syncthreads();

    const int hl = wave;
    float top = -INFINITY;
    float mw[kW], lw[kW];
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        mw[w] = sm_m[w][hl];
        lw[w] = sm_l[w][hl];
        top = fmaxf(top, mw[w]);
    }
    float ww[kW], lsum = 0.f;
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        ww[w] = (mw[w] > -3.0e38f) ? vreg_ex2(mw[w] - top) : 0.f;
        lsum += lw[w] * ww[w];
    }
    const long long row_head = static_cast<long long>(r) * a.heads + g * kGqa + hl;
    if (eff_parts > 1 && lane == 0) {
        const long long out = row_head * a.parts + part;
        *reinterpret_cast<float2 *>(a.parts_ms + out * 2) = make_float2(top, lsum);
    }
    const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
    const uint16_t *qg16 = a.q_in;
    uint16_t *out16 = static_cast<uint16_t *>(a.out);
    const bool do_pq = (a.attn_xq != nullptr && r < 16);

#pragma unroll
    for (int p0 = 0; p0 < kNks; p0 += kPassDt) {
        if (c < kGqa) {
#pragma unroll
            for (int dt = 0; dt < kPassDt; ++dt) {
                *reinterpret_cast<vreg_v8f *>(&sm.o[wave][c][dt * 16 + 8 * h]) = acc[p0 + dt];
            }
        }
        __syncthreads();
        const int dbase = lane * 2;
        float2 sum = make_float2(0.f, 0.f);
#pragma unroll 1
        for (int w = 0; w < kW; ++w) {
            const float2 v = *reinterpret_cast<const float2 *>(&sm.o[w][hl][dbase]);
            sum.x += v.x * ww[w];
            sum.y += v.y * ww[w];
        }
        const int col = p0 * 16 + dbase;
        if (eff_parts == 1) {
            const uint32_t gw = *reinterpret_cast<const uint32_t *>(qg16 + row_head * 512 + 256 + col);
            const float y0 = (sum.x * inv_l) * sigmoid(bf16_to_float((uint16_t)(gw & 0xFFFFu)));
            const float y1 = (sum.y * inv_l) * sigmoid(bf16_to_float((uint16_t)(gw >> 16u)));
            *reinterpret_cast<uint32_t *>(out16 + row_head * kDim + col) =
                (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u);
            if (do_pq) {
                float amax = fmaxf(fabsf(y0), fabsf(y1));
                amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                const uint32_t q0 = (uint32_t)(__float2int_rn(fminf(fmaxf(y0 * inv, -127.0f), 127.0f)) & 0xFF);
                const uint32_t q1 = (uint32_t)(__float2int_rn(fminf(fmaxf(y1 * inv, -127.0f), 127.0f)) & 0xFF);
                *reinterpret_cast<uint16_t *>(a.attn_xq + row_head * kDim + col) = (uint16_t)(q0 | (q1 << 8u));
                if (lane == 0) {
                    const int bg = (g * kGqa + hl) * 4 + (p0 >> 2);
                    a.attn_xsc[(size_t)bg * 16u + (size_t)r] = amax * (1.0f / 127.0f);
                }
            }
        } else {
            const long long out = row_head * a.parts + part;
            *reinterpret_cast<float2 *>(a.parts_o + out * kDim + col) = sum;
        }
        if (p0 + kPassDt < kNks) __syncthreads();
    }
    if (eff_parts == 1) { exit_barrier(); return; }

    /* Phase 4: Last-Split merge across 0..eff_parts-1 + gated epilogue + per-32 int8 prequant */
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const int fidx = r * a.kv_heads + g;
        const unsigned int prev =
            __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last_s = (static_cast<int>(prev) == eff_parts - 1) ? 1 : 0;
        if (is_last_s) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last_s) { exit_barrier(); return; }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const int d0 = lane * 8;
    const long long at = row_head * a.parts;
    const float2 ml = lane < eff_parts ? *reinterpret_cast<const float2 *>(a.parts_ms + (at + lane) * 2)
                                       : make_float2(-INFINITY, 0.f);
    float mtop = ml.x;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) mtop = fmaxf(mtop, __shfl_xor(mtop, mask, 32));
    const bool active = (lane < eff_parts) && (ml.x > -3.0e38f);
    const float wp = active ? vreg_ex2(ml.x - mtop) : 0.f;
    const float lp = active ? ml.y * wp : 0.f;
    uint32_t am = __builtin_amdgcn_ballot_w32(active);
    float total = 0.f;
    float oacc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (am != 0u) {
        int bit = __ffs(am) - 1;
        am &= am - 1u;
        float w = __shfl(wp, bit, 32);
        total += __shfl(lp, bit, 32);
        const float *op = a.parts_o + (at + bit) * kDim + d0;
        float4 v0 = *reinterpret_cast<const float4 *>(op);
        float4 v1 = *reinterpret_cast<const float4 *>(op + 4);
        while (am != 0u) {
            const int nbit = __ffs(am) - 1;
            am &= am - 1u;
            const float nw = __shfl(wp, nbit, 32);
            total += __shfl(lp, nbit, 32);
            const float *nop = a.parts_o + (at + nbit) * kDim + d0;
            const float4 nv0 = *reinterpret_cast<const float4 *>(nop);
            const float4 nv1 = *reinterpret_cast<const float4 *>(nop + 4);
            oacc[0] += v0.x * w; oacc[1] += v0.y * w; oacc[2] += v0.z * w; oacc[3] += v0.w * w;
            oacc[4] += v1.x * w; oacc[5] += v1.y * w; oacc[6] += v1.z * w; oacc[7] += v1.w * w;
            w = nw; v0 = nv0; v1 = nv1;
        }
        oacc[0] += v0.x * w; oacc[1] += v0.y * w; oacc[2] += v0.z * w; oacc[3] += v0.w * w;
        oacc[4] += v1.x * w; oacc[5] += v1.y * w; oacc[6] += v1.z * w; oacc[7] += v1.w * w;
    }

    const uint4 gv4 = *reinterpret_cast<const uint4 *>(qg16 + row_head * 512 + 256 + d0);
    const uint32_t gw[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    const float inv_t = (total > 0.f) ? (1.f / total) : 0.f;
    float yf[8];
    uint32_t ow[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float y0 = (oacc[2 * k + 0] * inv_t) * sigmoid(bf16_to_float((uint16_t)(gw[k] & 0xFFFFu)));
        const float y1 = (oacc[2 * k + 1] * inv_t) * sigmoid(bf16_to_float((uint16_t)(gw[k] >> 16u)));
        yf[2 * k + 0] = y0; yf[2 * k + 1] = y1;
        ow[k] = (uint32_t)float_to_bf16(y0) | ((uint32_t)float_to_bf16(y1) << 16u);
    }
    *reinterpret_cast<uint4 *>(out16 + row_head * kDim + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    if (do_pq) {
        float amax = fmaxf(fmaxf(fmaxf(fabsf(yf[0]), fabsf(yf[1])), fmaxf(fabsf(yf[2]), fabsf(yf[3]))),
                           fmaxf(fmaxf(fabsf(yf[4]), fabsf(yf[5])), fmaxf(fabsf(yf[6]), fabsf(yf[7]))));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        *reinterpret_cast<uint2 *>(a.attn_xq + row_head * kDim + d0) = make_uint2(
            q4_qsa_pack_i8x4(yf[0], yf[1], yf[2], yf[3], inv),
            q4_qsa_pack_i8x4(yf[4], yf[5], yf[6], yf[7], inv));
        if ((lane & 7) == 0) {
            const int bg = (g * kGqa + hl) * 4 + (lane >> 3);
            a.attn_xsc[(size_t)bg * 16u + (size_t)r] = amax * (1.0f / 127.0f);
        }
    }
    exit_barrier();
}

#endif

extern "C" __global__ void __launch_bounds__(256)
q4_tp2_qsa_prep_vreg1_fused_k(const Q4Tp2QsaFusedArgs a) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    q4_tp2_qsa_vreg1_body<true>(a);
#else
    (void)a; __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
q4_tp2_qsa_vreg1_gate_pq_k(const Q4Tp2QsaFusedArgs a) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    q4_tp2_qsa_vreg1_body<false>(a);
#else
    (void)a; __builtin_trap();
#endif
}

#endif /* Q4_TP2_QSA_VREG1_FUSED_HPP */
