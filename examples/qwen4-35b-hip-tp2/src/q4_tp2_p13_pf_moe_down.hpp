/*
 * q4_tp2_p13_pf_moe_down.hpp — Pass-13 Non-Atomic MALL-Hot FP16/BF16 y_exp MoE Down +
 * Exact-FP32 Gather-Combine-RS Kernels for RDNA4 (gfx1201):
 *   1. `q4_tp2_p13_moe_down_yexp_256x256_k{8,10}` (512T, M > 2560): 8-barrier double-buffered
 *      XOR-swizzled 64 KiB LDS epilogue (`epi[2][2][32][128]`), 0 atomics, 100% coalesced
 *      256B FP16/BF16 stores to `y_exp[nb_loc][pairs][128]` (32 MiB/slab at M=8192).
 *   2. `q4_tp2_p13_moe_down_yexp_bm128_k{8,10}` (256T, M <= 2560): 8-barrier double-buffered
 *      16 KiB LDS epilogue (`epi[2][16][128]`, 12 waves/EU), 0 atomics, 100% coalesced 256B stores.
 *   3. `q4_tp2_p13_moe_gather_combine_rs_k` (256T): wave-per-row 8-expert burst MALL gather via
 *      `inv_pos[m*8+k]` + exact-FP32 `top_w` sum + `sg * y_shared` + coalesced INT8-g16 RS push
 *      and local FP32 NT store. Zero hipMemsetAsync, zero int32 atomics, zero overflow logs.
 * Included by q4_tp2_prefill_moe_sp.hpp.
 */
#ifndef Q4_TP2_P13_PF_MOE_DOWN_HPP
#define Q4_TP2_P13_PF_MOE_DOWN_HPP

namespace {

struct Q4Tp2P13MoeDownYexpArgs {
    const int8_t   *xd_q;
    const float    *xd_scale;
    const float    *xd_sum;
    const uint32_t *td_base;
    long long       stride_e;
    long long       stride_k;
    long long       stride_nb;
    const int      *items;
    const int      *item_count;
    const __half   *svh_d;
    uint16_t       *y_exp;
    int             K;
    int             D;
    int             pairs;
    int             nb0;
    int             item_start;
};

template <bool USE_FP16>
static __device__ __forceinline__ tf::exl3::u32x2 q4_p13_pack4_u16(
    float a0, float a1, float a2, float a3
) {
    if constexpr (USE_FP16) {
        const tf::exl3::h4 o = {
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(a0, -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(a1, -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(a2, -65504.f), 65504.f))),
            static_cast<_Float16>(__float2half_rn(fminf(fmaxf(a3, -65504.f), 65504.f))),
        };
        return __builtin_bit_cast(tf::exl3::u32x2, o);
    } else {
        auto to_bf16 = [](float x) -> uint32_t {
            uint32_t u = __float_as_uint(x);
            u += 0x7FFFu + ((u >> 16u) & 1u);
            return u >> 16u;
        };
        tf::exl3::u32x2 out;
        out[0] = to_bf16(a0) | (to_bf16(a1) << 16u);
        out[1] = to_bf16(a2) | (to_bf16(a3) << 16u);
        return out;
    }
}

template <bool USE_FP16>
static __device__ __forceinline__ void q4_p13_fma4_u16(
    tf::exl3::u32x2 raw, float w, float (&v)[4]
) {
    if constexpr (USE_FP16) {
        const float2 f01 = __half22float2(__builtin_bit_cast(__half2, raw[0]));
        const float2 f23 = __half22float2(__builtin_bit_cast(__half2, raw[1]));
        v[0] = __builtin_fmaf(w, f01.x, v[0]);
        v[1] = __builtin_fmaf(w, f01.y, v[1]);
        v[2] = __builtin_fmaf(w, f23.x, v[2]);
        v[3] = __builtin_fmaf(w, f23.y, v[3]);
    } else {
        v[0] = __builtin_fmaf(w, __uint_as_float((raw[0] & 0xFFFFu) << 16u), v[0]);
        v[1] = __builtin_fmaf(w, __uint_as_float(raw[0] & 0xFFFF0000u),      v[1]);
        v[2] = __builtin_fmaf(w, __uint_as_float((raw[1] & 0xFFFFu) << 16u), v[2]);
        v[3] = __builtin_fmaf(w, __uint_as_float(raw[1] & 0xFFFF0000u),      v[3]);
    }
}

/* 1. 256T BM=128 Non-Atomic MALL-Hot y_exp MoE Down (8-barrier 16 KiB double-buffered epilogue). */
template <int K2, bool USE_FP16>
static __device__ __forceinline__ void q4_tp2_p13_moe_down_yexp_bm128_body(
    const Q4Tp2P13MoeDownYexpArgs &a
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    const int nb_loc = static_cast<int>(blockIdx.x), nb = a.nb0 + nb_loc;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kP13MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const uint32_t *t_blk = uniform_ptr(
        a.td_base + static_cast<long long>(e) * a.stride_e + static_cast<long long>(nb) * a.stride_nb);
    constexpr int kW32Words = 16 * (4 * K2 + w4a8_moe_pad<K2>());
    union StageMem {
        struct { int8_t xs[2][kP13MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x), wave = uniform_i32(tid >> 5), lane = tid & 31;
    WmmaI8::Acc dot[kP13MoeMT];
    q4_p13_moe_mirror_kloop_bm128<WmmaI8, K2, true>(
        sm.k, a.xd_q, t_blk, a.stride_k, first, cnt, a.K, dot, tid, wave, lane);

    const int h = lane >> 4;
    const int col_swz = (wave * 16 + (lane & 15)) ^ (h << 4);
    float sv0[4];
    load4_f16(a.svh_d + static_cast<long long>(e) * a.D, nb * 128 + 4 * lane, sv0);
#pragma unroll
    for (int j = 0; j < 4; ++j) sv0[j] *= kHadScale;
    uint16_t *__restrict__ yb = a.y_exp + static_cast<size_t>(nb_loc) * static_cast<size_t>(a.pairs) * 128u;

#pragma clang loop unroll(full)
    for (int i = 0; i < kP13MoeMT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
        const int rbase = 16 * i + 8 * h;
        const int gbase = first + rbase;
        float scv[8], smv[8];
        if (rbase + 7 < cnt) {
            const f32x4 sc0 = *reinterpret_cast<const f32x4 *>(a.xd_scale + gbase);
            const f32x4 sc1 = *reinterpret_cast<const f32x4 *>(a.xd_scale + gbase + 4);
            const f32x4 sm0 = *reinterpret_cast<const f32x4 *>(a.xd_sum + gbase);
            const f32x4 sm1 = *reinterpret_cast<const f32x4 *>(a.xd_sum + gbase + 4);
            scv[0] = kW8Scale * sc0[0]; scv[1] = kW8Scale * sc0[1];
            scv[2] = kW8Scale * sc0[2]; scv[3] = kW8Scale * sc0[3];
            scv[4] = kW8Scale * sc1[0]; scv[5] = kW8Scale * sc1[1];
            scv[6] = kW8Scale * sc1[2]; scv[7] = kW8Scale * sc1[3];
            smv[0] = kW8Bias  * sm0[0]; smv[1] = kW8Bias  * sm0[1];
            smv[2] = kW8Bias  * sm0[2]; smv[3] = kW8Bias  * sm0[3];
            smv[4] = kW8Bias  * sm1[0]; smv[5] = kW8Bias  * sm1[1];
            smv[6] = kW8Bias  * sm1[2]; smv[7] = kW8Bias  * sm1[3];
        } else {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const bool ok = (rbase + r < cnt);
                scv[r] = ok ? (kW8Scale * a.xd_scale[gbase + r]) : 0.f;
                smv[r] = ok ? (kW8Bias  * a.xd_sum[gbase + r])   : 0.f;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rloc = 8 * h + r;
            sm.e.epi[eb][rloc][col_swz] = __builtin_fmaf(scv[r], static_cast<float>(dot[i][r]), smv[r]);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p;
            const int row = 16 * i + rloc;
            if (row < cnt) {
                const int col_lds = (4 * lane) ^ ((p & 1) << 4);
                const f32x4 u4 = *reinterpret_cast<const f32x4 *>(sm.e.epi[eb][rloc] + col_lds);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                const u32x2 out = q4_p13_pack4_u16<USE_FP16>(
                    v[0] * sv0[0], v[1] * sv0[1], v[2] * sv0[2], v[3] * sv0[3]);
                *reinterpret_cast<u32x2 *>(yb + static_cast<size_t>(first + row) * 128u + 4 * lane) = out;
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

__global__ void Q4_TP2_P13_BM128_12
q4_tp2_p13_moe_down_yexp_bm128_k8(const Q4Tp2P13MoeDownYexpArgs a) {
    q4_tp2_p13_moe_down_yexp_bm128_body<8, false>(a);
}
__global__ void Q4_TP2_P13_BM128_12
q4_tp2_p13_moe_down_yexp_bm128_k10(const Q4Tp2P13MoeDownYexpArgs a) {
    q4_tp2_p13_moe_down_yexp_bm128_body<10, false>(a);
}

/* 3. Exact-FP32 8-Expert Burst Gather + Shared Combine + INT8-g16 PCIe RS Push. */
template <bool USE_FP16, bool NT_LOCAL = true>
__global__ void __launch_bounds__(256) q4_tp2_p13_moe_gather_combine_rs_k(
    const uint16_t *__restrict__ y_exp,
    const int      *__restrict__ inv_pos,
    const float    *__restrict__ top_w,
    const uint16_t *__restrict__ y_shared,
    const float    *__restrict__ sh_gate,
    float          *__restrict__ local_out_f32,
    uint16_t       *__restrict__ peer_recv_base,
    uint32_t       *__restrict__ peer_flag,
    uint32_t       *__restrict__ local_flag,
    uint32_t       *__restrict__ dev_epoch,
    uint32_t       *__restrict__ dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t M, uint32_t D, uint32_t pairs,
    uint32_t nb0, uint32_t cur_nb, int is_last_slice
) {
#if TF_DEVICE_WMMA_GFX12
    using namespace tf::exl3;
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = __scoped_atomic_load_n(dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_M = (M + 1u) >> 1u;
    const uint32_t my_r0 = rank * half_M;
    const uint32_t peer_r0 = (1u - rank) * half_M;
    const size_t nb_stride = (size_t)pairs * 128u;

    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(peer_recv_base + (size_t)(ep & 1u) * slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + slot_u16);

    auto gather_row = [&](uint32_t m, float sg, const int (&pos)[8], const float (&wt)[8],
                          uint32_t nb_loc, uint32_t nb, float (&v)[4]) {
        const uint16_t *yb = y_exp + (size_t)nb_loc * nb_stride + lane * 4u;
        u32x2 raw[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            raw[k] = *reinterpret_cast<const u32x2 *>(yb + static_cast<size_t>(pos[k]) * 128u);
        }
        const uint32_t col = nb * 128u + lane * 4u;
        const u32x2 *sh_ptr = reinterpret_cast<const u32x2 *>(y_shared + (size_t)m * D + col);
        const u32x2 sh_raw = NT_LOCAL ? __builtin_nontemporal_load(sh_ptr) : *sh_ptr;
        v[0] = sg * __uint_as_float((sh_raw[0] & 0xFFFFu) << 16u);
        v[1] = sg * __uint_as_float(sh_raw[0] & 0xFFFF0000u);
        v[2] = sg * __uint_as_float((sh_raw[1] & 0xFFFFu) << 16u);
        v[3] = sg * __uint_as_float(sh_raw[1] & 0xFFFF0000u);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q4_p13_fma4_u16<USE_FP16>(raw[k], wt[k], v);
        }
    };

    auto emit_peer_r = [&](uint32_t r) {
        const uint32_t mp = peer_r0 + r;
        if (mp >= M) {
            for (uint32_t nb_loc = 0u; nb_loc < cur_nb; ++nb_loc) {
                const size_t elem_base = (size_t)r * D + (size_t)(nb0 + nb_loc) * 128u;
                if ((lane & 3u) == 0u) dst_q[(elem_base >> 4u) + (lane >> 2u)] = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0u) dst_sc[elem_base >> 7u] = make_uint4(0u, 0u, 0u, 0u);
            }
            return;
        }
        int pos[8];
        float wt[8];
        const size_t p8 = (size_t)mp * 8u;
#pragma unroll
        for (int k = 0; k < 8; ++k) { pos[k] = inv_pos[p8 + k]; wt[k] = top_w[p8 + k]; }
        const float p_sg = __builtin_amdgcn_rcpf(1.0f + __expf(-sh_gate[mp]));
        for (uint32_t nb_loc = 0u; nb_loc < cur_nb; ++nb_loc) {
            const uint32_t nb = nb0 + nb_loc;
            float v[4];
            gather_row(mp, p_sg, pos, wt, nb_loc, nb, v);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = fmaxf(am, __shfl_xor(am, 1, 32));
            am = fmaxf(am, __shfl_xor(am, 2, 32));
            const uint16_t sc_b = float_to_bf16(am * (1.0f / 127.0f) * 1.004f);
            const float sc_q = bf16_to_float(sc_b);
            const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
            const uint32_t q0 = hc_sp_pack4(v[0], v[1], v[2], v[3], inv);
            const uint32_t q1 = __shfl_down(q0, 1, 32);
            const uint32_t q2 = __shfl_down(q0, 2, 32);
            const uint32_t q3 = __shfl_down(q0, 3, 32);
            const size_t elem_base = (size_t)r * D + (size_t)nb * 128u;
            if ((lane & 3u) == 0u) dst_q[(elem_base >> 4u) + (lane >> 2u)] = make_uint4(q0, q1, q2, q3);
            const uint32_t s32 = (uint32_t)sc_b;
            const uint32_t p0 = s32 | (__shfl_down(s32, 4, 32) << 16u);
            const uint32_t p1 = __shfl_down(p0, 8, 32);
            const uint32_t p2 = __shfl_down(p0, 16, 32);
            const uint32_t p3 = __shfl_down(p1, 16, 32);
            if (lane == 0u) dst_sc[elem_base >> 7u] = make_uint4(p0, p1, p2, p3);
        }
    };
    auto emit_local_r = [&](uint32_t r) {
        const uint32_t ml = my_r0 + r;
        if (ml >= M) return;
        int pos[8];
        float wt[8];
        const size_t l8 = (size_t)ml * 8u;
#pragma unroll
        for (int k = 0; k < 8; ++k) { pos[k] = inv_pos[l8 + k]; wt[k] = top_w[l8 + k]; }
        const float l_sg = __builtin_amdgcn_rcpf(1.0f + __expf(-sh_gate[ml]));
        for (uint32_t nb_loc = 0u; nb_loc < cur_nb; ++nb_loc) {
            const uint32_t nb = nb0 + nb_loc;
            float vl[4];
            gather_row(ml, l_sg, pos, wt, nb_loc, nb, vl);
            const f32x4 out4 = {vl[0], vl[1], vl[2], vl[3]};
            f32x4 *lp = reinterpret_cast<f32x4 *>(local_out_f32 + (size_t)ml * D + nb * 128u + lane * 4u);
            if constexpr (NT_LOCAL) __builtin_nontemporal_store(out4, lp);
            else *lp = out4;
        }
    };

    for (uint32_t r = blockIdx.x * 8u + wave; r < half_M; r += gridDim.x * 8u) {
        emit_peer_r(r);
        emit_local_r(r);
    }
    if (!is_last_slice) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0u) {
        if (__scoped_atomic_fetch_add(dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
            == gridDim.x - 1u) {
            __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
            while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
#else
    (void)y_exp; (void)inv_pos; (void)top_w; (void)y_shared; (void)sh_gate;
    (void)local_out_f32; (void)peer_recv_base; (void)peer_flag; (void)local_flag;
    (void)dev_epoch; (void)dev_block_done; (void)rank; (void)slot_u16;
    (void)M; (void)D; (void)pairs; (void)nb0; (void)cur_nb; (void)is_last_slice;
    __builtin_trap();
#endif
}

} /* anonymous namespace */
#endif /* Q4_TP2_P13_PF_MOE_DOWN_HPP */
