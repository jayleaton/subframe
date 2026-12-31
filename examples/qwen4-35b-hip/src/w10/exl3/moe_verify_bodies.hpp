/*
 * moe_verify_bodies.hpp — Low-VGPR GFX12 MoE verify kernel bodies (TP=1 I=512 & I=256):
 *   1. gateup_sk_split_body<K2_R, K2_S>: SK>=1 split gate/up (6.25 KiB LDS, ~56 VGPRs, full occupancy).
 *   2. down_verify_body_v2<K2_R, K2_S>: WN=8, WK=1, NT=1 chunked-K (256-K chunks, 10.25 KiB LDS, 0 spills).
 */
#pragma once

#include "exl3/moe_verify_compact.hpp"

namespace tf_exl3 {

__device__ __forceinline__ int pick_gu_kchunk(int sub, int k_slice) {
    int kc = (sub <= 2) ? 2048 : ((sub <= 4) ? 1024 : ((sub <= 8) ? 512 : 256));
    if (kc > k_slice) kc = k_slice;
    return kc;
}

__device__ __forceinline__ int pick_gu_kchunk_f1(int sub, int k_slice) {
    int kc = (sub <= 1) ? 2048 : ((sub <= 2) ? 1024 : ((sub <= 4) ? 512 : ((sub <= 8) ? 256 : 128)));
    if (kc > k_slice) kc = k_slice;
    return kc;
}

#if TF_DEVICE_WMMA_GFX12

template <int K2_R, int K2_S, bool F1_LDS = false, typename EmitFn>
__device__ __forceinline__ void gu_exec_mat(
    const GateUpVerifyArgs &a, const WorkItem &it, int my_row, int nb, int k_start, int k_slice,
    const uint32_t *T, const __half *suh_base,
    _Float16 *xs, float (*red)[128], uint32_t *ws_w, int wave, int lane, EmitFn &&emit_row
) {
    const int kt0 = k_start >> 4;
    const int n_kt = k_slice >> 4;
    const int kc = F1_LDS ? pick_gu_kchunk_f1(it.sub, k_slice) : pick_gu_kchunk(it.sub, k_slice);
    const int ldx = kc + 8;
    const int chunk_kt = kc >> 4;
    auto stage = [&](int c0) {
        stage_x_rot_f16(a.x, a.x_kind, suh_base, xs, my_row, it.sub, a.K, k_start + (c0 << 4), kc, ldx, wave, lane);
    };
    tf::exl3::f32x8 acc;
    if (it.is_shared) {
        acc = run_wmma_chunked<K2_S>(T, a.N, nb, wave, lane, kt0, n_kt, chunk_kt, xs, ldx, ws_w, it.sub, stage);
    } else {
        acc = run_wmma_chunked<K2_R>(T, a.N, nb, wave, lane, kt0, n_kt, chunk_kt, xs, ldx, ws_w, it.sub, stage);
    }

    const int m = lane & 15, h = lane >> 4;
    if (it.sub == 1) {
        lds_barrier();
        if (h == 0) red[0][wave * 16 + m] = acc[0];
        lds_barrier();
        if (wave == 0) {
            const float4 u0 = *reinterpret_cast<const float4 *>(&red[0][4 * lane]);
            float v[4] = { u0.x, u0.y, u0.z, u0.w };
            emit_row(0, v);
        }
        return;
    }
    const int n_hp = (it.sub + 7) >> 3;
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        if (hp < n_hp) {
            lds_barrier();
            if (h == hp) {
                const int c = wave * 16 + m;
#pragma unroll
                for (int i = 0; i < 8; ++i) red[i][c] = acc[i];
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < it.sub) {
                const float4 u0 = *reinterpret_cast<const float4 *>(&red[wave][4 * lane]);
                float v[4] = { u0.x, u0.y, u0.z, u0.w };
                emit_row(r, v);
            }
        }
    }
}

template <int K2_R, int K2_S>
__device__ __forceinline__ void gateup_sk_split_body(const GateUpVerifyArgs &a) {
    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.work_meta[0]) return;
    const WorkItem it = unpack_work_item(a.work_items[y]);
    const int nb = static_cast<int>(blockIdx.x);
    const int bz = static_cast<int>(blockIdx.z);
    const int mat = (bz >= a.SK) ? 1 : 0;
    const int split = mat ? (bz - a.SK) : bz;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = nb * 128 + 4 * lane;
    const int my_p = item_load_p(it, a.members, a.slots, a.top_k, lane);
    const int my_row = (my_p >= 0) ? (my_p / a.slots) : 0;
    const int k_slice = a.K / a.SK;
    const int k_start = split * k_slice;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * 264];
        __attribute__((aligned(16))) float red[8][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][64];

    const uint32_t *T = reinterpret_cast<const uint32_t *>((mat ? a.tp_u : a.tp_g)[it.e]);
    const __half *suh = (mat ? a.suh_u : a.suh_g) + (long long)it.e * a.K;

    gu_exec_mat<K2_R, K2_S>(
        a, it, my_row, nb, k_start, k_slice, T, suh, sm.xs, sm.red, ws[wave], wave, lane,
        [&](int r, float (&v)[4]) {
            const int pm = __shfl(my_p, r, 32);
            const long long dst = ((long long)(mat * a.SK + split) * a.P + pm) * a.N + col;
            *reinterpret_cast<float4 *>(a.z_gu + dst) = make_float4(v[0], v[1], v[2], v[3]);
        });

    if (a.xd == nullptr || a.flags == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    __shared__ int is_last;
    const int fidx = y * (a.N >> 7) + nb;
    if (threadIdx.x == 0) {
        const unsigned int prev =
            __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last = (static_cast<int>(prev) == 2 * a.SK - 1) ? 1 : 0;
        if (is_last) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (!is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const long long eo = (long long)it.e * a.N + col;
    float sg[4], su[4], sd[4];
    load4_h(a.svh_g, eo, sg);
    load4_h(a.svh_u, eo, su);
    load4_h(a.suh_d, eo, sd);
    for (int r = wave; r < it.sub; r += 8) {
        const int pm = __shfl(my_p, r, 32);
        float gv[4] = { 0.f, 0.f, 0.f, 0.f }, uv[4] = { 0.f, 0.f, 0.f, 0.f };
        for (int s = 0; s < a.SK; ++s) {
            const float4 g4 = *gl(reinterpret_cast<const float4 *>(a.z_gu + ((long long)s * a.P + pm) * a.N + col));
            const float4 u4 = *gl(reinterpret_cast<const float4 *>(a.z_gu + ((long long)(a.SK + s) * a.P + pm) * a.N + col));
            gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
            uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
        }
        fwht128(gv, lane);
        fwht128(uv, lane);
        float v[4], out[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g = gv[j] * kHadScale * sg[j], uu = uv[j] * kHadScale * su[j];
            if (a.limit > 0.f) {
                g = (g < a.limit || g != g) ? g : a.limit;
                if (uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
            }
            const float act = __half2float(__float2half_rn((g * __builtin_amdgcn_rcpf(1.f + __expf(-g))) * uu));
            v[j] = act * sd[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(a.xd, (long long)pm * a.N + col, out);
    }
}

/* Single-WG fused SK=1 gate + up + FWHT + SiLU + FWHT -> xd (zero z_gu HBM, zero flags atomics). */
template <int K2_R, int K2_S>
__device__ __forceinline__ void gateup_fused_sk1_body(const GateUpVerifyArgs &a) {
    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.work_meta[0]) return;
    const WorkItem it = unpack_work_item(a.work_items[y]);
    const int nb = static_cast<int>(blockIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = nb * 128 + 4 * lane;
    const int my_p = item_load_p(it, a.members, a.slots, a.top_k, lane);
    const int my_row = (my_p >= 0) ? (my_p / a.slots) : 0;
    const long long eo = (long long)it.e * a.N + col;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * 136];
        __attribute__((aligned(16))) float red[8][128];
    } sm;
    __shared__ __attribute__((aligned(16))) float g_hold[16][128];
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][64];

    gu_exec_mat<K2_R, K2_S, true>(
        a, it, my_row, nb, 0, a.K,
        reinterpret_cast<const uint32_t *>(a.tp_g[it.e]), a.suh_g + (long long)it.e * a.K,
        sm.xs, sm.red, ws[wave], wave, lane,
        [&](int r, float (&v)[4]) {
            fwht128(v, lane);
            float sg[4];
            load4_h(a.svh_g, eo, sg);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = v[j] * kHadScale * sg[j];
                if (a.limit > 0.f) g = (g < a.limit || g != g) ? g : a.limit;
                v[j] = g * __builtin_amdgcn_rcpf(1.f + __expf(-g));
            }
            *reinterpret_cast<float4 *>(&g_hold[r][4 * lane]) = make_float4(v[0], v[1], v[2], v[3]);
        });

    lds_barrier();

    gu_exec_mat<K2_R, K2_S, true>(
        a, it, my_row, nb, 0, a.K,
        reinterpret_cast<const uint32_t *>(a.tp_u[it.e]), a.suh_u + (long long)it.e * a.K,
        sm.xs, sm.red, ws[wave], wave, lane,
        [&](int r, float (&v)[4]) {
            fwht128(v, lane);
            float su[4], sd[4];
            load4_h(a.svh_u, eo, su);
            load4_h(a.suh_d, eo, sd);
            const float4 gs4 = *reinterpret_cast<const float4 *>(&g_hold[r][4 * lane]);
            const float gs[4] = { gs4.x, gs4.y, gs4.z, gs4.w };
            float out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float uu = v[j] * kHadScale * su[j];
                if (a.limit > 0.f && uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
                const float act = __half2float(__float2half_rn(gs[j] * uu));
                v[j] = act * sd[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
            const int pm = __shfl(my_p, r, 32);
            store4_h(a.xd, (long long)pm * a.N + col, out);
        });
}

/* WN=8, WK=1, NT=1 chunked-K down verify (256-K chunks -> supports I=256 and I=512 in 10.25 KiB LDS, 0 spills). */
template <int K2_R, int K2_S>
__device__ __forceinline__ void down_verify_body_v2(const DownVerifyArgs &a) {
    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.work_meta[0]) return;
    const WorkItem it = unpack_work_item(a.work_items[y]);
    const int nb = static_cast<int>(blockIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = nb * 128 + 4 * lane;
    const int my_p = item_load_p(it, a.members, a.slots, a.top_k, lane);
    const int my_row = (my_p >= 0) ? (my_p / a.slots) : 0;
    const uint32_t *T = reinterpret_cast<const uint32_t *>(a.tp_d[it.e]);
    const __half *svh = a.svh_d + (long long)it.e * a.D + col;

    constexpr int kLdx = 264; /* 256 + 8 fp16 bank-conflict padding */
    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * kLdx];
        __attribute__((aligned(16))) float red[8][128];
        int done_rows[32];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][64];

    const int n_kt = a.I >> 4;
    const bool fit_full = (it.sub <= 8 && a.I == 512);
    const int ldx = fit_full ? 520 : kLdx;
    const int chunk_kt = fit_full ? 32 : ((a.I >= 256) ? 16 : n_kt);
    const int chunk_blks = chunk_kt >> 3;
    const int blks_sh = __ffs(chunk_blks) - 1;
    const int blks_mask = chunk_blks - 1;
    float sv[4];
    load4_h(svh, 0, sv);

    auto stage = [&](int c0) {
        const int k0 = c0 << 4;
        for (int idx = wave; idx < it.sub * chunk_blks; idx += 8) {
            const int m = idx >> blks_sh;
            const int off = (idx & blks_mask) * 128 + 4 * lane;
            const int pm = __shfl(my_p, m, 32);
            *reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(sm.xs) + (long long)m * ldx + off) =
                *gl(reinterpret_cast<const uint2 *>(a.xd + (long long)pm * a.I + k0 + off));
        }
    };
    tf::exl3::f32x8 acc;
    if (it.is_shared) {
        acc = run_wmma_chunked<K2_S>(T, a.D, nb, wave, lane, 0, n_kt, chunk_kt, sm.xs, ldx, ws[wave], it.sub, stage);
    } else {
        acc = run_wmma_chunked<K2_R>(T, a.D, nb, wave, lane, 0, n_kt, chunk_kt, sm.xs, ldx, ws[wave], it.sub, stage);
    }

    const int m = lane & 15, h = lane >> 4;
    if (it.sub == 1) {
        lds_barrier();
        if (h == 0) sm.red[0][wave * 16 + m] = acc[0];
        lds_barrier();
        if (wave == 0) {
            const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[0][4 * lane]);
            float v[4] = { u0.x, u0.y, u0.z, u0.w };
            fwht128(v, lane);
            const int pm = __shfl(my_p, 0, 32);
            const long long out_off = (long long)pm * a.D + col;
            *reinterpret_cast<float4 *>(a.y_out + out_off) = make_float4(
                v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]);
        }
    } else {
        const int n_hp = (it.sub + 7) >> 3;
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            if (hp < n_hp) {
                lds_barrier();
                if (h == hp) {
                    const int c = wave * 16 + m;
#pragma unroll
                    for (int i = 0; i < 8; ++i) sm.red[i][c] = acc[i];
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < it.sub) {
                    const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[wave][4 * lane]);
                    float v[4] = { u0.x, u0.y, u0.z, u0.w };
                    fwht128(v, lane);
                    const int pm = __shfl(my_p, r, 32);
                    const long long out_off = (long long)pm * a.D + col;
                    *reinterpret_cast<float4 *>(a.y_out + out_off) = make_float4(
                        v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                        v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]);
                }
            }
        }
    }

    if (a.out != nullptr && a.flags != nullptr) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        int &sh_done_n = sm.done_rows[16];
        if (wave == 0) {
            int done_row = -1;
            if (lane < it.sub) {
                const int row = my_row;
                const int fidx = row * (a.D >> 7) + nb;
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (static_cast<int>(prev) == a.slots - 1) {
                    __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    done_row = row;
                }
            }
            const uint64_t mask = __ballot(done_row >= 0);
            if (done_row >= 0) {
                const int pos = __popcll(mask & ((1ULL << lane) - 1ULL));
                sm.done_rows[pos] = done_row;
            }
            if (lane == 0) sh_done_n = __popcll(mask);
        }
        lds_barrier();
        const int n_done = sh_done_n;
        if (n_done > 0) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            for (int di = wave; di < n_done; di += 8) {
                const int row = sm.done_rows[di];
                float acc_y[4] = { 0.f, 0.f, 0.f, 0.f };
                for (int sl = 0; sl < a.slots; ++sl) {
                    const float w = a.comb_wts[(long long)row * a.slots + sl];
                    const float4 q = *gl(reinterpret_cast<const float4 *>(
                        a.y_out + ((long long)row * a.slots + sl) * a.D + col));
                    acc_y[0] += q.x * w; acc_y[1] += q.y * w; acc_y[2] += q.z * w; acc_y[3] += q.w * w;
                }
                store4_y(a.out, a.out_kind, (long long)row * a.D + col, acc_y);
            }
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace tf_exl3
