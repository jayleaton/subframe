/*
 * q4_tp2_moe_verify_bodies.hpp — TP=2 low-VGPR GFX12 MoE verify kernel bodies:
 *   1. gateup_sk_split_body<K2_R, K2_S>: SK>=1 split gate/up for full CU saturation (6.25 KiB LDS, 16 waves/SIMD).
 *   2. down_verify_body_v2<K2_R, K2_S>: WN=8, WK=1, NT=1 (16 K-tiles/wave, 0 WK reduction, 10.25 KiB LDS).
 */
#ifndef Q4_TP2_MOE_VERIFY_BODIES_HPP
#define Q4_TP2_MOE_VERIFY_BODIES_HPP

#include "q4_tp2_moe_verify.hpp"

namespace q4_tp2_moe {

__device__ __forceinline__ int pick_gu_kchunk(int sub, int k_slice) {
    int kc = (sub <= 1) ? 2048 : ((sub <= 2) ? 1024 : ((sub <= 4) ? 512 : ((sub <= 8) ? 256 : 128)));
    if (kc > k_slice) kc = k_slice;
    return kc;
}

#if TF_DEVICE_WMMA_GFX12

/* Execute one WN=8 (N=128, 256T) gate or up projection over `sub` rows (1..16) with 2-deep ping-pong WMMA. */
template <int K2_R, int K2_S, typename EmitFn>
__device__ __forceinline__ void gu_exec_mat_w8(
    const GateUpVerifyArgs &a, const WorkItem &it, int nb, int my_p, int k_start, int k_slice,
    const uint32_t *T, const __half *suh_base,
    _Float16 *xs, float (*red)[128], uint32_t *ws0, uint32_t *ws1,
    int wave, int lane, EmitFn &&emit_row
) {
    const int kt0 = k_start >> 4;
    const int n_kt = k_slice >> 4;
    const int kc = pick_gu_kchunk(it.sub, k_slice);
    const int ldx = kc + 8;
    const int chunk_kt = kc >> 4;
    auto stage = [&](int c0) {
        stage_x_rot_f16<8>(a.x, a.x_kind, suh_base, xs, my_p, it.sub, a.slots, a.K, k_start + (c0 << 4), kc, ldx, wave, lane);
    };
    tf::exl3::f32x8 acc;
    if (it.is_shared) {
        acc = run_wmma_chunked_pp<K2_S>(T, a.N, nb, wave, lane, kt0, n_kt, chunk_kt, xs, ldx, ws0, ws1, it.sub, stage);
    } else {
        acc = run_wmma_chunked_pp<K2_R>(T, a.N, nb, wave, lane, kt0, n_kt, chunk_kt, xs, ldx, ws0, ws1, it.sub, stage);
    }

    const int m = lane & 15, h = lane >> 4;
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

/* Execute one WN=16 (N=256, 512T) gate or up projection over `sub` rows (1..16) with 2-deep ping-pong WMMA. */
template <int K2_R, int K2_S, typename EmitFn>
__device__ __forceinline__ void gu_exec_mat_w16(
    const GateUpVerifyArgs &a, const WorkItem &it, int my_p, int k_start, int k_slice,
    const uint32_t *T, const __half *suh_base,
    _Float16 *xs, float (*red)[8][128], uint32_t *ws0, uint32_t *ws1,
    int wave, int lane, EmitFn &&emit_row
) {
    const int nb = wave >> 3;
    const int wave_l = wave & 7;
    const int kt0 = k_start >> 4;
    const int n_kt = k_slice >> 4;
    const int kc = pick_gu_kchunk(it.sub, k_slice);
    const int ldx = kc + 8;
    const int chunk_kt = kc >> 4;
    auto stage = [&](int c0) {
        stage_x_rot_f16<16>(a.x, a.x_kind, suh_base, xs, my_p, it.sub, a.slots, a.K, k_start + (c0 << 4), kc, ldx, wave, lane);
    };
    tf::exl3::f32x8 acc;
    if (it.is_shared) {
        acc = run_wmma_chunked_pp<K2_S>(T, a.N, nb, wave_l, lane, kt0, n_kt, chunk_kt, xs, ldx, ws0, ws1, it.sub, stage);
    } else {
        acc = run_wmma_chunked_pp<K2_R>(T, a.N, nb, wave_l, lane, kt0, n_kt, chunk_kt, xs, ldx, ws0, ws1, it.sub, stage);
    }

    const int m = lane & 15, h = lane >> 4;
    const int n_hp = (it.sub + 7) >> 3;
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        if (hp < n_hp) {
            lds_barrier();
            if (h == hp) {
                const int c = wave_l * 16 + m;
#pragma unroll
                for (int i = 0; i < 8; ++i) red[nb][i][c] = acc[i];
            }
            lds_barrier();
            const int r = hp * 8 + wave_l;
            if (r < it.sub) {
                const float4 u0 = *reinterpret_cast<const float4 *>(&red[nb][wave_l][4 * lane]);
                float v[4] = { u0.x, u0.y, u0.z, u0.w };
                emit_row(r, v);
            }
        }
    }
}

/* Split-K / split-mat gate/up (256T, WN=8, N=128/WG: 8.25 KiB LDS -> 4 WGs/CU = 32 waves/CU, best CU balance). */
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
    const int k_slice = a.K / a.SK;
    const int k_start = split * k_slice;

    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * 136];
        __attribute__((aligned(16))) float red[8][128];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[2][8][64];

    const uint32_t *T = reinterpret_cast<const uint32_t *>((mat ? a.tp_u : a.tp_g)[it.e]);
    const __half *suh = (mat ? a.suh_u : a.suh_g) + (long long)it.e * a.K;

    gu_exec_mat_w8<K2_R, K2_S>(
        a, it, nb, my_p, k_start, k_slice, T, suh, sm.xs, sm.red, ws[0][wave], ws[1][wave], wave, lane,
        [&](int r, float (&v)[4]) {
            const int pm = __shfl(my_p, r, 32);
            const long long dst = ((long long)(mat * a.SK + split) * a.P + pm) * a.N + col;
            *reinterpret_cast<float4 *>(a.z_gu + dst) = make_float4(v[0], v[1], v[2], v[3]);
        });

    if (a.xd == nullptr || a.flags == nullptr) return;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const int fidx = y * (a.N >> 7) + nb;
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
            const float act = (g / (1.f + expf(-g))) * uu;
            v[j] = act * sd[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) out[j] = v[j] * kHadScale;
        store4_h(a.xd, (long long)pm * a.N + col, out);
    }
}

/* Fused single-WG Gate+Up (512T, WN=16, full N=256 in 1 WG: 2x less stage_x_rot+fwht128, 29 KiB LDS -> 2 WGs/CU). */
template <int K2_R, int K2_S>
__device__ __forceinline__ void gateup_fused_sk1_body(const GateUpVerifyArgs &a) {
    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.work_meta[0]) return;
    const WorkItem it = unpack_work_item(a.work_items[y]);
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int nb = wave >> 3;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int col = nb * 128 + 4 * lane;
    const int my_p = item_load_p(it, a.members, a.slots, a.top_k, lane);
    const long long eo = (long long)it.e * a.N + col;
    const bool use_heavy = (it.is_shared && K2_S > 10);

    __shared__ union {
        struct {
            __attribute__((aligned(16))) union {
                _Float16 xs[16 * 136];
                float red[2][8][128];
            } u;
            __attribute__((aligned(16))) uint32_t ws[2][16][40];
            __attribute__((aligned(16))) float g_buf[16][256];
        } routed;
        struct {
            __attribute__((aligned(16))) union {
                _Float16 xs[16 * 136];
                float red[2][8][128];
            } u;
            __attribute__((aligned(16))) uint32_t ws[2][16][64];
        } heavy;
    } sm;

    _Float16 *xs_p = use_heavy ? sm.heavy.u.xs : sm.routed.u.xs;
    float (*red_p)[8][128] = use_heavy ? sm.heavy.u.red : sm.routed.u.red;
    uint32_t *ws0 = use_heavy ? sm.heavy.ws[0][wave] : sm.routed.ws[0][wave];
    uint32_t *ws1 = use_heavy ? sm.heavy.ws[1][wave] : sm.routed.ws[1][wave];

    const uint32_t *Tg = reinterpret_cast<const uint32_t *>(a.tp_g[it.e]);
    const __half *suh_g = a.suh_g + (long long)it.e * a.K;
    gu_exec_mat_w16<K2_R, K2_S>(
        a, it, my_p, 0, a.K, Tg, suh_g, xs_p, red_p, ws0, ws1, wave, lane,
        [&](int r, float (&v)[4]) {
            fwht128(v, lane);
            float sg[4];
            load4_h(a.svh_g, eo, sg);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float g = v[j] * kHadScale * sg[j];
                if (a.limit > 0.f) g = (g < a.limit || g != g) ? g : a.limit;
                v[j] = g;
            }
            if (use_heavy) {
                const int pm = __shfl(my_p, r, 32);
                *reinterpret_cast<float4 *>(a.z_gu + (long long)pm * a.N + col) = make_float4(v[0], v[1], v[2], v[3]);
            } else {
                *reinterpret_cast<float4 *>(&sm.routed.g_buf[r][col]) = make_float4(v[0], v[1], v[2], v[3]);
            }
        });
    lds_barrier();

    const uint32_t *Tu = reinterpret_cast<const uint32_t *>(a.tp_u[it.e]);
    const __half *suh_u = a.suh_u + (long long)it.e * a.K;
    gu_exec_mat_w16<K2_R, K2_S>(
        a, it, my_p, 0, a.K, Tu, suh_u, xs_p, red_p, ws0, ws1, wave, lane,
        [&](int r, float (&v)[4]) {
            fwht128(v, lane);
            float su[4], sd[4];
            load4_h(a.svh_u, eo, su);
            load4_h(a.suh_d, eo, sd);
            const int pm = __shfl(my_p, r, 32);
            const float4 g4 = use_heavy
                ? *gl(reinterpret_cast<const float4 *>(a.z_gu + (long long)pm * a.N + col))
                : *reinterpret_cast<const float4 *>(&sm.routed.g_buf[r][col]);
            const float gv[4] = { g4.x, g4.y, g4.z, g4.w };
            float act_v[4], out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float uu = v[j] * kHadScale * su[j];
                if (a.limit > 0.f && uu == uu) uu = fminf(fmaxf(uu, -a.limit), a.limit);
                const float g = gv[j];
                const float act = (g / (1.f + expf(-g))) * uu;
                act_v[j] = act * sd[j];
            }
            fwht128(act_v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) out[j] = act_v[j] * kHadScale;
            store4_h(a.xd, (long long)pm * a.N + col, out);
        });
}

/* WN=16 (2x128 cols/WG = 256 cols/WG), WK=1 down verify (512T, 3 WGs/CU = 48 waves/CU, 16.5 KiB LDS,
 * 2x less xd staging, 2x fewer flag/P2P atomics, exact FP32 y_out + bit-exact combine). */
template <int K2_R, int K2_S>
__device__ __forceinline__ void down_verify_body_v2(const DownVerifyArgs &a) {
    const int y = static_cast<int>(blockIdx.y);
    if (y >= a.work_meta[0]) return;
    const WorkItem it = unpack_work_item(a.work_items[y]);
    const int bx = static_cast<int>(blockIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x >> 5));
    const int half_wg = wave >> 3;
    const int wave_l = wave & 7;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int nb = bx * 2 + half_wg;
    const int col = nb * 128 + 4 * lane;
    const int my_p = item_load_p(it, a.members, a.slots, a.top_k, lane);
    const uint32_t *T = reinterpret_cast<const uint32_t *>(a.tp_d[it.e]);
    const __half *svh = a.svh_d + (long long)it.e * a.D + col;

    constexpr int kLdx = 264;
    __shared__ union {
        __attribute__((aligned(16))) _Float16 xs[16 * kLdx];
        __attribute__((aligned(16))) float red[2][8][128];
        int done_rows[32];
    } sm;
    __shared__ __attribute__((aligned(16))) uint32_t ws[2][16][64];

    const int n_kt = a.I >> 4;
    const int n_blks = a.I >> 7;

    auto stage = [&](int /*c0*/) {
        for (int idx = wave; idx < it.sub * n_blks; idx += 16) {
            const int m = idx / n_blks;
            const int off = (idx % n_blks) * 128 + 4 * lane;
            const int pm = __shfl(my_p, m, 32);
            *reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(sm.xs) + (long long)m * kLdx + off) =
                *gl(reinterpret_cast<const uint2 *>(a.xd + (long long)pm * a.I + off));
        }
    };
    tf::exl3::f32x8 acc;
    if (it.is_shared) {
        acc = run_wmma_chunked_pp<K2_S>(T, a.D, nb, wave_l, lane, 0, n_kt, n_kt, sm.xs, kLdx, ws[0][wave], ws[1][wave], it.sub, stage);
    } else {
        acc = run_wmma_chunked_pp<K2_R>(T, a.D, nb, wave_l, lane, 0, n_kt, n_kt, sm.xs, kLdx, ws[0][wave], ws[1][wave], it.sub, stage);
    }
    float sv[4];
    load4_h(svh, 0, sv);
    const int m = lane & 15, h = lane >> 4;
    const int n_hp = (it.sub + 7) >> 3;
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
        if (hp < n_hp) {
            lds_barrier();
            if (h == hp) {
                const int c = wave_l * 16 + m;
#pragma unroll
                for (int i = 0; i < 8; ++i) sm.red[half_wg][i][c] = acc[i];
            }
            lds_barrier();
            const int r = hp * 8 + wave_l;
            if (r < it.sub) {
                const float4 u0 = *reinterpret_cast<const float4 *>(&sm.red[half_wg][wave_l][4 * lane]);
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

    if (a.out != nullptr && a.flags != nullptr) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        int &sh_done_n = sm.done_rows[16];
        if (wave == 0) {
            int done_row = -1;
            if (lane < it.sub) {
                const int row = my_p / a.slots;
                const int fidx = row * (a.D >> 8) + bx;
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
            uint32_t p2p_ep = 0u;
            size_t p2p_off_f32 = 0u;
            if (a.p2p_peer_recv != nullptr) {
                const size_t p2p_slot_f32 = a.p2p_slot_u16 >> 1u;
                p2p_ep = __scoped_atomic_load_n(a.p2p_dev_epoch + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
                p2p_off_f32 = (size_t)(p2p_ep & 1u) * p2p_slot_f32 + (p2p_slot_f32 - 131072u);
            }
            if (n_done == 1) {
                const int row = sm.done_rows[0];
                lds_barrier();
                float4 p4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (wave_l < a.slots) {
                    const float w = a.comb_wts[(long long)row * a.slots + wave_l];
                    const float4 q = *gl(reinterpret_cast<const float4 *>(
                        a.y_out + ((long long)row * a.slots + wave_l) * a.D + col));
                    p4 = make_float4(
                        opaque(__fmul_rn(q.x, w)), opaque(__fmul_rn(q.y, w)),
                        opaque(__fmul_rn(q.z, w)), opaque(__fmul_rn(q.w, w)));
                }
                *reinterpret_cast<float4 *>(&sm.red[half_wg][wave_l][4 * lane]) = p4;
                lds_barrier();
                if (wave_l == 0) {
                    float acc_y[4] = { p4.x, p4.y, p4.z, p4.w };
                    const int n_par = (a.slots < 8) ? a.slots : 8;
                    for (int w = 1; w < n_par; ++w) {
                        const float4 v = *reinterpret_cast<const float4 *>(&sm.red[half_wg][w][4 * lane]);
                        acc_y[0] = __fadd_rn(acc_y[0], v.x);
                        acc_y[1] = __fadd_rn(acc_y[1], v.y);
                        acc_y[2] = __fadd_rn(acc_y[2], v.z);
                        acc_y[3] = __fadd_rn(acc_y[3], v.w);
                    }
                    for (int sl = 8; sl < a.slots; ++sl) {
                        const float w = a.comb_wts[(long long)row * a.slots + sl];
                        const float4 q = *gl(reinterpret_cast<const float4 *>(
                            a.y_out + ((long long)row * a.slots + sl) * a.D + col));
                        acc_y[0] = __fadd_rn(acc_y[0], opaque(__fmul_rn(q.x, w)));
                        acc_y[1] = __fadd_rn(acc_y[1], opaque(__fmul_rn(q.y, w)));
                        acc_y[2] = __fadd_rn(acc_y[2], opaque(__fmul_rn(q.z, w)));
                        acc_y[3] = __fadd_rn(acc_y[3], opaque(__fmul_rn(q.w, w)));
                    }
                    store4_y(a.out, a.out_kind, (long long)row * a.D + col, acc_y);
                    if (a.p2p_peer_recv != nullptr) {
                        *reinterpret_cast<float4 *>(reinterpret_cast<float *>(a.p2p_peer_recv) + p2p_off_f32 + (size_t)row * (size_t)a.D + (size_t)col) =
                            make_float4(acc_y[0], acc_y[1], acc_y[2], acc_y[3]);
                    }
                }
            } else {
                for (int di = wave_l; di < n_done; di += 8) {
                    const int row = sm.done_rows[di];
                    const float w0 = a.comb_wts[(long long)row * a.slots];
                    const float4 q0 = *gl(reinterpret_cast<const float4 *>(
                        a.y_out + ((long long)row * a.slots) * a.D + col));
                    float acc_y[4] = {
                        opaque(__fmul_rn(q0.x, w0)), opaque(__fmul_rn(q0.y, w0)),
                        opaque(__fmul_rn(q0.z, w0)), opaque(__fmul_rn(q0.w, w0))
                    };
                    for (int sl = 1; sl < a.slots; ++sl) {
                        const float w = a.comb_wts[(long long)row * a.slots + sl];
                        const float4 q = *gl(reinterpret_cast<const float4 *>(
                            a.y_out + ((long long)row * a.slots + sl) * a.D + col));
                        acc_y[0] = __fadd_rn(acc_y[0], opaque(__fmul_rn(q.x, w)));
                        acc_y[1] = __fadd_rn(acc_y[1], opaque(__fmul_rn(q.y, w)));
                        acc_y[2] = __fadd_rn(acc_y[2], opaque(__fmul_rn(q.z, w)));
                        acc_y[3] = __fadd_rn(acc_y[3], opaque(__fmul_rn(q.w, w)));
                    }
                    store4_y(a.out, a.out_kind, (long long)row * a.D + col, acc_y);
                    if (a.p2p_peer_recv != nullptr) {
                        *reinterpret_cast<float4 *>(reinterpret_cast<float *>(a.p2p_peer_recv) + p2p_off_f32 + (size_t)row * (size_t)a.D + (size_t)col) =
                            make_float4(acc_y[0], acc_y[1], acc_y[2], acc_y[3]);
                    }
                }
            }
            if (a.p2p_peer_recv != nullptr) {
                __threadfence_system();
                lds_barrier();
                if (threadIdx.x == 0) {
                    const int p2p_r = (a.d_p2p_rows != nullptr) ? (int)(*a.d_p2p_rows) : a.p2p_rows;
                    const uint32_t target = (uint32_t)(p2p_r * (a.D >> 8));
                    const uint32_t prev = __scoped_atomic_fetch_add(
                        a.p2p_block_done + 4u, (uint32_t)n_done, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                    if (prev + (uint32_t)n_done == target) {
                        __scoped_atomic_store_n(a.p2p_block_done + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        __atomic_thread_fence(__ATOMIC_RELEASE);
                        __atomic_store_n(a.p2p_peer_flag + 64u, p2p_ep, __ATOMIC_RELEASE);
                    }
                }
            }
        }
    }
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* namespace q4_tp2_moe */

#endif /* Q4_TP2_MOE_VERIFY_BODIES_HPP */
