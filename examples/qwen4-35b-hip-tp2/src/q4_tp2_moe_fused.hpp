/*
 * q4_tp2_moe_fused.hpp — Single-launch persistent work-stealing fused Gate/Up + Down MoE (M <= 8).
 * Eliminates the 40x 3.72 us AQL barrier gap between moe_gu_sk and moe_dn_v2, pipelines expert DN
 * immediately as each expert completes GU (via generation-tagged dn_q), and keeps z_gu/xd/y_out L2-hot.
 */
#ifndef Q4_TP2_MOE_FUSED_HPP
#define Q4_TP2_MOE_FUSED_HPP

#include "q4_tp2_moe_verify_bodies.hpp"

namespace q4_tp2_moe {

struct FusedMoeM8Args {
    const void *x;
    const __half *suh_g, *suh_u, *svh_g, *svh_u, *suh_d, *svh_d;
    const uint64_t *tp_g, *tp_u, *tp_d;
    const int *members;
    const uint32_t *work_items;
    const int *work_meta;
    float *z_gu;
    __half *xd;
    float *y_out;
    void *out;
    const float *comb_wts;
    unsigned int *flags;
    uint16_t *p2p_peer_recv;
    uint32_t *p2p_peer_flag;
    uint32_t *p2p_dev_epoch;
    uint32_t *p2p_block_done;
    size_t    p2p_slot_u16;
    const uint32_t *d_p2p_rows;
    int P, p2p_rows;
};

#if TF_DEVICE_WMMA_GFX12

/* 256-WG x 256T persistent fused GU (SK=4, 16 tasks/expert) -> DN (16 tasks/expert, 128 cols/WG).
 * LDS = 8.4 KiB, <= 96 VGPRs -> 16 waves/SIMD = 4 WGs/CU = ALL 256 WGs resident simultaneously! */
template <int K2_R, int K2_S, int SK = 4>
__device__ __forceinline__ void moe_fused_m8_body(const FusedMoeM8Args &a) {
    const int n_items = a.work_meta[0];
    if (n_items <= 0) return;

    constexpr int kK = 2048, kN = 256, kSlots = 9, kTopK = 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int m = lane & 15, h = lane >> 4;

    /* flags layout: [0..511]=gu_nb_done, [512..767]=gu_exp_done, [768..895]=dn_row_done,
     * [15360..15615]=dn_q, [15616..15620]=ctrl(gu_cur, dn_cur, q_alloc, wg_done, gen).
     * Keep xs, red, and done_rows in disjoint LDS buffers (total 12.4 KiB < 16 KiB -> 4 WGs/CU = all 256 WGs resident). */
    constexpr int kLdx = 264;
    __shared__ __attribute__((aligned(16))) _Float16 sm_xs[8 * kLdx];
    __shared__ __attribute__((aligned(16))) float sm_red[8][128];
    __shared__ __attribute__((aligned(16))) int sm_done_rows[32];
    __shared__ __attribute__((aligned(16))) uint32_t ws[2][8][64];
    __shared__ __attribute__((aligned(16))) FusedMoeM8Args sh_a;
    __shared__ uint32_t sh_gen;
    __shared__ int sh_task;
    __shared__ int sh_flag;

    if (tid < static_cast<int>(sizeof(FusedMoeM8Args) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t *>(&sh_a)[tid] = reinterpret_cast<const uint32_t *>(&a)[tid];
    }
    if (tid == 0) {
        sh_gen = __scoped_atomic_load_n(&a.flags[15620], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
    }
    lds_barrier();
    const uint32_t gen = sh_gen;
    auto uptr = [](auto *p) {
        const uintptr_t u = reinterpret_cast<uintptr_t>(p);
        const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
        const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
        return reinterpret_cast<decltype(p)>((static_cast<uintptr_t>(hi) << 32) | lo);
    };
    auto ui32 = [](int v) { return __builtin_amdgcn_readfirstlane(v); };
    unsigned int *const g_flags = uptr(sh_a.flags);
    const uint32_t *const g_work_items = uptr(sh_a.work_items);
    const int *const g_members = uptr(sh_a.members);
    const int g_P = ui32(sh_a.P);

    /* ==================== PHASE 1: Persistent Work-Stealing Gate/Up (SK splits x 2 mats x 2 nb) ==================== */
    constexpr int kGuPerExp = 4 * SK;
    constexpr int kKSlice = kK / SK;
    constexpr int kNKtGu = kKSlice >> 4;
    const int n_gu = n_items * kGuPerExp;

    while (true) {
        if (tid == 0) sh_task = static_cast<int>(__scoped_atomic_fetch_add(&g_flags[15616], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
        lds_barrier();
        const int t = sh_task;
        if (t >= n_gu) break;

        const int y = t / kGuPerExp;
        const int rem = t - y * kGuPerExp;
        const int nb = rem & 1;
        const int mat = (rem >> 1) & 1;
        const int split = rem >> 2;

        const WorkItem it = unpack_work_item(g_work_items[y]);
        const int my_p = item_load_p(it, g_members, kSlots, kTopK, lane);
        const int col = nb * 128 + 4 * lane;
        const int k_start = split * kKSlice;
        const int kt0 = k_start >> 4;
        const int kc = pick_gu_kchunk(it.sub, kKSlice);
        const int ldx = kc + 8;
        const int chunk_kt = kc >> 4;
        const uint32_t *T = reinterpret_cast<const uint32_t *>(uptr(mat ? sh_a.tp_u : sh_a.tp_g)[it.e]);
        const __half *suh = uptr(mat ? sh_a.suh_u : sh_a.suh_g) + (long long)it.e * kK;
        const void *p_x = uptr(sh_a.x);

        auto stage_gu = [&](int c0) {
            stage_x_rot_f16<8>(p_x, 2, suh, sm_xs, my_p, it.sub, kSlots, kK, k_start + (c0 << 4), kc, ldx, wave, lane);
        };
        tf::exl3::f32x8 acc;
        if (it.is_shared) {
            acc = run_wmma_chunked_pp<K2_S>(T, kN, nb, wave, lane, kt0, kNKtGu, chunk_kt, sm_xs, ldx, ws[0][wave], ws[1][wave], it.sub, stage_gu);
        } else {
            acc = run_wmma_chunked_pp<K2_R>(T, kN, nb, wave, lane, kt0, kNKtGu, chunk_kt, sm_xs, ldx, ws[0][wave], ws[1][wave], it.sub, stage_gu);
        }

        lds_barrier();
        if (h == 0) {
            const int c = wave * 16 + m;
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_red[i][c] = acc[i];
        }
        lds_barrier();
        float *p_zgu = uptr(sh_a.z_gu);
        if (wave < it.sub) {
            const float4 u0 = *reinterpret_cast<const float4 *>(&sm_red[wave][4 * lane]);
            const int pm = __shfl(my_p, wave, 32);
            const long long dst = ((long long)(mat * SK + split) * g_P + pm) * kN + col;
            *reinterpret_cast<float4 *>(p_zgu + dst) = u0;
        }

        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        if (tid == 0) {
            const int fidx = y * 2 + nb;
            const unsigned int prev = __scoped_atomic_fetch_add(&g_flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            sh_flag = (static_cast<int>(prev) == 2 * SK - 1) ? 1 : 0;
            if (sh_flag) __scoped_atomic_store_n(&g_flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (sh_flag) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            if (wave < it.sub) {
                const long long eo = (long long)it.e * kN + col;
                const int pm = __shfl(my_p, wave, 32);
                float gv[4] = { 0.f, 0.f, 0.f, 0.f }, uv[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll 1
                for (int s = 0; s < SK; ++s) {
                    const float4 g4 = *gl(reinterpret_cast<const float4 *>(p_zgu + ((long long)s * g_P + pm) * kN + col));
                    const float4 u4 = *gl(reinterpret_cast<const float4 *>(p_zgu + ((long long)(SK + s) * g_P + pm) * kN + col));
                    gv[0] += g4.x; gv[1] += g4.y; gv[2] += g4.z; gv[3] += g4.w;
                    uv[0] += u4.x; uv[1] += u4.y; uv[2] += u4.z; uv[3] += u4.w;
                }
                fwht128(gv, lane);
                fwht128(uv, lane);
                float sg[4], su[4], sd[4], v[4];
                load4_h(uptr(sh_a.svh_g), eo, sg);
                load4_h(uptr(sh_a.svh_u), eo, su);
                load4_h(uptr(sh_a.suh_d), eo, sd);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float g = gv[j] * kHadScale * sg[j], uu = uv[j] * kHadScale * su[j];
                    const float act = (g / (1.f + expf(-g))) * uu;
                    v[j] = act * sd[j];
                }
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= kHadScale;
                store4_h(uptr(sh_a.xd), (long long)pm * kN + col, v);
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
            if (tid == 0) {
                const unsigned int prev = __scoped_atomic_fetch_add(&g_flags[512 + y], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (prev == 1u) {
                    __scoped_atomic_store_n(&g_flags[512 + y], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    const uint32_t qpos = __scoped_atomic_fetch_add(&g_flags[15618], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(&g_flags[15360 + qpos], (gen << 9u) | (static_cast<uint32_t>(y) & 0x1ffu),
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
            }
        }
        lds_barrier();
    }

    /* ==================== PHASE 2: Persistent Work-Stealing Down (16 nb x 128 cols/WG = D=2048) ==================== */
    const int n_dn = n_items * 16;
    constexpr int kNKtDn = kN >> 4;
    constexpr int kNBlksDn = kN >> 7;

    while (true) {
        if (tid == 0) {
            const int dt = static_cast<int>(__scoped_atomic_fetch_add(&g_flags[15617], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
            sh_task = dt;
            if (dt < n_dn) {
                const int qi = dt >> 4;
                uint32_t qv;
                while (((qv = __scoped_atomic_load_n(&g_flags[15360 + qi], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)) >> 9u) != gen) {
                    __builtin_amdgcn_s_sleep(1);
                }
                sh_flag = static_cast<int>(qv & 0x1ffu);
            }
        }
        lds_barrier();
        const int dt = sh_task;
        if (dt >= n_dn) break;
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

        const int y = sh_flag;
        const int nb = dt & 15;
        const int col = nb * 128 + 4 * lane;
        const WorkItem it = unpack_work_item(g_work_items[y]);
        const int my_p = item_load_p(it, g_members, kSlots, kTopK, lane);
        const uint32_t *T = reinterpret_cast<const uint32_t *>(uptr(sh_a.tp_d)[it.e]);
        const __half *p_xd = uptr(sh_a.xd);

        auto stage_dn = [&](int /*c0*/) {
            for (int idx = wave; idx < it.sub * kNBlksDn; idx += 8) {
                const int r_i = idx >> 1;
                const int off = (idx & 1) * 128 + 4 * lane;
                const int pm = __shfl(my_p, r_i, 32);
                *reinterpret_cast<uint2 *>(reinterpret_cast<__half *>(sm_xs) + (long long)r_i * kLdx + off) =
                    *gl(reinterpret_cast<const uint2 *>(p_xd + (long long)pm * kN + off));
            }
        };
        tf::exl3::f32x8 acc;
        if (it.is_shared) {
            acc = run_wmma_chunked_pp<K2_S>(T, kK, nb, wave, lane, 0, kNKtDn, kNKtDn, sm_xs, kLdx, ws[0][wave], ws[1][wave], it.sub, stage_dn);
        } else {
            acc = run_wmma_chunked_pp<K2_R>(T, kK, nb, wave, lane, 0, kNKtDn, kNKtDn, sm_xs, kLdx, ws[0][wave], ws[1][wave], it.sub, stage_dn);
        }
        lds_barrier();
        if (h == 0) {
            const int c = wave * 16 + m;
#pragma unroll
            for (int i = 0; i < 8; ++i) sm_red[i][c] = acc[i];
        }
        lds_barrier();
        float *p_yout = uptr(sh_a.y_out);
        if (wave < it.sub) {
            const float4 u0 = *reinterpret_cast<const float4 *>(&sm_red[wave][4 * lane]);
            float v[4] = { u0.x, u0.y, u0.z, u0.w };
            fwht128(v, lane);
            float sv[4];
            load4_h(uptr(sh_a.svh_d) + (long long)it.e * kK + col, 0, sv);
            const int pm = __shfl(my_p, wave, 32);
            const long long out_off = (long long)pm * kK + col;
            *reinterpret_cast<float4 *>(p_yout + out_off) = make_float4(
                v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]);
        }

        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        int &sh_done_n = sm_done_rows[16];
        if (wave == 0) {
            int done_row = -1;
            if (lane < it.sub) {
                const int row = my_p / kSlots;
                const int fidx = 768 + row * 16 + nb;
                const unsigned int prev = __scoped_atomic_fetch_add(&g_flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                if (static_cast<int>(prev) == kSlots - 1) {
                    __scoped_atomic_store_n(&g_flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    done_row = row;
                }
            }
            const uint64_t mask = __ballot(done_row >= 0);
            if (done_row >= 0) {
                const int pos = __popcll(mask & ((1ULL << lane) - 1ULL));
                sm_done_rows[pos] = done_row;
            }
            if (lane == 0) sh_done_n = __popcll(mask);
        }
        lds_barrier();
        const int n_done = sh_done_n;
        if (n_done > 0) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            uint16_t *p_peer = uptr(sh_a.p2p_peer_recv);
            const float *p_cw = uptr(sh_a.comb_wts);
            void *p_out = uptr(sh_a.out);
            uint32_t p2p_ep = 0u;
            size_t p2p_off_f32 = 0u;
            if (p_peer != nullptr) {
                const size_t p2p_slot_f32 = sh_a.p2p_slot_u16 >> 1u;
                p2p_ep = __scoped_atomic_load_n(uptr(sh_a.p2p_dev_epoch) + 40u, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u;
                p2p_off_f32 = (size_t)(p2p_ep & 1u) * p2p_slot_f32 + (p2p_slot_f32 - 131072u);
            }
            if (n_done == 1) {
                const int row = sm_done_rows[0];
                lds_barrier();
                const float w_w = p_cw[(long long)row * kSlots + wave];
                const float4 q_w = *gl(reinterpret_cast<const float4 *>(
                    p_yout + ((long long)row * kSlots + wave) * kK + col));
                const float4 p4 = make_float4(
                    opaque(__fmul_rn(q_w.x, w_w)), opaque(__fmul_rn(q_w.y, w_w)),
                    opaque(__fmul_rn(q_w.z, w_w)), opaque(__fmul_rn(q_w.w, w_w)));
                *reinterpret_cast<float4 *>(&sm_red[wave][4 * lane]) = p4;
                lds_barrier();
                if (wave == 0) {
                    float acc_y[4] = { p4.x, p4.y, p4.z, p4.w };
#pragma unroll
                    for (int w = 1; w < 8; ++w) {
                        const float4 v = *reinterpret_cast<const float4 *>(&sm_red[w][4 * lane]);
                        acc_y[0] = __fadd_rn(acc_y[0], v.x);
                        acc_y[1] = __fadd_rn(acc_y[1], v.y);
                        acc_y[2] = __fadd_rn(acc_y[2], v.z);
                        acc_y[3] = __fadd_rn(acc_y[3], v.w);
                    }
                    const float w8 = p_cw[(long long)row * kSlots + 8];
                    const float4 q8 = *gl(reinterpret_cast<const float4 *>(
                        p_yout + ((long long)row * kSlots + 8) * kK + col));
                    acc_y[0] = __fadd_rn(acc_y[0], opaque(__fmul_rn(q8.x, w8)));
                    acc_y[1] = __fadd_rn(acc_y[1], opaque(__fmul_rn(q8.y, w8)));
                    acc_y[2] = __fadd_rn(acc_y[2], opaque(__fmul_rn(q8.z, w8)));
                    acc_y[3] = __fadd_rn(acc_y[3], opaque(__fmul_rn(q8.w, w8)));
                    store4_y(p_out, 0, (long long)row * kK + col, acc_y);
                    if (p_peer != nullptr) {
                        *reinterpret_cast<float4 *>(reinterpret_cast<float *>(p_peer) + p2p_off_f32 + (size_t)row * kK + (size_t)col) =
                            make_float4(acc_y[0], acc_y[1], acc_y[2], acc_y[3]);
                    }
                }
            } else {
                for (int di = wave; di < n_done; di += 8) {
                    const int row = sm_done_rows[di];
                    const float w0 = p_cw[(long long)row * kSlots];
                    const float4 q0 = *gl(reinterpret_cast<const float4 *>(
                        p_yout + ((long long)row * kSlots) * kK + col));
                    float acc_y[4] = {
                        opaque(__fmul_rn(q0.x, w0)), opaque(__fmul_rn(q0.y, w0)),
                        opaque(__fmul_rn(q0.z, w0)), opaque(__fmul_rn(q0.w, w0))
                    };
                    for (int sl = 1; sl < kSlots; ++sl) {
                        const float w = p_cw[(long long)row * kSlots + sl];
                        const float4 q = *gl(reinterpret_cast<const float4 *>(
                            p_yout + ((long long)row * kSlots + sl) * kK + col));
                        acc_y[0] = __fadd_rn(acc_y[0], opaque(__fmul_rn(q.x, w)));
                        acc_y[1] = __fadd_rn(acc_y[1], opaque(__fmul_rn(q.y, w)));
                        acc_y[2] = __fadd_rn(acc_y[2], opaque(__fmul_rn(q.z, w)));
                        acc_y[3] = __fadd_rn(acc_y[3], opaque(__fmul_rn(q.w, w)));
                    }
                    store4_y(p_out, 0, (long long)row * kK + col, acc_y);
                    if (p_peer != nullptr) {
                        *reinterpret_cast<float4 *>(reinterpret_cast<float *>(p_peer) + p2p_off_f32 + (size_t)row * kK + (size_t)col) =
                            make_float4(acc_y[0], acc_y[1], acc_y[2], acc_y[3]);
                    }
                }
            }
            if (p_peer != nullptr) {
                __threadfence_system();
                lds_barrier();
                if (tid == 0) {
                    const uint32_t *p_pr = uptr(sh_a.d_p2p_rows);
                    const int p2p_r = (p_pr != nullptr) ? (int)(*p_pr) : ui32(sh_a.p2p_rows);
                    const uint32_t target = static_cast<uint32_t>(p2p_r * 16);
                    uint32_t *p_bd = uptr(sh_a.p2p_block_done);
                    const uint32_t prev = __scoped_atomic_fetch_add(
                        p_bd + 4u, static_cast<uint32_t>(n_done), __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
                    if (prev + static_cast<uint32_t>(n_done) == target) {
                        __scoped_atomic_store_n(p_bd + 4u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        __atomic_thread_fence(__ATOMIC_RELEASE);
                        __atomic_store_n(uptr(sh_a.p2p_peer_flag) + 64u, p2p_ep, __ATOMIC_RELEASE);
                    }
                }
            }
        }
        lds_barrier();
    }

    /* ==================== EPILOGUE: Last exiting WG self-clears cursors & advances gen ==================== */
    if (tid == 0) {
        const uint32_t prev = __scoped_atomic_fetch_add(&g_flags[15619], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        sh_flag = (prev == gridDim.x - 1u) ? 1 : 0;
    }
    lds_barrier();
    if (sh_flag) {
        const bool wrap = (gen >= 0x7FFFFFu);
        if (wrap) {
            g_flags[15360 + tid] = 0u;
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            lds_barrier();
        }
        if (tid == 0) {
            __scoped_atomic_store_n(&g_flags[15616], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&g_flags[15617], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&g_flags[15618], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&g_flags[15619], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&g_flags[15620], wrap ? 0u : gen, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
    }
}

#endif /* TF_DEVICE_WMMA_GFX12 */

} /* namespace q4_tp2_moe */

#endif /* Q4_TP2_MOE_FUSED_HPP */
