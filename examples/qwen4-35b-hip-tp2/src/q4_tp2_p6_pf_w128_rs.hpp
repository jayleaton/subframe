/*
 * q4_tp2_p6_pf_w128_rs.hpp — Persistent 64-WG Staggered W128 INT8 Prefill GEMM +
 * Coalesced INT8-g16 BF16-scale PCIe Reduce-Scatter Push for RDNA4 (gfx1201).
 *
 * Eliminates inter-wave PCIe drain bubbles and halves GL2 system fences (128 -> 64):
 * all 64 CUs stay resident on fixed column pairs while staggered CU groups alternate
 * peer PCIe pushes and local HBM tiles continuously so PCIe stays saturated with
 * zero exposed local tail and 0 VGPR spills. Included by q4_tp2_w128_prefill_rs.hpp.
 */
#ifndef Q4_TP2_P6_PF_W128_RS_HPP
#define Q4_TP2_P6_PF_W128_RS_HPP

template <bool Aligned>
__global__ void Q4_TP2_W128_LB512 q4_tp2_w128_rs_256x256_persist_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    float *__restrict__ local_out_f32, Q4Tp2W128PrefillRs rs,
    uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][64][128]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const uint32_t ep = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(rs.dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u);

    const uint32_t bx = __builtin_amdgcn_readfirstlane(blockIdx.x);
    const uint32_t by_g = __builtin_amdgcn_readfirstlane(blockIdx.y);
    const uint32_t gy = __builtin_amdgcn_readfirstlane(gridDim.y);
    const uint32_t half_M = M >> 1u;
    const uint32_t half_y = Aligned ? (half_M >> 8u) : ((half_M + 255u) >> 8u);
    const uint32_t n_pairs = Aligned ? (half_y / gy) : ((half_y > by_g) ? ((half_y - 1u - by_g) / gy + 1u) : 0u);
    const uint32_t peer_r0 = (1u - rs.rank) * half_M;
    const uint32_t local_r0 = rs.rank * half_M;
    const uint32_t nb_m = N >> 7u, nb0 = bx * 2u;
    const bool has_nb1 = (nb0 + 1u < nb_m);
    const uint32_t nb1 = has_nb1 ? (nb0 + 1u) : nb0;
    const uint32_t n_k32 = K >> 5u;

    /* Staggered peer-early schedule:
     *   by_g < gy/2:  [P_0..P_{n-1}, L_0..L_{n-1}]
     *   by_g >= gy/2: [L_0, P_0..P_{n-1}, L_1..L_{n-1}] (for n >= 2), else [P_0, L_0].
     * Balances PCIe/HBM from step 0 AND guarantees every WG finishes with L_{n-1} after peer_flag. */
    const bool lead_local = (n_pairs >= 2u) && (by_g >= (gy >> 1u));
    const uint32_t total_steps = 2u * n_pairs;
    const uint32_t total_wgs = gridDim.x * gridDim.y;

    for (uint32_t step = 0u; step < total_steps; ++step) {
        if (step > 0u) q4_lds_barrier();
        const bool is_peer = lead_local ? (step >= 1u && step <= n_pairs) : (step < n_pairs);
        const uint32_t sub = lead_local
            ? ((step == 0u) ? 0u : (is_peer ? (step - 1u) : (step - n_pairs)))
            : (is_peer ? step : (step - n_pairs));
        const bool is_last_peer = lead_local ? (step == n_pairs) : (step + 1u == n_pairs);
        const uint32_t r_in_half = (by_g + sub * gy) * 256u;
        const uint32_t row0 = (is_peer ? peer_r0 : local_r0) + r_in_half;
        const uint32_t cnt = Aligned ? 256u : ((half_M - r_in_half < 256u) ? (half_M - r_in_half) : 256u);

        const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
        const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
        const int wm = __builtin_amdgcn_readfirstlane(wave >> 2);
        const int wn = __builtin_amdgcn_readfirstlane(wave & 3);
        const int b_nb_w = __builtin_amdgcn_readfirstlane(wn >> 1);

        q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

        {
            const int a_row = tid >> 1, a_half = tid & 1;
            const int b_nb_sel = __builtin_amdgcn_readfirstlane(tid >> 8), b_t = tid & 255;
            const uint32_t w_grp = __builtin_amdgcn_readfirstlane(
                (b_nb_sel ? nb1 : nb0) * 8u + (uint32_t)(b_t >> 5));
            const int8_t *x_tile = x_q + (size_t)row0 * K;
            const uint32_t a_row_s = Aligned ? (uint32_t)a_row : (((uint32_t)a_row < cnt) ? (uint32_t)a_row : (cnt - 1u));
            const uint32_t x_off_u32 = a_row_s * K + (uint32_t)(a_half * 16);
            const uint32_t w_lane_off = (uint32_t)(b_t & 31);
            const uint4 *w_wave = w_tiled + ((size_t)w_grp * n_k32) * 32u;
            const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
            const int b_lane_lds = (((wn & 1) * 4) * 32 + lane) * 4;

            uint4 rx{}, rw{};
            auto fetch32 = [&](const int8_t *xp, const uint4 *wp) __attribute__((always_inline)) {
                rx = *reinterpret_cast<const uint4 *>(xp + x_off_u32);
                rw = wp[w_lane_off];
            };
            auto stash32 = [&](int buf, int s) __attribute__((always_inline)) {
                *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 0) + a_half * 8) = make_uint2(rx.x, rx.y);
                *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 1) + a_half * 8) = make_uint2(rx.z, rx.w);
                *reinterpret_cast<uint4 *>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
            };
            auto compute_sub = [&](int buf, int s) __attribute__((always_inline)) {
                q4_tp2_w128_wmma_4x4(sm.k.xs[buf][s] + a_lane, sm.k.ws[buf][s][b_nb_w] + b_lane_lds, acc);
            };

            fetch32(x_tile, w_wave); stash32(0, 0);
            fetch32(x_tile + 32, w_wave + 32); stash32(0, 1);
            q4_lds_barrier();
            for (uint32_t k32 = 0u; k32 < n_k32; k32 += 4u) {
                if (k32 + 2u < n_k32) fetch32(x_tile + 64, w_wave + 64);
                compute_sub(0, 0);
                if (k32 + 2u < n_k32) { stash32(1, 0); fetch32(x_tile + 96, w_wave + 96); }
                compute_sub(0, 1);
                if (k32 + 2u < n_k32) {
                    stash32(1, 1); q4_lds_barrier();
                    x_tile += 128; w_wave += 128;
                    if (k32 + 4u < n_k32) fetch32(x_tile, w_wave);
                    compute_sub(1, 0);
                    if (k32 + 4u < n_k32) { stash32(0, 0); fetch32(x_tile + 32, w_wave + 32); }
                    compute_sub(1, 1);
                    if (k32 + 4u < n_k32) { stash32(0, 1); q4_lds_barrier(); }
                }
            }
        }
        q4_lds_barrier();

        float wsc[4];
        const uint32_t wsc_base = ((b_nb_w ? nb1 : nb0) * 128u) + (uint32_t)((wn & 1) * 64 + l15);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);

        uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(rs.peer_recv_base + (size_t)(ep & 1u) * rs.slot_u16);
        uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
        uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + rs.slot_u16);
        const int e_nb_sel = __builtin_amdgcn_readfirstlane(wave >> 3);
        const int e_w8 = __builtin_amdgcn_readfirstlane(wave & 7);
        const uint32_t nb_cur = __builtin_amdgcn_readfirstlane(e_nb_sel ? nb1 : nb0);

        /* 8-barrier all-16-waves XOR-swizzled 64-row FP32 epilogue (0 bank conflicts, 0 idle waves). */
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (ti > 0) q4_lds_barrier();
            const int rbase = wm * 16 + 8 * h;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t r_w = (uint32_t)(wm * 64 + 16 * ti + 8 * h + r);
                const float xs = (Aligned || r_w < cnt) ? x_sc[row0 + r_w] : 0.f;
                const int rloc = rbase + r;
                const int swiz = (rloc & 8) << 1;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = ((wn & 1) * 64 + j * 16 + l15) ^ swiz;
                    sm.e.epi[b_nb_w][rloc][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
                }
            }
            q4_lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 8; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const uint32_t row = (uint32_t)((rloc >> 4) * 64 + 16 * ti + (rloc & 15));
                    if constexpr (!Aligned) { if (row >= cnt) continue; }
                    const int c4 = (4 * lane) ^ ((rloc & 8) << 1);
                    const q4_tp2_p128_f32x4 u4 =
                        *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[e_nb_sel][rloc][c4]);
                    if (is_peer) {
                        const uint32_t pr = r_in_half + row;
                        const size_t elem_base = (size_t)pr * N + (size_t)nb_cur * 128u;
                        float am = fmaxf(fmaxf(fabsf(u4[0]), fabsf(u4[1])), fmaxf(fabsf(u4[2]), fabsf(u4[3])));
                        am = fmaxf(am, __shfl_xor(am, 1, 32));
                        am = fmaxf(am, __shfl_xor(am, 2, 32));
                        const uint16_t sc_b = q4_f32_to_bf16(am * (1.0f / 127.0f) * 1.004f);
                        const float sc_q = q4_bf16_to_f32(sc_b);
                        const float inv = (sc_q > 0.0f) ? __builtin_amdgcn_rcpf(sc_q) : 0.0f;
                        const uint32_t q0 = q4_tp2_w128_rs_pack4(u4[0], u4[1], u4[2], u4[3], inv);
                        const uint32_t q1 = __shfl_down(q0, 1, 32);
                        const uint32_t q2 = __shfl_down(q0, 2, 32);
                        const uint32_t q3 = __shfl_down(q0, 3, 32);
                        if ((lane & 3) == 0) {
                            dst_q[(elem_base >> 4u) + (uint32_t)(lane >> 2)] = make_uint4(q0, q1, q2, q3);
                        }
                        const uint32_t s32 = (uint32_t)sc_b;
                        const uint32_t p0 = s32 | (__shfl_down(s32, 4, 32) << 16u);
                        const uint32_t p1 = __shfl_down(p0, 8, 32);
                        const uint32_t p2 = __shfl_down(p0, 16, 32);
                        const uint32_t p3 = __shfl_down(p1, 16, 32);
                        if (lane == 0) dst_sc[elem_base >> 7u] = make_uint4(p0, p1, p2, p3);
                    } else {
                        __builtin_nontemporal_store(
                            u4,
                            reinterpret_cast<q4_tp2_p128_f32x4 *>(
                                local_out_f32 + (size_t)(row0 + row) * N + (size_t)nb_cur * 128u + (uint32_t)(4 * lane)
                            )
                        );
                    }
                }
            }
        }

        if (is_last_peer) {
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                if (__scoped_atomic_fetch_add(rs.dev_block_done + 5u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
                    == total_wgs - 1u) {
                    __scoped_atomic_store_n(rs.dev_block_done + 5u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __atomic_store_n(rs.peer_flag, ep, __ATOMIC_RELEASE);
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (__scoped_atomic_fetch_add(rs.dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE)
            == total_wgs - 1u) {
            __scoped_atomic_store_n(rs.dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(rs.dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            while (__atomic_load_n(rs.local_flag, __ATOMIC_ACQUIRE) < ep) __builtin_amdgcn_s_sleep(1);
        }
    }
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)local_out_f32; (void)rs; (void)M; (void)K; (void)N;
#endif
}

/* Fused 256x256 BK=64 W128 iu8 WMMA + INT8-g16 PCIe RS push (peer-half tiles scheduled first!). */
template <bool NT_LOCAL = true>
__global__ void Q4_TP2_W128_LB512 q4_tp2_w128_rs_256x256_k(
    const int8_t *__restrict__ x_q, const float *__restrict__ x_sc,
    const uint4 *__restrict__ w_tiled, const uint16_t *__restrict__ sc_chan,
    float *__restrict__ local_out_f32, Q4Tp2W128PrefillRs rs,
    uint32_t M, uint32_t K, uint32_t N
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][64][128]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = (int)threadIdx.x;
    const uint32_t ep = __builtin_amdgcn_readfirstlane(
        __scoped_atomic_load_n(rs.dev_epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) + 1u);

    uint32_t bx, by_raw;
    q4_band_tile(bx, by_raw);
    const uint32_t half_M = M >> 1u;
    const uint32_t peer_r0 = (1u - rs.rank) * half_M;
    const uint32_t by = q4_tp2_w128_rs_map_by(by_raw, rs.rank, half_M, gridDim.y);
    const uint32_t nb_m = N >> 7u, nb0 = bx * 2u;
    const bool has_nb1 = (nb0 + 1u < nb_m);
    const uint32_t nb1 = has_nb1 ? (nb0 + 1u) : nb0;
    const uint32_t row0 = by * 256u;
    const uint32_t cnt = (M - row0 < 256u) ? (M - row0) : 256u;

    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = __builtin_amdgcn_readfirstlane(wave >> 2);
    const int wn = __builtin_amdgcn_readfirstlane(wave & 3);
    const int b_nb_w = __builtin_amdgcn_readfirstlane(wn >> 1);
    const uint32_t n_k32 = K >> 5u;

    q4_tp2_p128_i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    {
        const int a_row = tid >> 1, a_half = tid & 1;
        const int b_nb_sel = __builtin_amdgcn_readfirstlane(tid >> 8), b_t = tid & 255;
        const uint32_t w_grp = __builtin_amdgcn_readfirstlane(
            (b_nb_sel ? nb1 : nb0) * 8u + (uint32_t)(b_t >> 5));
        const int8_t *x_tile = x_q + (size_t)row0 * K;
        const uint32_t a_row_s = ((uint32_t)a_row < cnt) ? (uint32_t)a_row : (cnt - 1u);
        const uint32_t x_off_u32 = a_row_s * K + (uint32_t)(a_half * 16);
        const uint32_t w_lane_off = (uint32_t)(b_t & 31);
        const uint4 *w_wave = w_tiled + ((size_t)w_grp * n_k32) * 32u;
        const int a_lane = q4_tp2_w128_a_off(wm * 64 + l15, h);
        const int b_lane_lds = (((wn & 1) * 4) * 32 + lane) * 4;

        uint4 rx{}, rw{};
        auto fetch32 = [&](const int8_t *xp, const uint4 *wp) __attribute__((always_inline)) {
            rx = *reinterpret_cast<const uint4 *>(xp + x_off_u32);
            rw = wp[w_lane_off];
        };
        auto stash32 = [&](int buf, int s) __attribute__((always_inline)) {
            *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 0) + a_half * 8) = make_uint2(rx.x, rx.y);
            *reinterpret_cast<uint2 *>(sm.k.xs[buf][s] + q4_tp2_w128_a_off(a_row, 1) + a_half * 8) = make_uint2(rx.z, rx.w);
            *reinterpret_cast<uint4 *>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
        };
        auto compute_sub = [&](int buf, int s) __attribute__((always_inline)) {
            q4_tp2_w128_wmma_4x4(sm.k.xs[buf][s] + a_lane, sm.k.ws[buf][s][b_nb_w] + b_lane_lds, acc);
        };

        fetch32(x_tile, w_wave); stash32(0, 0);
        fetch32(x_tile + 32, w_wave + 32); stash32(0, 1);
        q4_lds_barrier();
        for (uint32_t k32 = 0u; k32 < n_k32; k32 += 4u) {
            if (k32 + 2u < n_k32) fetch32(x_tile + 64, w_wave + 64);
            compute_sub(0, 0);
            if (k32 + 2u < n_k32) { stash32(1, 0); fetch32(x_tile + 96, w_wave + 96); }
            compute_sub(0, 1);
            if (k32 + 2u < n_k32) {
                stash32(1, 1); q4_lds_barrier();
                x_tile += 128; w_wave += 128;
                if (k32 + 4u < n_k32) fetch32(x_tile, w_wave);
                compute_sub(1, 0);
                if (k32 + 4u < n_k32) { stash32(0, 0); fetch32(x_tile + 32, w_wave + 32); }
                compute_sub(1, 1);
                if (k32 + 4u < n_k32) { stash32(0, 1); q4_lds_barrier(); }
            }
        }
    }
    q4_lds_barrier();

    float wsc[4];
    const uint32_t wsc_base = ((b_nb_w ? nb1 : nb0) * 128u) + (uint32_t)((wn & 1) * 64 + l15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        wsc[j] = (float)__builtin_bit_cast(_Float16, sc_chan[wsc_base + (uint32_t)(j * 16)]);

    uint8_t *__restrict__ slot_u8 = reinterpret_cast<uint8_t *>(rs.peer_recv_base + (size_t)(ep & 1u) * rs.slot_u16);
    uint4 *__restrict__ dst_q = reinterpret_cast<uint4 *>(slot_u8);
    uint4 *__restrict__ dst_sc = reinterpret_cast<uint4 *>(slot_u8 + rs.slot_u16);
    const int e_nb_sel = __builtin_amdgcn_readfirstlane(wave >> 3);
    const int e_w8 = __builtin_amdgcn_readfirstlane(wave & 7);
    const uint32_t nb_cur = __builtin_amdgcn_readfirstlane(e_nb_sel ? nb1 : nb0);

    /* 8-barrier all-16-waves XOR-swizzled 64-row FP32 epilogue (0 bank conflicts, 0 idle waves). */
#pragma unroll
    for (int ti = 0; ti < 4; ++ti) {
        if (ti > 0) q4_lds_barrier();
        const int rbase = wm * 16 + 8 * h;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t r_w = (uint32_t)(wm * 64 + 16 * ti + 8 * h + r);
            const float xs = (r_w < cnt) ? x_sc[row0 + r_w] : 0.f;
            const int rloc = rbase + r;
            const int swiz = (rloc & 8) << 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = ((wn & 1) * 64 + j * 16 + l15) ^ swiz;
                sm.e.epi[b_nb_w][rloc][col] = (float)acc[ti][j][r] * (xs * wsc[j]);
            }
        }
        q4_lds_barrier();
        if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
            for (int p = 0; p < 8; ++p) {
                const int rloc = e_w8 + 8 * p;
                const uint32_t row = (uint32_t)((rloc >> 4) * 64 + 16 * ti + (rloc & 15));
                if (row < cnt) {
                    const int c4 = (4 * lane) ^ ((rloc & 8) << 1);
                    const q4_tp2_p128_f32x4 u4 =
                        *reinterpret_cast<const q4_tp2_p128_f32x4 *>(&sm.e.epi[e_nb_sel][rloc][c4]);
                    q4_tp2_w128_rs_emit_row<NT_LOCAL>(
                        u4, row0 + row, nb_cur, N, peer_r0, half_M, local_out_f32, dst_q, dst_sc, lane
                    );
                }
            }
        }
    }
    q4_tp2_w128_rs_sync(rs, ep, row0, cnt, peer_r0, half_M, gridDim.x * gridDim.y);
#else
    (void)x_q; (void)x_sc; (void)w_tiled; (void)sc_chan; (void)local_out_f32; (void)rs; (void)M; (void)K; (void)N;
#endif
}

#endif /* Q4_TP2_P6_PF_W128_RS_HPP */
