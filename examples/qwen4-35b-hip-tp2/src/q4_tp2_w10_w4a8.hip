/*
 * q4_tp2_w10_w4a8.hip — TP=2 Wave 10 EXL3 W4A8 MoE Prefill with fused Sequence-Parallel
 * Reduce-Scatter: persistent 32-WG coalesced uint4 FP16 P2P push (peer rows first, early
 * peer_flag signal overlapped with local F32 HBM writes) -> only 32 system fences total!
 */
#include "../../qwen4-35b-hip/src/w10/q4_w10_w4a8.hip"

namespace {

__device__ __forceinline__ void q4_tp2_combine_4(
    int                        *__restrict__ acc,
    const tf::exl3::W8OvfEntry *__restrict__ ovf_log,
    uint8_t                    *__restrict__ ovf_row,
    uint32_t n_ovf,
    const uint16_t             *__restrict__ y_shared,
    float sg, uint32_t nb_loc, uint32_t nb, uint32_t m, uint32_t M, uint32_t D,
    uint32_t lane, bool has_next_slice, float (&v)[4]
) {
    const long long row_id = (long long)nb_loc * M + m;
    const long long aoff = row_id * 128 + 4 * (long long)lane;
    tf::exl3::u32x4 *ap = reinterpret_cast<tf::exl3::u32x4 *>(acc + aoff);
    const tf::exl3::u32x4 av = *ap;
    if (has_next_slice) *ap = tf::exl3::u32x4{0, 0, 0, 0};
    if (__builtin_expect(n_ovf == 0u || ovf_row[row_id] == 0u, 1)) {
        v[0] = (float)(int)av[0] * tf::exl3::kW8AccInv;
        v[1] = (float)(int)av[1] * tf::exl3::kW8AccInv;
        v[2] = (float)(int)av[2] * tf::exl3::kW8AccInv;
        v[3] = (float)(int)av[3] * tf::exl3::kW8AccInv;
    } else {
        if (has_next_slice && lane == 0u) ovf_row[row_id] = 0u;
        long long s[4] = { (int)av[0], (int)av[1], (int)av[2], (int)av[3] };
        const uint32_t base_off = (uint32_t)aoff;
        const uint32_t lim = (n_ovf < tf::exl3::kW8OvfCap) ? n_ovf : tf::exl3::kW8OvfCap;
        for (uint32_t i = 0u; i < lim; ++i) {
            const tf::exl3::W8OvfEntry e = ovf_log[i];
            const uint32_t d = e.off - base_off;
            if (d < 4u) s[d] += e.val;
        }
        v[0] = (float)s[0] * tf::exl3::kW8AccInv;
        v[1] = (float)s[1] * tf::exl3::kW8AccInv;
        v[2] = (float)s[2] * tf::exl3::kW8AccInv;
        v[3] = (float)s[3] * tf::exl3::kW8AccInv;
    }
    const uint32_t col = nb * 128u + lane * 4u;
    const tf::exl3::u32x2 sh_raw = *reinterpret_cast<const tf::exl3::u32x2 *>(
        y_shared + (size_t)m * D + col);
    v[0] = fmaf(sg, __uint_as_float((sh_raw[0] & 0xFFFFu) << 16u), v[0]);
    v[1] = fmaf(sg, __uint_as_float(sh_raw[0] & 0xFFFF0000u), v[1]);
    v[2] = fmaf(sg, __uint_as_float((sh_raw[1] & 0xFFFFu) << 16u), v[2]);
    v[3] = fmaf(sg, __uint_as_float(sh_raw[1] & 0xFFFF0000u), v[3]);
}

__global__ void __launch_bounds__(256) q4_tp2_w4a8_moe_combine_rs_i32_k(
    int                           *__restrict__ acc,
    const tf::exl3::W8OvfEntry    *__restrict__ ovf_log,
    uint8_t                       *__restrict__ ovf_row,
    const unsigned int            *__restrict__ ovf_count,
    const uint16_t                *__restrict__ y_shared,
    const float                   *__restrict__ sh_gate,
    float                         *__restrict__ local_out_f32,
    uint16_t                      *__restrict__ peer_recv_base,
    uint32_t                      *__restrict__ peer_flag,
    uint32_t                      *__restrict__ local_flag,
    uint32_t                      *__restrict__ dev_epoch,
    uint32_t                      *__restrict__ dev_block_done,
    uint32_t rank, size_t slot_u16, uint32_t M, uint32_t D,
    uint32_t nb0, uint32_t cur_nb, uint32_t slice_idx, int is_last_slice
) {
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
    const uint32_t n_ovf = ovf_count[slice_idx];
    const bool has_next_slice = (is_last_slice == 0);
    const uint32_t r_per_wg = (cur_nb <= 4u) ? 2u : 1u;
    const uint32_t wave_r = (r_per_wg == 2u) ? (wave >> 2u) : 0u;
    const uint32_t nb_w0 = (r_per_wg == 2u) ? (wave & 3u) : wave;
    const uint32_t nb_step = (r_per_wg == 2u) ? 4u : 8u;
    uint16_t *__restrict__ peer_slot = peer_recv_base + (size_t)(ep & 1u) * slot_u16;

    /* 1. Push peer rows for this nb slice in coalesced 16-byte uint4 (256B/wave) PCIe bursts. */
    for (uint32_t r = blockIdx.x * r_per_wg + wave_r; r < half_M; r += gridDim.x * r_per_wg) {
        const uint32_t m = peer_r0 + r;
        const bool valid = (m < M);
        const float sg = valid ? __fdividef(1.0f, 1.0f + __expf(-sh_gate[m])) : 0.0f;
        for (uint32_t nb_loc = nb_w0; nb_loc < cur_nb; nb_loc += nb_step) {
            const uint32_t nb = nb0 + nb_loc;
            const uint32_t col = nb * 128u + lane * 4u;
            if (!valid) {
                if ((lane & 1u) == 0u) {
                    *reinterpret_cast<uint4 *>(peer_slot + (size_t)r * D + col) = make_uint4(0u, 0u, 0u, 0u);
                }
                continue;
            }
            float v[4];
            q4_tp2_combine_4(acc, ovf_log, ovf_row, n_ovf, y_shared, sg,
                             nb_loc, nb, m, M, D, lane, has_next_slice, v);
            const __half2 h0 = __floats2half2_rn(v[0], v[1]);
            const __half2 h1 = __floats2half2_rn(v[2], v[3]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t *>(&h0);
            const uint32_t w1 = *reinterpret_cast<const uint32_t *>(&h1);
            const uint32_t w2 = __shfl_xor(w0, 1, 32);
            const uint32_t w3 = __shfl_xor(w1, 1, 32);
            if ((lane & 1u) == 0u) {
                *reinterpret_cast<uint4 *>(peer_slot + (size_t)r * D + col) = make_uint4(w0, w1, w2, w3);
            }
        }
    }

    /* 2. Drain posted PCIe writes; on last slice signal peer_flag BEFORE local HBM writes! */
    __threadfence_system();
    int is_last_wg = 0;
    if (is_last_slice) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            const uint32_t prev = __scoped_atomic_fetch_add(
                dev_block_done + 2u, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
            if (prev == gridDim.x - 1u) {
                __scoped_atomic_store_n(dev_block_done + 2u, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(dev_epoch, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE);
                is_last_wg = 1;
            }
        }
    }

    /* 3. Write local half to HBM in F32 (overlaps PCIe flag RTT on last slice!). */
    for (uint32_t r = blockIdx.x * r_per_wg + wave_r; r < half_M; r += gridDim.x * r_per_wg) {
        const uint32_t m = my_r0 + r;
        const bool valid = (m < M);
        const float sg = valid ? __fdividef(1.0f, 1.0f + __expf(-sh_gate[m])) : 0.0f;
        for (uint32_t nb_loc = nb_w0; nb_loc < cur_nb; nb_loc += nb_step) {
            const uint32_t nb = nb0 + nb_loc;
            const uint32_t col = nb * 128u + lane * 4u;
            if (!valid) {
                *reinterpret_cast<float4 *>(local_out_f32 + (size_t)m * D + col) = make_float4(0.f, 0.f, 0.f, 0.f);
                continue;
            }
            float v[4];
            q4_tp2_combine_4(acc, ovf_log, ovf_row, n_ovf, y_shared, sg,
                             nb_loc, nb, m, M, D, lane, has_next_slice, v);
            *reinterpret_cast<float4 *>(local_out_f32 + (size_t)m * D + col) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
    }

    /* 4. Last WG on last slice confirms peer's RS push arrived before kernel finishes. */
    if (is_last_wg) {
        while (__atomic_load_n(local_flag, __ATOMIC_ACQUIRE) < ep) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
}

} /* anonymous namespace */

int q4_tp2_w10_w4a8_moe_prefill_sp_rs(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    float *local_out_f32, uint16_t *peer_recv_base,
    uint32_t *peer_flag, uint32_t *local_flag, uint32_t *dev_epoch, uint32_t *dev_block_done,
    uint32_t rank, size_t slot_u16,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream,
    hipStream_t aux_stream, hipEvent_t wy_ready0, hipEvent_t wy_free0
) {
    if (dn_halves != 8u && dn_halves != 10u) return 0;
    const uint32_t pairs = M * 8u;
    const uint32_t max_items = experts + (pairs + 255u) / 256u + 32u;

    /* Persistent prefix: route metadata + xd_q/sc/sm */
    size_t off = 0u;
    int *seg_cnt = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)tf::exl3::kW8RouteSegs * experts * sizeof(int));
    int *items = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)max_items * 3u * sizeof(int));
    int *item_count = (int *)(sc->arena + off); off += 256u;
    int *members = (int *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(int));
    int *inv_pos = (int *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(int));
    int8_t *xd_q = (int8_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * inter_local);
    float *xd_sc = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xd_sm = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    const size_t after_xd = off;

    /* Phase 1 routed scratch: xg/xu + g_out/u_out */
    int8_t *xg_q = (int8_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * D);
    float *xg_sc = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xg_sm = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    int8_t *xu_q = (int8_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * D);
    float *xu_sc = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xu_sm = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    uint16_t *g_out = (uint16_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * inter_local * sizeof(uint16_t));
    uint16_t *u_out = (uint16_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)pairs * inter_local * sizeof(uint16_t));

    const uint32_t nb_d = D >> 7u;
    uint32_t nb_slice = (M <= 2048u) ? 16u : ((M <= 4096u) ? 8u : 4u);
    if (nb_slice > nb_d) nb_slice = nb_d;
    const size_t acc_b = q4_w4a8_align256((size_t)nb_slice * M * 128u * sizeof(int));
    const size_t row_b = q4_w4a8_align256((size_t)nb_slice * M);
    const size_t zero_bytes = acc_b + row_b + 256u;
    const size_t ovf_b = q4_w4a8_align256((size_t)tf::exl3::kW8OvfCap * sizeof(tf::exl3::W8OvfEntry));
    const size_t sh_need = q4_w4a8_align256((size_t)M * D * sizeof(uint16_t))
                         + 2u * q4_w4a8_align256((size_t)M * D)
                         + 6u * q4_w4a8_align256((size_t)M * sizeof(float))
                         + 2u * q4_w4a8_align256((size_t)M * inter_local * sizeof(uint16_t))
                         + q4_w4a8_align256((size_t)M * inter_local)
                         + 8u * 1024u * 1024u;
    const int sh_async = (aux_stream != nullptr && wy_ready0 != nullptr && wy_free0 != nullptr) ? 1 : 0;
    const int sh_early = (sh_async && (off + zero_bytes + ovf_b + sh_need <= sc->arena_bytes)) ? 1 : 0;

    int *acc_i32 = nullptr;
    uint8_t *ovf_row = nullptr;
    unsigned int *ovf_count = nullptr;
    tf::exl3::W8OvfEntry *ovf_log = nullptr;
    uint16_t *y_shared = nullptr;

    auto launch_shared = [&](size_t sh_off, hipStream_t sh_s) {
        y_shared = (uint16_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * D * sizeof(uint16_t));
        int8_t *sh_xg_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * D);
        int8_t *sh_xu_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * D);
        float *sh_xg_sc = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        float *sh_xg_sm = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        float *sh_xu_sc = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        float *sh_xu_sm = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        uint16_t *sh_g_out = (uint16_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * inter_local * sizeof(uint16_t));
        uint16_t *sh_u_out = (uint16_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * inter_local * sizeof(uint16_t));
        int8_t *sh_xd_q = (int8_t *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * inter_local);
        float *sh_xd_sc = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        float *sh_xd_sm = (float *)(sc->arena + sh_off); sh_off += q4_w4a8_align256((size_t)M * sizeof(float));
        uint8_t *prepack_tail = (sh_off < sc->arena_bytes) ? (sc->arena + sh_off) : nullptr;
        const size_t prepack_rem = (sh_off < sc->arena_bytes) ? (sc->arena_bytes - sh_off) : 0u;

        tf::exl3::Exl3W4A8RotGroupArgs rga{};
        rga.x = x_bf16; rga.x_kind = 2;
        rga.suh[0] = (const __half *)sh_g_suh; rga.suh[1] = (const __half *)sh_u_suh;
        rga.xq[0] = sh_xg_q; rga.xq[1] = sh_xu_q;
        rga.x_scale[0] = sh_xg_sc; rga.x_scale[1] = sh_xu_sc;
        rga.x_sum[0] = sh_xg_sm; rga.x_sum[1] = sh_xu_sm;
        rga.count = 2; rga.M = (int)M; rga.K = (int)D; rga.m0 = 0;
        tf_exl3_w4a8_rot_in_group<<<M, 256u, 0, sh_s>>>(rga);

        const uint32_t my = (M + (uint32_t)tf::exl3::kW8BM - 1u) / (uint32_t)tf::exl3::kW8BM;
        const int8_t *sh_xqs[2] = { sh_xg_q, sh_xu_q };
        const float *sh_xscs[2] = { sh_xg_sc, sh_xu_sc };
        const float *sh_xsms[2] = { sh_xg_sm, sh_xu_sm };
        const void *sh_ts[2] = { sh_g_tr, sh_u_tr };
        const void *sh_svhs[2] = { sh_g_svh, sh_u_svh };
        void *sh_ys[2] = { sh_g_out, sh_u_out };
        const int sh_yk[2] = { 2, 2 };
        const uint32_t sh_ns[2] = { inter_local, inter_local };
        if (M < 128u || !q4_w10_ptw1_dense_group(
                sh_gu_halves, 2, sh_xqs, sh_xscs, sh_xsms, sh_ts, sh_svhs, sh_ys, sh_yk, sh_ns,
                M, D, prepack_tail, prepack_rem, sh_s)) {
            tf::exl3::Exl3W4A8DenseGroupArgs dga{};
            dga.count = 2; dga.M = (int)M; dga.K = (int)D; dga.m0 = 0; dga.m_count = (int)M; dga.nb0 = 0;
            dga.mats[0] = { sh_xg_q, sh_xg_sc, sh_xg_sm, (const uint32_t *)sh_g_tr,
                            (long long)((inter_local / 4u) * sh_gu_halves), (long long)(32u * sh_gu_halves),
                            (const __half *)sh_g_svh, sh_g_out, 2, (int)inter_local };
            dga.mats[1] = { sh_xu_q, sh_xu_sc, sh_xu_sm, (const uint32_t *)sh_u_tr,
                            (long long)((inter_local / 4u) * sh_gu_halves), (long long)(32u * sh_gu_halves),
                            (const __half *)sh_u_svh, sh_u_out, 2, (int)inter_local };
            q4_launch_w4a8_dense_group(sh_gu_halves, dga, dim3(2u * (inter_local / 128u), my, 1u), sh_s);
        }

        tf_exl3_w4a8_silu_rot_in<<<(M + 7u) / 8u, 256u, 0, sh_s>>>(
            sh_g_out, sh_u_out, 2, (const __half *)sh_d_suh, sh_xd_q, sh_xd_sc, sh_xd_sm, (int)M, (int)inter_local);

        const int8_t *sd_xqs[1] = { sh_xd_q };
        const float *sd_xscs[1] = { sh_xd_sc };
        const float *sd_xsms[1] = { sh_xd_sm };
        const void *sd_ts[1] = { sh_d_tr };
        const void *sd_svhs[1] = { sh_d_svh };
        void *sd_ys[1] = { y_shared };
        const int sd_yk[1] = { 2 };
        const uint32_t sd_ns[1] = { D };
        if (M < 128u || !q4_w10_ptw1_dense_group(
                sh_dn_halves, 1, sd_xqs, sd_xscs, sd_xsms, sd_ts, sd_svhs, sd_ys, sd_yk, sd_ns,
                M, inter_local, prepack_tail, prepack_rem, sh_s)) {
            tf::exl3::Exl3W4A8DenseArgs sda{};
            sda.mat = { sh_xd_q, sh_xd_sc, sh_xd_sm, (const uint32_t *)sh_d_tr,
                        (long long)((D / 4u) * sh_dn_halves), (long long)(32u * sh_dn_halves),
                        (const __half *)sh_d_svh, y_shared, 2, (int)D };
            sda.M = (int)M; sda.K = (int)inter_local; sda.m0 = 0; sda.m_count = (int)M; sda.nb0 = 0;
            q4_launch_w4a8_dense(sh_dn_halves, sda, dim3(D / 128u, my, 1u), sh_s);
        }
    };

    /* When arena fits both, launch Shared Expert IMMEDIATELY on aux_stream to overlap ALL routed stages! */
    if (sh_early) {
        acc_i32 = (int *)(sc->arena + off);
        ovf_row = (uint8_t *)(sc->arena + off + acc_b);
        ovf_count = (unsigned int *)(sc->arena + off + acc_b + row_b);
        off += zero_bytes;
        ovf_log = (tf::exl3::W8OvfEntry *)(sc->arena + off);
        off += ovf_b;
        (void)hipEventRecord(wy_ready0, stream);
        (void)hipStreamWaitEvent(aux_stream, wy_ready0, 0);
        launch_shared(off, aux_stream);
        (void)hipEventRecord(wy_free0, aux_stream);
    }

    const int *pick = reinterpret_cast<const int *>(top_ids);
    tf_exl3_w4a8_route_hist<<<tf::exl3::kW8RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
        pick, (int)pairs, (int)experts, seg_cnt);
    tf_exl3_w4a8_route_scan<<<1u, 256u, (size_t)3u * experts * sizeof(int), stream>>>(
        seg_cnt, (int)experts, tf::exl3::kW8MoeBM, items, item_count, (int)max_items);
    tf_exl3_w4a8_route_scatter<<<tf::exl3::kW8RouteSegs, 256u, (size_t)(experts + 512u) * sizeof(int), stream>>>(
        pick, (int)pairs, (int)experts, seg_cnt, members, inv_pos);

    tf::exl3::Exl3W4A8MoeRotInTokArgs rta{};
    rta.x = x_bf16; rta.pick = pick; rta.inv_pos = inv_pos;
    rta.suh_g = (const __half *)exp_g_suh; rta.suh_u = (const __half *)exp_u_suh;
    rta.xg_q = xg_q; rta.xg_scale = xg_sc; rta.xg_sum = xg_sm;
    rta.xu_q = xu_q; rta.xu_scale = xu_sc; rta.xu_sum = xu_sm;
    rta.M = (int)M; rta.K = (int)D; rta.experts = (int)experts;
    rta.pick_stride = 8; rta.top_k = 8; rta.m0 = 0;
    tf_exl3_w4a8_moe_rot_in_tok<<<M, 64u, 0, stream>>>(rta);

    tf::exl3::Exl3W4A8MoeGateUpSplitArgs gua{};
    gua.xg_q = xg_q; gua.xg_scale = xg_sc; gua.xg_sum = xg_sm;
    gua.xu_q = xu_q; gua.xu_scale = xu_sc; gua.xu_sum = xu_sm;
    gua.tg_base = (const uint32_t *)exp_g_tr; gua.tu_base = (const uint32_t *)exp_u_tr;
    gua.stride_e = (long long)(gu_stride_bytes / 4u);
    gua.stride_k = (long long)((inter_local / 4u) * gu_halves);
    gua.stride_nb = (long long)(32u * gu_halves);
    gua.items = items; gua.item_count = item_count;
    gua.svh_g = (const __half *)exp_g_svh; gua.svh_u = (const __half *)exp_u_svh;
    gua.g_out = g_out; gua.u_out = u_out;
    gua.K = (int)D; gua.N = (int)inter_local; gua.item_start = 0;
    q4_launch_w4a8_moe_gu_split(gu_halves, gua, dim3(2u * (inter_local / 128u), max_items, 1u), stream);

    tf::exl3::Exl3W4A8MoeSiluRotArgs sra{};
    sra.g_in = g_out; sra.u_in = u_out; sra.items = items; sra.item_count = item_count;
    sra.suh_d = (const __half *)exp_d_suh;
    sra.dst_q = xd_q; sra.dst_scale = xd_sc; sra.dst_sum = xd_sm;
    sra.N = (int)inter_local; sra.limit = 0.0f; sra.act_mode = 3; sra.item_start = 0;
    tf_exl3_w4a8_moe_silu_rot_in<<<dim3(32u, max_items, 1u), 256u, 0, stream>>>(sra);

    if (!sh_early) {
        size_t off2 = after_xd;
        acc_i32 = (int *)(sc->arena + off2);
        ovf_row = (uint8_t *)(sc->arena + off2 + acc_b);
        ovf_count = (unsigned int *)(sc->arena + off2 + acc_b + row_b);
        off2 += zero_bytes;
        ovf_log = (tf::exl3::W8OvfEntry *)(sc->arena + off2);
        off2 += ovf_b;
        if (sh_async) {
            (void)hipEventRecord(wy_ready0, stream);
            (void)hipStreamWaitEvent(aux_stream, wy_ready0, 0);
            launch_shared(off2, aux_stream);
            (void)hipEventRecord(wy_free0, aux_stream);
        } else {
            launch_shared(off2, stream);
        }
    }

    (void)hipMemsetAsync(acc_i32, 0, zero_bytes, stream);
    tf::exl3::Exl3W4A8MoeDownAccArgs da{};
    da.xd_q = xd_q; da.xd_scale = xd_sc; da.xd_sum = xd_sm;
    da.td_base = (const uint32_t *)exp_d_tr; da.td_ptrs = nullptr;
    da.stride_e = (long long)(dn_stride_bytes / 4u);
    da.stride_k = (long long)((D / 4u) * dn_halves);
    da.stride_nb = (long long)(32u * dn_halves);
    da.items = items; da.item_count = item_count; da.members = members;
    da.wts = top_w; da.svh_d = (const __half *)exp_d_svh;
    da.acc = acc_i32; da.ovf_log = ovf_log; da.ovf_row = ovf_row; da.ovf_count = ovf_count;
    da.K = (int)inter_local; da.D = (int)D; da.M = (int)M;
    da.top_k = 8; da.wts_stride = 8; da.item_start = 0;

    const uint32_t half_M = (M + 1u) >> 1u;
    const uint32_t rs_wgs = (half_M < 64u) ? half_M : 64u;
    for (uint32_t nb0 = 0u, sidx = 0u; nb0 < nb_d; nb0 += nb_slice, ++sidx) {
        const uint32_t cur_nb = (nb_d - nb0 < nb_slice) ? (nb_d - nb0) : nb_slice;
        const int is_last = (nb0 + cur_nb >= nb_d) ? 1 : 0;
        da.nb0 = (int)nb0; da.nb_slice = (int)cur_nb; da.slice_idx = (int)sidx;
        const dim3 dgrid(cur_nb, max_items, 1u);
        if (dn_halves == 8u) tf_exl3_w4a8_moe_down_acc_k8<<<dgrid, 256u, 0, stream>>>(da);
        else                 tf_exl3_w4a8_moe_down_acc_k10<<<dgrid, 256u, 0, stream>>>(da);
        if (sh_async && sidx == 0u) (void)hipStreamWaitEvent(stream, wy_free0, 0);
        q4_tp2_w4a8_moe_combine_rs_i32_k<<<rs_wgs, 256u, 0, stream>>>(
            acc_i32, ovf_log, ovf_row, ovf_count, y_shared, sh_gate,
            local_out_f32, peer_recv_base, peer_flag, local_flag, dev_epoch, dev_block_done,
            rank, slot_u16, M, D, nb0, cur_nb, sidx, is_last
        );
    }
    return 1;
}
