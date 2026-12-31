/*
 * q4_w10_w4a8.hip — Wave 10 EXL3 W4A8 INT8 WMMA Prefill (routed + shared MoE & dense groups).
 * Uses deterministic int32-atomic MoE Down (`moe_down_acc_k{8,10}`) + ptw1 256x128/256x256 wide dense.
 */
#define TF_WAVE 32
#define TF_MATRIX 1
#define TF_DOT2_BF16 1

#include "../q4_w10_api.hpp"
#include "exl3/exl3_w4a8_kernels.hpp"

static inline size_t q4_w4a8_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_w10_w4a8_moe_combine_k(
    const uint16_t *__restrict__ y_routed, /* [M, 8, D] BF16 */
    const float    *__restrict__ top_w,    /* [M, 8] F32 */
    const uint16_t *__restrict__ y_shared, /* [M, D] BF16 */
    const float    *__restrict__ sh_gate,  /* [M] F32 (raw logit -> sigmoid) */
    void           *__restrict__ out,      /* [M, D] BF16 or F32 */
    uint32_t M, uint32_t D
) {
    const uint32_t d = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (d >= D || m >= M) return;
    const float *wm = top_w + (size_t)m * 8u;
    const size_t rbase = (size_t)m * 8u * D + d;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint16_t b = y_routed[rbase + (size_t)s * D];
        acc = fmaf(wm[s], __uint_as_float((uint32_t)b << 16u), acc);
    }
    const float sg = __fdividef(1.0f, 1.0f + __expf(-sh_gate[m]));
    const float sv = __uint_as_float((uint32_t)y_shared[(size_t)m * D + d] << 16u);
    acc = fmaf(sg, sv, acc);
    if constexpr (OUT_F32) {
        static_cast<float *>(out)[(size_t)m * D + d] = acc;
    } else {
        uint32_t u = __float_as_uint(acc);
        u += 0x7FFFu + ((u >> 16u) & 1u);
        static_cast<uint16_t *>(out)[(size_t)m * D + d] = (uint16_t)(u >> 16u);
    }
}

/* L3-hot deterministic int32-atomic MoE Down + gated shared expert combine -> BF16 (TP=1) or F32 (TP=2).
 * Supports L3-pinned nb_slice loop and zeroes acc/ovf_row in-place when has_next_slice is true. */
template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_w10_w4a8_moe_combine_i32_k(
    int                           *__restrict__ acc,
    const tf::exl3::W8OvfEntry    *__restrict__ ovf_log,
    uint8_t                       *__restrict__ ovf_row,
    const unsigned int            *__restrict__ ovf_count,
    const uint16_t                *__restrict__ y_shared,
    const float                   *__restrict__ sh_gate,
    void                          *__restrict__ out,
    uint32_t M, uint32_t D, uint32_t nb0, uint32_t nb_slice, uint32_t slice_idx, int reuse_mode
) {
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb_loc = blockIdx.x * 8u + wave;
    const uint32_t m = blockIdx.y;
    const uint32_t nb_d = D >> 7u;
    if (nb_loc >= nb_slice || m >= M) return;
    const uint32_t nb = nb0 + nb_loc;
    const bool has_next_slice = (reuse_mode > 0) ? true : ((reuse_mode < 0) ? false : (nb0 + nb_slice < nb_d));

    const long long row_id = (long long)nb_loc * M + m;
    const long long aoff = row_id * 128 + 4 * (long long)lane;
    tf::exl3::u32x4 *ap = reinterpret_cast<tf::exl3::u32x4 *>(acc + aoff);
    const tf::exl3::u32x4 av = *ap;
    if (has_next_slice) *ap = tf::exl3::u32x4{0, 0, 0, 0};

    float v[4];
    const uint32_t n_ovf = ovf_count[slice_idx];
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
    const float sg = __fdividef(1.0f, 1.0f + __expf(-sh_gate[m]));
    const tf::exl3::u32x2 sh_raw = *reinterpret_cast<const tf::exl3::u32x2 *>(
        y_shared + (size_t)m * D + col);
    v[0] = fmaf(sg, __uint_as_float((sh_raw[0] & 0xFFFFu) << 16u), v[0]);
    v[1] = fmaf(sg, __uint_as_float(sh_raw[0] & 0xFFFF0000u), v[1]);
    v[2] = fmaf(sg, __uint_as_float((sh_raw[1] & 0xFFFFu) << 16u), v[2]);
    v[3] = fmaf(sg, __uint_as_float(sh_raw[1] & 0xFFFF0000u), v[3]);

    if constexpr (OUT_F32) {
        *reinterpret_cast<float4 *>(static_cast<float *>(out) + (size_t)m * D + col) =
            make_float4(v[0], v[1], v[2], v[3]);
    } else {
        auto rbf = [](float x) -> uint32_t {
            uint32_t u = __float_as_uint(x);
            u += 0x7FFFu + ((u >> 16u) & 1u);
            return u >> 16u;
        };
        const tf::exl3::u32x2 pk{ rbf(v[0]) | (rbf(v[1]) << 16u), rbf(v[2]) | (rbf(v[3]) << 16u) };
        *reinterpret_cast<tf::exl3::u32x2 *>(static_cast<uint16_t *>(out) + (size_t)m * D + col) = pk;
    }
}

static inline void q4_launch_w4a8_moe_gu_split(
    uint32_t k2, const tf::exl3::Exl3W4A8MoeGateUpSplitArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_moe_gateup_split_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_moe_gateup_split_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_moe_gateup_split_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_moe_gateup_split_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_moe_gateup_split_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_moe_gateup_split_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_w4a8_moe_down(
    uint32_t k2, const tf::exl3::Exl3W4A8MoeDownArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_moe_down_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_moe_down_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_moe_down_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_moe_down_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_moe_down_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_moe_down_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_w4a8_dense(
    uint32_t k2, const tf::exl3::Exl3W4A8DenseArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_dense_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_dense_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_dense_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_dense_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_dense_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_dense_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

static inline void q4_launch_w4a8_dense_group(
    uint32_t k2, const tf::exl3::Exl3W4A8DenseGroupArgs &a, dim3 grid, hipStream_t s
) {
    switch (k2) {
        case 4u:  tf_exl3_w4a8_dense_group_k4<<<grid, 256u, 0, s>>>(a); break;
        case 6u:  tf_exl3_w4a8_dense_group_k6<<<grid, 256u, 0, s>>>(a); break;
        case 8u:  tf_exl3_w4a8_dense_group_k8<<<grid, 256u, 0, s>>>(a); break;
        case 10u: tf_exl3_w4a8_dense_group_k10<<<grid, 256u, 0, s>>>(a); break;
        case 12u: tf_exl3_w4a8_dense_group_k12<<<grid, 256u, 0, s>>>(a); break;
        case 16u: tf_exl3_w4a8_dense_group_k16<<<grid, 256u, 0, s>>>(a); break;
        default: break;
    }
}

void q4_w10_w4a8_moe_prefill(
    const void *x_bf16, const uint32_t *top_ids, const float *top_w, const float *sh_gate,
    uint32_t wts_stride,
    const void *exp_g_tr, const void *exp_g_suh, const void *exp_g_svh,
    const void *exp_u_tr, const void *exp_u_suh, const void *exp_u_svh,
    const void *exp_d_tr, const void *exp_d_suh, const void *exp_d_svh,
    size_t gu_stride_bytes, size_t dn_stride_bytes,
    uint32_t gu_halves, uint32_t dn_halves,
    const void *sh_g_tr, const void *sh_g_suh, const void *sh_g_svh,
    const void *sh_u_tr, const void *sh_u_suh, const void *sh_u_svh,
    const void *sh_d_tr, const void *sh_d_suh, const void *sh_d_svh,
    uint32_t sh_gu_halves, uint32_t sh_dn_halves,
    void *out, int out_is_f32,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    uint32_t M, uint32_t D, uint32_t inter_local, uint32_t experts,
    Q4W10Scratch *sc, hipStream_t stream,
    Q4W10ShW128Fn sh_w128_fn, const void *sh_w128_ctx
) {
    const uint32_t pairs = M * 8u;
    const uint32_t max_items = experts + (pairs + 255u) / 256u + 32u;
    const int use_acc = (dn_halves == 8u || dn_halves == 10u);
    const int use_hc = (use_acc && hc_h != nullptr && hc_inj != nullptr && wts_stride > 8u);

    /* Phase 1 persistent arena prefix: route + xd_q/sc/sm (reused after silu_rot_in!) */
    size_t off = 0u;
    int *seg_cnt = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)tf::exl3::kW8RouteSegs * experts * sizeof(int));
    int *items = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)max_items * 3u * sizeof(int));
    int *item_count = (int *)(sc->arena + off);
    off += 256u;
    int *members = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(int));
    int *inv_pos = (int *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(int));

    int8_t *xd_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * inter_local);
    float *xd_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xd_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    const size_t after_xd = off;

    /* Ephemeral Phase 1 scratch: xg/xu + g_out/u_out (peaks at ~418 MiB for M=8192 <= 512 MiB) */
    int8_t *xg_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * D);
    float *xg_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xg_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));

    int8_t *xu_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * D);
    float *xu_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));
    float *xu_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * sizeof(float));

    uint16_t *g_out = (uint16_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * inter_local * sizeof(uint16_t));
    uint16_t *u_out = (uint16_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)pairs * inter_local * sizeof(uint16_t));

    /* 1. 3-pass deterministic parallel route */
    const int *pick = reinterpret_cast<const int *>(top_ids);
    tf_exl3_w4a8_route_hist<<<tf::exl3::kW8RouteSegs, 256u, (size_t)experts * sizeof(int), stream>>>(
        pick, (int)pairs, (int)experts, seg_cnt);
    tf_exl3_w4a8_route_scan<<<1u, 256u, (size_t)3u * experts * sizeof(int), stream>>>(
        seg_cnt, (int)experts, tf::exl3::kW8MoeBM, items, item_count, (int)max_items);
    tf_exl3_w4a8_route_scatter<<<tf::exl3::kW8RouteSegs, 256u, (size_t)(experts + 512u) * sizeof(int), stream>>>(
        pick, (int)pairs, (int)experts, seg_cnt, members, inv_pos);

    /* 2. Routed token-outer rot_in (reads x[tok] once across all 8 experts) */
    tf::exl3::Exl3W4A8MoeRotInTokArgs rta{};
    rta.x = x_bf16;
    rta.pick = pick;
    rta.inv_pos = inv_pos;
    rta.suh_g = (const __half *)exp_g_suh;
    rta.suh_u = (const __half *)exp_u_suh;
    rta.xg_q = xg_q; rta.xg_scale = xg_sc; rta.xg_sum = xg_sm;
    rta.xu_q = xu_q; rta.xu_scale = xu_sc; rta.xu_sum = xu_sm;
    rta.M = (int)M; rta.K = (int)D; rta.experts = (int)experts;
    rta.pick_stride = 8; rta.top_k = 8; rta.m0 = 0;
    tf_exl3_w4a8_moe_rot_in_tok_4w<<<M, 128u, 0, stream>>>(rta);

    /* 3. Routed W4A8 split Gate+Up -> FP16 */
    tf::exl3::Exl3W4A8MoeGateUpSplitArgs gua{};
    gua.xg_q = xg_q; gua.xg_scale = xg_sc; gua.xg_sum = xg_sm;
    gua.xu_q = xu_q; gua.xu_scale = xu_sc; gua.xu_sum = xu_sm;
    gua.tg_base = (const uint32_t *)exp_g_tr;
    gua.tu_base = (const uint32_t *)exp_u_tr;
    gua.stride_e = (long long)(gu_stride_bytes / 4u);
    gua.stride_k = (long long)((inter_local / 4u) * gu_halves);
    gua.stride_nb = (long long)(32u * gu_halves);
    gua.items = items; gua.item_count = item_count;
    gua.svh_g = (const __half *)exp_g_svh;
    gua.svh_u = (const __half *)exp_u_svh;
    gua.g_out = g_out; gua.u_out = u_out;
    gua.K = (int)D; gua.N = (int)inter_local; gua.item_start = 0;
    q4_launch_w4a8_moe_gu_split(gu_halves, gua, dim3(2u * (inter_local / 128u), max_items, 1u), stream);

    /* 4. Routed fused SwiGLU + suh_d + fwht128 + INT8 quant */
    tf::exl3::Exl3W4A8MoeSiluRotArgs sra{};
    sra.g_in = g_out; sra.u_in = u_out;
    sra.items = items; sra.item_count = item_count;
    sra.suh_d = (const __half *)exp_d_suh;
    sra.dst_q = xd_q; sra.dst_scale = xd_sc; sra.dst_sum = xd_sm;
    sra.N = (int)inter_local; sra.limit = 0.0f; sra.act_mode = 3; sra.item_start = 0;
    tf_exl3_w4a8_moe_silu_rot_in<<<dim3(32u, max_items, 1u), 256u, 0, stream>>>(sra);

    /* Rewind arena after xd_q/sc/sm: xg/xu/g_out/u_out are dead!
     * Allocate Routed Down acc slab FIRST, then Shared Expert scratch disjointly so Shared Expert
     * overlaps concurrently on sc->aux_stream with Routed Down slice 0 on stream! */
    off = after_xd;
    uint16_t *y_shared = (uint16_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * D * sizeof(uint16_t));

    const uint32_t nb_d = D >> 7u;
    uint32_t nb_slice = (M <= 2048u) ? 16u : (M <= 8192u) ? 8u : 4u;
    if (nb_slice > nb_d) nb_slice = nb_d;
    const uint32_t n_slices = (nb_d + nb_slice - 1u) / nb_slice;
    const int use_pp = (use_acc && sc->aux_stream != nullptr && n_slices >= 2u && (size_t)nb_slice * M <= 32768u) ? 1 : 0;
    const uint32_t n_slabs = use_pp ? 2u : 1u;
    int *acc_i32[2] = { nullptr, nullptr };
    uint8_t *ovf_row[2] = { nullptr, nullptr };
    unsigned int *ovf_count = nullptr;
    tf::exl3::W8OvfEntry *ovf_log[2] = { nullptr, nullptr };
    size_t zero_bytes = 0u;
    uint16_t *y_routed = nullptr;
    if (use_acc) {
        const size_t acc_b = q4_w4a8_align256((size_t)nb_slice * M * 128u * sizeof(int));
        const size_t row_b = q4_w4a8_align256((size_t)nb_slice * M);
        const size_t slab_b = acc_b + row_b;
        zero_bytes = slab_b * n_slabs + 256u;
        for (uint32_t s = 0u; s < n_slabs; ++s) {
            acc_i32[s] = (int *)(sc->arena + off + s * slab_b);
            ovf_row[s] = (uint8_t *)(sc->arena + off + s * slab_b + acc_b);
        }
        ovf_count = (unsigned int *)(sc->arena + off + slab_b * n_slabs);
        off += zero_bytes;
        const size_t log_b = q4_w4a8_align256((size_t)tf::exl3::kW8OvfCap * sizeof(tf::exl3::W8OvfEntry));
        for (uint32_t s = 0u; s < n_slabs; ++s) {
            ovf_log[s] = (tf::exl3::W8OvfEntry *)(sc->arena + off);
            off += log_b;
        }
    } else {
        y_routed = (uint16_t *)(sc->arena + off);
        off += q4_w4a8_align256((size_t)pairs * D * sizeof(uint16_t));
    }

    /* Zero acc slabs BEFORE launching aux_stream so hipMemsetAsync runs uncontended (~0.05 ms). */
    if (use_acc) {
        (void)hipMemsetAsync(acc_i32[0], 0, zero_bytes, stream);
    }

    /* 5. Shared expert W4A8 Gate+Up -> silu_rot_in -> Down -> y_shared BF16 (overlapped on aux_stream!) */
    const int sh_async = (use_acc && sc->aux_stream != nullptr) ? 1 : 0;
    hipStream_t sh_s = sh_async ? sc->aux_stream : stream;
    if (sh_async) {
        (void)hipEventRecord(sc->wy_free[1], stream);
        (void)hipStreamWaitEvent(sh_s, sc->wy_free[1], 0);
    }

    if (sh_w128_fn != nullptr && sh_w128_ctx != nullptr && M >= 128u) {
        sh_w128_fn(x_bf16, sh_w128_ctx, y_shared, sc->arena + off,
                   (off < sc->arena_bytes) ? (sc->arena_bytes - off) : 0u, M, D, inter_local, sh_s);
    } else {
    int8_t *sh_xg_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * D);
    int8_t *sh_xu_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * D);
    float *sh_xg_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    float *sh_xg_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    float *sh_xu_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    float *sh_xu_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    uint16_t *sh_g_out = (uint16_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * inter_local * sizeof(uint16_t));
    uint16_t *sh_u_out = (uint16_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * inter_local * sizeof(uint16_t));
    int8_t *sh_xd_q = (int8_t *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * inter_local);
    float *sh_xd_sc = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    float *sh_xd_sm = (float *)(sc->arena + off);
    off += q4_w4a8_align256((size_t)M * sizeof(float));
    uint8_t *prepack_tail = (off < sc->arena_bytes) ? (sc->arena + off) : nullptr;
    const size_t prepack_rem = (off < sc->arena_bytes) ? (sc->arena_bytes - off) : 0u;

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
    }
    if (sh_async && !use_pp) {
        (void)hipEventRecord(sc->wy_free[0], sh_s);
    }

    /* 6. Routed W4A8 Down + Combine (2-slab MALL ping-pong when n_slices>=2, optional fused planar HC!) */
    if (use_acc) {
        uint32_t sidx = 0u;
        for (uint32_t nb0 = 0u; nb0 < nb_d; nb0 += nb_slice, ++sidx) {
            const uint32_t cur_nb = (nb_d - nb0 < nb_slice) ? (nb_d - nb0) : nb_slice;
            const uint32_t sb = use_pp ? (sidx & 1u) : 0u;
            if (use_pp && sidx >= 2u) {
                (void)hipStreamWaitEvent(stream, sc->wy_free[sb], 0);
            }
            tf::exl3::Exl3W4A8MoeDownAccArgs da{};
            da.xd_q = xd_q; da.xd_scale = xd_sc; da.xd_sum = xd_sm;
            da.td_base = (const uint32_t *)exp_d_tr; da.td_ptrs = nullptr;
            da.stride_e = (long long)(dn_stride_bytes / 4u);
            da.stride_k = (long long)((D / 4u) * dn_halves);
            da.stride_nb = (long long)(32u * dn_halves);
            da.items = items; da.item_count = item_count; da.members = members;
            da.wts = top_w; da.svh_d = (const __half *)exp_d_svh;
            da.acc = acc_i32[sb]; da.ovf_log = ovf_log[sb]; da.ovf_row = ovf_row[sb]; da.ovf_count = ovf_count;
            da.K = (int)inter_local; da.D = (int)D; da.M = (int)M;
            da.top_k = 8; da.wts_stride = (int)wts_stride;
            da.nb0 = (int)nb0; da.nb_slice = (int)cur_nb;
            da.item_start = 0; da.slice_idx = (int)sidx;
            const dim3 dgrid(cur_nb, max_items, 1u);
            if (dn_halves == 8u) tf_exl3_w4a8_moe_down_acc_k8<<<dgrid, 256u, 0, stream>>>(da);
            else                 tf_exl3_w4a8_moe_down_acc_k10<<<dgrid, 256u, 0, stream>>>(da);

            hipStream_t comb_s = use_pp ? sh_s : stream;
            const int rmode = use_pp ? ((sidx + 2u < n_slices) ? 1 : -1) : 0;
            if (use_pp) {
                (void)hipEventRecord(sc->wy_ready[sb], stream);
                (void)hipStreamWaitEvent(comb_s, sc->wy_ready[sb], 0);
            } else if (sh_async && sidx == 0u) {
                (void)hipStreamWaitEvent(stream, sc->wy_free[0], 0);
            }

            if (use_hc) {
                tf::exl3::Exl3W4A8MoeCombineI32Args ca{};
                ca.acc = acc_i32[sb]; ca.ovf_log = ovf_log[sb]; ca.ovf_row = ovf_row[sb]; ca.ovf_count = ovf_count;
                ca.wts = top_w; ca.shared = y_shared;
                ca.h = hc_h; ca.inject = hc_inj; ca.part_sq = hc_part_sq;
                ca.shared_kind = 2; ca.kind = 2;
                ca.M = (int)M; ca.top_k = 8; ca.wts_stride = (int)wts_stride;
                ca.D = (int)D; ca.streams = 4;
                ca.nb0 = (int)nb0; ca.nb_slice = (int)cur_nb; ca.m0 = 0;
                ca.h_row_stride = (int)h_row_stride; ca.h_stream_stride = (int)h_stream_stride;
                ca.slice_idx = (int)sidx; ca.reuse_mode = rmode;
                tf_exl3_w4a8_moe_combine_hc_i32<<<dim3((cur_nb + 3u) >> 2u, M, 1u), 128u, 0, comb_s>>>(ca);
            } else {
                const dim3 cg((cur_nb + 7u) >> 3u, M);
                if (out_is_f32)
                    q4_w10_w4a8_moe_combine_i32_k<1><<<cg, 256u, 0, comb_s>>>(
                        acc_i32[sb], ovf_log[sb], ovf_row[sb], ovf_count, y_shared, sh_gate, out, M, D, nb0, cur_nb, sidx, rmode);
                else
                    q4_w10_w4a8_moe_combine_i32_k<0><<<cg, 256u, 0, comb_s>>>(
                        acc_i32[sb], ovf_log[sb], ovf_row[sb], ovf_count, y_shared, sh_gate, out, M, D, nb0, cur_nb, sidx, rmode);
            }
            if (use_pp) (void)hipEventRecord(sc->wy_free[sb], comb_s);
        }
        if (use_pp) (void)hipStreamWaitEvent(stream, sc->wy_free[(n_slices - 1u) & 1u], 0);
    } else {
        tf::exl3::Exl3W4A8MoeDownArgs dna{};
        dna.xd_q = xd_q; dna.xd_scale = xd_sc; dna.xd_sum = xd_sm;
        dna.td_base = (const uint32_t *)exp_d_tr;
        dna.stride_e = (long long)(dn_stride_bytes / 4u);
        dna.stride_k = (long long)((D / 4u) * dn_halves);
        dna.stride_nb = (long long)(32u * dn_halves);
        dna.items = items; dna.item_count = item_count; dna.members = members;
        dna.svh_d = (const __half *)exp_d_svh;
        dna.y = y_routed; dna.y_kind = 2;
        dna.K = (int)inter_local; dna.D = (int)D; dna.item_start = 0;
        q4_launch_w4a8_moe_down(dn_halves, dna, dim3(D / 128u, max_items, 1u), stream);
        dim3 cg((D + 255u) / 256u, M);
        if (out_is_f32)
            q4_w10_w4a8_moe_combine_k<1><<<cg, 256u, 0, stream>>>(y_routed, top_w, y_shared, sh_gate, out, M, D);
        else
            q4_w10_w4a8_moe_combine_k<0><<<cg, 256u, 0, stream>>>(y_routed, top_w, y_shared, sh_gate, out, M, D);
    }
}

int q4_w10_w4a8_dense_hc(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    void *hc_h, const void *hc_inj, float *hc_part_sq,
    uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    uint32_t h_row_stride, uint32_t h_stream_stride,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (M < 128u || (K & 127u) != 0u || (N & 127u) != 0u) return 0;
    const size_t need_x = q4_w4a8_align256((size_t)M * K) + 2u * q4_w4a8_align256((size_t)M * sizeof(float));
    if (need_x > sc->arena_bytes) return 0;
    size_t off = 0u;
    int8_t *xq = (int8_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * K);
    float *xsc = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * sizeof(float));
    float *xsm = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * sizeof(float));

    tf::exl3::Exl3W4A8RotGroupArgs rga{};
    rga.x = x_bf16; rga.x_kind = 2;
    rga.suh[0] = (const __half *)suh_ptr;
    rga.xq[0] = xq; rga.x_scale[0] = xsc; rga.x_sum[0] = xsm;
    rga.count = 1; rga.M = (int)M; rga.K = (int)K; rga.m0 = 0;
    tf_exl3_w4a8_rot_in_group<<<M, 256u, 0, stream>>>(rga);

    uint8_t *prepack_buf = (off < sc->arena_bytes) ? (sc->arena + off) : nullptr;
    const size_t prepack_rem = (off < sc->arena_bytes) ? (sc->arena_bytes - off) : 0u;
    return q4_w10_ptw1_dense_hc(
        halves, xq, xsc, xsm, t_ptr, svh_ptr, hc_h, hc_inj, hc_part_sq,
        M, K, N, 4u, h_row_stride, h_stream_stride, prepack_buf, prepack_rem, stream);
}

int q4_w10_w4a8_dense_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    Q4W10Scratch *sc, hipStream_t stream
) {
    if (count < 1 || count > tf::exl3::kW8MaxGroup || M == 0u || (K & 127u) != 0u) return 0;
    if (halves != 4u && halves != 6u && halves != 8u && halves != 10u && halves != 12u && halves != 16u) return 0;
    uint32_t tot_nb = 0u;
    for (int i = 0; i < count; ++i) {
        if ((ns[i] & 127u) != 0u) return 0;
        tot_nb += ns[i] >> 7u;
    }
    const size_t need_per_mat = q4_w4a8_align256((size_t)M * K) + 2u * q4_w4a8_align256((size_t)M * sizeof(float));
    if (need_per_mat * (size_t)count > sc->arena_bytes) return 0;

    size_t off = 0u;
    tf::exl3::Exl3W4A8RotGroupArgs rga{};
    rga.x = x_bf16; rga.x_kind = 2;
    rga.count = count; rga.M = (int)M; rga.K = (int)K; rga.m0 = 0;

    tf::exl3::Exl3W4A8DenseGroupArgs dga{};
    dga.count = count; dga.M = (int)M; dga.K = (int)K; dga.m0 = 0; dga.m_count = (int)M; dga.nb0 = 0;

    const int8_t *xqs[tf::exl3::kW8MaxGroup];
    const float *xscs[tf::exl3::kW8MaxGroup];
    const float *xsms[tf::exl3::kW8MaxGroup];
    int y_kinds[tf::exl3::kW8MaxGroup];

    for (int i = 0; i < count; ++i) {
        int8_t *xq = (int8_t *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * K);
        float *xsc = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * sizeof(float));
        float *xsm = (float *)(sc->arena + off); off += q4_w4a8_align256((size_t)M * sizeof(float));
        rga.suh[i] = (const __half *)suh_ptrs[i];
        rga.xq[i] = xq; rga.x_scale[i] = xsc; rga.x_sum[i] = xsm;
        xqs[i] = xq; xscs[i] = xsc; xsms[i] = xsm;
        y_kinds[i] = y_is_f32[i] ? 0 : 2;
        dga.mats[i] = { xq, xsc, xsm, (const uint32_t *)t_ptrs[i],
                        (long long)((ns[i] / 4u) * halves), (long long)(32u * halves),
                        (const __half *)svh_ptrs[i], y_ptrs[i], y_kinds[i], (int)ns[i] };
    }
    tf_exl3_w4a8_rot_in_group<<<M, 256u, 0, stream>>>(rga);

    if (M >= 128u) {
        uint8_t *prepack_buf = (off < sc->arena_bytes) ? (sc->arena + off) : nullptr;
        const size_t prepack_rem = (off < sc->arena_bytes) ? (sc->arena_bytes - off) : 0u;
        if (q4_w10_ptw1_dense_group(
                halves, count, xqs, xscs, xsms, t_ptrs, svh_ptrs, y_ptrs, y_kinds, ns,
                M, K, prepack_buf, prepack_rem, stream)) {
            return 1;
        }
    }

    const uint32_t my = (M + (uint32_t)tf::exl3::kW8BM - 1u) / (uint32_t)tf::exl3::kW8BM;
    if (count == 1) {
        tf::exl3::Exl3W4A8DenseArgs da{};
        da.mat = dga.mats[0]; da.M = (int)M; da.K = (int)K; da.m0 = 0; da.m_count = (int)M; da.nb0 = 0;
        q4_launch_w4a8_dense(halves, da, dim3(tot_nb, my, 1u), stream);
    } else {
        q4_launch_w4a8_dense_group(halves, dga, dim3(tot_nb, my, 1u), stream);
    }
    return 1;
}
