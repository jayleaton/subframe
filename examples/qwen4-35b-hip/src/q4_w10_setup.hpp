/*
 * q4_w10_setup.hpp — Load-time packing, table construction, scratch alloc/free, and
 * dense EXL3 W4A8 dispatch helpers for the Wave 10 RDNA4 kernel modules.
 */
#ifndef Q4_W10_SETUP_HPP
#define Q4_W10_SETUP_HPP

#include "q4_hip_common.hpp"
#include "q4_w10_api.hpp"
#include "q4_hip_tiled_i8_w128_prefill.hpp"
#include "q4_safetensors.h"
#include "q4_hip_fast_load.hpp"
#include "q4_hip_hc_f16_load.hpp"
#include "../../qwen4-35b-hip-tp2/src/q4_tp2_shard.hpp"

#include <vector>

static inline void q4_w10_free_hc(Q4W10HcWeights *w) {
    if (w->slab) {
        (void)hipFree(w->slab);
    } else {
        if (w->dn_q)   (void)hipFree(w->dn_q);
        if (w->dn_sc)  (void)hipFree(w->dn_sc);
        if (w->up_q)   (void)hipFree(w->up_q);
        if (w->up_sc)  (void)hipFree(w->up_sc);
        if (w->dn_f16) (void)hipFree(w->dn_f16);
        if (w->up_f16) (void)hipFree(w->up_f16);
    }
    memset(w, 0, sizeof(*w));
}

static inline void q4_w10_free_moe_table(Q4W10MoeTable *t) {
    if (t->slab) {
        (void)hipFree(t->slab);
    } else {
        auto df = [](void *p) { if (p) (void)hipFree(p); };
        df(t->tp_g); df(t->tp_u); df(t->tp_d);
        df(t->k2_g); df(t->k2_u); df(t->k2_d);
        df(t->suh_g); df(t->suh_u); df(t->svh_g); df(t->svh_u);
        df(t->suh_d); df(t->svh_d);
    }
    memset(t, 0, sizeof(*t));
}

static inline void q4_w10_free_scratch(Q4W10Scratch *sc) {
    if (sc->hc_work)     (void)hipFree(sc->hc_work);
    if (sc->exl3_flags)  (void)hipFree(sc->exl3_flags);
    if (sc->sel_work)    (void)hipFree(sc->sel_work);
    if (sc->arena)       (void)hipFree(sc->arena);
    for (int i = 0; i < 2; ++i) {
        if (sc->wy_ready[i]) (void)hipEventDestroy(sc->wy_ready[i]);
        if (sc->wy_free[i])  (void)hipEventDestroy(sc->wy_free[i]);
    }
    if (sc->aux_stream)  (void)hipStreamDestroy(sc->aux_stream);
    memset(sc, 0, sizeof(*sc));
}

static SfStatus q4_w10_alloc_scratch(Q4W10Scratch *sc, char *err, size_t err_cap) {
    memset(sc, 0, sizeof(*sc));
    const size_t hc_bytes = 512u + 2u * 16u * 4128u * sizeof(float);
    const size_t fl_bytes = 16384u * sizeof(uint32_t);
    const size_t sel_bytes = 64u * 43072u;
    const size_t ar_bytes = 512u * 1024u * 1024u;
    Q4_HIP_CK(hipMalloc(&sc->hc_work, hc_bytes), err, err_cap);
    Q4_HIP_CK(hipMemset(sc->hc_work, 0, hc_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&sc->exl3_flags, fl_bytes), err, err_cap);
    Q4_HIP_CK(hipMemset(sc->exl3_flags, 0, fl_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&sc->sel_work, sel_bytes), err, err_cap);
    Q4_HIP_CK(hipMemset(sc->sel_work, 0, sel_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc((void **)&sc->arena, ar_bytes), err, err_cap);
    Q4_HIP_CK(hipStreamCreateWithFlags(&sc->aux_stream, hipStreamNonBlocking), err, err_cap);
    for (int i = 0; i < 2; ++i) {
        Q4_HIP_CK(hipEventCreateWithFlags(&sc->wy_ready[i], hipEventDisableTiming), err, err_cap);
        Q4_HIP_CK(hipEventCreateWithFlags(&sc->wy_free[i], hipEventDisableTiming), err, err_cap);
    }
    sc->arena_bytes = ar_bytes;
    return SF_OK;
}

[[maybe_unused]] static SfStatus q4_w10_load_hc_weights(
    const Q4StIndex *st, const char *prefix, int has_inject,
    Q4W10HcWeights *w, size_t *bytes, char *err, size_t err_cap
) {
    memset(w, 0, sizeof(*w));
    char key[256];
    Q4TensorView tv_dn{}, tv_up{}, tv_inj{};
    snprintf(key, sizeof(key), "%s.input_mix_weight_down.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_dn) || tv_dn.ndim != 2u
        || tv_dn.shape[0] != 256u || tv_dn.shape[1] != 8192u) return SF_OK;
    snprintf(key, sizeof(key), "%s.input_mix_weight_up.weight", prefix);
    if (!q4_st_find_lm(st, key, &tv_up) || tv_up.ndim != 2u
        || tv_up.shape[0] != 8192u || tv_up.shape[1] != 256u) return SF_OK;
    if (has_inject) {
        snprintf(key, sizeof(key), "%s.block_inject_weight.weight", prefix);
        if (!q4_st_find_lm(st, key, &tv_inj) || tv_inj.ndim != 2u
            || tv_inj.shape[0] != 4u || tv_inj.shape[1] != 8192u) return SF_OK;
    }

    const size_t n_down = has_inject ? 260u : 256u;
    std::vector<float> dn_f(n_down * 8192u);
    SfStatus s = q4_st_read_f32(&tv_dn, dn_f.data(), 256u * 8192u, 0);
    if (s != SF_OK) return s;
    if (has_inject) {
        s = q4_st_read_f32(&tv_inj, dn_f.data() + 256u * 8192u, 4u * 8192u, 0);
        if (s != SF_OK) return s;
    }
    std::vector<int8_t> dn_q_raw(n_down * 8192u), dn_q_pk(n_down * 8192u);
    std::vector<float> dn_sc(n_down * 64u);
    q4_w10_quant_per128_i8(dn_f.data(), dn_q_raw.data(), dn_sc.data(), n_down, 8192u);
    q4_w10_pack_down_w12(dn_q_raw.data(), dn_q_pk.data(), n_down);

    std::vector<float> up_f(8192u * 256u);
    s = q4_st_read_f32(&tv_up, up_f.data(), 8192u * 256u, 0);
    if (s != SF_OK) return s;
    std::vector<int8_t> up_q_raw(8192u * 256u), up_q_pk(8192u * 256u);
    std::vector<float> up_sc(8192u * 2u);
    q4_w10_quant_per128_i8(up_f.data(), up_q_raw.data(), up_sc.data(), 8192u, 256u);
    q4_w10_pack_up_w12(up_q_raw.data(), up_q_pk.data());

    void *p0 = nullptr, *p1 = nullptr, *p2 = nullptr, *p3 = nullptr;
    if ((s = q4_upload_raw(dn_q_pk.data(), dn_q_pk.size(), &p0, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(dn_sc.data(), dn_sc.size() * 4u, &p1, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(up_q_pk.data(), up_q_pk.size(), &p2, bytes, err, err_cap)) != SF_OK) return s;
    if ((s = q4_upload_raw(up_sc.data(), up_sc.size() * 4u, &p3, bytes, err, err_cap)) != SF_OK) return s;
    w->dn_q = (int8_t *)p0; w->dn_sc = (float *)p1;
    w->up_q = (int8_t *)p2; w->up_sc = (float *)p3;
    w->n_down = (uint32_t)n_down;
    return SF_OK;
}

static SfStatus q4_w10_build_moe_table(
    const Q4StIndex *st, uint32_t layer_id, uint32_t inter_local,
    Q4DevMoe *moe, size_t *bytes, char *err, size_t err_cap,
    hipStream_t stream = nullptr, Q4FastLoadCtx *fl = nullptr
) {
    auto up_tbl = [&](const void *src, size_t nb, void **dst) -> SfStatus {
        if (fl != nullptr && stream != nullptr) {
            return fl->upload_small_async(src, nb, dst, stream, bytes, err, err_cap);
        }
        return q4_upload_raw(src, nb, dst, bytes, err, err_cap);
    };
    /* Stack router[256, 2048] + shared_expert_gate[1, 2048] -> router257[257, 2048] F16/BF16 */
    char kr[256], ks[256];
    snprintf(kr, sizeof(kr), "layers.%u.mlp.gate.weight", layer_id);
    snprintf(ks, sizeof(ks), "layers.%u.mlp.shared_expert_gate.weight", layer_id);
    Q4TensorView vr{}, vs{};
    if (q4_st_find_lm(st, kr, &vr) && q4_st_find_lm(st, ks, &vs)
        && vr.dtype == vs.dtype && vr.shape[1] == vs.shape[1]) {
        const size_t n_real = (size_t)(vr.shape[0] + vs.shape[0]);
        const size_t n_pad = (n_real + 15u) & ~size_t(15u);
        const size_t row_bytes = (size_t)vr.shape[1] * 2u;
        std::vector<uint8_t> buf(n_pad * row_bytes, 0u);
        memcpy(buf.data(), vr.data, vr.nbytes);
        memcpy(buf.data() + vr.nbytes, vs.data, vs.nbytes);
        moe->router257.kind = (vr.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
        moe->router257.K = (uint32_t)vr.shape[1];
        moe->router257.N = (uint32_t)n_real;
        SfStatus s = up_tbl(buf.data(), buf.size(), &moe->router257.w);
        if (s != SF_OK) return s;
    }

    if (moe->sh_gate_proj.kind != Q4_PROJ_EXL3 || moe->sh_up_proj.kind != Q4_PROJ_EXL3
        || moe->sh_down_proj.kind != Q4_PROJ_EXL3) return SF_OK;

    const uint32_t E = moe->expert_count;
    const uint32_t N257 = E + 1u;
    const uint32_t D = 2048u;
    std::vector<uint64_t> tp_g(N257), tp_u(N257), tp_d(N257);
    std::vector<int32_t> k2_g(N257), k2_u(N257), k2_d(N257);
    for (uint32_t e = 0u; e < E; ++e) {
        tp_g[e] = (uint64_t)((uintptr_t)moe->exp_gate_trellis + (size_t)e * moe->gu_trellis_stride);
        tp_u[e] = (uint64_t)((uintptr_t)moe->exp_up_trellis + (size_t)e * moe->gu_trellis_stride);
        tp_d[e] = (uint64_t)((uintptr_t)moe->exp_dn_trellis + (size_t)e * moe->dn_trellis_stride);
        k2_g[e] = (int32_t)(moe->gu_k_bits * 2u);
        k2_u[e] = (int32_t)(moe->gu_k_bits * 2u);
        k2_d[e] = (int32_t)(moe->dn_k_bits * 2u);
    }
    tp_g[E] = (uint64_t)(uintptr_t)moe->sh_gate_proj.w;
    tp_u[E] = (uint64_t)(uintptr_t)moe->sh_up_proj.w;
    tp_d[E] = (uint64_t)(uintptr_t)moe->sh_down_proj.w;
    k2_g[E] = (int32_t)(moe->sh_gate_proj.k_bits * 2u);
    k2_u[E] = (int32_t)(moe->sh_up_proj.k_bits * 2u);
    k2_d[E] = (int32_t)(moe->sh_down_proj.k_bits * 2u);

    Q4W10MoeTable *t = &moe->w10;
    memset(t, 0, sizeof(*t));
    auto al256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t sz_tp = (size_t)N257 * 8u, sz_k2 = (size_t)N257 * 4u;
    const size_t sz_d = (size_t)N257 * D * 2u, sz_i = (size_t)N257 * inter_local * 2u;
    size_t off = 0u;
    auto res = [&](size_t nb) { size_t o = off; off += al256(nb); return o; };
    const size_t o_tpg = res(sz_tp), o_tpu = res(sz_tp), o_tpd = res(sz_tp);
    const size_t o_k2g = res(sz_k2), o_k2u = res(sz_k2), o_k2d = res(sz_k2);
    const size_t o_sg  = res(sz_d),  o_su  = res(sz_d),  o_vg  = res(sz_i);
    const size_t o_vu  = res(sz_i),  o_sd  = res(sz_i),  o_vd  = res(sz_d);
    Q4_HIP_CK(hipMalloc((void **)&t->slab, off), err, err_cap);
    if (bytes) *bytes += off;
    t->tp_g = (uint64_t *)(t->slab + o_tpg); t->tp_u = (uint64_t *)(t->slab + o_tpu); t->tp_d = (uint64_t *)(t->slab + o_tpd);
    t->k2_g = (int32_t *)(t->slab + o_k2g);  t->k2_u = (int32_t *)(t->slab + o_k2u);  t->k2_d = (int32_t *)(t->slab + o_k2d);
    t->suh_g = t->slab + o_sg; t->suh_u = t->slab + o_su; t->svh_g = t->slab + o_vg;
    t->svh_u = t->slab + o_vu; t->suh_d = t->slab + o_sd; t->svh_d = t->slab + o_vd;
    auto st_host = [&](const void *src, size_t nb, void *dst) -> SfStatus {
        if (fl != nullptr && stream != nullptr) return fl->stage_to_dev_async(src, nb, dst, stream, err, err_cap);
        Q4_HIP_CK(hipMemcpy(dst, src, nb, hipMemcpyHostToDevice), err, err_cap);
        return SF_OK;
    };
    auto cat_f16 = [&](const void *routed_dev, const void *shared_dev, size_t row_elems, void *d) -> SfStatus {
        const size_t rb = row_elems * 2u;
        if (stream != nullptr) {
            Q4_HIP_CK(hipMemcpyAsync(d, routed_dev, (size_t)E * rb, hipMemcpyDeviceToDevice, stream), err, err_cap);
            Q4_HIP_CK(hipMemcpyAsync((uint8_t *)d + (size_t)E * rb, shared_dev, rb, hipMemcpyDeviceToDevice, stream), err, err_cap);
        } else {
            Q4_HIP_CK(hipMemcpy(d, routed_dev, (size_t)E * rb, hipMemcpyDeviceToDevice), err, err_cap);
            Q4_HIP_CK(hipMemcpy((uint8_t *)d + (size_t)E * rb, shared_dev, rb, hipMemcpyDeviceToDevice), err, err_cap);
        }
        return SF_OK;
    };
    SfStatus s;
    if ((s = st_host(tp_g.data(), sz_tp, t->tp_g)) != SF_OK) return s;
    if ((s = st_host(tp_u.data(), sz_tp, t->tp_u)) != SF_OK) return s;
    if ((s = st_host(tp_d.data(), sz_tp, t->tp_d)) != SF_OK) return s;
    if ((s = st_host(k2_g.data(), sz_k2, t->k2_g)) != SF_OK) return s;
    if ((s = st_host(k2_u.data(), sz_k2, t->k2_u)) != SF_OK) return s;
    if ((s = st_host(k2_d.data(), sz_k2, t->k2_d)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_gate_suh, moe->sh_gate_proj.suh, D, t->suh_g)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_up_suh,   moe->sh_up_proj.suh,   D, t->suh_u)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_gate_svh, moe->sh_gate_proj.svh, inter_local, t->svh_g)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_up_svh,   moe->sh_up_proj.svh,   inter_local, t->svh_u)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_dn_suh,   moe->sh_down_proj.suh, inter_local, t->suh_d)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_dn_svh,   moe->sh_down_proj.svh, D, t->svh_d)) != SF_OK) return s;
    t->inter_local = inter_local;
    t->gu_halves = moe->gu_k_bits * 2u;
    t->dn_halves = moe->dn_k_bits * 2u;
    t->sh_gu_halves = moe->sh_gate_proj.k_bits * 2u;
    t->sh_dn_halves = moe->sh_down_proj.k_bits * 2u;
    t->ready = 1u;
    return SF_OK;
}

template <int OUT_F32>
static inline int q4_w10_try_dense_exl3(
    const uint16_t *x_bf16, const Q4DevProj *const *ps, void *const *outs,
    uint32_t count, uint32_t M, Q4W10Scratch *sc, hipStream_t stream
) {
    if (M == 0u || count == 0u || count > 4u || sc == nullptr || sc->arena == nullptr) return 0;
    const uint32_t K = ps[0]->K;
    if ((K & 127u) != 0u) return 0;
    if (M > 64u) {
        const Q4DevProj *w128_p[4];
        void *w128_y[4];
        uint32_t n_w128 = 0u, handled = 0u;
        uint8_t done[4] = {0, 0, 0, 0};
        for (uint32_t i = 0u; i < count; ++i) {
            if (ps[i]->K != K) return 0;
            if (ps[i]->kind == Q4_PROJ_INT8_W128_TILED) {
                w128_p[n_w128] = ps[i];
                w128_y[n_w128] = outs[i];
                ++n_w128;
                done[i] = 1u;
            }
        }
        if (n_w128 > 0u) {
            if (!q4_project_tiled_i8_w128_prefill<OUT_F32>(x_bf16, w128_p, w128_y, n_w128, M, sc, stream)) return 0;
            handled += n_w128;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            if (done[i] || ps[i]->kind != Q4_PROJ_EXL3 || (ps[i]->N & 127u) != 0u) continue;
            const uint32_t kb = ps[i]->k_bits;
            const void *t_ptrs[4], *suh_ptrs[4], *svh_ptrs[4];
            void *y_ptrs[4];
            uint32_t ns[4];
            int y_f32[4];
            int gc = 0;
            for (uint32_t j = i; j < count; ++j) {
                if (!done[j] && ps[j]->kind == Q4_PROJ_EXL3 && ps[j]->k_bits == kb && (ps[j]->N & 127u) == 0u) {
                    t_ptrs[gc] = ps[j]->w; suh_ptrs[gc] = ps[j]->suh; svh_ptrs[gc] = ps[j]->svh;
                    y_ptrs[gc] = outs[j]; ns[gc] = ps[j]->N; y_f32[gc] = OUT_F32;
                    done[j] = 1u; ++gc;
                }
            }
            if (gc > 0) {
#ifdef Q4_ENABLE_TP2
                if (!q4_w10_w4a8_dense_group(x_bf16, gc, t_ptrs, suh_ptrs, svh_ptrs,
                                             y_ptrs, ns, y_f32, kb * 2u, M, K, sc, stream)) return 0;
#else
                if (!q4_w10_mm_pr_prefill_group(x_bf16, gc, t_ptrs, suh_ptrs, svh_ptrs,
                                                y_ptrs, ns, y_f32, kb * 2u, M, K,
                                                sc->arena, sc->arena_bytes, stream)) return 0;
#endif
                handled += (uint32_t)gc;
            }
        }
        return (handled == count) ? 1 : 0;
    }
    const uint32_t kb = ps[0]->k_bits;
    if (ps[0]->kind != Q4_PROJ_EXL3) return 0;
    const void *t_ptrs[4], *suh_ptrs[4], *svh_ptrs[4];
    void *y_ptrs[4];
    uint32_t ns[4];
    uint32_t tot_nb = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        if (ps[i]->kind != Q4_PROJ_EXL3 || ps[i]->K != K || ps[i]->k_bits != kb || (ps[i]->N & 127u) != 0u)
            return 0;
        t_ptrs[i] = ps[i]->w; suh_ptrs[i] = ps[i]->suh; svh_ptrs[i] = ps[i]->svh;
        y_ptrs[i] = outs[i]; ns[i] = ps[i]->N;
        tot_nb += ps[i]->N >> 7u;
    }
    if (tot_nb <= 4096u) {
        return q4_w10_mm16_dense(x_bf16, (int)count, t_ptrs, suh_ptrs, svh_ptrs,
                                 y_ptrs, ns, OUT_F32, kb * 2u, M, K, sc, stream);
    }
    return 0;
}

#endif /* Q4_W10_SETUP_HPP */
