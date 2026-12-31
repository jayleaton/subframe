#pragma once
/*
 * q4_tp2_fast_load.hpp — Multi-threaded, double-buffered pinned-DMA TP=2 weight loader
 * with GPU HC INT8 quant+W12-pack, pre-allocated MoE staging, async projection uploads,
 * and progressive weight-shard page-cache eviction (POSIX_FADV_DONTNEED).
 */

#include "q4_hip_loader.hpp"
#include "q4_tp2_shard_prefetch.hpp"
#include "q4_tp2_hc_load.hpp"

extern "C" void q4_tp2_evict_shard_file(const char *model_dir, const char *filename);
extern "C" void q4_tp2_release_weight_shards(Q4StIndex *idx, const char *model_dir, int start_ple_prefetch);
extern "C" int q4_tp2_head_screen_build(
    const void *trellis, const void *suh, const void *svh,
    uint32_t halves, uint32_t K, uint32_t N, uint32_t max_rows,
    Q4W10HeadScreen *out, size_t *vram_bytes, hipStream_t stream);

struct Q4Tp2MoeStage {
    uint8_t   *buf[2];
    size_t     cap;
    hipEvent_t ev[2];
    uint8_t    armed[2];
    uint32_t   cur;
};

static SfStatus q4_tp2_fast_load_moe_experts(
    Q4Tp2LoadPool *pool, Q4Tp2MoeStage *st_buf, const Q4StIndex *st,
    uint32_t layer_id, uint32_t e_count, uint32_t tp_size, uint32_t tp_rank,
    Q4DevMoe *moe, size_t *bytes, hipStream_t stream, char *err, size_t err_cap
) {
    char key[256];
    Q4TensorView g0{}, d0{};
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.gate_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &g0)) { snprintf(err, err_cap, "missing %s", key); return SF_ERR_WEIGHTS; }
    snprintf(key, sizeof(key), "layers.%u.mlp.experts.0.down_proj.trellis", layer_id);
    if (!q4_st_find_lm(st, key, &d0)) { snprintf(err, err_cap, "missing %s", key); return SF_ERR_WEIGHTS; }

    const uint32_t kt_gu = (uint32_t)g0.shape[0], nt_gu_full = (uint32_t)g0.shape[1], nt_gu_loc = nt_gu_full / tp_size;
    const size_t gu_tb = (size_t)g0.shape[2] * 2u, gu_stride = g0.nbytes / tp_size, dn_stride = d0.nbytes / tp_size;
    const size_t k_f16 = 2048u * 2u, i_full = (size_t)nt_gu_full * 16u, i_f16 = (i_full / tp_size) * 2u;

    moe->expert_start = 0u; moe->expert_count = e_count;
    moe->gu_k_bits = (uint32_t)(g0.shape[2] / 16u); moe->dn_k_bits = (uint32_t)(d0.shape[2] / 16u);
    moe->gu_trellis_stride = gu_stride; moe->dn_trellis_stride = dn_stride;

    const uint32_t chunk_e = (e_count > 16u) ? 16u : e_count;
    const size_t sz_gt = gu_stride * e_count, sz_dt = dn_stride * e_count;
    const size_t sz_k = k_f16 * e_count, sz_i = i_f16 * e_count;
    const size_t ch_need = (gu_stride * 2u + dn_stride + k_f16 * 3u + i_f16 * 3u) * chunk_e;
    if (st_buf->cap < ch_need) {
        for (int b = 0; b < 2; ++b) {
            if (st_buf->armed[b]) { (void)hipEventSynchronize(st_buf->ev[b]); st_buf->armed[b] = 0u; }
            if (st_buf->buf[b] != nullptr) { (void)hipHostFree(st_buf->buf[b]); st_buf->buf[b] = nullptr; }
            Q4_HIP_CK(hipHostMalloc((void **)&st_buf->buf[b], ch_need, 0), err, err_cap);
        }
        st_buf->cap = ch_need;
    }

    auto alloc_dev = [&](void **dst, size_t nb) -> SfStatus {
        Q4_HIP_CK(hipMalloc(dst, nb), err, err_cap);
        if (bytes != nullptr) *bytes += nb;
        return SF_OK;
    };
    SfStatus s;
    if ((s = alloc_dev(&moe->exp_gate_trellis, sz_gt)) != SF_OK || (s = alloc_dev(&moe->exp_gate_suh, sz_k)) != SF_OK
        || (s = alloc_dev(&moe->exp_gate_svh, sz_i)) != SF_OK || (s = alloc_dev(&moe->exp_up_trellis, sz_gt)) != SF_OK
        || (s = alloc_dev(&moe->exp_up_suh, sz_k)) != SF_OK || (s = alloc_dev(&moe->exp_up_svh, sz_i)) != SF_OK
        || (s = alloc_dev(&moe->exp_dn_trellis, sz_dt)) != SF_OK || (s = alloc_dev(&moe->exp_dn_suh, sz_i)) != SF_OK
        || (s = alloc_dev(&moe->exp_dn_svh, sz_k)) != SF_OK) return s;

    struct MoeJob {
        const Q4StIndex *st;
        uint32_t layer_id, e0, tp_size, tp_rank, kt_gu, nt_gu_full, nt_gu_loc;
        size_t gu_tb, gu_stride, dn_stride, g0_nbytes, d0_nbytes, k_f16, i_full, i_f16;
        uint8_t *gt, *ut, *dt, *gs, *gv, *us, *uv, *ds, *dv;
        std::atomic<int> err_flag;
    };

    for (uint32_t e0 = 0u; e0 < e_count; e0 += chunk_e) {
        const uint32_t ec = ((e_count - e0) < chunk_e) ? (e_count - e0) : chunk_e;
        const size_t c_gt = gu_stride * ec, c_dt = dn_stride * ec, c_k = k_f16 * ec, c_i = i_f16 * ec;
        const uint32_t slot = st_buf->cur; st_buf->cur ^= 1u;
        if (st_buf->armed[slot]) { Q4_HIP_CK(hipEventSynchronize(st_buf->ev[slot]), err, err_cap); st_buf->armed[slot] = 0u; }
        uint8_t *gt = st_buf->buf[slot], *ut = gt + c_gt, *dt = ut + c_gt;
        uint8_t *gs = dt + c_dt, *gv = gs + c_k, *us = gv + c_i, *uv = us + c_k, *ds = uv + c_i, *dv = ds + c_i;
        MoeJob mj{ st, layer_id, e0, tp_size, tp_rank, kt_gu, nt_gu_full, nt_gu_loc,
                   gu_tb, gu_stride, dn_stride, g0.nbytes, d0.nbytes, k_f16, i_full, i_f16,
                   gt, ut, dt, gs, gv, us, uv, ds, dv, {0} };
        pool->run(ec, [](void *c, uint32_t idx, uint32_t) {
            MoeJob *j = static_cast<MoeJob *>(c);
            if (j->err_flag.load(std::memory_order_relaxed) != 0) return;
            const uint32_t e = j->e0 + idx;
            char kbuf[256]; Q4TensorView tv{};
            auto find_p = [&](const char *proj, const char *part, size_t expect) -> bool {
                snprintf(kbuf, sizeof(kbuf), "layers.%u.mlp.experts.%u.%s.%s", j->layer_id, e, proj, part);
                return q4_st_find_lm(j->st, kbuf, &tv) && tv.nbytes == expect;
            };
            auto copy_gu = [&](const char *proj, uint8_t *dst) -> bool {
                if (!find_p(proj, "trellis", j->g0_nbytes)) return false;
                if (j->tp_size == 1u) { memcpy(dst, tv.data, j->gu_stride); return true; }
                const size_t row_b = (size_t)j->nt_gu_loc * j->gu_tb;
                for (uint32_t kt = 0u; kt < j->kt_gu; ++kt) {
                    const uint8_t *src = tv.data + ((size_t)kt * j->nt_gu_full + j->tp_rank * j->nt_gu_loc) * j->gu_tb;
                    memcpy(dst + (size_t)kt * row_b, src, row_b);
                }
                return true;
            };
            if (!copy_gu("gate_proj", j->gt + (size_t)idx * j->gu_stride) || !find_p("gate_proj", "suh", j->k_f16)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->gs + (size_t)idx * j->k_f16, tv.data, j->k_f16);
            if (!find_p("gate_proj", "svh", j->i_full * 2u)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->gv + (size_t)idx * j->i_f16, tv.data + j->tp_rank * j->i_f16, j->i_f16);
            if (!copy_gu("up_proj", j->ut + (size_t)idx * j->gu_stride) || !find_p("up_proj", "suh", j->k_f16)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->us + (size_t)idx * j->k_f16, tv.data, j->k_f16);
            if (!find_p("up_proj", "svh", j->i_full * 2u)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->uv + (size_t)idx * j->i_f16, tv.data + j->tp_rank * j->i_f16, j->i_f16);
            if (!find_p("down_proj", "trellis", j->d0_nbytes)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->dt + (size_t)idx * j->dn_stride, tv.data + j->tp_rank * j->dn_stride, j->dn_stride);
            if (!find_p("down_proj", "suh", j->i_full * 2u)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->ds + (size_t)idx * j->i_f16, tv.data + j->tp_rank * j->i_f16, j->i_f16);
            if (!find_p("down_proj", "svh", j->k_f16)) { j->err_flag.store(1, std::memory_order_relaxed); return; }
            memcpy(j->dv + (size_t)idx * j->k_f16, tv.data, j->k_f16);
        }, &mj);
        if (mj.err_flag.load(std::memory_order_relaxed) != 0) {
            snprintf(err, err_cap, "missing/size-mismatch MoE expert tensor in layer %u", layer_id);
            return SF_ERR_WEIGHTS;
        }
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_gate_trellis + (size_t)e0 * gu_stride, gt, c_gt, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_gate_suh + (size_t)e0 * k_f16, gs, c_k, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_gate_svh + (size_t)e0 * i_f16, gv, c_i, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_up_trellis + (size_t)e0 * gu_stride, ut, c_gt, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_up_suh + (size_t)e0 * k_f16, us, c_k, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_up_svh + (size_t)e0 * i_f16, uv, c_i, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_dn_trellis + (size_t)e0 * dn_stride, dt, c_dt, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_dn_suh + (size_t)e0 * i_f16, ds, c_i, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)moe->exp_dn_svh + (size_t)e0 * k_f16, dv, c_k, hipMemcpyHostToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipEventRecord(st_buf->ev[slot], stream), err, err_cap);
        st_buf->armed[slot] = 1u;
    }
    return SF_OK;
}

static SfStatus q4_tp2_fast_build_moe_table(
    Q4Tp2HcScratch *hs, const Q4StIndex *st, uint32_t layer_id, uint32_t inter_local,
    Q4DevMoe *moe, size_t *bytes, hipStream_t stream, char *err, size_t err_cap
) {
    auto stage_up = [&](const void *src, size_t nb, void **out_dev) -> SfStatus {
        uint8_t *tcur = nullptr;
        SfStatus st_u = hs->tbl.acquire(nb, stream, &tcur, err, err_cap);
        if (st_u != SF_OK) return st_u;
        memcpy(tcur, src, nb);
        return q4_tp2_fast_upload_async(tcur, nb, out_dev, bytes, stream, err, err_cap);
    };
    char kr[256], ks[256];
    snprintf(kr, sizeof(kr), "layers.%u.mlp.gate.weight", layer_id);
    snprintf(ks, sizeof(ks), "layers.%u.mlp.shared_expert_gate.weight", layer_id);
    Q4TensorView vr{}, vs{};
    if (q4_st_find_lm(st, kr, &vr) && q4_st_find_lm(st, ks, &vs)
        && vr.dtype == vs.dtype && vr.shape[1] == vs.shape[1]) {
        const size_t n_real = (size_t)(vr.shape[0] + vs.shape[0]), n_pad = (n_real + 15u) & ~size_t(15u);
        const size_t rsz = n_pad * (size_t)vr.shape[1] * 2u;
        uint8_t *tcur = nullptr;
        SfStatus s = hs->tbl.acquire(rsz, stream, &tcur, err, err_cap);
        if (s != SF_OK) return s;
        memset(tcur, 0, rsz);
        memcpy(tcur, vr.data, vr.nbytes);
        memcpy(tcur + vr.nbytes, vs.data, vs.nbytes);
        moe->router257.kind = (vr.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
        moe->router257.K = (uint32_t)vr.shape[1]; moe->router257.N = (uint32_t)n_real;
        if ((s = q4_tp2_fast_upload_async(tcur, rsz, &moe->router257.w, bytes, stream, err, err_cap)) != SF_OK) return s;
    }
    if (moe->sh_gate_proj.kind != Q4_PROJ_EXL3 || moe->sh_up_proj.kind != Q4_PROJ_EXL3
        || moe->sh_down_proj.kind != Q4_PROJ_EXL3) return SF_OK;

    const uint32_t E = moe->expert_count, N257 = E + 1u, D = 2048u;
    std::vector<uint64_t> tp_g(N257), tp_u(N257), tp_d(N257);
    std::vector<int32_t> k2_g(N257), k2_u(N257), k2_d(N257);
    for (uint32_t e = 0u; e < E; ++e) {
        tp_g[e] = (uint64_t)((uintptr_t)moe->exp_gate_trellis + (size_t)e * moe->gu_trellis_stride);
        tp_u[e] = (uint64_t)((uintptr_t)moe->exp_up_trellis + (size_t)e * moe->gu_trellis_stride);
        tp_d[e] = (uint64_t)((uintptr_t)moe->exp_dn_trellis + (size_t)e * moe->dn_trellis_stride);
        k2_g[e] = k2_u[e] = (int32_t)(moe->gu_k_bits * 2u);
        k2_d[e] = (int32_t)(moe->dn_k_bits * 2u);
    }
    tp_g[E] = (uint64_t)(uintptr_t)moe->sh_gate_proj.w; k2_g[E] = (int32_t)(moe->sh_gate_proj.k_bits * 2u);
    tp_u[E] = (uint64_t)(uintptr_t)moe->sh_up_proj.w;   k2_u[E] = (int32_t)(moe->sh_up_proj.k_bits * 2u);
    tp_d[E] = (uint64_t)(uintptr_t)moe->sh_down_proj.w; k2_d[E] = (int32_t)(moe->sh_down_proj.k_bits * 2u);

    Q4W10MoeTable *t = &moe->w10; memset(t, 0, sizeof(*t));
    auto cat_f16 = [&](const void *r_dev, const void *s_dev, size_t elems, void **out_dev) -> SfStatus {
        const size_t rb = elems * 2u; void *d = nullptr;
        Q4_HIP_CK(hipMalloc(&d, (size_t)N257 * rb), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d, r_dev, (size_t)E * rb, hipMemcpyDeviceToDevice, stream), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync((uint8_t *)d + (size_t)E * rb, s_dev, rb, hipMemcpyDeviceToDevice, stream), err, err_cap);
        *out_dev = d; if (bytes) *bytes += (size_t)N257 * rb;
        return SF_OK;
    };
    SfStatus s; void *p = nullptr;
    if ((s = stage_up(tp_g.data(), N257 * 8u, &p)) != SF_OK) return s; t->tp_g = (uint64_t *)p;
    if ((s = stage_up(tp_u.data(), N257 * 8u, &p)) != SF_OK) return s; t->tp_u = (uint64_t *)p;
    if ((s = stage_up(tp_d.data(), N257 * 8u, &p)) != SF_OK) return s; t->tp_d = (uint64_t *)p;
    if ((s = stage_up(k2_g.data(), N257 * 4u, &p)) != SF_OK) return s; t->k2_g = (int32_t *)p;
    if ((s = stage_up(k2_u.data(), N257 * 4u, &p)) != SF_OK) return s; t->k2_u = (int32_t *)p;
    if ((s = stage_up(k2_d.data(), N257 * 4u, &p)) != SF_OK) return s; t->k2_d = (int32_t *)p;
    if ((s = cat_f16(moe->exp_gate_suh, moe->sh_gate_proj.suh, D, &t->suh_g)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_up_suh,   moe->sh_up_proj.suh,   D, &t->suh_u)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_gate_svh, moe->sh_gate_proj.svh, inter_local, &t->svh_g)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_up_svh,   moe->sh_up_proj.svh,   inter_local, &t->svh_u)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_dn_suh,   moe->sh_down_proj.suh, inter_local, &t->suh_d)) != SF_OK) return s;
    if ((s = cat_f16(moe->exp_dn_svh,   moe->sh_down_proj.svh, D, &t->svh_d)) != SF_OK) return s;
    t->inter_local = inter_local;
    t->gu_halves = moe->gu_k_bits * 2u; t->dn_halves = moe->dn_k_bits * 2u;
    t->sh_gu_halves = moe->sh_gate_proj.k_bits * 2u; t->sh_dn_halves = moe->sh_down_proj.k_bits * 2u;
    t->ready = 1u;
    return SF_OK;
}

static SfStatus q4_tp2_fast_load_all_weights(
    Q4Backend *be, const char *model_dir, Q4StIndex *st, char *err, size_t err_cap
) {
    if (be->topo.tp_size <= 1u || be->topo.pp_size > 1u || st == nullptr)
        return q4_hip_load_all_weights(be, model_dir, st, err, err_cap);

    Q4Tp2ShardPfState pf;
    const int is_r0 = (be->topo.tp_rank == 0u) ? 1 : 0;
    q4_tp2_shard_pf_start(&pf, st, model_dir, be->cfg.num_layers, is_r0);

    const uint32_t tp = be->topo.tp_size, rank = be->topo.tp_rank;
    size_t *vb = &be->weight_vram_bytes; *vb = 0u;

    Q4Tp2LoadPool pool; pool.init();
    Q4Tp2HcScratch hs{};
    Q4Tp2MoeStage mstage{};
    float *d_wtmp = nullptr; size_t d_wtmp_cap = 0u;
    hipEvent_t w128_ev[2] = { nullptr, nullptr };
    void *w128_old[2][24]; int w128_n[2] = { 0, 0 }; uint8_t w128_armed[2] = { 0u, 0u };
    Q4Tp2P4State *p4_early = nullptr;
    SfStatus s = hs.init(err, err_cap);
    if (s != SF_OK) goto done;
    if (hipEventCreateWithFlags(&mstage.ev[0], hipEventDisableTiming) != hipSuccess
        || hipEventCreateWithFlags(&mstage.ev[1], hipEventDisableTiming) != hipSuccess
        || hipEventCreateWithFlags(&w128_ev[0], hipEventDisableTiming) != hipSuccess
        || hipEventCreateWithFlags(&w128_ev[1], hipEventDisableTiming) != hipSuccess) { s = SF_ERR_BACKEND; goto done; }
    if (be->comm.enabled && be->cfg.num_layers <= 64u && be->comm.p4_state == nullptr) {
        p4_early = (Q4Tp2P4State *)calloc(1u, sizeof(Q4Tp2P4State));
        if (p4_early != nullptr) {
            p4_early->num_layers = be->cfg.num_layers;
            be->comm.p4_state = p4_early;
            be->comm.p4_cleanup = q4_tp2_p4_state_destroy;
        }
    }

    {   /* Pre-scan max 16-expert MoE staging chunk (16x smaller hipHostMalloc & finer intra-layer DMA overlap!). */
        size_t max_moe_need = 0u;
        const size_t e_c = (be->cfg.num_experts > 16u) ? 16u : be->cfg.num_experts;
        for (uint32_t i = be->layer_start; i < be->layer_end; ++i) {
            char kbuf[256]; Q4TensorView g0{}, d0{};
            snprintf(kbuf, sizeof(kbuf), "layers.%u.mlp.experts.0.gate_proj.trellis", i);
            if (!q4_st_find_lm(st, kbuf, &g0)) continue;
            snprintf(kbuf, sizeof(kbuf), "layers.%u.mlp.experts.0.down_proj.trellis", i);
            if (!q4_st_find_lm(st, kbuf, &d0)) continue;
            const size_t gu_s = g0.nbytes / tp, dn_s = d0.nbytes / tp;
            const size_t i_f16 = ((size_t)g0.shape[1] * 16u / tp) * 2u;
            const size_t need = (gu_s * 2u + dn_s + (2048u * 2u) * 3u + i_f16 * 3u) * e_c;
            if (need > max_moe_need) max_moe_need = need;
        }
        if (max_moe_need > 0u) {
            for (int b = 0; b < 2; ++b)
                if (hipHostMalloc((void **)&mstage.buf[b], max_moe_need, 0) != hipSuccess) { s = SF_ERR_BACKEND; goto done; }
            mstage.cap = max_moe_need;
        }
    }

    {   /* 1. Embeddings (async chunked pinned DMA) */
        Q4TensorView tv_emb{}, tv_esc{};
        if (q4_st_find_lm(st, "embed_tokens.int8_w32", &tv_emb) && q4_st_find_lm(st, "embed_tokens.int8_w32_scales", &tv_esc)) {
            be->embed_kind = Q4_PROJ_INT8_W32;
            if ((s = q4_tp2_fast_upload_raw_chunked(&pool, &hs.proj, tv_emb.data, tv_emb.nbytes, &be->embed_w, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            if ((s = q4_tp2_fast_upload_raw_chunked(&pool, &hs.proj, tv_esc.data, tv_esc.nbytes, &be->embed_scales, vb, be->stream, err, err_cap)) != SF_OK) goto done;
        } else if (q4_st_find_lm(st, "embed_tokens.weight", &tv_emb)) {
            be->embed_kind = Q4_PROJ_BF16;
            if ((s = q4_tp2_fast_upload_raw_chunked(&pool, &hs.proj, tv_emb.data, tv_emb.nbytes, &be->embed_w, vb, be->stream, err, err_cap)) != SF_OK) goto done;
        } else { snprintf(err, err_cap, "missing embed_tokens"); s = SF_ERR_WEIGHTS; goto done; }
    }

    {   /* 2. PLE (upload raw BF16/F16 async; direct GPU -> INT8_W32_TILED in init_w128_and_p4!) */
        uint32_t ple_lid = be->cfg.ple.layer_id;
        char k1[256], k2[256]; Q4TensorView probe{};
        snprintf(k1, sizeof(k1), "layers.%u.ple.key_proj.weight", ple_lid);
        if (!q4_st_find_lm(st, k1, &probe) && ple_lid > 0u) {
            snprintf(k1, sizeof(k1), "layers.%u.ple.key_proj.weight", ple_lid - 1u);
            if (q4_st_find_lm(st, k1, &probe)) ple_lid = ple_lid - 1u;
        }
        if (be->topo.pp_rank == 0u && st->ple_num_shards > 0u && q4_st_find_lm(st, k1, &probe)) {
            be->ple.enabled = 1u; be->ple.layer_id = ple_lid;
            snprintf(k2, sizeof(k2), "layers.%u.ple.value_proj.weight", ple_lid);
            Q4TensorView va{}, vb_tv{};
            if (!q4_st_find_lm(st, k1, &va) || !q4_st_find_lm(st, k2, &vb_tv) || va.dtype != vb_tv.dtype || va.shape[1] != vb_tv.shape[1]) {
                snprintf(err, err_cap, "missing/mismatched PLE kv_proj"); s = SF_ERR_WEIGHTS; goto done;
            }
            const size_t tot_kv = va.nbytes + vb_tv.nbytes;
            void *dkv = nullptr;
            if (hipMalloc(&dkv, tot_kv) != hipSuccess) { s = SF_ERR_BACKEND; goto done; }
            auto up_part = [&](const uint8_t *src_p, size_t nb_p, size_t dst_off) -> SfStatus {
                const size_t max_ch = hs.proj.cap >> 1u;
                for (size_t o = 0u; o < nb_p; ) {
                    const size_t tk = ((nb_p - o) < max_ch) ? (nb_p - o) : max_ch;
                    uint8_t *stg = nullptr;
                    SfStatus st_a = hs.proj.acquire(tk, be->stream, &stg, err, err_cap);
                    if (st_a != SF_OK) return st_a;
                    struct Pj { const uint8_t *s; uint8_t *d; size_t n; } pj{ src_p + o, stg, tk };
                    pool.run(8u, [](void *c, uint32_t i, uint32_t n) {
                        Pj *j = static_cast<Pj *>(c);
                        const size_t b0 = (j->n * i) / n, b1 = (j->n * (i + 1u)) / n;
                        if (b1 > b0) memcpy(j->d + b0, j->s + b0, b1 - b0);
                    }, &pj);
                    Q4_HIP_CK(hipMemcpyAsync((uint8_t *)dkv + dst_off + o, stg, tk, hipMemcpyHostToDevice, be->stream), err, err_cap);
                    o += tk;
                }
                return SF_OK;
            };
            if ((s = up_part(va.data, va.nbytes, 0u)) != SF_OK
                || (s = up_part(vb_tv.data, vb_tv.nbytes, va.nbytes)) != SF_OK) { (void)hipFree(dkv); goto done; }
            memset(&be->ple.kv_proj, 0, sizeof(be->ple.kv_proj));
            be->ple.kv_proj.kind = (va.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
            be->ple.kv_proj.K = (uint32_t)va.shape[1];
            be->ple.kv_proj.N = (uint32_t)(va.shape[0] + vb_tv.shape[0]);
            be->ple.kv_proj.w = dkv;
            *vb += tot_kv;
            if ((be->ple.kv_proj.N & 15u) == 0u && (be->ple.kv_proj.K & 127u) == 0u) {
                void *nw = nullptr, *ns = nullptr;
                const size_t wb = (size_t)be->ple.kv_proj.N * be->ple.kv_proj.K;
                const size_t sb = (size_t)be->ple.kv_proj.N * (be->ple.kv_proj.K >> 5u) * 2u;
                if (hipMalloc(&nw, wb) == hipSuccess && hipMalloc(&ns, sb) == hipSuccess) {
                    q4_tp2_pack_half_to_tiled_i8_k<<<dim3(be->ple.kv_proj.N >> 4u, be->ple.kv_proj.K >> 7u), 128, 0, be->stream>>>(
                        (const uint16_t *)dkv, (uint64_t *)nw, (uint16_t *)ns, be->ple.kv_proj.K,
                        (be->ple.kv_proj.kind == Q4_PROJ_F16) ? 1 : 0);
                    w128_old[0][w128_n[0]++] = dkv;
                    *vb = *vb + wb + sb - tot_kv;
                    be->ple.kv_proj.w = nw; be->ple.kv_proj.suh = ns; be->ple.kv_proj.svh = nullptr;
                    be->ple.kv_proj.k_bits = 0u; be->ple.kv_proj.kind = Q4_PROJ_INT8_W32_TILED;
                } else { if (nw) (void)hipFree(nw); if (ns) (void)hipFree(ns); }
            }
            snprintf(k1, sizeof(k1), "layers.%u.ple.norm_key.weight", ple_lid);
            if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, k1, 0u, 8192u, 1, &be->ple.key_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(k1, sizeof(k1), "layers.%u.ple.norm_query.weight", ple_lid);
            if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, k1, 0u, 8192u, 1, &be->ple.query_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(k1, sizeof(k1), "layers.%u.ple.norm_conv.weight", ple_lid);
            if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, k1, 0u, 8192u, 1, &be->ple.conv_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(k1, sizeof(k1), "layers.%u.ple.conv1d.weight", ple_lid);
            if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, k1, 0u, 8192u * 4u, 0, &be->ple.conv_w, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            be->st_ref = st;
        }
    }

    {   /* 3. All 40 Hybrid Layers */
        uint32_t gdn_idx = 0u, qsa_idx = 0u;
        for (uint32_t i = be->layer_start; i < be->layer_end; ++i) {
            Q4DevLayer *L = &be->layers[i];
            L->is_full_attn = (be->cfg.layer_types[i] == Q4_LAYER_FULL_QSA) ? 1u : 0u;
            L->type_index = L->is_full_attn ? qsa_idx++ : gdn_idx++;
            char pfx[128];
            snprintf(pfx, sizeof(pfx), "layers.%u.attn_hyper_connection", i);
            if ((s = q4_tp2_fast_load_hc(&pool, &hs, st, pfx, 1, &L->ahc, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(pfx, sizeof(pfx), "layers.%u.mlp_hyper_connection", i);
            if ((s = q4_tp2_fast_load_hc(&pool, &hs, st, pfx, 1, &L->mhc, vb, be->stream, err, err_cap)) != SF_OK) goto done;

            if (!L->is_full_attn) {
                Q4SliceSpan qkv_sp[3] = { { rank * be->gdn_kw, be->gdn_kw }, { 2048u + rank * be->gdn_kw, be->gdn_kw }, { 4096u + rank * be->gdn_vw, be->gdn_vw } };
                Q4SliceSpan z_sp = { rank * be->gdn_vw, be->gdn_vw }, ab_sp = { rank * be->gdn_v_heads, be->gdn_v_heads };
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_qkv", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, qkv_sp, 3u, 0u, 0u, &L->gdn.in_qkv, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_z", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &z_sp, 1u, 0u, 0u, &L->gdn.in_z, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_a", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &ab_sp, 1u, 0u, 0u, &L->gdn.in_a, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.in_proj_b", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &ab_sp, 1u, 0u, 0u, &L->gdn.in_b, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.out_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, rank * be->gdn_vw, be->gdn_vw, &L->gdn.out_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.conv1d.weight", i);
                Q4TensorView tv_c{};
                if (!q4_st_find_lm(st, pfx, &tv_c)) { snprintf(err, err_cap, "missing %s", pfx); s = SF_ERR_WEIGHTS; goto done; }
                std::vector<float> cf(8192u * 4u);
                if ((s = q4_st_read_f32(&tv_c, cf.data(), 8192u * 4u, 0)) != SF_OK) goto done;
                uint8_t *cstg = nullptr;
                const size_t cbytes = (size_t)be->gdn_conv_ch * 4u * sizeof(float);
                if ((s = hs.tbl.acquire(cbytes, be->stream, &cstg, err, err_cap)) != SF_OK) goto done;
                float *cl = reinterpret_cast<float *>(cstg);
                size_t dst = 0u;
                for (int b = 0; b < 3; ++b) {
                    memcpy(cl + dst * 4u, cf.data() + (size_t)qkv_sp[b].start * 4u, (size_t)qkv_sp[b].count * 4u * sizeof(float));
                    dst += qkv_sp[b].count;
                }
                void *dc = nullptr;
                if ((s = q4_tp2_fast_upload_async(cstg, cbytes, &dc, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                L->gdn.conv_w = (float *)dc;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.A_log", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.a_log, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.dt_bias", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, rank * be->gdn_v_heads, be->gdn_v_heads, 0, &L->gdn.dt_bias, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.linear_attn.norm.weight", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, 0u, 128u, 0, &L->gdn.norm_w, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            } else {
                Q4SliceSpan q_sp = { rank * be->qsa_q_heads * 512u, be->qsa_q_heads * 512u }, kv_sp = { rank * be->qsa_kv_heads * 256u, be->qsa_kv_heads * 256u };
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &q_sp, 1u, 0u, 0u, &L->qsa.q_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &kv_sp, 1u, 0u, 0u, &L->qsa.k_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.v_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &kv_sp, 1u, 0u, 0u, &L->qsa.v_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.o_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, rank * be->qsa_q_heads * 256u, be->qsa_q_heads * 256u, &L->qsa.o_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.index_qk_proj", i);
                if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, 0u, 0u, &L->qsa.idx_qkv, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.q_norm.weight", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, 0u, 256u, 1, &L->qsa.q_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.k_norm.weight", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, 0u, 256u, 1, &L->qsa.k_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.q_layernorm.weight", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, 0u, 128u, 1, &L->qsa.iq_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                snprintf(pfx, sizeof(pfx), "layers.%u.self_attn.indexer.k_layernorm.weight", i);
                if ((s = q4_tp2_fast_upload_f32_vec(&hs.tbl, st, pfx, 0u, 128u, 1, &L->qsa.ik_norm, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            }

            snprintf(pfx, sizeof(pfx), "layers.%u.mlp.gate", i);
            if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.router, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert_gate", i);
            if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, 0u, 0u, &L->moe.sh_gate, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            Q4SliceSpan sh_sp = { rank * be->sh_inter_local, be->sh_inter_local };
            snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.gate_proj", i);
            if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &sh_sp, 1u, 0u, 0u, &L->moe.sh_gate_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.up_proj", i);
            if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, &sh_sp, 1u, 0u, 0u, &L->moe.sh_up_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            snprintf(pfx, sizeof(pfx), "layers.%u.mlp.shared_expert.down_proj", i);
            if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, pfx, 1, nullptr, 0u, rank * be->sh_inter_local, be->sh_inter_local, &L->moe.sh_down_proj, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            if ((s = q4_tp2_fast_load_moe_experts(&pool, &mstage, st, i, be->cfg.num_experts, tp, rank, &L->moe, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            if ((s = q4_tp2_fast_build_moe_table(&hs, st, i, be->sh_inter_local, &L->moe, vb, be->stream, err, err_cap)) != SF_OK) goto done;
            {   /* Overlap per-layer EXL3->W128 + sh_w128 GPU conversion with next layer NVMe/CPU copy! */
                const uint32_t ws = i & 1u;
                if (w128_armed[ws]) {
                    Q4_HIP_CK(hipEventSynchronize(w128_ev[ws]), err, err_cap);
                    for (int k = 0; k < w128_n[ws]; ++k) if (w128_old[ws][k] != nullptr) (void)hipFree(w128_old[ws][k]);
                    w128_n[ws] = 0; w128_armed[ws] = 0u;
                }
                Q4DevProj *ps[5]; int np = 0;
                if (!L->is_full_attn) { ps[np++] = &L->gdn.in_qkv; ps[np++] = &L->gdn.in_z; ps[np++] = &L->gdn.out_proj; }
                else { ps[np++] = &L->qsa.q_proj; ps[np++] = &L->qsa.k_proj; ps[np++] = &L->qsa.v_proj; ps[np++] = &L->qsa.o_proj; ps[np++] = &L->qsa.idx_qkv; }
                for (int j = 0; j < np; ++j)
                    if ((s = q4_tp2_convert_proj_to_w128(ps[j], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap, w128_old[ws], &w128_n[ws])) != SF_OK) goto done;
                if (p4_early != nullptr && L->moe.sh_gate_proj.kind == Q4_PROJ_EXL3 && L->moe.sh_gate_proj.k_bits == 8u
                    && L->moe.sh_up_proj.kind == Q4_PROJ_EXL3 && L->moe.sh_up_proj.k_bits == 8u
                    && L->moe.sh_down_proj.kind == Q4_PROJ_EXL3 && L->moe.sh_down_proj.k_bits == 8u) {
                    if ((s = q4_tp2_clone_exl3_to_w128(&L->moe.sh_gate_proj, &p4_early->sh_w128[i][0], &p4_early->sh_w128[i][1], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK
                        || (s = q4_tp2_clone_exl3_to_w128(&L->moe.sh_up_proj, &p4_early->sh_w128[i][2], &p4_early->sh_w128[i][3], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK
                        || (s = q4_tp2_clone_exl3_to_w128(&L->moe.sh_down_proj, &p4_early->sh_w128[i][4], &p4_early->sh_w128[i][5], &d_wtmp, &d_wtmp_cap, vb, be->stream, err, err_cap)) != SF_OK) goto done;
                }
                if (hipEventRecord(w128_ev[ws], be->stream) != hipSuccess) { s = SF_ERR_BACKEND; goto done; }
                w128_armed[ws] = 1u;
            }
            q4_tp2_shard_pf_step(&pf, i, is_r0);
        }
    }

    if (be->has_lm_head) {
        if ((s = q4_tp2_fast_load_hc(&pool, &hs, st, "hyper_connection_mixer", 0, &be->final_hc, vb, be->stream, err, err_cap)) != SF_OK) goto done;
        Q4SliceSpan lm_sp = { be->vocab_start, be->vocab_local };
        if ((s = q4_tp2_fast_upload_proj(&pool, &hs.proj, st, "lm_head", 0, &lm_sp, 1u, 0u, 0u, &be->lm_head, vb, be->stream, err, err_cap)) != SF_OK) goto done;
    }

    if (hipStreamSynchronize(be->stream) != hipSuccess) s = SF_ERR_BACKEND;

done:
    if (w128_n[0] > 0 || w128_n[1] > 0) (void)hipStreamSynchronize(be->stream);
    for (int b = 0; b < 2; ++b) {
        if (w128_armed[b]) (void)hipEventSynchronize(w128_ev[b]);
        for (int k = 0; k < w128_n[b]; ++k) if (w128_old[b][k] != nullptr) (void)hipFree(w128_old[b][k]);
        if (w128_ev[b] != nullptr) (void)hipEventDestroy(w128_ev[b]);
        if (mstage.armed[b]) (void)hipEventSynchronize(mstage.ev[b]);
        if (mstage.ev[b] != nullptr) (void)hipEventDestroy(mstage.ev[b]);
        if (mstage.buf[b] != nullptr) (void)hipHostFree(mstage.buf[b]);
    }
    if (d_wtmp != nullptr) (void)hipFree(d_wtmp);
    hs.destroy();
    pool.destroy();
    q4_tp2_shard_pf_stop(&pf);
    if (s == SF_OK) q4_tp2_release_weight_shards(st, is_r0 ? model_dir : nullptr, 0);
    return s;
}

/* Single-shot 8192-row TP=2 scratch allocator (eliminates double-alloc of 512 MiB arena + 26 buffers). */
static SfStatus q4_tp2_alloc_scratch_8k(Q4Backend *be, size_t step_host_bytes, char *err, size_t err_cap) {
    const uint32_t M = Q4_TP2_PREFILL_CHUNK, M_dec = 128u;
    const uint32_t D = be->cfg.hidden_size;
    const uint32_t max_blk = (be->max_seq_len + 3u) / 4u;
    be->scratch_cap = M;
    be->max_logit_rows = 64u;
    auto am = [&](auto **ptr, size_t count) -> SfStatus {
        Q4_HIP_CK(hipMalloc((void **)ptr, count * sizeof(**ptr)), err, err_cap);
        return SF_OK;
    };
    SfStatus s = q4_w10_alloc_scratch(&be->w10, err, err_cap);
    if (s != SF_OK) return s;

    if ((s = am(&be->d_token_ids, M)) != SF_OK || (s = am(&be->d_pos, M)) != SF_OK
        || (s = am(&be->d_slot_rings, M)) != SF_OK || (s = am(&be->d_slot_meta, 1u)) != SF_OK
        || (s = am(&be->d_commit_meta, 1u)) != SF_OK || (s = am(&be->d_h, (size_t)M * 4u * D)) != SF_OK
        || (s = am(&be->d_h_alt, (size_t)64u * 4u * D)) != SF_OK || (s = am(&be->d_x_norm, (size_t)M * 4u * D)) != SF_OK
        || (s = am(&be->d_part_sq, (size_t)M * 4u * 16u)) != SF_OK || (s = am(&be->d_hc_rinv, (size_t)M * 4u)) != SF_OK
        || (s = am(&be->d_hc_down, (size_t)M * 256u)) != SF_OK || (s = am(&be->d_hc_inj_f32, (size_t)M * 4u * 8u)) != SF_OK
        || (s = am(&be->d_hc_act, (size_t)M * 256u)) != SF_OK || (s = am(&be->d_hc_inj, (size_t)2u * M * 4u)) != SF_OK
        || (s = am(&be->d_hc_done, 32u)) != SF_OK || (s = am(&be->d_hc_up, (size_t)64u * 4u * D)) != SF_OK
        || (s = am(&be->d_mixed, (size_t)M * D)) != SF_OK || (s = am(&be->d_branch_bf16, (size_t)M * D)) != SF_OK
        || (s = am(&be->d_branch_f32, (size_t)M * D)) != SF_OK || (s = am(&be->d_xh, (size_t)64u * 8192u)) != SF_OK) return s;

    Q4_HIP_CK(hipHostMalloc((void **)&be->h_step_pinned, sizeof(Q4StepHostBuf), 0), err, err_cap);
    Q4_HIP_CK(hipHostMalloc((void **)&be->h_ple_pinned_buf[0], (size_t)M * D * 2u, 0), err, err_cap);
    if ((s = am(&be->d_ple_emb_buf[0], (size_t)M * D)) != SF_OK) return s;
    be->h_ple_pinned = be->h_ple_pinned_buf[0]; be->d_ple_emb = be->d_ple_emb_buf[0];
    Q4_HIP_CK(hipHostMalloc(&be->comm.step_host_8k, step_host_bytes, 0), err, err_cap);

    if ((s = am(&be->d_ple_kv, (size_t)M * 5u * D)) != SF_OK || (s = am(&be->d_ple_gated, (size_t)M * 4u * D)) != SF_OK
        || (s = am(&be->d_ple_normed, (size_t)M * 4u * D)) != SF_OK || (s = am(&be->d_ple_conv_in, (size_t)(M + 9u) * 4u * D)) != SF_OK
        || (s = am(&be->d_qkv, (size_t)M * 8192u)) != SF_OK || (s = am(&be->d_z, (size_t)M * 4096u)) != SF_OK
        || (s = am(&be->d_a, (size_t)M * 32u)) != SF_OK || (s = am(&be->d_b, (size_t)M * 32u)) != SF_OK
        || (s = am(&be->d_q_f32, (size_t)M_dec * 4096u)) != SF_OK || (s = am(&be->d_k_f32, (size_t)M_dec * 2048u)) != SF_OK
        || (s = am(&be->d_v_f32, (size_t)M_dec * 4096u)) != SF_OK || (s = am(&be->d_gate_f32, (size_t)M_dec * 32u)) != SF_OK
        || (s = am(&be->d_beta_f32, (size_t)M_dec * 32u)) != SF_OK || (s = am(&be->d_gdn_y, (size_t)M_dec * 4096u)) != SF_OK
        || (s = am(&be->d_attn_out, (size_t)M * 4096u)) != SF_OK || (s = am(&be->d_idx_qkv, (size_t)M * 640u)) != SF_OK
        || (s = am(&be->d_idx_q_f32, (size_t)M_dec * 512u)) != SF_OK || (s = am(&be->d_idx_scores, (size_t)16u * max_blk)) != SF_OK
        || (s = am(&be->d_sel_blocks, (size_t)16u * Q4_QSA_TOP_BLOCKS)) != SF_OK || (s = am(&be->d_sel_counts, 16u)) != SF_OK
        || (s = am(&be->d_qsa_part_o, 1u)) != SF_OK || (s = am(&be->d_qsa_part_ml, 1u)) != SF_OK
        || (s = am(&be->d_router_logits, (size_t)M * 288u)) != SF_OK || (s = am(&be->d_top_ids, (size_t)M * 8u)) != SF_OK
        || (s = am(&be->d_top_w, (size_t)M * 9u)) != SF_OK || (s = am(&be->d_moe_mid_xh, (size_t)64u * 8u * 512u)) != SF_OK
        || (s = am(&be->d_sh_g, (size_t)64u * 512u)) != SF_OK || (s = am(&be->d_sh_u, (size_t)64u * 512u)) != SF_OK
        || (s = am(&be->d_sh_gate, M)) != SF_OK || (s = am(&be->d_sh_out, (size_t)64u * D)) != SF_OK
        || (s = am(&be->d_moe_down_tmp, (size_t)64u * 9u * D)) != SF_OK
        || (s = am(&be->moe_pb.sort_slots, (size_t)64u * 8u)) != SF_OK || (s = am(&be->moe_pb.tile_le, 512u)) != SF_OK
        || (s = am(&be->moe_pb.tile_start, 512u)) != SF_OK || (s = am(&be->moe_pb.tile_len, 512u)) != SF_OK
        || (s = am(&be->moe_pb.num_tiles, 1u)) != SF_OK) return s;

    /* Async-zero control flags + first 64 rows of M-bucketed decode/verify buffers. */
    Q4_HIP_CK(hipMemsetAsync(be->d_hc_done, 0, 32u * sizeof(uint32_t), be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_ple_emb, 0, (size_t)M * D * 2u, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_h, 0, (size_t)64u * 4u * D * 2u, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_x_norm, 0, (size_t)64u * 4u * D * 2u, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_mixed, 0, (size_t)64u * D * 2u, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_branch_f32, 0, (size_t)64u * D * 4u, be->stream), err, err_cap);
    Q4_HIP_CK(hipMemsetAsync(be->d_attn_out, 0, (size_t)64u * 4096u * 2u, be->stream), err, err_cap);

    if (be->has_lm_head) {
        const size_t lr = be->max_logit_rows;
        if ((s = am(&be->d_logit_in, lr * D)) != SF_OK || (s = am(&be->d_logits, lr * be->vocab_local)) != SF_OK
            || (s = am(&be->d_part_max, lr * Q4_LOGIT_SPLITS)) != SF_OK || (s = am(&be->d_part_idx, lr * Q4_LOGIT_SPLITS)) != SF_OK
            || (s = am(&be->d_part_sum, lr * Q4_LOGIT_SPLITS)) != SF_OK || (s = am(&be->d_part_top_ids, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK
            || (s = am(&be->d_part_top_vals, lr * Q4_LOGIT_SPLITS * 64u)) != SF_OK || (s = am(&be->d_out_tokens, lr)) != SF_OK
            || (s = am(&be->d_out_max, lr)) != SF_OK || (s = am(&be->d_out_lse, lr)) != SF_OK
            || (s = am(&be->d_out_top_ids, lr * 64u)) != SF_OK || (s = am(&be->d_out_top_vals, lr * 64u)) != SF_OK) return s;
        if (be->lm_head.kind == Q4_PROJ_EXL3) {
            const uint32_t hl = be->lm_head.k_bits * 2u;
            const bool sup = (be->lm_head.K > 0u && be->lm_head.K <= 4096u && (be->lm_head.K & 127u) == 0u
                && be->lm_head.N > 0u && (be->lm_head.N & 127u) == 0u && (be->lm_head.N >> 7u) <= 2048u
                && (hl == 8u || hl == 10u || hl == 12u || hl == 16u));
            if (!q4_tp2_head_screen_build(be->lm_head.w, be->lm_head.suh, be->lm_head.svh, hl, be->lm_head.K,
                    be->lm_head.N, be->max_logit_rows, &be->head_screen, &be->weight_vram_bytes, be->stream)
                && sup && be->topo.tp_size > 1u) {
                snprintf(err, err_cap, "head_screen build failed on rank %u", be->topo.tp_rank);
                return SF_ERR_OUT_OF_MEMORY;
            }
        }
    }
    return SF_OK;
}
