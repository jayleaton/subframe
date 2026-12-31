/*
 * q4_tp2_affine4_prefill.hpp — Fast 64M x 64N x 32K LDS-cached, L2-cached AFFINE-4b-g32
 * FP16 WMMA prefill kernel (M > 64) for DFlash2 draft_absorb (slashing absorb(512) from ~10ms to <0.4ms).
 */
#ifndef Q4_TP2_AFFINE4_PREFILL_HPP
#define Q4_TP2_AFFINE4_PREFILL_HPP

#include <atomic>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>

/* 64M x 64N x 32K double-buffered LDS A, L2-cached AFFINE-4b B WMMA (256T = 4M x 2N waves). */
template <int OUT_F32>
__global__ void __launch_bounds__(256) q4_tp2_a4_multi_m64_k(
    const uint16_t *__restrict__ x_bf16, Q4TiledI8MultiArgs args, uint32_t M, uint32_t K
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t tid = threadIdx.x;
    const int lane = (int)(tid & 31u), wave = (int)(tid >> 5u);
    const int wm = wave >> 1, wn = wave & 1;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t g_nt_base = blockIdx.x * 4u, m0 = blockIdx.y * 64u;
    if (g_nt_base >= args.nt_off[args.count] || m0 >= M) return;

    uint32_t pi = 0u;
    while (pi + 1u < args.count && g_nt_base >= args.nt_off[pi + 1u]) ++pi;
    const uint32_t nt0 = (g_nt_base - args.nt_off[pi]) + (uint32_t)(wn * 2);
    const uint32_t nt1 = nt0 + 1u, N = args.N[pi], ng = K >> 5u;
    const bool nv0 = ((nt0 << 4u) < N), nv1 = ((nt1 << 4u) < N);

    const uint32_t *sc0 = reinterpret_cast<const uint32_t *>(args.sc[pi]) + ((size_t)nt0 * ng) * 16u;
    const uint32_t *sc1 = sc0 + (size_t)ng * 16u;
    const uint32_t *w0 = static_cast<const uint32_t *>(args.w[pi]) + ((size_t)nt0 * ng) * 64u;
    const uint32_t *w1 = w0 + (size_t)ng * 64u;

    __shared__ __attribute__((aligned(16))) _Float16 s_x[2][64][32];
    const uint32_t r_ld = tid >> 2u, c8_ld = tid & 3u, sw_ld = c8_ld ^ (r_ld & 3u);
    const uint32_t g_r = m0 + r_ld;
    const bool r_ok = (g_r < M);
    const uint16_t *x_row = r_ok ? (x_bf16 + (size_t)g_r * K + (c8_ld << 3u)) : nullptr;

    uint4 rx{};
    auto fetch_x = [&](uint32_t kg) __attribute__((always_inline)) {
        rx = r_ok ? *reinterpret_cast<const uint4 *>(x_row + ((size_t)kg << 5u)) : make_uint4(0u, 0u, 0u, 0u);
    };
    auto stash_x = [&](uint32_t buf) __attribute__((always_inline)) {
        *reinterpret_cast<q4_dense_f16x8 *>(s_x[buf][r_ld] + (sw_ld << 3u)) = q4_bf16u4_to_f16x8(rx);
    };

    q4_f32x8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    q4_f32x8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    fetch_x(0u);
    uint32_t sc0_c = nv0 ? sc0[lane16] : 0u, r00_c = nv0 ? w0[lane] : 0u, r01_c = nv0 ? w0[32 + lane] : 0u;
    uint32_t sc1_c = nv1 ? sc1[lane16] : 0u, r10_c = nv1 ? w1[lane] : 0u, r11_c = nv1 ? w1[32 + lane] : 0u;
    stash_x(0u);
    __syncthreads();

    const uint32_t wr = (uint32_t)(wm * 16 + lane16), rsw = wr & 3u;
    const uint32_t c0_off = ((uint32_t)khalf ^ rsw) << 3u;
    const uint32_t c1_off = (((uint32_t)khalf + 2u) ^ rsw) << 3u;

    for (uint32_t kg = 0u; kg < ng; ++kg) {
        const uint32_t cur = kg & 1u, kgn = kg + 1u;
        uint32_t sc0_n = sc0_c, r00_n = r00_c, r01_n = r01_c;
        uint32_t sc1_n = sc1_c, r10_n = r10_c, r11_n = r11_c;
        if (kgn < ng) {
            fetch_x(kgn);
            if (nv0) {
                sc0_n = sc0[(size_t)kgn * 16u + (uint32_t)lane16];
                r00_n = w0[(size_t)kgn * 64u + (uint32_t)lane];
                r01_n = w0[(size_t)kgn * 64u + 32u + (uint32_t)lane];
            }
            if (nv1) {
                sc1_n = sc1[(size_t)kgn * 16u + (uint32_t)lane16];
                r10_n = w1[(size_t)kgn * 64u + (uint32_t)lane];
                r11_n = w1[(size_t)kgn * 64u + 32u + (uint32_t)lane];
            }
        }
        const q4_dense_f16x8 av0 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][wr] + c0_off);
        const q4_dense_f16x8 av1 = *reinterpret_cast<const q4_dense_f16x8 *>(s_x[cur][wr] + c1_off);
        if (nv0) {
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r00_c, sc0_c), acc0);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r01_c, sc0_c), acc0);
        }
        if (nv1) {
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_tp2_dequant_a4x8(r10_c, sc1_c), acc1);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_tp2_dequant_a4x8(r11_c, sc1_c), acc1);
        }
        sc0_c = sc0_n; r00_c = r00_n; r01_c = r01_n;
        sc1_c = sc1_n; r10_c = r10_n; r11_c = r11_n;
        if (kgn < ng) {
            stash_x(cur ^ 1u);
            __syncthreads();
        }
    }

    void *y_out = args.y[pi];
    const uint32_t col0 = (nt0 << 4u) + (uint32_t)lane16, col1 = col0 + 16u;
    const uint32_t r_base = m0 + (uint32_t)(wm * 16 + khalf * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint32_t r = r_base + (uint32_t)e;
        if (r < M) {
            const size_t base = (size_t)r * N;
            if constexpr (OUT_F32) {
                if (nv0) static_cast<float *>(y_out)[base + col0] = acc0[e];
                if (nv1) static_cast<float *>(y_out)[base + col1] = acc1[e];
            } else {
                if (nv0) static_cast<uint16_t *>(y_out)[base + col0] = q4_f32_to_bf16(acc0[e]);
                if (nv1) static_cast<uint16_t *>(y_out)[base + col1] = q4_f32_to_bf16(acc1[e]);
            }
        }
    }
#else
    (void)x_bf16; (void)args; (void)M; (void)K;
#endif
}

/* Vectorized uint4 (8 BF16/thread) SwiGLU(g, u) -> out (avoids 128x expf recomputation in down_proj). */
__global__ void __launch_bounds__(256) q4_tp2_swiglu_bf16_vec_k(
    const uint16_t *__restrict__ g, const uint16_t *__restrict__ u,
    uint16_t *__restrict__ out, size_t n8
) {
    const size_t i = (size_t)blockIdx.x * 256u + threadIdx.x;
    if (i >= n8) return;
    const uint4 rg = reinterpret_cast<const uint4 *>(g)[i];
    const uint4 ru = reinterpret_cast<const uint4 *>(u)[i];
    const uint16_t *ga = reinterpret_cast<const uint16_t *>(&rg);
    const uint16_t *ua = reinterpret_cast<const uint16_t *>(&ru);
    uint16_t yo[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        yo[j] = q4_f32_to_bf16(q4_silu(q4_bf16_to_f32(ga[j])) * q4_bf16_to_f32(ua[j]));
    reinterpret_cast<uint4 *>(out)[i] = *reinterpret_cast<const uint4 *>(yo);
}

/* Direct GPU BF16 [N, K] -> Q4_PROJ_INT8_W32_TILED (skips second convert_proj_to_tiled_i8 pass!). */
__global__ void __launch_bounds__(128) q4_tp2_df_bf16_to_tiled_i8_k(
    const uint16_t *__restrict__ w_bf16, uint64_t *__restrict__ dst_w,
    uint16_t *__restrict__ dst_sc, uint32_t K
) {
    const uint32_t nt = blockIdx.x, kb = blockIdx.y, ng = K >> 5u;
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t lane16 = lane & 15u, khalf = lane >> 4u;
    const uint32_t kg = kb * 4u + wave, row = nt * 16u + lane16;
    const size_t tg = (size_t)nt * ng + kg;
    const uint16_t *rp = w_bf16 + (size_t)row * K + (size_t)kg * 32u + (size_t)khalf * 8u;
    float v0[8], v1[8], amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v0[i] = __uint_as_float((uint32_t)rp[i] << 16u);
        v1[i] = __uint_as_float((uint32_t)rp[16 + i] << 16u);
        amax = fmaxf(amax, fmaxf(fabsf(v0[i]), fabsf(v1[i])));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    const _Float16 hs = (amax > 0.0f) ? (_Float16)(amax / 127.0f) : (_Float16)1.0f;
    const float sc_f = (float)hs;
    const float inv = (amax > 0.0f && sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    if (khalf == 0u) dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);
    auto pk4 = [&](float a, float b, float c, float d) -> uint32_t {
        auto cl = [](float x) -> uint8_t {
            int q = __float2int_rn(x);
            return (uint8_t)(int8_t)((q > 127) ? 127 : ((q < -127) ? -127 : q));
        };
        return (uint32_t)cl(a * inv) | ((uint32_t)cl(b * inv) << 8u)
             | ((uint32_t)cl(c * inv) << 16u) | ((uint32_t)cl(d * inv) << 24u);
    };
    dst_w[(tg * 2u + 0u) * 32u + lane] = (uint64_t)pk4(v0[0], v0[1], v0[2], v0[3])
                                       | ((uint64_t)pk4(v0[4], v0[5], v0[6], v0[7]) << 32u);
    dst_w[(tg * 2u + 1u) * 32u + lane] = (uint64_t)pk4(v1[0], v1[1], v1[2], v1[3])
                                       | ((uint64_t)pk4(v1[4], v1[5], v1[6], v1[7]) << 32u);
}

/* Double-buffered pinned staging + parallel strided pread prefetcher for fast cold DFlash2 boot. */
struct Q4Tp2DfStage {
    static constexpr size_t kSlabCap = 16u * 1024u * 1024u;
    static constexpr size_t kPfChunk = 1u * 1024u * 1024u;
    uint8_t   *buf[2];
    hipEvent_t ev[2];
    uint8_t    armed[2];
    uint32_t   cur;
    size_t     used;
    uint16_t  *d_tmp;
    size_t     d_tmp_cap;
    pthread_t  pf_thr[8];
    uint32_t   pf_started;
    int        pf_fd;
    size_t     pf_size;
    uint64_t   pf_chunks;
    uint32_t   pf_stride;
    std::atomic<uint64_t> pf_next;
    std::atomic<int>      pf_stop;

    static void *pf_worker(void *arg) {
        Q4Tp2DfStage *s = static_cast<Q4Tp2DfStage *>(arg);
        void *tmp = malloc(kPfChunk);
        if (tmp == nullptr) return nullptr;
        for (;;) {
            if (s->pf_stop.load(std::memory_order_relaxed) != 0) break;
            const uint64_t c = s->pf_next.fetch_add((uint64_t)s->pf_stride, std::memory_order_relaxed);
            if (c >= s->pf_chunks) break;
            const size_t off = (size_t)(c * kPfChunk);
            const size_t take = (s->pf_size - off > kPfChunk) ? kPfChunk : (s->pf_size - off);
            size_t done = 0u;
            while (done < take && s->pf_stop.load(std::memory_order_relaxed) == 0) {
                ssize_t r = pread(s->pf_fd, tmp, take - done, (off_t)(off + done));
                if (r <= 0) break;
                done += (size_t)r;
            }
        }
        free(tmp);
        return nullptr;
    }

    SfStatus init(const char *dir, const Q4StIndex *st, uint32_t tp_rank, uint32_t tp_size, char *err, size_t err_cap) {
        buf[0] = buf[1] = nullptr; ev[0] = ev[1] = nullptr; armed[0] = armed[1] = 0u;
        cur = 0u; used = 0u; d_tmp = nullptr; d_tmp_cap = 0u; pf_started = 0u;
        pf_fd = -1; pf_size = 0u; pf_chunks = 0u; pf_stride = 1u;
        pf_next.store(0u, std::memory_order_relaxed); pf_stop.store(0, std::memory_order_relaxed);
        if (st != nullptr && st->num_shards > 0u && st->shards[0].filename != nullptr && dir != nullptr) {
            char spath[1024];
            int n = snprintf(spath, sizeof(spath), "%s/%s", dir, st->shards[0].filename);
            if (n > 0 && (size_t)n < sizeof(spath)) {
                pf_fd = open(spath, O_RDONLY);
                if (pf_fd >= 0) {
#ifdef POSIX_FADV_SEQUENTIAL
                    (void)posix_fadvise(pf_fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
                    pf_size = st->shards[0].mmap.size;
                    pf_chunks = (pf_size + kPfChunk - 1u) / kPfChunk;
                    pf_stride = (tp_size > 1u) ? tp_size : 1u;
                    pf_next.store((uint64_t)(tp_rank % pf_stride), std::memory_order_relaxed);
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        if (pthread_create(&pf_thr[i], nullptr, pf_worker, this) != 0) break;
                        ++pf_started;
                    }
                }
            }
        }
        for (int b = 0; b < 2; ++b) {
            Q4_HIP_CK(hipHostMalloc((void **)&buf[b], kSlabCap, 0), err, err_cap);
            Q4_HIP_CK(hipEventCreateWithFlags(&ev[b], hipEventDisableTiming), err, err_cap);
        }
        return SF_OK;
    }

    SfStatus acquire(size_t nb, hipStream_t stream, uint8_t **out_ptr, char *err, size_t err_cap) {
        const size_t al = (nb + 63u) & ~size_t(63u);
        if (al > kSlabCap) return SF_ERR_OUT_OF_MEMORY;
        if (used + al > kSlabCap) {
            Q4_HIP_CK(hipEventRecord(ev[cur], stream), err, err_cap);
            armed[cur] = 1u;
            cur ^= 1u;
            if (armed[cur]) { Q4_HIP_CK(hipEventSynchronize(ev[cur]), err, err_cap); armed[cur] = 0u; }
            used = 0u;
        }
        *out_ptr = buf[cur] + used;
        used += al;
        return SF_OK;
    }

    SfStatus stage_h2d(const void *src, size_t nb, void *dst_dev, hipStream_t stream, char *err, size_t err_cap) {
        for (size_t off = 0u; off < nb; ) {
            const size_t tk = ((nb - off) < kSlabCap) ? (nb - off) : kSlabCap;
            uint8_t *stg = nullptr;
            SfStatus s = acquire(tk, stream, &stg, err, err_cap);
            if (s != SF_OK) return s;
            memcpy(stg, (const uint8_t *)src + off, tk);
            Q4_HIP_CK(hipMemcpyAsync((uint8_t *)dst_dev + off, stg, tk, hipMemcpyHostToDevice, stream), err, err_cap);
            off += tk;
        }
        return SF_OK;
    }

    SfStatus upload_raw(const void *src, size_t nb, void **out_dev, size_t *vb, hipStream_t stream, char *err, size_t err_cap) {
        void *d = nullptr;
        Q4_HIP_CK(hipMalloc(&d, nb), err, err_cap);
        SfStatus s = stage_h2d(src, nb, d, stream, err, err_cap);
        if (s != SF_OK) { (void)hipFree(d); return s; }
        *out_dev = d;
        if (vb != nullptr) *vb += nb;
        return SF_OK;
    }

    SfStatus upload_norm(const Q4StIndex *st, const char *name, uint32_t n, float **out_dev, size_t *vb, hipStream_t stream, char *err, size_t err_cap) {
        Q4TensorView tv{};
        if (!q4_st_find(st, name, &tv)) { snprintf(err, err_cap, "DFlash2 missing norm: %s", name); return SF_ERR_WEIGHTS; }
        const size_t nb = (size_t)n * sizeof(float);
        uint8_t *stg = nullptr;
        SfStatus s = acquire(nb, stream, &stg, err, err_cap);
        if (s != SF_OK) return s;
        s = q4_st_read_f32(&tv, reinterpret_cast<float *>(stg), n, 0);
        if (s != SF_OK) return s;
        void *d = nullptr;
        Q4_HIP_CK(hipMalloc(&d, nb), err, err_cap);
        Q4_HIP_CK(hipMemcpyAsync(d, stg, nb, hipMemcpyHostToDevice, stream), err, err_cap);
        *out_dev = (float *)d;
        if (vb != nullptr) *vb += nb;
        return SF_OK;
    }

    SfStatus ensure_dtmp(size_t nb, hipStream_t stream, char *err, size_t err_cap) {
        if (d_tmp_cap >= nb) return SF_OK;
        if (d_tmp != nullptr) { (void)hipStreamSynchronize(stream); (void)hipFree(d_tmp); d_tmp = nullptr; }
        Q4_HIP_CK(hipMalloc((void **)&d_tmp, nb), err, err_cap);
        d_tmp_cap = nb;
        return SF_OK;
    }

    void destroy(hipStream_t stream) {
        pf_stop.store(1, std::memory_order_relaxed);
        for (uint32_t i = 0u; i < pf_started; ++i) pthread_join(pf_thr[i], nullptr);
        pf_started = 0u;
        if (stream != nullptr) (void)hipStreamSynchronize(stream);
        if (d_tmp != nullptr) { (void)hipFree(d_tmp); d_tmp = nullptr; }
        for (int b = 0; b < 2; ++b) {
            if (ev[b] != nullptr) { (void)hipEventDestroy(ev[b]); ev[b] = nullptr; }
            if (buf[b] != nullptr) { (void)hipHostFree(buf[b]); buf[b] = nullptr; }
            armed[b] = 0u;
        }
        if (pf_fd >= 0) { close(pf_fd); pf_fd = -1; }
    }
};

static SfStatus q4_tp2_df_upload_affine4_staged(
    Q4Tp2DfStage *stg, const Q4StIndex *st, const char *name, Q4DevProj *out_p,
    hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16) {
        snprintf(err, err_cap, "DFlash2 missing/invalid BF16 tensor: %s", name);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N = (uint32_t)tv.shape[0], K = (uint32_t)tv.shape[1];
    if ((N & 15u) != 0u || (K & 31u) != 0u) return q4_df_upload_int8(st, name, out_p, total_bytes, err, err_cap);
    const uint32_t nt_cnt = N >> 4u, ng = K >> 5u;
    const size_t src_bytes = (size_t)N * K * 2u;
    SfStatus s = stg->ensure_dtmp(src_bytes, stream, err, err_cap);
    if (s != SF_OK) return s;
    const size_t w_bytes = (size_t)nt_cnt * ng * 64u * 4u, sc_bytes = (size_t)nt_cnt * ng * 16u * 4u;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, w_bytes), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sc_bytes), err, err_cap);
    if ((s = stg->stage_h2d(tv.data, src_bytes, stg->d_tmp, stream, err, err_cap)) != SF_OK) {
        (void)hipFree(dw); (void)hipFree(ds); return s;
    }
    const uint32_t total_t = nt_cnt * ng * 16u;
    q4_tp2_quant_bf16_to_a4_k<<<(total_t + 127u) / 128u, 128u, 0, stream>>>(
        stg->d_tmp, (uint32_t *)dw, (uint32_t *)ds, nt_cnt, ng, K);
    out_p->kind = Q4_TP2_PROJ_AFFINE4; out_p->K = K; out_p->N = N;
    out_p->w = dw; out_p->suh = ds;
    *total_bytes += w_bytes + sc_bytes;
    return SF_OK;
}

static SfStatus q4_tp2_df_upload_tiled_i8_staged(
    Q4Tp2DfStage *stg, const Q4StIndex *st, const char *name, Q4DevProj *out_p,
    hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv) || tv.ndim != 2u || tv.dtype != Q4_DTYPE_BF16
        || (tv.shape[0] & 15u) != 0u || (tv.shape[1] & 127u) != 0u)
        return q4_df_upload_int8(st, name, out_p, total_bytes, err, err_cap);
    const uint32_t N = (uint32_t)tv.shape[0], K = (uint32_t)tv.shape[1], ng = K >> 5u;
    const size_t src_b = (size_t)N * K * 2u;
    SfStatus s = stg->ensure_dtmp(src_b, stream, err, err_cap);
    if (s != SF_OK) return s;
    const size_t wb = (size_t)N * K, sb = (size_t)N * ng * 2u;
    void *dq = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dq, wb), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sb), err, err_cap);
    if ((s = stg->stage_h2d(tv.data, src_b, stg->d_tmp, stream, err, err_cap)) != SF_OK) {
        (void)hipFree(dq); (void)hipFree(ds); return s;
    }
    q4_tp2_df_bf16_to_tiled_i8_k<<<dim3(N >> 4u, K >> 7u), 128u, 0, stream>>>(
        stg->d_tmp, (uint64_t *)dq, (uint16_t *)ds, K);
    out_p->kind = Q4_PROJ_INT8_W32_TILED; out_p->K = K; out_p->N = N; out_p->w = dq; out_p->suh = ds;
    *total_bytes += wb + sb;
    return SF_OK;
}

/* Pass-by-value tap gather for multi-slot prefill absorb (zero h_absorb_start host race). */
__global__ void __launch_bounds__(256) q4_tp2_df_gather_taps_imm_k(
    const uint16_t *__restrict__ tap_ring, uint16_t *__restrict__ ctx_out,
    uint32_t *__restrict__ pos_out, uint32_t kv_start, uint32_t want,
    uint32_t ring_rows, uint32_t row_u16
) {
    const uint32_t r = blockIdx.y;
    if (r >= want) return;
    const uint32_t gp = kv_start + r;
    if (blockIdx.x == 0u && threadIdx.x == 0u) pos_out[r] = gp;
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    if (idx < (row_u16 >> 3u))
        reinterpret_cast<uint4 *>(ctx_out + (size_t)r * row_u16)[idx] =
            reinterpret_cast<const uint4 *>(tap_ring + (size_t)(gp % ring_rows) * row_u16)[idx];
}

/* Fused K-RMSNorm+RoPE + coalesced V-ring write across N_PAIR (1 or 2) layers (0 LDS, 0 barriers). */
template <int N_PAIR>
__global__ void __launch_bounds__(256) q4_tp2_df_kv_rope_write_pair_batch_k(
    const uint16_t *__restrict__ k0, const uint16_t *__restrict__ v0, const float *__restrict__ kn0,
    const uint16_t *__restrict__ k1, const uint16_t *__restrict__ v1, const float *__restrict__ kn1,
    const uint32_t *__restrict__ pos, const Q4DfAbsorbArgs *__restrict__ args,
    size_t layer_base, size_t layer_kv_elems, uint32_t rows, uint32_t win,
    float neg_log2_theta, float eps
) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
    const uint32_t g = blockIdx.x * 8u + wave;
    const uint32_t j = (N_PAIR == 2) ? (g & 1u) : 0u;
    const uint32_t rh = (N_PAIR == 2) ? (g >> 1u) : g;
    const uint32_t r = rh >> 1u, h = rh & 1u;
    if (r >= rows || r >= args->total_want) return;

    const uint32_t b = args->slot_of_row[r];
    const uint32_t p = pos[r], ring_p = p % win;
    const uint16_t *k_src = ((j == 0u) ? k0 : k1) + (size_t)rh * 128u;
    const uint16_t *v_src = ((j == 0u) ? v0 : v1) + (size_t)rh * 128u;
    const float *nw = (j == 0u) ? kn0 : kn1;
    const size_t kv_off = (layer_base + (size_t)j) * layer_kv_elems + ((size_t)h * win + ring_p) * 128u;

    const uint32_t d0 = lane, d1 = lane + 64u, d2 = lane + 32u, d3 = lane + 96u;
    const float a0 = q4_bf16_to_f32(k_src[d0]), a1 = q4_bf16_to_f32(k_src[d1]);
    const float a2 = q4_bf16_to_f32(k_src[d2]), a3 = q4_bf16_to_f32(k_src[d3]);
    const float inv = rsqrtf(q4_wave_sum(fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, a3 * a3)))) * (1.0f / 128.0f) + eps);
    const float n0 = q4_round_bf16(a0 * inv * nw[d0]), n1 = q4_round_bf16(a1 * inv * nw[d1]);
    const float n2 = q4_round_bf16(a2 * inv * nw[d2]), n3 = q4_round_bf16(a3 * inv * nw[d3]);

    const float fp = (float)p;
    float s0, c0, s1, c1;
    sincosf(fp * exp2f(neg_log2_theta * ((float)lane * (1.0f / 64.0f))), &s0, &c0);
    sincosf(fp * exp2f(neg_log2_theta * ((float)(lane + 32u) * (1.0f / 64.0f))), &s1, &c1);
    uint16_t *k_dst = args->k_cache[b] + kv_off;
    k_dst[d0] = q4_f32_to_bf16(fmaf(n0, c0, -n1 * s0));
    k_dst[d1] = q4_f32_to_bf16(fmaf(n0, s0,  n1 * c0));
    k_dst[d2] = q4_f32_to_bf16(fmaf(n2, c1, -n3 * s1));
    k_dst[d3] = q4_f32_to_bf16(fmaf(n2, s1,  n3 * c1));

    reinterpret_cast<uint2 *>(args->v_cache[b] + kv_off)[lane] =
        reinterpret_cast<const uint2 *>(v_src)[lane];
}

/* Fused kp (2048 -> 512 INT8_W32_TILED) + branch-0 dyn_conv (eliminates 10 launches/step!). */
template <int M_MODE>
__global__ void __launch_bounds__(256) q4_tp2_df_kp_dyn_conv_k(
    const uint16_t *__restrict__ x_bf16,
    const uint64_t *__restrict__ kp_w, const uint16_t *__restrict__ kp_sc,
    const uint16_t *__restrict__ base_k,
    uint16_t *__restrict__ d_dyn, uint16_t *__restrict__ d_conv_out,
    uint32_t M, uint32_t block_rows
) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr uint32_t D = 2048u, N = 512u, ng = 64u;
    constexpr int kRows = (M_MODE == 8) ? 8 : 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int lane16 = lane & 15, khalf = lane >> 4;
    const uint32_t bx = blockIdx.x, m0 = blockIdx.y * 16u;
    if (bx >= 16u || m0 >= M) return;

    const uint32_t nt_a = (bx < 8u) ? bx : (bx + 8u);
    const uint32_t nt_b = nt_a + 8u;
    const uint32_t mr = m0 + (uint32_t)lane16;
    const bool mv = (M_MODE == 8) ? (lane16 < (int)M && lane16 < 8) : (mr < M);

    const uint16_t *sca_base = kp_sc + ((size_t)nt_a * ng) * 16u;
    const uint16_t *scb_base = kp_sc + ((size_t)nt_b * ng) * 16u;
    const uint64_t *wa_base  = kp_w  + ((size_t)nt_a * ng) * 64u;
    const uint64_t *wb_base  = kp_w  + ((size_t)nt_b * ng) * 64u;

    q4_f32x8 acc0 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    q4_f32x8 acc1 = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    for (uint32_t kg = (uint32_t)wave; kg < ng; kg += 8u) {
        const uint16_t sca = __builtin_nontemporal_load(sca_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t ra0 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + lane);
        const uint64_t ra1 = __builtin_nontemporal_load(wa_base  + (size_t)kg * 64u + 32u + lane);
        const uint16_t scb = __builtin_nontemporal_load(scb_base + (size_t)kg * 16u + (uint32_t)lane16);
        const uint64_t rb0 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + lane);
        const uint64_t rb1 = __builtin_nontemporal_load(wb_base  + (size_t)kg * 64u + 32u + lane);
        q4_dense_f16x8 av0 = {0,0,0,0,0,0,0,0}, av1 = {0,0,0,0,0,0,0,0};
        if (mv) {
            const uint16_t *xp = x_bf16 + (size_t)mr * D + (kg << 5u) + (uint32_t)(khalf * 8);
            av0 = q4_load_bf16x8_as_f16x8(xp);
            av1 = q4_load_bf16x8_as_f16x8(xp + 16u);
        }
        const _Float16 ha = __builtin_bit_cast(_Float16, sca);
        const _Float16 hb = __builtin_bit_cast(_Float16, scb);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(ra0, ha), acc0);
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(ra1, ha), acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av0, q4_dequant_i8x8_to_f16x8(rb0, hb), acc1);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av1, q4_dequant_i8x8_to_f16x8(rb1, hb), acc1);
    }

    __shared__ float s_red[8][kRows][32];
    const int r0 = khalf * 8;
    if (M_MODE != 8 || khalf == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][r0 + e][lane16] = acc0[e];
            s_red[wave][r0 + e][16 + lane16] = acc1[e];
        }
    }
    __syncthreads();

    const uint32_t col = ((lane < 16) ? (nt_a << 4u) : (nt_b << 4u)) + (uint32_t)lane16;
#pragma unroll
    for (int lr = wave; lr < kRows; lr += 8) {
        const uint32_t t = m0 + (uint32_t)lr;
        if (t < M) {
            float tot = (s_red[0][lr][lane] + s_red[1][lr][lane]) + (s_red[2][lr][lane] + s_red[3][lr][lane])
                      + (s_red[4][lr][lane] + s_red[5][lr][lane]) + (s_red[6][lr][lane] + s_red[7][lr][lane]);
            const uint16_t bf = q4_f32_to_bf16(tot);
            d_dyn[(size_t)t * N + col] = bf;
            s_red[0][lr][lane] = q4_bf16_to_f32(bf);
        }
    }
    if (bx >= 8u) return;
    __syncthreads();

    const uint32_t c0 = bx * 256u + (uint32_t)lane * 8u;
    const uint32_t g_loc = (uint32_t)(lane >> 1);
    const uint4 rb0 = *reinterpret_cast<const uint4 *>(base_k + c0);
    const uint4 rb1 = *reinterpret_cast<const uint4 *>(base_k + D + c0);
    const uint16_t *b0 = reinterpret_cast<const uint16_t *>(&rb0);
    const uint16_t *b1 = reinterpret_cast<const uint16_t *>(&rb1);
#pragma unroll
    for (int lr = wave; lr < kRows; lr += 8) {
        const uint32_t t = m0 + (uint32_t)lr;
        if (t >= M) continue;
        const float d0 = s_red[0][lr][g_loc];
        const uint4 rx0 = *reinterpret_cast<const uint4 *>(x_bf16 + (size_t)t * D + c0);
        const uint16_t *x0 = reinterpret_cast<const uint16_t *>(&rx0);
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = (q4_bf16_to_f32(b0[j]) + d0) * q4_bf16_to_f32(x0[j]);
        if ((t % block_rows) >= 1u) {
            const float d1 = s_red[0][lr][16u + g_loc];
            const uint4 rx1 = *reinterpret_cast<const uint4 *>(x_bf16 + (size_t)(t - 1u) * D + c0);
            const uint16_t *x1 = reinterpret_cast<const uint16_t *>(&rx1);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = fmaf(q4_bf16_to_f32(b1[j]) + d1, q4_bf16_to_f32(x1[j]), acc[j]);
        }
        uint16_t yo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) yo[j] = q4_f32_to_bf16(acc[j]);
        *reinterpret_cast<uint4 *>(d_conv_out + (size_t)t * D + c0) = *reinterpret_cast<const uint4 *>(yo);
    }
#else
    (void)x_bf16; (void)kp_w; (void)kp_sc; (void)base_k; (void)d_dyn; (void)d_conv_out; (void)M; (void)block_rows;
#endif
}

static inline void q4_tp2_df_kp_dyn_conv(
    const uint16_t *x_bf16, const Q4DevProj &kp, const uint16_t *base_k,
    uint16_t *d_dyn, uint16_t *d_conv_out,
    uint32_t M, uint32_t D, uint32_t group_size, uint32_t block_rows, hipStream_t stream
) {
    if (kp.kind == Q4_PROJ_INT8_W32_TILED && kp.N == 512u && kp.K == 2048u && D == 2048u && group_size == 16u) {
        if (M <= 8u) {
            q4_tp2_df_kp_dyn_conv_k<8><<<dim3(16u, 1u), 256, 0, stream>>>(
                x_bf16, (const uint64_t *)kp.w, (const uint16_t *)kp.suh, base_k, d_dyn, d_conv_out, M, block_rows);
        } else {
            q4_tp2_df_kp_dyn_conv_k<16><<<dim3(16u, (M + 15u) >> 4u), 256, 0, stream>>>(
                x_bf16, (const uint64_t *)kp.w, (const uint16_t *)kp.suh, base_k, d_dyn, d_conv_out, M, block_rows);
        }
        return;
    }
    q4_project<0>(x_bf16, kp, d_dyn, nullptr, M, stream);
    const uint32_t elem_blks = (M * (D >> 3u) + 255u) / 256u;
    q4_df_dyn_conv_kernel<<<elem_blks, 256, 0, stream>>>(
        x_bf16, d_dyn, base_k, nullptr, d_conv_out, M, D, group_size, block_rows, 0u);
}

#endif /* Q4_TP2_AFFINE4_PREFILL_HPP */
