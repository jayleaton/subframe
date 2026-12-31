/*
 * q4_hip_fast_proj.hpp — Zero-stall pinned-async projection, vector & stacked PLE uploaders
 * for TP=1 cold-start loading (eliminates synchronous legacy stream-0 hipMemcpy stalls).
 */
#ifndef Q4_HIP_FAST_PROJ_HPP
#define Q4_HIP_FAST_PROJ_HPP

#include "q4_hip_fast_load.hpp"
#include "../../qwen4-35b-hip-tp2/src/q4_tp2_shard.hpp"
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

/* GPU BF16/F16 -> Q4_PROJ_INT8_W32_TILED (used by stacked PLE kv_proj: zero CPU quant!). */
__global__ void __launch_bounds__(32) q4_quant_raw_i8_tiled_kernel(
    const uint8_t *__restrict__ src_raw,
    uint32_t        dtype,
    uint64_t       *__restrict__ dst_w,
    uint16_t       *__restrict__ dst_sc,
    uint32_t        K,
    uint32_t        ng
) {
    const uint32_t nt = blockIdx.x;
    const uint32_t kg = blockIdx.y;
    const uint32_t lane16 = threadIdx.x & 15u;
    const uint32_t sub = threadIdx.x >> 4u;
    const size_t base = (size_t)(nt * 16u + lane16) * K + (size_t)kg * 32u + (size_t)sub * 16u;

    float vals[16];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 16u; ++j) {
        const float fv = q4_raw_elem_to_f32(src_raw, dtype, base + j);
        vals[j] = fv;
        amax = fmaxf(amax, fabsf(fv));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    const __half hs = __float2half((amax > 0.0f) ? (amax / 127.0f) : 1.0f);
    const float inv = (amax > 0.0f) ? (1.0f / __half2float(hs)) : 0.0f;
    const size_t tg = (size_t)nt * ng + kg;
    if (sub == 0u) dst_sc[tg * 16u + lane16] = __builtin_bit_cast(uint16_t, hs);

#pragma unroll
    for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
        uint64_t pack = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            int qi = __float2int_rn(vals[khalf * 8u + b] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            pack |= ((uint64_t)(uint8_t)(int8_t)qi) << (b * 8u);
        }
        dst_w[(tg * 2u + sub) * 32u + khalf * 16u + lane16] = pack;
    }
}

static inline SfStatus q4_upload_f32_vec_fast(
    const Q4StIndex *st, const char *suffix, uint32_t offset, uint32_t count,
    int centred_norm, float **out_dev, Q4FastLoadCtx *fl, hipStream_t stream,
    size_t *total_bytes, char *err, size_t err_cap
) {
    if (fl == nullptr || stream == nullptr) {
        return q4_upload_f32_vec(st, suffix, offset, count, centred_norm, out_dev, total_bytes, err, err_cap);
    }
    Q4TensorView tv{};
    if (!q4_st_find_lm(st, suffix, &tv)) {
        snprintf(err, err_cap, "missing tensor: %s", suffix);
        return SF_ERR_WEIGHTS;
    }
    size_t full_n = 1u;
    for (uint32_t i = 0u; i < tv.ndim; ++i) full_n *= (size_t)tv.shape[i];
    if ((size_t)offset + count > full_n) {
        snprintf(err, err_cap, "tensor %s slice [%u..%u) exceeds %zu", suffix, offset, offset + count, full_n);
        return SF_ERR_WEIGHTS;
    }
    std::vector<float> tmp(full_n);
    const int add_one = (centred_norm && st->norms_around_one == 0u) ? 1 : 0;
    SfStatus s = q4_st_read_f32(&tv, tmp.data(), full_n, add_one);
    if (s != SF_OK) return s;
    void *dev = nullptr;
    s = fl->upload_small_async(tmp.data() + offset, (size_t)count * sizeof(float), &dev, stream, total_bytes, err, err_cap);
    if (s != SF_OK) return s;
    *out_dev = (float *)dev;
    return SF_OK;
}

static inline SfStatus q4_upload_proj_fast(
    const Q4StIndex *st, const char *base_suffix, int is_lm_prefixed,
    const Q4SliceSpan *col_spans, uint32_t num_col_spans, uint32_t row_start, uint32_t row_count,
    Q4DevProj *out_p, Q4FastLoadCtx *fl, hipStream_t stream,
    size_t *total_bytes, char *err, size_t err_cap
) {
    if (fl == nullptr || stream == nullptr || (col_spans != nullptr && num_col_spans > 0u) || row_count > 0u) {
        return q4_upload_proj(st, base_suffix, is_lm_prefixed, col_spans, num_col_spans,
                              row_start, row_count, out_p, total_bytes, err, err_cap);
    }
    memset(out_p, 0, sizeof(*out_p));
    auto find_sub = [&](const char *ext, Q4TensorView *v) -> int {
        char key[256];
        snprintf(key, sizeof(key), "%s.%s", base_suffix, ext);
        return is_lm_prefixed ? q4_st_find_lm(st, key, v) : q4_st_find(st, key, v);
    };
    Q4TensorView tv_tr{}, tv_suh{}, tv_svh{};
    if (find_sub("trellis", &tv_tr) && find_sub("suh", &tv_suh) && find_sub("svh", &tv_svh)) {
        if (tv_tr.ndim != 3u) {
            snprintf(err, err_cap, "unexpected EXL3 trellis ndim=%u for %s", tv_tr.ndim, base_suffix);
            return SF_ERR_WEIGHTS;
        }
        out_p->kind = Q4_PROJ_EXL3;
        out_p->K = (uint32_t)tv_tr.shape[0] * 16u;
        out_p->N = (uint32_t)tv_tr.shape[1] * 16u;
        out_p->k_bits = (uint32_t)(tv_tr.shape[2] / 16u);
        out_p->mul1_code = 0x83DCD12Du;
        SfStatus s = fl->upload_parallel_async(tv_tr.data, tv_tr.nbytes, &out_p->w, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        s = fl->upload_small_async(tv_suh.data, (size_t)out_p->K * 2u, &out_p->suh, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        return fl->upload_small_async(tv_svh.data, (size_t)out_p->N * 2u, &out_p->svh, stream, total_bytes, err, err_cap);
    }
    Q4TensorView tv_i8{}, tv_sc{};
    if (find_sub("int8_w32", &tv_i8) && find_sub("int8_w32_scales", &tv_sc)) {
        out_p->kind = Q4_PROJ_INT8_W32;
        out_p->N = (uint32_t)tv_i8.shape[0];
        out_p->K = (uint32_t)tv_i8.shape[1];
        SfStatus s = fl->upload_parallel_async(tv_i8.data, tv_i8.nbytes, &out_p->w, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        return fl->upload_small_async(tv_sc.data, tv_sc.nbytes, &out_p->suh, stream, total_bytes, err, err_cap);
    }
    Q4TensorView tv_w{};
    if (!find_sub("weight", &tv_w)) {
        snprintf(err, err_cap, "missing projection tensor: %s", base_suffix);
        return SF_ERR_WEIGHTS;
    }
    out_p->kind = (tv_w.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
    out_p->N = (uint32_t)tv_w.shape[0];
    out_p->K = (uint32_t)tv_w.shape[1];
    return fl->upload_parallel_async(tv_w.data, tv_w.nbytes, &out_p->w, stream, total_bytes, err, err_cap);
}

static inline SfStatus q4_upload_stacked_f16_proj_fast(
    const Q4StIndex *st, const char *suffix_a, const char *suffix_b,
    Q4DevProj *out_p, Q4FastLoadCtx *fl, hipStream_t stream,
    size_t *total_bytes, char *err, size_t err_cap
) {
    if (fl == nullptr || stream == nullptr) {
        return q4_upload_stacked_f16_proj(st, suffix_a, suffix_b, out_p, total_bytes, err, err_cap);
    }
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView va{}, vb{};
    if (!q4_st_find_lm(st, suffix_a, &va) || !q4_st_find_lm(st, suffix_b, &vb)) {
        snprintf(err, err_cap, "missing stacked tensor pair: %s / %s", suffix_a, suffix_b);
        return SF_ERR_WEIGHTS;
    }
    if (va.dtype != vb.dtype || va.shape[1] != vb.shape[1]
        || (va.dtype != Q4_DTYPE_BF16 && va.dtype != Q4_DTYPE_F16)) {
        return q4_upload_stacked_f16_proj(st, suffix_a, suffix_b, out_p, total_bytes, err, err_cap);
    }
    const uint32_t K = (uint32_t)va.shape[1];
    const uint32_t N = (uint32_t)(va.shape[0] + vb.shape[0]);
    if ((N & 15u) != 0u || (K & 31u) != 0u) {
        return q4_upload_stacked_f16_proj(st, suffix_a, suffix_b, out_p, total_bytes, err, err_cap);
    }
    const size_t tot_raw = va.nbytes + vb.nbytes;
    SfStatus s = fl->ensure_dev(tot_raw, err, err_cap);
    if (s != SF_OK) return s;
    if ((s = fl->stage_to_dev_async(va.data, va.nbytes, fl->d_raw, stream, err, err_cap)) != SF_OK) return s;
    if ((s = fl->stage_to_dev_async(vb.data, vb.nbytes, fl->d_raw + va.nbytes, stream, err, err_cap)) != SF_OK) return s;

    const uint32_t nt = N >> 4u, ng = K >> 5u;
    const size_t wb = (size_t)N * K, sb = (size_t)N * ng * 2u;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, wb), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sb), err, err_cap);
    q4_quant_raw_i8_tiled_kernel<<<dim3(nt, ng), 32u, 0, stream>>>(
        fl->d_raw, va.dtype, (uint64_t *)dw, (uint16_t *)ds, K, ng);
    out_p->kind = Q4_PROJ_INT8_W32_TILED;
    out_p->K = K; out_p->N = N; out_p->w = dw; out_p->suh = ds;
    if (total_bytes != nullptr) *total_bytes += wb + sb;
    return SF_OK;
}

static inline SfStatus q4_df_upload_norm_fast(
    const Q4StIndex *st, const char *name, uint32_t count, float **out_dev,
    Q4FastLoadCtx *fl, hipStream_t stream, size_t *total_bytes, char *err, size_t err_cap
) {
    Q4TensorView tv{};
    if (!q4_st_find(st, name, &tv)) {
        snprintf(err, err_cap, "DFlash2 missing norm: %s", name);
        return SF_ERR_WEIGHTS;
    }
    std::vector<float> tmp(count);
    SfStatus s = q4_st_read_f32(&tv, tmp.data(), count, 0);
    if (s != SF_OK) return s;
    void *d = nullptr;
    s = fl->upload_small_async(tmp.data(), (size_t)count * sizeof(float), &d, stream, total_bytes, err, err_cap);
    if (s != SF_OK) return s;
    *out_dev = (float *)d;
    return SF_OK;
}

/* Parallel sequential pread shard warmer: saturates NVMe (~4.7 GB/s) into OS page cache
 * while loader streams warm pages to GPU via NonCoherent H2D DMA (~28.5 GB/s). */
struct Q4ShardWarmer {
#ifdef __linux__
    struct Chunk { int fd; const uint8_t *mp; uint64_t off; size_t len; };
    std::vector<int> fds;
    std::vector<Chunk> chunks;
    std::vector<std::thread> threads;
    std::atomic<size_t> next{ 0u };
    std::atomic<int> stop{ 0 };

    void start(const char *model_dir, const Q4StIndex *st) {
        if (!model_dir || !st || st->num_shards == 0u) return;
        constexpr size_t kChunk = 4u * 1024u * 1024u;
        for (uint32_t i = 0u; i < st->num_shards; ++i) {
            if (!st->shards[i].filename || !st->shards[i].mmap.data || st->shards[i].mmap.size == 0u) continue;
            char p[1024];
            snprintf(p, sizeof(p), "%s/%s", model_dir, st->shards[i].filename);
            int fd = open(p, O_RDONLY);
            if (fd < 0) continue;
            fds.push_back(fd);
            const uint64_t sz = st->shards[i].mmap.size;
            const uint8_t *mp = st->shards[i].mmap.data;
            for (uint64_t off = 0u; off < sz; off += kChunk) {
                const size_t len = (sz - off < kChunk) ? (size_t)(sz - off) : kChunk;
                chunks.push_back({ fd, mp, off, len });
            }
        }
        if (chunks.empty()) return;
        unsigned hw = std::thread::hardware_concurrency();
        uint32_t nt = (hw > 0u) ? ((hw < 12u) ? hw : 12u) : 8u;
        const long pg = sysconf(_SC_PAGESIZE);
        threads.reserve(nt);
        for (uint32_t t = 0u; t < nt; ++t) {
            threads.emplace_back([this, pg]() {
                std::vector<uint8_t> buf(4u * 1024u * 1024u);
                std::vector<unsigned char> mc((pg > 0) ? ((4u * 1024u * 1024u + (size_t)pg - 1u) / (size_t)pg + 1u) : 0u);
                for (;;) {
                    if (stop.load(std::memory_order_relaxed)) break;
                    const size_t ci = next.fetch_add(1u, std::memory_order_relaxed);
                    if (ci >= chunks.size()) break;
                    const Chunk &c = chunks[ci];
                    if (pg > 0 && !mc.empty()) {
                        const uint64_t aoff = c.off & ~((uint64_t)pg - 1u);
                        const size_t alen = (size_t)((c.off + c.len) - aoff);
                        const size_t npg = (alen + (size_t)pg - 1u) / (size_t)pg;
                        if (npg <= mc.size() && mincore((void *)(c.mp + aoff), alen, mc.data()) == 0) {
                            bool all_in = true;
                            for (size_t k = 0u; k < npg; ++k) if ((mc[k] & 1u) == 0u) { all_in = false; break; }
                            if (all_in) continue;
                        }
                    }
                    size_t done = 0u;
                    while (done < c.len && !stop.load(std::memory_order_relaxed)) {
                        ssize_t n = pread(c.fd, buf.data() + done, c.len - done, (off_t)(c.off + done));
                        if (n <= 0) break;
                        done += (size_t)n;
                    }
                }
            });
        }
    }
    void finish() {
        stop.store(1, std::memory_order_relaxed);
        for (auto &th : threads) if (th.joinable()) th.join();
        threads.clear();
        for (int fd : fds) close(fd);
        fds.clear();
        chunks.clear();
    }
    ~Q4ShardWarmer() { finish(); }
#else
    void start(const char *, const Q4StIndex *) {}
    void finish() {}
#endif
};

#endif /* Q4_HIP_FAST_PROJ_HPP */
