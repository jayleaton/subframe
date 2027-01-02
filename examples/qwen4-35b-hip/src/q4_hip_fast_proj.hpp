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

/* Direct GPU BF16/F16 -> Q4_PROJ_INT8_W128_TILED (row-amax + 128-bit coalesced W128 pack). */
__global__ void __launch_bounds__(256) q4_raw_row_amax_to_f16_kernel(
    const uint8_t *__restrict__ src_raw,
    uint32_t        dtype,
    uint16_t       *__restrict__ dst_sc,
    uint32_t        K
) {
    const uint32_t r = blockIdx.x;
    const size_t base = (size_t)r * K;
    float amax = 0.0f;
    for (uint32_t k = threadIdx.x; k < K; k += 256u) {
        amax = fmaxf(amax, fabsf(q4_raw_elem_to_f32(src_raw, dtype, base + k)));
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    __shared__ float sm[8];
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5u] = amax;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, sm[w]);
        const _Float16 hs = (m > 0.0f) ? (_Float16)(m / 127.0f) : (_Float16)1.0f;
        dst_sc[r] = __builtin_bit_cast(uint16_t, hs);
    }
}

__global__ void __launch_bounds__(128) q4_pack_raw_to_tiled_i8_w128_kernel(
    const uint8_t  *__restrict__ src_raw,
    uint32_t        dtype,
    uint4          *__restrict__ dst_w,
    const uint16_t *__restrict__ dst_sc,
    uint32_t        K
) {
    const uint32_t nt = blockIdx.x, kb = blockIdx.y, ng = K >> 5u;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const uint32_t lane16 = (uint32_t)(lane & 15), khalf = (uint32_t)(lane >> 4);
    const uint32_t kg = kb * 4u + (uint32_t)wave;
    const size_t base = (size_t)(nt * 16u + lane16) * K + (size_t)kg * 32u + (size_t)khalf * 8u;
    const float sc_f = (float)__builtin_bit_cast(_Float16, dst_sc[nt * 16u + lane16]);
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    float v0[8], v1[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        v0[i] = q4_raw_elem_to_f32(src_raw, dtype, base + i);
        v1[i] = q4_raw_elem_to_f32(src_raw, dtype, base + 16u + i);
    }
    auto pack4 = [&](float a, float b, float c, float d) -> uint32_t {
        const uint32_t b0 = (uint32_t)(__float2int_rn(fminf(fmaxf(a * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b1 = (uint32_t)(__float2int_rn(fminf(fmaxf(b * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b2 = (uint32_t)(__float2int_rn(fminf(fmaxf(c * inv, -127.0f), 127.0f)) & 0xFF);
        const uint32_t b3 = (uint32_t)(__float2int_rn(fminf(fmaxf(d * inv, -127.0f), 127.0f)) & 0xFF);
        return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
    };
    dst_w[((size_t)nt * ng + kg) * 32u + (uint32_t)lane] = make_uint4(
        pack4(v0[0], v0[1], v0[2], v0[3]), pack4(v0[4], v0[5], v0[6], v0[7]),
        pack4(v1[0], v1[1], v1[2], v1[3]), pack4(v1[4], v1[5], v1[6], v1[7])
    );
}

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
        SfStatus s = fl->upload_tv_parallel_async(&tv_tr, &out_p->w, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        s = fl->upload_tv_parallel_async(&tv_suh, &out_p->suh, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        return fl->upload_tv_parallel_async(&tv_svh, &out_p->svh, stream, total_bytes, err, err_cap);
    }
    Q4TensorView tv_i8{}, tv_sc{};
    if (find_sub("int8_w32", &tv_i8) && find_sub("int8_w32_scales", &tv_sc)) {
        out_p->kind = Q4_PROJ_INT8_W32;
        out_p->N = (uint32_t)tv_i8.shape[0];
        out_p->K = (uint32_t)tv_i8.shape[1];
        SfStatus s = fl->upload_tv_parallel_async(&tv_i8, &out_p->w, stream, total_bytes, err, err_cap);
        if (s != SF_OK) return s;
        return fl->upload_tv_parallel_async(&tv_sc, &out_p->suh, stream, total_bytes, err, err_cap);
    }
    Q4TensorView tv_w{};
    if (!find_sub("weight", &tv_w)) {
        snprintf(err, err_cap, "missing projection tensor: %s", base_suffix);
        return SF_ERR_WEIGHTS;
    }
    out_p->kind = (tv_w.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
    out_p->N = (uint32_t)tv_w.shape[0];
    out_p->K = (uint32_t)tv_w.shape[1];
    return fl->upload_tv_parallel_async(&tv_w, &out_p->w, stream, total_bytes, err, err_cap);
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
#ifndef Q4_ENABLE_TP2
    /* Lossless TP=1: keep native FP16/BF16 stacked PLE kv_proj weights (zero INT8 quantization). */
    void *dw = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, tot_raw), err, err_cap);
    SfStatus s = fl->stage_tv_parallel_to_dev_async(&va, static_cast<uint8_t *>(dw), stream, err, err_cap);
    if (s != SF_OK) { (void)hipFree(dw); return s; }
    s = fl->stage_tv_parallel_to_dev_async(&vb, static_cast<uint8_t *>(dw) + va.nbytes, stream, err, err_cap);
    if (s != SF_OK) { (void)hipFree(dw); return s; }
    out_p->kind = (va.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
    out_p->K = K; out_p->N = N; out_p->w = dw;
    if (total_bytes != nullptr) *total_bytes += tot_raw;
    return SF_OK;
#else
    SfStatus s = fl->ensure_dev(tot_raw, err, err_cap);
    if (s != SF_OK) return s;
    if ((s = fl->stage_tv_parallel_to_dev_async(&va, fl->d_raw, stream, err, err_cap)) != SF_OK) return s;
    if ((s = fl->stage_tv_parallel_to_dev_async(&vb, fl->d_raw + va.nbytes, stream, err, err_cap)) != SF_OK) return s;

    const uint32_t nt = N >> 4u, ng = K >> 5u;
    const size_t wb = (size_t)N * K;
    const size_t sb = (size_t)N * ng * 2u;
    void *dw = nullptr, *ds = nullptr;
    Q4_HIP_CK(hipMalloc(&dw, wb), err, err_cap);
    Q4_HIP_CK(hipMalloc(&ds, sb), err, err_cap);
    q4_quant_raw_i8_tiled_kernel<<<dim3(nt, ng), 32u, 0, stream>>>(
        fl->d_raw, va.dtype, (uint64_t *)dw, (uint16_t *)ds, K, ng);
    out_p->kind = Q4_PROJ_INT8_W32_TILED;
    out_p->K = K; out_p->N = N; out_p->w = dw; out_p->suh = ds;
    if (total_bytes != nullptr) *total_bytes += wb + sb;
    return SF_OK;
#endif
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

#include <algorithm>
#include <memory>

/* Throttled sequential pread shard warmer with progressive POSIX_FADV_DONTNEED eviction:
 * saturates NVMe (~4.7 GB/s, 8 threads x 8 MiB, POSIX_FADV_SEQUENTIAL) while keeping
 * <= throttle_bytes ahead of the loader so warm PLE (~38 GiB) stays ~100% resident! */
struct Q4ShardWarmer {
#ifdef __linux__
    static constexpr uint32_t kMaxShards = 64u;
    static constexpr uint32_t kMaxStages = 41u;
    struct Chunk { int fd; const uint8_t *mp; uint64_t off, goff; size_t len; uint32_t si; };
    std::vector<int> fds;
    std::vector<uint32_t> order;
    std::vector<Chunk> chunks;
    std::vector<std::thread> threads;
    std::thread evict_th;
    std::unique_ptr<std::atomic<uint8_t>[]> chunk_done;
    int shard_fd[kMaxShards];
    uint32_t sc_beg[kMaxShards], sc_end[kMaxShards];
    uint64_t safe_end[kMaxShards][kMaxStages];
    uint64_t evicted_pos[kMaxShards];
    std::atomic<uint64_t> evict_tgt[kMaxShards];
    std::atomic<uint64_t> loader_done{ 0u };
    std::atomic<size_t> next{ 0u };
    std::atomic<int> stop{ 0 }, evict_stop{ 0 };
    uint64_t throttle{ 0u };
    int evict_on{ 0 };

    void start(const char *model_dir, const Q4StIndex *st, uint64_t throttle_bytes = 0u, int do_evict = 0) {
        throttle = throttle_bytes;
        evict_on = do_evict;
        for (uint32_t i = 0u; i < kMaxShards; ++i) {
            shard_fd[i] = -1; sc_beg[i] = sc_end[i] = 0u; evicted_pos[i] = 0u;
            evict_tgt[i].store(0u, std::memory_order_relaxed);
        }
        if (!model_dir || !st || st->num_shards == 0u) return;
        std::vector<uint64_t> max_end(st->num_shards, 0u);
        if (st->num_entries > 0u) {
            for (uint32_t e = 0u; e < st->num_entries; ++e) {
                const Q4StEntry &ent = st->entries[e];
                if (ent.shard_idx >= st->num_shards || ent.name == nullptr) continue;
                if (strncmp(ent.name, "model.visual.", 13u) == 0
                    || strncmp(ent.name, "mtp.", 4u) == 0
                    || strstr(ent.name, ".visual.") != nullptr) continue;
                const uint64_t end = ent.data_offset + ent.nbytes;
                if (end > max_end[ent.shard_idx]) max_end[ent.shard_idx] = end;
            }
        } else {
            for (uint32_t i = 0u; i < st->num_shards; ++i) max_end[i] = st->shards[i].mmap.size;
        }
        order.clear();
        order.reserve(st->num_shards);
        for (uint32_t i = 0u; i < st->num_shards; ++i) {
            if (max_end[i] > 0u && st->shards[i].filename && st->shards[i].mmap.data && st->shards[i].mmap.size > 0u)
                order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return strcmp(st->shards[a].filename, st->shards[b].filename) < 0;
        });
        for (uint32_t si : order) {
            if (si >= kMaxShards) continue;
            const uint64_t sz = (max_end[si] < st->shards[si].mmap.size) ? max_end[si] : st->shards[si].mmap.size;
            for (uint32_t s = 0u; s < kMaxStages; ++s) safe_end[si][s] = sz;
        }
        if (st->num_entries > 0u) {
            for (uint32_t e = 0u; e < st->num_entries; ++e) {
                const Q4StEntry &ent = st->entries[e];
                if (ent.shard_idx >= st->num_shards || ent.shard_idx >= kMaxShards || !ent.name) continue;
                if (strncmp(ent.name, "model.visual.", 13u) == 0
                    || strncmp(ent.name, "mtp.", 4u) == 0
                    || strstr(ent.name, ".visual.") != nullptr) continue;
                int32_t estg = (int32_t)(kMaxStages - 1u);
                const char *lp = strstr(ent.name, "layers.");
                if (lp != nullptr) {
                    const long lid = strtol(lp + 7, nullptr, 10);
                    estg = (lid >= 0 && lid < (long)(kMaxStages - 1u)) ? (int32_t)lid : (int32_t)(kMaxStages - 1u);
                } else if (strstr(ent.name, "embed_tokens.") != nullptr) {
                    estg = -1;
                }
                for (int32_t s = 0; s < estg && s < (int32_t)kMaxStages; ++s) {
                    if (ent.data_offset < safe_end[ent.shard_idx][s]) safe_end[ent.shard_idx][s] = ent.data_offset;
                }
            }
        }
        const size_t kChunk = (evict_on == 2) ? (8u * 1024u * 1024u) : (16u * 1024u * 1024u);
        uint64_t goff = 0u;
        for (uint32_t si : order) {
            char p[1024];
            snprintf(p, sizeof(p), "%s/%s", model_dir, st->shards[si].filename);
            int fd = open(p, O_RDONLY);
            if (fd < 0) continue;
#ifdef POSIX_FADV_SEQUENTIAL
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
            fds.push_back(fd);
            if (si < kMaxShards) { shard_fd[si] = fd; sc_beg[si] = (uint32_t)chunks.size(); }
            const uint64_t sz = (max_end[si] < st->shards[si].mmap.size) ? max_end[si] : st->shards[si].mmap.size;
            const uint8_t *mp = st->shards[si].mmap.data;
            for (uint64_t off = 0u; off < sz; off += kChunk) {
                const size_t len = (sz - off < kChunk) ? (size_t)(sz - off) : kChunk;
                chunks.push_back({ fd, mp, off, goff, len, si });
                goff += (uint64_t)len;
            }
            if (si < kMaxShards) sc_end[si] = (uint32_t)chunks.size();
        }
        if (chunks.empty()) return;
        chunk_done.reset(new std::atomic<uint8_t>[chunks.size()]);
        for (size_t i = 0u; i < chunks.size(); ++i) chunk_done[i].store(0u, std::memory_order_relaxed);
        unsigned hw = std::thread::hardware_concurrency();
        uint32_t nt = (hw > 0u) ? ((hw < 12u) ? hw : 12u) : 8u;
        if (chunks.size() < nt) nt = (uint32_t)chunks.size();
        const long pg = (evict_on == 2) ? 0L : sysconf(_SC_PAGESIZE);
        threads.reserve(nt);
        for (uint32_t t = 0u; t < nt; ++t) {
            threads.emplace_back([this, pg]() {
                constexpr size_t kBuf = 1024u * 1024u;
                std::vector<uint8_t> buf(kBuf);
                std::vector<unsigned char> mc((pg > 0) ? ((16u * 1024u * 1024u + (size_t)pg - 1u) / (size_t)pg + 1u) : 0u);
                for (;;) {
                    if (stop.load(std::memory_order_relaxed)) break;
                    const size_t ci = next.fetch_add(1u, std::memory_order_relaxed);
                    if (ci >= chunks.size()) break;
                    const Chunk &c = chunks[ci];
                    while (throttle > 0u && !stop.load(std::memory_order_relaxed)
                           && c.goff > loader_done.load(std::memory_order_acquire) + throttle) {
                        usleep(500);
                    }
                    if (stop.load(std::memory_order_relaxed)) break;
                    bool skip = (c.si < kMaxShards && (c.off + c.len) <= evict_tgt[c.si].load(std::memory_order_acquire));
                    if (!skip && pg > 0 && !mc.empty()) {
                        const uint64_t aoff = c.off & ~((uint64_t)pg - 1u);
                        const size_t alen = (size_t)((c.off + c.len) - aoff);
                        const size_t npg = (alen + (size_t)pg - 1u) / (size_t)pg;
                        if (npg <= mc.size() && mincore((void *)(c.mp + aoff), alen, mc.data()) == 0) {
                            skip = true;
                            for (size_t k = 0u; k < npg; ++k) if ((mc[k] & 1u) == 0u) { skip = false; break; }
                        }
                    }
                    if (!skip) {
                        size_t done = 0u;
                        while (done < c.len && !stop.load(std::memory_order_relaxed)) {
                            const size_t want = (c.len - done < kBuf) ? (c.len - done) : kBuf;
                            ssize_t n = pread(c.fd, buf.data(), want, (off_t)(c.off + done));
                            if (n <= 0) break;
                            done += (size_t)n;
                        }
                    }
                    chunk_done[ci].store(1u, std::memory_order_release);
                }
            });
        }
#ifdef POSIX_FADV_DONTNEED
        if (evict_on == 1) {
            evict_th = std::thread([this]() {
                while (!evict_stop.load(std::memory_order_relaxed)) {
                    for (uint32_t si : order) {
                        if (si >= kMaxShards || shard_fd[si] < 0) continue;
                        uint64_t tgt = evict_tgt[si].load(std::memory_order_acquire) & ~4095ULL;
                        if (tgt <= evicted_pos[si]) continue;
                        uint64_t safe = tgt;
                        for (uint32_t ci = sc_beg[si]; ci < sc_end[si]; ++ci) {
                            if (chunks[ci].off >= tgt) break;
                            if (!chunk_done[ci].load(std::memory_order_acquire)) {
                                if (chunks[ci].off < safe) safe = chunks[ci].off & ~4095ULL;
                                break;
                            }
                        }
                        if (safe >= evicted_pos[si] + (256ULL * 1024ULL * 1024ULL)) {
                            (void)posix_fadvise(shard_fd[si], (off_t)evicted_pos[si],
                                                (off_t)(safe - evicted_pos[si]), POSIX_FADV_DONTNEED);
                            evicted_pos[si] = safe;
                        }
                    }
                    usleep(5000);
                }
            });
        }
#endif
    }
    void advance_layer(uint32_t layer_id) {
        if (layer_id >= kMaxStages) layer_id = kMaxStages - 1u;
        uint64_t tot = 0u;
        for (uint32_t si : order) {
            if (si >= kMaxShards) continue;
            const uint64_t se = safe_end[si][layer_id];
            tot += se;
            if (evict_on && se > evict_tgt[si].load(std::memory_order_relaxed)) {
                evict_tgt[si].store(se, std::memory_order_release);
            }
        }
        uint64_t cur = loader_done.load(std::memory_order_relaxed);
        while (tot > cur && !loader_done.compare_exchange_weak(cur, tot, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    void finish() {
        stop.store(1, std::memory_order_relaxed);
        for (auto &th : threads) if (th.joinable()) th.join();
        threads.clear();
        evict_stop.store(1, std::memory_order_relaxed);
        if (evict_th.joinable()) evict_th.join();
#ifdef POSIX_FADV_DONTNEED
        if (evict_on) {
            for (int fd : fds) (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
#endif
        for (int fd : fds) close(fd);
        fds.clear();
        chunks.clear();
        order.clear();
    }
    ~Q4ShardWarmer() { finish(); }
#else
    void start(const char *, const Q4StIndex *, uint64_t = 0u, int = 0) {}
    void advance_layer(uint32_t) {}
    void finish() {}
#endif
};

#endif /* Q4_HIP_FAST_PROJ_HPP */
