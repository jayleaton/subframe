/*
 * q4_tp2_shard.hpp — Load-time EXL3, dense, and EP2 weight sharding helpers
 * for Qwen4-35B-A3B TP=2 on 2x R9700 (gfx1201).
 *
 * Every sharded dimension is an exact multiple of 128 (fwht128 block size):
 *   - GDN in_proj_qkv [2048 Q | 2048 K | 4096 V]: sliced per sub-block into
 *     [1024 Q | 1024 K | 2048 V] on each rank!
 *   - GDN in_proj_z [4096]: column-sliced [2048] per rank.
 *   - GDN out_proj [2048, 4096]: row-sliced K=[2048] per rank -> partial sum.
 *   - QSA q_proj [8192]: column-sliced [4096] (8 Q heads + 8 gate heads).
 *   - QSA k_proj/v_proj [512]: column-sliced [256] (1 KV head per rank).
 *   - QSA o_proj [2048, 4096]: row-sliced K=[2048] per rank -> partial sum.
 *   - MoE routed experts: balanced TP=2 across all 256 experts (gate/up
 *     column-sliced 512->256, down row-sliced 512->256 per rank).
 *   - MoE shared_expert: gate/up column-sliced 512->256, down row-sliced 512->256.
 *   - lm_head: vocab-sharded across both ranks (124,160 rows/rank) with P2P merge.
 *   - DFlash2: 5-layer drafter runs on Rank 0; draft hidden states broadcast to
 *     both ranks for sharded lm_head evaluation.
 */
#ifndef Q4_TP2_SHARD_HPP
#define Q4_TP2_SHARD_HPP

#include "q4_hip_common.hpp"
#include "q4_safetensors.h"

#include <vector>

struct Q4SliceSpan {
    uint32_t start;
    uint32_t count;
};

static SfStatus q4_upload_raw(const void *src, size_t nbytes, void **out_dev,
                              size_t *total_bytes, char *err, size_t err_cap) {
    void *d = nullptr;
    Q4_HIP_CK(hipMalloc(&d, nbytes), err, err_cap);
    Q4_HIP_CK(hipMemcpy(d, src, nbytes, hipMemcpyHostToDevice), err, err_cap);
    *out_dev = d;
    if (total_bytes != nullptr) *total_bytes += nbytes;
    return SF_OK;
}

static SfStatus q4_upload_f32_vec(
    const Q4StIndex *st, const char *suffix, uint32_t offset, uint32_t count,
    int centred_norm, float **out_dev, size_t *total_bytes, char *err, size_t err_cap
) {
    Q4TensorView tv{};
    if (!q4_st_find_lm(st, suffix, &tv)) {
        snprintf(err, err_cap, "missing tensor: %s", suffix);
        return SF_ERR_WEIGHTS;
    }
    size_t full_n = 1u;
    for (uint32_t i = 0u; i < tv.ndim; ++i) full_n *= (size_t)tv.shape[i];
    if ((size_t)offset + count > full_n) {
        snprintf(err, err_cap, "tensor %s slice [%u..%u) exceeds %zu",
                 suffix, offset, offset + count, full_n);
        return SF_ERR_WEIGHTS;
    }
    std::vector<float> tmp(full_n);
    int add_one = (centred_norm && st->norms_around_one == 0u) ? 1 : 0;
    SfStatus status = q4_st_read_f32(&tv, tmp.data(), full_n, add_one);
    if (status != SF_OK) return status;
    void *dev = nullptr;
    status = q4_upload_raw(tmp.data() + offset, (size_t)count * sizeof(float), &dev,
                           total_bytes, err, err_cap);
    if (status != SF_OK) return status;
    *out_dev = (float *)dev;
    return SF_OK;
}

/*
 * Upload a linear projection (EXL3, BF16, F16, or INT8_W32) with optional output-column
 * multi-span slicing (col_spans) OR input-row slicing (row_start, row_count).
 */
static SfStatus q4_upload_proj(
    const Q4StIndex    *st,
    const char         *base_suffix, /* without .trellis/.weight; empty prefix if top-level */
    int                 is_lm_prefixed,
    const Q4SliceSpan  *col_spans,   /* nullable -> full N */
    uint32_t            num_col_spans,
    uint32_t            row_start,   /* 0 -> full K unless row_count > 0 */
    uint32_t            row_count,
    Q4DevProj          *out_p,
    size_t             *total_bytes,
    char               *err,
    size_t              err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    auto find_sub = [&](const char *ext, Q4TensorView *v) -> int {
        char key[256];
        snprintf(key, sizeof(key), "%s.%s", base_suffix, ext);
        return is_lm_prefixed ? q4_st_find_lm(st, key, v) : q4_st_find(st, key, v);
    };

    Q4TensorView tv_tr{}, tv_suh{}, tv_svh{};
    if (find_sub("trellis", &tv_tr) && find_sub("suh", &tv_suh) && find_sub("svh", &tv_svh)) {
        /* EXL3 tensor: trellis [K/16, N/16, k_bits*16] I16 */
        if (tv_tr.ndim != 3u) {
            snprintf(err, err_cap, "unexpected EXL3 trellis ndim=%u for %s", tv_tr.ndim, base_suffix);
            return SF_ERR_WEIGHTS;
        }
        const uint32_t kt_full = (uint32_t)tv_tr.shape[0];
        const uint32_t nt_full = (uint32_t)tv_tr.shape[1];
        const uint32_t k_bits  = (uint32_t)(tv_tr.shape[2] / 16u);
        const uint32_t K_full  = kt_full * 16u;
        const uint32_t N_full  = nt_full * 16u;
        const size_t tile_bytes = (size_t)tv_tr.shape[2] * 2u; /* I16 */

        const uint32_t k0 = (row_count > 0u) ? row_start : 0u;
        const uint32_t K_out = (row_count > 0u) ? row_count : K_full;
        const uint32_t kt0 = k0 / 16u;
        const uint32_t kt_out = K_out / 16u;

        Q4SliceSpan full_col = { 0u, N_full };
        if (col_spans == nullptr || num_col_spans == 0u) {
            col_spans = &full_col;
            num_col_spans = 1u;
        }
        uint32_t N_out = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) N_out += col_spans[s].count;
        const uint32_t nt_out = N_out / 16u;

        out_p->kind = Q4_PROJ_EXL3;
        out_p->K = K_out;
        out_p->N = N_out;
        out_p->k_bits = k_bits;
        out_p->mul1_code = 0x83DCD12Du;

        /* Slice trellis [kt_out, nt_out, tile_bytes] */
        if (kt0 == 0u && kt_out == kt_full && num_col_spans == 1u
            && col_spans[0].start == 0u && col_spans[0].count == N_full) {
            SfStatus st_u = q4_upload_raw(tv_tr.data, tv_tr.nbytes, &out_p->w, total_bytes, err, err_cap);
            if (st_u != SF_OK) return st_u;
        } else {
            size_t out_bytes = (size_t)kt_out * nt_out * tile_bytes;
            std::vector<uint8_t> buf(out_bytes);
            for (uint32_t kt = 0u; kt < kt_out; ++kt) {
                const uint8_t *src_row = tv_tr.data + (size_t)(kt0 + kt) * nt_full * tile_bytes;
                uint8_t *dst_row = buf.data() + (size_t)kt * nt_out * tile_bytes;
                size_t dst_off = 0u;
                for (uint32_t s = 0u; s < num_col_spans; ++s) {
                    size_t nt_s = col_spans[s].start / 16u;
                    size_t nt_c = col_spans[s].count / 16u;
                    memcpy(dst_row + dst_off, src_row + nt_s * tile_bytes, nt_c * tile_bytes);
                    dst_off += nt_c * tile_bytes;
                }
            }
            SfStatus st_u = q4_upload_raw(buf.data(), buf.size(), &out_p->w, total_bytes, err, err_cap);
            if (st_u != SF_OK) return st_u;
        }

        /* Slice suh [K_out] F16 and svh [N_out] F16 */
        SfStatus st_s = q4_upload_raw(tv_suh.data + (size_t)k0 * 2u, (size_t)K_out * 2u,
                                      &out_p->suh, total_bytes, err, err_cap);
        if (st_s != SF_OK) return st_s;
        std::vector<uint16_t> svh_buf(N_out);
        uint32_t off_n = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) {
            memcpy(svh_buf.data() + off_n, tv_svh.data + (size_t)col_spans[s].start * 2u,
                   (size_t)col_spans[s].count * 2u);
            off_n += col_spans[s].count;
        }
        return q4_upload_raw(svh_buf.data(), svh_buf.size() * 2u, &out_p->svh, total_bytes, err, err_cap);
    }

    /* Check INT8_W32 (`int8_w32` + `int8_w32_scales`) */
    Q4TensorView tv_i8{}, tv_sc{};
    if (find_sub("int8_w32", &tv_i8) && find_sub("int8_w32_scales", &tv_sc)) {
        const uint32_t N_full = (uint32_t)tv_i8.shape[0];
        const uint32_t K_full = (uint32_t)tv_i8.shape[1];
        const uint32_t k0 = (row_count > 0u) ? row_start : 0u;
        const uint32_t K_out = (row_count > 0u) ? row_count : K_full;
        Q4SliceSpan full_col = { 0u, N_full };
        if (col_spans == nullptr || num_col_spans == 0u) { col_spans = &full_col; num_col_spans = 1u; }
        uint32_t N_out = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) N_out += col_spans[s].count;
        out_p->kind = Q4_PROJ_INT8_W32;
        out_p->K = K_out;
        out_p->N = N_out;
        const uint32_t sg_full = K_full >> 5u;
        const uint32_t sg0 = k0 >> 5u;
        const uint32_t sg_out = K_out >> 5u;
        std::vector<uint8_t> wb((size_t)N_out * K_out);
        std::vector<uint16_t> sb((size_t)N_out * sg_out);
        uint32_t dst_r = 0u;
        for (uint32_t s = 0u; s < num_col_spans; ++s) {
            for (uint32_t r = 0u; r < col_spans[s].count; ++r) {
                uint32_t src_r = col_spans[s].start + r;
                memcpy(wb.data() + (size_t)(dst_r + r) * K_out,
                       tv_i8.data + (size_t)src_r * K_full + k0, K_out);
                memcpy(sb.data() + (size_t)(dst_r + r) * sg_out,
                       tv_sc.data + ((size_t)src_r * sg_full + sg0) * 2u, (size_t)sg_out * 2u);
            }
            dst_r += col_spans[s].count;
        }
        SfStatus st1 = q4_upload_raw(wb.data(), wb.size(), &out_p->w, total_bytes, err, err_cap);
        if (st1 != SF_OK) return st1;
        return q4_upload_raw(sb.data(), sb.size() * 2u, &out_p->suh, total_bytes, err, err_cap);
    }

    /* Dense BF16 or F16 (`weight`) — optionally quantize to INT8_W32 at load time! */
    Q4TensorView tv_w{};
    if (!find_sub("weight", &tv_w)) {
        snprintf(err, err_cap, "missing projection tensor: %s", base_suffix);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t N_full = (uint32_t)tv_w.shape[0];
    const uint32_t K_full = (uint32_t)tv_w.shape[1];
    const uint32_t k0 = (row_count > 0u) ? row_start : 0u;
    const uint32_t K_out = (row_count > 0u) ? row_count : K_full;
    Q4SliceSpan full_col = { 0u, N_full };
    if (col_spans == nullptr || num_col_spans == 0u) { col_spans = &full_col; num_col_spans = 1u; }
    uint32_t N_out = 0u;
    for (uint32_t s = 0u; s < num_col_spans; ++s) N_out += col_spans[s].count;
    out_p->kind = (tv_w.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
    out_p->K = K_out;
    out_p->N = N_out;
    std::vector<uint8_t> wb((size_t)N_out * K_out * 2u);
    uint32_t dst_r = 0u;
    for (uint32_t s = 0u; s < num_col_spans; ++s) {
        for (uint32_t r = 0u; r < col_spans[s].count; ++r) {
            uint32_t src_r = col_spans[s].start + r;
            memcpy(wb.data() + (size_t)(dst_r + r) * K_out * 2u,
                   tv_w.data + ((size_t)src_r * K_full + k0) * 2u, (size_t)K_out * 2u);
        }
        dst_r += col_spans[s].count;
    }
    return q4_upload_raw(wb.data(), wb.size(), &out_p->w, total_bytes, err, err_cap);
}

static SfStatus q4_quantize_half_rows_to_i8(
    const uint16_t *src, uint32_t N, uint32_t K, int is_f16,
    Q4DevProj *out_p, size_t *total_bytes, char *err, size_t err_cap
) {
    const uint32_t ng = K >> 5u;
    std::vector<int8_t> q((size_t)N * K);
    std::vector<uint16_t> sc((size_t)N * ng);
    for (uint32_t r = 0u; r < N; ++r) {
        const uint16_t *sr = src + (size_t)r * K;
        int8_t *qr = q.data() + (size_t)r * K;
        uint16_t *scr = sc.data() + (size_t)r * ng;
        for (uint32_t g = 0u; g < ng; ++g) {
            float amax = 0.0f;
            float vals[32];
            for (uint32_t j = 0u; j < 32u; ++j) {
                uint16_t raw = sr[(size_t)g * 32u + j];
                float fv = 0.0f;
                if (is_f16) {
                    __half hh;
                    memcpy(&hh, &raw, 2u);
                    fv = __half2float(hh);
                } else {
                    uint32_t bits = (uint32_t)raw << 16u;
                    memcpy(&fv, &bits, 4u);
                }
                vals[j] = fv;
                float af = fabsf(fv);
                if (af > amax) amax = af;
            }
            float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            __half hs = __float2half(s);
            uint16_t hbits = 0u;
            memcpy(&hbits, &hs, 2u);
            scr[g] = hbits;
            float inv = (amax > 0.0f) ? (1.0f / __half2float(hs)) : 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                int qi = (int)lrintf(vals[j] * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                qr[(size_t)g * 32u + j] = (int8_t)qi;
            }
        }
    }
    memset(out_p, 0, sizeof(*out_p));
    out_p->kind = Q4_PROJ_INT8_W32;
    out_p->K = K;
    out_p->N = N;
    SfStatus st1 = q4_upload_raw(q.data(), q.size(), &out_p->w, total_bytes, err, err_cap);
    if (st1 != SF_OK) return st1;
    return q4_upload_raw(sc.data(), sc.size() * 2u, &out_p->suh, total_bytes, err, err_cap);
}

/* Upload dense projection, quantizing BF16/F16 to INT8_W32 at load time (2x smaller & faster). */
static SfStatus q4_upload_proj_hc_i8(
    const Q4StIndex *st,
    const char      *base_suffix,
    Q4DevProj       *out_p,
    size_t          *total_bytes,
    char            *err,
    size_t           err_cap
) {
    char key[256];
    Q4TensorView tv_chk{};
    snprintf(key, sizeof(key), "%s.int8_w32", base_suffix);
    if (q4_st_find_lm(st, key, &tv_chk)) {
        return q4_upload_proj(st, base_suffix, 1, nullptr, 0u, 0u, 0u, out_p, total_bytes, err, err_cap);
    }
    snprintf(key, sizeof(key), "%s.trellis", base_suffix);
    if (q4_st_find_lm(st, key, &tv_chk)) {
        return q4_upload_proj(st, base_suffix, 1, nullptr, 0u, 0u, 0u, out_p, total_bytes, err, err_cap);
    }
    snprintf(key, sizeof(key), "%s.weight", base_suffix);
    Q4TensorView tv_w{};
    if (!q4_st_find_lm(st, key, &tv_w) || tv_w.ndim != 2u || (tv_w.shape[1] & 31u) != 0u) {
        return q4_upload_proj(st, base_suffix, 1, nullptr, 0u, 0u, 0u, out_p, total_bytes, err, err_cap);
    }
    return q4_quantize_half_rows_to_i8(
        reinterpret_cast<const uint16_t *>(tv_w.data), (uint32_t)tv_w.shape[0],
        (uint32_t)tv_w.shape[1], (tv_w.dtype == Q4_DTYPE_F16) ? 1 : 0,
        out_p, total_bytes, err, err_cap
    );
}

/* Stack two same-K dense F16/BF16 projections vertically and quantize to INT8_W32 if aligned. */
static SfStatus q4_upload_stacked_f16_proj(
    const Q4StIndex *st,
    const char      *suffix_a,
    const char      *suffix_b,
    Q4DevProj       *out_p,
    size_t          *total_bytes,
    char            *err,
    size_t           err_cap
) {
    memset(out_p, 0, sizeof(*out_p));
    Q4TensorView va{}, vb{};
    if (!q4_st_find_lm(st, suffix_a, &va) || !q4_st_find_lm(st, suffix_b, &vb)) {
        snprintf(err, err_cap, "missing stacked tensor pair: %s / %s", suffix_a, suffix_b);
        return SF_ERR_WEIGHTS;
    }
    if (va.dtype != vb.dtype || va.shape[1] != vb.shape[1]) {
        snprintf(err, err_cap, "mismatched stacked pair %s / %s", suffix_a, suffix_b);
        return SF_ERR_WEIGHTS;
    }
    const uint32_t K = (uint32_t)va.shape[1];
    const uint32_t N = (uint32_t)(va.shape[0] + vb.shape[0]);
    std::vector<uint8_t> buf(va.nbytes + vb.nbytes);
    memcpy(buf.data(), va.data, va.nbytes);
    memcpy(buf.data() + va.nbytes, vb.data, vb.nbytes);
    if ((N & 15u) == 0u && (K & 31u) == 0u) {
        return q4_quantize_half_rows_to_i8(
            reinterpret_cast<const uint16_t *>(buf.data()), N, K,
            (va.dtype == Q4_DTYPE_F16) ? 1 : 0, out_p, total_bytes, err, err_cap
        );
    }
    out_p->kind = (va.dtype == Q4_DTYPE_F16) ? Q4_PROJ_F16 : Q4_PROJ_BF16;
    out_p->K = K;
    out_p->N = N;
    return q4_upload_raw(buf.data(), buf.size(), &out_p->w, total_bytes, err, err_cap);
}

#endif /* Q4_TP2_SHARD_HPP */
