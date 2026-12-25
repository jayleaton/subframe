/*
 * lmf_hip_wmma_repack.h — Strictly opt-in offline / load-time weight-layout
 * repack helpers for Wave32 WMMA 16x16 tile ordering (WMMA11 / WMMA12).
 *
 * Tile layout (Wave32, 16x16 = 256 elements per tile):
 *   - 32 lanes per wave, 8 contiguous elements per lane.
 *   - Lane `l` (0..31) owns column `col = l & 15` and 8 rows:
 *       row = ((l >> 4) * 8) + elem_in_lane   (elem_in_lane in 0..7).
 *   - Packed tile-major order: [tile_row][tile_col][lane][elem_in_lane].
 *   - Pure C11 / C++17, zero heap allocations, invertible round-trip.
 */
#ifndef LMF_HIP_WMMA_REPACK_H
#define LMF_HIP_WMMA_REPACK_H

#include "lmframe_core.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LMF_HIP_WMMA_TILE_DIM   16u
#define LMF_HIP_WMMA_WAVE_SIZE  32u
#define LMF_HIP_WMMA_LANE_ELEMS 8u
#define LMF_HIP_WMMA_TILE_ELEMS (LMF_HIP_WMMA_TILE_DIM * LMF_HIP_WMMA_TILE_DIM)

static inline void lmf_hip_wmma_lane_to_rc(
    uint32_t lane,
    uint32_t elem_in_lane,
    uint32_t *out_row,
    uint32_t *out_col
) {
    uint32_t half = (lane >> 4u) & 1u;
    *out_row = (half * LMF_HIP_WMMA_LANE_ELEMS) + (elem_in_lane & 7u);
    *out_col = lane & 15u;
}

static inline int lmf_hip_wmma_dims_valid(uint32_t rows, uint32_t cols) {
    return (rows > 0u) && (cols > 0u)
        && ((rows % LMF_HIP_WMMA_TILE_DIM) == 0u)
        && ((cols % LMF_HIP_WMMA_TILE_DIM) == 0u);
}

/* Repack row-major [rows, cols] uint16_t (FP16/BF16) into Wave32 16x16 WMMA tiles. */
static inline LmfStatus lmf_hip_wmma_repack_u16_tile16(
    const uint16_t *src,
    uint16_t *dst,
    uint32_t rows,
    uint32_t cols
) {
    if (src == NULL || dst == NULL || src == dst || !lmf_hip_wmma_dims_valid(rows, cols)) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t tile_rows = rows / LMF_HIP_WMMA_TILE_DIM;
    uint32_t tile_cols = cols / LMF_HIP_WMMA_TILE_DIM;
    size_t out_idx = 0u;

    for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
        uint32_t base_r = tr * LMF_HIP_WMMA_TILE_DIM;
        for (uint32_t tc = 0u; tc < tile_cols; ++tc) {
            uint32_t base_c = tc * LMF_HIP_WMMA_TILE_DIM;
            for (uint32_t lane = 0u; lane < LMF_HIP_WMMA_WAVE_SIZE; ++lane) {
                for (uint32_t e = 0u; e < LMF_HIP_WMMA_LANE_ELEMS; ++e) {
                    uint32_t lr = 0u;
                    uint32_t lc = 0u;
                    lmf_hip_wmma_lane_to_rc(lane, e, &lr, &lc);
                    size_t src_idx = (size_t)(base_r + lr) * (size_t)cols + (size_t)(base_c + lc);
                    dst[out_idx++] = src[src_idx];
                }
            }
        }
    }
    return LMF_OK;
}

/* Inverse unpack: Wave32 16x16 WMMA tiles -> row-major [rows, cols] uint16_t. */
static inline LmfStatus lmf_hip_wmma_unpack_u16_tile16(
    const uint16_t *src,
    uint16_t *dst,
    uint32_t rows,
    uint32_t cols
) {
    if (src == NULL || dst == NULL || src == dst || !lmf_hip_wmma_dims_valid(rows, cols)) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t tile_rows = rows / LMF_HIP_WMMA_TILE_DIM;
    uint32_t tile_cols = cols / LMF_HIP_WMMA_TILE_DIM;
    size_t in_idx = 0u;

    for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
        uint32_t base_r = tr * LMF_HIP_WMMA_TILE_DIM;
        for (uint32_t tc = 0u; tc < tile_cols; ++tc) {
            uint32_t base_c = tc * LMF_HIP_WMMA_TILE_DIM;
            for (uint32_t lane = 0u; lane < LMF_HIP_WMMA_WAVE_SIZE; ++lane) {
                for (uint32_t e = 0u; e < LMF_HIP_WMMA_LANE_ELEMS; ++e) {
                    uint32_t lr = 0u;
                    uint32_t lc = 0u;
                    lmf_hip_wmma_lane_to_rc(lane, e, &lr, &lc);
                    size_t dst_idx = (size_t)(base_r + lr) * (size_t)cols + (size_t)(base_c + lc);
                    dst[dst_idx] = src[in_idx++];
                }
            }
        }
    }
    return LMF_OK;
}

/* Repack row-major [rows, cols] uint8_t (FP8/INT8/packed-W4A8) into Wave32 16x16 tiles. */
static inline LmfStatus lmf_hip_wmma_repack_u8_tile16(
    const uint8_t *src,
    uint8_t *dst,
    uint32_t rows,
    uint32_t cols
) {
    if (src == NULL || dst == NULL || src == dst || !lmf_hip_wmma_dims_valid(rows, cols)) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t tile_rows = rows / LMF_HIP_WMMA_TILE_DIM;
    uint32_t tile_cols = cols / LMF_HIP_WMMA_TILE_DIM;
    size_t out_idx = 0u;

    for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
        uint32_t base_r = tr * LMF_HIP_WMMA_TILE_DIM;
        for (uint32_t tc = 0u; tc < tile_cols; ++tc) {
            uint32_t base_c = tc * LMF_HIP_WMMA_TILE_DIM;
            for (uint32_t lane = 0u; lane < LMF_HIP_WMMA_WAVE_SIZE; ++lane) {
                for (uint32_t e = 0u; e < LMF_HIP_WMMA_LANE_ELEMS; ++e) {
                    uint32_t lr = 0u;
                    uint32_t lc = 0u;
                    lmf_hip_wmma_lane_to_rc(lane, e, &lr, &lc);
                    size_t src_idx = (size_t)(base_r + lr) * (size_t)cols + (size_t)(base_c + lc);
                    dst[out_idx++] = src[src_idx];
                }
            }
        }
    }
    return LMF_OK;
}

/* Inverse unpack: Wave32 16x16 WMMA tiles -> row-major [rows, cols] uint8_t. */
static inline LmfStatus lmf_hip_wmma_unpack_u8_tile16(
    const uint8_t *src,
    uint8_t *dst,
    uint32_t rows,
    uint32_t cols
) {
    if (src == NULL || dst == NULL || src == dst || !lmf_hip_wmma_dims_valid(rows, cols)) {
        return LMF_ERR_INVALID_ARG;
    }

    uint32_t tile_rows = rows / LMF_HIP_WMMA_TILE_DIM;
    uint32_t tile_cols = cols / LMF_HIP_WMMA_TILE_DIM;
    size_t in_idx = 0u;

    for (uint32_t tr = 0u; tr < tile_rows; ++tr) {
        uint32_t base_r = tr * LMF_HIP_WMMA_TILE_DIM;
        for (uint32_t tc = 0u; tc < tile_cols; ++tc) {
            uint32_t base_c = tc * LMF_HIP_WMMA_TILE_DIM;
            for (uint32_t lane = 0u; lane < LMF_HIP_WMMA_WAVE_SIZE; ++lane) {
                for (uint32_t e = 0u; e < LMF_HIP_WMMA_LANE_ELEMS; ++e) {
                    uint32_t lr = 0u;
                    uint32_t lc = 0u;
                    lmf_hip_wmma_lane_to_rc(lane, e, &lr, &lc);
                    size_t dst_idx = (size_t)(base_r + lr) * (size_t)cols + (size_t)(base_c + lc);
                    dst[dst_idx] = src[in_idx++];
                }
            }
        }
    }
    return LMF_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LMF_HIP_WMMA_REPACK_H */
