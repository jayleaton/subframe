/*
 * q4_tp2_exl3_api.hpp — Shared TP=2 lossless EXL3 FP16 wide-GEMM & dense WMMA declarations.
 */
#ifndef Q4_TP2_EXL3_API_HPP
#define Q4_TP2_EXL3_API_HPP

#include <stddef.h>
#include <stdint.h>
#include <hip/hip_runtime.h>
#include "q4_w10_api.hpp"

struct Q4Tp2Exl3Rs {
    float    *peer_recv;
    uint32_t *peer_flag;
    uint32_t *local_flag;
    uint32_t *dev_epoch;
    uint32_t *dev_block_done;
    uint32_t  rank;
    size_t    slot_f32;
};

struct Q4Tp2Exl3P2p {
    float    *peer_recv;
    uint32_t *peer_flag;
    uint32_t *dev_epoch;
    uint32_t *dev_block_done;
    size_t    slot_f32;
};

int q4_tp2_exl3_prefill_dense_group(
    const void *x_bf16, int count,
    const void *const *t_ptrs, const void *const *suh_ptrs, const void *const *svh_ptrs,
    void *const *y_ptrs, const uint32_t *ns, const int *y_is_f32,
    uint32_t halves, uint32_t M, uint32_t K,
    uint8_t *scratch, size_t scratch_bytes, hipStream_t stream
);

int q4_tp2_exl3_prefill_dense_rs(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4Tp2Exl3Rs rs, Q4W10Scratch *sc, hipStream_t stream
);

int q4_tp2_mm16_dense_p2p(
    const void *x_bf16, const void *t_ptr, const void *suh_ptr, const void *svh_ptr,
    float *y_f32, uint32_t halves, uint32_t M, uint32_t K, uint32_t N,
    Q4W10Scratch *sc, Q4Tp2Exl3P2p p2p, const uint32_t *d_actual_M, hipStream_t stream
);

void q4_tp2_dense_bf16_wmma(
    const uint16_t *x_bf16, const uint16_t *w_bf16, void *y_out,
    int out_is_f32, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
);

void q4_tp2_dense_f16_pair_wmma(
    const uint16_t *x_bf16, const uint16_t *wa, const uint16_t *wb,
    uint16_t *ya_bf16, uint16_t *yb_bf16, uint32_t M, uint32_t K, uint32_t N, hipStream_t stream
);

#endif /* Q4_TP2_EXL3_API_HPP */
