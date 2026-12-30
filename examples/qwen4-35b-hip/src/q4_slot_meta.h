/*
 * q4_slot_meta.h — Slot-agnostic execution & verify-commit metadata shared by core and Wave 10 QSA.
 */
#ifndef Q4_SLOT_META_H
#define Q4_SLOT_META_H

#include <stdint.h>

struct Q4SlotExecMeta {
    uint32_t  num_slots;
    uint32_t  row_off[8];
    uint32_t  row_cnt[8];
    uint8_t   slot_of_row[64];
    uint8_t   local_r_of_row[64];
    float    *gdn_ssm[8];
    uint16_t *gdn_conv[8];
    uint16_t *gdn_conv_rep[8];
    float    *gdn_qkv_rep[8];
    float    *prev_gdn_qkv_rep[8];
    uint32_t  prev_gdn_acc[8];
    uint16_t *qsa_k[8];
    uint16_t *qsa_v[8];
    uint16_t *qsa_idx_raw[8];
    uint16_t *qsa_idx_pool[8];
    uint16_t *ple_tail[8];
    uint16_t *ple_tail_rep[8];
};

struct Q4SlotCommitMeta {
    uint32_t  num_slots;
    uint32_t  acc[8];
    uint32_t  replay_cnt[8];
    uint32_t  has_snap[8];
    float    *gdn_ssm[8];
    float    *gdn_qkv_rep[8];
    uint16_t *gdn_conv[8];
    uint16_t *gdn_conv_snap[8];
    uint16_t *gdn_conv_rep[8];
    uint16_t *ple_tail[8];
    uint16_t *ple_tail_snap[8];
    uint16_t *ple_tail_rep[8];
};

#endif /* Q4_SLOT_META_H */
