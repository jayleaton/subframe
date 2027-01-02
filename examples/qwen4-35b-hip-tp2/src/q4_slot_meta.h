/*
 * q4_slot_meta.h — TP=2 16-slot execution & verify-commit metadata shared by core and Wave 10 QSA.
 */
#ifndef Q4_SLOT_META_H
#define Q4_SLOT_META_H

#include <stdint.h>

struct Q4SlotExecMeta {
    uint32_t  num_slots;
    uint32_t  row_off[16];
    uint32_t  row_cnt[16];
    uint8_t   slot_of_row[64];
    uint8_t   local_r_of_row[64];
    float    *gdn_ssm[16];
    uint16_t *gdn_conv[16];
    uint16_t *gdn_conv_rep[16];
    float    *gdn_qkv_rep[16];
    float    *prev_gdn_qkv_rep[16];
    uint32_t  prev_gdn_acc[16];
    uint16_t *qsa_k[16];
    uint16_t *qsa_v[16];
    uint16_t *qsa_idx_raw[16];
    uint16_t *qsa_idx_pool[16];
    uint16_t *ple_tail[16];
    uint16_t *ple_tail_rep[16];
};

struct Q4SlotCommitMeta {
    uint32_t  num_slots;
    uint32_t  acc[16];
    uint32_t  replay_cnt[16];
    uint32_t  has_snap[16];
    float    *gdn_ssm[16];
    float    *gdn_qkv_rep[16];
    uint16_t *gdn_conv[16];
    uint16_t *gdn_conv_snap[16];
    uint16_t *gdn_conv_rep[16];
    uint16_t *ple_tail[16];
    uint16_t *ple_tail_snap[16];
    uint16_t *ple_tail_rep[16];
};

#endif /* Q4_SLOT_META_H */
