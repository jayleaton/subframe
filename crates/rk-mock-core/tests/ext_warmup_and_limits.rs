//! Contract tests for `subframe.warmup.v1` and `subframe.core_limits.v1` in `rk-mock-core`.

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB,
    SF_WARMUP_FLAG_DETERMINISTIC, SfWarmupParamsV1, StatusCode, WeightLoadConfig,
};

#[test]
fn mock_core_warmup_and_limits_contract() {
    let lib = rk_mock_core::load_static().expect("load static mock core");
    assert!(lib.has_warmup_ext());
    assert!(lib.has_core_limits_ext());

    let create_cfg = CoreCreateConfig {
        max_batch_slots: 8,
        max_seq_len: 1024,
        ..Default::default()
    };
    let mut core = CoreHandle::create(lib, &create_cfg).expect("create");

    // Calling warmup before load_weights returns SF_ERR_WEIGHTS.
    let err = core
        .warmup(None, &SfWarmupParamsV1::default())
        .expect_err("warmup before weights must fail");
    assert!(matches!(
        err,
        AbiError::Status {
            code: StatusCode::Weights,
            ..
        }
    ));

    core.load_weights(&WeightLoadConfig {
        model_dir: "mock/model".to_string(),
        ..Default::default()
    })
    .expect("load weights");

    // Warmup without drafter succeeds and leaves zero active slots.
    let params = SfWarmupParamsV1 {
        max_batch_slots: 8,
        max_seq_len: 1024,
        max_draft_width: 0,
        flags: SF_WARMUP_FLAG_DETERMINISTIC,
        ..Default::default()
    };
    assert!(core.warmup(None, &params).expect("warmup without drafter"));
    assert_eq!(core.slot_stats().expect("stats").active_slots, 0);

    // Warmup with drafter records drafter presence and updates capabilities JSON.
    let mut drafter = core.load_drafter("mock/drafter", 7, 0).expect("drafter");
    assert_ne!(
        drafter.desc().drafter_flags & SF_DRAFTER_FLAG_BATCHED_PREFILL_ABSORB,
        0
    );
    let params_with_draft = SfWarmupParamsV1 {
        max_batch_slots: 8,
        max_seq_len: 1024,
        max_draft_width: 7,
        flags: SF_WARMUP_FLAG_DETERMINISTIC,
        ..Default::default()
    };
    assert!(
        core.warmup(Some(&mut drafter), &params_with_draft)
            .expect("warmup with drafter")
    );
    assert_eq!(core.slot_stats().expect("stats").active_slots, 0);

    let meta = core.snapshot_metadata().expect("snapshot metadata");
    assert!(meta.supports_warmup());
    assert!(meta.capabilities_json.contains("\"warmup_calls\":2"));
    assert!(
        meta.capabilities_json
            .contains("\"warmup_had_drafter\":true")
    );
    assert_eq!(meta.max_verify_tokens(), Some(8 * 15));
    assert_eq!(meta.max_logit_rows(), Some(8 * 15));
    assert_eq!(meta.max_prefill_tokens(), Some(8 * 1024));
}
