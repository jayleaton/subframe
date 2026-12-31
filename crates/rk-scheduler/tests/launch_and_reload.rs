//! Integration tests for unified launch-config validation (`CoreLaunchConfig` / `TopologyConfig`)
//! and safe `EngineHandle::reload` failure recovery (P2-1).

use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, SF_COMM_NONE, SF_COMM_NVLINK,
    SF_COMM_ROCE, SF_ERR_WEIGHTS, SF_KV_GROUP_UNEVEN_SPLIT, SfCore, SfCoreVtableV1, SfStatus,
    SfWeightLoadParams, TopologyConfig, WeightLoadConfig,
};
use rk_kv::KvBudget;
use rk_scheduler::{
    EngineConfig, EngineError, EngineHandle, FinishReason, ReloadConfig, SamplingParams,
    SchedulerConfig, SpecMode, SubmitRequest,
};
use rk_telemetry::MetricsRegistry;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

fn leak_vtable(vt: SfCoreVtableV1) -> Arc<CoreLibrary> {
    unsafe { CoreLibrary::from_static(Box::leak(Box::new(vt))) }.expect("valid vtable")
}

fn base_engine_cfg() -> EngineConfig {
    let mut cfg = EngineConfig::from_scheduler(SchedulerConfig {
        max_batch_size: 4,
        max_context_tokens: 1024,
        kv_budget: KvBudget {
            device_bytes: 8 << 20,
            host_ram_bytes: 0,
            nvme_bytes: 0,
        },
    });
    cfg.enable_speculation = false;
    cfg.spec_mode = SpecMode::Off;
    cfg.enable_prefix_cache = false;
    cfg
}

#[test]
fn topology_and_launch_validation_rejects_invalid_configs_before_ffi() {
    static CREATE_CALLS: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn counting_create(
        params: *const rk_abi::SfCoreCreateParams,
        out_core: *mut *mut SfCore,
    ) -> SfStatus {
        CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe { rk_mock_core::vtable().core_create.unwrap()(params, out_core) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_create = Some(counting_create);
    let lib = leak_vtable(vt);

    // 1. world_size mismatch (`tp * pp * ep != world_size`).
    let bad_world = CoreCreateConfig {
        topology: Some(TopologyConfig {
            tp_size: 2,
            pp_size: 2,
            ep_size: 1,
            world_size: 2,
            comm_transport: SF_COMM_NVLINK,
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(matches!(
        CoreHandle::create(Arc::clone(&lib), &bad_world),
        Err(AbiError::InvalidConfig {
            field: "topology.world_size",
            ..
        })
    ));

    // 2. Multi-rank with SF_COMM_NONE.
    let bad_comm = CoreCreateConfig {
        topology: Some(TopologyConfig {
            tp_size: 2,
            world_size: 2,
            comm_transport: SF_COMM_NONE,
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(matches!(
        CoreHandle::create(Arc::clone(&lib), &bad_comm),
        Err(AbiError::InvalidConfig {
            field: "topology.comm_transport",
            ..
        })
    ));

    // 3. RoCE without rendezvous addr/port.
    let bad_roce = CoreCreateConfig {
        topology: Some(TopologyConfig {
            tp_size: 2,
            world_size: 2,
            comm_transport: SF_COMM_ROCE,
            rendezvous_port: 0,
            rendezvous_addr: None,
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(matches!(
        CoreHandle::create(Arc::clone(&lib), &bad_roce),
        Err(AbiError::InvalidConfig {
            field: "topology.rendezvous",
            ..
        })
    ));

    // 4. Uneven KV split with kv_group_count == 0.
    let bad_kv = CoreCreateConfig {
        topology: Some(TopologyConfig {
            kv_group_mode: SF_KV_GROUP_UNEVEN_SPLIT,
            kv_group_count: 0,
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(matches!(
        CoreHandle::create(Arc::clone(&lib), &bad_kv),
        Err(AbiError::InvalidConfig {
            field: "topology.kv_group_count",
            ..
        })
    ));

    // 5. Reserved non-zero create flags (unknown bits above SF_CORE_CREATE_FLAG_DETERMINISTIC).
    let bad_flags = CoreCreateConfig {
        flags: 1 << 1,
        ..Default::default()
    };
    assert!(matches!(
        CoreHandle::create(Arc::clone(&lib), &bad_flags),
        Err(AbiError::InvalidConfig {
            field: "create.flags",
            ..
        })
    ));

    assert_eq!(
        CREATE_CALLS.load(Ordering::Relaxed),
        0,
        "invalid configs must fail validation before calling FFI core_create"
    );

    // Valid config passes and invokes FFI once; empty model_dir fails before load_weights FFI.
    let mut handle = CoreHandle::create(
        Arc::clone(&lib),
        &CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 128,
            topology: Some(TopologyConfig {
                tp_size: 2,
                world_size: 2,
                tp_rank: 1,
                global_rank: 1,
                comm_transport: SF_COMM_ROCE,
                rendezvous_port: 29500,
                rendezvous_addr: Some("127.0.0.1".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        },
    )
    .expect("valid topology create");
    assert_eq!(CREATE_CALLS.load(Ordering::Relaxed), 1);

    let err = handle
        .load_weights(&WeightLoadConfig {
            model_dir: "   ".to_string(),
            ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(
        err,
        AbiError::InvalidConfig {
            field: "weights.model_dir",
            ..
        }
    ));
}

#[test]
fn reload_preflight_validation_preserves_live_core_and_failed_load_restores_prior_core() {
    static DESTROY_COUNT: AtomicU64 = AtomicU64::new(0);
    unsafe extern "C" fn spy_destroy(core: *mut SfCore) {
        DESTROY_COUNT.fetch_add(1, Ordering::Relaxed);
        unsafe { rk_mock_core::vtable().core_destroy.unwrap()(core) };
    }
    unsafe extern "C" fn conditional_load_weights(
        core: *mut SfCore,
        params: *const SfWeightLoadParams,
    ) -> SfStatus {
        let p = unsafe { &*params };
        if !p.model_dir.is_null() {
            let s = unsafe { std::ffi::CStr::from_ptr(p.model_dir) }.to_string_lossy();
            if s.contains("corrupt") {
                return SF_ERR_WEIGHTS;
            }
        }
        unsafe { rk_mock_core::vtable().core_load_weights.unwrap()(core, params) }
    }

    let mut vt = *rk_mock_core::vtable();
    vt.core_destroy = Some(spy_destroy);
    vt.core_load_weights = Some(conditional_load_weights);
    let lib = leak_vtable(vt);

    let engine = EngineHandle::spawn(
        lib,
        CoreCreateConfig {
            max_batch_slots: 4,
            max_seq_len: 128,
            ..Default::default()
        },
        WeightLoadConfig {
            model_dir: "mock/weights".to_string(),
            ..Default::default()
        },
        None,
        base_engine_cfg(),
        Arc::new(MetricsRegistry::new()),
    )
    .expect("spawn engine");

    let before = engine
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 6,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit before")
        .collect()
        .expect("collect before");
    assert_eq!(before.reason, FinishReason::Length);

    // 1. Invalid reload config must fail BEFORE tearing down the active core (0 destroys).
    let invalid_res = engine.reload(ReloadConfig {
        create_cfg: Some(CoreCreateConfig {
            topology: Some(TopologyConfig {
                tp_size: 2,
                world_size: 2,
                comm_transport: SF_COMM_NONE,
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    });
    assert!(matches!(
        invalid_res,
        Err(EngineError::Abi(AbiError::InvalidConfig {
            field: "topology.comm_transport",
            ..
        }))
    ));
    assert_eq!(
        DESTROY_COUNT.load(Ordering::Relaxed),
        0,
        "invalid reload config must not tear down the active core"
    );

    // 2. Valid config pointing at failing weights fails reload AND cleanly restores prior core.
    let failed_load = engine.reload(ReloadConfig {
        model_dir: Some("mock/corrupt-weights".to_string()),
        ..Default::default()
    });
    assert!(failed_load.is_err(), "corrupt weights must fail reload");
    assert!(
        DESTROY_COUNT.load(Ordering::Relaxed) >= 1,
        "weight reload tears down old core before loading replacement"
    );

    // Restored prior core must still serve deterministic requests identically.
    let after = engine
        .submit(SubmitRequest::new(
            vec![1, 2, 3, 4],
            SamplingParams {
                max_tokens: 6,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
            },
        ))
        .expect("submit after failed reload recovery")
        .collect()
        .expect("collect after failed reload recovery");
    assert_eq!(after.tokens, before.tokens);

    engine.shutdown().expect("shutdown");
}
