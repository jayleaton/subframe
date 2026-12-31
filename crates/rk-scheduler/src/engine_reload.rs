//! Engine hot-reload, initialization, and tick error recovery helpers for `engine.rs`.

use crate::api::{DrafterLoadConfig, EngineError, ReloadConfig};
use crate::dist_rendezvous::CoordinatorRendezvous;
use crate::engine::EngineRuntimeState;
use crate::scheduler::Scheduler;
use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, DrafterHandle,
    SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_WARMUP_FLAG_DETERMINISTIC, SfWarmupParamsV1,
    WeightLoadConfig,
};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

pub(crate) fn run_post_load_warmup(
    core: &mut CoreHandle,
    drafter: Option<&mut DrafterHandle>,
    create_cfg: &CoreCreateConfig,
    enable_warmup: bool,
) -> Result<(), EngineError> {
    if !enable_warmup || !core.supports_warmup() {
        return Ok(());
    }
    let desc = core.describe()?;
    let max_batch_slots = if create_cfg.max_batch_slots > 0 {
        create_cfg.max_batch_slots.min(desc.max_batch_slots)
    } else {
        desc.max_batch_slots
    };
    let max_seq_len = if create_cfg.max_seq_len > 0 {
        create_cfg.max_seq_len.min(desc.max_seq_len)
    } else {
        desc.max_seq_len
    };
    let max_draft_width = drafter
        .as_deref()
        .map_or(desc.max_draft_width, |d| d.desc().max_draft_width);
    let flags = if (create_cfg.flags & SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0 {
        SF_WARMUP_FLAG_DETERMINISTIC
    } else {
        0
    };
    let params = SfWarmupParamsV1 {
        max_batch_slots,
        max_seq_len,
        max_draft_width,
        flags,
        ..Default::default()
    };
    let ran = core.warmup(drafter, &params)?;
    if ran {
        let stats = core.slot_stats()?;
        if stats.active_slots != 0 {
            return Err(EngineError::Execution(format!(
                "core_warmup violated clean-slot invariant: {} active slot(s) remaining",
                stats.active_slots
            )));
        }
    }
    Ok(())
}

pub(crate) fn init_local_core_and_drafter(
    library: Arc<CoreLibrary>,
    create_cfg: &CoreCreateConfig,
    weight_cfg: &WeightLoadConfig,
    drafter_cfg: Option<&DrafterLoadConfig>,
    enable_warmup: bool,
) -> Result<(CoreHandle, Option<DrafterHandle>), EngineError> {
    create_cfg.validate()?;
    weight_cfg.validate()?;
    let mut core = CoreHandle::create(library, create_cfg)?;
    core.load_weights(weight_cfg)?;
    let mut drafter = match drafter_cfg {
        Some(cfg) => {
            let meta = core.snapshot_metadata()?;
            if !meta.features.ext_drafter {
                return Err(AbiError::CapabilityMismatch {
                    capability: "SF_CORE_CAP_EXT_DRAFTER",
                    detail: "external drafter requested for core without SF_CORE_CAP_EXT_DRAFTER",
                }
                .into());
            }
            Some(core.load_drafter(&cfg.drafter_dir, cfg.max_draft_width, cfg.flags)?)
        }
        None => None,
    };
    run_post_load_warmup(&mut core, drafter.as_mut(), create_cfg, enable_warmup)?;
    Ok((core, drafter))
}

pub(crate) fn build_scheduler(state: &EngineRuntimeState) -> Result<Scheduler, EngineError> {
    let (core, drafter) = init_local_core_and_drafter(
        Arc::clone(&state.library),
        &state.create_cfg,
        &state.weight_cfg,
        state.drafter_cfg.as_ref(),
        state.engine_cfg.enable_warmup,
    )?;
    Scheduler::new_distributed(
        core,
        drafter,
        None,
        state.engine_cfg.clone(),
        Some(Arc::clone(&state.metrics)),
    )
}

pub(crate) fn sync_scheduler_health(sched: &Scheduler, state: &mut EngineRuntimeState) {
    if let Some(reason) = sched.unhealthy_reason() {
        let owned = reason.to_string();
        state.unavailable_reason = Some(owned.clone());
        state.health.set_unavailable(owned);
    }
}

pub(crate) fn handle_tick_error(
    sched: &mut Scheduler,
    state: &mut EngineRuntimeState,
    err: &EngineError,
) {
    let err_msg = err.to_string();
    let mut failed_count = 0u64;
    for slot_opt in &mut sched.active {
        if let Some(mut slot) = slot_opt.take() {
            failed_count += 1;
            sched.active_count = sched.active_count.saturating_sub(1);
            sched.active_context_tokens = sched
                .active_context_tokens
                .saturating_sub(slot.prompt_tokens.len());
            slot.sender.try_send_error(err_msg.clone());
            sched.cluster.release_vision_spans(&mut slot.vision_spans);
            if slot.in_verify {
                let _ = sched.cluster.slot_rollback(slot.core_slot_id);
            }
            if let Err(free_err) = sched.cluster.slot_free(slot.core_slot_id)
                && sched.physical_slot_state_uncertain.is_none()
            {
                sched.physical_slot_state_uncertain = Some(format!(
                    "slot {} free failed during error recovery: {free_err}",
                    slot.core_slot_id
                ));
            }
            let _ = sched.cluster.draft_reset_slot(slot.core_slot_id);
        }
    }
    while let Some(w) = sched.waiting.pop_front() {
        failed_count += 1;
        w.sender.try_send_error(err_msg.clone());
    }
    sched.draining.clear();
    if failed_count > 0
        && let Some(m) = &sched.metrics
    {
        m.requests_failed_total
            .fetch_add(failed_count, Ordering::Relaxed);
    }
    sched.sync_load_gauges();
    sync_scheduler_health(sched, state);
}

pub(crate) fn handle_reload(
    scheduler: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    cfg: ReloadConfig,
) -> Result<Arc<CoreMetadata>, EngineError> {
    let reload_model_dir = cfg.model_dir.clone();
    let reload_core_path = cfg.core_path.clone();
    let next_lib = cfg.library.unwrap_or_else(|| Arc::clone(&state.library));
    let next_create = cfg.create_cfg.unwrap_or_else(|| state.create_cfg.clone());
    let mut next_weight = cfg.weight_cfg.unwrap_or_else(|| state.weight_cfg.clone());
    if let Some(dir) = cfg.model_dir {
        next_weight.model_dir = dir;
    }
    let next_drafter: Option<DrafterLoadConfig> =
        cfg.drafter_cfg.unwrap_or_else(|| state.drafter_cfg.clone());

    // Validate replacement launch configuration BEFORE draining or tearing down the live core.
    next_create.validate()?;
    next_weight.validate()?;

    // Distributed engines must never silently fall back to a local rank-0-only scheduler if the
    // cluster was already lost on an earlier reload failure.
    if state.is_distributed && scheduler.is_none() {
        let msg = state.unavailable_reason.clone().unwrap_or_else(|| {
            "distributed cluster unavailable after prior reload failure; restart cluster"
                .to_string()
        });
        state.health.set_unavailable(msg.clone());
        return Err(EngineError::Unavailable(msg));
    }

    state.health.set_reloading();

    // Drain in-flight requests and drop the old CoreHandle before loading new weights
    // so device memory never peaks at 2x weights during hot-reload. Backpressured-only
    // streams get a bounded 250ms grace window so a stalled client cannot hang reload.
    let mut coord = if let Some(mut old_sched) = scheduler.take() {
        let mut backpressure_deadline: Option<Instant> = None;
        while old_sched.has_pending_work() {
            if !old_sched.has_runnable_work() {
                let deadline = *backpressure_deadline
                    .get_or_insert_with(|| Instant::now() + Duration::from_millis(250));
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            } else {
                backpressure_deadline = None;
            }
            if old_sched.tick().is_err() {
                break;
            }
        }
        let coord = old_sched.shutdown_keep_cluster();
        drop(old_sched);
        coord
    } else {
        None
    };

    if state.is_distributed && coord.is_none() {
        let msg = "distributed coordinator unavailable for reload; refusing rank-0-only fallback"
            .to_string();
        state.unavailable_reason = Some(msg.clone());
        state.health.set_unavailable(msg.clone());
        return Err(EngineError::Unavailable(msg));
    }

    if let Some(c) = coord.as_mut()
        && let Err(err) =
            c.broadcast_reload_start(reload_model_dir.as_deref(), reload_core_path.as_deref())
    {
        drop(coord);
        let msg = format!("distributed reload broadcast failed ({err})");
        state.unavailable_reason = Some(msg.clone());
        state.health.set_unavailable(msg);
        return Err(err);
    }

    let local_res = init_local_core_and_drafter(
        Arc::clone(&next_lib),
        &next_create,
        &next_weight,
        next_drafter.as_ref(),
        state.engine_cfg.enable_warmup,
    );
    let reload_res = match local_res {
        Ok((core, drafter)) => {
            if let Some(c) = coord.as_mut()
                && let Err(err) = c.wait_reload_ready()
            {
                Err(err)
            } else {
                Scheduler::new_distributed(
                    core,
                    drafter,
                    coord.take(),
                    state.engine_cfg.clone(),
                    Some(Arc::clone(&state.metrics)),
                )
            }
        }
        Err(err) => {
            if let Some(c) = coord.as_mut() {
                let _ = c.wait_reload_ready();
            }
            Err(err)
        }
    };

    match reload_res {
        Ok(mut next_sched) => {
            let next_gen = state.health.bump_generation();
            next_sched.set_generation(next_gen);
            let meta = install_scheduler(scheduler, state, next_sched);
            state.library = next_lib;
            state.create_cfg = next_create;
            state.weight_cfg = next_weight;
            state.drafter_cfg = next_drafter;
            Ok(meta)
        }
        Err(load_err) => {
            if !state.is_distributed {
                match build_scheduler(state) {
                    Ok(mut restored) => {
                        restored.set_generation(state.health.generation());
                        install_scheduler(scheduler, state, restored);
                    }
                    Err(restore_err) => {
                        let msg = format!(
                            "reload failed ({load_err}); previous weights failed to restore ({restore_err})"
                        );
                        state.unavailable_reason = Some(msg.clone());
                        state.health.set_unavailable(msg);
                    }
                }
            } else {
                // Explicitly drop any remaining coordinator and never install a local scheduler.
                drop(coord);
                let msg = format!("distributed reload failed ({load_err})");
                state.unavailable_reason = Some(msg.clone());
                state.health.set_unavailable(msg);
            }
            Err(load_err)
        }
    }
}

pub(crate) fn install_scheduler(
    slot: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    mut sched: Scheduler,
) -> Arc<CoreMetadata> {
    sched.set_health_tracker(Arc::clone(&state.health));
    let meta = Arc::clone(sched.metadata());
    sched.sync_load_gauges();
    *slot = Some(sched);
    state.unavailable_reason = None;
    if let Ok(mut guard) = state.shared_meta.write() {
        *guard = Arc::clone(&meta);
    }
    state.health.set_ready();
    meta
}

pub(crate) fn init_distributed_scheduler(
    state: &EngineRuntimeState,
    rdv: CoordinatorRendezvous,
) -> Result<Scheduler, EngineError> {
    let accepted = rdv.accept_all_with_warmup(
        state.drafter_cfg.is_some(),
        state.create_cfg.max_batch_slots,
        state.create_cfg.max_seq_len,
        state.engine_cfg.enable_warmup,
    )?;
    match init_local_core_and_drafter(
        Arc::clone(&state.library),
        &state.create_cfg,
        &state.weight_cfg,
        state.drafter_cfg.as_ref(),
        state.engine_cfg.enable_warmup,
    ) {
        Ok((core, drafter)) => {
            let local_desc = core.describe()?;
            let coord = accepted.wait_all_ready_matching(
                local_desc.max_batch_slots,
                local_desc.max_seq_len,
                drafter.is_some(),
            )?;
            Scheduler::new_distributed(
                core,
                drafter,
                Some(coord),
                state.engine_cfg.clone(),
                Some(Arc::clone(&state.metrics)),
            )
        }
        Err(err) => {
            accepted.abort_startup();
            Err(err)
        }
    }
}
