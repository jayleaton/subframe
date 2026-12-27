//! Dedicated non-async engine thread (`EngineHandle`) bridging async HTTP servers to `Scheduler`.

use crate::api::{
    DrafterLoadConfig, EngineConfig, EngineError, ReloadConfig, RequestStream, SubmitRequest,
    TeacherForceRequest, TeacherForceResponse,
};
use crate::dist_rendezvous::CoordinatorRendezvous;
use crate::scheduler::Scheduler;
use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, SfSlotStats,
    WeightLoadConfig,
};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};

enum EngineCommand {
    Submit {
        req: SubmitRequest,
        reply: SyncSender<Result<RequestStream, EngineError>>,
    },
    TeacherForce {
        req: TeacherForceRequest,
        reply: SyncSender<Result<TeacherForceResponse, EngineError>>,
    },
    SlotStats {
        reply: SyncSender<Result<SfSlotStats, EngineError>>,
    },
    Reload {
        cfg: ReloadConfig,
        reply: SyncSender<Result<Arc<CoreMetadata>, EngineError>>,
    },
    Shutdown {
        reply: SyncSender<Result<(), EngineError>>,
    },
}

struct EngineRuntimeState {
    library: Arc<CoreLibrary>,
    create_cfg: CoreCreateConfig,
    weight_cfg: WeightLoadConfig,
    drafter_cfg: Option<DrafterLoadConfig>,
    engine_cfg: EngineConfig,
    metrics: Arc<MetricsRegistry>,
    shared_meta: Arc<RwLock<Arc<CoreMetadata>>>,
    unavailable_reason: Option<String>,
}

/// Thread-safe (`Send + Sync` via internal channel/Arc) handle to the dedicated `!Sync` engine thread.
pub struct EngineHandle {
    cmd_tx: SyncSender<EngineCommand>,
    metadata: Arc<RwLock<Arc<CoreMetadata>>>,
    metrics: Arc<MetricsRegistry>,
    join: Option<JoinHandle<()>>,
}

impl EngineHandle {
    /// Spawn the dedicated engine thread, initialize `CoreHandle` (+ optional `DrafterHandle`),
    /// snapshot immutable `CoreMetadata`, and enter the continuous-batching event loop.
    pub fn spawn(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        drafter_cfg: Option<DrafterLoadConfig>,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
    ) -> Result<Self, EngineError> {
        Self::spawn_inner(
            library,
            create_cfg,
            weight_cfg,
            drafter_cfg,
            engine_cfg,
            metrics,
            None,
        )
    }

    /// Spawn a multi-rank Rank 0 coordinator engine thread bound to `rendezvous`.
    pub fn spawn_distributed(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        drafter_cfg: Option<DrafterLoadConfig>,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        rendezvous: CoordinatorRendezvous,
    ) -> Result<Self, EngineError> {
        Self::spawn_inner(
            library,
            create_cfg,
            weight_cfg,
            drafter_cfg,
            engine_cfg,
            metrics,
            Some(rendezvous),
        )
    }

    fn spawn_inner(
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        drafter_cfg: Option<DrafterLoadConfig>,
        engine_cfg: EngineConfig,
        metrics: Arc<MetricsRegistry>,
        rendezvous: Option<CoordinatorRendezvous>,
    ) -> Result<Self, EngineError> {
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<EngineCommand>(256);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<Arc<CoreMetadata>, EngineError>>(1);
        let thread_metrics = Arc::clone(&metrics);
        let metadata = Arc::new(RwLock::new(Arc::new(CoreMetadata {
            isa: Default::default(),
            device: Default::default(),
            model: Default::default(),
            capabilities_json: "{}".to_string(),
            features: Default::default(),
        })));
        let thread_meta = Arc::clone(&metadata);

        let join = thread::Builder::new()
            .name("rk-engine".to_string())
            .spawn(move || {
                let state = EngineRuntimeState {
                    library,
                    create_cfg,
                    weight_cfg,
                    drafter_cfg,
                    engine_cfg,
                    metrics: thread_metrics,
                    shared_meta: thread_meta,
                    unavailable_reason: None,
                };
                engine_thread_main(state, rendezvous, ready_tx, cmd_rx);
            })
            .map_err(|err| EngineError::ThreadSpawn(err.to_string()))?;

        let initial_meta = match ready_rx.recv() {
            Ok(Ok(meta)) => meta,
            Ok(Err(err)) => {
                let _ = join.join();
                return Err(err);
            }
            Err(_) => {
                let _ = join.join();
                return Err(EngineError::EngineStopped);
            }
        };
        if let Ok(mut guard) = metadata.write() {
            *guard = initial_meta;
        }

        Ok(Self {
            cmd_tx,
            metadata,
            metrics,
            join: Some(join),
        })
    }

    /// Snapshot of active core metadata (lock-free read via `RwLock`, refreshed on reload).
    #[must_use]
    pub fn metadata(&self) -> Arc<CoreMetadata> {
        self.metadata
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    /// Shared lock-free telemetry registry.
    #[must_use]
    pub fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    /// Live concurrency counts for `/v1/load`.
    #[must_use]
    pub fn load_snapshot(&self) -> LoadSnapshot {
        self.metrics.load_snapshot()
    }

    /// Submit an inference request and receive a streaming `RequestStream`.
    pub fn submit(&self, req: SubmitRequest) -> Result<RequestStream, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::Submit {
                req,
                reply: reply_tx,
            })
            .map_err(|_| EngineError::EngineStopped)?;
        reply_rx.recv().map_err(|_| EngineError::EngineStopped)?
    }

    /// Execute `/v1/internal/teacher_force` on the engine thread.
    pub fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> Result<TeacherForceResponse, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::TeacherForce {
                req,
                reply: reply_tx,
            })
            .map_err(|_| EngineError::EngineStopped)?;
        reply_rx.recv().map_err(|_| EngineError::EngineStopped)?
    }

    /// Query live core slot pool statistics on the engine thread.
    pub fn slot_stats(&self) -> Result<SfSlotStats, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::SlotStats { reply: reply_tx })
            .map_err(|_| EngineError::EngineStopped)?;
        reply_rx.recv().map_err(|_| EngineError::EngineStopped)?
    }

    /// Hot-reload the model core / weights / drafter on the dedicated engine thread.
    pub fn reload(&self, cfg: ReloadConfig) -> Result<Arc<CoreMetadata>, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::Reload {
                cfg,
                reply: reply_tx,
            })
            .map_err(|_| EngineError::EngineStopped)?;
        reply_rx.recv().map_err(|_| EngineError::EngineStopped)?
    }

    /// Gracefully shut down the engine thread, freeing all core/cached slots and joining it.
    pub fn shutdown(mut self) -> Result<(), EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let _ = self
            .cmd_tx
            .send(EngineCommand::Shutdown { reply: reply_tx });
        let res = reply_rx.recv().unwrap_or(Ok(()));
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
        res
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        if let Some(handle) = self.join.take() {
            let (reply_tx, _) = mpsc::sync_channel(1);
            let _ = self
                .cmd_tx
                .send(EngineCommand::Shutdown { reply: reply_tx });
            let _ = handle.join();
        }
    }
}

fn init_local_core_and_drafter(
    library: Arc<CoreLibrary>,
    create_cfg: &CoreCreateConfig,
    weight_cfg: &WeightLoadConfig,
    drafter_cfg: Option<&DrafterLoadConfig>,
) -> Result<(CoreHandle, Option<rk_abi::DrafterHandle>), EngineError> {
    create_cfg.validate()?;
    weight_cfg.validate()?;
    let mut core = CoreHandle::create(library, create_cfg)?;
    core.load_weights(weight_cfg)?;
    let drafter = match drafter_cfg {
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
    Ok((core, drafter))
}

fn build_scheduler(state: &EngineRuntimeState) -> Result<Scheduler, EngineError> {
    let (core, drafter) = init_local_core_and_drafter(
        Arc::clone(&state.library),
        &state.create_cfg,
        &state.weight_cfg,
        state.drafter_cfg.as_ref(),
    )?;
    Scheduler::new_distributed(
        core,
        drafter,
        None,
        state.engine_cfg.clone(),
        Some(Arc::clone(&state.metrics)),
    )
}

fn engine_thread_main(
    mut state: EngineRuntimeState,
    rendezvous: Option<CoordinatorRendezvous>,
    ready_tx: SyncSender<Result<Arc<CoreMetadata>, EngineError>>,
    cmd_rx: Receiver<EngineCommand>,
) {
    let init = match rendezvous {
        Some(rdv) => init_distributed_scheduler(&state, rdv),
        None => build_scheduler(&state),
    };

    let mut scheduler = match init {
        Ok(sched) => {
            let meta = Arc::clone(sched.metadata());
            if let Ok(mut guard) = state.shared_meta.write() {
                *guard = Arc::clone(&meta);
            }
            let _ = ready_tx.send(Ok(meta));
            Some(sched)
        }
        Err(err) => {
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    loop {
        let has_work = scheduler.as_ref().is_some_and(Scheduler::has_pending_work);
        if !has_work {
            match cmd_rx.recv() {
                Ok(cmd) => {
                    if handle_command(&mut scheduler, &mut state, cmd) {
                        break;
                    }
                }
                Err(_) => {
                    if let Some(sched) = scheduler.as_mut() {
                        let _ = sched.shutdown();
                    }
                    break;
                }
            }
        }

        // Drain any additionally queued commands before running the next batch step.
        let mut stopping = false;
        loop {
            match cmd_rx.try_recv() {
                Ok(cmd) => {
                    if handle_command(&mut scheduler, &mut state, cmd) {
                        stopping = true;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if let Some(sched) = scheduler.as_mut() {
                        let _ = sched.shutdown();
                    }
                    stopping = true;
                    break;
                }
            }
        }
        if stopping {
            break;
        }

        if let Some(sched) = scheduler.as_mut()
            && sched.has_pending_work()
            && let Err(err) = sched.tick()
        {
            // Surface unexpected core/cluster errors cleanly to both active and waiting callers.
            let err_msg = err.to_string();
            for slot_opt in &mut sched.active {
                if let Some(mut slot) = slot_opt.take() {
                    let _ = slot
                        .tx
                        .try_send(crate::api::TokenEvent::Error(err_msg.clone()));
                    if let Some(n) = &slot.on_event {
                        n.notify();
                    }
                    sched.cluster.release_vision_spans(&mut slot.vision_spans);
                    let _ = sched.cluster.slot_free(slot.core_slot_id);
                    let _ = sched.cluster.draft_reset_slot(slot.core_slot_id);
                    sched.active_count = sched.active_count.saturating_sub(1);
                    sched.active_context_tokens = sched
                        .active_context_tokens
                        .saturating_sub(slot.prompt_tokens.len());
                }
            }
            while let Some(w) = sched.waiting.pop_front() {
                let _ =
                    w.tx.try_send(crate::api::TokenEvent::Error(err_msg.clone()));
                if let Some(n) = &w.req.on_event {
                    n.notify();
                }
            }
            if let Some(m) = &sched.metrics {
                m.requests_failed_total.fetch_add(1, Ordering::Relaxed);
            }
            sched.sync_load_gauges();
        }
    }
}

fn handle_reload(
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
    let next_drafter = cfg.drafter_cfg.unwrap_or_else(|| state.drafter_cfg.clone());

    // Validate replacement launch configuration BEFORE draining or tearing down the live core.
    next_create.validate()?;
    next_weight.validate()?;

    // Drain in-flight requests and drop the old CoreHandle before loading new weights
    // so device memory never peaks at 2x weights during hot-reload.
    let mut coord = if let Some(mut old_sched) = scheduler.take() {
        while old_sched.has_pending_work() {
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

    if let Some(c) = coord.as_mut() {
        c.broadcast_reload_start(reload_model_dir.as_deref(), reload_core_path.as_deref())?;
    }

    let local_res = init_local_core_and_drafter(
        Arc::clone(&next_lib),
        &next_create,
        &next_weight,
        next_drafter.as_ref(),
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
        Ok(next_sched) => {
            let meta = install_scheduler(scheduler, state, next_sched);
            state.library = next_lib;
            state.create_cfg = next_create;
            state.weight_cfg = next_weight;
            state.drafter_cfg = next_drafter;
            Ok(meta)
        }
        Err(load_err) => {
            if coord.is_none() {
                match build_scheduler(state) {
                    Ok(restored) => {
                        install_scheduler(scheduler, state, restored);
                    }
                    Err(restore_err) => {
                        state.unavailable_reason = Some(format!(
                            "reload failed ({load_err}); previous weights failed to restore ({restore_err})"
                        ));
                    }
                }
            } else {
                state.unavailable_reason = Some(format!("distributed reload failed ({load_err})"));
            }
            Err(load_err)
        }
    }
}

fn install_scheduler(
    slot: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    sched: Scheduler,
) -> Arc<CoreMetadata> {
    let meta = Arc::clone(sched.metadata());
    sched.sync_load_gauges();
    *slot = Some(sched);
    state.unavailable_reason = None;
    if let Ok(mut guard) = state.shared_meta.write() {
        *guard = Arc::clone(&meta);
    }
    meta
}

fn init_distributed_scheduler(
    state: &EngineRuntimeState,
    rdv: CoordinatorRendezvous,
) -> Result<Scheduler, EngineError> {
    let accepted = rdv.accept_all(
        state.drafter_cfg.is_some(),
        state.create_cfg.max_batch_slots,
        state.create_cfg.max_seq_len,
    )?;
    match init_local_core_and_drafter(
        Arc::clone(&state.library),
        &state.create_cfg,
        &state.weight_cfg,
        state.drafter_cfg.as_ref(),
    ) {
        Ok((core, drafter)) => {
            let coord = accepted.wait_all_ready()?;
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

fn unavailable_err(state: &EngineRuntimeState) -> EngineError {
    EngineError::Execution(
        state
            .unavailable_reason
            .clone()
            .unwrap_or_else(|| "engine core unavailable after failed reload".to_string()),
    )
}

fn handle_command(
    scheduler: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    cmd: EngineCommand,
) -> bool {
    match cmd {
        EngineCommand::Submit { req, reply } => {
            let res = scheduler
                .as_mut()
                .map_or_else(|| Err(unavailable_err(state)), |s| s.submit(req));
            let _ = reply.send(res);
        }
        EngineCommand::TeacherForce { req, reply } => {
            let res = scheduler
                .as_mut()
                .map_or_else(|| Err(unavailable_err(state)), |s| s.teacher_force(req));
            let _ = reply.send(res);
        }
        EngineCommand::SlotStats { reply } => {
            let res = scheduler.as_ref().map_or_else(
                || Err(unavailable_err(state)),
                |s| s.core_slot_stats().map_err(EngineError::from),
            );
            let _ = reply.send(res);
        }
        EngineCommand::Reload { cfg, reply } => {
            let _ = reply.send(handle_reload(scheduler, state, cfg));
        }
        EngineCommand::Shutdown { reply } => {
            let res = scheduler
                .as_mut()
                .map_or(Ok(()), |s| s.shutdown().map_err(EngineError::from));
            let _ = reply.send(res);
            return true;
        }
    }
    false
}
