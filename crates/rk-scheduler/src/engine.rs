//! Dedicated non-async engine thread (`EngineHandle`) bridging async HTTP servers to `Scheduler`.

use crate::api::{
    DrafterLoadConfig, EngineConfig, EngineError, ReloadConfig, RequestStream, SubmitRequest,
    TeacherForceRequest, TeacherForceResponse,
};
use crate::dist_rendezvous::CoordinatorRendezvous;
use crate::engine_reload::{
    build_scheduler, handle_reload, handle_tick_error, init_distributed_scheduler,
    sync_scheduler_health,
};
use crate::health::{EngineHealth, EngineHealthTracker};
use crate::scheduler::Scheduler;
use rk_abi::{CoreCreateConfig, CoreLibrary, CoreMetadata, SfSlotStats, WeightLoadConfig};
use rk_telemetry::{LoadSnapshot, MetricsRegistry};
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub(crate) enum SubmitReply {
    Sync(SyncSender<Result<RequestStream, EngineError>>),
    Callback(Box<dyn FnOnce(Result<RequestStream, EngineError>) + Send>),
}

impl SubmitReply {
    pub(crate) fn send(self, res: Result<RequestStream, EngineError>) {
        match self {
            Self::Sync(tx) => {
                let _ = tx.send(res);
            }
            Self::Callback(cb) => cb(res),
        }
    }
}

enum EngineCommand {
    Submit {
        req: SubmitRequest,
        reply: SubmitReply,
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

pub(crate) struct EngineRuntimeState {
    pub(crate) library: Arc<CoreLibrary>,
    pub(crate) create_cfg: CoreCreateConfig,
    pub(crate) weight_cfg: WeightLoadConfig,
    pub(crate) drafter_cfg: Option<DrafterLoadConfig>,
    pub(crate) engine_cfg: EngineConfig,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) shared_meta: Arc<RwLock<Arc<CoreMetadata>>>,
    pub(crate) health: Arc<EngineHealthTracker>,
    pub(crate) is_distributed: bool,
    pub(crate) unavailable_reason: Option<String>,
}

/// Thread-safe (`Send + Sync` via internal channel/Arc) handle to the dedicated `!Sync` engine thread.
pub struct EngineHandle {
    cmd_tx: SyncSender<EngineCommand>,
    metadata: Arc<RwLock<Arc<CoreMetadata>>>,
    metrics: Arc<MetricsRegistry>,
    health: Arc<EngineHealthTracker>,
    join: Option<JoinHandle<Result<(), EngineError>>>,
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
        let cmd_cap = engine_cfg.max_pending_requests.clamp(32, 1024);
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<EngineCommand>(cmd_cap);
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
        let health = Arc::new(EngineHealthTracker::new_ready());
        let thread_health = Arc::clone(&health);
        let is_distributed = rendezvous.is_some()
            || create_cfg
                .topology
                .as_ref()
                .is_some_and(|t| t.is_distributed());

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
                    health: Arc::clone(&thread_health),
                    is_distributed,
                    unavailable_reason: None,
                };
                match catch_unwind(AssertUnwindSafe(move || {
                    engine_thread_main(state, rendezvous, ready_tx, cmd_rx)
                })) {
                    Ok(()) => {
                        thread_health.set_dead("engine thread stopped".to_string());
                        Ok(())
                    }
                    Err(payload) => {
                        let msg = format!(
                            "engine thread panicked: {}",
                            panic_payload_message(&payload)
                        );
                        thread_health.set_dead(msg.clone());
                        Err(EngineError::Execution(msg))
                    }
                }
            })
            .map_err(|err| EngineError::ThreadSpawn(err.to_string()))?;

        let initial_meta = match ready_rx.recv() {
            Ok(Ok(meta)) => meta,
            Ok(Err(err)) => {
                let _ = join.join();
                return Err(err);
            }
            Err(_) => {
                let join_res = join.join();
                if let Ok(Err(err)) = join_res {
                    return Err(err);
                }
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
            health,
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

    /// Live readiness and liveness state of the dedicated engine thread.
    #[must_use]
    pub fn health(&self) -> EngineHealth {
        self.health.snapshot()
    }

    /// Lock-free readiness check (`true` only when `EngineHealth::Ready`).
    #[inline]
    #[must_use]
    pub fn is_ready(&self) -> bool {
        self.health.is_ready()
    }

    /// Current monotonic model generation (incremented on every successful hot-reload).
    #[inline]
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.health.generation()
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

    fn check_admit_ready(&self) -> Result<(), EngineError> {
        if self.health.is_ready() {
            return Ok(());
        }
        Err(self.stopped_or_unavailable_err())
    }

    fn stopped_or_unavailable_err(&self) -> EngineError {
        match self.health.snapshot() {
            EngineHealth::Ready => EngineError::EngineStopped,
            EngineHealth::Reloading => {
                EngineError::Unavailable("engine reload in progress".to_string())
            }
            EngineHealth::Unavailable(reason) | EngineHealth::Dead(reason) => {
                EngineError::Unavailable(reason)
            }
        }
    }

    /// Submit an inference request and wait synchronously for admission.
    pub fn submit(&self, req: SubmitRequest) -> Result<RequestStream, EngineError> {
        self.check_admit_ready()?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .try_send(EngineCommand::Submit {
                req,
                reply: SubmitReply::Sync(reply_tx),
            })
            .map_err(|err| match err {
                TrySendError::Full(_) => {
                    EngineError::Overloaded("engine command queue full".to_string())
                }
                TrySendError::Disconnected(_) => self.stopped_or_unavailable_err(),
            })?;
        reply_rx
            .recv()
            .map_err(|_| self.stopped_or_unavailable_err())?
    }

    /// Submit an inference request without blocking the caller thread (safe on Tokio workers).
    ///
    /// Fast-fails immediately when the engine is reloading/unavailable/dead or the command
    /// channel is saturated.
    pub fn submit_with_callback(
        &self,
        req: SubmitRequest,
        on_reply: impl FnOnce(Result<RequestStream, EngineError>) + Send + 'static,
    ) {
        if let Err(err) = self.check_admit_ready() {
            on_reply(Err(err));
            return;
        }
        let cmd = EngineCommand::Submit {
            req,
            reply: SubmitReply::Callback(Box::new(on_reply)),
        };
        if let Err(err) = self.cmd_tx.try_send(cmd) {
            match err {
                TrySendError::Full(EngineCommand::Submit { reply, .. }) => {
                    reply.send(Err(EngineError::Overloaded(
                        "engine command queue full".to_string(),
                    )));
                }
                TrySendError::Disconnected(EngineCommand::Submit { reply, .. }) => {
                    reply.send(Err(self.stopped_or_unavailable_err()));
                }
                _ => {}
            }
        }
    }

    /// Execute `/v1/internal/teacher_force` on the engine thread.
    pub fn teacher_force(
        &self,
        req: TeacherForceRequest,
    ) -> Result<TeacherForceResponse, EngineError> {
        self.check_admit_ready()?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::TeacherForce {
                req,
                reply: reply_tx,
            })
            .map_err(|_| self.stopped_or_unavailable_err())?;
        reply_rx
            .recv()
            .map_err(|_| self.stopped_or_unavailable_err())?
    }

    /// Query live core slot pool statistics on the engine thread.
    pub fn slot_stats(&self) -> Result<SfSlotStats, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::SlotStats { reply: reply_tx })
            .map_err(|_| self.stopped_or_unavailable_err())?;
        reply_rx
            .recv()
            .map_err(|_| self.stopped_or_unavailable_err())?
    }

    /// Hot-reload the model core / weights / drafter on the dedicated engine thread.
    pub fn reload(&self, cfg: ReloadConfig) -> Result<Arc<CoreMetadata>, EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.cmd_tx
            .send(EngineCommand::Reload {
                cfg,
                reply: reply_tx,
            })
            .map_err(|_| self.stopped_or_unavailable_err())?;
        reply_rx
            .recv()
            .map_err(|_| self.stopped_or_unavailable_err())?
    }

    /// Gracefully shut down the engine thread, propagating cleanup and thread-join errors.
    pub fn shutdown(mut self) -> Result<(), EngineError> {
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let reply_res = match self
            .cmd_tx
            .send(EngineCommand::Shutdown { reply: reply_tx })
        {
            Ok(()) => match reply_rx.recv() {
                Ok(res) => res,
                Err(_) => Err(EngineError::EngineStopped),
            },
            Err(_) => Err(EngineError::EngineStopped),
        };
        let join_res = if let Some(handle) = self.join.take() {
            match handle.join() {
                Ok(thread_res) => thread_res,
                Err(payload) => Err(EngineError::Execution(format!(
                    "engine thread panicked: {}",
                    panic_payload_message(&payload)
                ))),
            }
        } else {
            Ok(())
        };
        join_res?;
        reply_res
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

fn panic_payload_message(payload: &Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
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
        Ok(mut sched) => {
            sched.set_health_tracker(Arc::clone(&state.health));
            let meta = Arc::clone(sched.metadata());
            if let Ok(mut guard) = state.shared_meta.write() {
                *guard = Arc::clone(&meta);
            }
            state.health.set_ready();
            let _ = ready_tx.send(Ok(meta));
            Some(sched)
        }
        Err(err) => {
            state.health.set_dead(err.to_string());
            let _ = ready_tx.send(Err(err));
            return;
        }
    };

    loop {
        let has_work = scheduler.as_ref().is_some_and(Scheduler::has_pending_work);
        let has_runnable = scheduler.as_ref().is_some_and(Scheduler::has_runnable_work);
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
        } else if !has_runnable {
            match cmd_rx.recv_timeout(Duration::from_millis(2)) {
                Ok(cmd) => {
                    if handle_command(&mut scheduler, &mut state, cmd) {
                        break;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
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
        {
            match sched.tick() {
                Ok(_) => sync_scheduler_health(sched, &mut state),
                Err(err) => handle_tick_error(sched, &mut state, &err),
            }
        }
    }
}

fn unavailable_err(state: &EngineRuntimeState) -> EngineError {
    EngineError::Unavailable(
        state
            .unavailable_reason
            .clone()
            .unwrap_or_else(|| "engine core unavailable".to_string()),
    )
}

fn handle_command(
    scheduler: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    cmd: EngineCommand,
) -> bool {
    match cmd {
        EngineCommand::Submit { req, reply } => {
            let res = match scheduler.as_mut() {
                Some(s) => {
                    let r = s.submit(req);
                    sync_scheduler_health(s, state);
                    r
                }
                None => Err(unavailable_err(state)),
            };
            reply.send(res);
        }
        EngineCommand::TeacherForce { req, reply } => {
            let res = match scheduler.as_mut() {
                Some(s) => {
                    let r = s.teacher_force(req);
                    sync_scheduler_health(s, state);
                    r
                }
                None => Err(unavailable_err(state)),
            };
            let _ = reply.send(res);
        }
        EngineCommand::SlotStats { reply } => {
            let res = match scheduler.as_ref() {
                Some(s) => {
                    let r = s.core_slot_stats().map_err(EngineError::from);
                    sync_scheduler_health(s, state);
                    r
                }
                None => Err(unavailable_err(state)),
            };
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
