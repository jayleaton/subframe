//! Dedicated engine-thread event loop, idle-wakeup burst admission coalescing, and command dispatch.

use crate::api::EngineError;
use crate::dist_rendezvous::CoordinatorRendezvous;
use crate::engine::{EngineCommand, EngineRuntimeState};
use crate::engine_reload::{
    build_scheduler, handle_reload, handle_tick_error, init_distributed_scheduler,
    sync_scheduler_health,
};
use crate::scheduler::Scheduler;
use rk_abi::CoreMetadata;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError};
use std::time::{Duration, Instant};

const IDLE_BURST_POLL_SLICE: Duration = Duration::from_micros(100);

pub(crate) fn engine_thread_main(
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
        let woke_from_idle = !has_work;
        if woke_from_idle {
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
        if drain_try_recv(&mut scheduler, &mut state, &cmd_rx) {
            break;
        }
        if woke_from_idle && coalesce_idle_burst(&mut scheduler, &mut state, &cmd_rx) {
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

fn drain_try_recv(
    scheduler: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    cmd_rx: &Receiver<EngineCommand>,
) -> bool {
    loop {
        match cmd_rx.try_recv() {
            Ok(cmd) => {
                if handle_command(scheduler, state, cmd) {
                    return true;
                }
            }
            Err(TryRecvError::Empty) => return false,
            Err(TryRecvError::Disconnected) => {
                if let Some(sched) = scheduler.as_mut() {
                    let _ = sched.shutdown();
                }
                return true;
            }
        }
    }
}

/// On idle-to-busy wakeup, wait briefly (bounded by `burst_coalesce_window`) while sibling HTTP
/// requests are still parsing/tokenizing (`ingress_preparing > 0`) so concurrent burst arrivals
/// enter the first prefill batch together instead of staggering request #1 ahead of #2..#N.
///
/// Single-request fast path: when `ingress_preparing == 0`, returns immediately with zero wait.
fn coalesce_idle_burst(
    scheduler: &mut Option<Scheduler>,
    state: &mut EngineRuntimeState,
    cmd_rx: &Receiver<EngineCommand>,
) -> bool {
    let window = state.engine_cfg.burst_coalesce_window;
    if window.is_zero() {
        return false;
    }
    let max_batch = state.engine_cfg.scheduler.max_batch_size.max(1);
    let should_wait = |sched_opt: &Option<Scheduler>, st: &EngineRuntimeState| -> bool {
        let Some(sched) = sched_opt.as_ref() else {
            return false;
        };
        sched.active_count() == 0
            && sched.waiting_count() > 0
            && sched.waiting_count() < max_batch
            && st.metrics.load.ingress_preparing() > 0
    };
    if !should_wait(scheduler, state) {
        return false;
    }
    let deadline = Instant::now() + window;
    while should_wait(scheduler, state) {
        if drain_try_recv(scheduler, state, cmd_rx) {
            return true;
        }
        if !should_wait(scheduler, state) {
            break;
        }
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }
        match cmd_rx.recv_timeout(remaining.min(IDLE_BURST_POLL_SLICE)) {
            Ok(cmd) => {
                if handle_command(scheduler, state, cmd) {
                    return true;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                if let Some(sched) = scheduler.as_mut() {
                    let _ = sched.shutdown();
                }
                return true;
            }
        }
    }
    drain_try_recv(scheduler, state, cmd_rx)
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
