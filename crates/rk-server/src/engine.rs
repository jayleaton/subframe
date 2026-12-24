//! Dedicated engine-thread continuous batching loop and CoW prefix cache.

use crate::backend::{
    BackendError, InferenceRequest, ReloadRequest, TeacherForceRequest, TeacherForceResponse,
    TokenEvent,
};
use crate::engine_ops::{sample_topk_deterministic, splitmix64};
use crate::tools::TokenHasher;
use crate::types::ServerMetrics;
use rk_abi::{
    CoreCreateConfig, CoreHandle, CoreLibrary, CoreMetadata, RK_STEP_DECODE,
    RK_STEP_FLAG_DETERMINISTIC, RK_STEP_FLAG_PREFILL_NO_LOGITS, RK_STEP_FLAG_RETURN_TOPK,
    RK_STEP_PREFILL, RkStepTelemetry, StepInputView, StepOutputView, WeightLoadConfig,
};
use rk_scheduler::FinishReason;
use rk_telemetry::MetricsRegistry;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, mpsc as std_mpsc};
use tokio::sync::{mpsc as tokio_mpsc, oneshot};

const PREFILL_CHUNK_TOKENS: usize = 1024;
const SAMPLE_TOP_K: u32 = 64;

pub(crate) enum EngineCmd {
    Infer {
        req: InferenceRequest,
        tx: tokio_mpsc::UnboundedSender<TokenEvent>,
    },
    TeacherForce {
        req: TeacherForceRequest,
        reply: oneshot::Sender<Result<TeacherForceResponse, BackendError>>,
    },
    Reload {
        req: ReloadRequest,
        reply: oneshot::Sender<Result<Arc<CoreMetadata>, BackendError>>,
    },
    Shutdown,
}

pub(crate) struct SharedCounters {
    pub(crate) running: AtomicU64,
    pub(crate) waiting: AtomicU64,
}

pub(crate) struct CachedPrefix {
    pub(crate) slot_id: u32,
    pub(crate) tokens: Vec<u32>,
    pub(crate) last_used: u64,
}

struct ActiveJob {
    req: InferenceRequest,
    tx: tokio_mpsc::UnboundedSender<TokenEvent>,
    slot_id: u32,
    cached_tokens: usize,
    prefill_pos: usize,
    seq_pos: u32,
    next_input_token: u32,
    emitted: usize,
    hasher: TokenHasher,
    prefill_done: bool,
    rng_state: u64,
}

pub(crate) struct EngineLoop {
    pub(crate) core: CoreHandle,
    pub(crate) library: Arc<CoreLibrary>,
    pub(crate) create_cfg: CoreCreateConfig,
    pub(crate) weight_cfg: WeightLoadConfig,
    pub(crate) metadata: CoreMetadata,
    pub(crate) counters: Arc<SharedCounters>,
    pub(crate) shared_meta: Arc<RwLock<Arc<CoreMetadata>>>,
    pub(crate) metrics: Arc<MetricsRegistry>,
    pub(crate) server_metrics: Arc<ServerMetrics>,
    waiting: VecDeque<(InferenceRequest, tokio_mpsc::UnboundedSender<TokenEvent>)>,
    active: Vec<ActiveJob>,
    pub(crate) prefix_cache: Vec<CachedPrefix>,
    pub(crate) cache_tick: u64,
    scratch_slots: Vec<u32>,
    scratch_pos: Vec<u32>,
    scratch_rows: Vec<u32>,
    scratch_toks: Vec<u32>,
    scratch_out: Vec<u32>,
    scratch_top_ids: Vec<u32>,
    scratch_top_logits: Vec<f32>,
    scratch_row_lse: Vec<f32>,
}

impl EngineLoop {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        core: CoreHandle,
        library: Arc<CoreLibrary>,
        create_cfg: CoreCreateConfig,
        weight_cfg: WeightLoadConfig,
        metadata: CoreMetadata,
        counters: Arc<SharedCounters>,
        shared_meta: Arc<RwLock<Arc<CoreMetadata>>>,
        metrics: Arc<MetricsRegistry>,
        server_metrics: Arc<ServerMetrics>,
    ) -> Self {
        let max_slots = (metadata.model.max_batch_slots as usize).max(1);
        let k = SAMPLE_TOP_K as usize;
        Self {
            core,
            library,
            create_cfg,
            weight_cfg,
            metadata,
            counters,
            shared_meta,
            metrics,
            server_metrics,
            waiting: VecDeque::new(),
            active: Vec::with_capacity(max_slots),
            prefix_cache: Vec::new(),
            cache_tick: 0,
            scratch_slots: Vec::with_capacity(max_slots),
            scratch_pos: Vec::with_capacity(max_slots),
            scratch_rows: Vec::with_capacity(max_slots),
            scratch_toks: Vec::with_capacity(max_slots),
            scratch_out: vec![0u32; max_slots],
            scratch_top_ids: vec![0u32; max_slots * k],
            scratch_top_logits: vec![0.0f32; max_slots * k],
            scratch_row_lse: vec![0.0f32; max_slots],
        }
    }

    pub(crate) fn run(&mut self, cmd_rx: std_mpsc::Receiver<EngineCmd>) {
        loop {
            if self.active.is_empty() && self.waiting.is_empty() {
                match cmd_rx.recv() {
                    Ok(cmd) => {
                        if !self.handle_cmd(cmd) {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            while let Ok(cmd) = cmd_rx.try_recv() {
                if !self.handle_cmd(cmd) {
                    return;
                }
            }
            self.admit_waiting();
            self.prune_cancelled();
            self.step_prefill_chunks();
            self.step_decode_batch();
            self.sync_counters();
        }
    }

    fn handle_cmd(&mut self, cmd: EngineCmd) -> bool {
        match cmd {
            EngineCmd::Infer { req, tx } => {
                self.waiting.push_back((req, tx));
                true
            }
            EngineCmd::TeacherForce { req, reply } => {
                let _ = reply.send(self.run_teacher_force(&req));
                true
            }
            EngineCmd::Reload { req, reply } => {
                let _ = reply.send(self.run_reload(&req));
                true
            }
            EngineCmd::Shutdown => false,
        }
    }

    fn sync_counters(&self) {
        self.counters
            .running
            .store(self.active.len() as u64, Ordering::Relaxed);
        self.counters
            .waiting
            .store(self.waiting.len() as u64, Ordering::Relaxed);
    }

    fn admit_waiting(&mut self) {
        let max_active = (self.metadata.model.max_batch_slots as usize)
            .saturating_sub(2)
            .max(1);
        while self.active.len() < max_active {
            let Some((req, tx)) = self.waiting.pop_front() else {
                break;
            };
            if req.cancelled.load(Ordering::Acquire) || tx.is_closed() {
                continue;
            }
            let max_seq = self.metadata.model.max_seq_len as usize;
            if req.prompt_tokens.is_empty() || req.prompt_tokens.len() >= max_seq {
                let _ = tx.send(TokenEvent::Error(format!(
                    "prompt token count {} outside 1..{max_seq}",
                    req.prompt_tokens.len()
                )));
                continue;
            }
            match self.open_slot_for_prompt(&req.prompt_tokens) {
                Ok((slot_id, cached_tokens)) => {
                    if cached_tokens > 0 {
                        self.metrics
                            .prefix_cache_hits_total
                            .fetch_add(1, Ordering::Relaxed);
                        self.metrics
                            .prefix_cache_cached_tokens_total
                            .fetch_add(cached_tokens as u64, Ordering::Relaxed);
                    }
                    let _ = tx.send(TokenEvent::PromptStats { cached_tokens });
                    let seed_base = req.seed.unwrap_or(0) ^ 0x9e37_79b9_7f4a_7c15;
                    self.active.push(ActiveJob {
                        req,
                        tx,
                        slot_id,
                        cached_tokens,
                        prefill_pos: cached_tokens,
                        seq_pos: cached_tokens as u32,
                        next_input_token: 0,
                        emitted: 0,
                        hasher: TokenHasher::new(),
                        prefill_done: false,
                        rng_state: splitmix64(seed_base),
                    });
                }
                Err(msg) => {
                    if msg.contains("no free slots") && !self.active.is_empty() {
                        self.waiting.push_front((req, tx));
                        break;
                    }
                    let _ = tx.send(TokenEvent::Error(msg));
                }
            }
        }
    }

    fn prune_cancelled(&mut self) {
        let mut idx = 0;
        while idx < self.active.len() {
            let cancelled = self.active[idx].req.cancelled.load(Ordering::Acquire)
                || self.active[idx].tx.is_closed();
            if cancelled {
                let job = self.active.swap_remove(idx);
                let _ = self.core.slot_free(job.slot_id);
            } else {
                idx += 1;
            }
        }
    }

    fn step_prefill_chunks(&mut self) {
        let mut idx = 0;
        while idx < self.active.len() {
            if self.active[idx].prefill_done {
                idx += 1;
                continue;
            }
            if self.active[idx].req.cancelled.load(Ordering::Acquire)
                || self.active[idx].tx.is_closed()
            {
                let job = self.active.swap_remove(idx);
                let _ = self.core.slot_free(job.slot_id);
                continue;
            }

            let prompt_len = self.active[idx].req.prompt_tokens.len();
            let pos = self.active[idx].prefill_pos;
            let chunk_len = (prompt_len - pos).min(PREFILL_CHUNK_TOKENS);
            let is_final = pos + chunk_len == prompt_len;
            let slot_id = self.active[idx].slot_id;
            let stochastic = self.active[idx].req.temperature > 0.0;

            let mut flags = RK_STEP_FLAG_DETERMINISTIC;
            if !is_final {
                flags |= RK_STEP_FLAG_PREFILL_NO_LOGITS;
            } else if stochastic {
                flags |= RK_STEP_FLAG_RETURN_TOPK;
            }

            let slot_ids = [slot_id];
            let pos_offsets = [pos as u32];
            let row_counts = [chunk_len as u32];
            let token_slice = &self.active[idx].req.prompt_tokens[pos..pos + chunk_len];
            let mut out_tok = [0u32; 1];
            let k = SAMPLE_TOP_K as usize;

            let step_in = StepInputView {
                mode: RK_STEP_PREFILL,
                flags,
                top_k: if is_final && stochastic {
                    SAMPLE_TOP_K
                } else {
                    0
                },
                slot_ids: &slot_ids,
                pos_offsets: &pos_offsets,
                row_counts: &row_counts,
                token_ids: token_slice,
                vision_span_counts: None,
                vision_spans: None,
            };
            let mut tel = RkStepTelemetry::default();
            let step_res = {
                let mut step_out = StepOutputView {
                    out_tokens: is_final.then_some(&mut out_tok[..]),
                    out_accepted_counts: None,
                    out_top_ids: (is_final && stochastic).then_some(&mut self.scratch_top_ids[..k]),
                    out_top_logits: (is_final && stochastic)
                        .then_some(&mut self.scratch_top_logits[..k]),
                    out_row_lse: (is_final && stochastic).then_some(&mut self.scratch_row_lse[..1]),
                    out_topk_rows_cap: u32::from(is_final && stochastic),
                };
                self.core.step(&step_in, &mut step_out, Some(&mut tel))
            };
            self.server_metrics
                .last_step_host_overhead_us
                .store(tel.core_host_ns / 1000, Ordering::Relaxed);

            if let Err(err) = step_res {
                let job = self.active.swap_remove(idx);
                let _ = self.core.slot_free(job.slot_id);
                let _ = job.tx.send(TokenEvent::Error(err.to_string()));
                continue;
            }

            self.active[idx].prefill_pos += chunk_len;
            self.active[idx].seq_pos = self.active[idx].prefill_pos as u32;

            if is_final {
                let prompt_clone = self.active[idx].req.prompt_tokens.clone();
                self.cache_prefix_slot(slot_id, &prompt_clone);

                let first_tok = if stochastic {
                    sample_topk_deterministic(
                        &self.scratch_top_ids[..k],
                        &self.scratch_top_logits[..k],
                        self.scratch_row_lse[0],
                        self.active[idx].req.temperature,
                        self.active[idx].req.top_p,
                        self.active[idx].req.min_p,
                        &mut self.active[idx].rng_state,
                    )
                } else {
                    out_tok[0]
                };

                self.active[idx].prefill_done = true;
                let max_seq = self.metadata.model.max_seq_len as usize;
                let done = record_token(
                    &mut self.active[idx],
                    first_tok,
                    max_seq,
                    &self.server_metrics,
                );
                if done {
                    let job = self.active.swap_remove(idx);
                    let _ = self.core.slot_free(job.slot_id);
                    continue;
                }
            }
            idx += 1;
        }
    }

    fn step_decode_batch(&mut self) {
        let mut greedy = Vec::new();
        let mut sampled = Vec::new();
        for (i, job) in self.active.iter().enumerate() {
            if job.prefill_done {
                if job.req.temperature > 0.0 {
                    sampled.push(i);
                } else {
                    greedy.push(i);
                }
            }
        }

        let mut finished = vec![false; self.active.len()];
        let mut emitted: Vec<(usize, u32)> = Vec::new();
        let mut errors: Vec<(usize, String)> = Vec::new();

        if !greedy.is_empty() {
            self.run_decode_group(&greedy, false, &mut emitted, &mut errors);
        }
        if !sampled.is_empty() {
            self.run_decode_group(&sampled, true, &mut emitted, &mut errors);
        }

        for (idx, err) in errors {
            let _ = self.active[idx].tx.send(TokenEvent::Error(err));
            finished[idx] = true;
        }
        let max_seq = self.metadata.model.max_seq_len as usize;
        for (idx, tok) in emitted {
            if !finished[idx]
                && record_token(&mut self.active[idx], tok, max_seq, &self.server_metrics)
            {
                finished[idx] = true;
            }
        }

        let mut i = self.active.len();
        while i > 0 {
            i -= 1;
            if finished[i] {
                let job = self.active.swap_remove(i);
                let _ = self.core.slot_free(job.slot_id);
            }
        }
    }

    fn run_decode_group(
        &mut self,
        indices: &[usize],
        stochastic: bool,
        emitted: &mut Vec<(usize, u32)>,
        errors: &mut Vec<(usize, String)>,
    ) {
        let n = indices.len();
        self.scratch_slots.clear();
        self.scratch_pos.clear();
        self.scratch_rows.clear();
        self.scratch_toks.clear();
        for &idx in indices {
            let job = &self.active[idx];
            self.scratch_slots.push(job.slot_id);
            self.scratch_pos.push(job.seq_pos);
            self.scratch_rows.push(1);
            self.scratch_toks.push(job.next_input_token);
        }

        let flags = if stochastic {
            RK_STEP_FLAG_DETERMINISTIC | RK_STEP_FLAG_RETURN_TOPK
        } else {
            RK_STEP_FLAG_DETERMINISTIC
        };
        let k = SAMPLE_TOP_K as usize;

        let step_in = StepInputView {
            mode: RK_STEP_DECODE,
            flags,
            top_k: if stochastic { SAMPLE_TOP_K } else { 0 },
            slot_ids: &self.scratch_slots,
            pos_offsets: &self.scratch_pos,
            row_counts: &self.scratch_rows,
            token_ids: &self.scratch_toks,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut tel = RkStepTelemetry::default();
        let step_res = {
            let mut step_out = StepOutputView {
                out_tokens: Some(&mut self.scratch_out[..n]),
                out_accepted_counts: None,
                out_top_ids: stochastic.then_some(&mut self.scratch_top_ids[..n * k]),
                out_top_logits: stochastic.then_some(&mut self.scratch_top_logits[..n * k]),
                out_row_lse: stochastic.then_some(&mut self.scratch_row_lse[..n]),
                out_topk_rows_cap: if stochastic { n as u32 } else { 0 },
            };
            self.core.step(&step_in, &mut step_out, Some(&mut tel))
        };
        self.server_metrics
            .last_step_host_overhead_us
            .store(tel.core_host_ns / 1000, Ordering::Relaxed);

        if let Err(err) = step_res {
            let msg = err.to_string();
            for &idx in indices {
                errors.push((idx, msg.clone()));
            }
            return;
        }

        for (row, &idx) in indices.iter().enumerate() {
            self.active[idx].seq_pos += 1;
            let tok = if stochastic {
                let off = row * k;
                sample_topk_deterministic(
                    &self.scratch_top_ids[off..off + k],
                    &self.scratch_top_logits[off..off + k],
                    self.scratch_row_lse[row],
                    self.active[idx].req.temperature,
                    self.active[idx].req.top_p,
                    self.active[idx].req.min_p,
                    &mut self.active[idx].rng_state,
                )
            } else {
                self.scratch_out[row]
            };
            emitted.push((idx, tok));
        }
    }
}

fn record_token(
    job: &mut ActiveJob,
    tok: u32,
    max_seq_len: usize,
    server_metrics: &ServerMetrics,
) -> bool {
    let is_eos = !job.req.ignore_eos && tok == job.req.eos_token_id;
    if is_eos {
        let (token_sha, token_sha256) = job.hasher.clone().finalize();
        let _ = job.tx.send(TokenEvent::Done {
            finish_reason: FinishReason::Stop,
            token_sha,
            token_sha256,
            completion_tokens: job.emitted,
            cached_tokens: job.cached_tokens,
        });
        return true;
    }

    job.hasher.update(tok);
    job.emitted += 1;
    job.next_input_token = tok;
    server_metrics
        .tokens_generated_total
        .fetch_add(1, Ordering::Relaxed);
    let _ = job.tx.send(TokenEvent::Token(tok));

    if job.emitted >= job.req.max_tokens as usize || (job.seq_pos as usize) + 1 >= max_seq_len {
        let (token_sha, token_sha256) = job.hasher.clone().finalize();
        let _ = job.tx.send(TokenEvent::Done {
            finish_reason: FinishReason::Length,
            token_sha,
            token_sha256,
            completion_tokens: job.emitted,
            cached_tokens: job.cached_tokens,
        });
        return true;
    }
    false
}
