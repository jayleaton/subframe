//! Single- and multi-rank in-process execution for `subframe kl-eval`
//! (chunked `prefill`, `decode`, `verify16`, and `eval_start` no-logits warm-up).

use crate::kl_eval::{KlArgs, TeacherForceTrace, TopKRow};
use crate::manifest::Manifest;
use crate::topology::{
    WorkerProcessGroup, WorkerSpawnSpec, generate_ephemeral_rendezvous_token, initial_probe_device,
    resolve_topology,
};
use crate::{load_core_library, open_loaded_core_with_launch};
use rk_abi::{
    CoreHandle, SF_BACKEND_CPU_MOCK, SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_STEP_DECODE,
    SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, StepInputView,
    StepOutputView,
};
use rk_scheduler::{
    CoordinatorCluster, CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, SpecMode,
};

pub(crate) const DEFAULT_PREFILL_CHUNK_SIZE: usize = 64;
pub(crate) const DEFAULT_VERIFY_CHUNK_SIZE: usize = 16;
const WARMUP_NO_LOGITS_CHUNK: usize = 2048;

fn exec_slot_alloc(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
) -> Result<u32, String> {
    match coord {
        Some(c) => c.slot_alloc(core).map_err(|e| e.to_string()),
        None => core.slot_alloc().map_err(|e| e.to_string()),
    }
}

fn exec_slot_free(core: &mut CoreHandle, coord: Option<&mut CoordinatorCluster>, slot_id: u32) {
    match coord {
        Some(c) => {
            let _ = c.slot_free(core, slot_id);
        }
        None => {
            let _ = core.slot_free(slot_id);
        }
    }
}

fn exec_slot_commit(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
    slot_id: u32,
    count: u32,
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .slot_commit_batch(core, &[slot_id], &[count])
            .map_err(|e| e.to_string()),
        None => core
            .slot_commit_batch(&[slot_id], &[count])
            .map_err(|e| e.to_string()),
    }
}

fn exec_step(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
    input: &StepInputView<'_>,
    output: &mut StepOutputView<'_>,
) -> Result<(), String> {
    match coord {
        Some(c) => c
            .step(core, input, None, output, None)
            .map_err(|e| e.to_string()),
        None => core.step(input, output, None).map_err(|e| e.to_string()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_topk_step(
    core: &mut CoreHandle,
    coord: Option<&mut CoordinatorCluster>,
    slot_id: u32,
    mode: u32,
    flags: u32,
    pos: u32,
    tokens: &[u32],
    k: usize,
) -> Result<Vec<TopKRow>, String> {
    let n = tokens.len();
    let out_tok_len = if mode == SF_STEP_VERIFY_REPLAY { n } else { 1 };
    let (mut tok, mut ids, mut logits, mut lse) = (
        vec![0u32; out_tok_len],
        vec![0u32; n * k],
        vec![0.0f32; n * k],
        vec![0.0f32; n],
    );
    let step_in = StepInputView {
        mode,
        flags,
        top_k: k as u32,
        slot_ids: &[slot_id],
        pos_offsets: &[pos],
        row_counts: &[n as u32],
        token_ids: tokens,
        vision_span_counts: None,
        vision_spans: None,
    };
    let mut step_out = StepOutputView {
        out_tokens: Some(&mut tok),
        out_accepted_counts: None,
        out_top_ids: Some(&mut ids),
        out_top_logits: Some(&mut logits),
        out_row_lse: Some(&mut lse),
        out_topk_rows_cap: n as u32,
    };
    exec_step(core, coord, &step_in, &mut step_out)?;
    Ok((0..n)
        .map(|r| TopKRow {
            top_ids: ids[r * k..(r + 1) * k].to_vec(),
            top_logits: logits[r * k..(r + 1) * k].to_vec(),
            row_lse: lse[r],
        })
        .collect())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_in_process(
    spec: &str,
    manifest_opt: Option<&(std::path::PathBuf, Manifest)>,
    model: &str,
    dev: u32,
    cfg: &KlArgs,
    ids: &[u32],
    eval_start: usize,
    use_topology: bool,
) -> Result<TeacherForceTrace, String> {
    let m = manifest_opt.map(|(_, m)| m);
    let max_slots = 4u32;
    let min_seq = (ids.len() + 16) as u32;

    let mut worker_group: Option<WorkerProcessGroup> = None;
    let (_lib, mut core, mut coord) = if use_topology {
        let probe_lib = load_core_library(spec)?;
        let probe_dev = initial_probe_device(
            cfg.topology.devices.as_deref(),
            m.and_then(|x| x.topology_devices.as_deref()),
            dev,
        );
        let is_mock_backend = probe_lib
            .probe_caps(probe_dev)
            .map(|(isa, _)| isa.backend_kind == SF_BACKEND_CPU_MOCK)
            .unwrap_or(spec == "mock");
        drop(probe_lib);

        let resolved_topo =
            resolve_topology(&cfg.topology, m, cfg.device, dev, is_mock_backend, false)?;
        let mut launch = Manifest::resolve_launch_config(
            m,
            model.into(),
            resolved_topo.device_for_rank,
            max_slots,
            min_seq,
        )?;
        if cfg.deterministic == Some(true) {
            launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
        }
        if let Some(topo) = resolved_topo.topology {
            let rdv_token = if resolved_topo.external_workers {
                resolved_topo.rendezvous_token.clone()
            } else {
                Some(
                    resolved_topo
                        .rendezvous_token
                        .clone()
                        .unwrap_or_else(generate_ephemeral_rendezvous_token),
                )
            };
            let rdv = CoordinatorRendezvous::bind(
                topo,
                resolved_topo.rendezvous_addr.as_deref(),
                DEFAULT_RENDEZVOUS_TIMEOUT,
            )
            .map_err(|e| e.to_string())?
            .with_token(rdv_token.clone());
            let rdv_topo = rdv.topology().clone();
            if !resolved_topo.external_workers {
                worker_group = Some(WorkerProcessGroup::spawn_local_with_token(
                    &WorkerSpawnSpec {
                        manifest_path: manifest_opt.map(|(p, _)| p.as_path()),
                        core: spec,
                        model,
                        aux_dir: launch.weights.aux_dir.as_deref(),
                        spill_dir: launch.weights.spill_dir.as_deref(),
                        core_options_json: launch.create.core_options_json.as_deref(),
                        deterministic: (launch.create.flags & SF_CORE_CREATE_FLAG_DETERMINISTIC)
                            != 0,
                        drafter: None,
                        spec_mode: SpecMode::Off,
                        max_batch_size: max_slots as usize,
                        max_context_tokens: min_seq as usize,
                        topology: &rdv_topo,
                        worker_devices: &resolved_topo.worker_devices,
                        rendezvous_local_addr: rdv.local_addr(),
                    },
                    rdv_token.as_deref(),
                )?);
            }
            launch.create.topology = Some(rdv_topo);
            let accepted = rdv
                .accept_all(false, max_slots, min_seq)
                .map_err(|e| e.to_string())?;
            let (lib, core) = match open_loaded_core_with_launch(spec, &launch) {
                Ok(pair) => pair,
                Err(err) => {
                    accepted.abort_startup();
                    return Err(err);
                }
            };
            let local_desc = core.describe().map_err(|e| e.to_string())?;
            let coord = accepted
                .wait_all_ready_matching(local_desc.max_batch_slots, local_desc.max_seq_len, false)
                .map_err(|e| e.to_string())?;
            (lib, core, Some(coord))
        } else {
            let (lib, core) = open_loaded_core_with_launch(spec, &launch)?;
            (lib, core, None)
        }
    } else {
        let mut launch = Manifest::resolve_launch_config(m, model.into(), dev, max_slots, min_seq)?;
        if cfg.deterministic == Some(true) {
            launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
        }
        let (lib, core) = open_loaded_core_with_launch(spec, &launch)?;
        (lib, core, None)
    };

    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    if !meta.supports_logits_topk() {
        cleanup_trace_cluster(core, coord, worker_group);
        return Err(format!("core `{spec}` lacks SF_CORE_CAP_LOGITS_TOPK"));
    }
    let slot = exec_slot_alloc(&mut core, coord.as_mut())?;
    let k = cfg.top_k.min(meta.model.vocab_size) as usize;
    let det_flag = if meta.supports_deterministic() {
        SF_STEP_FLAG_DETERMINISTIC
    } else {
        0
    };

    let res = run_trace_loop(
        &mut core,
        coord.as_mut(),
        slot,
        &meta,
        cfg,
        det_flag,
        ids,
        eval_start,
        k,
    );
    exec_slot_free(&mut core, coord.as_mut(), slot);
    cleanup_trace_cluster(core, coord, worker_group);

    Ok(TeacherForceTrace {
        backend: meta.backend_name().into(),
        model_id: meta.model_id().into(),
        vocab_size: Some(meta.model.vocab_size),
        rows: res?,
    })
}

fn cleanup_trace_cluster(
    core: CoreHandle,
    coord: Option<CoordinatorCluster>,
    worker_group: Option<WorkerProcessGroup>,
) {
    if let Some(mut c) = coord {
        c.shutdown();
    }
    drop(core);
    if let Some(mut workers) = worker_group {
        workers.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_trace_loop(
    core: &mut CoreHandle,
    mut coord: Option<&mut CoordinatorCluster>,
    slot: u32,
    meta: &rk_abi::CoreMetadata,
    cfg: &KlArgs,
    det_flag: u32,
    ids: &[u32],
    eval_start: usize,
    k: usize,
) -> Result<Vec<TopKRow>, String> {
    let mut warm_pos = 0usize;
    while warm_pos < eval_start {
        let take = (eval_start - warm_pos).min(WARMUP_NO_LOGITS_CHUNK);
        let step_in = StepInputView {
            mode: SF_STEP_PREFILL,
            flags: det_flag | SF_STEP_FLAG_PREFILL_NO_LOGITS,
            top_k: 0,
            slot_ids: &[slot],
            pos_offsets: &[warm_pos as u32],
            row_counts: &[take as u32],
            token_ids: &ids[warm_pos..warm_pos + take],
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut step_out = StepOutputView {
            out_tokens: None,
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        exec_step(core, coord.as_deref_mut(), &step_in, &mut step_out)?;
        warm_pos += take;
    }

    let eval_slice = &ids[eval_start..];
    let flags = det_flag | SF_STEP_FLAG_RETURN_TOPK;
    match cfg.mode.as_str() {
        "prefill" => {
            let chunk = cfg
                .chunk_size
                .map_or(DEFAULT_PREFILL_CHUNK_SIZE, |c| (c as usize).max(1));
            let f = flags | SF_STEP_FLAG_ALL_ROW_LOGITS;
            let mut rows = Vec::with_capacity(eval_slice.len());
            let mut offset = 0usize;
            while offset < eval_slice.len() {
                let take = (eval_slice.len() - offset).min(chunk);
                let mut part = run_topk_step(
                    core,
                    coord.as_deref_mut(),
                    slot,
                    SF_STEP_PREFILL,
                    f,
                    (eval_start + offset) as u32,
                    &eval_slice[offset..offset + take],
                    k,
                )?;
                rows.append(&mut part);
                offset += take;
            }
            Ok(rows)
        }
        "decode" => {
            let mut rows = Vec::with_capacity(eval_slice.len());
            for (rel, &tok) in eval_slice.iter().enumerate() {
                let pos = eval_start + rel;
                let sm = if pos == 0 {
                    SF_STEP_PREFILL
                } else {
                    SF_STEP_DECODE
                };
                let mut one = run_topk_step(
                    core,
                    coord.as_deref_mut(),
                    slot,
                    sm,
                    flags,
                    pos as u32,
                    &[tok],
                    k,
                )
                .map_err(|e| format!("pos {pos}: {e}"))?;
                rows.append(&mut one);
            }
            Ok(rows)
        }
        "verify16" | "decode16" => {
            if !meta.features.recurrent_replay || meta.model.max_draft_width == 0 {
                return Err(
                    "mode `verify16`/`decode16` requires SF_CORE_CAP_RECURRENT_REPLAY and max_draft_width >= 1"
                        .into(),
                );
            }
            let max_verify = (meta.model.max_draft_width as usize).saturating_add(1);
            let width = cfg
                .chunk_size
                .map_or(DEFAULT_VERIFY_CHUNK_SIZE, |c| (c as usize).max(2))
                .min(max_verify)
                .max(2);
            let mut rows = Vec::with_capacity(eval_slice.len());
            let mut offset = 0usize;
            if eval_start == 0 {
                let mut first = run_topk_step(
                    core,
                    coord.as_deref_mut(),
                    slot,
                    SF_STEP_PREFILL,
                    flags,
                    0,
                    &eval_slice[..1],
                    k,
                )?;
                rows.append(&mut first);
                offset = 1;
            }
            while offset < eval_slice.len() {
                let take = (eval_slice.len() - offset).min(width);
                let pos = (eval_start + offset) as u32;
                let sm = if take == 1 {
                    SF_STEP_DECODE
                } else {
                    SF_STEP_VERIFY_REPLAY
                };
                let mut part = run_topk_step(
                    core,
                    coord.as_deref_mut(),
                    slot,
                    sm,
                    flags,
                    pos,
                    &eval_slice[offset..offset + take],
                    k,
                )
                .map_err(|e| format!("pos {pos} (verify take={take}): {e}"))?;
                if sm == SF_STEP_VERIFY_REPLAY {
                    exec_slot_commit(core, coord.as_deref_mut(), slot, take as u32)?;
                }
                rows.append(&mut part);
                offset += take;
            }
            Ok(rows)
        }
        other => Err(format!("unsupported --mode `{other}`")),
    }
}
