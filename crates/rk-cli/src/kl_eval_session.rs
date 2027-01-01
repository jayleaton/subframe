//! In-process single- and multi-rank core session wrapper for `subframe kl-eval`.

use crate::kl_eval::{KlArgs, TopKRow};
use crate::manifest::Manifest;
use crate::provenance::ArtifactProvenance;
use crate::topology::{
    WorkerProcessGroup, WorkerSpawnSpec, generate_ephemeral_rendezvous_token, initial_probe_device,
    resolve_topology,
};
use crate::{load_core_library, open_loaded_core_with_launch};
use rk_abi::{
    CoreHandle, CoreLibrary, CoreMetadata, SF_BACKEND_CPU_MOCK, SF_CORE_CREATE_FLAG_DETERMINISTIC,
    SF_STEP_FLAG_ALL_ROW_LOGITS, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_PREFILL, SF_STEP_VERIFY_REPLAY, StepInputView, StepOutputView, TopologyConfig,
};
use rk_scheduler::{
    CoordinatorCluster, CoordinatorRendezvous, DEFAULT_RENDEZVOUS_TIMEOUT, SpecMode,
};
use std::path::PathBuf;
use std::sync::Arc;

const WARMUP_NO_LOGITS_CHUNK: usize = 2048;

pub(crate) struct OpenedCoreSession {
    _lib: Arc<CoreLibrary>,
    core: CoreHandle,
    coord: Option<CoordinatorCluster>,
    worker_group: Option<WorkerProcessGroup>,
    pub(crate) meta: CoreMetadata,
    pub(crate) active_topo: TopologyConfig,
    pub(crate) create_flags: u32,
    pub(crate) det_flag: u32,
    core_spec: String,
    model_dir: String,
    tokenizer_opt: Option<String>,
    aux_dir: Option<String>,
    core_options_json: Option<String>,
}

impl Drop for OpenedCoreSession {
    fn drop(&mut self) {
        if let Some(mut c) = self.coord.take() {
            c.shutdown();
        }
        if let Some(mut w) = self.worker_group.take() {
            w.shutdown();
        }
    }
}

impl OpenedCoreSession {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        spec: &str,
        manifest_opt: Option<&(PathBuf, Manifest)>,
        model: &str,
        dev: u32,
        cfg: &KlArgs,
        max_slots: u32,
        min_seq: u32,
        use_topology: bool,
    ) -> Result<Self, String> {
        let m = manifest_opt.map(|(_, m)| m);
        let mut worker_group: Option<WorkerProcessGroup> = None;
        let (active_topo, lib, core, coord, launch) = if use_topology {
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
                            deterministic: (launch.create.flags
                                & SF_CORE_CREATE_FLAG_DETERMINISTIC)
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
                launch.create.topology = Some(rdv_topo.clone());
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
                    .wait_all_ready_matching(
                        local_desc.max_batch_slots,
                        local_desc.max_seq_len,
                        false,
                    )
                    .map_err(|e| e.to_string())?;
                (rdv_topo, lib, core, Some(coord), launch)
            } else {
                let (lib, core) = open_loaded_core_with_launch(spec, &launch)?;
                (TopologyConfig::default(), lib, core, None, launch)
            }
        } else {
            let mut launch =
                Manifest::resolve_launch_config(m, model.into(), dev, max_slots, min_seq)?;
            if cfg.deterministic == Some(true) {
                launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
            }
            let (lib, core) = open_loaded_core_with_launch(spec, &launch)?;
            (TopologyConfig::default(), lib, core, None, launch)
        };

        let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
        if !meta.supports_logits_topk() {
            return Err(format!("core `{spec}` lacks SF_CORE_CAP_LOGITS_TOPK"));
        }
        let det_flag = if meta.supports_deterministic() {
            SF_STEP_FLAG_DETERMINISTIC
        } else {
            0
        };
        Ok(Self {
            _lib: lib,
            core,
            coord,
            worker_group,
            meta,
            active_topo,
            create_flags: launch.create.flags,
            det_flag,
            core_spec: spec.to_string(),
            model_dir: model.to_string(),
            tokenizer_opt: cfg.tokenizer.clone(),
            aux_dir: launch.weights.aux_dir,
            core_options_json: launch.create.core_options_json,
        })
    }

    pub(crate) fn provenance(&self) -> Result<ArtifactProvenance, String> {
        ArtifactProvenance::from_loaded_core(
            &self.core_spec,
            &self.model_dir,
            self.tokenizer_opt.as_deref(),
            self.aux_dir.as_deref(),
            self.core_options_json.as_deref(),
            self.create_flags,
            self.det_flag != 0,
            &self.active_topo,
            &self.meta,
        )
    }

    pub(crate) fn slot_alloc(&mut self) -> Result<u32, String> {
        match self.coord.as_mut() {
            Some(c) => c.slot_alloc(&mut self.core).map_err(|e| e.to_string()),
            None => self.core.slot_alloc().map_err(|e| e.to_string()),
        }
    }

    pub(crate) fn slot_free(&mut self, slot_id: u32) {
        match self.coord.as_mut() {
            Some(c) => {
                let _ = c.slot_free(&mut self.core, slot_id);
            }
            None => {
                let _ = self.core.slot_free(slot_id);
            }
        }
    }

    pub(crate) fn slot_commit(&mut self, slot_id: u32, count: u32) -> Result<(), String> {
        match self.coord.as_mut() {
            Some(c) => c
                .slot_commit_batch(&mut self.core, &[slot_id], &[count])
                .map_err(|e| e.to_string()),
            None => self
                .core
                .slot_commit_batch(&[slot_id], &[count])
                .map_err(|e| e.to_string()),
        }
    }

    pub(crate) fn step(
        &mut self,
        input: &StepInputView<'_>,
        output: &mut StepOutputView<'_>,
    ) -> Result<(), String> {
        match self.coord.as_mut() {
            Some(c) => c
                .step(&mut self.core, input, None, output, None)
                .map_err(|e| e.to_string()),
            None => self
                .core
                .step(input, output, None)
                .map_err(|e| e.to_string()),
        }
    }

    pub(crate) fn warmup_slots(
        &mut self,
        slots: &[u32],
        ids: &[u32],
        eval_start: usize,
    ) -> Result<usize, String> {
        let mut warmup_steps = 0usize;
        for &slot in slots {
            let mut pos = 0usize;
            while pos < eval_start {
                let take = (eval_start - pos).min(WARMUP_NO_LOGITS_CHUNK);
                let step_in = StepInputView {
                    mode: SF_STEP_PREFILL,
                    flags: self.det_flag | SF_STEP_FLAG_PREFILL_NO_LOGITS,
                    top_k: 0,
                    slot_ids: &[slot],
                    pos_offsets: &[pos as u32],
                    row_counts: &[take as u32],
                    token_ids: &ids[pos..pos + take],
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
                self.step(&step_in, &mut step_out)?;
                warmup_steps += 1;
                pos += take;
            }
        }
        Ok(warmup_steps)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_topk_step(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        row_counts: &[u32],
        mode: u32,
        flags: u32,
        tokens: &[u32],
        k: usize,
    ) -> Result<Vec<TopKRow>, String> {
        let n_rows = if (flags & SF_STEP_FLAG_ALL_ROW_LOGITS) != 0 || mode == SF_STEP_VERIFY_REPLAY
        {
            tokens.len()
        } else {
            slot_ids.len()
        };
        let out_tok_len = if mode == SF_STEP_VERIFY_REPLAY {
            tokens.len()
        } else {
            slot_ids.len()
        };
        let (mut tok, mut ids, mut logits, mut lse) = (
            vec![0u32; out_tok_len],
            vec![0u32; n_rows * k],
            vec![0.0f32; n_rows * k],
            vec![0.0f32; n_rows],
        );
        let step_in = StepInputView {
            mode,
            flags,
            top_k: k as u32,
            slot_ids,
            pos_offsets,
            row_counts,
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
            out_topk_rows_cap: n_rows as u32,
        };
        self.step(&step_in, &mut step_out)?;
        Ok((0..n_rows)
            .map(|r| TopKRow {
                top_ids: ids[r * k..(r + 1) * k].to_vec(),
                top_logits: logits[r * k..(r + 1) * k].to_vec(),
                row_lse: lse[r],
            })
            .collect())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_greedy_step(
        &mut self,
        slot_ids: &[u32],
        pos_offsets: &[u32],
        row_counts: &[u32],
        mode: u32,
        flags: u32,
        tokens: &[u32],
        out_tokens: &mut [u32],
    ) -> Result<(), String> {
        let sin = StepInputView {
            mode,
            flags,
            top_k: 0,
            slot_ids,
            pos_offsets,
            row_counts,
            token_ids: tokens,
            vision_span_counts: None,
            vision_spans: None,
        };
        let mut sout = StepOutputView {
            out_tokens: Some(out_tokens),
            out_accepted_counts: None,
            out_top_ids: None,
            out_top_logits: None,
            out_row_lse: None,
            out_topk_rows_cap: 0,
        };
        self.step(&sin, &mut sout)
    }
}
