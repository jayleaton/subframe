//! `subframe check-abi` subcommand: validate any static or dynamic core against `subframe_core.h` v1.

#[path = "check_abi_probes.rs"]
mod probes;
#[path = "check_abi_step_probes.rs"]
mod step_probes;

use crate::manifest::Manifest;
use crate::{help, load_core_library, next_arg, parse_u32};
use rk_abi::{
    CoreHandle, CoreLaunchConfig, CoreLibrary, SF_ABI_VERSION_MAJOR, SF_ABI_VERSION_MINOR,
    SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_STEP_DECODE, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_PREFILL,
    SF_STEP_VERIFY_REPLAY, SfDeviceCaps, SfIsaCaps, SfModelDesc, StepInputView, StepOutputView,
    StepTelemetryView,
};
use serde_json::{Value, json};
use std::mem::size_of;
use std::path::Path;
use std::sync::Arc;

struct CheckAbiArgs {
    core: Option<String>,
    model: Option<String>,
    device: Option<u32>,
    deterministic: Option<bool>,
    manifest: Option<String>,
    json_out: bool,
}

fn parse_args(args: &[String]) -> Result<Option<CheckAbiArgs>, String> {
    let mut cfg = CheckAbiArgs {
        core: None,
        model: None,
        device: None,
        deterministic: None,
        manifest: None,
        json_out: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--core" => cfg.core = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => cfg.model = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--device" => {
                cfg.device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
            "--deterministic" => cfg.deterministic = Some(true),
            "--manifest" => {
                cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string());
            }
            "--json" => cfg.json_out = true,
            "--help" | "-h" => return Ok(None),
            other => {
                return Err(format!(
                    "unknown `subframe check-abi` option `{other}` (run `subframe check-abi --help`)"
                ));
            }
        }
        i += 1;
    }
    Ok(Some(cfg))
}

#[cfg(test)]
pub(crate) fn verify_core_library(
    lib: Arc<CoreLibrary>,
    core_spec: &str,
    model_dir: String,
    device: u32,
    json_out: bool,
) -> Result<String, String> {
    let launch = CoreLaunchConfig {
        create: rk_abi::CoreCreateConfig {
            device_index: device,
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
        weights: rk_abi::WeightLoadConfig {
            model_dir,
            ..Default::default()
        },
    };
    verify_core_library_with_launch(lib, core_spec, &launch, json_out)
}

pub(crate) fn verify_core_library_with_launch(
    lib: Arc<CoreLibrary>,
    core_spec: &str,
    launch: &CoreLaunchConfig,
    json_out: bool,
) -> Result<String, String> {
    launch
        .validate()
        .map_err(|e| format!("invalid core launch config: {e}"))?;
    let device = launch.create.device_index;
    // 1. Probe ISA + device caps and verify struct sizes & ABI major version.
    let (isa, dev) = lib
        .probe_caps(device)
        .map_err(|e| format!("probe_caps({device}) failed: {e}"))?;
    if isa.struct_size < size_of::<SfIsaCaps>() as u32 {
        return Err(format!(
            "probe_caps returned SfIsaCaps.struct_size={} < {}",
            isa.struct_size,
            size_of::<SfIsaCaps>()
        ));
    }
    if dev.struct_size < size_of::<SfDeviceCaps>() as u32 {
        return Err(format!(
            "probe_caps returned SfDeviceCaps.struct_size={} < {}",
            dev.struct_size,
            size_of::<SfDeviceCaps>()
        ));
    }

    // 2. Create core (4-slot probe instance), load weights, inspect descriptor & capabilities JSON.
    let mut handle =
        CoreHandle::create(lib, &launch.create).map_err(|e| format!("core_create failed: {e}"))?;

    handle
        .load_weights(&launch.weights)
        .map_err(|e| format!("core_load_weights failed: {e}"))?;

    let meta = handle
        .snapshot_metadata()
        .map_err(|e| format!("metadata snapshot failed: {e}"))?;
    if !meta.is_compatible() {
        return Err(format!(
            "core ABI major mismatch: got {}.{}, expected {SF_ABI_VERSION_MAJOR}.x",
            meta.model.abi_version >> 16,
            meta.model.abi_version & 0xffff
        ));
    }
    if meta.model.struct_size < size_of::<SfModelDesc>() as u32 {
        return Err(format!(
            "core_describe returned struct_size={} < {}",
            meta.model.struct_size,
            size_of::<SfModelDesc>()
        ));
    }
    if meta.model.vocab_size == 0 || meta.model.max_batch_slots == 0 {
        return Err(format!(
            "core_describe returned invalid geometry: vocab_size={}, max_batch_slots={}",
            meta.model.vocab_size, meta.model.max_batch_slots
        ));
    }
    let caps_val: Value = serde_json::from_str(&meta.capabilities_json)
        .map_err(|e| format!("core_capabilities_json did not return valid JSON: {e}"))?;
    if !caps_val.is_object() {
        return Err("core_capabilities_json must return a JSON object".to_string());
    }

    let mut checks: Vec<&'static str> = vec![
        "vtable",
        "probe_caps",
        "create_and_load",
        "describe_and_json",
        "slot_lifecycle",
        "prefill_decode_verify",
    ];

    // 3. Slot lifecycle + prefill/decode/verify + positive/negative capability checks.
    let slot_id = handle
        .slot_alloc()
        .map_err(|e| format!("slot_alloc failed: {e}"))?;
    let stats_active = handle
        .slot_stats()
        .map_err(|e| format!("slot_stats failed: {e}"))?;
    if stats_active.active_slots < 1 {
        return Err(format!(
            "slot_stats reported active_slots={} after slot_alloc",
            stats_active.active_slots
        ));
    }

    let det_flag = if meta.supports_deterministic() {
        SF_STEP_FLAG_DETERMINISTIC
    } else {
        0
    };
    let prompt = [1u32, 2, 3, 4];
    let mut prefill_out = [0u32; 1];
    let mut tel = StepTelemetryView::default();
    handle
        .step(
            &StepInputView {
                mode: SF_STEP_PREFILL,
                flags: det_flag,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[prompt.len() as u32],
                token_ids: &prompt,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut prefill_out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            Some(&mut tel),
        )
        .map_err(|e| format!("SF_STEP_PREFILL failed: {e}"))?;
    if prefill_out[0] >= meta.model.vocab_size {
        return Err(format!(
            "SF_STEP_PREFILL emitted out-of-range token {} >= vocab_size {}",
            prefill_out[0], meta.model.vocab_size
        ));
    }

    let cow_slot =
        probes::clone_cow_if_supported(&mut handle, &meta, slot_id, prompt.len() as u32)?;

    let mut decode_out = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: SF_STEP_DECODE,
                flags: det_flag,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[prompt.len() as u32],
                row_counts: &[1],
                token_ids: &prefill_out,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut decode_out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("SF_STEP_DECODE failed: {e}"))?;
    if decode_out[0] >= meta.model.vocab_size {
        return Err(format!(
            "SF_STEP_DECODE emitted out-of-range token {} >= vocab_size {}",
            decode_out[0], meta.model.vocab_size
        ));
    }

    if let Some(cloned) = cow_slot {
        probes::verify_and_free_cow_slot(
            &mut handle,
            &meta,
            cloned,
            prompt.len() as u32,
            prefill_out[0],
            decode_out[0],
        )?;
        checks.push("slot_cow");
    }

    handle
        .slot_snapshot(slot_id)
        .map_err(|e| format!("slot_snapshot failed: {e}"))?;
    handle
        .slot_rollback(slot_id)
        .map_err(|e| format!("slot_rollback failed: {e}"))?;

    let verify_rows: usize = if meta.model.max_draft_width > 0 { 2 } else { 1 };
    let verify_toks_buf = [decode_out[0], (decode_out[0] + 1) % meta.model.vocab_size];
    let verify_toks = &verify_toks_buf[..verify_rows];
    let mut verify_out = [0u32; 2];
    handle
        .step(
            &StepInputView {
                mode: SF_STEP_VERIFY_REPLAY,
                flags: det_flag,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[(prompt.len() + 1) as u32],
                row_counts: &[verify_rows as u32],
                token_ids: verify_toks,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut verify_out[..verify_rows]),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("SF_STEP_VERIFY_REPLAY failed: {e}"))?;
    handle
        .slot_commit_batch(&[slot_id], &[1])
        .map_err(|e| format!("slot_commit_batch failed: {e}"))?;

    probes::check_unsupported_flags(
        &mut handle,
        &meta,
        slot_id,
        (prompt.len() + 2) as u32,
        decode_out[0],
    )?;

    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset failed: {e}"))?;

    step_probes::check_step_buffer_and_geometry(
        &mut handle,
        &meta,
        slot_id,
        &prompt,
        prefill_out[0],
        decode_out[0],
    )?;
    checks.push("step_buffer_and_geometry");
    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset after step_buffer_and_geometry failed: {e}"))?;

    let mut flag_prefill = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: SF_STEP_PREFILL,
                flags: det_flag,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[0],
                row_counts: &[prompt.len() as u32],
                token_ids: &prompt,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut flag_prefill),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("PREFILL before unknown_step_flag_rejection failed: {e}"))?;
    step_probes::check_unknown_step_flag_rejection(
        &mut handle,
        &meta,
        slot_id,
        prompt.len() as u32,
        flag_prefill[0],
        decode_out[0],
    )?;
    checks.push("unknown_step_flag_rejection");
    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset after unknown_step_flag_rejection failed: {e}"))?;

    step_probes::check_batch_commit_preflight_atomicity(&mut handle, &meta, slot_id, &prompt)?;
    checks.push("batch_commit_preflight_atomicity");
    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset after batch_commit_preflight_atomicity failed: {e}"))?;

    if meta.supports_logits_topk() {
        probes::check_positive_logits_topk(&mut handle, &meta, slot_id, &prompt)?;
        checks.push("logits_topk");
        handle
            .slot_reset(slot_id)
            .map_err(|e| format!("slot_reset after logits_topk failed: {e}"))?;
    }

    if meta.supports_in_model_mtp() {
        probes::check_positive_in_model_mtp(&mut handle, &meta, slot_id, &prompt)?;
        checks.push("in_model_mtp");
        handle
            .slot_reset(slot_id)
            .map_err(|e| format!("slot_reset after in_model_mtp failed: {e}"))?;
    }

    handle
        .slot_free(slot_id)
        .map_err(|e| format!("slot_free failed: {e}"))?;

    let stats_after = handle
        .slot_stats()
        .map_err(|e| format!("slot_stats after free failed: {e}"))?;
    if stats_after.active_slots != 0 {
        return Err(format!(
            "slot_stats leaked slots after slot_free: active_slots={}",
            stats_after.active_slots
        ));
    }

    if json_out {
        let doc = json!({
            "status": "ok",
            "abi_version": format!("{SF_ABI_VERSION_MAJOR}.{SF_ABI_VERSION_MINOR}"),
            "core": core_spec,
            "backend": meta.backend_name(),
            "model_id": meta.model_id(),
            "vocab_size": meta.model.vocab_size,
            "max_batch_slots": meta.model.max_batch_slots,
            "capabilities": caps_val,
            "checks": checks
        });
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }

    Ok(format!(
        "abi v{SF_ABI_VERSION_MAJOR}.{SF_ABI_VERSION_MINOR}: ok \
         (core={core_spec}, backend={}, model={}, vocab={}, slots={})",
        meta.backend_name(),
        meta.model_id(),
        meta.model.vocab_size,
        meta.model.max_batch_slots
    ))
}

pub(crate) fn cmd_check_abi(args: &[String]) -> Result<String, String> {
    let Some(cfg) = parse_args(args)? else {
        return Ok(help::check_abi_help());
    };
    let manifest_opt = Manifest::discover(cfg.manifest.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);

    let core_spec = cfg
        .core
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model_dir = cfg
        .model
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let device = cfg
        .device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    if core_spec != "mock" && !Path::new(&core_spec).exists() {
        let hint = manifest.map_or("make / cargo build / zig build", Manifest::build_hint);
        return Err(format!(
            "core library `{core_spec}` not found\n  \
             fix: build your core first (`{hint}`) or pass `--core <path|mock>`"
        ));
    }

    let lib = load_core_library(&core_spec).map_err(|e| {
        format!(
            "failed to load `{core_spec}`: {e}\n  \
             fix: ensure the library exports `const SfCoreVtableV1 *sf_core_export_v1(void)` \
             matching `include/subframe_core.h` v{SF_ABI_VERSION_MAJOR}.{SF_ABI_VERSION_MINOR}"
        )
    })?;

    let mut launch = Manifest::resolve_launch_config(manifest, model_dir, device, 4, 256)?;
    if cfg.deterministic == Some(true) {
        launch.create.flags |= SF_CORE_CREATE_FLAG_DETERMINISTIC;
    }
    verify_core_library_with_launch(lib, &core_spec, &launch, cfg.json_out)
}

#[cfg(test)]
#[path = "check_abi_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "check_abi_issue50_tests.rs"]
mod issue50_tests;
