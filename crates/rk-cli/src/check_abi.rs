//! `lmf check-abi` subcommand: validate any static or dynamic core against `lmframe_core.h` v1.

use crate::manifest::Manifest;
use crate::{load_core_library, next_arg, parse_u32};
use rk_abi::{
    AbiError, CoreCreateConfig, CoreHandle, LMF_ABI_VERSION_MAJOR, LMF_ABI_VERSION_MINOR,
    LMF_STEP_DECODE, LMF_STEP_FLAG_DETERMINISTIC, LMF_STEP_FLAG_RETURN_TOPK, LMF_STEP_FLAG_USE_MTP,
    LMF_STEP_PREFILL, LMF_STEP_VERIFY_REPLAY, LmfDeviceCaps, LmfIsaCaps, LmfModelDesc, StatusCode,
    StepInputView, StepOutputView, StepTelemetryView, WeightLoadConfig,
};
use serde_json::{Value, json};
use std::mem::size_of;
use std::path::Path;

struct CheckAbiArgs {
    core: Option<String>,
    model: Option<String>,
    device: Option<u32>,
    manifest: Option<String>,
    json_out: bool,
}

fn parse_args(args: &[String]) -> Result<CheckAbiArgs, String> {
    let mut cfg = CheckAbiArgs {
        core: None,
        model: None,
        device: None,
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
            "--manifest" => {
                cfg.manifest = Some(next_arg(args, &mut i, "--manifest")?.to_string());
            }
            "--json" => cfg.json_out = true,
            "--help" | "-h" => {
                return Err("usage: lmf check-abi [--core <path|mock>] [--model <dir>] \
                     [--device <idx>] [--manifest <lmframe.toml>] [--json]"
                    .to_string());
            }
            other => {
                return Err(format!(
                    "unknown `lmf check-abi` option `{other}` (run `lmf check-abi --help`)"
                ));
            }
        }
        i += 1;
    }
    Ok(cfg)
}

pub(crate) fn cmd_check_abi(args: &[String]) -> Result<String, String> {
    let cfg = parse_args(args)?;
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
             fix: ensure the library exports `const LmfCoreVtableV1 *lmf_core_export_v1(void)` \
             matching `include/lmframe_core.h` v{LMF_ABI_VERSION_MAJOR}.{LMF_ABI_VERSION_MINOR}"
        )
    })?;

    // 1. Probe ISA + device caps and verify struct sizes & ABI major version.
    let (isa, dev) = lib
        .probe_caps(device)
        .map_err(|e| format!("probe_caps({device}) failed: {e}"))?;
    if isa.struct_size < size_of::<LmfIsaCaps>() as u32 {
        return Err(format!(
            "probe_caps returned LmfIsaCaps.struct_size={} < {}",
            isa.struct_size,
            size_of::<LmfIsaCaps>()
        ));
    }
    if dev.struct_size < size_of::<LmfDeviceCaps>() as u32 {
        return Err(format!(
            "probe_caps returned LmfDeviceCaps.struct_size={} < {}",
            dev.struct_size,
            size_of::<LmfDeviceCaps>()
        ));
    }

    // 2. Create core, load weights, inspect descriptor & capabilities JSON.
    let mut handle = CoreHandle::create(
        lib,
        &CoreCreateConfig {
            device_index: device,
            max_batch_slots: 4,
            max_seq_len: 256,
            ..Default::default()
        },
    )
    .map_err(|e| format!("core_create failed: {e}"))?;

    handle
        .load_weights(&WeightLoadConfig {
            model_dir,
            ..Default::default()
        })
        .map_err(|e| format!("core_load_weights failed: {e}"))?;

    let meta = handle
        .snapshot_metadata()
        .map_err(|e| format!("metadata snapshot failed: {e}"))?;
    if !meta.is_compatible() {
        return Err(format!(
            "core ABI major mismatch: got {}.{}, expected {LMF_ABI_VERSION_MAJOR}.x",
            meta.model.abi_version >> 16,
            meta.model.abi_version & 0xffff
        ));
    }
    if meta.model.struct_size < size_of::<LmfModelDesc>() as u32 {
        return Err(format!(
            "core_describe returned struct_size={} < {}",
            meta.model.struct_size,
            size_of::<LmfModelDesc>()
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

    // 3. Slot lifecycle: alloc -> stats -> prefill -> decode -> snapshot -> verify/commit -> rollback -> reset -> free.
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

    let prompt = [1u32, 2, 3, 4];
    let mut prefill_out = [0u32; 1];
    let mut tel = StepTelemetryView::default();
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_PREFILL,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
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
        .map_err(|e| format!("LMF_STEP_PREFILL failed: {e}"))?;
    if prefill_out[0] >= meta.model.vocab_size {
        return Err(format!(
            "LMF_STEP_PREFILL emitted out-of-range token {} >= vocab_size {}",
            prefill_out[0], meta.model.vocab_size
        ));
    }

    let mut decode_out = [0u32; 1];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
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
        .map_err(|e| format!("LMF_STEP_DECODE failed: {e}"))?;
    if decode_out[0] >= meta.model.vocab_size {
        return Err(format!(
            "LMF_STEP_DECODE emitted out-of-range token {} >= vocab_size {}",
            decode_out[0], meta.model.vocab_size
        ));
    }

    handle
        .slot_snapshot(slot_id)
        .map_err(|e| format!("slot_snapshot failed: {e}"))?;
    handle
        .slot_rollback(slot_id)
        .map_err(|e| format!("slot_rollback failed: {e}"))?;

    let verify_toks = [decode_out[0], (decode_out[0] + 1) % meta.model.vocab_size];
    let mut verify_out = [0u32; 2];
    handle
        .step(
            &StepInputView {
                mode: LMF_STEP_VERIFY_REPLAY,
                flags: LMF_STEP_FLAG_DETERMINISTIC,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[(prompt.len() + 1) as u32],
                row_counts: &[2],
                token_ids: &verify_toks,
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut verify_out),
                out_accepted_counts: None,
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        )
        .map_err(|e| format!("LMF_STEP_VERIFY_REPLAY failed: {e}"))?;
    handle
        .slot_commit_batch(&[slot_id], &[1])
        .map_err(|e| format!("slot_commit_batch failed: {e}"))?;

    // Verify unsupported optional step flags fail explicitly with LMF_ERR_UNSUPPORTED.
    if !meta.supports_logits_topk() {
        let mut tok = [0u32; 1];
        let mut ids = [0u32; 4];
        let mut logits = [0.0f32; 4];
        let mut lse = [0.0f32; 1];
        let res = handle.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_RETURN_TOPK,
                top_k: 4,
                slot_ids: &[slot_id],
                pos_offsets: &[(prompt.len() + 2) as u32],
                row_counts: &[1],
                token_ids: &[decode_out[0]],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut tok),
                out_accepted_counts: None,
                out_top_ids: Some(&mut ids),
                out_top_logits: Some(&mut logits),
                out_row_lse: Some(&mut lse),
                out_topk_rows_cap: 1,
            },
            None,
        );
        match res {
            Err(AbiError::Status {
                code: StatusCode::Unsupported,
                ..
            }) => {}
            other => {
                return Err(format!(
                    "core does not advertise LMF_CORE_CAP_LOGITS_TOPK, expected \
                     LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_RETURN_TOPK, got {other:?}"
                ));
            }
        }
    }
    if !meta.supports_in_model_mtp() {
        let mut tok = [0u32; 4];
        let mut accepted = [0u32; 1];
        let res = handle.step(
            &StepInputView {
                mode: LMF_STEP_DECODE,
                flags: LMF_STEP_FLAG_DETERMINISTIC | LMF_STEP_FLAG_USE_MTP,
                top_k: 0,
                slot_ids: &[slot_id],
                pos_offsets: &[(prompt.len() + 2) as u32],
                row_counts: &[1],
                token_ids: &[decode_out[0]],
                vision_span_counts: None,
                vision_spans: None,
            },
            &mut StepOutputView {
                out_tokens: Some(&mut tok),
                out_accepted_counts: Some(&mut accepted),
                out_top_ids: None,
                out_top_logits: None,
                out_row_lse: None,
                out_topk_rows_cap: 0,
            },
            None,
        );
        match res {
            Err(AbiError::Status {
                code: StatusCode::Unsupported,
                ..
            }) => {}
            other => {
                return Err(format!(
                    "core does not advertise LMF_CORE_CAP_IN_MODEL_MTP, expected \
                     LMF_ERR_UNSUPPORTED on LMF_STEP_FLAG_USE_MTP, got {other:?}"
                ));
            }
        }
    }

    handle
        .slot_reset(slot_id)
        .map_err(|e| format!("slot_reset failed: {e}"))?;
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

    if cfg.json_out {
        let doc = json!({
            "status": "ok",
            "abi_version": format!("{LMF_ABI_VERSION_MAJOR}.{LMF_ABI_VERSION_MINOR}"),
            "core": core_spec,
            "backend": meta.backend_name(),
            "model_id": meta.model_id(),
            "vocab_size": meta.model.vocab_size,
            "max_batch_slots": meta.model.max_batch_slots,
            "capabilities": caps_val,
            "checks": [
                "vtable",
                "probe_caps",
                "create_and_load",
                "describe_and_json",
                "slot_lifecycle",
                "prefill_decode_verify"
            ]
        });
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }

    Ok(format!(
        "abi v{LMF_ABI_VERSION_MAJOR}.{LMF_ABI_VERSION_MINOR}: ok \
         (core={core_spec}, backend={}, model={}, vocab={}, slots={})",
        meta.backend_name(),
        meta.model_id(),
        meta.model.vocab_size,
        meta.model.max_batch_slots
    ))
}
