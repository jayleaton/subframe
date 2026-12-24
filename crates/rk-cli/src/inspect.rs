//! `rk capabilities` and `rk inspect` subcommands.

use crate::{next_arg, open_loaded_core, parse_u32};
use rk_weights::WeightStore;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn cmd_capabilities(args: &[String]) -> Result<String, String> {
    let mut core_spec = "mock".to_string();
    let mut model_dir = "mock/weights".to_string();
    let mut device = 0u32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--core" => core_spec = next_arg(args, &mut i, "--core")?.to_string(),
            "--model" => model_dir = next_arg(args, &mut i, "--model")?.to_string(),
            "--device" => device = parse_u32(next_arg(args, &mut i, "--device")?, "--device")?,
            "--help" | "-h" => {
                return Err(
                    "usage: rk capabilities [--core <path|mock>] [--model <dir>] [--device <idx>]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown `rk capabilities` option `{other}`")),
        }
        i += 1;
    }

    let (_lib, core) = open_loaded_core(&core_spec, &model_dir, device, 0, 0)?;
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    let core_caps: Value =
        serde_json::from_str(&meta.capabilities_json).unwrap_or_else(|_| json!({}));

    let doc = json!({
        "abi_version": format!("{}.{}", meta.model.abi_version >> 16, meta.model.abi_version & 0xffff),
        "backend": meta.backend_name(),
        "model_id": meta.model_id(),
        "core_capabilities_json": meta.capabilities_json,
        "core_capabilities": core_caps,
        "isa": {
            "backend_kind": meta.isa.backend_kind,
            "arch_id": meta.isa.arch_id,
            "arch_variant": meta.isa.arch_variant,
            "wave_size": meta.isa.wave_size,
            "feature_flags": meta.isa.feature_flags,
        },
        "device": {
            "device_index": meta.device.device_index,
            "device_name": meta.device_name(),
            "sm_or_cu_count": meta.device.sm_or_cu_count,
            "os_major": meta.device.os_major,
            "os_minor": meta.device.os_minor,
            "vram_bytes": meta.device.vram_bytes,
            "uma_carveout_bytes": meta.device.uma_carveout_bytes,
            "l2_bytes": meta.device.l2_bytes,
            "mem_bw_gbps_x10": meta.device.mem_bw_gbps_x10,
            "runtime_flags": meta.device.runtime_flags,
        },
        "model": {
            "execution_kind": meta.model.execution_kind,
            "weight_format": meta.model.weight_format,
            "physical_layers": meta.model.physical_layers,
            "execution_steps": meta.model.execution_steps,
            "vocab_size": meta.model.vocab_size,
            "max_seq_len": meta.model.max_seq_len,
            "kv_page_tokens": meta.model.kv_page_tokens,
            "max_batch_slots": meta.model.max_batch_slots,
            "max_draft_width": meta.model.max_draft_width,
            "state_flags": meta.model.state_flags,
            "core_cap_flags": meta.model.core_cap_flags,
        }
    });
    serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
}

pub(crate) fn cmd_inspect(args: &[String]) -> Result<String, String> {
    let mut path: Option<String> = None;
    let mut show_tensors = false;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tensors" => show_tensors = true,
            "--json" => json_out = true,
            "--help" | "-h" => {
                return Err(
                    "usage: rk inspect <model-dir|file.safetensors> [--tensors] [--json]"
                        .to_string(),
                );
            }
            arg if arg.starts_with('-') => {
                return Err(format!("unknown `rk inspect` option `{arg}`"));
            }
            pos => {
                if path.is_some() {
                    return Err(format!("unexpected extra argument `{pos}`"));
                }
                path = Some(pos.to_string());
            }
        }
        i += 1;
    }
    let path = path.ok_or_else(|| "missing path for `rk inspect <path>`".to_string())?;
    let store = WeightStore::open(Path::new(&path)).map_err(|e| e.to_string())?;
    let summary = store.summary();

    if json_out {
        let mut doc = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
        if show_tensors {
            let tensors =
                serde_json::to_value(store.tensor_summaries()).map_err(|e| e.to_string())?;
            if let Some(obj) = doc.as_object_mut() {
                obj.insert("tensors".to_string(), tensors);
            }
        }
        return serde_json::to_string_pretty(&doc).map_err(|e| e.to_string());
    }

    let mut lines = vec![format!(
        "inspect path={path} format={} shards={} tensors={} total_bytes={}",
        summary.format, summary.shard_count, summary.tensor_count, summary.total_bytes
    )];
    for (dtype, count) in &summary.dtypes {
        lines.push(format!("  dtype={dtype} tensors={count}"));
    }
    if let Some(cfg) = store.config() {
        let model_type = cfg.model_type.as_deref().unwrap_or("unknown");
        lines.push(format!(
            "  config.json: model_type={model_type} hidden_size={:?} layers={:?} vocab_size={:?}",
            cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size
        ));
    }
    if show_tensors {
        for info in store.tensor_summaries() {
            lines.push(format!(
                "  tensor {} dtype={} shape={:?} bytes={} shard={}",
                info.name, info.dtype, info.shape, info.byte_len, info.shard
            ));
        }
    }
    Ok(lines.join("\n"))
}
