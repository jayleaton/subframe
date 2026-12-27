//! `subframe capabilities` and `subframe inspect` subcommands.

use crate::manifest::Manifest;
use crate::{help, next_arg, open_loaded_core_with_launch, parse_u32};
use rk_abi::{
    decode_core_cap_flags, decode_dev_runtime_flags, decode_isa_feature_flags, decode_state_flags,
};
use rk_weights::WeightStore;
use serde_json::{Value, json};
use std::path::Path;

pub(crate) fn cmd_capabilities(args: &[String]) -> Result<String, String> {
    let mut manifest_path: Option<String> = None;
    let mut core_spec: Option<String> = None;
    let mut model_dir: Option<String> = None;
    let mut device: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--manifest" => manifest_path = Some(next_arg(args, &mut i, "--manifest")?.to_string()),
            "--core" => core_spec = Some(next_arg(args, &mut i, "--core")?.to_string()),
            "--model" => model_dir = Some(next_arg(args, &mut i, "--model")?.to_string()),
            "--device" => {
                device = Some(parse_u32(next_arg(args, &mut i, "--device")?, "--device")?);
            }
            "--json" => {}
            "--help" | "-h" => return Ok(help::capabilities_help()),
            other => return Err(format!("unknown `subframe capabilities` option `{other}`")),
        }
        i += 1;
    }

    let manifest_opt = Manifest::discover(manifest_path.as_deref())?;
    let manifest = manifest_opt.as_ref().map(|(_, m)| m);
    let core_spec = core_spec
        .or_else(|| manifest.and_then(|m| m.core_library.clone()))
        .unwrap_or_else(|| "mock".to_string());
    let model_dir = model_dir
        .or_else(|| manifest.and_then(|m| m.model.clone()))
        .unwrap_or_else(|| "mock/weights".to_string());
    let device = device
        .or_else(|| manifest.and_then(|m| m.device))
        .unwrap_or(0);

    let launch = Manifest::resolve_launch_config(manifest, model_dir, device, 0, 0)?;
    let (_lib, core) = open_loaded_core_with_launch(&core_spec, &launch)?;
    let meta = core.snapshot_metadata().map_err(|e| e.to_string())?;
    let doc = capabilities_json_value(&meta);
    serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
}

pub(crate) fn capabilities_json_value(meta: &rk_abi::CoreMetadata) -> Value {
    let core_caps: Value =
        serde_json::from_str(&meta.capabilities_json).unwrap_or_else(|_| json!({}));

    json!({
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
            "feature_flag_names": decode_isa_feature_flags(meta.isa.feature_flags),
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
            "runtime_flag_names": decode_dev_runtime_flags(meta.device.runtime_flags),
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
            "state_flag_names": decode_state_flags(meta.model.state_flags),
            "core_cap_flags": meta.model.core_cap_flags,
            "core_cap_flag_names": decode_core_cap_flags(meta.model.core_cap_flags),
            "weights_bytes": meta.model.weights_bytes,
            "kv_pool_bytes": meta.model.kv_pool_bytes,
            "recurrent_pool_bytes": meta.model.recurrent_pool_bytes,
            "scratch_arena_bytes": meta.model.scratch_arena_bytes,
        }
    })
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
            "--help" | "-h" => return Ok(help::inspect_help()),
            arg if arg.starts_with('-') => {
                return Err(format!("unknown `subframe inspect` option `{arg}`"));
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
    let path = path.ok_or_else(|| "missing path for `subframe inspect <path>`".to_string())?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use rk_abi::{
        CoreCreateConfig, CoreHandle, CoreLibrary, SF_OK, SfDeviceCaps, SfIsaCaps, SfStatus,
        WeightLoadConfig,
    };
    use std::sync::Arc;

    #[test]
    fn unknown_backend_kind_remains_inspectable_in_capabilities_and_check_abi() {
        unsafe extern "C" fn probe_custom_backend(
            dev_idx: u32,
            out_isa: *mut SfIsaCaps,
            out_dev: *mut SfDeviceCaps,
        ) -> SfStatus {
            let st =
                unsafe { rk_mock_core::vtable().probe_caps.unwrap()(dev_idx, out_isa, out_dev) };
            if st == SF_OK && !out_isa.is_null() {
                unsafe {
                    (*out_isa).backend_kind = 99;
                }
            }
            st
        }

        let mut vt = *rk_mock_core::vtable();
        vt.probe_caps = Some(probe_custom_backend);
        let lib =
            unsafe { CoreLibrary::from_static(Box::leak(Box::new(vt))) }.expect("valid vtable");

        let mut handle = CoreHandle::create(
            Arc::clone(&lib),
            &CoreCreateConfig {
                max_batch_slots: 4,
                max_seq_len: 128,
                ..Default::default()
            },
        )
        .expect("create");
        handle
            .load_weights(&WeightLoadConfig {
                model_dir: "mock/weights".to_string(),
                ..Default::default()
            })
            .expect("load_weights");
        let meta = handle.snapshot_metadata().expect("metadata");
        let caps = capabilities_json_value(&meta);
        assert_eq!(caps["backend"], "unknown");
        assert_eq!(caps["isa"]["backend_kind"], 99);

        let report_json = crate::check_abi::verify_core_library(
            lib,
            "custom_backend",
            "mock/weights".to_string(),
            0,
            true,
        )
        .expect("check-abi accepts unknown backend_kind");
        let report: Value = serde_json::from_str(&report_json).expect("json");
        assert_eq!(report["status"], "ok");
        assert_eq!(report["backend"], "unknown");
    }

    #[test]
    fn capabilities_accepts_json_noop_flag() {
        let args: Vec<String> = ["--core", "mock", "--json"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let out = cmd_capabilities(&args).expect("capabilities accepts --json");
        let doc: Value = serde_json::from_str(&out).expect("valid capabilities JSON");
        assert_eq!(doc["backend"], "cpu_mock");
    }
}
