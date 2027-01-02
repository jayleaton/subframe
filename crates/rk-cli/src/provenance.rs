//! Cryptographic artifact provenance and SHA-256 digest helpers for `kl-eval` and `bench-decode`.

use rk_abi::{
    CoreMetadata, SF_CORE_CREATE_FLAG_DETERMINISTIC, SF_STEP_FLAG_ALL_ROW_LOGITS,
    SF_STEP_FLAG_CAPTURE_PHASE, SF_STEP_FLAG_DETERMINISTIC, SF_STEP_FLAG_PREFILL_NO_LOGITS,
    SF_STEP_FLAG_RETURN_TOPK, SF_STEP_FLAG_USE_MTP, TopologyConfig,
};
use rk_server::weight_format_name;
use rk_telemetry::{Sha256, TokenHashDigest};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

static CLI_BUILD_SHA256: OnceLock<String> = OnceLock::new();

pub(crate) const RELEASE_MIN_SCORED_POSITIONS: usize = 256;
pub(crate) const ELIGIBILITY_RELEASE: &str = "RELEASE_ELIGIBLE";
pub(crate) const ELIGIBILITY_SELF_ONLY: &str = "SELF_CONSISTENCY_ONLY";
pub(crate) const BENCHMARK_KIND_MICRO: &str = "in_process_microbenchmark";

pub(crate) fn sha256_bytes_hex(bytes: &[u8]) -> String {
    TokenHashDigest(Sha256::digest(bytes)).hex64()
}

pub(crate) fn sha256_tokens_hex(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for &id in ids {
        h.update(&id.to_le_bytes());
    }
    TokenHashDigest(h.finalize_clone()).hex64()
}

pub(crate) fn sha256_file_hex(path: &Path) -> Result<String, String> {
    let mut file = File::open(path)
        .map_err(|e| format!("failed to open `{}` for SHA-256: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("failed to read `{}` for SHA-256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(TokenHashDigest(h.finalize_clone()).hex64())
}

pub(crate) fn strip_sha256_prefix(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix("sha256:")
        .or_else(|| t.strip_prefix("SHA256:"))
        .unwrap_or(t)
}

pub(crate) fn is_valid_sha256_hex(s: &str) -> bool {
    let h = strip_sha256_prefix(s);
    h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn cli_build_sha256() -> String {
    CLI_BUILD_SHA256
        .get_or_init(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| sha256_file_hex(&p).ok())
                .unwrap_or_else(|| sha256_bytes_hex(env!("CARGO_PKG_VERSION").as_bytes()))
        })
        .clone()
}

pub(crate) fn core_build_sha256(core_spec: &str) -> Result<String, String> {
    if core_spec == "mock" {
        let tag = format!("builtin:cpu_mock:{}", cli_build_sha256());
        return Ok(sha256_bytes_hex(tag.as_bytes()));
    }
    sha256_file_hex(Path::new(core_spec))
}

pub(crate) fn decode_create_flags(flags: u32) -> Vec<String> {
    let mut out = Vec::new();
    if (flags & SF_CORE_CREATE_FLAG_DETERMINISTIC) != 0 {
        out.push("SF_CORE_CREATE_FLAG_DETERMINISTIC".to_string());
    }
    out
}

pub(crate) fn decode_step_flags(flags: u32) -> Vec<String> {
    let mut out = Vec::new();
    for (bit, name) in [
        (SF_STEP_FLAG_DETERMINISTIC, "SF_STEP_FLAG_DETERMINISTIC"),
        (SF_STEP_FLAG_USE_MTP, "SF_STEP_FLAG_USE_MTP"),
        (SF_STEP_FLAG_RETURN_TOPK, "SF_STEP_FLAG_RETURN_TOPK"),
        (SF_STEP_FLAG_CAPTURE_PHASE, "SF_STEP_FLAG_CAPTURE_PHASE"),
        (SF_STEP_FLAG_ALL_ROW_LOGITS, "SF_STEP_FLAG_ALL_ROW_LOGITS"),
        (
            SF_STEP_FLAG_PREFILL_NO_LOGITS,
            "SF_STEP_FLAG_PREFILL_NO_LOGITS",
        ),
    ] {
        if (flags & bit) != 0 {
            out.push(name.to_string());
        }
    }
    out
}

fn hash_safetensors_header(path: &Path, hasher: &mut Sha256) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    hasher.update(&meta.len().to_le_bytes());
    let mut len_buf = [0u8; 8];
    if f.read_exact(&mut len_buf).is_err() {
        return false;
    }
    hasher.update(&len_buf);
    let mut remaining = u64::from_le_bytes(len_buf).min(16 * 1024 * 1024) as usize;
    let mut buf = [0u8; 16_384];
    while remaining > 0 {
        let take = remaining.min(buf.len());
        match f.read(&mut buf[..take]) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                remaining -= n;
            }
        }
    }
    true
}

pub(crate) fn weights_digest(model_dir: &str) -> Option<String> {
    let trimmed = model_dir.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("mock")
        || trimmed.eq_ignore_ascii_case("mock/weights")
    {
        return Some(sha256_bytes_hex(b"mock/weights"));
    }
    let path = Path::new(trimmed);
    if !path.exists() {
        return None;
    }
    let mut h = Sha256::new();
    let mut hashed_any = false;
    if path.is_file() {
        if path.extension().is_some_and(|e| e == "safetensors") {
            hashed_any = hash_safetensors_header(path, &mut h);
        } else if let Ok(hex) = sha256_file_hex(path) {
            h.update(hex.as_bytes());
            hashed_any = true;
        }
    } else if path.is_dir() {
        for name in [
            "config.json",
            "model.safetensors.index.json",
            "generation_config.json",
        ] {
            let p = path.join(name);
            if p.is_file()
                && let Ok(bytes) = fs::read(&p)
            {
                h.update(name.as_bytes());
                h.update(&[0]);
                h.update(&bytes);
                hashed_any = true;
            }
        }
        if let Ok(entries) = fs::read_dir(path) {
            let mut shards: Vec<(String, std::path::PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().into_owned();
                    (p.is_file() && name.ends_with(".safetensors")).then_some((name, p))
                })
                .collect();
            shards.sort_by(|a, b| a.0.cmp(&b.0));
            for (name, p) in shards {
                h.update(name.as_bytes());
                h.update(&[0]);
                if hash_safetensors_header(&p, &mut h) {
                    hashed_any = true;
                }
            }
        }
    }
    hashed_any.then(|| TokenHashDigest(h.finalize_clone()).hex64())
}

pub(crate) fn tokenizer_and_template_digests(
    model_dir: &str,
    tokenizer_opt: Option<&str>,
) -> (Option<String>, Option<String>) {
    let base = tokenizer_opt
        .map(Path::new)
        .unwrap_or_else(|| Path::new(model_dir));
    let (tok_file, tok_cfg, jinja_file) = if base.is_file() {
        let parent = base.parent().unwrap_or_else(|| Path::new("."));
        (
            base.to_path_buf(),
            parent.join("tokenizer_config.json"),
            parent.join("chat_template.jinja"),
        )
    } else {
        (
            base.join("tokenizer.json"),
            base.join("tokenizer_config.json"),
            base.join("chat_template.jinja"),
        )
    };

    let mut tok_h = Sha256::new();
    let mut tok_any = false;
    for (label, p) in [
        ("tokenizer.json", &tok_file),
        ("tokenizer_config.json", &tok_cfg),
    ] {
        if p.is_file()
            && let Ok(bytes) = fs::read(p)
        {
            tok_h.update(label.as_bytes());
            tok_h.update(&[0]);
            tok_h.update(&bytes);
            tok_any = true;
        }
    }
    let tok_digest = tok_any.then(|| TokenHashDigest(tok_h.finalize_clone()).hex64());

    let tpl_digest = if jinja_file.is_file() {
        sha256_file_hex(&jinja_file).ok()
    } else if tok_cfg.is_file() {
        fs::read_to_string(&tok_cfg)
            .ok()
            .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            .and_then(|v| {
                v.get("chat_template")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .map(|tpl| sha256_bytes_hex(tpl.as_bytes()))
    } else {
        None
    };

    (tok_digest, tpl_digest)
}

#[derive(Debug, Clone)]
pub(crate) struct ArtifactProvenance {
    pub(crate) core_build_sha256: String,
    pub(crate) cli_build_sha256: String,
    pub(crate) weights_sha256: Option<String>,
    pub(crate) tokenizer_sha256: Option<String>,
    pub(crate) template_sha256: Option<String>,
    pub(crate) aux_sha256: Option<String>,
    pub(crate) config_digest: String,
    pub(crate) flags_digest: String,
    pub(crate) artifact_join_key: String,
    pub(crate) backend: String,
    pub(crate) model_id: String,
    pub(crate) backend_identity: String,
    pub(crate) weight_format: String,
    pub(crate) create_flags: Vec<String>,
    pub(crate) hardware: Value,
}

impl ArtifactProvenance {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_loaded_core(
        core_spec: &str,
        model_dir: &str,
        tokenizer_opt: Option<&str>,
        aux_dir: Option<&str>,
        core_options_json: Option<&str>,
        create_flags: u32,
        deterministic: bool,
        topology: &TopologyConfig,
        meta: &CoreMetadata,
    ) -> Result<Self, String> {
        let core_build = core_build_sha256(core_spec)?;
        let cli_build = cli_build_sha256();
        let weights_sha = weights_digest(model_dir);
        let (tok_sha, tpl_sha) = tokenizer_and_template_digests(model_dir, tokenizer_opt);
        let aux_sha = aux_dir.and_then(weights_digest);
        let wf = weight_format_name(meta.model.weight_format).to_string();

        let cfg_payload = json!({
            "core_options_json": core_options_json.unwrap_or(""),
            "weight_format": wf,
            "vocab_size": meta.model.vocab_size,
            "max_draft_width": meta.model.max_draft_width,
            "tp_size": topology.tp_size,
            "pp_size": topology.pp_size,
            "ep_size": topology.ep_size,
            "world_size": topology.world_size,
            "comm_transport": topology.comm_transport_name(),
        });
        let config_digest = sha256_bytes_hex(cfg_payload.to_string().as_bytes());

        let flags_payload = json!({
            "create_flags": create_flags,
            "deterministic": deterministic,
            "core_options_json": core_options_json.unwrap_or(""),
            "tp_size": topology.tp_size,
            "pp_size": topology.pp_size,
            "ep_size": topology.ep_size,
        });
        let flags_digest = sha256_bytes_hex(flags_payload.to_string().as_bytes());

        let join_payload = json!({
            "core_build_sha256": core_build,
            "weights_sha256": weights_sha,
            "tokenizer_sha256": tok_sha,
            "template_sha256": tpl_sha,
            "aux_sha256": aux_sha,
            "config_digest": config_digest,
            "flags_digest": flags_digest,
        });
        let artifact_join_key = sha256_bytes_hex(join_payload.to_string().as_bytes());

        let backend = meta.backend_name().to_string();
        let model_id = meta.model_id().to_string();
        let backend_identity = format!("{backend}:{model_id}:{}", &core_build[..16]);
        let hardware = json!({
            "device_index": meta.device.device_index,
            "device_name": meta.device_name(),
            "backend_kind": meta.isa.backend_kind,
            "arch_id": meta.isa.arch_id,
            "sm_or_cu_count": meta.device.sm_or_cu_count,
            "vram_bytes": meta.device.vram_bytes,
            "topology": {
                "tp_size": topology.tp_size,
                "pp_size": topology.pp_size,
                "ep_size": topology.ep_size,
                "world_size": topology.world_size,
                "comm_transport": topology.comm_transport_name(),
            },
        });

        Ok(Self {
            core_build_sha256: core_build,
            cli_build_sha256: cli_build,
            weights_sha256: weights_sha,
            tokenizer_sha256: tok_sha,
            template_sha256: tpl_sha,
            aux_sha256: aux_sha,
            config_digest,
            flags_digest,
            artifact_join_key,
            backend,
            model_id,
            backend_identity,
            weight_format: wf,
            create_flags: decode_create_flags(create_flags),
            hardware,
        })
    }

    pub(crate) fn to_json(&self) -> Value {
        json!({
            "backend": self.backend,
            "engine": self.backend,
            "model_id": self.model_id,
            "backend_identity": self.backend_identity,
            "build_sha256": self.core_build_sha256,
            "build_digest": self.core_build_sha256,
            "core_build_sha256": self.core_build_sha256,
            "cli_build_sha256": self.cli_build_sha256,
            "weights_sha256": self.weights_sha256,
            "weights_digest": self.weights_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizer_digest": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "template_digest": self.template_sha256,
            "aux_sha256": self.aux_sha256,
            "config_digest": self.config_digest,
            "flags_digest": self.flags_digest,
            "artifact_join_key": self.artifact_join_key,
            "weight_format": self.weight_format,
            "create_flags": self.create_flags,
            "hardware": self.hardware,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attach_microbenchmark_envelope(
    doc: &mut Value,
    prov: &ArtifactProvenance,
    regime_kind: &str,
    canonical_step_kind: &str,
    slots: usize,
    row_count: usize,
    verify_width: Option<usize>,
    mtp_enabled: bool,
) {
    if let Some(obj) = doc.as_object_mut() {
        obj.insert("benchmark_kind".into(), json!(BENCHMARK_KIND_MICRO));
        obj.insert(
            "served_comparison_note".into(),
            json!(
                "in-process microbenchmark only; use `subframe bench` (BetterBench) for served speed and head-to-head comparisons"
            ),
        );
        obj.insert("provenance".into(), prov.to_json());
        obj.insert(
            "traced_regime".into(),
            json!({
                "regime_kind": regime_kind,
                "canonical_step_kind": canonical_step_kind,
                "slots": slots,
                "row_count": row_count,
                "verify_width": verify_width,
                "mtp_enabled": mtp_enabled,
                "logits_capture": false,
            }),
        );
    }
}

pub(crate) fn trace_provenance_json(
    tr: &crate::kl_eval::TeacherForceTrace,
    is_ref: bool,
    allow_self_ref: bool,
) -> Value {
    let mut doc = json!({
        "source": tr.source,
        "backend": tr.backend,
        "engine": tr.backend,
        "model_id": tr.model_id,
        "vocab_size": tr.vocab_size,
        "build_sha256": tr.build_sha256,
        "build_digest": tr.build_sha256,
        "weights_sha256": tr.weights_sha256,
        "weights_digest": tr.weights_sha256,
        "tokenizer_sha256": tr.tokenizer_sha256,
        "tokenizer_digest": tr.tokenizer_sha256,
        "template_sha256": tr.template_sha256,
        "template_digest": tr.template_sha256,
        "config_digest": tr.config_digest,
        "flags_digest": tr.flags_digest,
        "server_instance_id": tr.server_instance_id,
        "endpoint_id": tr.server_instance_id,
        "backend_identity": tr.backend_identity,
        "weight_format": tr.weight_format,
        "hardware": tr.hardware,
        "flags": tr.flags,
    });
    if is_ref && let Some(obj) = doc.as_object_mut() {
        obj.insert("independent".into(), json!(!allow_self_ref));
    }
    doc
}
