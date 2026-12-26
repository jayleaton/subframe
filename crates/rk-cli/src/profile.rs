//! Zero-dependency hardware profile loader for `hardware/*.toml`.
//!
//! Parses explicit hardware budgets and optional scheduler/serve defaults without introducing
//! environment variables or external crate dependencies.

use rk_abi::SfDeviceCaps;
use rk_kv::KvBudget;
use rk_scheduler::{DEFAULT_PREFILL_CHUNK_COLD, DEFAULT_PREFILL_CHUNK_MIXED, SpecMode};
use std::fs;
use std::path::Path;

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Parsed subset of a `hardware/*.toml` profile relevant to `subframe serve`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct HardwareProfile {
    pub sku: Option<String>,
    pub memory_gib: Option<f64>,
    pub unified: Option<bool>,
    pub floor_gib: Option<f64>,
    pub nvme_capacity_gib: Option<f64>,
    pub ram_cache_gib: Option<f64>,
    pub max_batch_size: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub prefill_chunk_cold: Option<usize>,
    pub prefill_chunk_mixed: Option<usize>,
    pub spec_mode: Option<SpecMode>,
    pub drafter: Option<String>,
}

impl HardwareProfile {
    /// Load and parse a hardware profile TOML file from disk.
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("failed to read hardware profile `{}`: {e}", path.display()))?;
        Self::parse(&text)
            .map_err(|e| format!("invalid hardware profile `{}`: {e}", path.display()))
    }

    /// Parse hardware profile TOML text.
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut prof = Self::default();
        let mut section = String::new();

        for (idx, raw_line) in text.lines().enumerate() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                continue;
            };
            let key = raw_key.trim();
            let val = raw_val.trim();
            if val.starts_with('{') || val.starts_with('[') {
                // Skip inline tables/arrays (e.g. `[comm].multi_card_env`).
                continue;
            }

            let line_no = idx + 1;
            match (section.as_str(), key) {
                ("chip", "sku") => prof.sku = Some(parse_string(val, line_no)?),
                ("chip", "memory_gib") => prof.memory_gib = Some(parse_f64(val, line_no)?),
                ("chip", "unified") => prof.unified = Some(parse_bool(val, line_no)?),
                ("memory", "floor_gib") => prof.floor_gib = Some(parse_f64(val, line_no)?),
                ("nvme", "capacity_gib") => prof.nvme_capacity_gib = Some(parse_f64(val, line_no)?),
                ("nvme", "ram_cache_gib") => prof.ram_cache_gib = Some(parse_f64(val, line_no)?),
                ("scheduler" | "serve", "max_batch_size") => {
                    prof.max_batch_size = Some(parse_usize(val, line_no)?);
                }
                ("scheduler" | "serve", "max_context_tokens") => {
                    prof.max_context_tokens = Some(parse_usize(val, line_no)?);
                }
                ("scheduler" | "serve", "prefill_chunk_cold") => {
                    prof.prefill_chunk_cold = Some(parse_usize(val, line_no)?);
                }
                ("scheduler" | "serve", "prefill_chunk_mixed") => {
                    prof.prefill_chunk_mixed = Some(parse_usize(val, line_no)?);
                }
                ("scheduler" | "serve", "spec_mode") => {
                    let s = parse_string(val, line_no)?;
                    prof.spec_mode =
                        Some(SpecMode::parse(&s).map_err(|e| format!("line {line_no}: {e}"))?);
                }
                ("scheduler" | "serve", "drafter") => {
                    prof.drafter = Some(parse_string(val, line_no)?);
                }
                _ => {}
            }
        }
        Ok(prof)
    }

    /// Derive a `KvBudget` by combining runtime probed device caps with profile budgets.
    #[must_use]
    pub(crate) fn kv_budget(&self, dev: &SfDeviceCaps) -> KvBudget {
        let mut device_bytes = dev.vram_bytes;
        if let Some(mem_gib) = self.memory_gib {
            let floor = self.floor_gib.unwrap_or(0.0).max(0.0);
            let usable = gib_to_bytes((mem_gib - floor).max(0.0));
            device_bytes = if dev.vram_bytes > 0 {
                dev.vram_bytes.min(usable)
            } else {
                usable
            };
        }
        let host_ram_bytes = self
            .ram_cache_gib
            .map(gib_to_bytes)
            .unwrap_or(dev.uma_carveout_bytes);
        let nvme_bytes = self.nvme_capacity_gib.map_or(0, gib_to_bytes);
        KvBudget {
            device_bytes,
            host_ram_bytes,
            nvme_bytes,
        }
    }

    #[must_use]
    pub(crate) fn prefill_chunk_cold(&self) -> usize {
        self.prefill_chunk_cold
            .unwrap_or(DEFAULT_PREFILL_CHUNK_COLD)
            .max(1)
    }

    #[must_use]
    pub(crate) fn prefill_chunk_mixed(&self) -> usize {
        self.prefill_chunk_mixed
            .unwrap_or(DEFAULT_PREFILL_CHUNK_MIXED)
            .max(1)
    }
}

fn gib_to_bytes(gib: f64) -> u64 {
    if !gib.is_finite() || gib <= 0.0 {
        return 0;
    }
    let bytes = gib * GIB_F64;
    if bytes >= u64::MAX as f64 {
        u64::MAX
    } else {
        bytes as u64
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn parse_string(val: &str, line_no: usize) -> Result<String, String> {
    if val.len() >= 2 && val.starts_with('"') && val.ends_with('"') {
        Ok(val[1..val.len() - 1].to_string())
    } else {
        Err(format!(
            "line {line_no}: expected quoted string, got `{val}`"
        ))
    }
}

fn parse_f64(val: &str, line_no: usize) -> Result<f64, String> {
    val.replace('_', "")
        .parse::<f64>()
        .map_err(|_| format!("line {line_no}: invalid float `{val}`"))
}

fn parse_usize(val: &str, line_no: usize) -> Result<usize, String> {
    val.replace('_', "")
        .parse::<usize>()
        .map_err(|_| format!("line {line_no}: invalid integer `{val}`"))
}

fn parse_bool(val: &str, line_no: usize) -> Result<bool, String> {
    match val {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("line {line_no}: invalid bool `{other}`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn repo_hardware_path(file: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join("hardware")
            .join(file)
    }

    #[test]
    fn parses_all_shipped_hardware_profiles() {
        let gb10 = HardwareProfile::load(&repo_hardware_path("gb10.toml")).unwrap();
        assert_eq!(gb10.sku.as_deref(), Some("NVIDIA DGX Spark (GB10)"));
        assert_eq!(gb10.memory_gib, Some(128.0));
        assert_eq!(gb10.unified, Some(true));
        assert_eq!(gb10.floor_gib, Some(4.0));
        assert_eq!(gb10.ram_cache_gib, Some(16.0));
        assert_eq!(gb10.nvme_capacity_gib, Some(128.0));

        let rtx = HardwareProfile::load(&repo_hardware_path("rtx6000.toml")).unwrap();
        assert_eq!(rtx.memory_gib, Some(96.0));
        assert_eq!(rtx.unified, Some(false));
        assert_eq!(rtx.ram_cache_gib, Some(32.0));

        let r9700 = HardwareProfile::load(&repo_hardware_path("r9700.toml")).unwrap();
        assert_eq!(r9700.memory_gib, Some(32.0));
        assert_eq!(r9700.floor_gib, Some(2.0));
        assert_eq!(r9700.nvme_capacity_gib, None);

        let m5 = HardwareProfile::load(&repo_hardware_path("apple_m5.toml")).unwrap();
        assert_eq!(m5.unified, Some(true));
        assert_eq!(m5.floor_gib, Some(4.0));
    }

    #[test]
    fn kv_budget_caps_device_vram_and_applies_ram_nvme_budgets() {
        let prof = HardwareProfile::parse(
            r#"
            [chip]
            memory_gib = 128
            unified = true
            [memory]
            floor_gib = 4.0
            [nvme]
            capacity_gib = 64
            ram_cache_gib = 16
            [scheduler]
            max_batch_size = 8
            spec_mode = "mtp"
            drafter = "none"
            "#,
        )
        .unwrap();
        assert_eq!(prof.max_batch_size, Some(8));
        assert_eq!(prof.spec_mode, Some(SpecMode::Mtp));
        assert_eq!(prof.drafter.as_deref(), Some("none"));

        let small_dev = SfDeviceCaps {
            vram_bytes: 512 << 20,
            uma_carveout_bytes: 512 << 20,
            ..Default::default()
        };
        let b = prof.kv_budget(&small_dev);
        assert_eq!(b.device_bytes, 512 << 20);
        assert_eq!(b.host_ram_bytes, 16u64 << 30);
        assert_eq!(b.nvme_bytes, 64u64 << 30);
    }
}
