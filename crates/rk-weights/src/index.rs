//! Multi-shard `model.safetensors.index.json` + single-file `WeightStore` and inspection summaries.

use crate::safetensors::{SafetensorsShard, dtype_name};
use crate::{TensorDesc, WeightError, WeightFormat};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Optional model metadata parsed from `config.json` (including nested `text_config` on VLMs).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model_type: Option<String>,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub vocab_size: Option<u64>,
    pub hidden_size: Option<u64>,
    pub num_hidden_layers: Option<u64>,
    pub max_position_embeddings: Option<u64>,
}

#[derive(Deserialize, Default)]
struct RawTextConfig {
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    vocab_size: Option<u64>,
    hidden_size: Option<u64>,
    num_hidden_layers: Option<u64>,
    max_position_embeddings: Option<u64>,
}

#[derive(Deserialize)]
struct RawModelConfig {
    model_type: Option<String>,
    #[serde(default)]
    architectures: Vec<String>,
    vocab_size: Option<u64>,
    hidden_size: Option<u64>,
    num_hidden_layers: Option<u64>,
    max_position_embeddings: Option<u64>,
    text_config: Option<RawTextConfig>,
}

impl From<RawModelConfig> for ModelConfig {
    fn from(raw: RawModelConfig) -> Self {
        let tc = raw.text_config.unwrap_or_default();
        let architectures = if raw.architectures.is_empty() {
            tc.architectures
        } else {
            raw.architectures
        };
        Self {
            model_type: raw.model_type.or(tc.model_type),
            architectures,
            vocab_size: raw.vocab_size.or(tc.vocab_size),
            hidden_size: raw.hidden_size.or(tc.hidden_size),
            num_hidden_layers: raw.num_hidden_layers.or(tc.num_hidden_layers),
            max_position_embeddings: raw.max_position_embeddings.or(tc.max_position_embeddings),
        }
    }
}

#[derive(Deserialize)]
struct RawShardIndex {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

/// Serializable tensor summary entry emitted by `subframe inspect`.
#[derive(Debug, Clone, Serialize)]
pub struct TensorSummary {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub byte_len: u64,
    pub shard: String,
}

/// Serializable inspection summary of a weight directory or shard.
#[derive(Debug, Clone, Serialize)]
pub struct WeightSummary {
    pub path: String,
    pub format: String,
    pub shard_count: usize,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub dtypes: BTreeMap<String, usize>,
    pub config: Option<ModelConfig>,
}

/// Zero-copy multi-shard or single-file safetensors weight store.
#[derive(Debug)]
pub struct WeightStore {
    root: PathBuf,
    format: WeightFormat,
    shards: Vec<SafetensorsShard>,
    tensor_to_shard: BTreeMap<String, usize>,
    index_metadata: BTreeMap<String, serde_json::Value>,
    config: Option<ModelConfig>,
}

impl WeightStore {
    /// Open either a single `.safetensors` file or a model directory containing
    /// `model.safetensors.index.json` or `model.safetensors`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let path = path.as_ref();
        if path.is_file() {
            let shard = SafetensorsShard::open(path)?;
            let mut tensor_to_shard = BTreeMap::new();
            for name in shard.tensors().keys() {
                tensor_to_shard.insert(name.clone(), 0);
            }
            return Ok(Self {
                root: path.to_path_buf(),
                format: WeightFormat::Safetensors,
                shards: vec![shard],
                tensor_to_shard,
                index_metadata: BTreeMap::new(),
                config: None,
            });
        }
        if !path.is_dir() {
            return Err(WeightError::MissingManifest(format!(
                "{} does not exist",
                path.display()
            )));
        }

        let config_path = path.join("config.json");
        let config = if config_path.is_file() {
            let text = fs::read_to_string(&config_path)?;
            Some(ModelConfig::from(serde_json::from_str::<RawModelConfig>(
                &text,
            )?))
        } else {
            None
        };

        if let Some(index_path) = discover_index_manifest(path)? {
            return Self::open_indexed(path, &index_path, config);
        }

        let single_path = path.join("model.safetensors");
        if single_path.is_file() {
            return Self::open_shards(path, vec![single_path], config);
        }

        let loose_shards = discover_safetensors_files(path)?;
        if !loose_shards.is_empty() {
            return Self::open_shards(path, loose_shards, config);
        }

        Err(WeightError::MissingManifest(format!(
            "no model.safetensors.index.json, consolidated.safetensors.index.json, *.safetensors.index.json, or *.safetensors in {}",
            path.display()
        )))
    }

    fn open_shards(
        root: &Path,
        shard_paths: Vec<PathBuf>,
        config: Option<ModelConfig>,
    ) -> Result<Self, WeightError> {
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_to_shard = BTreeMap::new();
        for (idx, shard_path) in shard_paths.into_iter().enumerate() {
            let shard = SafetensorsShard::open(&shard_path)?;
            for name in shard.tensors().keys() {
                if tensor_to_shard.insert(name.clone(), idx).is_some() {
                    return Err(WeightError::InvalidHeader(format!(
                        "duplicate tensor `{name}` across safetensors shards in {}",
                        root.display()
                    )));
                }
            }
            shards.push(shard);
        }
        Ok(Self {
            root: root.to_path_buf(),
            format: WeightFormat::Safetensors,
            shards,
            tensor_to_shard,
            index_metadata: BTreeMap::new(),
            config,
        })
    }

    fn open_indexed(
        dir: &Path,
        index_path: &Path,
        config: Option<ModelConfig>,
    ) -> Result<Self, WeightError> {
        let raw_text = fs::read_to_string(index_path)?;
        let raw: RawShardIndex = serde_json::from_str(&raw_text)?;
        if raw.weight_map.is_empty() {
            return Err(WeightError::InvalidHeader(
                "model.safetensors.index.json has empty weight_map".to_string(),
            ));
        }

        let mut shard_ids: HashMap<String, usize> = HashMap::new();
        let mut shards: Vec<SafetensorsShard> = Vec::new();
        let mut tensor_to_shard: BTreeMap<String, usize> = BTreeMap::new();

        for (tensor_name, shard_rel) in &raw.weight_map {
            validate_relative_shard_path(shard_rel)?;
            let shard_idx = if let Some(&idx) = shard_ids.get(shard_rel) {
                idx
            } else {
                let shard = SafetensorsShard::open(dir.join(shard_rel))?;
                let idx = shards.len();
                shards.push(shard);
                shard_ids.insert(shard_rel.clone(), idx);
                idx
            };
            if shards[shard_idx].tensor_desc(tensor_name).is_none() {
                return Err(WeightError::InvalidHeader(format!(
                    "index maps tensor `{tensor_name}` to `{shard_rel}`, but shard lacks it"
                )));
            }
            tensor_to_shard.insert(tensor_name.clone(), shard_idx);
        }

        Ok(Self {
            root: dir.to_path_buf(),
            format: WeightFormat::Safetensors,
            shards,
            tensor_to_shard,
            index_metadata: raw.metadata,
            config,
        })
    }

    #[must_use]
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.tensor_to_shard.len()
    }

    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.tensor_to_shard
            .iter()
            .filter_map(|(name, &idx)| self.shards[idx].tensor_desc(name).map(|d| d.byte_len))
            .sum()
    }

    #[must_use]
    pub fn config(&self) -> Option<&ModelConfig> {
        self.config.as_ref()
    }

    #[must_use]
    pub fn index_metadata(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.index_metadata
    }

    #[must_use]
    pub fn tensor_desc(&self, name: &str) -> Option<&TensorDesc> {
        let &idx = self.tensor_to_shard.get(name)?;
        self.shards[idx].tensor_desc(name)
    }

    /// Zero-copy bytes slice for a named tensor across all mapped shards.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let &idx = self.tensor_to_shard.get(name)?;
        self.shards[idx].tensor_bytes(name)
    }

    /// Enumerate all indexed tensors with shard filenames.
    #[must_use]
    pub fn tensor_summaries(&self) -> Vec<TensorSummary> {
        self.tensor_to_shard
            .iter()
            .filter_map(|(name, &idx)| {
                let shard = &self.shards[idx];
                let desc = shard.tensor_desc(name)?;
                let shard_name = shard
                    .path()
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                Some(TensorSummary {
                    name: desc.name.clone(),
                    dtype: dtype_name(desc.dtype).to_string(),
                    shape: desc.shape.clone(),
                    byte_len: desc.byte_len,
                    shard: shard_name,
                })
            })
            .collect()
    }

    /// Aggregate inspection summary for CLI reporting.
    #[must_use]
    pub fn summary(&self) -> WeightSummary {
        let mut dtypes: BTreeMap<String, usize> = BTreeMap::new();
        for (name, &idx) in &self.tensor_to_shard {
            if let Some(desc) = self.shards[idx].tensor_desc(name) {
                *dtypes
                    .entry(dtype_name(desc.dtype).to_string())
                    .or_insert(0) += 1;
            }
        }
        WeightSummary {
            path: self.root.display().to_string(),
            format: format!("{:?}", self.format),
            shard_count: self.shard_count(),
            tensor_count: self.tensor_count(),
            total_bytes: self.total_bytes(),
            dtypes,
            config: self.config.clone(),
        }
    }
}

fn discover_index_manifest(dir: &Path) -> Result<Option<PathBuf>, WeightError> {
    for preferred in [
        "model.safetensors.index.json",
        "consolidated.safetensors.index.json",
    ] {
        let candidate = dir.join(preferred);
        if candidate.is_file() {
            return Ok(Some(candidate));
        }
    }
    let mut matches: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".safetensors.index.json"))
        {
            matches.push(path);
        }
    }
    matches.sort();
    Ok(matches.into_iter().next())
}

fn discover_safetensors_files(dir: &Path) -> Result<Vec<PathBuf>, WeightError> {
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file()
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.ends_with(".safetensors"))
        {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn validate_relative_shard_path(rel: &str) -> Result<(), WeightError> {
    if rel.is_empty() {
        return Err(WeightError::InvalidPath("empty shard filename".to_string()));
    }
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(WeightError::InvalidPath(format!(
            "absolute shard path not allowed: {rel}"
        )));
    }
    for comp in p.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(WeightError::InvalidPath(format!(
                "path traversal not allowed in shard path: {rel}"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::encode_safetensors;
    use rk_abi::SfDType;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("rk_weights_dir_{tag}_{nanos}"));
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn opens_multi_shard_index_and_reads_tensors_zero_copy() {
        let dir = temp_dir("multi");
        let s1_bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let s2_bytes = [9u8, 10, 11, 12];
        fs::write(
            dir.join("model-00001-of-00002.safetensors"),
            encode_safetensors(&[("embed.weight", "BF16", &[2, 2], &s1_bytes)], None),
        )
        .expect("write shard 1");
        fs::write(
            dir.join("model-00002-of-00002.safetensors"),
            encode_safetensors(&[("norm.weight", "F32", &[1], &s2_bytes)], None),
        )
        .expect("write shard 2");
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{
                "metadata": {"total_size": 12},
                "weight_map": {
                    "embed.weight": "model-00001-of-00002.safetensors",
                    "norm.weight": "model-00002-of-00002.safetensors"
                }
            }"#,
        )
        .expect("write index");
        fs::write(
            dir.join("config.json"),
            r#"{"model_type":"example","vocab_size":32768,"num_hidden_layers":4}"#,
        )
        .expect("write config");

        let store = WeightStore::open(&dir).expect("open store");
        assert_eq!(store.shard_count(), 2);
        assert_eq!(store.tensor_count(), 2);
        assert_eq!(store.total_bytes(), 12);
        assert_eq!(
            store.tensor_desc("embed.weight").map(|d| d.dtype),
            Some(SfDType::Bf16)
        );
        assert_eq!(
            store.tensor_bytes("embed.weight"),
            Some(s1_bytes.as_slice())
        );
        assert_eq!(store.tensor_bytes("norm.weight"), Some(s2_bytes.as_slice()));
        assert_eq!(store.config().and_then(|c| c.vocab_size), Some(32768));

        let summary = store.summary();
        assert_eq!(summary.dtypes.get("BF16"), Some(&1));
        assert_eq!(summary.dtypes.get("F32"), Some(&1));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rejects_path_traversal_in_weight_map() {
        let dir = temp_dir("traversal");
        fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"bad":"../escape.safetensors"}}"#,
        )
        .expect("write index");
        assert!(matches!(
            WeightStore::open(&dir),
            Err(WeightError::InvalidPath(_))
        ));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn discovers_consolidated_and_custom_manifests_and_nested_text_config() {
        // 1. consolidated.safetensors.index.json + nested text_config in config.json
        let dir1 = temp_dir("consolidated_idx");
        fs::write(
            dir1.join("consolidated-00001.safetensors"),
            encode_safetensors(&[("scales", "F8_E8M0", &[4], &[1, 2, 3, 4])], None),
        )
        .expect("write shard");
        fs::write(
            dir1.join("consolidated.safetensors.index.json"),
            r#"{"weight_map":{"scales":"consolidated-00001.safetensors"}}"#,
        )
        .expect("write consolidated index");
        fs::write(
            dir1.join("config.json"),
            r#"{
                "model_type": "vlm_wrapper",
                "architectures": ["ExampleVlmForConditionalGeneration"],
                "text_config": {
                    "vocab_size": 128000,
                    "hidden_size": 4096,
                    "num_hidden_layers": 32,
                    "max_position_embeddings": 131072
                }
            }"#,
        )
        .expect("write nested config");

        let store1 = WeightStore::open(&dir1).expect("open consolidated index");
        assert_eq!(store1.tensor_count(), 1);
        assert_eq!(
            store1.tensor_desc("scales").map(|d| d.dtype),
            Some(SfDType::Fp8E8M0)
        );
        let cfg = store1.config().expect("nested config");
        assert_eq!(cfg.vocab_size, Some(128000));
        assert_eq!(cfg.hidden_size, Some(4096));
        assert_eq!(cfg.num_hidden_layers, Some(32));
        assert_eq!(cfg.max_position_embeddings, Some(131072));
        assert_eq!(store1.summary().dtypes.get("F8_E8M0"), Some(&1));

        // 2. Fallback discovery of single consolidated.safetensors without index json
        let dir2 = temp_dir("single_custom");
        fs::write(
            dir2.join("consolidated.safetensors"),
            encode_safetensors(&[("qweight", "U8", &[4], &[0, 1, 2, 3])], None),
        )
        .expect("write consolidated.safetensors");
        let store2 = WeightStore::open(&dir2).expect("open fallback safetensors");
        assert_eq!(store2.shard_count(), 1);
        assert_eq!(
            store2.tensor_desc("qweight").map(|d| d.dtype),
            Some(SfDType::Uint8)
        );
        assert_eq!(store2.summary().dtypes.get("U8"), Some(&1));

        let _ = fs::remove_dir_all(dir1);
        let _ = fs::remove_dir_all(dir2);
    }
}
