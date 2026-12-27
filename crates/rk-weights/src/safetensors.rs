//! Zero-copy `mmap` single-shard safetensors header parser and bounds validator.

use crate::{TensorDesc, WeightError};
use memmap2::Mmap;
use rk_abi::SfDType;
use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

/// Safety ceiling on safetensors JSON header size (128 MiB).
pub const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Canonical string name for an `SfDType`.
#[must_use]
pub const fn dtype_name(dtype: SfDType) -> &'static str {
    match dtype {
        SfDType::F32 => "F32",
        SfDType::F16 => "F16",
        SfDType::Bf16 => "BF16",
        SfDType::Fp8E4M3 => "F8_E4M3",
        SfDType::Fp4E2M1 => "F4_E2M1",
        SfDType::Int8 => "I8",
        SfDType::Int4 => "I4",
        SfDType::Fp8E5M2 => "F8_E5M2",
        SfDType::Int32 => "I32",
        SfDType::Int64 => "I64",
        SfDType::F64 => "F64",
        SfDType::Bool => "BOOL",
        SfDType::Int16 => "I16",
        SfDType::Uint8 => "U8",
        SfDType::Uint16 => "U16",
        SfDType::Uint32 => "U32",
        SfDType::Uint64 => "U64",
        SfDType::Fp8E8M0 => "F8_E8M0",
    }
}

/// Map a safetensors dtype tag to `(SfDType, bit_width)`.
pub fn parse_safetensors_dtype(tag: &str) -> Result<(SfDType, u64), WeightError> {
    match tag {
        "F32" => Ok((SfDType::F32, 32)),
        "F16" => Ok((SfDType::F16, 16)),
        "BF16" => Ok((SfDType::Bf16, 16)),
        "F8_E4M3" | "FP8_E4M3" => Ok((SfDType::Fp8E4M3, 8)),
        "F8_E5M2" | "FP8_E5M2" => Ok((SfDType::Fp8E5M2, 8)),
        "F8_E8M0" | "FP8_E8M0" => Ok((SfDType::Fp8E8M0, 8)),
        "F4" | "FP4" | "F4_E2M1" => Ok((SfDType::Fp4E2M1, 4)),
        "I8" => Ok((SfDType::Int8, 8)),
        "U8" => Ok((SfDType::Uint8, 8)),
        "I16" => Ok((SfDType::Int16, 16)),
        "U16" => Ok((SfDType::Uint16, 16)),
        "I4" | "U4" => Ok((SfDType::Int4, 4)),
        "I32" => Ok((SfDType::Int32, 32)),
        "U32" => Ok((SfDType::Uint32, 32)),
        "I64" => Ok((SfDType::Int64, 64)),
        "U64" => Ok((SfDType::Uint64, 64)),
        "F64" => Ok((SfDType::F64, 64)),
        "BOOL" => Ok((SfDType::Bool, 8)),
        other => Err(WeightError::UnsupportedDtype(other.to_string())),
    }
}

/// Memory-mapped safetensors shard providing zero-copy access to validated tensors.
#[derive(Debug)]
pub struct SafetensorsShard {
    path: PathBuf,
    mmap: Mmap,
    data_start: usize,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, TensorDesc>,
}

impl SafetensorsShard {
    /// Memory-map and strictly validate a `.safetensors` shard.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        // SAFETY: The file is opened read-only for safetensors inspection/loading;
        // callers treat weight shards as immutable on disk while mapped.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(path_buf, mmap)
    }

    fn from_mmap(path: PathBuf, mmap: Mmap) -> Result<Self, WeightError> {
        let file_len = mmap.len() as u64;
        if file_len < 8 {
            return Err(WeightError::InvalidHeader(format!(
                "{}: file shorter than 8-byte header prefix ({file_len} bytes)",
                path.display()
            )));
        }
        let header_len = u64::from_le_bytes(
            mmap[0..8]
                .try_into()
                .expect("8-byte slice converts to [u8; 8]"),
        );
        if header_len == 0 || header_len > MAX_HEADER_BYTES {
            return Err(WeightError::InvalidHeader(format!(
                "{}: header length {header_len} outside 1..={MAX_HEADER_BYTES}",
                path.display()
            )));
        }
        let data_start_u64 = 8u64.checked_add(header_len).ok_or_else(|| {
            WeightError::OutOfBounds(format!("{}: header length overflow", path.display()))
        })?;
        if data_start_u64 > file_len {
            return Err(WeightError::OutOfBounds(format!(
                "{}: header end {data_start_u64} exceeds file length {file_len}",
                path.display()
            )));
        }

        let data_start = data_start_u64 as usize;
        let data_len = file_len - data_start_u64;
        let header_str = std::str::from_utf8(&mmap[8..data_start]).map_err(|err| {
            WeightError::InvalidHeader(format!("{}: non-UTF-8 header: {err}", path.display()))
        })?;
        let root: Value = serde_json::from_str(header_str)?;
        let obj = root.as_object().ok_or_else(|| {
            WeightError::InvalidHeader(format!("{}: header root is not an object", path.display()))
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = BTreeMap::new();

        for (key, val) in obj {
            if key == "__metadata__" {
                if let Some(meta_obj) = val.as_object() {
                    for (mk, mv) in meta_obj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }
            let raw: RawTensorHeader = serde_json::from_value(val.clone())?;
            let (dtype, bits_per_elem) = parse_safetensors_dtype(&raw.dtype)?;
            let [start, end] = raw.data_offsets;
            if start > end {
                return Err(WeightError::OutOfBounds(format!(
                    "{}: tensor `{key}` has start {start} > end {end}",
                    path.display()
                )));
            }
            if end > data_len {
                return Err(WeightError::OutOfBounds(format!(
                    "{}: tensor `{key}` end {end} exceeds data length {data_len}",
                    path.display()
                )));
            }
            let byte_len = end - start;
            let num_elems = checked_num_elements(&raw.shape).ok_or_else(|| {
                WeightError::InvalidHeader(format!(
                    "{}: tensor `{key}` shape product overflows u64",
                    path.display()
                ))
            })?;
            let expected_bits = num_elems.checked_mul(bits_per_elem).ok_or_else(|| {
                WeightError::InvalidHeader(format!(
                    "{}: tensor `{key}` bit size overflows u64",
                    path.display()
                ))
            })?;
            let expected_bytes = expected_bits.div_ceil(8);
            if byte_len != expected_bytes {
                return Err(WeightError::InvalidHeader(format!(
                    "{}: tensor `{key}` byte_len {byte_len} != expected {expected_bytes}",
                    path.display()
                )));
            }
            tensors.insert(
                key.clone(),
                TensorDesc {
                    name: key.clone(),
                    dtype,
                    shape: raw.shape,
                    byte_offset: start,
                    byte_len,
                },
            );
        }

        Ok(Self {
            path,
            mmap,
            data_start,
            metadata,
            tensors,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    #[must_use]
    pub fn tensors(&self) -> &BTreeMap<String, TensorDesc> {
        &self.tensors
    }

    #[must_use]
    pub fn tensor_desc(&self, name: &str) -> Option<&TensorDesc> {
        self.tensors.get(name)
    }

    /// Zero-copy slice into the underlying `mmap` for `name`.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let desc = self.tensors.get(name)?;
        let start = self.data_start + desc.byte_offset as usize;
        let end = start + desc.byte_len as usize;
        self.mmap.get(start..end)
    }

    #[must_use]
    pub fn total_tensor_bytes(&self) -> u64 {
        self.tensors.values().map(|t| t.byte_len).sum()
    }
}

fn checked_num_elements(shape: &[u64]) -> Option<u64> {
    shape
        .iter()
        .try_fold(1u64, |acc, &dim| acc.checked_mul(dim))
}

/// Build an in-memory safetensors file payload (useful for unit tests and fixtures).
#[must_use]
pub fn encode_safetensors(
    tensors: &[(&str, &str, &[u64], &[u8])],
    metadata: Option<&BTreeMap<String, String>>,
) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    if let Some(meta) = metadata {
        let mut m = serde_json::Map::new();
        for (k, v) in meta {
            m.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(m));
    }
    let mut data = Vec::new();
    for &(name, dtype, shape, bytes) in tensors {
        let start = data.len() as u64;
        data.extend_from_slice(bytes);
        let end = data.len() as u64;
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("valid JSON header");
    let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        std::env::temp_dir().join(format!("rk_weights_{tag}_{nanos}.st"))
    }

    #[test]
    fn maps_valid_safetensors_zero_copy() {
        let f32_bytes: Vec<u8> = [1.0f32, -2.5, 3.25, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let bf16_bytes = vec![0x80u8, 0x3f, 0x00, 0x40];
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let raw = encode_safetensors(
            &[
                ("w.f32", "F32", &[2, 2], &f32_bytes),
                ("w.bf16", "BF16", &[2], &bf16_bytes),
            ],
            Some(&meta),
        );
        let path = temp_path("valid");
        fs::write(&path, &raw).expect("write shard");

        let shard = SafetensorsShard::open(&path).expect("open shard");
        assert_eq!(
            shard.metadata().get("format").map(String::as_str),
            Some("pt")
        );
        let desc = shard.tensor_desc("w.f32").expect("w.f32 desc");
        assert_eq!(desc.dtype, SfDType::F32);
        assert_eq!(desc.shape, vec![2, 2]);
        assert_eq!(shard.tensor_bytes("w.f32"), Some(f32_bytes.as_slice()));
        assert_eq!(shard.tensor_bytes("w.bf16"), Some(bf16_bytes.as_slice()));

        let _ = fs::remove_file(path);
    }

    #[test]
    fn rejects_oob_and_mismatched_byte_length() {
        let bad_header = br#"{"bad":{"dtype":"F32","shape":[2,2],"data_offsets":[0,8]}}"#;
        let mut raw = Vec::new();
        raw.extend_from_slice(&(bad_header.len() as u64).to_le_bytes());
        raw.extend_from_slice(bad_header);
        raw.extend_from_slice(&[0u8; 8]);
        let path = temp_path("bad_len");
        fs::write(&path, &raw).expect("write bad shard");
        assert!(matches!(
            SafetensorsShard::open(&path),
            Err(WeightError::InvalidHeader(_))
        ));
        let _ = fs::remove_file(&path);

        let oob_header = br#"{"oob":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut raw2 = Vec::new();
        raw2.extend_from_slice(&(oob_header.len() as u64).to_le_bytes());
        raw2.extend_from_slice(oob_header);
        raw2.extend_from_slice(&[0u8; 4]);
        let path2 = temp_path("oob");
        fs::write(&path2, &raw2).expect("write oob shard");
        assert!(matches!(
            SafetensorsShard::open(&path2),
            Err(WeightError::OutOfBounds(_))
        ));
        let _ = fs::remove_file(path2);
    }

    #[test]
    fn supports_extended_safetensors_dtypes() {
        let cases = [
            ("F8_E5M2", SfDType::Fp8E5M2, 8u64, "F8_E5M2"),
            ("F8_E8M0", SfDType::Fp8E8M0, 8u64, "F8_E8M0"),
            ("I8", SfDType::Int8, 8u64, "I8"),
            ("U8", SfDType::Uint8, 8u64, "U8"),
            ("I16", SfDType::Int16, 16u64, "I16"),
            ("U16", SfDType::Uint16, 16u64, "U16"),
            ("I32", SfDType::Int32, 32u64, "I32"),
            ("U32", SfDType::Uint32, 32u64, "U32"),
            ("I64", SfDType::Int64, 64u64, "I64"),
            ("U64", SfDType::Uint64, 64u64, "U64"),
            ("F64", SfDType::F64, 64u64, "F64"),
            ("BOOL", SfDType::Bool, 8u64, "BOOL"),
        ];
        for (tag, expected_dt, expected_bits, canonical) in cases {
            let (dt, bits) = parse_safetensors_dtype(tag).expect("parse dtype");
            assert_eq!(dt, expected_dt);
            assert_eq!(bits, expected_bits);
            assert_eq!(dtype_name(dt), canonical);
        }

        let raw = encode_safetensors(
            &[
                ("t.e5m2", "F8_E5M2", &[2], &[0x3cu8, 0x40]),
                ("t.e8m0", "F8_E8M0", &[2], &[0x7fu8, 0x80]),
                ("t.u8", "U8", &[2], &[1u8, 255]),
                ("t.i16", "I16", &[1], &(-12i16).to_le_bytes()),
                ("t.u16", "U16", &[1], &65000u16.to_le_bytes()),
                ("t.i32", "I32", &[1], &42i32.to_le_bytes()),
                ("t.u32", "U32", &[1], &42u32.to_le_bytes()),
                ("t.i64", "I64", &[1], &(-7i64).to_le_bytes()),
                ("t.u64", "U64", &[1], &7u64.to_le_bytes()),
                ("t.f64", "F64", &[1], &1.5f64.to_le_bytes()),
                ("t.bool", "BOOL", &[2], &[1u8, 0]),
            ],
            None,
        );
        let path = temp_path("ext_dtypes");
        fs::write(&path, &raw).expect("write ext dtypes shard");
        let shard = SafetensorsShard::open(&path).expect("open ext dtypes shard");
        assert_eq!(shard.tensor_desc("t.e5m2").unwrap().dtype, SfDType::Fp8E5M2);
        assert_eq!(shard.tensor_desc("t.e8m0").unwrap().dtype, SfDType::Fp8E8M0);
        assert_eq!(shard.tensor_desc("t.u8").unwrap().dtype, SfDType::Uint8);
        assert_eq!(shard.tensor_desc("t.i16").unwrap().dtype, SfDType::Int16);
        assert_eq!(shard.tensor_desc("t.u16").unwrap().dtype, SfDType::Uint16);
        assert_eq!(shard.tensor_desc("t.i32").unwrap().dtype, SfDType::Int32);
        assert_eq!(shard.tensor_desc("t.u32").unwrap().dtype, SfDType::Uint32);
        assert_eq!(shard.tensor_desc("t.i64").unwrap().dtype, SfDType::Int64);
        assert_eq!(shard.tensor_desc("t.u64").unwrap().dtype, SfDType::Uint64);
        assert_eq!(shard.tensor_desc("t.f64").unwrap().dtype, SfDType::F64);
        assert_eq!(shard.tensor_desc("t.bool").unwrap().dtype, SfDType::Bool);
        let _ = fs::remove_file(path);
    }
}
