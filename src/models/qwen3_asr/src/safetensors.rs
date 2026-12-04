//! Safetensors shards: an 8-byte little-endian header length, a JSON header
//! naming every tensor's dtype, shape and byte range, then the payload. The
//! header goes through gufo-safetensors, as Gufo 0.38.1's loader reads it: a
//! file that breaks the format or Gufo's limits is refused as a whole.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use gufo_hip::MappedFile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    F16,
    I64,
    I32,
    U8,
}

impl DType {
    /// `ParseDType`: the types this model reads.
    fn from_safetensors(dtype: gufo_safetensors::Dtype) -> Option<Self> {
        use gufo_safetensors::Dtype;
        Some(match dtype {
            Dtype::F32 => Self::F32,
            Dtype::BF16 => Self::Bf16,
            Dtype::F16 => Self::F16,
            Dtype::I64 => Self::I64,
            Dtype::I32 => Self::I32,
            Dtype::U8 => Self::U8,
            _ => return None,
        })
    }

    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::I64 => 8,
            Self::U8 => 1,
        }
    }
}

/// One tensor: its type, shape and absolute byte range in shard `file`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub file: usize,
    pub offset: usize,
    pub bytes: usize,
}

impl TensorInfo {
    pub fn elements(&self) -> usize {
        self.bytes / self.dtype.size()
    }
}

/// The tensors of a shard (`LoadSafetensors`). Types this model has no use
/// for are skipped, as are tensors without elements; a header that
/// gufo-safetensors refuses is an error with its message.
pub fn parse_header(bytes: &[u8], file: usize) -> Result<Vec<(String, TensorInfo)>, String> {
    let (header, payload) = gufo_safetensors::parse_file(bytes).map_err(|e| e.message)?;
    let mut tensors = Vec::new();
    for (name, entry) in header.tensors() {
        let Some(dtype) = DType::from_safetensors(entry.dtype) else {
            continue;
        };
        if entry.begin == entry.end {
            continue;
        }
        // gufo-safetensors checked that the range lies in the file.
        tensors.push((
            name.to_string(),
            TensorInfo {
                dtype,
                shape: entry.shape().to_vec(),
                file,
                offset: (payload + entry.begin) as usize,
                bytes: (entry.end - entry.begin) as usize,
            },
        ));
    }
    Ok(tensors)
}

/// The mapped shards of a checkpoint and every tensor in them.
pub struct Checkpoint {
    files: Vec<Arc<MappedFile>>,
    tensors: HashMap<String, TensorInfo>,
}

impl Checkpoint {
    pub fn open(model_dir: &Path, shards: &[&str]) -> Result<Self, String> {
        let mut files = Vec::with_capacity(shards.len());
        let mut tensors = HashMap::new();
        for (index, shard) in shards.iter().enumerate() {
            let path = model_dir.join(shard);
            // "qwen3_asr: cannot load <path>", then the reason when there
            // is one, as the C++ loader reports a shard.
            let failed = |reason: Option<String>| {
                let mut error = format!("qwen3_asr: cannot load {}", path.display());
                if let Some(reason) = reason {
                    error.push_str(": ");
                    error.push_str(&reason);
                }
                error
            };
            let file = MappedFile::open(&path)
                .map_err(|e| failed(Some(format!("cannot open {}: {e}", path.display()))))?;
            let entries = parse_header(file.bytes(), index).map_err(|e| failed(Some(e)))?;
            // A shard that adds no tensor, or repeats one, fails the load.
            if entries.is_empty() {
                return Err(failed(None));
            }
            for (name, info) in entries {
                if tensors.insert(name, info).is_some() {
                    return Err(failed(None));
                }
            }
            files.push(file);
        }
        Ok(Self { files, tensors })
    }

    pub fn file(&self, index: usize) -> &Arc<MappedFile> {
        &self.files[index]
    }

    pub fn files(&self) -> &[Arc<MappedFile>] {
        &self.files
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.tensors
            .iter()
            .map(|(name, info)| (name.as_str(), info))
    }

    /// A BF16 tensor of exactly `shape`.
    pub fn bf16(&self, name: &str, shape: &[u64]) -> Result<&TensorInfo, String> {
        self.get(name)
            .filter(|t| t.dtype == DType::Bf16 && t.shape == shape)
            .ok_or_else(|| format!("unexpected Qwen3-ASR tensor: {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(header: &str, payload: usize) -> Vec<u8> {
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + payload, 0);
        bytes
    }

    #[test]
    fn tensors_get_absolute_ranges() {
        let header = r#"{"__metadata__":{"format":"pt"},
            "a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},
            "b":{"dtype":"F32","shape":[],"data_offsets":[12,16]}}"#;
        let bytes = shard(header, 16);
        let mut tensors = parse_header(&bytes, 1).unwrap();
        tensors.sort_by(|x, y| x.0.cmp(&y.0));
        let payload = 8 + header.len();
        assert_eq!(tensors[0].0, "a");
        assert_eq!(
            tensors[0].1,
            TensorInfo {
                dtype: DType::Bf16,
                shape: vec![2, 3],
                file: 1,
                offset: payload,
                bytes: 12
            }
        );
        assert_eq!(tensors[0].1.elements(), 6);
        assert_eq!((tensors[1].1.offset, tensors[1].1.bytes), (payload + 12, 4));
    }

    #[test]
    fn unused_types_and_empty_tensors_are_skipped_and_broken_files_refused() {
        let header = r#"{"type":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[0,4]},
            "empty":{"dtype":"BF16","shape":[0,3],"data_offsets":[4,4]},
            "ok":{"dtype":"U8","shape":[8],"data_offsets":[4,12]}}"#;
        let tensors = parse_header(&shard(header, 12), 0).unwrap();
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].0, "ok");
        let size = r#"{"size":{"dtype":"BF16","shape":[4],"data_offsets":[0,6]}}"#;
        let error = parse_header(&shard(size, 6), 0).unwrap_err();
        assert!(
            error.starts_with("invalid safetensors header: size: "),
            "{error}"
        );
        assert!(
            parse_header(&[1, 0], 0)
                .unwrap_err()
                .starts_with("invalid safetensors file: ")
        );
        assert!(parse_header(&shard("{", 0), 0).is_err());
        let mut long = shard("{}", 0);
        long[0] = 200;
        assert!(parse_header(&long, 0).is_err());
    }
}
