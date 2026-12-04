//! The checkpoint directory (`loader.cpp`, `tensor.cpp`): `config.json`,
//! `model.safetensors` and `speech_tokenizer/model.safetensors`, mapped
//! read-only. Their headers go through gufo-safetensors, as Gufo 0.38.1's
//! loader reads them: a file that breaks the format or Gufo's limits is
//! refused as a whole; tensors of types this model has no use for and
//! tensors without elements are skipped.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use gufo_hip::MappedFile;

use crate::config::ModelConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    Bf16,
    F16,
    I64,
    I32,
    U8,
    Unknown,
}

impl DType {
    /// `DTypeFromSafetensors`.
    fn from_safetensors(dtype: gufo_safetensors::Dtype) -> Self {
        use gufo_safetensors::Dtype;
        match dtype {
            Dtype::F32 => Self::F32,
            Dtype::BF16 => Self::Bf16,
            Dtype::F16 => Self::F16,
            Dtype::I64 => Self::I64,
            Dtype::I32 => Self::I32,
            Dtype::U8 => Self::U8,
            _ => Self::Unknown,
        }
    }

    /// `DTypeSize`.
    pub fn size(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::I64 => 8,
            Self::U8 => 1,
            Self::Unknown => 0,
        }
    }
}

/// One tensor of a mapped file.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// The mapped file holding the payload.
    pub file: usize,
    /// Byte offset of the payload in that file.
    pub offset: usize,
    pub bytes: usize,
}

impl Tensor {
    /// `Tensor::NumElements`; `None` on overflow.
    pub fn elements(&self) -> Option<usize> {
        elements(&self.shape)
    }
}

fn elements(shape: &[u64]) -> Option<usize> {
    shape.iter().try_fold(1usize, |count, &dimension| {
        usize::try_from(dimension)
            .ok()
            .and_then(|d| count.checked_mul(d))
    })
}

/// The page-aligned envelope of one component's tensors in one file
/// (`MappedRegion` of `RegionsFor`). Copying it to `16 - payload_alignment`
/// bytes past a 16-byte boundary keeps every tensor at its payload alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub file: usize,
    pub begin: usize,
    pub size: usize,
    /// The file's payload offset modulo 16.
    pub payload_alignment: usize,
}

struct MappedSafetensors {
    file: Arc<MappedFile>,
    payload_offset: usize,
}

/// `LoadResult`: the configuration and every tensor of both files.
pub struct Checkpoint {
    pub config: ModelConfig,
    files: Vec<MappedSafetensors>,
    tensors: Vec<Tensor>,
    by_name: HashMap<String, usize>,
}

impl Checkpoint {
    /// `LoadModelDirectory`, with its error messages.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let config = ModelConfig::load(model_dir).ok_or_else(|| {
            format!(
                "qwen3_tts: cannot parse {}/config.json",
                model_dir.display()
            )
        })?;
        if !config.is_supported() {
            return Err("qwen3_tts: expected a supported 12Hz 1.7B CustomVoice, \
                        VoiceDesign, or Base model configuration"
                .into());
        }
        let mut checkpoint = Self {
            config,
            files: Vec::new(),
            tensors: Vec::new(),
            by_name: HashMap::new(),
        };
        for path in [
            model_dir.join("model.safetensors"),
            model_dir.join("speech_tokenizer").join("model.safetensors"),
        ] {
            checkpoint.add_file(&path).map_err(|reason| {
                let mut error = format!("qwen3_tts: cannot load {}", path.display());
                if !reason.is_empty() {
                    error.push_str(": ");
                    error.push_str(&reason);
                }
                error
            })?;
        }
        Ok(checkpoint)
    }

    /// `LoadSafetensorsFile`: the reason when the file cannot be opened or
    /// its header is refused, empty when it holds no usable tensor.
    fn add_file(&mut self, path: &Path) -> Result<(), String> {
        let file =
            MappedFile::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let (header, payload_offset) =
            gufo_safetensors::parse_file(file.bytes()).map_err(|e| e.message)?;
        let payload_offset = payload_offset as usize;
        let index = self.files.len();
        let before = self.tensors.len();
        for (name, entry) in header.tensors() {
            let dtype = DType::from_safetensors(entry.dtype);
            if dtype.size() == 0 || entry.begin == entry.end {
                continue;
            }
            // gufo-safetensors checked that the range lies in the file.
            self.by_name
                .entry(name.to_string())
                .or_insert(self.tensors.len());
            self.tensors.push(Tensor {
                name: name.to_string(),
                dtype,
                shape: entry.shape().to_vec(),
                file: index,
                offset: payload_offset + entry.begin as usize,
                bytes: (entry.end - entry.begin) as usize,
            });
        }
        if self.tensors.len() == before {
            return Err(String::new());
        }
        self.files.push(MappedSafetensors {
            file,
            payload_offset,
        });
        Ok(())
    }

    /// `TensorStore::Find`: the first tensor of that name.
    pub fn find(&self, name: &str) -> Option<&Tensor> {
        self.by_name.get(name).map(|&index| &self.tensors[index])
    }

    pub fn file(&self, index: usize) -> &Arc<MappedFile> {
        &self.files[index].file
    }

    /// Drops the resident pages of every mapped file once the caller's
    /// weights live in device memory (`ReleaseHostPages`). Tensors stay
    /// readable: their pages refault.
    pub fn release_host_pages(&self) {
        for file in &self.files {
            file.file.release_pages();
        }
    }

    /// The payload bytes of `tensor`.
    pub fn bytes(&self, tensor: &Tensor) -> &[u8] {
        &self.files[tensor.file].file.bytes()[tensor.offset..tensor.offset + tensor.bytes]
    }

    /// `RegionsFor`: one page-aligned envelope per file holding tensors whose
    /// names start with `prefix`.
    pub fn regions(&self, prefix: &str) -> Result<Vec<Region>, String> {
        let page = rustix::param::page_size();
        if page == 0 || !page.is_multiple_of(16) {
            return Err("TTS cannot determine mapped weight alignment".into());
        }
        let mut result = Vec::new();
        for (index, mapped) in self.files.iter().enumerate() {
            let (mut begin, mut end) = (mapped.file.len(), 0usize);
            for tensor in self
                .tensors
                .iter()
                .filter(|t| t.file == index && t.name.starts_with(prefix))
            {
                if tensor.bytes > mapped.file.len() - tensor.offset {
                    return Err("TTS tensor exceeds its mapped shard".into());
                }
                begin = begin.min(tensor.offset);
                end = end.max(tensor.offset + tensor.bytes);
            }
            if end != 0 {
                begin -= begin % page;
                result.push(Region {
                    file: index,
                    begin,
                    size: end - begin,
                    payload_alignment: mapped.payload_offset % 16,
                });
            }
        }
        Ok(result)
    }
}

/// `LooksLikeQwen3Tts`: `config.json` names a supported checkpoint.
pub fn looks_like_qwen3_tts(model_dir: &Path) -> bool {
    ModelConfig::load(model_dir).is_some_and(|config| config.is_supported())
}
