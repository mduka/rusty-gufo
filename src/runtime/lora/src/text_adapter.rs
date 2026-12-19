//! GGUF LoRA adapters bound to a model's declared sites (Gufo #1535,
//! `src/runtime/lora/text_adapter.cpp`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gufo_core::GgmlType;
use gufo_core::gguf::{Gguf, Tensor, value_type};
use gufo_core::gguf_identity::identity_hex_of_bytes;
use gufo_core::text::lora::TEXT_LORA_MAX_RANK;

/// How a site's factors are laid out (`TextLayout`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextLayout {
    Dense,
    ExpertStack,
    Embedding,
}

/// One adaptable projection (`TextSite`). Names match the GGUF exactly;
/// aliases of one logical operation share its site ID. Embeddings use the
/// vocabulary size as the input dimension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextSite {
    pub name: String,
    pub id: u32,
    pub layout: TextLayout,
    pub inputs: u64,
    pub outputs: u64,
    pub experts: u64,
}

/// One bound factor pair (`TextPair`), widened to FP32.
#[derive(Debug, Clone, PartialEq)]
pub struct TextPair {
    /// Index of the exact named site in the declarations.
    pub declaration: usize,
    pub rank: u32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// A read adapter (`TextAdapter`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextAdapter {
    pub fingerprint: String,
    pub task_name: String,
    pub prompt_prefix: String,
    pub alpha: f32,
    pub pairs: Vec<TextPair>,
}

// The staging charges of `ReadTextAdapter`, by the sizes its types have on
// x86-64 Linux with libstdc++.
/// `sizeof(std::string_view)`.
const STRING_VIEW_BYTES: usize = 16;
/// `sizeof(void*)`, also `sizeof(const TextSite*)`.
const POINTER_BYTES: usize = 8;
/// A `std::map` node's tree links and padding (`node_overhead`).
const NODE_OVERHEAD_BYTES: usize = 6 * POINTER_BYTES;
/// One entry of the site index (`std::map<std::string_view, const TextSite*>`).
const SITE_INDEX_ENTRY_BYTES: usize = STRING_VIEW_BYTES + POINTER_BYTES + NODE_OVERHEAD_BYTES;
/// One tensor's entries in the factor indexes (extents and halves).
const FACTOR_INDEX_ENTRY_BYTES: usize =
    3 * (STRING_VIEW_BYTES + 2 * POINTER_BYTES + NODE_OVERHEAD_BYTES);
/// `sizeof(TextPair)`: a `size_t`, a `uint32_t` and its padding, and two
/// `std::vector<float>` of 24 bytes.
const TEXT_PAIR_BYTES: usize = 8 + 4 + 4 + 2 * 24;
/// `sizeof(float)`.
const FLOAT_BYTES: usize = 4;
/// `std::vector<float>{}.max_size()`: `PTRDIFF_MAX / sizeof(float)`.
const MAX_FLOATS: u64 = (isize::MAX as u64) / FLOAT_BYTES as u64;

/// The keys of adapters the reader refuses besides the caller's.
const UNSUPPORTED_KEYS: [&str; 2] = ["adapter.alora.invocation_tokens", "adapter.lora.use_dora"];
/// The alpha key and llama.cpp's older spelling, in the order read.
const ALPHA_KEYS: [&str; 2] = ["adapter.lora.alpha", "adapter.lora_alpha"];

/// The supported projections a refusal names (`SupportedSitesHint`). GGUF
/// declarations repeat the same projection in each block: each is listed
/// once, in declaration order, beside any unprefixed site such as
/// `token_embd`.
fn supported_sites_hint(sites: &[TextSite]) -> String {
    let mut names: Vec<&str> = Vec::new();
    for site in sites {
        let name = site.name.strip_suffix(".weight").unwrap_or(&site.name);
        let name = name.rfind('.').map_or(name, |dot| &name[dot + 1..]);
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return String::new();
    }
    let mut hint = String::from(" (this model accepts factors only for ");
    for (i, name) in names.iter().enumerate() {
        if i > 0 {
            hint += if i + 1 == names.len() { " and " } else { ", " };
        }
        hint += name;
    }
    hint + ")"
}

/// A factor widened to FP32 (`Factor`): F32, F16 or BF16 values that fill
/// the tensor's extent exactly, every one finite.
fn factor(bytes: &[u8], info: &Tensor<'_>) -> Result<Vec<f32>, String> {
    let name = info.name;
    let width = match info.ty {
        GgmlType::F32 => 4,
        GgmlType::F16 | GgmlType::Bf16 => 2,
        _ => return Err(format!("{name} requires F32, F16 or BF16 factors")),
    };
    // Every tensor gufo-core opens is sized and inside the file.
    let count = info.elements();
    if count == 0
        || count > MAX_FLOATS
        || !info.bytes.is_multiple_of(width)
        || (info.bytes / width) as u64 != count
    {
        return Err(format!("{name} has an invalid factor byte extent"));
    }
    if info.dims.iter().any(|&dim| dim > i32::MAX as u64) {
        return Err(format!("{name} dimension exceeds supported range"));
    }
    // Tensor alignment is the file's: each value comes from its bytes.
    let data = &bytes[info.offset..info.offset + info.bytes];
    let halves = || data.as_chunks::<2>().0.iter().map(|&v| u16::from_le_bytes(v));
    let values: Vec<f32> = match info.ty {
        GgmlType::F32 => data.as_chunks::<4>().0.iter().map(|&v| f32::from_le_bytes(v)).collect(),
        GgmlType::F16 => halves().map(gufo_formats::dequant::f16_to_f32).collect(),
        _ => halves().map(|v| f32::from_bits(u32::from(v) << 16)).collect(),
    };
    if !values.iter().all(|v| v.is_finite()) {
        return Err(format!("{name} contains a nonfinite factor"));
    }
    Ok(values)
}

/// Reads the adapter at `path` against `sites` (`ReadTextAdapter`); the
/// error is the C++ message, prefixed with the path.
pub fn read_text_adapter(
    path: &Path,
    architecture: &str,
    sites: &[TextSite],
    staging_budget: usize,
    unsupported_metadata: &[&str],
) -> Result<TextAdapter, String> {
    read(path, architecture, sites, staging_budget, unsupported_metadata)
        .map_err(|error| format!("{}: {error}", path.display()))
}

/// Reads the whole file at `path` once and debits `staging_budget` by its
/// size, as both C++ readers do: binding and hashing observe the same bytes,
/// even during an in-place rewrite. `what` names the file in the messages.
pub(crate) fn read_file(
    path: &Path,
    staging_budget: &mut usize,
    what: &str,
) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let size_error = || format!("cannot read {what} file size");
    let file = std::fs::File::open(path).map_err(|_| size_error())?;
    let size = file.metadata().map_err(|_| size_error())?.len();
    let size = usize::try_from(size)
        .ok()
        .filter(|&size| isize::try_from(size).is_ok())
        .ok_or_else(size_error)?;
    if size > *staging_budget {
        return Err("file exceeds available registration staging memory".into());
    }
    *staging_budget -= size;
    // C++ lets `std::bad_alloc` escape here; Rust would abort.
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| format!("insufficient memory to read the {what} file"))?;
    // Into the reserved bytes without zeroing them first, at most `size`.
    let complete = file.take(size as u64).read_to_end(&mut bytes).is_ok_and(|read| read == size);
    if !complete {
        return Err(format!("cannot read complete {what} file"));
    }
    Ok(bytes)
}

/// The two halves of one pair, by the tensor-name prefix (`Halves`).
#[derive(Default)]
struct Halves<'g, 'a> {
    a: Option<&'g Tensor<'a>>,
    b: Option<&'g Tensor<'a>>,
}

fn read(
    path: &Path,
    architecture: &str,
    sites: &[TextSite],
    mut staging_budget: usize,
    unsupported_metadata: &[&str],
) -> Result<TextAdapter, String> {
    // Only the widened factors survive registration.
    let bytes = read_file(path, &mut staging_budget, "adapter")?;
    let reader = Gguf::parse_single_file(&bytes, &mut staging_budget)?;
    let require = |key: &str, expected: &str| {
        if reader.string(key) != Some(expected.as_bytes()) {
            return Err(format!("{key} must be {expected}"));
        }
        Ok(())
    };
    require("general.type", "adapter")?;
    require("general.architecture", architecture)?;
    require("adapter.type", "lora")?;
    for key in UNSUPPORTED_KEYS.iter().chain(unsupported_metadata) {
        if reader.metadata(key).is_some() {
            return Err(format!("{key} is unsupported"));
        }
    }
    let mut alpha: Option<f32> = None;
    for key in ALPHA_KEYS {
        if reader.metadata(key).is_none() {
            continue;
        }
        // The stored type, not only the widened value: a FLOAT64 is refused.
        let value = match reader.f32(key) {
            Some(value)
                if reader.value_type(key) == Some(value_type::FLOAT32) && value.is_finite() =>
            {
                value
            }
            _ => return Err(format!("{key} requires a finite F32")),
        };
        if alpha.is_some_and(|alpha| alpha != value) {
            return Err("conflicting adapter.lora.alpha and adapter.lora_alpha".into());
        }
        alpha = Some(value);
    }
    if reader.tensors().is_empty() {
        return Err("no factor pairs".into());
    }
    let mut charge = |count: usize, width: usize, what: &str| {
        if count > staging_budget / width {
            return Err(format!("{what} exceeds available registration staging memory"));
        }
        staging_budget -= count * width;
        Ok(())
    };
    // Reserve the binder's live index nodes, including tree links and padding.
    charge(sites.len(), SITE_INDEX_ENTRY_BYTES, "site index")?;
    charge(reader.tensors().len(), FACTOR_INDEX_ENTRY_BYTES, "factor index")?;
    let mut declared: BTreeMap<&str, usize> = BTreeMap::new();
    for (index, site) in sites.iter().enumerate() {
        if declared.insert(&site.name, index).is_some() {
            return Err(format!("{} is declared twice", site.name));
        }
    }

    // gufo-core's offsets are absolute: the same order and overlaps as the
    // C++ reader's data-relative ones.
    let mut extents: BTreeMap<usize, &Tensor<'_>> = BTreeMap::new();
    // Sorted by the name prefix's bytes, as the C++ `std::map` iterates.
    let mut halves: BTreeMap<&str, Halves<'_, '_>> = BTreeMap::new();
    for info in reader.tensors() {
        if extents.insert(info.offset, info).is_some() {
            return Err(format!("{} overlaps another factor", info.name));
        }
        let a = info.name.ends_with(".lora_a");
        if !a && !info.name.ends_with(".lora_b") {
            return Err(format!("{} requires .lora_a or .lora_b", info.name));
        }
        let pair = halves.entry(&info.name[..info.name.len() - ".lora_a".len()]).or_default();
        let half = if a { &mut pair.a } else { &mut pair.b };
        if half.is_some() {
            return Err(format!("{} is duplicated", info.name));
        }
        *half = Some(info);
    }
    // gufo-core bounded each extent by the file.
    let mut end = 0;
    for (&offset, tensor) in &extents {
        if offset < end {
            return Err(format!("{} overlaps another factor", tensor.name));
        }
        end = offset + tensor.bytes;
    }
    let mut adapter = TextAdapter { alpha: alpha.unwrap_or(0.0), ..TextAdapter::default() };
    let mut optional_text = |key: &str| {
        let text = reader.string(key);
        if text.is_none() && reader.metadata(key).is_some() {
            return Err(format!("{key} requires a string"));
        }
        let Some(text) = text else {
            return Ok(String::new());
        };
        charge(text.len() + 1, 1, key)?;
        Ok(String::from_utf8_lossy(text).into_owned())
    };
    adapter.task_name = optional_text("adapter.lora.task_name")?;
    adapter.prompt_prefix = optional_text("adapter.lora.prompt_prefix")?;
    charge(halves.len(), TEXT_PAIR_BYTES, "factor pairs")?;
    adapter.pairs.reserve(halves.len());
    let mut bound = BTreeSet::new();
    for (name, pair) in &halves {
        let (a, b) = match (pair.a, pair.b) {
            (Some(a), Some(b)) => (a, b),
            (a, _) => {
                let missing = if a.is_some() { ".lora_b" } else { ".lora_a" };
                return Err(format!("{name}{missing} is missing"));
            }
        };
        let Some(&declaration) = declared.get(name) else {
            return Err(format!("{name} has no declared site{}", supported_sites_hint(sites)));
        };
        let site = &sites[declaration];
        if !bound.insert(site.id) {
            return Err(format!("{} overlaps an already bound site", site.name));
        }
        let experts = site.layout == TextLayout::ExpertStack;
        let embedding = site.layout == TextLayout::Embedding;
        let dims = if experts { 3 } else { 2 };
        // An embedding's A is [rank, vocabulary] in GGUF order.
        let (input_at, rank_at) = if embedding { (1, 0) } else { (0, 1) };
        if a.dims.len() != dims
            || a.dims[input_at] != site.inputs
            || (experts && a.dims[2] != site.experts)
        {
            return Err(format!("{} dimensions disagree with declared site", a.name));
        }
        let rank = a.dims[rank_at];
        if rank < 1 || rank > u64::from(TEXT_LORA_MAX_RANK) {
            return Err(format!("{} rank must be 1..{TEXT_LORA_MAX_RANK}", a.name));
        }
        if b.dims.len() != dims
            || b.dims[0] != rank
            || b.dims[1] != site.outputs
            || (experts && b.dims[2] != site.experts)
        {
            return Err(format!("{} dimensions disagree with rank or declared site", b.name));
        }
        for tensor in [a, b] {
            let count = tensor.elements();
            if count > (staging_budget / FLOAT_BYTES) as u64 {
                return Err(format!("{} exceeds available FP32 staging memory", tensor.name));
            }
            staging_budget -= count as usize * FLOAT_BYTES;
        }
        adapter.pairs.push(TextPair {
            declaration,
            rank: rank as u32,
            a: factor(&bytes, a)?,
            b: factor(&bytes, b)?,
        });
    }
    adapter.fingerprint = identity_hex_of_bytes(&bytes);
    Ok(adapter)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn site(name: &str) -> TextSite {
        TextSite {
            name: name.into(),
            id: 0,
            layout: TextLayout::Dense,
            inputs: 1,
            outputs: 1,
            experts: 1,
        }
    }

    #[test]
    fn the_hint_lists_each_projection_once() {
        assert_eq!(supported_sites_hint(&[]), "");
        assert_eq!(
            supported_sites_hint(&[site("blk.0.attn_q.weight")]),
            " (this model accepts factors only for attn_q)"
        );
        assert_eq!(
            supported_sites_hint(&[
                site("blk.0.attn_q.weight"),
                site("blk.0.ffn_up"),
                site("blk.1.attn_q.weight"),
                site("token_embd.weight"),
            ]),
            " (this model accepts factors only for attn_q, ffn_up and token_embd)"
        );
    }
}
