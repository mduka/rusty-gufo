//! Model-independent LoRA adapter files (`src/core/lora/adapter.cpp`):
//! safetensors parsing, the published tensor layouts, alpha/scale rules and
//! validation. A model describes which base tensors its module names patch
//! with a [`Schema`]; merging the terms into its weights stays with the
//! model's runtime.
//!
//! Adapter conventions follow ComfyUI (`comfy/lora.py`,
//! `comfy/weight_adapter/{lora,base}.py` at 54a4e56a):
//! - pair: `W += strength * scale * up @ down`, `scale = alpha / rank`, where
//!   alpha is the module's `.alpha`, else diffusers' metadata `lora_alpha`
//!   (`use_rslora`: `alpha / sqrt(rank)`), else rank; a `.scale` tensor gives
//!   the scale itself (stable-diffusion.cpp);
//! - DoRA: `W_c = W + scale * up @ down; W_c *= m / (||W row|| +
//!   FLT_EPSILON)` with the row norm of W before the patch;
//!   `W += strength * (W_c - W)`;
//! - diff: `W += strength * diff`.
//!
//! A module may patch row slices of several base tensors (a fused
//! `img_mlp.gate_up`) or one slice of a fused base tensor (to_q of a qkv).
//! Errors name the file and the offending key, with the C++ messages.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use gufo_core::json::{self, Value};
use gufo_core::text::{Error, Result};
use gufo_formats::dequant::f16_to_f32;
use gufo_hip::MappedFile;

/// Element types of adapter tensors (`Dtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
}

impl Dtype {
    fn bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// The little-endian elements of `bytes` as FP32: exact for all three
/// dtypes (BF16 and F16 widen without rounding).
pub fn widen(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        Dtype::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect(),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect(),
    }
}

/// A row-major tensor of a mapped adapter file (`Tensor`).
#[derive(Clone)]
pub struct Tensor {
    file: Arc<MappedFile>,
    /// Byte offset of the first element in the mapping.
    offset: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("offset", &self.offset)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .finish()
    }
}

impl Tensor {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Elements `first..first + count` as FP32 (`Floats`).
    pub fn floats(&self, first: usize, count: usize) -> Result<Vec<f32>> {
        let elements = self.elements();
        if first > elements || count > elements - first {
            return Err(Error::logic("adapter tensor range out of bounds"));
        }
        let size = self.dtype.bytes();
        let start = self.offset + first * size;
        Ok(widen(
            self.dtype,
            &self.file.bytes()[start..start + count * size],
        ))
    }

    /// Whether both views start at the same element of the same file.
    pub fn same_data(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.file, &other.file) && self.offset == other.offset
    }
}

/// One update of rows `base_row..base_row + rows` of one base tensor, from
/// rows `first_row..first_row + rows` of the module's up/diff/magnitude
/// (`Patch`).
#[derive(Debug, Clone)]
pub struct Patch {
    /// Base tensor, e.g. `transformer.transformer_blocks.0.attn.to_q.weight`.
    pub target: String,
    /// Patched rows; 1-D targets have `cols == 1`.
    pub rows: usize,
    pub cols: usize,
    /// First patched row of the target.
    pub base_row: usize,
    /// 0 for a diff.
    pub rank: usize,
    /// First row used of up/diff/magnitude.
    pub first_row: usize,
    /// alpha / rank; the caller applies the strength.
    pub scale: f32,
    pub down: Option<Tensor>,
    pub up: Option<Tensor>,
    pub diff: Option<Tensor>,
    pub magnitude: Option<Tensor>,
}

/// Rows of a module's update that land on one base tensor (`Slice`).
/// Consecutive slices of a module take consecutive rows of its
/// up/diff/magnitude.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    pub target: String,
    pub base_row: usize,
    /// 0: every row of the target from `base_row`.
    pub rows: usize,
}

impl Slice {
    pub fn whole(target: impl Into<String>) -> Self {
        Self {
            target: target.into(),
            base_row: 0,
            rows: 0,
        }
    }
}

/// Base tensor shape by name, or empty when the tensor does not exist.
pub type BaseShape<'a> = Box<dyn Fn(&str) -> Vec<usize> + 'a>;

/// The reason a module is unknown, or empty for the default one.
pub type UnknownModule<'a> = Box<dyn Fn(&str) -> String + 'a>;

/// How a model's adapter module names map onto its base tensors (`Schema`).
pub struct Schema<'a> {
    pub base: BaseShape<'a>,
    /// Canonical module name (no prefix, no suffix) to the rows it patches.
    /// Kohya names (`lora_unet_` + dots as underscores) derive from the
    /// keys.
    pub modules: BTreeMap<String, Vec<Slice>>,
    /// Key prefixes stripped before lookup; the first match is removed.
    pub prefixes: Vec<String>,
    /// Reason for a module that is not in `modules`, given the name after
    /// prefix removal (kohya names keep `lora_unet_`); empty for the
    /// default reason.
    pub unknown: Option<UnknownModule<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Down,
    Up,
    Alpha,
    Scale,
    Magnitude,
    Diff,
}

const ROLES: usize = 6;

/// Key suffixes; the first match wins.
const SUFFIXES: [(&str, Role, &str); 16] = [
    (".lora_A.default.weight", Role::Down, "peft-default"),
    (".lora_B.default.weight", Role::Up, "peft-default"),
    (".lora_A.weight", Role::Down, "peft"),
    (".lora_B.weight", Role::Up, "peft"),
    (".lora_down.weight", Role::Down, "down-up"),
    (".lora_up.weight", Role::Up, "down-up"),
    (".lora.down.weight", Role::Down, "diffusers-legacy"),
    (".lora.up.weight", Role::Up, "diffusers-legacy"),
    (".lora_A", Role::Down, "peft-bare"),
    (".lora_B", Role::Up, "peft-bare"),
    (".lora_down", Role::Down, "down-up-bare"),
    (".lora_up", Role::Up, "down-up-bare"),
    (".alpha", Role::Alpha, ""),
    (".scale", Role::Scale, ""),
    (".dora_scale", Role::Magnitude, ""),
    (".diff", Role::Diff, ""),
];

/// Layout names in the order the format lists them.
const LAYOUTS: [&str; 7] = [
    "peft",
    "peft-default",
    "peft-bare",
    "kohya",
    "down-up",
    "down-up-bare",
    "diffusers-legacy",
];

/// An integral number in `[0, 2^40]` (`Integer`).
fn integer(value: &Value) -> Option<usize> {
    let number = value.as_double(-1.0);
    (value.is_number()
        && number.is_finite()
        && (0.0..=(1u64 << 40) as f64).contains(&number)
        && number.fract() == 0.0)
        .then_some(number as usize)
}

/// `Fail`: `path: key: reason`, or `path: reason` without a key.
fn fail(path: &Path, key: &str, reason: &str) -> Error {
    if key.is_empty() {
        Error::runtime(format!("{}: {reason}", path.display()))
    } else {
        Error::runtime(format!("{}: {key}: {reason}", path.display()))
    }
}

/// `Shape`: `[a,b]`.
fn shape_text(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("[{}]", dims.join(","))
}

/// The tensors of one module, by role.
#[derive(Default)]
struct Module {
    keys: [String; ROLES],
    tensors: [Option<Tensor>; ROLES],
}

/// A validated adapter file (LoRA, DoRA, diffs) against one schema
/// (`Adapter`).
#[derive(Debug)]
pub struct Adapter {
    patches: Vec<Patch>,
    format: String,
}

impl Adapter {
    pub fn load(path: &Path, schema: &Schema<'_>) -> Result<Self> {
        let file =
            MappedFile::open(path).map_err(|e| fail(path, "", &format!("cannot open: {e}")))?;
        let size = file.len();
        if size < 8 {
            return Err(fail(path, "", "invalid safetensors file"));
        }
        let data = file.bytes();
        let header_size = u64::from_le_bytes(data[..8].try_into().unwrap_or_default());
        if header_size == 0 || header_size > 32 << 20 || header_size > (size - 8) as u64 {
            return Err(fail(path, "", "invalid safetensors header"));
        }
        let header_end = 8 + header_size as usize;
        let header = json::parse(&data[8..header_end])
            .ok()
            .filter(Value::is_object)
            .ok_or_else(|| fail(path, "", "invalid safetensors header"))?;
        let payload_size = size - header_end;

        let kohya: BTreeMap<String, &str> = schema
            .modules
            .keys()
            .map(|module| {
                (
                    format!("lora_unet_{}", module.replace('.', "_")),
                    module.as_str(),
                )
            })
            .collect();

        let mut modules: BTreeMap<String, Module> = BTreeMap::new();
        let mut layouts: BTreeSet<&str> = BTreeSet::new();
        let mut keys: BTreeSet<&str> = BTreeSet::new();
        let mut ranges = Vec::new();
        let mut metadata = None;
        for (key, entry) in header.members() {
            if key == "__metadata__" {
                metadata = Some(entry);
                continue;
            }
            if !keys.insert(key) {
                return Err(fail(path, key, "duplicate tensor"));
            }
            if ["lora_te", "text_encoder", "te1_", "te2_"]
                .iter()
                .any(|text| key.contains(text))
            {
                return Err(fail(path, key, "text-encoder adapters are unsupported"));
            }
            if ["hada_", "lokr_", "oft_", ".lora_mid", "boft"]
                .iter()
                .any(|text| key.contains(text))
            {
                return Err(fail(
                    path,
                    key,
                    "LyCORIS LoHa/LoKr/OFT/LoCon adapters are unsupported",
                ));
            }
            if key.contains(".diff_b") {
                return Err(fail(path, key, "bias deltas are unsupported"));
            }
            if key.ends_with(".bias") {
                return Err(fail(
                    path,
                    key,
                    "unsupported bias tensor (bias delta, full replacement or unknown layout)",
                ));
            }
            if [".set_weight", ".w_norm", ".b_norm", ".reshape_weight"]
                .iter()
                .any(|text| key.contains(text))
            {
                return Err(fail(path, key, "unsupported adapter tensor"));
            }

            // Tensor extent, as in the base checkpoint loaders, but this one
            // also accepts F16, reports the offending key and leaves the
            // payload check to after the loop.
            let dtype = match entry.member_str("dtype", "").as_str() {
                "BF16" => Dtype::Bf16,
                "F16" => Dtype::F16,
                "F32" => Dtype::F32,
                other => {
                    return Err(fail(
                        path,
                        key,
                        &format!("unsupported adapter dtype {other}"),
                    ));
                }
            };
            let (Some(shape), Some(offsets)) = (entry.find("shape"), entry.find("data_offsets"))
            else {
                return Err(fail(path, key, "invalid tensor layout"));
            };
            if !shape.is_array() || shape.len() > 5 || !offsets.is_array() || offsets.len() != 2 {
                return Err(fail(path, key, "invalid tensor layout"));
            }
            let mut bytes = dtype.bytes();
            let mut dims = Vec::with_capacity(shape.len());
            for dim in shape.items() {
                let value = integer(dim).unwrap_or(0);
                if value == 0 || value > i32::MAX as usize || bytes > payload_size / value {
                    return Err(fail(path, key, "invalid tensor shape"));
                }
                dims.push(value);
                bytes *= value;
            }
            let begin = integer(&offsets.items()[0]);
            let end = integer(&offsets.items()[1]);
            let (Some(begin), Some(end)) = (begin, end) else {
                return Err(fail(path, key, "invalid tensor extent"));
            };
            if begin > end || end > payload_size || end - begin != bytes {
                return Err(fail(path, key, "invalid tensor extent"));
            }
            ranges.push((begin, end));
            let tensor = Tensor {
                file: Arc::clone(&file),
                offset: header_end + begin,
                dtype,
                shape: dims,
            };

            let Some(&(suffix, role, layout)) =
                SUFFIXES.iter().find(|(suffix, _, _)| key.ends_with(suffix))
            else {
                return Err(fail(
                    path,
                    key,
                    "unsupported adapter tensor (full replacement weights or unknown layout)",
                ));
            };
            let mut module = &key[..key.len() - suffix.len()];
            if let Some(prefix) = schema
                .prefixes
                .iter()
                .find(|prefix| module.starts_with(prefix.as_str()))
            {
                module = &module[prefix.len()..];
            }
            let unknown = |module: &str, fallback: &str| {
                let reason = schema
                    .unknown
                    .as_ref()
                    .map(|unknown| unknown(module))
                    .unwrap_or_default();
                fail(
                    path,
                    key,
                    if reason.is_empty() { fallback } else { &reason },
                )
            };
            let mut layout = layout;
            if module.starts_with("lora_unet_") {
                let Some(&canonical) = kohya.get(module) else {
                    return Err(unknown(module, "unknown kohya module"));
                };
                module = canonical;
                if !layout.is_empty() {
                    layout = "kohya";
                }
            } else if !schema.modules.contains_key(module) {
                return Err(unknown(module, "not a transformer module of this model"));
            }
            if !layout.is_empty() {
                layouts.insert(layout);
            }
            let slot = modules.entry(module.to_owned()).or_default();
            let role = role as usize;
            if !slot.keys[role].is_empty() {
                return Err(fail(
                    path,
                    key,
                    &format!("duplicate adapter tensor (also {})", slot.keys[role]),
                ));
            }
            slot.keys[role] = key.clone();
            slot.tensors[role] = Some(tensor);
        }
        ranges.sort_unstable();
        let mut cursor = 0;
        for (begin, end) in ranges {
            if begin != cursor {
                return Err(fail(path, "", "noncontiguous safetensors payload"));
            }
            cursor = end;
        }
        if cursor != payload_size {
            return Err(fail(path, "", "unexpected safetensors data"));
        }

        // diffusers/PEFT `lora_adapter_metadata`; other metadata alphas are
        // ignored like ComfyUI and diffusers do.
        let mut metadata_alpha = None;
        let mut rslora = false;
        if let Some(text) = metadata
            .filter(|metadata| metadata.is_object())
            .and_then(|metadata| metadata.find("lora_adapter_metadata"))
        {
            let config = json::parse(text.str().as_bytes())
                .map_err(|_| fail(path, "__metadata__", "invalid lora_adapter_metadata"))?;
            let find = |name: &str| {
                config
                    .find(&format!("transformer.{name}"))
                    .or_else(|| config.find(name))
            };
            for name in ["alpha_pattern", "rank_pattern"] {
                if find(name).is_some_and(|value| {
                    !value.is_null() && !(value.is_object() && value.is_empty())
                }) {
                    return Err(fail(
                        path,
                        "__metadata__",
                        &format!("{name} is unsupported"),
                    ));
                }
            }
            if find("use_dora").is_some_and(|value| value.as_bool(false)) {
                return Err(fail(
                    path,
                    "__metadata__",
                    "use_dora metadata is unsupported",
                ));
            }
            if let Some(value) = find("lora_alpha").filter(|value| !value.is_null()) {
                if !value.is_number() || !value.as_double(0.0).is_finite() {
                    return Err(fail(path, "__metadata__", "invalid lora_alpha"));
                }
                metadata_alpha = Some(value.as_double(0.0));
            }
            if find("use_rslora").is_some_and(|value| value.as_bool(false)) {
                if metadata_alpha.is_none() {
                    return Err(fail(path, "__metadata__", "use_rslora without lora_alpha"));
                }
                rslora = true;
            }
        }

        let (mut alpha, mut scale, mut used_metadata, mut diff, mut dora) =
            (false, false, false, false, false);
        let mut fused: BTreeSet<String> = BTreeSet::new();
        // Patched row ranges per base tensor, to reject overlapping modules.
        let mut claimed: BTreeMap<String, Vec<(usize, usize)>> = BTreeMap::new();
        let mut patches = Vec::new();
        for (module, slot) in &modules {
            let t = &slot.tensors;
            let has = |role: Role| t[role as usize].is_some();
            let key = |role: Role| slot.keys[role as usize].as_str();
            let tensor = |role: Role| t[role as usize].as_ref();
            let first_key = slot
                .keys
                .iter()
                .find(|key| !key.is_empty())
                .map_or("", String::as_str);
            for (role, tensor) in t.iter().enumerate() {
                let Some(tensor) = tensor else { continue };
                let count = tensor.elements();
                let mut offset = 0;
                while offset < count {
                    let chunk = (1 << 20).min(count - offset);
                    if tensor
                        .floats(offset, chunk)?
                        .iter()
                        .any(|value| !value.is_finite())
                    {
                        return Err(fail(path, &slot.keys[role], "non-finite value"));
                    }
                    offset += chunk;
                }
            }
            if has(Role::Down) != has(Role::Up) {
                return Err(fail(
                    path,
                    first_key,
                    if has(Role::Down) {
                        "lora_down without lora_up"
                    } else {
                        "lora_up without lora_down"
                    },
                ));
            }
            let pair = has(Role::Down);
            if pair && has(Role::Diff) {
                return Err(fail(
                    path,
                    key(Role::Diff),
                    "both a low-rank pair and a diff",
                ));
            }
            if !pair && !has(Role::Diff) {
                return Err(fail(path, first_key, "alpha/dora_scale without a pair"));
            }
            for role in [Role::Magnitude, Role::Alpha, Role::Scale] {
                if !pair && has(role) {
                    return Err(fail(path, key(role), "alpha/dora_scale without a pair"));
                }
            }

            // Base rows this module patches; they share the column count.
            let mut slices: Vec<Slice> = Vec::new();
            let mut adapter_rows = 0usize;
            let mut shape: Vec<usize> = Vec::new();
            for slice in &schema.modules[module] {
                let found = (schema.base)(&slice.target);
                if found.is_empty() {
                    return Err(fail(
                        path,
                        first_key,
                        &format!("{} is missing from the base model", slice.target),
                    ));
                }
                if found.len() > 2 {
                    return Err(fail(
                        path,
                        first_key,
                        &format!("unsupported base tensor {}", shape_text(&found)),
                    ));
                }
                if !shape.is_empty()
                    && (found.len() != shape.len() || (found.len() == 2 && found[1] != shape[1]))
                {
                    return Err(fail(
                        path,
                        first_key,
                        &format!(
                            "fused base tensors differ: {} and {}",
                            shape_text(&shape),
                            shape_text(&found)
                        ),
                    ));
                }
                if shape.is_empty() {
                    shape = found.clone();
                }
                let mut resolved = slice.clone();
                // Signed, as in C++, so a base row past the end reports its
                // negative remainder.
                let rows = if resolved.rows == 0 {
                    found[0] as i64 - slice.base_row as i64
                } else {
                    resolved.rows as i64
                };
                if rows <= 0 || slice.base_row as i64 + rows > found[0] as i64 {
                    return Err(fail(
                        path,
                        first_key,
                        &format!(
                            "rows {}+{rows} exceed base {}",
                            slice.base_row,
                            shape_text(&found)
                        ),
                    ));
                }
                resolved.rows = rows as usize;
                let taken = claimed.entry(slice.target.clone()).or_default();
                let (begin, end) = (slice.base_row, slice.base_row + resolved.rows);
                if taken.iter().any(|&(b, e)| begin < e && b < end) {
                    return Err(fail(
                        path,
                        first_key,
                        &format!("{} is patched by several modules", slice.target),
                    ));
                }
                taken.push((begin, end));
                adapter_rows += resolved.rows;
                slices.push(resolved);
            }
            let name = module.rsplit('.').next().unwrap_or(module);
            if slices.len() > 1 {
                fused.insert(name.to_owned());
            }
            let cols = if shape.len() == 2 { shape[1] } else { 1 };
            let fused_hint = || {
                if slices.len() < 2 {
                    return String::new();
                }
                let rows = slices[0].rows;
                let need = if !adapter_rows.is_multiple_of(rows) {
                    format!("{adapter_rows} rows")
                } else {
                    format!("{}x rows", adapter_rows / rows)
                };
                format!(" (fused {name} needs {need})")
            };

            let mut patch = Patch {
                target: String::new(),
                rows: 0,
                cols,
                base_row: 0,
                rank: 0,
                first_row: 0,
                scale: 1.0,
                down: None,
                up: None,
                diff: None,
                magnitude: None,
            };
            if let (Some(down_tensor), Some(up_tensor)) = (tensor(Role::Down), tensor(Role::Up)) {
                let (down, up) = (&down_tensor.shape, &up_tensor.shape);
                if shape.len() != 2 {
                    return Err(fail(path, first_key, "low-rank pair on a 1-D tensor"));
                }
                if down.len() != 2 {
                    return Err(fail(
                        path,
                        key(Role::Down),
                        &format!("lora_down must be 2-D, got {}", shape_text(down)),
                    ));
                }
                if up.len() != 2 {
                    return Err(fail(
                        path,
                        key(Role::Up),
                        &format!("lora_up must be 2-D, got {}", shape_text(up)),
                    ));
                }
                if up[1] != down[0] {
                    return Err(fail(
                        path,
                        key(Role::Up),
                        &format!(
                            "rank mismatch: lora_up {}, lora_down {}",
                            shape_text(up),
                            shape_text(down)
                        ),
                    ));
                }
                if down[1] != cols || up[0] != adapter_rows {
                    return Err(fail(
                        path,
                        key(Role::Up),
                        &format!(
                            "shape {} x {} does not match base {}{}",
                            shape_text(up),
                            shape_text(down),
                            shape_text(&shape),
                            fused_hint()
                        ),
                    ));
                }
                patch.rank = down[0];
                patch.down = Some(down_tensor.clone());
                patch.up = Some(up_tensor.clone());
                // stable-diffusion.cpp: `.scale` is the scale itself and
                // wins over `.alpha`.
                if let Some(value) = tensor(Role::Scale) {
                    if value.elements() != 1 {
                        return Err(fail(path, key(Role::Scale), "scale must have one element"));
                    }
                    patch.scale = value.floats(0, 1)?[0];
                    scale = true;
                } else if let Some(value) = tensor(Role::Alpha) {
                    if value.elements() != 1 {
                        return Err(fail(path, key(Role::Alpha), "alpha must have one element"));
                    }
                    patch.scale = value.floats(0, 1)?[0] / patch.rank as f32;
                    alpha = true;
                } else if let Some(metadata_alpha) = metadata_alpha {
                    let rank = patch.rank as f64;
                    patch.scale = (metadata_alpha / if rslora { rank.sqrt() } else { rank }) as f32;
                    used_metadata = true;
                }
                if let Some(magnitude) = tensor(Role::Magnitude) {
                    let m = &magnitude.shape;
                    if *m != [adapter_rows, 1] && *m != [adapter_rows] {
                        let reason = if *m == [1, cols] || *m == [cols] {
                            "input-axis dora_scale is unsupported".to_owned()
                        } else {
                            format!(
                                "dora_scale shape {} does not match {}{}",
                                shape_text(m),
                                shape_text(&shape),
                                fused_hint()
                            )
                        };
                        return Err(fail(path, key(Role::Magnitude), &reason));
                    }
                    patch.magnitude = Some(magnitude.clone());
                    dora = true;
                }
            } else if let Some(delta) = tensor(Role::Diff) {
                let mut expected = shape.clone();
                expected[0] = adapter_rows;
                if delta.shape != expected {
                    return Err(fail(
                        path,
                        key(Role::Diff),
                        &format!(
                            "diff shape {} does not match base {}",
                            shape_text(&delta.shape),
                            shape_text(&expected)
                        ),
                    ));
                }
                patch.diff = Some(delta.clone());
                diff = true;
            }
            let mut first_row = 0;
            for slice in &slices {
                patch.target = slice.target.clone();
                patch.rows = slice.rows;
                patch.base_row = slice.base_row;
                patch.first_row = first_row;
                first_row += slice.rows;
                patches.push(patch.clone());
            }
        }
        patches.sort_by(|a: &Patch, b: &Patch| {
            (a.target.as_str(), a.base_row).cmp(&(b.target.as_str(), b.base_row))
        });

        let mut parts: Vec<String> = LAYOUTS
            .iter()
            .filter(|layout| layouts.contains(**layout))
            .map(|layout| (*layout).to_owned())
            .collect();
        for (used, name) in [
            (alpha, "alpha"),
            (scale, "scale"),
            (used_metadata, "metadata-alpha"),
            (diff, "diff"),
            (dora, "dora"),
        ] {
            if used {
                parts.push(name.to_owned());
            }
        }
        parts.extend(fused);
        if patches.is_empty() {
            return Err(fail(path, "", "no adapter tensors"));
        }
        Ok(Self {
            patches,
            format: parts.join("+"),
        })
    }

    /// Sorted by target, then base row.
    pub fn patches(&self) -> &[Patch] {
        &self.patches
    }

    /// Layout name with features, e.g. `kohya+alpha+gate_up`.
    pub fn format(&self) -> &str {
        &self.format
    }

    /// Smallest pair rank; 0 if the file only has diffs.
    pub fn min_rank(&self) -> usize {
        self.patches
            .iter()
            .map(|patch| patch.rank)
            .filter(|&rank| rank != 0)
            .min()
            .unwrap_or(0)
    }

    /// Largest pair rank; 0 if the file only has diffs.
    pub fn max_rank(&self) -> usize {
        self.patches
            .iter()
            .map(|patch| patch.rank)
            .max()
            .unwrap_or(0)
    }
}
