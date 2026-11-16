//! Qwen-Image-2.1 transformer modules for the shared adapter parser
//! ([`adapter`], `lora.cpp`) and the terms the runtime merges. A fused
//! `img_mlp.gate_up` patches every row of `gate_layer`, then of `proj`, with
//! a shared down matrix (ComfyUI order).

pub mod adapter;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gufo_core::text::Result;

pub use adapter::{Adapter, Dtype, Patch, Schema, Slice, Tensor};

const PREFIXES: [&str; 5] = [
    "diffusion_model.transformer.",
    "base_model.model.transformer.",
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
];

const BLOCK_MODULES: [&str; 9] = [
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "attn.norm_q",
    "attn.norm_k",
    "img_mlp.gate_layer",
    "img_mlp.proj",
    "img_mlp.out",
];

const GLOBAL_MODULES: [&str; 9] = [
    "img_in",
    "txt_in.in_layer",
    "txt_in.out_layer",
    "txt_in.text_norm",
    "time_text_embed.timestep_embedder.linear_1",
    "time_text_embed.timestep_embedder.linear_2",
    "modulation.1",
    "norm_out.linear",
    "proj_out",
];

/// Block index of `<prefix><digits>[._]...` (`BlockIndex`).
fn block_index(module: &str, prefix: &str) -> Option<usize> {
    let rest = module.strip_prefix(prefix)?;
    let digits = rest.bytes().take(9).take_while(u8::is_ascii_digit).count();
    rest[..digits].parse().ok()
}

/// The Qwen-Image-2.1 schema over the base shapes of `base`.
fn schema<'a>(base: impl Fn(&str) -> Vec<usize> + 'a) -> Schema<'a> {
    let whole = |module: &str| vec![Slice::whole(format!("transformer.{module}.weight"))];
    let mut blocks = 0;
    while !base(&format!(
        "transformer.transformer_blocks.{blocks}.attn.to_q.weight"
    ))
    .is_empty()
    {
        blocks += 1;
    }
    let mut modules = BTreeMap::new();
    for b in 0..blocks {
        let block = format!("transformer_blocks.{b}.");
        for module in BLOCK_MODULES {
            let module = format!("{block}{module}");
            modules.insert(module.clone(), whole(&module));
        }
        modules.insert(
            format!("{block}img_mlp.gate_up"),
            vec![
                Slice::whole(format!("transformer.{block}img_mlp.gate_layer.weight")),
                Slice::whole(format!("transformer.{block}img_mlp.proj.weight")),
            ],
        );
    }
    for module in GLOBAL_MODULES {
        modules.insert(module.to_owned(), whole(module));
    }
    let unknown = move |module: &str| -> String {
        let index = block_index(module, "lora_unet_transformer_blocks_")
            .or_else(|| block_index(module, "transformer_blocks."));
        if let Some(index) = index.filter(|&index| index >= blocks) {
            return format!(
                "block {index} does not exist: Qwen-Image 1.x/Edit adapters (60 blocks) do not \
                 fit Qwen-Image-2.1's {blocks} blocks"
            );
        }
        if module.starts_with("lora_unet_") {
            return String::new();
        }
        "not a Qwen-Image-2.1 transformer module".to_owned()
    };
    Schema {
        base: Box::new(base),
        modules,
        prefixes: PREFIXES.iter().map(|prefix| (*prefix).to_owned()).collect(),
        unknown: Some(Box::new(unknown)),
    }
}

/// A validated Qwen-Image-2.1 transformer adapter file (LoRA, DoRA, diffs;
/// `LoraAdapter`). `base` gives a base tensor's shape by its Gufo name, or
/// an empty shape when the tensor does not exist.
pub fn load_adapter(path: &Path, base: impl Fn(&str) -> Vec<usize>) -> Result<Adapter> {
    Adapter::load(path, &schema(base))
}

/// One patch of a registered adapter with its strength (`LoraTerm`).
#[derive(Debug, Clone)]
pub struct Term {
    pub adapter: Arc<Adapter>,
    /// Index into the adapter's patches.
    pub patch: usize,
    pub strength: f32,
}

impl Term {
    pub fn patch(&self) -> &Patch {
        &self.adapter.patches()[self.patch]
    }

    /// The same patch with the same strength.
    pub fn same(&self, other: &Term) -> bool {
        Arc::ptr_eq(&self.adapter, &other.adapter)
            && self.patch == other.patch
            && self.strength == other.strength
    }
}
