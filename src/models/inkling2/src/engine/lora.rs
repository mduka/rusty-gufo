//! Text adapters on the looped target (Gufo #1537, #1960, #1964, #1968,
//! #1978, #2070; `engine.{hpp,cpp}`'s `RegisterLora`, `RegisterSteering`,
//! `InstallLora` and the sites): the token embedding, and per physical
//! block the attention output and the routed experts' down projection,
//! which a core block applies on each of its loop passes. Steering shares
//! the attention and expert sites: ablation projects both writes, addition
//! lands on the attention write.
//!
//! Where this port differs: the rank scratch of small-row updates, the
//! per-row status words of an adapted step and the steering scales are the
//! engine's, made at the first registration (upstream reserves the scratch
//! in every session and the rest in the engine, adapters or not); a step's
//! updates run in its stream order, so sessions can share them. The status
//! words are their own (upstream reuses the step's token words).

use std::sync::Arc;

use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration, TextLoraSelection};
use gufo_core::text::{Error as TextError, Result as TextResult};
use gufo_hip::{DeviceBuffer, PinnedBuffer, Stream};
use gufo_lora::device::{
    DeviceLoraModel, DeviceLoraPlan, LORA_SCRATCH_FLOATS, SteeringLayerSites, register_device_lora,
    register_device_steering,
};
use gufo_lora::text_adapter::{TextLayout, TextSite};

use super::{Engine, MAX_B, Result, Session, scratch};
use crate::config::{Inkling2Config, PHYS_LAYERS};
use crate::state_layout::UBATCH;

const _: () = assert!(super::MAX_VERIFY_ROWS <= LORA_SCRATCH_FLOATS / 512);
const _: () = assert!(MAX_B <= LORA_SCRATCH_FLOATS / 512);

/// The site of block `block`'s attention output (`AttentionSite`).
pub(crate) const fn attention_site(block: usize) -> usize {
    block * 2
}

/// The site of block `block`'s routed experts' down projection
/// (`ExpertSite`).
pub(crate) const fn expert_site(block: usize) -> usize {
    block * 2 + 1
}

/// The token embedding's site (`kEmbeddingSite`).
pub(crate) const EMBEDDING_SITE: usize = 2 * PHYS_LAYERS;

/// Sites of a plan (`kEmbeddingSite + 1`).
pub(crate) const SITE_COUNT: usize = EMBEDDING_SITE + 1;

/// The token written for a row whose adapted logits are not finite
/// (`CheckLoraLogits`).
pub(crate) const NONFINITE_ROW: u32 = u32::MAX;

/// Whether `plan` runs the stock route with its steering fused into the
/// kernels that read each write (`FusesSteering`): it only steers, one term
/// per site.
pub(crate) fn fuses_steering(plan: &DeviceLoraPlan) -> bool {
    plan.steering_only() && plan.one_steer_per_site()
}

/// What adapted steps need beyond a stock one: the rank vectors of
/// small-row updates (`lora_scratch_`, [`LORA_SCRATCH_FLOATS`]), each
/// row's logit status (`h_lora_status`), and the steering scales of a
/// decode step's attention and expert writes (`d_steer_scale`, `[2][B]`)
/// and of a prefill ubatch's write (`p_steer_scale`).
pub(crate) struct LoraScratch {
    pub rank: DeviceBuffer<f32>,
    pub status: DeviceBuffer<u32>,
    pub status_host: PinnedBuffer<u32>,
    pub steer_decode: DeviceBuffer<f32>,
    pub steer_prefill: DeviceBuffer<f32>,
}

impl LoraScratch {
    fn new(stream: &Stream) -> Result<Self> {
        Ok(Self {
            rank: scratch::alloc(stream, LORA_SCRATCH_FLOATS)?,
            status: scratch::alloc(stream, MAX_B)?,
            status_host: PinnedBuffer::zeroed(MAX_B).map_err(|e| {
                super::Error::Failed(format!("inkling2: cannot allocate pinned memory: {e}"))
            })?,
            steer_decode: scratch::alloc(stream, 2 * MAX_B)?,
            steer_prefill: scratch::alloc(stream, UBATCH as usize)?,
        })
    }
}

/// The declared sites of a model (`RegisterLora`'s list).
pub(crate) fn sites(c: &Inkling2Config) -> Vec<TextSite> {
    let embd = u64::from(c.n_embd);
    let mut sites = Vec::with_capacity(2 * c.n_phys as usize + 1);
    for block in 0..c.n_phys as usize {
        let prefix = format!("blk.{block}");
        sites.push(TextSite {
            name: format!("{prefix}.attn_output.weight"),
            id: attention_site(block) as u32,
            layout: TextLayout::Dense,
            inputs: u64::from(c.n_head) * u64::from(c.head_dim),
            outputs: embd,
            experts: 1,
        });
        sites.push(TextSite {
            name: format!("{prefix}.ffn_down_exps.weight"),
            id: expert_site(block) as u32,
            layout: TextLayout::ExpertStack,
            inputs: u64::from(c.n_ff_expert),
            outputs: embd,
            experts: u64::from(c.n_expert),
        });
    }
    sites.push(TextSite {
        name: "token_embd.weight".into(),
        id: EMBEDDING_SITE as u32,
        layout: TextLayout::Embedding,
        inputs: u64::from(c.n_vocab),
        outputs: embd,
        experts: 1,
    });
    sites
}

/// Each physical block's steering sites (`RegisterSteering`): ablation
/// projects its attention and expert writes in every visit, addition lands
/// on its attention write.
pub(crate) fn steering_layers(c: &Inkling2Config) -> Vec<SteeringLayerSites> {
    (0..c.n_phys as usize)
        .map(|block| {
            let attention = attention_site(block) as u32;
            SteeringLayerSites {
                writes: vec![attention, expert_site(block) as u32],
                output: attention,
            }
        })
        .collect()
}

impl Engine {
    /// The adapter model's identity of the registrations.
    pub fn lora_model(&self) -> &DeviceLoraModel {
        &self.lora_model
    }

    /// The scratch of adapted steps, made with the first adapter.
    fn ensure_lora_scratch(&mut self) -> TextResult<()> {
        if self.lora.is_none() {
            self.lora = Some(
                LoraScratch::new(&self.stream)
                    .map_err(|e| TextError::runtime(format!("inkling2: adapter scratch: {e}")))?,
            );
        }
        Ok(())
    }

    /// Registers the GGUF LoRA at `path` (`RegisterLora`).
    pub fn register_lora(&mut self, path: &str) -> TextResult<TextLoraRegistration> {
        self.ensure_lora_scratch()?;
        let sites = sites(&self.model.config);
        register_device_lora(&self.lora_model, &self.stream, path, &self.architecture, &sites, &[])
    }

    /// Registers the control vector at `path` (`RegisterSteering`).
    pub fn register_steering(
        &mut self,
        path: &str,
        kind: TextAdapterKind,
    ) -> TextResult<TextLoraRegistration> {
        self.ensure_lora_scratch()?;
        let c = &self.model.config;
        register_device_steering(
            &self.lora_model,
            &self.stream,
            path,
            &self.architecture,
            u64::from(c.n_embd),
            &steering_layers(c),
            kind,
        )
    }

    /// Installs `selection` on `s` (`InstallLora`), `None` selecting the
    /// stock model: true when the plan changed, which drops an uncommitted
    /// verification (the caller resets a populated session).
    pub fn install_lora(
        &self,
        s: &mut Session,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> TextResult<bool> {
        if s.lora.is_none() && selection.is_none() {
            return Ok(false);
        }
        let changed =
            DeviceLoraPlan::install(&mut s.lora, &self.lora_model, SITE_COUNT, selection)?;
        // Rows verified under the old selection must not commit under the
        // new one.
        if changed {
            s.verify_rows = 0;
            s.verify_row0 = 0;
        }
        Ok(changed)
    }
}

impl Session {
    /// A selection is installed (`adapted`).
    pub fn adapted(&self) -> bool {
        self.lora.is_some()
    }

    /// The installed selection's digest (`selection_identity`); empty
    /// without one.
    pub fn selection_identity(&self) -> &[u8] {
        self.lora.as_ref().map_or(&[], DeviceLoraPlan::identity)
    }

    /// Whether both sessions run the same arithmetic (`SameSelection`).
    pub fn same_selection(&self, other: &Session) -> bool {
        DeviceLoraPlan::compatible(self.lora.as_ref(), other.lora.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every block's two sites, then the embedding, numbered as upstream.
    #[test]
    fn sites_follow_the_blocks_then_the_embedding() {
        let c = Inkling2Config::default();
        let sites = sites(&c);
        assert_eq!(sites.len(), SITE_COUNT);
        assert_eq!(sites[0].name, "blk.0.attn_output.weight");
        assert_eq!((sites[0].id, sites[0].inputs, sites[0].outputs), (0, 3072, 2304));
        assert_eq!(sites[1].name, "blk.0.ffn_down_exps.weight");
        assert_eq!((sites[1].id, sites[1].inputs, sites[1].experts), (1, 1152, 128));
        assert_eq!(sites[47].name, "blk.23.ffn_down_exps.weight");
        let embd = &sites[48];
        assert_eq!((embd.name.as_str(), embd.id, embd.inputs), ("token_embd.weight", 48, 201_024));
        assert_eq!(embd.layout, TextLayout::Embedding);
        let layers = steering_layers(&c);
        assert_eq!(layers.len(), 24);
        assert_eq!(layers[3], SteeringLayerSites { writes: vec![6, 7], output: 6 });
    }
}
