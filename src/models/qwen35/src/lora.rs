//! Text adapters on the `qwen35` engine (Gufo #1536, #1978, #2036, #2037,
//! #2070; `src/models/qwen/hip/lora.{hpp,cpp}`): the sites a GGUF LoRA may
//! adapt, their registration, and the helpers the passes apply them with.
//!
//! Each layer has [`SLOTS`] sites. Attention layers declare the attention
//! input slots, recurrent layers the recurrent ones; both declare the mixer
//! output and all three FFN projections. Steering sites share the numbering:
//! both residual writes of a layer are ablated, and addition lands on its
//! FFN down write (the layer's output).

use gufo_core::gguf::Gguf;
use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration};
use gufo_core::text::{Error, Result};
use gufo_hip::{DeviceSlice, DeviceSliceMut, LaunchError, Stream};
use gufo_lora::device::{
    DeviceLoraModel, DeviceLoraPlan, LowRankRegime, SteeringLayerSites, SteeringRows,
    register_device_lora, register_device_steering,
};
use gufo_lora::text_adapter::{TextLayout, TextSite};

use crate::config::ModelConfig;

/// One layer's adapter sites (`LoraSlot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Slot {
    MixerOut,
    FfnDown,
    AttnQ,
    AttnK,
    AttnV,
    SsmQkv,
    SsmGate,
    SsmAlpha,
    SsmBeta,
    FfnGate,
    FfnUp,
}

/// Sites per layer (`kLoraSlots`).
pub const SLOTS: u32 = 11;

/// The site of `slot` in `layer` (`LoraSite`).
pub const fn site(layer: u32, slot: Slot) -> usize {
    (layer * SLOTS + slot as u32) as usize
}

/// The metadata of a Hadamard-folded base (`kHadamardMetadataKeys`), whose
/// rotated residual basis no ordinary adapter matches.
pub const HADAMARD_METADATA_KEYS: [&str; 2] =
    ["prism.hadamard.version", "prism.hadamard.gdn_v_grouped"];

/// What a registration needs of the loaded file, read when it loads: its
/// architecture, whether it is Hadamard-folded and its declared sites
/// (`Sites` reads them from the GGUF reader at registration).
#[derive(Debug, Clone)]
pub struct LoraBase {
    pub architecture: String,
    hadamard: bool,
    /// The sites in declaration order, or the message of the first
    /// projection that cannot carry factors (without the adapter's path).
    sites: std::result::Result<Vec<TextSite>, String>,
}

impl LoraBase {
    /// The sites of `gguf`'s projections (`Sites`): each slot takes the
    /// first of its tensor names the file has, as the loader does.
    pub fn read(gguf: &Gguf<'_>, c: &ModelConfig) -> Self {
        let architecture = gguf
            .string("general.architecture")
            .map(|name| String::from_utf8_lossy(name).into_owned())
            .unwrap_or_default();
        let hadamard = HADAMARD_METADATA_KEYS.iter().any(|key| gguf.metadata(key).is_some());
        Self { architecture, hadamard, sites: declare(gguf, c) }
    }

    /// The declared sites for an adapter at `path`, with `Sites`' refusals.
    pub fn sites(&self, path: &str) -> Result<&[TextSite]> {
        if self.hadamard {
            return Err(Error::invalid(format!(
                "{path}: Hadamard-folded Qwen base is unsupported"
            )));
        }
        self.sites.as_deref().map_err(|message| Error::invalid(format!("{path}: {message}")))
    }
}

fn declare(gguf: &Gguf<'_>, c: &ModelConfig) -> std::result::Result<Vec<TextSite>, String> {
    let hidden = u64::from(c.hidden_size);
    let mut sites = Vec::with_capacity((c.num_layers * 8) as usize);
    for i in 0..c.num_layers {
        let prefix = format!("blk.{i}.");
        let mut declare = |slot: Slot, names: &[&str], inputs: u64, outputs: u64| {
            for name in names {
                let Some(tensor) = gguf.tensor(&format!("{prefix}{name}")) else {
                    continue;
                };
                let d = &tensor.dims;
                if d.len() != 2
                    || d[0] != inputs
                    || d[1] != outputs
                    || u32::try_from(inputs).is_err()
                    || u32::try_from(outputs).is_err()
                    || !inputs.is_multiple_of(4)
                    || !outputs.is_multiple_of(4)
                {
                    return Err(format!(
                        "{prefix}{name} requires aligned dense projection dimensions"
                    ));
                }
                sites.push(TextSite {
                    name: format!("{prefix}{name}"),
                    id: site(i, slot) as u32,
                    layout: TextLayout::Dense,
                    inputs,
                    outputs,
                    experts: 1,
                });
                return Ok(());
            }
            Err(format!("{prefix}{} projection is missing", names[0]))
        };
        if c.is_full_attention(i) {
            let kv = u64::from(c.kv_size());
            let attention = u64::from(c.attention_size());
            // attn_q carries each head's query and output gate, interleaved.
            declare(Slot::AttnQ, &["attn_q.weight", "wq.weight"], hidden, 2 * attention)?;
            declare(Slot::AttnK, &["attn_k.weight", "wk.weight"], hidden, kv)?;
            declare(Slot::AttnV, &["attn_v.weight", "wv.weight"], hidden, kv)?;
            declare(
                Slot::MixerOut,
                &["attn_output.weight", "attn_out.weight", "wo.weight"],
                attention,
                hidden,
            )?;
        } else {
            let inner = u64::from(c.ssm_inner_size);
            let rank = u64::from(c.ssm_time_step_rank);
            declare(
                Slot::SsmQkv,
                &["attn_qkv.weight", "wqkv.weight"],
                hidden,
                u64::from(c.ssm_qkv_size()),
            )?;
            declare(Slot::SsmGate, &["attn_gate.weight", "wqkv_gate.weight"], hidden, inner)?;
            declare(Slot::SsmAlpha, &["ssm_alpha.weight"], hidden, rank)?;
            declare(Slot::SsmBeta, &["ssm_beta.weight"], hidden, rank)?;
            declare(Slot::MixerOut, &["ssm_out.weight"], inner, hidden)?;
        }
        let ffn = u64::from(c.intermediate_size);
        declare(Slot::FfnGate, &["ffn_gate.weight"], hidden, ffn)?;
        declare(Slot::FfnUp, &["ffn_up.weight"], hidden, ffn)?;
        declare(Slot::FfnDown, &["ffn_down.weight"], ffn, hidden)?;
    }
    Ok(sites)
}

/// Registers the adapter at `path` (`RegisterQwenLora`).
pub fn register_lora(
    base: &LoraBase,
    model: &DeviceLoraModel,
    stream: &Stream,
    path: &str,
) -> Result<TextLoraRegistration> {
    let sites = base.sites(path)?;
    register_device_lora(model, stream, path, &base.architecture, sites, &HADAMARD_METADATA_KEYS)
}

/// Registers the control vector at `path` (`RegisterQwenSteering`). The
/// site list rejects Hadamard-folded bases, whose residual basis is
/// rotated, and checks every layer's write projections.
pub fn register_steering(
    base: &LoraBase,
    model: &DeviceLoraModel,
    stream: &Stream,
    c: &ModelConfig,
    path: &str,
    kind: TextAdapterKind,
) -> Result<TextLoraRegistration> {
    base.sites(path)?;
    let layers: Vec<SteeringLayerSites> = (0..c.num_layers)
        .map(|l| SteeringLayerSites {
            writes: vec![site(l, Slot::MixerOut) as u32, site(l, Slot::FfnDown) as u32],
            output: site(l, Slot::FfnDown) as u32,
        })
        .collect();
    register_device_steering(
        model,
        stream,
        path,
        &base.architecture,
        u64::from(c.hidden_size),
        &layers,
        kind,
    )
}

/// Sites of every layer (`kLoraSlots * num_layers`), the plan's size.
pub fn site_count(c: &ModelConfig) -> usize {
    (SLOTS * c.num_layers) as usize
}

/// Whether `layer`'s FFN gate or up projection is adapted (`HasFfnInputs`).
pub fn has_ffn_inputs(plan: &DeviceLoraPlan, layer: u32) -> bool {
    plan.has_updates(site(layer, Slot::FfnGate)) || plan.has_updates(site(layer, Slot::FfnUp))
}

/// Whether `layer`'s alpha or beta projection is adapted: the packed
/// controls GEMV then stays off, so each control keeps its own rows.
pub fn has_control_inputs(plan: &DeviceLoraPlan, layer: u32) -> bool {
    plan.has_updates(site(layer, Slot::SsmAlpha)) || plan.has_updates(site(layer, Slot::SsmBeta))
}

/// The updates of a plan in one pass: the plan, its regime and the shared
/// rank scratch of small-row updates (`DeviceLoraPlan` with its slot
/// scratch).
pub(crate) struct Adapted<'p> {
    pub(crate) plan: &'p DeviceLoraPlan,
    pub(crate) scratch: Option<DeviceSliceMut<'p, f32>>,
}

impl Adapted<'_> {
    /// `y += update(x)` at `slot` of `layer` for `rows` rows (`Add`); a
    /// site without updates launches nothing.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add(
        &mut self,
        s: &Stream,
        layer: u32,
        slot: Slot,
        x: DeviceSlice<'_, f32>,
        y: DeviceSliceMut<'_, f32>,
        rows: usize,
        regime: LowRankRegime,
    ) -> std::result::Result<(), LaunchError> {
        let site = site(layer, slot);
        if !self.plan.has_updates(site) {
            return Ok(());
        }
        let scratch = self.scratch.as_mut().map(|s| s.reborrow());
        self.plan.add(s, site, x, y, rows, regime, scratch, None)
    }

    /// [`Self::add`] from IEEE half input rows (`AddFp16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_fp16(
        &mut self,
        s: &Stream,
        layer: u32,
        slot: Slot,
        x: DeviceSlice<'_, gufo_hip::F16>,
        y: DeviceSliceMut<'_, f32>,
        rows: usize,
        regime: LowRankRegime,
    ) -> std::result::Result<(), LaunchError> {
        let site = site(layer, slot);
        if !self.plan.has_updates(site) {
            return Ok(());
        }
        let scratch = self.scratch.as_mut().map(|s| s.reborrow());
        self.plan.add_fp16(s, site, x, y, rows, regime, scratch, None)
    }
}

/// `hidden += steer(update)` for `rows` hidden-width rows at a steered site
/// of `plan`, in one fused pass (`SteerResidual`); `false`, launching
/// nothing, without a plan or when the site is not steered: the caller then
/// adds as usual.
pub(crate) fn steer_residual(
    plan: Option<&DeviceLoraPlan>,
    s: &Stream,
    site: usize,
    hidden: DeviceSliceMut<'_, f32>,
    update: DeviceSliceMut<'_, f32>,
    rows: usize,
    width: usize,
) -> std::result::Result<bool, LaunchError> {
    match plan {
        Some(plan) => plan.steer_residual_add(
            s,
            site,
            hidden,
            update,
            SteeringRows { count: rows as u32, stride: width },
        ),
        None => Ok(false),
    }
}

/// [`steer_residual`] of one decode row followed by the RMS norm of the
/// updated row into `normed`, in one pass (`SteerResidualNorm`,
/// `LaunchSteerResidualRMSNorm`): a decode row's residual add and the norm
/// that reads it. `false`, launching nothing, as [`steer_residual`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn steer_residual_norm(
    plan: Option<&DeviceLoraPlan>,
    s: &Stream,
    site: usize,
    hidden: DeviceSliceMut<'_, f32>,
    mut update: DeviceSliceMut<'_, f32>,
    weight: DeviceSlice<'_, f32>,
    normed: DeviceSliceMut<'_, f32>,
    width: usize,
    eps: f32,
) -> std::result::Result<bool, LaunchError> {
    let Some(plan) = plan.filter(|plan| plan.steers(site)) else {
        return Ok(false);
    };
    let rows = SteeringRows { count: 1, stride: width };
    let Some(term) = plan.fuse_steer(s, site, update.reborrow(), rows)? else {
        return Ok(false);
    };
    gufo_qwen_kernels::steer_residual_rms_norm(
        s,
        hidden,
        update.as_const(),
        term.v,
        term.coefficient,
        term.ablate,
        weight,
        normed,
        width,
        eps,
    )?;
    Ok(true)
}

/// Steers `rows` hidden-width rows in place at `site` (`SteerRows`).
pub(crate) fn steer_rows(
    plan: &DeviceLoraPlan,
    s: &Stream,
    site: usize,
    y: DeviceSliceMut<'_, f32>,
    rows: usize,
    width: usize,
) -> std::result::Result<(), LaunchError> {
    plan.steer(s, site, y, SteeringRows { count: rows as u32, stride: width })
}
