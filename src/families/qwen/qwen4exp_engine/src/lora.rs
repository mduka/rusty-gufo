//! Text adapters on the `qwen4exp` engine (Gufo #1538, #1681, #1978, #2039,
//! #2040, #2213; `engine_lora.cpp` and the executor's `LoraSlot`, `LoraAt`,
//! `PassLora` and `SteerOutput`): the sites a GGUF LoRA or a control vector
//! may adapt in each trunk layer and at a separate output head, their
//! registration, the state a target pass applies them with, and the
//! per-selection draft feedback.
//!
//! The draft block (MTP) and the DFlash2 drafter keep their original
//! weights: a pass applies its plan only at trunk layers and the target's
//! own output head, and the adapted target verifies every draft.

use std::sync::Arc;

use gufo_core::gguf::Gguf;
use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration};
use gufo_core::text::{Error, Result};
use gufo_hip::{
    Allocation, DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, F16, IndexSlice,
    IndexSpec, LaunchError, Stream,
};
use gufo_lora::device::{
    DeviceLoraModel, DeviceLoraPlan, LORA_SCRATCH_FLOATS, LowRankRegime, PairRuns,
    SteeringLayerSites, SteeringRows, check_lora_logits, register_device_lora,
    register_device_steering,
};
use gufo_lora::text_adapter::{TextLayout, TextSite};

use crate::config::Config;
use crate::device::{Block, DeviceModel};
use crate::model_traits::LoraSites;
use crate::weights::{MixerKind, ModelTensors, TensorRef};

/// One trunk layer's adapter sites (`Executor::LoraSlot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Slot {
    MixerOut,
    SharedDown,
    RoutedDown,
    AttnQ,
    AttnK,
    AttnV,
    /// Includes the gate on a fused GGUF projection.
    SsmQkv,
    SsmGate,
    SharedGate,
    SharedUp,
}

/// Sites per trunk layer (`kLoraSlots`).
pub const SLOTS: u32 = 10;

/// The site of `slot` in trunk layer `layer` (`LoraSite`).
pub const fn site(layer: u32, slot: Slot) -> usize {
    (layer * SLOTS + slot as u32) as usize
}

/// Steering sites: each trunk layer's single-stream F32 writes before the
/// combines read them, its mixer's then its MoE's (`SteerSite`, Gufo
/// #1978).
pub const fn steer_site(layer: u32, moe: bool) -> usize {
    (2 * layer + moe as u32) as usize
}

/// The output head's site, after every trunk layer's (`OutputLoraSite`,
/// Gufo #2213).
pub const fn output_site(layers: u32) -> usize {
    (layers * SLOTS) as usize
}

/// The sites of every trunk layer and the output head's, a plan's size
/// (`LoraSiteCount`).
pub fn site_count(c: &Config) -> usize {
    output_site(c.num_layers) + 1
}

/// The metadata of a Hadamard-folded (Prism) base, whose rotated residual
/// basis no ordinary adapter matches (`qwen::kHadamardMetadataKeys`, shared
/// with the 27B).
pub const HADAMARD_METADATA_KEYS: [&str; 2] =
    ["prism.hadamard.version", "prism.hadamard.gdn_v_grouped"];

/// The output head's site after `layers` trunk layers, when `enabled` names
/// it and the model binds a separate `output.weight` (`RegisterLora`, Gufo
/// #2213): a tied head binds `token_embd.weight`, and neither name is a site
/// then.
fn output_head_site(enabled: LoraSites, head: &TensorRef, layers: u32) -> Option<TextSite> {
    (enabled.output && head.name == "output.weight").then(|| TextSite {
        name: head.name.clone(),
        id: output_site(layers) as u32,
        layout: TextLayout::Dense,
        inputs: head.cols,
        outputs: head.rows,
        experts: head.experts,
    })
}

/// The architecture an adapter for this engine names.
const ARCHITECTURE: &str = "qwen4exp";

/// What a registration needs of the loaded model, read when it loads: the
/// model's name, the sites its traits enable, whether the base is
/// Hadamard-folded, and the declared sites (`RegisterLora`'s walk over the
/// bound weights).
#[derive(Debug, Clone)]
pub struct LoraBase {
    name: &'static str,
    enabled: LoraSites,
    hadamard: bool,
    sites: Vec<TextSite>,
}

impl LoraBase {
    /// The sites `enabled` declares in every trunk layer of `tensors`, as
    /// bound, and at the output head (`hadamard_folded` from the first
    /// shard's metadata). A fused GGUF qkv+gate projection takes one update
    /// over its stacked rows, which needs the stacked device projection;
    /// without it the layer declares no mixer input.
    pub fn new(
        name: &'static str,
        enabled: LoraSites,
        header: &Gguf<'_>,
        tensors: &ModelTensors,
        device: &DeviceModel,
    ) -> Self {
        let hadamard = HADAMARD_METADATA_KEYS.iter().any(|key| header.metadata(key).is_some());
        let mut sites = Vec::new();
        for (il, (layer, refs)) in device.layers.iter().zip(&tensors.layers).enumerate() {
            let il = il as u32;
            let mut declare = |slot: Slot, w: &TensorRef, rows: u64| {
                sites.push(TextSite {
                    name: w.name.clone(),
                    id: site(il, slot) as u32,
                    layout: if w.experts > 1 { TextLayout::ExpertStack } else { TextLayout::Dense },
                    inputs: w.cols,
                    outputs: rows,
                    experts: w.experts,
                });
            };
            if enabled.mixer_in {
                match &refs.mixer {
                    MixerKind::Attention(a) => {
                        declare(Slot::AttnQ, &a.q, a.q.rows);
                        declare(Slot::AttnK, &a.k, a.k.rows);
                        declare(Slot::AttnV, &a.v, a.v.rows);
                    }
                    MixerKind::Linear(l) if l.qkv.name != l.gate.name => {
                        declare(Slot::SsmQkv, &l.qkv, l.qkv.rows);
                        declare(Slot::SsmGate, &l.gate, l.gate.rows);
                    }
                    // Both views name the same GGUF tensor: its one update
                    // spans the whole row.
                    MixerKind::Linear(l) => {
                        if matches!(&layer.block, Block::Linear(d) if d.ssm_in.is_some()) {
                            declare(Slot::SsmQkv, &l.qkv, l.qkv.rows + l.gate.rows);
                        }
                    }
                }
            }
            if enabled.mixer_out {
                let out = match &refs.mixer {
                    MixerKind::Linear(l) => &l.out,
                    MixerKind::Attention(a) => &a.out,
                };
                declare(Slot::MixerOut, out, out.rows);
            }
            if enabled.shared_gate_up {
                declare(Slot::SharedGate, &refs.moe.shexp_gate, refs.moe.shexp_gate.rows);
                declare(Slot::SharedUp, &refs.moe.shexp_up, refs.moe.shexp_up.rows);
            }
            if enabled.shared_down {
                declare(Slot::SharedDown, &refs.moe.shexp_down, refs.moe.shexp_down.rows);
            }
            if enabled.routed_down {
                declare(Slot::RoutedDown, &refs.moe.down_exps, refs.moe.down_exps.rows);
            }
        }
        sites.extend(output_head_site(enabled, &tensors.output, tensors.layers.len() as u32));
        Self { name, enabled, hadamard, sites }
    }

    /// Whether request adapters can target the model (`SupportsTextLora`):
    /// its traits name sites and its basis is the ordinary one.
    pub fn supported(&self) -> bool {
        self.enabled.any() && !self.hadamard
    }

    /// Whether the routed expert down projections are sites.
    pub fn routed_down(&self) -> bool {
        self.enabled.routed_down
    }

    /// The declared sites, in registration order.
    pub fn sites(&self) -> &[TextSite] {
        &self.sites
    }

    /// `RegisterLora`'s refusals for an adapter at `path`.
    fn check(&self, path: &str) -> Result<()> {
        if !self.enabled.any() {
            return Err(Error::invalid(format!(
                "{path}: {} does not support text LoRA",
                self.name
            )));
        }
        self.check_basis(path)
    }

    /// Names and shapes cannot tell a rotated basis from the ordinary one.
    fn check_basis(&self, path: &str) -> Result<()> {
        if self.hadamard {
            return Err(Error::invalid(format!(
                "{path}: Hadamard-folded {} bases are unsupported",
                self.name
            )));
        }
        Ok(())
    }
}

/// Registers the adapter at `path` against the declared sites
/// (`Model::RegisterLora`).
pub fn register_lora(
    base: &LoraBase,
    model: &DeviceLoraModel,
    stream: &Stream,
    path: &str,
) -> Result<TextLoraRegistration> {
    base.check(path)?;
    register_device_lora(model, stream, path, ARCHITECTURE, &base.sites, &HADAMARD_METADATA_KEYS)
}

/// Registers the control vector at `path` (`Model::RegisterSteering`, Gufo
/// #1978): ablation edits both writes of every trunk layer, addition its
/// MoE write.
pub fn register_steering(
    base: &LoraBase,
    model: &DeviceLoraModel,
    stream: &Stream,
    c: &Config,
    path: &str,
    kind: TextAdapterKind,
) -> Result<TextLoraRegistration> {
    // A Hadamard-folded residual basis is rotated away from the file's
    // directions.
    base.check_basis(path)?;
    let layers: Vec<SteeringLayerSites> = (0..c.num_layers)
        .map(|l| SteeringLayerSites {
            writes: vec![steer_site(l, false) as u32, steer_site(l, true) as u32],
            output: steer_site(l, true) as u32,
        })
        .collect();
    register_device_steering(
        model,
        stream,
        path,
        ARCHITECTURE,
        u64::from(c.hidden_size),
        &layers,
        kind,
    )
}

/// The adapter state of the target pass in progress (`pass_lora_` and its
/// companions): the plan, lent by the session for one pass, the rank
/// scratch of small-row updates, and what the pass's layers record.
#[derive(Default)]
pub(crate) struct PassAdapters {
    /// The plan of the target pass in progress (`pass_lora_`), `None` for a
    /// stock pass. It stays set through a scalar pass's MTP catch-up; the
    /// draft block never applies it ([`crate::forward`]'s `lora_layer`).
    pub plan: Option<DeviceLoraPlan>,
    /// The rank vectors of small-row updates (`kLoraScratchFloats`), shared
    /// by every session since their passes run one at a time; allocated with
    /// the first registered LoRA adapter. Gufo reserves it in every
    /// adapter-capable slot's state.
    pub scratch: Option<DeviceBuffer<f32>>,
    /// Adapted updates that read F16 projection rows (`lora_half_adds_`),
    /// counted so GPU tests can tell the route.
    pub half_adds: u32,
    /// Rows of the last adapted batched forward whose logits were not
    /// finite (`lora_failed_rows_`); empty after a stock one.
    pub failed_rows: Vec<bool>,
    /// One nonfinite flag per logit row of an adapted pass, allocated with
    /// the scratch (`ReadLoraStatus` flags the pass's token rows instead).
    status: Option<DeviceBuffer<u32>>,
    /// The pass folds its plan's steering into the combines that read each
    /// write (`fuse_steer_`, [`PassAdapters::lend`]).
    pub fuse_steer: bool,
    /// The routed IDs of a row window past row 0, copied to the front for
    /// its half-route routed down update ([`PassAdapters::add_indexed_fp16`]),
    /// sized for the widest row set; allocated with the first registration
    /// on a model with routed expert down sites.
    window_ids: Option<DeviceIndices>,
}

/// The routed WMMA down projection's expert runs as its adapted update reads
/// them (`LowRankRuns` of `{routed_bounds, num_experts, rows_slot}`): the
/// row set's routed IDs, of which the window's pairs start at `ids_at`, and
/// the compaction's run bounds and pair slots.
pub(crate) struct HalfRuns<'a> {
    pub ids: &'a DeviceIndices,
    pub ids_at: usize,
    pub regime: LowRankRegime,
    pub offsets: IndexSlice<'a>,
    pub slots: IndexSlice<'a>,
}

/// The launch arguments of a write's steering term as a combine takes it
/// (`hip::SteeringTerm`): its direction, coefficient and mode. A write
/// without one passes [`UNSTEERED`], the stock kernels.
pub(crate) type SteerArgs<'a> = (Option<DeviceSlice<'a, f32>>, f32, bool);

/// The empty steering term of an unsteered write.
pub(crate) const UNSTEERED: SteerArgs<'static> = (None, 0.0, false);

impl PassAdapters {
    /// Allocates the shared rank scratch once (a LoRA registration calls
    /// it, so a server without adapters reserves none).
    /// `rows` bounds the logit rows of one pass.
    pub fn ensure_scratch(
        &mut self,
        stream: &Stream,
        rows: u32,
    ) -> std::result::Result<(), String> {
        if self.scratch.is_none() {
            let scratch = stream
                .alloc_persistent::<f32>(LORA_SCRATCH_FLOATS)
                .map_err(|e| format!("adapter rank scratch: {e}"))?;
            self.scratch = Some(scratch);
        }
        if self.status.is_none() {
            let status = stream
                .alloc_persistent::<u32>(rows.max(1) as usize)
                .map_err(|e| format!("adapter logit status: {e}"))?;
            self.status = Some(status);
        }
        Ok(())
    }

    /// Allocates [`PassAdapters::window_ids`] once: `len` routed IDs of
    /// `spec`, the widest row set's (token, slot) pairs.
    pub fn ensure_window_ids(
        &mut self,
        stream: &Stream,
        len: usize,
        spec: IndexSpec,
    ) -> std::result::Result<(), String> {
        if self.window_ids.is_none() {
            let error = |e: gufo_hip::HipError| format!("adapter window IDs: {e}");
            let buffer = stream.alloc_persistent::<u32>(len.max(1)).map_err(error)?;
            self.window_ids = Some(stream.zeroed_indices_with(buffer, spec).map_err(error)?);
        }
        Ok(())
    }

    /// Which of `rows` adapted logit rows of `vocab` values hold a value
    /// that is not finite (`ReadLoraStatus` and its read once the pass
    /// synchronized): flagged on the device, downloaded after the pass's
    /// work on `stream`.
    pub fn nonfinite_rows(
        &mut self,
        stream: &Stream,
        logits: DeviceSlice<'_, f32>,
        rows: u32,
        vocab: u32,
    ) -> std::result::Result<Vec<bool>, String> {
        let status = self.status.as_mut().ok_or("adapter logit status is not allocated")?;
        let rows = rows as usize;
        if rows > status.len() {
            return Err("adapted logit rows exceed the status rows".into());
        }
        let failed = |e: &dyn std::fmt::Display| format!("adapter status: {e}");
        stream.fill_bytes(status.slice_mut(0..rows), 0).map_err(|e| failed(&e))?;
        check_lora_logits(stream, logits, status.slice_mut(0..rows), rows, vocab as usize)
            .map_err(|e| failed(&e))?;
        let mut flags = vec![0u32; rows];
        stream.download(status.slice(0..rows), &mut flags).map_err(|e| failed(&e))?;
        Ok(flags.into_iter().map(|flag| flag != 0).collect())
    }

    /// Lends the target pass `plan` (`PassLora`); with `fuse` (a
    /// single-session forward) a plan whose steering folds into the
    /// combines does so ([`fuses_steering`]).
    pub fn lend(&mut self, plan: Option<DeviceLoraPlan>, fuse: bool) {
        self.fuse_steer = fuse && plan.as_ref().is_some_and(fuses_steering);
        self.plan = plan;
    }

    /// Takes the lent plan back.
    pub fn take(&mut self) -> Option<DeviceLoraPlan> {
        self.fuse_steer = false;
        self.plan.take()
    }

    /// The launch arguments of the term at steering `site` for a combine
    /// that reads the write (`SoleSteer`); none without a site.
    pub fn fused_term(&self, site: Option<usize>) -> SteerArgs<'_> {
        match site.and_then(|site| self.plan.as_ref()?.sole_steer(site)) {
            Some(term) => (Some(term.v), term.coefficient, term.ablate),
            None => UNSTEERED,
        }
    }

    /// Whether the pass's plan updates `site`.
    pub fn updates(&self, site: usize) -> bool {
        self.plan.as_ref().is_some_and(|plan| plan.has_updates(site))
    }

    /// Whether the pass's plan steers the trunk's writes (`Steering`).
    pub fn steering(&self) -> bool {
        self.plan.as_ref().is_some_and(DeviceLoraPlan::steering)
    }

    /// Steers `rows` hidden-width rows of `y` in place at the steering
    /// `site` (`Steer`).
    pub fn steer(
        &self,
        stream: &Stream,
        site: usize,
        y: DeviceSliceMut<'_, f32>,
        rows: u32,
        width: usize,
    ) -> std::result::Result<(), LaunchError> {
        match &self.plan {
            Some(plan) => plan.steer(stream, site, y, SteeringRows { count: rows, stride: width }),
            None => Ok(()),
        }
    }

    /// The scratch allocation, for a fork that runs updates on its side.
    pub fn scratch_allocation(&self) -> Option<&Arc<Allocation>> {
        self.scratch.as_ref().map(DeviceBuffer::allocation)
    }

    /// `y += update(x)` at `site` for `rows` FP32 rows, `pitch` floats apart
    /// (the site's outputs when `None`) (`DeviceLoraPlan::Add`).
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, f32>,
        y: DeviceSliceMut<'_, f32>,
        rows: u32,
        regime: LowRankRegime,
        pitch: Option<u32>,
    ) -> std::result::Result<(), LaunchError> {
        let Self { plan, scratch, .. } = self;
        let Some(plan) = plan.as_ref() else {
            return Ok(());
        };
        let scratch = scratch.as_mut().map(DeviceBuffer::as_mut_slice);
        plan.add(stream, site, x, y, rows as usize, regime, scratch, pitch)
    }

    /// `y += update(x)` at the expert-stack `site` for `rows` F32 rows in
    /// (token, slot) order, row r through the factors of expert
    /// `experts[r]` (`AddIndexed`, Gufo #1681).
    #[allow(clippy::too_many_arguments)]
    pub fn add_indexed(
        &self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, f32>,
        y: DeviceSliceMut<'_, f32>,
        rows: u32,
        experts: IndexSlice<'_>,
    ) -> std::result::Result<(), LaunchError> {
        match &self.plan {
            Some(plan) => plan.add_indexed(stream, site, x, y, rows as usize, experts, None),
            None => Ok(()),
        }
    }

    /// [`PassAdapters::add_indexed`] on IEEE half rows with the expert runs
    /// of the routed WMMA GEMMs (`AddIndexedFp16`, Gufo #1964); counts the
    /// half route. The runs name pairs below the row set's capacity, the
    /// bound of the compaction's slots, so `x`, `y` and the pairs' experts
    /// span that capacity as the GEMMs' rows do: a window past row 0 reads
    /// its IDs from the front of [`PassAdapters::window_ids`].
    pub fn add_indexed_fp16(
        &mut self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, F16>,
        y: DeviceSliceMut<'_, F16>,
        rows: u32,
        runs: &HalfRuns<'_>,
    ) -> std::result::Result<(), LaunchError> {
        let Self { plan, half_adds, window_ids, .. } = self;
        let Some(plan) = plan.as_ref() else {
            return Ok(());
        };
        let pairs = runs.ids.len();
        let experts = if runs.ids_at == 0 {
            runs.ids.view()
        } else {
            let front = window_ids.as_mut().ok_or(LaunchError::InvalidArgument {
                param: "experts",
                reason: "a routed window past row 0 without the adapters' window IDs",
            })?;
            if front.len() < pairs {
                return Err(LaunchError::ExtentTooShort {
                    param: "experts",
                    required: pairs,
                    actual: front.len(),
                });
            }
            let window = runs.ids_at..runs.ids_at + rows as usize;
            stream.copy_indices(runs.ids.slice(window), front, 0).map_err(LaunchError::Hip)?;
            front.slice(0..pairs)
        };
        *half_adds += 1;
        let runs = PairRuns {
            experts,
            weights: None,
            regime: runs.regime,
            offsets: runs.offsets,
            slots: runs.slots,
        };
        plan.add_indexed_fp16(stream, site, x, y, rows as usize, &runs)
    }

    /// [`PassAdapters::add`] from IEEE half input rows (`AddFp16`); counts
    /// the half route.
    #[allow(clippy::too_many_arguments)]
    pub fn add_fp16(
        &mut self,
        stream: &Stream,
        site: usize,
        x: DeviceSlice<'_, F16>,
        y: DeviceSliceMut<'_, f32>,
        rows: u32,
        regime: LowRankRegime,
        pitch: Option<u32>,
    ) -> std::result::Result<(), LaunchError> {
        let Self { plan, scratch, half_adds, .. } = self;
        let Some(plan) = plan.as_ref() else {
            return Ok(());
        };
        *half_adds += 1;
        let scratch = scratch.as_mut().map(DeviceBuffer::as_mut_slice);
        plan.add_fp16(stream, site, x, y, rows as usize, regime, scratch, pitch)
    }
}

/// The shared expert's gate and up sites a pass's plan updates
/// (`HasSharedInputLora`, Gufo #2040): they land before SwiGLU, so such a
/// layer takes the separate projections.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SharedInputs {
    pub gate: Option<usize>,
    pub up: Option<usize>,
}

impl SharedInputs {
    pub fn any(self) -> bool {
        self.gate.is_some() || self.up.is_some()
    }
}

/// Whether a pass under `plan` folds its steering into the combines that
/// read each write, so the deferred epilogues and fused combines stay on
/// (`FusesSteering`, Gufo #2070): a steering plan with one term per site.
/// Its LoRA updates, if any, keep their eager kernels; a zero update then
/// leaves the steered route unchanged.
pub(crate) fn fuses_steering(plan: &DeviceLoraPlan) -> bool {
    plan.steering() && plan.one_steer_per_site()
}

/// The failure of an adapted target pass whose logits are not finite
/// (`ReportNonfiniteLora`'s message in the executor).
pub const NONFINITE_LOGITS: &str = "adapted target produced nonfinite logits";

/// The regime of a pass of `matrix` rows (`LoraRegime`): matrix rows for
/// prefill and wide batches, small rows for decode and verification.
pub(crate) fn regime(matrix: bool) -> LowRankRegime {
    if matrix { LowRankRegime::Matrix } else { LowRankRegime::SmallRows }
}

/// Feedback that depends on the adapter selection, per selection identity
/// (`hip::SelectionFeedback`): the four most recent selections keep their
/// own, each starting from a fresh copy.
#[derive(Debug, Clone)]
pub(crate) struct SelectionFeedback<T: Clone> {
    fresh: T,
    /// Most recent first.
    recent: Vec<(Vec<u8>, T)>,
}

impl<T: Clone> SelectionFeedback<T> {
    const KEPT: usize = 4;

    pub fn new(fresh: T) -> Self {
        Self { fresh, recent: Vec::new() }
    }

    /// The feedback of `selection` (a plan's identity) without making it
    /// the most recent, after a [`SelectionFeedback::get`] did: a fresh
    /// copy's when it has none.
    pub fn peek(&self, selection: &[u8]) -> &T {
        self.recent.iter().find(|(key, _)| key == selection).map_or(&self.fresh, |(_, value)| value)
    }

    /// The feedback of `selection` (a plan's identity), made most recent.
    pub fn get(&mut self, selection: &[u8]) -> &mut T {
        match self.recent.iter().position(|(key, _)| key == selection) {
            Some(at) => {
                let entry = self.recent.remove(at);
                self.recent.insert(0, entry);
            }
            None => {
                self.recent.insert(0, (selection.to_vec(), self.fresh.clone()));
                self.recent.truncate(Self::KEPT);
            }
        }
        &mut self.recent[0].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sites_number_each_layer_s_slots_in_upstream_order() {
        assert_eq!(site(0, Slot::MixerOut), 0);
        assert_eq!(site(0, Slot::SharedDown), 1);
        assert_eq!(site(0, Slot::RoutedDown), 2);
        assert_eq!(site(0, Slot::SharedUp), 9);
        assert_eq!(site(3, Slot::AttnQ), 33);
        assert_eq!(steer_site(5, false), 10);
        assert_eq!(steer_site(5, true), 11);
    }

    /// A separate `output.weight` is one dense site after every trunk
    /// layer's, from hidden width to vocabulary; a tied head (bound to
    /// `token_embd.weight`) or traits without it declare none, so an
    /// adapter naming either tensor has no declared site (Gufo #2213).
    #[test]
    fn only_a_separate_output_head_is_a_site() {
        let head = |name: &str| TensorRef {
            name: name.into(),
            ty: gufo_formats::GgmlType::Q8_0,
            cols: 2048,
            rows: 151_936,
            experts: 1,
            shard: 0,
            offset: 0,
            bytes: 0,
        };
        let enabled = LoraSites { output: true, ..LoraSites::default() };
        assert!(enabled.any());
        let declared = output_head_site(enabled, &head("output.weight"), 40).unwrap();
        assert_eq!(declared.name, "output.weight");
        assert_eq!((declared.id, declared.layout), (400, TextLayout::Dense));
        assert_eq!((declared.inputs, declared.outputs, declared.experts), (2048, 151_936, 1));
        assert_eq!(output_site(40), site(39, Slot::SharedUp) + 1);
        assert!(output_head_site(enabled, &head("token_embd.weight"), 40).is_none());
        let trunk = LoraSites { mixer_in: true, ..LoraSites::default() };
        assert!(output_head_site(trunk, &head("output.weight"), 40).is_none());
    }

    #[test]
    fn selection_feedback_keeps_the_four_most_recent() {
        let mut feedback = SelectionFeedback::new(0u32);
        *feedback.get(b"a") += 1;
        *feedback.get(b"b") += 2;
        assert_eq!(*feedback.get(b"a"), 1);
        for key in [b"c", b"d", b"e"] {
            *feedback.get(key) += 5;
        }
        // "b" was the least recent of five: it starts again.
        assert_eq!(*feedback.get(b"b"), 0);
        assert_eq!(*feedback.get(b"e"), 5);
    }
}
