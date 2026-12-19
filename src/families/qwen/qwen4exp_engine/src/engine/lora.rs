//! Request adapters on the target (`engine_lora.cpp`, Gufo #1538):
//! registration, a session's installed selection and the draft policies
//! kept apart per selection.

use gufo_core::text::lora::{TextAdapterKind, TextLoraRegistration, TextLoraSelection};

use super::*;

impl Session {
    /// Digest of the installed adapter selection, empty for stock
    /// (`LoraIdentity`): snapshots carry it and restore only under the same
    /// selection.
    pub fn lora_identity(&self) -> &[u8] {
        self.native.lora.as_ref().map_or(&[], DeviceLoraPlan::identity)
    }

    /// Whether one pass may run both sessions: equivalent adapter selections
    /// share the target projections (`DeviceLoraPlan::Compatible`).
    pub(super) fn same_target(&self, other: &Session) -> bool {
        DeviceLoraPlan::compatible(self.native.lora.as_ref(), other.native.lora.as_ref())
    }
}

impl Model {
    /// Whether request adapters can target the model (`SupportsTextLora`).
    pub fn supports_text_lora(&self) -> bool {
        self.lora.supported()
    }

    /// Adapted updates so far that read F16 projection rows
    /// (`lora_half_adds_`), so GPU checks can report the route.
    pub fn lora_half_adds(&self) -> u32 {
        self.executor.core.lora.half_adds
    }

    /// The sites a registered adapter may update, in registration order.
    pub fn lora_sites(&self) -> &[gufo_lora::text_adapter::TextSite] {
        self.lora.sites()
    }

    /// The device adapters' owner, which selection plans are built against
    /// (`LoraModel`).
    pub fn lora_model(&self) -> &gufo_lora::device::DeviceLoraModel {
        &self.lora_model
    }

    /// Registers the GGUF LoRA at `path` against the trunk sites the model's
    /// traits enable (`RegisterLora`). The first registration allocates the
    /// adapter scratch every session's passes share, and with routed expert
    /// down sites the routed IDs of a row window past row 0.
    pub fn register_lora(&mut self, path: &str) -> gufo_core::text::Result<TextLoraRegistration> {
        if self.lora.supported() {
            self.executor.ensure_lora_scratch().map_err(gufo_core::text::Error::runtime)?;
            if self.lora.routed_down() {
                self.executor.ensure_lora_window_ids().map_err(gufo_core::text::Error::runtime)?;
            }
        }
        crate::lora::register_lora(&self.lora, &self.lora_model, self.executor.stream(), path)
    }

    /// Registers the control vector at `path` (`RegisterSteering`, Gufo
    /// #1978). A single-session pass folds its terms into the combines that
    /// read the trunk's writes (Gufo #2070), a batch applies them to the
    /// writes; the logit check of adapted passes takes the scratch.
    pub fn register_steering(
        &mut self,
        path: &str,
        kind: TextAdapterKind,
    ) -> gufo_core::text::Result<TextLoraRegistration> {
        if self.lora.supported() {
            self.executor.ensure_lora_scratch().map_err(gufo_core::text::Error::runtime)?;
        }
        crate::lora::register_steering(
            &self.lora,
            &self.lora_model,
            self.executor.stream(),
            self.executor.config(),
            path,
            kind,
        )
    }

    /// Installs `selection` on `s`, `None` selecting stock (`InstallLora`):
    /// true when the plan changed. An equivalent selection keeps the
    /// installed plan. A changed one invalidates a populated context, whose
    /// frontier holds only under its own identity, and starts the request's
    /// own draft feedback again: a restored snapshot skips the sync.
    pub fn install_lora(
        &self,
        s: &mut Session,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<bool, String> {
        if s.native.lora.is_none() && selection.is_none() {
            return Ok(false);
        }
        let changed = DeviceLoraPlan::install(
            &mut s.native.lora,
            &self.lora_model,
            crate::lora::site_count(self.executor.config()),
            selection,
        )
        .map_err(|e| e.message().to_string())?;
        if changed {
            if !s.tokens.is_empty() {
                s.valid = false;
            }
            s.begin_d2_request();
        }
        Ok(changed)
    }

    /// The batched draft policy of a target under `s`'s selection
    /// (`BatchPolicy`): the stock one, or the selection's own. Shared by
    /// the model's sessions, as the stock policy is.
    pub(super) fn batch_policy(&mut self, s: &Session) -> &mut BatchController {
        match &s.native.lora {
            Some(plan) => self.adapted_batch_policy.get(plan.identity()),
            None => &mut self.batch_policy,
        }
    }
}
