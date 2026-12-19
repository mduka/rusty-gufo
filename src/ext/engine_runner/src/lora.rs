//! The engine's text adapters on the host's slots (`TextLoraCapability` of
//! Gufo's runners, #1536, #1978): registrations go to the engine; an
//! install that changes a populated slot's selection resets its
//! continuation, whose rows were computed under the other selection.

use std::sync::Arc;

use gufo_core::text::lora::{
    TextAdapterKind, TextLoraCapability, TextLoraRegistration, TextLoraSelection,
};
use gufo_core::text::{Error, Result, TextModelRunner};
use gufo_ext_llm::{Engine, EngineLora, EngineState};

use crate::runner::EngineRunner;
use crate::slot::{EngineSlot, invalidate_slot};

impl<E: Engine> EngineRunner<E> {
    fn lora(&self) -> Result<&dyn EngineLora<E::State>> {
        self.engine().text_lora().ok_or_else(|| Error::logic("engine has no text adapters"))
    }
}

/// Resets a slot's continuation (`ResetContinuation`): through the cache
/// when the slot is one of its slots, else the engine state alone. False
/// when the cache cannot reset it now.
fn reset_continuation<E: Engine>(slot: &mut EngineSlot<E>) -> bool {
    slot.component.settle_engine_reads();
    slot.component.fence.clear();
    if slot.component.guard.is_some() {
        return invalidate_slot(slot);
    }
    slot.engine.invalidate();
    slot.clear_pause();
    true
}

impl<E: Engine> TextLoraCapability<EngineSlot<E>> for EngineRunner<E> {
    fn register(&self, path: &str) -> Result<TextLoraRegistration> {
        self.lora()?.register(path)
    }

    fn register_steering(&self, path: &str, kind: TextAdapterKind) -> Result<TextLoraRegistration> {
        self.lora()?.register_steering(path, kind)
    }

    fn install(
        &self,
        slot: &mut EngineSlot<E>,
        selection: Option<Arc<TextLoraSelection>>,
    ) -> Result<()> {
        let lora = self.lora()?;
        let changed = lora.install(&mut slot.engine, selection)?;
        slot.reset_selection |= changed;
        let populated = slot.engine.position() != 0 || slot.engine.has_frontier();
        if slot.reset_selection && populated && !reset_continuation(slot) {
            return Err(Error::runtime(lora.reset_refusal()));
        }
        slot.reset_selection = false;
        Ok(())
    }

    fn finalize_registration(&self, sessions: usize) -> Result<()> {
        self.lora()?.finalize_registration(sessions)
    }
}

/// The capability of a runner whose engine has text adapters.
pub(crate) fn text_lora<E: Engine>(
    runner: &EngineRunner<E>,
) -> Option<&dyn TextLoraCapability<<EngineRunner<E> as TextModelRunner>::State>> {
    runner.engine().text_lora().map(|_| runner as &dyn TextLoraCapability<EngineSlot<E>>)
}
