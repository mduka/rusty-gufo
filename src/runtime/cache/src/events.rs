//! Bounded internal events (`src/cache/events.hpp`): no prompts, model
//! pointers or user labels. Policy and store parts add their own typed
//! reasons and counters (retention events, spill metrics, transfer timing).

use crate::types::{ComponentId, Rows, SlotId};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EventKind {
    #[default]
    Capture,
    Restore,
    Invalidate,
    TransferFailure,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Event {
    pub kind: EventKind,
    pub slot: SlotId,
    pub component: ComponentId,
    pub rows: Rows,
    pub bytes: usize,
}

pub trait EventSink: Send + Sync {
    fn emit(&self, event: &Event);
}
