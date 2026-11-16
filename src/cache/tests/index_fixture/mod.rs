//! Port of `tests/cache/prefix_index_fixture.hpp`, shared by the prefix
//! index and retention tests.

#![allow(dead_code)]

use std::sync::{Arc, Mutex, PoisonError};

use gufo_cache::testing::opaque_payload;
use gufo_cache::{
    BorrowedLocation, Checkpoint, CheckpointPurpose, CheckpointRequest, ComponentAvailability,
    ComponentDescriptor, ComponentKind, ComponentPosition, ExecutionHistory, InputIdentity,
    InputPrefix, LiveFrontier, PrefixQuery, ResourceLedger, ResourceLimits, RetentionEvent,
    RetentionEventSink, Rows, SlotId, Token,
};

pub const INDEX_LIMITS: ResourceLimits = ResourceLimits::new(1 << 32, 1 << 32, 1 << 32, 1 << 32);

pub const INDEX_COMPONENTS: [ComponentDescriptor; 3] = [
    ComponentDescriptor::append(1, 1, 4, 1024),
    ComponentDescriptor::append(2, 1, 2, 512),
    ComponentDescriptor::private(3, 1, 32),
];

pub fn resident_components() -> Vec<ComponentAvailability> {
    vec![
        ComponentAvailability::new(1, true, false),
        ComponentAvailability::new(2, true, false),
        ComponentAvailability::new(3, true, false),
    ]
}

/// A captured checkpoint with size-only opaque storage: real captures and
/// resource accounting without physical payloads. Append component `i`
/// holds `tokens / i` rows; private state sits at `private_boundary` or the
/// token count.
pub fn try_index_checkpoint(
    ledger: &ResourceLedger,
    tokens: &[Token],
    compatibility: &[u8],
    input: &[u8],
    descriptors: &[ComponentDescriptor],
    private_boundary: Option<Rows>,
) -> gufo_cache::Result<Arc<Checkpoint>> {
    let mut history = ExecutionHistory::cold(ledger, descriptors, compatibility.to_vec())?;
    let positions = descriptors
        .iter()
        .map(|d| ComponentPosition {
            id: d.id,
            valid_rows: if d.kind == ComponentKind::PrivateState {
                private_boundary.unwrap_or(tokens.len() as Rows)
            } else {
                tokens.len() as Rows / Rows::from(d.id.0)
            },
        })
        .collect();
    let request = CheckpointRequest {
        tokens,
        input: InputIdentity::plain(tokens.len() as Rows, input.to_vec()),
        positions,
        purpose: CheckpointPurpose::Prompt,
        rank: 1,
    };
    history.capture(&request, &mut |r| opaque_payload(ledger, r), None)
}

pub fn index_checkpoint_with(
    ledger: &ResourceLedger,
    tokens: &[Token],
    compatibility: &[u8],
    input: &[u8],
    descriptors: &[ComponentDescriptor],
    private_boundary: Option<Rows>,
) -> Arc<Checkpoint> {
    try_index_checkpoint(
        ledger,
        tokens,
        compatibility,
        input,
        descriptors,
        private_boundary,
    )
    .expect("capture")
}

pub fn index_checkpoint(ledger: &ResourceLedger, tokens: &[Token]) -> Arc<Checkpoint> {
    index_checkpoint_with(ledger, tokens, &[1], &[], &INDEX_COMPONENTS, None)
}

pub fn index_checkpoint_input(
    ledger: &ResourceLedger,
    tokens: &[Token],
    input: &[u8],
) -> Arc<Checkpoint> {
    index_checkpoint_with(ledger, tokens, &[1], input, &INDEX_COMPONENTS, None)
}

pub fn index_live(tokens: &[Token], slot: u64, input: &[u8]) -> LiveFrontier {
    let count = tokens.len() as Rows;
    LiveFrontier {
        location: BorrowedLocation {
            slot: SlotId(slot),
            generation: 1,
        },
        tokens: tokens.to_vec(),
        compatibility: vec![1],
        input: input.to_vec(),
        positions: vec![
            ComponentPosition::new(1, count),
            ComponentPosition::new(2, count / 2),
            ComponentPosition::new(3, count),
        ],
        available: true,
    }
}

pub fn query<'a>(
    tokens: &'a [Token],
    stable: Rows,
    input: &[u8],
    prefixes: Vec<InputPrefix>,
) -> PrefixQuery<'a> {
    PrefixQuery {
        compatibility: vec![1],
        tokens,
        input: InputIdentity::new(tokens.len() as Rows, input.to_vec(), prefixes)
            .expect("input identity"),
        stable_prefix_tokens: stable,
        reuse: true,
    }
}

pub fn plain(tokens: &[Token]) -> PrefixQuery<'_> {
    query(tokens, 0, &[], Vec::new())
}

/// Collects retention events.
#[derive(Default)]
pub struct Log {
    events: Mutex<Vec<RetentionEvent>>,
}

impl Log {
    pub fn events(&self) -> Vec<RetentionEvent> {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn last(&self) -> RetentionEvent {
        *self
            .events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .last()
            .expect("an event")
    }

    /// The event before the last.
    pub fn previous(&self) -> RetentionEvent {
        let events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        events[events.len() - 2]
    }
}

impl RetentionEventSink for Log {
    fn emit(&self, event: &RetentionEvent) {
        self.events
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(*event);
    }
}
