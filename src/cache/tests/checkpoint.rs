//! Port of `tests/cache/checkpoint_test.cpp`.
//!
//! Not portable: the reentrant-capture refusal (a capture callback that
//! captures the same history again) cannot compile in Rust, where
//! `ExecutionHistory::capture` borrows the history exclusively; and a null
//! `Payload::borrowed` argument has no Rust spelling.
#![allow(clippy::unwrap_used)]
// Assignments that only drop the previous handle mirror C++ resets
// (`handle = {}`), whose release order the tests check.
#![allow(unused_assignments)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gufo_cache::testing::{
    DRAFT, FakeAdapter, FakeSlot, FakeStream, RECURRENT, TARGET, WINDOW, opaque_payload,
};
use gufo_cache::{
    Adapter, Checkpoint, CheckpointChunk, CheckpointComponent, CheckpointPurpose,
    CheckpointRequest, ChunkReferences, ComponentDescriptor, ComponentId, ComponentKind,
    ComponentPosition, Error, ExecutionHistory, HostMemory, Identity, InputIdentity, InputPrefix,
    LedgerStep, Memory, MutationGuard, Payload, PayloadRequest, Region, ResourceCategory,
    ResourceLedger, ResourceLimits, Rows, Token, window_first_row,
};

const LIMITS: ResourceLimits = ResourceLimits::new(1 << 20, 1 << 20, 1 << 20, 1 << 20);

struct NoGuard;

impl MutationGuard<FakeSlot> for NoGuard {
    fn before_overwrite(
        &self,
        _: &FakeSlot,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> gufo_cache::Result<()> {
        Ok(())
    }

    fn before_release(&self, _: &FakeSlot, _: ComponentId, _: Rows, _: Rows) {}
}

struct Fixture {
    slot: FakeSlot,
    stream: FakeStream,
    adapter: FakeAdapter,
    ledger: ResourceLedger,
    tokens: Vec<Token>,
}

fn input(count: usize) -> InputIdentity {
    InputIdentity::plain(count as Rows, Vec::new())
}

impl Fixture {
    fn new() -> Self {
        Self::with_adapter(FakeAdapter::new(4))
    }

    fn windowed(window_rows: Rows, ring_rows: Rows) -> Self {
        Self::with_adapter(FakeAdapter::windowed(window_rows, ring_rows, true).unwrap())
    }

    fn with_adapter(adapter: FakeAdapter) -> Self {
        let slot = adapter.create_slot(Arc::new(NoGuard)).unwrap();
        Self {
            slot,
            stream: FakeStream::new(),
            adapter,
            ledger: ResourceLedger::new(LIMITS),
            tokens: Vec::new(),
        }
    }

    fn save(&mut self, request: &PayloadRequest) -> gufo_cache::Result<Payload> {
        let pool = self
            .ledger
            .reserve(ResourceCategory::BackingFree, request.bytes)?
            .convert()?;
        let mut assigned = pool.reserve_backing(request.category)?;
        let buffer = HostMemory::region(request.bytes);
        let mut transfer = if request.category == ResourceCategory::PrivateState {
            self.adapter.capture_private(
                &self.slot,
                request.component,
                &buffer,
                &mut self.stream,
            )?
        } else {
            self.adapter.copy_rows_out(
                &self.slot,
                request.component,
                request.first,
                request.end,
                &buffer,
                &mut self.stream,
            )?
        };
        if !transfer.succeeded_after_wait() {
            return Err(Error::Runtime("fake capture failed".into()));
        }
        Payload::committed(assigned.convert()?, buffer)
    }

    fn try_capture(
        &mut self,
        history: &mut ExecutionHistory,
    ) -> gufo_cache::Result<Arc<Checkpoint>> {
        let positions = self.adapter.positions(&self.slot);
        let tokens = self.tokens.clone();
        let request = CheckpointRequest {
            tokens: &tokens,
            input: input(tokens.len()),
            positions,
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        history.capture(&request, &mut |r| self.save(r), None)
    }

    fn capture(&mut self, history: &mut ExecutionHistory) -> Arc<Checkpoint> {
        self.try_capture(history).expect("capture")
    }

    fn append(&mut self, count: usize, value: Token) {
        let suffix = vec![value; count];
        self.adapter
            .append(&mut self.slot, &suffix, &suffix)
            .unwrap();
        self.tokens.extend_from_slice(&suffix);
    }

    fn read(&mut self, component: ComponentId) -> Vec<u8> {
        let descriptor = *self
            .adapter
            .components()
            .iter()
            .find(|d| d.id == component)
            .unwrap();
        let rows = self
            .adapter
            .positions(&self.slot)
            .into_iter()
            .find(|p| p.id == component)
            .unwrap()
            .valid_rows;
        // A window component holds only the rows a continuation reads.
        let first = window_first_row(&descriptor, rows);
        let bytes = HostMemory::region(if descriptor.kind == ComponentKind::PrivateState {
            descriptor.state_bytes
        } else {
            (rows - first) as usize * descriptor.row_bytes
        });
        let mut transfer = if descriptor.kind == ComponentKind::PrivateState {
            self.adapter
                .capture_private(&self.slot, component, &bytes, &mut self.stream)
                .unwrap()
        } else {
            self.adapter
                .copy_rows_out(&self.slot, component, first, rows, &bytes, &mut self.stream)
                .unwrap()
        };
        assert!(transfer.succeeded_after_wait());
        bytes.to_vec().unwrap()
    }

    fn restore(&mut self, checkpoint: &Checkpoint) {
        let positions: Vec<ComponentPosition> =
            checkpoint.components().iter().map(|c| c.position).collect();
        self.adapter
            .begin_restore(&mut self.slot, &positions)
            .unwrap();
        for c in checkpoint.components() {
            for chunk in &c.chunks {
                let buffer = chunk.storage().owner().unwrap().unwrap();
                let mut transfer = self
                    .adapter
                    .copy_rows_in(
                        &mut self.slot,
                        c.descriptor.id,
                        chunk.first(),
                        chunk.end(),
                        &buffer,
                        &mut self.stream,
                    )
                    .unwrap();
                assert!(transfer.succeeded_after_wait());
            }
            if let Some(tail) = &c.tail {
                let buffer = tail.owner().unwrap().unwrap();
                let end = c.position.valid_rows;
                let first = end - end % c.descriptor.rows_per_chunk;
                let buffer = buffer
                    .prefix((end - first) as usize * c.descriptor.row_bytes)
                    .unwrap();
                let mut transfer = self
                    .adapter
                    .copy_rows_in(
                        &mut self.slot,
                        c.descriptor.id,
                        first,
                        end,
                        &buffer,
                        &mut self.stream,
                    )
                    .unwrap();
                assert!(transfer.succeeded_after_wait());
            }
            if let Some(private) = &c.private_state {
                let buffer = private.owner().unwrap().unwrap();
                let buffer = buffer.prefix(c.descriptor.state_bytes).unwrap();
                let mut transfer = self
                    .adapter
                    .load_private(&mut self.slot, c.descriptor.id, &buffer, &mut self.stream)
                    .unwrap();
                assert!(transfer.succeeded_after_wait());
            }
        }
        assert!(self.adapter.validate(&mut self.slot, &positions).unwrap());
        self.tokens = checkpoint.tokens().to_vec();
    }

    fn history(&self) -> ExecutionHistory {
        ExecutionHistory::cold(
            &self.ledger,
            self.adapter.components(),
            self.adapter.compatibility_identity(),
        )
        .unwrap()
    }
}

fn assert_same_state(restored: &mut Fixture, control: &mut Fixture) {
    assert_eq!(
        restored.adapter.positions(&restored.slot),
        control.adapter.positions(&control.slot)
    );
    let ids: Vec<ComponentId> = control.adapter.components().iter().map(|c| c.id).collect();
    for id in ids {
        assert_eq!(restored.read(id), control.read(id));
    }
}

fn references(checkpoints: usize, readers: usize, persistence: usize) -> ChunkReferences {
    ChunkReferences {
        checkpoints,
        readers,
        persistence,
    }
}

fn same_owner(a: &Payload, b: &Payload) -> bool {
    a.owner()
        .unwrap()
        .unwrap()
        .same_memory(&b.owner().unwrap().unwrap())
}

#[test]
fn sharing_and_teardown() {
    let mut f = Fixture::new();
    {
        let mut history = f.history();
        f.append(5, 7);
        let parent = f.capture(&mut history);
        assert_eq!(parent.components()[0].chunks.len(), 1);
        assert!(parent.components()[0].tail.is_some());
        let parent_chunk = parent.components()[0].chunks[0].id();
        let reader = parent.components()[0].chunks[0].pin_reader().unwrap();
        let _writer = parent.components()[0].chunks[0].pin_persistence().unwrap();
        f.append(3, 7);
        let child = f.capture(&mut history);
        assert_eq!(parent.lineage(), child.lineage());
        assert_eq!(child.components()[0].chunks[0].id(), parent_chunk);
        assert_eq!(child.components()[0].chunks.len(), 2);
        assert!(child.components()[0].tail.is_none());
        assert_eq!(
            parent.components()[0].tail.as_ref().unwrap().bytes(),
            std::mem::size_of::<Token>()
        );
        assert_eq!(reader.references(), references(2, 1, 1));
        drop(child);
        assert_eq!(reader.references(), references(1, 1, 1));
        drop(parent);
        assert_eq!(reader.references(), references(0, 1, 1));
        assert_eq!(
            f.ledger.snapshot().persistence_pinned_bytes,
            4 * std::mem::size_of::<Token>()
        );
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn copied_owners_outlive_checkpoint_and_history() {
    let mut f = Fixture::new();
    {
        let mut history = f.history();
        f.append(8, 7);
        let checkpoint = f.capture(&mut history);
        let chunks = &checkpoint.components()[0].chunks;
        let mut first: CheckpointChunk = chunks[0].clone();
        let mut second: CheckpointChunk = chunks[1].clone();
        let first_id = first.id();
        let second_id = second.id();
        let reader = first.pin_reader().unwrap();
        let _persistence = second.pin_persistence().unwrap();
        first = second.clone();
        assert!(first.same_chunk(&second));
        assert_eq!(reader.references(), references(1, 1, 0));
        assert_eq!(second.references(), references(3, 0, 1));
        let moved = second;
        second = chunks[0].clone();
        first = second;
        assert!(first.id() == first_id && moved.id() == second_id);
        assert_eq!(first.references(), references(2, 1, 0));
        assert_eq!(moved.references(), references(2, 0, 1));
        drop(checkpoint);
        history.prune();
        assert_eq!(first.references(), references(1, 1, 0));
        assert_eq!(moved.references(), references(1, 0, 1));
        // Ownership alone must preserve bytes after publication records
        // disappear; reading and persistence hold their own storage pins.
        let owner = first.storage().owner().unwrap().unwrap();
        assert_eq!(owner.len(), 4 * std::mem::size_of::<Token>());
        let bytes = owner.to_vec().unwrap();
        assert_eq!(bytes[..], f.read(TARGET)[..bytes.len()]);
        assert_eq!(
            f.ledger.snapshot().persistence_pinned_bytes,
            4 * std::mem::size_of::<Token>()
        );
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn unordered_descriptors_share_across_restore_and_prune() {
    let mut f = Fixture::new();
    let original = f.adapter.components().to_vec();
    let descriptors = [original[2], original[1], original[0]];
    let mut history =
        ExecutionHistory::cold(&f.ledger, &descriptors, f.adapter.compatibility_identity())
            .unwrap();
    f.append(8, 7);
    let first = f.capture(&mut history);
    assert_eq!(
        history
            .new_payload_bytes(&f.adapter.positions(&f.slot))
            .unwrap(),
        32
    );
    let mut fork = ExecutionHistory::restored(&f.ledger, &first).unwrap();
    f.append(4, 7);
    assert_eq!(
        fork.new_payload_bytes(&f.adapter.positions(&f.slot))
            .unwrap(),
        64
    );
    let second = f.capture(&mut fork);
    for i in 1..3 {
        for n in 0..2 {
            assert_eq!(
                first.components()[i].chunks[n].id(),
                second.components()[i].chunks[n].id()
            );
        }
    }
    drop(first);
    drop(second);
    fork.prune();
    // Removing expired keys must not hide a newly captured range or charge an
    // expired range as shared storage.
    assert_eq!(
        fork.new_payload_bytes(&f.adapter.positions(&f.slot))
            .unwrap(),
        128
    );
    let _fresh = f.capture(&mut fork);
    assert_eq!(
        fork.new_payload_bytes(&f.adapter.positions(&f.slot))
            .unwrap(),
        32
    );
}

#[test]
fn sparse_history_chunks() {
    for appended in [0usize, 9] {
        for prune in [false, true] {
            let mut f = Fixture::new();
            let original = f.adapter.components().to_vec();
            let descriptors = [original[1], original[2], original[0]];
            let mut history =
                ExecutionHistory::cold(&f.ledger, &descriptors, f.adapter.compatibility_identity())
                    .unwrap();
            f.append(512, 7);
            let first = f.capture(&mut history);
            let mut retained: Vec<CheckpointChunk> = Vec::new();
            let mut ids: [Vec<gufo_cache::ChunkId>; 2] = [Vec::new(), Vec::new()];
            let mut shared_bytes = 0;
            // The unchanged-size case starts with a live chunk before its
            // first expired hole, so rebuilding must keep that prefix.
            let keep = |row: usize, component: usize| {
                if appended != 0 {
                    (row + component) % 3 == 1
                } else {
                    (row + component) % 3 != 1
                }
            };
            for (component, ids) in ids.iter_mut().enumerate() {
                let chunks = &first.components()[if component == 0 { 0 } else { 2 }].chunks;
                for (n, chunk) in chunks.iter().enumerate() {
                    ids.push(chunk.id());
                    if keep(n, component) {
                        retained.push(chunk.clone());
                        shared_bytes += chunk.storage().bytes();
                    }
                }
            }
            drop(first);
            if prune {
                history.prune();
            }
            f.append(appended, 7);
            let count = 512 + appended;
            // Two token-row components plus one private state; only the
            // externally retained chunks may be reused, pruned or not.
            assert_eq!(
                history
                    .new_payload_bytes(&f.adapter.positions(&f.slot))
                    .unwrap(),
                2 * count * std::mem::size_of::<Token>() + 32 - shared_bytes
            );
            let next = f.capture(&mut history);
            for (component, ids) in ids.iter().enumerate() {
                let chunks = &next.components()[if component == 0 { 0 } else { 2 }].chunks;
                assert_eq!(chunks.len(), count / 4);
                for (n, id) in ids.iter().enumerate() {
                    assert_eq!(chunks[n].id() == *id, keep(n, component));
                }
            }
            assert_eq!(
                history
                    .new_payload_bytes(&f.adapter.positions(&f.slot))
                    .unwrap(),
                2 * (count % 4) * std::mem::size_of::<Token>() + 32
            );
            let expected = f.read(TARGET);
            let hash = f.adapter.recurrent_hash(&f.slot);
            f.restore(&next);
            assert_eq!(f.read(TARGET), expected);
            assert_eq!(f.adapter.recurrent_hash(&f.slot), hash);
            drop(retained);
        }
    }
}

#[test]
fn empty_and_short_checkpoints() {
    let mut f = Fixture::new();
    {
        let mut history = f.history();
        let empty = f.capture(&mut history);
        assert_eq!(empty.boundary(), 0);
        for c in empty.components() {
            assert!(c.chunks.is_empty());
            assert!(c.tail.is_none());
        }
        let mut empty_restore = ExecutionHistory::restored(&f.ledger, &empty).unwrap();
        f.restore(&empty);
        f.append(3, 7);
        let short = f.capture(&mut empty_restore);
        let hash = f.adapter.recurrent_hash(&f.slot);
        for i in 0..2 {
            assert!(short.components()[i].chunks.is_empty());
            assert_eq!(
                short.components()[i].tail.as_ref().unwrap().bytes(),
                3 * std::mem::size_of::<Token>()
            );
        }
        let mut restored = ExecutionHistory::restored(&f.ledger, &short).unwrap();
        f.restore(&short);
        assert_eq!(f.adapter.recurrent_hash(&f.slot), hash);
        f.append(1, 7);
        let full = f.capture(&mut restored);
        assert_eq!(full.components()[0].chunks.len(), 1);
        assert!(full.components()[0].tail.is_none());
        assert_eq!(
            short.components()[0].tail.as_ref().unwrap().bytes(),
            3 * std::mem::size_of::<Token>()
        );
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn cold_prefills_never_share() {
    let mut f = Fixture::new();
    {
        let mut first = f.history();
        f.append(8, 7);
        let a = f.capture(&mut first);
        let hash = f.adapter.recurrent_hash(&f.slot);
        assert!(f.adapter.invalidate(&mut f.slot));
        f.tokens.clear();
        let mut second = f.history();
        f.append(8, 7);
        let b = f.capture(&mut second);
        assert_eq!(hash, f.adapter.recurrent_hash(&f.slot));
        assert_ne!(a.lineage(), b.lineage());
        for i in 0..2 {
            for j in 0..a.components()[i].chunks.len() {
                assert_ne!(
                    a.components()[i].chunks[j].id(),
                    b.components()[i].chunks[j].id()
                );
            }
        }
        assert!(!same_owner(
            a.components()[2].private_state.as_ref().unwrap(),
            b.components()[2].private_state.as_ref().unwrap()
        ));
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn restored_forks_and_private_tails() {
    let mut f = Fixture::new();
    {
        let mut original = f.history();
        f.append(5, 7);
        let parent = f.capture(&mut original);
        let parent_hash = f.adapter.recurrent_hash(&f.slot);
        f.append(3, 8);
        let original_child = f.capture(&mut original);
        let original_hash = f.adapter.recurrent_hash(&f.slot);
        let mut fork = ExecutionHistory::restored(&f.ledger, &parent).unwrap();
        f.restore(&parent);
        assert_eq!(f.adapter.recurrent_hash(&f.slot), parent_hash);
        // A capture at the same partial frontier still owns a new tail.
        let same_boundary = f.capture(&mut fork);
        assert!(!same_owner(
            same_boundary.components()[0].tail.as_ref().unwrap(),
            parent.components()[0].tail.as_ref().unwrap()
        ));
        f.append(3, 9);
        let child = f.capture(&mut fork);
        assert_eq!(child.lineage(), parent.lineage());
        assert_eq!(
            child.components()[0].chunks[0].id(),
            parent.components()[0].chunks[0].id()
        );
        assert_ne!(
            child.components()[0].chunks[1].id(),
            original_child.components()[0].chunks[1].id()
        );
        assert_ne!(f.adapter.recurrent_hash(&f.slot), original_hash);
        let mut sibling = ExecutionHistory::restored(&f.ledger, &parent).unwrap();
        f.restore(&parent);
        // Even equal suffix tokens are independent computation.
        f.append(3, 9);
        let sibling_child = f.capture(&mut sibling);
        assert_ne!(
            sibling_child.components()[0].chunks[1].id(),
            child.components()[0].chunks[1].id()
        );
        let expected = f.adapter.recurrent_hash(&f.slot);
        f.restore(&child);
        assert_eq!(f.adapter.recurrent_hash(&f.slot), expected);
        let mut child_control = Fixture::new();
        child_control.append(5, 7);
        child_control.append(3, 9);
        assert_same_state(&mut f, &mut child_control);
        f.append(1, 77);
        child_control.append(1, 77);
        assert_same_state(&mut f, &mut child_control);
        f.restore(&original_child);
        assert_eq!(f.adapter.recurrent_hash(&f.slot), original_hash);
        let mut original_control = Fixture::new();
        original_control.append(5, 7);
        original_control.append(3, 8);
        assert_same_state(&mut f, &mut original_control);
        f.append(1, 77);
        original_control.append(1, 77);
        assert_same_state(&mut f, &mut original_control);
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn failed_captures_are_invisible() {
    let mut f = Fixture::new();
    {
        let mut history = f.history();
        f.append(5, 7);
        let parent = f.capture(&mut history);
        f.append(3, 7);
        let before = f.ledger.snapshot();
        let mut prepared_copies = 0;
        let tokens = f.tokens.clone();
        let positions = f.adapter.positions(&f.slot);
        let request = CheckpointRequest {
            tokens: &tokens,
            input: input(tokens.len()),
            positions,
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        let result = history.capture(
            &request,
            &mut |r| {
                prepared_copies += 1;
                f.save(r)
            },
            Some(&mut |payloads: &[PayloadRequest]| {
                assert!(!payloads.is_empty());
                assert!(payloads[0].first == 4 && payloads[0].end == 8);
                // Planning pins inherited chunks until admission and all
                // copies complete, even if retention drops its parent.
                assert_eq!(parent.components()[0].chunks[0].references().checkpoints, 2);
                Err(Error::Exhausted)
            }),
        );
        assert!(result.unwrap_err().is_exhausted());
        assert_eq!(prepared_copies, 0);
        assert_eq!(f.ledger.snapshot().bytes, before.bytes);
        assert_eq!(f.ledger.snapshot().reserved_bytes, before.reserved_bytes);
        f.adapter.fail_next_transfer();
        assert!(matches!(
            f.try_capture(&mut history),
            Err(Error::Runtime(_))
        ));
        let failed = f.ledger.snapshot();
        assert_eq!(failed.bytes, before.bytes);
        assert_eq!(failed.reserved_bytes, before.reserved_bytes);
        assert_eq!(failed.total_bytes, before.total_bytes);
        assert_eq!(parent.components()[0].chunks[0].references().checkpoints, 1);
        assert!(f.slot.is_valid());
        f.ledger.fail_after(LedgerStep::Convert, 1).unwrap();
        assert!(f.try_capture(&mut history).unwrap_err().is_alloc());
        assert_eq!(f.ledger.snapshot().bytes, before.bytes);
        let child = f.capture(&mut history);
        assert_eq!(
            child.components()[0].chunks[0].id(),
            parent.components()[0].chunks[0].id()
        );
        assert_eq!(child.components()[0].chunks[1].references().checkpoints, 1);
        // A callback failure after copying private state still cannot
        // publish it.
        let retained = f.ledger.snapshot().bytes;
        let mut captures = 0;
        let tokens = f.tokens.clone();
        let request = CheckpointRequest {
            tokens: &tokens,
            input: input(tokens.len()),
            positions: f.adapter.positions(&f.slot),
            purpose: CheckpointPurpose::Grid,
            rank: 2,
        };
        let result = history.capture(
            &request,
            &mut |r| {
                captures += 1;
                let _result = f.save(r)?;
                Err(Error::Runtime("private capture failed".into()))
            },
            None,
        );
        assert!(matches!(result, Err(Error::Runtime(_))));
        assert_eq!(captures, 1);
        assert_eq!(f.ledger.snapshot().bytes, retained);
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

fn accounting_payload(ledger: &ResourceLedger, r: &PayloadRequest) -> gufo_cache::Result<Payload> {
    // Sized fake backing: exercises ownership and the ledger with
    // model-sized capacities without allocating them.
    opaque_payload(ledger, r)
}

#[test]
fn private_only_checkpoints() {
    let ledger = ResourceLedger::new(LIMITS);
    {
        let layout = [ComponentDescriptor::private(RECURRENT.0, 1, 32)];
        let mut history = ExecutionHistory::cold(&ledger, &layout, vec![1]).unwrap();
        let tokens = [7, 7, 7];
        let request = CheckpointRequest {
            tokens: &tokens,
            input: input(3),
            positions: vec![ComponentPosition {
                id: RECURRENT,
                valid_rows: 3,
            }],
            purpose: CheckpointPurpose::Prompt,
            rank: 1,
        };
        let checkpoint = history
            .capture(&request, &mut |r| accounting_payload(&ledger, r), None)
            .unwrap();
        assert!(checkpoint.components()[0].chunks.is_empty());
        assert!(checkpoint.components()[0].private_state.is_some());
        let mut restored = ExecutionHistory::restored(&ledger, &checkpoint).unwrap();
        let child = restored
            .capture(&request, &mut |r| accounting_payload(&ledger, r), None)
            .unwrap();
        assert_eq!(child.lineage(), checkpoint.lineage());
        assert!(!same_owner(
            child.components()[0].private_state.as_ref().unwrap(),
            checkpoint.components()[0].private_state.as_ref().unwrap()
        ));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn geometry_locations_and_pins() {
    let ledger = ResourceLedger::new(LIMITS);
    let layout = [
        ComponentDescriptor::append(1, 1, 8, 3),
        ComponentDescriptor::append(2, 1, 16, 5),
        ComponentDescriptor::private(3, 1, 32),
    ];
    {
        let mut history = ExecutionHistory::cold(&ledger, &layout, vec![1, 2]).unwrap();
        let tokens = [0 as Token; 8];
        let request = CheckpointRequest {
            tokens: &tokens,
            input: InputIdentity::plain(8, vec![3]),
            positions: vec![
                ComponentPosition::new(2, 6),
                ComponentPosition::new(3, 8),
                ComponentPosition::new(1, 8),
            ],
            purpose: CheckpointPurpose::Generated,
            rank: 4,
        };
        let checkpoint = history
            .capture(&request, &mut |r| accounting_payload(&ledger, r), None)
            .unwrap();
        assert_eq!(checkpoint.boundary(), 8);
        assert_eq!(checkpoint.rank(), 4);
        assert_eq!(checkpoint.purpose(), CheckpointPurpose::Generated);
        assert_eq!(checkpoint.compatibility(), &Identity::from([1, 2]));
        assert_eq!(checkpoint.input(), &Identity::from([3]));
        assert_eq!(checkpoint.components()[0].chunks.len(), 2);
        assert_eq!(
            checkpoint.components()[0].tail.as_ref().unwrap().bytes(),
            16
        );
        assert_eq!(checkpoint.components()[1].chunks.len(), 1);
        assert_eq!(
            checkpoint.components()[1].tail.as_ref().unwrap().bytes(),
            16
        );
        let chunk = &checkpoint.components()[1].chunks[0];
        assert!(chunk.first() == 0 && chunk.end() == 5);
        assert!(chunk.storage().borrowed_from().is_none());
        let read = chunk.pin_reader().unwrap();
        ledger.fail_after(LedgerStep::Pin, 0).unwrap();
        assert!(chunk.pin_persistence().unwrap_err().is_alloc());
        assert_eq!(chunk.references(), references(1, 1, 0));
        let persistence = chunk.pin_persistence().unwrap();
        let _copy = persistence.clone();
        assert_eq!(chunk.references(), references(1, 1, 2));
        assert_eq!(ledger.snapshot().persistence_pinned_bytes, 80);
        drop(checkpoint);
        history.prune();
        assert_eq!(
            ledger
                .snapshot()
                .category(ResourceCategory::BackingMaterialized),
            80
        );
        assert_eq!(ledger.snapshot().category(ResourceCategory::PrivateTail), 0);
        assert_eq!(read.references(), references(0, 1, 2));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn reject_invalid_descriptions_and_provenance() {
    let mut f = Fixture::new();
    {
        let mut history = f.history();
        f.append(5, 7);
        let parent = f.capture(&mut history);
        let calls = Arc::new(Mutex::new(0));
        let attempt = |f: &mut Fixture,
                       history: &mut ExecutionHistory,
                       tokens: &[Token],
                       input: InputIdentity,
                       positions: Vec<ComponentPosition>| {
            let request = CheckpointRequest {
                tokens,
                input,
                positions,
                purpose: CheckpointPurpose::Prompt,
                rank: 1,
            };
            let calls = calls.clone();
            history.capture(
                &request,
                &mut |r| {
                    *calls.lock().unwrap() += 1;
                    f.save(r)
                },
                None,
            )
        };
        let mut positions = f.adapter.positions(&f.slot);
        positions.last_mut().unwrap().id = TARGET;
        let tokens = f.tokens.clone();
        assert!(matches!(
            attempt(&mut f, &mut history, &tokens, input(5), positions),
            Err(Error::InvalidArgument(_))
        ));
        positions = f.adapter.positions(&f.slot);
        positions[0].valid_rows -= 1;
        assert!(matches!(
            attempt(&mut f, &mut history, &tokens, input(5), positions),
            Err(Error::InvalidArgument(_))
        ));
        positions = f.adapter.positions(&f.slot);
        let mut changed = tokens.clone();
        changed[0] = 99;
        assert!(matches!(
            attempt(&mut f, &mut history, &changed, input(5), positions.clone()),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            attempt(
                &mut f,
                &mut history,
                &tokens,
                InputIdentity::plain(5, vec![99]),
                positions.clone()
            ),
            Err(Error::InvalidArgument(_))
        ));
        assert_eq!(*calls.lock().unwrap(), 0);
        positions[0].valid_rows = Rows::MAX;
        assert!(matches!(
            attempt(&mut f, &mut history, &tokens, input(5), positions),
            Err(Error::Overflow(_))
        ));
        assert_eq!(*calls.lock().unwrap(), 0);
        f.append(3, 7);
        let tokens = f.tokens.clone();
        let positions = f.adapter.positions(&f.slot);
        let image = InputIdentity::new(
            8,
            vec![99],
            vec![InputPrefix {
                token_count: 5,
                identity: Vec::new(),
            }],
        )
        .unwrap();
        let after_image = attempt(&mut f, &mut history, &tokens, image, positions).unwrap();
        assert_eq!(after_image.input(), &Identity::from([99]));
        assert!(parent.input().is_empty());
        assert_eq!(
            after_image.components()[0].chunks[0].id(),
            parent.components()[0].chunks[0].id()
        );
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
    let mut layout = f.adapter.components().to_vec();
    layout[0].rows_per_chunk = 0;
    assert!(matches!(
        ExecutionHistory::cold(&f.ledger, &layout, Vec::new()),
        Err(Error::InvalidArgument(_))
    ));
    layout[0] = *layout.last().unwrap();
    assert!(matches!(
        ExecutionHistory::cold(&f.ledger, &layout, Vec::new()),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn faults_at_every_admission_and_conversion() {
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let mut reached_success = false;
        for failure in 0..40 {
            let mut f = Fixture::new();
            {
                let mut history = f.history();
                f.append(5, 7);
                let parent = f.capture(&mut history);
                f.append(3, 7);
                let before = f.ledger.snapshot();
                f.ledger.fail_after(step, failure).unwrap();
                match f.try_capture(&mut history) {
                    Ok(_child) => reached_success = true,
                    Err(error) => {
                        assert!(error.is_alloc(), "{error:?}");
                        let failed = f.ledger.snapshot();
                        assert_eq!(failed.bytes, before.bytes);
                        assert_eq!(failed.reserved_bytes, before.reserved_bytes);
                        assert_eq!(
                            failed.persistence_pinned_bytes,
                            before.persistence_pinned_bytes
                        );
                        assert_eq!(parent.components()[0].chunks[0].references().checkpoints, 1);
                        let retry = f.capture(&mut history);
                        assert_eq!(
                            retry.components()[0].chunks[0].id(),
                            parent.components()[0].chunks[0].id()
                        );
                        assert_eq!(retry.components()[0].chunks[1].references().checkpoints, 1);
                    }
                }
                f.ledger.clear_faults();
            }
            assert_eq!(f.ledger.snapshot().total_bytes, 0);
            if reached_success {
                break;
            }
        }
        assert!(reached_success);
    }
}

/// Memory that checks the ledger when it is freed.
struct Observed {
    on_drop: Option<Box<dyn FnOnce() + Send + Sync>>,
}

impl Memory for Observed {
    fn len(&self) -> usize {
        1
    }

    fn is_host(&self) -> bool {
        false
    }

    fn read(&self, _: usize, _: usize, _: &mut dyn FnMut(&[u8])) -> gufo_cache::Result<()> {
        Err(Error::Logic("no bytes"))
    }

    fn write(&self, _: usize, _: usize, _: &mut dyn FnMut(&mut [u8])) -> gufo_cache::Result<()> {
        Err(Error::Logic("no bytes"))
    }
}

impl Drop for Observed {
    fn drop(&mut self) {
        if let Some(on_drop) = self.on_drop.take() {
            on_drop();
        }
    }
}

fn observed(on_drop: impl FnOnce() + Send + Sync + 'static) -> Region {
    Region::new(Arc::new(Observed {
        on_drop: Some(Box::new(on_drop)),
    }))
}

#[test]
fn payload_validation_and_release_order() {
    let ledger = ResourceLedger::new(LIMITS);
    {
        let first_charge = ledger
            .reserve(ResourceCategory::PrivateState, 64)
            .unwrap()
            .convert()
            .unwrap();
        let second_charge = ledger
            .reserve(ResourceCategory::PrivateTail, 128)
            .unwrap()
            .convert()
            .unwrap();
        let check = ledger.clone();
        let first_owner = observed(move || {
            assert_eq!(
                check.snapshot().category(ResourceCategory::PrivateState),
                64
            )
        });
        let check = ledger.clone();
        let second_owner = observed(move || {
            assert_eq!(
                check.snapshot().category(ResourceCategory::PrivateTail),
                128
            )
        });
        let mut first = Payload::committed(first_charge, first_owner).unwrap();
        let second = Payload::committed(second_charge, second_owner).unwrap();
        // Assignment releases the replaced payload's storage before its charge.
        first = second;
        drop(first);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
    {
        let pool = ledger
            .reserve(ResourceCategory::BackingFree, 64)
            .unwrap()
            .convert()
            .unwrap();
        let mut assigned = pool
            .reserve_backing(ResourceCategory::BackingAssigned)
            .unwrap();
        let materialized = assigned.convert().unwrap();
        assert!(matches!(
            Payload::committed(pool.clone(), gufo_cache::OpaqueMemory::region(1)),
            Err(Error::InvalidArgument(_))
        ));
        let owner = Payload::committed(materialized, gufo_cache::OpaqueMemory::region(1)).unwrap();
        let moved = owner;
        assert_eq!(moved.bytes(), 64);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn rejected_payloads_release_owners_first() {
    let ledger = ResourceLedger::new(LIMITS);
    let destroyed = Arc::new(AtomicBool::new(false));
    {
        let charge = ledger
            .reserve(ResourceCategory::Metadata, 64)
            .unwrap()
            .convert()
            .unwrap();
        let (check, flag) = (ledger.clone(), destroyed.clone());
        let owner = observed(move || {
            assert_eq!(check.snapshot().category(ResourceCategory::Metadata), 64);
            flag.store(true, Ordering::SeqCst);
        });
        assert!(matches!(
            Payload::committed(charge, owner),
            Err(Error::InvalidArgument(_))
        ));
        assert!(destroyed.load(Ordering::SeqCst));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

/// Window components keep only the chunks a continuation reads, share them
/// between checkpoints at different positions, and restore into an empty
/// ring. Window 6 rows, ring 16, chunks of 4.
#[test]
fn window_rows() {
    let mut f = Fixture::windowed(6, 16);
    {
        let mut history = f.history();
        fn window(c: &Checkpoint) -> &CheckpointComponent {
            c.components()
                .iter()
                .find(|x| x.descriptor.id == WINDOW)
                .unwrap()
        }
        // Window [7, 13): chunks from row 4, tail row 12.
        f.append(13, 1);
        let early = f.capture(&mut history);
        assert_eq!(window(&early).chunks.len(), 2);
        assert_eq!(window(&early).chunks[0].first(), 4);
        assert_eq!(
            window(&early).tail.as_ref().unwrap().bytes(),
            std::mem::size_of::<Token>()
        );
        // Window [8, 14): only the chunk at row 8 remains. New: the target,
        // draft and window tails [12, 14) and private state.
        f.append(1, 2);
        assert_eq!(
            history
                .new_payload_bytes(&f.adapter.positions(&f.slot))
                .unwrap(),
            3 * 2 * std::mem::size_of::<Token>() + 32
        );
        let late = f.capture(&mut history);
        assert_eq!(window(&late).chunks.len(), 1);
        assert!(window(&late).chunks[0].same_chunk(&window(&early).chunks[1]));
        // Rows [0, 4) leave the ring; window [14, 20). New: chunks [12, 20)
        // of target, draft and window, and private state; never the window's
        // chunks below row 12.
        f.append(6, 3);
        assert_eq!(
            history
                .new_payload_bytes(&f.adapter.positions(&f.slot))
                .unwrap(),
            3 * 8 * std::mem::size_of::<Token>() + 32
        );
        let deep = f.capture(&mut history);
        assert_eq!(window(&deep).chunks.len(), 2);
        assert!(window(&deep).chunks[0].first() == 12 && window(&deep).tail.is_none());
        let mut control = Fixture::windowed(6, 16);
        control.append(13, 1);
        control.append(1, 2);
        control.append(6, 3);
        let mut other = Fixture::windowed(6, 16);
        other.restore(&deep);
        assert_same_state(&mut other, &mut control);
        assert_eq!(
            other.adapter.window_tokens(&other.slot).unwrap(),
            control.adapter.window_tokens(&control.slot).unwrap()
        );
        other.append(5, 4);
        control.append(5, 4);
        assert_same_state(&mut other, &mut control);
        // A restored branch inherits the window chunks and shares them.
        let mut fork = ExecutionHistory::restored(&f.ledger, &deep).unwrap();
        f.restore(&deep);
        // Window [16, 22): chunk at row 16 inherited.
        f.append(2, 5);
        let child = f.capture(&mut fork);
        assert_eq!(window(&child).chunks.len(), 1);
        assert!(window(&child).chunks[0].same_chunk(&window(&deep).chunks[1]));
        f.restore(&early);
        let mut early_control = Fixture::windowed(6, 16);
        early_control.append(13, 1);
        assert_same_state(&mut f, &mut early_control);
    }
    assert_eq!(f.ledger.snapshot().total_bytes, 0);
}

#[test]
fn baseline() {
    const GIB: usize = 1 << 30;
    let ledger = ResourceLedger::new(ResourceLimits::new(64 * GIB, 64 * GIB, 0, 64 * GIB));
    {
        let adapter = FakeAdapter::new(4);
        let mut layout = adapter.components().to_vec();
        // The RFC's measured 27B DFlash2 combined sizes, distributed across
        // the fake's two row components: accounting evidence, not numerics.
        layout[0].row_bytes = 32768;
        layout[1].row_bytes = 32768;
        layout[0].rows_per_chunk = 2048;
        layout[1].rows_per_chunk = 2048;
        layout[2].state_bytes = 243_700_000;
        let mut history =
            ExecutionHistory::cold(&ledger, &layout, adapter.compatibility_identity()).unwrap();
        let mut checkpoints = Vec::new();
        let mut checkpoint_metadata = 0;
        let mut by_boundary = Vec::new();
        let mut boundary: Rows = 86016;
        while boundary <= 100_352 {
            let tokens = vec![7 as Token; boundary as usize];
            let request = CheckpointRequest {
                tokens: &tokens,
                input: input(boundary as usize),
                positions: vec![
                    ComponentPosition {
                        id: TARGET,
                        valid_rows: boundary,
                    },
                    ComponentPosition {
                        id: DRAFT,
                        valid_rows: boundary,
                    },
                    ComponentPosition {
                        id: RECURRENT,
                        valid_rows: boundary,
                    },
                ],
                purpose: CheckpointPurpose::Grid,
                rank: 1,
            };
            let checkpoint = history
                .capture(&request, &mut |r| accounting_payload(&ledger, r), None)
                .unwrap();
            checkpoint_metadata += checkpoint.metadata_bytes();
            by_boundary.push(checkpoint.metadata_bytes());
            checkpoints.push(checkpoint);
            boundary += 2048;
        }
        let snapshot = ledger.snapshot();
        let payload = snapshot.category(ResourceCategory::BackingMaterialized)
            + snapshot.category(ResourceCategory::PrivateState);
        assert_eq!(payload, 100_352 * 65536 + 8 * 243_700_000);
        assert_eq!(snapshot.category(ResourceCategory::PrivateTail), 0);
        let last = checkpoints.last().unwrap();
        let chunk_count = last.components()[0].chunks.len() + last.components()[1].chunks.len();
        assert_eq!(chunk_count, 98);
        eprintln!(
            "{{\"payload_bytes\":{payload},\"metadata_bytes\":{},\"checkpoint_metadata_bytes\":{checkpoint_metadata},\"chunk_metadata_bytes\":{},\"chunk_count\":{chunk_count},\"checkpoint_metadata_by_boundary\":{by_boundary:?}}}",
            snapshot.category(ResourceCategory::Metadata),
            ExecutionHistory::chunk_metadata_bytes(),
        );
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}
