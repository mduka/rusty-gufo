//! Port of `tests/cache/adapter_test.cpp`.
//!
//! Not portable: waiting on a moved-from completion (Rust forbids using a
//! moved value). The reentrant-wait death test becomes a job that
//! synchronizes its own stream: the fake fails that job instead of
//! deadlocking.
#![allow(clippy::unwrap_used)]
// Assignments that only drop the previous handle mirror C++ resets
// (`handle = {}`), whose release order the tests check.
#![allow(unused_assignments)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, RECURRENT, TARGET};
use gufo_cache::{
    Adapter, ComponentId, ComponentPosition, Error, HostMemory, Identity, InputIdentity,
    InputPrefix, MutationGuard, Region, Rows, Stream, Token, TransferResult,
};

#[derive(Default)]
struct Guard {
    reject: AtomicBool,
}

impl MutationGuard<FakeSlot> for Guard {
    fn before_overwrite(
        &self,
        _: &FakeSlot,
        _: ComponentId,
        first: Rows,
        end: Rows,
    ) -> gufo_cache::Result<()> {
        assert!(first <= end);
        if self.reject.load(Ordering::SeqCst) {
            return Err(Error::Runtime("preservation refused".into()));
        }
        Ok(())
    }

    fn before_release(&self, _: &FakeSlot, _: ComponentId, first: Rows, end: Rows) {
        assert!(first <= end);
    }
}

#[derive(Clone)]
struct Saved {
    positions: Vec<ComponentPosition>,
    target: Vec<u8>,
    draft: Vec<u8>,
    state: Vec<u8>,
}

fn region(bytes: &[u8]) -> Region {
    Region::new(HostMemory::from_vec(bytes.to_vec()))
}

fn save(adapter: &FakeAdapter, slot: &FakeSlot, stream: &mut FakeStream) -> Saved {
    let positions = adapter.positions(slot);
    let target =
        HostMemory::region(positions[0].valid_rows as usize * std::mem::size_of::<Token>());
    let draft = HostMemory::region(positions[1].valid_rows as usize * std::mem::size_of::<Token>());
    let state = HostMemory::region(adapter.components().last().unwrap().state_bytes);
    let mut a = adapter
        .copy_rows_out(slot, TARGET, 0, positions[0].valid_rows, &target, stream)
        .unwrap();
    let mut b = adapter
        .copy_rows_out(slot, DRAFT, 0, positions[1].valid_rows, &draft, stream)
        .unwrap();
    let mut c = adapter
        .capture_private(slot, RECURRENT, &state, stream)
        .unwrap();
    assert_eq!(c.wait(), TransferResult::Succeeded);
    assert_eq!(a.wait(), TransferResult::Succeeded);
    assert_eq!(b.wait(), TransferResult::Succeeded);
    Saved {
        positions,
        target: target.to_vec().unwrap(),
        draft: draft.to_vec().unwrap(),
        state: state.to_vec().unwrap(),
    }
}

fn load(adapter: &FakeAdapter, slot: &mut FakeSlot, saved: &Saved, stream: &mut FakeStream) {
    adapter.begin_restore(slot, &saved.positions).unwrap();
    let mut a = adapter
        .copy_rows_in(
            slot,
            TARGET,
            0,
            saved.positions[0].valid_rows,
            &region(&saved.target),
            stream,
        )
        .unwrap();
    let mut b = adapter
        .copy_rows_in(
            slot,
            DRAFT,
            0,
            saved.positions[1].valid_rows,
            &region(&saved.draft),
            stream,
        )
        .unwrap();
    let mut c = adapter
        .load_private(slot, RECURRENT, &region(&saved.state), stream)
        .unwrap();
    assert_eq!(c.wait(), TransferResult::Succeeded);
    assert_eq!(a.wait(), TransferResult::Succeeded);
    assert_eq!(b.wait(), TransferResult::Succeeded);
}

const TARGET_TOKENS: [Token; 5] = [11, 22, 33, 44, 55];
const DRAFT_TOKENS: [Token; 3] = [11, 22, 33];
const SUFFIX: [Token; 1] = [66];

fn new_slot(adapter: &FakeAdapter, guard: &Arc<Guard>) -> FakeSlot {
    adapter.create_slot(guard.clone()).unwrap()
}

#[test]
fn round_trip_and_content_oracle() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut source = new_slot(&adapter, &guard);
    adapter
        .append(&mut source, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    assert_eq!(
        adapter.positions(&source),
        vec![
            ComponentPosition {
                id: TARGET,
                valid_rows: 5
            },
            ComponentPosition {
                id: DRAFT,
                valid_rows: 3
            },
            ComponentPosition {
                id: RECURRENT,
                valid_rows: 5
            },
        ]
    );
    assert!(adapter.capabilities().continuation);
    let mut stream = FakeStream::delayed();
    let saved = save(&adapter, &source, &mut stream);
    let before = adapter.recurrent_hash(&source);
    adapter.append(&mut source, &SUFFIX, &SUFFIX).unwrap();
    let expected = adapter.recurrent_hash(&source);
    let mut restored = new_slot(&adapter, &guard);
    load(&adapter, &mut restored, &saved, &mut stream);
    let mut reordered = saved.positions.clone();
    reordered.reverse();
    assert!(adapter.validate(&mut restored, &reordered).unwrap());
    assert_eq!(adapter.recurrent_hash(&restored), before);
    adapter.append(&mut restored, &SUFFIX, &SUFFIX).unwrap();
    assert_eq!(adapter.recurrent_hash(&restored), expected);

    // Metadata validation cannot verify KV or private contents; the
    // independent execution comparison detects corrupted bytes.
    for component in 0..3 {
        let mut corrupted = saved.clone();
        match component {
            0 => corrupted.target[0] ^= 1,
            1 => corrupted.draft[0] ^= 1,
            _ => corrupted.state[2 * 8] ^= 1,
        }
        assert!(adapter.invalidate(&mut restored));
        load(&adapter, &mut restored, &corrupted, &mut stream);
        assert!(adapter.validate(&mut restored, &saved.positions).unwrap());
        adapter.append(&mut restored, &SUFFIX, &SUFFIX).unwrap();
        assert_ne!(adapter.recurrent_hash(&restored), expected);
    }
    // A shorter checkpoint restores directly into the longer frontier.
    assert!(adapter.invalidate(&mut restored));
    adapter
        .append(&mut restored, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    adapter.append(&mut restored, &SUFFIX, &SUFFIX).unwrap();
    load(&adapter, &mut restored, &saved, &mut stream);
    assert!(adapter.validate(&mut restored, &saved.positions).unwrap());
    assert_eq!(adapter.positions(&restored), saved.positions);
    adapter.append(&mut restored, &SUFFIX, &SUFFIX).unwrap();
    assert_eq!(adapter.recurrent_hash(&restored), expected);
}

#[test]
fn validation_misuse_preserves_live_state() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut stream = FakeStream::delayed();
    let mut source = new_slot(&adapter, &guard);
    adapter
        .append(&mut source, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    let saved = save(&adapter, &source, &mut stream);
    let before = adapter.recurrent_hash(&source);
    adapter.append(&mut source, &SUFFIX, &SUFFIX).unwrap();
    let expected = adapter.recurrent_hash(&source);
    for restored in [false, true] {
        let mut slot = new_slot(&adapter, &guard);
        if restored {
            load(&adapter, &mut slot, &saved, &mut stream);
            assert!(adapter.validate(&mut slot, &saved.positions).unwrap());
        } else {
            adapter
                .append(&mut slot, &TARGET_TOKENS, &DRAFT_TOKENS)
                .unwrap();
        }
        assert!(matches!(
            adapter.validate(&mut slot, &saved.positions),
            Err(Error::Logic(_))
        ));
        assert!(slot.is_valid());
        assert_eq!(adapter.recurrent_hash(&slot), before);
        let after = save(&adapter, &slot, &mut stream);
        assert_eq!(after.positions, saved.positions);
        assert_eq!(after.target, saved.target);
        assert_eq!(after.draft, saved.draft);
        assert_eq!(after.state, saved.state);
        adapter.append(&mut slot, &SUFFIX, &SUFFIX).unwrap();
        assert_eq!(adapter.recurrent_hash(&slot), expected);
    }
}

#[test]
fn out_of_order_pieces() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut source = new_slot(&adapter, &guard);
    adapter
        .append(&mut source, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    let (mut first, mut second) = (FakeStream::delayed(), FakeStream::delayed());
    let saved = save(&adapter, &source, &mut first);
    let mut slot = new_slot(&adapter, &guard);
    adapter.begin_restore(&mut slot, &saved.positions).unwrap();
    let mut suffix = adapter
        .copy_rows_in(
            &mut slot,
            TARGET,
            2,
            5,
            &region(&saved.target[8..]),
            &mut first,
        )
        .unwrap();
    let mut prefix = adapter
        .copy_rows_in(
            &mut slot,
            TARGET,
            0,
            2,
            &region(&saved.target[..8]),
            &mut second,
        )
        .unwrap();
    assert_eq!(suffix.wait(), TransferResult::Succeeded);
    assert_eq!(adapter.positions(&slot)[0].valid_rows, 0);
    assert!(!adapter.invalidate(&mut slot));
    let mut draft = adapter
        .copy_rows_in(&mut slot, DRAFT, 0, 3, &region(&saved.draft), &mut first)
        .unwrap();
    let mut state = adapter
        .load_private(&mut slot, RECURRENT, &region(&saved.state), &mut first)
        .unwrap();
    assert_eq!(state.wait(), TransferResult::Succeeded);
    assert_eq!(draft.wait(), TransferResult::Succeeded);
    assert_eq!(prefix.wait(), TransferResult::Succeeded);
    assert!(adapter.validate(&mut slot, &saved.positions).unwrap());
    adapter.append(&mut slot, &SUFFIX, &SUFFIX).unwrap();
    adapter.append(&mut source, &SUFFIX, &SUFFIX).unwrap();
    assert_eq!(
        adapter.recurrent_hash(&slot),
        adapter.recurrent_hash(&source)
    );
}

#[test]
fn failed_validation_needs_reset() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut source = new_slot(&adapter, &guard);
    adapter
        .append(&mut source, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    let mut stream = FakeStream::delayed();
    let saved = save(&adapter, &source, &mut stream);
    let mut slot = new_slot(&adapter, &guard);
    // A validation attempted with pending loads poisons this restore.
    adapter.begin_restore(&mut slot, &saved.positions).unwrap();
    let mut a = adapter
        .copy_rows_in(&mut slot, TARGET, 0, 5, &region(&saved.target), &mut stream)
        .unwrap();
    let mut b = adapter
        .copy_rows_in(&mut slot, DRAFT, 0, 3, &region(&saved.draft), &mut stream)
        .unwrap();
    let mut c = adapter
        .load_private(&mut slot, RECURRENT, &region(&saved.state), &mut stream)
        .unwrap();
    assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
    assert!(!adapter.invalidate(&mut slot));
    assert_eq!(c.wait(), TransferResult::Succeeded);
    assert_eq!(a.wait(), TransferResult::Succeeded);
    assert_eq!(b.wait(), TransferResult::Succeeded);
    assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
    assert!(adapter.invalidate(&mut slot));
    assert!(slot.is_valid());
    for missing in 0..3 {
        adapter.begin_restore(&mut slot, &saved.positions).unwrap();
        if missing != 0 {
            let mut copy = adapter
                .copy_rows_in(&mut slot, TARGET, 0, 5, &region(&saved.target), &mut stream)
                .unwrap();
            assert_eq!(copy.wait(), TransferResult::Succeeded);
        }
        if missing != 1 {
            let mut copy = adapter
                .copy_rows_in(&mut slot, DRAFT, 0, 3, &region(&saved.draft), &mut stream)
                .unwrap();
            assert_eq!(copy.wait(), TransferResult::Succeeded);
        }
        if missing != 2 {
            let mut copy = adapter
                .load_private(&mut slot, RECURRENT, &region(&saved.state), &mut stream)
                .unwrap();
            assert_eq!(copy.wait(), TransferResult::Succeeded);
        }
        assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
        let positions = adapter.positions(&slot);
        assert!(!adapter.validate(&mut slot, &positions).unwrap());
        assert!(adapter.invalidate(&mut slot));
    }
    load(&adapter, &mut slot, &saved, &mut stream);
    let mut duplicate = saved.positions.clone();
    *duplicate.last_mut().unwrap() = duplicate[0];
    assert!(!adapter.validate(&mut slot, &duplicate).unwrap());
    assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
    assert!(adapter.invalidate(&mut slot));
    load(&adapter, &mut slot, &saved, &mut stream);
    let mut wrong = saved.positions.clone();
    wrong[0].valid_rows -= 1;
    assert!(!adapter.validate(&mut slot, &wrong).unwrap());
    assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
    assert!(adapter.invalidate(&mut slot));
    load(&adapter, &mut slot, &saved, &mut stream);
    assert!(adapter.validate(&mut slot, &saved.positions).unwrap());
}

#[test]
fn discarded_load_failures() {
    for replace in [false, true] {
        let adapter = FakeAdapter::new(4);
        let guard = Arc::new(Guard::default());
        let mut source = new_slot(&adapter, &guard);
        adapter
            .append(&mut source, &TARGET_TOKENS, &DRAFT_TOKENS)
            .unwrap();
        let mut stream = FakeStream::delayed();
        let saved = save(&adapter, &source, &mut stream);
        let mut slot = new_slot(&adapter, &guard);
        load(&adapter, &mut slot, &saved, &mut stream);
        // All components already exist: a failed rewrite must still reject
        // them.
        adapter.fail_next_transfer();
        {
            let mut failed = adapter
                .copy_rows_in(&mut slot, TARGET, 0, 5, &region(&saved.target), &mut stream)
                .unwrap();
            if replace {
                failed = adapter
                    .load_private(&mut slot, RECURRENT, &region(&saved.state), &mut stream)
                    .unwrap();
            }
            // Dropping or replacing discards the failed result, not the
            // slot's latch.
            drop(failed);
        }
        assert!(!slot.is_valid());
        assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
        assert!(adapter.invalidate(&mut slot));
        adapter
            .append(&mut slot, &TARGET_TOKENS, &DRAFT_TOKENS)
            .unwrap();
    }
}

struct ForeignStream;

impl Stream for ForeignStream {
    fn synchronize(&mut self) -> TransferResult {
        TransferResult::Succeeded
    }
}

#[test]
fn injection_survives_submission_failure() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    adapter.fail_next_allocation();
    assert!(matches!(
        adapter.create_slot(guard.clone()),
        Err(Error::Alloc)
    ));
    let mut slot = new_slot(&adapter, &guard);
    adapter
        .append(&mut slot, &TARGET_TOKENS, &DRAFT_TOKENS)
        .unwrap();
    let mut stream = FakeStream::delayed();
    let mut foreign = ForeignStream;
    let saved = save(&adapter, &slot, &mut stream);
    let before = adapter.recurrent_hash(&slot);
    adapter.fail_next_allocation();
    assert!(matches!(
        adapter.begin_restore(&mut slot, &saved.positions),
        Err(Error::Alloc)
    ));
    assert!(slot.is_valid());
    guard.reject.store(true, Ordering::SeqCst);
    assert!(matches!(
        adapter.begin_restore(&mut slot, &saved.positions),
        Err(Error::Runtime(_))
    ));
    assert_eq!(adapter.recurrent_hash(&slot), before);
    guard.reject.store(false, Ordering::SeqCst);
    let bytes = HostMemory::region(saved.state.len());
    adapter.fail_next_transfer();
    // C++ throws bad_cast for a foreign stream type.
    assert!(matches!(
        adapter.capture_private(&slot, RECURRENT, &bytes, &mut foreign),
        Err(Error::InvalidArgument(_))
    ));
    stream.fail_next_submission();
    assert!(matches!(
        adapter.capture_private(&slot, RECURRENT, &bytes, &mut stream),
        Err(Error::Alloc)
    ));
    assert_eq!(
        adapter
            .capture_private(&slot, RECURRENT, &bytes, &mut stream)
            .unwrap()
            .wait(),
        TransferResult::Failed
    );
    adapter.begin_restore(&mut slot, &saved.positions).unwrap();
    adapter.fail_next_transfer();
    stream.fail_next_submission();
    assert!(matches!(
        adapter.load_private(&mut slot, RECURRENT, &region(&saved.state), &mut stream),
        Err(Error::Alloc)
    ));
    assert!(!adapter.validate(&mut slot, &saved.positions).unwrap());
    assert!(adapter.invalidate(&mut slot));
    assert_eq!(
        adapter
            .capture_private(&slot, RECURRENT, &bytes, &mut stream)
            .unwrap()
            .wait(),
        TransferResult::Failed
    );
}

#[test]
fn completion_ownership() {
    let mut stream = FakeStream::delayed();
    let first = Arc::new(AtomicUsize::new(0));
    let second = Arc::new(AtomicUsize::new(0));
    let (a, b) = (first.clone(), second.clone());
    let mut one = stream
        .submit(move || {
            a.fetch_add(1, Ordering::SeqCst);
            TransferResult::Failed
        })
        .unwrap();
    let two = stream
        .submit(move || {
            b.fetch_add(1, Ordering::SeqCst);
            TransferResult::Succeeded
        })
        .unwrap();
    // Replacing a completion drains the replaced transfer first.
    one = two;
    assert!(first.load(Ordering::SeqCst) == 1 && second.load(Ordering::SeqCst) == 0);
    let mut moved = one;
    assert_eq!(moved.wait(), TransferResult::Succeeded);
    assert_eq!(second.load(Ordering::SeqCst), 1);
    let mut completed = moved;
    assert_eq!(completed.wait(), TransferResult::Succeeded);
    let mut failed = stream.submit(|| TransferResult::Failed).unwrap();
    let mut passed = stream.submit(|| TransferResult::Succeeded).unwrap();
    assert_eq!(stream.synchronize(), TransferResult::Failed);
    assert_eq!(failed.wait(), TransferResult::Failed);
    assert_eq!(passed.wait(), TransferResult::Succeeded);
}

/// A job that waits for its own stream is a programming error; the fake
/// fails it immediately instead of deadlocking.
#[test]
fn reentrant_wait_fails_immediately() {
    let mut stream = FakeStream::delayed();
    let mut own = stream.share();
    let mut completion = stream
        .submit(move || {
            let _ = own.synchronize();
            TransferResult::Succeeded
        })
        .unwrap();
    assert_eq!(completion.wait(), TransferResult::Failed);
}

#[test]
fn input_boundaries() {
    let image_a: Identity = vec![1, 2, 3];
    let image_b: Identity = vec![4, 5, 6];
    let prefix = |token_count, identity: &[u8]| InputPrefix {
        token_count,
        identity: identity.to_vec(),
    };
    let first = InputIdentity::new(8, image_a.clone(), vec![prefix(3, &[])]).unwrap();
    let changed = InputIdentity::new(8, image_b, vec![prefix(3, &[])]).unwrap();
    assert!(first.at(3).unwrap().is_empty());
    assert_eq!(first.at(4).unwrap().len(), 3);
    assert!(first.matches(&changed, 3).unwrap());
    assert!(!first.matches(&changed, 4).unwrap());
    let appended =
        InputIdentity::new(8, vec![9], vec![prefix(3, &[]), prefix(5, &image_a)]).unwrap();
    assert!(first.matches(&appended, 4).unwrap());
    assert!(first.matches(&appended, 5).unwrap());
    assert!(!first.matches(&appended, 6).unwrap());
    assert!(matches!(
        InputIdentity::new(
            8,
            image_a.clone(),
            vec![prefix(5, &[]), prefix(3, &image_a)]
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(first.at(9), Err(Error::InvalidArgument(_))));
    // A capture keeps the identities of the boundaries it inherits (#584).
    for count in [0, 3, 4, 5, 6, 8] {
        let through = appended.through(count);
        assert_eq!(through.token_count(), count);
        for i in 0..=count {
            assert!(through.matches(&appended, i).unwrap());
        }
    }
    let generated = appended.through(10);
    assert_eq!(generated.at(10).unwrap(), appended.at(8).unwrap());
    assert!(generated.matches(&appended, 4).unwrap() && generated.matches(&appended, 6).unwrap());
}

/// The host backing plan is a neutral contract: an adapter with no pinned
/// host backing reports none, and a provider that needs one rejects it.
#[test]
fn backing_plan_defaults_to_none() {
    let adapter = FakeAdapter::new(4);
    assert!(adapter.backing_plan(1 << 20).is_empty());
}
