//! Port of `tests/cache/lifecycle_test.cpp`.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gufo_cache::testing::{DRAFT, FakeAdapter, FakeSlot, FakeStream, RECURRENT, TARGET};
use gufo_cache::{
    Adapter, Completion, ComponentId, Error, HostMemory, InputIdentity, InputPrefix, MutationGuard,
    Rows, Token, TransferResult,
};

type Preserve = Box<dyn Fn(&FakeSlot) + Send + Sync>;

#[derive(Default)]
struct Guard {
    preserve: Mutex<Option<Preserve>>,
    reject: AtomicBool,
    releases: AtomicUsize,
}

impl MutationGuard<FakeSlot> for Guard {
    fn before_overwrite(
        &self,
        slot: &FakeSlot,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> gufo_cache::Result<()> {
        if let Some(preserve) = self.preserve.lock().unwrap().as_ref() {
            preserve(slot);
        }
        if self.reject.load(Ordering::SeqCst) {
            return Err(Error::Runtime("refused".into()));
        }
        Ok(())
    }

    fn before_release(&self, _: &FakeSlot, _: ComponentId, _: Rows, _: Rows) {
        self.releases.fetch_add(1, Ordering::SeqCst);
    }
}

const TOKENS: [Token; 2] = [1, 2];

#[test]
fn release_after_refusal() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut slot = adapter.create_slot(guard.clone()).unwrap();
    adapter.append(&mut slot, &TOKENS, &TOKENS).unwrap();
    guard.reject.store(true, Ordering::SeqCst);
    assert!(matches!(
        adapter.append(&mut slot, &TOKENS, &TOKENS),
        Err(Error::Runtime(_))
    ));
    assert!(slot.is_valid());
    assert!(adapter.invalidate(&mut slot));
    assert!(slot.is_valid());
    guard.reject.store(false, Ordering::SeqCst);
    // Cold execution after reset.
    adapter.append(&mut slot, &TOKENS, &TOKENS).unwrap();
    guard.reject.store(true, Ordering::SeqCst);
    // Dropping uses the nonthrowing release path.
    drop(slot);
    assert_eq!(guard.releases.load(Ordering::SeqCst), 4);
}

#[test]
fn capture_pins_and_destruction() {
    let adapter = FakeAdapter::new(4);
    let guard = Arc::new(Guard::default());
    let mut slot = adapter.create_slot(guard).unwrap();
    adapter.append(&mut slot, &TOKENS, &TOKENS).unwrap();
    let before = adapter.positions(&slot);
    let mut stream = FakeStream::delayed();
    let state = HostMemory::region(adapter.components().last().unwrap().state_bytes);
    let mut capture = adapter
        .capture_private(&slot, RECURRENT, &state, &mut stream)
        .unwrap();
    assert!(!capture.ready());
    assert!(matches!(
        adapter.append(&mut slot, &TOKENS, &TOKENS),
        Err(Error::Logic(_))
    ));
    assert_eq!(adapter.positions(&slot), before);
    assert!(!adapter.invalidate(&mut slot));
    assert_eq!(adapter.positions(&slot), before);
    assert!(matches!(
        adapter.begin_restore(&mut slot, &before),
        Err(Error::Logic(_))
    ));
    assert_eq!(adapter.positions(&slot), before);
    assert_eq!(capture.wait(), TransferResult::Succeeded);
    let rows = HostMemory::region(8);
    let mut read = adapter
        .copy_rows_out(&slot, TARGET, 0, 2, &rows, &mut stream)
        .unwrap();
    assert!(!adapter.invalidate(&mut slot));
    // Destruction drains reads before freeing the rows.
    drop(slot);
    assert!(read.ready());
    assert_eq!(read.wait(), TransferResult::Succeeded);
    assert_eq!(rows.to_vec().unwrap()[0], 1);
}

fn host_preservation(delayed: bool) {
    let adapter = Arc::new(FakeAdapter::new(4));
    let guard = Arc::new(Guard::default());
    let mut slot = adapter.create_slot(guard.clone()).unwrap();
    adapter.append(&mut slot, &[7, 8], &[7, 8]).unwrap();
    let positions = adapter.positions(&slot);
    let mut stream = if delayed {
        FakeStream::delayed()
    } else {
        FakeStream::new()
    };
    let preserve_stream = Arc::new(Mutex::new(FakeStream::delayed()));
    let rows = HostMemory::region(8);
    let state = HostMemory::region(adapter.components().last().unwrap().state_bytes);
    assert_eq!(
        adapter
            .copy_rows_out(&slot, TARGET, 0, 2, &rows, &mut stream)
            .unwrap()
            .wait(),
        TransferResult::Succeeded
    );
    assert_eq!(
        adapter
            .capture_private(&slot, RECURRENT, &state, &mut stream)
            .unwrap()
            .wait(),
        TransferResult::Succeeded
    );
    let preserved = Arc::new(AtomicUsize::new(0));
    {
        let (adapter, stream, rows, preserved) = (
            adapter.clone(),
            preserve_stream.clone(),
            rows.clone(),
            preserved.clone(),
        );
        *guard.preserve.lock().unwrap() = Some(Box::new(move |slot: &FakeSlot| {
            assert!(slot.is_valid());
            let saved = HostMemory::region(8);
            let mut stream = stream.lock().unwrap();
            assert_eq!(
                adapter
                    .copy_rows_out(slot, TARGET, 0, 2, &saved, &mut *stream)
                    .unwrap()
                    .wait(),
                TransferResult::Succeeded
            );
            assert_eq!(saved.to_vec().unwrap(), rows.to_vec().unwrap());
            preserved.fetch_add(1, Ordering::SeqCst);
        }));
    }
    adapter.begin_restore(&mut slot, &positions).unwrap();
    assert_eq!(preserved.load(Ordering::SeqCst), 2);
    *guard.preserve.lock().unwrap() = None;
    let mut a = adapter
        .copy_rows_in(&mut slot, TARGET, 0, 2, &rows, &mut stream)
        .unwrap();
    let mut b = adapter
        .copy_rows_in(&mut slot, DRAFT, 0, 2, &rows, &mut stream)
        .unwrap();
    let mut c = adapter
        .load_private(&mut slot, RECURRENT, &state, &mut stream)
        .unwrap();
    assert_eq!(c.wait(), TransferResult::Succeeded);
    assert_eq!(a.wait(), TransferResult::Succeeded);
    assert_eq!(b.wait(), TransferResult::Succeeded);
    assert!(adapter.validate(&mut slot, &positions).unwrap());
}

#[test]
fn host_preservation_immediate() {
    host_preservation(false);
}

#[test]
fn host_preservation_delayed() {
    host_preservation(true);
}

#[test]
fn identity_bounds() {
    let prefix = |token_count, identity: Vec<u8>| InputPrefix {
        token_count,
        identity,
    };
    let input =
        InputIdentity::new(8, vec![9], vec![prefix(3, vec![]), prefix(3, vec![1])]).unwrap();
    // Equal boundaries keep the first match.
    assert!(input.at(3).unwrap().is_empty());
    assert!(matches!(
        InputIdentity::new(8, vec![9], vec![prefix(10, vec![])]),
        Err(Error::InvalidArgument(_))
    ));
}

#[test]
fn guard_must_settle_preservation() {
    let adapter = Arc::new(FakeAdapter::new(4));
    let guard = Arc::new(Guard::default());
    let mut slot = adapter.create_slot(guard.clone()).unwrap();
    adapter.append(&mut slot, &TOKENS, &TOKENS).unwrap();
    let positions = adapter.positions(&slot);
    let stream = Arc::new(Mutex::new(FakeStream::delayed()));
    let saved = HostMemory::region(8);
    let copies: Arc<Mutex<Vec<Completion>>> = Arc::default();
    {
        let (adapter, stream, saved, copies) = (
            adapter.clone(),
            stream.clone(),
            saved.clone(),
            copies.clone(),
        );
        *guard.preserve.lock().unwrap() = Some(Box::new(move |slot: &FakeSlot| {
            let mut stream = stream.lock().unwrap();
            let copy = adapter
                .copy_rows_out(slot, TARGET, 0, 2, &saved, &mut *stream)
                .unwrap();
            copies.lock().unwrap().push(copy);
        }));
    }
    assert!(matches!(
        adapter.begin_restore(&mut slot, &positions),
        Err(Error::Logic(_))
    ));
    assert!(slot.is_valid());
    assert_eq!(adapter.positions(&slot), positions);
    *guard.preserve.lock().unwrap() = None;
    copies.lock().unwrap().clear();
    adapter.append(&mut slot, &TOKENS, &TOKENS).unwrap();
}
