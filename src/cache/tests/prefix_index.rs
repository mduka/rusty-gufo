//! Port of `tests/cache/prefix_index_test.cpp`. The C++ test also observes
//! the largest heap allocation of a refused admission through a replaced
//! `operator new`; a counting global allocator needs `unsafe`, so these tests
//! check the ledger and the index state only.

mod index_fixture;

use gufo_cache::{
    ComponentAvailability, ComponentDescriptor, ComponentKind, Error, InputIdentity, InputPrefix,
    LedgerStep, PrefixIndex, ResourceLedger, Rows, SelectionReason, SlotId, Token,
};
use index_fixture::{
    INDEX_COMPONENTS, INDEX_LIMITS, index_checkpoint, index_checkpoint_input,
    index_checkpoint_with, index_live, plain, query, resident_components,
};

fn invalid<T: std::fmt::Debug>(result: gufo_cache::Result<T>) {
    assert!(
        matches!(result, Err(Error::InvalidArgument(_))),
        "expected an invalid argument, got {result:?}"
    );
}

fn registered(ledger: &ResourceLedger) -> PrefixIndex {
    let mut index = PrefixIndex::new(ledger).expect("index");
    index
        .register(vec![1], &INDEX_COMPONENTS, None)
        .expect("register");
    index
}

#[test]
fn selection_table() {
    struct Case {
        prompt: Vec<Token>,
        stable: Rows,
        shorter: bool,
        marked: bool,
        live: bool,
        available: bool,
        expected: Rows,
        reason: SelectionReason,
    }
    let case =
        |prompt: &[Token], stable, shorter, marked, live, available, expected, reason| Case {
            prompt: prompt.to_vec(),
            stable,
            shorter,
            marked,
            live,
            available,
            expected,
            reason,
        };
    use SelectionReason::*;
    let cases = [
        case(
            &[1, 2, 3, 4],
            0,
            true,
            false,
            true,
            true,
            3,
            ExactLiveContinuation,
        ),
        case(
            &[1, 2, 3, 4],
            0,
            true,
            false,
            false,
            true,
            3,
            DeepestCheckpoint,
        ),
        case(
            &[1, 2, 3, 4],
            2,
            false,
            false,
            false,
            true,
            0,
            StablePrefixBoundary,
        ),
        case(
            &[1, 2, 3, 4],
            2,
            true,
            false,
            false,
            true,
            3,
            DeepestCheckpoint,
        ),
        case(
            &[1, 2, 3, 4],
            2,
            false,
            true,
            false,
            true,
            3,
            DeepestCheckpoint,
        ),
        case(
            &[1, 2, 3, 4],
            1,
            false,
            true,
            false,
            true,
            0,
            StablePrefixBoundary,
        ),
        case(
            &[1, 2, 3, 4],
            2,
            false,
            false,
            true,
            true,
            0,
            StablePrefixBoundary,
        ),
        case(
            &[1, 2, 3, 4],
            0,
            true,
            false,
            true,
            false,
            3,
            DeepestCheckpoint,
        ),
        case(
            &[1, 2],
            0,
            false,
            false,
            false,
            true,
            0,
            NoCompatibleBoundary,
        ),
        case(
            &[1, 9, 3],
            0,
            false,
            false,
            false,
            true,
            0,
            NoCompatibleBoundary,
        ),
    ];
    for c in &cases {
        let ledger = ResourceLedger::new(INDEX_LIMITS);
        {
            let mut index = registered(&ledger);
            let deep = index_checkpoint(&ledger, &[1, 2, 3]);
            index
                .insert_checkpoint(deep, resident_components(), if c.marked { 2 } else { 0 })
                .expect("insert");
            if c.shorter {
                index
                    .insert_checkpoint(index_checkpoint(&ledger, &[1, 2]), resident_components(), 0)
                    .expect("insert");
            }
            if c.live {
                let mut frontier = index_live(&[1, 2, 3], 1, &[]);
                frontier.available = c.available;
                index.insert_live(frontier).expect("insert");
            }
            let result = index
                .lookup(&query(&c.prompt, c.stable, &[], Vec::new()))
                .expect("lookup");
            assert_eq!(result.reason, c.reason);
            assert_eq!(
                result.selected.as_ref().map_or(0, |s| s.boundary),
                c.expected
            );
            if let Some(selected) = &result.selected
                && selected.checkpoint.is_some()
            {
                assert_eq!(selected.transfer_bytes, 3 * 4 + 2 + 32);
            }
            if c.shorter && c.expected == 3 {
                assert_eq!(result.candidates.last().expect("candidate").boundary, 2);
            }
            let cached = index
                .cached_prefix_tokens(&query(&c.prompt, c.stable, &[], Vec::new()))
                .expect("cached");
            assert_eq!(
                cached,
                if c.prompt.len() >= 3 && c.prompt[1] == 2 {
                    3
                } else {
                    0
                }
            );
            let checkpoints = index.lookup(&plain(&c.prompt)).expect("lookup");
            for minimum in 0..=c.prompt.len() as Rows + 1 {
                let expected = checkpoints
                    .candidates
                    .iter()
                    .any(|candidate| candidate.live.is_none() && candidate.boundary >= minimum);
                let mut q = query(&c.prompt, c.stable, &[], Vec::new());
                q.reuse = false;
                assert_eq!(
                    index.has_checkpoint(&q, minimum).expect("presence"),
                    expected
                );
            }
        }
        assert_eq!(ledger.snapshot().total_bytes, 0);
    }
}

/// A window checkpoint transfers only the rows from its first retained
/// chunk.
#[test]
fn window_transfer_bytes() {
    const WINDOWED: [ComponentDescriptor; 2] = [
        ComponentDescriptor::window(1, 1, 8, 4, 6),
        ComponentDescriptor::private(3, 1, 32),
    ];
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index.register(vec![1], &WINDOWED, None).expect("register");
        // Window [7, 13), first chunk row 4.
        let tokens = vec![7; 13];
        index
            .insert_checkpoint(
                index_checkpoint_with(&ledger, &tokens, &[1], &[], &WINDOWED, None),
                vec![
                    ComponentAvailability::new(1, true, false),
                    ComponentAvailability::new(3, true, false),
                ],
                0,
            )
            .expect("insert");
        let result = index.lookup(&plain(&tokens)).expect("lookup");
        let selected = result.selected.expect("selected");
        assert_eq!(selected.boundary, 13);
        assert_eq!(selected.transfer_bytes, (13 - 4) * 8 + 32);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn checkpoint_presence() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let tokens = [1, 2, 3, 4];
    index
        .insert_live(index_live(&tokens, 1, &[]))
        .expect("live");
    assert!(!index.has_checkpoint(&plain(&tokens), 0).expect("presence"));
    let short = index
        .insert_checkpoint(index_checkpoint(&ledger, &[1, 2]), resident_components(), 0)
        .expect("insert");
    let long = index
        .insert_checkpoint(
            index_checkpoint_input(&ledger, &tokens, &[9]),
            resident_components(),
            0,
        )
        .expect("insert");
    assert!(index.has_checkpoint(&plain(&tokens), 2).expect("presence"));
    assert!(!index.has_checkpoint(&plain(&tokens), 3).expect("presence"));
    assert!(
        index
            .has_checkpoint(&query(&tokens, 0, &[9], Vec::new()), 4)
            .expect("presence")
    );
    assert!(
        !index
            .has_checkpoint(&query(&[1, 2, 9, 4], 0, &[9], Vec::new()), 4)
            .expect("presence")
    );
    index
        .set_availability(
            long,
            vec![
                ComponentAvailability::new(1, true, false),
                ComponentAvailability::new(2, true, false),
                ComponentAvailability::new(3, false, false),
            ],
        )
        .expect("availability");
    assert!(
        !index
            .has_checkpoint(&query(&tokens, 0, &[9], Vec::new()), 4)
            .expect("presence")
    );
    index.erase(short);
    assert!(!index.has_checkpoint(&plain(&tokens), 2).expect("presence"));
    index
        .set_availability(long, resident_components())
        .expect("availability");
    let mut bad = plain(&tokens);
    bad.input = InputIdentity::plain(1, Vec::new());
    invalid(index.has_checkpoint(&bad, 0));
    // A resident presence check needs no candidate-list reservation, even
    // when every further metadata admission is refused.
    let before = ledger.snapshot().total_bytes;
    ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
    assert!(
        index
            .has_checkpoint(&query(&tokens, 0, &[9], Vec::new()), 4)
            .expect("presence")
    );
    assert_eq!(ledger.snapshot().total_bytes, before);
}

#[test]
fn images_and_learning() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let text = [1, 2, 3];
    let image = [1, 2, 3, 248056, 4];
    let appended = [1, 2, 3, 248056, 4, 248056, 5];
    let before = index
        .insert_checkpoint(index_checkpoint(&ledger, &text), resident_components(), 0)
        .expect("insert");
    let first = index
        .insert_checkpoint(
            index_checkpoint_input(&ledger, &image, &[10]),
            resident_components(),
            0,
        )
        .expect("insert");
    let live = index
        .insert_live(index_live(&image, 7, &[10]))
        .expect("live");
    let prefixes = vec![
        InputPrefix {
            token_count: 3,
            identity: Vec::new(),
        },
        InputPrefix {
            token_count: 5,
            identity: vec![10],
        },
    ];
    let q = query(&appended, 0, &[30], prefixes);
    let lookup = index.lookup(&q).expect("lookup");
    assert_eq!(
        lookup.selected.expect("selected").live.expect("live").slot,
        SlotId(7)
    );
    assert_eq!(index.cached_prefix_tokens(&q).expect("cached"), 5);
    assert_eq!(index.common_prefix_tokens(&q).expect("common"), 5);
    let three = vec![InputPrefix {
        token_count: 3,
        identity: Vec::new(),
    }];
    let q = query(&image, 0, &[20], three);
    assert_eq!(
        index
            .lookup(&q)
            .expect("lookup")
            .selected
            .expect("selected")
            .boundary,
        3
    );
    assert_eq!(index.common_prefix_tokens(&q).expect("common"), 3);
    assert_eq!(
        index
            .lookup(&plain(&image))
            .expect("lookup")
            .selected
            .expect("selected")
            .boundary,
        3
    );
    index.erase(before);
    assert_eq!(
        index.lookup(&q).expect("lookup").reason,
        SelectionReason::InputIdentity
    );
    assert_eq!(index.common_prefix_tokens(&q).expect("common"), 0);
    index.erase(first);
    index.set_live_available(live, false).expect("live");
    assert_eq!(
        index
            .cached_prefix_tokens(&query(&image, 0, &[10], Vec::new()))
            .expect("cached"),
        0
    );
    assert_eq!(
        index
            .common_prefix_tokens(&query(&image, 0, &[10], Vec::new()))
            .expect("common"),
        5
    );
    assert_eq!(
        index
            .common_prefix_tokens(&query(&[1, 2], 0, &[10], Vec::new()))
            .expect("common"),
        2
    );
    assert_eq!(
        index.common_prefix_tokens(&plain(&[1, 2])).expect("common"),
        0
    );
    index.erase(live);
    // The legacy shared-prefix peeks: branches teach their divergence even
    // when no exact checkpoint exists at that boundary; availability is
    // ignored.
    index
        .insert_checkpoint(
            index_checkpoint(&ledger, &[1, 2, 3, 4, 5]),
            resident_components(),
            0,
        )
        .expect("insert");
    let unavailable = index
        .insert_live(index_live(&[1, 2, 3, 6, 7], 8, &[]))
        .expect("live");
    index.set_live_available(unavailable, false).expect("live");
    assert_eq!(
        index
            .common_prefix_tokens(&plain(&[1, 2, 3, 6, 9]))
            .expect("common"),
        4
    );
    assert_eq!(
        index.common_prefix_tokens(&plain(&[1, 2])).expect("common"),
        2
    );
    assert_eq!(
        index.common_prefix_tokens(&plain(&[9, 9])).expect("common"),
        0
    );
}

#[test]
fn coherence_and_fallback() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let tokens = [1, 2, 3, 4];
    let full = index_checkpoint(&ledger, &tokens);
    let mut missing = resident_components();
    missing.pop();
    let id = index
        .insert_checkpoint(full.clone(), missing.clone(), 0)
        .expect("insert");
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
    index
        .set_availability(
            id,
            vec![
                ComponentAvailability::new(1, true, true),
                ComponentAvailability::new(2, true, false),
                ComponentAvailability::new(3, false, true),
            ],
        )
        .expect("availability");
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
    index
        .set_availability(id, resident_components())
        .expect("availability");
    let selected = index
        .lookup(&plain(&tokens))
        .expect("lookup")
        .selected
        .expect("selected");
    assert!(std::sync::Arc::ptr_eq(
        selected.checkpoint.as_ref().expect("checkpoint"),
        &full
    ));
    // A live frontier cannot stand in for the stable fallback snapshot.
    let short_live = index
        .insert_live(index_live(&[1, 2], 4, &[]))
        .expect("live");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .selected
            .expect("selected")
            .boundary,
        2
    );
    index.erase(short_live);
    let shorter = index
        .insert_checkpoint(index_checkpoint(&ledger, &[1, 2]), missing.clone(), 0)
        .expect("insert");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .reason,
        SelectionReason::StablePrefixBoundary
    );
    index
        .set_availability(shorter, resident_components())
        .expect("availability");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .selected
            .expect("selected")
            .boundary,
        4
    );
    index.erase(shorter);
    // A mark on another compatible later checkpoint also attests the
    // fallback.
    let marked = index
        .insert_checkpoint(
            index_checkpoint(&ledger, &[1, 2, 3]),
            resident_components(),
            2,
        )
        .expect("insert");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .selected
            .expect("selected")
            .boundary,
        4
    );
    index.erase(marked);
    // Missing draft components and changed layouts never become hits, even
    // with the same compatibility bytes.
    let incomplete =
        index_checkpoint_with(&ledger, &tokens, &[1], &[], &INDEX_COMPONENTS[..1], None);
    let partial = index
        .insert_checkpoint(incomplete, resident_components(), 0)
        .expect("insert");
    index.erase(id);
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
    index.erase(partial);
    let mut changed = INDEX_COMPONENTS;
    changed[0].layout_version += 1;
    index
        .insert_checkpoint(
            index_checkpoint_with(&ledger, &tokens, &[1], &[], &changed, None),
            resident_components(),
            0,
        )
        .expect("insert");
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
    let mut frontier = index_live(&tokens, 1, &[]);
    frontier.positions.last_mut().expect("position").valid_rows -= 1;
    index.insert_live(frontier.clone()).expect("live");
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
    frontier.positions.pop();
    index.insert_live(frontier).expect("live");
    assert_eq!(
        index.lookup(&plain(&tokens)).expect("lookup").reason,
        SelectionReason::MissingComponent
    );
}

#[test]
fn checkpoint_private_boundary() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let tokens = [1, 2, 3, 4];
    for position in [3, 5] {
        let malformed = index_checkpoint_with(
            &ledger,
            &tokens,
            &[1],
            &[],
            &INDEX_COMPONENTS,
            Some(position),
        );
        let entry = index
            .insert_checkpoint(malformed, resident_components(), 0)
            .expect("insert");
        assert_eq!(
            index.lookup(&plain(&tokens)).expect("lookup").reason,
            SelectionReason::MissingComponent
        );
        assert_eq!(
            index.cached_prefix_tokens(&plain(&tokens)).expect("cached"),
            0
        );
        assert!(!index.has_checkpoint(&plain(&tokens), 0).expect("presence"));
        index.erase(entry);
    }
    let deep = index
        .insert_checkpoint(index_checkpoint(&ledger, &tokens), resident_components(), 0)
        .expect("insert");
    // An incoherent shorter checkpoint cannot supply a stable fallback.
    let malformed = index_checkpoint_with(&ledger, &[1, 2], &[1], &[], &INDEX_COMPONENTS, Some(1));
    let entry = index
        .insert_checkpoint(malformed, resident_components(), 0)
        .expect("insert");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .reason,
        SelectionReason::StablePrefixBoundary
    );
    index.erase(entry);
    // An incoherent later checkpoint cannot attest an established fallback
    // either.
    let malformed =
        index_checkpoint_with(&ledger, &[1, 2, 3], &[1], &[], &INDEX_COMPONENTS, Some(2));
    let entry = index
        .insert_checkpoint(malformed, resident_components(), 2)
        .expect("insert");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .reason,
        SelectionReason::StablePrefixBoundary
    );
    index.erase(entry);
    index
        .insert_checkpoint(index_checkpoint(&ledger, &[1, 2]), resident_components(), 0)
        .expect("insert");
    assert_eq!(
        index
            .lookup(&query(&tokens, 2, &[], Vec::new()))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        deep
    );
}

#[test]
fn ties_and_isolation() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    index
        .register(vec![2], &INDEX_COMPONENTS, None)
        .expect("register");
    let tokens = [1, 2, 3];
    let prompt = [1, 2, 3, 4];
    let earlier = index_checkpoint(&ledger, &tokens);
    let later = index_checkpoint(&ledger, &tokens);
    let second = index
        .insert_checkpoint(later, resident_components(), 0)
        .expect("insert");
    index
        .insert_checkpoint(earlier.clone(), resident_components(), 0)
        .expect("insert");
    let selected = index
        .lookup(&plain(&prompt))
        .expect("lookup")
        .selected
        .expect("selected");
    assert!(std::sync::Arc::ptr_eq(
        selected.checkpoint.as_ref().expect("checkpoint"),
        &earlier
    ));
    let b = index
        .insert_live(index_live(&tokens, 2, &[]))
        .expect("live");
    let a = index
        .insert_live(index_live(&tokens, 1, &[]))
        .expect("live");
    assert_eq!(
        index
            .lookup(&plain(&prompt))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        a
    );
    index.erase(a);
    assert_eq!(
        index
            .lookup(&plain(&prompt))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        b
    );
    index.erase(b);
    let deeper = index
        .insert_checkpoint(index_checkpoint(&ledger, &prompt), resident_components(), 0)
        .expect("insert");
    index
        .insert_live(index_live(&tokens, 1, &[]))
        .expect("live");
    assert_eq!(
        index
            .lookup(&plain(&prompt))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        deeper
    );
    let mut q = plain(&prompt);
    q.compatibility = vec![2];
    assert!(index.lookup(&q).expect("lookup").selected.is_none());
    q.compatibility = vec![3];
    assert_eq!(
        index.lookup(&q).expect("lookup").reason,
        SelectionReason::UnknownCompatibility
    );
    let mut q = plain(&prompt);
    q.reuse = false;
    assert_eq!(
        index.lookup(&q).expect("lookup").reason,
        SelectionReason::Disabled
    );
    assert_eq!(index.cached_prefix_tokens(&q).expect("cached"), 4);
    let pin = index
        .lookup(&plain(&prompt))
        .expect("lookup")
        .selected
        .expect("selected")
        .checkpoint
        .expect("checkpoint");
    index.erase(deeper);
    assert_eq!(pin.boundary(), 4);
    index.erase(second);
    index.erase(second);
}

#[test]
fn long_prompt_and_memory() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let mut prompt = vec![7; 131072];
        let checkpoints: Vec<_> = (1024..=prompt.len())
            .step_by(1024)
            .map(|count| index_checkpoint(&ledger, &prompt[..count]))
            .collect();
        let mut forward = registered(&ledger);
        let mut reverse = registered(&ledger);
        let empty = forward.metadata_bytes();
        for checkpoint in &checkpoints {
            forward
                .insert_checkpoint(checkpoint.clone(), resident_components(), 0)
                .expect("insert");
        }
        let entries: Vec<_> = checkpoints
            .iter()
            .rev()
            .map(|checkpoint| {
                reverse
                    .insert_checkpoint(checkpoint.clone(), resident_components(), 0)
                    .expect("insert")
            })
            .collect();
        assert_eq!(forward.metadata_bytes(), reverse.metadata_bytes());
        assert!(forward.metadata_bytes() < prompt.len() * 4 + 128 * 1024);
        let result = reverse.lookup(&plain(&prompt)).expect("lookup");
        assert_eq!(result.selected.as_ref().expect("selected").boundary, 131072);
        assert_eq!(result.candidates.len(), 128);
        *prompt.last_mut().expect("token") = 9;
        assert_eq!(
            reverse
                .cached_prefix_tokens(&plain(&prompt))
                .expect("cached"),
            130048
        );
        assert_eq!(
            reverse
                .common_prefix_tokens(&plain(&prompt))
                .expect("common"),
            131071
        );
        for id in entries {
            reverse.erase(id);
        }
        assert_eq!(reverse.metadata_bytes(), empty);
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn prefix_churn() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    {
        let mut index = registered(&ledger);
        let prompt = vec![7; 131072];
        index
            .insert_checkpoint(index_checkpoint(&ledger, &prompt), resident_components(), 0)
            .expect("insert");
        let retained = index.metadata_bytes();
        for count in (128..prompt.len()).step_by(128) {
            let entry = index
                .insert_live(index_live(&vec![7; count], 1, &[]))
                .expect("live");
            index.erase(entry);
            assert_eq!(index.metadata_bytes(), retained);
        }
        let result = index.lookup(&plain(&prompt)).expect("lookup");
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(
            result.selected.expect("selected").boundary,
            prompt.len() as Rows
        );
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}

#[test]
fn deferred_compaction() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let tokens = [1, 2, 3, 4, 5];
    index
        .insert_checkpoint(index_checkpoint(&ledger, &tokens), resident_components(), 0)
        .expect("insert");
    let retained = index.metadata_bytes();
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        let short_live = index
            .insert_live(index_live(&[1, 2], 1, &[]))
            .expect("live");
        ledger.fail_after(step, 0).expect("fault");
        index.erase(short_live);
        assert_eq!(
            index
                .lookup(&plain(&tokens))
                .expect("lookup")
                .candidates
                .len(),
            1
        );
        assert_eq!(
            index.cached_prefix_tokens(&plain(&[1, 2])).expect("cached"),
            0
        );
        assert!(index.metadata_bytes() > retained);
        let retry = index
            .insert_live(index_live(&[1, 2, 3], 1, &[]))
            .expect("live");
        index.erase(retry);
        assert_eq!(index.metadata_bytes(), retained);
    }
}

#[test]
fn admission_before_allocation() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let mut index = registered(&ledger);
    let prompt = vec![7; 131072];
    let checkpoint = index_checkpoint(&ledger, &prompt);
    let before = ledger.snapshot().total_bytes;
    ledger.fail_after(LedgerStep::Reserve, 1).expect("fault");
    let rejected = index.insert_checkpoint(checkpoint.clone(), resident_components(), 0);
    assert!(rejected.is_err_and(|e| e.is_alloc()));
    assert_eq!(ledger.snapshot().total_bytes, before);
    index
        .insert_checkpoint(checkpoint, resident_components(), 0)
        .expect("insert");
    let prefix = index_checkpoint(&ledger, &prompt[..1024]);
    let split_before = ledger.snapshot().total_bytes;
    ledger.fail_after(LedgerStep::Reserve, 2).expect("fault");
    let rejected = index.insert_checkpoint(prefix.clone(), resident_components(), 0);
    assert!(rejected.is_err_and(|e| e.is_alloc()));
    assert_eq!(ledger.snapshot().total_bytes, split_before);
    let inventory: Vec<ComponentDescriptor> = (0..1024)
        .map(|i| ComponentDescriptor::private(i, 1, 32))
        .collect();
    ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
    let rejected = index.register(vec![2], &inventory, None);
    assert!(rejected.is_err_and(|e| e.is_alloc()));
    assert_eq!(ledger.snapshot().total_bytes, split_before);
}

#[test]
fn admission_and_validation() {
    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let original = [1, 2, 3, 4];
    let split = [1, 2, 9];
    let parent_tokens = [1, 2];
    let retained = index_checkpoint(&ledger, &original);
    let branch = index_checkpoint(&ledger, &split);
    let parent = index_checkpoint(&ledger, &parent_tokens);
    for step in [LedgerStep::Reserve, LedgerStep::Convert] {
        for failure in 0..5 {
            let mut index = registered(&ledger);
            index
                .insert_checkpoint(retained.clone(), resident_components(), 0)
                .expect("insert");
            let bytes = ledger.snapshot().total_bytes;
            ledger.fail_after(step, failure).expect("fault");
            let failed = match index.insert_checkpoint(branch.clone(), resident_components(), 0) {
                Ok(_) => false,
                Err(error) => {
                    assert!(error.is_alloc());
                    true
                }
            };
            ledger.clear_faults();
            let selected = index
                .lookup(&plain(&original))
                .expect("lookup")
                .selected
                .expect("selected");
            assert!(std::sync::Arc::ptr_eq(
                selected.checkpoint.as_ref().expect("checkpoint"),
                &retained
            ));
            if failed {
                assert_eq!(ledger.snapshot().total_bytes, bytes);
            } else {
                let selected = index
                    .lookup(&plain(&split))
                    .expect("lookup")
                    .selected
                    .expect("selected");
                assert!(std::sync::Arc::ptr_eq(
                    selected.checkpoint.as_ref().expect("checkpoint"),
                    &branch
                ));
            }
        }
    }
    let mut index = registered(&ledger);
    let original_id = index
        .insert_checkpoint(retained.clone(), resident_components(), 0)
        .expect("insert");
    let parent_id = index
        .insert_checkpoint(parent, resident_components(), 0)
        .expect("insert");
    let branch_id = index
        .insert_checkpoint(branch, resident_components(), 0)
        .expect("insert");
    index.erase(parent_id);
    assert_eq!(
        index
            .lookup(&plain(&original))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        original_id
    );
    assert_eq!(
        index
            .lookup(&plain(&split))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        branch_id
    );
    index.erase(original_id);
    index.erase(branch_id);
    assert_eq!(
        index
            .cached_prefix_tokens(&plain(&original))
            .expect("cached"),
        0
    );
    invalid(index.register(vec![1], &INDEX_COMPONENTS[..1], None));
    invalid(index.insert_checkpoint(
        retained.clone(),
        vec![ComponentAvailability::new(9, true, false)],
        0,
    ));
    invalid(index.insert_checkpoint(
        retained.clone(),
        vec![
            ComponentAvailability::new(1, true, false),
            ComponentAvailability::new(1, true, false),
        ],
        0,
    ));
    invalid(index.insert_checkpoint(retained.clone(), resident_components(), 5));
    invalid(index.lookup(&query(&original, 5, &[], Vec::new())));
    let mut q = plain(&original);
    q.input = InputIdentity::plain(1, Vec::new());
    invalid(index.lookup(&q));
    let id = index
        .insert_checkpoint(retained, resident_components(), 0)
        .expect("insert");
    let old_bytes = ledger.snapshot().total_bytes;
    ledger.fail_after(LedgerStep::Reserve, 0).expect("fault");
    let failed = index.set_availability(id, Vec::new());
    assert!(failed.is_err_and(|e| e.is_alloc()));
    assert_eq!(ledger.snapshot().total_bytes, old_bytes);
    assert_eq!(
        index
            .lookup(&plain(&original))
            .expect("lookup")
            .selected
            .expect("selected")
            .entry,
        id
    );
}

/// Durable, mixed and resident candidates of one publication, and the disk
/// catalog's eviction, against a real disk store.
#[test]
fn durable_mixed_and_catalog() {
    use std::sync::Arc;

    use gufo_cache::disk::{
        DiskCatalog, DiskComponent, DiskManifest, DiskPayload, DiskStore, DiskWriteBuffer,
        disk_checksum,
    };

    let ledger = ResourceLedger::new(INDEX_LIMITS);
    let dir = tempfile::Builder::new()
        .prefix("gufo-index-test-")
        .tempdir()
        .expect("tempdir");
    {
        let store = Arc::new(DiskStore::open(&ledger, dir.path(), 1 << 20).expect("store"));
        let digest = [7u8; 32];
        let mut index = PrefixIndex::new(&ledger).expect("index");
        index
            .register(vec![1], &INDEX_COMPONENTS, Some(digest))
            .expect("register");
        let tokens = [1, 2, 3, 4];
        let checkpoint = index_checkpoint(&ledger, &tokens);
        let mut files = Vec::new();
        let mut components = Vec::new();
        for (i, c) in checkpoint.components().iter().enumerate() {
            let bytes = if c.descriptor.kind == ComponentKind::PrivateState {
                c.descriptor.state_bytes
            } else {
                c.position.valid_rows as usize * c.descriptor.row_bytes
            };
            let contents = vec![i as u8; bytes];
            let payload = DiskPayload {
                file: [i as u8 + 1; 16],
                bytes: bytes as u64,
                checksum: disk_checksum(&contents, 0),
            };
            let private = c.descriptor.kind == ComponentKind::PrivateState;
            components.push(DiskComponent {
                descriptor: c.descriptor,
                position: c.position,
                chunks: Vec::new(),
                tail: (!private).then_some(payload),
                private_state: private.then_some(payload),
            });
            files.push((payload.file, contents));
        }
        let manifest = DiskManifest {
            checkpoint: checkpoint.id(),
            lineage: checkpoint.lineage(),
            compatibility: digest,
            input: checkpoint.input().clone(),
            tokens: tokens.to_vec(),
            components,
            ..DiskManifest::default()
        };
        let buffers: Vec<DiskWriteBuffer<'_>> = files
            .iter()
            .map(|(file, bytes)| DiskWriteBuffer {
                private_file: true,
                file: *file,
                bytes,
            })
            .collect();
        store
            .publish([9; 16], &manifest, &buffers)
            .expect("publish");
        let description = store
            .describe(checkpoint.id())
            .expect("describe")
            .expect("description");
        let entry = index
            .insert_checkpoint(checkpoint.clone(), resident_components(), 0)
            .expect("insert");
        index
            .attach_durable(entry, description.clone())
            .expect("attach");
        let resident = index.lookup(&plain(&tokens)).expect("lookup");
        assert_eq!(resident.reason, SelectionReason::DeepestCheckpoint);
        assert!(
            resident
                .selected
                .as_ref()
                .expect("selected")
                .durable
                .is_none()
        );
        drop(resident);
        index
            .set_availability(
                entry,
                vec![
                    ComponentAvailability::new(1, true, true),
                    ComponentAvailability::new(2, true, true),
                    ComponentAvailability::new(3, false, true),
                ],
            )
            .expect("availability");
        let mixed = index.lookup(&plain(&tokens)).expect("lookup");
        assert_eq!(mixed.reason, SelectionReason::DeepestMixedCheckpoint);
        let selected = mixed.selected.as_ref().expect("selected");
        assert!(selected.disk_pin.is_active());
        assert!(selected.uses_disk(gufo_cache::ComponentId(3)));
        assert!(!selected.uses_disk(gufo_cache::ComponentId(1)));
        drop(mixed);
        index.drop_resident(entry);
        let durable = index.lookup(&plain(&tokens)).expect("lookup");
        assert_eq!(durable.reason, SelectionReason::DeepestDurableCheckpoint);
        assert!(
            durable
                .selected
                .as_ref()
                .expect("selected")
                .checkpoint
                .is_none()
        );
        assert!(index.has_checkpoint(&plain(&tokens), 4).expect("presence"));
        drop(durable);
        // A durable-only insert of the same publication; the catalog then
        // retires it and both entries leave the index.
        index
            .insert_durable(&[1], description.clone(), 0)
            .expect("durable insert");
        let mut catalog =
            DiskCatalog::new(&ledger, store.clone(), &mut index, u64::MAX).expect("catalog");
        assert_eq!(catalog.size(), 1);
        assert!(catalog.find(checkpoint.id()).is_some());
        catalog.touch(checkpoint.id()).expect("touch");
        assert!(catalog.evict_one(&mut index).expect("evict").is_some());
        assert_eq!(catalog.size(), 0);
        assert_eq!(
            index.lookup(&plain(&tokens)).expect("lookup").reason,
            SelectionReason::NoCompatibleBoundary
        );
        drop((catalog, description, checkpoint));
    }
    assert_eq!(ledger.snapshot().total_bytes, 0);
}
