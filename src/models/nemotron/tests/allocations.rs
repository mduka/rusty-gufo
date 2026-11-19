//! No forward pass allocates or frees device memory: everything a pass routes
//! with is allocated with its session (the extension's `AllocateChunk`), so
//! a pass never returns memory to the stream-ordered pool while kernels it
//! queued still use it. A first round of every operation on existing
//! sessions allocates what its shapes need once (chunk positions, the
//! verify rows, the batch scratch); a second round of the same operations
//! must allocate and free nothing (`gufo_hip::thread_allocation_events`):
//! a short and a two-chunk prefill, one-token decoding, a summarized
//! decode, a verified block committed in part, a batched decode, a pass in
//! layer groups, a restored snapshot's continuation and, with the LiLiCorr
//! drafter (`GUFO_NEMOTRON_BOLT_DRAFTER`, or NVIDIA's drafter file beside
//! the trunk), its injections and a draft.
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... cargo test --profile gpu-test -p gufo-nemotron \
//!   --features gpu,models --test allocations -- --nocapture

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use gufo_core::sampling::SamplingConfig;
use gufo_hip::{AllocationEvents, thread_allocation_events};
use gufo_nemotron::engine::{
    Model, ModelOptions, PREFILL_CHUNK, PassProgress, Session, SessionSnapshot,
};
use gufo_nemotron::logit_head::{LogitHead, head_filter_for};

const CONTEXT: u32 = 4096;

/// The first maximum, as `std::max_element`.
fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// `GUFO_NEMOTRON_BOLT_DRAFTER`, else `<trunk stem>-LiLiCorr.gguf` beside
/// the trunk.
fn drafter_path(trunk: &std::path::Path) -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("GUFO_NEMOTRON_BOLT_DRAFTER").filter(|p| !p.is_empty()) {
        return Some(path.into());
    }
    let stem = trunk.file_stem()?.to_string_lossy();
    let beside = trunk.with_file_name(format!("{stem}-LiLiCorr.gguf"));
    beside.exists().then_some(beside)
}

/// Allocations and frees of this thread since `before`.
fn since(before: AllocationEvents) -> (u64, u64) {
    let now = thread_allocation_events();
    (
        now.allocated - before.allocated,
        now.released - before.released,
    )
}

struct Sessions {
    a: Session,
    b: Session,
    c: Session,
}

/// Every operation once on the existing sessions; returns the allocations
/// and frees of each step that had any.
fn round(
    model: &Arc<Model>,
    s: &mut Sessions,
    prompt: &[i32],
    long: &[i32],
    snapshot: &SessionSnapshot,
) -> Vec<(&'static str, (u64, u64))> {
    let vocab = model.config().vocab_size as usize;
    let mut events = Vec::new();
    let mut step = |what: &'static str, before: AllocationEvents| {
        let counts = since(before);
        if counts != (0, 0) {
            events.push((what, counts));
        }
    };
    let mut logits = vec![0.0f32; vocab];

    let before = thread_allocation_events();
    s.a.reset().unwrap();
    s.b.reset().unwrap();
    s.c.reset().unwrap();
    step("reset", before);

    let before = thread_allocation_events();
    s.a.append(prompt, &mut logits).unwrap();
    step("prefill, one chunk", before);

    let before = thread_allocation_events();
    let mut long_logits = vec![0.0f32; vocab];
    s.b.append(long, &mut long_logits).unwrap();
    step("prefill, two chunks", before);

    let before = thread_allocation_events();
    for _ in 0..3 {
        let next = argmax(&logits) as i32;
        s.a.append(&[next], &mut logits).unwrap();
    }
    step("one-token decoding", before);

    let before = thread_allocation_events();
    let config = SamplingConfig {
        temperature: 1.0,
        top_k: 40,
        top_p: 0.95,
        ..SamplingConfig::default()
    };
    let filter = head_filter_for(&config).unwrap();
    let mut head = LogitHead::default();
    let next = argmax(&logits) as i32;
    s.a.append_with_head(&[next], &mut logits, &filter, &mut head)
        .unwrap();
    step("summarized decoding", before);

    let before = thread_allocation_events();
    let block = &prompt[prompt.len() - 4..];
    let mut rows = vec![0.0f32; block.len() * vocab];
    s.a.verify(block, &mut rows).unwrap();
    s.a.commit(2).unwrap();
    step("verify and commit", before);

    let before = thread_allocation_events();
    {
        let tokens = [argmax(&logits) as i32, argmax(&long_logits) as i32];
        let (mut row_a, mut row_b) = (vec![0.0f32; vocab], vec![0.0f32; vocab]);
        let mut sessions: Vec<&mut Session> = vec![&mut s.a, &mut s.b];
        let mut outputs: Vec<&mut [f32]> = vec![&mut row_a, &mut row_b];
        let mut heads = vec![LogitHead::default(); 2];
        Session::decode_batch(
            &mut sessions,
            &tokens,
            &mut outputs,
            &[None, None],
            &mut heads,
        )
        .unwrap();
    }
    step("batched decoding", before);

    let before = thread_allocation_events();
    let mut progress = s.c.begin_pass(prompt, &[], 4).unwrap();
    while progress == PassProgress::Paused {
        progress = s.c.resume_pass().unwrap();
    }
    step("pass in layer groups", before);

    let before = thread_allocation_events();
    s.c.restore(snapshot).unwrap();
    let next = prompt[0];
    s.c.append(&[next], &mut logits).unwrap();
    step("restore and decode", before);

    if s.a.has_draft() {
        let before = thread_allocation_events();
        let anchor = argmax(&logits) as i32;
        let position = s.c.position();
        s.c.draft_block(anchor, position).unwrap().unwrap();
        step("draft", before);
    }
    events
}

#[test]
fn passes_allocate_nothing() {
    let trunk = common::trunk_path();
    let mut model = Arc::new(
        Model::load(
            &trunk,
            ModelOptions {
                max_context: CONTEXT,
            },
        )
        .unwrap(),
    );
    match drafter_path(&trunk) {
        Some(path) => Arc::get_mut(&mut model)
            .expect("no session holds the model")
            .load_drafter(&path)
            .unwrap(),
        None => println!("no drafter: set GUFO_NEMOTRON_BOLT_DRAFTER to check it too"),
    }
    let ids = model.tokenizer().encode(
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nName three prime numbers and \
         explain why they are prime.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        true,
    );
    let prompt: Vec<i32> = ids.iter().map(|&t| t as i32).collect();
    assert!(prompt.len() > 8, "prompt tokenizes");
    // Two chunks: a whole one and a tail.
    let long: Vec<i32> = prompt
        .iter()
        .copied()
        .cycle()
        .take(PREFILL_CHUNK + 52)
        .collect();

    let before = thread_allocation_events();
    let mut sessions = Sessions {
        a: model.create_session(CONTEXT).unwrap(),
        b: model.create_session(CONTEXT).unwrap(),
        c: model.create_session(CONTEXT).unwrap(),
    };
    let (allocated, _) = since(before);
    println!("three sessions: {allocated} allocations");
    let snapshot = {
        let mut logits = vec![0.0f32; model.config().vocab_size as usize];
        sessions.a.append(&prompt, &mut logits).unwrap();
        sessions.a.save().unwrap()
    };

    let first = round(&model, &mut sessions, &prompt, &long, &snapshot);
    println!("first round (allocations, frees): {first:?}");
    let second = round(&model, &mut sessions, &prompt, &long, &snapshot);
    println!("second round (allocations, frees): {second:?}");
    assert!(
        second.is_empty(),
        "operations on warmed-up sessions allocate or free device memory: {second:?}"
    );
}
