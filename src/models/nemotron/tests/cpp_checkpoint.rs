//! Component checkpoints against the C++ extension's adapter: the dumps of
//! `checkpoint_dump` (the extension's `ContinuationAdapter` capturing every
//! component after `continuation_test.cpp`'s synthetic prompt, appended in
//! the runner's prefill steps of at most 2,048 tokens: the drafter keeps the
//! rows a draft from each step's end can read) equal this port's captures
//! byte for byte, component for component, with the same compatibility
//! identities; and a C++ checkpoint restored into a Rust slot decodes as the
//! Rust source does.
//!
//! GUFO_NEMOTRON_BOLT_GGUF=... GUFO_NEMOTRON_CPP_CHECKPOINTS=DIR \
//!   cargo test --profile gpu-test -p gufo-nemotron --features gpu,models \
//!   --test cpp_checkpoint -- --ignored --nocapture
//!
//! DIR holds `ar-<tokens>.bin` and `lilicorr-<tokens>.bin` for 1031 and 2500
//! tokens (seed 0x9e3779b9).

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gufo_cache::{
    Adapter, ComponentId, ComponentPosition, MutationGuard, Region, Result as CacheResult, Rows,
    TransferResult,
};
use gufo_core::sampling::{SamplerState, SamplingConfig};
use gufo_core::text::{TextModelRunner, Token};
use gufo_hip::cache_backing::{PinnedPages, TransferPool};
use gufo_nemotron::continuation::NemotronAdapter;
use gufo_nemotron::engine::{Model, ModelOptions};
use gufo_nemotron::runner::{NemotronRunner, NemotronState, persistent_identity};

const CONTEXT: u32 = 8192;
const SEED: u32 = 0x9e37_79b9;

struct Guard;

impl MutationGuard<NemotronState> for Guard {
    fn before_overwrite(
        &self,
        _: &NemotronState,
        _: ComponentId,
        _: Rows,
        _: Rows,
    ) -> CacheResult<()> {
        Ok(())
    }

    fn before_release(&self, _: &NemotronState, _: ComponentId, _: Rows, _: Rows) {}
}

struct Component {
    id: u32,
    private: bool,
    row_bytes: usize,
    state_bytes: usize,
    rows: Rows,
    bytes: Vec<u8>,
}

struct Dump {
    runner_identity: Vec<u8>,
    adapter_identity: Vec<u8>,
    components: Vec<Component>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        head
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn bytes(&mut self) -> Vec<u8> {
        let n = self.u64() as usize;
        self.take(n).to_vec()
    }
}

fn read_dump(path: &Path) -> Dump {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut r = Reader(&data);
    assert_eq!(r.take(4), b"NMCK");
    assert_eq!(r.u32(), 1);
    let runner_identity = r.bytes();
    let adapter_identity = r.bytes();
    let count = r.u32();
    let components = (0..count)
        .map(|_| Component {
            id: r.u32(),
            private: r.u32() == 1,
            row_bytes: r.u64() as usize,
            state_bytes: r.u64() as usize,
            rows: r.u64(),
            bytes: r.bytes(),
        })
        .collect();
    assert!(r.0.is_empty(), "trailing bytes");
    Dump {
        runner_identity,
        adapter_identity,
        components,
    }
}

fn prompt(tokens: usize) -> Vec<Token> {
    let mut state = SEED;
    (0..tokens)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            1000 + (state >> 8) % 60000
        })
        .collect()
}

fn wait(done: gufo_cache::Completion) {
    let mut done = done;
    assert_eq!(done.wait(), TransferResult::Succeeded, "transfer failed");
}

fn pages(len: usize) -> Region {
    Region::new(PinnedPages::commit(len.max(1), true).unwrap())
        .prefix(len)
        .unwrap()
}

fn greedy(runner: &NemotronRunner, slot: &mut NemotronState, count: usize) -> Vec<Token> {
    runner.reconcile_state(slot, 0).unwrap();
    let mut sampler = SamplerState::new(
        SamplingConfig {
            temperature: 0.0,
            ..SamplingConfig::default()
        },
        &[],
    )
    .unwrap();
    (0..count)
        .map(|_| {
            let token = runner.select_next(slot, &mut sampler).unwrap().token;
            runner.advance(slot, token).unwrap();
            token
        })
        .collect()
}

fn compare(name: &str, model: &Arc<Model>, dump: &Dump, tokens: usize) {
    let drafting = model.drafter().is_some();
    let expected_identity = {
        let mut identity = persistent_identity(
            CONTEXT,
            &"a".repeat(64),
            drafting.then(|| "b".repeat(64)).as_deref(),
        )
        .unwrap();
        for value in [1, CONTEXT, u32::from(drafting)] {
            identity.extend_from_slice(&value.to_le_bytes());
        }
        identity
    };
    assert_eq!(
        String::from_utf8_lossy(&dump.runner_identity),
        String::from_utf8_lossy(&expected_identity),
        "{name}: runner identity"
    );
    assert_eq!(
        dump.runner_identity, expected_identity,
        "{name}: runner identity"
    );
    let runner = NemotronRunner::new(Arc::clone(model), CONTEXT, 0, None).unwrap();
    let adapter = NemotronAdapter::new(Arc::clone(model), CONTEXT, vec![1, 2, 3]).unwrap();
    assert_eq!(
        adapter.compatibility_identity(),
        dump.adapter_identity,
        "{name}: adapter identity"
    );
    assert_eq!(
        adapter.components().len(),
        dump.components.len(),
        "{name}: component count"
    );
    let streams = TransferPool::new(2).unwrap();
    let mut source = adapter.create_slot(Arc::new(Guard)).unwrap();
    let prompt = prompt(tokens);
    let mut offset = 0;
    while offset < prompt.len() {
        offset += runner
            .prefill(&mut source, &prompt, offset, prompt.len())
            .unwrap()
            .consumed_tokens;
    }
    let positions = adapter.positions(&source);
    let mut differing = Vec::new();
    for (d, cpp) in adapter.components().iter().zip(&dump.components) {
        assert_eq!(
            (d.id.0, d.row_bytes == 0, d.row_bytes, d.state_bytes),
            (cpp.id, cpp.private, cpp.row_bytes, cpp.state_bytes),
            "{name}: descriptor {}",
            cpp.id
        );
        let rows = positions[d.id.0 as usize - 1].valid_rows;
        assert_eq!(rows, cpp.rows, "{name}: rows of {}", cpp.id);
        let region = pages(cpp.bytes.len());
        let mut stream = streams.try_acquire().unwrap();
        wait(if d.row_bytes != 0 {
            adapter
                .copy_rows_out(&source, d.id, 0, rows, &region, &mut stream)
                .unwrap()
        } else {
            adapter
                .capture_private(&source, d.id, &region, &mut stream)
                .unwrap()
        });
        if region.to_vec().unwrap() != cpp.bytes {
            differing.push(cpp.id);
        }
    }
    assert!(
        differing.is_empty(),
        "{name}: components {differing:?} differ"
    );

    // The C++ checkpoint restored into a Rust slot.
    let mut target = adapter.create_slot(Arc::new(Guard)).unwrap();
    let cpp_positions: Vec<ComponentPosition> = dump
        .components
        .iter()
        .map(|c| ComponentPosition::new(c.id, c.rows))
        .collect();
    adapter.begin_restore(&mut target, &cpp_positions).unwrap();
    for (d, cpp) in adapter.components().iter().zip(&dump.components) {
        let region = pages(cpp.bytes.len());
        region.copy_from(&cpp.bytes).unwrap();
        let mut stream = streams.try_acquire().unwrap();
        wait(if d.row_bytes != 0 {
            adapter
                .copy_rows_in(&mut target, d.id, 0, cpp.rows, &region, &mut stream)
                .unwrap()
        } else {
            adapter
                .load_private(&mut target, d.id, &region, &mut stream)
                .unwrap()
        });
    }
    assert!(adapter.validate(&mut target, &cpp_positions).unwrap());
    assert_eq!(
        greedy(&runner, &mut target, 16),
        greedy(&runner, &mut source, 16),
        "{name}: a C++ checkpoint decodes differently"
    );
    println!(
        "{name}: {} components equal, C++ checkpoint decodes alike",
        dump.components.len()
    );
}

fn dumps() -> PathBuf {
    std::env::var_os("GUFO_NEMOTRON_CPP_CHECKPOINTS")
        .map(PathBuf::from)
        .expect("GUFO_NEMOTRON_CPP_CHECKPOINTS names the C++ dumps")
}

#[test]
#[ignore = "needs the C++ extension's checkpoint dumps (GUFO_NEMOTRON_CPP_CHECKPOINTS)"]
fn checkpoints_equal_cpp() {
    let trunk = common::trunk_path();
    let dir = dumps();
    let mut model = Arc::new(
        Model::load(
            &trunk,
            ModelOptions {
                max_context: CONTEXT,
            },
        )
        .unwrap(),
    );
    for tokens in [1031, 2500] {
        let dump = read_dump(&dir.join(format!("ar-{tokens}.bin")));
        compare(&format!("ar {tokens}"), &model, &dump, tokens);
    }
    let stem = trunk.file_stem().unwrap().to_string_lossy().into_owned();
    Arc::get_mut(&mut model)
        .unwrap()
        .load_drafter(&trunk.with_file_name(format!("{stem}-LiLiCorr.gguf")))
        .unwrap();
    for tokens in [1031, 2500] {
        let dump = read_dump(&dir.join(format!("lilicorr-{tokens}.bin")));
        compare(&format!("lilicorr {tokens}"), &model, &dump, tokens);
    }
}
