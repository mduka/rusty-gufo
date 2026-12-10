//! One DiT block against the C++ build (`tests/reference/cpp_block_dump.cpp`,
//! stage `block/<block>-<rows>-<kernel>`): blocks 0 and 49 at 528, 1,872 and
//! 7,136 rows with both attention kernels, and at 37,716 rows (the native
//! projections, `#[ignore]`), bit for bit: `Run`'s retained attention
//! modulation, attention output, MLP modulation and block output, and
//! `RunPrepared`'s output on the same session, with the C++ run's backend,
//! dispatches, GEMM plan validations and byte counts. The device path
//! (`RunPreparedDevice` on a shared workspace) must give `RunPrepared`'s
//! output.
//!
//! Needs the checkpoint (`GUFO_H3_MODEL_ROOT`, inspected against
//! `GUFO_H3_SOURCE_MANIFEST` when set, else the embedded manifest) and the
//! C++ stages (`GUFO_MINIMAX_H3_FIXTURES`, default `target/minimax-h3` of the
//! workspace). One block's weights (~0.75 GiB)
//! and activations (up to a few GiB at 37,716 rows):
//!
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test dit_model
//! cargo test --profile gpu-test -p gufo-minimax-h3 --features gpu,models --test dit_model -- --ignored

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::{Mutex, PoisonError};

use gufo_hip::Bf16;
use gufo_minimax_h3::CancelCheck;
use gufo_minimax_h3::dit::{
    DitBlockInput, DitBlockOptions, DitBlockSession, DitBlockTelemetry, DitBlockWorkspace,
    DitBlockWorkspaceOptions, DitPreparedInput, HIDDEN_SIZE,
};
use gufo_minimax_h3::runtime::{InspectionOptions, ModelInventory};

/// One GPU test at a time in this binary.
static SERIAL: Mutex<()> = Mutex::new(());

/// The modulation rows of the C++ dump (`kModulationRows`).
const MODULATION_ROWS: usize = 6;

fn model_root() -> PathBuf {
    std::env::var_os("GUFO_H3_MODEL_ROOT")
        .filter(|root| !root.is_empty())
        .map(PathBuf::from)
        .expect("GUFO_H3_MODEL_ROOT must name the MiniMax-H3 snapshot")
}

fn fixture_root() -> PathBuf {
    std::env::var_os("GUFO_MINIMAX_H3_FIXTURES").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3")
    })
}

/// A finished stage of the C++ dump.
struct Stage {
    directory: PathBuf,
    index: String,
}

impl Stage {
    fn open(block: usize, rows: usize, kernel: &str) -> Self {
        let directory = fixture_root().join(format!("block/{block}-{rows}-{kernel}"));
        let index = std::fs::read_to_string(directory.join("index.json")).unwrap_or_else(|error| {
            panic!(
                "{}: {error}; run tests/reference/cpp_block_dump MODEL_ROOT {block} {rows} {kernel}",
                directory.display()
            )
        });
        Self { directory, index }
    }

    fn bytes(&self, file: &str) -> Vec<u8> {
        std::fs::read(self.directory.join(file)).unwrap()
    }

    fn u16(&self, name: &str) -> Vec<u16> {
        self.bytes(&format!("{name}.u16"))
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect()
    }

    fn u32(&self, name: &str) -> Vec<u32> {
        self.bytes(&format!("{name}.u32"))
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect()
    }

    /// The JSON literal of `name` in the index's "values" (one per line).
    fn value(&self, name: &str) -> &str {
        let values = &self.index[self.index.find("\"values\": {").unwrap()..];
        let key = format!("\n    \"{name}\": ");
        let start =
            values.find(&key).unwrap_or_else(|| panic!("value {name} is missing")) + key.len();
        let line = &values[start..];
        let end = line.find('\n').unwrap_or(line.len());
        line[..end].trim_end_matches(',')
    }
}

/// `None` when equal, else where and how much the BF16 tensors differ.
fn compare(name: &str, got: &[u16], expected: &[u16]) -> Option<String> {
    if got == expected {
        return None;
    }
    if got.len() != expected.len() {
        return Some(format!("{name}: {} values, expected {}", got.len(), expected.len()));
    }
    let float = |bits: u16| f32::from_bits(u32::from(bits) << 16);
    let mut first = None;
    let mut count = 0usize;
    let mut largest = 0f32;
    for (index, (&have, &want)) in got.iter().zip(expected).enumerate() {
        if have != want {
            first.get_or_insert(index);
            count += 1;
            largest = largest.max((float(have) - float(want)).abs());
        }
    }
    let first = first.unwrap();
    Some(format!(
        "{name}: {count} of {} values differ, first at {first} ({:#06x}, expected {:#06x}), \
         largest difference {largest}",
        got.len(),
        got[first],
        expected[first]
    ))
}

fn inventory() -> ModelInventory {
    let manifest = std::env::var_os("GUFO_H3_SOURCE_MANIFEST").map(PathBuf::from);
    ModelInventory::inspect(&model_root(), manifest.as_deref(), &InspectionOptions::default())
        .unwrap_or_else(|error| panic!("{}", error.message()))
}

fn check_block(block: usize, rows: usize, row_parallel: bool) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let kernel = if row_parallel { "row_parallel" } else { "scalar" };
    let stage = Stage::open(block, rows, kernel);
    let hidden = stage.u16("hidden");
    let modulation = stage.u16("modulation");
    let row_map = stage.u32("row_map");
    let rope_cos = stage.u16("rope_cos");
    let rope_sin = stage.u16("rope_sin");
    assert_eq!(hidden.len(), rows * HIDDEN_SIZE);

    let inventory = inventory();
    let options = DitBlockOptions {
        block_index: block,
        rows,
        modulation_rows: MODULATION_ROWS,
        row_parallel_attention: row_parallel,
        ..DitBlockOptions::default()
    };
    let mut session =
        DitBlockSession::create(&inventory, &options, None, CancelCheck::NONE).unwrap();
    let mut telemetry = DitBlockTelemetry::default();
    let input = DitBlockInput {
        hidden: &hidden,
        modulation: &modulation,
        row_map: &row_map,
        rope_cos: &rope_cos,
        rope_sin: &rope_sin,
    };
    let retained = session.run(&input, CancelCheck::NONE, &mut telemetry).unwrap();
    let mut prepared = vec![0u16; hidden.len()];
    let mut prepared_telemetry = DitBlockTelemetry::default();
    session.prepare_constants(&modulation, &rope_cos, &rope_sin, CancelCheck::NONE).unwrap();
    session
        .run_prepared(
            &DitPreparedInput { hidden: &hidden, row_map: &row_map },
            CancelCheck::NONE,
            &mut prepared,
            &mut prepared_telemetry,
        )
        .unwrap();

    let mismatches: Vec<String> = [
        ("modulation_attention", &retained.modulation_attention),
        ("attention_output", &retained.attention_output),
        ("modulation_mlp", &retained.modulation_mlp),
        ("block_output", &retained.block_output),
        ("prepared_output", &prepared),
    ]
    .into_iter()
    .filter_map(|(name, got)| compare(name, got, &stage.u16(name)))
    .collect();
    assert!(
        mismatches.is_empty(),
        "block {block}, {rows} rows, {kernel}:\n{}",
        mismatches.join("\n")
    );
    assert_eq!((retained.rows, retained.width), (rows, HIDDEN_SIZE));

    assert_eq!(format!("\"{}\"", telemetry.attention_backend), stage.value("attention_backend"));
    assert_eq!(
        format!("\"{}\"", prepared_telemetry.attention_backend),
        stage.value("prepared_attention_backend")
    );
    assert_eq!(telemetry.first_non_finite, "");
    assert_eq!(stage.value("first_non_finite"), "\"\"");
    assert_eq!(telemetry.dispatches.to_string(), stage.value("dispatches"));
    assert_eq!(prepared_telemetry.dispatches.to_string(), stage.value("prepared_dispatches"));
    assert_eq!(session.gemm_plan_validations().to_string(), stage.value("gemm_plan_validations"));
    assert_eq!(telemetry.weight_bytes.to_string(), stage.value("weight_bytes"));
    assert_eq!(telemetry.activation_bytes.to_string(), stage.value("activation_bytes"));
    assert_eq!(telemetry.gemm_workspace_bytes.to_string(), stage.value("gemm_workspace_bytes"));
    assert_eq!(stage.value("prepared_equals_run"), "true");
    assert_eq!(prepared, retained.block_output);
    assert_eq!(session.rows(), rows);
    assert_eq!(session.block_index(), block);
    assert_eq!(telemetry.scratch_address, session.scratch_address());
}

/// `RunPreparedDevice` on a shared workspace, the denoiser's path, writes
/// `RunPrepared`'s output over the trunk.
fn check_device_path(block: usize, rows: usize) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let stage = Stage::open(block, rows, "row_parallel");
    let hidden = stage.u16("hidden");
    let row_map = stage.u32("row_map");
    let inventory = inventory();
    let workspace =
        DitBlockWorkspace::create(&DitBlockWorkspaceOptions { rows, row_parallel_attention: true })
            .unwrap();
    assert_eq!(workspace.rows(), rows);
    let options = DitBlockOptions {
        block_index: block,
        rows,
        modulation_rows: MODULATION_ROWS,
        ..DitBlockOptions::default()
    };
    let mut session =
        DitBlockSession::create(&inventory, &options, Some(workspace.clone()), CancelCheck::NONE)
            .unwrap();
    session
        .prepare_constants(
            &stage.u16("modulation"),
            &stage.u16("rope_cos"),
            &stage.u16("rope_sin"),
            CancelCheck::NONE,
        )
        .unwrap();
    let mut telemetry = DitBlockTelemetry::default();
    let output = {
        let mut guard = workspace.lock();
        let stream = guard.stream();
        let mut trunk = stream.alloc::<Bf16>(hidden.len()).unwrap();
        let host: Vec<Bf16> = hidden.iter().map(|&bits| Bf16(bits)).collect();
        stream.upload(&host, trunk.as_mut_slice()).unwrap();
        let mut indices = stream.alloc_indices(rows, MODULATION_ROWS as u32).unwrap();
        stream.upload_indices(&row_map, &mut indices).unwrap();
        session
            .run_prepared_device(
                &mut guard,
                trunk.as_mut_slice(),
                indices.view(),
                false,
                false,
                CancelCheck::NONE,
                &mut telemetry,
            )
            .unwrap();
        let stream = guard.stream();
        let mut output = vec![Bf16(0); hidden.len()];
        stream.download(trunk.as_slice(), &mut output).unwrap();
        output.into_iter().map(|value| value.0).collect::<Vec<u16>>()
    };
    if let Some(mismatch) = compare("device_output", &output, &stage.u16("prepared_output")) {
        panic!("block {block}, {rows} rows: {mismatch}");
    }
    assert_eq!(telemetry.dispatches.to_string(), stage.value("prepared_dispatches"));
    assert_eq!(telemetry.gpu_ms, 0.0);
    // Like the denoiser's first block: the byte check picks the rocBLAS solutions
    // (the library default where ROCm lacks a pinned one); native blocks have none.
    assert_eq!(session.gemm_plan_validations(), if rows < 32_768 { 4 } else { 0 });
    assert!(workspace.bytes() > 0);
}

macro_rules! block_tests {
    ($($name:ident: $block:expr, $rows:expr, $row_parallel:expr;)*) => {
        $(
            #[test]
            fn $name() {
                check_block($block, $rows, $row_parallel);
            }
        )*
    };
}

block_tests! {
    block_0_528_row_parallel: 0, 528, true;
    block_0_528_scalar: 0, 528, false;
    block_49_528_row_parallel: 49, 528, true;
    block_49_528_scalar: 49, 528, false;
    block_0_1872_row_parallel: 0, 1872, true;
    block_0_1872_scalar: 0, 1872, false;
    block_49_1872_row_parallel: 49, 1872, true;
    block_49_1872_scalar: 49, 1872, false;
    block_0_7136_row_parallel: 0, 7136, true;
    block_0_7136_scalar: 0, 7136, false;
    block_49_7136_row_parallel: 49, 7136, true;
    block_49_7136_scalar: 49, 7136, false;
}

/// The native projections (from 32,768 rows); the scalar kernel stops at
/// 16,384 rows.
#[test]
#[ignore = "37,716 rows: several GiB of activations; night runs"]
fn block_0_37716_row_parallel() {
    check_block(0, 37_716, true);
}

#[test]
#[ignore = "37,716 rows: several GiB of activations; night runs"]
fn block_49_37716_row_parallel() {
    check_block(49, 37_716, true);
}

#[test]
fn device_path_block_0_1872() {
    check_device_path(0, 1872);
}

#[test]
#[ignore = "37,716 rows: several GiB of activations; night runs"]
fn device_path_block_49_37716() {
    check_device_path(49, 37_716);
}
