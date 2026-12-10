//! The C++ reference dumps of `tests/reference` (`h3_dump.hpp`): a stage
//! directory `$GUFO_MINIMAX_H3_FIXTURES/<stage>` (default
//! `<workspace>/target/minimax-h3/<stage>`) of raw little-endian tensors and
//! an `index.json` with each tensor's file, dtype, shape, byte count and
//! SHA-256, the dump program's arguments and the stage's scalar values. A
//! stage without `index.json` is incomplete and counts as absent. The
//! checkpoint is `GUFO_H3_MODEL_ROOT`, its source manifest
//! `GUFO_H3_SOURCE_MANIFEST` (default the embedded one).
//!
//! An absent checkpoint or stage fails the test with what to set or record:
//! a missing fixture is not a pass.

#![allow(dead_code, reason = "each test binary uses part of the reader")]
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use gufo_json::{Limits, Value, parse_value};
use gufo_minimax_h3::runtime::{InspectionOptions, ModelInventory};
use gufo_minimax_h3::sampling::{GenerationGeometry, TemporalShape};
use sha2::{Digest, Sha256};

/// The fixture root (`GUFO_MINIMAX_H3_FIXTURES`, default the workspace's
/// `target/minimax-h3`).
pub fn root() -> PathBuf {
    std::env::var_os("GUFO_MINIMAX_H3_FIXTURES").filter(|root| !root.is_empty()).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../target/minimax-h3"),
        PathBuf::from,
    )
}

/// The checkpoint root (`GUFO_H3_MODEL_ROOT`, the MiniMax-H3 snapshot that
/// holds `FL2VA/`); panics when it is unset.
pub fn model_root() -> PathBuf {
    std::env::var_os("GUFO_H3_MODEL_ROOT").filter(|root| !root.is_empty()).map_or_else(
        || {
            panic!(
                "GUFO_H3_MODEL_ROOT is unset: set it to the MiniMax-H3 snapshot that holds \
                 FL2VA/ (docs/development/TESTING.md, \"Model files\")"
            )
        },
        PathBuf::from,
    )
}

/// The inventory of [`model_root`], checked against
/// `GUFO_H3_SOURCE_MANIFEST` when set, else the embedded source manifest.
pub fn inventory() -> ModelInventory {
    let root = model_root();
    let manifest = std::env::var_os("GUFO_H3_SOURCE_MANIFEST")
        .filter(|manifest| !manifest.is_empty())
        .map(PathBuf::from);
    ModelInventory::inspect(&root, manifest.as_deref(), &InspectionOptions::default())
        .unwrap_or_else(|error| {
            panic!(
                "GUFO_H3_MODEL_ROOT={}: {} (GUFO_H3_SOURCE_MANIFEST names another source \
                 manifest)",
                root.display(),
                error.message()
            )
        })
}

/// The `tests/reference` program that records stages of `kind` (the first
/// component of a stage name) and its command line.
fn recorder(kind: &str) -> &'static str {
    match kind {
        "host" => "tests/reference/cpp_host_dump (`cpp_host_dump MODEL_ROOT`, CPU only)",
        "prompt" => {
            "tests/reference/cpp_prompt_dump (`cpp_prompt_dump MODEL_ROOT NAME PROMPT_FILE \
             --layers N` writes prompt/NAME-LN)"
        }
        "keyframe" => {
            "tests/reference/cpp_keyframe_dump (`cpp_keyframe_dump MODEL_ROOT NAME PRESET \
             PROMPT_FILE --first KEYFRAME_512_PNG --last host/keyframe-1664x928.png`)"
        }
        "block" => {
            "tests/reference/cpp_block_dump (`cpp_block_dump MODEL_ROOT BLOCKS ROWS KERNELS`)"
        }
        "denoiser" => {
            "tests/reference/cpp_denoiser_dump (`cpp_denoiser_dump MODEL_ROOT NAME PRESET \
             CONDITIONING_DIR`)"
        }
        "vae" => {
            "tests/reference/cpp_vae_dump (`cpp_vae_dump MODEL_ROOT NAME PRESET \
             DENOISER_STAGE_DIR --audio`)"
        }
        _ => "the tests/reference program that writes it",
    }
}

/// How to record a stage of `kind`.
fn record_hint(kind: &str) -> String {
    format!(
        "record it with {}, built by tests/reference/build.sh against Gufo v0.40.0, or set \
         GUFO_MINIMAX_H3_FIXTURES to the fixture root that holds it",
        recorder(kind)
    )
}

/// The complete stage `name` (`host`, `keyframe/<NAME>`, ...); panics with
/// the expected path and its recording program when it is absent.
pub fn stage(name: &str) -> Stage {
    let directory = root().join(name);
    Stage::at(&directory).unwrap_or_else(|| {
        panic!(
            "no MiniMax H3 reference stage {name}: {} is missing; {}",
            directory.join("index.json").display(),
            record_hint(name.split('/').next().unwrap_or(name))
        )
    })
}

/// The complete stages `<kind>/<NAME>` for which `keep` holds, by name;
/// panics when there is none (`holding` says what `keep` asks for).
pub fn stages(kind: &str, holding: &str, keep: impl Fn(&Stage) -> bool) -> Vec<(String, Stage)> {
    let directory = root().join(kind);
    let mut stages: Vec<(String, Stage)> = std::fs::read_dir(&directory)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let name = path.file_name()?.to_str()?.to_owned();
            Some((name, Stage::at(&path)?))
        })
        .filter(|(_, stage)| keep(stage))
        .collect();
    assert!(
        !stages.is_empty(),
        "no complete MiniMax H3 reference stage {kind}/<NAME> {holding} under {}; {}",
        directory.display(),
        record_hint(kind)
    );
    stages.sort_by(|left, right| left.0.cmp(&right.0));
    stages
}

/// One stage of reference dumps.
pub struct Stage {
    directory: PathBuf,
    index: Value,
}

/// A tensor element the dumps hold.
pub trait Element: Copy {
    const DTYPE: &'static str;
    fn from_le(bytes: &[u8]) -> Self;
}

macro_rules! element {
    ($($t:ty => $dtype:literal),*) => {$(
        impl Element for $t {
            const DTYPE: &'static str = $dtype;
            fn from_le(bytes: &[u8]) -> Self {
                <$t>::from_le_bytes(bytes.try_into().unwrap())
            }
        }
    )*};
}

element!(u8 => "u8", u16 => "bf16", u32 => "u32", i32 => "i32", u64 => "u64", f32 => "f32", f64 => "f64");

impl Stage {
    /// The complete stage in `directory`, if its `index.json` exists.
    fn at(directory: &Path) -> Option<Self> {
        let path = directory.join("index.json");
        let text = std::fs::read(&path).ok()?;
        let index = parse_value(&text, Limits::NONE)
            .unwrap_or_else(|error| panic!("{}: {error:?}", path.display()));
        Some(Self { directory: directory.to_path_buf(), index })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn entry(&self, name: &str) -> Option<&Value> {
        self.index.get("tensors")?.get(name)
    }

    /// Whether the stage holds tensor `name`.
    pub fn has(&self, name: &str) -> bool {
        self.entry(name).is_some()
    }

    fn require(&self, name: &str) -> &Value {
        self.entry(name).unwrap_or_else(|| {
            panic!("reference stage {} lacks tensor {name}", self.directory.display())
        })
    }

    /// The tensor names that start with `prefix`.
    pub fn names(&self, prefix: &str) -> Vec<String> {
        let Some(tensors) = self.index.get("tensors").and_then(Value::as_object) else {
            return Vec::new();
        };
        tensors
            .members()
            .iter()
            .map(|(name, _)| name)
            .filter(|name| name.starts_with(prefix))
            .cloned()
            .collect()
    }

    /// The tensor's shape.
    pub fn shape(&self, name: &str) -> Vec<usize> {
        self.require(name)
            .get("shape")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("{}: {name}: no shape", self.directory.display()))
            .iter()
            .map(|extent| extent.as_number().unwrap().value() as usize)
            .collect()
    }

    /// The tensor's raw bytes, checked against the index's byte count and
    /// SHA-256.
    pub fn bytes(&self, name: &str) -> Vec<u8> {
        let entry = self.require(name);
        let file = entry.get("file").and_then(Value::as_str).unwrap();
        let path = self.directory.join(file);
        let bytes =
            std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let expected_bytes = entry.get("bytes").and_then(Value::as_number).unwrap().value();
        assert_eq!(bytes.len() as f64, expected_bytes, "{}: byte count", path.display());
        let sha = entry.get("sha256").and_then(Value::as_str).unwrap();
        assert_eq!(sha256_hex(&bytes), sha, "{}: SHA-256", path.display());
        bytes
    }

    /// The tensor's elements; its dtype must be `T`'s.
    #[allow(clippy::chunks_exact_to_as_chunks, reason = "the chunk is a generic element's size")]
    pub fn read<T: Element>(&self, name: &str) -> Vec<T> {
        let dtype = self.require(name).get("dtype").and_then(Value::as_str).unwrap();
        assert_eq!(dtype, T::DTYPE, "{}: {name}: dtype", self.directory.display());
        let bytes = self.bytes(name);
        assert_eq!(bytes.len() % size_of::<T>(), 0, "{name}: {} bytes of {dtype}", bytes.len());
        bytes.chunks_exact(size_of::<T>()).map(T::from_le).collect()
    }

    pub fn u8(&self, name: &str) -> Vec<u8> {
        self.read(name)
    }

    /// BF16 bits.
    pub fn u16(&self, name: &str) -> Vec<u16> {
        self.read(name)
    }

    pub fn u32(&self, name: &str) -> Vec<u32> {
        self.read(name)
    }

    pub fn i32(&self, name: &str) -> Vec<i32> {
        self.read(name)
    }

    pub fn u64(&self, name: &str) -> Vec<u64> {
        self.read(name)
    }

    pub fn f32(&self, name: &str) -> Vec<f32> {
        self.read(name)
    }

    pub fn f64(&self, name: &str) -> Vec<f64> {
        self.read(name)
    }

    /// A geometry tensor (`i32 [7]`: width, height, latent width and height,
    /// frames, video and audio latent frames).
    pub fn geometry(&self, name: &str) -> GenerationGeometry {
        let fields = self.i32(name);
        assert_eq!(fields.len(), 7, "{}: {name}: geometry fields", self.directory.display());
        GenerationGeometry {
            width: fields[0],
            height: fields[1],
            latent_width: fields[2],
            latent_height: fields[3],
            temporal: TemporalShape {
                frames: fields[4],
                video_latent_frames: fields[5],
                audio_latent_frames: fields[6],
            },
        }
    }

    /// A scalar value of the stage (`values` of the index).
    pub fn value(&self, key: &str) -> Option<&Value> {
        self.index.get("values")?.get(key)
    }

    /// A string value.
    pub fn string(&self, key: &str) -> Option<&str> {
        self.value(key).and_then(Value::as_str)
    }

    /// An integral value the stage must hold.
    pub fn int(&self, key: &str) -> i64 {
        self.value(key)
            .and_then(Value::as_number)
            .unwrap_or_else(|| {
                panic!("reference stage {} lacks value {key}", self.directory.display())
            })
            .value() as i64
    }

    /// The dump program's argument `index` (0 is the program).
    pub fn argument(&self, index: usize) -> Option<&str> {
        self.index.get("arguments")?.as_array()?.get(index)?.as_str()
    }

    /// The f32 file `file` the stage read, whose SHA-256 it recorded as the
    /// value `sha256`: from the directory of argument `argument`, else from
    /// one of `fallbacks` (directories).
    pub fn hashed_input(
        &self,
        file: &str,
        sha256: &str,
        argument: usize,
        fallbacks: &[PathBuf],
    ) -> Vec<f32> {
        let expected = self.string(sha256).unwrap_or_else(|| {
            panic!("reference stage {} lacks value {sha256}", self.directory.display())
        });
        let candidates: Vec<PathBuf> = self
            .argument(argument)
            .map(PathBuf::from)
            .into_iter()
            .chain(fallbacks.iter().cloned())
            .map(|directory| directory.join(file))
            .collect();
        for candidate in &candidates {
            if let Ok(bytes) = std::fs::read(candidate)
                && sha256_hex(&bytes) == expected
            {
                return bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            }
        }
        panic!(
            "{}: no {file} with SHA-256 {expected} among {candidates:?}; record the \
             latents it read again with {}",
            self.directory.display(),
            recorder("denoiser")
        );
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|byte| format!("{byte:02x}")).collect()
}

/// A BF16 value as f32.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// An element compared bit for bit: its bits and its value for the report
/// (`u16` holds BF16 bits, as [`Stage::u16`] reads them).
pub trait Bits: Copy {
    fn bits(self) -> u64;
    fn number(self) -> f64;
}

impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    fn number(self) -> f64 {
        f64::from(self)
    }
}

impl Bits for u16 {
    fn bits(self) -> u64 {
        u64::from(self)
    }
    fn number(self) -> f64 {
        f64::from(bf16_to_f32(self))
    }
}

macro_rules! integer_bits {
    ($($t:ty => $unsigned:ty),*) => {$(
        impl Bits for $t {
            fn bits(self) -> u64 {
                u64::from(self as $unsigned)
            }
            fn number(self) -> f64 {
                f64::from(self)
            }
        }
    )*};
}

integer_bits!(u8 => u8, u32 => u32, i32 => u32);

/// Bit equality of `actual` with the C++ build's `expected`, or a report of
/// their lengths or of the first differing index (both values and bits), the
/// count and the largest absolute difference.
pub fn bits_mismatch<T: Bits>(what: &str, actual: &[T], expected: &[T]) -> Option<String> {
    if actual.len() != expected.len() {
        return Some(format!("{what}: {} values, C++ {}", actual.len(), expected.len()));
    }
    let (mut first, mut count, mut largest) = (None, 0usize, 0.0f64);
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        if a.bits() != e.bits() {
            first.get_or_insert(index);
            count += 1;
            largest = largest.max((a.number() - e.number()).abs());
        }
    }
    first.map(|first| {
        format!(
            "{what}: {count} of {} values differ, first at {first} (C++ {} = {:#x}, ours {} = \
             {:#x}), largest absolute difference {largest:e}",
            expected.len(),
            expected[first].number(),
            expected[first].bits(),
            actual[first].number(),
            actual[first].bits(),
        )
    })
}

/// Asserts bit equality of `actual` with the C++ build's `expected`
/// ([`bits_mismatch`]).
pub fn assert_bits_equal<T: Bits>(what: &str, actual: &[T], expected: &[T]) {
    if let Some(report) = bits_mismatch(what, actual, expected) {
        panic!("{report}");
    }
}
