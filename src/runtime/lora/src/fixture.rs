//! Writers of the adapter and control-vector GGUFs tests use
//! (`tests/fixtures/text_lora.hpp`, `tests/fixtures/gguf_builder.hpp` and
//! the control vectors of `tests/runtime/lora/steering_test.cpp`), with
//! `std::mt19937` so that a seed writes the same factors as the C++
//! fixtures, and a temporary directory for the files
//! (`tests/support/temporary_directory.hpp`).
//!
//! Fixture misuse (a value the factor type cannot hold exactly, a file that
//! cannot be written) panics, as the C++ fixtures throw.

use std::path::{Path, PathBuf};

use gufo_core::GgmlType;
use gufo_core::gguf::value_type;

/// The seed of `WriteTextLora`'s default argument.
pub const DEFAULT_SEED: u32 = 1323;

/// `std::mt19937`.
#[derive(Clone)]
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let previous = state[i - 1];
            state[i] =
                1_812_433_253u32.wrapping_mul(previous ^ (previous >> 30)).wrapping_add(i as u32);
        }
        Self { state, index: 624 }
    }

    fn twist(&mut self) {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7FFF_FFFF;
        for i in 0..624 {
            let y = (self.state[i] & UPPER) | (self.state[(i + 1) % 624] & LOWER);
            let mut next = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                next ^= 0x9908_B0DF;
            }
            self.state[i] = next;
        }
        self.index = 0;
    }

    /// The next output (`operator()`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^ (y >> 18)
    }
}

/// The encoded bytes of `elements` values of `ty`, 0 for a partial block
/// (`EncodedSizeBytes`).
fn encoded_bytes(ty: GgmlType, elements: usize) -> usize {
    ty.encoded_bytes(elements as u64).and_then(|bytes| usize::try_from(bytes).ok()).unwrap_or(0)
}

/// The product of `dims` as C++ accumulates it in `size_t`.
fn element_count(dims: &[u64]) -> usize {
    dims.iter().fold(1usize, |count, &dim| count.wrapping_mul(dim as usize))
}

fn round_up_32(bytes: usize) -> usize {
    bytes.div_ceil(32) * 32
}

#[derive(Debug, Clone, PartialEq)]
struct TensorRecord {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    offset: u64,
}

/// A synthetic GGUF file built in memory (`GgufBuilder`): metadata in the
/// order added, then the tensor descriptors, padding to 32 bytes and the
/// payload.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufBuilder {
    buffer: Vec<u8>,
    metadata_count: u64,
    tensors: Vec<TensorRecord>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    /// A version 3 file.
    pub fn new() -> Self {
        Self::with_version(3)
    }

    pub fn with_version(version: u32) -> Self {
        let mut buffer = b"GGUF".to_vec();
        buffer.extend_from_slice(&version.to_le_bytes());
        // The tensor and metadata counts, filled in by `build`.
        buffer.extend_from_slice(&[0; 16]);
        Self { buffer, metadata_count: 0, tensors: Vec::new() }
    }

    fn append_string(&mut self, text: &[u8]) {
        self.buffer.extend_from_slice(&(text.len() as u64).to_le_bytes());
        self.buffer.extend_from_slice(text);
    }

    /// One entry of `value_type` whose encoded value is `value`, as the
    /// file stores it after the type.
    pub fn add_raw(&mut self, key: &str, value_type: u32, value: &[u8]) -> &mut Self {
        self.append_string(key.as_bytes());
        self.buffer.extend_from_slice(&value_type.to_le_bytes());
        self.buffer.extend_from_slice(value);
        self.metadata_count += 1;
        self
    }

    pub fn add_string(&mut self, key: &str, value: impl AsRef<[u8]>) -> &mut Self {
        let value = value.as_ref();
        let encoded = [&(value.len() as u64).to_le_bytes()[..], value].concat();
        self.add_raw(key, value_type::STRING, &encoded)
    }

    pub fn add_u32(&mut self, key: &str, value: u32) -> &mut Self {
        self.add_raw(key, value_type::UINT32, &value.to_le_bytes())
    }

    pub fn add_u64(&mut self, key: &str, value: u64) -> &mut Self {
        self.add_raw(key, value_type::UINT64, &value.to_le_bytes())
    }

    pub fn add_i32(&mut self, key: &str, value: i32) -> &mut Self {
        self.add_raw(key, value_type::INT32, &value.to_le_bytes())
    }

    pub fn add_f32(&mut self, key: &str, value: f32) -> &mut Self {
        self.add_raw(key, value_type::FLOAT32, &value.to_le_bytes())
    }

    /// Not in the C++ builder: an alpha stored as FLOAT64.
    pub fn add_f64(&mut self, key: &str, value: f64) -> &mut Self {
        self.add_raw(key, value_type::FLOAT64, &value.to_le_bytes())
    }

    pub fn add_bool(&mut self, key: &str, value: bool) -> &mut Self {
        self.add_raw(key, value_type::BOOL, &[u8::from(value)])
    }

    /// An array of `item_type` whose items are encoded in `items`.
    pub fn add_array(&mut self, key: &str, item_type: u32, len: u64, items: &[u8]) -> &mut Self {
        let encoded = [&item_type.to_le_bytes()[..], &len.to_le_bytes(), items].concat();
        self.add_raw(key, value_type::ARRAY, &encoded)
    }

    pub fn add_string_array(&mut self, key: &str, values: &[&str]) -> &mut Self {
        let mut items = Vec::new();
        for value in values {
            items.extend_from_slice(&(value.len() as u64).to_le_bytes());
            items.extend_from_slice(value.as_bytes());
        }
        self.add_array(key, value_type::STRING, values.len() as u64, &items)
    }

    pub fn add_i32_array(&mut self, key: &str, values: &[i32]) -> &mut Self {
        let items: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
        self.add_array(key, value_type::INT32, values.len() as u64, &items)
    }

    /// A tensor of `dims` (GGUF order) at `offset` in the data section.
    pub fn add_tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, offset: u64) -> &mut Self {
        self.tensors.push(TensorRecord { name: name.into(), dims: dims.to_vec(), ty, offset });
        self
    }

    /// The file (`Build`): the data section holds `payload_bytes`, at least
    /// every tensor's extent, of 0xAB.
    pub fn build(&self, payload_bytes: usize) -> Vec<u8> {
        let mut out = self.clone();
        out.buffer[8..16].copy_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.buffer[16..24].copy_from_slice(&self.metadata_count.to_le_bytes());
        for tensor in &self.tensors {
            out.append_string(tensor.name.as_bytes());
            out.buffer.extend_from_slice(&(tensor.dims.len() as u32).to_le_bytes());
            for dim in &tensor.dims {
                out.buffer.extend_from_slice(&dim.to_le_bytes());
            }
            out.buffer.extend_from_slice(&tensor.ty.id().to_le_bytes());
            out.buffer.extend_from_slice(&tensor.offset.to_le_bytes());
        }
        let mut bytes = out.buffer;
        bytes.resize(round_up_32(bytes.len()), 0);
        // Fixtures carry the complete declared payload, like real files.
        let payload = self.tensors.iter().fold(payload_bytes, |payload, tensor| {
            let extent =
                tensor.offset as usize + encoded_bytes(tensor.ty, element_count(&tensor.dims));
            payload.max(extent)
        });
        bytes.resize(bytes.len() + payload, 0xAB);
        bytes
    }
}

/// One factor of a fixture adapter (`FactorFixture`); dimensions in GGUF
/// order.
#[derive(Debug, Clone, PartialEq)]
pub struct FactorFixture {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// The data offset; by default the next 32-byte boundary.
    pub offset: Option<u64>,
    /// Element values, repeated to fill the tensor, instead of the seeded
    /// powers of two. Each must be exact in the tensor's type.
    pub values: Vec<f32>,
}

impl FactorFixture {
    /// An F32 factor of seeded values.
    pub fn new(name: &str, dims: &[u64]) -> Self {
        Self::typed(name, dims, GgmlType::F32)
    }

    pub fn typed(name: &str, dims: &[u64], ty: GgmlType) -> Self {
        Self { name: name.into(), dims: dims.to_vec(), ty, offset: None, values: Vec::new() }
    }
}

/// The bits of a value exact in IEEE half (`ExactHalfBits`).
///
/// # Panics
///
/// When `value` is not exact in F16.
pub fn exact_half_bits(value: f32) -> u16 {
    let sign: u16 = if value.is_sign_negative() { 0x8000 } else { 0 };
    let magnitude = f64::from(value).abs();
    // `frexp`: the magnitude is in [2^(e-1), 2^e). Every float, subnormals
    // included, is a normal double; an infinity or NaN gets an exponent
    // beyond any half's.
    let exponent =
        if magnitude == 0.0 { 0 } else { ((magnitude.to_bits() >> 52) & 0x7FF) as i32 - 1022 };
    // Subnormal (and zero) halves count units of 2^-24.
    let mut biased = 0u32;
    let mut units = magnitude * 2f64.powi(24);
    // A normal half: the magnitude is at least 2^-14 (`exponent - 1 >= -14`).
    if magnitude != 0.0 && exponent >= -13 {
        biased = (exponent - 1 + 15) as u32;
        units = magnitude * 2f64.powi(11 - exponent) - 1024.0;
    }
    if biased > 30 || units != units.floor() || units >= 1024.0 {
        panic!("fixture value is not exact in F16");
    }
    sign | (biased << 10) as u16 | units as u16
}

/// A fixture adapter file in memory (`WriteTextLora` without the write):
/// `builder`'s metadata and `factors` in order, at their offsets, filled
/// with the values of `seed` or their own. Padding is deterministic too.
pub fn text_lora_bytes(builder: &GgufBuilder, factors: &[FactorFixture], seed: u32) -> Vec<u8> {
    let mut builder = builder.clone();
    let mut payload: Vec<u8> = Vec::new();
    let mut rng = Mt19937::new(seed);
    for f in factors {
        let offset = f.offset.unwrap_or(round_up_32(payload.len()) as u64);
        builder.add_tensor(&f.name, &f.dims, f.ty, offset);
        let offset = offset as usize;
        let count = element_count(&f.dims);
        let bytes = encoded_bytes(f.ty, count);
        payload.resize(payload.len().max(offset + bytes), 0);
        for i in 0..count {
            // Powers of two with an independent sign are exact in all three
            // formats.
            let sample = rng.next_u32();
            let sign = (sample & 1) << 31;
            let exponent = (sample >> 1) % 8;
            let mut bits = sign | ((127 - exponent) << 23);
            let mut half = ((sign >> 16) | ((15 - exponent) << 10)) as u16;
            if !f.values.is_empty() {
                let value = f.values[i % f.values.len()];
                bits = value.to_bits();
                if f.ty == GgmlType::F16 {
                    half = exact_half_bits(value);
                } else if f.ty == GgmlType::Bf16 && bits & 0xFFFF != 0 {
                    panic!("fixture value is not exact in BF16");
                }
            }
            let dst = &mut payload[offset..];
            match f.ty {
                GgmlType::F32 => dst[4 * i..4 * i + 4].copy_from_slice(&bits.to_le_bytes()),
                GgmlType::F16 | GgmlType::Bf16 => {
                    if f.ty == GgmlType::Bf16 {
                        half = (bits >> 16) as u16;
                    }
                    dst[2 * i..2 * i + 2].copy_from_slice(&half.to_le_bytes());
                }
                _ => {}
            }
        }
    }
    let mut bytes = builder.build(payload.len());
    let start = bytes.len() - payload.len();
    bytes[start..].copy_from_slice(&payload);
    bytes
}

/// Writes a fixture adapter (`WriteTextLora`); regenerate one by calling it
/// with the same path and seed ([`DEFAULT_SEED`] in the C++ tests).
///
/// # Panics
///
/// When the file cannot be written or a value is not exact in its type.
pub fn write_text_lora(path: &Path, builder: &GgufBuilder, factors: &[FactorFixture], seed: u32) {
    let bytes = text_lora_bytes(builder, factors, seed);
    std::fs::write(path, bytes)
        .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
}

/// The metadata every fixture adapter for `architecture` carries
/// (`TextLoraMetadata`; the C++ default is "fixture").
pub fn text_lora_metadata(architecture: &str) -> GgufBuilder {
    let mut builder = GgufBuilder::new();
    builder
        .add_string("general.type", "adapter")
        .add_string("general.architecture", architecture)
        .add_string("adapter.type", "lora");
    builder
}

/// One tensor of a fixture control vector: its F32 values are written as
/// they are, whatever `ty` the descriptor declares.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlDirection {
    pub name: String,
    pub values: Vec<f32>,
    pub ty: GgmlType,
}

impl ControlDirection {
    /// An F32 direction.
    pub fn new(name: &str, values: Vec<f32>) -> Self {
        Self { name: name.into(), values, ty: GgmlType::F32 }
    }
}

/// A fixture control vector in memory, as `steering_test.cpp`'s `Write`
/// builds it: `general.architecture`, the optional
/// `controlvector.model_hint`, `controlvector.layer_count` and the
/// directions at 32-byte boundaries, each of one dimension.
pub fn control_vector_bytes(
    directions: &[ControlDirection],
    architecture: &str,
    hint: Option<&str>,
    layer_count: u32,
) -> Vec<u8> {
    let mut builder = GgufBuilder::new();
    builder.add_string("general.architecture", architecture);
    if let Some(hint) = hint {
        builder.add_string("controlvector.model_hint", hint);
    }
    builder.add_u32("controlvector.layer_count", layer_count);
    let mut payload: Vec<u8> = Vec::new();
    for direction in directions {
        let offset = round_up_32(payload.len());
        builder.add_tensor(
            &direction.name,
            &[direction.values.len() as u64],
            direction.ty,
            offset as u64,
        );
        payload.resize(offset, 0);
        payload.extend(direction.values.iter().flat_map(|value| value.to_le_bytes()));
    }
    let mut bytes = builder.build(payload.len());
    let start = bytes.len() - payload.len();
    bytes[start..].copy_from_slice(&payload);
    bytes
}

/// Writes a fixture control vector (see [`control_vector_bytes`]).
///
/// # Panics
///
/// When the file cannot be written.
pub fn write_control_vector(
    path: &Path,
    directions: &[ControlDirection],
    architecture: &str,
    hint: Option<&str>,
    layer_count: u32,
) {
    let bytes = control_vector_bytes(directions, architecture, hint, layer_count);
    std::fs::write(path, bytes)
        .unwrap_or_else(|error| panic!("cannot write {}: {error}", path.display()));
}

/// A unique owner-only directory under the temporary path, removed when
/// dropped (`TemporaryDirectory`).
#[derive(Debug)]
pub struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    /// # Panics
    ///
    /// When no directory can be created.
    pub fn new(name: &str) -> Self {
        use std::os::unix::fs::DirBuilderExt;
        use std::sync::atomic::{AtomicU64, Ordering};
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        for _ in 0..64 {
            // The clock and a serial keep the name hard to predict and unique
            // within the process.
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.subsec_nanos());
            let candidate = base.join(format!(
                "{name}-{}-{nanos}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            if std::fs::DirBuilder::new().mode(0o700).create(&candidate).is_ok() {
                return Self { path: candidate };
            }
        }
        panic!("failed to create {name} directory");
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mt19937_matches_the_standard() {
        // The 10000th output of a default-seeded mt19937 is 4123659995.
        let mut engine = Mt19937::new(5489);
        let mut last = 0;
        for _ in 0..10_000 {
            last = engine.next_u32();
        }
        assert_eq!(last, 4_123_659_995);
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The files are byte for byte the C++ fixtures': the hashes are those of
    /// the files `tests/fixtures/text_lora.hpp` (Gufo v0.43.0, built with
    /// g++) writes for the same arguments, and of `steering_test.cpp`'s
    /// `Write` for these directions.
    #[test]
    fn files_are_the_cpp_fixtures() {
        let mut meta = text_lora_metadata("fixture");
        meta.add_f32("adapter.lora_alpha", 2.0).add_string("adapter.lora.task_name", "test");
        let mut factors = vec![
            FactorFixture::new("dense.lora_a", &[3, 2]),
            FactorFixture::typed("dense.lora_b", &[2, 5], GgmlType::F16),
            FactorFixture::typed("expert.lora_a", &[7, 2, 3], GgmlType::Bf16),
            FactorFixture::new("expert.lora_b", &[2, 5, 3]),
            FactorFixture::new("embed.lora_a", &[2, 19]),
            FactorFixture::new("embed.lora_b", &[2, 7]),
        ];
        assert_eq!(
            sha256_hex(&text_lora_bytes(&meta, &factors, DEFAULT_SEED)),
            "4739582b4f611fea1c9ec7d3fefba6867d463eedb44779934af98f75e6b34c3c"
        );
        // Values, an explicit offset, Q8_0 and another seed.
        factors[0].values = vec![1.5, -0.25];
        factors[1].values = vec![65504.0, 2f32.powi(-24), -(2f32.powi(-14))];
        factors[2].values = vec![2f32.powi(-126), -3.0];
        factors[3].offset = Some(1024);
        factors[4].ty = GgmlType::Q8_0;
        factors[4].dims = vec![32, 2];
        assert_eq!(
            sha256_hex(&text_lora_bytes(&meta, &factors, 7)),
            "cfbf17cac7d6f63b43ad44f9a0a59774a4b7383a17b117b12e0c873fcc14f851"
        );
        let directions = [
            ControlDirection::new("direction.3", vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]),
            ControlDirection {
                ty: GgmlType::F16,
                ..ControlDirection::new("direction.1", vec![0.5, 1.0, 1.5])
            },
        ];
        assert_eq!(
            sha256_hex(&control_vector_bytes(&directions, "controlvector", Some("qwen4exp"), 4)),
            "6615302fb18cbf549fb5cccc0dd7522d8bb7357c803f71b24feb0cd8e9493ffd"
        );
    }

    #[test]
    fn exact_half_bits_encodes_exact_values() {
        let cases: [(f32, u16); 10] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3C00),
            (-2.0, 0xC000),
            (0.5, 0x3800),
            (1.5, 0x3E00),
            (65504.0, 0x7BFF),
            // The smallest normal, the largest and the smallest subnormal.
            (2f32.powi(-14), 0x0400),
            (-1023.0 * 2f32.powi(-24), 0x83FF),
            (2f32.powi(-24), 0x0001),
        ];
        for (value, bits) in cases {
            assert_eq!(exact_half_bits(value), bits, "{value}");
            assert_eq!(gufo_formats::dequant::f16_to_f32(bits).to_bits(), value.to_bits());
        }
        for inexact in [1.0 + f32::EPSILON, 65520.0, 1e-8, f32::INFINITY, f32::NAN] {
            assert!(std::panic::catch_unwind(|| exact_half_bits(inexact)).is_err(), "{inexact}");
        }
    }
}
