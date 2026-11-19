//! The manifest encoding and payload checksums, byte-compatible with Gufo
//! v0.34.0: explicit little-endian, length-delimited binary with a CRC-64
//! over every preceding byte, including magic and version. No native struct
//! images.

use std::collections::BTreeSet;

use crate::checkpoint::{CheckpointId, CheckpointPurpose, LineageId};
use crate::error::{Error, Result};
use crate::types::{
    ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Token, first_chunk_row,
};

use super::{
    DISK_FORMAT_VERSION, DISK_WINDOW_FORMAT_VERSION, DiskComponent, DiskFileId, DiskManifest,
    DiskPayload, MAX_MANIFEST_BYTES,
};

const MAGIC: [u8; 8] = *b"GUFOMNF2";
const MAX_TOKENS: usize = 2 * 1024 * 1024;
const MAX_COMPONENTS: usize = 256;
pub(crate) const MAX_REFERENCES: usize = 65536;
const MAX_INPUT_BYTES: usize = 65536;
const POLYNOMIAL: u64 = 0x42f0_e1eb_a9ea_3693;

pub(crate) fn invalid<T>() -> Result<T> {
    Err(Error::InvalidArgument("invalid cache v2 manifest"))
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).map_or_else(invalid, Ok)
}

fn multiply(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b).map_or_else(invalid, Ok)
}

/// Slice-by-16 tables: `TABLES[k][i]` is the CRC of byte `i` followed by
/// `k` zero bytes.
static TABLES: [[u64; 256]; 16] = {
    let mut tables = [[0u64; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut n = (i as u64) << 56;
        let mut bit = 0;
        while bit < 8 {
            n = (n << 1) ^ if n >> 63 != 0 { POLYNOMIAL } else { 0 };
            bit += 1;
        }
        tables[0][i] = n;
        i += 1;
    }
    let mut slice = 1;
    while slice < 16 {
        let mut i = 0;
        while i < 256 {
            let previous = tables[slice - 1][i];
            tables[slice][i] = (previous << 8) ^ tables[0][(previous >> 56) as usize];
            i += 1;
        }
        slice += 1;
    }
    tables
};

fn word_crc(word: u64, base: usize) -> u64 {
    let t = &TABLES;
    t[base + 7][(word >> 56) as usize]
        ^ t[base + 6][((word >> 48) & 255) as usize]
        ^ t[base + 5][((word >> 40) & 255) as usize]
        ^ t[base + 4][((word >> 32) & 255) as usize]
        ^ t[base + 3][((word >> 24) & 255) as usize]
        ^ t[base + 2][((word >> 16) & 255) as usize]
        ^ t[base + 1][((word >> 8) & 255) as usize]
        ^ t[base][(word & 255) as usize]
}

/// Sixteen bytes per step of one CRC register.
fn checksum_serial(bytes: &[u8], previous: u64) -> u64 {
    let mut crc = previous;
    let (blocks, rest) = bytes.as_chunks::<16>();
    for block in blocks {
        crc = step16(crc, block);
    }
    for &byte in rest {
        crc = (crc << 8) ^ TABLES[0][((crc >> 56) ^ u64::from(byte)) as usize];
    }
    crc
}

fn step16(crc: u64, block: &[u8; 16]) -> u64 {
    let (high, low) = block.split_at(8);
    let high = u64::from_be_bytes(high.try_into().unwrap_or([0; 8])) ^ crc;
    let low = u64::from_be_bytes(low.try_into().unwrap_or([0; 8]));
    word_crc(high, 8) ^ word_crc(low, 0)
}

/// `a * b mod P` for polynomials over GF(2) with the most significant bit
/// first, as the CRC register holds them.
fn multiply_mod(a: u64, b: u64) -> u64 {
    let mut result = 0u64;
    for bit in (0..64).rev() {
        let carry = result >> 63;
        result <<= 1;
        if carry != 0 {
            result ^= POLYNOMIAL;
        }
        if (b >> bit) & 1 != 0 {
            result ^= a;
        }
    }
    result
}

/// `x^bits mod P`.
fn x_power(mut bits: u64) -> u64 {
    let mut result = 1u64;
    let mut base = 2u64;
    while bits != 0 {
        if bits & 1 != 0 {
            result = multiply_mod(result, base);
        }
        base = multiply_mod(base, base);
        bits >>= 1;
    }
    result
}

/// Bytes below which one register is as fast as the lanes.
const LANE_THRESHOLD: usize = 4096;
const LANES: usize = 4;

/// CRC-64/ECMA-182, initial value zero, no reflection or final xor;
/// incremental over `previous`. A build with PCLMUL and SSE4.1 (x86-64-v3
/// plus `+pclmulqdq`) folds inputs from 256 bytes carry-less as C++ does;
/// otherwise, and below that, the tables compute it.
pub fn disk_checksum(bytes: &[u8], previous: u64) -> u64 {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "pclmulqdq",
        target_feature = "sse4.1"
    ))]
    if bytes.len() >= fold::THRESHOLD {
        return fold::checksum(bytes, previous);
    }
    checksum_table(bytes, previous)
}

/// The table CRC alone, for tests and benchmarks of the folding path.
#[cfg(feature = "testing")]
pub fn disk_checksum_table(bytes: &[u8], previous: u64) -> u64 {
    checksum_table(bytes, previous)
}

/// Carry-less folding (`ChecksumFold`, `CrcFold` and `CrcLoad` in C++), in
/// GF(2) modulo the same ECMA polynomial: a 128-bit block's low limb advances
/// by x^128 (or x^512), its high limb another 64 bits. Four independent lanes
/// hide the carry-less multiply latency; their merge goes back to bytes for
/// the table reduction and the partial block. `safe_arch` wraps the
/// intrinsics this build enables by target feature, so no `unsafe` is needed.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "pclmulqdq",
    target_feature = "sse4.1"
))]
mod fold {
    use safe_arch::{
        bitxor_m128i, extract_i64_imm_m128i, get_i64_from_m128i_s, load_unaligned_m128i, m128i,
        mul_i64_carryless_m128i, set_i64_m128i, shuffle_av_i8z_all_m128i,
    };

    use super::{POLYNOMIAL, checksum_serial, step16};

    /// Inputs from which folding runs, as in C++ (it needs 64 bytes).
    pub(super) const THRESHOLD: usize = 256;

    /// `x^exponent mod P` (`CrcPower`).
    const fn power(mut exponent: u32) -> i64 {
        let mut result = 1u64;
        while exponent > 0 {
            result = (result << 1) ^ if result >> 63 != 0 { POLYNOMIAL } else { 0 };
            exponent -= 1;
        }
        result as i64
    }

    const POWERS: [i64; 2] = [power(192), power(128)];
    const WIDE_POWERS: [i64; 2] = [power(576), power(512)];

    /// Byte order reversed: the big-endian block as a polynomial, its low
    /// limb in the low lane.
    const REVERSE: [u8; 16] = [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];

    fn load(block: &[u8; 16]) -> m128i {
        shuffle_av_i8z_all_m128i(load_unaligned_m128i(block), m128i::from(REVERSE))
    }

    fn fold(previous: m128i, powers: m128i, next: m128i) -> m128i {
        bitxor_m128i(
            bitxor_m128i(
                mul_i64_carryless_m128i::<0x00>(previous, powers),
                mul_i64_carryless_m128i::<0x11>(previous, powers),
            ),
            next,
        )
    }

    /// The CRC of `bytes` (at least 64) continued from `previous`.
    pub(super) fn checksum(bytes: &[u8], previous: u64) -> u64 {
        let powers = set_i64_m128i(POWERS[0], POWERS[1]);
        let wide_powers = set_i64_m128i(WIDE_POWERS[0], WIDE_POWERS[1]);
        let (blocks, rest) = bytes.as_chunks::<16>();
        let (groups, blocks) = blocks.as_chunks::<4>();
        let Some(([first, second, third, fourth], groups)) = groups.split_first() else {
            return checksum_serial(bytes, previous);
        };
        let mut a = bitxor_m128i(load(first), set_i64_m128i(previous as i64, 0));
        let mut b = load(second);
        let mut c = load(third);
        let mut d = load(fourth);
        for [e, f, g, h] in groups {
            a = fold(a, wide_powers, load(e));
            b = fold(b, wide_powers, load(f));
            c = fold(c, wide_powers, load(g));
            d = fold(d, wide_powers, load(h));
        }
        a = fold(fold(fold(a, powers, b), powers, c), powers, d);
        for block in blocks {
            a = fold(a, powers, load(block));
        }
        let high = extract_i64_imm_m128i::<1>(a) as u64;
        let low = get_i64_from_m128i_s(a) as u64;
        let remainder = ((u128::from(high) << 64) | u128::from(low)).to_be_bytes();
        checksum_serial(rest, step16(0, &remainder))
    }
}

/// Sixteen bytes per step break the per-byte dependency chain while keeping
/// streaming seeds. Large inputs run four interleaved registers over equal
/// quarters, so their table lookups overlap, and join them by linearity: with
/// no final xor, the CRC of `A` followed by `B` is `crc(A) * x^(8|B|) +
/// crc(B)` modulo the polynomial.
fn checksum_table(bytes: &[u8], previous: u64) -> u64 {
    if bytes.len() < LANE_THRESHOLD {
        return checksum_serial(bytes, previous);
    }
    let lane = bytes.len() / (16 * LANES) * 16;
    let (lanes, rest) = bytes.split_at(lane * LANES);
    let (blocks, _) = lanes.as_chunks::<16>();
    let per_lane = lane / 16;
    let mut crc = [previous, 0, 0, 0];
    for i in 0..per_lane {
        crc[0] = step16(crc[0], &blocks[i]);
        crc[1] = step16(crc[1], &blocks[per_lane + i]);
        crc[2] = step16(crc[2], &blocks[2 * per_lane + i]);
        crc[3] = step16(crc[3], &blocks[3 * per_lane + i]);
    }
    let shift = x_power(8 * lane as u64);
    let mut joined = crc[0];
    for &next in &crc[1..] {
        joined = multiply_mod(joined, shift) ^ next;
    }
    checksum_serial(rest, joined)
}

fn validate(m: &DiskManifest) -> Result<()> {
    if m.checkpoint.0 == 0
        || m.lineage.0 == 0
        || m.tokens.len() > MAX_TOKENS
        || m.input.len() > MAX_INPUT_BYTES
        || m.components.is_empty()
        || m.components.len() > MAX_COMPONENTS
    {
        return invalid();
    }
    let mut private_files = BTreeSet::new();
    let mut references = 0;
    let mut previous = 0;
    for (i, c) in m.components.iter().enumerate() {
        let d = &c.descriptor;
        if c.position.id != d.id || d.layout_version == 0 || (i != 0 && d.id.0 <= previous) {
            return invalid();
        }
        previous = d.id.0;
        references +=
            c.chunks.len() + usize::from(c.tail.is_some()) + usize::from(c.private_state.is_some());
        if references > MAX_REFERENCES {
            return invalid();
        }
        let valid = c.position.valid_rows;
        if d.kind.has_rows() {
            if d.row_bytes == 0
                || d.rows_per_chunk == 0
                || d.state_bytes != 0
                || c.private_state.is_some()
                || (d.kind == ComponentKind::WindowRows) != (d.window_rows != 0)
                || c.chunks.len() as u64 != (valid - first_chunk_row(d, valid)) / d.rows_per_chunk
            {
                return invalid();
            }
            multiply(d.row_bytes as u64, valid)?;
            let full_bytes = multiply(d.row_bytes as u64, d.rows_per_chunk)?;
            let mut chunks = BTreeSet::new();
            for p in &c.chunks {
                if p.bytes != full_bytes || !chunks.insert(p.file) {
                    return invalid();
                }
            }
            let remaining = valid % d.rows_per_chunk;
            if c.tail.is_some() != (remaining != 0) {
                return invalid();
            }
            if let Some(tail) = c.tail
                && tail.bytes != multiply(d.row_bytes as u64, remaining)?
            {
                return invalid();
            }
        } else if d.kind == ComponentKind::PrivateState {
            let Some(state) = c.private_state else {
                return invalid();
            };
            if d.row_bytes != 0
                || d.rows_per_chunk != 0
                || d.state_bytes == 0
                || d.window_rows != 0
                || !c.chunks.is_empty()
                || c.tail.is_some()
                || state.bytes != d.state_bytes as u64
                || valid != m.tokens.len() as u64
            {
                return invalid();
            }
        } else {
            return invalid();
        }
        for p in [c.tail, c.private_state].into_iter().flatten() {
            if !private_files.insert(p.file) {
                return invalid();
            }
        }
    }
    Ok(())
}

struct Writer {
    bytes: Vec<u8>,
}

impl Writer {
    fn number(&mut self, mut n: u64, width: usize) -> Result<()> {
        if self.bytes.len() + width > MAX_MANIFEST_BYTES - 8 {
            return invalid();
        }
        for _ in 0..width {
            self.bytes.push((n & 255) as u8);
            n >>= 8;
        }
        Ok(())
    }

    fn blob(&mut self, b: &[u8]) -> Result<()> {
        if b.len() > MAX_MANIFEST_BYTES - 8 - self.bytes.len() {
            return invalid();
        }
        self.bytes.extend_from_slice(b);
        Ok(())
    }

    fn payload(&mut self, p: &DiskPayload) -> Result<()> {
        self.blob(&p.file)?;
        self.number(p.bytes, 8)?;
        self.number(p.checksum, 8)
    }
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn number(&mut self, width: usize) -> Result<u64> {
        let b = self.blob(width)?;
        Ok(b.iter()
            .rev()
            .fold(0, |n, &byte| (n << 8) | u64::from(byte)))
    }

    fn blob(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.bytes.len() {
            return invalid();
        }
        let (result, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(result)
    }

    fn count(&mut self, max: usize, element_bytes: usize) -> Result<usize> {
        let n = self.number(4)? as usize;
        if n > max || n > self.bytes.len() / element_bytes {
            return invalid();
        }
        Ok(n)
    }

    fn payload(&mut self) -> Result<DiskPayload> {
        let mut file = DiskFileId::default();
        file.copy_from_slice(self.blob(std::mem::size_of::<DiskFileId>())?);
        Ok(DiskPayload {
            file,
            bytes: self.number(8)?,
            checksum: self.number(8)?,
        })
    }
}

/// Host metadata a decoded manifest retains, and its payload references.
pub(crate) struct MetadataPlan {
    pub(crate) retained: usize,
    pub(crate) references: usize,
}

/// Plans the decoded manifest's retained vector capacities from its bytes,
/// before decoding allocates them.
pub(crate) fn plan_metadata(bytes: &[u8]) -> Result<MetadataPlan> {
    if bytes.len() < 20 || bytes.len() > MAX_MANIFEST_BYTES {
        return invalid();
    }
    let mut r = Reader {
        bytes: &bytes[..bytes.len() - 8],
    };
    // Fixed fields preceding the input length.
    r.blob(65)?;
    let mut plan = MetadataPlan {
        retained: 0,
        references: 0,
    };
    let input = r.count(MAX_INPUT_BYTES, 1)?;
    r.blob(input)?;
    plan.retained = input;
    let tokens = r.count(MAX_TOKENS, 4)?;
    r.blob(tokens * std::mem::size_of::<Token>())?;
    plan.retained = add(
        plan.retained as u64,
        (tokens * std::mem::size_of::<Token>()) as u64,
    )? as usize;
    let components = r.count(MAX_COMPONENTS, 47)?;
    plan.retained = add(
        plan.retained as u64,
        (components * std::mem::size_of::<DiskComponent>()) as u64,
    )? as usize;
    for _ in 0..components {
        // The kind byte follows the ID and layout version; a window
        // component also carries its window size.
        if r.blob(41)?[8] == ComponentKind::WindowRows as u8 {
            r.blob(8)?;
        }
        let chunks = r.count(MAX_REFERENCES - plan.references, 32)?;
        plan.references += chunks;
        r.blob(chunks * 32)?;
        plan.retained = add(
            plan.retained as u64,
            (chunks * std::mem::size_of::<DiskPayload>()) as u64,
        )? as usize;
        for _ in 0..2 {
            let present = r.number(1)?;
            if present > 1 {
                return invalid();
            }
            if present != 0 {
                plan.references += 1;
                if plan.references > MAX_REFERENCES {
                    return invalid();
                }
                r.blob(32)?;
            }
        }
    }
    if !r.bytes.is_empty() {
        return invalid();
    }
    Ok(plan)
}

/// Encodes a manifest; rejects incoherent geometry and excessive metadata.
/// The window format version is used only with window components.
pub fn encode_manifest(m: &DiskManifest) -> Result<Vec<u8>> {
    validate(m)?;
    let windowed = m
        .components
        .iter()
        .any(|c| c.descriptor.kind == ComponentKind::WindowRows);
    let mut w = Writer { bytes: Vec::new() };
    w.blob(&MAGIC)?;
    w.number(
        u64::from(if windowed {
            DISK_WINDOW_FORMAT_VERSION
        } else {
            DISK_FORMAT_VERSION
        }),
        4,
    )?;
    w.number(m.checkpoint.0, 8)?;
    w.number(m.lineage.0, 8)?;
    w.blob(&m.compatibility)?;
    w.number(m.purpose as u64, 1)?;
    w.number(u64::from(m.rank), 4)?;
    w.number(m.input.len() as u64, 4)?;
    w.blob(&m.input)?;
    w.number(m.tokens.len() as u64, 4)?;
    for &t in &m.tokens {
        w.number(u64::from(t), 4)?;
    }
    w.number(m.components.len() as u64, 4)?;
    for c in &m.components {
        let d = &c.descriptor;
        w.number(u64::from(d.id.0), 4)?;
        w.number(u64::from(d.layout_version), 4)?;
        w.number(d.kind as u64, 1)?;
        w.number(d.row_bytes as u64, 8)?;
        w.number(d.rows_per_chunk, 8)?;
        w.number(d.state_bytes as u64, 8)?;
        w.number(c.position.valid_rows, 8)?;
        if d.kind == ComponentKind::WindowRows {
            w.number(d.window_rows, 8)?;
        }
        w.number(c.chunks.len() as u64, 4)?;
        for p in &c.chunks {
            w.payload(p)?;
        }
        for p in [&c.tail, &c.private_state] {
            w.number(u64::from(p.is_some()), 1)?;
            if let Some(p) = p {
                w.payload(p)?;
            }
        }
    }
    // The checksum is the final eight bytes, excluded from its own input.
    let checksum = disk_checksum(&w.bytes, 0);
    w.bytes.extend_from_slice(&checksum.to_le_bytes());
    Ok(w.bytes)
}

fn purpose(value: u64) -> Result<CheckpointPurpose> {
    Ok(match value {
        0 => CheckpointPurpose::Prompt,
        1 => CheckpointPurpose::Generated,
        2 => CheckpointPurpose::Grid,
        3 => CheckpointPurpose::Learned,
        _ => return invalid(),
    })
}

fn kind(value: u64) -> Result<ComponentKind> {
    Ok(match value {
        0 => ComponentKind::AppendRows,
        1 => ComponentKind::PrivateState,
        2 => ComponentKind::WindowRows,
        _ => return invalid(),
    })
}

fn size(value: u64) -> Result<usize> {
    usize::try_from(value).map_or_else(|_| invalid(), Ok)
}

/// Decodes and validates a manifest. Vectors get exactly the capacities
/// [`plan_metadata`] charges for.
pub fn decode_manifest(bytes: &[u8]) -> Result<DiskManifest> {
    if bytes.len() < 20 || bytes.len() > MAX_MANIFEST_BYTES {
        return invalid();
    }
    let (body, trailer) = bytes.split_at(bytes.len() - 8);
    if disk_checksum(body, 0) != (Reader { bytes: trailer }).number(8)? {
        return invalid();
    }
    let mut r = Reader { bytes: body };
    if r.blob(MAGIC.len())? != MAGIC {
        return invalid();
    }
    let version = r.number(4)?;
    if version != u64::from(DISK_FORMAT_VERSION) && version != u64::from(DISK_WINDOW_FORMAT_VERSION)
    {
        return invalid();
    }
    let checkpoint = CheckpointId(r.number(8)?);
    let lineage = LineageId(r.number(8)?);
    let mut compatibility = [0; 32];
    compatibility.copy_from_slice(r.blob(32)?);
    let purpose = purpose(r.number(1)?)?;
    let rank = r.number(4)? as u32;
    let input_len = r.count(MAX_INPUT_BYTES, 1)?;
    let input = r.blob(input_len)?.to_vec();
    let token_count = r.count(MAX_TOKENS, 4)?;
    let mut tokens = Vec::with_capacity(token_count);
    for _ in 0..token_count {
        tokens.push(r.number(4)? as Token);
    }
    let component_count = r.count(MAX_COMPONENTS, 47)?;
    let mut components = Vec::with_capacity(component_count);
    let mut references = 0;
    for _ in 0..component_count {
        let id = ComponentId(r.number(4)? as u32);
        let layout_version = r.number(4)? as u32;
        let kind = kind(r.number(1)?)?;
        let row_bytes = size(r.number(8)?)?;
        let rows_per_chunk = r.number(8)?;
        let state_bytes = size(r.number(8)?)?;
        let valid_rows = r.number(8)?;
        let mut window_rows = 0;
        if kind == ComponentKind::WindowRows {
            if version != u64::from(DISK_WINDOW_FORMAT_VERSION) {
                return invalid();
            }
            window_rows = r.number(8)?;
        }
        let chunk_count = r.count(MAX_REFERENCES - references, 32)?;
        references += chunk_count;
        let mut chunks = Vec::with_capacity(chunk_count);
        for _ in 0..chunk_count {
            chunks.push(r.payload()?);
        }
        let mut optional = |r: &mut Reader<'_>| -> Result<Option<DiskPayload>> {
            let present = r.number(1)?;
            if present > 1 {
                return invalid();
            }
            if present == 0 {
                return Ok(None);
            }
            references += 1;
            if references > MAX_REFERENCES {
                return invalid();
            }
            Ok(Some(r.payload()?))
        };
        let tail = optional(&mut r)?;
        let private_state = optional(&mut r)?;
        components.push(DiskComponent {
            descriptor: ComponentDescriptor {
                id,
                layout_version,
                kind,
                row_bytes,
                rows_per_chunk,
                state_bytes,
                window_rows,
            },
            position: ComponentPosition { id, valid_rows },
            chunks,
            tail,
            private_state,
        });
    }
    // Only manifests with window components use the window version, so every
    // manifest has one canonical encoding.
    if !r.bytes.is_empty()
        || (version == u64::from(DISK_WINDOW_FORMAT_VERSION)
            && !components
                .iter()
                .any(|c| c.descriptor.kind == ComponentKind::WindowRows))
    {
        return invalid();
    }
    let manifest = DiskManifest {
        checkpoint,
        lineage,
        compatibility,
        input,
        tokens,
        components,
        purpose,
        rank,
    };
    validate(&manifest)?;
    Ok(manifest)
}

/// The file name of a payload or manifest: 32 lowercase hex digits and
/// `.bin`.
pub fn disk_file_name(file: DiskFileId) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut name = String::with_capacity(36);
    for byte in file {
        name.push(HEX[usize::from(byte >> 4)] as char);
        name.push(HEX[usize::from(byte & 15)] as char);
    }
    name.push_str(".bin");
    name
}

/// The file ID a managed name encodes; `None` for any other name.
pub(crate) fn parse_name(name: &[u8]) -> Option<DiskFileId> {
    if name.len() != 36 || &name[32..] != b".bin" {
        return None;
    }
    let hex = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut id = DiskFileId::default();
    for (i, byte) in id.iter_mut().enumerate() {
        *byte = (hex(name[2 * i])? << 4) | hex(name[2 * i + 1])?;
    }
    Some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_match_one_register() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let bytes: Vec<u8> = (0..300_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect();
        for len in [0, 1, 15, 4095, 4096, 4097, 65_536, 65_551, 299_999] {
            for seed in [0, 0x0123_4567_89ab_cdef] {
                assert_eq!(
                    checksum_table(&bytes[..len], seed),
                    checksum_serial(&bytes[..len], seed),
                    "length {len}"
                );
            }
        }
        // Streaming in pieces equals one call.
        let whole = disk_checksum(&bytes, 0);
        let pieces = bytes
            .chunks(70_001)
            .fold(0, |crc, piece| disk_checksum(piece, crc));
        assert_eq!(whole, pieces);
    }

    /// The folding path of a PCLMUL build equals the tables on random
    /// lengths, offsets, seeds and odd splits; without PCLMUL both are the
    /// tables.
    #[test]
    fn folding_matches_tables() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let storage: Vec<u8> = (0..100_016).map(|_| next() as u8).collect();
        let boundaries = [
            63, 64, 65, 255, 256, 257, 271, 272, 319, 320, 321, 383, 384, 385, 4095, 4096, 4097,
        ];
        let random: Vec<usize> = (0..400).map(|_| (next() % 100_001) as usize).collect();
        for len in boundaries.into_iter().chain(random) {
            let offset = (next() % 16) as usize;
            let bytes = &storage[offset..offset + len];
            let seed = match next() % 3 {
                0 => 0,
                1 => u64::MAX,
                _ => next(),
            };
            let expected = checksum_table(bytes, seed);
            assert_eq!(disk_checksum(bytes, seed), expected, "length {len}");
            let split = ((next() as usize % (len + 1)) | 1).min(len);
            assert_eq!(
                disk_checksum(&bytes[split..], disk_checksum(&bytes[..split], seed)),
                expected,
                "length {len}, split {split}"
            );
            let piece = (next() % 9000) as usize | 1;
            let streamed = bytes
                .chunks(piece)
                .fold(seed, |crc, piece| disk_checksum(piece, crc));
            assert_eq!(streamed, expected, "length {len}, pieces of {piece}");
        }
    }
}
