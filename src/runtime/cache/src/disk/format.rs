//! The manifest encoding and payload checksums, byte-compatible with Gufo
//! v0.34.0: explicit little-endian, length-delimited binary with a CRC-64
//! over every preceding byte, including magic and version. No native struct
//! images. The codec and the CRC-64 are gufo-cache-manifest, Gufo 0.36.0's
//! (`src/cache/disk.cpp` calls the same Rust code); this module converts
//! between its views and the disk types.

use gufo_cache_manifest as codec;

use crate::checkpoint::{CheckpointId, CheckpointPurpose, LineageId};
use crate::error::{Error, Result};
use crate::types::{ComponentDescriptor, ComponentId, ComponentKind, ComponentPosition, Token};

use super::{DiskComponent, DiskFileId, DiskManifest, DiskPayload};

pub(crate) fn invalid<T>() -> Result<T> {
    Err(Error::InvalidArgument("invalid cache v2 manifest"))
}

/// A failed codec call: a rejected manifest as before, memory exhaustion as
/// `bad_alloc` and a stop the caller did not ask for as a broken contract
/// (`Check` in C++).
fn check(failure: codec::Failure) -> Error {
    match failure {
        codec::Failure::Rejected => Error::InvalidArgument("invalid cache v2 manifest"),
        codec::Failure::NoMemory => Error::Alloc,
        codec::Failure::Stopped => Error::Logic("disk manifest codec failed"),
    }
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).map_or_else(invalid, Ok)
}

/// CRC-64/ECMA-182, initial value zero, no reflection or final xor;
/// incremental over `previous` (`DiskChecksum`).
pub fn disk_checksum(bytes: &[u8], previous: u64) -> u64 {
    codec::crc::checksum(bytes, previous)
}

/// The table CRC alone, for tests and benchmarks of the folding path.
#[cfg(feature = "testing")]
pub fn disk_checksum_table(bytes: &[u8], previous: u64) -> u64 {
    codec::crc::table_checksum(bytes, previous)
}

/// Host metadata a decoded manifest retains, and its payload references.
pub(crate) struct MetadataPlan {
    /// Includes the token bytes, which `tokens` counts.
    pub(crate) retained: usize,
    pub(crate) references: usize,
    pub(crate) tokens: usize,
}

/// The retained vector capacities of a manifest of `plan`'s counts
/// (`RetainedMetadata`).
pub(crate) fn retained_metadata(plan: &codec::Plan) -> Result<MetadataPlan> {
    let mut retained =
        add(plan.input_bytes as u64, (plan.tokens * std::mem::size_of::<Token>()) as u64)?;
    retained = add(retained, (plan.components * std::mem::size_of::<DiskComponent>()) as u64)?;
    retained = add(retained, (plan.chunks * std::mem::size_of::<DiskPayload>()) as u64)?;
    Ok(MetadataPlan {
        retained: retained as usize,
        references: plan.references,
        tokens: plan.tokens,
    })
}

/// Plans the decoded manifest's retained vector capacities from its bytes,
/// before decoding allocates them (`PlanMetadata`).
pub(crate) fn plan_metadata(bytes: &[u8]) -> Result<MetadataPlan> {
    retained_metadata(&codec::plan(bytes).map_err(check)?)
}

fn codec_payload(p: &DiskPayload) -> codec::Payload {
    codec::Payload { file: p.file, bytes: p.bytes, checksum: p.checksum }
}

fn disk_payload(p: &codec::Payload) -> DiskPayload {
    DiskPayload { file: p.file, bytes: p.bytes, checksum: p.checksum }
}

/// Encodes a manifest; rejects incoherent geometry and excessive metadata.
/// The window format version is used only with window components.
pub fn encode_manifest(m: &DiskManifest) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    encode(m, &m.tokens, &mut bytes)?;
    Ok(bytes)
}

/// The payloads of every component of `m` in order, which the codec's view
/// of `m` borrows (`CodecView`). Oversized manifests are rejected before
/// the view is built.
fn codec_chunks(m: &DiskManifest) -> Result<Vec<codec::Payload>> {
    if m.components.len() > codec::MAX_COMPONENTS {
        return invalid();
    }
    let mut chunk_count = 0;
    for c in &m.components {
        chunk_count += c.chunks.len();
        if chunk_count > codec::MAX_REFERENCES {
            return invalid();
        }
    }
    let mut chunks = Vec::with_capacity(chunk_count);
    for c in &m.components {
        chunks.extend(c.chunks.iter().map(codec_payload));
    }
    Ok(chunks)
}

/// The codec's view of `m`'s header and components, the components
/// borrowing their payloads from `chunks` ([`codec_chunks`]).
fn codec_view<'c>(
    m: &DiskManifest,
    chunks: &'c [codec::Payload],
) -> (codec::Header, Vec<codec::Component<&'c [codec::Payload]>>) {
    let mut components = Vec::with_capacity(m.components.len());
    let mut rest = chunks;
    for c in &m.components {
        let d = &c.descriptor;
        let (own, next) = rest.split_at(c.chunks.len());
        rest = next;
        components.push(codec::Component {
            id: d.id.0,
            layout_version: d.layout_version,
            kind: d.kind as u8,
            row_bytes: d.row_bytes as u64,
            rows_per_chunk: d.rows_per_chunk,
            state_bytes: d.state_bytes as u64,
            window_rows: d.window_rows,
            position_id: c.position.id.0,
            valid_rows: c.position.valid_rows,
            chunks: own,
            tail: c.tail.as_ref().map(codec_payload),
            private_state: c.private_state.as_ref().map(codec_payload),
        });
    }
    let header = codec::Header {
        checkpoint: m.checkpoint.0,
        lineage: m.lineage.0,
        compatibility: m.compatibility,
        purpose: m.purpose as u8,
        rank: m.rank,
    };
    (header, components)
}

/// Validates `m`'s geometry and returns the exact length of its encoding,
/// trailer included, without encoding it (`gufo_cache_manifest_validate`):
/// a streamed publication rejects an invalid manifest and budgets its bytes
/// before its payloads' checksums resolve, then encodes it once.
pub(crate) fn validate_and_size(m: &DiskManifest) -> Result<usize> {
    let chunks = codec_chunks(m)?;
    let (header, components) = codec_view(m, &chunks);
    codec::validate_and_size(&header, m.input.len(), m.tokens.len(), &components).map_err(check)
}

/// Encodes `m` with `tokens` in place of `m.tokens` into `bytes`, which it
/// resizes to the encoded length, so a store that holds an entry's tokens
/// beside its manifest writes the same bytes and can reserve their storage
/// beforehand.
pub(crate) fn encode(m: &DiskManifest, tokens: &[Token], bytes: &mut Vec<u8>) -> Result<()> {
    let chunks = codec_chunks(m)?;
    let (header, components) = codec_view(m, &chunks);
    codec::encode(&header, &m.input, tokens, &components, |len| {
        bytes.resize(len, 0);
        Ok(&mut bytes[..])
    })
    .map_err(check)
}

/// Builds a [`DiskManifest`] from the codec's report. A value the disk types
/// cannot hold stops the decoding and rejects the manifest.
#[derive(Default)]
struct Decoded {
    manifest: DiskManifest,
    rejected: bool,
}

impl Decoded {
    fn reject(&mut self) -> std::result::Result<(), codec::Stopped> {
        self.rejected = true;
        Err(codec::Stopped)
    }
}

impl codec::Sink for Decoded {
    fn begin(
        &mut self,
        header: &codec::Header,
        input: &[u8],
        tokens: usize,
        components: usize,
    ) -> std::result::Result<(), codec::Stopped> {
        let purpose = match header.purpose {
            0 => CheckpointPurpose::Prompt,
            1 => CheckpointPurpose::Generated,
            2 => CheckpointPurpose::Grid,
            3 => CheckpointPurpose::Learned,
            _ => return self.reject(),
        };
        let m = &mut self.manifest;
        m.checkpoint = CheckpointId(header.checkpoint);
        m.lineage = LineageId(header.lineage);
        m.compatibility = header.compatibility;
        m.purpose = purpose;
        m.rank = header.rank;
        m.input = input.to_vec();
        m.tokens = Vec::with_capacity(tokens);
        m.components = Vec::with_capacity(components);
        Ok(())
    }

    fn tokens(&mut self, tokens: &[u32]) -> std::result::Result<(), codec::Stopped> {
        self.manifest.tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn component(
        &mut self,
        c: &codec::Component<usize>,
    ) -> std::result::Result<(), codec::Stopped> {
        let kind = match c.kind {
            codec::APPEND_ROWS => ComponentKind::AppendRows,
            codec::PRIVATE_STATE => ComponentKind::PrivateState,
            codec::WINDOW_ROWS => ComponentKind::WindowRows,
            _ => return self.reject(),
        };
        let (Ok(row_bytes), Ok(state_bytes)) =
            (usize::try_from(c.row_bytes), usize::try_from(c.state_bytes))
        else {
            return self.reject();
        };
        let id = ComponentId(c.id);
        self.manifest.components.push(DiskComponent {
            descriptor: ComponentDescriptor {
                id,
                layout_version: c.layout_version,
                kind,
                row_bytes,
                rows_per_chunk: c.rows_per_chunk,
                state_bytes,
                window_rows: c.window_rows,
            },
            position: ComponentPosition {
                id: ComponentId(c.position_id),
                valid_rows: c.valid_rows,
            },
            chunks: Vec::with_capacity(c.chunks),
            tail: c.tail.as_ref().map(disk_payload),
            private_state: c.private_state.as_ref().map(disk_payload),
        });
        Ok(())
    }

    fn chunks(&mut self, chunks: &[codec::Payload]) -> std::result::Result<(), codec::Stopped> {
        match self.manifest.components.last_mut() {
            Some(c) => {
                c.chunks.extend(chunks.iter().map(disk_payload));
                Ok(())
            }
            None => Err(codec::Stopped),
        }
    }
}

/// Decodes and validates a manifest. Vectors get exactly the capacities
/// [`plan_metadata`] charges for.
pub fn decode_manifest(bytes: &[u8]) -> Result<DiskManifest> {
    let mut decoded = Decoded::default();
    match codec::decode(bytes, &mut decoded) {
        Ok(()) => Ok(decoded.manifest),
        Err(codec::Failure::Stopped) if decoded.rejected => invalid(),
        Err(failure) => Err(check(failure)),
    }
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
    fn manifests_round_trip_through_the_codec() {
        let payload =
            |n: u8, bytes: u64| DiskPayload { file: [n; 16], bytes, checksum: u64::from(n) };
        let descriptor = |id: u32, kind: ComponentKind| ComponentDescriptor {
            id: ComponentId(id),
            layout_version: 1,
            kind,
            row_bytes: if kind == ComponentKind::PrivateState { 0 } else { 4 },
            rows_per_chunk: if kind == ComponentKind::PrivateState { 0 } else { 16 },
            state_bytes: if kind == ComponentKind::PrivateState { 8 } else { 0 },
            window_rows: if kind == ComponentKind::WindowRows { 20 } else { 0 },
        };
        let position = |id: u32| ComponentPosition { id: ComponentId(id), valid_rows: 40 };
        let manifest = DiskManifest {
            checkpoint: CheckpointId(5),
            lineage: LineageId(6),
            compatibility: [7; 32],
            input: b"identity".to_vec(),
            tokens: (0..40).collect(),
            components: vec![
                DiskComponent {
                    descriptor: descriptor(1, ComponentKind::AppendRows),
                    position: position(1),
                    chunks: vec![payload(1, 64), payload(2, 64)],
                    tail: Some(payload(3, 32)),
                    private_state: None,
                },
                DiskComponent {
                    descriptor: descriptor(2, ComponentKind::PrivateState),
                    position: position(2),
                    chunks: Vec::new(),
                    tail: None,
                    private_state: Some(payload(4, 8)),
                },
                DiskComponent {
                    descriptor: descriptor(3, ComponentKind::WindowRows),
                    position: position(3),
                    chunks: vec![payload(5, 64)],
                    tail: Some(payload(6, 32)),
                    private_state: None,
                },
            ],
            purpose: CheckpointPurpose::Generated,
            rank: 2,
        };
        let bytes = encode_manifest(&manifest).unwrap();
        // The window version, as a window component requires.
        assert_eq!(&bytes[8..12], &3u32.to_le_bytes());
        let plan = plan_metadata(&bytes).unwrap();
        assert_eq!(plan.references, 6);
        let decoded = decode_manifest(&bytes).unwrap();
        assert_eq!(decoded, manifest);
        assert_eq!(decoded.tokens.capacity(), 40);
        // A flipped byte fails the checksum.
        let mut corrupt = bytes.clone();
        corrupt[20] ^= 1;
        assert!(matches!(
            decode_manifest(&corrupt),
            Err(Error::InvalidArgument("invalid cache v2 manifest"))
        ));
        // Incoherent geometry is refused before encoding.
        let mut broken = manifest;
        broken.components[0].tail = None;
        assert!(matches!(
            encode_manifest(&broken),
            Err(Error::InvalidArgument("invalid cache v2 manifest"))
        ));
    }

    #[test]
    fn checksum_streams() {
        // The catalogue check value of CRC-64/ECMA-182.
        assert_eq!(disk_checksum(b"123456789", 0), 0x6c40_df5f_0b49_7347);
        let bytes: Vec<u8> = (0..10_000u32).map(|i| (i * 7 + i / 3) as u8).collect();
        let whole = disk_checksum(&bytes, 0);
        let pieces = bytes.chunks(1001).fold(0, |crc, piece| disk_checksum(piece, crc));
        assert_eq!(whole, pieces);
    }
}
