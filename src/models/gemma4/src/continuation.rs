//! The component inventory of Gemma 4 sessions (the extension's
//! `continuation_adapter.{hpp,cpp}`), from which the host derives the
//! component-cache adapter.
//!
//! A checkpoint is: the tokens and every global layer's K and V rows as
//! append rows (256 rows per chunk), every sliding layer's K and V rows as
//! window rows (64 rows per chunk; a continuation reads the last
//! `sliding_window - 1`, which the session's ring holds), and as private
//! state the frontier logits, the frontier hidden state (the MTP drafter's
//! input) and the image records. The drafter reads the target's cache, so
//! speculative decoding adds no components. Component order, sizes, byte
//! layouts and the identity the layout adds are the extension's, so Rust
//! and C++ share a disk cache directory.
//!
//! A slot's device copies gather into one launch of the extension's
//! `CopyRuns` kernel on the model's stream; a capture gathers on the
//! adapter's copy stream behind a fence of the slot's own work; restores
//! stay inline on the model's stream ([`Transfers::Gathered`]).

use gufo_cache::Rows;
use gufo_ext_llm::{Inventory, Transfers};
use gufo_gemma4_kernels as k;

use crate::engine::{ImageSpan, Model, Session};
use crate::tokenizer::TokenId;

/// Image records a checkpoint holds (`kContinuationImages`). A session with
/// more is not captured: a restore that dropped records would prefill again
/// from the first image it lacks.
pub const CONTINUATION_IMAGES: usize = 1024;
/// Global rows share 256-row chunks. Window chunks of 64 rows bound each
/// checkpoint's private tail to 63 sliding rows (31B: 52 MB, 26B: 13 MB).
const GLOBAL_CHUNK_ROWS: Rows = 256;
const WINDOW_CHUNK_ROWS: Rows = 64;
/// One image record: u32 offset, u32 rows, 32-byte identity.
const IMAGE_RECORD_BYTES: usize = 40;
/// `sizeof(Metadata)`: version, position, images, reserved, then
/// [`CONTINUATION_IMAGES`] image records.
pub const METADATA_BYTES: usize = 16 + CONTINUATION_IMAGES * IMAGE_RECORD_BYTES;
/// The component layout version the identity names (2: 1,024 image
/// records).
const LAYOUT_VERSION: u32 = 2;

/// What a component holds (`ContinuationPart`), as the state names it.
pub mod parts {
    pub const TOKENS: u32 = 0;
    pub const KEY: u32 = 1;
    pub const VALUE: u32 = 2;
    pub const LOGITS: u32 = 3;
    pub const HIDDEN: u32 = 4;
}

/// The components of sessions of `model` at `context` tokens (the adapter
/// constructor's inventory): tokens, then K and V of every layer (window
/// rows for sliding layers), then logits, hidden state and metadata; the
/// layout's identity names its version, the snapshot payload, the context,
/// the ring and the prefill chunk width, which changes the rows'
/// arithmetic.
pub fn inventory(model: &Model, context: u32) -> Inventory {
    let c = model.config();
    let (ring, key_widths) = {
        let exec = model.exec();
        (exec.ring(), exec.widths().to_vec())
    };
    let window = Rows::from(c.sliding_window.saturating_sub(1));
    let mut inventory = Inventory::new(context, 1);
    inventory.append_rows(parts::TOKENS, 0, size_of::<TokenId>(), GLOBAL_CHUNK_ROWS);
    for l in 0..c.num_layers {
        for part in [parts::KEY, parts::VALUE] {
            let width = if part == parts::KEY { key_widths[l as usize] } else { c.kv_dim(l) };
            let row = width as usize * 2;
            if c.is_sliding(l) {
                inventory.window_rows(part, l, row, WINDOW_CHUNK_ROWS, window);
            } else {
                inventory.append_rows(part, l, row, GLOBAL_CHUNK_ROWS);
            }
        }
    }
    inventory
        .private(parts::LOGITS, 0, model.vocab_size() as usize * 4)
        .private(parts::HIDDEN, 0, c.hidden_size as usize * 4)
        .engine_metadata(METADATA_BYTES)
        .ring(ring)
        .transfers(Transfers::Gathered(k::copy_runs));
    for value in [
        LAYOUT_VERSION,
        Session::SNAPSHOT_PAYLOAD_VERSION,
        context,
        ring,
        model.options.prefill_chunk,
    ] {
        inventory.identify(value);
    }
    inventory
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

/// Why a session's metadata cannot be encoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TooManyImages;

impl std::fmt::Display for TooManyImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a Gemma 4 checkpoint holds at most 1024 images")
    }
}

/// `Metadata` of a session at `position` with `images` (at most
/// [`CONTINUATION_IMAGES`]): version 1, the position, the image count, a
/// reserved word, then the image records, zeros after the last.
pub fn encode_metadata(position: u32, images: &[ImageSpan]) -> Result<Vec<u8>, TooManyImages> {
    if images.len() > CONTINUATION_IMAGES {
        return Err(TooManyImages);
    }
    let mut bytes = vec![0; METADATA_BYTES];
    put_u32(&mut bytes, 0, 1);
    put_u32(&mut bytes, 4, position);
    put_u32(&mut bytes, 8, images.len() as u32);
    for (i, image) in images.iter().enumerate() {
        let at = 16 + i * IMAGE_RECORD_BYTES;
        put_u32(&mut bytes, at, image.offset);
        put_u32(&mut bytes, at + 4, image.rows);
        bytes[at + 8..at + IMAGE_RECORD_BYTES].copy_from_slice(&image.identity);
    }
    Ok(bytes)
}

/// The image records of a restored `Metadata` for a checkpoint of `n`
/// tokens; `None` when the block is not a valid one (`Validate`).
pub fn decode_metadata(bytes: &[u8], n: Rows) -> Option<Vec<ImageSpan>> {
    if bytes.len() != METADATA_BYTES {
        return None;
    }
    let (version, position, count) = (get_u32(bytes, 0), get_u32(bytes, 4), get_u32(bytes, 8));
    if version != 1 || Rows::from(position) != n || count as usize > CONTINUATION_IMAGES {
        return None;
    }
    let mut images = Vec::with_capacity(count as usize);
    let mut previous_end = 0u64;
    for i in 0..count as usize {
        let at = 16 + i * IMAGE_RECORD_BYTES;
        let mut identity = [0; 32];
        identity.copy_from_slice(&bytes[at + 8..at + IMAGE_RECORD_BYTES]);
        let image =
            ImageSpan { offset: get_u32(bytes, at), rows: get_u32(bytes, at + 4), identity };
        let end = u64::from(image.offset) + u64::from(image.rows);
        if image.rows == 0 || u64::from(image.offset) < previous_end || end > n {
            return None;
        }
        previous_end = end;
        images.push(image);
    }
    Some(images)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_round_trips_its_image_records() {
        let images = [
            ImageSpan { offset: 3, rows: 256, identity: [7; 32] },
            ImageSpan { offset: 300, rows: 70, identity: [9; 32] },
        ];
        let bytes = encode_metadata(400, &images).unwrap();
        assert_eq!(bytes.len(), 40_976);
        assert_eq!(&bytes[..12], &[1, 0, 0, 0, 144, 1, 0, 0, 2, 0, 0, 0]);
        assert_eq!(decode_metadata(&bytes, 400).unwrap(), images);
        // Another frontier, overlapping or empty images are refused.
        assert!(decode_metadata(&bytes, 401).is_none());
        let overlapping = [images[0], ImageSpan { offset: 200, ..images[1] }];
        assert!(decode_metadata(&encode_metadata(400, &overlapping).unwrap(), 400).is_none());
        let empty = [ImageSpan { rows: 0, ..images[0] }];
        assert!(decode_metadata(&encode_metadata(400, &empty).unwrap(), 400).is_none());
        let past = [ImageSpan { offset: 380, ..images[1] }];
        assert!(decode_metadata(&encode_metadata(400, &past).unwrap(), 400).is_none());
        // One record more than a checkpoint holds is not captured.
        let many = vec![images[0]; CONTINUATION_IMAGES + 1];
        assert!(encode_metadata(400, &many).is_err());
    }
}
