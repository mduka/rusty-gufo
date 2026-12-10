//! The FL2VA keyframe presentation, on the host: the token sequence of a
//! prompt with keyframes, each row's modality tag, the `<|image_pad|>` row
//! indexes and the interleaved-mRoPE (t, h, w) position of every row
//! (`BuildKeyframePresentation`).
//!
//! Upstream: Gufo v0.40.0's `src/models/minimax_h3/prompt_encoder.cpp` and
//! the presentation part of `prompt_encoder.hpp`.
//!
//! Owner: WP2 (prompt and vision); S1 adds the shared types and signatures.

use crate::runtime::{Error, Result};
use crate::tokenizer::Tokenizer;

// The Qwen vision markers (`tokenization::kVisionStart`, `kVisionEnd`,
// `kImagePad`).
use gufo_core::qwen_tokenizer::control_tokens::{IMAGE_PAD, VISION_END, VISION_START};

/// The FL2VA keyframe presentation (`KeyframePresentation`), after diffusers'
/// `encoders.py` with transformers' Qwen3-VL position advance (an image
/// block advances the cursor by `max(h, w)` merged rows).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeyframePresentation {
    pub ids: Vec<u32>,
    /// 1 for text (labels and prompt), 0 for vision rows.
    pub tags: Vec<u8>,
    /// The rows that take the tower's embeddings.
    pub image_rows: Vec<u32>,
    /// `[rows][3]`: each row's (t, h, w) position.
    pub rope_positions: Vec<i32>,
}

impl KeyframePresentation {
    /// Text rows: each token at the cursor on all three axes.
    fn push_text(
        &mut self,
        tokenizer: &Tokenizer,
        text: &str,
        tag: u8,
        position: &mut i32,
    ) -> Result<()> {
        let encoded = match tokenizer.encode(text, false) {
            Ok(encoded) if !encoded.is_empty() => encoded,
            Err(error) if !error.message().is_empty() => return Err(error),
            _ => return Err(Error::invalid("MiniMax H3 keyframe presentation text is empty")),
        };
        for id in encoded {
            self.ids.push(id);
            self.tags.push(tag);
            self.rope_positions.extend([*position; 3]);
            *position += 1;
        }
        Ok(())
    }

    /// A vision marker: a vision row (tag 0) at the cursor.
    fn push_marker(&mut self, id: u32, position: &mut i32) {
        self.ids.push(id);
        self.tags.push(0);
        self.rope_positions.extend([*position; 3]);
        *position += 1;
    }
}

/// `BuildKeyframePresentation`: per keyframe `"<Picture {i+1}>: "` and
/// `<|vision_start|>`, `grid_h · grid_w / 4` `<|image_pad|>`,
/// `<|vision_end|>`, then the raw prompt (no chat template). `grids` are the
/// keyframes' patch grids `(grid_h, grid_w)` in packed order.
pub fn build_keyframe_presentation(
    tokenizer: &Tokenizer,
    prompt: &str,
    grids: &[(i32, i32)],
) -> Result<KeyframePresentation> {
    if grids.is_empty() {
        return Err(Error::invalid("MiniMax H3 keyframe presentation requires keyframes"));
    }
    let (Some(vision_start), Some(vision_end), Some(image_pad)) = (
        tokenizer.added_token_id(VISION_START),
        tokenizer.added_token_id(VISION_END),
        tokenizer.added_token_id(IMAGE_PAD),
    ) else {
        return Err(Error::runtime("MiniMax H3 tokenizer lacks the Qwen vision markers"));
    };
    let mut output = KeyframePresentation::default();
    let mut position: i32 = 0;
    for (index, &(grid_h, grid_w)) in grids.iter().enumerate() {
        if grid_h < 2 || grid_w < 2 || grid_h % 2 != 0 || grid_w % 2 != 0 {
            return Err(Error::invalid("MiniMax H3 keyframe vision grid must be even"));
        }
        let half_h = grid_h / 2;
        let half_w = grid_w / 2;
        output.push_text(tokenizer, &format!("<Picture {}>: ", index + 1), 1, &mut position)?;
        output.push_marker(vision_start, &mut position);
        let block_start = position;
        for y in 0..half_h {
            for x in 0..half_w {
                output.image_rows.push(output.ids.len() as u32);
                output.ids.push(image_pad);
                output.tags.push(0);
                output.rope_positions.extend([block_start, block_start + y, block_start + x]);
            }
        }
        position += half_h.max(half_w);
        output.push_marker(vision_end, &mut position);
    }
    output.push_text(tokenizer, if prompt.is_empty() { " " } else { prompt }, 1, &mut position)?;
    Ok(output)
}
