//! What a `qwen4exp` model's checkpoints are (Gufo #1628
//! `src/families/qwen/qwen4exp_engine/continuation_{layout,adapter,identity}`):
//! the component layout, the 160-byte metadata, the state ABI and the
//! compatibility identity.
//!
//! A checkpoint is: the prompt tokens as append rows, the frontier logits, a
//! 160-byte metadata block, every linear layer's convolution history and
//! recurrent state, every attention layer's K, V and pooled indexer rows
//! (append rows, 256 per chunk) and the raw indexer rows past its last
//! complete block, the PLE history, with MTP the draft block's K, V,
//! pooled and raw rows, its residual and the kept trunk rows, and with
//! DFlash2 the drafter's context window (Gufo #1550). Component
//! order, sizes, byte layouts and the compatibility identity are C++'s, so
//! Rust and C++ share a disk cache directory. The engine's inventory names
//! these components ([`crate::llm_engine`]); the host's runner copies them.

use gufo_cache::{ComponentDescriptor, ComponentKind, ComponentPosition, Identity, Rows};

use crate::config::Config;
use crate::engine::{Frontier, SNAPSHOT_PAYLOAD_VERSION};
use crate::lookup::LookupState;
use crate::model_traits::{ContinuationTags, ModelTraits};
use crate::ngram::NgramHistory;
use crate::policy::LengthState;

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 160;
/// The metadata's `version`.
const METADATA_VERSION: u32 = 2;
/// The image identity a metadata block carries.
const IMAGE_BYTES: usize = 32;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: Rows = 256;

/// What a component holds (`ContinuationPart`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Tokens,
    Logits,
    Metadata,
    Convolution,
    Recurrent,
    PleHistory,
    Key,
    Value,
    PooledKeys,
    RawKeys,
    DraftKey,
    DraftValue,
    DraftPooledKeys,
    DraftRawKeys,
    DraftResidual,
    KeptHidden,
    /// The DFlash2 drafter's context window ([`crate::dflash2::WindowHeader`]
    /// and its rows).
    DraftWindow,
}

impl Part {
    fn draft(self) -> bool {
        matches!(
            self,
            Part::DraftKey
                | Part::DraftValue
                | Part::DraftPooledKeys
                | Part::DraftRawKeys
                | Part::DraftResidual
        )
    }

    /// Rows per pooled indexer block rather than per token.
    fn pool(self) -> bool {
        matches!(self, Part::PooledKeys | Part::DraftPooledKeys)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Component {
    pub descriptor: ComponentDescriptor,
    pub part: Part,
    pub layer: u32,
}

/// The components of a session (`ContinuationLayout`). IDs name this
/// representation, never an allocation or a serving slot.
#[derive(Debug, Clone)]
pub struct Layout {
    context: u32,
    ratio: u32,
    raw_capacity: u32,
    mtp: bool,
    components: Vec<Component>,
}

impl Layout {
    /// `kept_rows`: the trunk rows the draft block keeps (MTP only);
    /// `draft_window_bytes`: a DFlash2 session's cached drafter window
    /// ([`crate::dflash2::Dflash2::window_bytes`]), zero for none.
    pub fn new(
        c: &Config,
        mtp: bool,
        context: u32,
        kept_rows: u32,
        draft_window_bytes: usize,
    ) -> Result<Self, String> {
        if context == 0
            || context > c.max_context_length()
            || c.compress_ratio == 0
            || c.full_attention_interval == 0
            || c.num_layers == 0
            || c.attention_kv_dim() == 0
            || c.indexer_head_dim == 0
            || c.indexer_top_k == 0
            || c.ssm_conv_kernel == 0
            || c.ssm_head_dim == 0
            || c.ssm_num_v_heads == 0
            || c.hc_dim() == 0
            || c.vocab_size == 0
            || (mtp && kept_rows == 0)
        {
            return Err("invalid Flash-Next continuation geometry".into());
        }
        let ratio = c.compress_ratio;
        // Every pass pools the indexer blocks it completes, so a frontier
        // keeps at most one incomplete block of raw keys (Gufo #2151).
        let raw_capacity = context.min((ratio - 1).max(1));
        let mut components = Vec::new();
        let mut add = |part: Part, row: usize, state: usize, layer: u32| {
            let id = components.len() as u32 + 1;
            let descriptor = if row != 0 {
                ComponentDescriptor::append(id, 1, row, ROWS_PER_CHUNK)
            } else {
                ComponentDescriptor::private(id, 1, state)
            };
            components.push(Component { descriptor, part, layer });
        };
        let kv_row = c.attention_kv_dim() as usize * 2;
        let pool_row = c.indexer_head_dim as usize * 2;
        let raw = raw_capacity as usize * c.indexer_head_dim as usize * 4;
        add(Part::Tokens, 4, 0, 0);
        add(Part::Logits, 0, c.vocab_size as usize * 4, 0);
        add(Part::Metadata, 0, METADATA_BYTES, 0);
        for layer in 0..c.num_layers {
            if c.is_linear_layer(layer) {
                add(
                    Part::Convolution,
                    0,
                    (c.ssm_conv_kernel - 1) as usize * c.ssm_conv_channels() as usize * 4,
                    layer,
                );
                add(
                    Part::Recurrent,
                    0,
                    c.ssm_num_v_heads as usize * (c.ssm_head_dim as usize).pow(2) * 4,
                    layer,
                );
            } else {
                add(Part::Key, kv_row, 0, layer);
                add(Part::Value, kv_row, 0, layer);
                add(Part::PooledKeys, pool_row, 0, layer);
                add(Part::RawKeys, 0, raw, layer);
            }
        }
        if c.ple_layer.is_some() {
            add(Part::PleHistory, 0, c.ple_conv_history() as usize * c.hc_dim() as usize * 4, 0);
        }
        if mtp {
            add(Part::DraftKey, kv_row, 0, 0);
            add(Part::DraftValue, kv_row, 0, 0);
            add(Part::DraftPooledKeys, pool_row, 0, 0);
            add(Part::DraftRawKeys, 0, raw, 0);
            add(Part::DraftResidual, 0, c.hc_dim() as usize * 4, 0);
            add(Part::KeptHidden, 0, kept_rows as usize * c.hc_dim() as usize * 4, 0);
        }
        if draft_window_bytes != 0 {
            add(Part::DraftWindow, 0, draft_window_bytes, 0);
        }
        Ok(Self { context, ratio, raw_capacity, mtp, components })
    }

    pub fn components(&self) -> &[Component] {
        &self.components
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    /// Raw indexer rows a frontier keeps past its last complete block at
    /// most.
    pub fn raw_capacity(&self) -> u32 {
        self.raw_capacity
    }

    /// The component positions of a frontier of `target` trunk and `draft`
    /// draft rows with `blocks` and `draft_blocks` complete pooled blocks.
    /// Private state, the lagging draft's residual and raw rows included,
    /// belongs to the target checkpoint.
    pub fn positions(
        &self,
        target: u32,
        draft: u32,
        blocks: u32,
        draft_blocks: u32,
    ) -> Result<Vec<ComponentPosition>, String> {
        if target > self.context
            || draft > target
            || blocks > target / self.ratio
            || draft_blocks > draft / self.ratio
            || target - blocks * self.ratio > self.raw_capacity
            || draft - draft_blocks * self.ratio > self.raw_capacity
            || (!self.mtp && (draft != 0 || draft_blocks != 0))
        {
            return Err("invalid Flash-Next continuation frontier".into());
        }
        Ok(self
            .components
            .iter()
            .map(|c| {
                let rows = if c.descriptor.kind == ComponentKind::PrivateState {
                    target
                } else if c.part.pool() {
                    if c.part.draft() { draft_blocks } else { blocks }
                } else if c.part.draft() {
                    draft
                } else {
                    target
                };
                ComponentPosition { id: c.descriptor.id, valid_rows: Rows::from(rows) }
            })
            .collect())
    }

    /// Bytes of all private components.
    pub fn private_bytes(&self) -> usize {
        self.components.iter().map(|c| c.descriptor.state_bytes).sum()
    }

    /// Row bytes at a frontier: completed pools count one indexer row per
    /// block, not per token.
    pub fn row_bytes(
        &self,
        target: u32,
        draft: u32,
        blocks: u32,
        draft_blocks: u32,
    ) -> Result<usize, String> {
        let positions = self.positions(target, draft, blocks, draft_blocks)?;
        Ok(self
            .components
            .iter()
            .zip(&positions)
            .map(|(c, p)| c.descriptor.row_bytes * p.valid_rows as usize)
            .sum())
    }
}

/// A lowercase SHA-256 hex digest (`IsSha256Hex`).
fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// `Qwen4expCompatibilityIdentity`: what a persisted continuation of the
/// model of `traits` depends on, byte for byte as the C++ runner writes it.
/// The fingerprints are the artifacts' GGUF identities (`mtp_fingerprint`
/// only with MTP; `dflash2_fingerprint`, non-empty with a DFlash2 drafter,
/// whose context window the cached states hold, the drafter artifact's).
#[allow(clippy::too_many_arguments)]
pub fn compatibility_identity(
    traits: &dyn ModelTraits,
    artifact_fingerprint: &str,
    mtp_fingerprint: &str,
    has_mtp: bool,
    max_context: u32,
    max_draft_tokens: u32,
    decode_concurrency: u32,
    position_policy: &str,
    dflash2_fingerprint: &str,
) -> Result<Identity, String> {
    if !is_sha256_hex(artifact_fingerprint) {
        return Err(format!(
            "{} disk cache requires an artifact fingerprint",
            traits.display_name()
        ));
    }
    if has_mtp && !is_sha256_hex(mtp_fingerprint) {
        return Err(format!(
            "{} MTP disk cache requires a draft artifact fingerprint",
            traits.display_name()
        ));
    }
    if !dflash2_fingerprint.is_empty() && (has_mtp || !is_sha256_hex(dflash2_fingerprint)) {
        return Err(format!(
            "{} DFlash2 disk cache requires a drafter fingerprint",
            traits.display_name()
        ));
    }
    let scheme = gufo_core::gguf_identity::SCHEME;
    let ContinuationTags { model_kind, chat_template, chat_template_reference_sha256: template } =
        traits.continuation_tags();
    let state_abi = traits.state_abi();
    let mut identity = format!(
        "schema=gufo-text-continuation-v2\n\
         model_kind={model_kind}\n\
         artifact_id={scheme}:{artifact_fingerprint}\n\
         tokenizer=embedded-in-artifact\n\
         chat_template={chat_template}\n\
         chat_template_reference_sha256={template}\n\
         state_abi={state_abi}\n\
         payload_layout=qfn-rocm-session-snapshot-v{SNAPSHOT_PAYLOAD_VERSION}\n\
         context_tokens={max_context}\n\
         position_policy={position_policy}\n\
         adapters=none\n"
    );
    if has_mtp {
        identity.push_str(&format!(
            "draft_backend=qfn-mtp-v1\n\
             draft_artifact_id={scheme}:{mtp_fingerprint}\n\
             draft_max_tokens={max_draft_tokens}\n\
             draft_cost_concurrency={decode_concurrency}\n"
        ));
    } else if !dflash2_fingerprint.is_empty() {
        identity.push_str(&format!(
            "draft_backend=qfn-dflash2-v1\n\
             draft_artifact_id={scheme}:{dflash2_fingerprint}\n\
             draft_max_tokens={max_draft_tokens}\n\
             draft_cost_concurrency={decode_concurrency}\n"
        ));
    }
    Ok(identity.into_bytes())
}

/// `Qwen4expProcessIdentity`: an identity that holds for this process's
/// model only, for a cache without a disk tier.
pub fn process_identity(
    runner: u64,
    max_context: u32,
    use_mtp: bool,
    max_draft_tokens: u32,
    decode_concurrency: u32,
) -> Identity {
    format!(
        "schema=gufo-process-text-continuation-v1\n\
         model_instance={runner}\n\
         context_tokens={max_context}\n\
         mtp={}\n\
         draft_max_tokens={max_draft_tokens}\n\
         draft_cost_concurrency={decode_concurrency}\n",
        u8::from(use_mtp)
    )
    .into_bytes()
}

fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(word)
}

/// The metadata block (`Metadata`, C++'s struct bytes): eight words, the
/// n-gram window, the length policy, the prompt-lookup state and the image
/// identity, zero padded.
const NGRAM_AT: usize = 32;
const POLICY_AT: usize = NGRAM_AT + 8;
const LOOKUP_AT: usize = POLICY_AT + LengthState::BYTES;
const IMAGE_AT: usize = LOOKUP_AT + LookupState::BYTES;
const _: () = assert!(IMAGE_AT + IMAGE_BYTES <= METADATA_BYTES);

pub(crate) fn encode_metadata(f: &Frontier, image: &[u8]) -> Result<[u8; METADATA_BYTES], String> {
    if !image.is_empty() && image.len() != IMAGE_BYTES {
        return Err("invalid Flash-Next image identity".into());
    }
    let mut bytes = [0; METADATA_BYTES];
    for (i, value) in [
        METADATA_VERSION,
        f.target,
        f.draft,
        f.blocks,
        f.draft_blocks,
        f.hidden_base,
        u32::from(f.residual_valid),
        image.len() as u32,
    ]
    .into_iter()
    .enumerate()
    {
        put_u32(&mut bytes, 4 * i, value);
    }
    for (i, &token) in f.ngram.prev.iter().enumerate() {
        put_u32(&mut bytes, NGRAM_AT + 4 * i, token as u32);
    }
    f.policy.write(&mut bytes[POLICY_AT..POLICY_AT + LengthState::BYTES]);
    f.lookup.write(&mut bytes[LOOKUP_AT..LOOKUP_AT + LookupState::BYTES]);
    bytes[IMAGE_AT..IMAGE_AT + image.len()].copy_from_slice(image);
    Ok(bytes)
}

/// The frontier and image identity of a metadata block; `None` for a block
/// of another version or out-of-range flags.
pub(crate) fn decode_metadata(bytes: &[u8]) -> Option<(Frontier, Vec<u8>)> {
    if bytes.len() != METADATA_BYTES || get_u32(bytes, 0) != METADATA_VERSION {
        return None;
    }
    let (residual, image_bytes) = (get_u32(bytes, 24), get_u32(bytes, 28) as usize);
    if residual > 1 || (image_bytes != 0 && image_bytes != IMAGE_BYTES) {
        return None;
    }
    let mut ngram = NgramHistory::default();
    for (i, token) in ngram.prev.iter_mut().enumerate() {
        *token = get_u32(bytes, NGRAM_AT + 4 * i) as i32;
    }
    let frontier = Frontier {
        target: get_u32(bytes, 4),
        draft: get_u32(bytes, 8),
        blocks: get_u32(bytes, 12),
        draft_blocks: get_u32(bytes, 16),
        hidden_base: get_u32(bytes, 20),
        residual_valid: residual == 1,
        ngram,
        policy: LengthState::read(&bytes[POLICY_AT..POLICY_AT + LengthState::BYTES]),
        lookup: LookupState::read(&bytes[LOOKUP_AT..LOOKUP_AT + LookupState::BYTES]),
    };
    Some((frontier, bytes[IMAGE_AT..IMAGE_AT + image_bytes].to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests_support::flash_next;

    #[test]
    fn metadata_round_trips_in_cpp_layout() {
        let frontier = Frontier {
            target: 100,
            draft: 99,
            blocks: 25,
            draft_blocks: 24,
            hidden_base: 97,
            residual_valid: true,
            ngram: NgramHistory { prev: [7, -1] },
            policy: LengthState::read(&[0; LengthState::BYTES]),
            lookup: LookupState::read(&[0xff; LookupState::BYTES]),
        };
        let image = [9u8; IMAGE_BYTES];
        let bytes = encode_metadata(&frontier, &image).unwrap();
        // C++'s struct: eight words, the n-gram window, the 76-byte policy,
        // the lookup state and the identity at 124, 156 bytes in all.
        assert_eq!(get_u32(&bytes, 0), 2);
        assert_eq!(get_u32(&bytes, 28), 32);
        assert_eq!(get_u32(&bytes, 36), u32::MAX);
        assert_eq!((POLICY_AT, LOOKUP_AT, IMAGE_AT), (40, 116, 124));
        assert!(bytes[IMAGE_AT + IMAGE_BYTES..].iter().all(|&b| b == 0));
        let (decoded, decoded_image) = decode_metadata(&bytes).unwrap();
        assert_eq!(decoded, frontier);
        assert_eq!(decoded_image, image);
        let mut other = bytes;
        put_u32(&mut other, 0, 1);
        assert!(decode_metadata(&other).is_none());
        let mut other = bytes;
        put_u32(&mut other, 24, 2);
        assert!(decode_metadata(&other).is_none());
        assert!(encode_metadata(&frontier, &[1; 31]).is_err());
    }

    #[test]
    fn layout_orders_components_and_frontiers_as_cpp() {
        let mut c = flash_next();
        c.num_layers = 4;
        let layout = Layout::new(&c, true, 4096, 7, 0).unwrap();
        let parts: Vec<Part> = layout.components().iter().map(|c| c.part).collect();
        assert_eq!(
            parts,
            [
                Part::Tokens,
                Part::Logits,
                Part::Metadata,
                Part::Convolution,
                Part::Recurrent,
                Part::Convolution,
                Part::Recurrent,
                Part::Convolution,
                Part::Recurrent,
                Part::Key,
                Part::Value,
                Part::PooledKeys,
                Part::RawKeys,
                Part::PleHistory,
                Part::DraftKey,
                Part::DraftValue,
                Part::DraftPooledKeys,
                Part::DraftRawKeys,
                Part::DraftResidual,
                Part::KeptHidden,
            ]
        );
        let ids: Vec<u32> = layout.components().iter().map(|c| c.descriptor.id.0).collect();
        assert_eq!(ids, (1..=20).collect::<Vec<_>>());
        let tokens = layout.components()[0].descriptor;
        assert_eq!(
            (tokens.kind, tokens.row_bytes, tokens.rows_per_chunk),
            (ComponentKind::AppendRows, 4, 256)
        );
        assert_eq!(layout.components()[12].descriptor.state_bytes, 3 * 128 * 4);
        assert_eq!(layout.components()[19].descriptor.state_bytes, 7 * 4 * 2560 * 4);
        assert_eq!(layout.raw_capacity(), 3);
        let positions = layout.positions(40, 39, 10, 9).unwrap();
        let rows: Vec<Rows> = positions.iter().map(|p| p.valid_rows).collect();
        assert_eq!(
            rows,
            [40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 10, 40, 40, 39, 39, 9, 40, 40, 40]
        );
        // Raw rows past the last complete block exceed the ring tail.
        assert!(layout.positions(3000, 2999, 0, 0).is_err());
        assert!(layout.positions(44, 43, 10, 10).is_err());
        assert!(layout.positions(40, 41, 10, 9).is_err());
        assert!(layout.positions(40, 39, 11, 9).is_err());
        let text = Layout::new(&c, false, 4096, 0, 0).unwrap();
        assert_eq!(text.components().len(), 14);
        assert!(text.positions(4, 3, 1, 0).is_err());
        assert!(Layout::new(&c, true, 4096, 0, 0).is_err());
        assert!(Layout::new(&c, false, 0, 0, 0).is_err());
        let kv = 2 * 256 * 2;
        assert_eq!(
            layout.row_bytes(40, 39, 10, 9).unwrap(),
            40 * 4 + 2 * 40 * kv + 10 * 256 + 2 * 39 * kv + 9 * 256
        );
        // The host's backing plan is the adapter's (`BackingPlan`).
        let plan = gufo_engine_runner::backing_plan(64 << 20);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].block_bytes, 65536);
        assert_eq!(plan[0].metadata_bytes, 4096 + plan[0].blocks * 1024);
        assert!(gufo_engine_runner::backing_plan(4 << 20).is_empty());
    }

    /// `continuation_layout_test.cpp`'s geometry checks.
    fn check_geometry(mtp: bool) {
        let c = flash_next();
        let layout = Layout::new(&c, mtp, 100_000, 8, 0).unwrap();
        assert_eq!(layout.components().len(), if mtp { 130 } else { 124 });
        // Raw indexer keys: at most one incomplete four-token block per
        // attention layer (3 x 128 f32), since every pass pools the blocks
        // it completes.
        assert_eq!(layout.private_bytes(), if mtp { 119_420_576 } else { 119_050_400 });
        assert_eq!(layout.raw_capacity(), 3);
        for target in [32768u32, 100_000] {
            let draft = if mtp { target - 1 } else { 0 };
            let positions = layout.positions(target, draft, target / 4, draft / 4).unwrap();
            // Twelve target attention layers, thirteen with the predictor:
            // two 512-element f16 KV rows each, one 128-element f16 pool per
            // four tokens, four bytes of token history per target token.
            let expected = target as usize * 25348
                + if mtp { draft as usize * 2048 + (draft / 4) as usize * 256 } else { 0 };
            assert_eq!(layout.row_bytes(target, draft, target / 4, draft / 4).unwrap(), expected);
            for (i, (component, position)) in layout.components().iter().zip(&positions).enumerate()
            {
                assert_eq!(component.descriptor.id.0 as usize, i + 1);
                if component.descriptor.kind == ComponentKind::PrivateState {
                    assert_eq!(position.valid_rows, Rows::from(target));
                }
                if component.part == Part::DraftKey {
                    assert_eq!(position.valid_rows, Rows::from(draft));
                }
                if component.part == Part::DraftPooledKeys {
                    assert_eq!(position.valid_rows, Rows::from(draft / 4));
                }
            }
        }
        // Pools are complete before the budget too: an unpooled backlog is
        // not a valid frontier. A checkpoint can hold an unfinished pool and
        // a lagging predictor together.
        layout.positions(2048, if mtp { 2047 } else { 0 }, 512, if mtp { 511 } else { 0 }).unwrap();
        layout.positions(1027, if mtp { 1026 } else { 0 }, 256, if mtp { 256 } else { 0 }).unwrap();
        layout.positions(2051, if mtp { 2049 } else { 0 }, 512, if mtp { 512 } else { 0 }).unwrap();
        assert!(layout.positions(2048, if mtp { 2047 } else { 0 }, 0, 0).is_err());
        assert!(layout.positions(8, 0, 1, 0).is_err());
        assert!(layout.positions(2049, 0, 0, 0).is_err());
        assert!(layout.positions(100_001, 0, 25000, 0).is_err());
        assert!(layout.positions(10, 11, 2, 2).is_err());
        assert!(layout.positions(10, 0, 3, 0).is_err());
        assert!(layout.positions(10, if mtp { 9 } else { 0 }, 2, 3).is_err());
        if !mtp {
            assert!(layout.positions(10, 1, 2, 0).is_err());
        }
        assert_eq!(Layout::new(&c, mtp, 1000, 8, 0).unwrap().raw_capacity(), 3);
        assert_eq!(Layout::new(&c, mtp, 2, 8, 0).unwrap().raw_capacity(), 2);
        let mut no_ple = c.clone();
        no_ple.ple_layer = None;
        let no_ple = Layout::new(&no_ple, mtp, 100_000, 8, 0).unwrap();
        assert_eq!(layout.private_bytes() - no_ple.private_bytes(), 368_640);
    }

    fn check_extended_context(mtp: bool) {
        let native = flash_next();
        assert!(Layout::new(&native, mtp, native.context_length + 1, 8, 0).is_err());
        for context in [409_600u32, 655_360] {
            let mut scaled = native.clone();
            scaled.rope_scaling.factor = if context == 409_600 { 1.5625 } else { 2.5 };
            scaled.rope_scaling.original_context = 262_144;
            let layout = Layout::new(&scaled, mtp, context, 8, 0).unwrap();
            assert_eq!(scaled.context_length, 262_144);
            assert_eq!(layout.components().len(), if mtp { 130 } else { 124 });
            assert_eq!(layout.raw_capacity(), 3);
            for target in [262_145u32, context] {
                let draft = if mtp { target - 1 } else { 0 };
                // Twelve layers of 2048 KV bytes per token and 256 pooled
                // bytes per complete block, four history bytes per token.
                let expected = target as usize * 24580
                    + (target / 4) as usize * 3072
                    + if mtp { draft as usize * 2048 + (draft / 4) as usize * 256 } else { 0 };
                assert_eq!(
                    layout.row_bytes(target, draft, target / 4, draft / 4).unwrap(),
                    expected
                );
            }
            assert!(Layout::new(&scaled, mtp, context + 1, 8, 0).is_err());
            assert!(layout.positions(context + 1, 0, context / 4, 0).is_err());
        }
    }

    fn check_backing(
        mtp: bool,
        context: u32,
        ram: usize,
        checkpoints: usize,
        independent_rows: usize,
    ) {
        let c = flash_next();
        let layout = Layout::new(&c, mtp, context, 8, 0).unwrap();
        let (mut available, mut required, mut bytes) = (0, 0, 0);
        for class in gufo_engine_runner::backing_plan(ram) {
            assert!(class.block_bytes % 4096 == 0 && class.blocks != 0);
            assert!(class.metadata_bytes >= 4096 + class.blocks * 1024);
            assert_eq!(class.block_bytes, 65536);
            available += class.blocks;
            bytes += class.block_bytes * class.blocks + class.metadata_bytes;
        }
        assert!(bytes <= (ram - (4 << 20)) / 10 * 9);
        for component in layout.components() {
            let d = &component.descriptor;
            let payload = if d.kind == ComponentKind::PrivateState {
                d.state_bytes
            } else {
                d.rows_per_chunk as usize * d.row_bytes
            };
            let pages = payload.div_ceil(65536);
            if d.kind == ComponentKind::PrivateState {
                required += pages * checkpoints;
            } else {
                let rows = if component.part.pool() {
                    independent_rows / c.compress_ratio as usize
                } else {
                    independent_rows
                };
                required += pages * (rows.div_ceil(d.rows_per_chunk as usize) + checkpoints);
            }
        }
        // Independent physical demands, a partial tail per checkpoint
        // included, fit the committed pages.
        assert!(available >= required);
        assert!(gufo_engine_runner::backing_plan(1 << 20).is_empty());
    }

    #[test]
    fn continuation_geometry_matches_cpp() {
        check_geometry(false);
        check_geometry(true);
        for mtp in [false, true] {
            check_extended_context(mtp);
            check_backing(mtp, 32768, 8 << 30, 32, 2 * 32768);
            check_backing(mtp, 32768, 2 << 30, 8, 2 * 4096);
            check_backing(mtp, 4096, 8 << 30, 8, 8 * 4096);
            check_backing(mtp, 133_760, 8 << 30, 8, 2 * 100_000);
        }
        // A DFlash2 session: the autoregressive components and the
        // drafter's window last (`ContinuationLayout`'s draft_window_bytes).
        let c = flash_next();
        let text = Layout::new(&c, false, 100_000, 8, 0).unwrap();
        let bytes = crate::dflash2::window_bytes(c.hidden_size as usize);
        let drafter = Layout::new(&c, false, 100_000, 8, bytes).unwrap();
        assert_eq!(drafter.components().len(), text.components().len() + 1);
        let window = drafter.components().last().unwrap();
        assert_eq!(window.part, Part::DraftWindow);
        assert_eq!(window.descriptor.kind, ComponentKind::PrivateState);
        assert_eq!(window.descriptor.state_bytes, 64 + 2048 * 5120);
        assert_eq!(drafter.private_bytes() - text.private_bytes(), bytes);
        assert_eq!(drafter.positions(10, 0, 2, 0).unwrap().last().unwrap().valid_rows, 10);
        assert!(Layout::new(&c, false, 0, 8, 0).is_err());
        assert!(Layout::new(&c, true, 100_000, 0, 0).is_err());
        let mut bad = c;
        bad.compress_ratio = 0;
        assert!(Layout::new(&bad, false, 100_000, 8, 0).is_err());
    }
}
