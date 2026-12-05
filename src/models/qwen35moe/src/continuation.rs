//! The component layout of a Qwen3.6 35B-A3B state (the extension's
//! `q35/model/continuation_{layout,adapter}.{hpp,cpp}`) as the engine's
//! inventory, and the encodings of its host-side components.
//!
//! A checkpoint is: a 64-byte metadata block, the last logits, every
//! attention layer's K and V rows as append rows (256 rows per chunk, the
//! canonical token/head/channel FP16 order of the KV cache), every recurrent
//! layer's convolution and DeltaNet state, the frontier (token, pending
//! tokens and logits), then the draft's state: with DFlash2 its metadata,
//! its K and V window rings and its pending target features; with MTP its
//! metadata (primed, cache rows), the last committed target row and its FP32
//! K and V cache as append rows, which count the head's cursor, one row
//! behind the target. Component order, sizes, byte layouts and the
//! compatibility identity are the extension's, so Rust and C++ share a disk
//! cache directory.

use gufo_cache::Rows;
use gufo_core::prompt_lookup::LookupState;
use gufo_ext_llm::Inventory;

use crate::config::ModelConfig;
use crate::dflash::draft::DraftComponentState;
use crate::runner::{DFlash, Mtp};

/// `kContinuationMetadataBytes`.
pub const METADATA_BYTES: usize = 64;
/// `kContinuationFrontierMetadataBytes`.
pub const FRONTIER_METADATA_BYTES: usize = 96;
/// `kContinuationPendingTokens`.
pub const PENDING_TOKENS: usize = 9;
/// `kQwenComponentPayloadVersion`.
pub const COMPONENT_PAYLOAD_VERSION: u64 = 2;
/// Rows per append-row chunk.
const ROWS_PER_CHUNK: Rows = 256;
/// `QwenExecutionPolicy::Production().Fingerprint()`: fused QK-norm/RoPE/KV
/// (bit 0), FP16 attention KV (bit 8), FP32 recurrent state (bit 9 clear),
/// no 8-bit KV (bit 10 clear).
const PRODUCTION_POLICY_FINGERPRINT: u64 = 1 | (1 << 8);
/// The identity word that opens the MTP part (`"MTP"`).
const MTP_IDENTITY_TAG: u64 = 0x4d5450;
/// The state's counter of the MTP cache rows ([`EngineState::rows`]).
///
/// [`EngineState::rows`]: gufo_ext_llm::EngineState::rows
const MTP_ROWS: u32 = 1;

/// What a component holds (`ContinuationPart`): the parts the inventory
/// names a state's components by, with the model's layer (attention or
/// recurrent) or the draft's. The 64-byte metadata block is the engine's
/// metadata component.
pub(crate) mod parts {
    /// The last logits, on the device while they are valid.
    pub const LOGITS: u32 = 1;
    pub const KEY: u32 = 2;
    pub const VALUE: u32 = 3;
    pub const CONVOLUTION: u32 = 4;
    pub const RECURRENT: u32 = 5;
    /// On the host: the frontier token, pending tokens and logits.
    pub const FRONTIER: u32 = 6;
    /// On the host: the draft's injected and pending rows, its controller
    /// and its lookup.
    pub const DRAFT_METADATA: u32 = 7;
    pub const DRAFT_KEY: u32 = 8;
    pub const DRAFT_VALUE: u32 = 9;
    /// On the host: the target features waiting for the draft.
    pub const DRAFT_FEATURES: u32 = 10;
    /// On the host: whether the MTP head is primed and its cache rows.
    pub const MTP_METADATA: u32 = 11;
    /// The newest committed target row, on the device once the head is
    /// primed (zeros before).
    pub const MTP_HIDDEN: u32 = 12;
    /// The head's FP32 K and V cache rows, head-major on the device: the
    /// state reads and writes them token-major on the host.
    pub const MTP_KEY: u32 = 13;
    pub const MTP_VALUE: u32 = 14;
}

/// Appends a word of the extension adapter's identity (a little-endian
/// `uint64_t`) as two of the inventory's.
fn identify(inventory: &mut Inventory, value: u64) {
    inventory.identify(value as u32).identify((value >> 32) as u32);
}

/// The inventory of a state (`ContinuationLayout` for the production policy:
/// FP16 KV rows and FP32 recurrent state, both layout version 1), with the
/// draft's components (DFlash2 or MTP), and the layout's part of the
/// compatibility identity as the extension's adapter appends it: the
/// payload version, the context, the policy, the target's geometry and the
/// draft's.
pub(crate) fn inventory(
    c: &ModelConfig,
    context: u32,
    dflash: Option<&DFlash>,
    mtp: Option<&Mtp>,
) -> Result<Inventory, String> {
    if context == 0 || context > c.context_length || c.full_attention_interval == 0 {
        return Err("invalid Qwen continuation geometry or policy".into());
    }
    let mut inventory = Inventory::new(context, 1);
    let vocab = c.vocab_size as usize * 4;
    inventory.engine_metadata(METADATA_BYTES);
    inventory.private(parts::LOGITS, 0, vocab);
    let kv_row = c.num_key_value_heads as usize * c.head_dim as usize * 2;
    let qkv =
        2 * c.ssm_group_count as usize * c.ssm_state_size as usize + c.ssm_inner_size as usize;
    let conv = qkv * c.ssm_conv_kernel as usize * 4;
    let recurrent =
        c.ssm_time_step_rank as usize * c.ssm_state_size as usize * c.ssm_value_size() as usize * 4;
    for layer in 0..c.num_layers {
        if (layer + 1) % c.full_attention_interval == 0 {
            inventory.append_rows(parts::KEY, layer, kv_row, ROWS_PER_CHUNK);
            inventory.append_rows(parts::VALUE, layer, kv_row, ROWS_PER_CHUNK);
        } else {
            inventory.private(parts::CONVOLUTION, layer, conv);
            inventory.private(parts::RECURRENT, layer, recurrent);
        }
    }
    inventory.private(parts::FRONTIER, 0, FRONTIER_METADATA_BYTES + vocab);
    identify(&mut inventory, COMPONENT_PAYLOAD_VERSION);
    identify(&mut inventory, u64::from(context));
    identify(&mut inventory, PRODUCTION_POLICY_FINGERPRINT);
    for value in [
        c.num_layers,
        c.hidden_size,
        c.num_attention_heads,
        c.num_key_value_heads,
        c.head_dim,
        c.vocab_size,
        c.full_attention_interval,
        c.ssm_conv_kernel,
        c.ssm_state_size,
        c.ssm_group_count,
        c.ssm_time_step_rank,
        c.ssm_inner_size,
    ] {
        identify(&mut inventory, u64::from(value));
    }
    if let Some(dflash) = dflash {
        if dflash.config.max_context != context {
            return Err("draft context differs from target context".into());
        }
        let d = &dflash.model.config;
        inventory.private(parts::DRAFT_METADATA, 0, METADATA_BYTES);
        let ring = context.min(d.sliding_window) as usize * d.kv_size() * 4;
        // The rings' rows past the injected ones are canonical zeros.
        for layer in 0..d.num_layers {
            inventory.private_pieces(parts::DRAFT_KEY, layer, ring);
            inventory.private_pieces(parts::DRAFT_VALUE, layer, ring);
        }
        inventory.private(
            parts::DRAFT_FEATURES,
            0,
            8 * d.target_layer_ids.len() * d.hidden_size as usize * 4,
        );
        // `--draft-tokens` as configured, before the draft's block clamp
        // (`QwenDFlashGpuDraftConfig::max_draft_tokens`).
        identify(&mut inventory, u64::from(dflash.max_draft_tokens));
        identify(&mut inventory, dflash.config.policy as u64);
        identify(&mut inventory, u64::from(d.sliding_window));
        identify(&mut inventory, u64::from(d.num_layers));
        for &layer in &d.target_layer_ids {
            identify(&mut inventory, u64::from(layer));
        }
    }
    if let Some(mtp) = mtp {
        if mtp.config.max_context != context {
            return Err("invalid Qwen MTP adapter configuration".into());
        }
        let m = mtp.model.config();
        // The FP32 cache planes are authoritative; rows are
        // token/head/channel.
        let row = m.num_key_value_heads as usize * m.head_dim as usize * 4;
        inventory.private(parts::MTP_METADATA, 0, METADATA_BYTES);
        inventory.private(parts::MTP_HIDDEN, 0, m.hidden_size as usize * 4);
        inventory.counted_append_planes(parts::MTP_KEY, 0, row, ROWS_PER_CHUNK, MTP_ROWS);
        inventory.counted_append_planes(parts::MTP_VALUE, 0, row, ROWS_PER_CHUNK, MTP_ROWS);
        identify(&mut inventory, MTP_IDENTITY_TAG);
        identify(&mut inventory, u64::from(mtp.config.max_draft_tokens));
        identify(&mut inventory, u64::from(mtp.config.prime_chunk));
        identify(&mut inventory, u64::from(m.num_key_value_heads));
        identify(&mut inventory, u64::from(m.head_dim));
        identify(&mut inventory, u64::from(m.hidden_size));
    }
    // The target's K/V rows stay at their device addresses
    // (`BorrowRowsView`); the MTP rows are copied on the host.
    inventory.lend_append_rows();
    // The runner's `component_cache_resources` override.
    inventory.reassignment_batch(16);
    Ok(inventory)
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[offset..offset + 4]);
    u32::from_le_bytes(word)
}

/// `Metadata`: version 1, position, logits valid, has next, next, image
/// bytes, then a 32-byte image identity; zeros to 64 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Metadata {
    pub(crate) version: u32,
    pub(crate) position: u32,
    pub(crate) logits_valid: u32,
    pub(crate) has_next: u32,
    pub(crate) next: u32,
    pub(crate) image_bytes: u32,
    pub(crate) image: [u8; 32],
}

impl Metadata {
    pub(crate) fn encode(&self) -> [u8; METADATA_BYTES] {
        let mut bytes = [0; METADATA_BYTES];
        for (i, value) in [
            self.version,
            self.position,
            self.logits_valid,
            self.has_next,
            self.next,
            self.image_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            put_u32(&mut bytes, i * 4, value);
        }
        bytes[24..56].copy_from_slice(&self.image);
        bytes
    }

    pub(crate) fn decode(bytes: &[u8]) -> Self {
        let mut image = [0; 32];
        image.copy_from_slice(&bytes[24..56]);
        Self {
            version: get_u32(bytes, 0),
            position: get_u32(bytes, 4),
            logits_valid: get_u32(bytes, 8),
            has_next: get_u32(bytes, 12),
            next: get_u32(bytes, 16),
            image_bytes: get_u32(bytes, 20),
            image,
        }
    }
}

/// `DraftMetadata` v2: version, injected rows, pending rows, primed, the
/// controller's mean (f32 bits) and last full width, then the prompt
/// lookup's resume point and request start; zeros to 64 bytes.
pub(crate) fn encode_draft_metadata(state: &DraftComponentState) -> [u8; METADATA_BYTES] {
    let mut bytes = [0; METADATA_BYTES];
    put_u32(&mut bytes, 0, 2);
    put_u32(&mut bytes, 4, state.injected);
    put_u32(&mut bytes, 8, state.pending_rows);
    put_u32(&mut bytes, 12, u32::from(state.primed));
    put_u32(&mut bytes, 16, state.controller.0.to_bits());
    put_u32(&mut bytes, 20, state.controller.1);
    put_u32(&mut bytes, 24, state.lookup.resume);
    put_u32(&mut bytes, 28, state.lookup.request_start);
    bytes
}

/// The draft metadata's version and fields; version 1 has no lookup state.
pub(crate) fn decode_draft_metadata(bytes: &[u8]) -> (u32, u32, DraftComponentState) {
    let version = get_u32(bytes, 0);
    let lookup = if version == 1 {
        LookupState::default()
    } else {
        LookupState { resume: get_u32(bytes, 24), request_start: get_u32(bytes, 28) }
    };
    (
        version,
        get_u32(bytes, 12),
        DraftComponentState {
            injected: get_u32(bytes, 4),
            pending_rows: get_u32(bytes, 8),
            primed: get_u32(bytes, 12) != 0,
            controller: (f32::from_bits(get_u32(bytes, 16)), get_u32(bytes, 20)),
            lookup,
        },
    )
}

/// `MtpMetadata`: version 1, primed, cache rows; zeros to 64 bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MtpMetadata {
    pub(crate) version: u32,
    pub(crate) primed: u32,
    pub(crate) rows: u32,
}

impl MtpMetadata {
    pub(crate) fn encode(&self) -> [u8; METADATA_BYTES] {
        let mut bytes = [0; METADATA_BYTES];
        put_u32(&mut bytes, 0, self.version);
        put_u32(&mut bytes, 4, self.primed);
        put_u32(&mut bytes, 8, self.rows);
        bytes
    }

    pub(crate) fn decode(bytes: &[u8]) -> Self {
        Self { version: get_u32(bytes, 0), primed: get_u32(bytes, 4), rows: get_u32(bytes, 8) }
    }
}

/// The frontier of a state at a checkpoint (`ContinuationFrontier`).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Frontier {
    pub(crate) token: Option<u32>,
    pub(crate) published: bool,
    pub(crate) pending: Vec<u32>,
    pub(crate) logits: Vec<f32>,
}

/// `FrontierMetadata` (version, has token, token, published, logits count,
/// pending count, two reserved words, nine pending tokens) padded to 96
/// bytes, then the logits.
pub(crate) fn encode_frontier(frontier: &Frontier, total: usize) -> Result<Vec<u8>, String> {
    if frontier.pending.len() > PENDING_TOKENS
        || FRONTIER_METADATA_BYTES + frontier.logits.len() * 4 > total
    {
        return Err("Qwen frontier exceeds component capacity".into());
    }
    let mut bytes = vec![0; total];
    put_u32(&mut bytes, 0, 1);
    put_u32(&mut bytes, 4, u32::from(frontier.token.is_some()));
    put_u32(&mut bytes, 8, frontier.token.unwrap_or(0));
    put_u32(&mut bytes, 12, u32::from(frontier.published));
    put_u32(&mut bytes, 16, frontier.logits.len() as u32);
    put_u32(&mut bytes, 20, frontier.pending.len() as u32);
    for (i, &token) in frontier.pending.iter().enumerate() {
        put_u32(&mut bytes, 32 + 4 * i, token);
    }
    for (i, &value) in frontier.logits.iter().enumerate() {
        let at = FRONTIER_METADATA_BYTES + 4 * i;
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

/// Decodes and checks a frontier component against the vocabulary.
pub(crate) fn decode_frontier(bytes: &[u8], vocab: u32) -> Option<Frontier> {
    let (version, has_token, token, published, logits, pending) = (
        get_u32(bytes, 0),
        get_u32(bytes, 4),
        get_u32(bytes, 8),
        get_u32(bytes, 12),
        get_u32(bytes, 16),
        get_u32(bytes, 20),
    );
    if version != 1
        || has_token > 1
        || published > 1
        || pending as usize > PENDING_TOKENS
        || (logits != 0 && logits != vocab)
        || (has_token != 0 && token >= vocab)
        || FRONTIER_METADATA_BYTES + logits as usize * 4 > bytes.len()
    {
        return None;
    }
    let pending: Vec<u32> = (0..pending as usize).map(|i| get_u32(bytes, 32 + 4 * i)).collect();
    if pending.iter().any(|&t| t >= vocab) {
        return None;
    }
    let logits = (0..logits as usize)
        .map(|i| f32::from_le_bytes(bytes_at(bytes, FRONTIER_METADATA_BYTES + 4 * i)))
        .collect();
    Some(Frontier {
        token: (has_token != 0).then_some(token),
        published: published != 0,
        pending,
        logits,
    })
}

fn bytes_at(bytes: &[u8], at: usize) -> [u8; 4] {
    let mut word = [0; 4];
    word.copy_from_slice(&bytes[at..at + 4]);
    word
}
