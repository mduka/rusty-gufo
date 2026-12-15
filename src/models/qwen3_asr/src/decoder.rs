//! Text decoder: 28 Qwen3 layers over f32 KV caches, greedy decoding.
//! Launch order, kernel routes and rounding boundaries are those of
//! `hip/text_decoder_runtime.cpp` (Gufo v0.42.0, #1812).
//!
//! Slot 0 holds a cache of the full capacity; up to seven extra decode slots
//! grow theirs with their pieces and are freed when the worker idles. Every
//! piece is prefilled alone, because a prefill over several prompts changes
//! the GEMM shapes and with them the rounding. A lone slot-0 decode step
//! reads its token and position from the device and replays one captured
//! graph per context bucket; several slots step together in batched launches
//! that give every slot the bits of a lone step.

use std::collections::HashMap;

use gufo_hip::{
    Bf16, DeviceBuffer, DeviceCopy, DeviceIndexPair, DeviceIndices, DeviceSlice, DeviceSliceMut,
    GraphCache, IndexSpec, Launch, LaunchError, PinnedBuffer, Stream,
};
use gufo_qwen3_asr_kernels as k;

use crate::config::TextConfig;
use crate::gemm::Projector;
use crate::prompt::{AUDIO_PAD, ENDOFTEXT, IM_END};
use crate::weights::DecoderWeights;

/// Largest `LaunchTextDecodeGemv` batch: q/k/v in one dispatch.
const ARGMAX_SCRATCH: usize = 2048;

/// Decode slots stepped together (`kMaxBatchSlots`, `kTextMaxBatchSlots`).
pub const MAX_BATCH_SLOTS: usize = 8;

/// Positions whose scores fit the shared memory of the graph's attention
/// (`kMaxGraphSharedTokens`).
const MAX_GRAPH_SHARED_TOKENS: usize = 15_360;

/// The context buckets of the slot-0 decode graphs, each capped by the
/// capacity.
const GRAPH_BUCKETS: [usize; 9] = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 15_360];

/// The smallest cache of an extra slot, and the room a prefill leaves for
/// generated tokens before the cache grows (`kMinExtraSlotCapacity`,
/// `kInitialExtraSlotHeadroom`).
const MIN_EXTRA_SLOT_CAPACITY: usize = 128;
const INITIAL_EXTRA_SLOT_HEADROOM: usize = 32;

fn launch(error: LaunchError) -> String {
    format!("Qwen3-ASR text decoder: {error}")
}

/// Buffers live as long as the model: exactly sized, outside the pool.
fn alloc<T: DeviceCopy>(stream: &Stream, len: usize) -> Result<DeviceBuffer<T>, String> {
    stream.alloc_persistent(len).map_err(|e| format!("Qwen3-ASR text buffer: {e}"))
}

pub fn is_stop_token(token: u32) -> bool {
    token == ENDOFTEXT || token == IM_END
}

/// `NextPow2Capacity`: the doubling of the smallest extra-slot capacity
/// that holds `needed`, at most `limit`.
fn next_pow2_capacity(needed: usize, limit: usize) -> usize {
    let mut capacity = MIN_EXTRA_SLOT_CAPACITY;
    while capacity < needed && capacity < limit {
        if capacity > limit / 2 {
            return limit;
        }
        capacity *= 2;
    }
    capacity.min(limit)
}

/// `SelectGraphBucket`: the shared capacity of the graph that decodes a
/// sequence of `sequence` positions; `None` when no graph covers it.
fn select_graph_bucket(sequence: usize, maximum_tokens: usize) -> Option<usize> {
    let cap = maximum_tokens.min(MAX_GRAPH_SHARED_TOKENS);
    if sequence == 0 || sequence > cap {
        return None;
    }
    let bucket = GRAPH_BUCKETS.iter().find(|&&bucket| sequence <= bucket);
    Some(bucket.map_or(cap, |&bucket| bucket.min(cap)))
}

/// One projection of a fused batch: weights `[rows, columns]` into `output`.
struct Projection<'a> {
    weights: DeviceSlice<'a, Bf16>,
    output: DeviceSliceMut<'a, f32>,
    rows: usize,
}

/// The KV cache of an extra slot (`ExtraSlotCache`).
struct ExtraSlot {
    capacity: usize,
    key_cache: DeviceBuffer<f32>,
    value_cache: DeviceBuffer<f32>,
}

/// The slot-0 decode graphs: one per context bucket, each reading the token
/// and the position from its own index pair.
struct DecodeGraphs {
    graphs: GraphCache<usize>,
    inputs: HashMap<usize, DeviceIndexPair>,
    host_input: PinnedBuffer<u32>,
    /// Every launch of the graph's step launches for this geometry and these
    /// weights, so a captured step never declines halfway.
    capture: bool,
}

/// What [`TextDecoder::prefill_and_verify`] verified (`PrefixVerifyResult`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixVerify {
    /// Leading draft tokens that greedy decoding of the new audio repeats.
    pub accepted: usize,
    /// The greedy token after them (may be a stop token).
    pub next_token: u32,
}

pub struct TextDecoder {
    config: TextConfig,
    capacity: usize,
    /// Positions in each slot's cache (`slot_cache_tokens`).
    slot_tokens: [usize; MAX_BATCH_SLOTS],
    /// Slots 1 to 7, while they hold a cache.
    extra: Vec<Option<ExtraSlot>>,
    projector: Projector,
    hidden: DeviceBuffer<f32>,
    q: DeviceBuffer<f32>,
    k: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    attention: DeviceBuffer<f32>,
    projection: DeviceBuffer<f32>,
    gate: DeviceBuffer<f32>,
    up: DeviceBuffer<f32>,
    feed_forward: DeviceBuffer<f32>,
    bf16_scratch: DeviceBuffer<Bf16>,
    gemv_input: DeviceBuffer<f32>,
    key_cache: DeviceBuffer<f32>,
    value_cache: DeviceBuffer<f32>,
    logits: DeviceBuffer<f32>,
    /// Logits of several rows, grown on demand and freed with the extra
    /// slots unless a live stream keeps them (`batched_logits`).
    batched_logits: Option<DeviceBuffer<f32>>,
    argmax_scratch: DeviceBuffer<f32>,
    token_ids: DeviceIndices,
    host_tokens: PinnedBuffer<u32>,
    selected: DeviceBuffer<u32>,
    /// The tokens a batched step selects, one per slot.
    batched_selected: DeviceBuffer<u32>,
    /// The tokens a verification selects, one per verified row.
    verify_tokens: Option<DeviceBuffer<u32>>,
    graphs: DecodeGraphs,
}

/// Host copies of the decoder's prefill parity boundaries.
#[derive(Default)]
pub struct DecoderTrace {
    /// After layer 0, `[prompt, 2048]`.
    pub layer0: Vec<f32>,
    /// BF16-rounded logits of the last prompt position.
    pub logits: Vec<f32>,
}

/// Whether the BF16 decode GEMV takes `weights` with `columns` inputs: an
/// eight-element column multiple, an activation vector that fits its
/// shared memory and a 16-byte aligned base.
fn gemv_takes(weights: DeviceSlice<'_, Bf16>, columns: usize) -> bool {
    columns.is_multiple_of(8)
        && columns / 8 * 16 <= 64 * 1024
        && weights.address().is_multiple_of(16)
}

/// Whether every launch of the slot-0 decode graph launches for this
/// geometry and these weights (where `GetOrCaptureDecodeGraph` succeeds).
fn graph_capturable(config: &TextConfig, w: &DecoderWeights) -> bool {
    let hidden = config.hidden_size as usize;
    let q_rows = (config.num_attention_heads * config.head_dim) as usize;
    let ffn = config.intermediate_size as usize;
    let (heads, kv_heads, head_dim) =
        (config.num_attention_heads, config.num_key_value_heads, config.head_dim);
    head_dim > 0
        && head_dim <= 128
        && head_dim.is_multiple_of(4)
        && kv_heads > 0
        && heads.is_multiple_of(kv_heads)
        && gemv_takes(w.lm_head.view(), hidden)
        && w.layers.iter().all(|layer| {
            gemv_takes(layer.q.view(), hidden)
                && gemv_takes(layer.k.view(), hidden)
                && gemv_takes(layer.v.view(), hidden)
                && gemv_takes(layer.o.view(), q_rows)
                && gemv_takes(layer.gate.view(), hidden)
                && gemv_takes(layer.up.view(), hidden)
                && gemv_takes(layer.down.view(), ffn)
        })
}

impl TextDecoder {
    pub fn new(
        stream: &Stream,
        config: &TextConfig,
        weights: &DecoderWeights,
        capacity: usize,
    ) -> Result<Self, String> {
        if capacity == 0 {
            return Err("Qwen3-ASR maximum text token count must be positive".into());
        }
        let hidden = config.hidden_size as usize;
        let ffn = config.intermediate_size as usize;
        let q_width = (config.num_attention_heads * config.head_dim) as usize;
        let kv_width = (config.num_key_value_heads * config.head_dim) as usize;
        let cache = config.num_hidden_layers as usize * kv_width * capacity;
        let pinned =
            |len| PinnedBuffer::zeroed(len).map_err(|e| format!("Qwen3-ASR pinned staging: {e}"));
        Ok(Self {
            config: config.clone(),
            capacity,
            slot_tokens: [0; MAX_BATCH_SLOTS],
            extra: (1..MAX_BATCH_SLOTS).map(|_| None).collect(),
            projector: Projector::new(stream)?,
            hidden: alloc(stream, capacity * hidden)?,
            q: alloc(stream, capacity * q_width)?,
            k: alloc(stream, capacity * kv_width)?,
            v: alloc(stream, capacity * kv_width)?,
            attention: alloc(stream, capacity * hidden)?,
            projection: alloc(stream, capacity * hidden)?,
            gate: alloc(stream, capacity * ffn)?,
            up: alloc(stream, capacity * ffn)?,
            feed_forward: alloc(stream, capacity * hidden)?,
            bf16_scratch: alloc(stream, capacity * hidden.max(ffn))?,
            gemv_input: alloc(stream, hidden.max(ffn))?,
            key_cache: alloc(stream, cache)?,
            value_cache: alloc(stream, cache)?,
            logits: alloc(stream, config.vocab_size as usize)?,
            batched_logits: None,
            argmax_scratch: alloc(stream, ARGMAX_SCRATCH)?,
            token_ids: stream
                .zeroed_indices(alloc(stream, capacity)?, config.vocab_size)
                .map_err(|e| format!("Qwen3-ASR text buffer: {e}"))?,
            host_tokens: pinned(MAX_BATCH_SLOTS)?,
            selected: alloc(stream, 1)?,
            batched_selected: alloc(stream, MAX_BATCH_SLOTS)?,
            verify_tokens: None,
            graphs: DecodeGraphs {
                graphs: GraphCache::new(),
                inputs: HashMap::new(),
                host_input: pinned(2)?,
                capture: graph_capturable(config, weights),
            },
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn vocab_size(&self) -> u32 {
        self.config.vocab_size
    }

    /// The capacity of `slot`'s cache: the full capacity for slot 0, what an
    /// extra slot has grown to (zero while it holds none).
    fn slot_capacity(&self, slot: usize) -> usize {
        if slot == 0 {
            return self.capacity;
        }
        self.extra[slot - 1].as_ref().map_or(0, |extra| extra.capacity)
    }

    fn slot_cache_elements(&self, capacity: usize) -> usize {
        let c = &self.config;
        (c.num_hidden_layers * c.num_key_value_heads * c.head_dim) as usize * capacity
    }

    /// Projections sharing one BF16 activation matrix. Batch one runs them
    /// as a single fused GEMV dispatch, falling back to one GEMV per tensor;
    /// prefill issues one GEMM per tensor.
    fn project_fused(
        projector: &mut Projector,
        gemv_input: &mut DeviceBuffer<f32>,
        stream: &Stream,
        mut projections: Vec<Projection<'_>>,
        input: DeviceSlice<'_, Bf16>,
        batch: usize,
        columns: usize,
    ) -> Result<(), String> {
        if batch == 1 && projections.len() <= 3 {
            let rows: Option<Vec<u32>> =
                projections.iter().map(|p| u32::try_from(p.rows).ok()).collect();
            if let Some(rows) = rows {
                let mut it = projections.iter_mut();
                let first = it.next().ok_or("empty projection batch")?;
                let (second, third) = (it.next(), it.next());
                let launched = k::decode_gemv(
                    stream,
                    first.weights,
                    first.output.reborrow(),
                    rows[0],
                    second.as_ref().map(|p| p.weights),
                    second.map(|p| p.output.reborrow()),
                    rows.get(1).copied().unwrap_or(0),
                    third.as_ref().map(|p| p.weights),
                    third.map(|p| p.output.reborrow()),
                    rows.get(2).copied().unwrap_or(0),
                    input.range(0..columns),
                    columns,
                )
                .map_err(launch)?;
                if launched == Launch::Launched {
                    return Ok(());
                }
            }
        }
        for p in projections {
            if batch == 1 {
                // Fallback for a geometry the fused kernel declines.
                k::bf16_to_f32(stream, input, gemv_input.as_mut_slice(), columns)
                    .map_err(launch)?;
                k::row_gemv(stream, p.weights, gemv_input.as_slice(), p.output, p.rows, columns)
                    .map_err(launch)?;
                continue;
            }
            projector
                .project(
                    stream,
                    p.weights,
                    input.range(0..batch * columns),
                    p.output,
                    batch,
                    p.rows,
                    columns,
                )
                .map_err(launch)?;
        }
        Ok(())
    }

    /// `GemmFusedBatchedDecode`: the projections of `batch` decode rows (1 to
    /// 8) as one batched GEMV, whose every row has the bits of a batch-one
    /// GEMV, else as [`Self::project_fused`].
    fn project_batched(
        projector: &mut Projector,
        gemv_input: &mut DeviceBuffer<f32>,
        stream: &Stream,
        mut projections: Vec<Projection<'_>>,
        input: DeviceSlice<'_, Bf16>,
        batch: usize,
        columns: usize,
    ) -> Result<(), String> {
        if (1..=MAX_BATCH_SLOTS).contains(&batch) && projections.len() <= 3 {
            let rows: Option<Vec<u32>> =
                projections.iter().map(|p| u32::try_from(p.rows).ok()).collect();
            if let Some(rows) = rows {
                let mut it = projections.iter_mut();
                let first = it.next().ok_or("empty projection batch")?;
                let (second, third) = (it.next(), it.next());
                let launched = k::decode_gemv_batched(
                    stream,
                    first.weights,
                    first.output.reborrow(),
                    rows[0],
                    second.as_ref().map(|p| p.weights),
                    second.map(|p| p.output.reborrow()),
                    rows.get(1).copied().unwrap_or(0),
                    third.as_ref().map(|p| p.weights),
                    third.map(|p| p.output.reborrow()),
                    rows.get(2).copied().unwrap_or(0),
                    input.range(0..batch * columns),
                    batch,
                    columns,
                )
                .map_err(launch)?;
                if launched == Launch::Launched {
                    return Ok(());
                }
            }
        }
        Self::project_fused(projector, gemv_input, stream, projections, input, batch, columns)
    }

    /// `PreparePrompt`: embeds the prompt and replaces the audio-pad rows
    /// with `audio` (f32 `[audio_tokens, hidden]`, e.g. the encoder output).
    fn prepare_prompt(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        prompt: &[u32],
        audio: DeviceSlice<'_, f32>,
        audio_tokens: usize,
    ) -> Result<(), String> {
        let hidden = self.config.hidden_size as usize;
        if prompt.is_empty()
            || prompt.len() > self.capacity
            || audio_tokens == 0
            || audio.len() != audio_tokens * hidden
        {
            return Err("Qwen3-ASR text prompt shape is invalid".into());
        }
        let mut audio_offset = prompt.len();
        let mut found = 0usize;
        for (index, &token) in prompt.iter().enumerate() {
            if token >= self.config.vocab_size {
                return Err("Qwen3-ASR prompt token is out of range".into());
            }
            if token == AUDIO_PAD {
                if found == 0 {
                    audio_offset = index;
                } else if index != audio_offset + found {
                    return Err("Qwen3-ASR audio prompt tokens must be contiguous".into());
                }
                found += 1;
            }
        }
        if found != audio_tokens {
            return Err("Qwen3-ASR prompt/audio embedding count differs".into());
        }
        stream
            .upload_indices(prompt, &mut self.token_ids)
            .map_err(|e| format!("Qwen3-ASR prompt ids: {e}"))?;
        k::embedding_lookup(
            stream,
            w.embedding.view(),
            self.token_ids.view(),
            self.hidden.as_mut_slice(),
            prompt.len(),
            hidden,
            self.config.vocab_size as usize,
        )
        .map_err(launch)?;
        let rows = audio_offset * hidden..(audio_offset + audio_tokens) * hidden;
        stream
            .copy(audio, self.hidden.slice_mut(rows.clone()))
            .map_err(|e| format!("Qwen3-ASR audio embeddings: {e}"))?;
        k::round_bf16(stream, self.hidden.slice_mut(rows), audio.len()).map_err(launch)?;
        Ok(())
    }

    /// Embeds the prompt, replaces the audio-pad rows with `audio` (f32
    /// `[audio_tokens, hidden]`, e.g. the encoder output), fills slot 0's KV
    /// cache and leaves the last position's logits for
    /// [`Self::select_token`].
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        prompt: &[u32],
        audio: DeviceSlice<'_, f32>,
        audio_tokens: usize,
        cancelled: &dyn Fn() -> Result<(), String>,
        trace: Option<&mut DecoderTrace>,
    ) -> Result<(), String> {
        self.prepare_prompt(stream, w, prompt, audio, audio_tokens)?;
        let mut trace = trace;
        self.run_layers(
            stream,
            w,
            0,
            prompt.len(),
            0,
            cancelled,
            trace.as_deref_mut().map(|t| &mut t.layer0),
        )?;
        self.project_row(stream, w, prompt.len() - 1)?;
        self.slot_tokens[0] = prompt.len();
        if let Some(trace) = trace {
            trace.logits = download(stream, self.logits.as_slice())?;
        }
        Ok(())
    }

    /// `EnsureSlotCapacity`: an extra slot's cache holds a prompt of
    /// `prompt_tokens` with headroom; what it held is not kept.
    fn ensure_slot_capacity(
        &mut self,
        stream: &Stream,
        slot: usize,
        prompt_tokens: usize,
    ) -> Result<(), String> {
        if slot >= MAX_BATCH_SLOTS {
            return Err("Qwen3-ASR decoder slot index out of range".into());
        }
        if prompt_tokens > self.capacity {
            return Err("Qwen3-ASR slot request exceeds KV capacity".into());
        }
        if slot == 0 {
            return Ok(());
        }
        let desired = self
            .capacity
            .min(MIN_EXTRA_SLOT_CAPACITY.max(prompt_tokens + INITIAL_EXTRA_SLOT_HEADROOM));
        let target = next_pow2_capacity(desired, self.capacity);
        if self.slot_capacity(slot) >= target {
            return Ok(());
        }
        let elements = self.slot_cache_elements(target);
        // The old cache is freed first; nothing of it is copied.
        self.extra[slot - 1] = None;
        self.extra[slot - 1] = Some(ExtraSlot {
            capacity: target,
            key_cache: alloc(stream, elements)?,
            value_cache: alloc(stream, elements)?,
        });
        Ok(())
    }

    /// `GrowSlotForDecode`: an extra slot's cache holds `required`
    /// positions, keeping the ones it has.
    fn grow_slot(&mut self, stream: &Stream, slot: usize, required: usize) -> Result<(), String> {
        if slot == 0 || slot >= MAX_BATCH_SLOTS || required > self.capacity {
            return Err("Qwen3-ASR generation exceeds KV capacity".into());
        }
        let old_capacity = self.slot_capacity(slot);
        if old_capacity == 0 {
            return Err("Qwen3-ASR decode slot was not prefilled".into());
        }
        if old_capacity >= required {
            return Ok(());
        }
        let mut capacity = old_capacity.max(MIN_EXTRA_SLOT_CAPACITY);
        while capacity < required && capacity < self.capacity {
            if capacity > self.capacity / 2 {
                capacity = self.capacity;
                break;
            }
            capacity *= 2;
        }
        let capacity = capacity.min(self.capacity);
        let rows = (self.config.num_hidden_layers * self.config.num_key_value_heads) as usize;
        let head_dim = self.config.head_dim as usize;
        let elements = self.slot_cache_elements(capacity);
        let mut key_cache = alloc(stream, elements)?;
        let mut value_cache = alloc(stream, elements)?;
        let used = self.slot_tokens[slot];
        let old = self.extra[slot - 1].as_ref().ok_or("Qwen3-ASR decode slot was not prefilled")?;
        if used != 0 {
            let (old_pitch, new_pitch) = (old_capacity * head_dim, capacity * head_dim);
            for (from, to) in
                [(&old.key_cache, &mut key_cache), (&old.value_cache, &mut value_cache)]
            {
                stream
                    .copy_2d(
                        from.as_slice(),
                        old_pitch,
                        to.as_mut_slice(),
                        new_pitch,
                        used * head_dim,
                        rows,
                    )
                    .map_err(|e| format!("hipMemcpy2DAsync grow Qwen3-ASR slot kv: {e}"))?;
            }
        }
        // Dropping the old cache waits for the device, the copies included.
        self.extra[slot - 1] = Some(ExtraSlot { capacity, key_cache, value_cache });
        Ok(())
    }

    /// `ReserveDecodeSlot`: grows `slot`'s cache, when needed, for its next
    /// decode token. A step would grow it too, but there a failed allocation
    /// fails every slot of the step; this fails only `slot`.
    pub fn reserve_decode_slot(&mut self, stream: &Stream, slot: usize) -> Result<(), String> {
        let position =
            *self.slot_tokens.get(slot).ok_or("Qwen3-ASR decoder slot index out of range")?;
        if slot != 0 && position < self.capacity && position >= self.slot_capacity(slot) {
            self.grow_slot(stream, slot, position + 1)?;
        }
        Ok(())
    }

    /// `ReleaseExtraSlots`: frees the extra slots' caches and, unless a live
    /// stream keeps them for its next pass, the batched logits, so an idle
    /// decoder holds what a lone slot does.
    pub fn release_extra_slots(&mut self, release_batched_logits: bool) {
        for slot in &mut self.extra {
            *slot = None;
        }
        self.slot_tokens[1..].fill(0);
        if release_batched_logits {
            self.batched_logits = None;
        }
    }

    /// The batched logits, of at least `rows` rows (`EnsureBatchedLogits`).
    fn ensure_batched_logits(&mut self, stream: &Stream, rows: usize) -> Result<(), String> {
        let vocab = self.config.vocab_size as usize;
        if self.batched_logits.as_ref().is_some_and(|logits| logits.len() >= rows * vocab) {
            return Ok(());
        }
        self.batched_logits = None;
        self.batched_logits = Some(alloc(stream, rows * vocab)?);
        Ok(())
    }

    /// `PrefillSlotDevice`: prefills `slot` and returns its first greedy
    /// token, `None` when a logit is not finite.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_slot(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        slot: usize,
        prompt: &[u32],
        audio: DeviceSlice<'_, f32>,
        audio_tokens: usize,
        cancelled: &dyn Fn() -> Result<(), String>,
    ) -> Result<Option<u32>, String> {
        self.ensure_slot_capacity(stream, slot, prompt.len())?;
        self.prepare_prompt(stream, w, prompt, audio, audio_tokens)?;
        self.run_layers(stream, w, slot, prompt.len(), 0, cancelled, None)?;
        self.project_row(stream, w, prompt.len() - 1)?;
        self.slot_tokens[slot] = prompt.len();
        self.select_token(stream)
    }

    /// `PrefillAndVerifyPrefixDevice`: prefills `slot` with the prompt and
    /// the leading valid `drafts` in one pass and verifies the drafts as
    /// greedy decoding chooses, in chunks of up to eight rows through the
    /// batched decode GEMV, so the head sums in greedy decode's order. The
    /// slot continues after the verified prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_verify(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        slot: usize,
        prompt: &[u32],
        audio: DeviceSlice<'_, f32>,
        audio_tokens: usize,
        drafts: &[u32],
        cancelled: &dyn Fn() -> Result<(), String>,
    ) -> Result<PrefixVerify, String> {
        let vocab = self.config.vocab_size;
        if prompt.is_empty() || prompt.len() > self.capacity {
            return Err("Qwen3-ASR text prompt shape is invalid".into());
        }
        let valid = drafts
            .iter()
            .take(self.capacity - prompt.len())
            .take_while(|&&token| token < vocab && token != AUDIO_PAD && !is_stop_token(token))
            .count();
        if valid == 0 {
            let first =
                self.prefill_slot(stream, w, slot, prompt, audio, audio_tokens, cancelled)?;
            let next_token = first.ok_or("Qwen3-ASR decoder produced non-finite prefill logits")?;
            return Ok(PrefixVerify { accepted: 0, next_token });
        }
        let total = prompt.len() + valid;
        self.ensure_slot_capacity(stream, slot, total)?;
        let combined: Vec<u32> = prompt.iter().chain(&drafts[..valid]).copied().collect();
        self.prepare_prompt(stream, w, &combined, audio, audio_tokens)?;
        self.run_layers(stream, w, slot, total, 0, cancelled, None)?;

        let verify_count = valid + 1;
        if verify_count.min(MAX_BATCH_SLOTS) > 1 {
            self.ensure_batched_logits(stream, verify_count.min(MAX_BATCH_SLOTS))?;
        }
        if self.verify_tokens.as_ref().is_none_or(|tokens| tokens.len() < verify_count) {
            self.verify_tokens = None;
            self.verify_tokens = Some(alloc(stream, verify_count)?);
        }
        let hidden = self.config.hidden_size as usize;
        let vocab_rows = vocab as usize;
        for offset in (0..verify_count).step_by(MAX_BATCH_SLOTS) {
            cancelled()?;
            let chunk = MAX_BATCH_SLOTS.min(verify_count - offset);
            let row = prompt.len() - 1 + offset;
            let Self {
                projector,
                gemv_input,
                bf16_scratch,
                logits,
                batched_logits,
                argmax_scratch,
                verify_tokens,
                ..
            } = self;
            let output = match batched_logits {
                Some(batched) if chunk > 1 => batched,
                _ => logits,
            };
            Self::project_batched(
                projector,
                gemv_input,
                stream,
                vec![Projection {
                    weights: w.lm_head.view(),
                    output: output.as_mut_slice(),
                    rows: vocab_rows,
                }],
                bf16_scratch.slice(row * hidden..(row + chunk) * hidden),
                chunk,
                hidden,
            )?;
            k::round_bf16(stream, output.slice_mut(0..chunk * vocab_rows), chunk * vocab_rows)
                .map_err(launch)?;
            let verify_tokens = verify_tokens.as_mut().ok_or("Qwen3-ASR verify tokens")?;
            for index in 0..chunk {
                k::argmax(
                    stream,
                    output.slice(index * vocab_rows..(index + 1) * vocab_rows),
                    verify_tokens.slice_mut(offset + index..offset + index + 1),
                    vocab_rows,
                    Some(argmax_scratch.as_mut_slice()),
                )
                .map_err(launch)?;
            }
        }
        let mut predicted = vec![0u32; verify_count];
        let verify_tokens = self.verify_tokens.as_ref().ok_or("Qwen3-ASR verify tokens")?;
        stream
            .download(verify_tokens.slice(0..verify_count), &mut predicted)
            .map_err(|e| format!("Qwen3-ASR verified tokens: {e}"))?;
        let mut accepted = 0;
        while accepted < valid {
            let token = predicted[accepted];
            if token >= vocab {
                return Err("Qwen3-ASR decoder produced non-finite verify logits".into());
            }
            if token != drafts[accepted] || is_stop_token(token) {
                break;
            }
            accepted += 1;
        }
        let next_token = predicted[accepted];
        if next_token >= vocab {
            return Err("Qwen3-ASR decoder produced non-finite verify logits".into());
        }
        self.slot_tokens[slot] = prompt.len() + accepted;
        Ok(PrefixVerify { accepted, next_token })
    }

    /// `DecodeStepBatch`: advances each of `slots` (1 to 8, distinct) by one
    /// greedy token after `inputs` in one pass over the weights, and returns
    /// the next tokens; one not below the vocabulary marks a logit that is
    /// not finite. A lone slot 0 replays its decode graph.
    pub fn decode_step(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        slots: &[usize],
        inputs: &[u32],
    ) -> Result<Vec<u32>, String> {
        let batch = slots.len();
        if batch == 0 || batch > MAX_BATCH_SLOTS || batch > self.capacity || inputs.len() != batch {
            return Err("Qwen3-ASR batched decode shape is invalid".into());
        }
        if slots == [0] {
            let position = self.slot_tokens[0];
            if position >= self.capacity {
                return Err("Qwen3-ASR generation exceeds KV capacity".into());
            }
            let token = self.decode_slot0(stream, w, inputs[0], position)?;
            self.slot_tokens[0] = position + 1;
            return Ok(vec![token]);
        }

        let vocab_size = self.config.vocab_size;
        let mut seen = [false; MAX_BATCH_SLOTS];
        let mut positions = Vec::with_capacity(batch);
        let mut capacities = Vec::with_capacity(batch);
        let mut max_sequence = 0;
        for (&slot, &token) in slots.iter().zip(inputs) {
            if slot >= MAX_BATCH_SLOTS || seen[slot] {
                return Err("Qwen3-ASR decode slot out of range".into());
            }
            seen[slot] = true;
            if token >= vocab_size {
                return Err("Qwen3-ASR generated token is out of range".into());
            }
            let position = self.slot_tokens[slot];
            if position >= self.capacity {
                return Err("Qwen3-ASR generation exceeds KV capacity".into());
            }
            if slot != 0 && position >= self.slot_capacity(slot) {
                self.grow_slot(stream, slot, position + 1)?;
            }
            let capacity = self.slot_capacity(slot);
            if position >= capacity {
                return Err("Qwen3-ASR generation exceeds KV capacity".into());
            }
            let as_u32 = |value: usize| u32::try_from(value).map_err(|_| "position exceeds u32");
            positions.push(as_u32(position)?);
            capacities.push(as_u32(capacity)?);
            max_sequence = max_sequence.max(position + 1);
        }
        let max_sequence = u32::try_from(max_sequence).map_err(|_| "position exceeds u32")?;
        if batch > 1 {
            self.ensure_batched_logits(stream, batch)?;
        }

        let c = &self.config;
        let hidden = c.hidden_size as usize;
        let ffn = c.intermediate_size as usize;
        let (heads, kv_heads, head_dim) =
            (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let q_rows = (heads * head_dim) as usize;
        let kv_rows = (kv_heads * head_dim) as usize;
        let vocab = vocab_size as usize;
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let norm = |range: &std::ops::Range<usize>| w.norms.slice(range.clone());
        let Self {
            projector,
            gemv_input,
            hidden: hidden_rows,
            q,
            k: key,
            v: value,
            attention,
            projection,
            gate,
            up,
            feed_forward,
            bf16_scratch,
            key_cache,
            value_cache,
            extra,
            logits,
            batched_logits,
            argmax_scratch,
            token_ids,
            host_tokens,
            batched_selected,
            slot_tokens,
            ..
        } = self;
        // The caches of the stepped slots, in step order.
        let mut extra_slots: Vec<Option<&mut ExtraSlot>> =
            extra.iter_mut().map(Option::as_mut).collect();
        let mut slot0 = Some((key_cache, value_cache));
        let mut key_caches = Vec::with_capacity(batch);
        let mut value_caches = Vec::with_capacity(batch);
        for &slot in slots {
            let (keys, values) = if slot == 0 {
                let (keys, values) = slot0.take().ok_or("Qwen3-ASR decode slot repeats")?;
                (keys.as_mut_slice(), values.as_mut_slice())
            } else {
                let cache = extra_slots[slot - 1].take().ok_or("Qwen3-ASR decode slot repeats")?;
                (cache.key_cache.as_mut_slice(), cache.value_cache.as_mut_slice())
            };
            key_caches.push(keys);
            value_caches.push(values);
        }

        host_tokens
            .host_mut()
            .map_err(|e| format!("Qwen3-ASR batched tokens: {e}"))?
            .get_mut(..batch)
            .ok_or("Qwen3-ASR batched tokens")?
            .copy_from_slice(inputs);
        stream
            .upload_indices_async(host_tokens, batch, token_ids)
            .map_err(|e| format!("Qwen3-ASR batched tokens: {e}"))?;
        k::embedding_lookup(
            stream,
            w.embedding.view(),
            token_ids.view(),
            hidden_rows.as_mut_slice(),
            batch,
            hidden,
            vocab,
        )
        .map_err(launch)?;
        k::rms_norm(
            stream,
            hidden_rows.as_slice(),
            norm(&w.layers[0].input_norm),
            bf16_scratch.as_mut_slice(),
            batch,
            hidden,
            eps,
        )
        .map_err(launch)?;
        let slot_count = batch as u32;
        for (index, layer) in w.layers.iter().enumerate() {
            let layer_index = index as u32;
            Self::project_batched(
                projector,
                gemv_input,
                stream,
                vec![
                    Projection { weights: layer.q.view(), output: q.as_mut_slice(), rows: q_rows },
                    Projection {
                        weights: layer.k.view(),
                        output: key.as_mut_slice(),
                        rows: kv_rows,
                    },
                    Projection {
                        weights: layer.v.view(),
                        output: value.as_mut_slice(),
                        rows: kv_rows,
                    },
                ],
                bf16_scratch.as_slice(),
                batch,
                hidden,
            )?;
            let rope = k::qk_norm_rope_batched(
                stream,
                q.as_mut_slice(),
                key.as_mut_slice(),
                value.as_mut_slice(),
                norm(&layer.q_norm),
                norm(&layer.k_norm),
                heads,
                kv_heads,
                head_dim,
                theta,
                eps,
                &mut key_caches,
                &mut value_caches,
                &positions,
                &capacities,
                slot_count,
                layer_index,
            )
            .map_err(launch)?;
            if rope != Launch::Launched {
                return Err("Qwen3-ASR batched q/k normalization shape is unsupported".into());
            }
            let keys: Vec<DeviceSlice<'_, f32>> =
                key_caches.iter().map(|cache| cache.as_const()).collect();
            let values: Vec<DeviceSlice<'_, f32>> =
                value_caches.iter().map(|cache| cache.as_const()).collect();
            let attended = k::attention_batched(
                stream,
                q.as_slice(),
                attention.as_mut_slice(),
                Some(bf16_scratch.as_mut_slice()),
                &keys,
                &values,
                &positions,
                &capacities,
                slot_count,
                layer_index,
                heads,
                kv_heads,
                head_dim,
                max_sequence,
            )
            .map_err(launch)?;
            if attended != Launch::Launched {
                // Each slot alone, as a lone decode step attends.
                for b in 0..batch {
                    let rows = b * q_rows..(b + 1) * q_rows;
                    let decoded = k::decode_attention(
                        stream,
                        q.slice(rows.clone()),
                        keys[b],
                        values[b],
                        attention.slice_mut(rows.clone()),
                        Some(bf16_scratch.slice_mut(rows.clone())),
                        layer_index,
                        positions[b],
                        capacities[b],
                        heads,
                        kv_heads,
                        head_dim,
                    )
                    .map_err(launch)?;
                    if decoded != Launch::Launched {
                        k::batched_attention(
                            stream,
                            q.slice(rows.clone()),
                            keys[b],
                            values[b],
                            attention.slice_mut(rows.clone()),
                            Some(bf16_scratch.slice_mut(rows)),
                            layer_index,
                            positions[b],
                            1,
                            capacities[b],
                            heads,
                            kv_heads,
                            head_dim,
                        )
                        .map_err(launch)?;
                    }
                }
            }
            Self::project_batched(
                projector,
                gemv_input,
                stream,
                vec![Projection {
                    weights: layer.o.view(),
                    output: projection.as_mut_slice(),
                    rows: hidden,
                }],
                bf16_scratch.as_slice(),
                batch,
                q_rows,
            )?;
            k::residual_add_rms_norm(
                stream,
                hidden_rows.as_mut_slice(),
                projection.as_slice(),
                norm(&layer.post_norm),
                bf16_scratch.as_mut_slice(),
                batch,
                hidden,
                eps,
            )
            .map_err(launch)?;
            Self::project_batched(
                projector,
                gemv_input,
                stream,
                vec![
                    Projection {
                        weights: layer.gate.view(),
                        output: gate.as_mut_slice(),
                        rows: ffn,
                    },
                    Projection { weights: layer.up.view(), output: up.as_mut_slice(), rows: ffn },
                ],
                bf16_scratch.as_slice(),
                batch,
                hidden,
            )?;
            k::swiglu(
                stream,
                gate.as_slice(),
                up.as_slice(),
                bf16_scratch.as_mut_slice(),
                batch * ffn,
            )
            .map_err(launch)?;
            Self::project_batched(
                projector,
                gemv_input,
                stream,
                vec![Projection {
                    weights: layer.down.view(),
                    output: feed_forward.as_mut_slice(),
                    rows: hidden,
                }],
                bf16_scratch.as_slice(),
                batch,
                ffn,
            )?;
            let next_norm = w.layers.get(index + 1).map_or(&w.final_norm, |next| &next.input_norm);
            k::residual_add_rms_norm(
                stream,
                hidden_rows.as_mut_slice(),
                feed_forward.as_slice(),
                norm(next_norm),
                bf16_scratch.as_mut_slice(),
                batch,
                hidden,
                eps,
            )
            .map_err(launch)?;
        }

        let output = match batched_logits {
            Some(batched) if batch > 1 => batched,
            _ => logits,
        };
        Self::project_batched(
            projector,
            gemv_input,
            stream,
            vec![Projection {
                weights: w.lm_head.view(),
                output: output.as_mut_slice(),
                rows: vocab,
            }],
            bf16_scratch.as_slice(),
            batch,
            hidden,
        )?;
        k::round_bf16(stream, output.slice_mut(0..batch * vocab), batch * vocab).map_err(launch)?;
        for b in 0..batch {
            k::argmax(
                stream,
                output.slice(b * vocab..(b + 1) * vocab),
                batched_selected.slice_mut(b..b + 1),
                vocab,
                Some(argmax_scratch.as_mut_slice()),
            )
            .map_err(launch)?;
        }
        let mut next = vec![0u32; batch];
        stream
            .download(batched_selected.slice(0..batch), &mut next)
            .map_err(|e| format!("Qwen3-ASR batched selected tokens: {e}"))?;
        for &slot in slots {
            slot_tokens[slot] += 1;
        }
        Ok(next)
    }

    /// `RunDecodeGraphSlot0`: one decode step of slot 0 at `position`, as
    /// its context bucket's graph when one covers it, else eagerly; returns
    /// the next token, not below the vocabulary for a non-finite logit.
    fn decode_slot0(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        token: u32,
        position: usize,
    ) -> Result<u32, String> {
        if token >= self.config.vocab_size {
            return Err("Qwen3-ASR generated token is out of range".into());
        }
        let bucket =
            select_graph_bucket(position + 1, self.capacity).filter(|_| self.graphs.capture);
        let Some(bucket) = bucket else {
            stream
                .upload_indices(&[token], &mut self.token_ids)
                .map_err(|e| format!("Qwen3-ASR generated token: {e}"))?;
            k::embedding_lookup(
                stream,
                w.embedding.view(),
                self.token_ids.view(),
                self.hidden.as_mut_slice(),
                1,
                self.config.hidden_size as usize,
                self.config.vocab_size as usize,
            )
            .map_err(launch)?;
            self.run_layers(stream, w, 0, 1, position, &|| Ok(()), None)?;
            self.project_row(stream, w, 0)?;
            return Ok(self.select_token(stream)?.unwrap_or(u32::MAX));
        };
        if !self.graphs.inputs.contains_key(&bucket) {
            let bound = u32::try_from(bucket).map_err(|_| "bucket exceeds u32")?;
            let pair = stream
                .zeroed_index_pair(
                    alloc(stream, 2)?,
                    1,
                    [IndexSpec::below(self.config.vocab_size), IndexSpec::below(bound)],
                )
                .map_err(|e| format!("Qwen3-ASR decode graph params: {e}"))?;
            self.graphs.inputs.insert(bucket, pair);
        }
        let position = u32::try_from(position).map_err(|_| "position exceeds u32")?;
        let graphs = &mut self.graphs;
        graphs
            .host_input
            .host_mut()
            .map_err(|e| format!("Qwen3-ASR decode graph params: {e}"))?
            .copy_from_slice(&[token, position]);
        let input = graphs.inputs.get_mut(&bucket).ok_or("Qwen3-ASR decode graph params")?;
        stream
            .upload_index_pair_async(&mut graphs.host_input, input)
            .map_err(|e| format!("hipMemcpyAsync Qwen3-ASR decode graph params: {e}"))?;
        let input = graphs.inputs.get(&bucket).ok_or("Qwen3-ASR decode graph params")?;
        let mut step = GraphStep {
            config: &self.config,
            capacity: self.capacity,
            shared_capacity: bucket,
            hidden: &mut self.hidden,
            q: &mut self.q,
            k: &mut self.k,
            v: &mut self.v,
            attention: &mut self.attention,
            projection: &mut self.projection,
            gate: &mut self.gate,
            up: &mut self.up,
            feed_forward: &mut self.feed_forward,
            bf16_scratch: &mut self.bf16_scratch,
            key_cache: &mut self.key_cache,
            value_cache: &mut self.value_cache,
            logits: &mut self.logits,
            argmax_scratch: &mut self.argmax_scratch,
            selected: &mut self.selected,
        };
        graphs
            .graphs
            .run(stream, bucket, |stream| step.run(stream, w, input))
            .map_err(|e| format!("hipGraphLaunch Qwen3-ASR decode: {e}"))?;
        let mut selected = [0u32];
        stream
            .download(self.selected.as_slice(), &mut selected)
            .map_err(|e| format!("Qwen3-ASR selected token: {e}"))?;
        Ok(selected[0])
    }

    /// The BF16-rounded logits of BF16 scratch row `row`.
    fn project_row(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        row: usize,
    ) -> Result<(), String> {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        Self::project_fused(
            &mut self.projector,
            &mut self.gemv_input,
            stream,
            vec![Projection {
                weights: w.lm_head.view(),
                output: self.logits.as_mut_slice(),
                rows: vocab,
            }],
            self.bf16_scratch.slice(row * hidden..(row + 1) * hidden),
            1,
            hidden,
        )?;
        k::round_bf16(stream, self.logits.as_mut_slice(), vocab).map_err(launch)
    }

    /// Greedy token of the last logits; `None` when a logit is not finite.
    pub fn select_token(&mut self, stream: &Stream) -> Result<Option<u32>, String> {
        let vocab = self.config.vocab_size as usize;
        k::argmax(
            stream,
            self.logits.as_slice(),
            self.selected.as_mut_slice(),
            vocab,
            Some(self.argmax_scratch.as_mut_slice()),
        )
        .map_err(launch)?;
        let mut token = [0u32];
        stream
            .download(self.selected.as_slice(), &mut token)
            .map_err(|e| format!("Qwen3-ASR selected token: {e}"))?;
        Ok((token[0] < self.config.vocab_size).then_some(token[0]))
    }

    /// `RunTransformerLayersSlot`: the layers over `tokens` rows of `hidden`
    /// at `start` in `slot`'s cache; the final norm's BF16 rows stay in the
    /// scratch for the head.
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        slot: usize,
        tokens: usize,
        start: usize,
        cancelled: &dyn Fn() -> Result<(), String>,
        mut trace: Option<&mut Vec<f32>>,
    ) -> Result<(), String> {
        let slot_capacity = self.slot_capacity(slot);
        if tokens == 0 || tokens > self.capacity || start + tokens > slot_capacity {
            return Err("Qwen3-ASR text step exceeds KV capacity".into());
        }
        let c = &self.config;
        let hidden = c.hidden_size as usize;
        let ffn = c.intermediate_size as usize;
        let (heads, kv_heads, head_dim) =
            (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let q_rows = (heads * head_dim) as usize;
        let kv_rows = (kv_heads * head_dim) as usize;
        let capacity = u32::try_from(slot_capacity).map_err(|_| "capacity exceeds u32")?;
        let start_position = u32::try_from(start).map_err(|_| "position exceeds u32")?;
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let norm = |range: &std::ops::Range<usize>| w.norms.slice(range.clone());
        let Self {
            projector,
            gemv_input,
            hidden: hidden_rows,
            q,
            k: key,
            v: value,
            attention,
            projection,
            gate,
            up,
            feed_forward,
            bf16_scratch,
            key_cache,
            value_cache,
            extra,
            ..
        } = self;
        let (key_cache, value_cache) = if slot == 0 {
            (key_cache, value_cache)
        } else {
            let cache =
                extra[slot - 1].as_mut().ok_or("Qwen3-ASR decode slot was not prefilled")?;
            (&mut cache.key_cache, &mut cache.value_cache)
        };

        k::rms_norm(
            stream,
            hidden_rows.as_slice(),
            norm(&w.layers[0].input_norm),
            bf16_scratch.as_mut_slice(),
            tokens,
            hidden,
            eps,
        )
        .map_err(launch)?;
        for (index, layer) in w.layers.iter().enumerate() {
            cancelled()?;
            let layer_index = index as u32;
            Self::project_fused(
                projector,
                gemv_input,
                stream,
                vec![
                    Projection { weights: layer.q.view(), output: q.as_mut_slice(), rows: q_rows },
                    Projection {
                        weights: layer.k.view(),
                        output: key.as_mut_slice(),
                        rows: kv_rows,
                    },
                    Projection {
                        weights: layer.v.view(),
                        output: value.as_mut_slice(),
                        rows: kv_rows,
                    },
                ],
                bf16_scratch.as_slice(),
                tokens,
                hidden,
            )?;
            let rope = k::qk_norm_rope(
                stream,
                q.as_mut_slice(),
                key.as_mut_slice(),
                value.as_mut_slice(),
                norm(&layer.q_norm),
                norm(&layer.k_norm),
                tokens,
                heads,
                kv_heads,
                head_dim,
                start_position,
                theta,
                eps,
                Some(key_cache.as_mut_slice()),
                Some(value_cache.as_mut_slice()),
                layer_index,
                capacity,
            )
            .map_err(launch)?;
            if rope != Launch::Launched {
                return Err("Qwen3-ASR text q/k normalization shape is unsupported".into());
            }
            let decoded = tokens == 1
                && k::decode_attention(
                    stream,
                    q.as_slice(),
                    key_cache.as_slice(),
                    value_cache.as_slice(),
                    attention.as_mut_slice(),
                    Some(bf16_scratch.as_mut_slice()),
                    layer_index,
                    start_position,
                    capacity,
                    heads,
                    kv_heads,
                    head_dim,
                )
                .map_err(launch)?
                    == Launch::Launched;
            if !decoded {
                k::batched_attention(
                    stream,
                    q.as_slice(),
                    key_cache.as_slice(),
                    value_cache.as_slice(),
                    attention.as_mut_slice(),
                    Some(bf16_scratch.as_mut_slice()),
                    layer_index,
                    start_position,
                    tokens,
                    capacity,
                    heads,
                    kv_heads,
                    head_dim,
                )
                .map_err(launch)?;
            }
            Self::project_fused(
                projector,
                gemv_input,
                stream,
                vec![Projection {
                    weights: layer.o.view(),
                    output: projection.as_mut_slice(),
                    rows: hidden,
                }],
                bf16_scratch.as_slice(),
                tokens,
                q_rows,
            )?;
            k::residual_add_rms_norm(
                stream,
                hidden_rows.as_mut_slice(),
                projection.as_slice(),
                norm(&layer.post_norm),
                bf16_scratch.as_mut_slice(),
                tokens,
                hidden,
                eps,
            )
            .map_err(launch)?;
            Self::project_fused(
                projector,
                gemv_input,
                stream,
                vec![
                    Projection {
                        weights: layer.gate.view(),
                        output: gate.as_mut_slice(),
                        rows: ffn,
                    },
                    Projection { weights: layer.up.view(), output: up.as_mut_slice(), rows: ffn },
                ],
                bf16_scratch.as_slice(),
                tokens,
                hidden,
            )?;
            k::swiglu(
                stream,
                gate.as_slice(),
                up.as_slice(),
                bf16_scratch.as_mut_slice(),
                tokens * ffn,
            )
            .map_err(launch)?;
            Self::project_fused(
                projector,
                gemv_input,
                stream,
                vec![Projection {
                    weights: layer.down.view(),
                    output: feed_forward.as_mut_slice(),
                    rows: hidden,
                }],
                bf16_scratch.as_slice(),
                tokens,
                ffn,
            )?;
            let next_norm = w.layers.get(index + 1).map_or(&w.final_norm, |next| &next.input_norm);
            k::residual_add_rms_norm(
                stream,
                hidden_rows.as_mut_slice(),
                feed_forward.as_slice(),
                norm(next_norm),
                bf16_scratch.as_mut_slice(),
                tokens,
                hidden,
                eps,
            )
            .map_err(launch)?;
            if index == 0
                && let Some(trace) = trace.as_deref_mut()
            {
                *trace = download(stream, hidden_rows.slice(0..tokens * hidden))?;
            }
        }
        Ok(())
    }
}

/// The buffers one slot-0 decode step writes, and its launches
/// (`GetOrCaptureDecodeGraph`).
struct GraphStep<'a> {
    config: &'a TextConfig,
    capacity: usize,
    shared_capacity: usize,
    hidden: &'a mut DeviceBuffer<f32>,
    q: &'a mut DeviceBuffer<f32>,
    k: &'a mut DeviceBuffer<f32>,
    v: &'a mut DeviceBuffer<f32>,
    attention: &'a mut DeviceBuffer<f32>,
    projection: &'a mut DeviceBuffer<f32>,
    gate: &'a mut DeviceBuffer<f32>,
    up: &'a mut DeviceBuffer<f32>,
    feed_forward: &'a mut DeviceBuffer<f32>,
    bf16_scratch: &'a mut DeviceBuffer<Bf16>,
    key_cache: &'a mut DeviceBuffer<f32>,
    value_cache: &'a mut DeviceBuffer<f32>,
    logits: &'a mut DeviceBuffer<f32>,
    argmax_scratch: &'a mut DeviceBuffer<f32>,
    selected: &'a mut DeviceBuffer<u32>,
}

/// One decode GEMV of the graph over up to three tensors, which must launch:
/// the graph runs only where every one does ([`graph_capturable`]).
fn graph_gemv(
    stream: &Stream,
    projections: Vec<(DeviceSlice<'_, Bf16>, DeviceSliceMut<'_, f32>, u32)>,
    input: DeviceSlice<'_, Bf16>,
    columns: usize,
) -> Result<(), LaunchError> {
    let declined = LaunchError::InvalidArgument {
        param: "weights0",
        reason: "the decode graph's GEMV declined",
    };
    let mut it = projections.into_iter();
    let (w0, o0, r0) = it.next().ok_or(declined.clone())?;
    let (w1, o1, r1) = split_projection(it.next());
    let (w2, o2, r2) = split_projection(it.next());
    let launched = k::decode_gemv(
        stream,
        w0,
        o0,
        r0,
        w1,
        o1,
        r1,
        w2,
        o2,
        r2,
        input.range(0..columns),
        columns,
    )?;
    if launched == Launch::Launched { Ok(()) } else { Err(declined) }
}

/// A projection's weights and output as the GEMV's optional arguments.
#[allow(clippy::type_complexity)]
fn split_projection<'a>(
    projection: Option<(DeviceSlice<'a, Bf16>, DeviceSliceMut<'a, f32>, u32)>,
) -> (Option<DeviceSlice<'a, Bf16>>, Option<DeviceSliceMut<'a, f32>>, u32) {
    match projection {
        Some((weights, output, rows)) => (Some(weights), Some(output), rows),
        None => (None, None, 0),
    }
}

impl GraphStep<'_> {
    /// One decode step reading its token and position from `input`, through
    /// the argmax into `selected`.
    fn run(
        &mut self,
        stream: &Stream,
        w: &DecoderWeights,
        input: &DeviceIndexPair,
    ) -> Result<(), LaunchError> {
        let c = self.config;
        let hidden = c.hidden_size as usize;
        let ffn = c.intermediate_size as usize;
        let vocab = c.vocab_size as usize;
        let (heads, kv_heads, head_dim) =
            (c.num_attention_heads, c.num_key_value_heads, c.head_dim);
        let q_rows = heads * head_dim;
        let kv_rows = kv_heads * head_dim;
        let (eps, theta) = (c.rms_norm_eps, c.rope_theta);
        let max_context = u32::try_from(self.capacity)
            .map_err(|_| LaunchError::ExtentOverflow { param: "max_context" })?;
        let shared_capacity = u32::try_from(self.shared_capacity)
            .map_err(|_| LaunchError::ExtentOverflow { param: "shared_capacity" })?;
        let norm = |range: &std::ops::Range<usize>| w.norms.slice(range.clone());
        let (token, position) = (input.first(), input.second());
        k::embedding_lookup(
            stream,
            w.embedding.view(),
            token,
            self.hidden.as_mut_slice(),
            1,
            hidden,
            vocab,
        )?;
        k::rms_norm(
            stream,
            self.hidden.as_slice(),
            norm(&w.layers[0].input_norm),
            self.bf16_scratch.as_mut_slice(),
            1,
            hidden,
            eps,
        )?;
        for (index, layer) in w.layers.iter().enumerate() {
            let layer_index = index as u32;
            graph_gemv(
                stream,
                vec![
                    (layer.q.view(), self.q.as_mut_slice(), q_rows),
                    (layer.k.view(), self.k.as_mut_slice(), kv_rows),
                    (layer.v.view(), self.v.as_mut_slice(), kv_rows),
                ],
                self.bf16_scratch.as_slice(),
                hidden,
            )?;
            let rope = k::qk_norm_rope_indirect_pos(
                stream,
                self.q.as_mut_slice(),
                self.k.as_mut_slice(),
                self.v.as_mut_slice(),
                norm(&layer.q_norm),
                norm(&layer.k_norm),
                heads,
                kv_heads,
                head_dim,
                position,
                theta,
                eps,
                Some(self.key_cache.as_mut_slice()),
                Some(self.value_cache.as_mut_slice()),
                layer_index,
                max_context,
            )?;
            let attended = k::decode_attention_indirect_pos(
                stream,
                self.q.as_slice(),
                self.key_cache.as_slice(),
                self.value_cache.as_slice(),
                self.attention.as_mut_slice(),
                Some(self.bf16_scratch.as_mut_slice()),
                layer_index,
                position,
                max_context,
                shared_capacity,
                heads,
                kv_heads,
                head_dim,
            )?;
            if rope != Launch::Launched || attended != Launch::Launched {
                return Err(LaunchError::InvalidArgument {
                    param: "head_dim",
                    reason: "the decode graph's attention declined",
                });
            }
            graph_gemv(
                stream,
                vec![(layer.o.view(), self.projection.as_mut_slice(), c.hidden_size)],
                self.bf16_scratch.as_slice(),
                q_rows as usize,
            )?;
            k::residual_add_rms_norm(
                stream,
                self.hidden.as_mut_slice(),
                self.projection.as_slice(),
                norm(&layer.post_norm),
                self.bf16_scratch.as_mut_slice(),
                1,
                hidden,
                eps,
            )?;
            graph_gemv(
                stream,
                vec![
                    (layer.gate.view(), self.gate.as_mut_slice(), c.intermediate_size),
                    (layer.up.view(), self.up.as_mut_slice(), c.intermediate_size),
                ],
                self.bf16_scratch.as_slice(),
                hidden,
            )?;
            k::swiglu(
                stream,
                self.gate.as_slice(),
                self.up.as_slice(),
                self.bf16_scratch.as_mut_slice(),
                ffn,
            )?;
            graph_gemv(
                stream,
                vec![(layer.down.view(), self.feed_forward.as_mut_slice(), c.hidden_size)],
                self.bf16_scratch.as_slice(),
                ffn,
            )?;
            let next_norm = w.layers.get(index + 1).map_or(&w.final_norm, |next| &next.input_norm);
            k::residual_add_rms_norm(
                stream,
                self.hidden.as_mut_slice(),
                self.feed_forward.as_slice(),
                norm(next_norm),
                self.bf16_scratch.as_mut_slice(),
                1,
                hidden,
                eps,
            )?;
        }
        graph_gemv(
            stream,
            vec![(w.lm_head.view(), self.logits.as_mut_slice(), c.vocab_size)],
            self.bf16_scratch.as_slice(),
            hidden,
        )?;
        k::round_bf16(stream, self.logits.as_mut_slice(), vocab)?;
        k::argmax(
            stream,
            self.logits.as_slice(),
            self.selected.as_mut_slice(),
            vocab,
            Some(self.argmax_scratch.as_mut_slice()),
        )
    }
}

fn download(stream: &Stream, source: DeviceSlice<'_, f32>) -> Result<Vec<f32>, String> {
    let mut values = vec![0.0; source.len()];
    stream.download(source, &mut values).map_err(|e| format!("Qwen3-ASR trace download: {e}"))?;
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_slots_double_from_128_up_to_the_capacity() {
        assert_eq!(next_pow2_capacity(1, 1024), 128);
        assert_eq!(next_pow2_capacity(128, 1024), 128);
        assert_eq!(next_pow2_capacity(129, 1024), 256);
        assert_eq!(next_pow2_capacity(243, 1024), 256);
        assert_eq!(next_pow2_capacity(600, 1024), 1024);
        // Past half the limit the capacity is the limit, not the next power.
        assert_eq!(next_pow2_capacity(700, 1000), 1000);
        assert_eq!(next_pow2_capacity(300, 600), 512);
        assert_eq!(next_pow2_capacity(550, 600), 600);
        assert_eq!(next_pow2_capacity(10, 64), 64);
    }

    #[test]
    fn graph_buckets_cover_sequences_up_to_the_capacity() {
        assert_eq!(select_graph_bucket(0, 1024), None);
        assert_eq!(select_graph_bucket(1, 1024), Some(64));
        assert_eq!(select_graph_bucket(64, 1024), Some(64));
        assert_eq!(select_graph_bucket(65, 1024), Some(128));
        assert_eq!(select_graph_bucket(1000, 1024), Some(1024));
        assert_eq!(select_graph_bucket(1024, 1024), Some(1024));
        assert_eq!(select_graph_bucket(1025, 1024), None);
        // A capacity between buckets caps the last bucket it reaches.
        assert_eq!(select_graph_bucket(700, 768), Some(768));
        assert_eq!(select_graph_bucket(40, 32), None);
        assert_eq!(select_graph_bucket(30, 32), Some(32));
        assert_eq!(select_graph_bucket(15_360, 65_536), Some(15_360));
        assert_eq!(select_graph_bucket(15_361, 65_536), None);
    }
}
