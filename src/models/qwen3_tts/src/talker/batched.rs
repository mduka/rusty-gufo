//! Continuous batching of the talker and the code predictor (Gufo #1808,
//! `TalkerHipRuntime::PrefillSlot`, `PredictCodeFramesBatch` and
//! `DecodeCodeFramesBatch`): up to [`MAX_BATCH_SLOTS`] requests advance one
//! frame per step and share one pass over the BF16 weights.
//!
//! Every slot keeps its own talker and predictor caches, its sampling and
//! its random engine, so a slot's codes equal those of the request alone:
//! the projections run the BF16 GEMV in chunks of up to eight rows (never a
//! batch-dependent hipBLAS GEMM), whose rows reduce as they do alone, and
//! the batched attention and q/k-norm kernels run each slot as its
//! standalone launch. Slot 0 is the single-request cache; slots 1 to 7
//! allocate from their prompt's length, grow by doubling during decode and
//! are freed when the worker idles. A lone slot 0 takes the single-request
//! path ([`Talker::predict_frame`], [`Talker::decode_code_frame`]).

use gufo_ext_tts::SamplingOptions;
use gufo_hip::{
    Bf16, DeviceBuffer, DeviceIndices, DeviceSlice, DeviceSliceMut, Launch, PinnedBuffer,
};

use super::{
    Buffers, CODEC_TABLE_ROWS, Caches, Device, Group, KvCache, LayerWeights, MAX_SAMPLE_VOCAB,
    Position, PredictorSampling, SWIGLU_GEMV_MAX_ROWS, StackShape, Talker, TalkerPrefillOutput,
    alloc, codec_tables, gemv_decode, gemv_grouped_decode, hip, k, launch, launch_talker_head,
    pinned, project_predictor_input, project_predictor_input_to, run_stack, select_main_code,
};
use crate::config::ModelConfig;
use crate::sampling::{Mt19937, TokenScore, sample_codec};
use crate::weights::persistent_indices;

/// The most slots one batched step serves (`kMaxBatchSlots`).
pub const MAX_BATCH_SLOTS: usize = 8;

/// The least talker capacity of a slot above 0 (`kMinExtraSlotCapacity`).
const MIN_EXTRA_SLOT_CAPACITY: usize = 128;

/// Positions a slot above 0 holds beyond its prompt before it first grows
/// (`kInitialExtraSlotHeadroom`).
const INITIAL_EXTRA_SLOT_HEADROOM: usize = 32;

/// The caches of a slot above 0 (`ExtraSlot`).
#[derive(Default)]
pub(super) struct ExtraSlot {
    /// The talker's, `capacity` positions per layer and KV head.
    cache: Option<KvCache>,
    capacity: usize,
    cache_tokens: usize,
    predictor_cache: Option<KvCache>,
}

/// The buffers of batched steps, apart from the single path's.
pub(super) struct BatchBuffers {
    /// Each slot's logits, `[slot][vocab]` of the larger vocabulary.
    logits: DeviceBuffer<f32>,
    /// `predictor_head_inputs`: each slot's last predictor row.
    head_inputs: DeviceBuffer<Bf16>,
    /// `predictor_frame_codes`, `[slot][group]`: the uploaded first codes,
    /// then the code of every head, written by the device sampler.
    frame_codes: DeviceIndices,
    /// `predictor_uniforms`, `[slot][head]` (the bits of a double).
    uniforms: DeviceBuffer<u64>,
    /// `predictor_sample_params`, four words per slot.
    sample_params: DeviceBuffer<u32>,
    /// The first codes of the slow predictor's step and its sampled codes.
    first_codes: DeviceIndices,
    predictor_codes: DeviceIndices,
    host_rows: PinnedBuffer<f32>,
    host_hidden: PinnedBuffer<f32>,
    host_logits: PinnedBuffer<f32>,
    host_codes: PinnedBuffer<u32>,
    host_frame_codes: PinnedBuffer<u32>,
    host_uniforms: PinnedBuffer<u64>,
    host_params: PinnedBuffer<u32>,
}

impl BatchBuffers {
    pub(super) fn new(device: &Device, config: &ModelConfig, heads: usize) -> Result<Self, String> {
        let stream = &device.stream;
        let talker = &config.talker;
        let predictor = &config.code_predictor;
        let groups = talker.num_code_groups as usize;
        let hidden = talker.hidden_size as usize;
        let vocab = talker.vocab_size.max(predictor.vocab_size) as usize;
        let heads = heads.max(1);
        Ok(Self {
            logits: alloc(stream, MAX_BATCH_SLOTS * vocab)?,
            head_inputs: alloc(stream, MAX_BATCH_SLOTS * predictor.hidden_size as usize)?,
            frame_codes: persistent_indices(
                stream,
                MAX_BATCH_SLOTS * groups,
                CODEC_TABLE_ROWS as u32,
            )
            .map_err(hip("hipMalloc"))?,
            uniforms: alloc(stream, MAX_BATCH_SLOTS * heads)?,
            sample_params: alloc(stream, MAX_BATCH_SLOTS * 4)?,
            first_codes: persistent_indices(stream, MAX_BATCH_SLOTS, talker.vocab_size)
                .map_err(hip("hipMalloc"))?,
            predictor_codes: persistent_indices(stream, MAX_BATCH_SLOTS, predictor.vocab_size)
                .map_err(hip("hipMalloc"))?,
            host_rows: pinned(MAX_BATCH_SLOTS * hidden)?,
            host_hidden: pinned(MAX_BATCH_SLOTS * hidden)?,
            host_logits: pinned(MAX_BATCH_SLOTS * vocab)?,
            host_codes: pinned(MAX_BATCH_SLOTS * groups)?,
            host_frame_codes: pinned(MAX_BATCH_SLOTS * groups)?,
            host_uniforms: pinned(MAX_BATCH_SLOTS * heads)?,
            host_params: pinned(MAX_BATCH_SLOTS * 4)?,
        })
    }
}

/// `InitialExtraSlotCapacity`: the next power of two from 128 that holds
/// the prompt and 32 more positions, at most `maximum_tokens`.
fn initial_extra_slot_capacity(prompt_tokens: usize, maximum_tokens: usize) -> usize {
    let target = maximum_tokens
        .min(MIN_EXTRA_SLOT_CAPACITY.max(prompt_tokens + INITIAL_EXTRA_SLOT_HEADROOM));
    let mut capacity = MIN_EXTRA_SLOT_CAPACITY;
    while capacity < target && capacity < maximum_tokens {
        capacity <<= 1;
    }
    capacity.min(maximum_tokens)
}

/// The capacity a slot grows to for `required` positions: doubling from
/// its current capacity (at least 128), at most `maximum_tokens`.
fn grown_capacity(capacity: usize, required: usize, maximum_tokens: usize) -> usize {
    let mut grown = capacity.max(MIN_EXTRA_SLOT_CAPACITY);
    while grown < required && grown < maximum_tokens {
        grown <<= 1;
    }
    grown.min(maximum_tokens)
}

/// Every slot's caches of one batched step, in the step's slot order
/// (`BatchedSlotAttentionArgs`).
struct SlotCaches<'a> {
    keys: Vec<DeviceSliceMut<'a, f32>>,
    values: Vec<DeviceSliceMut<'a, f32>>,
    positions: Vec<u32>,
    capacities: Vec<u32>,
    tokens_per_slot: usize,
}

impl SlotCaches<'_> {
    fn slots(&self) -> usize {
        self.keys.len()
    }
}

/// Which caches a step reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stack {
    Talker,
    Predictor,
}

/// The layer stack of `Prefill`, `RunTalkerToken` and `RunPredictor` over
/// `slots × tokens_per_slot` rows, each slot attending to its own cache:
/// the decode GEMVs, the batched q/k norm with rotation and the batched
/// attention, ending in the final RMSNorm into the BF16 scratch.
fn run_stack_batched(
    device: &Device,
    buffers: &mut Buffers,
    layers: &[LayerWeights],
    final_norm: &DeviceBuffer<f32>,
    shape: StackShape,
    caches: &mut SlotCaches<'_>,
    stack: Stack,
) -> Result<(), String> {
    let stream = &device.stream;
    let slots = caches.slots();
    let rows = slots * caches.tokens_per_slot;
    let q_rows = shape.heads * shape.head_dim;
    let kv_rows = shape.kv_heads * shape.head_dim;
    k::bf16_residual_add_rms_norm(
        stream,
        buffers.hidden.as_mut_slice(),
        None,
        Some(layers[0].input_norm.as_slice()),
        buffers.scratch.as_mut_slice(),
        rows,
        shape.hidden_size,
        shape.epsilon,
    )
    .map_err(launch)?;
    for (index, weights) in layers.iter().enumerate() {
        gemv_grouped_decode(
            device,
            &mut [
                Group { weights: weights.q, output: buffers.q.as_mut_slice(), rows: q_rows },
                Group { weights: weights.k, output: buffers.k.as_mut_slice(), rows: kv_rows },
                Group { weights: weights.v, output: buffers.v.as_mut_slice(), rows: kv_rows },
            ],
            buffers.scratch.as_slice(),
            rows,
            shape.hidden_size,
        )?;
        let route = k::bf16_qk_norm_rope_batched(
            stream,
            buffers.q.as_mut_slice(),
            buffers.k.as_mut_slice(),
            buffers.v.as_mut_slice(),
            weights.q_norm.as_slice(),
            weights.k_norm.as_slice(),
            &mut caches.keys,
            &mut caches.values,
            &caches.positions,
            &caches.capacities,
            slots as u32,
            caches.tokens_per_slot as u32,
            shape.heads as u32,
            shape.kv_heads as u32,
            shape.head_dim as u32,
            shape.rope_theta,
            shape.epsilon,
            index as u32,
        )
        .map_err(launch)?;
        if !matches!(route, Launch::Launched) {
            return Err(match stack {
                Stack::Talker => "Qwen3-TTS batched talker QK-norm/RoPE shape unsupported",
                Stack::Predictor => "Qwen3-TTS batched predictor QK-norm/RoPE shape unsupported",
            }
            .into());
        }
        {
            let keys: Vec<DeviceSlice<'_, f32>> =
                caches.keys.iter().map(DeviceSliceMut::as_const).collect();
            let values: Vec<DeviceSlice<'_, f32>> =
                caches.values.iter().map(DeviceSliceMut::as_const).collect();
            k::bf16_attention_batched(
                stream,
                buffers.q.as_slice(),
                buffers.scratch.as_mut_slice(),
                &keys,
                &values,
                &caches.positions,
                &caches.capacities,
                slots as u32,
                caches.tokens_per_slot as u32,
                index,
                shape.heads,
                shape.kv_heads,
                shape.head_dim,
            )
            .map_err(launch)?;
        }
        gemv_decode(
            device,
            weights.o,
            buffers.scratch.as_slice(),
            buffers.attention_output.as_mut_slice(),
            rows,
            shape.hidden_size,
            q_rows,
        )?;
        k::bf16_residual_add_rms_norm(
            stream,
            buffers.hidden.as_mut_slice(),
            Some(buffers.attention_output.as_slice()),
            Some(weights.post_norm.as_slice()),
            buffers.scratch.as_mut_slice(),
            rows,
            shape.hidden_size,
            shape.epsilon,
        )
        .map_err(launch)?;
        feed_forward_decode(device, buffers, weights, shape, rows)?;
        let next_norm = layers.get(index + 1).map_or(final_norm, |next| &next.input_norm);
        k::bf16_residual_add_rms_norm(
            stream,
            buffers.hidden.as_mut_slice(),
            Some(buffers.feed_forward_output.as_slice()),
            Some(next_norm.as_slice()),
            buffers.scratch.as_mut_slice(),
            rows,
            shape.hidden_size,
            shape.epsilon,
        )
        .map_err(launch)?;
    }
    Ok(())
}

/// `FeedForwardDecode`: the fused gate/up SwiGLU GEMV for up to four rows,
/// else [`gemv_grouped_decode`] and SwiGLU, then down by [`gemv_decode`],
/// every row as at B = 1 (Gufo #1794 on #1808).
fn feed_forward_decode(
    device: &Device,
    buffers: &mut Buffers,
    weights: &LayerWeights,
    shape: StackShape,
    tokens: usize,
) -> Result<(), String> {
    let stream = &device.stream;
    let ffn_elements = tokens * shape.intermediate_size;
    let fused = tokens <= SWIGLU_GEMV_MAX_ROWS
        && matches!(
            k::bf16_gemv_swiglu(
                stream,
                device.region.slice(weights.gate)?,
                device.region.slice(weights.up)?,
                buffers.scratch.slice(0..tokens * shape.hidden_size),
                buffers.swiglu.slice_mut(0..ffn_elements),
                tokens,
                shape.intermediate_size,
                shape.hidden_size,
            )
            .map_err(launch)?,
            Launch::Launched
        );
    if !fused {
        gemv_grouped_decode(
            device,
            &mut [
                Group {
                    weights: weights.gate,
                    output: buffers.gate.as_mut_slice(),
                    rows: shape.intermediate_size,
                },
                Group {
                    weights: weights.up,
                    output: buffers.up.as_mut_slice(),
                    rows: shape.intermediate_size,
                },
            ],
            buffers.scratch.as_slice(),
            tokens,
            shape.hidden_size,
        )?;
        k::bf16_swiglu(
            stream,
            buffers.gate.as_slice(),
            buffers.up.as_slice(),
            None,
            Some(buffers.scratch.as_mut_slice()),
            ffn_elements,
        )
        .map_err(launch)?;
    }
    let down_input = if fused { buffers.swiglu.as_slice() } else { buffers.scratch.as_slice() };
    gemv_decode(
        device,
        weights.down,
        down_input,
        buffers.feed_forward_output.as_mut_slice(),
        tokens,
        shape.hidden_size,
        shape.intermediate_size,
    )
}

/// The slot ids of a step: each below [`MAX_BATCH_SLOTS`], none twice.
fn check_slots(slots: &[usize], message: &str) -> Result<(), String> {
    let mut seen = [false; MAX_BATCH_SLOTS];
    for &slot in slots {
        if slot >= MAX_BATCH_SLOTS || std::mem::replace(&mut seen[slot], true) {
            return Err(message.into());
        }
    }
    Ok(())
}

/// The talker's cache of a slot, and its position counter.
struct TalkerSlot<'a> {
    cache: &'a mut KvCache,
    capacity: usize,
    cache_tokens: &'a mut usize,
}

impl Talker {
    /// `ReleaseExtraSlots`: frees the caches of slots above 0 once the
    /// worker idles, so the memory at rest equals a single request's.
    pub fn release_extra_slots(&mut self) {
        if self.extra_slots.is_empty() {
            return;
        }
        let _ = self.device.stream.synchronize();
        self.extra_slots.clear();
    }

    /// `SelectMainToken`: a slot's next first code from its logits, its
    /// first codes so far and its own random engine.
    pub fn select_main_token(
        &mut self,
        logits: &[f32],
        generated_first_codes: &[u8],
        step: usize,
        sampling: &SamplingOptions,
        random: &mut Mt19937,
    ) -> Result<u32, String> {
        select_main_code(
            logits,
            generated_first_codes,
            step,
            self.config.talker.codec_eos_token_id,
            sampling,
            sampling.sample.then_some(random),
            &mut self.candidate_scratch,
        )
    }

    /// `EnsureSlot`: slot 0's caches, or a slot above 0 with its predictor
    /// cache and a talker cache for `prompt_tokens` and headroom.
    fn ensure_slot(&mut self, slot: usize, prompt_tokens: usize) -> Result<(), String> {
        if slot >= MAX_BATCH_SLOTS {
            return Err("Qwen3-TTS batch slot out of range".into());
        }
        if slot == 0 {
            return Ok(());
        }
        let talker = &self.config.talker;
        let predictor = &self.config.code_predictor;
        let stream = &self.device.stream;
        if self.extra_slots.len() < slot {
            self.extra_slots.resize_with(slot, ExtraSlot::default);
        }
        let extra = &mut self.extra_slots[slot - 1];
        if extra.predictor_cache.is_none() {
            let elements = predictor.num_hidden_layers as usize
                * (predictor.num_key_value_heads * predictor.head_dim) as usize
                * talker.num_code_groups as usize;
            extra.predictor_cache =
                Some(KvCache { key: alloc(stream, elements)?, value: alloc(stream, elements)? });
        }
        let required = initial_extra_slot_capacity(prompt_tokens, self.maximum_tokens);
        if extra.capacity < required {
            let elements = talker.num_hidden_layers as usize
                * (talker.num_key_value_heads * talker.head_dim) as usize
                * required;
            extra.cache = None;
            extra.cache =
                Some(KvCache { key: alloc(stream, elements)?, value: alloc(stream, elements)? });
            extra.capacity = required;
        }
        Ok(())
    }

    /// `GrowSlotForDecode`: a slot above 0 grows its talker cache to hold
    /// `required` positions, keeping the positions it holds.
    fn grow_slot(&mut self, slot: usize, required: usize) -> Result<(), String> {
        let invalid = "Qwen3-TTS batched talker slot cache position is invalid";
        if slot == 0 || required > self.maximum_tokens {
            return Err(invalid.into());
        }
        let talker = &self.config.talker;
        let stream = &self.device.stream;
        let extra = self
            .extra_slots
            .get_mut(slot - 1)
            .filter(|extra| extra.capacity != 0)
            .ok_or("Qwen3-TTS batch slot was not prefilled")?;
        if extra.capacity >= required {
            return Ok(());
        }
        let capacity = grown_capacity(extra.capacity, required, self.maximum_tokens);
        let head_dim = talker.head_dim as usize;
        let rows = (talker.num_hidden_layers * talker.num_key_value_heads) as usize;
        let elements = rows * capacity * head_dim;
        let mut grown = KvCache { key: alloc(stream, elements)?, value: alloc(stream, elements)? };
        let old = extra.cache.as_ref().ok_or("Qwen3-TTS batch slot was not prefilled")?;
        if extra.cache_tokens != 0 {
            let width = extra.cache_tokens * head_dim;
            let (old_pitch, new_pitch) = (extra.capacity * head_dim, capacity * head_dim);
            stream
                .copy_2d(
                    old.key.as_slice(),
                    old_pitch,
                    grown.key.as_mut_slice(),
                    new_pitch,
                    width,
                    rows,
                )
                .map_err(hip("hipMemcpy2DAsync grow slot key cache"))?;
            stream
                .copy_2d(
                    old.value.as_slice(),
                    old_pitch,
                    grown.value.as_mut_slice(),
                    new_pitch,
                    width,
                    rows,
                )
                .map_err(hip("hipMemcpy2DAsync grow slot value cache"))?;
            // The copies finish before the old caches go.
            stream.synchronize().map_err(hip("hipStreamSynchronize grow slot kv"))?;
        }
        extra.cache = Some(grown);
        extra.capacity = capacity;
        Ok(())
    }

    /// The talker caches of `slots`, in their order; every slot must have
    /// been prefilled.
    fn talker_slots<'a>(
        cache: &'a mut KvCache,
        cache_tokens: &'a mut usize,
        maximum_tokens: usize,
        extra_slots: &'a mut [ExtraSlot],
        slots: &[usize],
    ) -> Result<Vec<TalkerSlot<'a>>, String> {
        let mut available: Vec<Option<TalkerSlot<'a>>> =
            std::iter::once(Some(TalkerSlot { cache, capacity: maximum_tokens, cache_tokens }))
                .chain(extra_slots.iter_mut().map(|extra| {
                    let ExtraSlot { cache, capacity, cache_tokens, .. } = extra;
                    cache.as_mut().filter(|_| *capacity != 0).map(|cache| TalkerSlot {
                        cache,
                        capacity: *capacity,
                        cache_tokens,
                    })
                }))
                .collect();
        slots
            .iter()
            .map(|&slot| {
                available
                    .get_mut(slot)
                    .and_then(Option::take)
                    .ok_or_else(|| "Qwen3-TTS batch slot was not prefilled".to_string())
            })
            .collect()
    }

    /// The predictor caches of `slots`, in their order, each at position
    /// `position` for `tokens_per_slot` rows.
    fn predictor_slots<'a>(
        predictor_cache: &'a mut KvCache,
        extra_slots: &'a mut [ExtraSlot],
        slots: &[usize],
        context: usize,
        position: usize,
        tokens_per_slot: usize,
    ) -> Result<SlotCaches<'a>, String> {
        let mut available: Vec<Option<&'a mut KvCache>> = std::iter::once(Some(predictor_cache))
            .chain(extra_slots.iter_mut().map(|extra| extra.predictor_cache.as_mut()))
            .collect();
        let mut caches = SlotCaches {
            keys: Vec::with_capacity(slots.len()),
            values: Vec::with_capacity(slots.len()),
            positions: vec![position as u32; slots.len()],
            capacities: vec![context as u32; slots.len()],
            tokens_per_slot,
        };
        for &slot in slots {
            let cache = available
                .get_mut(slot)
                .and_then(Option::take)
                .ok_or("Qwen3-TTS batch slot was not prefilled")?;
            caches.keys.push(cache.key.as_mut_slice());
            caches.values.push(cache.value.as_mut_slice());
        }
        Ok(caches)
    }

    /// `PrefillSlot`: one request's prompt into slot `slot`'s caches. Slot 0
    /// is the single request's prefill, which replays or restores a whole,
    /// identical prompt (Gufo #1781); the other slots restore a snapshot of
    /// exactly this prompt instead of a prefill when one is held.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        input_embeddings: &[f32],
        tokens: usize,
    ) -> Result<TalkerPrefillOutput, String> {
        if slot == 0 {
            return self.prefill_with(input_embeddings, tokens, false, true);
        }
        let config = self.config.talker.clone();
        if tokens == 0
            || tokens > self.maximum_tokens
            || input_embeddings.len() != tokens * config.hidden_size as usize
        {
            return Err("Qwen3-TTS prefill embedding shape is invalid".into());
        }
        let result = (|| {
            self.ensure_slot(slot, tokens)?;
            let Self { device, buffers, weights, extra_slots, prompt_cache, .. } = self;
            let extra = &mut extra_slots[slot - 1];
            if tokens > extra.capacity {
                return Err("Qwen3-TTS prefill exceeds slot capacity".to_string());
            }
            extra.cache_tokens = 0;
            let cache = extra.cache.as_mut().ok_or("Qwen3-TTS batch slot was not prefilled")?;
            let restored = prompt_cache.restore_exact(
                &device.stream,
                input_embeddings,
                tokens,
                config.hidden_size as usize,
                0,
                cache.key.as_mut_slice(),
                cache.value.as_mut_slice(),
                (config.num_hidden_layers * config.num_key_value_heads) as usize,
                extra.capacity,
                config.head_dim as usize,
            )?;
            if let Some(output) = restored {
                extra.cache_tokens = tokens;
                return Ok(output);
            }
            // As in slot 0, only a whole, identical prompt reuses KV state.
            let elements = input_embeddings.len();
            device
                .stream
                .upload(input_embeddings, buffers.hidden.slice_mut(0..elements))
                .map_err(hip("hipMemcpyAsync prefill embeddings"))?;
            run_stack(
                device,
                buffers,
                &weights.layers,
                &weights.final_norm,
                StackShape::talker(&config),
                tokens,
                Position::At(0),
                Caches {
                    key: cache.key.as_mut_slice(),
                    value: cache.value.as_mut_slice(),
                    capacity: extra.capacity,
                },
                false,
            )?;
            launch_talker_head(device, buffers, weights, &config, tokens - 1)?;
            let output = self.finish_step(true)?;
            self.extra_slots[slot - 1].cache_tokens = tokens;
            Ok(output)
        })();
        if result.is_err() {
            let _ = self.device.stream.synchronize();
        }
        result
    }

    /// `PredictCodeFramesBatch`: the fifteen predicted groups of one frame
    /// for every slot, each with its own hidden row, first code, sampling
    /// and random engine; a lone slot 0 takes [`Talker::predict_frame`].
    pub fn predict_code_frames_batch(
        &mut self,
        slots: &[usize],
        talker_hiddens: &[&[f32]],
        first_codes: &[u32],
        samplings: &[SamplingOptions],
        randoms: &mut [&mut Mt19937],
    ) -> Result<Vec<Vec<u32>>, String> {
        let batch = slots.len();
        if batch == 0
            || batch > MAX_BATCH_SLOTS
            || talker_hiddens.len() != batch
            || first_codes.len() != batch
            || samplings.len() != batch
            || randoms.len() != batch
        {
            return Err("Qwen3-TTS batched predictor arguments are invalid".into());
        }
        // The single-request path, exactly.
        if batch == 1 && slots[0] == 0 {
            let sampling = &samplings[0];
            let mut predictor = PredictorSampling {
                random: sampling.predictor_sample.then_some(&mut *randoms[0]),
                top_k: sampling.predictor_top_k,
                temperature: sampling.predictor_temperature,
                top_p: sampling.predictor_top_p,
            };
            let frame =
                self.predict_frame(talker_hiddens[0], first_codes[0], false, &[], &mut predictor)?;
            return Ok(vec![frame.codes]);
        }
        if 2 * batch > self.maximum_tokens {
            return Err("Qwen3-TTS batched predictor exceeds scratch token capacity".into());
        }
        check_slots(slots, "Qwen3-TTS batched predictor slot ids are invalid")?;
        let talker = &self.config.talker;
        for (hidden, &code) in talker_hiddens.iter().zip(first_codes) {
            if hidden.len() != talker.hidden_size as usize || code >= talker.vocab_size {
                return Err("Qwen3-TTS batched predictor input shape is invalid".into());
            }
        }
        let result = if self.can_use_fast_predictor() {
            self.predict_frames_fast(slots, talker_hiddens, first_codes, samplings, randoms)
        } else {
            self.predict_frames_host(slots, talker_hiddens, first_codes, samplings, randoms)
        };
        if result.is_err() {
            let _ = self.device.stream.synchronize();
        }
        result
    }

    /// The device predictor for every slot: the projected embeddings, the
    /// device sampler with each slot's draws, one host synchronization.
    fn predict_frames_fast(
        &mut self,
        slots: &[usize],
        talker_hiddens: &[&[f32]],
        first_codes: &[u32],
        samplings: &[SamplingOptions],
        randoms: &mut [&mut Mt19937],
    ) -> Result<Vec<Vec<u32>>, String> {
        let batch = slots.len();
        let config = &self.config;
        let talker = &config.talker;
        let predictor = &config.code_predictor;
        let groups = talker.num_code_groups as usize;
        let hidden = talker.hidden_size as usize;
        let predictor_hidden = predictor.hidden_size as usize;
        let vocab = predictor.vocab_size as usize;
        let context = groups;
        let Self { device, buffers, weights, predictor_cache, extra_slots, fast, batch: b, .. } =
            self;
        let stream = &device.stream;
        let heads = weights.predictor_heads.len();
        // A frame holds the first code and one per head.
        if vocab > MAX_SAMPLE_VOCAB as usize || heads + 1 != groups {
            return Err("Qwen3-TTS batched predictor input shape is invalid".into());
        }
        {
            let codes = b.host_codes.host_mut().map_err(hip("hipMemcpyAsync batched codes"))?;
            codes.fill(0);
            let params = b.host_params.host_mut().map_err(hip("hipMemcpyAsync sample params"))?;
            let uniforms =
                b.host_uniforms.host_mut().map_err(hip("hipMemcpyAsync predictor uniforms"))?;
            uniforms.fill(0);
            let rows = b.host_rows.host_mut().map_err(hip("hipMemcpyAsync batched hiddens"))?;
            for index in 0..batch {
                let sampling = &samplings[index];
                // `PredictorSampleParams`: top_k, top_p, temperature, sample.
                params[index * 4..index * 4 + 4].copy_from_slice(&[
                    sampling.predictor_top_k as u32,
                    sampling.predictor_top_p.to_bits(),
                    sampling.predictor_temperature.to_bits(),
                    u32::from(sampling.predictor_sample),
                ]);
                codes[index * groups] = first_codes[index];
                if sampling.predictor_sample {
                    for uniform in &mut uniforms[index * heads..(index + 1) * heads] {
                        *uniform = randoms[index].canonical().to_bits();
                    }
                }
                rows[index * hidden..(index + 1) * hidden].copy_from_slice(talker_hiddens[index]);
            }
        }
        stream
            .upload_async_front(
                &mut b.host_rows,
                batch * hidden,
                buffers.attention_output.slice_mut(0..batch * hidden),
            )
            .map_err(hip("hipMemcpyAsync batched predictor hiddens"))?;
        stream
            .upload_indices_async(&mut b.host_codes, batch * groups, &mut b.frame_codes)
            .map_err(hip("hipMemcpyAsync batched predictor frame codes"))?;
        stream
            .upload_async_front(
                &mut b.host_params,
                batch * 4,
                b.sample_params.slice_mut(0..batch * 4),
            )
            .map_err(hip("hipMemcpyAsync batched predictor sample params"))?;
        stream
            .upload_async_front(
                &mut b.host_uniforms,
                batch * heads,
                b.uniforms.slice_mut(0..batch * heads),
            )
            .map_err(hip("hipMemcpyAsync batched predictor uniforms"))?;
        stream
            .fill_bytes(fast.nonfinite.as_mut_slice(), 0)
            .map_err(hip("hipMemsetAsync batched predictor nonfinite"))?;
        let projected_codec =
            fast.projected_codec.as_ref().ok_or("Qwen3-TTS fast predictor is unavailable")?;

        // Step 0: the B talker rows projected, to the even rows; the
        // projected first-code embeddings to the odd rows.
        {
            let Buffers { attention_output, scratch, normalized, .. } = &mut *buffers;
            project_predictor_input_to(
                device,
                weights,
                config,
                attention_output.as_slice(),
                scratch,
                normalized.as_mut_slice(),
                batch,
            )?;
        }
        k::scatter_strided_f32_rows(
            stream,
            buffers.normalized.slice(0..batch * predictor_hidden),
            buffers.hidden.as_mut_slice(),
            batch,
            2,
            0,
            predictor_hidden,
        )
        .map_err(launch)?;
        k::batched_projected_predictor_lookup_indirect(
            stream,
            projected_codec.as_slice(),
            b.frame_codes.slice(0..batch * groups),
            groups,
            0,
            talker.vocab_size,
            buffers.hidden.as_mut_slice(),
            2,
            1,
            batch,
            predictor_hidden,
        )
        .map_err(launch)?;
        let shape = StackShape::predictor(predictor);
        {
            let mut caches =
                Self::predictor_slots(predictor_cache, extra_slots, slots, context, 0, 2)?;
            run_stack_batched(
                device,
                buffers,
                &weights.predictor_layers,
                &weights.predictor_norm,
                shape,
                &mut caches,
                Stack::Predictor,
            )?;
        }
        k::gather_strided_bf16_rows(
            stream,
            buffers.scratch.as_slice(),
            b.head_inputs.as_mut_slice(),
            batch,
            2,
            1,
            predictor_hidden,
        )
        .map_err(launch)?;
        gemv_decode(
            device,
            weights.predictor_heads[0],
            b.head_inputs.as_slice(),
            b.logits.as_mut_slice(),
            batch,
            vocab,
            predictor_hidden,
        )?;
        sample_slots(device, b, &mut fast.nonfinite, batch, groups, heads, vocab, 0)?;

        // Heads 1 to 14: the projected embedding of the previous code, one
        // row per slot, sampled on the device without host synchronization.
        for head in 1..heads {
            let table = fast
                .projected_predictor
                .get(head - 1)
                .ok_or("Qwen3-TTS fast predictor is unavailable")?;
            k::batched_projected_predictor_lookup_indirect(
                stream,
                table.as_slice(),
                b.frame_codes.slice(0..batch * groups),
                groups,
                head,
                predictor.vocab_size,
                buffers.hidden.as_mut_slice(),
                1,
                0,
                batch,
                predictor_hidden,
            )
            .map_err(launch)?;
            {
                let mut caches = Self::predictor_slots(
                    predictor_cache,
                    extra_slots,
                    slots,
                    context,
                    head + 1,
                    1,
                )?;
                run_stack_batched(
                    device,
                    buffers,
                    &weights.predictor_layers,
                    &weights.predictor_norm,
                    shape,
                    &mut caches,
                    Stack::Predictor,
                )?;
            }
            gemv_decode(
                device,
                weights.predictor_heads[head],
                buffers.scratch.as_slice(),
                b.logits.as_mut_slice(),
                batch,
                vocab,
                predictor_hidden,
            )?;
            sample_slots(device, b, &mut fast.nonfinite, batch, groups, heads, vocab, head)?;
        }

        stream
            .download_async_front(
                b.frame_codes.slice(0..batch * groups).values(),
                &mut b.host_frame_codes,
            )
            .map_err(hip("hipMemcpyAsync batched predictor codes out"))?;
        stream
            .download_async(fast.nonfinite.as_slice(), &mut fast.host_nonfinite)
            .map_err(hip("hipMemcpyAsync batched predictor nonfinite"))?;
        let codes = b
            .host_frame_codes
            .host()
            .map_err(hip("hipStreamSynchronize batched fast predictor"))?;
        let nonfinite = fast
            .host_nonfinite
            .host()
            .map_err(hip("hipStreamSynchronize batched fast predictor"))?[0];
        if nonfinite != 0 {
            return Err("Qwen3-TTS batched predictor produced non-finite logit".into());
        }
        let frames: Vec<Vec<u32>> =
            codes[..batch * groups].chunks_exact(groups).map(<[u32]>::to_vec).collect();
        if frames.iter().any(|frame| frame[1..].iter().any(|&code| code as usize >= vocab)) {
            return Err("Qwen3-TTS batched predictor sampled out-of-range code".into());
        }
        Ok(frames)
    }

    /// The step-by-step predictor for every slot, where the projected
    /// embeddings are missing: each head's logits come to the host, which
    /// samples each slot with its own engine or takes the greedy code.
    fn predict_frames_host(
        &mut self,
        slots: &[usize],
        talker_hiddens: &[&[f32]],
        first_codes: &[u32],
        samplings: &[SamplingOptions],
        randoms: &mut [&mut Mt19937],
    ) -> Result<Vec<Vec<u32>>, String> {
        let batch = slots.len();
        let config = self.config.clone();
        let talker = &config.talker;
        let predictor = &config.code_predictor;
        let groups = talker.num_code_groups as usize;
        let hidden = talker.hidden_size as usize;
        let predictor_hidden = predictor.hidden_size as usize;
        let vocab = predictor.vocab_size as usize;
        let context = groups;
        let heads = self.weights.predictor_heads.len();
        let mut frames: Vec<Vec<u32>> = first_codes
            .iter()
            .map(|&code| {
                let mut frame = Vec::with_capacity(groups);
                frame.push(code);
                frame
            })
            .collect();

        // Step 0: `[talker hidden, first-code embedding]` per slot at 0.
        {
            let Self { device, buffers, weights, batch: b, .. } = &mut *self;
            let stream = &device.stream;
            stream
                .upload_indices(first_codes, &mut b.first_codes)
                .map_err(hip("hipMemcpyAsync batched first codes"))?;
            k::batched_bf16_embedding_lookup(
                stream,
                device.region.slice(weights.codec_embedding)?,
                b.first_codes.slice(0..batch),
                buffers.gate.as_mut_slice(),
                batch,
                hidden,
                talker.vocab_size as usize,
            )
            .map_err(launch)?;
            let rows: Vec<f32> = talker_hiddens.concat();
            stream
                .upload(&rows, buffers.normalized.slice_mut(0..batch * hidden))
                .map_err(hip("hipMemcpyAsync batched talker hidden"))?;
            k::scatter_strided_f32_rows(
                stream,
                buffers.normalized.slice(0..batch * hidden),
                buffers.attention_output.as_mut_slice(),
                batch,
                2,
                0,
                hidden,
            )
            .map_err(launch)?;
            k::scatter_strided_f32_rows(
                stream,
                buffers.gate.slice(0..batch * hidden),
                buffers.attention_output.as_mut_slice(),
                batch,
                2,
                1,
                hidden,
            )
            .map_err(launch)?;
        }
        project_predictor_input(
            &self.device,
            &mut self.buffers,
            &self.weights,
            &config,
            2 * batch,
        )?;
        let shape = StackShape::predictor(predictor);
        {
            let Self { device, buffers, weights, predictor_cache, extra_slots, batch: b, .. } =
                &mut *self;
            let mut caches =
                Self::predictor_slots(predictor_cache, extra_slots, slots, context, 0, 2)?;
            run_stack_batched(
                device,
                buffers,
                &weights.predictor_layers,
                &weights.predictor_norm,
                shape,
                &mut caches,
                Stack::Predictor,
            )?;
            k::gather_strided_bf16_rows(
                &device.stream,
                buffers.scratch.as_slice(),
                b.head_inputs.as_mut_slice(),
                batch,
                2,
                1,
                predictor_hidden,
            )
            .map_err(launch)?;
            gemv_decode(
                device,
                weights.predictor_heads[0],
                b.head_inputs.as_slice(),
                b.logits.as_mut_slice(),
                batch,
                vocab,
                predictor_hidden,
            )?;
        }
        self.sample_host_logits(batch, vocab, samplings, randoms, &mut frames)?;

        // Heads 1 to 14: one row per slot at position head + 1.
        for head in 1..heads {
            {
                let Self { device, buffers, weights, batch: b, .. } = &mut *self;
                let stream = &device.stream;
                let previous: Vec<u32> = frames.iter().map(|frame| frame[head]).collect();
                stream
                    .upload_indices(&previous, &mut b.predictor_codes)
                    .map_err(hip("hipMemcpyAsync batched predictor prev codes"))?;
                k::batched_bf16_embedding_lookup(
                    stream,
                    device.region.slice(weights.predictor_embeddings[head - 1])?,
                    b.predictor_codes.slice(0..batch),
                    buffers.attention_output.as_mut_slice(),
                    batch,
                    hidden,
                    vocab,
                )
                .map_err(launch)?;
            }
            project_predictor_input(
                &self.device,
                &mut self.buffers,
                &self.weights,
                &config,
                batch,
            )?;
            let Self { device, buffers, weights, predictor_cache, extra_slots, batch: b, .. } =
                &mut *self;
            {
                let mut caches = Self::predictor_slots(
                    predictor_cache,
                    extra_slots,
                    slots,
                    context,
                    head + 1,
                    1,
                )?;
                run_stack_batched(
                    device,
                    buffers,
                    &weights.predictor_layers,
                    &weights.predictor_norm,
                    shape,
                    &mut caches,
                    Stack::Predictor,
                )?;
            }
            gemv_decode(
                device,
                weights.predictor_heads[head],
                buffers.scratch.as_slice(),
                b.logits.as_mut_slice(),
                batch,
                vocab,
                predictor_hidden,
            )?;
            self.sample_host_logits(batch, vocab, samplings, randoms, &mut frames)?;
        }
        Ok(frames)
    }

    /// Rounds every slot's head logits to BF16, brings them to the host and
    /// appends each slot's code: sampled with its engine, else the greedy
    /// one (the first maximum).
    fn sample_host_logits(
        &mut self,
        batch: usize,
        vocab: usize,
        samplings: &[SamplingOptions],
        randoms: &mut [&mut Mt19937],
        frames: &mut [Vec<u32>],
    ) -> Result<(), String> {
        let Self { device, batch: b, candidate_scratch, .. } = self;
        let stream = &device.stream;
        k::round_bf16_in_place(stream, b.logits.slice_mut(0..batch * vocab), batch * vocab)
            .map_err(launch)?;
        stream
            .download_async_front(b.logits.slice(0..batch * vocab), &mut b.host_logits)
            .map_err(hip("hipMemcpyAsync batched predictor logits"))?;
        let logits = b.host_logits.host().map_err(hip("hipStreamSynchronize batched predictor"))?;
        for (index, frame) in frames.iter_mut().enumerate() {
            let row = &logits[index * vocab..(index + 1) * vocab];
            let code = if samplings[index].predictor_sample {
                candidate_scratch.clear();
                candidate_scratch.extend(
                    row.iter()
                        .enumerate()
                        .map(|(token, &score)| TokenScore { token: token as u32, score }),
                );
                let sampling = &samplings[index];
                sample_codec(
                    candidate_scratch,
                    sampling.predictor_top_k,
                    sampling.predictor_top_p,
                    sampling.predictor_temperature,
                    Some(&mut *randoms[index]),
                )?
            } else {
                let mut best: Option<(u32, f32)> = None;
                for (token, &value) in row.iter().enumerate() {
                    if !value.is_finite() {
                        return Err("Qwen3-TTS batched predictor produced non-finite logit".into());
                    }
                    if best.is_none_or(|(_, score)| value > score) {
                        best = Some((token as u32, value));
                    }
                }
                best.map_or(0, |(token, _)| token)
            };
            frame.push(code);
        }
        Ok(())
    }

    /// `DecodeCodeFramesBatch`: feeds every slot's complete frame back into
    /// the talker at the slot's position, growing a slot above 0 that is
    /// full; a lone slot 0 takes [`Talker::decode_code_frame`].
    pub fn decode_code_frames_batch(
        &mut self,
        slots: &[usize],
        frames: &[&[u32]],
        text_embeddings: &[&[f32]],
    ) -> Result<Vec<TalkerPrefillOutput>, String> {
        let batch = slots.len();
        if batch == 0
            || batch > MAX_BATCH_SLOTS
            || frames.len() != batch
            || text_embeddings.len() != batch
        {
            return Err("Qwen3-TTS batched decode arguments are invalid".into());
        }
        if batch == 1 && slots[0] == 0 {
            return Ok(vec![self.decode_code_frame(frames[0], text_embeddings[0])?]);
        }
        check_slots(slots, "Qwen3-TTS batched decode slot ids are invalid")?;
        let talker = &self.config.talker;
        let predictor_vocab = self.config.code_predictor.vocab_size;
        for (frame, text) in frames.iter().zip(text_embeddings) {
            if frame.len() != talker.num_code_groups as usize
                || text.len() != talker.hidden_size as usize
            {
                return Err("Qwen3-TTS batched decode frame shape is invalid".into());
            }
            for (group, &code) in frame.iter().enumerate() {
                let vocabulary = if group == 0 { talker.vocab_size } else { predictor_vocab };
                if code >= vocabulary {
                    return Err("Qwen3-TTS codec token is out of range".into());
                }
            }
        }
        let result = self.decode_frames_batched(slots, frames, text_embeddings);
        if result.is_err() {
            let _ = self.device.stream.synchronize();
        }
        result
    }

    fn decode_frames_batched(
        &mut self,
        slots: &[usize],
        frames: &[&[u32]],
        text_embeddings: &[&[f32]],
    ) -> Result<Vec<TalkerPrefillOutput>, String> {
        let batch = slots.len();
        let config = self.config.talker.clone();
        let groups = config.num_code_groups as usize;
        let hidden = config.hidden_size as usize;
        let vocab = config.vocab_size as usize;
        let maximum_tokens = self.maximum_tokens;
        let invalid = "Qwen3-TTS batched talker slot cache position is invalid";
        for &slot in slots {
            let cache_tokens = if slot == 0 {
                self.cache_tokens
            } else {
                self.extra_slots
                    .get(slot - 1)
                    .filter(|extra| extra.capacity != 0)
                    .ok_or("Qwen3-TTS batch slot was not prefilled")?
                    .cache_tokens
            };
            if cache_tokens == 0 || cache_tokens >= maximum_tokens {
                return Err(invalid.into());
            }
            if slot != 0 && cache_tokens >= self.extra_slots[slot - 1].capacity {
                self.grow_slot(slot, cache_tokens + 1)?;
            }
        }
        let Self { device, buffers, weights, cache, cache_tokens, extra_slots, batch: b, .. } =
            self;
        let stream = &device.stream;
        {
            let codes =
                b.host_codes.host_mut().map_err(hip("hipMemcpyAsync batched talker codes"))?;
            for (index, frame) in frames.iter().enumerate() {
                codes[index * groups..(index + 1) * groups].copy_from_slice(frame);
            }
            let rows = b.host_rows.host_mut().map_err(hip("hipMemcpyAsync batched talker text"))?;
            for (index, text) in text_embeddings.iter().enumerate() {
                rows[index * hidden..(index + 1) * hidden].copy_from_slice(text);
            }
        }
        stream
            .upload_indices_async(&mut b.host_codes, batch * groups, &mut buffers.code_ids)
            .map_err(hip("hipMemcpyAsync batched talker codes"))?;
        stream
            .upload_async_front(
                &mut b.host_rows,
                batch * hidden,
                buffers.feed_forward_output.slice_mut(0..batch * hidden),
            )
            .map_err(hip("hipMemcpyAsync batched talker text embeddings"))?;
        let tables = codec_tables(device, weights)?;
        k::codec_embedding_sum_per_frame(
            stream,
            &tables,
            buffers.codec_tables.as_mut_slice(),
            buffers.code_ids.slice(0..batch * groups),
            buffers.feed_forward_output.slice(0..batch * hidden),
            buffers.hidden.as_mut_slice(),
            batch,
            groups,
            hidden,
            CODEC_TABLE_ROWS,
        )
        .map_err(launch)?;
        let mut talker_slots =
            Self::talker_slots(cache, cache_tokens, maximum_tokens, extra_slots, slots)?;
        {
            let mut caches = SlotCaches {
                keys: Vec::with_capacity(batch),
                values: Vec::with_capacity(batch),
                positions: talker_slots.iter().map(|slot| *slot.cache_tokens as u32).collect(),
                capacities: talker_slots.iter().map(|slot| slot.capacity as u32).collect(),
                tokens_per_slot: 1,
            };
            for slot in &mut talker_slots {
                caches.keys.push(slot.cache.key.as_mut_slice());
                caches.values.push(slot.cache.value.as_mut_slice());
            }
            run_stack_batched(
                device,
                buffers,
                &weights.layers,
                &weights.final_norm,
                StackShape::talker(&config),
                &mut caches,
                Stack::Talker,
            )?;
        }
        gemv_decode(
            device,
            weights.codec_head,
            buffers.scratch.as_slice(),
            b.logits.as_mut_slice(),
            batch,
            vocab,
            hidden,
        )?;
        k::round_bf16_in_place(stream, b.logits.slice_mut(0..batch * vocab), batch * vocab)
            .map_err(launch)?;
        k::bf16_to_f32(
            stream,
            buffers.scratch.slice(0..batch * hidden),
            buffers.attention_output.slice_mut(0..batch * hidden),
            batch * hidden,
        )
        .map_err(launch)?;
        stream
            .download_async_front(
                buffers.attention_output.slice(0..batch * hidden),
                &mut b.host_hidden,
            )
            .map_err(hip("hipMemcpyAsync batched talker hidden"))?;
        stream
            .download_async_front(b.logits.slice(0..batch * vocab), &mut b.host_logits)
            .map_err(hip("hipMemcpyAsync batched talker logits"))?;
        let hiddens = b.host_hidden.host().map_err(hip("hipStreamSynchronize batched talker"))?;
        let logits = b.host_logits.host().map_err(hip("hipStreamSynchronize batched talker"))?;
        let outputs = (0..batch)
            .map(|index| TalkerPrefillOutput {
                logits: logits[index * vocab..(index + 1) * vocab].to_vec(),
                last_hidden: hiddens[index * hidden..(index + 1) * hidden].to_vec(),
                layer0_output: Vec::new(),
            })
            .collect();
        for slot in talker_slots {
            *slot.cache_tokens += 1;
        }
        Ok(outputs)
    }
}

/// `LaunchSamplePredictorToken` of every slot's head `head` logits into its
/// code `head + 1`, with its parameters and draw.
#[allow(clippy::too_many_arguments)]
fn sample_slots(
    device: &Device,
    b: &mut BatchBuffers,
    nonfinite: &mut DeviceBuffer<u32>,
    batch: usize,
    groups: usize,
    heads: usize,
    vocab: usize,
    head: usize,
) -> Result<(), String> {
    for index in 0..batch {
        let code = index * groups + head + 1;
        let route = k::sample_predictor_token(
            &device.stream,
            b.logits.slice(index * vocab..(index + 1) * vocab),
            vocab as u32,
            true,
            b.sample_params.slice(index * 4..index * 4 + 4),
            b.uniforms.slice(index * heads + head..index * heads + head + 1),
            b.frame_codes.slice_mut(code..code + 1),
            nonfinite.as_mut_slice(),
        )
        .map_err(launch)?;
        if !matches!(route, Launch::Launched) {
            return Err("Qwen3-TTS batched GPU predictor sampler failed".into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_slots_start_at_a_power_of_two_with_headroom() {
        // 135 prompt tokens + 32 -> 256 (the C++ test's Base fixture).
        assert_eq!(initial_extra_slot_capacity(135, 4096), 256);
        assert_eq!(initial_extra_slot_capacity(10, 4096), 128);
        assert_eq!(initial_extra_slot_capacity(96, 4096), 128);
        assert_eq!(initial_extra_slot_capacity(97, 4096), 256);
        assert_eq!(initial_extra_slot_capacity(100, 64), 64, "never above the context");
        assert_eq!(initial_extra_slot_capacity(300, 400), 400);
    }

    #[test]
    fn slots_grow_by_doubling_up_to_the_context() {
        assert_eq!(grown_capacity(256, 257, 4096), 512);
        assert_eq!(grown_capacity(128, 1000, 4096), 1024);
        assert_eq!(grown_capacity(64, 65, 100), 100);
        assert_eq!(grown_capacity(2048, 4096, 3000), 3000);
    }

    #[test]
    fn slot_ids_are_distinct_and_in_range() {
        assert!(check_slots(&[0, 3, 7], "bad").is_ok());
        assert!(check_slots(&[1, 1], "bad").is_err());
        assert!(check_slots(&[8], "bad").is_err());
    }
}
