//! The talker's prompt-state caches (Gufo #1781): slot 0's last prompt with
//! its exact outputs, up to [`MAX_KV_SNAPSHOTS`] BF16 snapshots of prompt
//! KV, the static prompt rows and the reference codec embeddings of recent
//! voices. Only a whole, bit-identical prompt reuses KV state: a prefill
//! over fewer rows would project and round them differently from a cold
//! one, so a hit replays exactly what the prefill produced.

use gufo_hip::{Bf16, DeviceBuffer};

use super::{TalkerPrefillOutput, alloc, hip, k, launch};
use crate::prefix_cache::{common_prefix_rows, mru_find, mru_insert};

/// The reference codec embeddings kept (`kMaxCachedReferenceCodecs`).
const MAX_CACHED_REFERENCE_CODECS: usize = 8;

/// The bytes of reference codes and embeddings kept
/// (`kMaxCachedReferenceCodecBytes`): embeddings take 8 KiB a reference
/// frame on 1.7B, so a few long references cannot pin unbounded host memory.
const MAX_CACHED_REFERENCE_CODEC_BYTES: usize = 64 << 20;

/// The prompt KV snapshots kept on the device (`kMaxKvSnapshots`).
pub(super) const MAX_KV_SNAPSHOTS: usize = 4;

/// The prompt positions one snapshot holds (`kMaxSnapshotTokens`).
const MAX_SNAPSHOT_TOKENS: usize = 256;

/// The shared leading rows from which a new prompt counts as the voice and
/// instruction of a held snapshot (`kSnapshotShareThreshold`).
const SNAPSHOT_SHARE_THRESHOLD: usize = 12;

/// `ReferenceCodecCacheEntry`.
struct ReferenceCodecs {
    frames: usize,
    codes: Vec<u32>,
    embeddings: Vec<f32>,
}

/// `KvPrefixSnapshot`: the first `tokens` rows of a prompt and its talker
/// KV as BF16 bits, `[layers * kv_heads][tokens][head_dim]` in buffers of
/// whole 64-position steps; with the outputs of a prefill of exactly those
/// rows when `exact_tokens` is `tokens`.
struct KvPrefixSnapshot {
    prompt_embeddings: Vec<f32>,
    tokens: usize,
    key: DeviceBuffer<Bf16>,
    value: DeviceBuffer<Bf16>,
    exact_tokens: usize,
    exact_last_hidden: Vec<f32>,
    exact_logits: Vec<f32>,
}

/// `PendingKvSnapshot`: a snapshot whose copy is queued behind a prefill,
/// out of the list until the prefill's outputs are known.
#[derive(Default)]
pub(super) struct PendingKvSnapshot {
    target: Option<KvPrefixSnapshot>,
    /// Buffers the copy replaced, which this prefill's restore may still
    /// read; freed once the stream synchronized.
    retired: Option<[DeviceBuffer<Bf16>; 2]>,
    total_tokens: usize,
    snap_tokens: usize,
}

/// The caches; empty until the first prompt.
#[derive(Default)]
pub(super) struct PromptCache {
    /// Slot 0's last prompt (`cached_prompt_embeddings`): its KV holds
    /// `kv_tokens` of its rows, and a prefill of exactly `exact_tokens` rows
    /// gave `exact_last_hidden` and `exact_logits`.
    prompt_embeddings: Vec<f32>,
    kv_tokens: usize,
    exact_tokens: usize,
    exact_last_hidden: Vec<f32>,
    exact_logits: Vec<f32>,
    /// Most recently used first.
    snapshots: Vec<KvPrefixSnapshot>,
    /// The projected TTS BOS, EOS and pad rows; filled with the two codec
    /// rows below.
    pub(super) special: Vec<f32>,
    pub(super) codec_pad: Vec<f32>,
    pub(super) reference_bos: Vec<f32>,
    /// Most recently used first.
    reference_codecs: Vec<ReferenceCodecs>,
}

impl PromptCache {
    /// Slot 0's KV no longer holds a known prompt (a prefill starts or
    /// failed).
    pub(super) fn forget_slot0(&mut self) {
        self.kv_tokens = 0;
        self.exact_tokens = 0;
    }

    /// Slot 0's KV holds `prompt`, whose prefill gave `output`.
    pub(super) fn remember_slot0(
        &mut self,
        prompt: &[f32],
        tokens: usize,
        output: &TalkerPrefillOutput,
    ) {
        self.prompt_embeddings.clear();
        self.prompt_embeddings.extend_from_slice(prompt);
        self.kv_tokens = tokens;
        self.exact_tokens = tokens;
        self.exact_last_hidden.clone_from(&output.last_hidden);
        self.exact_logits.clone_from(&output.logits);
    }

    /// The outputs of slot 0's last prefill when `prompt` is that prompt,
    /// whose KV slot 0 still holds.
    pub(super) fn slot0_replay(
        &self,
        prompt: &[f32],
        tokens: usize,
        hidden: usize,
    ) -> (usize, Option<TalkerPrefillOutput>) {
        let in_place =
            common_prefix_rows(prompt, tokens, &self.prompt_embeddings, self.kv_tokens, hidden);
        let replay =
            (in_place == tokens && self.exact_tokens == tokens).then(|| TalkerPrefillOutput {
                logits: self.exact_logits.clone(),
                last_hidden: self.exact_last_hidden.clone(),
                layer0_output: Vec::new(),
            });
        (in_place, replay)
    }

    /// The snapshot that holds the whole of `prompt` with its exact outputs,
    /// if any shares more than `at_least` rows with it.
    fn exact_snapshot(
        &self,
        prompt: &[f32],
        tokens: usize,
        hidden: usize,
        at_least: usize,
    ) -> Option<usize> {
        let mut best = None;
        let mut best_match = 0;
        for (index, snapshot) in self.snapshots.iter().enumerate() {
            let matched = common_prefix_rows(
                prompt,
                tokens,
                &snapshot.prompt_embeddings,
                snapshot.tokens,
                hidden,
            );
            if matched > best_match {
                best_match = matched;
                best = Some(index);
            }
        }
        best.filter(|&index| {
            best_match == tokens
                && self.snapshots[index].exact_tokens == tokens
                && best_match > at_least
        })
    }

    /// Restores the snapshot of exactly `prompt` into `key` and `value`
    /// (`capacity` positions per layer and KV head) and moves it to the
    /// front; its outputs, or `None` when no snapshot holds the prompt or
    /// none shares more than `at_least` rows with it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn restore_exact(
        &mut self,
        stream: &gufo_hip::Stream,
        prompt: &[f32],
        tokens: usize,
        hidden: usize,
        at_least: usize,
        key: gufo_hip::DeviceSliceMut<'_, f32>,
        value: gufo_hip::DeviceSliceMut<'_, f32>,
        total_heads: usize,
        capacity: usize,
        head_dim: usize,
    ) -> Result<Option<TalkerPrefillOutput>, String> {
        let Some(index) = self.exact_snapshot(prompt, tokens, hidden, at_least) else {
            return Ok(None);
        };
        let snapshot = &self.snapshots[index];
        k::restore_kv_prefix_bf16(
            stream,
            snapshot.key.as_slice(),
            snapshot.value.as_slice(),
            key,
            value,
            total_heads,
            capacity,
            snapshot.tokens,
            tokens,
            head_dim,
        )
        .map_err(launch)?;
        stream.synchronize().map_err(hip("hipStreamSynchronize restore exact talker KV"))?;
        self.snapshots[..=index].rotate_right(1);
        let snapshot = &self.snapshots[0];
        Ok(Some(TalkerPrefillOutput {
            logits: snapshot.exact_logits.clone(),
            last_hidden: snapshot.exact_last_hidden.clone(),
            layer0_output: Vec::new(),
        }))
    }

    /// After [`PromptCache::restore_exact`] into slot 0: slot 0 holds the
    /// front snapshot's prompt.
    pub(super) fn adopt_front_snapshot(&mut self, tokens: usize) {
        let Some(snapshot) = self.snapshots.first() else {
            return;
        };
        self.prompt_embeddings.clone_from(&snapshot.prompt_embeddings);
        self.kv_tokens = tokens;
        self.exact_tokens = tokens;
        self.exact_last_hidden.clone_from(&snapshot.exact_last_hidden);
        self.exact_logits.clone_from(&snapshot.exact_logits);
    }

    /// `QueueKvSnapshot`: queues the copy of slot 0's KV after a prefill of
    /// `prompt` into a snapshot, unless a held snapshot already serves it.
    /// Everything that can fail (the device allocation) runs before the
    /// snapshot list changes, so a failed store leaves the cache as it was
    /// and the caller drops the store without failing the request.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn queue_kv_snapshot(
        &mut self,
        stream: &gufo_hip::Stream,
        prompt: &[f32],
        tokens: usize,
        hidden: usize,
        key_cache: &DeviceBuffer<f32>,
        value_cache: &DeviceBuffer<f32>,
        total_heads: usize,
        capacity: usize,
        head_dim: usize,
    ) -> Result<PendingKvSnapshot, String> {
        let snap_tokens = tokens.min(MAX_SNAPSHOT_TOKENS);
        if snap_tokens == 0 {
            return Ok(PendingKvSnapshot::default());
        }
        let kv_elements = total_heads * snap_tokens * head_dim;

        // Reuse an existing slot that shares the same voice/instruction
        // prefix so repeated turns in one voice do not evict other voices.
        let mut slot = None;
        let mut best_shared = SNAPSHOT_SHARE_THRESHOLD - 1;
        for (index, snapshot) in self.snapshots.iter().enumerate() {
            let shared = common_prefix_rows(
                prompt,
                snap_tokens,
                &snapshot.prompt_embeddings,
                snapshot.tokens,
                hidden,
            );
            if shared > best_shared {
                best_shared = shared;
                slot = Some(index);
            }
        }
        if let Some(index) = slot {
            let held = &self.snapshots[index];
            let served = best_shared == snap_tokens
                && held.tokens == snap_tokens
                && (tokens != snap_tokens || held.exact_tokens == tokens);
            let shares_prefix =
                best_shared >= SNAPSHOT_SHARE_THRESHOLD && held.tokens >= best_shared;
            // Another utterance with the same voice/instruction prefix: the
            // slot already holds the shared prefix, so promote it without
            // re-copying.
            if served
                || (shares_prefix && tokens != snap_tokens)
                || (shares_prefix && best_shared < snap_tokens.min(held.tokens))
            {
                self.snapshots[..=index].rotate_right(1);
                return Ok(PendingKvSnapshot::default());
            }
        }
        let victim = slot.or_else(|| {
            (self.snapshots.len() >= MAX_KV_SNAPSHOTS).then(|| self.snapshots.len() - 1)
        });
        let rows = prompt[..snap_tokens * hidden].to_vec();
        let alloc_tokens = MAX_SNAPSHOT_TOKENS.min(snap_tokens.div_ceil(64) * 64);
        let alloc_elements = total_heads * alloc_tokens * head_dim;
        let grow = victim.is_none_or(|index| self.snapshots[index].key.len() < kv_elements);
        let fresh = if grow {
            Some([alloc(stream, alloc_elements)?, alloc(stream, alloc_elements)?])
        } else {
            None
        };
        let mut pending = PendingKvSnapshot::default();
        let mut target = match (victim, fresh) {
            (Some(index), fresh) => {
                let mut target = self.snapshots.remove(index);
                if let Some([key, value]) = fresh {
                    pending.retired = Some([
                        std::mem::replace(&mut target.key, key),
                        std::mem::replace(&mut target.value, value),
                    ]);
                }
                target
            }
            (None, Some([key, value])) => KvPrefixSnapshot {
                prompt_embeddings: Vec::new(),
                tokens: 0,
                key,
                value,
                exact_tokens: 0,
                exact_last_hidden: Vec::new(),
                exact_logits: Vec::new(),
            },
            (None, None) => return Err("Qwen3-TTS KV snapshot has no buffers".into()),
        };
        target.prompt_embeddings = rows;
        target.tokens = snap_tokens;
        k::save_kv_prefix_bf16(
            stream,
            key_cache.as_slice(),
            value_cache.as_slice(),
            target.key.as_mut_slice(),
            target.value.as_mut_slice(),
            total_heads,
            capacity,
            snap_tokens,
            head_dim,
        )
        .map_err(launch)?;
        pending.target = Some(target);
        pending.total_tokens = tokens;
        pending.snap_tokens = snap_tokens;
        Ok(pending)
    }

    /// `CommitKvSnapshot`: after the prefill synchronized, the queued
    /// snapshot goes to the front with the prefill's outputs when it holds
    /// the whole prompt.
    pub(super) fn commit_kv_snapshot(
        &mut self,
        pending: PendingKvSnapshot,
        output: &TalkerPrefillOutput,
    ) {
        let Some(mut target) = pending.target else {
            return;
        };
        if pending.total_tokens == pending.snap_tokens {
            target.exact_tokens = pending.total_tokens;
            target.exact_last_hidden.clone_from(&output.last_hidden);
            target.exact_logits.clone_from(&output.logits);
        } else {
            target.exact_tokens = 0;
            target.exact_last_hidden.clear();
            target.exact_logits.clear();
        }
        self.snapshots.insert(0, target);
    }

    /// `GetOrBuildReferenceCodecEmbeddings`'s lookup: whether a recent
    /// reference had these codes, which then come first.
    pub(super) fn find_reference_codecs(&mut self, codes: &[u32], frames: usize) -> bool {
        mru_find(&mut self.reference_codecs, |entry| entry.frames == frames && entry.codes == codes)
            .is_some()
    }

    /// `GetOrBuildReferenceCodecEmbeddings`'s store: the embeddings of a new
    /// reference's codes come first.
    pub(super) fn insert_reference_codecs(
        &mut self,
        codes: &[u32],
        frames: usize,
        embeddings: Vec<f32>,
    ) {
        mru_insert(
            &mut self.reference_codecs,
            ReferenceCodecs { frames, codes: codes.to_vec(), embeddings },
            MAX_CACHED_REFERENCE_CODECS,
            MAX_CACHED_REFERENCE_CODEC_BYTES,
            |cached| {
                cached.codes.len() * size_of::<u32>() + cached.embeddings.len() * size_of::<f32>()
            },
        );
    }

    /// The embeddings of the most recent reference.
    pub(super) fn front_reference_codecs(&self) -> &[f32] {
        self.reference_codecs.first().map_or(&[], |entry| &entry.embeddings)
    }
}
