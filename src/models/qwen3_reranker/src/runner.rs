//! The model of `gufo serve rerank` (`runner.{hpp,cpp}`): the request's
//! text into the model card's prompt per document, the shared head of the
//! pairs, one request on the device at a time, and the sigmoid of each
//! pair's margin as its score.

use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gufo_ext_rerank::{
    CancellationCheck, EmbeddingPartType, RerankInfo, RerankInput, RerankModel,
    RerankRequestOptions, RerankScores, RerankStatus,
};

use crate::MODEL_ID;
use crate::engine::{Engine, EngineOptions, Failure, boundary_of};
use crate::prompt::{BuiltPrompt, DEFAULT_INSTRUCTION, MAX_PAIR_TOKENS, PromptBuilder};

/// Stable logistic function in f32 (`Sigmoid`).
pub fn sigmoid(m: f32) -> f32 {
    if m >= 0.0 {
        1.0 / (1.0 + (-m).exp())
    } else {
        let e = m.exp();
        e / (1.0 + e)
    }
}

/// The text of a query or document (`TextOf`): its parts joined; an error
/// naming the part for an image, video or audio part.
fn text_of(input: &RerankInput, what: &str) -> Result<String, String> {
    let mut text = String::new();
    for part in &input.content {
        let kind = match part.kind {
            EmbeddingPartType::Text => {
                text.push_str(&part.value);
                continue;
            }
            EmbeddingPartType::Image => "an image",
            EmbeddingPartType::Video => "a video",
            EmbeddingPartType::Audio => "an audio",
        };
        return Err(format!("{what} has {kind} part; Qwen3-Reranker scores text only"));
    }
    Ok(text)
}

/// A loaded Qwen3-Reranker (`Runner`).
pub struct Qwen3Reranker {
    info: RerankInfo,
    prompt: PromptBuilder,
    /// One request on the device at a time.
    engine: Mutex<Engine>,
    /// The engine's boundary marker, for the shared-prefix check outside
    /// the device lock.
    boundary_marker: Vec<u32>,
    lost: AtomicBool,
}

impl Qwen3Reranker {
    /// `CreateRunner`: loads the weights and the tokenizer onto the device.
    pub fn load(model_root: &Path) -> Result<Self, String> {
        let engine = Engine::create(model_root, EngineOptions::default()).map_err(|e| e.message)?;
        let prompt = PromptBuilder::load(model_root, engine.config().vocab as usize)?;
        Ok(Self {
            info: RerankInfo { model_id: MODEL_ID.to_owned() },
            prompt,
            boundary_marker: engine.options().boundary_marker.clone(),
            engine: Mutex::new(engine),
            lost: AtomicBool::new(false),
        })
    }

    /// Builds every document's pair on a few threads; the results come back
    /// in document order.
    fn build_all(&self, query: &str, instruction: &str, documents: &[String]) -> Vec<BuiltPrompt> {
        let threads = documents
            .len()
            .min(8)
            .min(std::thread::available_parallelism().map_or(1, std::num::NonZero::get));
        if threads <= 1 {
            return documents
                .iter()
                .map(|d| self.prompt.build(query, instruction, d, MAX_PAIR_TOKENS))
                .collect();
        }
        // Tokenizing is stateless, so the documents are built on a few
        // threads.
        let next = AtomicUsize::new(0);
        let mut built: Vec<Option<BuiltPrompt>> = vec![None; documents.len()];
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..threads)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= documents.len() {
                                break;
                            }
                            out.push((
                                i,
                                self.prompt.build(
                                    query,
                                    instruction,
                                    &documents[i],
                                    MAX_PAIR_TOKENS,
                                ),
                            ));
                        }
                        out
                    })
                })
                .collect();
            for worker in workers {
                // A worker that panicked leaves its documents unbuilt; they
                // are built below on this thread.
                if let Ok(results) = worker.join() {
                    for (i, prompt) in results {
                        built[i] = Some(prompt);
                    }
                }
            }
        });
        built
            .into_iter()
            .zip(documents)
            .map(|(prompt, d)| {
                prompt.unwrap_or_else(|| self.prompt.build(query, instruction, d, MAX_PAIR_TOKENS))
            })
            .collect()
    }
}

impl RerankModel for Qwen3Reranker {
    fn info(&self) -> &RerankInfo {
        &self.info
    }

    fn rerank(
        &self,
        query_input: &RerankInput,
        document_inputs: &[RerankInput],
        request: &RerankRequestOptions,
        is_cancelled: Option<&CancellationCheck>,
        out: &mut RerankScores,
        error: &mut String,
    ) -> RerankStatus {
        // Qwen3-Reranker reads text only: the parts of an input are joined,
        // and an image, video or audio part is refused.
        let query = match text_of(query_input, "the query") {
            Ok(query) => query,
            Err(message) => {
                *error = message;
                return RerankStatus::UnsupportedInput;
            }
        };
        let mut documents = Vec::with_capacity(document_inputs.len());
        for (i, input) in document_inputs.iter().enumerate() {
            match text_of(input, &format!("document {i}")) {
                Ok(text) => documents.push(text),
                Err(message) => {
                    *error = message;
                    return RerankStatus::UnsupportedInput;
                }
            }
        }
        if self.lost.load(Ordering::Acquire) {
            *error = "the device was lost after an earlier error; restart the service".into();
            return RerankStatus::DeviceLost;
        }
        if documents.is_empty() {
            *error = "no documents".into();
            return RerankStatus::InvalidInput;
        }
        out.token_counts.clear();
        let instruction = request.instruction.as_str();
        // A query and instruction that fill the pair leave no room for any
        // document: truncation would cut every document away and score the
        // query alone, so the request is refused whatever `truncate` says.
        let head = self.prompt.build(&query, instruction, "", MAX_PAIR_TOKENS);
        if head.truncated {
            *error = format!(
                "the query and instruction take {} tokens, which with the template leaves no \
                 room for a document within {MAX_PAIR_TOKENS} tokens",
                head.body_tokens
            );
            return RerankStatus::InvalidInput;
        }
        let built = self.build_all(&query, instruction, &documents);
        let mut seqs = Vec::with_capacity(built.len());
        for (i, prompt) in built.into_iter().enumerate() {
            // truncate false refuses a pair over 8,192 tokens, and truncate
            // true cuts the document tail like the model card's snippet.
            if prompt.truncated && !request.truncate {
                out.failed_index = i;
                *error = format!(
                    "document {i} exceeds {MAX_PAIR_TOKENS} tokens with the template; set \
                     truncate to cut its tail"
                );
                return RerankStatus::InputTooLong;
            }
            out.token_counts.push(prompt.ids.len());
            seqs.push(prompt.ids);
        }
        // Shared prefix: the template head through "<Document>:" tokenized
        // on its own. It is used only when every pair's ids start with
        // exactly those tokens (a cut inside it, or a merge across the
        // boundary, falls back to full prefill). Either way the scores are
        // the same bits (canonical tiling).
        let shared = {
            let instruction =
                if instruction.is_empty() { DEFAULT_INSTRUCTION } else { instruction };
            let head = format!("<Instruct>: {instruction}\n<Query>: {query}\n<Document>:");
            let mut pre = self.prompt.prefix_ids().to_vec();
            pre.extend(self.prompt.encode_text(&head));
            let ok = seqs.iter().all(|q| {
                q.len() > pre.len()
                    && q[..pre.len()] == pre[..]
                    && boundary_of(&self.boundary_marker, q) == pre.len()
            });
            if ok { pre.len() } else { 0 }
        };
        // Tokenizing a large request takes a while; a request cancelled
        // meanwhile stops before it uses the device.
        if is_cancelled.is_some_and(|cancelled| cancelled()) {
            return RerankStatus::Cancelled;
        }
        let cancelled = is_cancelled.map(|c| move || c());
        // One request on the device at a time.
        let mut engine = match self.engine.lock() {
            Ok(engine) => engine,
            Err(poisoned) => poisoned.into_inner(),
        };
        let result =
            engine.score(&seqs, cancelled.as_ref().map(|c| c as &dyn Fn() -> bool), shared);
        drop(engine);
        match result {
            Ok(scores) => {
                out.scores = scores.iter().map(|s| sigmoid(s.margin)).collect();
                RerankStatus::Ok
            }
            Err(e) => {
                *error = e.message;
                match e.failure {
                    Failure::Cancelled => RerankStatus::Cancelled,
                    Failure::Invalid => RerankStatus::InvalidInput,
                    Failure::Failed => RerankStatus::Failed,
                    Failure::DeviceLost => {
                        self.lost.store(true, Ordering::Release);
                        RerankStatus::DeviceLost
                    }
                }
            }
        }
    }

    fn device_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_is_the_stable_logistic() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(-200.0), 0.0);
        assert_eq!(sigmoid(200.0), 1.0);
        assert_eq!(sigmoid(2.0).to_bits(), (1.0f32 / (1.0 + (-2.0f32).exp())).to_bits());
        assert_eq!(sigmoid(-2.0).to_bits(), ((-2.0f32).exp() / (1.0 + (-2.0f32).exp())).to_bits());
    }

    #[test]
    fn only_text_parts_are_scored() {
        let mut input = RerankInput::text("a");
        input.content.push(gufo_ext_rerank::EmbeddingPart::text("b"));
        assert_eq!(text_of(&input, "the query").unwrap(), "ab");
        input.content.push(gufo_ext_rerank::EmbeddingPart {
            kind: EmbeddingPartType::Image,
            value: "data:".into(),
        });
        assert_eq!(
            text_of(&input, "document 3").unwrap_err(),
            "document 3 has an image part; Qwen3-Reranker scores text only"
        );
    }
}
