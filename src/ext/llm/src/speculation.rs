//! Speculation: an engine drafts and verifies with the host's sampler, the
//! host chooses between rounds and shared passes and reports what they
//! emitted.

use gufo_core::sampling::{SamplerState, TokenLogprobs};
use gufo_core::text::{Result, Token};

use crate::head::{LogitHead, RowWant, sample_with_head};

/// What a round emitted.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Round {
    /// Emitted tokens in order; the host ends the step at the first stop
    /// token of a request that stops at them.
    pub tokens: Vec<Token>,
    /// One entry per token when the sampler's configuration asks for log
    /// probabilities, otherwise none.
    pub logprobs: Vec<TokenLogprobs>,
    /// The text each token streams, for an engine whose framing decides it
    /// (a stop token's is not read); none: the tokens' own bytes.
    pub pieces: Vec<Vec<u8>>,
    /// Verification passes the round ran (zero or one).
    pub verified: u32,
    pub drafted: u32,
    pub accepted: u32,
    /// Drafts copied from earlier text (prompt lookup) and how many of them
    /// were kept.
    pub lookup: u32,
    pub lookup_accepted: u32,
}

/// One state's round: from its frontier, at most `budget` tokens, every row
/// drawn by the request's sampler. The sampler is a working copy: the host
/// keeps only its draw state (the RNG and a deferred draw).
pub struct RoundLane<'a, S> {
    pub state: &'a mut S,
    pub budget: u32,
    pub sampler: &'a mut SamplerState,
    /// The request stops at the model's stop tokens (not `ignore_eos`).
    pub stop_at_eos: bool,
}

/// How rounds of concurrent requests share the device.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Concurrency {
    /// One call verifies the drafts of every lane, up to the engine's batch.
    Shared,
    /// A call takes one lane. Concurrent requests draft in turn, one round
    /// each, or decode one token each in a shared pass, by the policy.
    InTurn(TurnPolicy),
}

/// When concurrent requests draft in turn, one round each, instead of
/// decoding one token each in a shared pass: when their recent rounds emit
/// tokens faster than that pass does. The values are measured per model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnPolicy {
    /// Most requests that draft in turn.
    pub max_in_turn: usize,
    /// Tokens of its answer a request decodes in shared passes before it
    /// may draft in turn.
    pub shared_answer_tokens: u32,
    /// A shared pass of `w` requests before measurements, in seconds:
    /// `pass_seconds + per_request_seconds * (w - 1)`.
    pub pass_seconds: f64,
    pub per_request_seconds: f64,
    /// Weight of the newest measurement in a decayed mean.
    pub rate_weight: f64,
    /// Tokens per round toward which a request's mean drifts, by `drift`
    /// per shared pass, so it tries a round again now and then.
    pub optimistic_round_tokens: f64,
    pub drift: f64,
}

/// An engine's draft-and-verify rounds.
pub trait Speculation<S>: Send + Sync {
    /// Most tokens one round emits. Above one the engine drafts, and its
    /// decode steps emit several tokens (`multi_token_decode`).
    fn max_tokens(&self) -> u32;
    /// Rows past the frontier a round may write: its verified block.
    fn round_rows(&self) -> usize;
    fn concurrency(&self) -> Concurrency;
    /// One round of each lane, in one verification pass when there are
    /// several; a result per lane, in order. A failed lane's state needs a
    /// reset.
    fn rounds(&self, lanes: &mut [RoundLane<'_, S>]) -> Vec<Result<Round>>;
    /// The first token the lane's next round emits, as a round of it,
    /// without emitting it (`SelectNext`). For a first-token preview the
    /// lane's sampler is a copy the host drops, and the round draws the same
    /// token; in the single-token steps of an engine without a drafter it is
    /// the request's sampler, and [`Engine::decode`](crate::Engine::decode)
    /// runs the token. `None`: the engine previews nothing. Asked of engines
    /// that decode in rounds
    /// ([`EngineInfo::decode_in_rounds`](crate::EngineInfo::decode_in_rounds)).
    fn preview(&self, lane: &mut RoundLane<'_, S>) -> Result<Option<Round>> {
        let _ = lane;
        Ok(None)
    }
}

/// The host's sampler with the request's stop rule, as a round sees it that
/// only draws, keeps and defers.
pub trait Judge {
    /// What the sampler needs of the rows the round verifies.
    fn want(&self) -> RowWant;
    /// Draws from a row and advances the sampler's draw state.
    fn draw(&mut self, row: &[f32], head: &LogitHead) -> Result<Token>;
    /// The token is emitted and run.
    fn accept(&mut self, token: Token) -> Result<()>;
    /// The draw that rejected a draft opens the next round.
    fn defer(&mut self, token: Token) -> Result<()>;
    fn is_stop(&self, token: Token) -> bool;
    /// The request wants the rows of the emitted tokens (log
    /// probabilities).
    fn keep_rows(&self) -> bool;
}

/// A [`Judge`] over the host's sampler.
pub struct SamplerJudge<'a> {
    pub sampler: &'a mut SamplerState,
    pub is_stop: &'a dyn Fn(Token) -> bool,
    pub keep_rows: bool,
}

impl Judge for SamplerJudge<'_> {
    fn want(&self) -> RowWant {
        RowWant::for_sampler(self.sampler.config())
    }

    fn draw(&mut self, row: &[f32], head: &LogitHead) -> Result<Token> {
        sample_with_head(self.sampler, row, head)
    }

    fn accept(&mut self, token: Token) -> Result<()> {
        self.sampler.accept(token)
    }

    fn defer(&mut self, token: Token) -> Result<()> {
        self.sampler.defer_sample(token)
    }

    fn is_stop(&self, token: Token) -> bool {
        (self.is_stop)(token)
    }

    fn keep_rows(&self) -> bool {
        self.keep_rows
    }
}
