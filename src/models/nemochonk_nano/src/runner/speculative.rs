//! Drafts and their verification (`nemochonk_speculative.cpp` with the core
//! verifier it runs under): the tokens after a round's first come from an
//! earlier occurrence of the context's end or from the MTP head, one pass
//! runs them all, and the request's sampler keeps those it agrees with. The
//! token after the last kept one is selected with them and stays pending.
//!
//! A verified row has the bytes of a one-token decode, and a sampled draft
//! is kept with the probability that leaves the target's distribution
//! (lossless rejection sampling), so drafts change no output.

use gufo_core::sampling::{SamplerState, SamplingConfig, TokenLogprobs, collect_logprobs, uniform};
use gufo_core::text::{Error, Result, Token};
use gufo_ext_llm::{RoundLane, Tokenizer};

use crate::config::Config;
use crate::engine::{DRAFT_DEPTH, DRAFT_GATE, Engine, LOOKUP_DEPTH, MAX_BATCH_ROWS, Session, Tree};

use super::prompt::Text;
use super::state::{NemoChonkState, engine_error};

/// Most sessions of one pass that draft (`kDraftBatchSessions`): in a wider
/// batch the drafts' rows cost more than they save.
pub(super) const DRAFTING_SESSIONS: usize = 2;
/// A sampled draft is drawn from this many of the head's best tokens
/// (`kSampledCandidates`).
const CANDIDATES: usize = 32;
/// The shortest and the longest end of the context a lookup matches, and
/// how far back it searches (`kLookup*`).
const LOOKUP_MIN_MATCH: usize = 8;
const LOOKUP_MAX_MATCH: usize = 32;
const LOOKUP_WINDOW: usize = 16_384;
/// A match this long drafts more tokens.
const LOOKUP_LONG: usize = 16;

/// A lane whose first token is selected but not run.
pub(super) struct Opened<'r, 'a> {
    pub round: &'r mut RoundLane<'a, NemoChonkState>,
    pub first: Token,
    /// Tokens the round may select after the first.
    pub budget: usize,
}

/// What a verification tells of the tokens after a round's first.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Verdict {
    pub drafted: usize,
    /// The drafts the request keeps, in order.
    pub accepted: Vec<Token>,
    /// The token after them, selected but not run.
    pub next: Token,
    /// Of the accepted tokens and the next, if the request asks for them.
    pub logprobs: Vec<TokenLogprobs>,
    /// The verified row the session stands after.
    row: usize,
}

/// Drafts after a token.
#[derive(Debug, Default, PartialEq)]
struct Draft {
    tokens: Vec<Token>,
    /// What each was drawn from; none for greedy drafts.
    candidates: Vec<Candidates>,
}

/// The distribution of a sampled draft over the tokens it could have been.
#[derive(Debug, PartialEq)]
struct Candidates {
    ids: Vec<Token>,
    probabilities: Vec<f32>,
    /// The drawn token's.
    drawn: f32,
}

/// The rows a session verifies: its token, then drafts.
struct Block {
    rows: Vec<i32>,
    tree: Tree,
    draft: Draft,
}

/// Runs each lane's first token and drafts after it in one pass of up to
/// eight sessions; each session then stands after its last kept token, with
/// that token's logits. A lane that fails alone leaves the others' verdicts
/// valid; an error of the pass is every lane's.
pub(super) fn verify(
    engine: &mut Engine,
    text: &Text,
    vocab: usize,
    max_drafts: usize,
    lanes: &mut [Opened<'_, '_>],
) -> Result<Vec<Result<Verdict>>> {
    let verdicts = verify_lanes(engine, text, vocab, max_drafts, lanes);
    // What a failed lane left unaccepted would refuse the next step.
    engine.abandon_verify();
    verdicts
}

fn verify_lanes(
    engine: &mut Engine,
    text: &Text,
    vocab: usize,
    max_drafts: usize,
    lanes: &mut [Opened<'_, '_>],
) -> Result<Vec<Result<Verdict>>> {
    let alone = lanes.len() == 1;
    // Rows of each session's drafts and token, or its token alone.
    let width = if lanes.len() <= DRAFTING_SESSIONS { MAX_BATCH_ROWS / lanes.len() } else { 1 };
    let mut blocks = Vec::with_capacity(lanes.len());
    let mut screen = Some(0.0f32);
    for lane in &mut *lanes {
        let (first, sampler) = (lane.first as i32, &mut *lane.round.sampler);
        let session = &mut lane.round.state.session;
        let greedy = sampler.config().can_use_unmodified_argmax();
        let mut block = None;
        if alone && greedy && sampler.config().logprobs.is_none() && lane.budget >= 4 {
            block = branch(engine, session, first)?;
        }
        blocks.push(match block {
            Some(block) => block,
            None => {
                let drafts = max_drafts.min(lane.budget.min(width).saturating_sub(1));
                let draft = propose(engine, session, first, drafts, sampler, vocab)?;
                let rows = std::iter::once(first).chain(draft.tokens.iter().map(|&t| t as i32));
                Block { rows: rows.collect(), tree: Tree::Chain, draft }
            }
        });
        // One margin for the pass: the widest of its sessions'.
        screen = screen.zip(screen_margin(sampler)).map(|(a, b)| a.min(b));
    }

    let tokens: Vec<&[i32]> = blocks.iter().map(|block| block.rows.as_slice()).collect();
    let tree = if alone { blocks[0].tree } else { Tree::Chain };
    for lane in &mut *lanes {
        lane.round.state.has_logits = false;
    }
    let mut sessions: Vec<&mut Session> =
        lanes.iter_mut().map(|lane| &mut lane.round.state.session).collect();
    engine.verify(&mut sessions, &tokens, screen, tree).map_err(engine_error)?;
    let count = tokens.iter().map(|tokens| tokens.len()).sum();
    let maxima = engine.step_maxima(count).map_err(engine_error)?;

    let mut verdicts = Vec::with_capacity(lanes.len());
    let mut row0 = 0;
    for (lane, block) in lanes.iter_mut().zip(&blocks) {
        let count = block.rows.len();
        let mut rows = VerifiedRows { engine: &mut *engine, row0, count, vocab, read: false };
        let verdict = best_tokens(&maxima[row0..row0 + count], &mut rows).and_then(|best| {
            let is_stop = |token| text.is_stop(token);
            match block.tree {
                Tree::Chain => judge(&block.draft, &best, &mut rows, lane.round.sampler, is_stop),
                tree => Ok(judge_branches(&block.rows, tree, &best, is_stop)),
            }
        });
        if let Ok(verdict) = &verdict {
            let session = &mut lane.round.state.session;
            engine.accept_tree(session, verdict.row).map_err(engine_error)?;
            engine.set_frontier_logits(session, row0 + verdict.row).map_err(engine_error)?;
            lane.round.state.has_logits = true;
        }
        verdicts.push(verdict);
        row0 += count;
    }
    engine.synchronize().map_err(engine_error)?;
    Ok(verdicts)
}

/// Whether more than the target's best token decides a row
/// (`PreparedStep::sampled`).
fn needs_sampler(config: &SamplingConfig) -> bool {
    config.uses_random_sampling()
        || config.penalties_enabled()
        || config.constraint.is_some()
        || config.reasoning_budget.is_some()
}

/// How far below a row's maximum the sampler can still take a token
/// (`NemoChonkSampledScreen`): 0 for one that reads only the best token,
/// `None` when every logit can matter.
fn screen_margin(sampler: &SamplerState) -> Option<f32> {
    let config = sampler.config();
    if !needs_sampler(config) && config.logprobs.is_none() {
        return Some(0.0);
    }
    // Min-p alone keeps the tokens within T ln(min_p) of the maximum.
    let min_p_alone = config.temperature > 0.0
        && config.logprobs.is_none()
        && config.min_p > 0.0
        && config.top_p >= 1.0
        && config.min_keep <= 1
        && !config.penalties_enabled()
        && config.constraint.is_none()
        && sampler.forced_token().is_none();
    let distance = config.temperature * config.min_p.ln();
    // The sampler's threshold is in f64: slack for the rounding here.
    (min_p_alone && distance.is_finite()).then(|| distance - 1e-3 * (1.0 + distance.abs()))
}

/// The session's last tokens with `first` after them, as far back as a
/// lookup searches; `None` while its history is not known.
fn context(session: &Session, first: i32) -> Option<Vec<i32>> {
    let history = session.history();
    let known = history.len() == session.position();
    known.then(|| {
        let start = (history.len() + 1).saturating_sub(LOOKUP_WINDOW);
        let mut context = history[start..].to_vec();
        context.push(first);
        context
    })
}

/// The tokens that followed the context's end where it occurred before
/// (`LookupDrafts`): its longest match, the latest of equal ones, `depth`
/// tokens or after a long match up to `long_depth`.
fn lookup(context: &[i32], depth: usize, long_depth: usize) -> &[i32] {
    let n = context.len();
    if depth == 0 || n < LOOKUP_MIN_MATCH + depth + 1 {
        return &[];
    }
    let (mut longest, mut after) = (0, n);
    for end in (LOOKUP_MIN_MATCH..=n - depth).rev() {
        let pairs = context[..end].iter().rev().zip(context.iter().rev());
        let matched = pairs.take(LOOKUP_MAX_MATCH).take_while(|(a, b)| a == b).count();
        if matched >= LOOKUP_MIN_MATCH && matched > longest {
            (longest, after) = (matched, end);
            if matched == LOOKUP_MAX_MATCH {
                break;
            }
        }
    }
    let depth = if longest >= LOOKUP_LONG { long_depth } else { depth };
    &context[after..n.min(after + depth)]
}

/// Up to `max_drafts` tokens after `first` (`NemoChonkMtpDraftBackend`):
/// looked up, or the MTP head's, a further one only after one it gives at
/// least [`DRAFT_GATE`]. The drafts of a request that draws its tokens are
/// drawn too, with its sampler's random numbers.
fn propose(
    engine: &mut Engine,
    session: &mut Session,
    first: i32,
    max_drafts: usize,
    sampler: &mut SamplerState,
    vocab: usize,
) -> Result<Draft> {
    let mut draft = Draft::default();
    let pos = session.position();
    // The head's row before the position needs exact rows below it.
    if max_drafts == 0 || pos == 0 || session.mtp_rows() + 1 != pos {
        return Ok(draft);
    }
    let random = sampler.config().uses_random_sampling();
    let temperature = sampler.config().temperature;
    let room = max_drafts.min(engine.max_context().saturating_sub(pos + 1));
    let depth = room.min(DRAFT_DEPTH);
    if let Some(context) = context(session, first) {
        let found = lookup(&context, depth, room.min(LOOKUP_DEPTH));
        if !found.is_empty() {
            draft.tokens = found.iter().map(|&token| token as Token).collect();
            if random {
                // Certain drafts: verification stays exact.
                let certain =
                    |&id| Candidates { ids: vec![id], probabilities: vec![1.0], drawn: 1.0 };
                draft.candidates = draft.tokens.iter().map(certain).collect();
            }
            return Ok(draft);
        }
    }
    let token = |id: i32| Token::try_from(id).ok().filter(|&id| (id as usize) < vocab);
    let mut last = first;
    for step in 0..depth {
        let (drafted, probability) = if random {
            let (ids, logits) =
                engine.draft_top(session, last, step, CANDIDATES).map_err(engine_error)?;
            let ids: Option<Vec<Token>> = ids.into_iter().map(token).collect();
            let Some(ids) = ids.filter(|_| logits[0].is_finite()) else {
                break;
            };
            let (drafted, candidates) =
                draw(ids, &logits, temperature, sampler.mutable_rng_state());
            let probability = candidates.drawn;
            draft.candidates.push(candidates);
            (drafted, probability)
        } else {
            let pick = engine.draft_greedy(session, last, step).map_err(engine_error)?;
            let Some(drafted) = token(pick.token) else {
                break;
            };
            (drafted, pick.prob)
        };
        draft.tokens.push(drafted);
        last = drafted as i32;
        if probability < DRAFT_GATE {
            break;
        }
    }
    Ok(draft)
}

/// Draws one of `ids`, whose `logits` stand best first, at `temperature`.
fn draw(ids: Vec<Token>, logits: &[f32], temperature: f32, rng: &mut u64) -> (Token, Candidates) {
    let best = logits[0];
    let weight = |&logit: &f32| {
        let finite = logit.is_finite();
        if finite { (f64::from(logit - best) / f64::from(temperature)).exp() } else { 0.0 }
    };
    let weights: Vec<f64> = logits.iter().map(weight).collect();
    let total: f64 = weights.iter().sum();
    let point = uniform(rng) * total;
    let mut below = 0.0;
    let drawn = weights.iter().position(|weight| {
        below += weight;
        point < below
    });
    let drawn = drawn.unwrap_or(weights.len() - 1);
    let probabilities: Vec<f32> = weights.iter().map(|weight| (weight / total) as f32).collect();
    (ids[drawn], Candidates { drawn: probabilities[drawn], ids, probabilities })
}

/// Four rows for a greedy session that decodes alone
/// (`TryVerifyGreedyTree`): the token, the head's best two drafts and,
/// where the head expects most of it, a third or the second best of either.
/// `None` where they do not fit or a lookup drafts more.
fn branch(engine: &mut Engine, session: &mut Session, first: i32) -> Result<Option<Block>> {
    const TOP: usize = 8;
    let pos = session.position();
    if pos == 0 || session.mtp_rows() + 1 != pos || pos + 4 > engine.max_context() {
        return Ok(None);
    }
    if let Some(context) = context(session, first)
        && !lookup(&context, DRAFT_DEPTH, LOOKUP_DEPTH).is_empty()
    {
        return Ok(None);
    }
    let (ids0, logits0) = engine.draft_top(session, first, 0, TOP).map_err(engine_error)?;
    let (ids1, logits1) = engine.draft_top(session, ids0[0], 1, TOP).map_err(engine_error)?;
    let tree = fourth_row(best_two(&logits0), best_two(&logits1));
    let last = match tree {
        Tree::Chain => engine.draft_greedy(session, ids1[0], 2).map_err(engine_error)?.token,
        Tree::SecondFirstDraft => ids0[1],
        Tree::SecondSecondDraft => ids1[1],
    };
    let rows = vec![first, ids0[0], ids1[0], last];
    let draft = match tree {
        Tree::Chain => Draft {
            tokens: rows[1..].iter().map(|&token| token as Token).collect(),
            candidates: Vec::new(),
        },
        _ => Draft::default(),
    };
    Ok(Some(Block { rows, tree, draft }))
}

/// The probabilities of the first two of `logits`, which stand best first,
/// among them all.
fn best_two(logits: &[f32]) -> [f32; 2] {
    let best = logits.iter().copied().fold(logits[0], f32::max);
    let weight = |logit: f32| f64::from(logit - best).exp();
    let total: f64 = logits.iter().map(|&logit| weight(logit)).sum();
    [(weight(logits[0]) / total) as f32, (weight(logits[1]) / total) as f32]
}

/// What the fourth row is worth most as, given the probabilities of the two
/// best first and second drafts.
fn fourth_row(first: [f32; 2], second: [f32; 2]) -> Tree {
    let third = first[0] * second[0] * 0.45;
    let (second_first, second_second) = (first[1], first[0] * second[1]);
    if second_first >= second_second && second_first >= third {
        Tree::SecondFirstDraft
    } else if second_second >= third {
        Tree::SecondSecondDraft
    } else {
        Tree::Chain
    }
}

/// The verified rows' logits on the host.
trait Logits {
    /// Row `row` without the padding after the vocabulary.
    fn row(&mut self, row: usize) -> Result<&[f32]>;
}

/// The rows of one session in the engine's pass, copied when the first is
/// read.
struct VerifiedRows<'a> {
    engine: &'a mut Engine,
    row0: usize,
    count: usize,
    vocab: usize,
    read: bool,
}

impl Logits for VerifiedRows<'_> {
    fn row(&mut self, row: usize) -> Result<&[f32]> {
        if !self.read {
            self.engine.download_rows(self.row0, self.count).map_err(engine_error)?;
            self.read = true;
        }
        let rows = self.engine.host_rows().map_err(engine_error)?;
        let start = row * Config::VOCAB as usize;
        Ok(&rows[start..start + self.vocab])
    }
}

/// Each row's best token (`Predictions`): the device's, or where that is
/// padding the vocabulary's.
fn best_tokens(maxima: &[(i32, f32)], rows: &mut VerifiedRows<'_>) -> Result<Vec<Token>> {
    let mut best = Vec::with_capacity(maxima.len());
    for (i, &(token, value)) in maxima.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::runtime("NemoChonk logits are not finite"));
        }
        best.push(match Token::try_from(token) {
            Ok(token) if (token as usize) < rows.vocab => token,
            _ => {
                let row = rows.row(i)?;
                let first_best = |best, i| if row[i] > row[best] { i } else { best };
                (0..row.len()).fold(0, first_best) as Token
            }
        });
    }
    Ok(best)
}

/// Keeps the drafts the request would have selected itself and selects the
/// token after them (`ProcessVerificationChunk`). `best`: each row's best
/// token.
fn judge(
    draft: &Draft,
    best: &[Token],
    rows: &mut impl Logits,
    sampler: &mut SamplerState,
    is_stop: impl Fn(Token) -> bool,
) -> Result<Verdict> {
    let sampled = needs_sampler(sampler.config());
    let random = sampler.config().uses_random_sampling();
    let mut accepted = 0;
    let next = loop {
        let drafted = draft.tokens.get(accepted).copied();
        let kept = match drafted.zip(draft.candidates.get(accepted)) {
            // Rejection sampling against what the draft was drawn from.
            Some((drafted, from)) if random => {
                let target = sampler.distribution(rows.row(accepted)?)?;
                let keep = sampler.uniform() * f64::from(from.drawn) < target.probability(drafted);
                if !keep {
                    let rng = sampler.mutable_rng_state();
                    break target.sample_residual(&from.ids, &from.probabilities, rng)?;
                }
                drafted
            }
            _ => {
                let token = if sampled {
                    select(best[accepted], accepted, rows, sampler)?
                } else {
                    best[accepted]
                };
                if drafted != Some(token) {
                    break token;
                }
                token
            }
        };
        // A stop token ends the request: it is no draft to go on from.
        if is_stop(kept) {
            break kept;
        }
        if sampled {
            sampler.accept(kept)?;
        }
        accepted += 1;
    };
    let accepted = draft.tokens[..accepted].to_vec();
    let mut logprobs = Vec::new();
    if let Some(count) = sampler.config().logprobs {
        for (row, &token) in accepted.iter().chain([&next]).enumerate() {
            logprobs.extend(collect_logprobs(rows.row(row)?, token, Some(count))?);
        }
    }
    Ok(Verdict { drafted: draft.tokens.len(), row: accepted.len(), accepted, next, logprobs })
}

/// The sampler's token of a row whose best is `best`.
fn select(
    best: Token,
    row: usize,
    rows: &mut impl Logits,
    sampler: &mut SamplerState,
) -> Result<Token> {
    if sampler.can_select_argmax(best, false)? { Ok(best) } else { sampler.sample(rows.row(row)?) }
}

/// [`judge`] for the four rows of a greedy session whose last one is an
/// alternative of an earlier draft.
fn judge_branches(
    rows: &[i32],
    tree: Tree,
    best: &[Token],
    is_stop: impl Fn(Token) -> bool,
) -> Verdict {
    let agrees =
        |row: usize, draft: usize| best[row] == rows[draft] as Token && !is_stop(best[row]);
    let mut accepted = Vec::new();
    let mut row = 0;
    if agrees(0, 1) {
        (accepted, row) = (vec![best[0]], 1);
        if agrees(1, 2) {
            accepted.push(best[1]);
            row = 2;
        } else if tree == Tree::SecondSecondDraft && agrees(1, 3) {
            accepted.push(best[1]);
            row = 3;
        }
    } else if tree == Tree::SecondFirstDraft && agrees(0, 3) {
        (accepted, row) = (vec![best[0]], 3);
    }
    Verdict { drafted: 2, accepted, next: best[row], logprobs: Vec::new(), row }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of five tokens.
    struct Host(Vec<[f32; 5]>);

    impl Logits for Host {
        fn row(&mut self, row: usize) -> Result<&[f32]> {
            Ok(&self.0[row])
        }
    }

    fn sampler(config: SamplingConfig) -> SamplerState {
        SamplerState::new(config, &[]).unwrap()
    }

    fn greedy_draft(tokens: &[Token]) -> Draft {
        Draft { tokens: tokens.to_vec(), candidates: Vec::new() }
    }

    fn certain(token: Token) -> Draft {
        let from = Candidates { ids: vec![token], probabilities: vec![1.0], drawn: 1.0 };
        Draft { tokens: vec![token], candidates: vec![from] }
    }

    #[test]
    fn lookups_take_the_longest_match_and_the_latest_of_equal_ones() {
        let phrase: Vec<i32> = (10..18).collect();
        let with = |parts: &[&[i32]]| parts.concat();
        // Too short a match, too short a context.
        assert!(lookup(&with(&[&phrase[1..], &[1, 2, 3, 4, 5], &phrase[1..]]), 3, 7).is_empty());
        assert!(lookup(&phrase, 3, 7).is_empty());
        // Two matches of eight: the later one's continuation.
        let twice = with(&[&phrase, &[1, 2, 3, 4], &phrase, &[5, 6, 7, 8], &phrase]);
        assert_eq!(lookup(&twice, 3, 7), [5, 6, 7]);
        // The earlier match is longer.
        let longer = with(&[&[9], &phrase, &[1, 2, 3, 4], &phrase, &[5, 6, 7, 8, 9], &phrase]);
        assert_eq!(lookup(&longer, 3, 7), [1, 2, 3]);
        // A long match drafts more, up to the context's end.
        let long: Vec<i32> = (20..36).collect();
        let long = with(&[&long, &[1, 2, 3, 4], &long]);
        assert_eq!(lookup(&long, 3, 7), [1, 2, 3, 4, 20, 21, 22]);
        assert_eq!(lookup(&[7; 20], 3, 7), [7, 7, 7]);
        assert!(lookup(&twice, 0, 0).is_empty());
    }

    #[test]
    fn the_fourth_row_goes_where_the_head_expects_most() {
        assert_eq!(fourth_row([0.9, 0.05], [0.9, 0.05]), Tree::Chain);
        assert_eq!(fourth_row([0.5, 0.4], [0.9, 0.05]), Tree::SecondFirstDraft);
        assert_eq!(fourth_row([0.9, 0.05], [0.5, 0.4]), Tree::SecondSecondDraft);
        let [first, second] = best_two(&[2.0, 1.0, f32::NEG_INFINITY]);
        assert!((first - 0.731_058_6).abs() < 1e-6 && (second - 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn greedy_drafts_are_kept_up_to_the_first_other_token_or_a_stop() {
        let mut rows = Host(Vec::new());
        let mut verdict = |drafts: &[Token], best: &[Token]| {
            let mut sampler = sampler(SamplingConfig::default());
            judge(&greedy_draft(drafts), best, &mut rows, &mut sampler, |t| t == 4).unwrap()
        };
        let all = verdict(&[1, 2], &[1, 2, 3]);
        assert_eq!((all.drafted, all.accepted, all.next, all.row), (2, vec![1, 2], 3, 2));
        let one = verdict(&[1, 2], &[1, 0, 3]);
        assert_eq!((one.accepted, one.next, one.row), (vec![1], 0, 1));
        let stop = verdict(&[1, 4, 2], &[1, 4, 2, 3]);
        assert_eq!((stop.accepted, stop.next, stop.row), (vec![1], 4, 1));
        let none = verdict(&[], &[2]);
        assert_eq!((none.drafted, none.accepted, none.next), (0, vec![], 2));
    }

    #[test]
    fn penalties_judge_each_row_after_the_drafts_before_it() {
        let config = SamplingConfig { presence_penalty: 2.0, ..SamplingConfig::default() };
        // Token 1 leads both rows; once kept, its penalty lets 2 win.
        let row = [0.0, 3.0, 2.0, 0.0, 0.0];
        let mut rows = Host(vec![row, row]);
        let verdict =
            judge(&greedy_draft(&[1]), &[1, 1], &mut rows, &mut sampler(config), |_| false);
        let verdict = verdict.unwrap();
        assert_eq!((verdict.accepted, verdict.next), (vec![1], 2));
    }

    #[test]
    fn a_sampled_draft_is_kept_as_often_as_the_target_draws_it() {
        let config = |seed| SamplingConfig { temperature: 1.0, seed, ..SamplingConfig::default() };
        let row = [0.0, 1.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let mut kept = 0;
        for seed in 1..=2000 {
            let mut rows = Host(vec![row, row]);
            let mut sampler = sampler(config(seed));
            let verdict = judge(&certain(1), &[1, 1], &mut rows, &mut sampler, |_| false).unwrap();
            if verdict.accepted == [1] {
                kept += 1;
            } else {
                // What is left of the target without the draft.
                assert_eq!((verdict.accepted.len(), verdict.next, verdict.row), (0, 0, 0));
            }
        }
        // The target's probability of token 1 is 0.731.
        assert!((1380..=1540).contains(&kept), "{kept}");
    }

    #[test]
    fn draws_follow_the_tempered_candidates() {
        let (mut rng, mut firsts) = (7, 0);
        for _ in 0..2000 {
            let (token, from) = draw(vec![5, 6, 7], &[1.0, 0.0, f32::NEG_INFINITY], 0.5, &mut rng);
            assert_eq!(from.probabilities[2], 0.0);
            assert_eq!(
                from.drawn,
                from.probabilities[from.ids.iter().position(|&i| i == token).unwrap()]
            );
            firsts += u32::from(token == 5);
        }
        // exp(2) / (1 + exp(2)) = 0.881.
        assert!((1700..=1820).contains(&firsts), "{firsts}");
    }

    #[test]
    fn log_probabilities_cover_the_kept_drafts_and_the_next_token() {
        let config = SamplingConfig { logprobs: Some(1), ..SamplingConfig::default() };
        let mut rows = Host(vec![[0.0, 3.0, 2.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0, 0.0]]);
        let verdict =
            judge(&greedy_draft(&[1]), &[1, 0], &mut rows, &mut sampler(config), |_| false);
        let of: Vec<Token> =
            verdict.unwrap().logprobs.iter().map(|entry| entry.selected.token).collect();
        assert_eq!(of, [1, 0]);
    }

    #[test]
    fn branches_go_on_from_the_alternative_draft() {
        let verdict = |tree, best: [Token; 4]| {
            let verdict = judge_branches(&[9, 1, 2, 3], tree, &best, |t| t == 4);
            (verdict.accepted, verdict.next, verdict.row)
        };
        // Row 3 is another first draft.
        assert_eq!(verdict(Tree::SecondFirstDraft, [1, 2, 7, 8]), (vec![1, 2], 7, 2));
        assert_eq!(verdict(Tree::SecondFirstDraft, [1, 3, 7, 8]), (vec![1], 3, 1));
        assert_eq!(verdict(Tree::SecondFirstDraft, [3, 2, 7, 8]), (vec![3], 8, 3));
        assert_eq!(verdict(Tree::SecondFirstDraft, [4, 2, 7, 8]), (vec![], 4, 0));
        // Row 3 is another second draft.
        assert_eq!(verdict(Tree::SecondSecondDraft, [1, 3, 7, 8]), (vec![1, 3], 8, 3));
        assert_eq!(verdict(Tree::SecondSecondDraft, [3, 3, 7, 8]), (vec![], 3, 0));
    }

    #[test]
    fn a_screen_keeps_what_min_p_can_take() {
        let of = |config| screen_margin(&sampler(config));
        let greedy = SamplingConfig::default();
        let sampled = SamplingConfig { temperature: 1.0, min_p: 0.005, ..greedy.clone() };
        assert_eq!(of(greedy.clone()), Some(0.0));
        let margin = of(sampled.clone()).unwrap();
        assert!((margin - (-5.298_317_4 - 1e-3 * 6.298_317_4)).abs() < 1e-5, "{margin}");
        assert_eq!(of(SamplingConfig { logprobs: Some(0), ..greedy }), None);
        assert_eq!(of(SamplingConfig { top_p: 0.9, ..sampled.clone() }), None);
        assert_eq!(of(SamplingConfig { min_p: 0.0, ..sampled.clone() }), None);
        assert_eq!(of(SamplingConfig { repeat_penalty: 1.1, ..sampled }), None);
    }
}
