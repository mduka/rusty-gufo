//! The official continuation scorer (`official_reference.cpp`), shared by
//! the `ds4.target` gate of `tests/quality.rs` and the `--official` report of
//! `examples/reference.rs`: the 105 official 0731 continuations
//! (`tests/models/deepseek_v4_flash/fixtures/official-0731.json`) by forced
//! decoding, per step the target, the greedy token and the target's log
//! probability.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gufo_core::json::{self, Value};
use gufo_deepseek_v4_flash::engine::Engine;
use gufo_deepseek_v4_flash::session::Session;
use sha2::{Digest, Sha256};

const OFFICIAL_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../tests/models/deepseek_v4_flash/fixtures/official-0731.json"
);

pub type Result<T> = std::result::Result<T, String>;

pub fn require(condition: bool, message: impl Into<String>) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

/// A double as `std::ostream` writes it with `std::setprecision(17)`
/// (`%.17g`).
fn number(value: f64) -> String {
    if value == 0.0 {
        return "0".into();
    }
    let text = format!("{value:.16e}");
    let (mantissa, power) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = power.parse().unwrap_or(0);
    if !(-4..17).contains(&exponent) {
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        return format!(
            "{mantissa}e{}{:02}",
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    let decimals = (16 - exponent).max(0) as usize;
    let text = format!("{value:.decimals$}");
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        text
    }
}

/// `WriteScoreJson`: every scoring digit, where the HTTP serializer keeps
/// six.
fn write_score(value: &Value, out: &mut String) -> Result<()> {
    match value {
        Value::Number(v, _) => {
            require(v.is_finite(), "non-finite score output")?;
            out.push_str(&number(*v));
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                write_score(item, out)?;
            }
            out.push(']');
        }
        Value::Object(members) => {
            out.push('{');
            for (i, (key, item)) in members.iter().enumerate() {
                if i != 0 {
                    out.push(',');
                }
                out.push_str(
                    &Value::String(key.clone())
                        .dump()
                        .map_err(|e| e.to_string())?,
                );
                out.push(':');
                write_score(item, out)?;
            }
            out.push('}');
        }
        other => out.push_str(&other.dump().map_err(|e| e.to_string())?),
    }
    Ok(())
}

pub fn score_json(value: &Value) -> Result<String> {
    let mut out = String::new();
    write_score(value, &mut out)?;
    out.push('\n');
    Ok(out)
}

pub fn tokenize(engine: &Engine, text: &str) -> Vec<i32> {
    let mut tokens = Vec::new();
    engine.vocab.tokenize(text.as_bytes(), &mut tokens);
    tokens
}

pub fn finite_logits(session: &Session, vocabulary: usize, what: &str) -> Result<Vec<f32>> {
    let logits = session.logits().ok_or(format!("{what}: no logits"))?;
    require(
        logits.len() == vocabulary && logits.iter().all(|v| v.is_finite()),
        format!("{what}: invalid target logits"),
    )?;
    Ok(logits.to_vec())
}

/// The first maximum (`std::max_element`) and the log probability of
/// `target` under the logits.
pub fn first_max_and_logprob(logits: &[f32], target: i32) -> (usize, f64) {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    let maximum = f64::from(logits[best]);
    let normalizer: f64 = logits.iter().map(|&v| (f64::from(v) - maximum).exp()).sum();
    (
        best,
        f64::from(logits[target as usize]) - (maximum + normalizer.ln()),
    )
}

#[derive(Default)]
struct Totals {
    cases: usize,
    tokens: usize,
    first_matches: usize,
    matching_prefix: usize,
    matches: usize,
    nll: f64,
}

/// `ScoreOfficialContinuations`: forced decoding of the external
/// continuations of the matching hosted checkpoint, deliberately separate
/// from comparing two routes through this decoder. Prints the summary and
/// returns the report.
pub fn score_official_continuations(engine: &mut Engine) -> Result<Value> {
    require(
        engine.dspark.is_none(),
        "official scoring requires ordinary decoding",
    )?;
    let bytes = std::fs::read(OFFICIAL_FIXTURE)
        .map_err(|e| format!("cannot open official continuation fixture: {e}"))?;
    let fixture = json::parse(&bytes).map_err(|e| e.to_string())?;
    require(
        fixture.member_str("schema", "") == "gufo.ds4-official-continuations.v1",
        "unexpected official fixture schema",
    )?;
    let cases = fixture
        .find("cases")
        .ok_or("missing official fixture field: cases")?
        .items();
    require(cases.len() == 105, "incomplete official fixture")?;
    let vocabulary = engine.vocab.len();
    let mut records = Vec::new();
    let mut groups: BTreeMap<String, Totals> = BTreeMap::new();
    for item in cases {
        let id = item.member_str("id", "");
        let group = item.member_str("group", "");
        require(
            !id.is_empty() && !group.is_empty(),
            "missing official case identity",
        )?;
        let mut prompt = Vec::new();
        engine
            .vocab
            .encode_chat(b"", item.member_str("prompt", "").as_bytes(), &mut prompt);
        let target = tokenize(engine, &item.member_str("continuation", ""));
        let official = item
            .find("token_bytes_hex")
            .ok_or("missing official fixture field: token_bytes_hex")?
            .items();
        require(
            !prompt.is_empty() && !target.is_empty() && target.len() == official.len(),
            format!("{id}: tokenization differs from official continuation"),
        )?;
        for (&token, expected) in target.iter().zip(official) {
            require(
                hex(&engine.vocab.token_text(token)) == expected.str(),
                format!("{id}: official token boundaries differ"),
            )?;
        }
        let context: u32 = if group == "continuation-100" {
            4096
        } else {
            16384
        };
        require(
            prompt.len() + target.len() + 1 < context as usize,
            format!("{id}: official case exceeds context"),
        )?;
        let mut session = engine
            .create_session(context, false)
            .map_err(|e| e.to_string())?;
        session.sync(engine, &prompt).map_err(|e| e.to_string())?;
        let mut result = Totals {
            cases: 1,
            tokens: target.len(),
            ..Totals::default()
        };
        let mut prefix_matches = true;
        let mut steps = Vec::new();
        for (index, &token) in target.iter().enumerate() {
            let logits = finite_logits(&session, vocabulary, &id)?;
            let greedy = session.argmax();
            let (best, logprob) = first_max_and_logprob(&logits, token);
            require(
                greedy == best as i32,
                format!("{id}: decoder argmax differs from its full logits"),
            )?;
            let matches = greedy == token;
            result.first_matches += usize::from(index == 0 && matches);
            result.matches += usize::from(matches);
            prefix_matches &= matches;
            result.matching_prefix += usize::from(prefix_matches);
            require(
                logprob.is_finite(),
                format!("{id}: invalid target log probability"),
            )?;
            result.nll -= logprob;
            steps.push(
                Value::object()
                    .with("target", f64::from(token))
                    .with("greedy", f64::from(greedy))
                    .with("logprob", logprob),
            );
            session.eval(engine, token).map_err(|e| e.to_string())?;
        }
        let total = groups.entry(group.clone()).or_default();
        total.cases += result.cases;
        total.tokens += result.tokens;
        total.first_matches += result.first_matches;
        total.matching_prefix += result.matching_prefix;
        total.matches += result.matches;
        total.nll += result.nll;
        records.push(
            Value::object()
                .with("id", id.as_str())
                .with("group", group.as_str())
                .with("context_tokens", f64::from(context))
                .with("prefill_capacity", f64::from(session.prefill_capacity()))
                .with("prompt_tokens", prompt.len() as f64)
                .with("target_tokens", target.len() as f64)
                .with("nll", result.nll)
                .with("first_match", result.first_matches as f64)
                .with("greedy_lcp", result.matching_prefix as f64)
                .with("steps", Value::Array(steps)),
        );
        eprintln!(
            "Official {id}: prompt={} tokens={} NLL={} prefix={}",
            prompt.len(),
            target.len(),
            result.nll / target.len() as f64,
            result.matching_prefix
        );
    }
    let coverage = |name: &str| groups.get(name).map_or((0, 0), |t| (t.cases, t.tokens));
    require(
        coverage("continuation-100") == (100, 2313) && coverage("smoke-5") == (5, 14),
        "official scoring coverage changed",
    )?;
    let summary = Value::Object(
        groups
            .iter()
            .map(|(name, total)| {
                (
                    name.clone(),
                    Value::object()
                        .with("cases", total.cases as f64)
                        .with("tokens", total.tokens as f64)
                        .with("nll", total.nll / total.tokens as f64)
                        .with("first_matches", total.first_matches as f64)
                        .with(
                            "mean_greedy_prefix",
                            total.matching_prefix as f64 / total.cases as f64,
                        )
                        .with("greedy_matches", total.matches as f64),
                )
            })
            .collect(),
    );
    let report = Value::object()
        .with("schema", "gufo.ds4-official-score.v1")
        .with("source_revision", fixture.member_str("source_revision", ""))
        .with("fixture_sha256", hex(&Sha256::digest(&bytes)))
        .with("prefill_policy", "native automatic")
        .with("cases", Value::Array(records))
        .with("summary", summary.clone());
    print!("{}", score_json(&summary)?);
    Ok(report)
}

/// `CheckOfficialContinuations`, the `ds4.target` limit: over the 100
/// official continuations the token-weighted NLL is at most 0.407 and at
/// least 53 first tokens match.
pub fn check_official_continuations(engine: &mut Engine) -> Result<()> {
    const MAX_NLL: f64 = 0.407;
    const MIN_FIRST_MATCHES: usize = 53;
    let report = score_official_continuations(engine)?;
    let summary = report
        .find("summary")
        .and_then(|s| s.find("continuation-100"))
        .ok_or("missing official score summary: continuation-100")?;
    let nll = summary
        .find("nll")
        .map_or(f64::NAN, |v| v.as_double(f64::NAN));
    let first_matches = summary.member_size("first_matches", 0);
    require(
        nll <= MAX_NLL,
        format!("official continuation NLL {nll} exceeds {MAX_NLL}"),
    )?;
    require(
        first_matches >= MIN_FIRST_MATCHES,
        format!("official first-token matches {first_matches}/100 are below {MIN_FIRST_MATCHES}"),
    )
}
