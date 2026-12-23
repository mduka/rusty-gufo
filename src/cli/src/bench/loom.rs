//! `gufo bench` for a Loom package (`RunRunnerBench` of Gufo's
//! `runner_cli.cpp`, #1303): the server's backend in-process with one
//! session; prompt processing (pp) and token generation (tg) rates are the
//! medians over the repetitions, and either side may be omitted (Gufo
//! #1684). Like `serve`, it makes no HIP call. Other providers without a
//! driver of their own (Inkling 2 Mini) run the same way ([`bench_on`]).

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use gufo_serve::backend::TextGenerationBackend;

use super::{CliOptions, cpp_double};
use crate::exit::ExitCode;

/// Whether the model path is a Loom package directory.
pub(super) fn supports(o: &CliOptions) -> bool {
    gufo_loom::probe(Path::new(&*o.model_path.borrow()))
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

pub(super) fn run(o: &CliOptions) -> ExitCode {
    let model = o.model_path.borrow().clone();
    let Some(backend) =
        crate::prompt::loom::load_backend(&model, 0, "", o.speculative(), Instant::now())
    else {
        return ExitCode::from(1);
    };
    bench_on(&backend, o)
}

/// The pp and tg rates on a loaded backend (`RunRunnerBench` after
/// `LoadBackend`), on standard output.
pub(super) fn bench_on<B: TextGenerationBackend>(backend: &B, o: &CliOptions) -> ExitCode {
    match bench_session(backend, o, &mut std::io::stdout().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("\nError: {}", error.message());
            ExitCode::from(1)
        }
    }
}

/// Runs the requested prefill and decode workloads on a loaded backend
/// (`RunBenchSession`). A one-sided workload runs too: prompt sizes alone
/// generate one token and print only their pp rows, generation lengths
/// alone start from a one-token prompt and print only their tg rows. Rows
/// that cannot be written are dropped, as Gufo's stream drops them.
fn bench_session<B: TextGenerationBackend>(
    backend: &B,
    o: &CliOptions,
    out: &mut impl Write,
) -> gufo_core::text::Result<()> {
    // A prompt of exactly `tokens` tokens, from repeated text.
    let prompt_of = |tokens: usize| {
        if backend.count_tokens("") >= tokens {
            return String::new();
        }
        // Each count re-tokenizes the entire prefix. Bracket the number of
        // complete phrases by doubling, then trim just the last phrase as
        // before. A tokenizer can merge tokens as a word grows, so search at
        // phrase boundaries, not at arbitrary byte offsets (Gufo #2195).
        const PHRASE: &str = " the quick brown fox jumps over the lazy dog";
        let mut text = PHRASE.to_owned();
        let (mut low, mut high) = (0usize, 1usize);
        while backend.count_tokens(&text) < tokens {
            low = high;
            text = text.repeat(2);
            high *= 2;
        }
        while high - low > 1 {
            let mid = low + (high - low) / 2;
            if backend.count_tokens(&text[..mid * PHRASE.len()]) < tokens {
                low = mid;
            } else {
                high = mid;
            }
        }
        text.truncate(high * PHRASE.len());
        while !text.is_empty() && backend.count_tokens(&text) > tokens {
            text.pop();
        }
        text
    };
    let _ = writeln!(out, "| model | test | t/s |\n|---|---|---|");
    if o.n_prompts.is_empty() && o.n_gens.is_empty() {
        return Ok(());
    }
    // An adapted run must take the counts it reports, and a rate without a
    // timed interval shows as `n/a` (Gufo #1536).
    let adapted = backend.lora_count() != 0;
    let rate = |samples: Vec<f64>| {
        if adapted && samples.is_empty() { "n/a".to_owned() } else { cpp_double(median(samples)) }
    };
    // An omitted side runs once, as zero.
    let lengths = |values: &[usize]| if values.is_empty() { vec![0] } else { values.to_vec() };
    for n_prompt in lengths(&o.n_prompts) {
        // Generation needs a seed token even when prefill is not measured.
        let prompted = n_prompt.max(1);
        let prompt = prompt_of(prompted);
        for n_gen in lengths(&o.n_gens) {
            let generated = n_gen.max(1);
            let (mut prefill, mut decode) = (Vec::new(), Vec::new());
            for _ in 0..o.repetitions.max(1) {
                let result = backend
                    .start_complete(
                        &prompt,
                        generated,
                        &o.sampling,
                        None,
                        false,
                        true,
                        "bench",
                        &[],
                        false,
                        false,
                        false,
                        true,
                        &[],
                    )
                    .and_then(|request| match request {
                        Some(mut request) => request.wait(None),
                        None => backend.complete(
                            &prompt,
                            generated,
                            &o.sampling,
                            None,
                            None,
                            "bench",
                            &[],
                            false,
                            false,
                            true,
                        ),
                    })?;
                if adapted
                    && (result.prompt_tokens != prompted || result.completion_tokens != generated)
                {
                    return Err(gufo_core::text::Error::runtime(format!(
                        "benchmark requested {prompted} prompt and {generated} generated \
                         tokens, ran {} and {}",
                        result.prompt_tokens, result.completion_tokens
                    )));
                }
                if result.prefill_ms > 0.0 {
                    prefill.push(result.prompt_tokens as f64 / (result.prefill_ms / 1000.0));
                }
                if result.completion_tokens > 1 && result.decode_ms > 0.0 {
                    decode
                        .push((result.completion_tokens - 1) as f64 / (result.decode_ms / 1000.0));
                }
            }
            let id = backend.model_id();
            if !o.n_prompts.is_empty() {
                let _ = writeln!(out, "| {id} | pp{n_prompt} | {} |", rate(prefill));
            }
            if n_gen > 0 {
                let _ = writeln!(out, "| {id} | tg{n_gen} | {} |", rate(decode));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gufo_core::sampling::SamplingConfig;
    use gufo_core::text::{CancellationCheck, ChatRequest, Result};
    use gufo_serve::backend::{GenerationRequest, GenerationResult, TokenCallback};

    use super::*;

    /// A backend whose tokens are bytes and whose raw completion records
    /// its prompt and limit (Gufo's `ChatBackend` fixture).
    #[derive(Default)]
    struct Recorder {
        calls: Mutex<Vec<(usize, usize)>>,
        prompts: Mutex<Vec<String>>,
        token_counts: AtomicUsize,
    }

    impl TextGenerationBackend for Recorder {
        fn model_id(&self) -> String {
            "chat-fixture".into()
        }

        fn ready(&self) -> bool {
            true
        }

        fn count_tokens(&self, text: &str) -> usize {
            self.token_counts.fetch_add(1, Ordering::Relaxed);
            text.len()
        }

        fn start_complete(
            &self,
            _: &str,
            _: usize,
            _: &SamplingConfig,
            _: Option<CancellationCheck>,
            _: bool,
            _: bool,
            _: &str,
            _: &[String],
            _: bool,
            _: bool,
            _: bool,
            _: bool,
            _: &[gufo_core::text::lora::TextLoraScale],
        ) -> Result<Option<Box<dyn GenerationRequest>>> {
            // The fixture's raw completion has no end-of-sequence token.
            Ok(None)
        }

        fn complete(
            &self,
            prompt: &str,
            max_tokens: usize,
            _: &SamplingConfig,
            _: Option<&CancellationCheck>,
            _: Option<TokenCallback<'_>>,
            _: &str,
            _: &[String],
            _: bool,
            _: bool,
            _: bool,
        ) -> Result<GenerationResult> {
            self.calls.lock().unwrap().push((prompt.len(), max_tokens));
            self.prompts.lock().unwrap().push(prompt.to_owned());
            Ok(GenerationResult {
                prompt_tokens: prompt.len(),
                completion_tokens: max_tokens,
                prefill_ms: 1.0,
                decode_ms: 1.0,
                ..GenerationResult::default()
            })
        }

        fn chat(
            &self,
            _: &ChatRequest,
            _: usize,
            _: &SamplingConfig,
            _: Option<&CancellationCheck>,
            _: Option<TokenCallback<'_>>,
        ) -> Result<GenerationResult> {
            unreachable!("bench completes raw prompts")
        }
    }

    /// Prompt sizes alone, generation lengths alone and both run every
    /// requested workload and print only its rows (`CheckBenchSession`).
    #[test]
    fn one_sided_workloads_run() {
        type Lengths = &'static [usize];
        let cases: [(Lengths, Lengths, Lengths, Lengths); 3] = [
            (&[4, 8], &[], &[4, 8], &[1, 1]),
            (&[], &[5, 9], &[1, 1], &[5, 9]),
            (&[4, 8], &[5, 9], &[4, 4, 8, 8], &[5, 9, 5, 9]),
        ];
        for (prompts, generations, lengths, limits) in cases {
            let backend = Recorder::default();
            let o = CliOptions {
                n_prompts: prompts.to_vec(),
                n_gens: generations.to_vec(),
                repetitions: 1,
                ..CliOptions::default()
            };
            let mut out = Vec::new();
            bench_session(&backend, &o, &mut out).unwrap();
            let calls = backend.calls.into_inner().unwrap();
            let (seen_lengths, seen_limits): (Vec<usize>, Vec<usize>) = calls.into_iter().unzip();
            assert_eq!((&seen_lengths[..], &seen_limits[..]), (lengths, limits), "{prompts:?}");
            let rows = String::from_utf8(out).unwrap();
            assert_eq!(rows.contains("| pp"), !prompts.is_empty(), "{rows}");
            assert_eq!(rows.contains("| tg"), !generations.is_empty(), "{rows}");
        }
    }

    /// A long prompt is the same prefix of the repeated phrase, found with
    /// a bounded number of tokenizer calls; the byte-count backend makes the
    /// expected prefix unambiguous (`CheckBenchSession`, Gufo #2195).
    #[test]
    fn long_prompts_take_few_token_counts() {
        let backend = Recorder::default();
        let o = CliOptions {
            n_prompts: vec![32768],
            n_gens: vec![1],
            repetitions: 1,
            ..CliOptions::default()
        };
        bench_session(&backend, &o, &mut Vec::new()).unwrap();
        let mut expected = String::new();
        while expected.len() < 32768 {
            expected.push_str(" the quick brown fox jumps over the lazy dog");
        }
        expected.truncate(32768);
        assert_eq!(backend.prompts.into_inner().unwrap(), [expected]);
        assert!(backend.token_counts.into_inner() <= 80);
    }
}
