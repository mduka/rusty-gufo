//! `gufo bench` for a Loom package (`RunRunnerBench` of Gufo's
//! `runner_cli.cpp`, #1303): the server's backend in-process with one
//! session; prompt processing (pp) and token generation (tg) rates are the
//! medians over the repetitions. Like `serve`, it makes no HIP call. Other
//! providers without a driver of their own (Inkling 2 Mini) run the same
//! way ([`bench_on`]).

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use gufo_serve::backend::TextGenerationBackend;

use super::{CliOptions, cpp_double};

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
        crate::prompt::loom::load_backend(&model, "", o.speculative(), Instant::now())
    else {
        return ExitCode::from(1);
    };
    bench_on(&backend, o)
}

/// The pp and tg rates on a loaded backend (`RunRunnerBench` after
/// `LoadBackend`).
pub(super) fn bench_on<B: TextGenerationBackend>(backend: &B, o: &CliOptions) -> ExitCode {
    // A prompt of exactly `tokens` tokens, from repeated text.
    let prompt_of = |tokens: usize| {
        let mut text = String::new();
        while backend.count_tokens(&text) < tokens {
            text.push_str(" the quick brown fox jumps over the lazy dog");
        }
        while !text.is_empty() && backend.count_tokens(&text) > tokens {
            text.pop();
        }
        text
    };
    println!("| model | test | t/s |\n|---|---|---|");
    for &n_prompt in &o.n_prompts {
        for &n_gen in &o.n_gens {
            let prompt = prompt_of(n_prompt);
            let (mut prefill, mut decode) = (Vec::new(), Vec::new());
            for _ in 0..o.repetitions.max(1) {
                let result = backend
                    .start_complete(
                        &prompt,
                        n_gen.max(1),
                        &o.sampling,
                        None,
                        false,
                        true,
                        "bench",
                        &[],
                        false,
                        false,
                        false,
                    )
                    .and_then(|request| match request {
                        Some(mut request) => request.wait(None),
                        None => backend.complete(
                            &prompt,
                            n_gen.max(1),
                            &o.sampling,
                            None,
                            None,
                            "bench",
                            &[],
                            false,
                            false,
                        ),
                    });
                let result = match result {
                    Ok(result) => result,
                    Err(error) => {
                        eprintln!("\nError: {}", error.message());
                        return ExitCode::from(1);
                    }
                };
                if result.prefill_ms > 0.0 {
                    prefill.push(result.prompt_tokens as f64 / (result.prefill_ms / 1000.0));
                }
                if result.completion_tokens > 1 && result.decode_ms > 0.0 {
                    decode
                        .push((result.completion_tokens - 1) as f64 / (result.decode_ms / 1000.0));
                }
            }
            let id = backend.model_id();
            println!("| {id} | pp{n_prompt} | {} |", cpp_double(median(prefill)));
            if n_gen > 0 {
                println!("| {id} | tg{n_gen} | {} |", cpp_double(median(decode)));
            }
        }
    }
    ExitCode::SUCCESS
}
