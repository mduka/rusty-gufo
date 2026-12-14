//! `gufo bench` for Qwen4-35B-A3B (the extension's `RunQwen4Benchmark`):
//! Flash-Next's benchmark over the `gufo-qwen4-35b-a3b` engine, pp and tg
//! at each depth on a repeated sentence, C1, autoregressive or with MTP,
//! optionally after checking batched prefill against token-by-token
//! evaluation.

use std::path::Path;
use std::time::Instant;

use gufo_core::sampling::SamplerState;
use gufo_qwen4_35b_a3b::engine::{Model, ModelOptions};
use gufo_qwen4_35b_a3b::executor::SessionMode;
use gufo_qwen4_35b_a3b::runner::resolve_mtp_path;
use gufo_qwen4_35b_a3b::weights::GgufFiles;
use sha2::{Digest, Sha256};

use super::{CliOptions, compare, left, load_time, right, stats, test_name};
use crate::exit::ExitCode;

/// Whether the model is a Qwen4-35B-A3B artifact (`ProbeQwen4`).
pub(super) fn supports(o: &CliOptions) -> bool {
    gufo_qwen4_35b_a3b::runner::supports(Path::new(&*o.model_path.borrow()))
}

pub(super) fn run(o: &CliOptions) -> ExitCode {
    match bench(o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // A failed validation has printed its report already.
            if !message.is_empty() {
                eprintln!("{message}");
            }
            ExitCode::from(1)
        }
    }
}

fn bench(o: &CliOptions) -> Result<(), String> {
    let load_start = Instant::now();
    if gufo_hip::device_count().unwrap_or(0) == 0 {
        load_time(load_start, false);
        return Err("Error: no HIP GPU is available for Qwen4-35B-A3B".into());
    }
    let max = |values: &[usize]| values.iter().copied().max().unwrap_or(0);
    let (max_depth, max_prompt, max_generation) =
        (max(&o.n_depths), max(&o.n_prompts), max(&o.n_gens));
    if max_depth.max(max_prompt).max(max_generation).max(o.validate_prefill_tokens)
        > u32::MAX as usize
    {
        return Err("Error: benchmark workload exceeds the context range".into());
    }
    let required = 4096
        .max(max_depth + max_prompt + 1)
        .max(max_depth.max(16) + max_generation + 1)
        .max(o.validate_prefill_tokens + 1);
    let mtp = o.speculative_backend == "mtp";
    let dflash = o.speculative_backend == "dflash2";
    if !o.speculative_backend.is_empty() && !mtp && !dflash {
        return Err("Error: Qwen4-35B-A3B supports --speculative mtp, dflash2 or off".into());
    }
    if dflash && o.dflash_model_path.is_empty() {
        return Err("Error: --speculative dflash2 requires --dflash-model".into());
    }
    let path = o.model_path.borrow().clone();
    let requested = (!o.mtp_model_path.is_empty()).then(|| Path::new(&o.mtp_model_path));
    let mtp_path = if mtp { resolve_mtp_path(Path::new(&path), requested) } else { None };
    if mtp && mtp_path.is_none() {
        return Err(
            "Error: --speculative mtp requires --mtp-model or a GGUF with its MTP block".into()
        );
    }
    if o.concurrency != [1] {
        return Err(
            "Error: Flash-Next bench supports C1; use the serving benchmark for concurrent requests"
                .into(),
        );
    }
    if (mtp || dflash) && o.min_draft_tokens != 1 {
        return Err("Error: Flash-Next MTP and DFlash2 require --min-draft-tokens 1".into());
    }
    let Ok(context) = u32::try_from(required) else {
        return Err("Error: Flash-Next context is out of range".into());
    };
    let loaded = Model::load(
        Path::new(&path),
        ModelOptions {
            max_context: context,
            mtp_model_path: mtp_path,
            dflash_model_path: dflash.then(|| o.dflash_model_path.clone().into()),
            max_draft_tokens: o.draft_tokens.max(1),
            ..gufo_qwen4_35b_a3b::model_options()
        },
    );
    let mut model = match loaded {
        Ok(model) => model,
        Err(error) => {
            load_time(load_start, false);
            return Err(format!("Error creating Qwen4-35B-A3B model: {error}"));
        }
    };
    load_time(load_start, true);
    let mode = if o.speculative_backend.is_empty() {
        SessionMode::Autoregressive
    } else {
        SessionMode::Speculative
    };
    // A repeated sentence times reproducibly; it touches far fewer PLE
    // rows than varied requests.
    let pattern = model.tokenize(
        "The quick brown fox jumps over the lazy dog. \
         Strix Halo executes this deterministic benchmark sequence. ",
    );
    if pattern.is_empty() {
        return Err("Error: benchmark token pattern is empty".into());
    }
    let tokens: Vec<i32> = (0..required).map(|i| pattern[i % pattern.len()]).collect();

    if o.validate_prefill_tokens != 0 {
        // Batched prefill against token-by-token evaluation of the same
        // prefix; both run on the GPU, so this checks the batched kernels.
        let prefix = &tokens[..o.validate_prefill_tokens];
        let failed = |e: String| format!("Qwen4-35B-A3B prefill validation failed: {e}");
        let mut sequential = model.create_session(mode, context).map_err(failed)?;
        let mut batched = model.create_session(mode, context).map_err(failed)?;
        model.sync(&mut sequential, &prefix[..1]).map_err(failed)?;
        model.sync(&mut batched, prefix).map_err(failed)?;
        for &token in &prefix[1..] {
            model
                .evaluate(&mut sequential, token)
                .map_err(|e| format!("Qwen4-35B-A3B sequential reference failed: {e}"))?;
        }
        let (reference, candidate) = (sequential.logits(), batched.logits());
        let c = compare(reference, candidate);
        let winner = candidate[c.reference_argmax];
        let rank = 1 + candidate.iter().filter(|&&v| v > winner).count();
        // The C++ command's stdout is in fixed notation with two
        // decimals by now (the model load leaves it so).
        println!(
            "[Prefill Validation] tokens={} finite={} scalar_winner_rank={rank} rmse={:.2} cosine={:.2} max_error={:.2}",
            prefix.len(),
            u8::from(c.finite),
            c.root_mean_square_error,
            c.cosine_similarity,
            c.max_abs_diff
        );
        if !c.finite
            || rank > 3
            || c.root_mean_square_error > 1.12
            || c.cosine_similarity < 0.979
            || c.max_abs_diff > 5.0
        {
            return Err(String::new());
        }
    }

    let bytes: u64 = GgufFiles::open(Path::new(&path))?
        .paths
        .iter()
        .map(|p| std::fs::metadata(p).map_or(0, |m| m.len()))
        .sum();
    let size = format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64);
    let name = model.name().to_string();
    println!(
        "| {} | {} | {} | {} | {} |\n| {} | {} | {} | {} | {} |",
        left("model", 32),
        right("size", 10),
        left("backend", 10),
        right("test", 18),
        right("t/s", 21),
        "-".repeat(32),
        "-".repeat(10),
        "-".repeat(10),
        "-".repeat(18),
        "-".repeat(21)
    );
    let print_result = |test: &str, runs: &[f64]| {
        let (mean, stddev) = stats(runs);
        println!(
            "| {} | {} | {} | {} | {} |",
            left(&name, 32),
            right(&size, 10),
            left("ROCm (HIP)", 10),
            right(test, 18),
            right(&format!("{mean:.2} ± {stddev:.2}"), 21)
        );
    };
    for &depth in &o.n_depths {
        for &prompt in &o.n_prompts {
            if depth + prompt >= required {
                return Err("Error: prompt benchmark exceeds context".into());
            }
            // A full aligned prefix already warms the chunk shapes and
            // GEMM plans; other shapes need an untimed pass first.
            let chunk = model.planned_chunk();
            let warm_prefix = chunk > 0
                && depth >= chunk
                && depth.is_multiple_of(chunk)
                && prompt > 0
                && prompt.is_multiple_of(chunk);
            let mut runs = Vec::new();
            for repetition in usize::from(warm_prefix)..=o.repetitions {
                let mut session = model
                    .create_session(mode, context)
                    .map_err(|e| format!("Error preparing depth: {e}"))?;
                if depth > 0 {
                    model
                        .sync(&mut session, &tokens[..depth])
                        .map_err(|e| format!("Error preparing depth: {e}"))?;
                }
                let start = Instant::now();
                model
                    .sync(&mut session, &tokens[..depth + prompt])
                    .map_err(|e| format!("Error running prefill: {e}"))?;
                let seconds = start.elapsed().as_secs_f64();
                if repetition > 0 {
                    runs.push(prompt as f64 / seconds);
                }
            }
            print_result(&test_name("pp", prompt, depth), &runs);
        }
        for &generation in &o.n_gens {
            let prefix = if depth > 0 { depth } else { 16 };
            if prefix + generation >= required {
                return Err("Error: generation benchmark exceeds context".into());
            }
            let mut runs = Vec::new();
            for _ in 0..o.repetitions {
                let mut session = model
                    .create_session(mode, context)
                    .map_err(|e| format!("Error preparing generation: {e}"))?;
                model
                    .sync(&mut session, &tokens[..prefix])
                    .map_err(|e| format!("Error preparing generation: {e}"))?;
                let history: Vec<u32> = tokens[..prefix].iter().map(|&t| t as u32).collect();
                let mut sampler =
                    SamplerState::new(o.sampling.clone(), &history).map_err(|e| e.to_string())?;
                let mut generated: Vec<i32> = Vec::new();
                let start = Instant::now();
                while generated.len() < generation {
                    let decoded = model
                        .decode_step(
                            &mut session,
                            generation - generated.len(),
                            &mut sampler,
                            false,
                            1,
                        )
                        .map_err(|e| format!("Error running Flash-Next decode: {e}"))?;
                    if decoded.tokens.is_empty() {
                        return Err("Error running Flash-Next decode: ".into());
                    }
                    generated.extend_from_slice(&decoded.tokens);
                }
                runs.push(generation as f64 / start.elapsed().as_secs_f64());
                if o.verbose {
                    let stats = session.statistics();
                    let bytes: Vec<u8> = generated.iter().flat_map(|t| t.to_le_bytes()).collect();
                    let digest: String =
                        Sha256::digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
                    let text = model.decode(&generated[..generated.len().min(48)]);
                    eprintln!(
                        "Qwen4-35B-A3B tg depth={depth} cycles={} drafted={} accepted={} lookup_proposed={} lookup_accepted={} output_sha256={digest} text={}",
                        stats.cycles,
                        stats.drafted,
                        stats.accepted,
                        stats.lookup,
                        stats.lookup_accepted,
                        String::from_utf8_lossy(&text)
                    );
                }
            }
            print_result(&test_name("tg", generation, depth), &runs);
        }
    }
    println!();
    Ok(())
}
