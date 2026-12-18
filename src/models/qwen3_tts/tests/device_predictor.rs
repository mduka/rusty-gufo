//! The device code predictor and the decode graphs on the CustomVoice model
//! (Gufo's `CheckFastPredictorOracleAndPrefixCache`, #1783 and #1781): the
//! device predictor's frame equals the step-by-step trace, five greedy
//! frames keep the official reference's first codes, a second generation,
//! replayed from the captured graphs, repeats the first, greedy and sampled,
//! and a prompt served from the talker's prompt caches (replayed in place or
//! restored from a KV snapshot) generates a cold prefill's codes.
//! cargo test --profile gpu-test -p gufo-qwen3-tts --features gpu,models --test device_predictor

#![cfg(all(feature = "gpu", feature = "models"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Mutex;

use gufo_ext_tts::SamplingOptions;
use gufo_qwen3_tts::config::ModelVariant;
use gufo_qwen3_tts::synthesis::Synthesizer;
use gufo_qwen3_tts::talker::TalkerPromptOutput;

/// One model load at a time.
static SERIAL: Mutex<()> = Mutex::new(());

const TEXT: &str = "The boy who lived. Mr. and Mrs. Dursley, of number four, Privet Drive, \
                    were proud to say that they were perfectly normal, thank you very much. \
                    They were the last people you'd expect to be involved in anything strange \
                    or mysterious, because they just didn't hold with such nonsense.";

/// The official reference's greedy frames of `TEXT` for "vivian" in English.
const EXPECTED_FRAMES: [[u32; 16]; 5] = [
    [1995, 1159, 355, 22, 1174, 1093, 625, 1814, 1058, 905, 1846, 1247, 1677, 889, 812, 901],
    [1028, 1836, 568, 89, 1191, 84, 1118, 431, 962, 837, 4, 262, 1012, 15, 331, 299],
    [899, 1937, 453, 1626, 674, 1345, 640, 386, 589, 1389, 1861, 1151, 459, 356, 1660, 750],
    [1546, 1473, 177, 1881, 1621, 408, 220, 855, 102, 1261, 135, 943, 986, 340, 6, 439],
    [1546, 1114, 544, 807, 1621, 1605, 220, 314, 1009, 797, 930, 917, 1221, 1449, 246, 1206],
];

#[test]
fn the_device_predictor_matches_the_trace_and_replays() {
    let _serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = common::model_root(ModelVariant::CustomVoice);
    let mut synthesizer = Synthesizer::new(&root, 512, ModelVariant::CustomVoice).unwrap();
    let input_ids = synthesizer.tokenizer().encode_assistant_prompt(TEXT).unwrap();
    let talker = synthesizer.talker();
    let prompt = talker.build_custom_voice_prompt(&input_ids, &[], "vivian", "english").unwrap();

    // The official greedy first code: the highest logit below 2048 (EOS is
    // masked at step 0), the lowest index on a tie.
    let prefill = talker.prefill(&prompt.embeddings, prompt.tokens).unwrap();
    let first = (0..2048u32)
        .reduce(|best, token| {
            if prefill.logits[token as usize] > prefill.logits[best as usize] {
                token
            } else {
                best
            }
        })
        .unwrap();
    let trace = talker.predict_code_frame_trace(&prefill.last_hidden, first, &[]).unwrap();
    let fast = talker.predict_code_frame(&prefill.last_hidden, first).unwrap();
    assert_eq!(fast, trace.codes, "fast GPU predictor graph must match step-by-step trace");

    let greedy =
        SamplingOptions { sample: false, predictor_sample: false, ..SamplingOptions::default() };
    let oracle = talker.generate(&prompt, 5, &greedy, &|| false, None).unwrap();
    assert!(oracle.frames == 5 && oracle.code_groups == 16, "greedy oracle shape");
    let matching_all = (0..5 * 16)
        .filter(|&index| oracle.codes[index] == EXPECTED_FRAMES[index / 16][index % 16])
        .count();
    println!("oracle matching_codes={matching_all}/80");
    for (frame, expected) in EXPECTED_FRAMES.iter().enumerate() {
        assert_eq!(oracle.codes[frame * 16], expected[0], "greedy main code of frame {frame}");
    }

    for sample in [false, true] {
        let sampling = SamplingOptions {
            sample,
            seed: 42,
            predictor_sample: sample,
            ..SamplingOptions::default()
        };
        let first_run = talker.generate(&prompt, 64, &sampling, &|| false, None).unwrap();
        let replay = talker.generate(&prompt, 64, &sampling, &|| false, None).unwrap();
        assert_eq!(first_run, replay, "fast graph replay must be bit-identical (sampled={sample})");
    }
}

/// The prompts of the prefix-cache check: two texts in one voice and
/// instruction, and a third text in another instruction.
fn prefix_cache_prompts(synthesizer: &mut Synthesizer) -> [TalkerPromptOutput; 3] {
    let tokenizer = synthesizer.tokenizer();
    let instruction_a = tokenizer
        .encode_instruction_prompt(
            "Speak warmly with clear diction and steady conversational pace.",
        )
        .unwrap();
    let instruction_b = tokenizer
        .encode_instruction_prompt("Speak softly with calm empathy and gentle reassurance.")
        .unwrap();
    let text_1 = tokenizer.encode_assistant_prompt("First warm sentence here.").unwrap();
    let text_2 = tokenizer
        .encode_assistant_prompt("Second warm sentence testing prefix cache restore parity.")
        .unwrap();
    let text_b = tokenizer.encode_assistant_prompt("Different empathetic turn.").unwrap();
    let talker = synthesizer.talker();
    [(&text_1, &instruction_a), (&text_2, &instruction_a), (&text_b, &instruction_b)].map(
        |(text, instruction)| {
            talker.build_custom_voice_prompt(text, instruction, "vivian", "english").unwrap()
        },
    )
}

/// Gufo #1781's prefix-cache exactness, greedy and sampled: the cold
/// reference is a fresh model, so nothing is reused. The warm model primes
/// `a1` (same instruction prefix as `a2`) and switches to `b`; `a2` then
/// runs a full prefill (only a whole, identical prompt reuses KV state) and
/// replays exactly from slot 0's KV on its second run. Beyond Gufo's check,
/// `a1` comes back after them, restored from its KV snapshot.
#[test]
fn prompt_reuse_matches_cold_prefills() {
    let _serial = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let root = common::model_root(ModelVariant::CustomVoice);
    for sample in [false, true] {
        let sampling = SamplingOptions {
            sample,
            seed: 42,
            predictor_sample: sample,
            ..SamplingOptions::default()
        };
        let cold_a2 = {
            let mut cold = Synthesizer::new(&root, 512, ModelVariant::CustomVoice).unwrap();
            let [_, a2, _] = prefix_cache_prompts(&mut cold);
            cold.talker().generate(&a2, 24, &sampling, &|| false, None).unwrap()
        };
        let mut warm = Synthesizer::new(&root, 512, ModelVariant::CustomVoice).unwrap();
        let [a1, a2, b] = prefix_cache_prompts(&mut warm);
        let talker = warm.talker();
        let primed_a1 = talker.generate(&a1, 8, &sampling, &|| false, None).unwrap();
        talker.generate(&b, 8, &sampling, &|| false, None).unwrap();
        let restored_a2 = talker.generate(&a2, 24, &sampling, &|| false, None).unwrap();
        let replayed_a2 = talker.generate(&a2, 24, &sampling, &|| false, None).unwrap();
        let restored_a1 = talker.generate(&a1, 8, &sampling, &|| false, None).unwrap();
        assert!(cold_a2.frames != 0, "cold a2 generates frames (sampled={sample})");
        assert_eq!(
            cold_a2, restored_a2,
            "a prompt after other prompts must match a cold prefill (sampled={sample})"
        );
        assert_eq!(
            cold_a2, replayed_a2,
            "an exact prompt replay must match a cold prefill (sampled={sample})"
        );
        assert_eq!(
            primed_a1, restored_a1,
            "a KV snapshot restore must match the prompt's first prefill (sampled={sample})"
        );
        println!("prefix-cache bit-exact parity sampled={sample} frames={}", cold_a2.frames);
    }
}
