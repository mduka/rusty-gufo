//! The configuration and the speaker cache, without a device:
//! cargo test -p gufo-nemotron-diarization --test host

#![allow(clippy::unwrap_used)]

mod support;

use gufo_nemotron_asr::safetensors::SafetensorsFile;
use gufo_nemotron_diarization::cache::SpeakerCache;
use gufo_nemotron_diarization::config::{self, CachePolicy, Windows};

fn text(name: &str) -> String {
    std::fs::read_to_string(support::fixture(name)).unwrap()
}

#[test]
fn the_checkpoints_configuration_is_supported() {
    let parsed =
        config::parse_config(&text("config.json"), &text("processor_config.json")).unwrap();
    config::is_supported(&parsed).unwrap();
    assert_eq!((parsed.encoder.layers, parsed.encoder.hidden, parsed.speakers()), (31, 512, 8));
    assert_eq!(parsed.frame_seconds(), 0.01);
    assert_eq!(parsed.pass_rows(&parsed.offline), 684);
    let live = parsed.streaming_mode("low_latency").unwrap();
    assert_eq!((live.chunk, live.lookahead, live.fifo, live.update), (9, 4, 264, 222));
    assert_eq!(parsed.streaming.len(), 3);
    assert!(parsed.streaming_mode("no_latency").is_none());
}

#[test]
fn other_checkpoints_are_refused_with_the_reason() {
    let processor = text("processor_config.json");
    let refused = |from: &str, to: &str| {
        let changed = text("config.json").replace(from, to);
        assert_ne!(changed, text("config.json"), "{from}");
        config::parse_config(&changed, &processor)
            .and_then(|parsed| config::is_supported(&parsed))
            .unwrap_err()
    };
    let error = refused("\"model_type\": \"nemotron3_diarization\"", "\"model_type\": \"other\"");
    assert_eq!(error, "config.json model_type is not nemotron3_diarization");
    let error = refused("\"hidden_act\": \"gelu\"", "\"hidden_act\": \"silu\"");
    assert_eq!(error, "the encoder activation is not gelu");
    let error = refused("\"num_attention_heads\": 8", "\"num_attention_heads\": 4");
    assert_eq!(error, "grouped key/value heads are not supported");
    let error = refused("\"chunk_length\": 340", "\"chunk_length\": 3400");
    assert!(error.ends_with("a pass may take at most 1008 frames"), "{error}");
}

/// Every pass of the reference's cache leaves the same frames here.
#[test]
fn the_speaker_cache_keeps_the_references_frames() {
    let golden = SafetensorsFile::open(&support::fixture("golden.safetensors")).unwrap();
    let floats = |name: String| support::floats(&golden, &name);
    let policy = CachePolicy {
        length: 24,
        speakers: 3,
        silence_frames: 1,
        score_threshold: 0.25,
        latest_boost: 0.05,
        min_positive_rate: 0.5,
        strong_boost_rate: 0.75,
        weak_boost_rate: 1.5,
    };
    let windows = Windows { chunk: 9, lookahead: 0, fifo: 10, update: 12, whole_tail: false };
    let mut cache = SpeakerCache::new(&policy, &windows, 2);
    for pass in 0..8 {
        let chunk = floats(format!("cache.{pass}.chunk"));
        cache.update(&chunk, &floats(format!("cache.{pass}.probabilities")), &[-1.0; 2]);
        let [embeds, fifo] = cache.rows();
        assert_eq!(embeds, floats(format!("cache.{pass}.embeds")), "pass {pass}: cache");
        assert_eq!(fifo, floats(format!("cache.{pass}.fifo")), "pass {pass}: FIFO");
    }
}
