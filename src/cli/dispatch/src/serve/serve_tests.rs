use super::*;
use crate::provider::Declared;

fn args<'a>(args: &[&'a str]) -> Vec<&'a [u8]> {
    args.iter().map(|arg| arg.as_bytes()).collect()
}

fn float(text: &[u8]) -> Option<f32> {
    std::str::from_utf8(text).ok()?.parse().ok()
}

fn declared() -> Vec<Declared> {
    vec![Declared {
        name: b"--fast".to_vec(),
        boolean: true,
        hint: b"VALUE".to_vec(),
        description: b"(p)".to_vec(),
    }]
}

#[test]
fn text_options_keep_defaults_unless_given() {
    let parsed = text::parse(
        &args(&["-m", "a.gguf", "-t", "0.5", "--served-model-name", "x", "--fast", "-j", "2"]),
        &declared(),
        &float,
    )
    .unwrap()
    .unwrap();
    let (server, tokens, config) = parsed;
    assert_eq!(server.session_count, Some(2));
    assert_eq!(tokens, [b"--fast".to_vec()]);
    assert_eq!(config.model, b"a.gguf");
    assert_eq!(config.sampling.temperature, Some(0.5));
    assert_eq!(config.sampling.top_p, None);
    assert_eq!(config.served_model_names, [b"x".to_vec()]);
    assert_eq!(config.max_pending_requests_per_client, None);
}

// rusty-gufo: `text_tp_options_reach_the_config` is cut with the TP=2
// options, which are not ported (#2046).

#[test]
fn cache_disk_max_age_takes_a_unit() {
    let max_age = |value: &str| {
        let (_, _, config) =
            text::parse(&args(&["-m", "a.gguf", "--cache-disk-max-age", value]), &[], &float)
                .unwrap()
                .unwrap();
        config.cache_disk_max_age_seconds
    };
    assert_eq!(max_age("45s"), Some(45));
    assert_eq!(max_age("90m"), Some(5400));
    assert_eq!(max_age("24h"), Some(86400));
    assert_eq!(max_age("7d"), Some(604800));
    let (_, _, plain) = text::parse(&args(&["-m", "a.gguf"]), &[], &float).unwrap().unwrap();
    assert_eq!(plain.cache_disk_max_age_seconds, None);
    for invalid in ["", "24", "h", "0h", "-1h", "+1h", "1.5h", "1H", "1 h", "1w", "1hm"] {
        assert_eq!(text::duration_seconds(invalid.as_bytes()), None, "{invalid:?}");
        assert_eq!(
            error(text::parse(&args(&["--cache-disk-max-age", invalid]), &[], &float)),
            format!(
                "--cache-disk-max-age must be a positive whole number followed by s, m, h or \
d, such as 24h, not '{invalid}'"
            )
        );
    }
    // Seconds that fit a signed 64-bit count, and no more.
    assert_eq!(text::duration_seconds(b"9223372036854775807s"), Some(i64::MAX as u64));
    assert_eq!(text::duration_seconds(b"9223372036854775808s"), None);
    assert_eq!(text::duration_seconds(b"106751991167301d"), None);
}

/// The first line of clap's message, after `error: `.
fn error<T>(result: Result<T, Vec<u8>>) -> String {
    let text = String::from_utf8(result.err().unwrap()).unwrap();
    text.lines().next().unwrap().strip_prefix("error: ").unwrap().to_owned()
}

#[test]
fn custom_options_report_their_errors() {
    assert_eq!(
        error(text::parse(
            &args(&["--served-model-name=a", "--served-model-name", "a"]),
            &[],
            &float
        )),
        "duplicate --served-model-name"
    );
    assert_eq!(
        error(text::parse(&args(&["--cache-ram-bytes", "-1"]), &[], &float)),
        "--cache-ram-bytes must be off or a byte count (0 = auto), not '-1'"
    );
    assert_eq!(
        error(rerank::parse(&args(&["--log-level=loud"]), &[], &float)),
        "--log-level must be error, warn, info or debug"
    );
    assert_eq!(
        error(speech::parse(
            b"tts",
            &args(&["--voice-lang", "a=en", "--voice-lang=a=it"]),
            &[],
            &float
        )),
        "duplicate --voice-lang name"
    );
    assert_eq!(
        error(speech::parse(b"tts", &args(&["--voice", "=x"]), &[], &float)),
        "--voice expects NAME=VALUE"
    );
    assert_eq!(
        error(image::parse(&args(&["--lora-default", "a:"]), &[], &float, &float)),
        "--lora-default expects NAME:SCALE"
    );
    assert_eq!(
        error(rerank::parse(&args(&["-j", "1"]), &[], &float)),
        "unexpected argument '-j' found"
    );
    assert_eq!(
        error(text::parse(&args(&["-c", "4294967296"]), &[], &float)),
        "invalid value '4294967296' for '--context <N>': not an unsigned 32-bit integer"
    );
}

#[test]
fn modality_defaults_set_by_the_command_line() {
    let (server, _, config) =
        image::parse(&args(&["--lora-default=a:b:0.5"]), &[], &float, &float).unwrap().unwrap();
    assert_eq!(server.max_request_bytes, None);
    assert_eq!(config.lora_defaults, [(b"a:b".to_vec(), 0.5)]);
    assert_eq!(config.steps_default, None);
    for (value, steps) in [("2", 2), ("20", 20), ("100", 100)] {
        let (_, _, config) =
            image::parse(&args(&["--steps-default", value]), &[], &float, &float).unwrap().unwrap();
        assert_eq!(config.steps_default, Some(steps));
    }
    for value in ["1", "101", "0", "x", "8.0", "", "18446744073709551617"] {
        assert_eq!(
            error(image::parse(&args(&[&format!("--steps-default={value}")]), &[], &float, &float)),
            "--steps-default must be an integer from 2 to 100",
            "{value}"
        );
    }
    let (_, _, config) = speech::parse(b"asr", &args(&[]), &[], &float).unwrap().unwrap();
    assert_eq!(config.context, 1024);
    assert!(speech::parse(b"asr", &args(&["--voice", "a=b"]), &[], &float).is_err());
    assert!(video::parse(&args(&["--help"]), &float).unwrap().is_none());
}

#[test]
fn overview_lists_every_modality() {
    let text = String::from_utf8(overview()).unwrap();
    assert!(text.contains("Usage: gufo serve [OPTIONS] [COMMAND]\n"), "{text}");
    assert!(text.contains("--log-level <LEVEL>"), "{text}");
    // rusty-gufo: the overview lists the modalities this build serves, so
    // its name column stays as wide as `embedding`.
    assert!(text.contains("\n  embedding  Serve EmbeddingGemma 2"), "{text}");
    assert!(!text.contains("frame-postprocess"), "{text}");
    assert!(text.contains("-h, --help"), "{text}");
}
