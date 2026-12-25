//! What only rusty-gufo's command line has, outside Gufo's verbatim modules:
//! the server options `--api-key`, `--arbiter` and `--sse-ping-interval`,
//! `gufo serve llm`'s `--api-compat`, `--responses-reasoning-target` and
//! `--cache-ram-warm-bytes`, `--diarization-model` and `--live-delay` of `gufo
//! serve asr` and `gufo transcribe`, the `gufo arbiter` command and the help topics
//! `arbiter` and `model`. The verbatim modules reach this module only
//! at the lines marked `rusty-gufo:`. The binary checks the values, as Gufo's
//! host checks Gufo's.

use crate::dispatch::{Host, error, print, usage_error};
use crate::parser::{Kind, Parsed, Parser};

/// The server options of every `gufo serve` modality that only rusty-gufo
/// has; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Server {
    /// `--api-key`: the key requests must present.
    pub api_key: Option<Vec<u8>>,
    /// `--arbiter`: the `gufo arbiter` to report to, `HOST:PORT`.
    pub arbiter: Option<Vec<u8>>,
    /// `--sse-ping-interval`: seconds a stream may stay silent.
    pub sse_ping_interval: Option<i64>,
}

/// The indices of the server options in a parser.
pub(crate) struct ServerOptions {
    api_key: usize,
    arbiter: usize,
    sse_ping_interval: usize,
}

impl ServerOptions {
    /// Registers the options after Gufo's server options, under their
    /// heading, so they are accepted on either side of the modality.
    pub(crate) fn add(parser: &mut Parser) -> Self {
        const SERVER: &[u8] = b"Server";
        Self {
            api_key: parser.add(
                b"",
                b"--api-key",
                b"KEY",
                b"Require Bearer or X-Api-Key authorization outside health routes",
                SERVER,
                Kind::Bytes,
            ),
            arbiter: parser.add(
                b"",
                b"--arbiter",
                b"HOST:PORT",
                b"Report to this gufo arbiter and follow its GPU grants",
                SERVER,
                Kind::Bytes,
            ),
            sse_ping_interval: parser.add(
                b"",
                b"--sse-ping-interval",
                b"N",
                b"Seconds a stream may stay silent before a ping (-1 disables) (default: 15)",
                SERVER,
                Kind::Int64,
            ),
        }
    }

    pub(crate) fn values(&self, parsed: &Parsed) -> Server {
        Server {
            api_key: parsed.bytes(self.api_key),
            arbiter: parsed.bytes(self.arbiter),
            sse_ping_interval: parsed.int64(self.sse_ping_interval),
        }
    }
}

/// Registers `--diarization-model`, the model that labels the words of a
/// transcription with speakers.
pub(crate) fn diarization_model(parser: &mut Parser) -> usize {
    parser.add(
        b"",
        b"--diarization-model",
        b"PATH",
        b"Speaker diarization model that labels transcripts with speakers (Nemotron 3 Diarization \
directory)",
        b"Model",
        Kind::Bytes,
    )
}

/// Registers `--speaker-model`, the model that tells known speakers from
/// strangers.
pub(crate) fn speaker_model(parser: &mut Parser) -> usize {
    parser.add(
        b"",
        b"--speaker-model",
        b"PATH",
        b"Speaker print model that recognizes known speakers by their voice beside \
--diarization-model (ReDimNet2+ or TitaNet Large directory)",
        b"Model",
        Kind::Bytes,
    )
}

/// Registers `--live-delay`, how long live transcription waits for more
/// audio.
pub(crate) fn live_delay(parser: &mut Parser) -> usize {
    parser.add(
        b"",
        b"--live-delay",
        b"LEVEL",
        b"How long live transcription waits for more audio, the longer the more accurate: minimal, \
low, medium, high or xhigh, for models with a choice (default: medium)",
        b"Model",
        Kind::Bytes,
    )
}

/// The `gufo serve llm` options that only rusty-gufo has; `None` keeps the
/// default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Llm {
    /// `--api-compat`: `gufo` or `llama.cpp`.
    pub api_compat: Option<Vec<u8>>,
    /// `--responses-reasoning-target`: `summary`, `reasoning-text` or
    /// `reasoning`.
    pub responses_reasoning_target: Option<Vec<u8>>,
    /// `--cache-ram-warm-bytes`.
    pub cache_ram_warm_bytes: Option<u64>,
}

/// The indices of the `gufo serve llm` options in a parser.
pub(crate) struct LlmOptions {
    api_compat: usize,
    responses_reasoning_target: usize,
    cache_ram_warm_bytes: usize,
}

impl LlmOptions {
    /// Registers the options through `add` (`Parser::add`) after Gufo's
    /// options of `serve llm`, each under the heading it belongs to.
    pub(crate) fn register(
        add: &mut impl FnMut(&[u8], &[u8], &[u8], &[u8], &[u8], Kind) -> usize,
    ) -> Self {
        // The two API options have a heading of their own: under Reasoning
        // Defaults, clap would move every help there to a line of its own.
        Self {
            cache_ram_warm_bytes: add(
                b"",
                b"--cache-ram-warm-bytes",
                b"N",
                b"Free RAM-cache memory committed before the server is ready and kept when idle, \
within the RAM-cache budget, so the first requests and those after a pause find it ready \
(default: the model's, 536870912 unless it sets one; 0 commits it as prefills need it and returns \
it after 30 s idle)",
                b"Cache",
                Kind::Unsigned,
            ),
            api_compat: add(
                b"",
                b"--api-compat",
                b"MODE",
                b"Request semantics where Gufo and llama.cpp differ: gufo or llama.cpp \
(default: gufo)",
                b"API",
                Kind::Bytes,
            ),
            responses_reasoning_target: add(
                b"",
                b"--responses-reasoning-target",
                b"TARGET",
                b"Responses reasoning field: summary, reasoning-text, or reasoning (default: \
summary)",
                b"API",
                Kind::Bytes,
            ),
        }
    }

    pub(crate) fn values(&self, parsed: &Parsed) -> Llm {
        Llm {
            api_compat: parsed.bytes(self.api_compat),
            responses_reasoning_target: parsed.bytes(self.responses_reasoning_target),
            cache_ram_warm_bytes: parsed.unsigned(self.cache_ram_warm_bytes),
        }
    }
}

/// The parsed `gufo arbiter` command line; `None` keeps the default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Arbiter {
    pub host: Option<Vec<u8>>,
    pub port: Option<i32>,
    /// `--config`: the rules file; without it the built-in defaults.
    pub config: Option<Vec<u8>>,
    /// `--log-level`, already checked.
    pub log_level: Option<Vec<u8>>,
    pub verbose: bool,
}

/// The parser of `gufo arbiter` and the indices of its options.
fn arbiter_parser() -> (Parser, [usize; 5]) {
    let mut parser = Parser::new(
        b"gufo arbiter",
        b"Share the GPU between gufo serve processes started with --arbiter: text generation \
yields while streamed speech falls behind real time.",
    );
    let indices = [
        parser.add(b"-i", b"--host", b"IP", b"Bind address", b"Server", Kind::Bytes),
        parser.add(b"-p", b"--port", b"N", b"Port to listen on", b"Server", Kind::Int),
        parser.add(
            b"",
            b"--config",
            b"FILE",
            b"Rules (TOML); built-in defaults without one",
            b"Rules",
            Kind::Bytes,
        ),
        parser.add(
            b"",
            b"--log-level",
            b"LEVEL",
            b"Log verbosity: error, warn, info or debug (default: info)",
            b"Logging",
            Kind::Custom,
        ),
        parser.add(
            b"-v",
            b"--verbose",
            b"",
            b"Shorthand for --log-level=debug",
            b"Logging",
            Kind::Flag,
        ),
    ];
    (parser, indices)
}

/// Runs `gufo arbiter` with the arguments after its name.
pub(crate) fn arbiter(host: &impl Host, args: &[&[u8]]) -> i32 {
    let (parser, [address, port, config, log_level, verbose]) = arbiter_parser();
    let parsed = parser.parse_with(args, &|_| None, &mut |index, name, value| {
        if index == log_level && !matches!(value, b"debug" | b"info" | b"warn" | b"error") {
            return Err([name, b" must be error, warn, info or debug"].concat());
        }
        Ok(())
    });
    match parsed {
        Err(message) if usage_error(&message) => {
            error(&[&message]);
            2
        }
        Err(message) => {
            error(&[b"Error: ", &message, b"\n"]);
            2
        }
        Ok(parsed) if parsed.help => {
            print(&parser.help());
            0
        }
        Ok(parsed) => host.arbiter(&Arbiter {
            host: parsed.bytes(address),
            port: parsed.int(port),
            config: parsed.bytes(config),
            log_level: parsed.bytes(log_level),
            verbose: parsed.flag(verbose),
        }),
    }
}

/// `gufo help <topic>` for the topics only rusty-gufo has: its own commands
/// and `model`, whose usage `gufo model --help` prints; `None` for others.
pub(crate) fn help(topic: &[u8], host: &impl Host) -> Option<i32> {
    match topic {
        b"arbiter" => Some(arbiter(host, &[b"--help"])),
        b"model" => Some(host.model(&[b"--help"])),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args<'a>(args: &[&'a str]) -> Vec<&'a [u8]> {
        args.iter().map(|arg| arg.as_bytes()).collect()
    }

    #[test]
    fn server_options_parse_beside_gufos() {
        let mut parser = Parser::new(b"gufo serve x", b"");
        let options = ServerOptions::add(&mut parser);
        let parsed = parser
            .parse(
                &args(&["--api-key", "-k", "--arbiter=h:1", "--sse-ping-interval", "-1"]),
                &|_| None,
            )
            .unwrap();
        assert_eq!(
            options.values(&parsed),
            Server {
                api_key: Some(b"-k".to_vec()),
                arbiter: Some(b"h:1".to_vec()),
                sse_ping_interval: Some(-1),
            }
        );
        let error = parser.parse(&args(&["--sse-ping-interval", "x"]), &|_| None).unwrap_err();
        let error = String::from_utf8(error).unwrap();
        assert!(
            error.starts_with(
                "error: invalid value 'x' for '--sse-ping-interval <N>': not an integer\n"
            ),
            "{error}"
        );
    }

    #[test]
    fn llm_options_keep_their_headings() {
        let mut parser = Parser::new(b"gufo serve llm", b"");
        let mut add = |short: &[u8], long: &[u8], hint: &[u8], help: &[u8], group: &[u8], kind| {
            parser.add(short, long, hint, help, group, kind)
        };
        let options = LlmOptions::register(&mut add);
        let parsed = parser
            .parse(&args(&["--api-compat", "llama.cpp", "--cache-ram-warm-bytes=0"]), &|_| None)
            .unwrap();
        assert_eq!(
            options.values(&parsed),
            Llm {
                api_compat: Some(b"llama.cpp".to_vec()),
                responses_reasoning_target: None,
                cache_ram_warm_bytes: Some(0),
            }
        );
        let help = String::from_utf8(parser.help()).unwrap();
        assert!(help.contains("Cache:\n      --cache-ram-warm-bytes <N>"), "{help}");
        assert!(
            help.contains(
                "API:\n      --api-compat <MODE>\n          Request semantics where Gufo and \
                 llama.cpp differ: gufo or llama.cpp (default: gufo)\n      \
                 --responses-reasoning-target <TARGET>\n"
            ),
            "{help}"
        );
    }

    #[test]
    fn arbiter_options() {
        let (parser, [host, port, _, log_level, verbose]) = arbiter_parser();
        let parsed = parser.parse(&args(&["-i", "::", "-p", "9", "-v"]), &|_| None).unwrap();
        assert_eq!(parsed.bytes(host), Some(b"::".to_vec()));
        assert_eq!(parsed.int(port), Some(9));
        assert!(parsed.flag(verbose) && parsed.bytes(log_level).is_none());
        assert!(parser.parse(&args(&["-p", "x"]), &|_| None).is_err());
        let help = String::from_utf8(parser.help()).unwrap();
        assert!(help.starts_with("Share the GPU between gufo serve processes"), "{help}");
        assert!(help.contains("Usage: gufo arbiter [OPTIONS]\n"), "{help}");
    }
}
