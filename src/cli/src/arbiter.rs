//! `gufo arbiter`: shares the GPU between `gufo serve` processes. Servers
//! started with `--arbiter HOST:PORT` report to it; it throttles text
//! generation while a streamed TTS falls behind real time
//! (`gufo_serve::arbiter`). gufo-cli parses its command line, rusty-gufo's
//! own beside Gufo's.

use gufo_serve::arbiter::{ArbiterConfig, ArbiterService, DEFAULT_PORT};
use gufo_serve::http::HttpServerOptions;
use gufo_serve::http::server::{HttpServer, HttpServices};
use gufo_serve::logging::{self, LogLevel};

use crate::exit::ExitCode;
use crate::host::text;

struct Options {
    host: String,
    port: i32,
    config: String,
    log_level: Option<LogLevel>,
    verbose: bool,
}

impl Options {
    /// The options of the command line gufo-cli parsed.
    fn of(request: &gufo_cli::rusty_gufo::Arbiter) -> Self {
        Self {
            host: request.host.as_deref().map_or_else(|| "127.0.0.1".into(), text),
            port: request.port.unwrap_or(i32::from(DEFAULT_PORT)),
            config: request.config.as_deref().map(text).unwrap_or_default(),
            // The parser checked the name.
            log_level: request
                .log_level
                .as_deref()
                .and_then(|name| LogLevel::from_name(&text(name))),
            verbose: request.verbose,
        }
    }
}

/// Runs `gufo arbiter` as gufo-cli parsed it.
pub fn run(request: &gufo_cli::rusty_gufo::Arbiter) -> ExitCode {
    let options = Options::of(request);
    let config = if options.config.is_empty() {
        ArbiterConfig::default()
    } else {
        match std::fs::read_to_string(&options.config)
            .map_err(|e| e.to_string())
            .and_then(|text| ArbiterConfig::parse(&text))
        {
            Ok(config) => config,
            Err(error) => {
                eprintln!("Error: {}: {error}", options.config);
                return ExitCode::from(1);
            }
        }
    };
    logging::set_level(if options.verbose {
        LogLevel::Debug
    } else {
        options.log_level.unwrap_or(LogLevel::Info)
    });
    let rules = format!(
        "min_share={} lease_ms={} tts_buffer_target_s={} instance_rules={}",
        config.min_share,
        config.lease.as_millis(),
        config.tts_buffer_target_s,
        config.instances.len()
    );
    let service = match ArbiterService::start(config) {
        Ok(service) => service,
        Err(error) => {
            eprintln!("Error starting the arbiter: {error}");
            return ExitCode::from(1);
        }
    };
    let services = HttpServices { arbiter: Some(service), ..HttpServices::default() };
    let server = match HttpServer::new(
        &options.host,
        options.port,
        None,
        services,
        HttpServerOptions::default(),
    ) {
        Ok(server) => server,
        Err(error) => {
            eprintln!("Error starting the arbiter: {error}");
            return ExitCode::from(1);
        }
    };
    if let Err(error) = server.start() {
        eprintln!("Error starting the arbiter: {error}");
        return ExitCode::from(1);
    }
    logging::info(
        "arbiter",
        &format!("event=arbiter_started address={}:{} {rules}", options.host, server.port()),
    );
    server.run(true);
    ExitCode::SUCCESS
}
