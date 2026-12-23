//! The Loom runtime, `libloom_text_embed`, behind a safe interface: Loom's
//! text model layer (AMD's hrx-system) that serves loom-fun packages on the
//! GPU through Loom's own driver (libamdf over KFD), with no ROCm.
//!
//! The library is opened with `dlopen` when the first package opens
//! ([`runtime`]), so `gufo` starts, and serves every other model, without
//! it; it is never loaded into a process that only uses HIP, whose runtime
//! cannot share the GPU with libamdf. `loom_text_embed.h` beside this crate
//! is upstream's C API, copied verbatim; `layout.c` checks this crate's
//! declarations against it at build time.
//!
//! [`TextEmbed`] is the C API as safe methods. [`Model`] implements it over
//! the library; tests of the model crate implement it with a fake. Every
//! call on one model and its handles is serialized by `&mut Model`, as the
//! C API requires; a handle dropped elsewhere is released by the model's
//! next call.

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod library;
#[allow(unsafe_code)]
mod model;
#[allow(unsafe_code)]
mod sys;

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub use model::{Checkpoint, Decoder, Loom, Model, Request};

/// `LOOM_TEXT_EMBED_ABI_VERSION`: the C API this crate declares (layout.c
/// asserts the header's value).
pub const ABI_VERSION: u32 = 2;

/// `LOOM_TEXT_EMBED_HRX_LOOM`: the Loom SDK release the runtime is built
/// from; packages must be built for its series.
pub const HRX_LOOM: &str = env!("GUFO_LOOM_HRX_LOOM");

/// The library's file name.
pub const LIBRARY: &str = "libloom_text_embed.so";

/// Token slots per row of a drafted epoch: its outputs, and the proposals a
/// row brings to [`TextEmbed::verify_batch_drafts`] (`drafts[16 * i ...]`).
pub const DRAFT_SLOTS: usize = 16;

/// An explicit library path, tried alone when set (for development against
/// a runtime outside the install layout).
pub const LIBRARY_VARIABLE: &str = "GUFO_LOOM_LIBRARY";

/// A failed call: the runtime's message (`loom_text_embed_error`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// How a package opens (`loom_text_embed_options_ex_t`); Loom opens its
/// default device, the first AMD GPU.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpenOptions {
    /// model.json of a package, or its directory.
    pub model_path: String,
    /// Named preset; empty selects the card's unambiguous preset.
    pub preset: String,
    /// Shared parameter/state budget in bytes; zero imposes no limit.
    pub memory_bytes: u64,
    /// Resident rows (concurrent sessions); zero keeps the preset's count.
    pub rows: u32,
    /// Retained row checkpoints; zero selects 64.
    pub checkpoints: u32,
    /// Opens with the logits capability (the package declares
    /// `llm.logits`).
    pub logits: bool,
    /// Backs state with Loom's elastic pool (checkpoint images need it).
    pub elastic: bool,
    /// Sizes the KV pool for every row at this context; zero keeps the
    /// default.
    pub row_context: u64,
    /// Nonzero: the spans one epoch holds (at least rows, at most the
    /// package's prefill capacity). Zero: one span per row.
    pub span_capacity: u32,
}

/// `loom_text_embed_info_t`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Info {
    pub model_id: String,
    pub context_capacity: u32,
    /// Largest token count of one prefill call's packed shape.
    pub prefill_capacity: u32,
    pub rows: u32,
    /// Proposed tokens per drafted step; zero without a drafter.
    pub draft_depth: u32,
    /// Widest packed decode epoch.
    pub max_epoch_spans: u32,
    /// Most images one request may carry; zero without vision.
    pub max_images: u32,
}

/// `loom_text_embed_logits_info_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LogitsInfo {
    pub supported: bool,
    pub enabled: bool,
    /// Floats per logit row.
    pub width: u32,
    pub max_rows: u32,
}

/// `loom_text_embed_memory_t`: device memory the open model holds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryInfo {
    pub device_bytes: u64,
    pub state_tokens: u64,
    pub free_tokens: u64,
    pub page_bytes: u64,
    pub block_size: u32,
}

/// `loom_text_embed_image_layout_t`: how checkpoint images are laid out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ImageLayout {
    pub block_size: u32,
    pub fixed_bytes: u64,
    pub page_bytes: u64,
    pub supported: bool,
}

/// `loom_text_embed_checkpoint_info_t`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckpointInfo {
    pub position: u32,
    pub source_position: u32,
    pub token: i32,
    pub has_prediction: i32,
}

/// `loom_text_embed_gpu_t`: the GPU a default device opens.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Gpu {
    /// Compiler target, e.g. `gfx1151`; empty without an AMD GPU.
    pub target: String,
    pub memory_bytes: u64,
}

/// A rendered chat request: its prompt tokens (empty when only counted) and
/// count, and the prepared request when one was asked for.
pub struct Prepared<R> {
    pub tokens: Vec<i32>,
    pub count: usize,
    pub request: Option<R>,
}

/// A size query's answer (`*out_size` of the output calls that report the
/// whole size): the text when it fit the capacity, else the bytes it needs;
/// nothing was copied then, and a call with that much room returns it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SizedText {
    Fits(Vec<u8>),
    Needs(usize),
}

/// One row of a drafted epoch: the accepted continuation, ending in the
/// row's new pending selection, and the tokens that entered state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Verified {
    pub tokens: Vec<i32>,
    pub consumed: u32,
}

/// Opens packages: the loaded runtime, or a test's fake.
pub trait Runtime: Send + Sync {
    type Embed: TextEmbed;

    /// The GPU a default device URI opens (`loom_text_embed_query_gpu`).
    fn query_gpu(&self) -> Result<Gpu>;

    /// Opens a package (`loom_text_embed_open_ex`).
    fn open(&self, options: &OpenOptions) -> Result<Self::Embed>;
}

/// One opened package: `loom_text_embed.h` as safe calls. Rows are indices
/// below [`Info::rows`]; a call on another row fails (getters return zero).
/// Methods returning `Result<bool>` report missing capacity as `false`.
/// Output buffers are sized by the caller, as in C.
pub trait TextEmbed: Send + 'static {
    type Request: Send + Sync + 'static;
    type Decoder: Send + 'static;
    type Checkpoint: Send + Sync + 'static;

    fn info(&self) -> &Info;
    fn logits_info(&mut self) -> LogitsInfo;
    fn memory(&mut self) -> MemoryInfo;
    fn image_layout(&mut self) -> ImageLayout;
    fn vocabulary_size(&mut self) -> i32;
    fn is_stop_token(&mut self, token: i32) -> bool;

    /// Renders an OpenAI chat body with the package's chat program: its
    /// tokens into `capacity` (`None` counts only), and with `request` the
    /// prepared request.
    fn chat_prepare(
        &mut self,
        body: &[u8],
        capacity: Option<usize>,
        request: bool,
    ) -> Result<Prepared<Self::Request>>;
    /// The input ranges `(offset, count)` a request's images replace.
    fn request_media(&mut self, request: &Self::Request) -> Vec<(u32, u32)>;
    fn request_project(&mut self, request: &Self::Request) -> Result<()>;
    fn request_logits(&mut self, request: &Self::Request) -> bool;
    fn row_prefill_request(
        &mut self,
        row: u32,
        request: &Self::Request,
        offset: usize,
        count: usize,
        select: bool,
    ) -> Result<()>;
    fn output_feed(
        &mut self,
        request: &Self::Request,
        text: &[u8],
        last: bool,
        capacity: usize,
    ) -> Result<Vec<u8>>;
    fn output_close(&mut self, request: &Self::Request, capacity: usize) -> Result<Vec<u8>>;
    /// Parses the withheld tool calls into a JSON array of
    /// `{"id","type":"function","function":{"name","arguments"}}`
    /// (`truncated`: the output hit its token limit; an unfinished call is
    /// dropped). The parse runs once: a call with too little room gets the
    /// size, and one with room the same array. A parse the package's
    /// program rejects fails (the error says why) and returns no calls.
    fn output_tools(
        &mut self,
        request: &Self::Request,
        truncated: bool,
        capacity: usize,
    ) -> Result<SizedText>;
    /// The text the output reader kept back for the tool-call parser, as a
    /// size query.
    fn output_withheld(&mut self, request: &Self::Request, capacity: usize) -> Result<SizedText>;

    fn tokenize(&mut self, text: &[u8], match_special: bool, capacity: usize) -> Result<Vec<i32>>;
    fn detokenize(&mut self, tokens: &[i32], capacity: usize) -> Result<Vec<u8>>;
    fn decoder_open(&mut self) -> Result<Self::Decoder>;
    fn decoder_feed(
        &mut self,
        decoder: &mut Self::Decoder,
        tokens: &[i32],
        capacity: usize,
    ) -> Result<Vec<u8>>;
    fn decoder_reset(&mut self, decoder: &mut Self::Decoder) -> Result<()>;

    fn row_begin(
        &mut self,
        row: u32,
        request: Option<&Self::Request>,
        extent: u64,
        fresh: bool,
    ) -> Result<bool>;
    fn row_extend(&mut self, row: u32, extent: u64) -> Result<bool>;
    fn row_extent(&mut self, row: u32) -> u64;
    fn row_bind(&mut self, row: u32, request: &Self::Request) -> Result<()>;
    fn row_end(&mut self, row: u32);
    fn row_reset(&mut self, row: u32) -> Result<()>;
    fn row_prefill(&mut self, row: u32, tokens: &[i32]) -> Result<()>;
    fn row_decode(&mut self, row: u32) -> Result<()>;
    fn row_token(&mut self, row: u32) -> i32;
    fn row_is_eos(&mut self, row: u32) -> bool;
    fn row_position(&mut self, row: u32) -> u64;
    fn row_is_logit(&mut self, row: u32) -> bool;
    /// The row's logit row into `out`; the floats written.
    fn row_logits(&mut self, row: u32, out: &mut [f32]) -> Result<usize>;
    /// One packed epoch; rows must be distinct.
    fn decode_batch(&mut self, rows: &[u32]) -> Result<()>;
    /// One packed epoch where row `i` consumes `tokens[i]`.
    fn decode_batch_tokens(&mut self, rows: &[u32], tokens: &[i32]) -> Result<()>;
    /// One drafted epoch, accepting at most `limits[i]` new selections.
    fn verify_batch(&mut self, rows: &[u32], limits: &[u32]) -> Result<Vec<Verified>>;
    /// [`Self::verify_batch`] where a row may bring its own proposals
    /// (copied from its context): a drafted row (`limits[i] > 0`) with
    /// `draft_counts[i] > 0` verifies `drafts[DRAFT_SLOTS * i ..]` (at most
    /// the draft depth of them) instead of the device drafter's, accepting
    /// at most `min(limits[i], draft_counts[i] + 1)` new selections.
    fn verify_batch_drafts(
        &mut self,
        rows: &[u32],
        limits: &[u32],
        drafts: &[i32],
        draft_counts: &[u32],
    ) -> Result<Vec<Verified>>;

    fn row_pin(&mut self, row: u32) -> Result<Option<Self::Checkpoint>>;
    /// Restores the row; `false` when pool capacity is short.
    fn row_restore(&mut self, row: u32, checkpoint: &Self::Checkpoint) -> Result<bool>;
    fn checkpoint_release(&mut self, checkpoint: Self::Checkpoint);
    fn checkpoint_export(
        &mut self,
        checkpoint: &Self::Checkpoint,
    ) -> Result<(Vec<u8>, CheckpointInfo)>;
    fn checkpoint_import(
        &mut self,
        info: &CheckpointInfo,
        image: &[u8],
    ) -> Result<Option<Self::Checkpoint>>;
}

/// Where the runtime is looked for, in order: `GUFO_LOOM_LIBRARY` alone when
/// set; else `<prefix>/lib/gufo` beside the binary's `bin` (the install
/// layout), the build's runtime (a `loom-text-embed` pkg-config module),
/// then the loader's search path.
fn candidates(variable: Option<&str>, executable: Option<&Path>) -> (Vec<PathBuf>, bool) {
    if let Some(path) = variable.filter(|path| !path.is_empty()) {
        return (vec![PathBuf::from(path)], true);
    }
    let mut paths = Vec::new();
    if let Some(prefix) = executable.and_then(Path::parent).and_then(Path::parent) {
        paths.push(prefix.join("lib").join("gufo").join(LIBRARY));
    }
    if let Some(build) = option_env!("GUFO_LOOM_BUILD_LIBRARY").filter(|path| !path.is_empty()) {
        paths.push(PathBuf::from(build));
    }
    (paths, false)
}

/// Opens the first candidate that exists; without one, the loader's search
/// path. The error names every place looked in.
fn load() -> std::result::Result<Loom, String> {
    let variable = std::env::var(LIBRARY_VARIABLE).ok();
    let executable = std::env::current_exe().ok();
    let (paths, explicit) = candidates(variable.as_deref(), executable.as_deref());
    let mut tried = String::new();
    for path in &paths {
        tried.push_str(&format!("\n  {}", path.display()));
        if !explicit && !path.is_file() {
            continue;
        }
        let name = path.to_string_lossy();
        return Loom::open(&name).map_err(|error| {
            if explicit { format!("{LIBRARY_VARIABLE}={name}: {error}") } else { error.to_string() }
        });
    }
    Loom::open(LIBRARY).map_err(|error| {
        if error.message().contains("another Gufo build") {
            return error.to_string();
        }
        format!(
            "{LIBRARY} was not found; looked in:{tried}\n  the library search path ({error}); \
             set {LIBRARY_VARIABLE} to its path"
        )
    })
}

/// The Loom runtime, loaded on the first call; later calls return the same
/// runtime or the same error.
pub fn runtime() -> Result<&'static Loom> {
    static RUNTIME: OnceLock<std::result::Result<Loom, String>> = OnceLock::new();
    RUNTIME
        .get_or_init(load)
        .as_ref()
        .map_err(|error| Error::new(format!("loom: the Loom runtime is not available: {error}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_header_names_the_sdk() {
        assert_eq!(HRX_LOOM, "0.3.0");
        let header = include_str!("../loom_text_embed.h");
        assert!(header.contains(&format!("#define LOOM_TEXT_EMBED_ABI_VERSION {ABI_VERSION}\n")));
    }

    #[test]
    fn the_variable_alone_names_the_library() {
        let (paths, explicit) = candidates(Some("/x/libloom.so"), Some(Path::new("/p/bin/gufo")));
        assert_eq!(paths, [PathBuf::from("/x/libloom.so")]);
        assert!(explicit);
        let (paths, explicit) = candidates(Some(""), Some(Path::new("/p/bin/gufo")));
        assert!(!explicit);
        assert_eq!(paths[0], PathBuf::from("/p/lib/gufo/libloom_text_embed.so"));
    }

    #[test]
    fn a_missing_explicit_library_is_an_error() {
        let error = Loom::open("/gufo-missing/libloom_text_embed.so")
            .err()
            .expect("a missing library does not open");
        assert!(error.message().contains("/gufo-missing/libloom_text_embed.so"), "{error}");
    }
}
