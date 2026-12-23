//! The C API of `loom_text_embed.h` as Rust declares it: the structures, the
//! opaque handles and the function table resolved from the library.
//! `layout.c` checks the same layouts and signatures against the header.

use std::ffi::{c_char, c_int};
use std::mem::{offset_of, size_of};

/// `loom_text_embed_t`.
#[repr(C)]
pub(crate) struct Embed {
    _opaque: [u8; 0],
}

/// `loom_text_embed_request_t`.
#[repr(C)]
pub(crate) struct Request {
    _opaque: [u8; 0],
}

/// `loom_text_embed_decoder_t`.
#[repr(C)]
pub(crate) struct Decoder {
    _opaque: [u8; 0],
}

/// `loom_text_embed_checkpoint_t`.
#[repr(C)]
pub(crate) struct Checkpoint {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Options {
    pub model_path: *const c_char,
    pub preset: *const c_char,
    pub device_uri: *const c_char,
    pub memory_bytes: u64,
    pub rows: u32,
    pub checkpoints: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct OptionsEx {
    pub struct_size: u32,
    pub base: Options,
    pub logits: u32,
    pub elastic: u32,
    pub row_context: u64,
    pub span_capacity: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Info {
    pub model_id: [c_char; 256],
    pub context_capacity: u32,
    pub prefill_capacity: u32,
    pub rows: u32,
    pub draft_depth: u32,
    pub max_epoch_spans: u32,
    pub max_images: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct ImageLayout {
    pub block_size: u32,
    pub fixed_bytes: u64,
    pub page_bytes: u64,
    pub supported: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CheckpointInfo {
    pub position: u32,
    pub source_position: u32,
    pub token: i32,
    pub has_prediction: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct LogitsInfo {
    pub supported: u32,
    pub enabled: u32,
    pub width: u32,
    pub max_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct Memory {
    pub device_bytes: u64,
    pub state_tokens: u64,
    pub free_tokens: u64,
    pub page_bytes: u64,
    pub block_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Gpu {
    pub target: [c_char; 32],
    pub memory_bytes: u64,
}

// The layouts layout.c asserts against the header.
const _: () = {
    assert!(size_of::<Options>() == 40);
    assert!(offset_of!(Options, model_path) == 0);
    assert!(offset_of!(Options, preset) == 8);
    assert!(offset_of!(Options, device_uri) == 16);
    assert!(offset_of!(Options, memory_bytes) == 24);
    assert!(offset_of!(Options, rows) == 32);
    assert!(offset_of!(Options, checkpoints) == 36);
    assert!(size_of::<OptionsEx>() == 72);
    assert!(offset_of!(OptionsEx, struct_size) == 0);
    assert!(offset_of!(OptionsEx, base) == 8);
    assert!(offset_of!(OptionsEx, logits) == 48);
    assert!(offset_of!(OptionsEx, elastic) == 52);
    assert!(offset_of!(OptionsEx, row_context) == 56);
    assert!(offset_of!(OptionsEx, span_capacity) == 64);
    assert!(size_of::<Info>() == 280);
    assert!(offset_of!(Info, model_id) == 0);
    assert!(offset_of!(Info, context_capacity) == 256);
    assert!(offset_of!(Info, prefill_capacity) == 260);
    assert!(offset_of!(Info, rows) == 264);
    assert!(offset_of!(Info, draft_depth) == 268);
    assert!(offset_of!(Info, max_epoch_spans) == 272);
    assert!(offset_of!(Info, max_images) == 276);
    assert!(size_of::<ImageLayout>() == 32);
    assert!(offset_of!(ImageLayout, block_size) == 0);
    assert!(offset_of!(ImageLayout, fixed_bytes) == 8);
    assert!(offset_of!(ImageLayout, page_bytes) == 16);
    assert!(offset_of!(ImageLayout, supported) == 24);
    assert!(size_of::<CheckpointInfo>() == 16);
    assert!(offset_of!(CheckpointInfo, position) == 0);
    assert!(offset_of!(CheckpointInfo, source_position) == 4);
    assert!(offset_of!(CheckpointInfo, token) == 8);
    assert!(offset_of!(CheckpointInfo, has_prediction) == 12);
    assert!(size_of::<LogitsInfo>() == 16);
    assert!(offset_of!(LogitsInfo, supported) == 0);
    assert!(offset_of!(LogitsInfo, enabled) == 4);
    assert!(offset_of!(LogitsInfo, width) == 8);
    assert!(offset_of!(LogitsInfo, max_rows) == 12);
    assert!(size_of::<Memory>() == 40);
    assert!(offset_of!(Memory, device_bytes) == 0);
    assert!(offset_of!(Memory, state_tokens) == 8);
    assert!(offset_of!(Memory, free_tokens) == 16);
    assert!(offset_of!(Memory, page_bytes) == 24);
    assert!(offset_of!(Memory, block_size) == 32);
    assert!(size_of::<Gpu>() == 40);
    assert!(offset_of!(Gpu, target) == 0);
    assert!(offset_of!(Gpu, memory_bytes) == 32);
};

/// Declares the function table and its resolution: every function of the
/// header's API that Gufo's `loom_api.hpp` binds, with the signature
/// layout.c checks.
macro_rules! api {
    ($($field:ident = $symbol:literal: fn($($arg:ty),*) $(-> $ret:ty)?;)*) => {
        /// The library's functions, resolved together.
        pub(crate) struct Api {
            $(pub $field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
        }

        impl Api {
            /// Resolves every function from `library`.
            ///
            /// # Safety
            /// `library` must be a Loom runtime built from `loom_text_embed.h`
            /// (whose signatures layout.c checks), and the table must not be
            /// used after the library is closed.
            pub(crate) unsafe fn resolve(
                library: &crate::library::Library,
            ) -> Result<Self, crate::Error> {
                Ok(Self {
                    // SAFETY: each type is the symbol's signature in the header.
                    $($field: unsafe { library.symbol($symbol)? },)*
                })
            }
        }
    };
}

api! {
    chat_prepare = c"loom_text_embed_chat_prepare":
        fn(*mut Embed, *const c_char, usize, *mut i32, usize, *mut usize, *mut *mut Request) -> c_int;
    checkpoint_export = c"loom_text_embed_checkpoint_export":
        fn(*mut Embed, *const Checkpoint, *mut u8, usize, *mut usize, *mut CheckpointInfo) -> c_int;
    checkpoint_import = c"loom_text_embed_checkpoint_import":
        fn(*mut Embed, *const CheckpointInfo, *const u8, usize, *mut *mut Checkpoint) -> c_int;
    checkpoint_release = c"loom_text_embed_checkpoint_release": fn(*mut Embed, *mut Checkpoint);
    close = c"loom_text_embed_close": fn(*mut Embed);
    decode_batch = c"loom_text_embed_decode_batch": fn(*mut Embed, *const u32, usize) -> c_int;
    decode_batch_tokens = c"loom_text_embed_decode_batch_tokens":
        fn(*mut Embed, *const u32, usize, *const i32) -> c_int;
    decoder_feed = c"loom_text_embed_decoder_feed":
        fn(*mut Decoder, *const i32, usize, *mut c_char, usize, *mut usize) -> c_int;
    decoder_free = c"loom_text_embed_decoder_free": fn(*mut Decoder);
    decoder_open = c"loom_text_embed_decoder_open": fn(*mut Embed, *mut *mut Decoder) -> c_int;
    decoder_reset = c"loom_text_embed_decoder_reset": fn(*mut Decoder) -> c_int;
    detokenize = c"loom_text_embed_detokenize":
        fn(*mut Embed, *const i32, usize, *mut c_char, usize, *mut usize) -> c_int;
    error = c"loom_text_embed_error": fn(*const Embed) -> *const c_char;
    image_layout = c"loom_text_embed_image_layout": fn(*mut Embed, *mut ImageLayout);
    info = c"loom_text_embed_info": fn(*const Embed, *mut Info);
    is_stop_token = c"loom_text_embed_is_stop_token": fn(*const Embed, i32) -> c_int;
    logits_info = c"loom_text_embed_logits_info": fn(*const Embed, *mut LogitsInfo);
    memory = c"loom_text_embed_memory": fn(*const Embed, *mut Memory);
    open_ex = c"loom_text_embed_open_ex":
        fn(*const OptionsEx, *mut *mut Embed, *mut c_char, usize) -> c_int;
    output_close = c"loom_text_embed_output_close":
        fn(*mut Request, *mut c_char, usize, *mut usize) -> c_int;
    output_feed = c"loom_text_embed_output_feed":
        fn(*mut Request, *const c_char, usize, c_int, *mut c_char, usize, *mut usize) -> c_int;
    output_tools = c"loom_text_embed_output_tools":
        fn(*mut Request, c_int, *mut c_char, usize, *mut usize) -> c_int;
    output_withheld = c"loom_text_embed_output_withheld":
        fn(*mut Request, *mut c_char, usize, *mut usize) -> c_int;
    query_gpu = c"loom_text_embed_query_gpu": fn(*mut Gpu, *mut c_char, usize) -> c_int;
    request_free = c"loom_text_embed_request_free": fn(*mut Request);
    request_logits = c"loom_text_embed_request_logits": fn(*const Request) -> c_int;
    request_media = c"loom_text_embed_request_media":
        fn(*const Request, *mut u32, *mut u32, usize) -> usize;
    request_project = c"loom_text_embed_request_project": fn(*mut Request) -> c_int;
    row_begin = c"loom_text_embed_row_begin":
        fn(*mut Embed, u32, *const Request, u64, c_int) -> c_int;
    row_bind = c"loom_text_embed_row_bind": fn(*mut Embed, u32, *const Request) -> c_int;
    row_decode = c"loom_text_embed_row_decode": fn(*mut Embed, u32) -> c_int;
    row_end = c"loom_text_embed_row_end": fn(*mut Embed, u32);
    row_extend = c"loom_text_embed_row_extend": fn(*mut Embed, u32, u64) -> c_int;
    row_extent = c"loom_text_embed_row_extent": fn(*mut Embed, u32) -> u64;
    row_is_eos = c"loom_text_embed_row_is_eos": fn(*mut Embed, u32) -> c_int;
    row_is_logit = c"loom_text_embed_row_is_logit": fn(*mut Embed, u32) -> c_int;
    row_logits = c"loom_text_embed_row_logits":
        fn(*mut Embed, u32, *mut f32, usize, *mut usize) -> c_int;
    row_pin = c"loom_text_embed_row_pin": fn(*mut Embed, u32, *mut *mut Checkpoint) -> c_int;
    row_position = c"loom_text_embed_row_position": fn(*mut Embed, u32) -> u64;
    row_prefill = c"loom_text_embed_row_prefill": fn(*mut Embed, u32, *const i32, usize) -> c_int;
    row_prefill_request = c"loom_text_embed_row_prefill_request":
        fn(*mut Embed, u32, *mut Request, usize, usize, c_int) -> c_int;
    row_reset = c"loom_text_embed_row_reset": fn(*mut Embed, u32) -> c_int;
    row_restore = c"loom_text_embed_row_restore":
        fn(*mut Embed, u32, *const Checkpoint, *mut c_int) -> c_int;
    row_token = c"loom_text_embed_row_token": fn(*mut Embed, u32) -> i32;
    tokenize = c"loom_text_embed_tokenize":
        fn(*mut Embed, *const c_char, usize, c_int, *mut i32, usize, *mut usize) -> c_int;
    verify_batch = c"loom_text_embed_verify_batch":
        fn(*mut Embed, *const u32, usize, *const u32, *mut i32, *mut u32, *mut u32) -> c_int;
    verify_batch_drafts = c"loom_text_embed_verify_batch_drafts":
        fn(
            *mut Embed, *const u32, usize, *const u32, *const i32, *const u32, *mut i32, *mut u32,
            *mut u32
        ) -> c_int;
    vocabulary_size = c"loom_text_embed_vocabulary_size": fn(*mut Embed) -> i32;
}
