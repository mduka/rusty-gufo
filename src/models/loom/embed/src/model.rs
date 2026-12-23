//! The loaded runtime and an opened package over the C API.
//!
//! Soundness rests on three rules. Every call that passes a model or one of
//! its handles takes `&mut Model`, so calls on one model are serialized as
//! the C API requires. Each handle carries its model's identity and is
//! refused by any other model. A handle is freed only by its model: dropping
//! it queues the pointer, which the model's next call (or its drop) frees;
//! a handle that outlives its model is leaked rather than freed after
//! `loom_text_embed_close`.

use std::ffi::{CStr, CString, c_char, c_int};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::library::Library;
use crate::sys::{self, Api};
use crate::{
    CheckpointInfo, DRAFT_SLOTS, Error, Gpu, ImageLayout, Info, LogitsInfo, MemoryInfo,
    OpenOptions, Prepared, Result, Runtime, SizedText, TextEmbed, Verified,
};

/// The loaded library and its functions.
pub struct Loom {
    api: Api,
    path: String,
    /// Serializes `query_gpu`, which runs outside any model.
    gpu: Mutex<()>,
    // Dropped last: the functions above point into it.
    _library: Library,
}

impl Loom {
    /// Opens the library at `name` and resolves every function.
    pub(crate) fn open(name: &str) -> Result<Self> {
        let library = Library::open(name)?;
        // SAFETY: a library of this name is the Loom runtime, built from the
        // header whose signatures layout.c checks against `Api`; the table
        // lives in `Loom` beside the library, which it never outlives.
        let api = unsafe { Api::resolve(&library) }
            .map_err(|error| Error::new(format!("{error} (the library is from another build)")))?;
        Ok(Self { api, path: name.to_owned(), gpu: Mutex::new(()), _library: library })
    }

    /// The path or name the library was opened from.
    pub fn path(&self) -> &str {
        &self.path
    }
}

/// A NUL-terminated buffer's text, up to its first NUL.
fn c_text(bytes: &[c_char]) -> String {
    let bytes: Vec<u8> =
        bytes.iter().take_while(|&&byte| byte != 0).map(|&byte| byte.to_ne_bytes()[0]).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// A call this binding refuses before it reaches the runtime, with the
/// status code Loom gives the same refusal, so callers that classify Loom's
/// errors by code (Gufo's `LoomModel::Refused`) see a refusal.
fn refused(code: &str, message: &str) -> Error {
    Error::new(format!("{code}; {message}"))
}

fn c_string(text: &str, what: &str) -> Result<CString> {
    CString::new(text).map_err(|_| Error::new(format!("{what} contains a NUL byte")))
}

impl Runtime for &'static Loom {
    type Embed = Model;

    fn query_gpu(&self) -> Result<Gpu> {
        let _serial = self.gpu.lock().unwrap_or_else(PoisonError::into_inner);
        let mut gpu = sys::Gpu { target: [0; 32], memory_bytes: 0 };
        let mut error = [0 as c_char; 512];
        // SAFETY: valid out-pointers; the error buffer's size is passed.
        let status = unsafe { (self.api.query_gpu)(&mut gpu, error.as_mut_ptr(), error.len()) };
        if status != 0 {
            return Err(Error::new(c_text(&error)));
        }
        Ok(Gpu { target: c_text(&gpu.target), memory_bytes: gpu.memory_bytes })
    }

    fn open(&self, options: &OpenOptions) -> Result<Model> {
        let path = c_string(&options.model_path, "the model path")?;
        let preset = c_string(&options.preset, "the preset")?;
        let raw_options = sys::OptionsEx {
            struct_size: size_of::<sys::OptionsEx>() as u32,
            base: sys::Options {
                model_path: path.as_ptr(),
                preset: preset.as_ptr(),
                device_uri: ptr::null(),
                memory_bytes: options.memory_bytes,
                rows: options.rows,
                checkpoints: options.checkpoints,
            },
            logits: u32::from(options.logits),
            elastic: u32::from(options.elastic),
            row_context: options.row_context,
            span_capacity: options.span_capacity,
        };
        let mut raw = ptr::null_mut();
        let mut error = [0 as c_char; 2048];
        // SAFETY: the options and their strings outlive the call; valid
        // out-pointers; the error buffer's size is passed.
        let status =
            unsafe { (self.api.open_ex)(&raw_options, &mut raw, error.as_mut_ptr(), error.len()) };
        // A handle written by a failed open is left alone, as Gufo does.
        if status != 0 {
            return Err(Error::new(c_text(&error)));
        }
        let raw = NonNull::new(raw).ok_or_else(|| Error::new("the runtime returned no model"))?;
        let mut info = sys::Info {
            model_id: [0; 256],
            context_capacity: 0,
            prefill_capacity: 0,
            rows: 0,
            draft_depth: 0,
            max_epoch_spans: 0,
            max_images: 0,
        };
        // SAFETY: an open model and a valid out-pointer.
        unsafe { (self.api.info)(raw.as_ptr(), &mut info) };
        Ok(Model {
            raw,
            api: &self.api,
            owner: Arc::new(Owner::default()),
            info: Info {
                model_id: c_text(&info.model_id),
                context_capacity: info.context_capacity,
                prefill_capacity: info.prefill_capacity,
                rows: info.rows,
                draft_depth: info.draft_depth,
                max_epoch_spans: info.max_epoch_spans,
                max_images: info.max_images,
            },
        })
    }
}

/// A handle dropped before its model freed it.
enum Dead {
    Request(NonNull<sys::Request>),
    Decoder(NonNull<sys::Decoder>),
    Checkpoint(NonNull<sys::Checkpoint>),
}

// SAFETY: the pointers are only freed by their model, under `&mut Model`;
// moving them between threads touches nothing.
unsafe impl Send for Dead {}

/// A model's identity and the handles waiting to be freed by it.
#[derive(Default)]
struct Owner {
    pending: AtomicBool,
    dead: Mutex<Graveyard>,
}

#[derive(Default)]
struct Graveyard {
    closed: bool,
    handles: Vec<Dead>,
}

impl Owner {
    fn bury(&self, dead: Dead) {
        let mut graveyard = self.dead.lock().unwrap_or_else(PoisonError::into_inner);
        // After close the handle is leaked: nothing may free it any more.
        if !graveyard.closed {
            graveyard.handles.push(dead);
            self.pending.store(true, Ordering::Release);
        }
    }
}

/// A prepared chat request (`loom_text_embed_request_t`).
pub struct Request {
    raw: NonNull<sys::Request>,
    owner: Arc<Owner>,
}

// SAFETY: the pointer is used only by calls on its model under `&mut Model`
// (which serializes them); `&Request` alone allows no call.
unsafe impl Send for Request {}
// SAFETY: as above.
unsafe impl Sync for Request {}

impl Drop for Request {
    fn drop(&mut self) {
        self.owner.bury(Dead::Request(self.raw));
    }
}

/// A streaming detokenizer (`loom_text_embed_decoder_t`).
pub struct Decoder {
    raw: NonNull<sys::Decoder>,
    owner: Arc<Owner>,
}

// SAFETY: as for `Request`.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        self.owner.bury(Dead::Decoder(self.raw));
    }
}

/// A row checkpoint (`loom_text_embed_checkpoint_t`).
pub struct Checkpoint {
    raw: NonNull<sys::Checkpoint>,
    owner: Arc<Owner>,
}

// SAFETY: as for `Request`.
unsafe impl Send for Checkpoint {}
// SAFETY: as for `Request`.
unsafe impl Sync for Checkpoint {}

impl Drop for Checkpoint {
    fn drop(&mut self) {
        self.owner.bury(Dead::Checkpoint(self.raw));
    }
}

/// One opened package (`loom_text_embed_t`).
pub struct Model {
    raw: NonNull<sys::Embed>,
    api: &'static Api,
    owner: Arc<Owner>,
    info: Info,
}

// SAFETY: the runtime keeps no thread-bound state for a model (Gufo calls it
// from any thread under a mutex); `Model` is not `Sync`, and every call
// takes `&mut self`.
unsafe impl Send for Model {}

impl Model {
    /// Frees the handles dropped since the last call.
    fn drain(&mut self) {
        if !self.owner.pending.swap(false, Ordering::Acquire) {
            return;
        }
        let dead = std::mem::take(
            &mut self.owner.dead.lock().unwrap_or_else(PoisonError::into_inner).handles,
        );
        self.free(dead);
    }

    fn free(&mut self, dead: Vec<Dead>) {
        for handle in dead {
            // SAFETY: each pointer came from this model, was dropped by its
            // owner and is freed once, here, under `&mut self`.
            unsafe {
                match handle {
                    Dead::Request(raw) => (self.api.request_free)(raw.as_ptr()),
                    Dead::Decoder(raw) => (self.api.decoder_free)(raw.as_ptr()),
                    Dead::Checkpoint(raw) => {
                        (self.api.checkpoint_release)(self.raw.as_ptr(), raw.as_ptr());
                    }
                }
            }
        }
    }

    /// The model's last error (`loom_text_embed_error`).
    fn error(&self) -> Error {
        // SAFETY: an open model; the message is copied at once.
        let message = unsafe { (self.api.error)(self.raw.as_ptr()) };
        if message.is_null() {
            return Error::new("unknown Loom error");
        }
        // SAFETY: non-null and NUL-terminated, valid until the next call.
        Error::new(unsafe { CStr::from_ptr(message) }.to_string_lossy())
    }

    /// `Ok` on zero, else the model's error.
    fn status(&self, status: c_int) -> Result<()> {
        if status == 0 { Ok(()) } else { Err(self.error()) }
    }

    /// `Ok(true)` on zero, `Ok(false)` on one (no capacity), else the error.
    fn capacity(&self, status: c_int) -> Result<bool> {
        match status {
            0 => Ok(true),
            1 => Ok(false),
            _ => Err(self.error()),
        }
    }

    fn row(&self, row: u32) -> Result<()> {
        if row < self.info.rows {
            Ok(())
        } else {
            Err(refused(
                "OUT_OF_RANGE",
                &format!("row {row} is outside the model's {} rows", self.info.rows),
            ))
        }
    }

    fn rows(&self, rows: &[u32]) -> Result<()> {
        for (i, &row) in rows.iter().enumerate() {
            self.row(row)?;
            if rows[..i].contains(&row) {
                return Err(refused(
                    "INVALID_ARGUMENT",
                    &format!("row {row} appears twice in one epoch"),
                ));
            }
        }
        Ok(())
    }

    fn owns(&self, owner: &Arc<Owner>) -> Result<()> {
        if Arc::ptr_eq(owner, &self.owner) {
            Ok(())
        } else {
            Err(refused("INVALID_ARGUMENT", "the handle belongs to another Loom model"))
        }
    }

    /// `verify_batch`, or with `drafts` (their slots and counts, sized per
    /// row) `verify_batch_drafts`.
    fn verify(
        &mut self,
        rows: &[u32],
        limits: &[u32],
        drafts: Option<(&[i32], &[u32])>,
    ) -> Result<Vec<Verified>> {
        self.drain();
        self.rows(rows)?;
        if limits.len() != rows.len() {
            return Err(refused("INVALID_ARGUMENT", "one limit per row"));
        }
        let mut tokens = vec![0i32; DRAFT_SLOTS * rows.len()];
        let (mut counts, mut consumed) = (vec![0u32; rows.len()], vec![0u32; rows.len()]);
        // SAFETY: an open model, distinct valid rows, one limit each, 16
        // token slots and one count and consumed entry per row; with drafts,
        // 16 proposal slots and one draft count per row.
        let status = unsafe {
            match drafts {
                None => (self.api.verify_batch)(
                    self.raw.as_ptr(),
                    rows.as_ptr(),
                    rows.len(),
                    limits.as_ptr(),
                    tokens.as_mut_ptr(),
                    counts.as_mut_ptr(),
                    consumed.as_mut_ptr(),
                ),
                Some((drafts, draft_counts)) => (self.api.verify_batch_drafts)(
                    self.raw.as_ptr(),
                    rows.as_ptr(),
                    rows.len(),
                    limits.as_ptr(),
                    drafts.as_ptr(),
                    draft_counts.as_ptr(),
                    tokens.as_mut_ptr(),
                    counts.as_mut_ptr(),
                    consumed.as_mut_ptr(),
                ),
            }
        };
        self.status(status)?;
        Ok(tokens
            .chunks(DRAFT_SLOTS)
            .zip(counts.iter().zip(&consumed))
            .map(|(slots, (&count, &consumed))| Verified {
                tokens: slots[..(count as usize).min(DRAFT_SLOTS)].to_vec(),
                consumed,
            })
            .collect())
    }

    /// Runs a call that writes at most `capacity` bytes and reports their
    /// count; never trusts a count beyond the buffer.
    fn text(
        &self,
        capacity: usize,
        call: impl FnOnce(*mut c_char, usize, &mut usize) -> c_int,
    ) -> Result<Vec<u8>> {
        let mut buffer = vec![0u8; capacity];
        let mut size = 0;
        self.status(call(buffer.as_mut_ptr().cast(), capacity, &mut size))?;
        buffer.truncate(size.min(capacity));
        Ok(buffer)
    }

    /// Runs a size query into `capacity` bytes: the text when it fit, else
    /// the size it needs (the call copied nothing then).
    fn sized(
        &self,
        capacity: usize,
        call: impl FnOnce(*mut c_char, usize, &mut usize) -> c_int,
    ) -> Result<SizedText> {
        let mut buffer = vec![0u8; capacity];
        let mut size = 0;
        self.status(call(buffer.as_mut_ptr().cast(), capacity, &mut size))?;
        if size > capacity {
            return Ok(SizedText::Needs(size));
        }
        buffer.truncate(size);
        Ok(SizedText::Fits(buffer))
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        let dead = {
            let mut graveyard = self.owner.dead.lock().unwrap_or_else(PoisonError::into_inner);
            graveyard.closed = true;
            std::mem::take(&mut graveyard.handles)
        };
        self.free(dead);
        // SAFETY: the model is open and closed once; handles still alive are
        // leaked by their drop (the graveyard is closed).
        unsafe { (self.api.close)(self.raw.as_ptr()) };
    }
}

impl TextEmbed for Model {
    type Request = Request;
    type Decoder = Decoder;
    type Checkpoint = Checkpoint;

    fn info(&self) -> &Info {
        &self.info
    }

    fn logits_info(&mut self) -> LogitsInfo {
        self.drain();
        let mut info = sys::LogitsInfo::default();
        // SAFETY: an open model and a valid out-pointer.
        unsafe { (self.api.logits_info)(self.raw.as_ptr(), &mut info) };
        LogitsInfo {
            supported: info.supported != 0,
            enabled: info.enabled != 0,
            width: info.width,
            max_rows: info.max_rows,
        }
    }

    fn memory(&mut self) -> MemoryInfo {
        self.drain();
        let mut memory = sys::Memory::default();
        // SAFETY: an open model and a valid out-pointer.
        unsafe { (self.api.memory)(self.raw.as_ptr(), &mut memory) };
        MemoryInfo {
            device_bytes: memory.device_bytes,
            state_tokens: memory.state_tokens,
            free_tokens: memory.free_tokens,
            page_bytes: memory.page_bytes,
            block_size: memory.block_size,
        }
    }

    fn image_layout(&mut self) -> ImageLayout {
        self.drain();
        let mut layout = sys::ImageLayout::default();
        // SAFETY: an open model and a valid out-pointer.
        unsafe { (self.api.image_layout)(self.raw.as_ptr(), &mut layout) };
        ImageLayout {
            block_size: layout.block_size,
            fixed_bytes: layout.fixed_bytes,
            page_bytes: layout.page_bytes,
            supported: layout.supported != 0,
        }
    }

    fn vocabulary_size(&mut self) -> i32 {
        self.drain();
        // SAFETY: an open model.
        unsafe { (self.api.vocabulary_size)(self.raw.as_ptr()) }
    }

    fn is_stop_token(&mut self, token: i32) -> bool {
        self.drain();
        // SAFETY: an open model.
        unsafe { (self.api.is_stop_token)(self.raw.as_ptr(), token) != 0 }
    }

    fn chat_prepare(
        &mut self,
        body: &[u8],
        capacity: Option<usize>,
        request: bool,
    ) -> Result<Prepared<Request>> {
        self.drain();
        let mut tokens = vec![0i32; capacity.unwrap_or(0)];
        let tokens_ptr = if capacity.is_some() { tokens.as_mut_ptr() } else { ptr::null_mut() };
        let mut count = 0;
        let mut raw = ptr::null_mut();
        let raw_ptr: *mut *mut sys::Request = if request { &mut raw } else { ptr::null_mut() };
        // SAFETY: the body and token buffer are valid for their lengths;
        // the out-pointers are valid or null where the API allows null.
        let status = unsafe {
            (self.api.chat_prepare)(
                self.raw.as_ptr(),
                body.as_ptr().cast(),
                body.len(),
                tokens_ptr,
                tokens.len(),
                &mut count,
                raw_ptr,
            )
        };
        // A handle written by a failed call is left alone, as Gufo does.
        self.status(status)?;
        let prepared = NonNull::new(raw).map(|raw| Request { raw, owner: self.owner.clone() });
        if request && prepared.is_none() {
            return Err(Error::new("the runtime returned no request"));
        }
        tokens.truncate(count.min(tokens.len()));
        Ok(Prepared { tokens, count, request: prepared })
    }

    fn request_media(&mut self, request: &Request) -> Vec<(u32, u32)> {
        self.drain();
        if self.owns(&request.owner).is_err() {
            return Vec::new();
        }
        // SAFETY: a live request of this model; null buffers count only.
        let count = unsafe {
            (self.api.request_media)(request.raw.as_ptr(), ptr::null_mut(), ptr::null_mut(), 0)
        };
        if count == 0 {
            return Vec::new();
        }
        let (mut offsets, mut counts) = (vec![0u32; count], vec![0u32; count]);
        // SAFETY: both buffers hold `count` entries.
        let written = unsafe {
            (self.api.request_media)(
                request.raw.as_ptr(),
                offsets.as_mut_ptr(),
                counts.as_mut_ptr(),
                count,
            )
        };
        offsets.into_iter().zip(counts).take(written.min(count)).collect()
    }

    fn request_project(&mut self, request: &Request) -> Result<()> {
        self.drain();
        self.owns(&request.owner)?;
        // SAFETY: a live request of this model, serialized by `&mut self`.
        let status = unsafe { (self.api.request_project)(request.raw.as_ptr()) };
        self.status(status)
    }

    fn request_logits(&mut self, request: &Request) -> bool {
        self.drain();
        // SAFETY: a live request of this model.
        self.owns(&request.owner).is_ok()
            && unsafe { (self.api.request_logits)(request.raw.as_ptr()) } != 0
    }

    fn row_prefill_request(
        &mut self,
        row: u32,
        request: &Request,
        offset: usize,
        count: usize,
        select: bool,
    ) -> Result<()> {
        self.drain();
        self.row(row)?;
        self.owns(&request.owner)?;
        // SAFETY: an open model, a valid row and a live request of it.
        let status = unsafe {
            (self.api.row_prefill_request)(
                self.raw.as_ptr(),
                row,
                request.raw.as_ptr(),
                offset,
                count,
                c_int::from(select),
            )
        };
        self.status(status)
    }

    fn output_feed(
        &mut self,
        request: &Request,
        text: &[u8],
        last: bool,
        capacity: usize,
    ) -> Result<Vec<u8>> {
        self.drain();
        self.owns(&request.owner)?;
        let api = self.api;
        self.text(capacity, |out, capacity, size| {
            // SAFETY: a live request of this model; the text and output
            // buffers are valid for their lengths.
            unsafe {
                (api.output_feed)(
                    request.raw.as_ptr(),
                    text.as_ptr().cast(),
                    text.len(),
                    c_int::from(last),
                    out,
                    capacity,
                    size,
                )
            }
        })
    }

    fn output_close(&mut self, request: &Request, capacity: usize) -> Result<Vec<u8>> {
        self.drain();
        self.owns(&request.owner)?;
        let api = self.api;
        self.text(capacity, |out, capacity, size| {
            // SAFETY: a live request; the buffer holds `capacity` bytes.
            unsafe { (api.output_close)(request.raw.as_ptr(), out, capacity, size) }
        })
    }

    fn output_tools(
        &mut self,
        request: &Request,
        truncated: bool,
        capacity: usize,
    ) -> Result<SizedText> {
        self.drain();
        self.owns(&request.owner)?;
        let api = self.api;
        self.sized(capacity, |out, capacity, size| {
            // SAFETY: a live request; the buffer holds `capacity` bytes.
            unsafe {
                (api.output_tools)(
                    request.raw.as_ptr(),
                    c_int::from(truncated),
                    out,
                    capacity,
                    size,
                )
            }
        })
    }

    fn output_withheld(&mut self, request: &Request, capacity: usize) -> Result<SizedText> {
        self.drain();
        self.owns(&request.owner)?;
        let api = self.api;
        self.sized(capacity, |out, capacity, size| {
            // SAFETY: a live request; the buffer holds `capacity` bytes.
            unsafe { (api.output_withheld)(request.raw.as_ptr(), out, capacity, size) }
        })
    }

    fn tokenize(&mut self, text: &[u8], match_special: bool, capacity: usize) -> Result<Vec<i32>> {
        self.drain();
        let mut tokens = vec![0i32; capacity];
        let mut count = 0;
        // SAFETY: an open model; the text and token buffers are valid for
        // their lengths.
        let status = unsafe {
            (self.api.tokenize)(
                self.raw.as_ptr(),
                text.as_ptr().cast(),
                text.len(),
                c_int::from(match_special),
                tokens.as_mut_ptr(),
                tokens.len(),
                &mut count,
            )
        };
        self.status(status)?;
        tokens.truncate(count.min(capacity));
        Ok(tokens)
    }

    fn detokenize(&mut self, tokens: &[i32], capacity: usize) -> Result<Vec<u8>> {
        self.drain();
        let (api, raw) = (self.api, self.raw);
        self.text(capacity, |out, capacity, size| {
            // SAFETY: an open model; the token and text buffers are valid for
            // their lengths.
            unsafe {
                (api.detokenize)(raw.as_ptr(), tokens.as_ptr(), tokens.len(), out, capacity, size)
            }
        })
    }

    fn decoder_open(&mut self) -> Result<Decoder> {
        self.drain();
        let mut raw = ptr::null_mut();
        // SAFETY: an open model and a valid out-pointer.
        let status = unsafe { (self.api.decoder_open)(self.raw.as_ptr(), &mut raw) };
        self.status(status)?;
        NonNull::new(raw)
            .map(|raw| Decoder { raw, owner: self.owner.clone() })
            .ok_or_else(|| Error::new("the runtime returned no decoder"))
    }

    fn decoder_feed(
        &mut self,
        decoder: &mut Decoder,
        tokens: &[i32],
        capacity: usize,
    ) -> Result<Vec<u8>> {
        self.drain();
        self.owns(&decoder.owner)?;
        let api = self.api;
        self.text(capacity, |out, capacity, size| {
            // SAFETY: a live decoder of this model; the buffers are valid for
            // their lengths.
            unsafe {
                (api.decoder_feed)(
                    decoder.raw.as_ptr(),
                    tokens.as_ptr(),
                    tokens.len(),
                    out,
                    capacity,
                    size,
                )
            }
        })
    }

    fn decoder_reset(&mut self, decoder: &mut Decoder) -> Result<()> {
        self.drain();
        self.owns(&decoder.owner)?;
        // SAFETY: a live decoder of this model.
        let status = unsafe { (self.api.decoder_reset)(decoder.raw.as_ptr()) };
        self.status(status)
    }

    fn row_begin(
        &mut self,
        row: u32,
        request: Option<&Request>,
        extent: u64,
        fresh: bool,
    ) -> Result<bool> {
        self.drain();
        self.row(row)?;
        if let Some(request) = request {
            self.owns(&request.owner)?;
        }
        let request = request.map_or(ptr::null(), |request| request.raw.as_ptr().cast_const());
        // SAFETY: an open model, a valid row and a live request or null.
        let status = unsafe {
            (self.api.row_begin)(self.raw.as_ptr(), row, request, extent, c_int::from(fresh))
        };
        self.capacity(status)
    }

    fn row_extend(&mut self, row: u32, extent: u64) -> Result<bool> {
        self.drain();
        self.row(row)?;
        // SAFETY: an open model and a valid row.
        let status = unsafe { (self.api.row_extend)(self.raw.as_ptr(), row, extent) };
        self.capacity(status)
    }

    fn row_extent(&mut self, row: u32) -> u64 {
        self.drain();
        if self.row(row).is_err() {
            return 0;
        }
        // SAFETY: an open model and a valid row.
        unsafe { (self.api.row_extent)(self.raw.as_ptr(), row) }
    }

    fn row_bind(&mut self, row: u32, request: &Request) -> Result<()> {
        self.drain();
        self.row(row)?;
        self.owns(&request.owner)?;
        // SAFETY: an open model, a valid row and a live request of it.
        let status = unsafe { (self.api.row_bind)(self.raw.as_ptr(), row, request.raw.as_ptr()) };
        self.status(status)
    }

    fn row_end(&mut self, row: u32) {
        self.drain();
        if self.row(row).is_ok() {
            // SAFETY: an open model and a valid row.
            unsafe { (self.api.row_end)(self.raw.as_ptr(), row) };
        }
    }

    fn row_reset(&mut self, row: u32) -> Result<()> {
        self.drain();
        self.row(row)?;
        // SAFETY: an open model and a valid row.
        let status = unsafe { (self.api.row_reset)(self.raw.as_ptr(), row) };
        self.status(status)
    }

    fn row_prefill(&mut self, row: u32, tokens: &[i32]) -> Result<()> {
        self.drain();
        self.row(row)?;
        if tokens.is_empty() {
            return Err(refused("INVALID_ARGUMENT", "prefill needs at least one token"));
        }
        // SAFETY: an open model, a valid row and `tokens.len()` tokens.
        let status = unsafe {
            (self.api.row_prefill)(self.raw.as_ptr(), row, tokens.as_ptr(), tokens.len())
        };
        self.status(status)
    }

    fn row_decode(&mut self, row: u32) -> Result<()> {
        self.drain();
        self.row(row)?;
        // SAFETY: an open model and a valid row.
        let status = unsafe { (self.api.row_decode)(self.raw.as_ptr(), row) };
        self.status(status)
    }

    fn row_token(&mut self, row: u32) -> i32 {
        self.drain();
        if self.row(row).is_err() {
            return 0;
        }
        // SAFETY: an open model and a valid row.
        unsafe { (self.api.row_token)(self.raw.as_ptr(), row) }
    }

    fn row_is_eos(&mut self, row: u32) -> bool {
        self.drain();
        // SAFETY: an open model and a valid row.
        self.row(row).is_ok() && unsafe { (self.api.row_is_eos)(self.raw.as_ptr(), row) } != 0
    }

    fn row_position(&mut self, row: u32) -> u64 {
        self.drain();
        if self.row(row).is_err() {
            return 0;
        }
        // SAFETY: an open model and a valid row.
        unsafe { (self.api.row_position)(self.raw.as_ptr(), row) }
    }

    fn row_is_logit(&mut self, row: u32) -> bool {
        self.drain();
        // SAFETY: an open model and a valid row.
        self.row(row).is_ok() && unsafe { (self.api.row_is_logit)(self.raw.as_ptr(), row) } != 0
    }

    fn row_logits(&mut self, row: u32, out: &mut [f32]) -> Result<usize> {
        self.drain();
        self.row(row)?;
        let mut count = 0;
        // SAFETY: an open model, a valid row and `out.len()` floats.
        let status = unsafe {
            (self.api.row_logits)(self.raw.as_ptr(), row, out.as_mut_ptr(), out.len(), &mut count)
        };
        self.status(status)?;
        Ok(count.min(out.len()))
    }

    fn decode_batch(&mut self, rows: &[u32]) -> Result<()> {
        self.drain();
        self.rows(rows)?;
        // SAFETY: an open model and `rows.len()` distinct valid rows.
        let status =
            unsafe { (self.api.decode_batch)(self.raw.as_ptr(), rows.as_ptr(), rows.len()) };
        self.status(status)
    }

    fn decode_batch_tokens(&mut self, rows: &[u32], tokens: &[i32]) -> Result<()> {
        self.drain();
        self.rows(rows)?;
        if tokens.len() != rows.len() {
            return Err(refused("INVALID_ARGUMENT", "one token per row"));
        }
        // SAFETY: an open model, distinct valid rows and one token each.
        let status = unsafe {
            (self.api.decode_batch_tokens)(
                self.raw.as_ptr(),
                rows.as_ptr(),
                rows.len(),
                tokens.as_ptr(),
            )
        };
        self.status(status)
    }

    fn verify_batch(&mut self, rows: &[u32], limits: &[u32]) -> Result<Vec<Verified>> {
        self.verify(rows, limits, None)
    }

    fn verify_batch_drafts(
        &mut self,
        rows: &[u32],
        limits: &[u32],
        drafts: &[i32],
        draft_counts: &[u32],
    ) -> Result<Vec<Verified>> {
        if drafts.len() != DRAFT_SLOTS * rows.len() || draft_counts.len() != rows.len() {
            return Err(refused("INVALID_ARGUMENT", "16 draft slots and one draft count per row"));
        }
        self.verify(rows, limits, Some((drafts, draft_counts)))
    }

    fn row_pin(&mut self, row: u32) -> Result<Option<Checkpoint>> {
        self.drain();
        self.row(row)?;
        let mut raw = ptr::null_mut();
        // SAFETY: an open model, a valid row and a valid out-pointer.
        let status = unsafe { (self.api.row_pin)(self.raw.as_ptr(), row, &mut raw) };
        if !self.capacity(status)? {
            return Ok(None);
        }
        NonNull::new(raw)
            .map(|raw| Some(Checkpoint { raw, owner: self.owner.clone() }))
            .ok_or_else(|| Error::new("the runtime returned no checkpoint"))
    }

    fn row_restore(&mut self, row: u32, checkpoint: &Checkpoint) -> Result<bool> {
        self.drain();
        self.row(row)?;
        self.owns(&checkpoint.owner)?;
        let mut restored = 0;
        // SAFETY: an open model, a valid row, a live checkpoint of it and a
        // valid out-pointer.
        let status = unsafe {
            (self.api.row_restore)(self.raw.as_ptr(), row, checkpoint.raw.as_ptr(), &mut restored)
        };
        self.status(status)?;
        Ok(restored != 0)
    }

    fn checkpoint_release(&mut self, checkpoint: Checkpoint) {
        drop(checkpoint);
        self.drain();
    }

    fn checkpoint_export(&mut self, checkpoint: &Checkpoint) -> Result<(Vec<u8>, CheckpointInfo)> {
        self.drain();
        self.owns(&checkpoint.owner)?;
        let mut size = 0;
        let mut info = sys::CheckpointInfo::default();
        // SAFETY: a live checkpoint of this model; a null image with zero
        // capacity only sizes it (the call fails, but sets the size).
        unsafe {
            (self.api.checkpoint_export)(
                self.raw.as_ptr(),
                checkpoint.raw.as_ptr(),
                ptr::null_mut(),
                0,
                &mut size,
                &mut info,
            )
        };
        let mut image = vec![0u8; size];
        let mut written = 0;
        // SAFETY: the image buffer holds `size` bytes.
        let status = unsafe {
            (self.api.checkpoint_export)(
                self.raw.as_ptr(),
                checkpoint.raw.as_ptr(),
                image.as_mut_ptr(),
                image.len(),
                &mut written,
                &mut info,
            )
        };
        self.status(status)?;
        image.truncate(written.min(size));
        Ok((
            image,
            CheckpointInfo {
                position: info.position,
                source_position: info.source_position,
                token: info.token,
                has_prediction: info.has_prediction,
            },
        ))
    }

    fn checkpoint_import(
        &mut self,
        info: &CheckpointInfo,
        image: &[u8],
    ) -> Result<Option<Checkpoint>> {
        self.drain();
        let raw_info = sys::CheckpointInfo {
            position: info.position,
            source_position: info.source_position,
            token: info.token,
            has_prediction: info.has_prediction,
        };
        let mut raw = ptr::null_mut();
        // SAFETY: an open model; the info and image are valid for the call.
        let status = unsafe {
            (self.api.checkpoint_import)(
                self.raw.as_ptr(),
                &raw_info,
                image.as_ptr(),
                image.len(),
                &mut raw,
            )
        };
        if !self.capacity(status)? {
            return Ok(None);
        }
        NonNull::new(raw)
            .map(|raw| Some(Checkpoint { raw, owner: self.owner.clone() }))
            .ok_or_else(|| Error::new("the runtime returned no checkpoint"))
    }
}
