//! A fake Loom runtime for testing the runner without a GPU (upstream's
//! `tests/fake_embed.cpp`): a byte-level model whose logit rows are a
//! scripted function of (last consumed token, position). It implements the
//! calls the runner makes, including the logits readback, and records every
//! epoch so tests can assert which ones left logits.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_loom_embed::{
    CheckpointInfo, Error, Gpu, ImageLayout, Info, LogitsInfo, MemoryInfo, OpenOptions, Prepared,
    Result, Runtime, TextEmbed, Verified,
};

pub const BYTES: i32 = 256;
pub const EOS: i32 = 256;
/// 256 byte tokens and EOS.
pub const VOCABULARY: usize = 257;
/// The logit row, padded to 128.
pub const WIDTH: usize = 384;

/// Scripts a row: fills `out` (WIDTH floats, pre-filled with -3e38) for the
/// state after consuming `last` at `position`.
pub type Script = Arc<dyn Fn(i32, i32, &mut [f32]) + Send + Sync>;

#[derive(Debug, Clone, Default)]
pub struct Epoch {
    pub rows: Vec<u32>,
    /// Per row: its logit row was downloaded.
    pub exported: Vec<bool>,
    pub host_tokens: bool,
    /// A row's prompt or catch-up, not a decode epoch.
    pub prefill: bool,
}

pub struct FakeState {
    pub script: Script,
    pub epochs: Vec<Epoch>,
    pub declares_logits: bool,
    pub reasoning_close: String,
    /// Verified tokens per step of the package's drafter; 0 without one.
    pub draft_depth: u32,
}

impl Default for FakeState {
    fn default() -> Self {
        Self {
            script: Arc::new(|_, _, _| {}),
            epochs: Vec::new(),
            declares_logits: true,
            reasoning_close: "</think>".into(),
            draft_depth: 0,
        }
    }
}

/// The argmax token of a scripted row (what the device selects).
pub fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for i in 1..VOCABULARY {
        if row[i] > row[best] {
            best = i;
        }
    }
    best as i32
}

#[derive(Clone, Default)]
pub struct FakeRuntime {
    pub state: Arc<Mutex<FakeState>>,
}

impl FakeRuntime {
    pub fn state(&self) -> MutexGuard<'_, FakeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Runtime for FakeRuntime {
    type Embed = FakeEmbed;

    fn query_gpu(&self) -> Result<Gpu> {
        Ok(Gpu { target: "gfx1151".into(), memory_bytes: 0 })
    }

    fn open(&self, options: &OpenOptions) -> Result<FakeEmbed> {
        let rows = if options.rows == 0 { 4 } else { options.rows };
        Ok(FakeEmbed {
            rows: (0..rows).map(|_| Row::default()).collect(),
            logits: options.logits && self.state().declares_logits,
            info: Info {
                model_id: "fake".into(),
                context_capacity: 4096,
                prefill_capacity: 64,
                rows,
                draft_depth: self.state().draft_depth,
                max_epoch_spans: rows,
                max_images: 0,
            },
            state: self.state.clone(),
        })
    }
}

#[derive(Default)]
struct Row {
    extent: u64,
    position: u64,
    pending: i32,
    flag: bool,
    valid: bool,
    logits: Vec<f32>,
    eos: bool,
}

pub struct FakeEmbed {
    rows: Vec<Row>,
    logits: bool,
    info: Info,
    state: Arc<Mutex<FakeState>>,
}

pub struct FakeRequest {
    logits: bool,
}

pub struct FakeDecoder;

pub struct FakeCheckpoint;

impl FakeEmbed {
    fn state(&self) -> MutexGuard<'_, FakeState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn select(&mut self, row: u32, last: i32) {
        let script = self.state().script.clone();
        let row = &mut self.rows[row as usize];
        let mut out = vec![-3e38f32; WIDTH];
        script(last, row.position as i32, &mut out);
        for value in &mut out[VOCABULARY..] {
            *value = -3e38;
        }
        row.pending = argmax(&out);
        row.eos = row.pending == EOS;
        row.valid = row.flag;
        row.logits = if row.flag { out } else { Vec::new() };
    }

    fn render(&self, body: &str) -> String {
        if body.contains("Q7reasoning9") {
            return format!("<|a|>Q7reasoning9{}Q7answer9", self.state().reasoning_close);
        }
        format!("PROMPT:{}", body.get(..8).unwrap_or(body))
    }

    fn epoch(&mut self, rows: &[u32], host_tokens: bool, prefill: bool) {
        let exported = rows.iter().map(|&r| self.rows[r as usize].valid).collect();
        self.state().epochs.push(Epoch { rows: rows.to_vec(), exported, host_tokens, prefill });
    }

    fn step(&mut self, row: u32, token: i32) {
        self.rows[row as usize].position += 1;
        self.select(row, token);
    }
}

fn bytes(tokens: &[i32]) -> Vec<u8> {
    tokens.iter().filter(|&&t| (0..BYTES).contains(&t)).map(|&t| t as u8).collect()
}

impl TextEmbed for FakeEmbed {
    type Request = FakeRequest;
    type Decoder = FakeDecoder;
    type Checkpoint = FakeCheckpoint;

    fn info(&self) -> &Info {
        &self.info
    }

    fn logits_info(&mut self) -> LogitsInfo {
        LogitsInfo {
            supported: self.state().declares_logits,
            enabled: self.logits,
            width: if self.logits { WIDTH as u32 } else { 0 },
            max_rows: self.rows.len() as u32,
        }
    }

    fn memory(&mut self) -> MemoryInfo {
        MemoryInfo::default()
    }

    fn image_layout(&mut self) -> ImageLayout {
        ImageLayout::default()
    }

    fn vocabulary_size(&mut self) -> i32 {
        VOCABULARY as i32
    }

    fn is_stop_token(&mut self, token: i32) -> bool {
        token == EOS
    }

    fn chat_prepare(
        &mut self,
        body: &[u8],
        capacity: Option<usize>,
        request: bool,
    ) -> Result<Prepared<FakeRequest>> {
        let body = String::from_utf8_lossy(body);
        let text = self.render(&body);
        let tokens: Vec<i32> = match capacity {
            Some(capacity) => text.bytes().take(capacity).map(i32::from).collect(),
            None => Vec::new(),
        };
        Ok(Prepared {
            count: if capacity.is_some() { text.len() } else { 0 },
            tokens,
            request: request.then(|| FakeRequest {
                logits: body.contains("\"logits\":true") || body.contains("\"logits\": true"),
            }),
        })
    }

    fn request_media(&mut self, _request: &FakeRequest) -> Vec<(u32, u32)> {
        Vec::new()
    }

    fn request_project(&mut self, _request: &FakeRequest) -> Result<()> {
        Ok(())
    }

    fn request_logits(&mut self, request: &FakeRequest) -> bool {
        request.logits
    }

    fn row_prefill_request(
        &mut self,
        _row: u32,
        _request: &FakeRequest,
        _offset: usize,
        _count: usize,
        _select: bool,
    ) -> Result<()> {
        Err(Error::new("no images"))
    }

    fn output_feed(
        &mut self,
        _request: &FakeRequest,
        text: &[u8],
        _last: bool,
        capacity: usize,
    ) -> Result<Vec<u8>> {
        Ok(text[..text.len().min(capacity)].to_vec())
    }

    fn output_close(&mut self, _request: &FakeRequest, _capacity: usize) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }

    fn output_tools(
        &mut self,
        _request: &FakeRequest,
        _truncated: bool,
        _capacity: usize,
    ) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }

    fn tokenize(&mut self, text: &[u8], _special: bool, capacity: usize) -> Result<Vec<i32>> {
        Ok(text.iter().take(capacity).map(|&b| i32::from(b)).collect())
    }

    fn detokenize(&mut self, tokens: &[i32], capacity: usize) -> Result<Vec<u8>> {
        let text = bytes(tokens);
        if text.len() > capacity {
            return Err(Error::new("RESOURCE_EXHAUSTED: text buffer"));
        }
        Ok(text)
    }

    fn decoder_open(&mut self) -> Result<FakeDecoder> {
        Ok(FakeDecoder)
    }

    fn decoder_feed(
        &mut self,
        _decoder: &mut FakeDecoder,
        tokens: &[i32],
        capacity: usize,
    ) -> Result<Vec<u8>> {
        let mut text = bytes(tokens);
        text.truncate(capacity);
        Ok(text)
    }

    fn decoder_reset(&mut self, _decoder: &mut FakeDecoder) -> Result<()> {
        Ok(())
    }

    fn row_begin(
        &mut self,
        row: u32,
        request: Option<&FakeRequest>,
        extent: u64,
        fresh: bool,
    ) -> Result<bool> {
        let logits = self.logits;
        let r = &mut self.rows[row as usize];
        r.extent = extent;
        if fresh {
            r.position = 0;
            r.valid = false;
        }
        if let Some(request) = request {
            if request.logits && !logits {
                return Err(Error::new("no logits"));
            }
            r.flag = request.logits;
        }
        Ok(true)
    }

    fn row_extend(&mut self, row: u32, extent: u64) -> Result<bool> {
        self.rows[row as usize].extent = extent;
        Ok(true)
    }

    fn row_extent(&mut self, row: u32) -> u64 {
        self.rows[row as usize].extent
    }

    fn row_bind(&mut self, row: u32, request: &FakeRequest) -> Result<()> {
        if request.logits && !self.logits {
            return Err(Error::new("no logits"));
        }
        let r = &mut self.rows[row as usize];
        if r.flag != request.logits {
            r.valid = false;
        }
        r.flag = request.logits;
        Ok(())
    }

    fn row_end(&mut self, row: u32) {
        let r = &mut self.rows[row as usize];
        r.extent = 0;
        r.flag = false;
        r.valid = false;
    }

    fn row_reset(&mut self, row: u32) -> Result<()> {
        self.rows[row as usize] = Row::default();
        Ok(())
    }

    fn row_prefill(&mut self, row: u32, tokens: &[i32]) -> Result<()> {
        let last = *tokens.last().ok_or_else(|| Error::new("empty prefill"))?;
        self.rows[row as usize].position += tokens.len() as u64;
        self.select(row, last);
        self.epoch(&[row], false, true);
        Ok(())
    }

    fn row_decode(&mut self, row: u32) -> Result<()> {
        let token = self.rows[row as usize].pending;
        self.step(row, token);
        self.epoch(&[row], false, false);
        Ok(())
    }

    fn row_token(&mut self, row: u32) -> i32 {
        self.rows[row as usize].pending
    }

    fn row_is_eos(&mut self, row: u32) -> bool {
        self.rows[row as usize].eos
    }

    fn row_position(&mut self, row: u32) -> u64 {
        self.rows[row as usize].position
    }

    fn row_is_logit(&mut self, row: u32) -> bool {
        self.rows[row as usize].flag
    }

    fn row_logits(&mut self, row: u32, out: &mut [f32]) -> Result<usize> {
        let r = &self.rows[row as usize];
        if !r.flag || !r.valid {
            return Err(Error::new("row has no logits"));
        }
        if out.len() < WIDTH {
            return Err(Error::new("capacity"));
        }
        out[..WIDTH].copy_from_slice(&r.logits);
        Ok(WIDTH)
    }

    fn decode_batch(&mut self, rows: &[u32]) -> Result<()> {
        if let [row] = rows {
            return self.row_decode(*row);
        }
        let tokens: Vec<i32> = rows.iter().map(|&r| self.rows[r as usize].pending).collect();
        for (&row, &token) in rows.iter().zip(&tokens) {
            self.step(row, token);
        }
        self.epoch(rows, false, false);
        Ok(())
    }

    fn decode_batch_tokens(&mut self, rows: &[u32], tokens: &[i32]) -> Result<()> {
        for (&row, &token) in rows.iter().zip(tokens) {
            self.step(row, token);
        }
        self.epoch(rows, true, false);
        Ok(())
    }

    /// A drafter that never gets a draft accepted: each row consumes its
    /// pending token and emits only the next selection, as one recorded
    /// epoch.
    fn verify_batch(&mut self, rows: &[u32], _limits: &[u32]) -> Result<Vec<Verified>> {
        if self.state().draft_depth == 0 {
            return Err(Error::new("no drafting"));
        }
        let mut verified = Vec::with_capacity(rows.len());
        for &row in rows {
            let token = self.rows[row as usize].pending;
            self.step(row, token);
            verified.push(Verified { tokens: vec![self.rows[row as usize].pending], consumed: 1 });
        }
        self.epoch(rows, false, false);
        Ok(verified)
    }

    fn row_pin(&mut self, _row: u32) -> Result<Option<FakeCheckpoint>> {
        Ok(None)
    }

    fn row_restore(&mut self, _row: u32, _checkpoint: &FakeCheckpoint) -> Result<bool> {
        Ok(false)
    }

    fn checkpoint_release(&mut self, _checkpoint: FakeCheckpoint) {}

    fn checkpoint_export(
        &mut self,
        _checkpoint: &FakeCheckpoint,
    ) -> Result<(Vec<u8>, CheckpointInfo)> {
        Err(Error::new("no images"))
    }

    fn checkpoint_import(
        &mut self,
        _info: &CheckpointInfo,
        _image: &[u8],
    ) -> Result<Option<FakeCheckpoint>> {
        Ok(None)
    }
}
