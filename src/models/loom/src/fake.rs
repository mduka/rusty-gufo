//! A fake Loom runtime for testing the runner without a GPU (upstream's
//! `tests/fake_embed.cpp`): a byte-level model whose logit rows are a
//! scripted function of (last consumed token, position). It implements the
//! calls the runner makes, including the logits readback, and records every
//! epoch so tests can assert which ones left logits.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gufo_loom_embed::{
    CheckpointInfo, DRAFT_SLOTS, Error, Gpu, ImageLayout, Info, LogitsInfo, MemoryInfo,
    OpenOptions, Prepared, Result, Runtime, SizedText, TextEmbed, Verified,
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
    /// Nonempty: a decode epoch fails with this error, as Loom formats it.
    pub decode_error: String,
    /// The output reader withholds tool calls from this marker on, as
    /// packages' readers do.
    pub withhold_calls: bool,
    pub call_marker: String,
    /// What the package's parser returns for the withheld calls: their JSON
    /// array, or, when `tools_error` is nonempty, a failure with that error.
    pub tools_json: String,
    pub tools_error: String,
    /// The document a request naming Q7copy9 renders in its prompt.
    pub copy_text: String,
    /// Opening with fewer epoch spans fails as Loom's compiler rejects a
    /// kernel; the spans the last open asked for.
    pub reject_spans_below: u32,
    pub opened_spans: u32,
    /// Checkpoints released, in order.
    pub released: Vec<FakeCheckpoint>,
}

impl Default for FakeState {
    fn default() -> Self {
        Self {
            script: Arc::new(|_, _, _| {}),
            epochs: Vec::new(),
            declares_logits: true,
            reasoning_close: "</think>".into(),
            draft_depth: 0,
            decode_error: String::new(),
            withhold_calls: false,
            call_marker: "<tool_call>".into(),
            tools_json: String::new(),
            tools_error: String::new(),
            copy_text: String::new(),
            reject_spans_below: 0,
            opened_spans: 0,
            released: Vec::new(),
        }
    }
}

/// A size query's answer for `text` into `capacity` bytes.
fn sized(text: &[u8], capacity: usize) -> SizedText {
    if text.len() <= capacity {
        SizedText::Fits(text.to_vec())
    } else {
        SizedText::Needs(text.len())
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
        let spans = rows.max(options.span_capacity);
        self.state().opened_spans = spans;
        if spans < self.state().reject_spans_below {
            return Err(Error::new(
                "compilation.c:70: INVALID_ARGUMENT; head.loom:1:1: TARGET/034: target rejected \
                 'cfg.cond_br'",
            ));
        }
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
    /// The output reader's response so far and the bytes it released.
    output: Mutex<(Vec<u8>, usize)>,
}

pub struct FakeDecoder;

/// A checkpoint the fake runtime names by a number of the test's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FakeCheckpoint(pub u32);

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
        if body.contains("Q7shared9") {
            return format!("BODY:{body}"); // every message shapes the rendering
        }
        if body.contains("Q7reasoning9") {
            return format!("<|a|>Q7reasoning9{}Q7answer9", self.state().reasoning_close);
        }
        if body.contains("Q7copy9") {
            return format!("<doc>{}</doc>", self.state().copy_text);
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

    /// `verify_batch`, or `verify_batch_drafts` with `drafts`: each row
    /// consumes its pending token, then each proposal the model's next
    /// selection matches, in one recorded epoch.
    fn verify(
        &mut self,
        rows: &[u32],
        limits: &[u32],
        drafts: Option<(&[i32], &[u32])>,
    ) -> Result<Vec<Verified>> {
        let depth = self.state().draft_depth;
        if depth == 0 {
            return Err(Error::new("no drafting"));
        }
        let mut epoch = Epoch::default();
        let mut verified = Vec::with_capacity(rows.len());
        for (i, &row) in rows.iter().enumerate() {
            let proposed = match drafts {
                Some((_, counts)) if limits[i] != 0 => counts[i].min(depth).min(limits[i] - 1),
                _ => 0,
            };
            let mut tokens = Vec::new();
            loop {
                let token = self.rows[row as usize].pending;
                self.step(row, token);
                epoch.rows.push(row);
                epoch.exported.push(self.rows[row as usize].valid);
                let pending = self.rows[row as usize].pending;
                tokens.push(pending);
                let n = tokens.len();
                if n > proposed as usize
                    || drafts.is_none_or(|(drafts, _)| pending != drafts[DRAFT_SLOTS * i + n - 1])
                {
                    break;
                }
            }
            let consumed = tokens.len() as u32;
            verified.push(Verified { tokens, consumed });
        }
        self.state().epochs.push(epoch);
        Ok(verified)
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
                output: Mutex::default(),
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

    /// Text passes through. With `withhold_calls`, as a package's reader:
    /// tool syntax from the call marker on is withheld, and so is a tail
    /// that may still become the marker.
    fn output_feed(
        &mut self,
        request: &FakeRequest,
        text: &[u8],
        last: bool,
        capacity: usize,
    ) -> Result<Vec<u8>> {
        let marker = self.state().call_marker.clone().into_bytes();
        if !self.state().withhold_calls {
            return Ok(text[..text.len().min(capacity)].to_vec());
        }
        let mut output = request.output.lock().unwrap_or_else(PoisonError::into_inner);
        let (response, released) = &mut *output;
        response.extend_from_slice(text);
        let mut settled = response
            .windows(marker.len())
            .position(|window| window == marker.as_slice())
            .unwrap_or(response.len());
        if settled == response.len() && !last {
            for k in (1..=(marker.len() - 1).min(response.len())).rev() {
                if response.ends_with(&marker[..k]) {
                    settled -= k;
                    break;
                }
            }
        }
        let settled = settled.max(*released);
        let size = (settled - *released).min(capacity);
        let out = response[*released..*released + size].to_vec();
        *released += size;
        Ok(out)
    }

    fn output_close(&mut self, _request: &FakeRequest, _capacity: usize) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }

    /// The scripted parse: `tools_json` as the calls, or `tools_error` as
    /// the package's parser rejecting the withheld text. Size queries as the
    /// library's.
    fn output_tools(
        &mut self,
        _request: &FakeRequest,
        _truncated: bool,
        capacity: usize,
    ) -> Result<SizedText> {
        let state = self.state();
        if !state.tools_error.is_empty() {
            return Err(Error::new(state.tools_error.clone()));
        }
        Ok(sized(state.tools_json.as_bytes(), capacity))
    }

    fn output_withheld(&mut self, request: &FakeRequest, capacity: usize) -> Result<SizedText> {
        let output = request.output.lock().unwrap_or_else(PoisonError::into_inner);
        let (response, released) = &*output;
        Ok(sized(&response[*released..], capacity))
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
        let error = self.state().decode_error.clone();
        if !error.is_empty() {
            return Err(Error::new(error));
        }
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
    fn verify_batch(&mut self, rows: &[u32], limits: &[u32]) -> Result<Vec<Verified>> {
        self.verify(rows, limits, None)
    }

    /// The fake drafter proposes nothing the model keeps; copied proposals
    /// are verified greedily against the scripted model, as on device.
    fn verify_batch_drafts(
        &mut self,
        rows: &[u32],
        limits: &[u32],
        drafts: &[i32],
        draft_counts: &[u32],
    ) -> Result<Vec<Verified>> {
        self.verify(rows, limits, Some((drafts, draft_counts)))
    }

    fn row_pin(&mut self, _row: u32) -> Result<Option<FakeCheckpoint>> {
        Ok(None)
    }

    fn row_restore(&mut self, _row: u32, _checkpoint: &FakeCheckpoint) -> Result<bool> {
        Ok(false)
    }

    fn checkpoint_release(&mut self, checkpoint: FakeCheckpoint) {
        self.state().released.push(checkpoint);
    }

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
