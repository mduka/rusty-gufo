//! The text server's `/metrics` (`src/serving/text/generation_metrics.hpp`):
//! process-wide counters, gauges and histograms in a gufo-metrics registry,
//! in Gufo 0.39.0's order, and the `std::ostream` number formats the
//! server's text uses.

use std::sync::{Arc, LazyLock, Mutex};

use gufo_metrics::{Family, Kind, Registry, Series};

use crate::backend::{GenerationResult, PromptAdmissionBudget, SharedState};
use crate::generation_metrics::prefill_tokens_per_second;

/// A `u64` counter (`core::metrics::Counter`).
#[derive(Clone)]
pub struct Counter(Arc<Series>);

impl Counter {
    pub fn add(&self, delta: u64) {
        self.0.value.add_u64(delta);
    }

    pub fn set(&self, value: u64) {
        self.0.value.set_u64(value);
    }
}

/// An `f64` counter (`FloatCounter`).
#[derive(Clone)]
pub struct FloatCounter(Arc<Series>);

impl FloatCounter {
    pub fn add(&self, delta: f64) {
        self.0.value.add_f64(delta);
    }
}

/// A counter that keeps the largest observation (`MaxCounter`).
#[derive(Clone)]
pub struct MaxCounter(Arc<Series>);

impl MaxCounter {
    pub fn observe(&self, value: u64) {
        self.0.value.max_u64(value);
    }
}

/// An `f64` gauge (`Gauge`).
#[derive(Clone)]
pub struct Gauge(Arc<Series>);

impl Gauge {
    pub fn set(&self, value: f64) {
        self.0.value.set_f64(value);
    }
}

/// An `i64` gauge (`IntGauge`).
#[derive(Clone)]
pub struct IntGauge(Arc<Series>);

impl IntGauge {
    pub fn add(&self, delta: i64) {
        self.0.value.add_i64(delta);
    }

    pub fn set(&self, value: i64) {
        self.0.value.set_i64(value);
    }
}

/// A `u64` gauge (`UintGauge`).
#[derive(Clone)]
pub struct UintGauge(Arc<Series>);

impl UintGauge {
    pub fn set(&self, value: u64) {
        self.0.value.set_u64(value);
    }
}

/// A histogram (`Histogram`).
#[derive(Clone)]
pub struct Histogram(Arc<Series>);

impl Histogram {
    pub fn observe(&self, value: f64) {
        self.0.value.observe(value);
    }
}

/// A family of labelled counters (`Family<Counter>`).
pub struct CounterFamily(Arc<Family>);

impl CounterFamily {
    /// The series with `labels`, which no other series of the family has.
    pub fn add(&self, labels: &[(&str, &str)]) -> Counter {
        Counter(self.0.add_series(labels).expect("metric series"))
    }
}

/// A family of labelled float counters (`Family<FloatCounter>`).
pub struct FloatCounterFamily(Arc<Family>);

impl FloatCounterFamily {
    /// The series with `labels`, which no other series of the family has.
    pub fn add(&self, labels: &[(&str, &str)]) -> FloatCounter {
        FloatCounter(self.0.add_series(labels).expect("metric series"))
    }
}

/// A metric registry with the facade's typed cells (`core::metrics::Registry`).
#[derive(Default)]
pub struct Metrics {
    registry: Registry,
}

impl Metrics {
    pub fn render(&self) -> String {
        self.registry.render()
    }

    fn family(&self, kind: Kind, name: &str, help: &str, bounds: &[f64]) -> Arc<Family> {
        self.registry.add_family(kind, name, help, bounds).expect("metric family")
    }

    fn series(&self, kind: Kind, name: &str, help: &str, bounds: &[f64]) -> Arc<Series> {
        self.family(kind, name, help, bounds).add_series(&[]).expect("metric series")
    }

    pub fn counter_family(&self, name: &str, help: &str) -> CounterFamily {
        CounterFamily(self.family(Kind::CounterU64, name, help, &[]))
    }

    pub fn float_counter_family(&self, name: &str, help: &str) -> FloatCounterFamily {
        FloatCounterFamily(self.family(Kind::CounterF64, name, help, &[]))
    }

    pub fn counter(&self, name: &str, help: &str) -> Counter {
        Counter(self.series(Kind::CounterU64, name, help, &[]))
    }

    pub fn float_counter(&self, name: &str, help: &str) -> FloatCounter {
        FloatCounter(self.series(Kind::CounterF64, name, help, &[]))
    }

    pub fn max_counter(&self, name: &str, help: &str) -> MaxCounter {
        MaxCounter(self.series(Kind::CounterU64, name, help, &[]))
    }

    pub fn gauge(&self, name: &str, help: &str) -> Gauge {
        Gauge(self.series(Kind::GaugeF64, name, help, &[]))
    }

    pub fn int_gauge(&self, name: &str, help: &str) -> IntGauge {
        IntGauge(self.series(Kind::GaugeI64, name, help, &[]))
    }

    pub fn uint_gauge(&self, name: &str, help: &str) -> UintGauge {
        UintGauge(self.series(Kind::GaugeU64, name, help, &[]))
    }

    pub fn histogram(&self, name: &str, help: &str, bounds: &[f64]) -> Histogram {
        Histogram(self.series(Kind::Histogram, name, help, bounds))
    }
}

/// Families shown only while the backend reports their state.
#[derive(Default)]
pub struct Optional {
    families: Vec<Arc<Family>>,
}

impl Optional {
    fn add<T>(
        &mut self,
        metrics: &Metrics,
        kind: Kind,
        name: &str,
        help: &str,
        cell: fn(Arc<Series>) -> T,
    ) -> T {
        let family = metrics.family(kind, name, help, &[]);
        let series = family.add_series(&[]).expect("metric series");
        self.families.push(family);
        cell(series)
    }

    pub fn show(&self, visible: bool) {
        for family in &self.families {
            family.set_visible(visible);
        }
    }
}

/// `TextMetrics::SharedState`.
pub struct SharedStateMetrics {
    pub bytes: UintGauge,
    pub charged_bytes: UintGauge,
    pub reclaimable_bytes: UintGauge,
    pub max_prompt_tokens: UintGauge,
    pub waits: Counter,
    pub pauses: Counter,
    pub preemptions: Counter,
    pub families: Optional,
}

/// `TextMetrics::PromptState`.
pub struct PromptStateMetrics {
    pub budget_bytes: UintGauge,
    pub reserved_bytes: UintGauge,
    pub available_bytes: UintGauge,
    pub families: Optional,
}

/// One execution session's share of the scheduled token and time totals,
/// labelled by its index in the session pool (`SlotMetrics`). The cells
/// belong to the never-dropped registry, so clones stay valid.
#[derive(Clone)]
pub struct SlotMetrics {
    pub prompt_tokens: Counter,
    pub prefill_seconds: FloatCounter,
    pub generated_tokens: Counter,
    pub decode_seconds: FloatCounter,
    pub draft_tokens: Counter,
    pub draft_accepted_tokens: Counter,
}

/// The families of [`SlotMetrics`] and the series created so far.
struct Slots {
    prompt_tokens: CounterFamily,
    prefill_seconds: FloatCounterFamily,
    generated_tokens: CounterFamily,
    decode_seconds: FloatCounterFamily,
    draft_tokens: CounterFamily,
    draft_accepted_tokens: CounterFamily,
    created: Mutex<Vec<SlotMetrics>>,
}

/// Prompts can wait or prefill for minutes, so the range reaches 20 minutes.
const REQUEST_LATENCY_SECONDS: [f64; 16] = [
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1200.0,
];
const TOKEN_LATENCY_SECONDS: [f64; 13] =
    [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0];
const REQUEST_TOKEN_COUNTS: [f64; 21] = [
    1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0,
    16384.0, 32768.0, 65536.0, 131072.0, 262144.0, 524288.0, 1048576.0,
];
const COMPLETION_COUNTS: [f64; 1] = [1.0];
const DECODE_ROWS: [f64; 11] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 16.0, 32.0, 64.0];

/// The text server's metrics (`TextMetrics`). Schedulers add their own
/// deltas to the request gauges, so a draining scheduler and its
/// replacement can both contribute during a model reload.
pub struct TextMetrics {
    pub registry: Metrics,
    pub device_lost: Counter,
    pub prompt_tokens: Counter,
    pub cached_prompt_tokens: Counter,
    pub prompt_seconds: FloatCounter,
    pub gen_tokens: Counter,
    pub gen_seconds: FloatCounter,
    pub max_sequence_tokens: MaxCounter,
    pub draft_rounds: Counter,
    pub draft_tokens: Counter,
    pub draft_accepted_tokens: Counter,
    pub lookup_tokens: Counter,
    pub lookup_accepted_tokens: Counter,
    pub last_prompt_speed: Gauge,
    pub last_gen_speed: Gauge,
    pub requests_processing: IntGauge,
    pub requests_deferred: IntGauge,
    pub kv_cache_usage_ratio: Gauge,
    pub queue_seconds: Histogram,
    pub first_token_seconds: Histogram,
    pub e2e_request_seconds: Histogram,
    pub time_per_output_token_seconds: Histogram,
    pub inter_token_seconds: Histogram,
    /// Rows per runner decode call: one for each single-request call
    /// (`advance`, serial fallback included, or a multi-token
    /// `decode_step`), the submitted rows for each `advance_batch` or
    /// `decode_batch` call, failed calls included.
    pub decode_submission_rows: Histogram,
    pub request_prefill_seconds: Histogram,
    pub request_decode_seconds: Histogram,
    pub request_prompt_tokens: Histogram,
    pub request_generation_tokens: Histogram,
    pub request_params_n: Histogram,
    pub request_params_max_tokens: Histogram,
    pub prefix_cache_queries: Counter,
    pub prefix_cache_hits: Counter,
    pub logical_prompt_tokens: Counter,
    pub requests_finished_stop: Counter,
    pub requests_finished_length: Counter,
    pub request_preemptions: Counter,
    pub decode_batch_fallbacks: Counter,
    pub shared_state: SharedStateMetrics,
    pub prompt_state: PromptStateMetrics,
    slots: Slots,
}

impl TextMetrics {
    /// Series for sessions `[0, count)`, created on first use (`Slots`). The
    /// `slot` label is therefore bounded by the largest session pool this
    /// process ran; a draining scheduler and its replacement share the
    /// indices they both have.
    pub fn slots(&self, count: usize) -> Vec<SlotMetrics> {
        let slots = &self.slots;
        let mut created = slots.created.lock().unwrap_or_else(|e| e.into_inner());
        while created.len() < count {
            let slot = created.len().to_string();
            let labels = [("slot", slot.as_str())];
            created.push(SlotMetrics {
                prompt_tokens: slots.prompt_tokens.add(&labels),
                prefill_seconds: slots.prefill_seconds.add(&labels),
                generated_tokens: slots.generated_tokens.add(&labels),
                decode_seconds: slots.decode_seconds.add(&labels),
                draft_tokens: slots.draft_tokens.add(&labels),
                draft_accepted_tokens: slots.draft_accepted_tokens.add(&labels),
            });
        }
        created[..count].to_vec()
    }

    fn new() -> Self {
        let m = Metrics::default();
        let device_lost = m.counter("gufo_device_lost_total", "Confirmed GPU context losses");
        let prompt_tokens = m.counter(
            "llamacpp:prompt_tokens_total",
            "Total prompt tokens processed, excluding cache hits",
        );
        let cached_prompt_tokens = m.counter(
            "llamacpp:prompt_tokens_cached_total",
            "Total prompt tokens reused from cache",
        );
        let prompt_seconds =
            m.float_counter("llamacpp:prompt_seconds_total", "Prompt process time");
        let gen_tokens = m.counter("llamacpp:tokens_predicted_total", "Total tokens generated");
        let gen_seconds =
            m.float_counter("llamacpp:tokens_predicted_seconds_total", "Predict process time");
        let max_sequence_tokens =
            m.max_counter("llamacpp:n_tokens_max", "Largest observed n_tokens.");
        let draft_rounds = m.counter(
            "llamacpp:spec_decode_num_drafts_total",
            "Total speculative verification rounds",
        );
        let draft_tokens =
            m.counter("llamacpp:spec_decode_num_draft_tokens_total", "Total draft tokens proposed");
        let draft_accepted_tokens = m.counter(
            "llamacpp:spec_decode_num_accepted_tokens_total",
            "Total draft tokens accepted",
        );
        let lookup_tokens =
            m.counter("gufo_spec_lookup_tokens_total", "Total prompt-lookup copies proposed");
        let lookup_accepted_tokens = m.counter(
            "gufo_spec_lookup_accepted_tokens_total",
            "Total prompt-lookup copies accepted",
        );
        let last_prompt_speed = m.gauge(
            "llamacpp:prompt_tokens_seconds",
            "Prompt processing speed in tokens per second",
        );
        let last_gen_speed =
            m.gauge("llamacpp:predicted_tokens_seconds", "Generation speed in tokens per second");
        let requests_processing = m.int_gauge(
            "llamacpp:requests_processing",
            "Number of admitted requests, including cache preparation",
        );
        let requests_deferred =
            m.int_gauge("llamacpp:requests_deferred", "Number of requests waiting for a session");
        let kv_cache_usage_ratio = m.gauge(
            "llamacpp:kv_cache_usage_ratio",
            "In-flight prompt and generated tokens over sessions times context; excludes \
             retained cache",
        );
        let queue_seconds = m.histogram(
            "gufo_request_queue_seconds",
            "Time from request arrival until a session admits it, including cache preparation; \
             requests that end before admission are not counted",
            &REQUEST_LATENCY_SECONDS,
        );
        let first_token_seconds = m.histogram(
            "gufo_time_to_first_token_seconds",
            "Time from request arrival until the first generated token; requests that end \
             before one are not counted",
            &REQUEST_LATENCY_SECONDS,
        );
        let e2e_request_seconds = m.histogram(
            "gufo_e2e_request_latency_seconds",
            "Time from request arrival until successful engine completion",
            &REQUEST_LATENCY_SECONDS,
        );
        let time_per_output_token_seconds = m.histogram(
            "gufo_time_per_output_token_seconds",
            "Mean time between generated tokens in a successful request with at least two \
             generated tokens",
            &TOKEN_LATENCY_SECONDS,
        );
        let inter_token_seconds = m.histogram(
            "gufo_inter_token_latency_seconds",
            "Time between consecutive generated tokens within a request",
            &TOKEN_LATENCY_SECONDS,
        );
        let decode_submission_rows = m.histogram(
            "gufo_decode_submission_rows",
            "Rows submitted per text runner decode call, including failed calls",
            &DECODE_ROWS,
        );
        let request_prefill_seconds = m.histogram(
            "gufo_request_prefill_time_seconds",
            "Timed prefill work per successful request",
            &REQUEST_LATENCY_SECONDS,
        );
        let request_decode_seconds = m.histogram(
            "gufo_request_decode_time_seconds",
            "Timed decode work per successful request",
            &REQUEST_LATENCY_SECONDS,
        );
        let request_prompt_tokens = m.histogram(
            "gufo_request_prompt_tokens",
            "Prompt tokens per successful request, including cached tokens",
            &REQUEST_TOKEN_COUNTS,
        );
        let request_generation_tokens = m.histogram(
            "gufo_request_generation_tokens",
            "Generated tokens per successful request",
            &REQUEST_TOKEN_COUNTS,
        );
        let request_params_n = m.histogram(
            "gufo_request_params_n",
            "Number of completions requested per successful request",
            &COMPLETION_COUNTS,
        );
        let request_params_max_tokens = m.histogram(
            "gufo_request_params_max_tokens",
            "Positive output token limit per successful request before engine caps, including \
             configured defaults",
            &REQUEST_TOKEN_COUNTS,
        );
        let prefix_cache_queries = m.counter(
            "gufo_prefix_cache_queries_total",
            "Prompt tokens queried on successful cache-enabled admission",
        );
        let prefix_cache_hits = m.counter(
            "gufo_prefix_cache_hits_total",
            "Prompt tokens reused on successful cache-enabled admission",
        );
        let logical_prompt_tokens = m.counter(
            "gufo_prompt_tokens_total",
            "Total prompt tokens admitted, including cached tokens",
        );
        let successful_requests =
            m.counter_family("gufo_request_success_total", "Successful requests by finish reason");
        let requests_finished_stop = successful_requests.add(&[("finished_reason", "stop")]);
        let requests_finished_length = successful_requests.add(&[("finished_reason", "length")]);
        let request_preemptions = m.counter(
            "gufo_request_preemptions_total",
            "Requests stopped to free shared session state",
        );
        let decode_batch_fallbacks = m.counter(
            "gufo_decode_batch_fallbacks_total",
            "Batches of concurrent requests decoded one request at a time after the batch failed",
        );

        let mut shared = Optional::default();
        let shared_state = SharedStateMetrics {
            bytes: shared.add(
                &m,
                Kind::GaugeU64,
                "gufo_shared_state_bytes",
                "Session state the configured sessions share when they do not all fit at full \
                 context",
                UintGauge,
            ),
            charged_bytes: shared.add(
                &m,
                Kind::GaugeU64,
                "gufo_shared_state_charged_bytes",
                "Shared session state charged to sessions",
                UintGauge,
            ),
            reclaimable_bytes: shared.add(
                &m,
                Kind::GaugeU64,
                "gufo_shared_state_reclaimable_bytes",
                "Charged session state held by idle sessions or mapped past a session's need",
                UintGauge,
            ),
            max_prompt_tokens: shared.add(
                &m,
                Kind::GaugeU64,
                "gufo_shared_state_max_prompt_tokens",
                "Longest prompt the shared session state holds",
                UintGauge,
            ),
            waits: shared.add(
                &m,
                Kind::CounterU64,
                "gufo_shared_state_waits_total",
                "Requests that waited for shared session state",
                Counter,
            ),
            pauses: shared.add(
                &m,
                Kind::CounterU64,
                "gufo_shared_state_pauses_total",
                "Decoding requests paused until shared session state freed",
                Counter,
            ),
            preemptions: shared.add(
                &m,
                Kind::CounterU64,
                "gufo_shared_state_preemptions_total",
                "Requests stopped with memory_pressure so others could continue",
                Counter,
            ),
            families: shared,
        };
        let mut prompt = Optional::default();
        let prompt_state = PromptStateMetrics {
            budget_bytes: prompt.add(
                &m,
                Kind::GaugeU64,
                "gufo_prompt_state_budget_bytes",
                "Host RAM prompt state may claim before admission refuses",
                UintGauge,
            ),
            reserved_bytes: prompt.add(
                &m,
                Kind::GaugeU64,
                "gufo_prompt_state_reserved_bytes",
                "Host prompt state charged to in-flight requests",
                UintGauge,
            ),
            available_bytes: prompt.add(
                &m,
                Kind::GaugeU64,
                "gufo_prompt_state_available_bytes",
                "Remaining host prompt state budget",
                UintGauge,
            ),
            families: prompt,
        };
        shared_state.families.show(false);
        prompt_state.families.show(false);
        let slots = Slots {
            prompt_tokens: m.counter_family(
                "gufo_slot_prompt_tokens_total",
                "Prompt tokens prefilled by each session, excluding cache hits",
            ),
            prefill_seconds: m.float_counter_family(
                "gufo_slot_prefill_seconds_total",
                "Timed prefill work of each session's requests",
            ),
            generated_tokens: m.counter_family(
                "gufo_slot_generated_tokens_total",
                "Tokens generated by each session",
            ),
            decode_seconds: m.float_counter_family(
                "gufo_slot_decode_seconds_total",
                "Timed decode work of each session's requests",
            ),
            draft_tokens: m.counter_family(
                "gufo_slot_draft_tokens_total",
                "Draft tokens proposed by each session",
            ),
            draft_accepted_tokens: m.counter_family(
                "gufo_slot_draft_accepted_tokens_total",
                "Draft tokens accepted by each session",
            ),
            created: Mutex::new(Vec::new()),
        };
        Self {
            registry: m,
            device_lost,
            prompt_tokens,
            cached_prompt_tokens,
            prompt_seconds,
            gen_tokens,
            gen_seconds,
            max_sequence_tokens,
            draft_rounds,
            draft_tokens,
            draft_accepted_tokens,
            lookup_tokens,
            lookup_accepted_tokens,
            last_prompt_speed,
            last_gen_speed,
            requests_processing,
            requests_deferred,
            kv_cache_usage_ratio,
            queue_seconds,
            first_token_seconds,
            e2e_request_seconds,
            time_per_output_token_seconds,
            inter_token_seconds,
            decode_submission_rows,
            request_prefill_seconds,
            request_decode_seconds,
            request_prompt_tokens,
            request_generation_tokens,
            request_params_n,
            request_params_max_tokens,
            prefix_cache_queries,
            prefix_cache_hits,
            logical_prompt_tokens,
            requests_finished_stop,
            requests_finished_length,
            request_preemptions,
            decode_batch_fallbacks,
            shared_state,
            prompt_state,
            slots,
        }
    }
}

static TEXT_METRICS: LazyLock<TextMetrics> = LazyLock::new(TextMetrics::new);

/// The process's text metrics (`Metrics()`); never dropped, so late updates
/// during process shutdown stay valid.
pub fn metrics() -> &'static TextMetrics {
    &TEXT_METRICS
}

/// Adds speculative work to the aggregate counters: the scheduler once per
/// decode step, other backends once when a request ends
/// (`RecordDraftMetrics`).
pub fn record_draft_metrics(
    rounds: usize,
    tokens: usize,
    accepted: usize,
    lookup_tokens: usize,
    lookup_accepted: usize,
) {
    let m = metrics();
    m.draft_rounds.add(rounds as u64);
    m.draft_tokens.add(tokens as u64);
    m.draft_accepted_tokens.add(accepted as u64);
    m.lookup_tokens.add(lookup_tokens as u64);
    m.lookup_accepted_tokens.add(lookup_accepted as u64);
}

/// Adds one finished request to the request totals and speed gauges. The
/// scheduler calls this when a request ends, whether or not its client reads
/// the result; failed requests are not added.
pub fn record_request_metrics(result: &GenerationResult) {
    let m = metrics();
    m.cached_prompt_tokens.add(result.cached_prompt_tokens.min(result.prompt_tokens) as u64);
    m.prompt_seconds.add(result.prefill_ms / 1000.0);
    m.gen_seconds.add(result.decode_ms / 1000.0);
    m.max_sequence_tokens.observe((result.prompt_tokens + result.completion_tokens) as u64);
    let prompt_per_second = prefill_tokens_per_second(result);
    let generated_per_second = if result.decode_ms > 0.0 && result.completion_tokens > 0 {
        result.completion_tokens as f64 / (result.decode_ms / 1000.0)
    } else {
        0.0
    };
    if prompt_per_second > 0.0 {
        m.last_prompt_speed.set(prompt_per_second);
    }
    if generated_per_second > 0.0 {
        m.last_gen_speed.set(generated_per_second);
    }
}

/// Counts a completed request of a backend without a scheduler; scheduled
/// requests were recorded by the scheduler already (`RecordServerMetrics`).
pub fn record_server_metrics(result: &GenerationResult) {
    if result.token_metrics_recorded {
        return;
    }
    // Such backends may only report prompt and cache totals. Infer their
    // completed uncached prompt, but never work for a partially cancelled
    // request.
    let prompt_tokens = if result.prefill_tokens > 0 || result.cancelled {
        result.prefill_tokens
    } else {
        result.prompt_tokens - result.cached_prompt_tokens.min(result.prompt_tokens)
    };
    let m = metrics();
    m.prompt_tokens.add(prompt_tokens as u64);
    m.gen_tokens.add(result.completion_tokens as u64);
    record_draft_metrics(
        result.draft_rounds,
        result.draft_tokens,
        result.draft_accepted_tokens,
        result.lookup_tokens,
        result.lookup_accepted_tokens,
    );
    record_request_metrics(result);
}

/// The Prometheus text of the text server's `GET /metrics`
/// (`LlamaMetrics`): the backend's in-flight context over sessions times
/// context, and its shared state and prompt budget while it has them.
pub fn render_text_metrics(
    kv_cache_usage_ratio: f64,
    shared: Option<SharedState>,
    budget: Option<PromptAdmissionBudget>,
) -> String {
    // The cells are process-global, so a concurrent scrape could show or set
    // between this scrape's updates and its render.
    static SCRAPE: Mutex<()> = Mutex::new(());
    let _scrape = SCRAPE.lock().unwrap_or_else(|e| e.into_inner());
    let m = metrics();
    m.kv_cache_usage_ratio.set(kv_cache_usage_ratio);
    m.shared_state.families.show(shared.is_some());
    if let Some(shared) = shared {
        let state = &m.shared_state;
        state.bytes.set(shared.shared_bytes as u64);
        state.charged_bytes.set(shared.charged_bytes as u64);
        state.reclaimable_bytes.set(shared.reclaimable_bytes as u64);
        state.max_prompt_tokens.set(shared.max_prompt_tokens as u64);
        state.waits.set(shared.waits);
        state.pauses.set(shared.pauses);
        state.preemptions.set(shared.preemptions);
    }
    m.prompt_state.families.show(budget.is_some());
    if let Some(budget) = budget {
        m.prompt_state.budget_bytes.set(budget.budget_bytes as u64);
        m.prompt_state.reserved_bytes.set(budget.used_bytes as u64);
        m.prompt_state.available_bytes.set(budget.available_bytes as u64);
    }
    m.registry.render()
}

/// The value of an unlabelled sample, or of `name{labels}`, as the text
/// metrics render it (the tests' `testing::Sample`).
pub fn sample(name: &str) -> Option<String> {
    let text = format!("\n{}", metrics().registry.render());
    let prefix = format!("\n{name} ");
    let start = text.find(&prefix)? + prefix.len();
    let end = text[start..].find('\n').map_or(text.len(), |end| start + end);
    Some(text[start..end].to_owned())
}

/// A snapshot of the counters, for tests and diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct MetricsSnapshot {
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
    pub max_sequence_tokens: u64,
    pub draft_rounds: u64,
    pub draft_tokens: u64,
    pub draft_accepted_tokens: u64,
    pub requests_processing: i64,
    pub requests_deferred: i64,
    pub device_lost_total: u64,
}

pub fn snapshot() -> MetricsSnapshot {
    let text = |name: &str| sample(name).unwrap_or_default();
    let unsigned = |name: &str| text(name).parse().unwrap_or(0);
    let signed = |name: &str| text(name).parse().unwrap_or(0);
    let real = |name: &str| text(name).parse().unwrap_or(0.0);
    MetricsSnapshot {
        prompt_tokens: unsigned("llamacpp:prompt_tokens_total"),
        generated_tokens: unsigned("llamacpp:tokens_predicted_total"),
        cached_prompt_tokens: unsigned("llamacpp:prompt_tokens_cached_total"),
        prompt_seconds: real("llamacpp:prompt_seconds_total"),
        generation_seconds: real("llamacpp:tokens_predicted_seconds_total"),
        max_sequence_tokens: unsigned("llamacpp:n_tokens_max"),
        draft_rounds: unsigned("llamacpp:spec_decode_num_drafts_total"),
        draft_tokens: unsigned("llamacpp:spec_decode_num_draft_tokens_total"),
        draft_accepted_tokens: unsigned("llamacpp:spec_decode_num_accepted_tokens_total"),
        requests_processing: signed("llamacpp:requests_processing"),
        requests_deferred: signed("llamacpp:requests_deferred"),
        device_lost_total: unsigned("gufo_device_lost_total"),
    }
}

/// `std::ostream << double` with the default precision 6 (`%g`): six
/// significant digits, fixed or scientific by exponent, trailing zeros
/// removed.
pub fn format_general(value: f64) -> String {
    format_significant(value, 6)
}

/// `std::ostream << std::setprecision(precision) << double` (`%.{precision}g`).
pub fn format_significant(value: f64, precision: usize) -> String {
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.into();
    }
    if !value.is_finite() {
        return if value.is_nan() {
            "nan".into()
        } else if value > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let precision = precision.max(1);
    let scientific = format!("{value:.*e}", precision - 1);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if (-4..precision as i32).contains(&exponent) {
        let decimals = (precision as i32 - 1 - exponent).max(0) as usize;
        trim(&format!("{value:.decimals$}"))
    } else {
        format!(
            "{}e{}{:02}",
            trim(mantissa),
            if exponent < 0 { '-' } else { '+' },
            exponent.unsigned_abs()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{format_general, format_significant};

    #[test]
    fn general_format_matches_ostream() {
        // Pairs from libstdc++ `std::ostringstream << double`.
        let cases = [
            (0.0, "0"),
            (500.0, "500"),
            (123.456_789, "123.457"),
            (1e-5, "1e-05"),
            (1_234_567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (123_456.0, "123456"),
            (1e21, "1e+21"),
            (1.234_567_89, "1.23457"),
            (2.5e-7, "2.5e-07"),
            (999_999.5, "1e+06"),
            (99_999.95, "99999.9"),
            (0.1, "0.1"),
            (1e6, "1e+06"),
            (100.0, "100"),
        ];
        for (value, expected) in cases {
            assert_eq!(format_general(value), expected, "{value}");
        }
    }

    #[test]
    fn max_digits_format_matches_ostream() {
        // `std::setprecision(std::numeric_limits<double>::max_digits10)`.
        let cases = [
            (0.0, "0"),
            (0.1, "0.10000000000000001"),
            (13.0 / 131_072.0, "9.918212890625e-05"),
            (123.456, "123.456"),
            (1.0 / 3.0, "0.33333333333333331"),
            (2.5e20, "2.5e+20"),
        ];
        for (value, expected) in cases {
            assert_eq!(format_significant(value, 17), expected, "{value}");
        }
    }
}
