//! The work-unit policy of the text scheduler (`sched::Policy`,
//! `src/sched/policy.{hpp,cpp}`).

use gufo_core::text::{Error, Result, TextSchedulingProfile};

use super::PrefillRate;

/// The policy's prompt granularity (`kPrefillUnitTokens`). A prompt within
/// it runs unsplit beside decoders, a layered pass gets at most one group
/// per unit of its tokens (arXiv 2510.08055, section 4.4), and a long prompt
/// alone stops after each unit while a short peer or a capture waits. While a
/// session is free, a lone prompt keeps the profile's pass width, so an
/// arrival waits at most one such pass.
pub const PREFILL_UNIT_TOKENS: usize = 512;

/// Longest a decoder should wait for one layer group of a prompt pass, in
/// milliseconds. The group count follows from the measured pass time, up to
/// the profile's maximum and one group per unit of the pass's tokens. A pass
/// within a unit is split only by the time passes like it spent on a context
/// as deep.
pub const TARGET_DECODER_WAIT_MS: f64 = 250.0;

/// Prompts prefill shortest remaining first, which minimises the mean time
/// to first token. A prompt that has waited while others prefilled this many
/// times its own remaining tokens goes before every shorter one, so a stream
/// of shorter prompts delays it by at most that much work
/// (`kPrefillAging`).
pub const PREFILL_AGING: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyOptions {
    /// The runner's profile; every field must be at least one.
    pub profile: TextSchedulingProfile,
    /// The runner can stop a prompt between passes and resume it. Without
    /// it, every prompt runs whole, in one unsplit pass.
    pub incremental_prefill: bool,
    /// Tests shrink it to keep prompts small.
    pub unit_tokens: usize,
}

impl Default for PolicyOptions {
    fn default() -> Self {
        Self {
            profile: TextSchedulingProfile::default(),
            incremental_prefill: false,
            unit_tokens: PREFILL_UNIT_TOKENS,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillingRequest {
    pub remaining_tokens: usize,
    /// Tokens already in its context: the depth its next pass attends
    /// over.
    pub position: usize,
    /// Prompt tokens other requests prefilled since it was admitted.
    pub waited_tokens: usize,
    /// Arrival order: a lower value arrived first and wins ties.
    pub arrival: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodingRequest {
    /// Owed a step: it waited through a prefill unit since its last one.
    pub due: bool,
    /// Has produced at least one token.
    pub started: bool,
}

/// The scheduler's resident requests at one work-unit decision, each queue
/// in its service order.
#[derive(Debug, Clone, Copy)]
pub struct WorkQueues<'a> {
    pub prefilling: &'a [PrefillingRequest],
    pub decoding: &'a [DecodingRequest],
    /// A request holds a session while its prompt snapshot completes.
    pub capturing: bool,
    /// Every resident request is being prepared for one batched multi-token
    /// decode plan.
    pub forming_batch: bool,
    /// No prefill unit has run beside decoders since the last decode.
    pub after_decode: bool,
    /// A free session would admit a request arriving during this unit.
    pub admission_open: bool,
}

impl Default for WorkQueues<'_> {
    fn default() -> Self {
        Self {
            prefilling: &[],
            decoding: &[],
            capturing: false,
            forming_batch: false,
            after_decode: true,
            admission_open: false,
        }
    }
}

/// Prefill one request of `prefilling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWork {
    /// Index of that request in [`WorkQueues::prefilling`]
    /// ([`Policy::next_prefill`]).
    pub request: usize,
    /// Decoders are runnable and wait for this unit.
    pub beside_decoders: bool,
    /// A short prompt or a pending capture waits for this unit.
    pub peer_waiting: bool,
    /// Prompt tokens this unit may consume; `None` leaves the whole
    /// remaining prompt to the runner.
    pub max_tokens: Option<usize>,
    /// Layer groups the pass is split into, with a decode round between
    /// groups ([`Policy::between_groups`]). One runs it unsplit.
    pub layer_groups: usize,
}

impl Default for PrefillWork {
    fn default() -> Self {
        Self {
            request: 0,
            beside_decoders: false,
            peer_waiting: false,
            max_tokens: None,
            layer_groups: 1,
        }
    }
}

/// Decode one round from `decoding`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeWork {
    /// Requests the decode plan is chosen for.
    pub candidates: usize,
    /// Take only due requests, in queue order.
    pub due_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Work {
    Prefill(PrefillWork),
    Decode(DecodeWork),
}

/// Chooses the next work unit. It holds no request state: the scheduler
/// owns the queues and executes each decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    options: PolicyOptions,
}

impl Policy {
    /// Refuses an incomplete profile.
    pub fn new(options: PolicyOptions) -> Result<Self> {
        if options.unit_tokens == 0 {
            return Err(Error::invalid("prefill unit must be at least one token"));
        }
        let profile = options.profile;
        if profile.pass_tokens == 0 {
            return Err(Error::invalid(
                "text runner declares no scheduling profile (TextRunnerDescriptor::scheduling)",
            ));
        }
        if profile.max_layer_groups == 0 || profile.max_yield_decode_width == 0 {
            return Err(Error::invalid("invalid text scheduling profile"));
        }
        Ok(Self { options })
    }

    pub fn options(&self) -> &PolicyOptions {
        &self.options
    }

    /// The next work unit; `None` without a prefilling or decoding request.
    /// `rate` is the recent prefill rate of passes that ran alone.
    pub fn next(&self, queues: &WorkQueues<'_>, rate: &PrefillRate) -> Option<Work> {
        if queues.prefilling.is_empty() && queues.decoding.is_empty() {
            return None;
        }
        let next =
            if queues.prefilling.is_empty() { 0 } else { self.next_prefill(queues.prefilling) };
        let due = queues.decoding.iter().filter(|r| r.due).count();
        // Give simultaneous new requests one bounded chunk to form their
        // first batch. Once decoding starts, every due decoder runs before
        // more prefill.
        let assemble_initial_batch = queues.forming_batch
            && queues.after_decode
            && queues.prefilling.get(next).is_some_and(|r| self.short(r))
            && !queues.decoding.iter().any(|r| r.started);
        if !queues.prefilling.is_empty()
            && !queues.decoding.is_empty()
            && (due == 0 || assemble_initial_batch)
        {
            // A runner that cannot stop a prompt mid-way runs all of it.
            if !self.options.incremental_prefill {
                return Some(Work::Prefill(PrefillWork {
                    request: next,
                    beside_decoders: true,
                    ..PrefillWork::default()
                }));
            }
            // The runner keeps its efficient pass width and splits the pass
            // by layers, so decoders wait for one group, not one pass.
            return Some(Work::Prefill(PrefillWork {
                request: next,
                beside_decoders: true,
                max_tokens: Some(self.options.profile.pass_tokens),
                layer_groups: self.layer_groups(rate, &queues.prefilling[next]),
                ..PrefillWork::default()
            }));
        }

        if !queues.decoding.is_empty() {
            return Some(Work::Decode(DecodeWork {
                candidates: if due != 0 { due } else { queues.decoding.len() },
                due_only: due != 0,
            }));
        }

        // Bound work for short waiting prefills and captures as well as
        // decoders. A long prefill alone keeps the profile's pass width while
        // a free session could admit an arrival, which then waits for one
        // such pass, not a wider one the runner takes when nobody can join
        // (Gufo #470). Otherwise it retains the runner's own widest pass.
        let peer_waiting = queues.capturing
            || queues.prefilling.iter().enumerate().any(|(peer, r)| peer != next && self.short(r));
        let incremental = self.options.incremental_prefill;
        let max_tokens = if incremental && peer_waiting {
            Some(self.options.unit_tokens)
        } else if incremental && queues.admission_open {
            Some(self.options.profile.pass_tokens)
        } else {
            None
        };
        Some(Work::Prefill(PrefillWork {
            request: next,
            peer_waiting,
            max_tokens,
            ..PrefillWork::default()
        }))
    }

    /// The prompt that prefills next, as an index into `prefilling` (not
    /// empty): one a unit finishes, the shortest first; then any aged one
    /// ([`PREFILL_AGING`]), the earliest arrival first; then the shortest
    /// remaining prompt. Ties go to the earlier arrival. Only the order of
    /// units changes with it, never how a unit is sized (`NextPrefill`).
    pub fn next_prefill(&self, prefilling: &[PrefillingRequest]) -> usize {
        // A prompt one unit finishes costs its peers at most that unit and
        // goes first even ahead of an aged one, which would otherwise take
        // every unit in unit-sized passes while short peers wait. Sessions
        // bound how many such prompts can overtake.
        let rank = |request: &PrefillingRequest| {
            if self.short(request) {
                (0, request.remaining_tokens, request.arrival)
            } else if request.waited_tokens >= PREFILL_AGING * request.remaining_tokens {
                (1, 0, request.arrival)
            } else {
                (2, request.remaining_tokens, request.arrival)
            }
        };
        // The first of equal ranks, as `std::ranges::min_element`.
        prefilling
            .iter()
            .enumerate()
            .min_by_key(|(_, request)| rank(request))
            .map_or(0, |(index, _)| index)
    }

    /// One decode step of the round between two layer groups of a pass, from
    /// the decoders that have not stepped in it yet: as many as the profile
    /// batches. The host repeats it until each has stepped once. `None`
    /// without decoders.
    pub fn between_groups(&self, decoding: &[DecodingRequest]) -> Option<DecodeWork> {
        if decoding.is_empty() {
            return None;
        }
        Some(DecodeWork {
            candidates: decoding.len().min(self.options.profile.max_yield_decode_width),
            due_only: false,
        })
    }

    /// The layer groups of `request`'s next pass (`LayerGroups`).
    pub fn layer_groups(&self, rate: &PrefillRate, request: &PrefillingRequest) -> usize {
        let profile = self.options.profile;
        let unit = self.options.unit_tokens;
        let remaining_tokens = request.remaining_tokens;
        // A short remainder, such as a cached continuation, is a short pass:
        // each group adds a decode round to its time to first token, and a
        // unit of tokens is what one group may carry, so its tokens never
        // split it. Its context can: deep in a long one the pass reads every
        // attention row for those few tokens. A group carries at most the
        // decoders' wait of that time, once few-token passes measured it;
        // until then it runs unsplit.
        if remaining_tokens <= unit {
            let Some(context_ms) = rate.estimate_context_ms(request.position) else {
                return 1;
            };
            return ((context_ms / TARGET_DECODER_WAIT_MS).ceil() as usize)
                .clamp(1, profile.max_layer_groups);
        }
        let tokens = remaining_tokens.min(profile.pass_tokens);
        // Until a lone pass has been measured, assume a full pass needs the
        // most groups.
        let groups = match rate.estimate_ms(tokens) {
            Some(pass_ms) => (pass_ms / TARGET_DECODER_WAIT_MS).ceil(),
            None => (profile.max_layer_groups as f64 * tokens as f64 / profile.pass_tokens as f64)
                .ceil(),
        };
        // At most one group per unit of these tokens, which is how arXiv
        // 2510.08055 (section 4.4) sizes its groups: every group adds a
        // decode round to the prompt's time to first token. A dense model's
        // full pass saves too little over unit-sized passes to pay for more
        // rounds; a deep pass still gets groups no longer than a unit-sized
        // pass at that depth.
        let units = tokens.div_ceil(unit);
        (groups as usize).clamp(1, profile.max_layer_groups.min(units))
    }

    /// Whether `request` fits one unit.
    fn short(&self, request: &PrefillingRequest) -> bool {
        request.remaining_tokens <= self.options.unit_tokens
    }
}

#[cfg(test)]
mod tests {
    //! `tests/sched/policy_test.cpp`.

    use super::*;

    /// An unsplit profile one unit wide, like a runner whose pass is short.
    const UNIT: TextSchedulingProfile = TextSchedulingProfile {
        pass_tokens: PREFILL_UNIT_TOKENS,
        max_layer_groups: 1,
        max_yield_decode_width: 1,
    };

    fn incremental() -> Policy {
        Policy::new(PolicyOptions {
            profile: UNIT,
            incremental_prefill: true,
            ..PolicyOptions::default()
        })
        .unwrap()
    }

    fn profiled(pass_tokens: usize, max_layer_groups: usize, width: usize) -> Policy {
        Policy::new(PolicyOptions {
            profile: TextSchedulingProfile {
                pass_tokens,
                max_layer_groups,
                max_yield_decode_width: width,
            },
            incremental_prefill: true,
            ..PolicyOptions::default()
        })
        .unwrap()
    }

    fn prefilling(remaining: &[usize]) -> Vec<PrefillingRequest> {
        remaining
            .iter()
            .map(|&remaining_tokens| PrefillingRequest { remaining_tokens, ..Default::default() })
            .collect()
    }

    /// Requests with their arrival order.
    fn arriving(requests: &[(usize, u64)]) -> Vec<PrefillingRequest> {
        requests
            .iter()
            .map(|&(remaining_tokens, arrival)| PrefillingRequest {
                remaining_tokens,
                arrival,
                ..Default::default()
            })
            .collect()
    }

    fn started(count: usize) -> Vec<DecodingRequest> {
        vec![DecodingRequest { due: false, started: true }; count]
    }

    fn prefill(work: Option<Work>) -> PrefillWork {
        match work {
            Some(Work::Prefill(work)) => work,
            other => panic!("expected prefill work, got {other:?}"),
        }
    }

    fn decode(work: Option<Work>) -> DecodeWork {
        match work {
            Some(Work::Decode(work)) => work,
            other => panic!("expected decode work, got {other:?}"),
        }
    }

    fn rate(tokens: usize, milliseconds: f64) -> PrefillRate {
        let mut rate = PrefillRate::default();
        rate.observe(tokens, milliseconds);
        rate
    }

    fn with_prefilling<'a>(
        queues: WorkQueues<'a>,
        prefilling: &'a [PrefillingRequest],
    ) -> WorkQueues<'a> {
        WorkQueues { prefilling, ..queues }
    }

    fn next(policy: &Policy, queues: WorkQueues<'_>) -> Option<Work> {
        policy.next(&queues, &PrefillRate::default())
    }

    #[test]
    fn preconditions() {
        assert!(
            Policy::new(PolicyOptions { profile: UNIT, incremental_prefill: true, unit_tokens: 0 })
                .is_err()
        );
        assert_eq!(next(&incremental(), WorkQueues::default()), None);
    }

    #[test]
    fn a_lone_prompt_keeps_full_passes() {
        let queue = prefilling(&[9000]);
        let work = prefill(next(
            &incremental(),
            WorkQueues { prefilling: &queue, ..WorkQueues::default() },
        ));
        assert!(!work.beside_decoders && !work.peer_waiting && work.max_tokens.is_none());
    }

    /// While another session could admit an arrival, a lone prompt keeps the
    /// profile's pass width, so the arrival waits for one such pass (Gufo
    /// #470, `FreeSessionBoundsLonePasses`).
    #[test]
    fn a_free_session_bounds_lone_passes() {
        let policy = profiled(4096, 8, 1);
        let queue = prefilling(&[12000]);
        let open =
            |queue| WorkQueues { prefilling: queue, admission_open: true, ..WorkQueues::default() };
        let work = prefill(next(&policy, open(&queue)));
        assert!(
            !work.beside_decoders
                && !work.peer_waiting
                && work.max_tokens == Some(4096)
                && work.layer_groups == 1
        );
        // Every session taken: nobody can join, so the runner's widest pass.
        let work = prefill(next(&policy, with_prefilling(WorkQueues::default(), &queue)));
        assert_eq!(work.max_tokens, None);
        // A short prompt goes first; another one waiting bounds it to one
        // unit.
        let short_peers = prefilling(&[12000, 25, 30]);
        let work = prefill(next(&policy, open(&short_peers)));
        assert!(
            work.request == 1 && work.peer_waiting && work.max_tokens == Some(PREFILL_UNIT_TOKENS)
        );
        // A runner that prefills whole prompts is not bounded.
        let whole = Policy::new(PolicyOptions {
            profile: TextSchedulingProfile { pass_tokens: 4096, ..UNIT },
            ..PolicyOptions::default()
        })
        .unwrap();
        assert_eq!(prefill(next(&whole, open(&queue))).max_tokens, None);
    }

    #[test]
    fn waiting_peers_bound_prefill() {
        let policy = incremental();
        // A short prompt goes before a long one, which does not bound its
        // unit.
        let short_peer = prefilling(&[9000, 512]);
        let work =
            prefill(next(&policy, WorkQueues { prefilling: &short_peer, ..WorkQueues::default() }));
        assert!(work.request == 1 && !work.peer_waiting && work.max_tokens.is_none());
        // A second short prompt waiting for it does.
        let short_peers = prefilling(&[9000, 512, 400]);
        let work = prefill(next(
            &policy,
            WorkQueues { prefilling: &short_peers, ..WorkQueues::default() },
        ));
        assert!(work.request == 2 && work.peer_waiting && work.max_tokens == Some(512));
        // A long peer does not; the front request is not its own peer.
        let long_peer = prefilling(&[100, 513]);
        let work =
            prefill(next(&policy, WorkQueues { prefilling: &long_peer, ..WorkQueues::default() }));
        assert!(!work.peer_waiting && work.max_tokens.is_none());
        // A pending capture is a waiting peer.
        let work = prefill(next(
            &policy,
            WorkQueues { prefilling: &long_peer, capturing: true, ..WorkQueues::default() },
        ));
        assert!(work.peer_waiting && work.max_tokens == Some(512));
    }

    #[test]
    fn decoders_bound_prefill_until_due() {
        let policy = incremental();
        let queue = prefilling(&[9000]);
        let mut decoding = started(2);
        let work = prefill(next(
            &policy,
            WorkQueues { prefilling: &queue, decoding: &decoding, ..WorkQueues::default() },
        ));
        assert!(work.beside_decoders && !work.peer_waiting && work.max_tokens == Some(512));
        // A due decoder runs before more prefill; only due ones are
        // candidates.
        decoding[1].due = true;
        let work = decode(next(
            &policy,
            WorkQueues { prefilling: &queue, decoding: &decoding, ..WorkQueues::default() },
        ));
        assert!(work.due_only && work.candidates == 1);
    }

    #[test]
    fn decoders_without_prefill() {
        let policy = incremental();
        let idle = started(2);
        let work = decode(next(&policy, WorkQueues { decoding: &idle, ..WorkQueues::default() }));
        assert!(!work.due_only && work.candidates == 2);
        let due = [
            DecodingRequest { due: true, started: true },
            DecodingRequest { due: false, started: true },
            DecodingRequest { due: true, started: false },
        ];
        let work = decode(next(&policy, WorkQueues { decoding: &due, ..WorkQueues::default() }));
        assert!(work.due_only && work.candidates == 2);
    }

    #[test]
    fn the_first_batch_assembles() {
        // New requests forming a batch get one short chunk before due
        // decoders, but only before any of them has produced a token, right
        // after a decode.
        let policy = incremental();
        let queue = prefilling(&[300]);
        let mut decoding = vec![DecodingRequest { due: true, started: false }];
        fn forming<'a>(
            queue: &'a [PrefillingRequest],
            decoding: &'a [DecodingRequest],
        ) -> WorkQueues<'a> {
            WorkQueues { prefilling: queue, decoding, forming_batch: true, ..WorkQueues::default() }
        }
        assert!(prefill(next(&policy, forming(&queue, &decoding))).beside_decoders);
        let mut queues = forming(&queue, &decoding);
        queues.after_decode = false;
        assert!(matches!(next(&policy, queues), Some(Work::Decode(_))));
        let mut queues = forming(&queue, &decoding);
        queues.forming_batch = false;
        assert!(matches!(next(&policy, queues), Some(Work::Decode(_))));
        let long_prompt = prefilling(&[513]);
        let mut queues = forming(&queue, &decoding);
        queues.prefilling = &long_prompt;
        assert!(matches!(next(&policy, queues), Some(Work::Decode(_))));
        decoding[0].started = true;
        assert!(matches!(next(&policy, forming(&queue, &decoding)), Some(Work::Decode(_))));
    }

    #[test]
    fn whole_prompt_runners() {
        // A runner that cannot resume a prompt mid-way always gets all of
        // it, in one unsplit pass, whatever its profile.
        let whole = Policy::new(PolicyOptions {
            profile: TextSchedulingProfile {
                pass_tokens: 4096,
                max_layer_groups: 8,
                max_yield_decode_width: 1,
            },
            unit_tokens: 64,
            ..PolicyOptions::default()
        })
        .unwrap();
        let queue = prefilling(&[9000, 1]);
        let decoding = started(1);
        let beside = prefill(next(
            &whole,
            WorkQueues { prefilling: &queue, decoding: &decoding, ..WorkQueues::default() },
        ));
        assert!(
            beside.request == 1
                && beside.beside_decoders
                && beside.max_tokens.is_none()
                && beside.layer_groups == 1
        );
        let work =
            prefill(next(&whole, WorkQueues { prefilling: &queue, ..WorkQueues::default() }));
        assert!(work.request == 1 && work.max_tokens.is_none());
    }

    #[test]
    fn a_custom_unit() {
        let policy = Policy::new(PolicyOptions {
            profile: UNIT,
            incremental_prefill: true,
            unit_tokens: 2048,
        })
        .unwrap();
        let queue = prefilling(&[9000, 2048, 2000]);
        let work =
            prefill(next(&policy, WorkQueues { prefilling: &queue, ..WorkQueues::default() }));
        assert!(work.request == 2 && work.max_tokens == Some(2048));
    }

    #[test]
    fn profiled_passes_split_by_layers() {
        let policy = profiled(4096, 8, 2);
        let queue = prefilling(&[9000]);
        let decoding = started(1);
        let queues =
            WorkQueues { prefilling: &queue, decoding: &decoding, ..WorkQueues::default() };
        let groups = |queues: WorkQueues<'_>, rate: &PrefillRate| {
            prefill(policy.next(&queues, rate)).layer_groups
        };

        // Uncalibrated: the most groups.
        let work = prefill(next(&policy, queues));
        assert!(work.beside_decoders && work.max_tokens == Some(4096) && work.layer_groups == 8);

        // 2.1 s per pass: ceil(2100 / 250) = 9 groups, capped at 8.
        let measured = rate(4096, 2100.0);
        assert_eq!(groups(queues, &measured), 8);
        // 0.6 s: three groups of at most 250 ms.
        let fast = rate(4096, 600.0);
        assert_eq!(groups(queues, &fast), 3);
        // Shorter than one target wait: unsplit.
        assert_eq!(groups(queues, &rate(4096, 100.0)), 1);

        // A shorter remainder is a shorter pass, with fewer groups: 1,000
        // tokens at 2.1 s per 4,096 take about 513 ms, three groups of
        // 250 ms, but get no more than one per 512-token unit: two.
        let tail = prefilling(&[1000]);
        let tail_queues = with_prefilling(queues, &tail);
        let work = prefill(policy.next(&tail_queues, &measured));
        assert!(work.max_tokens == Some(4096) && work.layer_groups == 2);
        // 1,600 tokens take about 820 ms: four groups, the unit count.
        let mid = prefilling(&[1600]);
        assert_eq!(groups(with_prefilling(queues, &mid), &measured), 4);
        // A cached continuation's few tokens run unsplit.
        let continuation = prefilling(&[300]);
        assert_eq!(groups(with_prefilling(queues, &continuation), &measured), 1);
        // Up to one 512-token unit, even a slow pass runs unsplit: 512 tokens
        // at 2 ms each would be five groups.
        let slow = rate(4096, 8192.0);
        assert_eq!(groups(with_prefilling(queues, &prefilling(&[512])), &slow), 1);
        // Past it, a slow pass gets at most one group per unit: 513 tokens
        // take about 1 s, four target waits, but two units.
        assert_eq!(groups(with_prefilling(queues, &prefilling(&[513])), &slow), 2);
        // A slow full pass (8 s) reaches the profile's maximum.
        assert_eq!(groups(queues, &slow), 8);
        // Uncalibrated, the most groups scale with the remainder:
        // ceil(8 * 1000 / 4096) = 2, and a continuation still runs unsplit.
        assert_eq!(groups(tail_queues, &PrefillRate::default()), 2);
        assert_eq!(groups(with_prefilling(queues, &continuation), &PrefillRate::default()), 1);

        // Without decoders the profile does not apply: passes run unsplit,
        // and a short peer goes first.
        let work = prefill(
            policy.next(&WorkQueues { prefilling: &queue, ..WorkQueues::default() }, &fast),
        );
        assert!(work.max_tokens.is_none() && work.layer_groups == 1);
        let short_peer = prefilling(&[9000, 100]);
        let work = prefill(
            policy.next(&WorkQueues { prefilling: &short_peer, ..WorkQueues::default() }, &fast),
        );
        assert!(work.request == 1 && work.max_tokens.is_none() && work.layer_groups == 1);
    }

    /// The policy part of `ShortPassesFollowTheirContext` of
    /// `tests/sched/policy_test.cpp`: a pass within a unit splits only by
    /// the time few-token passes spent on a context as deep.
    #[test]
    fn short_passes_follow_their_context() {
        let policy = profiled(4096, 4, 2);
        let decoding = started(1);
        let groups = |remaining: usize, position: usize, measured: &PrefillRate| {
            let queue =
                [PrefillingRequest { remaining_tokens: remaining, position, ..Default::default() }];
            prefill(policy.next(
                &WorkQueues { prefilling: &queue, decoding: &decoding, ..WorkQueues::default() },
                measured,
            ))
            .layer_groups
        };
        let mut deep = PrefillRate::default();
        deep.observe_context(7, 0, 130.0);
        deep.observe_context(7, 76000, 350.0);
        // 350 ms of context: two groups, so decoders wait 175 ms, not 350.
        assert_eq!(groups(7, 76000, &deep), 2);
        // Within the wait it runs unsplit, as does every shallow pass.
        assert_eq!(groups(7, 40000, &deep), 1);
        assert_eq!(groups(512, 0, &deep), 1);
        // 251K deep: 857 ms, four groups, the profile's maximum past that.
        assert_eq!(groups(7, 251000, &deep), 4);
        assert_eq!(groups(7, 1_000_000, &deep), 4);
        // A unit of tokens still rides in one group, however slow: only the
        // context splits a short pass.
        deep.observe(4096, 8192.0);
        assert_eq!(groups(512, 0, &deep), 1);
        assert_eq!(groups(512, 76000, &deep), 2);
        // Past a unit the token rule applies, as before.
        assert_eq!(groups(513, 76000, &deep), 2);
    }

    #[test]
    fn shortest_remaining_goes_first() {
        let policy = profiled(4096, 8, 1);
        let decoding = started(1);
        let measured = rate(4096, 2100.0);
        let next_with = |queue: &[PrefillingRequest], decoding: &[DecodingRequest]| {
            prefill(policy.next(
                &WorkQueues { prefilling: queue, decoding, ..WorkQueues::default() },
                &measured,
            ))
        };
        // The shortest remaining prompt goes, beside decoders with groups
        // sized for its own 800 tokens (about 410 ms, two), and without them.
        let burst = arriving(&[(12000, 1), (3000, 2), (800, 3)]);
        let work = next_with(&burst, &decoding);
        assert!(
            work.request == 2
                && work.beside_decoders
                && work.max_tokens == Some(4096)
                && work.layer_groups == 2
        );
        assert_eq!(next_with(&burst, &[]).request, 2);
        assert_eq!(policy.next_prefill(&burst), 2);
        // Longer than a pass, too: equal prompts go in arrival order,
        // whatever their queue order, so the first finishes first.
        let equal = arriving(&[(9000, 5), (9000, 4), (9001, 3)]);
        assert_eq!(policy.next_prefill(&equal), 1);
        assert_eq!(next_with(&equal, &decoding).request, 1);
    }

    #[test]
    fn waiting_prompts_age() {
        let policy = profiled(4096, 8, 1);
        // A long prompt goes before a shorter one once others prefilled
        // twice its remaining tokens while it waited.
        let mut queue = vec![
            PrefillingRequest {
                remaining_tokens: 9000,
                waited_tokens: 17999,
                arrival: 1,
                ..Default::default()
            },
            PrefillingRequest { remaining_tokens: 3000, arrival: 2, ..Default::default() },
        ];
        assert_eq!(policy.next_prefill(&queue), 1);
        queue[0].waited_tokens = 18000;
        assert_eq!(policy.next_prefill(&queue), 0);
        // Aged, it keeps its turn as it progresses and runs whole passes.
        queue[0].remaining_tokens = 4904;
        let work =
            prefill(next(&policy, WorkQueues { prefilling: &queue, ..WorkQueues::default() }));
        assert!(work.request == 0 && !work.peer_waiting && work.max_tokens.is_none());
        // A prompt one unit finishes still goes first, and two aged prompts
        // go in arrival order, not by length.
        queue.push(PrefillingRequest { remaining_tokens: 300, arrival: 3, ..Default::default() });
        assert_eq!(policy.next_prefill(&queue), 2);
        queue.pop();
        queue.push(PrefillingRequest {
            remaining_tokens: 600,
            waited_tokens: 1200,
            arrival: 0,
            ..Default::default()
        });
        assert_eq!(policy.next_prefill(&queue), 2);
    }

    #[test]
    fn rounds_between_groups() {
        let batched = profiled(4096, 4, 2);
        assert_eq!(batched.between_groups(&[]), None);
        let three = [DecodingRequest::default(); 3];
        assert_eq!(
            batched.between_groups(&three),
            Some(DecodeWork { candidates: 2, due_only: false })
        );
        assert_eq!(incremental().between_groups(&three).map(|w| w.candidates), Some(1));
        assert_eq!(
            batched.between_groups(&[DecodingRequest::default()]).map(|w| w.candidates),
            Some(1)
        );
    }

    /// Decode work names at least one candidate and only when the decoders
    /// hold a row it may take: any row, or a due one for `due_only`. The
    /// scheduler's grouped decode unit relies on it to always find a row,
    /// over every queue shape up to three decoders and two prompts and
    /// every flag.
    #[test]
    fn decode_work_always_has_an_eligible_row() {
        let whole = Policy::new(PolicyOptions {
            profile: TextSchedulingProfile {
                pass_tokens: 4096,
                max_layer_groups: 8,
                max_yield_decode_width: 4,
            },
            ..PolicyOptions::default()
        })
        .unwrap();
        let policies = [incremental(), profiled(4096, 4, 2), whole];
        let short = PrefillingRequest { remaining_tokens: 1, ..Default::default() };
        let long = PrefillingRequest { remaining_tokens: 100_000, ..Default::default() };
        let prompts = [vec![], vec![short], vec![long], vec![long, short]];
        let kinds = [(false, false), (false, true), (true, false), (true, true)];
        let check = |work: DecodeWork, decoding: &[DecodingRequest], what: &str| {
            assert!(work.candidates >= 1, "{what}: decode work without candidates");
            assert!(
                decoding.iter().any(|row| !work.due_only || row.due),
                "{what}: decode work without an eligible row in {decoding:?}"
            );
        };
        for policy in &policies {
            for prefilling in &prompts {
                for count in 0..=3u32 {
                    for code in 0..4usize.pow(count) {
                        let decoding: Vec<DecodingRequest> = (0..count)
                            .map(|i| {
                                let (due, started) = kinds[code / 4usize.pow(i) % 4];
                                DecodingRequest { due, started }
                            })
                            .collect();
                        if let Some(work) = policy.between_groups(&decoding) {
                            check(work, &decoding, "between groups");
                        }
                        for flags in 0..16 {
                            let queues = WorkQueues {
                                prefilling,
                                decoding: &decoding,
                                capturing: flags & 1 != 0,
                                forming_batch: flags & 2 != 0,
                                after_decode: flags & 4 != 0,
                                admission_open: flags & 8 != 0,
                            };
                            if let Some(Work::Decode(work)) = next(policy, queues) {
                                check(work, &decoding, "next");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_profiles() {
        // Every runner declares a profile; the default one is empty.
        let error =
            Policy::new(PolicyOptions { incremental_prefill: true, ..PolicyOptions::default() })
                .unwrap_err();
        assert!(error.message().contains("scheduling profile"), "{error:?}");
        let valid = TextSchedulingProfile {
            pass_tokens: 4096,
            max_layer_groups: 4,
            max_yield_decode_width: 1,
        };
        // One that cannot resume a prompt mid-way may declare any valid
        // profile.
        assert!(Policy::new(PolicyOptions { profile: valid, ..PolicyOptions::default() }).is_ok());
        for profile in [
            TextSchedulingProfile { pass_tokens: 0, ..valid },
            TextSchedulingProfile { max_layer_groups: 0, ..valid },
            TextSchedulingProfile { max_yield_decode_width: 0, ..valid },
        ] {
            assert!(
                Policy::new(PolicyOptions {
                    profile,
                    incremental_prefill: true,
                    ..PolicyOptions::default()
                })
                .is_err()
            );
        }
    }
}
