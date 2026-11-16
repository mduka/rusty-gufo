//! The work-unit policy of the text scheduler (`sched::Policy`,
//! `src/sched/policy.{hpp,cpp}`).

use gufo_core::text::{Error, Result, TextSchedulingProfile};

use super::PrefillRate;

/// Prompt tokens one prefill work unit may consume while other requests
/// decode, for runners that have no scheduling profile.
pub const DEFAULT_DECODE_ACTIVE_PREFILL_TOKENS: usize = 512;

/// Longest a decoder should wait for one layer group of a prompt pass, in
/// milliseconds. The group count follows from the measured pass time, up to
/// the profile's maximum and one group per decode-active budget of the
/// pass's tokens.
pub const TARGET_DECODER_WAIT_MS: f64 = 250.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyOptions {
    pub decode_active_tokens: usize,
    /// The runner can stop a prompt between passes and resume it.
    pub incremental_prefill: bool,
    /// Requires incremental prefill. `None` keeps decode-active passes
    /// bounded by `decode_active_tokens`.
    pub profile: Option<TextSchedulingProfile>,
}

impl Default for PolicyOptions {
    fn default() -> Self {
        Self {
            decode_active_tokens: DEFAULT_DECODE_ACTIVE_PREFILL_TOKENS,
            incremental_prefill: false,
            profile: None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillingRequest {
    pub remaining_tokens: usize,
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
}

impl Default for WorkQueues<'_> {
    fn default() -> Self {
        Self {
            prefilling: &[],
            decoding: &[],
            capturing: false,
            forming_batch: false,
            after_decode: true,
        }
    }
}

/// Prefill one request of `prefilling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWork {
    /// Index of that request in [`WorkQueues::prefilling`]; the front unless
    /// a profiled pass lets a peer that one pass finishes go first.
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
    pub fn new(options: PolicyOptions) -> Result<Self> {
        if options.decode_active_tokens == 0 {
            return Err(Error::invalid(
                "active-decode prefill budget must be at least one token",
            ));
        }
        if let Some(profile) = options.profile {
            if !options.incremental_prefill {
                return Err(Error::invalid(
                    "a scheduling profile requires incremental prefill",
                ));
            }
            if profile.pass_tokens == 0
                || profile.max_layer_groups == 0
                || profile.max_yield_decode_width == 0
            {
                return Err(Error::invalid("invalid text scheduling profile"));
            }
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
        let due = queues.decoding.iter().filter(|r| r.due).count();
        // Give simultaneous new requests one bounded chunk to form their
        // first batch. Once decoding starts, every due decoder runs before
        // more prefill.
        let assemble_initial_batch = queues.forming_batch
            && queues.after_decode
            && queues.prefilling.first().is_some_and(|r| self.short(r))
            && !queues.decoding.iter().any(|r| r.started);
        if !queues.prefilling.is_empty()
            && !queues.decoding.is_empty()
            && (due == 0 || assemble_initial_batch)
        {
            // A profiled runner keeps its efficient pass width and splits
            // the pass by layers instead, so decoders wait for one group,
            // not one pass.
            if let Some(profile) = self.options.profile {
                // Full passes would make a prompt that one pass finishes
                // wait a whole pass of each longer peer per turn (chunks of
                // the legacy budget interleaved them). It goes first, in
                // queue order; a longer prompt waits at most one pass per
                // such peer.
                let request = queues
                    .prefilling
                    .iter()
                    .position(|r| r.remaining_tokens <= profile.pass_tokens)
                    .unwrap_or(0);
                return Some(Work::Prefill(PrefillWork {
                    request,
                    beside_decoders: true,
                    max_tokens: Some(profile.pass_tokens),
                    layer_groups: self
                        .layer_groups(rate, queues.prefilling[request].remaining_tokens),
                    ..PrefillWork::default()
                }));
            }
            return Some(Work::Prefill(PrefillWork {
                beside_decoders: true,
                max_tokens: self
                    .options
                    .incremental_prefill
                    .then_some(self.options.decode_active_tokens),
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
        // decoders. Long prefills alone retain the model's efficient chunk
        // size.
        let peer_waiting =
            queues.capturing || queues.prefilling[1..].iter().any(|peer| self.short(peer));
        Some(Work::Prefill(PrefillWork {
            peer_waiting,
            max_tokens: (self.options.incremental_prefill && peer_waiting)
                .then_some(self.options.decode_active_tokens),
            ..PrefillWork::default()
        }))
    }

    /// One decode step of the round between two layer groups of a pass, from
    /// the decoders that have not stepped in it yet: as many as the profile
    /// batches. The host repeats it until each has stepped once. `None`
    /// without decoders.
    pub fn between_groups(&self, decoding: &[DecodingRequest]) -> Option<DecodeWork> {
        if decoding.is_empty() {
            return None;
        }
        let width = self
            .options
            .profile
            .map_or(1, |profile| profile.max_yield_decode_width);
        Some(DecodeWork {
            candidates: decoding.len().min(width),
            due_only: false,
        })
    }

    /// The layer groups of a profiled pass over `remaining_tokens`
    /// (`LayerGroups`); one without a profile.
    pub fn layer_groups(&self, rate: &PrefillRate, remaining_tokens: usize) -> usize {
        let Some(profile) = self.options.profile else {
            return 1;
        };
        let budget = self.options.decode_active_tokens;
        // A short remainder, such as a cached continuation, is a short pass:
        // each group adds a decode round to its time to first token. One
        // within the legacy budget runs unsplit, as it would without a
        // profile.
        if remaining_tokens <= budget {
            return 1;
        }
        let tokens = remaining_tokens.min(profile.pass_tokens);
        // Until a lone pass has been measured, assume a full pass needs the
        // most groups.
        let groups = match rate.estimate_ms(tokens) {
            Some(pass_ms) => (pass_ms / TARGET_DECODER_WAIT_MS).ceil(),
            None => (profile.max_layer_groups as f64 * tokens as f64 / profile.pass_tokens as f64)
                .ceil(),
        };
        // At most one group per legacy chunk of these tokens, which is how
        // arXiv 2510.08055 (section 4.4) sizes its groups: every group adds a
        // decode round to the prompt's time to first token. A dense model's
        // full pass saves too little over legacy chunks to pay for more
        // rounds; a deep pass still gets groups no longer than a legacy chunk
        // at that depth.
        let legacy_chunks = tokens.div_ceil(budget);
        (groups as usize).clamp(1, profile.max_layer_groups.min(legacy_chunks))
    }

    /// Whether `request` fits one decode-active budget.
    fn short(&self, request: &PrefillingRequest) -> bool {
        request.remaining_tokens <= self.options.decode_active_tokens
    }
}

#[cfg(test)]
mod tests {
    //! `tests/sched/policy_test.cpp`.

    use super::*;

    fn incremental() -> Policy {
        Policy::new(PolicyOptions {
            incremental_prefill: true,
            ..PolicyOptions::default()
        })
        .unwrap()
    }

    fn profiled(pass_tokens: usize, max_layer_groups: usize, width: usize) -> Policy {
        Policy::new(PolicyOptions {
            incremental_prefill: true,
            profile: Some(TextSchedulingProfile {
                pass_tokens,
                max_layer_groups,
                max_yield_decode_width: width,
            }),
            ..PolicyOptions::default()
        })
        .unwrap()
    }

    fn prefilling(remaining: &[usize]) -> Vec<PrefillingRequest> {
        remaining
            .iter()
            .map(|&remaining_tokens| PrefillingRequest { remaining_tokens })
            .collect()
    }

    fn started(count: usize) -> Vec<DecodingRequest> {
        vec![
            DecodingRequest {
                due: false,
                started: true
            };
            count
        ]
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
        WorkQueues {
            prefilling,
            ..queues
        }
    }

    fn next(policy: &Policy, queues: WorkQueues<'_>) -> Option<Work> {
        policy.next(&queues, &PrefillRate::default())
    }

    #[test]
    fn preconditions() {
        assert!(
            Policy::new(PolicyOptions {
                decode_active_tokens: 0,
                ..PolicyOptions::default()
            })
            .is_err()
        );
        assert_eq!(next(&incremental(), WorkQueues::default()), None);
    }

    #[test]
    fn a_lone_prompt_keeps_full_passes() {
        let queue = prefilling(&[9000]);
        let work = prefill(next(
            &incremental(),
            WorkQueues {
                prefilling: &queue,
                ..WorkQueues::default()
            },
        ));
        assert!(!work.beside_decoders && !work.peer_waiting && work.max_tokens.is_none());
    }

    #[test]
    fn waiting_peers_bound_prefill() {
        let policy = incremental();
        // A short prompt behind a long one bounds the long one's unit.
        let short_peer = prefilling(&[9000, 512]);
        let work = prefill(next(
            &policy,
            WorkQueues {
                prefilling: &short_peer,
                ..WorkQueues::default()
            },
        ));
        assert!(work.peer_waiting && work.max_tokens == Some(512));
        // A long peer does not; the front request is not its own peer.
        let long_peer = prefilling(&[100, 513]);
        let work = prefill(next(
            &policy,
            WorkQueues {
                prefilling: &long_peer,
                ..WorkQueues::default()
            },
        ));
        assert!(!work.peer_waiting && work.max_tokens.is_none());
        // A pending capture is a waiting peer.
        let work = prefill(next(
            &policy,
            WorkQueues {
                prefilling: &long_peer,
                capturing: true,
                ..WorkQueues::default()
            },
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
            WorkQueues {
                prefilling: &queue,
                decoding: &decoding,
                ..WorkQueues::default()
            },
        ));
        assert!(work.beside_decoders && !work.peer_waiting && work.max_tokens == Some(512));
        // A due decoder runs before more prefill; only due ones are
        // candidates.
        decoding[1].due = true;
        let work = decode(next(
            &policy,
            WorkQueues {
                prefilling: &queue,
                decoding: &decoding,
                ..WorkQueues::default()
            },
        ));
        assert!(work.due_only && work.candidates == 1);
    }

    #[test]
    fn decoders_without_prefill() {
        let policy = incremental();
        let idle = started(2);
        let work = decode(next(
            &policy,
            WorkQueues {
                decoding: &idle,
                ..WorkQueues::default()
            },
        ));
        assert!(!work.due_only && work.candidates == 2);
        let due = [
            DecodingRequest {
                due: true,
                started: true,
            },
            DecodingRequest {
                due: false,
                started: true,
            },
            DecodingRequest {
                due: true,
                started: false,
            },
        ];
        let work = decode(next(
            &policy,
            WorkQueues {
                decoding: &due,
                ..WorkQueues::default()
            },
        ));
        assert!(work.due_only && work.candidates == 2);
    }

    #[test]
    fn the_first_batch_assembles() {
        // New requests forming a batch get one short chunk before due
        // decoders, but only before any of them has produced a token, right
        // after a decode.
        let policy = incremental();
        let queue = prefilling(&[300]);
        let mut decoding = vec![DecodingRequest {
            due: true,
            started: false,
        }];
        fn forming<'a>(
            queue: &'a [PrefillingRequest],
            decoding: &'a [DecodingRequest],
        ) -> WorkQueues<'a> {
            WorkQueues {
                prefilling: queue,
                decoding,
                forming_batch: true,
                ..WorkQueues::default()
            }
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
        assert!(matches!(
            next(&policy, forming(&queue, &decoding)),
            Some(Work::Decode(_))
        ));
    }

    #[test]
    fn whole_prompt_runners() {
        // A runner that cannot resume a prompt mid-way always gets all of
        // it.
        let whole = Policy::new(PolicyOptions {
            decode_active_tokens: 64,
            ..PolicyOptions::default()
        })
        .unwrap();
        let queue = prefilling(&[9000, 1]);
        let decoding = started(1);
        let work = prefill(next(
            &whole,
            WorkQueues {
                prefilling: &queue,
                decoding: &decoding,
                ..WorkQueues::default()
            },
        ));
        assert!(work.max_tokens.is_none());
        let work = prefill(next(
            &whole,
            WorkQueues {
                prefilling: &queue,
                ..WorkQueues::default()
            },
        ));
        assert!(work.peer_waiting && work.max_tokens.is_none());
    }

    #[test]
    fn a_custom_budget() {
        let policy = Policy::new(PolicyOptions {
            decode_active_tokens: 2048,
            incremental_prefill: true,
            profile: None,
        })
        .unwrap();
        let queue = prefilling(&[9000, 2048]);
        let work = prefill(next(
            &policy,
            WorkQueues {
                prefilling: &queue,
                ..WorkQueues::default()
            },
        ));
        assert_eq!(work.max_tokens, Some(2048));
    }

    #[test]
    fn profiled_passes_split_by_layers() {
        let policy = profiled(4096, 8, 2);
        let queue = prefilling(&[9000]);
        let decoding = started(1);
        let queues = WorkQueues {
            prefilling: &queue,
            decoding: &decoding,
            ..WorkQueues::default()
        };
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
        // 250 ms, but get no more than legacy 512-token chunks would: two.
        let tail = prefilling(&[1000]);
        let tail_queues = with_prefilling(queues, &tail);
        let work = prefill(policy.next(&tail_queues, &measured));
        assert!(work.max_tokens == Some(4096) && work.layer_groups == 2);
        // 1,600 tokens take about 820 ms: four groups, the legacy chunk
        // count.
        let mid = prefilling(&[1600]);
        assert_eq!(groups(with_prefilling(queues, &mid), &measured), 4);
        // A cached continuation's few tokens run unsplit.
        let continuation = prefilling(&[300]);
        assert_eq!(groups(with_prefilling(queues, &continuation), &measured), 1);
        // Up to the legacy 512-token budget, even a slow pass runs unsplit,
        // as it would without a profile: 512 tokens at 2 ms each would be
        // five groups.
        let slow = rate(4096, 8192.0);
        assert_eq!(
            groups(with_prefilling(queues, &prefilling(&[512])), &slow),
            1
        );
        // Past it, a slow pass gets at most one group per legacy chunk: 513
        // tokens take about 1 s, four target waits, but two chunks.
        assert_eq!(
            groups(with_prefilling(queues, &prefilling(&[513])), &slow),
            2
        );
        // A slow full pass (8 s) reaches the profile's maximum.
        assert_eq!(groups(queues, &slow), 8);
        // Uncalibrated, the most groups scale with the remainder:
        // ceil(8 * 1000 / 4096) = 2, and a continuation still runs unsplit.
        assert_eq!(groups(tail_queues, &PrefillRate::default()), 2);
        assert_eq!(
            groups(
                with_prefilling(queues, &continuation),
                &PrefillRate::default()
            ),
            1
        );

        // Alone, or beside a waiting short peer, the profile does not apply.
        let work = prefill(policy.next(
            &WorkQueues {
                prefilling: &queue,
                ..WorkQueues::default()
            },
            &fast,
        ));
        assert!(work.max_tokens.is_none() && work.layer_groups == 1);
        let short_peer = prefilling(&[9000, 100]);
        let work = prefill(policy.next(
            &WorkQueues {
                prefilling: &short_peer,
                ..WorkQueues::default()
            },
            &fast,
        ));
        assert!(work.max_tokens == Some(512) && work.layer_groups == 1);
    }

    #[test]
    fn one_pass_peers_go_first() {
        let policy = profiled(4096, 8, 1);
        let decoding = started(1);
        let measured = rate(4096, 2100.0);
        let next_with = |queue: &[PrefillingRequest], decoding: &[DecodingRequest]| {
            prefill(policy.next(
                &WorkQueues {
                    prefilling: queue,
                    decoding,
                    ..WorkQueues::default()
                },
                &measured,
            ))
        };
        // A 12K prompt ahead of two that one pass finishes: the first of
        // those goes, with groups sized for its own 800 tokens (about
        // 410 ms, two).
        let burst = prefilling(&[12000, 800, 3000]);
        let work = next_with(&burst, &decoding);
        assert!(
            work.request == 1
                && work.beside_decoders
                && work.max_tokens == Some(4096)
                && work.layer_groups == 2
        );
        // Exactly one pass still fits; only longer peers keep queue order.
        assert_eq!(
            next_with(&prefilling(&[9000, 4097, 4096]), &decoding).request,
            2
        );
        assert_eq!(next_with(&prefilling(&[9000, 5000]), &decoding).request, 0);
        // Without decoders, or without a profile, the front runs.
        assert_eq!(next_with(&burst, &[]).request, 0);
        let work = prefill(next(
            &incremental(),
            WorkQueues {
                prefilling: &burst,
                decoding: &decoding,
                ..WorkQueues::default()
            },
        ));
        assert_eq!(work.request, 0);
    }

    #[test]
    fn rounds_between_groups() {
        let batched = profiled(4096, 4, 2);
        assert_eq!(batched.between_groups(&[]), None);
        let three = [DecodingRequest::default(); 3];
        assert_eq!(
            batched.between_groups(&three),
            Some(DecodeWork {
                candidates: 2,
                due_only: false
            })
        );
        assert_eq!(
            incremental().between_groups(&three).map(|w| w.candidates),
            Some(1)
        );
        assert_eq!(
            batched
                .between_groups(&[DecodingRequest::default()])
                .map(|w| w.candidates),
            Some(1)
        );
    }

    #[test]
    fn invalid_profiles() {
        let valid = TextSchedulingProfile {
            pass_tokens: 4096,
            max_layer_groups: 4,
            max_yield_decode_width: 1,
        };
        assert!(
            Policy::new(PolicyOptions {
                profile: Some(valid),
                ..PolicyOptions::default()
            })
            .is_err()
        );
        for profile in [
            TextSchedulingProfile {
                pass_tokens: 0,
                ..valid
            },
            TextSchedulingProfile {
                max_layer_groups: 0,
                ..valid
            },
            TextSchedulingProfile {
                max_yield_decode_width: 0,
                ..valid
            },
        ] {
            assert!(
                Policy::new(PolicyOptions {
                    incremental_prefill: true,
                    profile: Some(profile),
                    ..PolicyOptions::default()
                })
                .is_err()
            );
        }
    }
}
