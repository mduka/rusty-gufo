# Qwen3.8 Flash-Next: MTP and DFlash2 drafting

How MTP decoding on Flash-Next chooses its drafts. The user-facing summary is
in the [model page](../../../models/qwen3.8-flash-next/README.md#load-and-run).

Adaptive MTP is default and proposes 1–7 tokens. Eligible
requests draft over the first 98,304 token IDs plus a 1,024-row table containing
special tokens and other tokens already used by the request. The full head
remains the fallback when the anchor or two of the last 32 committed tokens
fall outside this vocabulary. The 98,304 prefix rows are a Q4_K copy of the
Q8_0 output head (141.6 MiB more device memory), quantized once at load on
the GPU with ggml's reference `quantize_row_q4_K_ref` arithmetic (Gufo #1209;
the kernel is built without fast math or contraction); the table rows and
every target head stay Q8_0. At one to eight rows the copy projects through
the dense Q4_K decode kernel (Gufo #1321), as the C++ engine does; every
width reproduces the routed-expert projection of earlier releases bit for
bit. Its one-row form, compiled apart under fast math, had contracted the
accumulation differently and rounded apart in the last bits until Gufo
#1397 wrote the two FMAs out. A row's draft logits are thus the same alone
and in any batch, so seeded sampled requests replay independently of
scheduling. A greedy draft step of one session reads a two-bit sketch of the
Q4_K rows instead (Gufo #1459, 71.2 MB, built at load): rows whose sketch
logit lies within 10 of the largest get the dense kernel's logit bit for
bit, the others their sketch logit. The argmax is the dense head's, and the
confidence gate sums sketch terms for the tail (upstream: 0.2% of measured
gate decisions differed); sampled drafts keep the dense head.

A greedy chain ends after its first proposal whose head confidence is below
0.85, or 0.75 for a request decoding alone with no planned batch (Gufo #1459,
`policy::greedy_gate`).

Single-session sampling, including the default thinking-on and thinking-off
presets, can use this smaller head with the existing acceptance/length
controller and AR backoff. Greedy requests, including penalties and
constraints, can use it in C1, when decoding alone and in jointly planned
batches; drafts ignore both, and verification applies them over the full
vocabulary. Greedy requests in unplanned multi-request batches retain the full
head.

The existing length controller and AR backoff apply to every request. The
target always verifies with its full vocabulary, including
exact sampled acceptance and residual correction. With a top-k of at most
64, sampled verification rows stay on the device and come down as their 64
best unpenalized tokens plus every penalized one. Under a grammar (Gufo
#1321) a row whose grammar state already has a cached bitmask takes only
allowed tokens into its 64; the drafts before it must obey the grammar. A
row whose candidates cannot prove the masked top-k downloads alone. Either
way the target distribution, acceptance and random draws equal the masked
full row's. Sampled requests verify each block jointly (block verification,
Sun et al., ICLR 2025; Gufo #1550's `VerifyMtpBlock`, `policy::verify_block`):
the kept prefix is the longest one whose acceptance draw succeeds, not the
prefix before the first token-wise rejection, and the correction is drawn
from the matching weighted residual. The output keeps the target
distribution, and the expected kept length is never shorter. Target rows are
evaluated lazily, with the drafts before them accepted on a copy of the
sampler. Sampled text can differ across builds when proposals change. All-greedy C>1 batches retain their shared
planner and may use measured cycle costs. Each request keeps private caches,
rollback and RNG; snapshots preserve the learned acceptance history.
Gufo's [MTP qualification](https://github.com/gufo-org/gufo/blob/v0.34.0/docs/internal/models/qwen3.8-flash-next/QUALITY.md) measures it.

MTP decoding also proposes copies from the context, with one to eight sessions.
The context (committed tokens plus the chain so far) is matched against the
session's own earlier tokens by its last three tokens; when the best of the 16
most recent occurrences matches at least 12 tokens back for greedy requests
or 24 for sampled requests, the tokens that followed it fill the rest of the
chain and drafting stops. Greedy requests can
bypass the neural head when a match supplies at least three copies. Sampled
requests first make a neural proposal, then look for a copy extending it;
a repeated prefix alone can poorly predict new code or field values.
Their copy sources end at the request's starting context. Earlier parts of
the same new answer are not indexed for sampled copying; they become eligible
context on the next request. Greedy requests can also copy their current answer,
and a greedy copy whose source ends where the context does continues past
the committed history along the repetition it matched (the chain and its own
copies, one period of the cycle back; Gufo #1601): within a repeated token or
a short cycle the newest, longest match is one period back, and a copy capped
at the history proposed one period a cycle, too short for the copy-first gate
or a wide copy. Sampled copies stay within their source.
Greedy requests also match the prompt's numbered lines (tool output such as
`cat -n`, `00001| ` or `1→`; runs of at least three consecutively numbered
lines) without their line numbers, decoded and encoded again as plain text,
so an answer rewriting such a file copies across its lines instead of
rejoining the copy 12 tokens into each line (Gufo #2140). The longer match
wins, a copy from these lines ends with their block, and before any neural
draft it only resumes an accepted copy. They are rebuilt from the session's
tokens, so snapshots carry none of them.
The request's first speculative step skips lookup to avoid delaying its first
token and records the start of generated text. Later matches cannot extend
back into the prompt's chat wrapper; a common tool header alone must not
qualify as a long matching answer. Copies
are verified like any draft: greedy text is byte-identical, and sampled
requests treat each copied token as a point-mass proposal under the same
rejection sampling, so outputs keep the target distribution (a seeded sampled
stream differs from one without copies, because random draws are consumed at
different points). Shorter matches
propose nothing; at temperature 1 an ungated 3-token rule displaced accepted
MTP drafts and was slower on every workload measured. A recently accepted
passage can resume after an edit with a five-token match; fewer than half of
the copied tokens being accepted disables that shorter gate, including after
a full match. Copies stop at EOS when the request enables it.

A request decoding alone, with MTP or DFlash2, can verify a copy wider than
its draft chains (Gufo #1459): greedy requests, and sampled ones without a
seed whose rows verify compactly. Copy-only cycles start at the ordinary
eight rows; two whole copies in a row at the current width double it, up to
64 rows, and any rejected copy returns it to eight. The wide pass
(`Executor::forward_wide`) runs the projections, routed experts and head once
over every row with the batched decode route's row-independent arithmetic,
and the recurrent state, attention and PLE as consecutive segments of at most
eight rows, so each row's logits equal those of consecutive ordinary
verifications (`wide_verification.rs`). Every segment past the first keeps
its starting state and rollback rows in buffers of the executor, allocated on
first use and counted with the other lazy scratch; when the configured
sessions leave less device memory, the load narrows the widest pass to what
fits. When more than eight rows are kept, the draft block catches up on all
but the last of them at once (K/V only, as for prompt rows), so snapshots and
batched cycles still hold at most eight hidden rows. Seeded sampled requests
and batched cycles keep the ordinary width, so their proposals and random
draws do not depend on scheduling. `--draft-tokens` below seven narrows the
widest pass to eight times the draft chain's rows, the logit rows the
executor holds.
The index is private to the session and rebuilt after reset or snapshot
restore. Snapshots retain the request boundary and copy-resume cursor.
Lookup cycles and their following catch-up are excluded from the
batch planner's neural cost measurements. The planner measures short neural
chains before probing longer ones after copying. In all-greedy batches mixing
copies with new text, copied suffixes are bounded to half the verifier or the
planner's chosen width, whichever is larger, to limit pauses for other requests.
All-copy batches retain full width; sampled proposal streams are unchanged.
Timings report
`lookup_n` / `lookup_n_accepted`.

## DFlash2

`--speculative dflash2 --dflash-model PATH` loads incoai's
`Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` (`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`
revision `4f5a39be8f0a`; Q4_K and Q6_K matrices only), Gufo #1550's port of
the Inkling 2 Mini drafter, which Gufo #1660 made the qwen4exp engine's
drafter at each drafter's widths (Qwen4-35B-A3B's is RadixArk's):
`src/dflash2.rs` (host, `dflash2.{hpp,cpp}`), `src/dflash2_policy.rs`
(`dflash2_policy.hpp`, with each model's cost table and priors from its
traits) and `rocm/dflash2{.hip,_kernels.hpp}` (verbatim device code at
v0.41.0, launched through `kernels/adapters_dflash2.hip`). MTP and DFlash2
are exclusive.

- **Features.** The drafter reads the completed outputs of target layers 5,
  15, 25, 35 and 45, averaged over the four hyper-connection streams (the
  GGUF's `dflash.target_layers` 6..46; Qwen4's drafter reads the mixed reads
  of layers 20..36 instead, `dflash.target_feature` "hc_mixed", whose
  mixers then keep their F32 rows). Without the key a drafter of Qwen4's
  shape still reads the mixed reads (Unsloth's GGUF of it omits the key)
  and Flash-Next's the stream mean; the load line `gufo.dflash2`
  (`event=dflash2_load`) reports the feature, attention, RoPE base, target
  layers and mask token, and the keys whose defaults applied (Gufo #2110). `executor::Options::dflash2_layers`
  captures them right after each of those layers' attention mixer
  (`DflashCapture`, F16): all rows of a
  decode, verification or batched pass (they replay as graphs, so their rows
  always start the small buffer), and of a prompt pass the 2,048 rows ending
  at its end and at each in-pass checkpoint.
- **Context.** Each committed row (prompt rows, a verification's kept rows,
  ordinary decode rows) is encoded once into a ring of encoded rows and the
  five layers' K/V rings (2,112 rows), in row-invariant passes of up to 64
  rows (Gufo #1754) so a row rounds alike however it arrived; a longer
  injection encodes only the ring's last rows. Rejected rows are never injected, so
  the drafter has no rollback. 62 MiB of device state per session; DFlash2
  sessions keep no MTP state.
- **Proposal.** One block (anchor plus seven mask rows) per session; the
  target head's top 16 per row come from a draft-only Q2_K copy of the Q8_0
  head with exact Q8_0 rescoring. With the draft vocabulary the shortlist
  reads the head's first 98,304 rows and adds the session's table (the
  special tokens and the request's other tokens). Greedy takes the
  selector's argmax path; sampled requests draw each draft from the
  selector's 16 candidates as exact 2^24-unit masses, which block
  verification checks. Under a grammar each position's candidates are cut
  to the admitted ones first (`fit_block`).
- **Width.** The drafter's top-candidate probability at each position,
  through a per-session acceptance calibration, gives each prefix's
  survival; the width maximises expected tokens per cost from a fixed
  table of verification costs (never timings, so seeded sampled requests
  replay). Sampled widths are a stopping rule: a draft's verification
  depends only on what was known before it was drawn. The sessions of a
  batched step share one drafter pass, whose launches round each row as
  its session's own pass when a sampled session takes part (Gufo #1775;
  the draft-vocabulary and whole-head requests then take a pass each);
  greedy sessions choose joint widths, sampled ones their own. Greedy
  sessions with the same adapter selection, history and drafts (identical
  requests arriving together) are planned as one at the first one's
  calibration, each of its drafts taking a row per copy, so the copies keep
  one width whatever their slots learned before (Gufo #2229). A single
  session's pass up to the selector replays a graph its state keeps per
  shape (Gufo #1787).
- **Cache.** DFlash2 sessions use the autoregressive continuation components
  plus the drafter's window (its 64-byte header and the last 2,048 encoded
  rows); the identity's drafter word is 2. An in-pass checkpoint's window is
  written into its checkpoint slot after the pass; a restore rebuilds the
  rings from it before the next proposal. Native session snapshots carry no
  window: the drafter restarts there.
- **Tests.** `dflash2_policy`'s unit tests port `dflash2_policy_test.cpp`,
  `policy`'s block verification test the new part of
  `mtp_sampling_test.cpp`; the launchers' probes run in `tests/extents.rs`.
