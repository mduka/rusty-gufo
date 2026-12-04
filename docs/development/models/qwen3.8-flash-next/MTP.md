# Qwen3.8 Flash-Next: MTP drafting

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
full row's. Sampled text can differ across builds when proposals change. All-greedy C>1 batches retain their shared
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
context on the next request. Greedy requests can also copy their current answer.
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
