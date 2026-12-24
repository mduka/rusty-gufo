#!/usr/bin/env bash
# The A/B runs of the performance comparison against Gufo: the Rust build
# against a C++ build of the Gufo reference release, per workload of the
# results table, with ab.py's default gates (request and stage times within
# 1% with a warning above 0.5%, a server's concurrent levels within 3% by the
# median with a warning above 1.5%, load within 10% by the median with a
# warning above 5%, peak memory within 1% and at most 256 MiB with a warning
# when measurably above). Serve workloads also report the memory a server keeps
# after 40 s without requests, once per run (not gated).
#
#   A=<C++ gufo> [B=target/release/gufo] [OUT=target/ab/upstream] \
#     [RESUME=$OUT/candidate-<B's SHA-256>-<time>] \
#     tools/bench/ab-upstream.sh [NAME...]        (no names: every workload)
#
# A workload runs as whole runs of one binary (`ab.py record`: a warmup round,
# then the workload's rounds, one process each), the first time in AABB
# order: A twice, then B twice, so each side has a first run and a second that
# may profit from the page cache. A's runs are the baseline, kept in
# $OUT/baseline-<A's SHA-256>/<name>-<SHA-256 of rounds, repeat and workload
# arguments> and reused while A and the workload stay the same: later
# candidates record only BB. `ab.py judge` judges B's runs against A's. When
# the two runs of a side spread more than a metric's warning level, or B's
# verdict warns or fails, a third run of that side follows, and with B3 an A3
# (kept in the baseline), so both sides choose from three; of three runs each
# metric counts the better two. Every invocation keeps its B runs and
# verdicts (judge-<n>.json and .log) in a new
# $OUT/candidate-<B's SHA-256>-<time>/<name>. RESUME names such a directory of
# the same B instead: its stored runs count, and only the runs the judge asks
# for beyond them are recorded.
#
# The APU runs at its power limit, so a hotter GPU clocks lower and a run
# that follows another one is slower. The first and the third run of each
# side therefore wait until the GPU has cooled to COOL °C (default 50, 0: no
# wait; at most COOL_TIMEOUT seconds, default 300), and the second follows
# the first directly on both sides: pAA(pA) pBB(pB). Each run records the
# temperature it started at.
#
# The candidate's `serve llm` servers also get CANDIDATE_SERVE_ARGS (default
# `--cache-ram-warm-bytes 2147483648`, Gufo's fixed cache backing; empty:
# rusty-gufo's default of 512 MiB), which the baseline's key leaves out.
# serve-q4-ar-prefix-disk's servers keep their disk caches in new directories
# under $OUT/cache-disk, each removed when its server stops (up to the
# default --cache-disk-bytes, 8 GiB, while it runs).
#
# Models come from the environment; a workload whose model is unset is
# skipped:
#   GUFO_QWEN27B_MODEL (UD-Q4_K_XL), GUFO_QWEN27B_Q8_MODEL (UD-Q8_K_XL),
#   GUFO_QWEN27B_DFLASH (the DFlash2 draft)
#   GUFO_FLASH_NEXT_MODEL, GUFO_FLASH_NEXT_MTP_MODEL, GUFO_FLASH_NEXT_DFLASH_MODEL
#   GUFO_QWEN4_MODEL (the first shard; its own MTP head), GUFO_QWEN4_DFLASH_MODEL
#   GUFO_DEEPSEEK_V4_FLASH_MODEL, GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL
#   GUFO_INKLING2_MODEL, GUFO_INKLING2_DFLASH_MODEL
#   GUFO_NEMOCHONK_NANO_MODEL (the first shard), GUFO_NEMOCHONK_NANO_MTP_MODEL
#   GUFO_QWEN3_ASR_MODEL, GUFO_QWEN3_ASR_AUDIO (an English recording, WAV)
#   GUFO_QWEN3_TTS_CUSTOMVOICE, GUFO_QWEN3_TTS_VOICEDESIGN (checkpoint dirs)
#   GUFO_QWEN_IMAGE_MODEL, GUFO_EMBEDDING_GEMMA2_MODEL (checkpoint dirs)
# Run with nothing else on the GPU.
set -u
cd "$(dirname "$0")/../.."
A=${A:?set A to the C++ reference binary (docs/development/PARITY.md, "The C++ reference")}
B=${B:-target/release/gufo}
OUT=${OUT:-target/ab/upstream}
digest() { # file: the first 12 hex digits of its SHA-256
  local sum
  sum=$(sha256sum "$1") || return
  echo "${sum:0:12}"
}
A_SHA=$(digest "$A") && B_SHA=$(digest "$B") || exit 2
if [ -n "${RESUME:-}" ]; then
  CANDIDATE=${RESUME%/}
  case $(basename "$CANDIDATE") in
    candidate-"$B_SHA"-*) [ -d "$CANDIDATE" ] || exit 2 ;;
    *) echo "RESUME names no candidate directory of $B" >&2 && exit 2 ;;
  esac
else
  CANDIDATE=$OUT/candidate-$B_SHA-$(date +%Y%m%dT%H%M%S)
  mkdir -p "$OUT" && mkdir "$CANDIDATE" || exit 2
fi
SELECTED=("$@")
failed=0

COOL=${COOL:-50} COOL_TIMEOUT=${COOL_TIMEOUT:-300}
# rusty-gufo commits 512 MiB of RAM-cache backing before readiness by default
# (--cache-ram-warm-bytes), Gufo a fixed 2 GiB: the candidate's text
# servers get Gufo's value, so both sides start with the same backing.
# Empty measures rusty-gufo's default. Outside the baseline's key.
CANDIDATE_SERVE_ARGS=${CANDIDATE_SERVE_ARGS-"--cache-ram-warm-bytes 2147483648"}
record() { # run --baseline|--candidate binary rounds repeat workload args...
  local run=$1 cool=()
  case $(basename "$run") in
    A1 | A3 | A4 | B1 | B3 | B4) [ "$COOL" = 0 ] || cool=(--cool-to "$COOL" --cool-timeout "$COOL_TIMEOUT") ;;
  esac
  echo "   $(basename "$run") $(date +%T)"
  python3 tools/bench/ab.py record "$2" "$3" "${cool[@]}" --rounds "$4" --repeat "$5" \
    --output "$run.json" "${@:6}" >"$run.log" 2>&1
}

finish() { # name status log
  [ "$2" -eq 0 ] || failed=1
  echo "$1 exit=$2 $(date +%T)" | tee -a "$CANDIDATE/status.log"
  tail -n 40 "$3"
}

ab() { # name rounds repeat VARIABLE... -- workload args...
  local name=$1 rounds=$2 repeat=$3 missing=()
  shift 3
  while [ "$1" != "--" ]; do
    [ -n "${!1:-}" ] || missing+=("$1")
    shift
  done
  shift
  if [ ${#SELECTED[@]} -ne 0 ] && [[ " ${SELECTED[*]} " != *" $name "* ]]; then
    return
  fi
  if [ ${#missing[@]} -ne 0 ]; then
    echo "== $name skipped: ${missing[*]} unset"
    return
  fi
  echo "== $name $(date +%T)"
  local extra=()
  # hipBLASLt timing picks the embedding GEMMs per load on both sides, so
  # its outputs repeat within a side only (the workload checks that).
  case $name in embedding) extra=(--allow-output-mismatch) ;; esac
  local base dir status i last baseline=() runs=() own=()
  if [ "$1" = serve ] && [ -n "$CANDIDATE_SERVE_ARGS" ]; then
    own=(--candidate-server-args "$CANDIDATE_SERVE_ARGS")
  fi
  # ab.py's run schema is part of the key: runs of another schema measured
  # differently and are recorded again.
  base=$OUT/baseline-$A_SHA/$name-$(printf '%s\0' gufo.ab.run.v2 "$rounds" "$repeat" "$@" | sha256sum | cut -c1-12)
  dir=$CANDIDATE/$name
  mkdir -p "$base" "$dir"
  for i in 1 2; do
    if [ -f "$base/A$i.json" ]; then
      echo "   A$i stored in $base"
    elif ! record "$base/A$i" --baseline "$A" "$rounds" "$repeat" "$@"; then
      finish "$name" 2 "$base/A$i.log"
      return
    fi
    baseline+=(--baseline-run "$base/A$i.json")
  done
  if [ -f "$base/A3.json" ]; then
    echo "   A3 stored in $base"
  else
    # ab.py judge exits 3 when the two baseline runs differ.
    python3 tools/bench/ab.py judge "${extra[@]}" "${baseline[@]}" >"$base/check.log" 2>&1
    status=$?
    if [ $status -eq 3 ]; then
      echo "   A1 and A2 differ"
      if ! record "$base/A3" --baseline "$A" "$rounds" "$repeat" "$@"; then
        finish "$name" 2 "$base/A3.log"
        return
      fi
    elif [ $status -ne 0 ]; then
      finish "$name" $status "$base/check.log"
      return
    fi
  fi
  for i in 3 4; do
    [ ! -f "$base/A$i.json" ] || baseline+=(--baseline-run "$base/A$i.json")
  done
  for i in 1 2; do
    if [ -f "$dir/B$i.json" ]; then
      echo "   B$i stored in $dir"
    elif ! record "$dir/B$i" --candidate "$B" "$rounds" "$repeat" "$@" "${own[@]}"; then
      finish "$name" 2 "$dir/B$i.log"
      return
    fi
    runs+=(--candidate-run "$dir/B$i.json")
  done
  for i in 3 4; do
    [ ! -f "$dir/B$i.json" ] || runs+=(--candidate-run "$dir/B$i.json")
  done
  local next count
  count=$(find "$dir" -maxdepth 1 -name 'judge-*.json' | wc -l)
  while :; do
    count=$((count + 1))
    last=$dir/judge-$count
    python3 tools/bench/ab.py judge "${extra[@]}" "${baseline[@]}" "${runs[@]}" \
      --output "$last.json" >"$last.log" 2>&1
    status=$?
    # 3: another run of the side `next_run` names: B3 when B1 and B2 differ
    # or the verdict warns or fails, A3 beside B3 so both sides choose from
    # three, a fourth when a side's two better runs still differ by more than
    # a FAIL threshold.
    [ $status -eq 3 ] || break
    next=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["next_run"] or "")' "$last.json")
    if [ "$next" = B ]; then
      i=$((${#runs[@]} / 2 + 1))
      [ ! -f "$dir/B$i.json" ] && [ $i -le 4 ] || break
      echo "   B$i"
      if ! record "$dir/B$i" --candidate "$B" "$rounds" "$repeat" "$@" "${own[@]}"; then
        finish "$name" 2 "$dir/B$i.log"
        return
      fi
      runs+=(--candidate-run "$dir/B$i.json")
    elif [ "$next" = A ]; then
      i=$((${#baseline[@]} / 2 + 1))
      [ ! -f "$base/A$i.json" ] && [ $i -le 4 ] || break
      echo "   A$i"
      if ! record "$base/A$i" --baseline "$A" "$rounds" "$repeat" "$@"; then
        finish "$name" 2 "$base/A$i.log"
        return
      fi
      baseline+=(--baseline-run "$base/A$i.json")
    else
      break
    fi
  done
  finish "$name" $status "$last.log"
}

Q4=${GUFO_QWEN27B_MODEL:-} Q8=${GUFO_QWEN27B_Q8_MODEL:-} DF=${GUFO_QWEN27B_DFLASH:-}
FN=${GUFO_FLASH_NEXT_MODEL:-} MTP=${GUFO_FLASH_NEXT_MTP_MODEL:-}
FND=${GUFO_FLASH_NEXT_DFLASH_MODEL:-} QW4=${GUFO_QWEN4_MODEL:-}
QW4D=${GUFO_QWEN4_DFLASH_MODEL:-}
DS=${GUFO_DEEPSEEK_V4_FLASH_MODEL:-} DSP=${GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL:-}
IK=${GUFO_INKLING2_MODEL:-} IKD=${GUFO_INKLING2_DFLASH_MODEL:-}
NC=${GUFO_NEMOCHONK_NANO_MODEL:-} NCM=${GUFO_NEMOCHONK_NANO_MTP_MODEL:-}

# Text: prompt processing and generation, autoregressive and speculative.
ab q27-q4-ar 8 3 GUFO_QWEN27B_MODEL -- \
  text --model "$Q4" --prompt-tokens 512 --gen-tokens 128
ab q27-q4-dflash2 8 3 GUFO_QWEN27B_MODEL GUFO_QWEN27B_DFLASH -- \
  text --model "$Q4" --dflash-model "$DF" --prompt-tokens 512 --gen-tokens 128
ab q27-q8-ar 6 3 GUFO_QWEN27B_Q8_MODEL -- \
  text --model "$Q8" --prompt-tokens 512 --gen-tokens 128
ab q27-q8-dflash2 6 3 GUFO_QWEN27B_Q8_MODEL GUFO_QWEN27B_DFLASH -- \
  text --model "$Q8" --dflash-model "$DF" --prompt-tokens 512 --gen-tokens 128
ab q27-q4-ar-d32k 6 2 GUFO_QWEN27B_MODEL -- \
  text --model "$Q4" --prompt-tokens 512 --gen-tokens 64 --depth 32768
ab fn-ar 8 3 GUFO_FLASH_NEXT_MODEL -- \
  text --model "$FN" --prompt-tokens 512 --gen-tokens 128
ab fn-mtp 8 3 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_MTP_MODEL -- \
  text --model "$FN" --mtp-model "$MTP" --prompt-tokens 512 --gen-tokens 128
ab fn-ar-d32k 6 2 GUFO_FLASH_NEXT_MODEL -- \
  text --model "$FN" --prompt-tokens 512 --gen-tokens 64 --depth 32768
ab fn-dflash2 8 3 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_DFLASH_MODEL -- \
  text --model "$FN" --dflash-model "$FND" --prompt-tokens 512 --gen-tokens 128
# Qwen4's MTP head is in its weights: the first shard is the MTP model.
ab q4-ar 8 3 GUFO_QWEN4_MODEL -- \
  text --model "$QW4" --prompt-tokens 512 --gen-tokens 128
ab q4-mtp 8 3 GUFO_QWEN4_MODEL -- \
  text --model "$QW4" --mtp-model "$QW4" --prompt-tokens 512 --gen-tokens 128
# Qwen4 with its DFlash2 drafter, whose rows and logits Gufo #1928 and #1954 change.
ab q4-dflash2 8 3 GUFO_QWEN4_MODEL GUFO_QWEN4_DFLASH_MODEL -- \
  text --model "$QW4" --dflash-model "$QW4D" --prompt-tokens 512 --gen-tokens 128
# Past 16,384 indexer blocks (65,536 tokens at ratio 4) every pass of the pp
# row selects its blocks without the score matrix (Gufo #2250); the bench
# sizes the context to 66,049 tokens. An invocation prefills the depth five
# times (an untimed pp pass, two timed, two before tg), about 100 s, so it
# runs fewer rounds than the d32k rows.
ab q4-ar-d64k 4 2 GUFO_QWEN4_MODEL -- \
  text --model "$QW4" --prompt-tokens 512 --gen-tokens 64 --depth 65536
ab ds-ar 6 3 GUFO_DEEPSEEK_V4_FLASH_MODEL -- \
  text --model "$DS" --prompt-tokens 512 --gen-tokens 128
ab ds-dspark 6 3 GUFO_DEEPSEEK_V4_FLASH_MODEL GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL -- \
  text --model "$DS" --dspark-model "$DSP" --prompt-tokens 512 --gen-tokens 128
# Serving: the HTTP path with its scheduler, sampling and concurrency.
ab serve-q27-dflash2 6 1 GUFO_QWEN27B_MODEL GUFO_QWEN27B_DFLASH -- \
  serve --model "$Q4" --name dflash2 \
  --server-args "--speculative dflash2 --dflash-model $DF" --concurrency 1,4
ab serve-fn-mtp 6 1 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_MTP_MODEL -- \
  serve --model "$FN" --name mtp \
  --server-args "--speculative mtp --mtp-model $MTP" --concurrency 1,4
ab serve-ds-dspark 4 1 GUFO_DEEPSEEK_V4_FLASH_MODEL GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL -- \
  serve --model "$DS" --name dspark \
  --server-args "--speculative dspark --dspark-model $DSP" --concurrency 1,4
# Inkling 2 Mini has no bench driver of its own (Gufo's RunRunnerBench prints
# no token traces): it is compared through the server, AR and DFlash2.
ab serve-inkling-ar 6 1 GUFO_INKLING2_MODEL -- \
  serve --model "$IK" --name ar --concurrency 1,4
ab serve-inkling-dflash2 6 1 GUFO_INKLING2_MODEL GUFO_INKLING2_DFLASH_MODEL -- \
  serve --model "$IK" --name dflash2 \
  --server-args "--speculative dflash2 --dflash-model $IKD" --concurrency 1,4
# So is NemoChonk Nano, whose provider has no bench driver either.
ab serve-nemochonk-ar 6 1 GUFO_NEMOCHONK_NANO_MODEL -- \
  serve --model "$NC" --name ar --concurrency 1,4
ab serve-nemochonk-mtp 6 1 GUFO_NEMOCHONK_NANO_MODEL GUFO_NEMOCHONK_NANO_MTP_MODEL -- \
  serve --model "$NC" --name mtp \
  --server-args "--speculative mtp --mtp-model $NCM" --concurrency 1,4
# Sampled without top-k: verification takes a target distribution over the
# whole vocabulary per drafted token, on the host for Flash-Next and DeepSeek.
ab serve-q27-dflash2-t08 6 1 GUFO_QWEN27B_MODEL GUFO_QWEN27B_DFLASH -- \
  serve --model "$Q4" --name dflash2-t08 --temperature 0.8 \
  --server-args "--speculative dflash2 --dflash-model $DF --seed 42" --concurrency 1,4
ab serve-fn-mtp-t08 6 1 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_MTP_MODEL -- \
  serve --model "$FN" --name mtp-t08 --temperature 0.8 \
  --server-args "--speculative mtp --mtp-model $MTP --seed 42" --concurrency 1,4
ab serve-q4-mtp-t08 6 1 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-t08 --temperature 0.8 \
  --server-args "--speculative mtp --seed 42" --concurrency 1,4
ab serve-ds-dspark-t08 4 1 GUFO_DEEPSEEK_V4_FLASH_MODEL GUFO_DEEPSEEK_V4_FLASH_DSPARK_MODEL -- \
  serve --model "$DS" --name dspark-t08 --temperature 0.8 \
  --server-args "--speculative dspark --dspark-model $DSP --seed 42" --concurrency 1,4
ab serve-nemochonk-mtp-t08 6 1 GUFO_NEMOCHONK_NANO_MODEL GUFO_NEMOCHONK_NANO_MTP_MODEL -- \
  serve --model "$NC" --name mtp-t08 --temperature 0.8 \
  --server-args "--speculative mtp --mtp-model $NCM --seed 42" --concurrency 1,4
# Constrained: a greedy routing reply under a JSON schema whose keys and
# enum strings the grammar forces, drafted after the drafter's tokens (Gufo
# #1780) and, without a drafter, verified up to 8 per pass while the
# request decodes alone (#1855). Short replies: three per level and run.
ROUTE='Route this help desk ticket. Ticket: "Hello, my March invoice was charged twice to my '\
'credit card. Please refund the duplicate payment before Friday, my account is almost empty. '\
'I wrote twice last week and nobody answered."'
ROUTE_REQUEST='{"reasoning_effort": "none", "response_format": {"type": "json_schema",
  "json_schema": {"name": "ticket_route", "strict": true, "schema": {"type": "object",
  "additionalProperties": false, "required": ["ticket_category", "priority_level",
  "assigned_department", "customer_sentiment", "requires_human_review",
  "estimated_resolution_hours", "short_summary"], "properties": {
  "ticket_category": {"type": "string", "enum": ["billing_and_payments", "technical_support",
  "account_management", "shipping_and_delivery"]},
  "priority_level": {"type": "string", "enum": ["low", "normal", "urgent"]},
  "assigned_department": {"type": "string", "enum": ["finance_operations", "customer_success",
  "engineering_on_call"]},
  "customer_sentiment": {"type": "string", "enum": ["positive", "neutral", "frustrated"]},
  "requires_human_review": {"type": "boolean"},
  "estimated_resolution_hours": {"type": "integer"},
  "short_summary": {"type": "string"}}}}}}'
ab serve-q4-ar-json 6 3 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name ar-json --prompt "$ROUTE" --prompt-repeat 1 \
  --request "$ROUTE_REQUEST" --concurrency 1,4
ab serve-q4-mtp-json 6 3 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-json --prompt "$ROUTE" --prompt-repeat 1 \
  --request "$ROUTE_REQUEST" --server-args "--speculative mtp" --concurrency 1,4
ab serve-fn-mtp-json 6 3 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_MTP_MODEL -- \
  serve --model "$FN" --name mtp-json --prompt "$ROUTE" --prompt-repeat 1 \
  --request "$ROUTE_REQUEST" --server-args "--speculative mtp --mtp-model $MTP" --concurrency 1,4
ab serve-q27-dflash2-json 6 3 GUFO_QWEN27B_MODEL GUFO_QWEN27B_DFLASH -- \
  serve --model "$Q4" --name dflash2-json --prompt "$ROUTE" --prompt-repeat 1 \
  --request "$ROUTE_REQUEST" --server-args "--speculative dflash2 --dflash-model $DF" --concurrency 1,4
# Qwen4's MTP draft table takes a script's tokens once the request holds a
# letter of it (Gufo #1872): replies in Thai, and in Thai, Russian and
# Czech, greedy and seeded, alone and eight at once as Gufo measured.
THAI='เขียนเรียงความสั้น ๆ เป็นภาษาไทยเกี่ยวกับประวัติของกรุงเทพมหานคร '\
'ตั้งแต่การสร้างเมืองริมแม่น้ำเจ้าพระยาจนถึงปัจจุบัน กล่าวถึงวัดสำคัญ ตลาดน้ำ อาหารริมทาง '\
'และชีวิตประจำวันของผู้คน ตอบเป็นภาษาไทยเท่านั้น'
SCRIPTS='เขียนสามย่อหน้าสั้น ๆ เกี่ยวกับแม่น้ำ: ย่อหน้าแรกเป็นภาษาไทยเกี่ยวกับแม่น้ำเจ้าพระยา '\
'Затем напиши абзац на русском языке о Волге. Nakonec napiš odstavec v češtině o řece Vltavě '\
'a Karlově mostě.'
ab serve-q4-mtp-thai 6 1 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-thai --prompt "$THAI" --prompt-repeat 1 --max-tokens 256 \
  --request '{"reasoning_effort": "none"}' --server-args "--speculative mtp" --concurrency 1,8
ab serve-q4-mtp-scripts 6 1 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-scripts --prompt "$SCRIPTS" --prompt-repeat 1 --max-tokens 256 \
  --request '{"reasoning_effort": "none"}' --server-args "--speculative mtp" --concurrency 1,8
ab serve-q4-mtp-scripts-t08 6 1 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-scripts-t08 --prompt "$SCRIPTS" --prompt-repeat 1 --max-tokens 256 \
  --request '{"reasoning_effort": "none"}' --temperature 0.8 \
  --server-args "--speculative mtp --seed 42" --concurrency 1,8
# Greedy MTP replies that copy a file shown with `cat -n` line numbers: the
# drafts copy the prompt's lines without their numbers (Gufo #2140), and a
# request decoding alone verifies them in passes of up to 64 rows (#1459).
number_lines() { # text: each line behind its number, as `cat -n` prints it
  local n=0 line
  while IFS= read -r line; do
    n=$((n + 1))
    printf '%6d\t%s\n' "$n" "$line"
  done <<<"$1"
}
RECORDS_PY='import csv
import io
from dataclasses import dataclass, field


@dataclass
class Record:
    name: str
    city: str
    amount: float
    tags: list = field(default_factory=list)


def parse_records(text, delimiter=","):
    """Parse CSV text into records, skipping blank and comment lines."""
    rows = []
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    for index, row in enumerate(reader):
        if not row or row[0].startswith("#"):
            continue
        if len(row) < 3:
            raise ValueError(f"line {index + 1}: expected 3 fields, got {len(row)}")
        name, city, amount = (value.strip() for value in row[:3])
        try:
            total = float(amount)
        except ValueError as error:
            raise ValueError(f"line {index + 1}: bad amount {amount!r}") from error
        tags = [tag.strip().lower() for tag in row[3:] if tag.strip()]
        rows.append(Record(name=name, city=city, amount=total, tags=tags))
    return rows


def total_by_city(records):
    """Sum the amounts per city, largest first."""
    totals = {}
    for record in records:
        totals[record.city] = totals.get(record.city, 0.0) + record.amount
    return dict(sorted(totals.items(), key=lambda item: (-item[1], item[0])))


def tagged(records, tag):
    """The records that carry a tag, in their original order."""
    wanted = tag.strip().lower()
    return [record for record in records if wanted in record.tags]


def write_summary(records, stream):
    """Write one line per city and a final total line."""
    totals = total_by_city(records)
    width = max((len(city) for city in totals), default=4)
    for city, amount in totals.items():
        stream.write(f"{city:<{width}}  {amount:>12.2f}\n")
    label = "total"
    stream.write(f"{label:<{width}}  {sum(totals.values()):>12.2f}\n")
    return len(totals)'
LINES="Output of \`cat -n records.py\`:
$(number_lines "$RECORDS_PY")

Copy the file exactly as it is, without the line numbers, in one \`\`\`python code block. \
Change nothing and add nothing else."
ab serve-q4-mtp-lines 6 3 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name mtp-lines --prompt "$LINES" --prompt-repeat 1 --max-tokens 512 \
  --request '{"reasoning_effort": "none"}' --server-args "--speculative mtp" --concurrency 1,4
ab serve-fn-mtp-lines 6 3 GUFO_FLASH_NEXT_MODEL GUFO_FLASH_NEXT_MTP_MODEL -- \
  serve --model "$FN" --name mtp-lines --prompt "$LINES" --prompt-repeat 1 --max-tokens 512 \
  --request '{"reasoning_effort": "none"}' --server-args "--speculative mtp --mtp-model $MTP" --concurrency 1,4
# Prompts of about 8,200, 1,550, 400 and 60 tokens arrive together and
# prefill shortest first (Gufo #1861): each one's time to the first token.
ab serve-q4-ar-mixed 6 3 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name ar-mixed --context 16384 --concurrency 1 --mixed 170,32,8,1
# serve-q4-ar-mixed with a disk tier and a shared prefix (Gufo #2238 and the
# time to the first token of back-to-back requests): every conversation opens
# with the same system message of about 4,400 tokens, and each server keeps
# its --cache-disk in a new directory under $OUT/cache-disk, removed when it
# stops. After the warmup request each request restores the message and
# prefills only its own turn, one after the other and in the mixed bursts,
# while the disk tier writes; the restored token counts must be equal.
TEAMS=(billing support accounts shipping) QUEUES=(finance escalation review logistics)
MANUAL="You are the help desk assistant of a parcel company. Answer customers by these policies.
$(for ((n = 1; n <= 80; n++)); do
  printf 'Policy %d: a ticket for the %s team that names record %d gets a first reply within %d hours; after %d '\
'replies without a fix it moves to the %s queue, citing clause %d.%d of the service agreement.\n' \
    "$n" "${TEAMS[n % 4]}" $((1000 + 37 * n)) $((n % 9 + 2)) $((n % 4 + 2)) "${QUEUES[n / 4 % 4]}" \
    $((n % 12 + 1)) $((n % 7 + 1))
done)"
ab serve-q4-ar-prefix-disk 6 3 GUFO_QWEN4_MODEL -- \
  serve --model "$QW4" --name ar-prefix-disk --context 16384 --concurrency 1 --mixed 170,32,8,1 \
  --system "$MANUAL" --cache-disk "$OUT/cache-disk"
# Speech, images and embeddings.
ab asr 8 3 GUFO_QWEN3_ASR_MODEL GUFO_QWEN3_ASR_AUDIO -- \
  asr --model "${GUFO_QWEN3_ASR_MODEL:-}" --audio "${GUFO_QWEN3_ASR_AUDIO:-}"
# Eight identical transcriptions at once decode together through the server
# (Gufo #1812); each must equal the lone one.
ab asr-c8 6 3 GUFO_QWEN3_ASR_MODEL GUFO_QWEN3_ASR_AUDIO -- \
  asr --model "${GUFO_QWEN3_ASR_MODEL:-}" --audio "${GUFO_QWEN3_ASR_AUDIO:-}" --concurrent 8
ab tts-customvoice 6 3 GUFO_QWEN3_TTS_CUSTOMVOICE -- \
  tts --model "${GUFO_QWEN3_TTS_CUSTOMVOICE:-}" --name customvoice
ab tts-voicedesign 6 3 GUFO_QWEN3_TTS_VOICEDESIGN -- \
  tts --model "${GUFO_QWEN3_TTS_VOICEDESIGN:-}" --name voicedesign --voice "" \
  --request '{"instructions":"A calm, warm female voice."}'
# The parity case custom_instruct_streamed, sampled with an instruction: the
# device sampler draws a uniform even for a single candidate (Gufo #1783).
ab tts-customvoice-instruct 6 3 GUFO_QWEN3_TTS_CUSTOMVOICE -- \
  tts --model "${GUFO_QWEN3_TTS_CUSTOMVOICE:-}" --name customvoice-instruct \
  --text "Hello from Gufo. The quick brown fox jumps over the lazy dog." --seed 7 --max-tokens 48 \
  --request '{"instructions": "Speak slowly and calmly.", "top_k": 20, "top_p": 0.85,
  "temperature": 0.7, "subtalker_top_k": 30, "subtalker_top_p": 0.9, "subtalker_temperature": 0.8}'
# Eight streams at once share the GPU frame by frame (Gufo #1808); each must
# equal the lone stream.
ab tts-customvoice-c8 6 3 GUFO_QWEN3_TTS_CUSTOMVOICE -- \
  tts --model "${GUFO_QWEN3_TTS_CUSTOMVOICE:-}" --name customvoice-c8 --concurrent 8
ab image 4 1 GUFO_QWEN_IMAGE_MODEL -- \
  image --model "${GUFO_QWEN_IMAGE_MODEL:-}" --steps 8 --size 1024x1024
ab embedding 8 3 GUFO_EMBEDDING_GEMMA2_MODEL -- \
  embedding --model "${GUFO_EMBEDDING_GEMMA2_MODEL:-}"
exit $failed
