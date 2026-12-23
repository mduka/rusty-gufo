#!/usr/bin/env python3
"""Tests for tools/bench/ab.py with fake gufo binaries (no GPU needed)."""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "tools" / "bench"))
import ab  # noqa: E402

# Shared by the fakes: device memory in use, which on the APU is host
# memory as well, plus FAKE_HOST_MEMORY bytes in host memory only.
HOLD = """
def hold(device):
    with open(os.environ["FAKE_GTT"], "w") as f:
        f.write(str(device))
    host = device + int(os.environ.get("FAKE_HOST_MEMORY", "0")) if device else 0
    meminfo = os.environ["FAKE_MEMINFO"]
    with open(meminfo + ".tmp", "w") as f:
        f.write(f"MemTotal: 100000000 kB\\nMemFree: 0 kB\\nMemAvailable: {100000000 - host // 1024} kB\\n")
    os.replace(meminfo + ".tmp", meminfo)
"""

FAKE_GUFO = """#!/usr/bin/env python3
import json, os, sys, time
""" + HOLD + """log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(os.environ["FAKE_SIDE"] + "\\n")
scale = float(os.environ.get("FAKE_SCALE", "1.0"))
# Invocations after the first FAKE_SLOW_AFTER of this binary are 5% slower.
with open(log) as f:
    if f.read().split().count(os.environ["FAKE_SIDE"]) > int(os.environ.get("FAKE_SLOW_AFTER", "1000000")):
        scale *= 1.05
repeat = int(sys.argv[sys.argv.index("--repeat") + 1])
hold(int(os.environ.get("FAKE_MEMORY", "1000000000")))
time.sleep(0.05)
hold(0)
runs = [{"total_ms": 1000.0 * scale + i, "audio_encoder_ms": 30.0, "text_decoder_ms": 900.0 * scale}
        for i in range(repeat)]
report = {
    "language": "English", "text": os.environ.get("FAKE_TEXT", "hello"), "audio_samples": 16000,
    "audio_tokens": 196, "prompt_tokens": 211, "generated_tokens": 3,
    "timings": {"load_ms": 300.0}, "runs": runs,
}
if "FAKE_IDS" in os.environ:
    report["generated_ids"] = json.loads(os.environ["FAKE_IDS"])
print(json.dumps(report))
"""


FAKE_BENCH = """#!/usr/bin/env python3
import os, sys, time
""" + HOLD + """log = os.environ["FAKE_LOG"]
with open(log + ".oom", "a") as f, open("/proc/self/oom_score_adj") as adj:
    f.write(adj.read())
with open(log, "a") as f:
    f.write(os.environ["FAKE_SIDE"] + "\\n")
scale = float(os.environ.get("FAKE_SCALE", "1.0"))
hold(int(os.environ.get("FAKE_MEMORY", "1000000000")))
time.sleep(0.05)
hold(0)
# Side A speaks like Gufo v0.34.0 (load on stderr in ms), B like rusty-gufo.
if os.environ["FAKE_SIDE"] == "A":
    print("Model loaded in 650 ms (success).", file=sys.stderr)
else:
    print("[Model Load]: 0.65 s")
flash = "--mtp-model" in sys.argv
deepseek = "--dspark-model" in sys.argv
if deepseek:
    print("| model | size | backend | test | t/s |")
    print("| --- | --- | --- | --- | --- |")
    print(f"| DeepSeek V4 Flash | 80.80 GiB | ROCm (HIP) |           pp512 |  {900.0 / scale:.2f} ± 1.00 |")
    print(f"| DeepSeek V4 Flash | 80.80 GiB | ROCm (HIP) |           tg128 |  {25.0 / scale:.2f} ± 0.01 |")
elif flash:
    print("| model | size | backend | test | t/s |")
    print("| --- | --- | --- | --- | --- |")
    print(f"| Qwen3.8 Flash Next | 103.69 GiB | ROCm (HIP) |           pp512 |  {1000.0 / scale:.2f} ± 1.00 |")
    print(f"| Qwen3.8 Flash Next | 103.69 GiB | ROCm (HIP) |           tg128 |  {30.0 / scale:.2f} ± 0.01 |")
else:
    print("| model | size | params | backend | test | t/s |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(f"| Qwen | 16.35 GiB | 27.32 B | ROCm (HIP) |           pp512 |  {300.0 / scale:.2f} ± 1.00 |")
    print(f"| Qwen | 16.35 GiB | 27.32 B | ROCm (HIP) |           tg128 |  {11.0 / scale:.2f} ± 0.01 |")
for _ in range(int(sys.argv[sys.argv.index("-r") + 1])):
    if deepseek:
        print("DeepSeek tg C=1 depth=0 request=0 accepted=60 drafted=90 steps=40 skipped=0 output_sha256="
              + os.environ.get("FAKE_TRACE", "ab12"), file=sys.stderr)
    elif flash:
        print("Qwen3.8-Flash-Next tg depth=0 cycles=40 drafted=120 accepted=90"
              " lookup_proposed=6 lookup_accepted=4 output_sha256="
              + os.environ.get("FAKE_TRACE", "ab12") + " text=The quick", file=sys.stderr)
    else:
        print("[QwenBenchTrace]: depth=0 count=128 sha256=" + os.environ.get("FAKE_TRACE", "ab12"), file=sys.stderr)
if "FAKE_MISMATCHES" in os.environ:
    print("graph mismatches: 1", file=sys.stderr)
"""


FAKE_SERVER = """#!/usr/bin/env python3
import hashlib, json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
""" + HOLD + """log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(os.environ["FAKE_SIDE"] + "\\n")
if "FAKE_ARGV" in os.environ:
    with open(os.environ["FAKE_ARGV"], "a") as f:
        f.write(os.environ["FAKE_SIDE"] + " " + " ".join(sys.argv[1:]) + "\\n")
scale = float(os.environ.get("FAKE_SCALE", "1.0"))
port = int(sys.argv[sys.argv.index("--port") + 1])
# A disk cache directory is new: the server creates it, as Gufo's does.
if "--cache-disk" in sys.argv:
    disk = sys.argv[sys.argv.index("--cache-disk") + 1]
    os.mkdir(disk)
    with open(os.path.join(disk, "checkpoint"), "w") as f:
        f.write("written")
time.sleep(0.05)
hold(int(os.environ.get("FAKE_MEMORY", "1000000000")))
# Requests in flight: with FAKE_CROWDED a transcription waits briefly for a
# peer and, sharing the server with one, answers other text.
inflight = 0
changed = threading.Condition()
# System messages seen: a later conversation opening with one restores its
# 30 tokens, unless FAKE_NO_CACHE.
systems = set()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def reply(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path in ("/health", "/ready"):
            self.reply(b"{}")
        else:
            self.reply(json.dumps({"data": [{"id": "fake"}]}).encode())
    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/v1/audio/transcriptions":
            global inflight
            if b'name="file"; filename="a.wav"' not in raw or b"RIFF fake" not in raw:
                self.send_error(400)
                return
            with changed:
                inflight += 1
                changed.notify_all()
                if "FAKE_CROWDED" in os.environ:
                    changed.wait_for(lambda: inflight > 1, timeout=0.3)
                crowded = inflight > 1 and "FAKE_CROWDED" in os.environ
            time.sleep(0.02 * scale)
            with changed:
                inflight -= 1
            text = os.environ.get("FAKE_TEXT", "") + ("crowded" if crowded else "hello")
            self.reply(json.dumps({"text": text}).encode())
            return
        if self.path in ("/v1/images/generations", "/v1/images/edits"):
            time.sleep(0.02 * scale)
            import base64, struct, zlib
            def chunk(kind, data):
                return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
            # A 2x1 RGBA image whose pixels depend on FAKE_TEXT; the filter
            # bytes vary per side, so only the pixels agree.
            pixel = hashlib.sha256(os.environ.get("FAKE_TEXT", "").encode()).digest()[:8]
            filter_kind = 0 if os.environ["FAKE_SIDE"] == "A" else 1
            row = pixel if filter_kind == 0 else pixel[:4] + bytes((pixel[4 + i] - pixel[i]) & 255 for i in range(4))
            png = (b"\\x89PNG\\r\\n\\x1a\\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, 8, 6, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(bytes([filter_kind]) + row)) + chunk(b"IEND", b""))
            print(f"[image] request=x event=generated mode=generate seed=1 size=2x1 references=0 steps=2 "
                  f"prompt_ms={10 * scale} denoise_ms={50 * scale} vae_ms={5 * scale} total_ms={65 * scale} "
                  "resident_weight_mib=1", flush=True)
            self.reply(json.dumps({"created": 1, "data": [{"b64_json": base64.b64encode(png).decode()}]}).encode())
            return
        request = json.loads(raw)
        if self.path == "/v1/audio/speech":
            time.sleep(0.02 * scale)
            audio = (os.environ.get("FAKE_TEXT", "") + request["input"] + request["response_format"]).encode()
            self.reply(audio, "audio/" + request["response_format"])
            return
        if "FAKE_BODIES" in os.environ:
            with open(os.environ["FAKE_BODIES"], "a") as f:
                f.write(json.dumps(request) + "\\n")
        prompt = request["messages"][-1]["content"]
        cached = 0
        if request["messages"][0]["role"] == "system":
            with changed:
                if request["messages"][0]["content"] in systems and "FAKE_NO_CACHE" not in os.environ:
                    cached = 30
                systems.add(request["messages"][0]["content"])
        time.sleep(0.02 * scale)
        text = os.environ.get("FAKE_TEXT", "") + hashlib.sha256(prompt.encode()).hexdigest()[:8]
        usage = {"prompt_tokens": 40, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": cached},
                 "gufo": {"prefill_tokens": 40, "queue_ms": 0.1, "prefill_ms": 5.0 * scale,
                          "decode_ms": 15.0 * scale, "ttft_ms": 5.0 * scale, "mean_inter_token_ms": 2.0,
                          "max_inter_token_ms": 3.0, "requested_logical_concurrency": 1,
                          "physical_execution_width": 1, "execution_plan": "single"}}
        events = [{"choices": [{"delta": {"content": text}}]}, {"choices": [], "usage": usage}]
        body = "".join(f"data: {json.dumps(e)}\\n\\n" for e in events) + "data: [DONE]\\n\\n"
        self.reply(body.encode(), "text/event-stream")

server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
def stop(*_):
    hold(0)
    os._exit(0)
signal.signal(signal.SIGINT, stop)
server.serve_forever()
"""

# The fake servers' requests are real sleeps of milliseconds and their load
# time is Python's start, so on a busy machine (a hosted runner) both vary by
# tens of percent. Runs of equal sides check measuring, comparing and
# recording, with tolerances no such noise reaches; a slower candidate sleeps
# three times as long.
EQUAL_SIDES = ("--tolerance", "10", "--load-tolerance", "10", "--concurrent-tolerance", "10")
# Millisecond requests: scheduling noise exceeds the default 0.5 %.
SLOWER_SIDES = ("--tolerance", "0.2")
SLOWER = "3"


class AbTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = self.dir / "order.log"
        device = self.dir / "sys/class/drm/card0/device"
        device.mkdir(parents=True)
        (device / "mem_info_vram_used").write_text("0")
        self.gtt = device / "mem_info_gtt_used"
        self.gtt.write_text("0")
        self.meminfo = self.dir / "meminfo"
        self.meminfo.write_text("MemTotal: 100000000 kB\nMemFree: 0 kB\nMemAvailable: 100000000 kB\n")
        self.counters = ["--sysfs-root", str(self.dir / "sys"), "--meminfo", str(self.meminfo)]
        self.audio = self.dir / "a.wav"
        self.audio.write_bytes(b"RIFF fake")

    def fake(self, name: str, **env: str) -> Path:
        variables = {"FAKE_SIDE": name, "FAKE_LOG": str(self.log), "FAKE_GTT": str(self.gtt),
                     "FAKE_MEMINFO": str(self.meminfo), **env}
        exports = "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in variables.items())
        path = self.dir / name
        path.write_text(FAKE_GUFO.replace("import json, os, sys, time\n", "import json, os, sys, time\n" + exports))
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def run_ab(self, baseline: Path, candidate: Path, *extra: str) -> tuple[int, dict | None]:
        output = self.dir / "report.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "3",
                "--output", str(output), *self.counters, *extra,
                "asr", "--model", "m", "--audio", str(self.audio)]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def fake_bench(self, name: str, **env: str) -> Path:
        variables = {"FAKE_SIDE": name, "FAKE_LOG": str(self.log), "FAKE_GTT": str(self.gtt),
                     "FAKE_MEMINFO": str(self.meminfo), **env}
        exports = "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in variables.items())
        path = self.dir / f"bench-{name}"
        path.write_text(FAKE_BENCH.replace("import os, sys, time\n", "import os, sys, time\n" + exports))
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def run_text(self, baseline: Path, candidate: Path, *extra: str,
                 model: str = "m.gguf") -> tuple[int, dict | None]:
        output = self.dir / "text.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "2",
                "--output", str(output), *self.counters,
                "text", "--model", model, "--prompt-tokens", "512", "--gen-tokens", "128", *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def fake_server(self, name: str, **env: str) -> Path:
        variables = {"FAKE_SIDE": name, "FAKE_LOG": str(self.log), "FAKE_GTT": str(self.gtt),
                     "FAKE_MEMINFO": str(self.meminfo), **env}
        exports = "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in variables.items())
        path = self.dir / f"server-{name}"
        path.write_text(FAKE_SERVER.replace("import hashlib, json, os, signal, sys, threading, time\n",
                                            "import hashlib, json, os, signal, sys, threading, time\n" + exports))
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
        return path

    def run_serve(self, baseline: Path, candidate: Path,
                  timing: tuple[str, ...] = SLOWER_SIDES, *extra: str) -> tuple[int, dict | None]:
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        output = self.dir / "serve.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "2",
                "--output", str(output), *self.counters, *timing,
                "serve", "--model", "m.gguf", "--concurrency", "1,2", "--port", str(port),
                "--server-args", "--speculative dflash2", "--idle-seconds", "0.05", *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def test_greedy_serving_keeps_its_stored_baselines_and_sampling_does_not_share_them(self) -> None:
        def workload(**fields) -> ab.ServeWorkload:
            return ab.ServeWorkload(name="serve", command=["serve"], samples="", stage_fields=[],
                                    gated_stages=[], **fields)
        before_sampling = {name: value for name, value in dataclasses.asdict(workload()).items()
                           if name not in {"port", "temperature", "candidate_args", "request", "mixed", "paragraph",
                                           "system", "cache_disk"}}
        digest = hashlib.sha256(
            json.dumps(["ServeWorkload", before_sampling], sort_keys=True, default=str).encode()).hexdigest()
        self.assertEqual(ab.workload_digest(workload()), digest)
        self.assertNotEqual(ab.workload_digest(workload(temperature=0.8)), digest)
        # So does serving without request fields, a mixed burst, a system
        # message or a disk cache.
        self.assertNotEqual(ab.workload_digest(workload(request={"reasoning_effort": "none"})), digest)
        self.assertNotEqual(ab.workload_digest(workload(mixed=[2, 1], paragraph="Hello.")), digest)
        self.assertNotEqual(ab.workload_digest(workload(system="Rules.")), digest)
        disk = workload(cache_disk=True)
        self.assertNotEqual(ab.workload_digest(disk), digest)
        # Where the disk caches go does not change the key.
        other = workload(cache_disk=True)
        disk.cache_disk_root, other.cache_disk_root = Path("/a"), Path("/b")
        self.assertEqual(ab.workload_digest(disk), ab.workload_digest(other))
        # The candidate's own arguments leave the baseline's key alone.
        self.assertEqual(ab.workload_digest(workload(candidate_args=["--cache-ram-warm-bytes", "1"])), digest)
        # So does the idle sample.
        idle = workload()
        idle.idle_seconds, idle.idle_round = 40.0, 5
        self.assertEqual(ab.workload_digest(idle), digest)

    def test_idle_memory_is_reported_when_both_sides_have_samples(self) -> None:
        def inv(side: str, idle: int | None) -> ab.Invocation:
            return ab.Invocation(side=side, round=0, request_ms=[1.0], load_ms=1.0, stages={}, identity={},
                                 idle_memory_bytes=idle)
        self.assertIsNone(ab.idle_memory({"A": [inv("A", None)], "B": [inv("B", 5)]}))
        found = ab.idle_memory({"A": [inv("A", None), inv("A", 2 * 2**30)], "B": [inv("B", 2**30)]})
        self.assertEqual((found["A"]["median"], found["B"]["median"], found["B"]["count"]), (2 * 2**30, 2**30, 1))

    def test_candidate_server_args_reach_the_candidate_only(self) -> None:
        argv_log = self.dir / "argv"
        a = self.fake_server("A", FAKE_ARGV=str(argv_log))
        b = self.fake_server("B", FAKE_ARGV=str(argv_log))
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--candidate-server-args",
                                      "--cache-ram-warm-bytes 2147483648")
        self.assertEqual(code, 0)
        lines = argv_log.read_text().splitlines()
        self.assertTrue(lines)
        for line in lines:
            self.assertEqual("--cache-ram-warm-bytes 2147483648" in line, line.startswith("B "), line)
        self.assertEqual(report["procedure"]["candidate_args"], ["--cache-ram-warm-bytes", "2147483648"])
        self.assertNotIn("--cache-ram-warm-bytes", report["workload"]["arguments"])

    def test_serve_judges_latency_and_throughput_per_level(self) -> None:
        code, report = self.run_serve(self.fake_server("A"), self.fake_server("B"), EQUAL_SIDES)
        self.assertEqual(code, 0)
        self.assertEqual(self.log.read_text().split(), ["A", "B"] + ["A", "B", "B", "A", "A", "B", "B", "A"])
        self.assertEqual(report["workload"]["arguments"][:4], ["serve", "llm", "--model", "m.gguf"])
        self.assertIn("--speculative", report["workload"]["arguments"])
        self.assertEqual(sorted(report["verdict"]["stages"]),
                         ["c1_ms_per_output_token", "c2_ms_per_output_token", "client_ttft_ms",
                          "decode_ms_per_token"])
        self.assertEqual(len(report["identity"]["completions"]), 2)
        self.assertAlmostEqual(report["peak_memory_bytes"]["A"]["median"], 1e9, delta=1024)
        # One idle sample per side, in the last round, while the server still runs.
        idle = [(inv["side"], inv["round"]) for inv in report["invocations"] if inv["idle_memory_bytes"] is not None]
        self.assertEqual(sorted(idle), [("A", 3), ("B", 3)])
        self.assertEqual((report["idle_memory_bytes"]["A"]["count"], report["idle_memory_bytes"]["B"]["count"]), (1, 1))
        self.assertAlmostEqual(report["idle_memory_bytes"]["B"]["median"], 1e9, delta=1024)
        code, report = self.run_serve(self.fake_server("A"), self.fake_server("B", FAKE_SCALE=SLOWER))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["stages"]["c2_ms_per_output_token"]["pass"])

    def test_serve_request_fields_and_prompt_reach_every_request(self) -> None:
        bodies = self.dir / "bodies"
        a, b = (self.fake_server(side, FAKE_BODIES=str(bodies)) for side in "AB")
        # Without them, a request carries what it always did.
        code, _ = self.run_serve(a, b, EQUAL_SIDES)
        self.assertEqual(code, 0)
        sent = [json.loads(line) for line in bodies.read_text().splitlines()]
        self.assertEqual({tuple(sorted(body)) for body in sent}, {(
            "cache_prompt", "frequency_penalty", "max_tokens", "messages", "min_keep", "min_p", "model",
            "presence_penalty", "repeat_last_n", "repeat_penalty", "stream", "stream_options", "temperature",
            "top_k", "top_p")})
        self.assertTrue(all(body["messages"][0]["content"].endswith(ab.serving_bench.DEFAULT_PROMPT)
                            for body in sent))
        bodies.unlink()
        schema = {"type": "json_schema", "json_schema": {"name": "pick", "schema": {"type": "object"}}}
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--prompt", "สวัสดี Привет.", "--prompt-repeat", "2",
                                      "--request", json.dumps({"response_format": schema,
                                                               "reasoning_effort": "none"}))
        self.assertEqual(code, 0)
        sent = [json.loads(line) for line in bodies.read_text().splitlines()]
        self.assertTrue(sent)
        for body in sent:
            self.assertEqual((body["response_format"], body["reasoning_effort"]), (schema, "none"))
            self.assertTrue(body["messages"][0]["content"].endswith(". สวัสดี Привет.\n\nสวัสดี Привет."))
        for flag, value in (("--request", "[1]"), ("--request", "{"), ("--mixed", "4"), ("--mixed", "4,0")):
            with self.assertRaises(SystemExit):
                self.run_serve(a, b, EQUAL_SIDES, flag, value)

    def test_a_mixed_burst_gates_each_prompt_length_by_the_median(self) -> None:
        bodies = self.dir / "bodies"
        a, b = (self.fake_server(side, FAKE_BODIES=str(bodies)) for side in "AB")
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--mixed", "3,1,1", "--prompt", "Hi.")
        self.assertEqual(code, 0)
        arguments = report["workload"]["arguments"]
        self.assertEqual(arguments[arguments.index("--sessions") + 1], "3")
        burst = ["c3_prompt3_ttft_ms", "c3_prompt1_ttft_ms", "c3_mixed_ms"]
        self.assertEqual(sorted(report["verdict"]["stages"]),
                         sorted(["c1_ms_per_output_token", "c2_ms_per_output_token", "client_ttft_ms",
                                 "decode_ms_per_token", *burst]))
        for name in burst:
            self.assertEqual(report["verdict"]["stages"][name]["by"], "median", name)
        # Two repetitions of three requests, after the level's own completions.
        self.assertEqual(len(report["identity"]["mixed_completions"]), 6)
        self.assertEqual(len(report["identity"]["completions"]), 2)
        prompts = [json.loads(line)["messages"][0]["content"] for line in bodies.read_text().splitlines()]
        # Request k of the burst repeats the paragraph mixed[k] times, in all
        # ten invocations (a warmup round and four rounds of each side).
        mixed = collections.Counter(prompt.partition(". ")[0].rsplit("-", 1)[1] + ":" + str(prompt.count("Hi."))
                                    for prompt in prompts if prompt.startswith("Benchmark nonce ab-mixed-3-1-"))
        self.assertEqual(mixed, {"0:3": 10, "1:1": 10, "2:1": 10})

    def test_conversations_share_a_system_message_that_every_measured_request_restores(self) -> None:
        bodies = self.dir / "bodies"
        a, b = (self.fake_server(side, FAKE_BODIES=str(bodies)) for side in "AB")
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--system", "Rules.", "--mixed", "2,1", "--prompt", "Hi.")
        self.assertEqual(code, 0)
        sent = [json.loads(line) for line in bodies.read_text().splitlines()]
        self.assertTrue(sent)
        for body in sent:
            # The prompt cache stays on: the server's default.
            self.assertNotIn("cache_prompt", body)
            self.assertEqual(body["messages"][0], {"role": "system", "content": "Rules."})
            self.assertEqual(body["messages"][1]["role"], "user")
            self.assertTrue(body["messages"][1]["content"].startswith("Benchmark nonce ab"))
        # The warmup request of each server stores the message; every
        # measured request restores it, and how much is part of the identity.
        self.assertEqual(report["identity"]["cached_prompt_tokens"], [30, 30])
        self.assertEqual(report["identity"]["mixed_cached_prompt_tokens"], [30] * 4)
        # A server that restores nothing does not measure what the workload
        # claims.
        a, b = (self.fake_server(side, FAKE_NO_CACHE="1") for side in "AB")
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--system", "Rules.")
        self.assertEqual((code, report), (2, None))

    def test_each_server_keeps_its_disk_cache_in_a_new_directory_removed_when_it_stops(self) -> None:
        argv_log = self.dir / "argv"
        a, b = (self.fake_server(side, FAKE_ARGV=str(argv_log)) for side in "AB")
        root = self.dir / "disk"
        code, report = self.run_serve(a, b, EQUAL_SIDES, "--cache-disk", str(root))
        self.assertEqual(code, 0)
        disks = [line.split()[line.split().index("--cache-disk") + 1] for line in argv_log.read_text().splitlines()]
        # A warmup round and four rounds of each side, each server its own
        # directory (the fake server fails on one that exists).
        self.assertEqual(len(set(disks)), 10)
        self.assertTrue(all(Path(disk).parent.parent == root for disk in disks))
        self.assertEqual(list(root.iterdir()), [])
        self.assertNotIn("--cache-disk", report["workload"]["arguments"])

    def run_tts(self, baseline: Path, candidate: Path,
                timing: tuple[str, ...] = SLOWER_SIDES, *extra: str) -> tuple[int, dict | None]:
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        output = self.dir / "tts.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "2",
                "--output", str(output), *self.counters, *timing,
                "tts", "--model", "voice", "--port", str(port), "--voice", "",
                "--request", '{"instructions": "calm"}', *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def test_tts_judges_requests_and_first_audio(self) -> None:
        code, report = self.run_tts(self.fake_server("A"), self.fake_server("B"), EQUAL_SIDES)
        self.assertEqual(code, 0)
        self.assertEqual(report["workload"]["arguments"][:4], ["serve", "tts", "--model", "voice"])
        self.assertEqual(sorted(report["verdict"]["stages"]), ["first_audio_ms", "streamed_ms"])
        self.assertEqual(sorted(report["identity"]), ["pcm_sha256", "wav_sha256"])
        code, report = self.run_tts(self.fake_server("A"), self.fake_server("B", FAKE_SCALE=SLOWER))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["request"]["pass"])

    def test_tts_bursts_are_concurrent_stages_of_the_lone_audio(self) -> None:
        code, report = self.run_tts(self.fake_server("A"), self.fake_server("B"), EQUAL_SIDES,
                                    "--concurrent", "3")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(report["verdict"]["stages"]),
                         ["c3_first_audio_ms", "c3_streamed_ms", "first_audio_ms", "streamed_ms"])
        self.assertEqual(report["verdict"]["stages"]["c3_streamed_ms"]["by"], "median")
        self.assertNotEqual(report["verdict"]["stages"]["streamed_ms"].get("by"), "median")

    def run_asr_server(self, baseline: Path, candidate: Path, *extra: str) -> tuple[int, dict | None]:
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        output = self.dir / "asr.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "2",
                "--output", str(output), *self.counters, *EQUAL_SIDES,
                "asr", "--model", "m", "--audio", str(self.audio), "--port", str(port), *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def test_asr_bursts_go_through_the_server_and_must_equal_the_lone_transcript(self) -> None:
        code, report = self.run_asr_server(self.fake_server("A"), self.fake_server("B"), "--concurrent", "3")
        self.assertEqual(code, 0)
        self.assertEqual(report["workload"]["arguments"], ["serve", "asr", "--model", "m"])
        self.assertEqual(sorted(report["verdict"]["stages"]), ["c3_transcribed_ms"])
        self.assertEqual(report["verdict"]["stages"]["c3_transcribed_ms"]["by"], "median")
        self.assertEqual(report["identity"], {"transcript": "hello"})
        code, report = self.run_asr_server(self.fake_server("A"), self.fake_server("B", FAKE_CROWDED="1"),
                                           "--concurrent", "3")
        self.assertEqual((code, report), (2, None))

    def test_tts_aborts_on_other_audio(self) -> None:
        code, report = self.run_tts(self.fake_server("A"), self.fake_server("B", FAKE_TEXT="x"))
        self.assertEqual((code, report), (2, None))

    def run_image(self, baseline: Path, candidate: Path, *extra: str,
                  timing: tuple[str, ...] = SLOWER_SIDES) -> tuple[int, dict | None]:
        import socket

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        output = self.dir / "image.json"
        output.unlink(missing_ok=True)
        argv = ["--baseline", str(baseline), "--candidate", str(candidate), "--rounds", "4", "--repeat", "2",
                "--output", str(output), *self.counters, *timing,
                "image", "--model", "qwen-image", "--port", str(port), "--size", "256x256", *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def test_image_judges_requests_and_server_stages(self) -> None:
        code, report = self.run_image(self.fake_server("A"), self.fake_server("B"), timing=EQUAL_SIDES)
        self.assertEqual(code, 0)
        self.assertEqual(report["workload"]["arguments"][:4], ["serve", "image", "--model", "qwen-image"])
        self.assertEqual(sorted(report["verdict"]["stages"]), ["denoise_ms", "prompt_ms", "vae_ms"])
        self.assertEqual(sorted(report["identity"]), ["rgba_sha256"])
        code, report = self.run_image(self.fake_server("A"), self.fake_server("B", FAKE_SCALE=SLOWER))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["stages"]["denoise_ms"]["pass"])

    def test_image_edits_post_multipart_and_abort_on_other_pixels(self) -> None:
        reference = self.dir / "reference.png"
        reference.write_bytes(b"fake")
        code, _ = self.run_image(self.fake_server("A"), self.fake_server("B"), "--edit", str(reference),
                                 timing=EQUAL_SIDES)
        self.assertEqual(code, 0)
        code, report = self.run_image(self.fake_server("A"), self.fake_server("B", FAKE_TEXT="x"))
        self.assertEqual((code, report), (2, None))

    def test_png_pixels_survive_every_filter(self) -> None:
        import struct
        import zlib

        rows = [bytes(range(i, i + 8)) for i in (3, 90, 200)]

        def encode(kinds: list[int]) -> bytes:
            raw = b""
            previous = bytes(8)
            for kind, row in zip(kinds, rows):
                out = bytearray()
                for i, value in enumerate(row):
                    left = row[i - 4] if i >= 4 else 0
                    up, corner = previous[i], previous[i - 4] if i >= 4 else 0
                    p = left + up - corner
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                    predictor = [0, left, up, (left + up) // 2,
                                 left if pa <= pb and pa <= pc else up if pb <= pc else corner][kind]
                    out.append((value - predictor) & 255)
                raw += bytes([kind]) + bytes(out)
                previous = row
            def chunk(name: bytes, data: bytes) -> bytes:
                return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
            return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 3, 8, 6, 0, 0, 0))
                    + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))

        for kinds in ([0, 1, 2], [3, 4, 4], [4, 3, 1]):
            self.assertEqual(ab.png_rgba(encode(kinds)), b"".join(rows), kinds)

    def test_serve_aborts_on_other_completions(self) -> None:
        code, report = self.run_serve(self.fake_server("A"), self.fake_server("B", FAKE_TEXT="x"))
        self.assertEqual((code, report), (2, None))

    def test_text_bench_judges_generation_speed_and_traces(self) -> None:
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B"))
        self.assertEqual(code, 0)
        self.assertAlmostEqual(report["request_ms"]["A"]["median"], 1000.0 / 11.0, places=3)
        # A reports the load on stderr in ms (Gufo v0.34.0), B as "[Model Load]".
        self.assertEqual([report["load_ms"][side]["median"] for side in "AB"], [650.0, 650.0])
        self.assertEqual(report["identity"]["traces"], ["depth=0 count=128 sha256=ab12"] * 2)
        self.assertEqual(report["workload"]["arguments"][:5], ["bench", "--model", "m.gguf", "-p", "512"])
        self.assertIn("pp_ms_per_token", report["stages_ms"])
        self.assertEqual(Path(str(self.log) + ".oom").read_text().split(), ["1000"] * 10)  # with the warmup round
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B", FAKE_SCALE="1.05"))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["request"]["pass"])

    def test_text_bench_reads_the_flash_next_table_and_traces(self) -> None:
        extra = ("--mtp-model", "mtp.gguf")
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B"), *extra)
        self.assertEqual(code, 0)
        self.assertEqual(report["workload"]["name"], "qwen3.8-bench-mtp")
        self.assertAlmostEqual(report["request_ms"]["A"]["median"], 1000.0 / 30.0, places=3)
        self.assertEqual(report["identity"]["traces"],
                         ["depth=0 cycles=40 drafted=120 accepted=90 lookup_proposed=6 lookup_accepted=4"
                          " output_sha256=ab12"] * 2)
        self.assertIn("--speculative", report["workload"]["arguments"])
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B", FAKE_TRACE="cd34"), *extra)
        self.assertEqual((code, report), (2, None))

    def test_text_bench_reads_the_deepseek_table_and_traces(self) -> None:
        model = self.dir / "ds4.gguf"
        key, value = b"general.architecture", b"deepseek4"
        model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key
                          + struct.pack("<IQ", 8, len(value)) + value)
        extra = ("--dspark-model", "support.gguf")
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B"), *extra, model=str(model))
        self.assertEqual(code, 0)
        self.assertEqual(report["workload"]["name"], "deepseek-v4-flash-bench-dspark")
        self.assertAlmostEqual(report["request_ms"]["A"]["median"], 1000.0 / 25.0, places=3)
        self.assertEqual(report["identity"]["traces"],
                         ["C=1 depth=0 request=0 accepted=60 drafted=90 steps=40 skipped=0 output_sha256=ab12"] * 2)
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B", FAKE_TRACE="cd34"), *extra,
                                     model=str(model))
        self.assertEqual((code, report), (2, None))

    def test_text_bench_aborts_on_other_tokens_or_graph_mismatches(self) -> None:
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B", FAKE_TRACE="cd34"))
        self.assertEqual((code, report), (2, None))
        code, report = self.run_text(self.fake_bench("A"), self.fake_bench("B", FAKE_MISMATCHES="1"))
        self.assertEqual((code, report), (2, None))

    def test_speed_only_comparison_allows_other_outputs_between_sides(self) -> None:
        output = self.dir / "text.json"
        argv = ["--baseline", str(self.fake_bench("A")), "--candidate",
                str(self.fake_bench("B", FAKE_TRACE="cd34")), "--allow-output-mismatch",
                "--rounds", "4", "--repeat", "2", "--output", str(output),
                *self.counters,
                "text", "--model", "m.gguf", "--prompt-tokens", "512", "--gen-tokens", "128"]
        self.assertEqual(ab.main(argv), 0)
        report = json.loads(output.read_text())
        self.assertIn("traces differs", report["output_mismatch"])
        self.assertTrue(report["verdict"]["pass"])

    def test_abba_order_alternates_the_leading_side(self) -> None:
        self.assertEqual([ab.abba_order(i) for i in range(4)], [("A", "B"), ("B", "A"), ("A", "B"), ("B", "A")])

    def test_identical_builds_pass_and_run_in_abba_order(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B"))
        self.assertEqual(code, 0)
        # The warmup round runs first and is not judged.
        self.assertEqual(self.log.read_text().split(), ["A", "B"] + ["A", "B", "B", "A", "A", "B", "B", "A"])
        self.assertEqual(len(report["invocations"]), 8)
        self.assertEqual(report["procedure"]["warmup_rounds"], 1)
        self.assertAlmostEqual(report["verdict"]["request"]["median_ratio"], 1.0)
        self.assertTrue(report["verdict"]["pass"])
        self.assertEqual(report["identity"]["generated_tokens"], 3)
        # The fake meminfo counts whole KiB.
        self.assertAlmostEqual(report["peak_memory_bytes"]["A"]["median"], 1e9, delta=1024)
        self.assertEqual(report["peak_device_memory_bytes"]["A"]["median"], 1e9)
        self.assertAlmostEqual(report["verdict"]["memory"]["median_ratio"], 1.0)

    def test_a_slower_candidate_fails(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_SCALE="1.05"))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["request"]["pass"])
        self.assertGreater(report["verdict"]["request"]["ci95"][0], 1.04)

    def test_a_faster_candidate_passes(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_SCALE="0.9"))
        self.assertEqual(code, 0)
        self.assertLess(report["verdict"]["request"]["median_ratio"], 0.91)

    def test_different_outputs_abort_before_any_verdict(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_TEXT="hullo"))
        self.assertEqual(code, 2)
        self.assertIsNone(report)
        self.assertEqual(self.log.read_text().split(), ["A", "B", "A", "B"])

    def test_more_peak_memory_fails(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_MEMORY="1100000000"))
        self.assertEqual(code, 1)
        self.assertTrue(report["verdict"]["request"]["pass"])
        self.assertFalse(report["verdict"]["memory"]["pass"])
        self.assertAlmostEqual(report["verdict"]["memory"]["median_ratio"], 1.1, places=5)

    def test_more_host_memory_fails(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_HOST_MEMORY="100000000"))
        self.assertEqual(code, 1)
        self.assertFalse(report["verdict"]["memory"]["pass"])
        self.assertAlmostEqual(report["verdict"]["memory"]["median_ratio"], 1.1, places=5)
        self.assertAlmostEqual(report["device_memory"]["median_ratio"], 1.0)

    def test_memory_moved_to_the_device_is_judged_by_the_total(self) -> None:
        # A keeps 0.2 GB in host memory that B keeps on the device, and B
        # needs 0.1 GB less in all.
        code, report = self.run_ab(self.fake("A", FAKE_HOST_MEMORY="200000000"),
                                   self.fake("B", FAKE_MEMORY="1100000000"))
        self.assertEqual(code, 0)
        self.assertTrue(report["verdict"]["pass"])
        self.assertAlmostEqual(report["verdict"]["memory"]["median_ratio"], 1.1 / 1.2, places=5)
        self.assertAlmostEqual(report["device_memory"]["median_ratio"], 1.1)
        self.assertNotIn("device_memory", report["verdict"])

    def test_unmeasured_memory_cannot_pass(self) -> None:
        code, report = self.run_ab(self.fake("A", FAKE_MEMORY="0"), self.fake("B", FAKE_MEMORY="0"))
        self.assertEqual(code, 1)
        self.assertIsNone(report["peak_memory_bytes"])
        self.assertIsNone(report["peak_device_memory_bytes"])

    def test_generated_ids_are_compared_where_reported(self) -> None:
        code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_IDS="[1, 2, 3]"))
        self.assertEqual(code, 0)
        self.assertEqual(report["generated_ids"], [1, 2, 3])
        self.log.unlink()
        code, report = self.run_ab(self.fake("A", FAKE_IDS="[1, 2, 3]"), self.fake("B", FAKE_IDS="[1, 2, 4]"))
        self.assertEqual(code, 2)
        self.assertIsNone(report)

    def test_ids_must_match_a_fixture_for_the_same_audio(self) -> None:
        fixtures = self.dir / "repo/src/models/demo/tests/fixtures"
        fixtures.mkdir(parents=True)
        digest = hashlib.sha256(self.audio.read_bytes()).hexdigest()
        fixture = {"audio_sha256": digest, "max_new_tokens": 256, "text": "hello", "generated_ids": [1, 2, 3]}
        (fixtures / "demo.json").write_text(json.dumps(fixture))
        original = ab.REPOSITORY
        ab.REPOSITORY = self.dir / "repo"
        try:
            code, report = self.run_ab(self.fake("A"), self.fake("B", FAKE_IDS="[1, 2, 3]"))
            self.assertEqual(code, 0)
            self.assertEqual(report["reference"]["checked_invocations"], 4)
            code, _ = self.run_ab(self.fake("A"), self.fake("B", FAKE_IDS="[1, 2, 9]"))
            self.assertEqual(code, 2)
            code, _ = self.run_ab(self.fake("A", FAKE_TEXT="hullo"), self.fake("B", FAKE_TEXT="hullo"))
            self.assertEqual(code, 2)
        finally:
            ab.REPOSITORY = original

    def test_mixed_runtimes_are_refused(self) -> None:
        original = ab.hip_runtime
        ab.hip_runtime = lambda binary: {"library": f"/{binary.name}/libamdhip64.so", "hip_version": None}
        try:
            code, _ = self.run_ab(self.fake("A"), self.fake("B"))
            self.assertEqual(code, 2)
            self.assertFalse(self.log.exists())
            code, _ = self.run_ab(self.fake("A"), self.fake("B"), "--allow-mixed-runtime")
            self.assertEqual(code, 0)
        finally:
            ab.hip_runtime = original

    def test_bootstrap_interval_brackets_the_median(self) -> None:
        low, high = ab.bootstrap_interval([0.99, 1.0, 1.01, 1.0, 0.995, 1.005])
        self.assertLessEqual(low, 1.0)
        self.assertGreaterEqual(high, 1.0)
        self.assertLess(high - low, 0.02)

    def asr(self, **changes: object) -> ab.Workload:
        return ab.asr_workload(argparse.Namespace(**{
            "model": Path("m"), "audio": self.audio, "max_tokens": 256, "warmup": 1, "repeat": 3,
            "concurrent": 0, "port": 18544, **changes}))

    def record(self, binary: Path, side: str, name: str) -> Path:
        output = self.dir / f"{name}.json"
        argv = ["record", "--baseline" if side == "A" else "--candidate", str(binary), "--rounds", "4",
                "--repeat", "3", "--output", str(output), *self.counters,
                "asr", "--model", "m", "--audio", str(self.audio)]
        self.assertEqual(ab.main(argv), 0)
        return output

    def stored_run(self, name: str, side: str, request: float = 1000.0, *, load: float | list[float] = 300.0,
                   text: str = "hello", sha256: str = "", library: str = "/rocm/lib/libamdhip64.so",
                   **workload: object) -> Path:
        """A recorded run of eight rounds, request times within 0.05% of `request`,
        loads `load` (one per round when a list)."""
        invocations = [
            ab.Invocation(side=side, round=i, request_ms=[request * (1 + 0.00025 * (i % 5 - 2))],
                          load_ms=load[i] if isinstance(load, list) else load,
                          stages={"audio_encoder_ms": 30.0, "text_decoder_ms": 900.0}, identity={"text": text},
                          peak_memory_bytes=10**9, peak_device_memory_bytes=10**9)
            for i in range(8)
        ]
        binary = {"path": f"/{side}", "sha256": sha256 or side * 64, "git_revision": None,
                  "library": library, "hip_version": None}
        procedure = {"rounds": 8, "warmup_rounds": 1, "warmup": 1, "repeat": 3}
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps(ab.run_report(side, self.asr(**workload), binary, procedure, invocations, None)))
        return path

    def judge(self, baseline: list[Path], candidate: list[Path], *extra: str) -> tuple[int, dict | None]:
        output = self.dir / "judge.json"
        output.unlink(missing_ok=True)
        argv = ["judge", *(f"--baseline-run={path}" for path in baseline),
                *(f"--candidate-run={path}" for path in candidate), "--output", str(output), *extra]
        code = ab.main(argv)
        return code, json.loads(output.read_text()) if output.exists() else None

    def test_recorded_runs_are_judged_against_the_pooled_baseline(self) -> None:
        a, b = self.fake("A"), self.fake("B")
        runs = [self.record(a, "A", "A1"), self.record(a, "A", "A2"),
                self.record(b, "B", "B1"), self.record(b, "B", "B2")]
        # AABB, each run after its own warmup round.
        self.assertEqual(self.log.read_text().split(), ["A"] * 10 + ["B"] * 10)
        a1, a2, b1 = (json.loads(path.read_text()) for path in runs[:3])
        self.assertEqual((a1["schema"], a1["side"], len(a1["invocations"])), (ab.RUN_SCHEMA, "A", 4))
        self.assertEqual(a1["key"], ab.run_key(hashlib.sha256(a.read_bytes()).hexdigest(), self.asr()))
        self.assertEqual(a1["key"], a2["key"])
        self.assertNotEqual(a1["key"], b1["key"])
        code, report = self.judge(runs[:2], runs[2:])
        self.assertEqual(code, 0)
        self.assertEqual((report["next_run"], report["verdict"]),
                         (None, {"pass": True, "warnings": [], "unstable": {}, "runs": {"A": 2, "B": 2},
                              "abba_recommended": []}))
        self.assertTrue(report["baseline"]["consistency"]["consistent"])
        self.assertTrue(report["candidate"]["consistency"]["consistent"])
        self.assertEqual([run["label"] for run in report["candidate"]["runs"]], ["B1", "B2"])
        # Two runs a side both count, pooled.
        request = report["judged"]["verdict"]["request"]
        self.assertEqual((request["median_ratio"], request["rounds"], request["baseline_rounds"]), (1.0, 8, 8))
        self.assertEqual(report["selection"]["request"], {"A": ["A1", "A2"], "B": ["B1", "B2"]})
        self.assertAlmostEqual(report["judged"]["verdict"]["memory"]["median_ratio"], 1.0, places=5)

    def test_unpaired_verdict_resamples_each_side(self) -> None:
        baseline = [100.0, 100.2, 99.8, 100.1, 99.9, 100.0, 100.3, 99.7]
        same = ab.unpaired_verdict(baseline[:4], baseline, 0.005)
        low, high = same["ci95"]
        self.assertLessEqual(low, same["median_ratio"])
        self.assertGreaterEqual(high, same["median_ratio"])
        self.assertTrue(same["pass"])
        self.assertEqual((same["rounds"], same["baseline_rounds"]), (4, 8))
        slower = ab.unpaired_verdict([value * 1.02 for value in baseline[:4]], baseline, 0.005)
        self.assertAlmostEqual(slower["median_ratio"], 1.02 * 100.05 / 100.0)
        self.assertGreater(slower["ci95"][0], 1.0)
        self.assertFalse(slower["pass"])
        # Seeded, and a side without spread adds none.
        self.assertEqual(ab.unpaired_interval(baseline, baseline), ab.unpaired_interval(baseline, baseline))
        self.assertEqual(ab.unpaired_interval([2.0] * 3, [1.0] * 5), (2.0, 2.0))

    def three(self, side: str, *requests: float, load: float | list[float] = 300.0) -> list[Path]:
        """Stored runs 1..n of `side`, the k-th with request time `requests[k]`."""
        return [self.stored_run(f"{side}{k}", side, request, load=load) for k, request in enumerate(requests, 1)]

    def test_consistent_candidate_runs_decide_alone(self) -> None:
        baseline = self.three("A", 1000.0, 1000.0)
        code, report = self.judge(baseline, self.three("B", 1000.0, 1000.0))
        self.assertEqual((code, report["verdict"]["pass"], report["next_run"]), (0, True, None))
        # Two consistent but failing runs: a failure may be a disturbance, so B3.
        code, report = self.judge(baseline, self.three("B", 1050.0, 1050.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (3, "B", None))
        self.assertTrue(report["candidate"]["consistency"]["consistent"])

    def test_a_third_candidate_run_brings_a_third_baseline_run_and_the_better_two_count(self) -> None:
        two = self.three("A", 1000.0, 1000.0)
        runs = self.three("B", 1000.0, 1050.0)
        code, report = self.judge(two, runs)
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (3, "B", None))
        self.assertEqual(report["candidate"]["consistency"]["differ"], ["request"])
        # B chooses from three: A must too.
        code, report = self.judge(two, self.three("B", 1000.0, 1050.0, 1000.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (3, "A", None))
        baseline = self.three("A", 1000.0, 1000.0, 1000.0)
        code, report = self.judge(baseline, self.three("B", 1000.0, 1050.0, 1000.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (0, None, True))
        self.assertEqual(report["selection"]["request"]["B"], ["B1", "B3"])
        self.assertEqual(report["judged"]["verdict"]["request"]["rounds"], 16)
        # The better two of three can still fail.
        code, report = self.judge(baseline, self.three("B", 1015.0, 1050.0, 1012.0))
        self.assertEqual((code, report["verdict"]["pass"]), (1, False))
        self.assertEqual(report["selection"]["request"]["B"], ["B1", "B3"])

    def test_better_two_choose_per_metric(self) -> None:
        # A3's request is the slowest but its load the fastest.
        baseline = [self.stored_run("A1", "A", 1000.0, load=330.0), self.stored_run("A2", "A", 1000.0, load=300.0),
                    self.stored_run("A3", "A", 1010.0, load=300.0)]
        code, report = self.judge(baseline, self.three("B", 1000.0, 1000.0, 1000.0))
        self.assertEqual(code, 0)
        self.assertEqual(report["selection"]["request"]["A"], ["A1", "A2"])
        self.assertEqual(report["selection"]["load"]["A"], ["A2", "A3"])
        self.assertEqual(ab.better_two([], lambda inv: 1.0), [])

    def test_a_warning_calls_for_a_third_run_and_may_recommend_abba(self) -> None:
        baseline = self.three("A", 1000.0, 1000.0)
        code, report = self.judge(baseline, self.three("B", 1007.0, 1007.0))
        self.assertEqual((code, report["next_run"]), (3, "B"))
        self.assertTrue(report["candidate"]["consistency"]["consistent"])
        self.assertEqual(report["verdict"]["warnings"], ["request"])
        # Every B run slower than every A run: worth an interleaved re-check.
        code, report = self.judge(self.three("A", 1000.0, 1000.0, 1000.0), self.three("B", 1007.0, 1007.0, 1006.0))
        self.assertEqual((code, report["verdict"]["pass"], report["verdict"]["warnings"]), (0, True, ["request"]))
        self.assertEqual(report["verdict"]["abba_recommended"], ["request"])
        # One B run as fast as A: noise may explain the rest.
        code, report = self.judge(self.three("A", 1000.0, 1000.0, 1000.0), self.three("B", 1007.0, 1007.0, 1000.0))
        self.assertEqual(report["verdict"]["abba_recommended"], [])

    def test_unsettled_runs_get_a_fourth_and_then_no_verdict(self) -> None:
        baseline = self.three("A", 1000.0, 1000.0, 1000.0)
        # The better two of three, 1000 and 1030, differ by more than 1%.
        code, report = self.judge(baseline, self.three("B", 1000.0, 1030.0, 1050.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["unstable"]), (3, "B", {"B": ["request"]}))
        code, report = self.judge(baseline, self.three("B", 1000.0, 1030.0, 1050.0, 1001.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (0, None, True))
        self.assertEqual(report["selection"]["request"]["B"], ["B1", "B4"])
        code, report = self.judge(baseline, self.three("B", 1000.0, 1030.0, 1050.0, 1040.0))
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (1, None, None))
        self.assertEqual(report["verdict"]["unstable"], {"B": ["request"]})

    def test_runs_record_the_machine_at_start_and_end(self) -> None:
        kfd = self.dir / "sys/class/kfd/kfd/proc"
        kfd.mkdir(parents=True)
        (kfd / str(os.getpid())).mkdir()
        state = ab.machine_state(self.dir / "sys", self.meminfo)
        self.assertEqual([p["pid"] for p in state["gpu_processes"]], [os.getpid()])
        self.assertEqual(len(state["load_average"]), 3)
        self.assertIn("gpu_temperature_c", state)
        text = ab.machine_text({"start": {**state, "gpu_temperature_c": 47.0},
                                "end": {**state, "gpu_temperature_c": 61.4, "gpu_processes": []}})
        self.assertTrue(text.startswith("47→61 °C, load "), text)
        self.assertIn(f"other GPU processes: {state['gpu_processes'][0]['name']} ({os.getpid()})", text)

    def test_time_passes_within_one_percent_and_warns_above_half_a_percent(self) -> None:
        baseline = self.three("A", 1000.0, 1000.0, 1000.0)
        for request, passes, warns in ((1003.0, True, False), (1007.0, True, True), (1013.0, False, True)):
            code, report = self.judge(baseline, self.three("B", request, request, request))
            verdict = report["judged"]["verdict"]["request"]
            self.assertEqual((verdict["pass"], verdict["warning"], code), (passes, warns, 0 if passes else 1), request)
        self.assertEqual(ab.limit_text(1.005), "1.005")
        self.assertEqual(ab.limit_text(1.01), "1.01")
        self.assertEqual(ab.limit_text(1.10), "1.1")

    def test_free_pages_on_the_per_cpu_lists_count_as_available(self) -> None:
        page = os.sysconf("SC_PAGE_SIZE")
        meminfo = self.dir / "proc" / "meminfo"
        meminfo.parent.mkdir(exist_ok=True)
        meminfo.write_text("MemTotal: 1000000 kB\nMemFree: 100000 kB\nMemAvailable: 400000 kB\n")
        counters = ab.MemoryCounters(self.dir / "nosys", meminfo)
        self.assertEqual(counters.sample().total, 600000 * 1024)
        (meminfo.parent / "zoneinfo").write_text(
            "Node 0, zone   Normal\n  pagesets\n    cpu: 0\n              count: 100\n"
            "              high:  500\n    cpu: 1\n              count:    28\n"
            "  vm stats threshold: 12\n")
        self.assertEqual(ab.per_cpu_free(meminfo.parent / "zoneinfo"), 128 * page)
        self.assertEqual(counters.sample().total, 600000 * 1024 - 128 * page)
        self.assertEqual(ab.per_cpu_free(self.dir / "missing"), 0)

    def test_memory_passes_within_the_smaller_of_one_percent_and_256_mib(self) -> None:
        # 1% of 1 GB is less than 256 MiB; of 100 GiB it is more.
        self.assertEqual(ab.memory_tolerance(10**9, 0.01, 256 * 2**20), 0.01)
        self.assertAlmostEqual(ab.memory_tolerance(100 * 2**30, 0.01, 256 * 2**20), 0.0025)
        self.assertEqual(ab.memory_tolerance(0, 0.01, 256 * 2**20), 0.01)
        same = ab.memory_verdict({"ci95": [0.999, 1.001], "tolerance": 0.0025, "pass": True}, 0.01, 256 * 2**20)
        more = ab.memory_verdict({"ci95": [1.0002, 1.001], "tolerance": 0.0025, "pass": True}, 0.01, 256 * 2**20)
        self.assertEqual((same["warning"], more["warning"]), (False, True))
        self.assertIn("at most +256 MiB", ab.gate_text(more))
        self.assertIn("PASS (warning: lower bound > 1)", ab.gate_text(more))

    def test_differing_baseline_runs_call_for_a_third(self) -> None:
        first, second, third = (self.stored_run("A1", "A"), self.stored_run("A2", "A", load=340.0),
                                self.stored_run("A3", "A"))
        candidate = self.three("B", 1000.0, 1000.0)
        code, report = self.judge([first, second], [])
        self.assertEqual((code, report["next_run"], report["verdict"]), (3, "A", None))
        self.assertEqual(report["baseline"]["consistency"]["differ"], ["load"])
        # No candidate verdict before the third baseline run.
        code, report = self.judge([first, second], candidate)
        self.assertEqual((code, report["next_run"], report["verdict"]["pass"]), (3, "A", None))
        code, report = self.judge([first, second, third], [])
        self.assertEqual((code, report["next_run"], report["verdict"]), (0, None, None))
        code, report = self.judge([first, second, third], candidate)
        self.assertEqual(code, 0)
        # The slow load of A2 does not count.
        self.assertEqual(report["selection"]["load"]["A"], ["A1", "A3"])
        self.assertEqual(report["judged"]["verdict"]["load"]["baseline_rounds"], 16)

    def test_load_passes_by_the_median_within_ten_percent_and_warns_above_five(self) -> None:
        baseline = self.three("A", 1000.0, 1000.0, 1000.0)
        for load, passes, warns in ((309.0, True, False), (321.0, True, True), (336.0, False, True)):
            code, report = self.judge(baseline, self.three("B", 1000.0, 1000.0, 1000.0, load=load))
            verdict = report["judged"]["verdict"]["load"]
            self.assertEqual((verdict["pass"], verdict["warning"], code), (passes, warns, 0 if passes else 1), load)
        # Two slow loads of eight widen the interval past 10%; the median decides.
        noisy = [300.0] * 6 + [450.0, 450.0]
        code, report = self.judge(baseline[:2], self.three("B", 1000.0, 1000.0, load=noisy))
        verdict = report["judged"]["verdict"]["load"]
        self.assertGreater(verdict["ci95"][1], 1.10)
        self.assertEqual((verdict["pass"], verdict["warning"], code), (True, False, 0))

    def serve_run(self, name: str, side: str, c4: list[float], c1: float = 30.0) -> Path:
        """A recorded serve run of eight rounds (levels 1 and 4) whose
        concurrent level takes `c4[i]` ms per output token in round i."""
        workload = ab.serve_workload(argparse.Namespace(
            concurrency="1,4", model=Path("m.gguf"), context=8192, server_args="", prompt_repeat=1, name="",
            port=1, max_tokens=128, warmup=1, repeat=1, temperature=0.0, candidate_server_args="",
            idle_seconds=0.0, rounds=8, sysfs_root=self.dir / "sys", meminfo=self.meminfo, prompt=None,
            request={}, mixed=[], system="", cache_disk=None))
        invocations = [
            ab.Invocation(side=side, round=i, request_ms=[4000.0], load_ms=300.0,
                          stages={"client_ttft_ms": 400.0, "decode_ms_per_token": 20.0,
                                  "c1_ms_per_output_token": c1, "c4_ms_per_output_token": c4[i]},
                          identity={"completions": ["same"]}, peak_memory_bytes=10**9,
                          peak_device_memory_bytes=10**9)
            for i in range(8)
        ]
        binary = {"path": f"/{side}", "sha256": side * 64, "git_revision": None,
                  "library": "/rocm/lib/libamdhip64.so", "hip_version": None}
        procedure = {"rounds": 8, "warmup_rounds": 1, "warmup": 1, "repeat": 1}
        path = self.dir / f"{name}.json"
        path.write_text(json.dumps(ab.run_report(side, workload, binary, procedure, invocations, None)))
        return path

    def test_concurrent_levels_pass_by_the_median_within_three_percent_and_warn_above_one_and_a_half(self) -> None:
        self.assertEqual([ab.concurrent_stage(name) for name in (
            "c1_ms_per_output_token", "c2_ms_per_output_token", "c4_ms_per_output_token", "client_ttft_ms",
            "c16_ms_per_output_token", "c4_prompt170_ttft_ms", "c4_mixed_ms", "c8_transcribed_ms",
            "c1_transcribed_ms")], [False, True, True, False, True, True, True, True, False])
        # Two modes on both sides (as c4 with speculative rounds): the interval
        # spans far more than 3%, the medians agree.
        modes = [15.7, 21.5] * 4
        baseline = [self.serve_run(f"A{k}", "A", modes) for k in (1, 2)]
        code, report = self.judge(baseline, [self.serve_run(f"B{k}", "B", modes) for k in (1, 2)])
        verdict = report["judged"]["verdict"]["stages"]["c4_ms_per_output_token"]
        self.assertGreater(verdict["ci95"][1], 1.10)
        self.assertEqual((verdict["pass"], verdict["warning"], verdict["by"], code), (True, False, "median", 0))
        self.assertIn("≤ 1.03", ab.gate_text(verdict))
        steady = [20.0] * 8
        baseline = [self.serve_run(f"A{k}", "A", steady) for k in (1, 2, 3)]
        for scale, passes, warns in ((1.01, True, False), (1.02, True, True), (1.04, False, True)):
            candidate = [self.serve_run(f"B{k}", "B", [v * scale for v in steady]) for k in (1, 2, 3)]
            code, report = self.judge(baseline, candidate)
            verdict = report["judged"]["verdict"]["stages"]["c4_ms_per_output_token"]
            self.assertEqual((verdict["pass"], verdict["warning"], code), (passes, warns, 0 if passes else 1), scale)
        # One request at a time keeps the time gate: 1.02 fails there.
        candidate = [self.serve_run(f"B{k}", "B", steady, c1=30.6) for k in (1, 2, 3)]
        code, report = self.judge(baseline, candidate)
        self.assertFalse(report["judged"]["verdict"]["stages"]["c1_ms_per_output_token"]["pass"])
        self.assertTrue(report["judged"]["verdict"]["stages"]["c4_ms_per_output_token"]["pass"])
        # Runs of a side may spread up to the concurrent warning level before a third is recorded.
        code, report = self.judge(baseline[:1] + [self.serve_run("A2", "A", [v * 1.012 for v in steady])], [])
        self.assertEqual((code, report["next_run"]), (0, None))
        code, report = self.judge(baseline[:1] + [self.serve_run("A2", "A", [v * 1.02 for v in steady])], [])
        self.assertEqual((code, report["next_run"], report["baseline"]["consistency"]["differ"]),
                         (3, "A", ["c4_ms_per_output_token"]))

    def test_judge_refuses_other_workloads_binaries_sides_and_runtimes(self) -> None:
        baseline = [self.stored_run("A1", "A"), self.stored_run("A2", "A")]
        candidate = [self.stored_run("B1", "B"), self.stored_run("B2", "B")]
        refused = {
            "workload": (baseline, [candidate[0], self.stored_run("other", "B", max_tokens=128)]),
            "binary": ([baseline[0], self.stored_run("stale", "A", sha256="c" * 64)], candidate),
            "side": (baseline, [candidate[0], baseline[1]]),
        }
        for name, (a, b) in refused.items():
            self.assertEqual(self.judge(a, b), (2, None), name)
        mixed = [self.stored_run(f"mixed{i}", "B", library="/other/lib/libamdhip64.so") for i in (1, 2)]
        self.assertEqual(self.judge(baseline, mixed), (2, None))
        self.assertEqual(self.judge(baseline, mixed, "--allow-mixed-runtime")[0], 0)
        # A single candidate run decides nothing.
        with self.assertRaises(SystemExit):
            self.judge(baseline, candidate[:1])

    def test_run_key_separates_binaries_and_workloads(self) -> None:
        key = ab.run_key("a" * 64, self.asr())
        self.assertEqual(key, ab.run_key("a" * 64, self.asr()))
        self.assertNotEqual(key, ab.run_key("b" * 64, self.asr()))
        self.assertNotEqual(key, ab.run_key("a" * 64, self.asr(max_tokens=128)))
        # The CLI's ASR runs keep their key beside the server's bursts.
        self.assertEqual(key, ab.run_key("a" * 64, self.asr(port=1)))
        self.assertNotEqual(key, ab.run_key("a" * 64, self.asr(concurrent=8)))

        def tts(**changes: object) -> ab.Workload:
            return ab.tts_workload(argparse.Namespace(**{
                "model": Path("voice"), "name": "", "server_args": "", "text": "Hello.", "voice": "vivian",
                "seed": 42, "max_tokens": 64, "request": "{}", "port": 18541, "warmup": 1, "repeat": 3,
                "concurrent": 0, **changes}))

        # What a server is sent counts beyond its command line; its port does not.
        key = ab.run_key("a" * 64, tts())
        self.assertEqual(tts().command, tts(repeat=5, text="Goodbye.").command)
        self.assertEqual(key, ab.run_key("a" * 64, tts(port=1)))
        self.assertNotEqual(key, ab.run_key("a" * 64, tts(repeat=5)))
        self.assertNotEqual(key, ab.run_key("a" * 64, tts(text="Goodbye.")))
        self.assertNotEqual(key, ab.run_key("a" * 64, tts(concurrent=8)))
        # Without a burst the digest is the one from before bursts existed.
        before = {name: value for name, value in dataclasses.asdict(tts()).items()
                  if name not in {"port", "burst"}}
        digest = hashlib.sha256(json.dumps(["TtsWorkload", before], sort_keys=True, default=str).encode())
        self.assertEqual(ab.workload_digest(tts()), digest.hexdigest())

    def test_candidate_outputs_must_equal_the_stored_baseline(self) -> None:
        baseline = [self.stored_run("A1", "A"), self.stored_run("A2", "A")]
        other = [self.stored_run("B1", "B", text="hullo"), self.stored_run("B2", "B", text="hullo")]
        self.assertEqual(self.judge(baseline, other), (2, None))
        code, report = self.judge(baseline, other, "--allow-output-mismatch")
        self.assertEqual(code, 0)
        self.assertEqual(report["output_mismatch"], "text differs: A1 round 0 gave 'hello', B1 round 0 gave 'hullo'")
        # Each side must still repeat its own outputs across its runs.
        self.assertEqual(self.judge(baseline, [other[0], self.stored_run("B2h", "B")], "--allow-output-mismatch"),
                         (2, None))
        self.assertEqual(self.judge([baseline[0], self.stored_run("A2h", "A", text="hullo")], [],
                                    "--allow-output-mismatch"), (2, None))

    def test_upstream_script_stores_the_baseline_and_adds_a_third_run(self) -> None:
        tree = self.dir / "tree/tools/bench"
        tree.mkdir(parents=True)
        shutil.copy(REPOSITORY / "tools/bench/ab-upstream.sh", tree)
        # ab.py itself, recording with the fake memory counters.
        (tree / "ab.py").write_text(
            f"import sys\nsys.path.insert(0, {str(REPOSITORY / 'tools/bench')!r})\nimport ab\n"
            f"argv = sys.argv[1:]\nif argv[:1] == ['record']:\n    argv[1:1] = {self.counters!r}\n"
            "sys.exit(ab.main(argv))\n"
        )
        out = self.dir / "out"

        def upstream(a: Path, b: Path, expected: int) -> None:
            env = {**os.environ, "A": str(a), "B": str(b), "OUT": str(out),
                   "GUFO_QWEN3_ASR_MODEL": "m", "GUFO_QWEN3_ASR_AUDIO": str(self.audio)}
            completed = subprocess.run(["bash", str(tree / "ab-upstream.sh"), "asr"], env=env,
                                       capture_output=True, text=True)
            self.assertEqual(completed.returncode, expected, completed.stdout + completed.stderr)

        a = self.fake("A")
        upstream(a, self.fake("B"), 0)
        # AABB: eight rounds per run after a warmup round.
        self.assertEqual(self.log.read_text().split(), ["A"] * 18 + ["B"] * 18)
        (baseline,) = (out / f"baseline-{hashlib.sha256(a.read_bytes()).hexdigest()[:12]}").iterdir()
        self.assertTrue(baseline.name.startswith("asr-"))
        self.assertEqual(sorted(path.name for path in baseline.glob("A*.json")), ["A1.json", "A2.json"])
        (first,) = out.glob("candidate-*")
        self.assertTrue(json.loads((first / "asr/judge-1.json").read_text())["verdict"]["pass"])
        # The next candidate reuses the stored baseline. Its second run is 5%
        # slower than its first, so a third follows, slow as well, and then a
        # third baseline run, so both sides choose from three. B's better two
        # still differ by 5%: a fourth run, slow too, leaves them unsettled.
        self.log.unlink()
        upstream(a, self.fake("C", FAKE_SLOW_AFTER="9"), 1)
        self.assertEqual(self.log.read_text().split(), ["C"] * 27 + ["A"] * 9 + ["C"] * 9)
        (second,) = set(out.glob("candidate-*")) - {first}
        self.assertEqual(sorted(path.name for path in (second / "asr").glob("*.json")),
                         ["B1.json", "B2.json", "B3.json", "B4.json", "judge-1.json", "judge-2.json",
                          "judge-3.json", "judge-4.json"])
        report = json.loads((second / "asr/judge-4.json").read_text())
        self.assertEqual((report["verdict"]["pass"], report["verdict"]["runs"], report["verdict"]["unstable"]),
                         (None, {"A": 3, "B": 4}, {"B": ["request"]}))
        self.assertEqual(sorted(path.name for path in baseline.glob("A*.json")), ["A1.json", "A2.json", "A3.json"])
        self.assertTrue((first / "asr/B2.json").exists())
        # RESUME judges a stored candidate again and records nothing it has.
        self.log.unlink()
        env = {**os.environ, "A": str(a), "B": str(self.fake("C", FAKE_SLOW_AFTER="9")), "OUT": str(out),
               "RESUME": str(second), "GUFO_QWEN3_ASR_MODEL": "m", "GUFO_QWEN3_ASR_AUDIO": str(self.audio)}
        completed = subprocess.run(["bash", str(tree / "ab-upstream.sh"), "asr"], env=env,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1, completed.stdout + completed.stderr)
        self.assertFalse(self.log.exists())
        self.assertTrue((second / "asr/judge-5.json").exists())
        env["RESUME"] = str(first)
        completed = subprocess.run(["bash", str(tree / "ab-upstream.sh"), "asr"], env=env,
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    unittest.main()
