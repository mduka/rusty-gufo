#!/usr/bin/env python3
"""Records the realtime transcription events of a `gufo serve asr` server
with Nemotron 3.5 ASR, for comparing rusty-gufo with Gufo 0.34.0 and the
extension (tests/fixtures/live_reference.json).

    realtime_reference.py record PORT PCM_DIR OUT.json [SCENARIO...]
    realtime_reference.py compare A.json B.json
    realtime_reference.py fixture CXX.json live_reference.json

PCM_DIR holds english24.pcm and german24.pcm from resample_clips.cpp. Each
append message is followed by an unsupported event, which the server
answers with an error, so every recorded event belongs to the push that
caused it. Event IDs and request IDs are normalized away.
"""

from __future__ import annotations

import base64
import json
import os
import re
import socket
import struct
import sys

DELTA = "conversation.item.input_audio_transcription.delta"
COMPLETED = "conversation.item.input_audio_transcription.completed"
FAILED = "conversation.item.input_audio_transcription.failed"
MARKER = '{"type":"marker"}'
MARKER_ERROR = "unsupported realtime transcription event"


class Client:
    def __init__(self, port: int, path: str) -> None:
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=120)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(
            (f"GET {path} HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
             f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
             f"Sec-WebSocket-Key: {key}\r\n\r\n").encode())
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += self.sock.recv(1)
        if not head.startswith(b"HTTP/1.1 101"):
            raise RuntimeError(head.decode(errors="replace"))
        self.buffer = b""

    def send(self, text: str) -> None:
        payload = text.encode()
        mask = os.urandom(4)
        n = len(payload)
        if n < 126:
            head = struct.pack("!BB", 0x81, 0x80 | n)
        elif n < 65536:
            head = struct.pack("!BBH", 0x81, 0x80 | 126, n)
        else:
            head = struct.pack("!BBQ", 0x81, 0x80 | 127, n)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        self.sock.sendall(head + mask + masked)

    def read(self, n: int) -> bytes:
        while len(self.buffer) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("the server closed the connection")
            self.buffer += chunk
        out, self.buffer = self.buffer[:n], self.buffer[n:]
        return out

    def receive(self) -> dict:
        b0, b1 = self.read(2)
        n = b1 & 127
        if n == 126:
            n = struct.unpack("!H", self.read(2))[0]
        elif n == 127:
            n = struct.unpack("!Q", self.read(8))[0]
        payload = self.read(n)
        if b0 & 15 != 1:
            raise RuntimeError(f"unexpected frame {b0:#x}")
        return normalize(json.loads(payload))


def normalize(event: dict) -> dict:
    event.pop("event_id", None)
    text = json.dumps(event, ensure_ascii=False)
    text = re.sub(r'"item_[^"]*?_(\d+)"', r'"item_\1"', text)
    text = re.sub(r'"sess_[^"]*"', '"sess"', text)
    return json.loads(text)


def run(port: int, steps: list) -> list:
    """steps: ("send", text) | ("append", bytes) | ("until", [types])."""
    client = Client(port, "/v1/realtime?intent=transcription")
    log = [{"recv": client.receive()}]
    for kind, value in steps:
        if kind == "send":
            client.send(value)
            log.append({"send": json.loads(value)["type"]})
        elif kind == "append":
            client.send(json.dumps({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(value).decode()}))
            client.send(MARKER)
            events = []
            while True:
                event = client.receive()
                if event["type"] == "error" and event["error"]["message"] == MARKER_ERROR:
                    break
                events.append(event)
            log.append({"append": len(value), "events": events})
        else:
            events = []
            while not events or events[-1]["type"] not in value:
                events.append(client.receive())
            log.append({"until": value, "events": events})
    return log


def scenarios(pcm_dir: str) -> dict:
    def read(name: str) -> bytes:
        with open(os.path.join(pcm_dir, name), "rb") as f:
            return f.read()

    english, german = read("english24.pcm"), read("german24.pcm")

    def silence(seconds: float) -> bytes:
        return bytes(int(seconds * 24000) * 2)

    def pieces(pcm: bytes, size: int) -> list:
        return [("append", pcm[i:i + size]) for i in range(0, len(pcm), size)]

    def update(session: dict) -> tuple:
        return ("send", json.dumps({"type": "session.update", "session": session}))

    def language(name: str) -> tuple:
        return update({"audio": {"input": {"transcription": {"language": name}}}})

    end = [("send", '{"type":"input_audio_buffer.commit"}'), ("until", [COMPLETED, FAILED])]
    return {
        # Live (no language, or English): pieces of 100 ms, 37 ms and 500 ms.
        "live english 2400": pieces(english, 4800) + end,
        "live german 888": pieces(german, 1776) + end,
        "live english 12000": pieces(english, 24000) + end,
        "live language en": [language("English")] + pieces(german, 4800) + end,
        # Not live: another language, or a prompt.
        "batch language de": [language("de")] + pieces(german, 4800) + end,
        "batch prompt": [update({"audio": {"input": {"transcription": {"prompt": "A talk."}}}})]
        + pieces(english, 4800) + end,
        # Server turn detection, live and not.
        "vad live": [update({"audio": {"input": {"turn_detection": {"type": "server_vad"}}}})]
        + pieces(silence(0.5) + english + silence(1.2) + german + silence(1.2), 4800),
        "vad live tuned": [update({"audio": {"input": {"turn_detection": {
            "type": "server_vad", "threshold": 0.2, "prefix_padding_ms": 100,
            "silence_duration_ms": 800}}}})]
        + pieces(silence(0.3) + german + silence(1.0) + english + silence(1.0), 3000),
        "vad batch de": [update({"audio": {"input": {
            "turn_detection": {"type": "server_vad"}, "transcription": {"language": "de"}}}})]
        + pieces(silence(0.5) + german + silence(1.2), 4800),
    }


def fixture(events: dict) -> dict:
    runs = []
    for name, clip, piece in [("live english 2400", "english.wav", 2400),
                              ("live german 888", "german.wav", 888),
                              ("live english 12000", "english.wav", 12000)]:
        deltas, push, transcript = [], 0, None
        for entry in events[name]:
            for event in entry.get("events", []):
                if event["type"] == DELTA:
                    deltas.append([push if "append" in entry else -1, event["delta"]])
                elif event["type"] == COMPLETED:
                    transcript = event["transcript"]
            push += "append" in entry
        runs.append({"clip": clip, "piece_samples": piece, "pushes": push,
                     "deltas": deltas, "transcript": transcript})
    return {
        "source": "Gufo 0.34.0 (2845939b) with the Nemotron ASR extension c256b69, "
                  "ROCm 10.1: /v1/realtime?intent=transcription, no language; the clip "
                  "upsampled to 24 kHz by the extension's Resampler, PCM16 by truncation "
                  "of clamp(x) * 32767, appended in pieces of piece_samples, then "
                  "committed. deltas: [push index, text], the commit's as push -1.",
        "runs": runs,
    }


def main() -> None:
    mode = sys.argv[1]
    if mode == "record":
        port, pcm_dir, out = int(sys.argv[2]), sys.argv[3], sys.argv[4]
        steps = scenarios(pcm_dir)
        result = {}
        for name in sys.argv[5:] or list(steps):
            result[name] = run(port, steps[name])
            print(name, file=sys.stderr)
        with open(out, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    elif mode == "compare":
        with open(sys.argv[2]) as f:
            a = json.load(f)
        with open(sys.argv[3]) as f:
            b = json.load(f)
        same = True
        for name in a:
            equal = a[name] == b.get(name)
            same &= equal
            print(f"{name}: {'identical' if equal else 'DIFFERENT'}")
        sys.exit(0 if same and a.keys() == b.keys() else 1)
    elif mode == "fixture":
        with open(sys.argv[2]) as f:
            events = json.load(f)
        with open(sys.argv[3], "w") as f:
            f.write(json.dumps(fixture(events), ensure_ascii=False, indent=1) + "\n")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
