#!/usr/bin/env python3
"""Compare the `serve rerank` responses of two servers bit for bit, with the
standard library only.

  python3 tools/models/qwen3_reranker/compare_servers.py \
      --a http://127.0.0.1:8091 --b http://127.0.0.1:8092 [--sets g120,g40,long]

Every query set of the golden sets (src/models/qwen3_reranker/tests/goldens)
becomes one request to POST /v1/rerank of both servers: the set's query and
instruction, all of its documents, `"truncate": true` (the long set holds
pairs over 8,192 tokens) and no `top_n`. A few requests in other forms follow:
document order reversed, each document alone, the default instruction and a
`/v2/rerank` body. The results are compared by index: equal `relevance_score`
text is the same float on both sides, since each server writes the shortest
decimal that reads back to its value. It prints one line per request and
exits 1 on any difference or failed request.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

GOLDENS = Path(__file__).resolve().parents[3] / "src/models/qwen3_reranker/tests/goldens"


def post(base, path, body, timeout):
    request = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def scores(text):
    """index -> relevance_score as its JSON text, parsed without float
    conversion so the comparison sees the server's own digits."""
    root = json.loads(text, parse_float=str)
    return {r["index"]: r["relevance_score"] for r in root["results"]}, root.get("usage")


def requests(sets):
    for name in sets:
        pairs = json.loads((GOLDENS / name / "pairs.json").read_text())
        groups = OrderedDict()
        for pair in pairs:
            groups.setdefault(pair["set"], []).append(pair)
        for query_set, members in groups.items():
            body = {
                "query": members[0]["query"],
                "instruction": members[0]["instruction"],
                "documents": [p["document"] for p in members],
                "truncate": True,
            }
            yield f"{name}/{query_set}", "/v1/rerank", body
            if name == "g120" and query_set == next(iter(groups)):
                reversed_body = dict(body, documents=body["documents"][::-1])
                yield f"{name}/{query_set}/reversed", "/v1/rerank", reversed_body
                for i, document in enumerate(body["documents"][:4]):
                    yield f"{name}/{query_set}/alone{i}", "/v1/rerank", dict(body, documents=[document])
                yield f"{name}/{query_set}/default-instruction", "/v1/rerank", {
                    k: v for k, v in body.items() if k != "instruction"
                }
                yield f"{name}/{query_set}/v2", "/v2/rerank", body


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--a", required=True, help="base URL of the first server")
    parser.add_argument("--b", required=True, help="base URL of the second server")
    parser.add_argument("--model", default="qwen3-reranker-0.6b")
    parser.add_argument("--sets", default="g120,g40,long")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    failures = 0
    compared = 0
    for label, path, body in requests(args.sets.split(",")):
        body = dict(body, model=args.model)
        status_a, text_a = post(args.a, path, body, args.timeout)
        status_b, text_b = post(args.b, path, body, args.timeout)
        if status_a != 200 or status_b != 200:
            print(f"FAIL  {label}: HTTP {status_a} / {status_b}: {text_a[:200]} | {text_b[:200]}")
            failures += 1
            continue
        (a, usage_a), (b, usage_b) = scores(text_a), scores(text_b)
        differing = [i for i in sorted(set(a) | set(b)) if a.get(i) != b.get(i)]
        compared += len(a)
        if differing or usage_a != usage_b:
            failures += 1
            first = differing[0] if differing else None
            print(
                f"FAIL  {label}: {len(differing)} of {len(a)} scores differ"
                + (f" (index {first}: {a.get(first)} vs {b.get(first)})" if differing else "")
                + ("" if usage_a == usage_b else f"; usage {usage_a} vs {usage_b}")
            )
        else:
            print(f"SAME  {label}: {len(a)} scores")
    print(f"{'FAIL' if failures else 'PASS'}: {compared} scores compared, {failures} requests differ")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
