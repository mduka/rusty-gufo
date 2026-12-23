#!/usr/bin/env python3
"""Execute a reviewed LLM impact plan; retain every group's evidence."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TAIL_LINES = 40


def tail(path, lines=TAIL_LINES):
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def suite_failures(group_output):
    failures = {}
    for path in sorted(group_output.glob("*.json")):
        if path.name == "report.json":
            continue
        try:
            suites = json.loads(path.read_text()).get("suites", {})
        except (OSError, ValueError, AttributeError):
            continue
        for name, result in suites.items():
            if isinstance(result, dict) and result.get("status") == "failed":
                failures[name] = str(result.get("error") or "failed")
    return failures


def failure_report(log, group_output):
    """Explain a failed group: run and suite errors, then a short log tail."""
    try:
        error = json.loads((group_output / "report.json").read_text()).get("error")
    except (OSError, ValueError):
        error = None
    failures = suite_failures(group_output)
    log_tail = tail(log, 15 if failures else TAIL_LINES)
    server_log = group_output / "server.log"
    # Suite errors explain most failures; the server log matters when it never served.
    if server_log.exists() and not failures:
        log_tail += "\n--- server.log ---\n" + tail(server_log)
    return {"error": error, "failures": failures, "log_tail": log_tail}


def remove_disk_caches(group_output):
    # Each group's disk cache can reach 8 GiB; reports and logs stay.
    for path in sorted(group_output.rglob("disk"), reverse=True):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)


# Each model's files under --weights (its Hugging Face repository layout, the
# DFlash2 drafter beside them as in the README quickstart) and the sampling
# defaults its responses are checked against. `suites` limits a model to the
# suites Gufo qualifies it with, `thinking_off_reasons` marks one that may
# think with thinking off (thinking.py), and `settings` replaces a
# configuration's settings for it.
LAYOUTS = {
    "flash-next-q4": {
        "model": "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        "mtp": "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        "dflash2": "Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf",
        "sampling": "qwen38",
    },
    "qwen4-35b-a3b-q4": {
        "model": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "mtp": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "dflash2": "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
        "sampling": "provider",
    },
    "nemochonk-nano": {
        "model": "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf",
        "mtp": "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "sampling": "provider",
        "thinking_off_reasons": True,
        "settings": {"cache-pressure": {"cache_ram_bytes": 1024**3}},
        "suites": ("logprobs", "discovery", "messages-image-counts", "responses", "stops",
                   "structured", "tool-history", "messages-tools", "tool-choice-cache",
                   "tool-type-unions", "tool-schema-edges", "tool-parameter-order", "tool-agent",
                   "sampling-defaults", "state-edges", "prefill-scheduling", "long-context",
                   "cache-edits", "cache-depth", "cache-concurrency", "cache-bridge", "cache"),
    },
}


def command(group, binary, weights, output):
    profile = group["profile"]
    model, mode = profile.split("/")
    layout = LAYOUTS.get(model)
    if layout is None or (mode != "off" and mode not in layout):
        raise ValueError("Cluster executor only supports Flash-Next, Qwen4 35B-A3B and "
                         "NemoChonk Nano: " + profile)
    settings = {**group["settings"], **layout.get("settings", {}).get(group["configuration"], {})}
    args = [sys.executable, str(HERE / "run.py"), "--output", str(output),
            "--sampling-preset", layout["sampling"], "--expected-input-modalities", "text,image",
            "--startup-timeout", "600", "--record-baseline"]
    if layout.get("thinking_off_reasons"):
        args += ["--thinking-off-reasons"]
    for suite in group["suites"]:
        args += ["--suite", suite]
    draft = (["--dflash-model", str(weights / layout["dflash2"])] if mode == "dflash2" else
             ["--mtp-model", str(weights / layout["mtp"])])
    args += ["--", str(binary), "serve", "llm", "--model", str(weights / layout["model"]),
             "--mmproj", str(weights / "mmproj-BF16.gguf"), *draft,
             "--speculative", mode,
             "--context", str(settings["context"]), "--sessions", str(settings["sessions"])]
    if "cache_ram_bytes" in settings:
        args += ["--cache-ram-bytes", str(settings["cache_ram_bytes"])]
    return args


def servers(group, manifest):
    """Gufo's server split (`devlab_plan.shard`): suites that read server-wide
    cache state get a server of their own (`"isolation": "server"`) or share
    one with their pool (another name); the rest share one. Suites the
    model's layout leaves out are dropped."""
    allowed = LAYOUTS.get(group["profile"].split("/")[0], {}).get("suites")
    if allowed is not None:
        group = {**group, "suites": [suite for suite in group["suites"] if suite in allowed]}
        if not group["suites"]:
            return []
    isolation = {name: suite.get("isolation", "shared")
                 for name, suite in manifest["suites"].items()}
    shared = [suite for suite in group["suites"] if isolation.get(suite, "shared") == "shared"]
    parts = ([shared] if shared else []) + [
        [suite] for suite in group["suites"] if isolation.get(suite) == "server"]
    for pool in sorted({isolation[suite] for suite in group["suites"]
                        if isolation.get(suite, "shared") not in ("shared", "server")}):
        parts.append([suite for suite in group["suites"] if isolation.get(suite) == pool])
    if len(parts) == 1:
        return [group]
    return [{**group, "suites": suites, "server": number}
            for number, suites in enumerate(parts, 1)]


def execute(plan, binary, weights, output, manifest=None):
    manifest = manifest or json.loads((HERE / "impact.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for group in (server for group in plan["groups"] for server in servers(group, manifest)):
        name = group["profile"].replace("/", "-") + "-" + group["configuration"]
        if group.get("server"):
            name += "-" + str(group["server"])
        args = command(group, binary, weights, output / name)
        print("Running", name, ":", ", ".join(group["suites"]), flush=True)
        log_path = output / (name + ".log")
        with log_path.open("w") as log:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT)
        row = {"profile": group["profile"], "configuration": group["configuration"],
               "suites": group["suites"], "exit_code": result.returncode,
               "status": "passed" if result.returncode == 0 else "failed",
               "command": args}
        if result.returncode:
            row.update(failure_report(log_path, output / name))
        remove_disk_caches(output / name)
        rows.append(row)
    report = {"status": "failed" if any(row["exit_code"] for row in rows) else
              ("passed" if rows else "no-functional-impact"),
              "scope": "Selected LLM candidate correctness",
              "timing_qualification": "not performed; --record-baseline captures observations",
              "tier": plan.get("tier", "full"), "release_only": plan.get("release_only", []),
              "groups": rows, "deferred": plan["deferred"],
              "out_of_scope": plan["out_of_scope"], "obligations": plan["obligations"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(report["status"] == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return execute(json.loads(args.plan.read_text()), args.binary.resolve(),
                   args.weights.resolve(), args.output.resolve())


if __name__ == "__main__":
    sys.exit(main())
