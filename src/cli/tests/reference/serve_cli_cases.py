"""Re-record tests/fixtures/serve_cli_cases.json from a gufo binary.

Usage: serve_cli_cases.py <gufo> <fixtures-dir>

Replays each case's arguments after `gufo serve` and its environment as
cli_parity.py runs its probes (empty directories, stdin from /dev/null, a
timeout), and stores the exit code, stderr and stdout; a stdout equal to a
help text of <fixtures-dir>/cli_parity is stored as `@help:<parser>`. The
startup log lines (`<date> <time> [LEVEL] [component] event=...`) that Gufo
writes before the checks after the parser are left out: they carry the time
and the GPU queue census, and are not part of the command line's contract.
Record with Gufo's C++ binary of the synced version (v0.40.0, whose parser
is gufo-cli); `cargo test -p gufo --test cli_parity` replays the cases
against rusty-gufo.
"""

import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cli_parity  # noqa: E402

LOG_LINE = re.compile(r"(?m)^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[[A-Z]+\] \[[^]]+\] .*\n")


def main():
    binary, fixtures = sys.argv[1], Path(sys.argv[2])
    path = fixtures / "serve_cli_cases.json"
    cases = json.loads(path.read_text(encoding="utf-8"))
    helps = {name: cli_parity.help_path(fixtures / "cli_parity", name)
             .read_text(encoding="utf-8") for name in cli_parity.PARSERS}
    with tempfile.TemporaryDirectory(prefix="gufo-serve-cases-") as root:
        runner = cli_parity.Runner(binary, root)
        base = dict(runner.env)
        lines = []
        for case in cases:
            runner.env = {**base, **case.get("env", {})}
            result = runner.run(["serve", *case["args"]])
            if result["exit"] == "timeout":
                raise SystemExit(f"case timed out: {case['args']}")
            stored = cli_parity.normalize(result, helps)
            if isinstance(stored["stderr"], str):
                stored["stderr"] = LOG_LINE.sub("", stored["stderr"])
            record = {"args": case["args"]}
            if case.get("env"):
                record["env"] = case["env"]
            record.update(stored)
            lines.append(json.dumps(record, ensure_ascii=False))
        leftovers = runner.leftovers()
        if leftovers:
            raise SystemExit(f"cases wrote files: {leftovers}")
    path.write_text("[\n" + ",\n".join(lines) + "\n]\n", encoding="utf-8")
    print(f"Recorded {len(lines)} serve cases.")


if __name__ == "__main__":
    main()
