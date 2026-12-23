#!/usr/bin/env bash
# Builds the NemoChonk Nano reference programs, PROGRAM.cpp beside this script
# or Gufo's own below src/models/nemochonk_nano/tests (nemochonk_tokenize_tool,
# oracle/nemochonk_oracle, cache/nemochonk_cache_test, ...), against a Gufo
# v0.44.0 source tree built with its release preset
# (docs/development/PARITY.md, "The C++ reference"): each compiles with the
# flags of the model's nemochonk_runner.cpp and links with the gufo binary's
# link line, so host and GPU programs build alike. The programs land in the
# current directory.
#   ./build.sh UPSTREAM PROGRAM...   e.g. ./build.sh ~/gufo nemochonk_tokenize_tool
set -euo pipefail
O=${1:?usage: $0 UPSTREAM PROGRAM...}; shift
B=$O/build/release
here=$(cd "$(dirname "$0")" && pwd)
out=$PWD
flags=$(python3 - "$B" <<'PY'
import json, shlex, sys
for entry in json.load(open(sys.argv[1] + '/compile_commands.json')):
    if entry['file'].endswith('nemochonk_nano/nemochonk_runner.cpp'):
        args, out, skip = shlex.split(entry['command'])[1:], [], False
        for arg in args:
            if skip:
                skip = False
            elif arg in ('-o', '-c'):
                skip = True
            else:
                out.append(arg)
        print(' '.join(shlex.quote(arg) for arg in out))
        break
PY
)
link=$(python3 - "$B" <<'PY'
import re, sys
ninja = open(sys.argv[1] + '/build.ninja').read()
start = ninja.index('\nbuild gufo: ')
block = ninja[start:ninja.index('\nbuild ', start + 10)]
get = lambda key: re.search(r'\n  ' + key + r' = (.*)', block).group(1)
print(get('FLAGS'), '@@', get('LINK_FLAGS'), '@@', get('LINK_LIBRARIES'))
PY
)
link_flags=${link%%@@*}; rest=${link#*@@}; extra=${rest%%@@*}; libraries=${rest#*@@}
for program in "$@"; do
  source=$here/$program.cpp
  [ -e "$source" ] || source=$(find "$O/src/models/nemochonk_nano/tests" -name "$program.cpp")
  [ -n "$source" ] || { echo "no source for $program" >&2; exit 1; }
  eval /usr/bin/c++ "$flags" -O2 -c "$source" -o "$out/$program.o"
  (cd "$B" && eval "${ROCM_PATH:-/opt/rocm/core-10.1}/llvm/bin/clang++" "$link_flags" \
    "$out/$program.o" -o "$out/$program" "$extra" "$libraries")
  echo "built $program"
done
