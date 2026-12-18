#!/usr/bin/env bash
# Builds the Inkling 2 dump programs, PROGRAM.cpp beside this script or Gufo's
# own src/models/inkling2/tests/oracle/PROGRAM.cpp (oracle), against a Gufo
# v0.43.0 source tree built with its release preset (the fixtures in use come
# from it; docs/development/PARITY.md, "The C++ reference"):
# each compiles with the flags of the model's runner.cpp and links with the
# gufo binary's link line. The programs land in the current directory.
#   ./build.sh UPSTREAM PROGRAM...   e.g. ./build.sh ~/gufo oracle
set -euo pipefail
O=${1:?usage: $0 UPSTREAM PROGRAM...}; shift
B=$O/build/release
here=$(cd "$(dirname "$0")" && pwd)
out=$PWD
flags=$(python3 - "$B" <<'PY'
import json, shlex, sys
for entry in json.load(open(sys.argv[1] + '/compile_commands.json')):
    if entry['file'].endswith('inkling2/runner.cpp'):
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
  [ -e "$source" ] || source=$O/src/models/inkling2/tests/oracle/$program.cpp
  eval /usr/bin/c++ "$flags" -O2 -c "$source" -o "$out/$program.o"
  (cd "$B" && eval "${ROCM_PATH:-/opt/rocm/core-10.1}/llvm/bin/clang++" "$link_flags" \
    "$out/$program.o" -o "$out/$program" "$extra" "$libraries")
  echo "built $program"
done
