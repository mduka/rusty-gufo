#!/usr/bin/env bash
# Builds the C++ dump programs here against a Gufo v0.40.0 source tree built
# with its release preset (docs/development/PARITY.md, "The C++ reference"):
# each compiles with the flags of minimax_h3/generation.cpp and links with the
# gufo binary's link line, which holds both MiniMax H3 archives. The pinned
# source manifest and keyframe PNG of UPSTREAM are compiled in as defaults
# (GUFO_H3_SOURCE_MANIFEST and --png override them at run time). The programs
# land in the current directory; with no PROGRAM, all six are built.
#   ./build.sh UPSTREAM [PROGRAM...]   e.g. ./build.sh ~/gufo cpp_host_dump
set -euo pipefail
O=${1:?usage: $0 UPSTREAM [PROGRAM...]}; shift
[ $# -gt 0 ] || set -- cpp_host_dump cpp_prompt_dump cpp_keyframe_dump \
  cpp_block_dump cpp_denoiser_dump cpp_vae_dump
B=$O/build/release
here=$(cd "$(dirname "$0")" && pwd)
out=$PWD
flags=$(python3 - "$B" <<'PY'
import json, shlex, sys
for entry in json.load(open(sys.argv[1] + '/compile_commands.json')):
    if entry['file'].endswith('minimax_h3/generation.cpp'):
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
manifest=$O/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
png=$O/tests/fixtures/minimax_h3/video-vae-encoder-keyframe-512.png
define="$(printf '%q' "-DH3_DUMP_SOURCE_MANIFEST=\"$manifest\"") \
$(printf '%q' "-DH3_DUMP_KEYFRAME_PNG=\"$png\"")"
for program in "$@"; do
  eval /usr/bin/c++ "$flags" "$define" -I "$here" -O2 \
    -c "$here/$program.cpp" -o "$out/$program.o"
  (cd "$B" && eval "${ROCM_PATH:-/opt/rocm/core-10.1}/llvm/bin/clang++" "$link_flags" \
    "$out/$program.o" -o "$out/$program" "$extra" "$libraries")
  echo "built $program"
done
