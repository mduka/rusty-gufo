#!/usr/bin/env bash
# Cargo's rustc wrapper (`build.rustc-wrapper` in .cargo/config.toml): cargo
# runs `rustc-wrapper.sh RUSTC ARGS...`. Every crate compiles with its
# arguments unchanged except symphonia-bundle-flac, which also gets
# `-C llvm-args=-slp-vectorize-hor=false`. For x86-64-v3, LLVM's SLP
# vectorizer turns that crate's LPC predictor, a dot product inside a
# recurrence (each sample needs the one just written), into 256-bit multiplies
# and a horizontal sum on the loop-carried chain, and FLAC decoding ran 1.6 to
# 1.7 times slower than the scalar code (docs/development/OPTIMIZATIONS.md,
# B3). Integer code: the decoded samples do not change. RUSTC_WRAPPER in the
# environment (sccache, say) replaces this script. Bash, not sh: dash drops
# environment variables whose names are not shell identifiers, among them
# Cargo's CARGO_BIN_EXE_<binary> for binaries with a hyphen in their name.
rustc=$1
shift
previous=
for argument in "$@"; do
    case $previous/$argument in
    --crate-name/symphonia_bundle_flac | */--crate-name=symphonia_bundle_flac)
        exec "$rustc" "$@" -C llvm-args=-slp-vectorize-hor=false
        ;;
    esac
    previous=$argument
done
exec "$rustc" "$@"
