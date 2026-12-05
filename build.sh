#!/usr/bin/env bash
# Build the NVParadise native executable.
#
# Needs: Linux x86_64, Python 3.10+, musl-tools (musl-gcc), network access for
# the first build, and about 5 GiB free. Pinned build inputs are taken from
# $NVPARADISE_BUILD_INPUTS, else build-inputs/ next to this script, else
# ../NVParadise-maintainer/build-inputs. Anything missing is downloaded (NVIDIA and
# EFI inputs), copied from vendor/, or rebuilt from the plain sources in
# vendor/src/, and verified by `make inputs` (tools/fetch_build_inputs.py).
set -euo pipefail
cd "$(dirname "$0")"

missing=()
command -v python3 >/dev/null || missing+=("python3 (3.10+)")
command -v musl-gcc >/dev/null || missing+=("musl-tools (musl-gcc)")
if [ "${#missing[@]}" -gt 0 ]; then
    echo "build.sh: missing prerequisites: ${missing[*]}" >&2
    echo "  Debian/Ubuntu: sudo apt-get install -y musl-tools" >&2
    exit 1
fi

if [ -z "${NVPARADISE_BUILD_INPUTS:-}" ]; then
    if [ -d build-inputs ]; then
        export NVPARADISE_BUILD_INPUTS="$PWD/build-inputs"
    elif [ -d ../NVParadise-maintainer/build-inputs ]; then
        export NVPARADISE_BUILD_INPUTS="$PWD/../NVParadise-maintainer/build-inputs"
    fi
fi
if [ -n "${NVPARADISE_BUILD_INPUTS:-}" ]; then
    echo "build.sh: using build inputs at $NVPARADISE_BUILD_INPUTS"
else
    echo "build.sh: no build inputs yet; 'make executable' downloads and" \
         "verifies them into build-inputs/ (about 700 MB)."
fi

echo "build.sh: running the test suite first"
make test

echo "build.sh: building the native executable"
make executable

echo "build.sh: verifying the release"
make check-release

echo "build.sh: done"
ls -lh dist/nvparadise
sha256sum dist/nvparadise
./dist/nvparadise --version
