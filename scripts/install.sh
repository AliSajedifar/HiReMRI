#!/usr/bin/env bash
# Usage: bash scripts/install.sh [--rebuild] [TARGET] from a host shell with pip.
set -euo pipefail
unset CDPATH
cd -P -- "$(dirname -- "$0")/.."
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "This lock requires Linux x86_64." >&2
    exit 1
fi
command -v g++ >/dev/null
command -v python3 >/dev/null
rebuild=false
if [[ "${1-}" == --rebuild ]]; then
    rebuild=true
    shift
fi
if (( $# > 1 )) || [[ -z "${1-.venv}" || "${1-}" == -* ]]; then
    echo "Usage: bash scripts/install.sh [--rebuild] [TARGET]" >&2
    exit 2
fi

fresh_target() {
    echo "$1. Choose a fresh target outside src/, e.g. bash scripts/install.sh local/pc96-next" >&2
    exit 1
}

# Resolve parent aliases first, leaving even a dangling final symlink visible.
requested="${1-.venv}"
parent="$(realpath -m -- "$(dirname -- "$requested")")"
leaf="$(basename -- "$requested")"
if [[ "$leaf" == . || "$leaf" == .. || "$leaf" == / || -L "$parent/$leaf" ]]; then
    fresh_target "Expected a named environment directory without a final symlink"
fi
target="$(realpath -m -- "$parent/$leaf")"
source_root="$(realpath -e -- src)"
temp_root="$(realpath -e -- "${TMPDIR:-/tmp}")"
if [[ "$target" == "$source_root" || "$target" == "$source_root/"* ]]; then
    fresh_target "The target resolves inside the source tree"
fi
if [[ "$temp_root" == "$source_root" || "$temp_root" == "$source_root/"* ]]; then
    echo "Set TMPDIR to a directory outside src/ before installing." >&2
    exit 1
fi
if ! "$rebuild" && [[ -e "$target" || -L "$target" ]]; then
    fresh_target "The target already exists"
fi

tools="$(mktemp -d -- "$temp_root/hiremri.XXXXXXXXXX")"
trap 'rm -rf -- "$tools"' EXIT
# Hash and install the very same lock snapshot.
cp -- requirements-l4.txt "$tools/"
lock="$(sha256sum < "$tools/requirements-l4.txt")"
version=3.11.14
uv_pin='uv==0.11.6 --hash=sha256:0b096311b2743b228df911a19532b3f18fa420bf9530547aecd6a8e04bbfaccd'
py="$target/bin/python"
marker="$target/.hiremri-pc96"
printf 'checkout=%s\ntarget=%s\ncpython=%s\nlock_sha256=%s\n%s\n' \
    "$PWD" "$target" "$version" "${lock%% *}" "$uv_pin" > "$tools/provisioning"

check_interpreter() {
    "$py" -I -B -c 'import platform, sys
from pathlib import Path
sys.exit(0 if sys.implementation.name == "cpython"
         and platform.python_version() == sys.argv[1]
         and sys.prefix != sys.base_prefix
         and Path(sys.prefix).resolve() == Path(sys.argv[2]) else 1)' "$version" "$target" ||
        fresh_target "The environment requires CPython $version at its original path"
}

if "$rebuild"; then
    if [[ -L "$marker" || ! -f "$marker" || ! -f "$target/pyvenv.cfg" || ! -x "$py" ]] ||
        ! cmp -s -- "$tools/provisioning" "$marker"; then
        fresh_target "No matching provisioning record for this checkout, target, Python, uv and wheel lock"
    fi
    check_interpreter
fi

printf '%s\n' "$uv_pin" > "$tools/uv.txt"
python3 -m pip --isolated install --disable-pip-version-check --quiet --only-binary=:all: \
    --no-deps --require-hashes --target "$tools" -r "$tools/uv.txt"
uv="$tools/bin/uv"
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 UV_NO_CONFIG=1
if ! "$rebuild"; then
    mkdir -p -- "$parent"
    mkdir -- "$target" || fresh_target "Cannot create a new environment directory"
    "$uv" venv --managed-python --python "$version" "$target"
    check_interpreter
    "$uv" pip install --python "$py" --only-binary :all: --no-deps --require-hashes -r "$tools/requirements-l4.txt"
    # Permit a package-only retry even after a build or qualification failure.
    cp -- "$tools/provisioning" "$marker"
fi

# Match setuptools' regular-package discovery. Copy working files without
# descending into virtual environments, build products or unrelated directories.
stage="$tools/project"
mkdir "$stage"
cp -- pyproject.toml setup.py README.md LICENSE "$stage/"
stage_packages() {
    local package
    for package in "$1"/*; do
        [[ -d "$package" && ! -L "$package" && -f "$package/__init__.py" &&
           ! -e "$package/pyvenv.cfg" ]] || continue
        cp --parents -t "$stage" -- "$package"/*.py
        stage_packages "$package"
    done
}
stage_packages src
cp --parents -t "$stage" -- src/hiremri/assets.json src/bimamba_codec/codec/*.json \
    src/hiremri/cpp/{ctx10,forward,rans,causal}.cpp
"$uv" pip install --python "$py" --no-cache --reinstall --no-build-isolation --no-deps "$stage"
"$uv" pip check --python "$py"
"$py" -I -c 'from pathlib import Path
import hiremri
from hiremri import native, models
device = models.configure()
print("Installed HiReMRI package at", Path(hiremri.__file__).resolve().parent)
print("PC96 runtime qualified on NVIDIA L4", device)'
