#!/usr/bin/env bash
# Usage: bash scripts/install.sh [--rebuild] [TARGET] from a host shell with pip.
set -euo pipefail
cd "$(dirname "$0")/.."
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
target="${1-.venv}"
[[ "$target" == /* ]] || target="$PWD/$target"
while [[ "$target" != / && "$target" == */ ]]; do target="${target%/}"; done
py="$target/bin/python"
marker="$target/.hiremri-pc96"
if "$rebuild"; then
    if [[ -L "$target" || -L "$marker" || ! -f "$marker" || ! -f "$target/pyvenv.cfg" ||
          ! -x "$py" || "$(<"$marker")" != "$PWD" ]]; then
        echo "Rebuild requires an environment provisioned by this checkout." >&2
        exit 1
    fi
elif [[ -e "$target" || -L "$target" ]]; then
    echo "Choose a fresh target, e.g. bash scripts/install.sh local/pc96-next" >&2
    exit 1
fi
tools="$(mktemp -d)"
trap 'rm -rf -- "$tools"' EXIT
printf '%s\n' 'uv==0.11.6 --hash=sha256:0b096311b2743b228df911a19532b3f18fa420bf9530547aecd6a8e04bbfaccd' > "$tools/uv.txt"
python3 -m pip --isolated install --disable-pip-version-check --quiet --only-binary=:all: \
    --no-deps --require-hashes --target "$tools" -r "$tools/uv.txt"
uv="$tools/bin/uv"
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 UV_NO_CONFIG=1
if ! "$rebuild"; then
    mkdir -p -- "$(dirname "$target")"
    "$uv" venv --managed-python --python 3.11.14 "$target"
    "$uv" pip install --python "$py" --only-binary :all: --no-deps --require-hashes -r requirements-l4.txt
    # Allow a package-only retry even if building or final qualification fails.
    printf '%s\n' "$PWD" > "$marker"
fi
# Build the working sources, including uncommitted edits, without old build/
# objects or a cached wheel. Keep the environment at its final path throughout.
stage="$tools/project"
mkdir "$stage"
cp -- pyproject.toml setup.py README.md LICENSE "$stage/"
find src -type f \( -name '*.py' -o -name '*.cpp' -o -name '*.json' \) \
    -exec cp --parents -t "$stage" -- {} +
"$uv" pip install --python "$py" --no-cache --reinstall --no-build-isolation --no-deps "$stage"
"$uv" pip check --python "$py"
"$py" -I -c 'from pathlib import Path
import hiremri
from hiremri import native, models
device = models.configure()
print("Installed HiReMRI package at", Path(hiremri.__file__).resolve().parent)
print("PC96 runtime qualified on NVIDIA L4", device)'
