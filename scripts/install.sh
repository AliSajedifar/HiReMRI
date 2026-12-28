#!/usr/bin/env bash
# Build the native kernels into a fresh environment. No Colab Python/kernel changes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "This lock requires Linux x86_64." >&2
    exit 1
fi
command -v g++ >/dev/null
command -v python3 >/dev/null
target="$PWD/.venv"
if [[ -e "$target" || -L "$target" ]]; then
    echo "Use a fresh checkout without .venv." >&2
    exit 1
fi
tools="$(mktemp -d)"
trap 'rm -rf -- "$tools"' EXIT
printf '%s\n' 'uv==0.11.6 --hash=sha256:0b096311b2743b228df911a19532b3f18fa420bf9530547aecd6a8e04bbfaccd' > "$tools/uv.txt"
python3 -m pip --isolated install --disable-pip-version-check --quiet --only-binary=:all: \
    --no-deps --require-hashes --target "$tools" -r "$tools/uv.txt"
uv="$tools/bin/uv"
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 UV_NO_CONFIG=1
"$uv" venv --managed-python --python 3.11.14 "$target"
py="$target/bin/python"
"$uv" pip install --python "$py" --only-binary :all: --no-deps --require-hashes -r requirements-l4.txt
"$uv" pip install --python "$py" --no-build-isolation --no-deps .
"$uv" pip check --python "$py"
"$py" -I -c 'from hiremri import native, models; models.configure(); print("PC96 ready on NVIDIA L4")'
