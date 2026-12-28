"""Provision explicitly. No network calls on either inference path."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from .common import need, pin, sha

MANIFEST = json.loads(Path(__file__).with_name("assets.json").read_bytes())
MODEL = "model.safetensors"
TABLES = "pc96-tables-v1.bin"


def _read(path, spec):
    need(
        path.is_file() and path.stat().st_size == spec["bytes"],
        f"Missing or wrong length for {path.name}",
    )
    raw = path.read_bytes()
    need(pin(raw) == spec, f"Checksum mismatch for {path.name}")
    return raw


def verified(folder):
    return {
        name: _read(Path(folder) / name, info)
        for name, info in MANIFEST["files"].items()
    }


def fetch(output):
    """Fetch only pinned assets. Never overwrite a corrupt or unrelated file."""
    import time
    import urllib.request
    import urllib.error

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    for name, spec in MANIFEST["files"].items():
        target = folder / name
        if target.exists() or target.is_symlink():
            _read(target, spec)
            continue
        url = f"https://huggingface.co/{MANIFEST['repository']}/resolve/{MANIFEST['revision']}/{name}"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as response:
                    body = response.read(spec["bytes"] + 1)
                need(pin(body) == spec, f"Invalid download for {name}")
                break
            except (OSError, urllib.error.URLError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            path = Path(temp) / name
            path.write_bytes(body)
            _read(path, spec)
            os.link(path, target)
    verified(folder)
    return MANIFEST


def tables(raw):
    """Fixed little-endian arrays and the two serialized empirical frequency banks."""
    need(raw[:8] == b"HRTAB01\n", "Unsupported tables version")
    pos = 8
    sections = {}
    for entry in MANIFEST["sections"]:
        stop = pos + entry["bytes"]
        field = raw[pos:stop]
        need(
            len(field) == entry["bytes"] and sha(field) == entry["sha256"],
            "Table section mismatch",
        )
        sections[entry["name"]] = field
        pos = stop
    need(pos == len(raw), "Trailing data in shared tables")
    return sections
