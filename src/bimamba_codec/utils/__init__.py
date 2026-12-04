"""Generic engineering integrity utilities.

These helpers are deliberately independent of scientific configuration, data,
model, entropy, codec, and training-state modules.
"""

from .hashing import (
    EngineeringHashError,
    canonical_json_bytes,
    canonical_sha256,
    require_sha256,
    sha256_bytes,
    sha256_file,
)

__all__ = [
    "EngineeringHashError",
    "canonical_json_bytes",
    "canonical_sha256",
    "require_sha256",
    "sha256_bytes",
    "sha256_file",
]
