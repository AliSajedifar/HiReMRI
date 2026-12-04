"""PyTorch build provenance kept separate from model graph identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch

from bimamba_codec.utils.hashing import canonical_sha256

FRAMEWORK_BUILD_IDENTITY_ABI: Final = "bimamba-framework-build-identity-v1"


@dataclass(frozen=True, slots=True)
class FrameworkBuildIdentity:
    """Canonical PyTorch build identity with no graph or site metadata."""

    abi: str
    framework: str
    pytorch_version: str
    pytorch_git_revision: str | None
    pytorch_cuda_build: str | None
    framework_build_sha256: str

    def payload(self) -> dict[str, object]:
        return {
            "abi": self.abi,
            "framework": self.framework,
            "pytorch_version": self.pytorch_version,
            "pytorch_git_revision": self.pytorch_git_revision,
            "pytorch_cuda_build": self.pytorch_cuda_build,
        }

    def validate(self) -> None:
        if self.abi != FRAMEWORK_BUILD_IDENTITY_ABI:
            raise ValueError("framework build identity ABI mismatch")
        if self.framework != "pytorch":
            raise ValueError("framework build identity must describe PyTorch")
        if not self.pytorch_version:
            raise ValueError("PyTorch version cannot be empty")
        if self.framework_build_sha256 != canonical_sha256(self.payload()):
            raise ValueError("framework build identity hash mismatch")


def build_framework_build_identity(
    *,
    pytorch_version: str,
    pytorch_git_revision: str | None,
    pytorch_cuda_build: str | None,
) -> FrameworkBuildIdentity:
    """Build one canonical framework identity from explicit provenance values."""

    body: dict[str, object] = {
        "abi": FRAMEWORK_BUILD_IDENTITY_ABI,
        "framework": "pytorch",
        "pytorch_version": pytorch_version,
        "pytorch_git_revision": pytorch_git_revision,
        "pytorch_cuda_build": pytorch_cuda_build,
    }
    identity = FrameworkBuildIdentity(
        abi=FRAMEWORK_BUILD_IDENTITY_ABI,
        framework="pytorch",
        pytorch_version=pytorch_version,
        pytorch_git_revision=pytorch_git_revision,
        pytorch_cuda_build=pytorch_cuda_build,
        framework_build_sha256=canonical_sha256(body),
    )
    identity.validate()
    return identity


def capture_framework_build_identity() -> FrameworkBuildIdentity:
    """Capture PyTorch build metadata without querying devices or hardware."""

    return build_framework_build_identity(
        pytorch_version=torch.__version__,
        pytorch_git_revision=torch.version.git_version,
        pytorch_cuda_build=torch.version.cuda,
    )
