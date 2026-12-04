"""Fail-closed assessment of legacy model state without checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import NoReturn

import torch.nn as nn
from torch import Tensor

LEGACY_STATE_ABI = "legacy-hyperprior3d-v1"


class LegacyStateMigrationError(ValueError):
    """Raised when legacy state is offered to the non-equivalent joint model."""


@dataclass(frozen=True, slots=True)
class StateShapeMismatch:
    name: str
    legacy_shape: tuple[int, ...]
    target_shape: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class LegacyStateAssessment:
    legacy_abi: str
    legacy_abi_sha256: str
    recognized_legacy_abi: bool
    same_name_and_shape: tuple[str, ...]
    shape_incompatible: tuple[StateShapeMismatch, ...]
    missing_legacy_keys: tuple[str, ...]
    unexpected_legacy_keys: tuple[str, ...]
    target_only_keys: tuple[str, ...]
    loading_authorized: bool = False


def _add_conv(
    result: dict[str, tuple[int, ...]],
    prefix: str,
    out_channels: int,
    in_channels: int,
    kernel: int,
) -> None:
    result[f"{prefix}.weight"] = (out_channels, in_channels, kernel, kernel, kernel)
    result[f"{prefix}.bias"] = (out_channels,)


def legacy_state_shapes() -> dict[str, tuple[int, ...]]:
    """Return the exact protected legacy state ABI without importing legacy code."""

    result: dict[str, tuple[int, ...]] = {"z_log_scale": (1, 96, 1, 1, 1)}
    for index, (out_channels, in_channels) in enumerate(
        ((64, 1), (64, 64), (128, 64), (128, 128), (128, 128))
    ):
        _add_conv(result, f"g_a.{index}.conv", out_channels, in_channels, 3)
    for index, (out_channels, in_channels) in enumerate(
        ((128, 128), (128, 128), (64, 128), (64, 64), (1, 64))
    ):
        _add_conv(result, f"g_s.{index}.conv", out_channels, in_channels, 3)
    for index, (out_channels, in_channels) in enumerate(((96, 128), (96, 96), (96, 96))):
        _add_conv(result, f"h_a.{index}.conv", out_channels, in_channels, 3)
    for index in range(4):
        _add_conv(result, f"h_s.{index}.conv", 96, 96, 3)
    _add_conv(result, "y_param", 256, 96, 1)
    return dict(sorted(result.items()))


def legacy_state_abi_sha256() -> str:
    payload = {
        "abi": LEGACY_STATE_ABI,
        "state_shapes": {name: list(shape) for name, shape in legacy_state_shapes().items()},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def assess_legacy_state(
    state: Mapping[str, Tensor],
    target: nn.Module,
    *,
    declared_abi: str | None,
) -> LegacyStateAssessment:
    if declared_abi != LEGACY_STATE_ABI:
        raise LegacyStateMigrationError(
            f"legacy state ABI must be explicitly declared as {LEGACY_STATE_ABI!r}"
        )
    expected = legacy_state_shapes()
    observed = {name: tuple(int(value) for value in tensor.shape) for name, tensor in state.items()}
    missing = tuple(sorted(set(expected) - set(observed)))
    unexpected = tuple(sorted(set(observed) - set(expected)))
    wrong_legacy_shape = {
        name for name in set(expected) & set(observed) if expected[name] != observed[name]
    }
    recognized = not missing and not unexpected and not wrong_legacy_shape

    target_shapes = {
        name: tuple(int(value) for value in tensor.shape)
        for name, tensor in target.state_dict().items()
    }
    common = set(observed) & set(target_shapes)
    same = tuple(sorted(name for name in common if observed[name] == target_shapes[name]))
    incompatible = tuple(
        StateShapeMismatch(name, observed[name], target_shapes[name])
        for name in sorted(common)
        if observed[name] != target_shapes[name]
    )
    target_only = tuple(sorted(set(target_shapes) - set(observed)))
    return LegacyStateAssessment(
        legacy_abi=LEGACY_STATE_ABI,
        legacy_abi_sha256=legacy_state_abi_sha256(),
        recognized_legacy_abi=recognized,
        same_name_and_shape=same,
        shape_incompatible=incompatible,
        missing_legacy_keys=missing,
        unexpected_legacy_keys=unexpected,
        target_only_keys=target_only,
    )


def load_legacy_state(
    state: Mapping[str, Tensor],
    target: nn.Module,
    *,
    declared_abi: str | None,
) -> NoReturn:
    assessment = assess_legacy_state(state, target, declared_abi=declared_abi)
    raise LegacyStateMigrationError(
        "legacy Hyperprior3D is intentionally non-equivalent to the joint C=4 model; "
        "silent or partial state loading is forbidden "
        f"(recognized={assessment.recognized_legacy_abi}, "
        f"same_shape={len(assessment.same_name_and_shape)}, "
        f"shape_incompatible={len(assessment.shape_incompatible)}, "
        f"target_only={len(assessment.target_only_keys)})"
    )
