"""Named CPU entropy RNG streams and transactional backend scoping."""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias, TypeVar, cast

import torch
from torch import Tensor

from bimamba_codec.utils.hashing import canonical_json_bytes, canonical_sha256, is_sha256

ENTROPY_NOISE_STREAM_ABI: Final = "bimamba-entropy-noise-streams-v1"
ENTROPY_RNG_ADAPTER_ABI: Final = "bimamba-entropy-rng-adapter-v1"
ENTROPY_GENERATOR_STATE_ABI: Final = "bimamba-entropy-generator-state-v1"
ENTROPY_GENERATOR_PAIR_STATE_ABI: Final = "bimamba-entropy-generator-pair-state-v1"

Z_ENTROPY_NOISE: Final = "z_entropy_noise"
Y_ENTROPY_NOISE: Final = "y_entropy_noise"

EntropyGeneratorName: TypeAlias = Literal["z_entropy_noise", "y_entropy_noise"]
_ALLOWED_NAMES = frozenset({Z_ENTROPY_NOISE, Y_ENTROPY_NOISE})
_MAX_SEED = 1 << 63
_T = TypeVar("_T")


class EntropyRNGError(RuntimeError):
    """Raised when named entropy RNG state or scoping violates the A2 contract."""


@dataclass(frozen=True, slots=True, eq=False)
class EntropyGeneratorState:
    """Detached, hashed state for one named CPU generator."""

    abi: str
    name: EntropyGeneratorName
    device: str
    seed_derivation_abi: str
    seed_payload_sha256: str
    derived_seed: int
    successful_calls: int
    generator_state: Tensor
    generator_state_sha256: str
    state_record_sha256: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate metadata and exact bytes without mutating any RNG."""

        if self.abi != ENTROPY_GENERATOR_STATE_ABI:
            raise EntropyRNGError("entropy generator state ABI mismatch")
        _validate_name(self.name)
        if not self.device or self.device == "cuda":
            raise EntropyRNGError("entropy generator state must target an explicit device")
        _validate_seed_metadata(
            seed_derivation_abi=self.seed_derivation_abi,
            seed_payload_sha256=self.seed_payload_sha256,
            derived_seed=self.derived_seed,
        )
        if (
            isinstance(self.successful_calls, bool)
            or not isinstance(self.successful_calls, int)
            or self.successful_calls < 0
        ):
            raise EntropyRNGError("entropy generator successful-call count must be nonnegative")
        _validate_generator_state_tensor(self.generator_state)
        observed_state_hash = _generator_state_sha256(self.generator_state)
        if self.generator_state_sha256 != observed_state_hash:
            raise EntropyRNGError("entropy generator state byte hash mismatch")
        if self.state_record_sha256 != _state_record_sha256(
            name=self.name,
            device=self.device,
            seed_derivation_abi=self.seed_derivation_abi,
            seed_payload_sha256=self.seed_payload_sha256,
            derived_seed=self.derived_seed,
            successful_calls=self.successful_calls,
            generator_state_sha256=self.generator_state_sha256,
            state_size=int(self.generator_state.numel()),
        ):
            raise EntropyRNGError("entropy generator state record hash mismatch")


@dataclass(frozen=True, slots=True, eq=False)
class EntropyGeneratorPairState:
    """Detached, canonical state for the fixed z/y entropy generator pair."""

    abi: str
    adapter_abi: str
    stream_abi: str
    z_entropy_noise: EntropyGeneratorState
    y_entropy_noise: EntropyGeneratorState
    pair_state_sha256: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate both records and their fixed ordering without mutation."""

        if self.abi != ENTROPY_GENERATOR_PAIR_STATE_ABI:
            raise EntropyRNGError("entropy generator pair state ABI mismatch")
        if self.adapter_abi != ENTROPY_RNG_ADAPTER_ABI:
            raise EntropyRNGError("entropy RNG adapter ABI mismatch")
        if self.stream_abi != ENTROPY_NOISE_STREAM_ABI:
            raise EntropyRNGError("entropy noise-stream ABI mismatch")
        self.z_entropy_noise.validate()
        self.y_entropy_noise.validate()
        if self.z_entropy_noise.name != Z_ENTROPY_NOISE:
            raise EntropyRNGError("first entropy generator state must be z_entropy_noise")
        if self.y_entropy_noise.name != Y_ENTROPY_NOISE:
            raise EntropyRNGError("second entropy generator state must be y_entropy_noise")
        observed = _pair_state_sha256(
            self.z_entropy_noise.state_record_sha256,
            self.y_entropy_noise.state_record_sha256,
        )
        if self.pair_state_sha256 != observed:
            raise EntropyRNGError("entropy generator pair state hash mismatch")


@dataclass(slots=True)
class NamedEntropyGenerator:
    """One auditable name bound to one explicit CPU ``torch.Generator``."""

    name: EntropyGeneratorName
    generator: torch.Generator
    seed_derivation_abi: str
    seed_payload_sha256: str
    derived_seed: int
    successful_calls: int = 0

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_seed(
        cls,
        *,
        name: EntropyGeneratorName,
        seed_derivation_abi: str,
        seed_payload_sha256: str,
        derived_seed: int,
        device: str | torch.device = "cpu",
    ) -> NamedEntropyGenerator:
        """Construct an independent CPU generator from one derived seed."""

        _validate_seed_metadata(
            seed_derivation_abi=seed_derivation_abi,
            seed_payload_sha256=seed_payload_sha256,
            derived_seed=derived_seed,
        )
        generator = torch.Generator(device=device)
        generator.manual_seed(derived_seed)
        return cls(
            name=name,
            generator=generator,
            seed_derivation_abi=seed_derivation_abi,
            seed_payload_sha256=seed_payload_sha256,
            derived_seed=derived_seed,
        )

    def validate(self) -> None:
        """Validate live identity without consuming or changing RNG state."""

        _validate_name(self.name)
        if not isinstance(self.generator, torch.Generator):
            raise TypeError("named entropy generator must wrap torch.Generator")
        if str(self.generator.device) == "cuda":
            raise EntropyRNGError("CUDA entropy generators must bind an explicit device index")
        _validate_seed_metadata(
            seed_derivation_abi=self.seed_derivation_abi,
            seed_payload_sha256=self.seed_payload_sha256,
            derived_seed=self.derived_seed,
        )
        if (
            isinstance(self.successful_calls, bool)
            or not isinstance(self.successful_calls, int)
            or self.successful_calls < 0
        ):
            raise EntropyRNGError("entropy generator successful-call count must be nonnegative")
        _validate_generator_state_tensor(self.generator.get_state())

    def capture(self) -> EntropyGeneratorState:
        """Clone and hash the live state without advancing the generator."""

        self.validate()
        state = self.generator.get_state().detach().to(device="cpu").contiguous().clone()
        state_hash = _generator_state_sha256(state)
        record_hash = _state_record_sha256(
            name=self.name,
            device=str(self.generator.device),
            seed_derivation_abi=self.seed_derivation_abi,
            seed_payload_sha256=self.seed_payload_sha256,
            derived_seed=self.derived_seed,
            successful_calls=self.successful_calls,
            generator_state_sha256=state_hash,
            state_size=int(state.numel()),
        )
        return EntropyGeneratorState(
            abi=ENTROPY_GENERATOR_STATE_ABI,
            name=self.name,
            device=str(self.generator.device),
            seed_derivation_abi=self.seed_derivation_abi,
            seed_payload_sha256=self.seed_payload_sha256,
            derived_seed=self.derived_seed,
            successful_calls=self.successful_calls,
            generator_state=state,
            generator_state_sha256=state_hash,
            state_record_sha256=record_hash,
        )

    def restore(self, state: EntropyGeneratorState) -> None:
        """Restore one fully validated matching state."""

        self._validate_matching_state(state)
        before = self.capture()
        try:
            self._apply_validated_state(state)
        except BaseException:
            self._apply_validated_state(before)
            raise

    def _validate_matching_state(self, state: EntropyGeneratorState) -> None:
        if not isinstance(state, EntropyGeneratorState):
            raise TypeError("entropy generator restore requires EntropyGeneratorState")
        state.validate()
        if (
            state.name != self.name
            or state.device != str(self.generator.device)
            or state.seed_derivation_abi != self.seed_derivation_abi
            or state.seed_payload_sha256 != self.seed_payload_sha256
            or state.derived_seed != self.derived_seed
        ):
            raise EntropyRNGError("entropy generator restore identity mismatch")

    def _apply_validated_state(self, state: EntropyGeneratorState) -> None:
        self.generator.set_state(state.generator_state.detach().to(device="cpu").clone())
        self.successful_calls = state.successful_calls


@dataclass(slots=True)
class EntropyGeneratorPair:
    """The exact non-aliased z/y entropy generator pair."""

    z_entropy_noise: NamedEntropyGenerator
    y_entropy_noise: NamedEntropyGenerator

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate fixed names, devices, derivations, and non-aliasing."""

        if not isinstance(self.z_entropy_noise, NamedEntropyGenerator) or not isinstance(
            self.y_entropy_noise, NamedEntropyGenerator
        ):
            raise TypeError("entropy generator pair requires two named entropy generators")
        self.z_entropy_noise.validate()
        self.y_entropy_noise.validate()
        if self.z_entropy_noise.name != Z_ENTROPY_NOISE:
            raise EntropyRNGError("z stream must be named z_entropy_noise")
        if self.y_entropy_noise.name != Y_ENTROPY_NOISE:
            raise EntropyRNGError("y stream must be named y_entropy_noise")
        if self.z_entropy_noise is self.y_entropy_noise:
            raise EntropyRNGError("z and y named entropy generators must not alias")
        if self.z_entropy_noise.generator is self.y_entropy_noise.generator:
            raise EntropyRNGError("z and y torch.Generator objects must not alias")
        if self.z_entropy_noise.seed_payload_sha256 == self.y_entropy_noise.seed_payload_sha256:
            raise EntropyRNGError("z and y entropy seed derivations must be distinct")
        if self.z_entropy_noise.derived_seed == self.y_entropy_noise.derived_seed:
            raise EntropyRNGError("z and y entropy derived seeds must be distinct")

    def capture(self) -> EntropyGeneratorPairState:
        """Capture the pair in fixed z/y order without advancing either stream."""

        self.validate()
        z_state = self.z_entropy_noise.capture()
        y_state = self.y_entropy_noise.capture()
        return EntropyGeneratorPairState(
            abi=ENTROPY_GENERATOR_PAIR_STATE_ABI,
            adapter_abi=ENTROPY_RNG_ADAPTER_ABI,
            stream_abi=ENTROPY_NOISE_STREAM_ABI,
            z_entropy_noise=z_state,
            y_entropy_noise=y_state,
            pair_state_sha256=_pair_state_sha256(
                z_state.state_record_sha256,
                y_state.state_record_sha256,
            ),
        )

    def restore(self, state: EntropyGeneratorPairState) -> None:
        """Validate the complete pair before restoring either live stream."""

        if not isinstance(state, EntropyGeneratorPairState):
            raise TypeError("entropy pair restore requires EntropyGeneratorPairState")
        self.validate()
        state.validate()
        self.z_entropy_noise._validate_matching_state(state.z_entropy_noise)
        self.y_entropy_noise._validate_matching_state(state.y_entropy_noise)
        before = self.capture()
        try:
            self.z_entropy_noise._apply_validated_state(state.z_entropy_noise)
            self.y_entropy_noise._apply_validated_state(state.y_entropy_noise)
        except BaseException:
            self.z_entropy_noise._apply_validated_state(before.z_entropy_noise)
            self.y_entropy_noise._apply_validated_state(before.y_entropy_noise)
            raise


_ADAPTER_LOCK = threading.Lock()
_ADAPTER_LOCAL = threading.local()


def run_entropy_training_operation(
    generator: NamedEntropyGenerator,
    operation: Callable[[], _T],
) -> _T:
    """Run one backend training operation with transactional device RNG ownership."""

    if not isinstance(generator, NamedEntropyGenerator):
        raise TypeError("training entropy operation requires NamedEntropyGenerator")
    if not callable(operation):
        raise TypeError("training entropy operation must be callable")
    generator.validate()
    if bool(getattr(_ADAPTER_LOCAL, "active", False)):
        raise EntropyRNGError("nested entropy RNG adapter use is forbidden")

    with _ADAPTER_LOCK:
        _ADAPTER_LOCAL.active = True
        device = generator.generator.device
        outer_state = _get_global_rng_state(device)
        generator_state = generator.generator.get_state().detach().to(device="cpu").clone()
        successful_calls = generator.successful_calls
        result: _T
        advanced_state: Tensor | None = None
        try:
            _set_global_rng_state(device, generator_state)
            result = operation()
            advanced_state = _get_global_rng_state(device)
        except BaseException:
            generator.generator.set_state(generator_state)
            generator.successful_calls = successful_calls
            raise
        finally:
            try:
                _set_global_rng_state(device, outer_state)
            finally:
                _ADAPTER_LOCAL.active = False

        if advanced_state is None:
            raise AssertionError("successful entropy RNG operation produced no advanced state")
        try:
            generator.generator.set_state(advanced_state)
            generator.successful_calls = successful_calls + 1
        except BaseException:
            generator.generator.set_state(generator_state)
            generator.successful_calls = successful_calls
            raise
        return result


def require_entropy_generator_name(
    generator: NamedEntropyGenerator,
    expected: EntropyGeneratorName,
) -> None:
    """Validate that a wrapper received its exact assigned stream."""

    if not isinstance(generator, NamedEntropyGenerator):
        raise TypeError("entropy training mode requires a named entropy generator")
    generator.validate()
    if generator.name != expected:
        raise EntropyRNGError(f"entropy wrapper requires {expected}, received {generator.name}")


def _validate_name(name: object) -> None:
    if name not in _ALLOWED_NAMES:
        raise EntropyRNGError("entropy generator name must be z_entropy_noise or y_entropy_noise")


def _validate_seed_metadata(
    *,
    seed_derivation_abi: str,
    seed_payload_sha256: str,
    derived_seed: int,
) -> None:
    if not isinstance(seed_derivation_abi, str) or not seed_derivation_abi.strip():
        raise EntropyRNGError("seed derivation ABI must be nonempty")
    if not is_sha256(seed_payload_sha256):
        raise EntropyRNGError("seed derivation payload must have a lowercase SHA-256")
    if (
        isinstance(derived_seed, bool)
        or not isinstance(derived_seed, int)
        or not 0 <= derived_seed < _MAX_SEED
    ):
        raise EntropyRNGError("derived entropy seed must be a nonnegative 63-bit integer")


def _validate_generator_state_tensor(state: Tensor) -> None:
    if not isinstance(state, Tensor):
        raise TypeError("entropy generator state must be a tensor")
    if state.device.type != "cpu" or state.dtype != torch.uint8 or state.ndim != 1:
        raise EntropyRNGError("entropy generator state must be a rank-1 CPU uint8 tensor")
    if state.layout != torch.strided or state.numel() <= 0:
        raise EntropyRNGError("entropy generator state must be nonempty and strided")


def _get_global_rng_state(device: torch.device) -> Tensor:
    if device.type == "cpu":
        return torch.random.get_rng_state().detach().to(device="cpu").clone()
    if device.type == "cuda" and device.index is not None:
        return torch.cuda.get_rng_state(device).detach().to(device="cpu").clone()
    raise EntropyRNGError(f"unsupported entropy RNG device: {device}")


def _set_global_rng_state(device: torch.device, state: Tensor) -> None:
    _validate_generator_state_tensor(state)
    restored = state.detach().to(device="cpu").clone()
    if device.type == "cpu":
        torch.random.set_rng_state(restored)
        return
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_rng_state(restored, device)
        return
    raise EntropyRNGError(f"unsupported entropy RNG device: {device}")


def _generator_state_sha256(state: Tensor) -> str:
    _validate_generator_state_tensor(state)
    value = state.detach().to(device="cpu").contiguous()
    header = canonical_json_bytes(
        {
            "dtype": str(value.dtype).removeprefix("torch."),
            "shape": list(value.shape),
        }
    )
    raw = value.numpy().tobytes(order="C")
    digest = hashlib.sha256()
    digest.update(len(header).to_bytes(8, byteorder="little", signed=False))
    digest.update(header)
    digest.update(len(raw).to_bytes(8, byteorder="little", signed=False))
    digest.update(raw)
    return digest.hexdigest()


def _state_record_sha256(
    *,
    name: EntropyGeneratorName,
    device: str,
    seed_derivation_abi: str,
    seed_payload_sha256: str,
    derived_seed: int,
    successful_calls: int,
    generator_state_sha256: str,
    state_size: int,
) -> str:
    return canonical_sha256(
        {
            "abi": ENTROPY_GENERATOR_STATE_ABI,
            "name": name,
            "device": device,
            "seed_derivation_abi": seed_derivation_abi,
            "seed_payload_sha256": seed_payload_sha256,
            "derived_seed": derived_seed,
            "successful_calls": successful_calls,
            "generator_state_sha256": generator_state_sha256,
            "state_size": state_size,
        }
    )


def _pair_state_sha256(z_state_sha256: str, y_state_sha256: str) -> str:
    return canonical_sha256(
        {
            "abi": ENTROPY_GENERATOR_PAIR_STATE_ABI,
            "adapter_abi": ENTROPY_RNG_ADAPTER_ABI,
            "stream_abi": ENTROPY_NOISE_STREAM_ABI,
            "ordered_streams": [
                {"name": Z_ENTROPY_NOISE, "state_record_sha256": z_state_sha256},
                {"name": Y_ENTROPY_NOISE, "state_record_sha256": y_state_sha256},
            ],
        }
    )


def as_entropy_generator_name(value: str) -> EntropyGeneratorName:
    """Narrow one validated external stream name for typed construction."""

    _validate_name(value)
    return cast(EntropyGeneratorName, value)
