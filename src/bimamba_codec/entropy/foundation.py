"""Explicit Phase 3A numerical profile and pure candidate table export.

Construction never selects a scale table implicitly. The profile is an implementation
identity, not a scientific approval or an actual-coded result. Learned checkpoint
state must be strict-loaded; table generation never fits or updates quantiles.
"""

from __future__ import annotations

import copy
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from bimamba_codec.utils.hashing import canonical_sha256

from .compressai_backend import (
    COMPRESSAI_VERSION,
    FACTORIZED_FAMILY,
    GAUSSIAN_FAMILY,
    FactorizedEntropyBottleneck3D,
    GaussianMeanScaleConditional3D,
    _backend_method,
)
from .contracts import EntropyTableFreshness, ExportedEntropyTables
from .state import entropy_state_value_sha256
from .symbols import INDEX_ABI, SYMBOL_ABI, TAIL_ABI
from .tables import build_exported_entropy_tables

FOUNDATION_ABI = "bimamba-model-entropy-foundation-v2"
TABLE_NAMES = frozenset({"_offset", "_quantized_cdf", "_cdf_length"})
EntropyWrapper = FactorizedEntropyBottleneck3D | GaussianMeanScaleConditional3D


@dataclass(frozen=True)
class EntropyProfile:
    """Pinned 1.2.8 policy; exact positive FP32 scale sequence is caller supplied."""

    scale_table: tuple[float, ...]

    def __post_init__(self) -> None:
        if type(self.scale_table) is not tuple or not self.scale_table:
            raise ValueError("an explicit immutable scale table is required")
        if any(type(x) is not float or not math.isfinite(x) or x <= 0 for x in self.scale_table):
            raise ValueError("scales must be finite positive floats")
        canonical = tuple(struct.unpack("<f", struct.pack("<f", x))[0] for x in self.scale_table)
        if not all(math.isfinite(x) and x > 0 for x in canonical):
            raise ValueError("scale table is not representable as positive finite FP32")
        if canonical[0] != struct.unpack("<f", struct.pack("<f", 0.11))[0]:
            raise ValueError("first scale must equal the pinned FP32 lower bound 0.11")
        if any(a >= b for a, b in zip(canonical, canonical[1:])):
            raise ValueError("scale table must remain strictly increasing in FP32")
        object.__setattr__(self, "scale_table", canonical)

    def z_options(self) -> dict[str, object]:
        return dict(
            tail_mass=1e-9,
            init_scale=10.0,
            filters=(3, 3, 3, 3),
            likelihood_bound=1e-9,
            entropy_coder="ans",
            entropy_coder_precision=16,
        )

    def y_options(self) -> dict[str, object]:
        return dict(
            scale_table=self.scale_table,
            scale_bound=self.scale_table[0],
            tail_mass=1e-9,
            likelihood_bound=1e-9,
            entropy_coder="ans",
            entropy_coder_precision=16,
        )

    def record(self) -> dict[str, object]:
        return {
            "abi": FOUNDATION_ABI,
            "compressai": COMPRESSAI_VERSION,
            "z": {"class": "EntropyBottleneck", "channels": 128, **self.z_options()},
            "y": {"class": "GaussianConditional", "channels": 192, **self.y_options()},
            "scale_table_fp32_le_hex": b"".join(
                struct.pack("<f", x) for x in self.scale_table
            ).hex(),
            "symbol_abi": SYMBOL_ABI,
            "index_abi": INDEX_ABI,
            "tail_abi": TAIL_ABI,
            "mean": "unrounded FP32 h_s first 192 channels; no separate mean codebook",
            "z_center": "learned quantiles[:,0,1] FP32",
            "raw_scale": "softplus(h_s last 192 channels in FP32)+1e-6",
            "training": "independent named z then y uniform[-0.5,0.5) additive noise",
            "hard": "subtract center; ties-to-even; int32; add same FP32 center",
            "scale_overflow": "last index saturation; continuous likelihood uses original scale",
            "scale_bound_relation": "equal to the first canonical FP32 table entry",
            "cdf": "CompressAI 1.2.8 PMF-to-quantized-CDF; precision 16; CPU FP32",
            "update": "disposable clone; force=True; update_quantiles=False; no optimizer",
            "traversal": "per sample C,D,H,W; W fastest; all z before y",
            "bypass": "last active bin escape; unsigned zigzag value; no byte packing in Phase 3A",
            "auxiliary": "only z_entropy._backend.quantiles; backend loss detaches density parameters",
            "actual_codec_evidence": False,
        }

    @property
    def signature_sha256(self) -> str:
        return canonical_sha256(self.record())

    def construct(
        self, *, seed: int
    ) -> tuple[FactorizedEntropyBottleneck3D, GaussianMeanScaleConditional3D]:
        """Initialize new synthetic/model objects, preserving the caller's CPU RNG."""
        if torch.get_default_dtype() != torch.float32 or torch.get_default_device().type != "cpu":
            raise ValueError("construction requires the canonical CPU FP32 defaults")
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            z = FactorizedEntropyBottleneck3D(
                backend_identity=self.signature_sha256, backend_options=self.z_options()
            )
            y = GaussianMeanScaleConditional3D(
                backend_identity=self.signature_sha256, backend_options=self.y_options()
            )
        return z, y


def source_state_sha256(wrapper: EntropyWrapper) -> str:
    """Includes exact scale table, quantiles and persistent policy buffers."""
    state = wrapper.state_dict()
    records = []
    for name, value in sorted(state.items()):
        if name.rsplit(".", 1)[-1] in TABLE_NAMES:
            continue
        cpu = value.detach().cpu().contiguous()
        records.append(
            {
                "name": name,
                "shape": list(cpu.shape),
                "dtype": str(cpu.dtype),
                "hex": cpu.reshape(-1).view(torch.uint8).numpy().tobytes().hex(),
            }
        )
    return canonical_sha256({"abi": FOUNDATION_ABI, "state": records})


def validate_source(wrapper: EntropyWrapper, profile: EntropyProfile) -> None:
    """Reject identity, learned-state, quantile-order, dtype or policy drift."""
    if wrapper.implementation_identity != profile.signature_sha256:
        raise ValueError("foundation implementation identity mismatch")
    for name, value in wrapper.state_dict().items():
        if value.device.type != "cpu":
            raise ValueError("candidate export requires CPU state")
        if name.rsplit(".", 1)[-1] not in TABLE_NAMES:
            if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
                raise ValueError("source state must be finite FP32")
    backend = wrapper._backend
    expected = (
        profile.z_options()
        if isinstance(wrapper, FactorizedEntropyBottleneck3D)
        else profile.y_options()
    )
    for name in ("tail_mass", "entropy_coder_precision"):
        if getattr(backend, name) != expected[name]:
            raise ValueError(f"backend policy drift: {name}")
    bound = backend.state_dict()["likelihood_lower_bound.bound"]
    if not torch.equal(bound, torch.tensor([1e-9], dtype=torch.float32)):
        raise ValueError("likelihood bound drift")
    if isinstance(wrapper, FactorizedEntropyBottleneck3D):
        q = dict(wrapper.named_auxiliary_parameters())["_backend.quantiles"]
        if q.shape != (128, 1, 3) or not bool((q[..., 1:] > q[..., :-1]).all()):
            raise ValueError(
                "quantiles must have shape [128,1,3] and strict lower/median/upper order"
            )
        if (
            cast(tuple[int, ...], getattr(backend, "filters")) != (3, 3, 3, 3)
            or backend.init_scale != 10.0
        ):
            raise ValueError("factorized constructor policy drift")
        target = torch.tensor([-math.log(2e9 - 1), 0, math.log(2e9 - 1)], dtype=torch.float32)
        if not torch.equal(cast(Tensor, backend.target), target):
            raise ValueError("quantile target drift")
        # Reject pathological support before native allocation; 16-bit CDF must give
        # every ordinary bin plus the escape bin a strictly positive frequency.
        spans = torch.ceil(q[..., 1] - q[..., 0]) + torch.ceil(q[..., 2] - q[..., 1]) + 2
        if not bool((spans <= 65536).all()):
            raise ValueError("factorized support exceeds 16-bit positive-bin capacity")
    else:
        table = torch.tensor(profile.scale_table, dtype=torch.float32)
        if not torch.equal(cast(Tensor, backend.scale_table), table):
            raise ValueError("exact scale table drift")
        for value in (
            backend.state_dict()["scale_bound"],
            backend.state_dict()["lower_bound_scale.bound"],
        ):
            if not torch.equal(value, torch.tensor([profile.scale_table[0]], dtype=torch.float32)):
                raise ValueError("scale lower bound drift")
        # Upstream support radius is ceil(scale * -Normal.ppf(tail_mass/2)).
        multiplier = float(cast(float, _backend_method(backend, "_standardized_quantile")(5e-10)))
        if math.ceil(profile.scale_table[-1] * -multiplier) * 2 + 2 > 65536:
            raise ValueError("Gaussian support exceeds 16-bit positive-bin capacity")


@dataclass(frozen=True)
class CandidateTables:
    profile_sha256: str
    tables: ExportedEntropyTables
    learned_state_sha256: str

    def validate_for(self, wrapper: EntropyWrapper, profile: EntropyProfile) -> None:
        validate_source(wrapper, profile)
        if self.profile_sha256 != profile.signature_sha256:
            raise ValueError("candidate profile mismatch")
        if self.learned_state_sha256 != source_state_sha256(wrapper):
            raise ValueError("stale candidate: source state changed")
        t = self.tables
        rebuilt = build_exported_entropy_tables(
            family=t.family,
            implementation_identity=t.implementation_identity,
            precision=t.precision,
            cdf=t.cdf,
            offsets=t.offsets,
            cdf_lengths=t.cdf_lengths,
            scale_table=t.scale_table,
            source_state_sha256=t.source_state_sha256,
            state_schema_sha256=t.state_schema_sha256,
            freshness=t.freshness,
        )
        if rebuilt != t or t.source_state_sha256 != self.learned_state_sha256:
            raise ValueError("candidate table integrity mismatch")
        expected_rows = (
            128 if isinstance(wrapper, FactorizedEntropyBottleneck3D) else len(profile.scale_table)
        )
        expected_family = (
            FACTORIZED_FAMILY
            if isinstance(wrapper, FactorizedEntropyBottleneck3D)
            else GAUSSIAN_FAMILY
        )
        expected_scales = (
            None if isinstance(wrapper, FactorizedEntropyBottleneck3D) else profile.scale_table
        )
        if t.family != expected_family or t.scale_table != expected_scales:
            raise ValueError("candidate family/scale table mismatch")
        if len(t.cdf) != expected_rows or t.implementation_identity != profile.signature_sha256:
            raise ValueError("candidate table identity/row count mismatch")
        for row, length in zip(t.cdf, t.cdf_lengths, strict=True):
            if length < 3 or any(row[length:]):
                raise ValueError("candidate must retain escape bin and zero inactive padding")


def export_candidate(wrapper: EntropyWrapper, profile: EntropyProfile) -> CandidateTables:
    """Generate tables on a disposable copy and prove exact source immutability."""
    validate_source(wrapper, profile)
    before = entropy_state_value_sha256(wrapper)
    source = source_state_sha256(wrapper)
    candidate = copy.deepcopy(wrapper)
    with torch.no_grad():
        kwargs = (
            {"force": True, "update_quantiles": False}
            if isinstance(candidate, FactorizedEntropyBottleneck3D)
            else {}
        )
        _backend_method(candidate._backend, "update")(**kwargs)
    if source_state_sha256(candidate) != source or entropy_state_value_sha256(wrapper) != before:
        raise ValueError("table generation mutated source parameters or policy")
    state = candidate._backend.state_dict()
    for name, rank in (("_quantized_cdf", 2), ("_offset", 1), ("_cdf_length", 1)):
        if state[name].dtype != torch.int32 or state[name].ndim != rank:
            raise ValueError("backend table dtype/rank mismatch")
    manifest = candidate.state_manifest()
    tables = build_exported_entropy_tables(
        family=FACTORIZED_FAMILY
        if isinstance(candidate, FactorizedEntropyBottleneck3D)
        else GAUSSIAN_FAMILY,
        implementation_identity=profile.signature_sha256,
        precision=16,
        cdf=cast(list[list[int]], state["_quantized_cdf"].tolist()),
        offsets=cast(list[int], state["_offset"].tolist()),
        cdf_lengths=cast(list[int], state["_cdf_length"].tolist()),
        scale_table=None
        if isinstance(candidate, FactorizedEntropyBottleneck3D)
        else profile.scale_table,
        source_state_sha256=source,
        state_schema_sha256=manifest.state_schema_sha256,
        freshness=EntropyTableFreshness.FRESH,
    )
    result = CandidateTables(profile.signature_sha256, tables, source)
    result.validate_for(wrapper, profile)
    return result


def load_exact_tables(
    wrapper: EntropyWrapper, profile: EntropyProfile, exported: CandidateTables
) -> EntropyWrapper:
    """Return a copy carrying the supplied exact buffers, without regeneration."""
    exported.validate_for(wrapper, profile)
    candidate = copy.deepcopy(wrapper)
    for name, values in (
        ("_quantized_cdf", exported.tables.cdf),
        ("_offset", exported.tables.offsets),
        ("_cdf_length", exported.tables.cdf_lengths),
    ):
        candidate._backend._buffers[name] = torch.tensor(values, dtype=torch.int32)
    if candidate.state_manifest().state_schema_sha256 != exported.tables.state_schema_sha256:
        raise ValueError("exact table state schema mismatch")
    return candidate


def strict_load_entropy_state(
    wrapper: EntropyWrapper, state: Mapping[str, Tensor], profile: EntropyProfile
) -> EntropyWrapper:
    """Load every learned parameter/buffer; permit empty or populated table buffers."""
    expected = wrapper.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            f"entropy state keys mismatch; missing={sorted(set(expected) - set(state))}; "
            f"unexpected={sorted(set(state) - set(expected))}"
        )
    candidate = copy.deepcopy(wrapper)
    for name, value in state.items():
        if value.device.type != "cpu" or value.dtype != expected[name].dtype:
            raise ValueError(f"state dtype/device mismatch: {name}")
        if name.rsplit(".", 1)[-1] in TABLE_NAMES:
            candidate._backend._buffers[name.split(".")[-1]] = torch.empty_like(value)
        elif value.shape != expected[name].shape:
            raise ValueError(f"state shape mismatch: {name}")
    candidate.load_state_dict(state, strict=True)
    validate_source(candidate, profile)
    _validate_loaded_table_buffers(candidate, profile)
    return candidate


def _validate_loaded_table_buffers(wrapper: EntropyWrapper, profile: EntropyProfile) -> None:
    """Accept the legacy all-empty layout or a complete structurally valid table set.

    Structural validity does not assert freshness. Export always regenerates on a
    disposable copy; exact package loading uses a separately bound CandidateTables.
    """
    state = wrapper._backend.state_dict()
    cdf, offsets, lengths = (state[n] for n in ("_quantized_cdf", "_offset", "_cdf_length"))
    if not any(t.numel() for t in (cdf, offsets, lengths)):
        if offsets.shape != (0,) or lengths.shape != (0,) or tuple(cdf.shape) not in {(0,), (0, 0)}:
            raise ValueError("malformed empty table schema")
        return
    rows = 128 if isinstance(wrapper, FactorizedEntropyBottleneck3D) else len(profile.scale_table)
    if (
        cdf.ndim != 2
        or cdf.shape[0] != rows
        or offsets.shape != (rows,)
        or lengths.shape != (rows,)
    ):
        raise ValueError("partial or misaligned table schema")
    for row, length in zip(cdf, lengths, strict=True):
        n = int(length.item())
        if not 3 <= n <= min(row.numel(), 65537):
            raise ValueError("invalid table active length")
        if int(row[0]) != 0 or int(row[n - 1]) != 65536:
            raise ValueError("invalid table endpoints")
        if not bool((row[1:n] > row[: n - 1]).all()) or bool(row[n:].any()):
            raise ValueError("invalid table frequencies/padding")
