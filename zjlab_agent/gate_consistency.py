"""M1.3-F2 (function 3): three-platform gate consistency matrix.

For each sample the same verification protocol (verifier + static guards +
direction contract + timing policy) is run under each platform seat, and the
per-sample verdicts must agree *exactly* across platforms.  Any divergence
is reported as a :class:`Discrepancy` carrying the guard name and sample id.

The platform seats are injectable so the matrix runs on CPU with stub
verifiers (CI) and on real hardware with the registry-resolved verifiers
(MUSA 真机◎) without changing the matrix logic.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from zjlab_agent.artifacts.files import DataclassSnapshot

SCHEMA_VERSION = "gate_consistency_v1"


@dataclass(frozen=True)
class Verdict:
    """One platform's decision on one sample."""

    platform: str
    sample_id: str
    passed: bool
    validator_used: str  # guard name | sentinel | timeout | deny_network | run_tests
    reason: str = ""


@dataclass(frozen=True)
class Discrepancy:
    """A sample whose verdicts differ across platforms."""

    sample_id: str
    guard: str
    verdicts: dict[str, bool]  # platform -> passed


@dataclass(frozen=True)
class ConsistencyMatrix(DataclassSnapshot):
    schema_version: str
    platforms: tuple[str, ...]
    verdicts: tuple[Verdict, ...]

    def sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


# A seat runs one sample on one platform and returns a Verdict.
Seat = Callable[[Any, str], Verdict]


def run_consistency_matrix(
    samples: Iterable[Any],
    platforms: Iterable[str],
    *,
    seat: Seat,
) -> ConsistencyMatrix:
    """Run every sample under every platform seat.

    ``seat(sample, platform)`` must return a :class:`Verdict`.  The seat is
    the single injection point: CPU tests pass a stub that applies the real
    static guards; the real-hardware path passes a seat that delegates to the
    registry-resolved verifier for that platform.
    """
    plats = tuple(platforms)
    verdicts: list[Verdict] = []
    for sample in samples:
        for platform in plats:
            verdicts.append(seat(sample, platform))
    return ConsistencyMatrix(
        schema_version=SCHEMA_VERSION,
        platforms=plats,
        verdicts=tuple(verdicts),
    )


def assert_consistent(matrix: ConsistencyMatrix) -> list[Discrepancy]:
    """Return [] when every sample's verdict is identical across platforms.

    Two things must agree for consistency: the boolean verdict *and* the
    validator that produced it (a sample that FAILs via the static guard on
    cuda but via a timeout on musa is a discrepancy, because the gate
    semantics differ even though the boolean matches).
    """
    by_sample: dict[str, list[Verdict]] = {}
    for v in matrix.verdicts:
        by_sample.setdefault(v.sample_id, []).append(v)
    discrepancies: list[Discrepancy] = []
    for sample_id, vs in by_sample.items():
        bools = {v.platform: v.passed for v in vs}
        validators = {v.platform: v.validator_used for v in vs}
        if len(set(bools.values())) > 1 or len(set(validators.values())) > 1:
            guard = vs[0].validator_used
            discrepancies.append(
                Discrepancy(sample_id=sample_id, guard=guard, verdicts=bools)
            )
    return discrepancies
