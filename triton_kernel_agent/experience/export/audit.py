"""Export audit: leakage check + purity.

Leakage is checked on two key levels (the 总纲 wording): operator-family level
and ``signature.digest`` level.  The heldout spec names the held-out set — the
MUSA held-out set (M-B) is the first consumer.  ``inject_synthetic_leak`` is the
self-test hook for the DoD criterion "the leakage checker alarms on artificially
contaminated samples".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .models import CertifiedSample

KEY_SIGNATURE_DIGEST = "signature_digest"
KEY_FAMILY_ONLY = "family_only"


@dataclass(frozen=True)
class HeldoutSpec:
    """The held-out (test) set declaration: digests and/or operator families."""

    digests: tuple[str, ...] = ()
    families: tuple[str, ...] = ()
    label: str = "heldout"

    @property
    def declared(self) -> bool:
        """True when the spec names at least one held-out key.

        An empty spec makes ``check_leakage`` a no-op, so callers must treat
        "not declared" differently from "declared and clean" — otherwise
        ``leaks == []`` silently masquerades as a passing audit (D2).
        """
        return bool(self.digests or self.families)

    def to_dict(self) -> dict[str, Any]:
        return {
            "digests": list(self.digests),
            "families": list(self.families),
            "label": self.label,
            "declared": self.declared,
        }


@dataclass(frozen=True)
class Leak:
    """One leakage alarm: a train sample that collides with the heldout set."""

    sample_id: str
    key_kind: str  # KEY_SIGNATURE_DIGEST | KEY_FAMILY_ONLY
    heldout_ref: str  # the digest or family that matched

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "key_kind": self.key_kind,
            "heldout_ref": self.heldout_ref,
        }


def check_leakage(
    samples: list[CertifiedSample],
    heldout: HeldoutSpec,
    *,
    inject_synthetic_leak: bool = False,
) -> list[Leak]:
    """Alarm on any sample whose digest or family appears in the heldout set.

    Digest-level collisions are hard leaks; family-level collisions are flagged
    ``family_only`` (whether to exclude them is an experiment-design decision —
    the audit only makes them visible).  With ``inject_synthetic_leak`` a
    synthetic sample sharing a heldout digest is appended first, so callers can
    assert the alarm fires (the DoD self-test hook).
    """
    pool = list(samples)
    if inject_synthetic_leak and heldout.digests:
        from .models import BirthCell

        synthetic = CertifiedSample(
            attempt_id="__synthetic_leak__",
            run_id="__synthetic__",
            birth_cell=BirthCell(
                operator_signature_digest=heldout.digests[0],
                family="",
                platform="",
                run_id="__synthetic__",
                attempt_id="__synthetic_leak__",
            ),
            kernel_code="",
        )
        pool.append(synthetic)

    digest_set = set(heldout.digests)
    family_set = set(heldout.families)
    leaks: list[Leak] = []
    for sample in pool:
        cell = sample.birth_cell
        if cell.operator_signature_digest and cell.operator_signature_digest in digest_set:
            leaks.append(Leak(sample.attempt_id, KEY_SIGNATURE_DIGEST,
                              cell.operator_signature_digest))
        elif cell.family and cell.family in family_set:
            leaks.append(Leak(sample.attempt_id, KEY_FAMILY_ONLY, cell.family))
    return leaks


def purity(certified_count: int, exported_count: int) -> float:
    """Delivery-verified samples / all exported samples (>=0.9 is the M-D gate)."""
    if exported_count <= 0:
        return 0.0
    return certified_count / exported_count
