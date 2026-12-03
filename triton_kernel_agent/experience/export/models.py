"""Data classes for the L2 export gate."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "export_v1"

# Rejection reasons assigned by the gate-2 mechanical judgement.
REASON_VERIFIED_MISSING = "verified_missing"
REASON_GAIN_NOT_ROBUST = "gain_not_robust"
REASON_MERE_RETRIEVAL = "mere_retrieval"
REASON_NO_DELIVERY = "no_delivery"
# Gate 1 (验真) did not certify the mechanism knowledge this attempt relies on.
REASON_ENTRY_NOT_CERTIFIED = "entry_not_certified"

REJECTION_REASONS = (
    REASON_VERIFIED_MISSING,
    REASON_GAIN_NOT_ROBUST,
    REASON_MERE_RETRIEVAL,
    REASON_NO_DELIVERY,
    REASON_ENTRY_NOT_CERTIFIED,
)


@dataclass(frozen=True)
class BirthCell:
    """Provenance stamp that travels with every exported sample (R6)."""

    operator_signature_digest: str
    family: str
    platform: str
    run_id: str
    attempt_id: str
    session_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operator_signature_digest": self.operator_signature_digest,
            "family": self.family,
            "platform": self.platform,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class CertifiedSample:
    """An attempt that passed all three gate-2 conditions."""

    attempt_id: str
    run_id: str
    birth_cell: BirthCell
    kernel_code: str
    decision_snapshot: dict[str, Any] = field(default_factory=dict)
    delivery_evidence: str = ""  # which delivery form fired
    # The PyTorch reference the kernel was translated from.  It is the
    # ``input`` side of an SFT translation sample; without it that class has
    # nothing to condition on.
    reference_source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "birth_cell": self.birth_cell.to_dict(),
            "kernel_code": self.kernel_code,
            "decision_snapshot": self.decision_snapshot,
            "delivery_evidence": self.delivery_evidence,
            "reference_source": self.reference_source,
        }


@dataclass(frozen=True)
class RejectedSample:
    """An attempt refused by gate 2; never dropped, feeds the negative pool."""

    attempt_id: str
    run_id: str
    rejection_reason: str
    birth_cell: BirthCell | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "rejection_reason": self.rejection_reason,
            "birth_cell": self.birth_cell.to_dict() if self.birth_cell else None,
        }
