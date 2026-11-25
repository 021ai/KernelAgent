"""Self-reuse exclusion predicate (M2.3 function 3).

FK appendix-E rule 3: a sample consumed by the *same* operator it came from
is self-reuse — excluded from transfer rates so the numbers do not inflate
(the reviewer's checkpoint, per the memo).  Same family + same signature
digest → self-reuse; same family + different digest → cross-operator reuse
(counts); no family information → conservatively treated as cross.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SelfReuseVerdict:
    """Function 3 result."""

    is_self_reuse: bool
    excluded: bool  # True when the caller's switch filters this event out
    suppressed_by_flag: bool = False  # would be excluded but switch is off
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_self_reuse": self.is_self_reuse,
            "excluded": self.excluded,
            "suppressed_by_flag": self.suppressed_by_flag,
            "reason": self.reason,
        }


def _field(obj: Any, name: str) -> str:
    value = getattr(obj, name, None)
    if value is None and isinstance(obj, dict):
        value = obj.get(name)
    return str(value or "")


def is_self_reuse(
    birth_cell: Any,
    consumer: Any,
    *,
    exclude_self_reuse: bool = True,
) -> SelfReuseVerdict:
    """Judge whether ``consumer`` is the same operator as the birth cell.

    ``consumer`` carries ``family`` and ``operator_signature_digest`` (a
    CertifiedSample's birth cell, a ledger row, or a plain dict).
    """
    source_family = _field(birth_cell, "family")
    source_digest = _field(birth_cell, "operator_signature_digest")
    consumer_family = _field(consumer, "family")
    consumer_digest = _field(consumer, "operator_signature_digest")

    if not source_family or not consumer_family:
        # Conservative: without family evidence we cannot prove self-reuse,
        # so the event stays in the denominator as cross-operator.
        return SelfReuseVerdict(False, False, reason="family_unknown")

    if source_family != consumer_family:
        return SelfReuseVerdict(False, False, reason="cross_family")

    if source_digest and consumer_digest and source_digest == consumer_digest:
        if exclude_self_reuse:
            return SelfReuseVerdict(True, True, reason="same_family_same_digest")
        return SelfReuseVerdict(True, False, suppressed_by_flag=True,
                                reason="same_family_same_digest")
    # Same family, different (or partially unknown) signature: cross-operator
    # collaboration reuse — kept in the transfer-rate denominator.
    return SelfReuseVerdict(False, False, reason="same_family_cross_signature")
