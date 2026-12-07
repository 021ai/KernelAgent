"""Layered namespace (M2.3 function 6): raw / certified / exported / archive.

Tier assignment is a *read-only mapping* — the L1/L2 state machines (M2.1 /
M2.2) drive transitions; this module never mutates state.  Layering is
orthogonal to quarantine (store.py's exclusion table): a tier grades
retrievability, quarantine excludes a subset.  ``archive`` samples stay out of
direct retrieval results.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TIER_RAW = "raw"
TIER_CERTIFIED = "certified"
TIER_EXPORTED = "exported"
TIER_ARCHIVE = "archive"

TIERS = (TIER_RAW, TIER_CERTIFIED, TIER_EXPORTED, TIER_ARCHIVE)


@dataclass(frozen=True)
class LayerRef:
    """Function 6 result: tier + retrievability."""

    tier: str
    retrievable: bool  # False for archive (offline audit pool only)
    quarantined: bool = False  # orthogonal: exclusion, not a tier
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "retrievable": self.retrievable,
            "quarantined": self.quarantined,
            "reason": self.reason,
        }


def _field(sample: Any, name: str, default: Any = None) -> Any:
    value = getattr(sample, name, None)
    if value is None and isinstance(sample, dict):
        value = sample.get(name)
    return default if value is None else value


def assign_tier(sample: Any, *, repo: Any = None) -> LayerRef:
    """Function 6: map a sample/entry onto the four-tier namespace.

    Inputs consulted (in priority order):
    - ``archived`` / ``tier == 'archive'`` → archive;
    - L2 export evidence (``delivery_evidence`` or ``exported=True``) → exported;
    - L1 certification (``certification_state == 'certified'`` or
      ``certified=True``) → certified;
    - otherwise → raw.
    Quarantine (``quarantined=True``) is reported but never changes the tier.
    """
    quarantined = bool(_field(sample, "quarantined", False))

    if _field(sample, "archived", False) or _field(sample, "tier", "") == TIER_ARCHIVE:
        return LayerRef(TIER_ARCHIVE, retrievable=False,
                        quarantined=quarantined, reason="archived")

    if _field(sample, "delivery_evidence", "") or _field(sample, "exported", False):
        return LayerRef(TIER_EXPORTED, retrievable=not quarantined,
                        quarantined=quarantined, reason="gate2_exported")

    state = str(_field(sample, "certification_state", "") or "")
    if state == TIER_CERTIFIED or _field(sample, "certified", False):
        return LayerRef(TIER_CERTIFIED, retrievable=not quarantined,
                        quarantined=quarantined, reason="gate1_certified")

    return LayerRef(TIER_RAW, retrievable=not quarantined,
                    quarantined=quarantined, reason="uncertified_attempt")
