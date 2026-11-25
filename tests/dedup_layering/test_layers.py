"""Unit test 6: four-tier assignment + quarantine orthogonality."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.dedup_layering.layers import (
    TIER_ARCHIVE,
    TIER_CERTIFIED,
    TIER_EXPORTED,
    TIER_RAW,
    assign_tier,
)


def test_tier_assignment_and_quarantine_orthogonality():
    # raw: uncertified attempt.
    ref = assign_tier({"attempt_id": "a1"})
    assert ref.tier == TIER_RAW
    assert ref.retrievable is True

    # certified: L1 gate passed.
    ref = assign_tier({"certification_state": "certified"})
    assert ref.tier == TIER_CERTIFIED
    ref = assign_tier({"certified": True})
    assert ref.tier == TIER_CERTIFIED

    # exported: L2 delivery evidence present.
    ref = assign_tier({"certification_state": "certified",
                       "delivery_evidence": "parent_ref_referenced"})
    assert ref.tier == TIER_EXPORTED
    assert ref.retrievable is True

    # archive: out of direct retrieval.
    ref = assign_tier({"archived": True, "delivery_evidence": "x"})
    assert ref.tier == TIER_ARCHIVE
    assert ref.retrievable is False
    ref = assign_tier({"tier": "archive"})
    assert ref.tier == TIER_ARCHIVE

    # Quarantine is orthogonal: it never changes the tier, only retrievability.
    ref = assign_tier({"certification_state": "certified", "quarantined": True})
    assert ref.tier == TIER_CERTIFIED
    assert ref.quarantined is True
    assert ref.retrievable is False

    ref = assign_tier({"delivery_evidence": "best_kernel_landed",
                       "quarantined": True})
    assert ref.tier == TIER_EXPORTED
    assert ref.quarantined is True
    assert ref.retrievable is False

    # Archive + quarantine: still archive (exclusion does not re-tier).
    ref = assign_tier({"archived": True, "quarantined": True})
    assert ref.tier == TIER_ARCHIVE
    assert ref.retrievable is False
