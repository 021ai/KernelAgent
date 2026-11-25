"""Unit test 3: self-reuse excluded, cross-operator included, switch off."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.export.models import BirthCell
from triton_kernel_agent.experience.dedup_layering.self_reuse import is_self_reuse


def _cell(family: str, digest: str) -> BirthCell:
    return BirthCell(
        operator_signature_digest=digest,
        family=family,
        platform="musa",
        run_id="r1",
        attempt_id="r1:a1",
    )


def _consumer(family: str, digest: str) -> dict:
    return {"family": family, "operator_signature_digest": digest}


def test_self_reuse_excluded_cross_included():
    source = _cell("matmul", "d-1")

    # Same family + same signature digest → self-reuse, excluded by default.
    verdict = is_self_reuse(source, _consumer("matmul", "d-1"))
    assert verdict.is_self_reuse is True
    assert verdict.excluded is True
    assert verdict.suppressed_by_flag is False

    # Switch off: still self-reuse, but suppressed_by_flag for the control arm.
    verdict = is_self_reuse(source, _consumer("matmul", "d-1"),
                            exclude_self_reuse=False)
    assert verdict.is_self_reuse is True
    assert verdict.excluded is False
    assert verdict.suppressed_by_flag is True

    # Same family, different signature → cross-operator reuse (kept).
    verdict = is_self_reuse(source, _consumer("matmul", "d-2"))
    assert verdict.is_self_reuse is False
    assert verdict.excluded is False
    assert verdict.reason == "same_family_cross_signature"

    # Different family → cross.
    verdict = is_self_reuse(source, _consumer("softmax", "d-1"))
    assert verdict.is_self_reuse is False
    assert verdict.reason == "cross_family"

    # No family evidence → conservatively cross (never silently excluded).
    verdict = is_self_reuse(source, _consumer("", ""))
    assert verdict.is_self_reuse is False
    assert verdict.excluded is False
    assert verdict.reason == "family_unknown"
