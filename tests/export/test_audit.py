"""Unit test 6: leakage alarm on artificially contaminated samples (DoD #3)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from triton_kernel_agent.experience.export.audit import (
    KEY_FAMILY_ONLY,
    KEY_SIGNATURE_DIGEST,
    HeldoutSpec,
    check_leakage,
    purity,
)
from triton_kernel_agent.experience.export.models import BirthCell, CertifiedSample


def _sample(attempt_id: str, digest: str, family: str) -> CertifiedSample:
    return CertifiedSample(
        attempt_id=attempt_id,
        run_id="r1",
        birth_cell=BirthCell(
            operator_signature_digest=digest,
            family=family,
            platform="musa",
            run_id="r1",
            attempt_id=attempt_id,
        ),
        kernel_code="",
    )


def test_digest_level_leak_alarms():
    heldout = HeldoutSpec(digests=("d-held",), families=("matmul",), label="musa-heldout")
    samples = [_sample("s1", "d-held", "other"), _sample("s2", "d-clean", "other")]
    leaks = check_leakage(samples, heldout)
    assert len(leaks) == 1
    assert leaks[0].sample_id == "s1"
    assert leaks[0].key_kind == KEY_SIGNATURE_DIGEST
    assert leaks[0].heldout_ref == "d-held"


def test_family_level_leak_flagged_family_only():
    heldout = HeldoutSpec(digests=("d-held",), families=("matmul",))
    samples = [_sample("s1", "d-other", "matmul")]
    leaks = check_leakage(samples, heldout)
    assert len(leaks) == 1
    assert leaks[0].key_kind == KEY_FAMILY_ONLY


def test_clean_set_zero_alarms():
    heldout = HeldoutSpec(digests=("d-held",), families=("matmul",))
    samples = [_sample("s1", "d-clean", "softmax"), _sample("s2", "d-clean2", "relu")]
    assert check_leakage(samples, heldout) == []


def test_inject_synthetic_leak_self_test_hook():
    heldout = HeldoutSpec(digests=("d-held",), families=())
    leaks = check_leakage([], heldout, inject_synthetic_leak=True)
    assert len(leaks) == 1
    assert leaks[0].sample_id == "__synthetic_leak__"
    assert leaks[0].key_kind == KEY_SIGNATURE_DIGEST


def test_purity_boundary_value():
    assert purity(90, 100) == 0.9
    assert purity(0, 0) == 0.0
    assert purity(9, 10) == 0.9
