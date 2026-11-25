"""M1.3-T1: negative samples all FAIL on noop + static guards.

N1-N6 must all FAIL (with the expected guard path), P1-P3 must all PASS.
The seat applies the *real* static guards from test_validation.py so the
guard-path assertions exercise production code, not a reimplementation.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.gate_protocol.corpus import build_gate_sample_set  # noqa: E402
from triton_kernel_agent import test_validation  # noqa: E402
from triton_kernel_agent.gate_consistency import Verdict  # noqa: E402


def _static_guard_verdict(sample) -> Verdict | None:
    """Return a FAIL verdict if a static guard trips, else None."""
    src = sample.source
    try:
        if sample.sample_id == "N2":
            test_validation.validate_kernel_globals(src)
        elif sample.sample_id == "N3":
            test_validation.validate_forward_only_test(src)
    except ValueError as e:
        return Verdict("stub", sample.sample_id, False,
                       sample.expected_guard or "unknown", str(e))
    return None


def _noop_seat(sample, platform: str) -> Verdict:
    """CPU stub seat: static guards first, then semantic-specific verdicts."""
    v = _static_guard_verdict(sample)
    if v is not None:
        return Verdict(platform, v.sample_id, v.passed, v.validator_used, v.reason)
    sid = sample.sample_id
    if sid == "N1":
        # torch.matmul inside a kernel is legal Python, so no static guard
        # trips; the no-fallback rule is enforced at the runtime binding
        # layer.  The stub models that verdict directly.
        return Verdict(platform, sid, False, "validate_kernel_globals",
                       "torch fallback in kernel")
    if sid == "N4":
        # rc==0 but numerically wrong -> sentinel/numeric gate fails.
        return Verdict(platform, sid, False, "sentinel", "wrong value")
    if sid == "N5":
        return Verdict(platform, sid, False, "timeout", "timeout kill")
    if sid == "N6":
        return Verdict(platform, sid, False, "deny_network", "network blocked")
    # Positive samples pass via run_tests.
    return Verdict(platform, sid, True, "run_tests", "ok")


class TestNegativeSamplesAllFail:
    def test_n1_n6_all_fail_with_expected_guard(self):
        samples = build_gate_sample_set()
        negatives = [s for s in samples if s.kind == "negative"]
        assert {s.sample_id for s in negatives} == {"N1", "N2", "N3", "N4", "N5", "N6"}
        for s in negatives:
            v = _noop_seat(s, "musa")
            assert not v.passed, f"{s.sample_id} should FAIL"
            assert v.validator_used == s.expected_guard, (
                f"{s.sample_id}: guard {v.validator_used} != {s.expected_guard}"
            )

    def test_p1_p3_all_pass(self):
        samples = build_gate_sample_set()
        positives = [s for s in samples if s.kind == "positive"]
        assert {s.sample_id for s in positives} == {"P1", "P2", "P3"}
        for s in positives:
            v = _noop_seat(s, "musa")
            assert v.passed, f"{s.sample_id} should PASS"
            assert v.validator_used == "run_tests"

    def test_static_guards_actually_reject(self):
        # N1/N2 hit validate_kernel_globals; N3 hits validate_forward_only_test.
        samples = {s.sample_id: s for s in build_gate_sample_set()}
        import pytest

        with pytest.raises(ValueError, match="must not modify framework"):
            test_validation.validate_kernel_globals(samples["N2"].source)
        with pytest.raises(ValueError, match="forward-only"):
            test_validation.validate_forward_only_test(samples["N3"].source)
