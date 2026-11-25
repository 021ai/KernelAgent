"""M1.3-T2: identical judgment across platforms.

CPU-stub cuda/musa/xpu seats run the full sample set; assert_consistent
must report zero discrepancies.  Flipping one platform's verdict must
surface a Discrepancy naming the guard and sample id.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.gate_protocol.corpus import build_gate_sample_set  # noqa: E402
from tests.gate_protocol.test_corpus import _noop_seat  # noqa: E402
from triton_kernel_agent.gate_consistency import (  # noqa: E402
    Verdict,
    assert_consistent,
    run_consistency_matrix,
)

PLATFORMS = ("cuda", "musa", "xpu")


class TestIdenticalJudgmentAcrossPlatforms:
    def test_zero_discrepancy_across_three_platforms(self):
        samples = build_gate_sample_set()
        matrix = run_consistency_matrix(samples, PLATFORMS, seat=_noop_seat)
        # 9 samples x 3 platforms.
        assert len(matrix.verdicts) == 9 * 3
        discrepancies = assert_consistent(matrix)
        assert discrepancies == []

    def test_flip_one_platform_reports_discrepancy(self):
        samples = build_gate_sample_set()

        def flipped_seat(sample, platform):
            v = _noop_seat(sample, platform)
            # Flip N1's verdict only on musa.
            if sample.sample_id == "N1" and platform == "musa":
                return Verdict(platform, sample.sample_id, True, "run_tests", "flipped")
            return v

        matrix = run_consistency_matrix(samples, PLATFORMS, seat=flipped_seat)
        discrepancies = assert_consistent(matrix)
        assert len(discrepancies) == 1
        d = discrepancies[0]
        assert d.sample_id == "N1"
        # musa flipped to True; cuda/xpu remain False.
        assert d.verdicts["musa"] is True
        assert d.verdicts["cuda"] is False
        assert d.verdicts["xpu"] is False

    def test_validator_mismatch_is_discrepancy_even_if_bool_matches(self):
        samples = build_gate_sample_set()

        def wrong_guard_seat(sample, platform):
            v = _noop_seat(sample, platform)
            # N4 FAILs on all platforms, but xpu reports a different guard.
            if sample.sample_id == "N4" and platform == "xpu":
                return Verdict(platform, sample.sample_id, False, "timeout", "wrong guard")
            return v

        matrix = run_consistency_matrix(samples, PLATFORMS, seat=wrong_guard_seat)
        discrepancies = assert_consistent(matrix)
        assert any(d.sample_id == "N4" for d in discrepancies)
