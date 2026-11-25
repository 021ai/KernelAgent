"""M1.3-T4: calibration record rejected without exclusive node.

Synthetic normal paired-timing series feed calibrate_noise_floor:
exclusive_node=False -> refused; True -> record with observed_noise_pct in
the theoretical band; recommended > 2.0 sets the upgrade flag.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.calibrate_gate_noise import (  # noqa: E402
    CalibrationError,
    calibrate_noise_floor,
    render_calibration_appendix,
)


def _normal_samples(mu: float, sigma: float, n: int = 100, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(mu, sigma) for _ in range(n)]


class TestCalibrationRecordRejectedWithoutExclusiveNode:
    def test_exclusive_node_false_refused(self):
        samples = _normal_samples(0.0, 0.5)
        with pytest.raises(CalibrationError, match="exclusive"):
            calibrate_noise_floor("musa", "node0", samples, exclusive_node=False)

    def test_exclusive_node_true_recorded(self):
        samples = _normal_samples(0.0, 0.5)
        rec = calibrate_noise_floor(
            "musa", "node0", samples, exclusive_node=True, n_pairs=100,
            created_at="2026-11-22T00:00:00Z",
        )
        assert rec.exclusive_node
        assert rec.platform == "musa"
        # MAD width of N(0, 0.5) ~ 2*1.4826*0.5*median(|N(0,1)|) ~ 1.0; band.
        assert 0.5 < rec.observed_noise_pct < 2.0
        assert rec.windows_effective == 3

    def test_recommended_above_threshold_sets_upgrade_flag(self):
        # Large noise -> recommended exceeds 2.0 -> upgrade flag.
        samples = _normal_samples(0.0, 3.0)
        rec = calibrate_noise_floor(
            "musa", "node0", samples, exclusive_node=True, n_pairs=100,
            created_at="2026-11-22T00:00:00Z",
        )
        assert rec.recommended_min_gain_pct > 2.0
        assert rec.upgrade_flag

    def test_low_noise_keeps_default_threshold(self):
        samples = _normal_samples(0.0, 0.3)
        rec = calibrate_noise_floor(
            "musa", "node0", samples, exclusive_node=True, n_pairs=100,
            created_at="2026-11-22T00:00:00Z",
        )
        assert rec.recommended_min_gain_pct == 2.0
        assert not rec.upgrade_flag

    def test_render_appendix(self, tmp_path):
        samples = _normal_samples(0.0, 0.5)
        rec = calibrate_noise_floor(
            "musa", "node0", samples, exclusive_node=True, n_pairs=100,
            created_at="2026-11-22T00:00:00Z",
        )
        out = render_calibration_appendix([rec], tmp_path / "gate_calibration_musa.md")
        text = out.read_text(encoding="utf-8")
        assert "musa" in text
        assert "node0" in text
